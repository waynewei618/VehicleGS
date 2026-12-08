"""Direct, fixed-budget 3DGS reconstruction from metric training-side RGB-D."""

import argparse
from contextlib import redirect_stdout
from dataclasses import replace
from hashlib import sha256
import json
import math
import shutil
import time
from tempfile import TemporaryDirectory
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from gsplat.rendering import rasterization
from gsplat.utils import normalized_quat_to_rotmat
from simple_knn._C import distCUDA2

from ..assets import model_inputs
from ..captures import visible_bounds
from ..inventory import body_group

RECIPES = (
    "baseline", "foreground", "aligned", "appearance", "support", "intermediate_depth",
    "human_surface", "silhouette", "full_silhouette", "guarded_silhouette", "balanced_silhouette",
)


def surface_budget(dimensions):
    width, length, height = dimensions
    area = 2 * (width * length + width * height + length * height)
    return min(100000, max(1000, int(50 * area / 35.1) * 1000))


def initialize(capture, budget, device, rng):
    points = np.asarray(capture.xyz, dtype=np.float32)
    colors = np.asarray(capture.colors)
    if points.shape != colors.shape or points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("Expected matched RGB-D points and colors")
    if not np.isfinite(points).all() or colors.dtype != np.uint8 or len(points) < 100:
        raise ValueError("Invalid RGB-D initialization")
    # Equal-area sampling avoids assigning most capacity to surfaces nearest the phone.
    # Keep several observations per cm if the scan is smaller than the point budget.
    order = rng.permutation(len(points))
    cell = max(float(min(capture.dimensions_wlh_m)) / 150, 0.005)
    occupied = np.floor(points[order] / cell).astype(np.int32)
    _, first = np.unique(occupied, axis=0, return_index=True)
    if len(first) < min(budget, len(points)):
        other = np.setdiff1d(np.arange(len(points)), first, assume_unique=True)
        first = np.concatenate(
            (
                first,
                rng.choice(other, min(budget, len(points)) - len(first), replace=False),
            )
        )
    selected = order[rng.choice(first, min(budget, len(first)), replace=False)]
    xyz = torch.as_tensor(points[selected], device=device)
    rgb = torch.as_tensor(colors[selected], device=device).float() / 255
    n = len(xyz)
    radius = distCUDA2(xyz.contiguous()).clamp_min(0.003**2).sqrt().clamp_max(0.09)
    q = xyz.new_zeros(n, 4)
    q[:, 0] = 1
    values = {
        "xyz": xyz,
        "dc": ((rgb - 0.5) / 0.28209479177387814)[:, None, :],
        "sh": xyz.new_zeros(n, 15, 3),
        "scale": (1.3 * radius[:, None]).log().repeat(1, 3),
        "quat": q,
        "alpha": xyz.new_full((n,), -0.4),
    }
    return {k: torch.nn.Parameter(v) for k, v in values.items()}


def training_view(view, device, recipe="baseline"):
    mask = np.asarray(view.mask, dtype=np.uint8)
    if mask.shape != view.rgb.shape[:2] or view.depth_m.shape != mask.shape:
        raise ValueError(f"Mismatched RGB-D and foreground: {view.frame_id}")
    y, x = np.nonzero(mask)
    if len(x) < 100:
        raise ValueError(f"Insufficient training foreground: {view.frame_id}")
    height, width = mask.shape
    pad = max(16, int(0.12 * max(np.ptp(x), np.ptp(y))))
    left, right = max(0, x.min() - pad), min(width, x.max() + pad + 1)
    top, bottom = max(0, y.min() - pad), min(height, y.max() + pad + 1)
    crop = np.s_[top:bottom, left:right]
    k = np.array(view.intrinsic, dtype=np.float32)
    k[:2, 2] -= [left, top]
    rgb = torch.as_tensor(np.ascontiguousarray(view.rgb[crop]), device=device)
    inside = cv2.erode(mask, np.ones((3, 3), np.uint8)).astype(bool)
    outside = cv2.dilate(mask, np.ones((5, 5), np.uint8)) == 0
    band_kernel = np.ones((13, 13), np.uint8)
    band = (cv2.dilate(mask, band_kernel) != cv2.erode(mask, band_kernel)) & (
        inside | outside
    )
    depth = np.array(view.depth_m[crop], dtype=np.float32)
    valid = inside[crop] & np.isfinite(depth) & (depth > 0.01)
    if not np.isfinite(k).all() or min(k[0, 0], k[1, 1]) <= 0:
        raise ValueError(f"Invalid intrinsics: {view.frame_id}")

    def tensor(value):
        return torch.as_tensor(np.ascontiguousarray(value), device=device)

    result = dict(
        rgb=rgb,
        mask=tensor(mask[crop].astype(bool)),
        depth=tensor(np.where(valid, depth, 0)),
        depth_valid=tensor(valid),
        inside=tensor(inside[crop]),
        outside=tensor(outside[crop]),
        boundary=tensor(band[crop]),
        K=tensor(k[None]),
        pose=tensor(np.linalg.inv(view.camera_to_asset).astype(np.float32)[None]),
    )
    if recipe in ("silhouette", "full_silhouette", "guarded_silhouette", "balanced_silhouette"):
        # A two-pixel guard leaves room for anti-aliasing and small segmentation errors.
        # Weight the near boundary by its own area. Scale distant opacity by the
        # object area so additional empty road/sky cannot dilute visible floaters.
        distance = cv2.distanceTransform(1 - mask, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        near = (distance[crop] > 2) & (distance[crop] <= 12)
        far = distance[crop] > 12
        near_strength, edge_strength = 0.35, 0.12
        edge_fg = (mask[crop] != 0) & ~inside[crop]
        if recipe in ("guarded_silhouette", "balanced_silhouette"):
            # The source outlines are pixel masks, with imperfect alignment around
            # wheels, mirrors and roof trims. Protect the five-pixel inner band
            # while keeping the same hard evidence against distant background.
            within = cv2.distanceTransform(mask, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
            edge_fg = mask[crop].astype(bool) & (within[crop] <= 5)
            near_strength, edge_strength = (
                (0.07, 0.58) if recipe == "guarded_silhouette" else (0.20, 0.28)
            )
        result["outside_weight"] = tensor(
            (near_strength * near / max(1, near.sum()) + far / len(x)).astype(np.float32)
        )
        result["edge_fg_weight"] = tensor(
            (edge_fg / max(1, edge_fg.sum())).astype(np.float32)
        )
        result["edge_strength"] = edge_strength
        if recipe != "silhouette":
            result["full_far"] = tensor(distance > 12)
            result["full_K"] = tensor(np.asarray(view.intrinsic, np.float32)[None])
            result["foreground_area"] = len(x)
    return result


def silhouette_error(alpha, view):
    """Suppress both translucent and dense external splats; retain thin foreground."""
    outside = ((alpha + alpha.square()) * view["outside_weight"]).sum()
    lost_edge = ((1 - alpha).square() * view["edge_fg_weight"]).sum()
    return outside + view["edge_strength"] * lost_edge


def patch_dissimilarity(rgb, target, inside):
    # SSIM over 7-pixel foreground patches. A single pooled tensor supplies all five moments.
    x, y = rgb.permute(2, 0, 1), target.permute(2, 0, 1)
    moments = F.avg_pool2d(
        torch.cat((x, y, x.square(), y.square(), x * y))[None], 7, stride=4
    )
    mx, my, xx, yy, xy = moments[0].split(3)
    c1, c2 = 0.01**2, 0.03**2
    score = (2 * mx * my + c1) * (2 * (xy - mx * my) + c2)
    score /= (mx.square() + my.square() + c1) * (
        xx + yy - mx.square() - my.square() + c2
    )
    valid = F.avg_pool2d(inside[None, None].float(), 7, stride=4)[0, 0] > 0.99
    return ((1 - score.mean(0)) * valid).sum() / valid.sum().clamp_min(1)


def foreground_error(rgb, alpha, target, mask):
    """Penalize black-background colour error and lost bright foreground on the full silhouette."""
    weight = mask.to(rgb.dtype)
    pixel_mse = (rgb - target).square().mean(dim=2)
    # A missed surface under the evaluation opacity threshold is rendered black.
    # This soft penalty supplies an opacity gradient instead of thresholding it.
    missing = (1 - alpha / 0.65).clamp_min(0).square()
    target_energy = target.square().mean(dim=2)
    return (
        (pixel_mse + missing * target_energy) * weight
    ).sum() / weight.sum().clamp_min(1)


@torch.no_grad()
def redistribute(params, optimizer, priority):
    """Reuse minimally contributing rows to resolve large projected image gradients."""
    n = len(priority)
    count = max(1, n // 20)
    alpha = params["alpha"].sigmoid()
    # Invisible and nearly transparent primitives free capacity first. The score is
    # integrated over complete shuffled passes through the training cameras.
    weak = torch.topk(priority * alpha, count, largest=False).indices
    priority[weak] = -1
    source = torch.topk(priority, count).indices
    active = priority[source] > 0
    source, weak = source[active], weak[active]
    for param in params.values():
        param[weak] = param[source]
        state = optimizer.state[param]
        for key in ("exp_avg", "exp_avg_sq"):
            state[key][weak] = 0
            state[key][source] = 0
    if len(source):
        scale = params["scale"][source]
        direction = scale.argmax(dim=1, keepdim=True)
        axes = normalized_quat_to_rotmat(F.normalize(params["quat"][source], dim=1))
        unit = axes.gather(2, direction[:, None].expand(-1, 3, -1)).squeeze(2)
        offset = unit * scale.gather(1, direction).exp() * 0.45
        params["xyz"][weak] += offset
        params["xyz"][source] -= offset
        scale.scatter_add_(
            1, direction, torch.full_like(direction, -math.log(1.6), dtype=scale.dtype)
        )
        params["scale"][source] = params["scale"][weak] = scale
        child = (1 - torch.sqrt(1 - alpha[source])).clamp(0.01, 0.99).logit()
        params["alpha"][source] = params["alpha"][weak] = child
    priority.zero_()


def polish_appearance(params, views, device, rng):
    """Fit the saved SH3 colours against complete foreground RGB with fixed support."""
    geometry = {
        "means": params["xyz"].detach(),
        "quats": F.normalize(params["quat"].detach(), dim=1),
        "scales": params["scale"].detach().exp(),
        "opacities": params["alpha"].detach().sigmoid(),
    }
    opt = torch.optim.Adam(
        [dict(params=[params["dc"]], lr=0.003), dict(params=[params["sh"]], lr=0.006)],
        eps=1e-12,
        fused=True,
    )
    reference = params["sh"].detach().clone()
    epochs = 32
    accumulated = torch.zeros((), device=device)
    for epoch in range(epochs):
        for group, rate in zip(opt.param_groups, (0.003, 0.006)):
            group["lr"] = rate * 0.12 ** (epoch / (epochs - 1))
        for index in rng.permutation(len(views)):
            v = views[index]
            h, w = v["mask"].shape
            rgb, _, _ = rasterization(
                **geometry,
                colors=torch.cat((params["dc"], params["sh"]), dim=1),
                sh_degree=3,
                packed=False,
                viewmats=v["pose"],
                Ks=v["K"],
                width=w,
                height=h,
                near_plane=0.05,
                far_plane=100.0,
                render_mode="RGB",
            )
            difference = rgb[0] - v["rgb"].float() / 255
            mse = (difference.square().mean(2) * v["mask"]).sum() / v["mask"].sum()
            loss = mse + 0.001 * (params["sh"] - reference).square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            accumulated += mse.detach()
    return {
        "steps": epochs * len(views),
        "mean_training_foreground_mse": float(accumulated / (epochs * len(views))),
    }


def optimize(capture, budget, device, steps, recipe):
    rng = np.random.default_rng(20261203)
    params = initialize(capture, budget, device, rng)
    views = [training_view(v, device, recipe) for v in capture.views]
    if len(views) < 3:
        raise ValueError("Direct training requires at least three training cameras")
    rates = dict(xyz=0.001, dc=0.01, sh=0.001, scale=0.005, quat=0.002, alpha=0.018)
    surface = recipe == "human_surface"
    if surface:
        from .human_surface import supervise_boundaries

        rates.update(
            xyz=0.00017, dc=0.008, sh=0.0003, scale=0.0025, quat=0.001, alpha=0.012
        )
        supervise_boundaries(capture.views, views)
    max_sh, sh_ramp, max_scale = (1, 3, 0.032) if surface else (3, 8, 0.15)
    optimizer = torch.optim.Adam(
        [dict(params=[params[k]], lr=lr, name=k) for k, lr in rates.items()],
        eps=1e-12,
        fused=True,
    )
    history, aggregate = [], torch.zeros(4, device=device)
    priority = torch.zeros(len(params["xyz"]), device=device)
    support = None
    if recipe == "support":
        from .support import ResidualSupport

        support = ResidualSupport(capture, device)
    started = time.monotonic()
    for index in range(steps):
        if index % len(views) == 0:
            order = rng.permutation(len(views))
        view = views[order[index % len(views)]]
        h, w = view["mask"].shape
        progress = index / max(steps - 1, 1)
        for group in optimizer.param_groups:
            group["lr"] = rates[group["name"]] * (0.12**progress)
        gather = not surface and index < steps * 0.65
        predicted, alpha, render_info = rasterization(
            means=params["xyz"],
            quats=F.normalize(params["quat"], dim=1),
            scales=params["scale"].exp(),
            opacities=params["alpha"].sigmoid(),
            colors=torch.cat((params["dc"], params["sh"]), dim=1),
            sh_degree=min(max_sh, int(sh_ramp * progress)),
            packed=False,
            absgrad=gather,
            viewmats=view["pose"],
            Ks=view["K"],
            width=w,
            height=h,
            near_plane=0.05,
            far_plane=100.0,
            render_mode="RGB+ED",
        )
        alpha = alpha[0, :, :, 0]
        rgb_target = view["rgb"].float() / 255.0
        pred_rgb = predicted[0, :, :, :3]
        # Alternate the composite background to distinguish opacity from dark paint.
        background = float(index % 2)
        pred_rgb = pred_rgb + (1 - alpha[:, :, None]) * background
        target = torch.where(view["mask"][:, :, None], rgb_target, background)
        interior, exterior = view["inside"], view["outside"]
        color = (pred_rgb - target).abs().mean(dim=2)
        photo = (color * interior).sum() / interior.sum().clamp_min(1)
        fg = ((1 - alpha) * interior).sum() / interior.sum().clamp_min(1)
        bg = (alpha * exterior).sum() / exterior.sum().clamp_min(1)
        valid = view["depth_valid"] & (alpha.detach() > 0.15)
        delta = (predicted[0, :, :, 3] - view["depth"]).abs()
        # Sensor depth on glossy glass can be an unrelated return. Limit its influence.
        depth = (delta.clamp_max(0.5) * valid).sum() / valid.sum().clamp_min(1)
        boundary = view["boundary"]
        edge = (
            (alpha - view["mask"].float()).abs() * boundary
        ).sum() / boundary.sum().clamp_min(1)
        shape_loss = 0.4 * (fg + bg) + 0.2 * edge
        structure = patch_dissimilarity(pred_rgb, target, interior)
        loss = 0.85 * photo + 0.15 * structure + 0.65 * shape_loss + 0.15 * depth
        if recipe != "baseline":
            loss = loss + 2.0 * foreground_error(
                predicted[0, :, :, :3], alpha, rgb_target,
                view.get("color_mask", view["mask"]),
            )
        if "outside_weight" in view:
            loss = loss + silhouette_error(alpha, view)
        if "full_far" in view and index % 8 == 0:
            # Keep the original full image and optics. Only opacity is needed for
            # this auxiliary render, including splats that miss the training crop.
            full_h, full_w = view["full_far"].shape
            _, full_alpha, _ = rasterization(
                means=params["xyz"],
                quats=F.normalize(params["quat"], dim=1),
                scales=params["scale"].exp(),
                opacities=params["alpha"].sigmoid(),
                colors=alpha.new_zeros((len(params["xyz"]), 1)),
                packed=False,
                viewmats=view["pose"],
                Ks=view["full_K"],
                width=full_w,
                height=full_h,
                near_plane=0.05,
                far_plane=100.0,
            )
            opacity = full_alpha[0, :, :, 0]
            loss = (
                loss
                + ((opacity + opacity.square()) * view["full_far"]).sum()
                / view["foreground_area"]
            )
        rim = view.get("observed_rim")
        if rim is not None:
            # Real image boundaries constrain support where depth returns are sparse.
            edge_mse = (predicted[0, :, :, :3] - rgb_target).square().mean(2)
            edge_error = 0.75 * edge_mse + 0.22 * (1 - alpha).square()
            loss += (edge_error * rim).sum() / rim.sum().clamp_min(1)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            params["scale"].clamp_(math.log(0.001), math.log(max_scale))
            if gather:
                projected_gradient = render_info["means2d"].absgrad[0]
                priority += projected_gradient.norm(dim=1) * max(w, h)
                if (index + 1) % (8 * len(views)) == 0:
                    if support is not None:
                        support.refresh(params, optimizer, priority)
                    redistribute(params, optimizer, priority)
            aggregate += torch.stack([loss, photo, shape_loss, depth]).detach()
        if (index + 1) % 200 == 0 or index + 1 == steps:
            count = index + 1 - (history[-1]["step"] if history else 0)
            values = (aggregate / count).tolist()
            if not np.isfinite(values).all():
                raise ValueError(f"Non-finite objective at step {index + 1}")
            record = dict(
                step=index + 1,
                seconds=round(time.monotonic() - started, 2),
                **dict(
                    zip(
                        ("loss", "foreground_l1", "silhouette_l1", "depth_l1_m_capped"),
                        values,
                    )
                ),
            )
            history.append(record)
            print(json.dumps(record), flush=True)
            aggregate.zero_()
    polish = (
        polish_appearance(params, views, device, rng)
        if recipe == "appearance"
        else None
    )
    return params, history, polish, support.history if support is not None else None


@torch.no_grad()
def visible_model_geometry(capture, args):
    """Measure the saved Gaussians' visible surfaces in the metric object frame."""
    angles = np.array(
        [
            np.arctan2(v.camera_to_asset[0, 3], v.camera_to_asset[1, 3])
            for v in capture.views
        ]
    )
    indices = sorted(
        set(
            int(np.argmin(abs(np.angle(np.exp(1j * (angles - az))))))
            for az in np.arange(24) * (2 * np.pi / 24)
        )
    )
    tensor = args["means"].new_tensor
    clouds = []
    for i in indices:
        view = capture.views[i]
        h, w = view.mask.shape
        depth, alpha, _ = rasterization(
            **args,
            viewmats=tensor(np.linalg.inv(view.camera_to_asset)[None]),
            Ks=tensor(view.intrinsic[None]),
            width=w,
            height=h,
            render_mode="ED",
        )
        depth = depth[0, ::3, ::3, 0].cpu().numpy()
        y, x = np.where((alpha[0, ::3, ::3, 0].cpu().numpy() >= 0.5) & (depth > 0.01))
        if len(x):
            offset = capture.evidence.get("pixel_center_offset", 0.0)
            pixels = np.stack((3 * x + offset, 3 * y + offset, np.ones_like(x)), axis=1)
            camera = (pixels @ np.linalg.inv(view.intrinsic).T) * depth[y, x, None]
            clouds.append(
                camera @ view.camera_to_asset[:3, :3].T + view.camera_to_asset[:3, 3]
            )
    if not clouds:
        raise ValueError("Empty reconstructed surface in all training views")
    # Include low surfaces such as implements, wheels and feet when measuring
    # these objects. Require support from more than one training camera.
    full_height = capture.evidence.get("family") in {
        "pedestrian", "two_wheels"
    } or capture.evidence.get("body_group") in {
        "forklift",
        "loader",
        "road_roller",
        "cart",
        "three_wheeler",
    }
    if full_height:
        voxel_m = 0.015
        observed = [
            np.unique(np.floor(points / voxel_m).astype(np.int32), axis=0)
            for points in clouds
        ]
        cells, n_views = np.unique(np.vstack(observed), axis=0, return_counts=True)
        surface = (cells[n_views >= 2] + 0.5) * voxel_m
        if len(surface) < 100:
            raise ValueError(
                "Insufficient multiview support for measured model dimensions"
            )
        bounds = np.quantile(surface, [0.001, 0.999], axis=0)
        method = "0.1/99.9% XYZ quantiles of 15mm rendered depth voxels seen by at least two training cameras"
    else:
        bounds = visible_bounds(np.concatenate(clouds))
        method = "0.5/99.5% rendered depth quantiles, measuring XY over the body above the lowest 13% of height"
    return dict(
        dimensions_wlh_m=(bounds[1] - bounds[0]).tolist(),
        center_native=bounds.mean(0).tolist(),
        minimum_native=bounds[0].tolist(),
        maximum_native=bounds[1].tolist(),
        method=method,
        training_frames=[capture.views[i].frame_id for i in indices],
    )


@torch.no_grad()
def review_training(capture, args, output):
    from ..evaluation.compare import frame_metrics

    angles = np.array(
        [
            np.arctan2(v.camera_to_asset[0, 3], v.camera_to_asset[1, 3])
            for v in capture.views
        ]
    )
    # In different passes the phone may crop the nose or tail at the same
    # azimuth. Prefer an intact training silhouette within its own quadrant.
    cropped = np.array(
        [
            v.mask[0].any()
            or v.mask[-1].any()
            or v.mask[:, 0].any()
            or v.mask[:, -1].any()
            for v in capture.views
        ]
    )
    picked = set()
    for target in np.radians([0, 90, 180, 270]):
        gap = np.abs(np.angle(np.exp(1j * (angles - target))))
        full = (~cropped) & (gap <= np.pi / 4)
        index = np.argmin(np.where(full, gap, np.inf)) if full.any() else np.argmin(gap)
        picked.add(int(index))
    rows, report = [], []
    for index in sorted(picked):
        view = capture.views[index]
        h, w = view.mask.shape
        tensor = args["means"].new_tensor
        rendered, opacity, _ = rasterization(
            **args,
            viewmats=tensor(np.linalg.inv(view.camera_to_asset)[None]),
            Ks=tensor(view.intrinsic[None]),
            width=w,
            height=h,
            render_mode="RGB+ED",
        )
        alpha = opacity[0, :, :, 0].cpu().numpy()
        prediction = rendered[0].cpu().numpy()
        black_rgb = np.clip(prediction[:, :, :3], 0.0, 1.0)
        rgb = np.clip(black_rgb + 0.5 * (1 - alpha[:, :, None]), 0.0, 1.0)
        target = np.where(view.mask[:, :, None], view.rgb / 255.0, 0.5)
        mask = alpha >= 0.5
        union = mask | view.mask
        metrics = frame_metrics(view, black_rgb, alpha, prediction[:, :, 3])
        report.append(
            dict(
                frame=view.frame_id,
                mask_source=view.mask_source,
                foreground_psnr_db=metrics["foreground_psnr_db"],
                iou=metrics["iou"],
                median_depth_error_m=metrics["depth_median_abs_m"],
            )
        )
        left = view.rgb.copy()
        cv2.drawContours(
            left,
            cv2.findContours(
                view.mask.astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )[0],
            -1,
            (30, 240, 80),
            1,
        )
        cv2.drawContours(
            left,
            cv2.findContours(
                mask.astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )[0],
            -1,
            (250, 90, 30),
            1,
        )
        canvases = [left, (target * 255).astype(np.uint8), (rgb * 255).astype(np.uint8)]
        y, x = np.where(union)
        pad = 12
        crop = np.s_[
            max(y.min() - pad, 0) : min(y.max() + pad + 1, h),
            max(x.min() - pad, 0) : min(x.max() + pad + 1, w),
        ]
        crop_h, crop_w = left[crop].shape[:2]
        preview_size = (520, max(1, round(520 * crop_h / crop_w)))
        panel = np.concatenate(
            [
                cv2.resize(im[crop], preview_size, interpolation=cv2.INTER_AREA)
                for im in canvases
            ],
            axis=1,
        )
        bar = np.full((32, panel.shape[1], 3), 32, np.uint8)
        for column, label in enumerate(
            (
                f"train {view.frame_id}  source green / render orange",
                "observed foreground",
                "direct RGB-D Gaussian rendering",
            )
        ):
            cv2.putText(
                bar,
                label,
                (520 * column + 10, 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.54,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
        rows.extend((bar, panel))
    image = cv2.cvtColor(np.concatenate(rows), cv2.COLOR_RGB2BGR)
    if not cv2.imwrite(
        str(output / "training_views.jpg"), image, [cv2.IMWRITE_JPEG_QUALITY, 90]
    ):
        raise OSError("Cannot save training-view review")
    return report


def prepared_digest(prepared):
    return sha256((Path(prepared) / "capture.json").read_bytes()).hexdigest()


def prepared_body_group(evidence):
    group = evidence["body_group"]
    if group == "truck" and evidence.get("family") == "truck":
        return body_group(evidence.get("annotation") or {}, family="truck")
    return group


def train(prepared, output, device, budget=None, recipe="baseline"):
    from .data import load_capture

    if recipe not in RECIPES:
        raise ValueError(f"Unknown training recipe {recipe!r}")
    device = torch.device(device)
    if device.type != "cuda" or device.index is None:
        raise ValueError("Select an explicit CUDA device")
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Expected an empty direct model directory: {output}")
    with torch.cuda.device(device):
        start = time.monotonic()
        expected_digest = prepared_digest(prepared)
        capture = load_capture(prepared, split="train")
        if expected_digest != prepared_digest(prepared):
            raise ValueError(f"Prepared manifest changed while loading {prepared}")
        dims = np.asarray(capture.dimensions_wlh_m, dtype=float)
        if dims.shape != (3,) or not np.isfinite(dims).all() or dims.min() <= 0:
            raise ValueError("Missing positive metric vehicle dimensions")
        family = capture.evidence["family"]
        if family not in (None, "car", "truck", "bus", "two_wheels", "pedestrian"):
            raise ValueError(
                f"Unsupported asset family {family!r}; use null for an unmapped type"
            )
        limit = 30000 if family == "two_wheels" else 100000
        if budget is None:
            budget = min(surface_budget(dims), limit)
        if type(budget) is not int or not 1000 <= budget <= limit:
            raise ValueError(f"Vehicle budget must be an integer in [1000, {limit}]")
        steps = max(3600, 96 * len(capture.views))
        torch.cuda.reset_peak_memory_stats(device)
        fitting_capture = capture
        alignment = None
        extra_depth = None
        surface_evidence = None
        if recipe == "human_surface":
            from .human_surface import surface_supervision

            fitting_capture, surface_evidence = surface_supervision(capture, device)
        if recipe == "intermediate_depth":
            from .intermediate_depth import add_intermediate_depth

            fitting_capture, extra_depth = add_intermediate_depth(capture)
        if recipe == "aligned":
            from .alignment import align_training

            aligned_views, alignment = align_training(capture.views)
            fitting_capture = replace(capture, views=tuple(aligned_views))
        params, history, polish, redistributed = optimize(
            fitting_capture, budget, device, steps, recipe
        )
        if polish:
            steps += polish["steps"]
        n = len(params["xyz"])

        def cpu(tensor):
            return tensor.detach().cpu().contiguous()

        with torch.no_grad():
            weights = (
                3,
                cpu(params["xyz"]),
                cpu(params["dc"]),
                cpu(params["sh"]),
                torch.zeros(n, 20),
                cpu(params["scale"]),
                cpu(F.normalize(params["quat"], dim=1)),
                cpu(params["alpha"][:, None]),
                None,
            )
        output.mkdir(parents=True, exist_ok=True)
        torch.save((weights, steps), output / "gs.pth")
        metadata = dict(
            capture_key=capture.evidence["capture_key"],
            family=family,
            body_group=prepared_body_group(capture.evidence),
            source_vehicle_type=(capture.evidence.get("annotation") or {}).get(
                "vehicle_type"
            ),
            eligible=False,
            checkpoint="gs.pth",
            gaussians=n,
            budget=budget,
            sh_degree=3,
            sh_coordinate_frame="asset_native",
            native_to_me_object=np.eye(4).tolist(),
            dimensions_wlh_m=dims.tolist(),
            visible_geometry=dict(
                dimensions_wlh_m=dims.tolist(),
                method="training RGB-D foreground bounds",
            ),
            method="direct_rgbd",
            training_report="training.json",
        )
        if "source_dataset" in capture.evidence:
            metadata["source_dataset"] = capture.evidence["source_dataset"]
            metadata["coordinate_system"] = "metres; X lateral, +Y forward, +Z up"
        render_args, _, _ = model_inputs(output, metadata, device)
        metadata["visible_geometry"] = visible_model_geometry(capture, render_args)
        reviewed = review_training(capture, render_args, output)
        if prepared_digest(prepared) != expected_digest:
            raise ValueError(f"Prepared manifest changed during training: {prepared}")
        report = dict(
            capture_key=capture.evidence["capture_key"],
            prepared_manifest_sha256=expected_digest,
            method=metadata["method"],
            recipe=recipe,
            steps=steps,
            training_frames=[v.frame_id for v in capture.views],
            initialization_points=len(fitting_capture.xyz),
            gaussians=n,
            budget=budget,
            seed=20261203,
            seconds=round(time.monotonic() - start, 3),
            gpu=torch.cuda.get_device_name(device),
            peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(device),
            history=history,
            training_review=reviewed,
        )
        if polish:
            report["appearance_refinement"] = polish
        if redistributed is not None:
            report["residual_support"] = redistributed
        if extra_depth is not None:
            report["intermediate_depth"] = extra_depth
        if surface_evidence is not None:
            report["human_surface"] = surface_evidence
        for name, doc in (("asset.json", metadata), ("training.json", report)):
            (output / name).write_text(
                json.dumps(doc, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
            )
        if alignment is not None:
            (output / "training_alignment.json").write_text(
                json.dumps(alignment, indent=2, allow_nan=False) + "\n"
            )


def train_candidate(
    prepared,
    device,
    budget=None,
    recipe="baseline",
    *,
    references=None,
    verified=None,
    expected_binding=None,
):
    from ..workspace import (
        CARD,
        MODEL,
        PENDING,
        bound_input,
        digest,
        next_round,
        read,
        update_index,
        vehicle_lock,
        write_json,
    )

    prepared = Path(prepared).resolve()
    car = next((p for p in prepared.parents if (p / CARD).is_file()), None)
    if car is None:
        raise ValueError(f"3DRealCar 训练输入须位于登记的车辆目录：{prepared}")
    with vehicle_lock(car):
        if expected_binding is not None:
            prepared = bound_input(car, expected_binding)
        capture = read(prepared / "capture.json")
        key = capture["capture_key"]
        if read(car / CARD)["capture_key"] != key:
            raise ValueError(f"训练资料与车目录的采集键不符：{key}")
        binding = prepared_digest(prepared)
        limit = (
            budget
            if budget is not None
            else surface_budget(capture["dimensions_wlh_m"])
        )
        outputs = sorted((car / PENDING).glob("*/" + MODEL))
        if references is not None:
            # Only batch jobs request reuse of frozen weights. A single refit trains anew.
            outputs.extend((car / MODEL, *references))
        reuse = None
        for model in outputs:
            if not (model / "training.json").is_file():
                continue
            fit = read(model / "training.json")
            if fit.get("recipe", "baseline") != recipe or fit["budget"] != limit:
                continue
            source = fit.get("prepared_manifest_sha256")
            if (
                source is None
                and verified
                and digest(model / "training.json")
                == verified["training_report_sha256"]
            ):
                source = verified["prepared_manifest_sha256"]
            if source != binding:
                continue
            asset = read(model / "asset.json")
            if (
                asset["capture_key"] != key
                or fit["capture_key"] != key
                or asset.get("checkpoint") != "gs.pth"
                or asset["family"] != capture["family"]
                or asset.get("body_group", capture["body_group"])
                not in (capture["body_group"], prepared_body_group(capture))
                or asset["budget"] != limit
                or fit["gaussians"] != asset["gaussians"]
                or fit["training_frames"] != [v["frame_id"] for v in capture["train"]]
            ):
                raise ValueError(f"已有权重与本车准备资料不符：{model}")
            model_inputs(model, asset, "cpu")
            if model.parent.parent == car / PENDING:
                update_index(car.parent)
                return model.parent
            reuse = model
            break
        owner = prepared.parent
        run = (
            owner
            if owner.parent == car / PENDING and not (owner / MODEL).exists()
            else next_round(car, recipe)
        )
        run.mkdir(parents=True, exist_ok=True)
        with (
            (run / "训练.log").open("a") as log,
            TemporaryDirectory(prefix=".拟合-", dir=run) as temp,
        ):
            model = Path(temp)
            if reuse is None:
                with redirect_stdout(log):
                    train(prepared, model, device, budget, recipe)
            else:
                shutil.copytree(reuse, model, dirs_exist_ok=True)
                print(f"复用已核对的权重 {reuse}", file=log)
                if "prepared_manifest_sha256" not in fit:
                    write_json(
                        model / "training.json",
                        {**fit, "prepared_manifest_sha256": binding},
                    )
            fit = read(model / "training.json")
            if (
                fit["prepared_manifest_sha256"] != binding
                or prepared_digest(prepared) != binding
            ):
                raise ValueError(
                    f"Prepared manifest changed before publishing the candidate: {key}"
                )
            model.rename(run / MODEL)
    update_index(car.parent)
    return run


def train_batch(manifest, groups, device, recipe="baseline", output_root=None):
    from ..workspace import INPUT, bound_input, read, source_parts, vehicle

    manifest = Path(manifest).resolve()
    root = Path(output_root or manifest.parent).resolve()
    rows = read(manifest)["cases"]
    known = set()
    keys = set()
    for row in rows:
        group, key = row["body_group"], row["capture_key"]
        source_parts(key)
        if group in known:
            raise ValueError(f"Repeated body group: {group}")
        if key in keys:
            raise ValueError(f"Invalid or repeated capture key: {key}")
        known.add(group)
        keys.add(key)
    if set(groups or ()) - known:
        raise ValueError(f"Unknown groups: {sorted(set(groups) - known)}")
    for row in rows:
        if groups and row["body_group"] not in groups:
            continue
        key = row["capture_key"]
        car = vehicle(root, key)
        prepared = (
            (root / row["prepared"]).resolve() if row.get("prepared") else car / INPUT
        )
        if not prepared.is_relative_to(car):
            raise ValueError(f"训练资料须归属本车：{key}")
        if row.get("prepared_manifest_sha256"):
            prepared = bound_input(car, row["prepared_manifest_sha256"])
        capture = read(prepared / "capture.json")
        if (
            capture["capture_key"] != key
            or capture["family"] != row["family"]
            or row["body_group"]
            not in (capture["body_group"], prepared_body_group(capture))
            or (
                "holdout" in row
                and row["holdout"] != [v["frame_id"] for v in capture["holdout"]]
            )
        ):
            raise ValueError(f"Prepared {key} and manifest disagree")
        refs = []
        binding = row.get("prepared_manifest_sha256") or prepared_digest(prepared)
        for name in ("candidate", "baseline"):
            if not row.get(name):
                continue
            checkpoint = (root / row[name]).resolve()
            if not checkpoint.is_relative_to(car) or checkpoint.name != "gs.pth":
                raise ValueError(f"候选权重须归属本车：{key}")
            if not checkpoint.is_file():
                raise FileNotFoundError(checkpoint)
            fit = read(checkpoint.parent / "training.json")
            if fit.get("prepared_manifest_sha256", binding) != binding:
                raise ValueError(
                    f"Existing direct model disagrees with manifest: {key}"
                )
            refs.append(checkpoint.parent)
        print(
            train_candidate(
                prepared,
                device,
                row.get("budget"),
                recipe,
                references=refs,
                verified=row.get("verified_baseline"),
                expected_binding=binding,
            ),
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prepared", type=Path, nargs="?")
    parser.add_argument("--output", type=Path, help="独立骑手或行人资产的权重目录")
    parser.add_argument("--output-root", type=Path, help="批量清单所用的逐车工作根")
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--budget", type=int)
    parser.add_argument(
        "--recipe",
        choices=RECIPES,
        default="baseline",
        help="Training objective for an independent single-capture fit",
    )
    parser.add_argument(
        "--manifest", type=Path, help="Representative cases and per-case point budgets"
    )
    parser.add_argument(
        "--groups", nargs="+", help="Only train these body groups from the manifest"
    )
    args = parser.parse_args()
    device = f"cuda:{args.gpu}"
    if args.manifest:
        if args.prepared or args.output or args.budget is not None:
            parser.error(
                "--manifest uses the prepared data, output and budget for each case"
            )
        train_batch(args.manifest, args.groups, device, args.recipe, args.output_root)
    else:
        if not args.prepared or args.groups or args.output_root:
            parser.error("提供单车训练输入目录，或用 --manifest 进行批量训练")
        capture = json.loads((args.prepared / "capture.json").read_text())
        if capture.get("source_dataset", "3DRealCar") == "3DRealCar":
            if args.output:
                parser.error("3DRealCar 的候选自动写入同车待复核目录")
            print(train_candidate(args.prepared, device, args.budget, args.recipe))
        else:
            if not args.output:
                parser.error("骑手或行人训练须指定 --output")
            train(args.prepared, args.output, device, args.budget, args.recipe)


if __name__ == "__main__":
    main()
