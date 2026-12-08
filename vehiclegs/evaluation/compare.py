"""单车实拍验收。配准只读取训练视角，两份 HUGSIM 权重共用同一米制刚体变换。"""

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation
import torch
from gsplat.rendering import rasterization

from ..assets import model_inputs
from ..library import write_json


LIMITS = {
    "iou_min": 0.90,
    "foreground_psnr_db_min": 23.0,
    "depth_median_abs_m_max": 0.10,
}
MODEL_TITLES = {
    "hugsim_full": "HUGSIM original",
    "hugsim_compact": "HUGSIM compact",
    "direct": "VehicleGS direct RGB-D",
    "direct_calibrated": "VehicleGS calibrated camera",
}
MANUAL_SOURCES = {
    "official_parts": "official part mask",
    "supplementary_silhouette": "supplementary silhouette",
}
EXTERNAL_SOURCES = {
    "source_dataset_mask": "source dataset mask",
    "source_mesh_silhouette": "source mesh silhouette",
}
AUTOMATIC_SOURCES = {
    "automatic_silhouette": "automatic outline (diagnostic)",
    "unavailable": "no reference outline",
}


def source_gaussians(path, expected_points, device):
    """完整 HUGSIM 原模型允许超过发布模型的点数上限。"""
    fields, _ = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    n = expected_points
    shapes = [(n, 3), (n, 1, 3), (n, 15, 3), (n, 20), (n, 3), (n, 4), (n, 1)]
    if (
        len(fields) != 9
        or fields[0] != 3
        or any(
            tensor.shape != shape or not torch.isfinite(tensor).all()
            for tensor, shape in zip(fields[1:8], shapes)
        )
        or (fields[6].norm(dim=1) < 1e-8).any()
    ):
        raise ValueError(f"Invalid original HUGSIM model: {path}")
    return dict(
        means=fields[1].to(device),
        quats=torch.nn.functional.normalize(fields[6].to(device), dim=1),
        scales=fields[5].to(device).exp(),
        opacities=fields[7].to(device).flatten().sigmoid(),
        colors=torch.cat(fields[2:4], dim=1).to(device),
        sh_degree=3,
        packed=False,
        near_plane=0.01,
        far_plane=1000.0,
    )


@torch.no_grad()
def render(model, viewmats, intrinsics, width, height):
    tensor = model["means"].new_tensor
    channels, alpha, _ = rasterization(
        **model,
        viewmats=tensor(np.stack(viewmats)),
        Ks=tensor(np.stack(intrinsics)),
        render_mode="RGB+ED",
        width=width,
        height=height,
    )
    # RGB is premultiplied against black. ED is expected camera-axis depth in metres.
    return channels[..., :3].clamp(0, 1), alpha[..., 0], channels[..., 3]


def orbit_sample(prepared, rows):
    from ..reconstruction.data import load_view

    centers = []
    for row in rows:
        with np.load(
            prepared / "views" / (row["frame_id"] + ".npz"), allow_pickle=False
        ) as data:
            centers.append(data["camera_to_asset"][:3, 3])
    centers = np.stack(centers)
    angles = np.arctan2(centers[:, 0], centers[:, 1])
    selected = []
    for az in np.linspace(-np.pi, np.pi, 12, endpoint=False):
        index = int(np.argmin(np.abs(np.angle(np.exp(1j * (angles - az))))))
        if index not in selected:
            selected.append(index)
    if len(selected) < 4:
        raise ValueError("Too few independent training directions to register HUGSIM")
    return [load_view(prepared, rows[index]) for index in selected]


def alignment_evidence(views, model):
    tensor = model["means"].new_tensor
    sample = []
    for view in views:
        h, w = view.mask.shape
        size = (round(w * 192 / max(w, h)), round(h * 192 / max(w, h)))
        mask = cv2.resize(
            view.mask.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST
        ).astype(bool)
        k = view.intrinsic.copy()
        k[:2] *= np.asarray(size)[:, None] / [[w], [h]]
        sample.append(
            dict(
                id=view.frame_id,
                view=np.linalg.inv(view.camera_to_asset),
                k=k,
                size=size,
                rgb=tensor(cv2.resize(view.rgb, size, interpolation=cv2.INTER_AREA))
                / 255,
                mask=tensor(mask).bool(),
                depth=tensor(
                    cv2.resize(view.depth_m, size, interpolation=cv2.INTER_NEAREST)
                ),
            )
        )
    return sample


@torch.no_grad()
def alignment_loss(model, observations, native_to_capture, residuals=None):
    """Joint multi-view silhouette, black-canvas RGB and clipped metric depth residual."""
    values = []
    for start in range(0, len(observations), 2):
        batch = observations[start : start + 2]
        if any(v["size"] != batch[0]["size"] for v in batch):
            raise ValueError("Mixed training view dimensions in HUGSIM registration")
        rgb, alpha, depth = render(
            model,
            [v["view"] @ native_to_capture for v in batch],
            [v["k"] for v in batch],
            *batch[0]["size"],
        )
        for index, obs in enumerate(batch):
            fg = obs["mask"]
            if not fg.any():
                raise ValueError(f"Empty training foreground: {obs['id']}")
            a = alpha[index]
            iou = (a * fg).sum() / (a + fg * (1 - a)).sum().clamp_min(1)
            photo = (rgb[index][fg] - obs["rgb"][fg]).abs().mean()
            valid = fg & (obs["depth"] > 0)
            # Give a missing prediction the same penalty as a half-metre depth error.
            diff = (depth[index] - obs["depth"]).abs().clamp(max=0.5)
            diff = torch.where(a >= 0.5, diff, 0.5)
            geom = diff[valid].mean() if valid.any() else a.new_tensor(0.0)
            values.append(1 - iou + photo * 0.5 + geom)
            if residuals is not None:
                rendered = a >= 0.5
                support = (
                    valid & rendered & torch.isfinite(depth[index]) & (depth[index] > 0)
                )
                residuals[obs["id"]] = {
                    "silhouette_iou": float(
                        (rendered & fg).sum() / (rendered | fg).sum()
                    ),
                    "rgb_l1_on_foreground": float(photo),
                    "depth_median_abs_m": float(
                        (depth[index] - obs["depth"]).abs()[support].median()
                    )
                    if support.any()
                    else None,
                    "depth_coverage_of_trusted": float(support.sum() / valid.sum())
                    if valid.any()
                    else None,
                }
    return float(torch.stack(values).mean())


def register(model, catalog_transform, views):
    """Fit one six-degree-of-freedom transform with metric scale fixed to one."""
    obs = alignment_evidence(views, model)

    def matrix(parameters):
        rigid = np.eye(4)
        rigid[:3, :3] = Rotation.from_euler(
            "xyz", parameters[:3], degrees=True
        ).as_matrix()
        rigid[:3, 3] = parameters[3:]
        return rigid @ catalog_transform

    # Test the two longitudinal polarities using the same training observations.
    starts = [np.zeros(6), np.array([0.0, 0.0, 180.0, 0.0, 0.0, 0.0])]
    initial = [alignment_loss(model, obs, matrix(p)) for p in starts]
    best = int(np.argmin(initial))
    p, loss = starts[best], initial[best]
    # Pattern search makes both the silhouette and the robust metric depth objective usable.
    # Degrees for the first three axes, metres for the three translations.
    for angle, step in ((5.0, 0.10), (2.0, 0.04), (1.0, 0.02), (0.5, 0.01)):
        for _ in range(3):
            previous = loss
            for axis in (3, 4, 5, 2, 0, 1):
                candidates = [p.copy(), p.copy()]
                delta = angle if axis < 3 else step
                candidates[0][axis] -= delta
                candidates[1][axis] += delta
                costs = [alignment_loss(model, obs, matrix(c)) for c in candidates]
                k = int(np.argmin(costs))
                if costs[k] + 1e-6 < loss:
                    p, loss = candidates[k], costs[k]
            if loss >= previous - 1e-6:
                break

    residuals = {}
    alignment_loss(model, obs, matrix(p), residuals)
    return dict(
        per_training_view=residuals,
        method="training RGB, silhouette and measured axial depth; shared metric 6DOF rigid fit",
        scale=1.0,
        training_frames=[v["id"] for v in obs],
        render_long_edge_px=192,
        initial_training_objective={"heading_0": initial[0], "heading_180": initial[1]},
        final_training_objective=loss,
        correction_xyz_euler_degrees=p[:3].tolist(),
        correction_translation_m=p[3:].tolist(),
        catalog_native_to_me=catalog_transform.tolist(),
        hugsim_native_to_capture_asset=matrix(p).tolist(),
    )


def frame_metrics(view, pred_rgb, pred_alpha, pred_depth):
    fg = view.mask.astype(bool)
    if (
        not fg.any()
        or not np.isfinite(pred_rgb).all()
        or not np.isfinite(pred_alpha).all()
    ):
        raise ValueError(
            f"Invalid evaluation foreground or rendered values: {view.frame_id}"
        )
    predicted = pred_alpha >= 0.5
    iou = np.count_nonzero(fg & predicted) / np.count_nonzero(fg | predicted)
    # Uncovered annotated pixels count as black. The metric includes every annotated pixel.
    colors = np.where(predicted[..., None], pred_rgb, 0)
    error = np.square(colors - view.rgb.astype(np.float32) / 255).sum(
        axis=2, dtype=np.float64
    )
    # The masks partition the same reference foreground as the published PSNR.
    # A crop boundary is not necessarily a silhouette boundary.
    distance = cv2.distanceTransform(
        fg.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE
    )
    covered = fg & predicted
    spill = predicted & ~fg
    exterior_distance = cv2.distanceTransform(
        (~fg).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE
    )
    far = exterior_distance > 5
    far_alpha = float(pred_alpha[far].sum(dtype=np.float64))
    inner_band = fg & (distance <= 5)
    band_missed = int((inner_band & ~predicted).sum())
    regions = dict(
        missed=fg & ~predicted,
        boundary=covered & (distance <= 5),
        interior=covered & (distance > 5),
    )
    total_error = float(error[fg].sum())
    decomposition = {}
    for name, region in regions.items():
        sse = float(error[region].sum())
        count = int(region.sum())
        decomposition[name] = dict(
            pixels=count,
            rgb_sse=sse,
            error_fraction=(sse / total_error if total_error else 0.0),
            channel_mse=(sse / (3 * count) if count else None),
        )
    mse = total_error / (3 * int(fg.sum()))
    # Exact identity exceeds the ceiling of 120 dB and is reported at that reproducible ceiling.
    psnr = float(-10 * np.log10(max(mse, 1e-12)))
    trusted = fg & np.isfinite(view.depth_m) & (view.depth_m > 0)
    valid = trusted & predicted & np.isfinite(pred_depth) & (pred_depth > 0)
    count, total = int(valid.sum()), int(trusted.sum())
    depth = (
        float(np.median(np.abs(pred_depth[valid] - view.depth_m[valid])))
        if count
        else None
    )
    passed = (
        iou >= LIMITS["iou_min"]
        and psnr >= LIMITS["foreground_psnr_db_min"]
        and depth is not None
        and depth <= LIMITS["depth_median_abs_m_max"]
    )
    return dict(
        iou=iou,
        foreground_psnr_db=psnr,
        foreground_error=decomposition,
        foreground_coverage=float(covered.sum() / fg.sum()),
        depth_median_abs_m=depth,
        passed=passed,
        foreground_pixels=int(fg.sum()),
        missed_foreground_pixels=int(np.count_nonzero(fg & ~predicted)),
        missed_foreground_fraction=float(np.count_nonzero(fg & ~predicted) / fg.sum()),
        thin_boundary_missed_pixels=band_missed,
        thin_boundary_missed_fraction=(
            band_missed / int(inner_band.sum()) if inner_band.any() else None
        ),
        exterior_visible_pixels=int(spill.sum()),
        exterior_visible_per_foreground=float(spill.sum() / fg.sum()),
        far_exterior_visible_pixels=int(np.count_nonzero(far & predicted)),
        far_exterior_alpha_mass=far_alpha,
        far_exterior_alpha_per_foreground=far_alpha / float(fg.sum()),
        trusted_depth_pixels=total,
        compared_depth_pixels=count,
        trusted_depth_fraction_of_foreground=total / int(fg.sum()),
        depth_coverage_of_trusted=count / total if total else None,
    )


def panel_image(view, rgb, alpha):
    """Show models on the same neutral background with the ground-truth reference nearby."""
    mask = view.mask.astype(bool)
    y, x = np.nonzero(mask)
    h, w = mask.shape
    # Keep the same crop for every prediction, including overdraw outside the silhouette.
    ys, xs = slice(None), slice(None)
    if len(x):
        margin = int(max(x.max() - x.min(), y.max() - y.min()) * 0.12) + 6
        ys = slice(max(0, y.min() - margin), min(h, y.max() + margin + 1))
        xs = slice(max(0, x.min() - margin), min(w, x.max() + margin + 1))
    if alpha is None:
        image = view.rgb.copy()
        contours = cv2.findContours(
            mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )[0]
        cv2.drawContours(image, contours, -1, (50, 225, 196), 1, cv2.LINE_AA)
    else:
        image = np.clip((rgb + (1 - alpha[..., None]) * 0.36) * 255, 0, 255).astype(
            np.uint8
        )
    image = Image.fromarray(image[ys, xs]).convert("RGB")
    image.thumbnail((352, 258), Image.Resampling.LANCZOS)
    return image


def save_panel(output, rows, names):
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 15)
    cell_w, cell_h = 368, 306
    canvas = Image.new(
        "RGB", (cell_w * (len(names) + 1), 46 + cell_h * len(rows)), "#ebedf0"
    )
    draw = ImageDraw.Draw(canvas)
    sources = MANUAL_SOURCES | EXTERNAL_SOURCES | AUTOMATIC_SOURCES
    reference = (
        "Reference rendering"
        if all(r[3] == "source_mesh_silhouette" for r in rows)
        else "Held-out photograph"
    )
    for col, name in enumerate([reference] + [MODEL_TITLES[key] for key in names]):
        draw.text((col * cell_w + 9, 12), name, fill="#183449", font=font)
    for i, (frame_id, images, metrics, mask_source) in enumerate(rows):
        top = 46 + cell_h * i
        for j, image in enumerate(images):
            left = cell_w * j
            canvas.paste(
                image,
                (left + (cell_w - image.width) // 2, top + (258 - image.height) // 2),
            )
            if j == 0:
                caption = f"Frame {frame_id} | {sources[mask_source]}"
            else:
                row = metrics[names[j - 1]]
                if row["iou"] is None:
                    caption = "Reference unavailable"
                else:
                    depth = row["depth_median_abs_m"]
                    depth_text = "n/a" if depth is None else f"{depth * 100:.1f} cm"
                    caption = f"IoU {row['iou']:.3f}   PSNR {row['foreground_psnr_db']:.2f} dB   depth {depth_text}"
            draw.text((left + 9, top + 267), caption, fill="#183449", font=font)
    canvas.save(output, quality=94, subsampling=0)


def same_vehicle(capture_key, library):
    # Source names can be repeated between ZIP volumes. The inventory binds a seed
    # only after checking its full capture key and that the source name is unique.
    inventory = json.loads((library / "dedup" / "inventory.json").read_text())
    aid = inventory["captures"][capture_key].get("seed_asset_id")
    if aid is None:
        return None
    catalog = json.loads((library / "catalog.json").read_text())
    (row,) = [
        r
        for r in catalog["assets"]
        if r["id"] == aid
        and r.get("source_dataset") == "3DRealCar"
        and r.get("eligible") is True
    ]
    if row["source_id"] != capture_key.split("/", 1)[1]:
        raise ValueError(
            f"Seed and source directory do not agree for {capture_key}: {aid}"
        )
    return row


def checked_partition(manifest, fit, *, allow_automatic=False):
    train = [r["frame_id"] for r in manifest["train"]]
    holdout = manifest["holdout"]
    ids = [r["frame_id"] for r in holdout]
    if not train or len(set(train)) != len(train) or fit["training_frames"] != train:
        raise ValueError(
            "Direct checkpoint training record differs from the capture's training partition"
        )
    if not ids or len(set(ids)) != len(ids) or set(train).intersection(ids):
        raise ValueError("Expected a disjoint and nonempty real-photo holdout")
    reserved = set(manifest.get("reserved_holdout", ()))
    excluded = set(manifest.get("split_excluded_neighbors", ()))
    if (reserved | excluded).intersection(train + ids) or reserved.intersection(
        excluded
    ):
        raise ValueError(
            "Training, scored, reserved and neighbouring frames must be disjoint"
        )
    sources = MANUAL_SOURCES
    if manifest.get("source_dataset", "3DRealCar") != "3DRealCar":
        sources = sources | EXTERNAL_SOURCES
    if allow_automatic and "automatic_selection" in manifest:
        sources = sources | AUTOMATIC_SOURCES
    if any(r["mask_source"] not in sources for r in holdout):
        raise ValueError("Holdout scoring requires independent foreground references")


def evaluate_capture(
    prepared,
    direct,
    output,
    *,
    asset_id,
    gpu,
    library=Path("/data/vehicle_assets"),
    source=Path("/data/realcar3d"),
    direct_only=False,
):
    from ..reconstruction.data import load_view

    prepared, direct, output = map(Path, (prepared, direct, output))
    device = torch.device("cuda", gpu)
    torch.cuda.set_device(device)
    torch.set_num_threads(4)
    output.mkdir(parents=True, exist_ok=True)
    capture_bytes = (prepared / "capture.json").read_bytes()
    manifest = json.loads(capture_bytes)
    prepared_digest = hashlib.sha256(capture_bytes).hexdigest()
    key = manifest["capture_key"]
    direct_row = json.loads((direct / "asset.json").read_text())
    training_bytes = (direct / direct_row["training_report"]).read_bytes()
    fit = json.loads(training_bytes)
    if fit.get("prepared_manifest_sha256", prepared_digest) != prepared_digest:
        raise ValueError("Direct training used a different prepared capture manifest")
    if (
        key.split("/", 1)[1] != asset_id
        or direct_row["capture_key"] != key
        or fit["capture_key"] != key
    ):
        raise ValueError(
            "Direct model, capture ID and training report must refer to the same capture"
        )
    checked_partition(manifest, fit, allow_automatic=direct_only)
    trained, direct_transform, _ = model_inputs(direct, direct_row, device)
    dataset = manifest.get("source_dataset", "3DRealCar")
    if dataset != direct_row.get("source_dataset", "3DRealCar"):
        raise ValueError("Capture and checkpoint have different source datasets")
    row = same_vehicle(key, library) if dataset == "3DRealCar" and not direct_only else None
    models, paths, points = {}, {}, {}
    if row:
        aid = row["id"]
        full_path = source / aid / "gs.pth"
        full = source_gaussians(full_path, row["source_gaussians"], device)
        compact, native_to_me, _ = model_inputs(library, row, device)
        training_views = orbit_sample(prepared, manifest["train"])
        registration = register(full, native_to_me, training_views)
        registration.update(asset_id=aid, capture_key=key)
        write_json(output / "registration.json", registration)
        fitted = np.asarray(registration["hugsim_native_to_capture_asset"])
        models.update(hugsim_full=(full, fitted), hugsim_compact=(compact, fitted))
        paths.update(
            hugsim_full=str(full_path), hugsim_compact=str(library / row["checkpoint"])
        )
        points.update(
            hugsim_full=row["source_gaussians"], hugsim_compact=row["gaussians"]
        )
    models["direct"] = trained, direct_transform
    paths["direct"] = str(direct / direct_row["checkpoint"])
    points["direct"] = direct_row["gaussians"]
    calibration = manifest.get("automatic_selection", {}).get("camera_registration", {})
    if calibration.get("status") == "registered":
        models["direct_calibrated"] = models["direct"]
        paths["direct_calibrated"] = paths["direct"]
        points["direct_calibrated"] = points["direct"]
    per_frame, images, labels = {}, [], {}
    for holdout_row in manifest["holdout"]:
        view = load_view(prepared, holdout_row)
        h, w = view.mask.shape
        metrics = {}
        panels = [panel_image(view, None, None)]
        for name, (model, transform) in models.items():
            camera = view.camera_to_asset
            if name == "direct_calibrated":
                with np.load(prepared / "views" / (view.frame_id + ".npz"), allow_pickle=False) as saved:
                    camera = saved["registered_camera_to_asset"]
            tensors = render(
                model,
                [np.linalg.solve(camera, transform)],
                [view.intrinsic],
                w,
                h,
            )
            rgb, alpha, depth = [out[0].cpu().numpy() for out in tensors]
            if view.mask_source == "unavailable":
                metrics[name] = dict(iou=None, foreground_psnr_db=None, depth_median_abs_m=None)
            else:
                metrics[name] = frame_metrics(view, rgb, alpha, depth)
            if view.mask_source in AUTOMATIC_SOURCES:
                metrics[name]["passed"] = None
            panels.append(panel_image(view, rgb, alpha))
        labels[view.frame_id] = view.mask_source
        per_frame[view.frame_id] = metrics
        images.append((view.frame_id, panels, metrics, view.mask_source))
    report = dict(
        asset_id=asset_id,
        capture_key=key,
        source_dataset=dataset,
        body_group=manifest.get("body_group"),
        prepared_manifest_sha256=prepared_digest,
        training_report_sha256=hashlib.sha256(training_bytes).hexdigest(),
        family=direct_row.get("family"),
        thresholds=LIMITS,
        models=paths,
        points=points,
        holdout_mask_sources=labels,
        reference_asset_id=row["id"] if row else None,
        hugsim_original_capture_training_split="unknown" if row else None,
        registration="registration.json" if row else None,
        capture_split="all evaluation frames are reserved from direct initialization, fit and registration",
        units="OpenCV camera-axis depth in metres; RGB in [0,1]; alpha >= 0.5",
        per_frame=per_frame,
        all_frames_pass={
            name: all(v[name]["passed"] for v in per_frame.values()) for name in models
        },
        comparison="comparison.jpg",
    )
    save_panel(output / report["comparison"], images, list(models))
    write_json(output / "metrics.json", report)
    return report
