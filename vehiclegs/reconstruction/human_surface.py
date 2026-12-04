"""Construct sparse-view supervision exclusively from a subject's training RGB-D cameras."""

from dataclasses import dataclass, replace

import cv2
import numpy as np
import open3d as o3d
from scipy import ndimage
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes
import torch
import torch.nn.functional as F

from ..assets import camera
from .data import TrainingView, raster_intrinsic


@dataclass
class SurfaceCamera:
    intrinsic: np.ndarray
    pose: np.ndarray
    eye: np.ndarray
    depth: np.ndarray
    depth_valid: np.ndarray
    incidence: np.ndarray
    silhouette_distance: np.ndarray
    rgb: np.ndarray
    detail: np.ndarray
    mesh_depth: np.ndarray | None = None
    mesh_gap: np.ndarray | None = None

    @classmethod
    def from_observation(cls, view, pixel_center_offset):
        valid = view.mask & np.isfinite(view.depth_m) & (view.depth_m > 0)
        if not valid.any():
            raise ValueError(f"Missing foreground depth in {view.frame_id}")
        distance, nearest = ndimage.distance_transform_edt(~valid, return_indices=True)
        depth = cv2.medianBlur(view.depth_m[tuple(nearest)].astype("f"), 5)
        mask = view.mask.astype("uint8")
        inside = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
        outside = cv2.distanceTransform(1 - mask, cv2.DIST_L2, 5)
        dy, dx = np.gradient(cv2.GaussianBlur(depth, (5, 5), 1.2))
        k = view.intrinsic.astype("f")
        k[:2, 2] -= pixel_center_offset
        incidence = (
            1 + (dx * k[0, 0] / depth) ** 2 + (dy * k[1, 1] / depth) ** 2
        ) ** -0.5
        # Extend interior foreground colour across the uncertain mask boundary.
        _, nearest = ndimage.distance_transform_edt(inside < 1.9, return_indices=True)
        rgb = view.rgb[tuple(nearest)].astype("f") / 255
        return cls(
            k,
            np.linalg.inv(view.camera_to_asset).astype("f"),
            view.camera_to_asset[:3, 3].astype("f"),
            depth,
            (distance < 6).astype("f"),
            incidence,
            np.where(mask, 0.5 - inside, outside - 0.5).astype("f"),
            rgb,
            rgb - cv2.GaussianBlur(rgb, (0, 0), 3),
        )

    def project(self, xyz):
        p = xyz @ self.pose[:3, :3].T + self.pose[:3, 3]
        uv = p[:, :2] / p[:, 2:] * self.intrinsic.diagonal()[:2] + self.intrinsic[:2, 2]
        return uv.astype("f"), p[:, 2]


def sample_pixels(image, uv):
    # OpenCV's remap limits each side of the query raster to 32766 pixels.
    count = len(uv)
    grid = np.pad(uv, ((0, -count % 256), (0, 0)), mode="edge").reshape(-1, 256, 2)
    values = cv2.remap(
        image, grid, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )
    return values.reshape((-1,) + image.shape[2:])[:count]


def fuse_surface(cameras, dimensions):
    spacing = 0.004
    axes = [
        np.arange(-v, v + spacing, spacing, dtype="f") for v in dimensions / 2 + 0.055
    ]
    volume = np.empty(tuple(map(len, axes)), "f")
    for start in range(0, len(axes[0]), 8):
        block = np.stack(
            np.meshgrid(axes[0][start : start + 8], *axes[1:], indexing="ij"), axis=-1
        )
        xyz = block.reshape(-1, 3)
        weighted, total = np.zeros((2, len(xyz)), "f")
        hull = np.full(len(xyz), -np.inf, "f")
        for cam in cameras:
            uv, z = cam.project(xyz)
            edge = sample_pixels(cam.silhouette_distance, uv)
            hull = np.maximum(hull, (edge - 1.1) * z / cam.intrinsic[0, 0])
            incidence = sample_pixels(cam.incidence, uv).clip(0.12, 1)
            delta = (sample_pixels(cam.depth, uv) - z) * incidence
            valid = (
                (edge < -0.6)
                & (delta > -0.04)
                & (sample_pixels(cam.depth_valid, uv) > 0.4)
            )
            weight = incidence**2 * valid
            weighted += np.clip(delta, -0.03, 0.03) * weight
            total += weight
        field = np.divide(
            weighted, total, out=np.full_like(total, -0.03), where=total > 0
        )
        volume[start : start + 8] = np.maximum(field, hull).reshape(block.shape[:-1])
    inside = ndimage.gaussian_filter(volume, 1) < 0.001
    inside = ndimage.binary_fill_holes(ndimage.binary_closing(inside, iterations=3))
    components, count = ndimage.label(inside)
    if not count:
        raise ValueError("Training depth and silhouettes have no common human surface")
    inside = components == 1 + np.argmax(np.bincount(components.ravel())[1:])
    signed = ndimage.distance_transform_edt(~inside) - ndimage.distance_transform_edt(
        inside
    )
    xyz, faces, _, _ = marching_cubes(
        ndimage.gaussian_filter(signed, 1.2),
        0.20,
        spacing=(spacing,) * 3,
        allow_degenerate=False,
    )
    xyz += [axis[0] for axis in axes]
    mesh = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(xyz), o3d.utility.Vector3iVector(faces.copy())
    )
    mesh.compute_vertex_normals()
    return mesh


def intersect(scene, pose, intrinsic, size):
    h, w = size
    # The prepared cameras use integer pixel centres. Open3D samples at half integers.
    k = raster_intrinsic(intrinsic)
    rays = scene.create_rays_pinhole(
        o3d.core.Tensor(k.astype("f")), o3d.core.Tensor(pose.astype("f")), w, h
    )
    result = scene.cast_rays(rays, nthreads=5)
    depth = result["t_hit"].numpy()
    mask = np.isfinite(depth)
    rays = rays.numpy()[mask]
    xyz = rays[:, :3] + rays[:, 3:] * depth[mask, None]
    return (
        mask,
        xyz,
        result["primitive_normals"].numpy()[mask],
        np.where(mask, depth, 0),
    )


def visibility(mesh, cameras):
    scene = o3d.t.geometry.RaycastingScene(nthreads=5)
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    for cam in cameras:
        mask, _, _, d = intersect(scene, cam.pose, cam.intrinsic, cam.depth.shape)
        if not mask.any():
            raise ValueError("Fused surface is outside a training camera")
        cam.mesh_gap, nearest = ndimage.distance_transform_edt(
            ~mask, return_indices=True
        )
        cam.mesh_depth = d[tuple(nearest)]
    return scene


def refine_surface(mesh, cameras, views, device):
    """Align the metric mesh by reprojecting texture between training cameras."""
    import nvdiffrast.torch as dr

    def tensor(array):
        return torch.as_tensor(
            np.asarray(array).copy(), device=device, dtype=torch.float32
        )

    mesh = mesh.simplify_quadric_decimation(36000)
    mesh.compute_vertex_normals()
    faces = np.asarray(mesh.triangles)
    tri = torch.as_tensor(faces.copy(), device=device, dtype=torch.int32)
    edges = np.vstack((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    edges = (
        torch.as_tensor(np.unique(np.sort(edges, axis=1), axis=0), device=device)
        .long()
        .T
    )
    verts, normals = tensor(mesh.vertices), tensor(mesh.vertex_normals)
    degree = torch.bincount(edges.flatten(), minlength=len(verts)).clamp_min(1)[:, None]
    masks = [tensor(v.mask) for v in views]
    pixels = [torch.where(mask.flatten() > 0.5)[0] for mask in masks]
    hpad, wpad = np.max([v.mask.shape for v in views], axis=0)
    buffers = []
    for cam in cameras:
        highpass = cam.detail @ np.array([0.299, 0.587, 0.114], dtype="f")
        values = np.dstack(
            (
                cam.rgb,
                highpass,
                cam.mesh_depth,
                cam.depth,
                cam.silhouette_distance,
                cam.depth_valid,
            )
        )
        h, w = cam.depth.shape
        buffers.append(
            np.pad(values, ((0, hpad - h), (0, wpad - w), (0, 0)), mode="edge")
        )
    buffers = tensor(buffers).permute(0, 3, 1, 2).contiguous()
    rotations = tensor([cam.pose[:3, :3] for cam in cameras])
    translations = tensor([cam.pose[:3, 3] for cam in cameras])
    eyes = tensor([cam.eye for cam in cameras])
    k = tensor([cam.intrinsic for cam in cameras])
    focal = torch.stack((k[:, 0, 0], k[:, 1, 1]), dim=1)[:, None]
    grid_scale = tensor([2 / wpad, 2 / hpad])
    context = dr.RasterizeCudaContext(device=device)
    shift = torch.nn.Parameter(torch.zeros_like(verts))
    optimizer = torch.optim.Adam([shift], lr=0.00036)
    rng = np.random.default_rng(22514)
    generator = torch.Generator(device=device).manual_seed(22514)
    for epoch in range(100):
        optimizer.param_groups[0]["lr"] = 0.00036 * 0.16 ** (epoch / 99)
        for idx in rng.permutation(len(views)):
            j = int(idx)
            h, w = masks[j].shape
            xyz = verts + shift
            cam = xyz @ rotations[j].T + translations[j]
            z = cam[:, 2]
            clip_xy = (
                cam[:, :2] * focal[j] + (k[j, :2, 2] + 0.5) * z[:, None]
            ) * grid_scale.new_tensor([2 / w, 2 / h]) - z[:, None]
            clip = torch.column_stack((clip_xy, 1.02 * z - 0.202, z))[None].contiguous()
            rast, _ = dr.rasterize(context, clip, tri, resolution=(h, w))
            hard = (rast[..., 3:] > 0).float()
            matte = dr.antialias(hard, rast, clip, tri)[0, :, :, 0]
            silhouette = (matte - masks[j]).abs().mean()
            interpolated, _ = dr.interpolate(
                torch.cat((xyz, normals), dim=1)[None], rast, tri
            )
            sampled = pixels[j][
                torch.randint(
                    len(pixels[j]), (6000,), device=device, generator=generator
                )
            ]
            sampled = sampled[hard.flatten()[sampled] > 0.5]
            pos, normal = interpolated.reshape(-1, 6)[sampled].split(3, dim=1)
            coords = pos[None] @ rotations.transpose(1, 2) + translations[:, None]
            z = coords[:, :, 2]
            uv = coords[:, :, :2] / z[:, :, None] * focal + k[:, None, :2, 2]
            grid = ((uv + 0.5) * grid_scale - 1)[:, :, None]
            samples = F.grid_sample(
                buffers, grid, align_corners=False, padding_mode="border"
            )[:, :, :, 0].transpose(1, 2)
            with torch.no_grad():
                rays = F.normalize(eyes[:, None] - pos[None], dim=-1)
                cos = (F.normalize(normal, dim=1)[None] * rays).sum(-1).abs()
                weight = (0.1 + cos).square() * ((-samples[:, :, 6] + 1) / 4).clamp(
                    0.01, 1
                )
                weight *= torch.exp(-((samples[:, :, 4] - z) / 0.016).square() / 2)
                weight[j] = 0
                total = weight.sum(0)
                weight /= 0.001 + total
            diff = samples[:, :, :4] - samples[j, :, :4].detach()[None]
            penalty = (diff[:, :, :3].square() + 0.0004).sqrt().mean(2) + 0.8 * (
                diff[:, :, 3].square() + 0.0001
            ).sqrt()
            overlap = total > 0.2
            photo = (weight * penalty).sum(0)[overlap].sum() / overlap.sum().clamp_min(
                1
            )
            reliable = (
                (samples[j, :, 7] > 0.95)
                & (samples[j, :, 6] < -2)
                & ((samples[j, :, 5] - z[j]).abs() < 0.07)
            )
            depth = (
                samples[j, reliable, 5].detach() - z[j, reliable]
            ).abs().sum() / reliable.sum().clamp_min(1)
            a, b = edges
            delta = shift[a] - shift[b]
            laplace = (
                torch.zeros_like(shift).index_add_(0, a, delta).index_add_(0, b, -delta)
                / degree
            )
            loss = (
                photo
                + 4.5 * silhouette
                + 0.65 * depth
                + 120 * shift.square().sum(1).mean()
                + 1200 * laplace.square().sum(1).mean()
                + 180 * delta.square().sum(1).mean()
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                shift.clamp_(-0.022, 0.022)
    mesh.vertices = o3d.utility.Vector3dVector((verts + shift).detach().cpu().numpy())
    mesh.compute_vertex_normals()
    return mesh


def unit(vectors):
    return vectors / np.maximum(np.linalg.norm(vectors, axis=-1, keepdims=True), 1e-8)


def supervise_boundaries(observations, views):
    for source, view in zip(observations, views):
        mask = view["mask"][None, None].float()
        inner_rim = F.max_pool2d(1 - mask, kernel_size=7, stride=1, padding=3)[0, 0]
        if source.mask_source == "source_dataset_mask":
            view["observed_rim"] = inner_rim * view["mask"]
        else:
            # Between physical cameras the depth-derived contour has finite precision.
            # Use its interior/exterior away from the projected rim as supervision.
            view["inside"] = inner_rim == 0
            view["outside"] = F.max_pool2d(mask, 11, stride=1, padding=5)[0, 0] == 0
            view["depth_valid"] &= view["inside"]
            view["boundary"] &= view["inside"] | view["outside"]
            view["color_mask"] = view["inside"]


def observed_contours(views, cameras):
    """Seed measured image silhouettes where the interior depth filter removes returns."""
    positions, colors = [], []
    for view, cam in zip(views, cameras):
        inside = cv2.distanceTransform(view.mask.astype("uint8"), cv2.DIST_L2, 5)
        y, x = np.where((inside > 0) & (inside < 3) & (cam.mesh_gap < 4))
        rays = np.column_stack((x, y, np.ones(len(x)))) @ np.linalg.inv(cam.intrinsic).T
        surface = rays * cam.mesh_depth[y, x, None]
        positions.append(surface @ view.camera_to_asset[:3, :3].T + cam.eye)
        colors.append(cam.rgb[y, x])
    xyz = np.concatenate(positions).astype("f")
    rgb = np.rint(255 * np.concatenate(colors)).astype("uint8")
    consistent = np.ones(len(xyz), bool)
    for view, cam in zip(views, cameras):
        uv, _ = cam.project(xyz)
        x, y = np.rint(uv).astype(int).T
        h, w = view.mask.shape
        on_image = (x >= 0) & (y >= 0) & (x < w) & (y < h)
        support = cv2.dilate(view.mask.astype("uint8"), np.ones((7, 7), "uint8"))
        consistent[on_image] &= support[y[on_image], x[on_image]].astype(bool)
    return xyz[consistent], rgb[consistent]


def surface_colors(xyz, normals, cameras, measured, eye=None, mask=None):
    ray = unit(eye - xyz) if eye is not None else None
    weights, values = [], []
    for cam in cameras:
        uv, z = cam.project(xyz)
        incidence = np.abs((unit(cam.eye - xyz) * normals).sum(1))
        occlusion = np.abs(sample_pixels(cam.mesh_depth, uv) - z)
        depth_error = np.abs(sample_pixels(cam.depth, uv) - z)
        silhouette = sample_pixels(cam.silhouette_distance, uv)
        valid = sample_pixels(cam.depth_valid, uv)
        weight = (0.12 + incidence) ** 2 * np.exp(
            -(np.minimum(occlusion, 0.1) ** 2) / (2 * 0.013**2)
        )
        weight *= np.clip((2.5 - silhouette) / 6, 0.002, 1) * np.exp(
            -(np.minimum(depth_error, 0.04) ** 2) / (2 * 0.023**2) * valid
        )
        if ray is not None:
            weight *= np.exp(2.7 * ((ray * unit(cam.eye - xyz)).sum(1) - 1))
        weights.append(weight.clip(1e-12, 1))
        values.append(sample_pixels(cam.rgb, uv))
    weights = np.stack(weights)
    total = weights.sum(0)
    weights /= np.maximum(total, 1.0e-9)
    rgb = (np.stack(values) * weights[..., None]).sum(0)
    if ray is not None:
        # Find small parallax corrections in a local window along the virtual ray.
        # The prior retains the measured surface where only one camera observes a point.
        overlap = 1 - (weights**2).sum(0)
        confidence = np.minimum(overlap / 0.30, 1) * np.minimum(total / 0.03, 1)
        costs, colors = [], []
        for distance in np.linspace(-0.022, 0.022, 13, dtype="f"):
            positions = xyz + distance * ray
            samples, details = [], []
            for cam in cameras:
                uv, _ = cam.project(positions)
                samples.append(sample_pixels(cam.rgb, uv))
                details.append(sample_pixels(cam.detail, uv))
            samples, details = np.stack(samples), np.stack(details)
            mean = (samples * weights[..., None]).sum(0)
            mean_detail = (details * weights[..., None]).sum(0)
            diff = np.minimum(abs(samples - mean), 0.15).mean(2) + 1.4 * np.minimum(
                abs(details - mean_detail), 0.12
            ).mean(2)
            cost = np.zeros(mask.shape, "f")
            cost[mask] = (
                (diff * weights).sum(0) * confidence / np.maximum(overlap, 0.15)
            )
            costs.append(
                0.3 * cost[mask]
                + 0.7 * cv2.GaussianBlur(cost, (0, 0), 1.45)[mask]
                + 0.009 * (distance / 0.016) ** 2
            )
            colors.append(mean)
        costs = np.stack(costs)
        probs = np.exp(-(costs - costs.min(0)) / 0.003)
        rgb = (np.stack(colors) * probs[..., None]).sum(0) / probs.sum(0)[:, None]
    weak = total < 0.015
    if weak.any():
        distances, ids = measured[0].query(xyz[weak], k=9)
        w = 1 / (distances + 0.003) ** 2
        neighbor = (measured[1][ids] * w[..., None]).sum(1) / w.sum(1)[:, None]
        t = (total[weak] / 0.015)[:, None]
        rgb[weak] = rgb[weak] * t + neighbor * (1 - t)
    return np.clip(rgb * 255 + 0.5, 0, 255).astype("uint8")


def surface_supervision(capture, device):
    """Retain all real source cameras and derive an orbit from that training split."""
    if capture.evidence.get("source_dataset") != "HuMMan-Recon":
        raise ValueError(
            "Human surface fitting requires the calibrated HuMMan-Recon RGB-D capture"
        )
    observed = [v.frame_id for v in capture.views]
    expected = [r["frame_id"] for r in capture.evidence["train"]]
    reserved = {r["frame_id"] for r in capture.evidence["holdout"]}
    if (
        observed != expected
        or len(observed) < 3
        or len(set(observed)) != len(observed)
        or reserved.intersection(observed)
    ):
        raise ValueError(
            "Surface fusion requires the declared independent training partition"
        )
    offset = capture.evidence.get("pixel_center_offset", 0.0)
    cameras = [SurfaceCamera.from_observation(view, offset) for view in capture.views]
    mesh = fuse_surface(cameras, capture.dimensions_wlh_m)
    visibility(mesh, cameras)
    mesh = refine_surface(mesh, cameras, capture.views, device)
    scene = visibility(mesh, cameras)
    measured = (cKDTree(capture.xyz), capture.colors.astype("f") / 255)
    o3d.utility.random.seed(20261203)
    samples = mesh.sample_points_uniformly(100000)
    xyz = np.asarray(samples.points).astype("f")
    normals = unit(np.asarray(samples.normals))
    colors = surface_colors(xyz, normals, cameras, measured)
    contour_xyz, contour_rgb = observed_contours(capture.views, cameras)
    xyz = np.concatenate((xyz, contour_xyz))
    colors = np.concatenate((colors, contour_rgb))
    views = []
    k = np.array([[600.0, 0, 109.5], [0, 600.0, 233.5], [0, 0, 1.0]])
    for az in range(0, 360, 12):
        elevation = (12, 27, 36)[az // 12 % 3]
        pose = camera(az + 5, elevation, 2.5)
        to_asset = np.linalg.inv(pose)
        mask, positions, normals, depth = intersect(scene, pose, k, (484, 220))
        rgb = np.zeros((*mask.shape, 3), dtype=np.uint8)
        rgb[mask] = surface_colors(
            positions, normals, cameras, measured, to_asset[:3, 3], mask
        )
        views.append(
            TrainingView(
                f"surface_{az:03}",
                rgb,
                mask,
                depth,
                raster_intrinsic(k),
                to_asset,
                "training_rgbd_fusion",
            )
        )
    report = dict(
        observed_frames=[v.frame_id for v in capture.views],
        derived_frames=[v.frame_id for v in views],
        observed_repetitions=4,
        grid_spacing_m=0.004,
        mesh_triangles=len(mesh.triangles),
        surface_seeds=len(samples.points),
        observed_contour_seeds=len(contour_xyz),
        fitted_color_sh_degree=1,
        source="training RGB, manual foregrounds, optical-axis depths and calibration only",
    )
    return replace(
        capture, xyz=xyz, colors=colors, views=capture.views * 4 + tuple(views)
    ), report
