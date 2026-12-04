"""Read published compact checkpoints and render their evidence in native SH coordinates."""

from pathlib import Path

import numpy as np
import torch
from gsplat.rendering import rasterization

from .similarity import Descriptor, paired_score, level_view, view_features


def library_file(root, relative):
    path = Path(relative)
    full = (root / path).resolve()
    if path.is_absolute() or ".." in path.parts or not full.is_relative_to(root.resolve()):
        raise ValueError(f"Expected a file inside the compact library: {relative}")
    return full


def camera(azimuth, elevation, radius):
    a, e = np.deg2rad([azimuth, elevation])
    eye = radius * np.array([np.sin(a) * np.cos(e), np.cos(a) * np.cos(e), np.sin(e)])
    front = -eye / radius
    right = np.cross(front, [0, 0, 1])
    right /= np.linalg.norm(right)
    view = np.eye(4)
    view[:3, :3] = [right, np.cross(front, right), front]
    view[:3, 3] = -view[:3, :3] @ eye
    return view


def model_inputs(root, row, device):
    filename = library_file(root, row["checkpoint"])
    params, _ = torch.load(filename, map_location="cpu", weights_only=True, mmap=True)
    n = row["gaussians"]
    shapes = [(n, 3), (n, 1, 3), (n, 15, 3), (n, 20), (n, 3), (n, 4), (n, 1)]
    limit = 30000 if row["family"] == "two_wheels" else 100000
    if (
        not isinstance(params, (tuple, list))
        or len(params) != 9
        or params[0] != 3
        or row["sh_degree"] != 3
        or row["sh_coordinate_frame"] != "asset_native"
        or type(n) is not int
        or type(row["budget"]) is not int
        or not 0 < n <= row["budget"] <= limit
        or any(
            not isinstance(t, torch.Tensor)
            or tuple(t.shape) != s
            or not t.is_floating_point()
            or not torch.isfinite(t).all()
            for t, s in zip(params[1:8], shapes)
        )
        or (params[6].norm(dim=1) < 1e-8).any()
    ):
        raise ValueError(f"Invalid compact vehicle checkpoint: {filename}")
    wlh = np.asarray(row["visible_geometry"]["dimensions_wlh_m"], float)
    transform = np.asarray(row["native_to_me_object"], float)
    if (
        wlh.shape != (3,)
        or not np.isfinite(wlh).all()
        or min(wlh) <= 0
        or transform.shape != (4, 4)
        or not np.isfinite(transform).all()
        or not np.allclose(transform[3], [0, 0, 0, 1])
        or not np.allclose(transform[:3, :3].T @ transform[:3, :3], np.eye(3), atol=1e-4)
        or not np.isclose(np.linalg.det(transform[:3, :3]), 1, atol=1e-4)
    ):
        raise ValueError(f"Invalid dimensions or body frame: {filename}")
    xyz = params[1].to(device)
    args = dict(
        means=xyz,
        quats=torch.nn.functional.normalize(params[6].to(device), dim=1),
        scales=params[5].to(device).exp(),
        opacities=params[7].to(device).flatten().sigmoid(),
        colors=torch.cat(params[2:4], dim=1).to(device),
        sh_degree=3,
        packed=False,
        near_plane=0.01,
        far_plane=1000.0,
    )
    return args, transform, wlh


def render(args, matrices, intrinsics, width, height):
    tensor = args["means"].new_tensor
    with torch.cuda.device(args["means"].device):
        rgb, alpha, _ = rasterization(
            **args,
            viewmats=tensor(np.stack(matrices)),
            Ks=tensor(np.stack(intrinsics)),
            width=width,
            height=height,
        )
    images = ((rgb / alpha.clamp_min(0.01)).clamp(0, 1) * 255).byte().cpu().numpy()
    return zip(images, (alpha[..., 0] >= 0.5).cpu().numpy())


@torch.no_grad()
def describe_asset(root, row, device):
    args, transform, wlh = model_inputs(root, row, device)
    intrinsic = np.array([[320, 0, 128], [0, 320, 128], [0, 0, 1]])
    radius = np.linalg.norm(wlh) * 1.6
    angles = [(az, el) for el in (0, 15, 30) for az in range(0, 360, 15)]
    views = []
    for start in range(0, len(angles), 6):
        batch = angles[start : start + 6]
        mats = [camera(az, el, radius) @ transform for az, el in batch]
        for angle, (image, mask) in zip(batch, render(args, mats, [intrinsic] * len(batch), 256, 256)):
            features = view_features(image, mask)
            if features is not None:
                views.append((angle, features))
    if len({a for (a, _), _ in views}) < 4:
        raise ValueError(f"Too few usable rendered directions: {row['checkpoint']}")
    return Descriptor.from_views(wlh, np.zeros(3), views)


@torch.no_grad()
def photograph_score(root, row, device, observed):
    """Reproduce the actual focal length, range, framing and roll for a size-qualified asset."""
    if len(observed.angles) < 2:
        return None
    args, transform, _ = model_inputs(root, row, device)
    best = None
    for reverse in (False, True):
        flip = np.diag([-1.0, -1.0, 1.0, 1.0]) if reverse else np.eye(4)
        views = []
        for angle, (pose, intrinsic, width, height, roll) in zip(observed.angles, observed.cameras):
            rgb, mask = next(render(args, [pose @ flip @ transform], [intrinsic], width, height))
            feature = view_features(*level_view(rgb, mask, roll))
            if feature is None:
                break
            views.append((angle, feature))
        if len(views) != len(observed.angles):
            continue
        reference = Descriptor.from_views(observed.wlh, [0, 0, 0], views)
        result = paired_score(
            observed, reference, list(zip(range(len(views)), range(len(views)))), 180 * reverse
        )
        if result and (best is None or result[0] > best[0]):
            best = result
    return best
