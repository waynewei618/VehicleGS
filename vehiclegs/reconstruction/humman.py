"""Prepare a fixed-pose pedestrian from a synchronous HuMMan-Recon RGB-D frame."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from .data import raster_intrinsic


def read_camera(calibration, key):
    item = calibration[key]
    pose = np.eye(4)
    pose[:3, :3] = item["R"]
    pose[:3, 3] = np.asarray(item["T"]).reshape(3)
    return np.asarray(item["K"]), pose


def project(points, pose, intrinsic):
    camera = points @ pose[:3, :3].T + pose[:3, 3]
    uvz = camera @ intrinsic.T
    pixels = np.rint(uvz[:, :2] / np.maximum(uvz[:, 2:], 1.0e-9)).astype(np.int64)
    return pixels, camera[:, 2]


def observation(source, frame, camera, calibration):
    tag = f"kinect_{camera:03d}"

    def read(kind, flag):
        file = source / f"kinect_{kind}" / tag / (frame + ".png")
        data = cv2.imread(str(file), flag)
        if data is None:
            raise OSError(file)
        return data

    rgb = cv2.cvtColor(read("color", cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    raw_mask = read("mask_manual", cv2.IMREAD_GRAYSCALE)
    depth = read("depth", cv2.IMREAD_UNCHANGED)
    if set(np.unique(raw_mask)) != {0, 255} or depth.dtype != np.uint16:
        raise ValueError("Unexpected HuMMan manual mask or metric depth encoding")
    mask = raw_mask > 0
    K, pose = read_camera(calibration, f"kinect_color_{camera:03d}")
    Kd, depth_pose = read_camera(calibration, f"kinect_depth_{camera:03d}")
    y, x = np.nonzero(depth)
    z = depth[y, x].astype(float) / 1000.0
    coords = (np.column_stack([x, y, np.ones_like(x)]) @ np.linalg.inv(Kd).T) * z[
        :, None
    ]
    world = (coords - depth_pose[:3, 3]) @ depth_pose[:3, :3]
    # Reduce foreground/background mixing and flying depth pixels near depth jumps.
    dil = cv2.dilate(depth, np.ones((3, 3), np.uint8))
    ero = cv2.erode(depth, np.ones((3, 3), np.uint8))
    stable = dil[y, x].astype(int) - ero[y, x].astype(int) <= 95
    pixels, color_z = project(world, pose, K)
    h, w = mask.shape
    good = (
        (color_z > 0.01)
        & (pixels[:, 0] >= 0)
        & (pixels[:, 0] < w)
        & (pixels[:, 1] >= 0)
        & (pixels[:, 1] < h)
    )
    world, pixels, color_z, stable = (
        world[good],
        pixels[good],
        color_z[good],
        stable[good],
    )
    x, y = pixels.T
    inside = cv2.erode(raw_mask, np.ones((5, 5), np.uint8))[y, x] > 0
    chosen = stable & inside
    # Store the full metric samples associated with each actual foreground depth return.
    cloud, colors = world[chosen], rgb[y[chosen], x[chosen]]
    projected = pixels[chosen]
    axial = color_z[chosen]
    fg_y, fg_x = np.nonzero(mask)
    pad = 32
    x0, y0 = max(0, int(fg_x.min()) - pad), max(0, int(fg_y.min()) - pad)
    x1, y1 = min(w, int(fg_x.max()) + pad + 1), min(h, int(fg_y.max()) + pad + 1)
    # Even factors preserve the native pixel centres under this crop and resize.
    x0, y0 = x0 & ~1, y0 & ~1
    x1, y1 = min(w, (x1 + 1) & ~1), min(h, (y1 + 1) & ~1)
    size = ((x1 - x0) // 2, (y1 - y0) // 2)
    small_rgb = cv2.resize(rgb[y0:y1, x0:x1], size, interpolation=cv2.INTER_AREA)
    small_mask = (
        cv2.resize(raw_mask[y0:y1, x0:x1], size, interpolation=cv2.INTER_AREA) >= 128
    )
    depth_m = np.full(size[::-1], np.inf, np.float32)
    uv = (projected - np.array([x0, y0])) // 2
    np.minimum.at(depth_m, (uv[:, 1], uv[:, 0]), axial)
    depth_m[~np.isfinite(depth_m) | ~small_mask] = 0
    small_K = (
        np.array(
            [
                [0.5, 0.0, -0.5 * x0 - 0.25],
                [0.0, 0.5, -0.5 * y0 - 0.25],
                [0.0, 0.0, 1.0],
            ]
        )
        @ K
    )
    floor = world[~inside & stable][::8]
    return dict(
        camera=camera,
        rgb=small_rgb,
        mask=small_mask,
        depth_m=depth_m,
        intrinsic=small_K,
        world_to_camera=pose,
        xyz=cloud,
        color=colors,
        floor=floor,
        crop_xywh=[x0, y0, x1 - x0, y1 - y0],
    )


def geometry(train):
    # Locate the standing subject in the source world and recover floor normal
    # from actual nearby background depth, using training cameras exclusively.
    loc = np.median([np.median(v["xyz"], axis=0) for v in train], axis=0)
    floor = np.concatenate([v["floor"] for v in train])
    near = (np.linalg.norm((floor - loc)[:, [0, 2]], axis=1) < 0.85) & (
        floor[:, 1] > loc[1] + 0.55
    )
    floor = floor[near]
    rng = np.random.default_rng(174)
    floor = floor[rng.choice(len(floor), min(len(floor), 18000), replace=False)]
    best = np.zeros(len(floor), bool)
    for _ in range(150):
        a, b, c = floor[rng.choice(len(floor), 3, replace=False)]
        normal = np.cross(b - a, c - a)
        normal /= max(np.linalg.norm(normal), 1.0e-10)
        if abs(normal[1]) > 0.75:
            ids = abs(np.einsum("ij,j->i", floor - a, normal)) < 0.012
            if ids.sum() > best.sum():
                best = ids
    if best.sum() < 200:
        raise ValueError("Insufficient training-side floor depth")
    floor_points = floor[best]
    origin = floor_points.mean(axis=0)
    up = np.linalg.svd(floor_points - origin, full_matrices=False)[2][-1]
    if up[1] > 0:
        up = -up
    front = (
        -np.linalg.solve(
            train[0]["world_to_camera"][:3, :3], train[0]["world_to_camera"][:3, 3]
        )
        - loc
    )
    front -= np.dot(front, up) * up
    front /= np.linalg.norm(front)
    axes = np.stack((np.cross(front, up), front, up))
    xyz, color = (
        np.concatenate([v["xyz"] for v in train]),
        np.concatenate([v["color"] for v in train]),
    )
    # Keep points supported by the training silhouettes from every azimuth.
    votes = np.zeros(len(xyz), dtype=np.int16)
    for v in train:
        uv, axial = project(xyz, v["world_to_camera"], v["intrinsic"])
        h, w = v["mask"].shape
        ok = (
            (axial > 0)
            & (uv[:, 0] >= 0)
            & (uv[:, 0] < w)
            & (uv[:, 1] >= 0)
            & (uv[:, 1] < h)
        )
        dilated = cv2.dilate(v["mask"].astype(np.uint8), np.ones((7, 7), np.uint8))
        votes[ok] += dilated[uv[ok, 1], uv[ok, 0]]
    xyz, color = xyz[votes >= len(train) - 1], color[votes >= len(train) - 1]
    oriented = (xyz - origin) @ axes.T
    keep = oriented[:, 2] >= -0.01
    oriented, color = oriented[keep], color[keep]
    bounds = np.quantile(oriented, [0.0007, 0.9993], axis=0)
    if abs(bounds[0, 2]) > 0.08:
        raise ValueError(
            f"Standing person's feet do not meet the floor: {bounds[0, 2]} m"
        )
    bounds[0, 2] = 0.0
    center = bounds.mean(axis=0)
    out = np.eye(4)
    out[:3, :3] = axes
    out[:3, 3] = -axes @ origin - center
    return (
        (oriented - center).astype(np.float32),
        color,
        np.ptp(bounds, axis=0),
        out,
        dict(
            fitted_points=int(best.sum()),
            candidates=len(floor),
            normal_in_source_world=up.tolist(),
            median_abs_error_m=float(np.median(abs((floor_points - origin) @ up))),
        ),
    )


def prepare(source_dir, output):
    if output.exists():
        raise FileExistsError(f"Choose a new prepared directory: {output}")
    source = source_dir / "p000455_a000986"
    meta = json.loads((source_dir / "provenance.json").read_text())
    calibration = json.loads((source / "cameras.json").read_text())
    views = [observation(source, "000000", camera, calibration) for camera in range(10)]
    hold = (1, 4, 8)
    train = [v for v in views if v["camera"] not in hold]
    xyz, colors, dims, asset_from_world, floor = geometry(train)
    if len(xyz) < 10000 or not 1.2 < dims[2] < 2.3:
        raise ValueError(f"Bad human metric geometry: {len(xyz)}, {dims}")
    manifest = dict(
        capture_key="HuMMan-Recon/p000455_a000986_000000",
        family="pedestrian",
        body_group="pedestrian",
        source_dataset="HuMMan-Recon",
        source_info=meta,
        pixel_center_offset=0.5,
        dimensions_wlh_m=dims.tolist(),
        asset_from_world=asset_from_world.tolist(),
        coordinates="Metres, box centre, X person's right, +Y facing, +Z up",
        heading_source="Observed face in training color camera 000; direction towards that camera projected onto measured floor",
        dimensions_source="Training-only foreground Kinect returns, 0.07/99.93 percentiles; measured floor gives bottom",
        floor=floor,
        anchor="kinect_000",
        split_excluded_neighbors=[],
        points=len(xyz),
        train=[],
        holdout=[],
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp) / "prepared"
        (staged / "views").mkdir(parents=True)
        np.savez_compressed(staged / "points.npz", xyz=xyz, colors=colors)
        for v in views:
            tag = f"kinect_{v['camera']:03d}"
            to_asset = asset_from_world @ np.linalg.inv(v["world_to_camera"])
            np.savez_compressed(
                staged / "views" / (tag + ".npz"),
                camera_to_asset=to_asset,
                intrinsic=raster_intrinsic(v["intrinsic"]),
                **{k: v[k] for k in ("rgb", "mask", "depth_m")},
            )
            manifest["holdout" if v["camera"] in hold else "train"].append(
                dict(
                    frame_id=tag,
                    mask_source="source_dataset_mask",
                    crop_xywh=v["crop_xywh"],
                    scale=0.5,
                    foreground_px=int(v["mask"].sum()),
                    valid_depth_px=int(np.count_nonzero(v["depth_m"])),
                )
            )
        (staged / "capture.json").write_text(
            json.dumps(manifest, indent=2, allow_nan=False) + "\n"
        )
        staged.rename(output)
    print(
        f"Prepared {len(xyz)} training depth samples; metric W/L/H {dims}; floor {floor}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_dir", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare(args.source_dir, args.output)
