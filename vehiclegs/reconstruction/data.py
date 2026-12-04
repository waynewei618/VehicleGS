"""Prepare one object-centred RGB-D capture from original 3DRealCar archive members."""

from dataclasses import dataclass
import json
import shutil
from tempfile import mkdtemp
from pathlib import Path
import re
from zipfile import ZipFile

import cv2
import numpy as np

from vehiclegs.captures import body_axes, visible_bounds
from vehiclegs.inventory import SEGMENTS, GROUPS, body_group, spreadsheets
from .foreground import (
    AnchoredForeground,
    nearby_annotation_support,
    observed_surface,
    predictor_path,
    read_supplementary_mask,
)


@dataclass
class TrainingView:
    frame_id: str
    rgb: np.ndarray
    mask: np.ndarray
    depth_m: np.ndarray
    intrinsic: np.ndarray
    camera_to_asset: np.ndarray
    mask_source: str


@dataclass
class TrainingCapture:
    xyz: np.ndarray
    colors: np.ndarray
    dimensions_wlh_m: np.ndarray
    views: tuple
    evidence: dict


def raster_intrinsic(integer_center_intrinsic):
    """Express the same pinhole rays at gsplat pixel centres (column + .5, row + .5)."""
    intrinsic = integer_center_intrinsic.copy()
    intrinsic[:2, 2] += 0.5
    return intrinsic


def load_view(prepared, row):
    with np.load(
        Path(prepared) / "views" / (row["frame_id"] + ".npz"), allow_pickle=False
    ) as data:
        return TrainingView(
            row["frame_id"],
            data["rgb"],
            data["mask"],
            data["depth_m"],
            data["intrinsic"],
            data["camera_to_asset"],
            row["mask_source"],
        )


def load_capture(prepared, split="train"):
    directory = Path(prepared)
    meta = json.loads((directory / "capture.json").read_text())
    if split not in ("train", "holdout"):
        raise ValueError(f"Unknown split {split}")
    views = [load_view(directory, row) for row in meta[split]]
    with np.load(directory / "points.npz", allow_pickle=False) as cloud:
        return TrainingCapture(
            cloud["xyz"],
            cloud["colors"],
            np.asarray(meta["dimensions_wlh_m"]),
            tuple(views),
            meta,
        )


def vehicle_metadata(dataset, capture_key, case=None):
    volume, name = capture_key.split("/", 1)
    sheet = {"HQ200": "annotation200", "HQ339": "annotation300"}.get(
        volume, "annotation2000"
    )
    rows = spreadsheets(dataset)[sheet]
    records = rows.get(name, [])
    if not records and (volume == "HQ200" or "anonymous" in name):
        records = rows.get(name[:19], [])
    if case is not None:
        group = case["body_group"]
        if group not in GROUPS:
            raise ValueError(f"Unknown reviewed body group {group!r}")
        return dict(
            family=case["family"],
            body_group=group,
            body_group_source="reviewed_case",
            annotation=records[0] if len(records) == 1 else {},
            source_annotation_rows=records,
        )
    if len(records) != 1:
        raise ValueError(
            f"Single-vehicle reconstruction needs one unambiguous source annotation for {capture_key}"
        )
    annotation = records[0]
    group = body_group(annotation, name)
    if group not in {
        "sedan",
        "hatchback",
        "wagon",
        "coupe",
        "convertible",
        "suv",
        "mpv",
    }:
        raise ValueError(
            f"Mapillary Car foreground requires a confirmed passenger car, got {group!r} for {capture_key}"
        )
    return dict(family="car", body_group=group, annotation=annotation)


def partition(ids, holdout, anchor):
    if (
        anchor not in ids
        or not holdout
        or len(set(holdout)) != len(holdout)
        or not set(holdout) <= set(ids)
    ):
        raise ValueError(
            "Expected distinct labelled holdout frames and a training anchor in the paired RGB-D stream"
        )
    ignored = set()
    for frame in holdout:
        i = ids.index(frame)
        ignored.update(ids[max(0, i - 2) : i + 3])
    if anchor in ignored:
        raise ValueError("Front-view anchor overlaps the holdout exclusion window")
    return [i for i in ids if i not in ignored], sorted(ignored - set(holdout))


def decode(archive, key, flags=cv2.IMREAD_UNCHANGED):
    image = cv2.imdecode(np.frombuffer(archive.read(key), np.uint8), flags)
    if image is None:
        raise ValueError(f"Undecodable image {key}")
    return image


def metric_depth(raw, prefix, frame, rotate_180=False, minimum_confidence=1):
    depth = decode(raw, prefix + f"depth_{frame}.png")
    if depth.ndim != 2 or depth.dtype != np.uint16:
        raise ValueError(f"Unexpected raw metric depth format at {frame}")
    confidence = prefix + f"conf_{frame}.png"
    valid = (depth > 0) & (depth < 65535)
    if confidence in raw.NameToInfo:
        conf = decode(raw, confidence)
        if conf.shape != depth.shape:
            raise ValueError(f"Confidence/depth dimensions differ at {frame}")
        valid &= conf >= minimum_confidence
    depth_m = np.where(valid, depth * 0.001, 0).astype(np.float32)
    return cv2.flip(depth_m, -1) if rotate_180 else depth_m


def rotate_calibration(K, pose, shape):
    """Rotate the optical XY axes about Z and map the principal point to the upright RGB."""
    h, w = shape[:2]
    K = K.copy()
    K[:2, 2] = [w - 1 - K[0, 2], h - 1 - K[1, 2]]
    return K, pose @ np.diag([-1, -1, 1, 1])


def observation(raw, prefix, frame, rotate_180=False):
    rgb = decode(
        raw,
        prefix + f"frame_{frame}.jpg",
        cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION,
    )
    h, w = rgb.shape[:2]
    meta = json.loads(raw.read(prefix + f"frame_{frame}.json"))
    K = np.asarray(meta["intrinsics"], float).reshape(3, 3)
    pose = np.asarray(meta["cameraPoseARFrame"], float).reshape(4, 4) @ np.diag(
        [1, -1, -1, 1]
    )
    if (
        not np.isfinite(pose).all()
        or not np.isfinite(K).all()
        or min(K[0, 0], K[1, 1]) <= 0
        or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=0.01)
        or np.linalg.det(pose[:3, :3]) < 0.99
        or not np.allclose(pose[3], [0, 0, 0, 1])
    ):
        raise ValueError(f"Invalid metric camera at {frame}")
    # Preserve the actual optical ratios of the supplied RGB and depth cameras.
    rw, rh = 768, round(h * 768 / w)
    K[:2] *= np.array([[rw / w], [rh / h]])
    rgb = cv2.cvtColor(
        cv2.resize(rgb, (rw, rh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB
    )
    if rotate_180:
        K, pose = rotate_calibration(K, pose, (rh, rw))
    return rgb, metric_depth(raw, prefix, frame, rotate_180), K, pose


def training_raster_alignment(raw, prefix, train_ids):
    """Test whether ARKit depth and calibration need a half-turn to match the encoded RGB."""
    sift = cv2.SIFT_create(nfeatures=1200)
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    pairs = []
    for i in np.unique(
        np.linspace(0, len(train_ids) - 2, min(8, len(train_ids) - 1), dtype=int)
    ):
        left, right = train_ids[i : i + 2]
        rgb, depth, K, pose = observation(raw, prefix, left)
        dst, _, K2, pose2 = observation(raw, prefix, right)
        a, da = sift.detectAndCompute(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), None)
        b, db = sift.detectAndCompute(cv2.cvtColor(dst, cv2.COLOR_RGB2GRAY), None)
        if min(len(a), len(b)) < 2:
            continue

        def matched(source, target):
            return {
                m.queryIdx: m.trainIdx
                for m, n in matcher.knnMatch(source, target, k=2)
                if m.distance < 0.72 * n.distance
            }

        backward = matched(db, da)
        matches = [
            (a[x].pt, b[y].pt)
            for x, y in matched(da, db).items()
            if backward.get(y) == x
        ]
        if len(matches) < 12:
            continue
        source, target = np.asarray(matches).transpose(1, 0, 2)
        # Both hypotheses must explain exactly the same independent image tracks.
        h, w = rgb.shape[:2]
        d_h, d_w = depth.shape
        col, row = np.floor((source + 0.5) * [d_w / w, d_h / h]).astype(int).T
        col, row = np.clip(col, 0, d_w - 1), np.clip(row, 0, d_h - 1)
        d0, d180 = depth[row, col], depth[d_h - 1 - row, d_w - 1 - col]
        valid = (d0 > 0) & (d180 > 0)
        if valid.sum() < 12:
            continue
        pixels = np.column_stack((source[valid], np.ones(valid.sum())))
        medians = []
        for rotated, distances in ((False, d0), (True, d180)):
            A, P = rotate_calibration(K, pose, rgb.shape) if rotated else (K, pose)
            B, Q = rotate_calibration(K2, pose2, dst.shape) if rotated else (K2, pose2)
            world = (pixels @ np.linalg.inv(A).T * distances[valid, None]) @ P[
                :3, :3
            ].T + P[:3, 3]
            cam = (world - Q[:3, 3]) @ Q[:3, :3]
            projected = cam @ B.T
            uv = projected[:, :2] / np.maximum(projected[:, 2:], 1e-6)
            medians.append(float(np.median(np.linalg.norm(uv - target[valid], axis=1))))
        pairs.append(
            dict(
                frames=[left, right],
                matched_depth_points=int(valid.sum()),
                median_reprojection_px=medians,
            )
        )
    # Four times smaller errors on several independent pairs distinguish a half
    # turn from sub-pixel ties with little motion. Weak evidence keeps native calibration.
    wins = sum(
        turned + 1 < 0.25 * native
        for native, turned in (p["median_reprojection_px"] for p in pairs)
    )
    rotated = wins >= max(3, 0.75 * len(pairs))
    return dict(
        depth_and_camera_rotation_deg=180 if rotated else 0, training_pairs=pairs
    )


def annotated_mask(segments, prefix, frame, rgb):
    capture = prefix.rstrip("/").split("/")[-1]
    names = {capture, capture.replace(" 2", "-2")}
    if prefix.startswith("HQ200/"):
        names.add(capture[:19])
    suffixes = tuple("/" + name + f"_frame_{frame}.png" for name in names)
    paths = [
        p for p in segments.NameToInfo if "/annotations/" in p and p.endswith(suffixes)
    ]
    for path in paths:
        reference = decode(
            segments, path.replace("/annotations/", "/images/"), cv2.IMREAD_COLOR
        )
        reference = cv2.cvtColor(reference, cv2.COLOR_BGR2RGB)

        def small(a):
            return cv2.resize(a, (48, 36), interpolation=cv2.INTER_AREA).astype(float)

        if np.mean(np.abs(small(reference) - small(rgb))) > 8:
            continue
        label = decode(segments, path)
        if label.ndim == 2 and label.shape == reference.shape[:2] and label.max() <= 13:
            mask = cv2.resize(
                (label > 0).astype(np.uint8),
                (rgb.shape[1], rgb.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            )
            if mask.sum() > 100:
                return mask.astype(bool)
    raise ValueError(f"No photograph-matched indexed part mask for {capture} {frame}")


def points_in_world(depth, K, pose, rgb_shape):
    h, w = depth.shape
    k = K.copy()
    k[:2] *= np.array([[w / rgb_shape[1]], [h / rgb_shape[0]]])
    yy, xx = np.indices((h, w))
    rays = np.dstack((xx, yy, np.ones_like(xx))) @ np.linalg.inv(k).T
    return (rays * depth[..., None]) @ pose[:3, :3].T + pose[:3, 3]


def choose_component(binary, xyz, depth, anchor_center, radius=4.1):
    # Multiple cars can be visible in this photograph. Rank spatial components by
    # their metric depth support near the same target, never by image area alone.
    n, regions, stats, _ = cv2.connectedComponentsWithStats(binary.astype(np.uint8))
    labels = cv2.resize(
        regions, (depth.shape[1], depth.shape[0]), interpolation=cv2.INTER_NEAREST
    )
    near = (depth > 0) & (np.linalg.norm(xyz - anchor_center, axis=2) < radius)
    best = None
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < binary.size * 0.008:
            continue
        pixels = labels == i
        good = pixels & near
        count = int(good.sum())
        if count < 45 or count < 0.45 * max(1, (pixels & (depth > 0)).sum()):
            continue
        median = np.median(np.linalg.norm(xyz[good] - anchor_center, axis=1))
        score = count / (1 + median**2)
        if best is None or score > best[0]:
            best = (score, i)
    return regions == best[1] if best is not None else None


class VehicleSegmenter:
    def __init__(self, model_dir, gpu, classes=("Car",)):
        import torch
        from transformers import Mask2FormerForUniversalSegmentation

        self.device = torch.device("cuda", gpu)
        self.model = (
            Mask2FormerForUniversalSegmentation.from_pretrained(
                model_dir, local_files_only=True, use_safetensors=True
            )
            .eval()
            .to(self.device)
        )
        self.classes = [self.model.config.label2id[name] for name in classes]
        self.mean = torch.tensor([123.675, 116.28, 103.53], device=self.device)[
            :, None, None
        ]
        self.std = torch.tensor([58.395, 57.12, 57.375], device=self.device)[
            :, None, None
        ]

    def mask(self, rgb):
        import torch
        from torch.nn import functional as F

        with torch.inference_mode():
            chw = torch.from_numpy(rgb).to(self.device, torch.float32).permute(2, 0, 1)
            h, w = rgb.shape[:2]
            pixels = F.pad((chw - self.mean) / self.std, (0, -w % 32, 0, -h % 32))
            result = self.model(
                pixel_values=pixels[None], output_auxiliary_logits=False
            )
            weights = result.class_queries_logits[0].softmax(-1)[:, :-1]
            queries = result.masks_queries_logits[0].sigmoid()
            scores = torch.einsum("qc,qhw->chw", weights, queries)
            scores = F.interpolate(
                scores[None],
                size=pixels.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
            classes = scores[0, :, :h, :w].argmax(0)
            return (
                torch.isin(classes, torch.tensor(self.classes, device=self.device))
                .cpu()
                .numpy()
            )


def downsample(xyz, colors, voxel):
    index = np.floor(xyz / voxel).astype(np.int32)
    voxels, inverse, counts = np.unique(
        index, axis=0, return_inverse=True, return_counts=True
    )

    def average(values):
        return np.column_stack(
            [
                np.bincount(inverse, weights=column, minlength=len(voxels)) / counts
                for column in values.T
            ]
        )

    return average(xyz).astype(np.float32), average(colors).round().astype(np.uint8)


def carve(xyz, views, annotated_tree=None):
    # A surface can be hidden by another surface of the vehicle. Only vote on
    # silhouettes. Exclude cropped-out projections from the observation count.
    seen = np.zeros(len(xyz), np.int32)
    supported = np.zeros(len(xyz), np.int32)
    for view in views[::3]:
        pose, K = view.camera_to_asset, view.intrinsic
        p = (xyz - pose[:3, 3]) @ pose[:3, :3]
        uv = p @ K.T
        uv = np.rint(uv[:, :2] / np.maximum(0.001, p[:, 2:])).astype(int)
        x, y = uv.T
        h, w = view.mask.shape
        inside = (p[:, 2] > 0.1) & (x >= 0) & (x < w) & (y >= 0) & (y < h)
        silhouette = cv2.dilate(view.mask.astype(np.uint8), np.ones((7, 7), np.uint8))
        seen[inside] += 1
        supported[inside] += silhouette[y[inside], x[inside]]
    consistent = (seen >= 3) & (supported >= seen * 0.88)
    if annotated_tree is not None:
        # Thin tines, the mast and the overhead guard often return depth in two
        # hand-checked opposing views yet have sparse SAM support elsewhere.
        # Preserve directly reobserved local surfaces in this metric neighbourhood.
        missing = np.flatnonzero(~consistent)
        for batch in np.array_split(missing, max(1, len(missing) // 100000)):
            distance, _ = annotated_tree.query(xyz[batch], distance_upper_bound=0.09)
            consistent[batch] = np.isfinite(distance)
    return consistent


def vehicle_component(points, anchor_clouds):
    """Vote with annotated training surfaces to remove disconnected background depth."""
    from scipy.ndimage import binary_dilation, label

    origin = points.min(axis=0)
    step = max(0.075, float(np.ptp(points, axis=0).max()) / 180)
    cells = np.floor((points - origin) / step).astype(np.int32)
    occupied = np.zeros(tuple(cells.max(axis=0) + 3), bool)
    occupied[tuple((cells + 1).T)] = True
    occupied = binary_dilation(occupied, structure=np.ones((3, 3, 3), bool))
    labels, n = label(occupied, structure=np.ones((3, 3, 3), np.uint8))
    if n < 2:
        return np.ones(len(points), bool)
    parts = labels[tuple((cells + 1).T)]
    counts = np.bincount(parts, minlength=n + 1)
    scores = np.zeros(n + 1, float)
    for cloud in anchor_clouds:
        indices = np.floor((cloud - origin) / step).astype(np.int32) + 1
        inside = np.all((indices >= 0) & (indices < occupied.shape), axis=1)
        hits = np.bincount(labels[tuple(indices[inside].T)], minlength=n + 1)
        hits[0] = 0
        if hits.sum():
            scores += hits / hits.sum()
    if scores[1:].max() > 0:
        return parts == np.lexsort((counts, scores))[-1]
    return parts == 1 + counts[1:].argmax()


def silhouette_envelope(axes, bounds, views):
    """Estimate an occupied envelope from the training silhouettes, including transparent surfaces."""
    low, high = bounds
    margin = np.maximum([0.35, 0.45, 0.40], 0.10 * (high - low))
    shape = (high - low) + 2 * margin
    step = max(0.045, (np.prod(shape) / 380000) ** (1 / 3))
    ticks = [
        np.arange(lo - pad, hi + pad, step) for lo, hi, pad in zip(low, high, margin)
    ]
    grid = np.stack(np.meshgrid(*ticks, indexing="ij"), axis=-1).reshape(-1, 3)
    world = grid @ axes.T
    seen = np.zeros(len(grid), np.int16)
    votes = np.zeros_like(seen)
    for i in np.unique(np.linspace(0, len(views) - 1, min(64, len(views)), dtype=int)):
        v = views[i]
        cam = (world - v.camera_to_asset[:3, 3]) @ v.camera_to_asset[:3, :3]
        uv = cam @ v.intrinsic.T
        xy = np.rint(uv[:, :2] / np.maximum(uv[:, 2:], 0.001)).astype(np.int32)
        x, y = xy.T
        h, w = v.mask.shape
        inside = (cam[:, 2] > 0.05) & (x >= 0) & (x < w) & (y >= 0) & (y < h)
        # A small image-space margin accommodates the phone poses and SAM boundary.
        binary = cv2.dilate(v.mask.astype(np.uint8), np.ones((5, 5), np.uint8))
        seen[inside] += 1
        votes[inside] += binary[y[inside], x[inside]]
    volume = (seen >= 6) & (votes >= 0.85 * seen)
    volume = volume.reshape(tuple(map(len, ticks))).astype(np.uint8)
    from scipy.ndimage import label, binary_erosion

    labels, n = label(volume)
    if not n:
        return None
    stats = np.bincount(labels.ravel())
    volume = labels == 1 + np.argmax(stats[1:])
    boundary = volume & ~binary_erosion(volume)
    hull = world[boundary.ravel()]
    if len(hull) < 100:
        return None
    return hull


def implement_depth_support(xyz, depth, axes, bounds, cameras, rgb_shape):
    """Reobserve a thin implement in depth and the checked training silhouettes."""
    local = xyz @ axes
    low, high = bounds
    within = (depth > 0) & np.all(
        (local >= low - [0.10, 0.20, 0.03]) & (local <= high + [0.1, 0.20, 0.10]),
        axis=2,
    )
    pts = xyz[within]
    seen, support = np.zeros(len(pts), np.int16), np.zeros(len(pts), np.int16)
    for K, pose, mask in cameras:
        cam = (pts - pose[:3, 3]) @ pose[:3, :3]
        h = cam @ K.T
        uv = np.rint(h[:, :2] / np.maximum(0.01, h[:, 2:])).astype(int)
        x, y = uv.T
        valid = (
            (cam[:, 2] > 0.05)
            & (x >= 0)
            & (x < mask.shape[1])
            & (y >= 0)
            & (y < mask.shape[0])
        )
        seen[valid] += 1
        support[valid] += mask[y[valid], x[valid]]
    confirmed = np.zeros_like(within)
    confirmed[within] = (support >= np.minimum(2, len(cameras))) & (
        support >= np.ceil(0.75 * seen)
    )
    return cv2.resize(
        confirmed.astype(np.uint8), rgb_shape[1::-1], interpolation=cv2.INTER_NEAREST
    ).astype(bool)


def refine_vehicle_mask(
    mask,
    raw_depth,
    intrinsic,
    camera_to_asset,
    dimensions,
    cloud,
    hull=None,
    protected=None,
):
    """Limit connected semantic foreground with the independently fused training-side vehicle geometry."""
    h, w = mask.shape
    rotation, origin = camera_to_asset[:3, :3], camera_to_asset[:3, 3]
    half = dimensions * 0.5 + np.array([0.13, 0.13, 0.09])
    corners = (
        np.array(np.meshgrid(*[[-extent, extent] for extent in half])).reshape(3, -1).T
    )

    def projection(points):
        camera = (points - origin) @ rotation
        uv = camera @ intrinsic.T
        uv = uv[camera[:, 2] > 0.05]
        return np.rint(uv[:, :2] / uv[:, 2:]).astype(np.int32)

    box = np.zeros((h, w), np.uint8)
    # Clip all twelve 3-D box edges to the camera near plane before projection.
    # Simply dropping the corners behind a close side-view camera discards the
    # entire near-facing half of a long vehicle.
    cam = (corners - origin) @ rotation
    front = [v for v in cam if v[2] >= 0.05]
    for i, vertex in enumerate(corners):
        for j in range(i):
            if np.count_nonzero(vertex != corners[j]) != 1:
                continue
            a, b = cam[i], cam[j]
            if (a[2] < 0.05) != (b[2] < 0.05):
                front.append(a + (0.05 - a[2]) / (b[2] - a[2]) * (b - a))
    if len(front) >= 3:
        homogeneous = np.asarray(front) @ intrinsic.T
        corners = np.rint(homogeneous[:, :2] / homogeneous[:, 2:]).astype(np.int32)
    else:
        corners = np.empty((0, 2), np.int32)
    if len(corners) < 3:
        return None, None
    cv2.fillConvexPoly(box, cv2.convexHull(corners), 1)
    surface = np.zeros_like(box)
    projected = projection(cloud[::8])
    uv = projected[
        (projected[:, 0] >= 0)
        & (projected[:, 0] < w)
        & (projected[:, 1] >= 0)
        & (projected[:, 1] < h)
    ]
    surface[uv[:, 1], uv[:, 0]] = 1
    if hull is not None:
        # Multi-view evidence from the training masks supplies occluding boundaries
        # even where glass and dark metal returned no reliable sensor depth.
        uv = projection(hull)
        uv = uv[(uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)]
        shell = np.zeros_like(surface)
        shell[uv[:, 1], uv[:, 0]] = 1
        surface |= cv2.dilate(shell, np.ones((9, 9), np.uint8))
    surface = cv2.morphologyEx(surface, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    contours, _ = cv2.findContours(surface, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, None
    surface[:] = 0
    cv2.drawContours(surface, [max(contours, key=cv2.contourArea)], -1, 1, cv2.FILLED)
    # Measured mirrors and thin outlines merit a wider tolerance when depth is missing.
    near_surface = cv2.dilate(surface, np.ones((11, 11), np.uint8)).astype(bool)
    tight_surface = cv2.dilate(surface, np.ones((5, 5), np.uint8)).astype(bool)
    metric = points_in_world(raw_depth, intrinsic, camera_to_asset, mask.shape)
    on_vehicle = (raw_depth > 0) & np.all(np.abs(metric) <= half + 0.10, axis=2)
    remote = (raw_depth > 0) & np.any(np.abs(metric) > half + 0.45, axis=2)

    def to_rgb(a):
        return cv2.resize(
            a.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST
        ).astype(bool)

    # Keep glass and bodywork with no usable LiDAR via multiview support. A distant
    # car touching the silhouette in image space loses its own uncorroborated pixels.
    revised = (
        mask
        & box.astype(bool)
        & (to_rgb(on_vehicle) | (near_surface & ~to_rgb(remote)) | tight_surface)
    )
    # Ordinary road vehicles form one labelled body. Thin disconnected parts
    # of an implement can be independently verified by registered depth and
    # multiple hand-checked views and must survive the component selection.
    if protected is not None:
        revised |= protected & box.astype(bool)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(revised.astype(np.uint8))
    if n < 2:
        return None, None
    main = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    if protected is None:
        revised = labels == main
    else:
        votes = np.bincount(labels[protected].ravel(), minlength=n)
        keep = votes >= 9
        keep[0], keep[main] = False, True
        revised = keep[labels]
    depth_m = (
        cv2.resize(
            np.where(on_vehicle, raw_depth, 0), (w, h), interpolation=cv2.INTER_NEAREST
        )
        * revised
    )
    return revised, depth_m


def prepare_case(dataset, case_json, output, *, model_dir, gpu):
    """Prepare a frozen case, using only its training anchors for prompted segmentation."""
    case_json = Path(case_json).resolve()
    case = json.loads(case_json.read_text())
    case["masks"] = {
        k: (case_json.parent / v).resolve() for k, v in case.get("masks", {}).items()
    }
    case["case_path"] = str(case_json)
    output = Path(output)
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError(f"Prepared destination is not empty: {output}")
    if len(case["holdout"]) < 3:
        raise ValueError(
            "At least three independently annotated evaluation views are required"
        )
    if not set(case["masks"]) <= {
        case["anchor"],
        *case.get("train_anchors", []),
        *case["holdout"],
    }:
        raise ValueError(
            "Supplementary mask must be bound to an explicit training anchor or a held-out photograph"
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(mkdtemp(prefix=".prepare-", dir=output.parent))
    try:
        meta = prepare_capture(
            dataset,
            case["capture_key"],
            staging,
            anchor=case["anchor"],
            holdout=tuple(case["holdout"]),
            model_dir=model_dir,
            gpu=gpu,
            case=case,
        )
        from .geometry import finalize_geometry

        meta = finalize_geometry(staging)
        for row in meta["train"] + meta["holdout"]:
            view = load_view(staging, row)
            if (
                not np.isfinite(view.camera_to_asset).all()
                or not np.isfinite(view.depth_m).all()
                or np.any(view.depth_m[~view.mask])
                or int(view.mask.sum()) != row["foreground_px"]
                or int(np.count_nonzero(view.depth_m)) != row["valid_depth_px"]
            ):
                raise ValueError(f"Invalid prepared RGB-D view {view.frame_id}")
        with np.load(staging / "points.npz", allow_pickle=False) as cloud:
            if (
                len(cloud["xyz"]) != meta["points"]
                or not np.isfinite(cloud["xyz"]).all()
            ):
                raise ValueError("Invalid prepared metric initialization")
        staging.rename(output)
        return meta
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def prepare_capture(
    dataset, capture_key, output, *, anchor, holdout, model_dir, gpu, case=None
):
    """Use only training observations to estimate the object frame, geometry and appearance."""
    dataset, output = Path(dataset), Path(output)
    volume, name = capture_key.split("/", 1)
    source = vehicle_metadata(dataset, capture_key, case)
    prefix = capture_key + "/"
    pattern = re.compile(re.escape(prefix) + r"frame_(\d+)\.jpg$")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Prepared destination is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    (output / "views").mkdir()
    with (
        ZipFile(dataset / f"{volume}.zip") as raw,
        ZipFile(dataset / SEGMENTS) as segments,
    ):
        ids = sorted(
            m[1]
            for member in raw.NameToInfo
            if (m := pattern.fullmatch(member))
            and all(
                prefix + pattern2.format(m[1]) in raw.NameToInfo
                for pattern2 in ("frame_{}.json", "depth_{}.png")
            )
        )
        reserved_holdout = tuple(case.get("reserved_holdout", ())) if case else ()
        train_ids, excluded = partition(ids, (*holdout, *reserved_holdout), anchor)

        alignment = training_raster_alignment(raw, prefix, train_ids)
        rotate_180 = alignment["depth_and_camera_rotation_deg"] == 180

        def annotation(frame, rgb):
            local = case.get("masks", {}).get(frame) if case is not None else None
            if local is not None:
                return read_supplementary_mask(local, rgb), "supplementary_silhouette"
            return annotated_mask(segments, prefix, frame, rgb), "official_parts"

        anchor_ids = list(
            dict.fromkeys(
                [anchor, *(case.get("train_anchors", []) if case is not None else [])]
            )
        )
        if not set(anchor_ids) <= set(train_ids):
            raise ValueError(
                "Training annotations overlap excluded evaluation observations"
            )
        reference = {}
        anchor_poses = {}
        anchor_cameras = []
        sources = {}
        for frame in anchor_ids:
            rgb, depth, K, pose = observation(raw, prefix, frame, rotate_180)
            mask, sources[frame] = annotation(frame, rgb)
            xyz = points_in_world(depth, K, pose, rgb.shape)
            points = observed_surface(xyz, depth, mask)
            reference[frame] = (rgb, mask, points)
            anchor_poses[frame] = pose
            anchor_cameras.append(
                (
                    K,
                    pose,
                    cv2.dilate(mask.astype(np.uint8), np.ones((11, 11), np.uint8)),
                )
            )
            if frame == anchor:
                anchor_origin = pose[:3, 3].copy()
                small = cv2.resize(
                    mask.astype(np.uint8),
                    (depth.shape[1], depth.shape[0]),
                    interpolation=cv2.INTER_NEAREST,
                )
                anchor_center = np.median(xyz[(depth > 0) & (small > 0)], axis=0)
        annotated_tree = None
        anchor_envelope = None
        local_annotation = {}
        if case is not None and source["body_group"] == "forklift":
            # Low fork arms, an open overhead guard and tyres are disjoint in
            # several photographs. Both checked opposing anchor silhouettes carry
            # registered depth. They bound a target-specific current depth prompt.
            annotated = np.concatenate([a[2] for a in reference.values()])
            anchor_axes = body_axes(annotated)
            anchor_bounds = np.quantile(annotated @ anchor_axes, [0.002, 0.998], axis=0)
            anchor_envelope = (anchor_axes, anchor_bounds)
            from scipy.spatial import cKDTree

            annotated_tree = cKDTree(annotated)
        sem_path = None
        semantic_prior = None
        radius = 4.1
        sequence = train_ids
        if case is None:
            segmenter = VehicleSegmenter(model_dir, gpu)
        else:
            segmenter = AnchoredForeground(
                predictor_path(model_dir), gpu, reference, train_ids
            )
            # For ordinary road vehicles a separately trained semantic observation
            # prevents temporal prompts drifting onto adjacent cars or garage columns.
            # Open-frame machinery continues to rely on the RGB-D object tracker.
            if source["family"] in {"car", "truck", "bus"}:
                classes = {"bus": ("Bus", "Truck"), "truck": ("Truck", "Car")}.get(
                    source["family"], ("Car", "Truck")
                )
                sem_path = Path(model_dir).parent / "Mask2Former-Swin-L-Mapillary"
                if not (sem_path / "config.json").is_file():
                    raise FileNotFoundError(
                        f"Missing sibling Mapillary foreground model: {sem_path}"
                    )
                semantic_prior = VehicleSegmenter(sem_path, gpu, classes)
            sequence = segmenter.order
            anchor_center = segmenter.center
            # Estimate a broad neighbourhood from training camera motion in metres.
            # Long vehicles can extend well beyond a passenger-car radius.
            origins = np.array(
                [
                    np.asarray(
                        json.loads(raw.read(prefix + f"frame_{f}.json"))[
                            "cameraPoseARFrame"
                        ]
                    ).reshape(4, 4)[:3, 3]
                    for f in train_ids
                ]
            )
            radius = max(
                segmenter.radius,
                np.quantile(np.linalg.norm(origins - anchor_center, axis=1), 0.95)
                * 1.1,
            )
            segmenter.radius = radius
        train, withheld, rejected, cloud, color = [], [], [], [], []
        for i, frame in enumerate(sequence):
            rgb, depth, K, pose = observation(raw, prefix, frame, rotate_180)
            xyz = points_in_world(depth, K, pose, rgb.shape)
            if frame in reference:
                mask = reference[frame][1]
            elif case is not None:
                guided = None
                if semantic_prior is not None:
                    guided = choose_component(
                        semantic_prior.mask(rgb), xyz, depth, anchor_center, radius
                    )
                metric_support = None
                if anchor_envelope is not None:
                    metric_support = implement_depth_support(
                        xyz, depth, *anchor_envelope, anchor_cameras, rgb.shape
                    )
                    nearest = segmenter.parent[frame]
                    if abs(segmenter.index[nearest] - segmenter.index[frame]) <= 2:
                        anchor_rgb, anchor_mask, _ = reference[nearest]
                        near = nearby_annotation_support(anchor_rgb, anchor_mask, rgb)
                        local_annotation[frame] = near
                        metric_support |= near
                mask = segmenter.predict(
                    frame,
                    rgb,
                    K,
                    pose,
                    guided,
                    isolate_instance=source["family"] == "bus",
                    metric_support=metric_support,
                )
                if mask is not None and mask is guided:
                    sources[frame] = "mask2former_rgbd_track"
            else:
                mask = choose_component(segmenter.mask(rgb), xyz, depth, anchor_center)
            if mask is None:
                rejected.append(frame)
                continue
            small = cv2.resize(
                mask.astype(np.uint8),
                (depth.shape[1], depth.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            )
            valid = (
                (depth > 0)
                & (np.linalg.norm(xyz - anchor_center, axis=2) < radius)
                & (small > 0)
            )
            eroded = cv2.erode(small, np.ones((3, 3), np.uint8)).astype(bool)
            if (valid & eroded).sum() < 45:
                rejected.append(frame)
                continue
            if case is not None:
                segmenter.remember(frame, rgb, mask, xyz, depth)
            points = xyz[valid & eroded]
            rgb_small = cv2.resize(
                rgb, (depth.shape[1], depth.shape[0]), interpolation=cv2.INTER_AREA
            )
            cloud.append(points[::2].astype(np.float32))
            color.append(rgb_small[valid & eroded][::2])
            train.append(
                TrainingView(
                    frame,
                    rgb,
                    mask,
                    depth,
                    K,
                    pose,
                    sources.get(
                        frame,
                        "sam_rgbd_track"
                        if case is not None
                        else "mask2former_car_rgbd",
                    ),
                )
            )
            if (i + 1) % 40 == 0 or i == 0:
                print(
                    f"train masks {i + 1}/{len(train_ids)}, accepted {len(train)}",
                    flush=True,
                )
        if len(train) < 12 or anchor not in {v.frame_id for v in train}:
            raise ValueError("Insufficient training observations of the same vehicle")
        train.sort(key=lambda v: v.frame_id)
        del segmenter, semantic_prior
        xyz, colors = downsample(np.concatenate(cloud), np.concatenate(color), 0.012)
        keep = carve(xyz, train, annotated_tree)
        xyz, colors = xyz[keep], colors[keep]
        if len(xyz) < 500:
            raise ValueError("Insufficient multiview foreground depth")
        if case is not None:
            connected = vehicle_component(xyz, [a[2] for a in reference.values()])
            if annotated_tree is not None:
                distance, _ = annotated_tree.query(
                    xyz[~connected], distance_upper_bound=0.09
                )
                connected[~connected] = np.isfinite(distance)
            disconnected_points = int((~connected).sum())
            xyz, colors = xyz[connected], colors[connected]
        else:
            disconnected_points = 0
        axes = body_axes(xyz)
        heading_source = "measured_body_with_front_anchor"
        if case is not None and source["body_group"] == "forklift":
            # The low fork tips and the adjacent floor can rotate the enclosing
            # rectangle of the propagated cloud. Fit the rectangle to the manual
            # train masks, then select its longitudinal axis with the opposite
            # front/rear camera baseline, after checking both face the target.
            annotated = np.concatenate([a[2] for a in reference.values()])
            axes = body_axes(annotated)
            target = np.median(annotated, axis=0)

            def horizontal(vec):
                return vec[[0, 2]] / max(1e-8, np.linalg.norm(vec[[0, 2]]))

            front = horizontal(anchor_origin - target)
            back_id = min(
                (f for f in anchor_ids if f != anchor),
                key=lambda f: np.dot(
                    front, horizontal(anchor_poses[f][:3, 3] - target)
                ),
                default=None,
            )
            if (
                back_id is None
                or np.dot(front, horizontal(anchor_poses[back_id][:3, 3] - target))
                > -0.55
            ):
                raise ValueError(
                    "Fork direction needs opposite front and rear training observations"
                )
            ray = anchor_origin - anchor_poses[back_id][:3, 3]
            if abs(ray @ axes[:, 0]) > abs(ray @ axes[:, 1]):
                axes[:, :2] = np.column_stack((-axes[:, 1], axes[:, 0]))
            limits = np.quantile(annotated @ axes, [0.002, 0.998], axis=0)
            local_measured = xyz @ axes
            pad = np.array([0.28, 0.55, 0.22])
            keep = np.all(
                (local_measured > limits[0] - pad) & (local_measured < limits[1] + pad),
                axis=1,
            )
            xyz, colors = xyz[keep], colors[keep]
            heading_source = f"training_anchor_rectangle_and_opposing_camera_baseline:{anchor},{back_id}"
        local = xyz @ axes
        if case is not None and source["family"] is None:
            # A forklift fork, open cart wheel or loader bucket can determine
            # the horizontal extent right at ground level.
            bounds = np.quantile(local, [0.002, 0.998], axis=0)
        else:
            bounds = visible_bounds(local)
        hull = silhouette_envelope(axes, bounds, train) if case is not None else None
        if hull is not None:
            hull_bounds = np.quantile(hull @ axes, [0.005, 0.995], axis=0)
            # Silhouettes constrain the roof height where glass has little depth.
            # A visual hull overestimates the horizontal size at curved body corners.
            bounds[0, 2] = min(bounds[0, 2], hull_bounds[0, 2])
            bounds[1, 2] = max(bounds[1, 2], hull_bounds[1, 2])
        center = axes @ bounds.mean(axis=0)
        toward_front = (anchor_origin - center) @ axes[:, 1]
        if abs(toward_front) < 0.25 * np.linalg.norm((anchor_origin - center)[[0, 2]]):
            raise ValueError("Declared front-view anchor is too close to side-on")
        if toward_front < 0:
            axes[:, :2] *= -1
        if not np.isclose(np.linalg.det(axes), 1):
            raise ValueError("Object axes must be right handed")
        world_from_asset = np.eye(4)
        world_from_asset[:3, :3], world_from_asset[:3, 3] = axes, center
        asset_from_world = np.linalg.inv(world_from_asset)
        xyz = (xyz - center) @ axes
        if hull is not None:
            hull = (hull - center) @ axes
        dims = np.ptp(bounds, axis=0)
        keep = np.all(np.abs(xyz) < dims / 2 + [0.13, 0.13, 0.09], axis=1)
        xyz, colors = xyz[keep], colors[keep]
        removed_pixels = {}
        refined = []
        for view in train:
            original_px = int(view.mask.sum())
            if view.frame_id in reference:
                view.depth_m = (
                    cv2.resize(
                        view.depth_m,
                        (view.rgb.shape[1], view.rgb.shape[0]),
                        interpolation=cv2.INTER_NEAREST,
                    )
                    * view.mask
                )
            else:
                protected = None
                if anchor_envelope is not None:
                    observed = points_in_world(
                        view.depth_m,
                        view.intrinsic,
                        view.camera_to_asset,
                        view.rgb.shape,
                    )
                    protected = implement_depth_support(
                        observed,
                        view.depth_m,
                        *anchor_envelope,
                        anchor_cameras,
                        view.rgb.shape,
                    )
                    if view.frame_id in local_annotation:
                        protected |= local_annotation[view.frame_id]
                view.mask, view.depth_m = refine_vehicle_mask(
                    view.mask,
                    view.depth_m,
                    view.intrinsic,
                    asset_from_world @ view.camera_to_asset,
                    dims,
                    xyz,
                    hull,
                    protected,
                )
            if (
                view.mask is None
                or view.mask.sum() < 180
                or np.count_nonzero(view.depth_m) < 45
            ):
                rejected.append(view.frame_id)
                continue
            removed_pixels[view.frame_id] = original_px - int(view.mask.sum())
            refined.append(view)
        train = refined
        if len(train) < 12 or not set(anchor_ids) <= {v.frame_id for v in train}:
            raise ValueError(
                "Insufficient independent foreground observations after geometric checks"
            )
        # Recheck the initialized surfaces against corrected training silhouettes.
        keep = carve(xyz @ axes.T + center, train, annotated_tree)
        xyz, colors = xyz[keep], colors[keep]
        if len(xyz) < 500:
            raise ValueError(
                "Final masks have insufficient mutually consistent foreground depth"
            )
        if case is not None:
            # Support removed by the final multiview pass cannot set the released
            # horizontal centre or size; a phantom cluster can otherwise leave a
            # compact tricycle shifted more than half a metre in its object frame.
            final_bounds = (
                np.quantile(xyz, [0.002, 0.998], axis=0)
                if source["family"] is None
                else visible_bounds(xyz)
            )
            shift = np.r_[final_bounds.mean(axis=0)[:2], 0.0]
            dims[:2] = np.ptp(final_bounds, axis=0)[:2]
            xyz -= shift
            world_from_asset[:3, 3] += axes @ shift
            asset_from_world = np.linalg.inv(world_from_asset)
        for frame in holdout:
            rgb, depth, K, pose = observation(raw, prefix, frame, rotate_180)
            mask, mask_source = annotation(frame, rgb)
            depth_m = cv2.resize(
                depth, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST
            )
            withheld.append(
                TrainingView(frame, rgb, mask, depth_m * mask, K, pose, mask_source)
            )
    np.savez_compressed(
        output / "points.npz", xyz=xyz.astype(np.float32), colors=colors
    )

    def save(view):
        np.savez_compressed(
            output / "views" / (view.frame_id + ".npz"),
            rgb=view.rgb,
            mask=view.mask,
            depth_m=view.depth_m,
            intrinsic=view.intrinsic,
            camera_to_asset=asset_from_world @ view.camera_to_asset,
        )
        return dict(
            frame_id=view.frame_id,
            mask_source=view.mask_source,
            component_pixels_removed=removed_pixels.get(view.frame_id, 0),
            foreground_px=int(view.mask.sum()),
            valid_depth_px=int(np.count_nonzero(view.depth_m)),
        )

    meta = dict(
        **source,
        capture_key=capture_key,
        archive=str(dataset / (volume + ".zip")),
        raster_alignment=alignment,
        paired_rgbd_count=len(ids),
        dimensions_wlh_m=dims.tolist(),
        asset_from_world=asset_from_world.tolist(),
        anchor=anchor,
        train_anchors=anchor_ids,
        case_path=case.get("case_path") if case else None,
        anchor_role="observed_front_three_quarter",
        heading_source=heading_source,
        mask_model=str(predictor_path(model_dir) if case else model_dir),
        semantic_model=str(sem_path) if sem_path else None,
        split_excluded_neighbors=excluded,
        rejected_train_ids=rejected,
        points=len(xyz),
        disconnected_depth_points_removed=disconnected_points,
        training_silhouette_shell_samples=len(hull) if hull is not None else 0,
        train=[save(v) for v in train],
        holdout=[save(v) for v in withheld],
    )
    if reserved_holdout:
        meta["reserved_holdout"] = list(reserved_holdout)
    (output / "capture.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta


def main():
    import argparse
    import roadscenegs

    parser = argparse.ArgumentParser(
        description="从冻结的单车案例清单准备训练侧前景、米制点云和独立实拍验收视角"
    )
    parser.add_argument(
        "case_json",
        type=Path,
        help="包含采集键、细车身组、车头训练锚及留出帧号的案例 JSON",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("/mnt/data-seagate/3DRealCar_Dataset"),
        help="3DRealCar 原始 ZIP 和标注表目录",
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="发布 prepared 数据的空目录或新目录"
    )
    parser.add_argument(
        "--gpu", type=int, required=True, help="当前容器内可见 GPU 编号"
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path(roadscenegs.__file__).resolve().parent.parent
        / "local_assets/semantics/SAM-ViT-B",
        help="含 sam_vit_b_01ec64.pth 的模型目录",
    )
    args = parser.parse_args()
    cv2.setNumThreads(2)
    meta = prepare_case(
        args.dataset,
        args.case_json,
        args.output,
        model_dir=args.model_dir,
        gpu=args.gpu,
    )
    print(
        f"Published {meta['capture_key']}: {len(meta['train'])} train, {len(meta['holdout'])} holdout, {meta['points']} points"
    )


if __name__ == "__main__":
    main()
