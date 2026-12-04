"""Metric foreground measurements from registered ARKit RGB-D frames inside the ZIPs."""

import json
import re
from collections import defaultdict
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.optimize import linprog
from scipy.spatial import ConvexHull, QhullError

from .similarity import Descriptor, level_view, view_features


def segment_index(archive):
    result = defaultdict(list)
    for name in archive.namelist():
        if "/annotations/" not in name:
            continue
        match = re.fullmatch(r"(.+)_frame_(\d+)\.png", name.rsplit("/", 1)[-1])
        if match:
            result[match[1]].append((match[2], name))
    return result


def image(archive, name, flags):
    data = np.frombuffer(archive.read(name), np.uint8)
    decoded = cv2.imdecode(data, flags)
    if decoded is None:
        raise ValueError(f"Cannot decode {name}")
    return decoded


@dataclass
class Frame:
    rgb: np.ndarray
    mask: np.ndarray
    small_mask: np.ndarray
    intrinsic: np.ndarray
    pose: np.ndarray
    points: np.ndarray
    pixel_scale: tuple


def read_frame(raw, segments, prefix, number, label):
    base = prefix + "/"
    paths = [
        base + f"{stem}_{number}.{ext}"
        for stem, ext in [("frame", "jpg"), ("frame", "json"), ("depth", "png")]
    ]
    if any(name not in raw.NameToInfo for name in paths):
        return None
    rgb = image(raw, paths[0], cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    mask = image(segments, label, cv2.IMREAD_UNCHANGED)
    ref = image(segments, label.replace("/annotations/", "/images/"), cv2.IMREAD_REDUCED_COLOR_4)
    if mask.shape != rgb.shape[:2] or not np.isin(np.unique(mask), np.arange(14)).all():
        return None
    # The same timestamp can occur in two volumes. Verify the annotated photograph.
    a, b = (cv2.resize(im, (48, 36), interpolation=cv2.INTER_AREA).astype(float) for im in (rgb, ref))
    if np.mean(np.abs(a - b)) > 8:
        return None
    depth = image(raw, paths[2], cv2.IMREAD_UNCHANGED)
    if depth.ndim != 2 or depth.dtype != np.uint16:
        return None
    dh, dw = depth.shape
    meta = json.loads(raw.read(paths[1]))
    intrinsic = np.array(meta["intrinsics"], float).reshape(3, 3)
    pixel_scale = (dw / rgb.shape[1], dh / rgb.shape[0])
    intrinsic[:2] *= np.array(pixel_scale)[:, None]
    pose = np.asarray(meta["cameraPoseARFrame"], float).reshape(4, 4) @ np.diag([1, -1, -1, 1])
    if (
        not np.isfinite(pose).all()
        or not np.isfinite(intrinsic).all()
        or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=0.01)
        or not np.allclose(pose[3], [0, 0, 0, 1], atol=0.001)
        or min(intrinsic[0, 0], intrinsic[1, 1]) <= 0
    ):
        return None
    small = cv2.resize((mask > 0).astype("uint8"), (dw, dh), interpolation=cv2.INTER_NEAREST)
    valid = (cv2.erode(small, np.ones((3, 3), np.uint8)) != 0) & (depth > 0) & (depth < 65535)
    confidence = base + f"conf_{number}.png"
    if confidence in raw.NameToInfo:
        conf = image(raw, confidence, cv2.IMREAD_UNCHANGED)
        if conf.shape != depth.shape:
            return None
        valid &= conf >= 1
    yy, xx = np.nonzero(valid)
    if len(xx) < 100:
        return None
    rays = np.column_stack((xx, yy, np.ones_like(xx))) @ np.linalg.inv(intrinsic).T
    points = rays * (depth[yy, xx, None] * 0.001)
    world = points @ pose[:3, :3].T + pose[:3, 3]
    rgb = cv2.cvtColor(cv2.resize(rgb, (2 * dw, 2 * dh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    mask = cv2.resize(mask, (2 * dw, 2 * dh), interpolation=cv2.INTER_NEAREST) > 0
    return Frame(rgb, mask, small, intrinsic, pose, world, pixel_scale)


def supported_clouds(frames):
    clouds = []
    for own, frame in enumerate(frames):
        points = frame.points
        votes = np.zeros(len(points), int)
        seen = np.zeros(len(points), int)
        for index, other in enumerate(frames):
            if index == own:
                continue
            camera = (points - other.pose[:3, 3]) @ other.pose[:3, :3]
            screen = camera @ other.intrinsic.T
            uv = np.rint(screen[:, :2] / np.maximum(screen[:, 2:], 1e-6)).astype(np.int64)
            x, y = uv.T
            h, w = other.small_mask.shape
            inside = (camera[:, 2] > 0.01) & (x >= 0) & (x < w) & (y >= 0) & (y < h)
            enlarged = cv2.dilate(other.small_mask, np.ones((5, 5), np.uint8))
            seen += inside
            votes[inside] += enlarged[y[inside], x[inside]]
        clouds.append(points[(seen >= 1) & (votes >= np.maximum(1, np.ceil(seen * 0.67)))])
    return clouds


def orbit_clouds(raw, key, frames, axes, low, high):
    """Fuse independent depth frames around the orbit, gated by the annotated silhouettes."""
    info = key + "/info.json"
    if info not in raw.NameToInfo:
        return []
    count = int(json.loads(raw.read(info)).get("numImages", 0))
    if count < 8:
        return []
    projectors = [(f.intrinsic @ np.linalg.inv(f.pose)[:3], f.small_mask) for f in frames]
    result = []
    for index in np.unique(np.linspace(0, count - 1, min(count, 48), dtype=int)):
        base = f"{key}/"
        step = f"{index:05d}"
        meta_path, depth_path, conf_path = (
            base + s for s in (f"frame_{step}.json", f"depth_{step}.png", f"conf_{step}.png")
        )
        if meta_path not in raw.NameToInfo or depth_path not in raw.NameToInfo:
            continue
        meta = json.loads(raw.read(meta_path))
        pose = np.asarray(meta["cameraPoseARFrame"]).reshape(4, 4) @ np.diag([1, -1, -1, 1])
        depth = image(raw, depth_path, cv2.IMREAD_UNCHANGED)
        if depth.shape != frames[0].small_mask.shape or depth.dtype != np.uint16:
            continue
        # Infer the actual RGB-to-depth scale from the annotated cameras, including
        # captures made with a different iPhone lens or image resolution.
        intrinsic = np.asarray(meta["intrinsics"], float).reshape(3, 3)
        sx, sy = frames[0].pixel_scale
        intrinsic[:2] *= np.array([[sx], [sy]])
        valid = (depth > 0) & (depth < 65535)
        if conf_path in raw.NameToInfo:
            conf = image(raw, conf_path, cv2.IMREAD_UNCHANGED)
            if conf.shape != depth.shape:
                continue
            valid &= conf >= 1
        y, x = np.nonzero(valid[::2, ::2])
        y, x = y * 2, x * 2
        rays = np.column_stack((x, y, np.ones_like(x))) @ np.linalg.inv(intrinsic).T
        points = (rays * (depth[y, x, None] * 0.001)) @ pose[:3, :3].T + pose[:3, 3]
        local = points @ axes
        region = np.all((local > low - [0.7, 0.9, 0.7]) & (local < high + [0.7, 0.9, 0.8]), axis=1)
        points = points[region]
        seen, votes = np.zeros(len(points), int), np.zeros(len(points), int)
        for matrix, small_mask in projectors:
            proj = points @ matrix[:, :3].T + matrix[:, 3]
            uv = np.rint(proj[:, :2] / np.maximum(proj[:, 2:], 1e-6)).astype("int64")
            u, v = uv.T
            h, w = small_mask.shape
            inside = (proj[:, 2] > 0.01) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
            seen += inside
            votes[inside] += small_mask[v[inside], u[inside]]
        points = points[(seen >= 2) & (votes == seen)]
        if len(points) >= 100:
            result.append((pose[:3, 3], points[:: max(1, len(points) // 1800)]))
    return result


def body_axes(points):
    low, high = np.quantile(points[:, 1], [0.005, 0.995])
    # Road returns can pass through the visual hull below the chassis. Fit heading
    # to the body sides above the road, where there are actual depth measurements.
    slab = points[points[:, 1] > low + 0.13 * (high - low)]
    ground = slab[:: max(1, len(slab) // 12000), :][:, [0, 2]]
    if len(ground) < 3:
        return np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], dtype=float)
    # A trimmed horizontal bounding rectangle avoids letting a few depth outliers set yaw.
    best = None
    for deg in np.arange(0, 90, 1.0):
        a = np.deg2rad(deg)
        axes = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        extent = np.ptp(np.quantile(ground @ axes, [0.005, 0.995], axis=0), axis=0)
        area = extent.prod()
        if best is None or area < best[0]:
            best = area, axes[:, extent.argmax()]
    forward = np.array([best[1][0], 0, best[1][1]])
    up = np.array([0.0, 1.0, 0.0])
    return np.column_stack([np.cross(forward, up), forward, up])


def visible_bounds(local):
    bounds = np.quantile(local, [0.005, 0.995], axis=0)
    slab = local[local[:, 2] > bounds[0, 2] + 0.13 * np.ptp(bounds[:, 2])]
    if len(slab) > 100:
        bounds[:, :2] = np.quantile(slab[:, :2], [0.005, 0.995], axis=0)
    return bounds


def silhouette_extent(frames, axes):
    """Outer bounds from intersecting the convex silhouette cones in metric world space."""
    planes = []
    for frame in frames:
        y, x = np.nonzero(frame.small_mask)
        hull = cv2.convexHull(np.column_stack((x, y)).astype("int32"))
        corners = cv2.approxPolyDP(hull, 1.0, True).reshape(-1, 2)
        if len(corners) < 3:
            continue
        edges = ConvexHull(corners).equations
        # A crop boundary supplies no constraint on the extent outside the photograph.
        h, w = frame.small_mask.shape
        world_to_pixel = frame.intrinsic @ np.linalg.inv(frame.pose)[:3]
        for a, b, c in edges:
            border = (abs(b) < 0.02 and min(abs(c), abs(c + a * (w - 1))) < 2) or (
                abs(a) < 0.02 and min(abs(c), abs(c + b * (h - 1))) < 2
            )
            if not border:
                planes.append(np.array([a, b, c - 1.5]) @ world_to_pixel)
    if len(planes) < 6:
        return None
    planes = np.stack(planes)
    bounds = []
    for axis in axes.T:
        endpoints = [
            linprog(sign * axis, A_ub=planes[:, :3], b_ub=-planes[:, 3], bounds=(None, None), method="highs")
            for sign in (1, -1)
        ]
        if not all(p.success for p in endpoints):
            return None
        bounds.append(-sum(p.fun for p in endpoints))
    return np.array(bounds)


def measure(frames, raw=None, key=None):
    """Return conservative dimension uncertainty, including loss of angular coverage."""
    if len(frames) < 2:
        return Descriptor.from_views([np.nan] * 3, [np.inf] * 3, []), "too_few_registered_masks"
    clouds = supported_clouds(frames)
    usable = [(f, cloud) for f, cloud in zip(frames, clouds) if len(cloud) >= 100]
    if len(usable) < 2:
        return Descriptor.from_views([np.nan] * 3, [np.inf] * 3, []), "insufficient_multiview_depth"
    frames, clouds = zip(*usable)
    axes = body_axes(np.concatenate(clouds))
    rough = np.quantile(np.concatenate(clouds) @ axes, [0.005, 0.995], axis=0)
    orbit = orbit_clouds(raw, key, frames, axes, *rough) if raw is not None else []
    if len(orbit) >= 12:
        clouds = [cloud for _, cloud in orbit]
        axes = body_axes(np.concatenate(clouds))
    clouds = [cloud @ axes for cloud in clouds]
    bounds = visible_bounds(np.concatenate(clouds))
    wlh = bounds[1] - bounds[0]
    center = bounds.mean(axis=0)
    views, bearings, cameras = [], [], []
    world_from_body = np.eye(4)
    world_from_body[:3, :3], world_from_body[:3, 3] = axes, axes @ center
    for frame in frames:
        direction = frame.pose[:3, 3] @ axes - center
        az = np.rad2deg(np.arctan2(direction[0], direction[1])) % 360
        el = np.rad2deg(np.arctan2(direction[2], np.linalg.norm(direction[:2])))
        bearings.append(az)
        # Rotate the image about its centre to put gravity on the image vertical.
        vertical = frame.pose[:3, :3].T @ np.array([0, 1, 0])
        roll = np.rad2deg(np.arctan2(vertical[0], -vertical[1]))
        h, w = frame.mask.shape
        features = view_features(*level_view(frame.rgb, frame.mask, roll))
        if features is not None:
            views.append(((az, el), features))
            intrinsic = frame.intrinsic.copy()
            intrinsic[:2] *= np.array([[w / frame.small_mask.shape[1]], [h / frame.small_mask.shape[0]]])
            cameras.append((np.linalg.solve(frame.pose, world_from_body), intrinsic, w, h, roll))
    if len(orbit) >= 12:
        # Each size estimate uses an entire interleaved orbit. Both must be stable.
        origins = np.stack([pos @ axes - center for pos, _ in orbit])
        bearings = np.rad2deg(np.arctan2(origins[:, 0], origins[:, 1])) % 360
    angles = np.sort(bearings)
    if len(clouds) < 3 or np.diff(np.r_[angles, angles[0] + 360]).max() > 170:
        error, reason = np.full(3, np.inf), "incomplete_angular_coverage"
    elif len(orbit) >= 12:
        halves = [np.ptp(visible_bounds(np.concatenate(clouds[i::2])), axis=0) for i in range(2)]
        error = np.maximum(0.02, np.max(np.abs(halves - wlh), axis=0))
        # The cuboid must enclose the measured silhouettes. Attribute pixel overflow
        # to physical axes using the violated camera plane normal.
        for frame in frames:
            matrix = frame.intrinsic @ np.linalg.inv(frame.pose)[:3]
            corners = np.array(np.meshgrid(*bounds.T)).T.reshape(-1, 3) @ axes.T
            proj = corners @ matrix[:, :3].T + matrix[:, 3]
            if proj[:, 2].min() <= 0:
                continue
            outline = ConvexHull(proj[:, :2] / proj[:, 2:]).equations
            y, x = np.nonzero(frame.small_mask)
            pixels = np.column_stack([x, y, np.ones_like(x)])
            spill = np.maximum(0, np.quantile(pixels @ outline.T, 0.995, axis=0) - 1.0)
            normals = (outline @ matrix)[:, :3] @ axes
            norms = np.maximum(np.linalg.norm(normals, axis=1), 1e-8)
            correction = (2 * spill * np.median(proj[:, 2]) / norms)[:, None] * np.abs(
                normals / norms[:, None]
            )
            error = np.maximum(error, correction.max(axis=0))
        reason = "measured_rgbd_orbit"
    else:
        leave_one_out = [
            np.ptp(np.quantile(np.concatenate(clouds[:i] + clouds[i + 1 :]), [0.005, 0.995], axis=0), axis=0)
            for i in range(len(clouds))
        ]
        error = np.maximum(0.015, np.max(np.abs(leave_one_out - wlh), axis=0))
        outer = silhouette_extent(frames, axes)
        if outer is None or np.any(outer <= 0):
            error, reason = np.full(3, np.inf), "unbounded_silhouettes"
        else:
            # Reflective glass and roofs often have no LiDAR returns. Require agreement
            # between the visible depth surface and an independent silhouette envelope.
            error = np.maximum(error, np.abs(outer - wlh) / 2)
            wlh = (wlh + outer) / 2
            reason = "measured"
    descriptor = Descriptor.from_views(wlh, error, views)
    descriptor.cameras = tuple(cameras)
    return descriptor, reason


def describe_capture(raw, segments, index, key):
    name = key.split("/", 1)[1]
    # HQ200 anonymous suffixes were removed in the segmentation release.
    options = [name, name.replace(" 2", "-2")]
    if key.startswith("HQ200/"):
        options.append(name[:19])
    entries = next((index[k] for k in options if k in index), [])
    frames = []
    for number, label in sorted(entries):
        try:
            frame = read_frame(raw, segments, key, number, label)
        except (KeyError, ValueError, cv2.error, np.linalg.LinAlgError):
            continue  # An unusable annotation never establishes similarity.
        if frame is not None:
            frames.append(frame)
    try:
        return measure(frames, raw, key)
    except (ValueError, KeyError, np.linalg.LinAlgError, QhullError, cv2.error):
        return Descriptor.from_views([np.nan] * 3, [np.inf] * 3, []), "unreliable_metric_geometry"
