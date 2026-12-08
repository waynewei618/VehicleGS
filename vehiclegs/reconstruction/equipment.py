"""Training-view silhouette intersection for open implements and cargo bodies."""

import cv2
import numpy as np
import torch

from .foreground import prompt_points


def in_camera(points, intrinsic, pose):
    camera = (points - pose[:3, 3]) @ pose[:3, :3]
    projected = camera @ intrinsic.T
    xy = np.rint(projected[:, :2] / np.maximum(0.05, projected[:, 2:])).astype(np.int32)
    return xy[:, 0], xy[:, 1], camera[:, 2]


def checked_volume(views, dimensions, asset_from_world):
    """Intersect checked training silhouettes in metres. A clipped view only votes inside its image."""
    half = np.asarray(dimensions) / 2 + [0.10, 0.16, 0.07]
    step = max(0.018, np.cbrt(np.prod(2 * half) / 1_600_000))
    ticks = [np.arange(-r, r + step, step, dtype=np.float32) for r in half]
    grid = np.stack(np.meshgrid(*ticks, indexing="ij"), axis=-1).reshape(-1, 3)
    to_world = np.linalg.inv(asset_from_world).astype(np.float32)
    world = grid @ to_world[:3, :3].T + to_world[:3, 3]
    seen = np.zeros(len(world), np.int16)
    misses = np.zeros_like(seen)
    for view in views:
        x, y, z = in_camera(
            world,
            view.intrinsic.astype(np.float32),
            view.camera_to_asset.astype(np.float32),
        )
        h, w = view.mask.shape
        i = np.flatnonzero((z > 0.05) & (x >= 0) & (y >= 0) & (x < w) & (y < h))
        expanded = cv2.dilate(view.mask.astype(np.uint8), np.ones((5, 5), np.uint8))
        seen[i] += 1
        misses[i] += expanded[y[i], x[i]] == 0
    return world[(seen >= 3) & (misses <= 0.12 * seen)]


def visible_blades(view, blades):
    """Rasterize observed blade faces only where the current depth allows the projected face."""
    h, w = view.mask.shape
    stroked = np.zeros((h, w), bool)
    depth = cv2.resize(view.depth_m, (w, h), interpolation=cv2.INTER_NEAREST)
    pose = view.camera_to_asset
    for blade in blades:
        face = (blade - pose[:3, 3]) @ pose[:3, :3]
        clipped = []
        for i, end in enumerate(face):
            start = face[i - 1]
            if (start[2] >= 0.05) != (end[2] >= 0.05):
                clipped.append(
                    start + (end - start) * ((0.05 - start[2]) / (end[2] - start[2]))
                )
            if end[2] >= 0.05:
                clipped.append(end)
        if len(clipped) < 3:
            continue
        projected = np.asarray(clipped) @ view.intrinsic.T
        xy = np.rint(projected[:, :2] / projected[:, 2:]).astype(np.int32)
        polygon = np.zeros((h, w), np.uint8)
        cv2.fillConvexPoly(polygon, xy, 1)
        row, col = np.nonzero(polygon)
        if not row.size:
            continue
        normal = np.cross(face[1] - face[0], face[3] - face[0])
        rays = (
            np.column_stack((col, row, np.ones(len(row))))
            @ np.linalg.inv(view.intrinsic).T
        )
        denom = rays @ normal
        face_z = np.divide(
            face[0] @ normal,
            denom,
            out=np.full(len(row), np.inf),
            where=np.abs(denom) > 1e-8,
        )
        measured = depth[row, col]
        stroked[row, col] |= np.isfinite(face_z) & (
            (measured == 0) | (measured >= face_z - 0.14)
        )
    return stroked


def fork_annotations(case, anchors):
    record = case.get("fork_faces") if case else None
    if record is None:
        return ()
    frame = record.get("training_frame")
    anchor = next((v for v in anchors if v.frame_id == frame), None)
    faces = np.asarray(record["quads_world_m"], dtype=float)
    if anchor is None or faces.shape != (2, 4, 3) or not np.isfinite(faces).all():
        raise ValueError(
            "Fork faces must reference two finite quadrilaterals on a checked training photo"
        )
    for face in faces:
        mask = visible_blades(anchor, [face])
        if mask.sum() < 8 or (mask & anchor.mask).sum() < 0.32 * mask.sum():
            raise ValueError(
                f"The projected fork face lacks support on its training photo {frame}"
            )
    return faces


def observed_mirrors(view, regions, checked):
    """Keep image correspondences within measured mirror regions unless a closer return occludes them."""
    h, w = view.mask.shape
    result = np.zeros((h, w), bool)
    if not np.any(checked):
        return result
    # Bridge small gaps in a transported outline only on the current image's instance.
    closed = cv2.morphologyEx(
        checked.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)
    )
    evidence = checked | (closed.astype(bool) & view.mask)
    measured = cv2.resize(view.depth_m, (w, h), interpolation=cv2.INTER_NEAREST)
    for vertices in regions:
        x, y, z = in_camera(vertices, view.intrinsic, view.camera_to_asset)
        if z.min() <= 0.05:
            continue
        polygon = cv2.convexHull(np.column_stack((x, y)))
        area = np.zeros((h, w), np.uint8)
        cv2.fillConvexPoly(area, polygon, 1)
        visible = (measured == 0) | (measured >= z.min() - 0.14)
        result |= area.astype(bool) & evidence & visible
    return result


def mirror_annotations(record, train, anchors):
    frames = set(record["training_frames"])
    if len(frames & anchors) < 2 or not frames.issubset(v.frame_id for v in train):
        raise ValueError(
            "Mirror regions must be measured in training photos with at least two checked views"
        )
    regions = [np.asarray(points, dtype=float) for points in record["regions_world_m"]]
    if not regions or any(
        a.ndim != 2 or a.shape[1] != 3 or len(a) < 4 or not np.isfinite(a).all()
        for a in regions
    ):
        raise ValueError(
            "Mirror regions require finite 3D vertices in source-world metres"
        )
    witnesses = [v for v in train if v.frame_id in frames & anchors]
    for region in regions:
        if sum(observed_mirrors(v, [region], v.mask).sum() >= 4 for v in witnesses) < 2:
            raise ValueError(
                "A mirror region lacks support in two checked training photos"
            )
    return regions


def mirror_surface(observations):
    """Intersect part outlines and sample the surface actually seen by training cameras."""
    if len(observations) < 3:
        raise ValueError("Mirror surface needs independent outlines from three training views")
    rays, origins, angular_sizes = [], [], []
    for view, mask in observations:
        y, x = np.nonzero(mask)
        if not len(x):
            raise ValueError("An observed mirror outline is empty")
        center = [(x.min() + x.max()) / 2, (y.min() + y.max()) / 2, 1]
        ray = view.camera_to_asset[:3, :3] @ np.linalg.solve(view.intrinsic, center)
        rays.append(ray / np.linalg.norm(ray))
        origins.append(view.camera_to_asset[:3, 3])
        angular_sizes.append(max(np.ptp(x) / view.intrinsic[0, 0], np.ptp(y) / view.intrinsic[1, 1]))
    rays, origins = np.asarray(rays), np.asarray(origins)
    if len(np.unique(origins, axis=0)) < 3 or np.abs(rays @ rays.T).min() > np.cos(np.deg2rad(5)):
        raise ValueError("Mirror outlines have insufficient angular separation")
    normals = np.eye(3) - rays[:, :, None] * rays[:, None, :]
    center = np.linalg.solve(normals.sum(axis=0), np.einsum("nij,nj->i", normals, origins))
    radius = np.max(np.asarray(angular_sizes) * np.linalg.norm(center - origins, axis=1))
    step = max(0.006, 2 * radius / 110)
    axes = [np.arange(c - radius, c + radius + step, step) for c in center]
    points = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    votes = np.zeros(len(points), np.int32)
    for view, mask in observations:
        x, y, z = in_camera(points, view.intrinsic, view.camera_to_asset)
        h, w = mask.shape
        valid = (z > 0.05) & (x >= 0) & (x < w) & (y >= 0) & (y < h)
        # The margin covers a small error in the digitized edge and camera registration.
        near = cv2.dilate(mask.astype(np.uint8), np.ones((5, 5), np.uint8))
        votes[valid] += near[y[valid], x[valid]]
    points = points[votes >= max(3, int(np.ceil(0.8 * len(observations))))]
    colors = np.zeros((len(points), 3), np.float64)
    seen = np.zeros(len(points), np.int32)
    for view, mask in observations:
        x, y, z = in_camera(points, view.intrinsic, view.camera_to_asset)
        h, w = mask.shape
        i = np.flatnonzero((z > 0.05) & (x >= 0) & (x < w) & (y >= 0) & (y < h))
        i = i[mask[y[i], x[i]]]
        closest = np.full((h, w), np.inf, np.float32)
        np.minimum.at(closest, (y[i], x[i]), z[i])
        closest = cv2.erode(closest, np.ones((3, 3), np.uint8))
        i = i[z[i] <= closest[y[i], x[i]] + 1.5 * step]
        # A nearer measured surface occludes this photographed component.
        measured = view.depth_m[y[i], x[i]]
        i = i[(measured == 0) | (measured >= z[i] - 0.10)]
        colors[i] += view.rgb[y[i], x[i]]
        seen[i] += 1
    visible = seen > 0
    if not visible.any():
        raise ValueError("The mirror outlines have no common visible surface")
    return points[visible].astype(np.float32), np.rint(colors[visible] / seen[visible, None]).astype(np.uint8)


def photographed_mirror_pixels(view, xyz, colors):
    """Project the visible samples and keep pixels supported by the current training photograph."""
    h, w = view.mask.shape
    x, y, z = in_camera(xyz, view.intrinsic, view.camera_to_asset)
    i = np.flatnonzero((z > 0.05) & (x >= 0) & (x < w) & (y >= 0) & (y < h))
    flat = y[i] * w + x[i]
    by_depth = np.argsort(z[i])
    _, first = np.unique(flat[by_depth], return_index=True)
    i = i[by_depth[first]]
    measured = view.depth_m[y[i], x[i]]
    difference = np.abs(view.rgb[y[i], x[i]].astype(np.int16) - colors[i])
    i = i[((measured == 0) | (measured >= z[i] - 0.10)) & (difference.max(axis=1) <= 32)]
    support = np.zeros((h, w), bool)
    support[y[i], x[i]] = True
    return support


def refine_equipment(
    view, volume, segmenter, metric, dimensions, blades, asset_from_world, open_frame
):
    """Use the silhouette supported by checked views as a spatial prompt in the current real photo."""
    prior = view.mask
    blades_visible = visible_blades(view, blades)
    h, w = prior.shape
    x, y, z = in_camera(
        volume,
        view.intrinsic.astype(np.float32),
        view.camera_to_asset.astype(np.float32),
    )
    valid = (z > 0.05) & (x >= 0) & (y >= 0) & (x < w) & (y < h)
    far = np.zeros((h, w), np.float32)
    np.maximum.at(far.ravel(), y[valid] * w + x[valid], z[valid])
    far = cv2.dilate(far, np.ones((9, 9), np.uint8))
    shell = cv2.morphologyEx(
        (far > 0).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)
    )
    if np.count_nonzero(shell) < 150:
        return prior | blades_visible, blades_visible
    wide = cv2.dilate(shell, np.ones((15, 15), np.uint8)).astype(bool)
    dist = cv2.distanceTransform(shell, cv2.DIST_L2, 5)
    measured = cv2.resize(view.depth_m, (w, h), interpolation=cv2.INTER_NEAREST)
    nearer = (measured > 0) & (far > 0) & (measured <= far + 0.16)
    remote = (measured > far + 0.24) & (far > 0)
    inside = (dist > 3) & (nearer | prior)
    positive = prompt_points(inside, 12, max(12, round(0.066 * w)))
    if not positive:
        return prior | blades_visible, blades_visible
    edge = cv2.dilate(shell, np.ones((45, 45), np.uint8)).astype(bool)
    negative = prompt_points(
        (edge & ~wide) | (remote & (dist < 8)), 15, max(12, round(0.055 * w))
    )
    ys, xs = np.nonzero(shell)
    box = np.array(
        [
            max(0, xs.min() - 4),
            max(0, ys.min() - 4),
            min(w - 1, xs.max() + 4),
            min(h - 1, ys.max() + 4),
        ],
        np.float32,
    )
    shell = shell.astype(bool)
    with torch.inference_mode():
        segmenter.predictor.set_image(view.rgb)

        def score(item):
            mask, quality = item
            return (mask & shell).sum() / max(1, (mask | shell).sum()) + 0.12 * float(
                quality
            )

        mask, _ = max(segmenter.candidates(box, positive, negative), key=score)
    mask = (mask & wide) | ((dist > 8) & nearer)
    if open_frame:
        mask &= ~(remote & (dist < 18))
    else:
        mask |= (dist > 15) & prior
    # Measured ground at the outside of the footprint cannot reclaim the lower outline.
    half = np.asarray(dimensions) / 2
    floor = (view.depth_m > 0) & (metric[:, :, 2] < -half[2] + 0.04)
    outside = (np.abs(metric[:, :, 0]) > half[0] - 0.06) | (
        np.abs(metric[:, :, 1]) > half[1] - 0.09
    )
    if len(blades):
        faces = (
            np.asarray(blades) @ asset_from_world[:3, :3].T + asset_from_world[:3, 3]
        )
        ahead = (metric[:, :, 1] > faces[:, [0, 3], 1].min() - 0.04) & (
            metric[:, :, 2] < faces[:, :, 2].max() + 0.12
        )
        outside |= ahead
        floor |= ahead & (view.depth_m > 0)
    reject = cv2.resize(
        (floor & outside).astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST
    ).astype(bool)
    mask &= ~reject
    return mask | blades_visible, blades_visible
