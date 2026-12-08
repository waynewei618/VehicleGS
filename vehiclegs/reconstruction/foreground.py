"""Prompt object segmentation with training-side silhouette, motion and metric depth."""

from pathlib import Path

import cv2
import numpy as np


def read_supplementary_mask(path, rgb):
    mask = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if (
        mask is None
        or mask.ndim != 2
        or not np.isin(np.unique(mask), [0, 1, 255]).all()
    ):
        raise ValueError(f"Invalid binary foreground mask {path}")
    h, w = rgb.shape[:2]
    if abs(mask.shape[1] / mask.shape[0] - w / h) > 0.003 or mask.max() == 0:
        raise ValueError(f"Empty or cropped foreground mask {path}")
    return cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST) > 0


def observed_surface(xyz, depth, silhouette):
    low = cv2.resize(
        silhouette.astype(np.uint8),
        (depth.shape[1], depth.shape[0]),
        interpolation=cv2.INTER_NEAREST,
    )
    keep = (cv2.erode(low, np.ones((3, 3), np.uint8)) > 0) & (depth > 0)
    points = xyz[keep]
    if len(points) < 45:
        raise ValueError("Foreground lacks registered metric depth")
    # A few rays can look through glazing. Use depth around the robust central span.
    z = depth[keep]
    q1, q3 = np.quantile(z, [0.15, 0.85])
    tol = max(0.65, 0.55 * (q3 - q1))
    return points[(z >= q1 - tol) & (z <= q3 + tol)]


def train_order(ids, anchors):
    """Visit each RGB from its temporally closest available training-side annotation."""
    index = {frame: i for i, frame in enumerate(ids)}
    parent = {
        frame: min(anchors, key=lambda a: abs(index[a] - i))
        for i, frame in enumerate(ids)
    }
    return sorted(ids, key=lambda f: abs(index[f] - index[parent[f]])), parent


def reproject(points, K, pose, shape):
    h, w = shape[:2]
    p = (points - pose[:3, 3]) @ pose[:3, :3]
    mapped = p @ K.T
    safe = mapped[:, 2] > 0.15
    uv = np.rint(mapped[safe, :2] / mapped[safe, 2:]).astype(int)
    return uv[(uv[:, 0] >= 0) & (uv[:, 1] >= 0) & (uv[:, 0] < w) & (uv[:, 1] < h)]


def _gray(rgb):
    return cv2.cvtColor(cv2.resize(rgb, None, fx=0.5, fy=0.5), cv2.COLOR_RGB2GRAY)


def motion_labels(old, mask, new, shape):
    """Map visible foreground and background independently. Zero means unknown."""
    if mask.shape != shape[:2] or old.shape != new.shape:
        return np.zeros(shape[:2], np.int16)
    flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    forward, back = flow.calc(old, new, None), flow.calc(new, old, None)
    y, x = np.indices(new.shape, dtype=np.float32)
    sx, sy = x + back[..., 0], y + back[..., 1]

    def transfer(values, interpolation):
        return cv2.remap(values, sx, sy, interpolation, borderMode=cv2.BORDER_REPLICATE)

    reliable = (
        (sx >= 0)
        & (sy >= 0)
        & (sx <= old.shape[1] - 1)
        & (sy <= old.shape[0] - 1)
        & (np.linalg.norm(back + transfer(forward, cv2.INTER_LINEAR), axis=2) < 2.5)
        & (np.abs(new.astype(np.int16) - transfer(old, cv2.INTER_LINEAR)) < 40)
    )
    small = cv2.resize(
        mask.astype(np.uint8), old.shape[::-1], interpolation=cv2.INTER_NEAREST
    )
    moved = transfer(small, cv2.INTER_NEAREST)
    labels = np.where(reliable, np.where(moved, 1, -1), 0).astype(np.int16)
    return cv2.resize(labels, shape[1::-1], interpolation=cv2.INTER_NEAREST)


def nearby_annotation_support(source_rgb, source_mask, rgb):
    return motion_labels(_gray(source_rgb), source_mask, _gray(rgb), rgb.shape) > 0


def review_training_outline(mask, prior, depth, intrinsic, camera, hull, dimensions):
    """Recover image-supported bodywork, then locate unresolved multi-view conflicts."""
    if hull is None:
        return mask, None
    h, w = mask.shape
    points = (hull - camera[:3, 3]) @ camera[:3, :3]
    projected = points[points[:, 2] > 0.1] @ intrinsic.T
    if len(projected) < 12:
        return mask, None
    xy = np.clip(projected[:, :2] / projected[:, 2:], -4 * max(w, h), 4 * max(w, h))
    envelope = np.zeros((h, w), np.uint8)
    cv2.fillConvexPoly(envelope, cv2.convexHull(np.rint(xy).astype(np.int32)), 1)
    if mask.sum() < 180 or not envelope.any():
        return mask, None
    dh, dw = depth.shape
    sensor_xy = np.floor((xy + 0.5) * [dw / w, dh / h]).astype(int)
    sx, sy = sensor_xy.T
    valid = (sx >= 0) & (sy >= 0) & (sx < dw) & (sy < dh)
    front = np.full((dh, dw), np.inf, np.float32)
    np.minimum.at(front, (sy[valid], sx[valid]), projected[valid, 2])
    # Glass can return the background or no depth. Recover a SAM/temporal
    # pixel only where the projected vehicle shell covers that sensor ray and
    # there is no measured occluder in front of the shell.
    shell = cv2.erode(front, np.ones((5, 5), np.uint8))
    visible = np.isfinite(shell) & (
        (depth <= 0) | (depth >= shell - 0.12 - 0.025 * depth)
    )
    support = cv2.resize(
        visible.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST
    )
    mask = mask | (prior & envelope.astype(bool) & support.astype(bool))
    area = int(mask.sum())
    margin = max(8, round(0.055 * np.sqrt(area)))
    front = cv2.erode(front, np.ones((3, 3), np.uint8))
    inside = cv2.distanceTransform(envelope, cv2.DIST_L2, 5)
    interior = cv2.resize(inside, (dw, dh), interpolation=cv2.INTER_NEAREST) > margin
    body = interior & (depth > 0) & (np.abs(depth - front) < 0.16 + 0.02 * depth)
    labelled = (
        cv2.resize(mask.astype(np.uint8), (dw, dh), interpolation=cv2.INTER_NEAREST) > 0
    )
    missing = (body & ~labelled).astype(np.uint8)
    n, _, components, _ = cv2.connectedComponentsWithStats(missing)
    if n > 1:
        component = components[1 + components[1:, cv2.CC_STAT_AREA].argmax()]
        x, y, width, height, rays = map(int, component)
        pixels = round(rays * w * h / (dw * dh))
        if rays >= 40 and pixels > 0.04 * area and rays > 0.12 * body.sum():
            return mask, dict(
                reason="measured_vehicle_surface_missing",
                foreground_pixels=area,
                missing_pixels=pixels,
                region_xywh=[
                    round(x * w / dw),
                    round(y * h / dh),
                    round(width * w / dw),
                    round(height * h / dh),
                ],
                missing_surface_rays=rays,
                measured_surface_rays=int(body.sum()),
            )
    outside_distance = cv2.distanceTransform(1 - envelope, cv2.DIST_L2, 5)
    outside = mask & (outside_distance > margin)
    n, labels, counts, _ = cv2.connectedComponentsWithStats(outside.astype(np.uint8))
    if n < 2:
        return mask, None
    index = int(counts[1:, cv2.CC_STAT_AREA].argmax()) + 1
    size = int(counts[index, cv2.CC_STAT_AREA])
    if size < max(180, 0.025 * area):
        return mask, None
    region = labels == index
    low = cv2.resize(
        region.astype(np.uint8), (dw, dh), interpolation=cv2.INTER_NEAREST
    ).astype(bool)
    iy, ix = np.nonzero(low & (depth > 0))
    pixels = np.column_stack(
        ((ix + 0.5) * w / dw - 0.5, (iy + 0.5) * h / dh - 0.5, np.ones(len(ix)))
    )
    xyz = ((pixels @ np.linalg.inv(intrinsic).T) * depth[iy, ix, None]) @ camera[
        :3, :3
    ].T + camera[:3, 3]
    distant = np.any(
        np.abs(xyz) > np.asarray(dimensions) / 2 + [0.20, 0.24, 0.12], axis=1
    )
    reach = float(outside_distance[region].max())
    metric_conflict = len(xyz) >= 24 and int(distant.sum()) >= 0.5 * len(xyz)
    large_conflict = size > 0.09 * area and reach > 2 * margin
    if not metric_conflict and not large_conflict:
        return mask, None
    x, y, width, height = map(int, counts[index, :4])
    return mask, dict(
        reason="foreground_outside_multiview_vehicle",
        region_xywh=[x, y, width, height],
        outside_pixels=size,
        foreground_pixels=area,
        measured_rays=len(xyz),
        rays_outside_metric_body=int(distant.sum()),
        max_distance_px=round(reach, 2),
    )


def prompt_points(region, count, spacing):
    """Choose separated points safely inside the labelled region."""
    distance = cv2.distanceTransform(region.astype(np.uint8), cv2.DIST_L2, 3)
    result = []
    for _ in range(count):
        _, peak, _, loc = cv2.minMaxLoc(distance)
        if peak < 1.3:
            break
        result.append(loc)
        cv2.circle(distance, loc, spacing, 0, -1)
    return result


def instance_border_conflict(mask, proposal, near, distant, score, prompts=()):
    """Verify a disputed outer patch against independent instance and metric evidence."""
    h, w = mask.shape
    size = (near.shape[1], near.shape[0])
    labelled = cv2.resize(
        mask.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST
    ).astype(bool)
    proposed = cv2.resize(
        proposal.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST
    ).astype(bool)
    measured_body = near & labelled
    overlap = (mask & proposal).sum() / max(1, (mask | proposal).sum())
    if (
        score < 0.90
        or overlap < 0.80
        or (measured_body & proposed).sum() < 0.90 * measured_body.sum()
    ):
        return None
    margin = cv2.dilate(proposal.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(
        bool
    )
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        (mask & ~margin).astype(np.uint8)
    )
    edge = np.zeros((h, w), np.uint8)
    outlines, _ = cv2.findContours(
        mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    cv2.drawContours(edge, outlines, -1, 1, 3)
    rim = np.bincount(labels[edge > 0], minlength=count)
    low = cv2.resize(labels, size, interpolation=cv2.INTER_NEAREST)
    rays = np.bincount(low.ravel(), minlength=count)
    background = np.bincount(low[distant], minlength=count)
    target = np.bincount(low[near], minlength=count)
    for index in np.argsort(-stats[1:, cv2.CC_STAT_AREA]) + 1:
        x, y, width, height, area = map(int, stats[index])
        if area < max(230, 0.0035 * mask.sum()):
            break
        if min(width, height) < 8 or rim[index] < 15:
            continue
        if prompts and not any(
            x - 4 <= u < x + width + 4 and y - 4 <= v < y + height + 4
            for u, v in prompts
        ):
            continue
        if (
            background[index] >= max(24, 0.70 * rays[index])
            and target[index] <= 0.12 * rays[index]
        ):
            return dict(
                reason="independent_instance_and_depth_disagree_at_border",
                region_xywh=[x, y, width, height],
                outside_pixels=area,
                measured_exterior_rays=int(background[index]),
                measured_body_rays=int(target[index]),
                region_sensor_pixels=int(rays[index]),
                independent_sam_score=float(score),
                independent_mask_iou=float(overlap),
            )
    return None


def mirror_prompts(outline, body, intrinsic, camera, dimensions, heading_verified):
    """Find photographed protrusions around the visible front side windows of a passenger car."""
    from itertools import product

    h, w = outline.shape
    distance = cv2.distanceTransform((~body).astype(np.uint8), cv2.DIST_L2, 5)
    protrudes = outline & (distance > 2)
    eye = camera[:3, 3]
    sides = [int(np.sign(eye[0]))] if abs(eye[0]) > 0.6 * dimensions[0] else [-1, 1]
    result = []
    for side, end in product(sides, [1] if heading_verified else [1, -1]):
        # This box only limits a search on the photograph; none of its pixels is a label.
        corners = (
            np.asarray(
                list(
                    product(
                        (side * 0.39, side * 0.64),
                        (end * 0.08, end * 0.33),
                        (-0.045, 0.30),
                    )
                )
            )
            * dimensions
        )
        projected = ((corners - eye) @ camera[:3, :3]) @ intrinsic.T
        if np.min(projected[:, 2]) < 0.15:
            continue
        xy = projected[:, :2] / projected[:, 2:]
        zone = np.zeros((h, w), np.uint8)
        cv2.fillConvexPoly(zone, cv2.convexHull(np.rint(xy).astype(np.int32)), 1)
        span = (
            0.28 * (intrinsic[0, 0] + intrinsic[1, 1]) / (2 * np.mean(projected[:, 2]))
        )
        patch = protrudes & zone.astype(bool) & (distance < max(6, 1.3 * span))
        count, labels, stats, _ = cv2.connectedComponentsWithStats(
            patch.astype(np.uint8)
        )
        support = np.zeros_like(patch)
        for index in range(1, count):
            _, _, width, height, area = stats[index]
            if (
                not max(20, 0.025 * span**2) <= area <= 2 * span**2
                or min(width, height) < 3
            ):
                continue
            component = labels == index
            if distance[component].min() <= 8:
                support |= component
        y, x = np.nonzero(support)
        if not len(x):
            continue
        thickness = cv2.distanceTransform(support.astype(np.uint8), cv2.DIST_L2, 5)[
            y, x
        ]
        center = xy.mean(axis=0)
        squared = (x - center[0]) ** 2 + (y - center[1]) ** 2
        best = np.argmax(thickness * np.exp(-squared / (2 * max(8, span) ** 2)))
        if thickness[best] >= 2:
            result.append((int(x[best]), int(y[best])))
    return result


class AnchoredForeground:
    def __init__(self, model_path, gpu, anchors, ids):
        from segment_anything import SamPredictor, sam_model_registry

        self.predictor = SamPredictor(
            sam_model_registry["vit_b"](checkpoint=str(model_path))
            .eval()
            .to(f"cuda:{gpu}")
        )
        self.anchors = anchors
        self.order, self.parent = train_order(ids, list(anchors))
        self.index = {frame: i for i, frame in enumerate(ids)}
        gaps = np.diff(sorted(map(int, ids)))
        self.max_gap = 2 * float(np.median(gaps)) if len(gaps) else 0
        self.cache = {}
        points = np.concatenate([v[2] for v in anchors.values()])
        self.center = np.median(points, axis=0)
        self.radius = max(
            2.5, np.quantile(np.linalg.norm(points - self.center, axis=1), 0.985) * 1.8
        )
        self.all_points = points[:: max(1, len(points) // 16000)]

    def remember(self, frame, rgb, mask, xyz, depth):
        points = observed_surface(xyz, depth, mask)
        points = points[np.linalg.norm(points - self.center, axis=1) < self.radius]
        if len(points) >= 40:
            self.cache[frame] = (
                _gray(rgb),
                mask,
                points[:: max(1, len(points) // 4000)],
            )

    def candidates(self, box, positive, negative):
        args = dict(
            point_coords=np.array(positive + negative, np.float32),
            point_labels=np.array([1] * len(positive) + [0] * len(negative), np.int32),
            box=box,
        )
        # The single-mask token is trained for combined box and point prompts.
        # Its alternatives can retain accessories or a close, partly cropped body.
        for multi in (False, True):
            masks, scores, _ = self.predictor.predict(**args, multimask_output=multi)
            yield from zip(masks, scores)

    def isolate_road_car(
        self, rgb, mask, depth, intrinsic, camera, dimensions, heading_verified
    ):
        """Select the body independently, prompt visible accessories, and abstain on conflicting evidence."""
        from .data import points_in_world
        import torch

        metric = points_in_world(depth, intrinsic, camera, mask.shape)
        excess = np.max(np.abs(metric) - np.asarray(dimensions) / 2, axis=2)
        near, distant = (depth > 0) & (excess < 0.12), (depth > 0) & (excess > 0.45)
        positive = mask & cv2.resize(
            near.astype(np.uint8), mask.shape[::-1], interpolation=cv2.INTER_NEAREST
        ).astype(bool)
        points = prompt_points(positive, 6, round(0.09 * mask.shape[1]))
        if len(points) < 3:
            return mask, None
        y, x = np.nonzero(mask)
        box = np.array([x.min(), y.min(), x.max(), y.max()], np.float32)
        with torch.inference_mode():
            self.predictor.set_image(rgb)
            body, score = next(self.candidates(box, points, []))
            unprompted = body
            extra = mirror_prompts(
                mask, body, intrinsic, camera, dimensions, heading_verified
            )
            if extra:
                revised, confidence = next(self.candidates(box, points + extra, []))
                if confidence >= 0.89 and (body & revised).sum() >= 0.92 * body.sum():
                    body, score = revised, confidence
        agreement = (mask & body).sum() / max(1, (mask | body).sum())
        coverage = (body & positive).sum() / positive.sum()
        if score < 0.90 or agreement < 0.80 or coverage < 0.90:
            return mask, instance_border_conflict(
                mask, body, near, distant, float(score)
            )
        # A whole-car query can trace the stalk but miss most of a small housing.
        # Only a photographed protrusion partly confirmed by that query qualifies.
        radius = np.clip(
            round(0.13 * intrinsic[0, 0] / np.linalg.norm(camera[:3, 3])), 5, 27
        )
        for u, v in extra:
            y0, y1 = max(0, v - 2 * radius), min(mask.shape[0], v + 2 * radius + 1)
            x0, x1 = max(0, u - 2 * radius), min(mask.shape[1], u + 2 * radius + 1)
            window = np.s_[y0:y1, x0:x1]
            rows, cols = np.ogrid[y0:y1, x0:x1]
            disk = (rows - v) ** 2 + (cols - u) ** 2 < (1.35 * radius) ** 2
            protrusion = mask[window] & ~unprompted[window] & disk
            fraction = (body[window] & protrusion).sum() / max(1, protrusion.sum())
            if not 0.08 <= fraction < 0.65:
                continue
            ys, xs = np.nonzero(protrusion)
            local_box = np.array(
                [
                    x0 + xs.min() - 3,
                    y0 + ys.min() - 3,
                    x0 + xs.max() + 3,
                    y0 + ys.max() + 3,
                ],
                np.float32,
            )
            with torch.inference_mode():
                part, confidence = next(self.candidates(local_box, [(u, v)], []))
            observed = part[window] & disk & mask[window]
            if (
                confidence >= 0.89
                and part[v, u]
                and observed.sum() >= 0.70 * part.sum()
                and (observed & protrusion).sum() >= 0.65 * protrusion.sum()
            ):
                body = body.copy()
                body[window] |= observed
            else:
                return mask, dict(
                    reason="unresolved_visible_accessory",
                    region_xywh=[
                        int(x0 + xs.min()),
                        int(y0 + ys.min()),
                        int(np.ptp(xs) + 1),
                        int(np.ptp(ys) + 1),
                    ],
                    disputed_accessory_prompts=[(u, v)],
                    accessory_pixels=int(protrusion.sum()),
                    whole_car_coverage=float(fraction),
                    local_sam_score=float(confidence),
                )
        ignored = [(x, y) for x, y in extra if not body[y, x]]
        if ignored:
            conflict = instance_border_conflict(
                mask, body, near, distant, float(score), ignored
            )
            if conflict is not None:
                conflict["disputed_accessory_prompts"] = ignored
                return mask, conflict
        # Interior glass has no independent surface return. A hole entirely
        # enclosed by the photographed body can retain its multiview silhouette.
        filled = body.astype(np.uint8)
        contours, _ = cv2.findContours(
            filled, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(filled, contours, -1, 1, cv2.FILLED)
        return body | (mask & filled.astype(bool)), None

    def refine_instance(self, rgb, prior, metric, depth, dimensions, checked):
        """Reselect the photographed instance from measured target and exterior returns."""
        import torch

        h, w = prior.shape

        def full(q):
            return cv2.resize(
                q.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST
            ).astype(bool)

        surface = prior & full(
            (depth > 0)
            & np.all(np.abs(metric) < dimensions / 2 + [0.10, 0.12, 0.10], axis=2)
        )
        if surface.sum() < max(180, 0.015 * prior.sum()):
            return prior
        # A distant return through a window enclosed by measured bodywork is not
        # an exterior-background point. Positive prompts use only measured target pixels.
        core = cv2.morphologyEx(
            surface.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((13, 13), np.uint8)
        )
        contours, _ = cv2.findContours(core, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(core, contours, -1, 1, cv2.FILLED)
        remote = (
            prior
            & ~core.astype(bool)
            & ~checked
            & full(
                (depth > 0)
                & np.any(np.abs(metric) > dimensions / 2 + [0.40, 0.48, 0.35], axis=2)
            )
        )
        positive = prompt_points(surface, 8, round(0.085 * w))
        if not positive:
            return prior
        negative = prompt_points(remote, 9, round(0.062 * w))
        ys, xs = np.nonzero(prior)
        box = np.array([xs.min(), ys.min(), xs.max(), ys.max()], np.float32)
        with torch.inference_mode():
            self.predictor.set_image(rgb)

            def quality(item):
                mask, score = item
                hits = (mask & surface).sum() / surface.sum()
                overlap = (mask & prior).sum() / max(1, (mask | prior).sum())
                spill = (mask & remote).sum() / max(1, remote.sum())
                return 0.40 * hits + 0.24 * overlap + 0.16 * float(score) - 0.95 * spill

            mask, _ = max(self.candidates(box, positive, negative), key=quality)
        # The principal body needs spatially distributed metric support. A separately
        # visible mirror can survive through checked correspondence or an adjacent
        # accessory proposal. Its area is too small to select a neighbouring vehicle.
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
        if n < 2:
            return prior
        hits = np.bincount(labels[surface], minlength=n)
        main = 1 + int(hits[1:].argmax())
        if hits[main] < 0.50 * surface.sum():
            return prior
        body = (labels == main).astype(np.uint8)
        contours, _ = cv2.findContours(body, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(body, contours, -1, 1, cv2.FILLED)
        near = cv2.dilate(body, np.ones((13, 13), np.uint8)).astype(bool)
        search = cv2.dilate(body, np.ones((45, 45), np.uint8)).astype(bool)
        close_parts = np.unique(labels[search & mask & ~remote])
        keep = np.zeros(n, bool)
        keep[close_parts] = (
            stats[close_parts, cv2.CC_STAT_AREA]
            <= 0.045 * stats[main, cv2.CC_STAT_AREA]
        )
        keep[0] = False
        revised = prior & (near | keep[labels] | checked | (surface & search))
        # A truncated SAM proposal can cut straight through a close door or wheel.
        # Keep a removed region when its own returns consistently land on the body.
        _, removed, regions, _ = cv2.connectedComponentsWithStats(
            (prior & ~revised).astype(np.uint8)
        )
        seen_target = np.bincount(removed[surface], minlength=len(regions))
        seen_exterior = np.bincount(removed[remote], minlength=len(regions))
        restore = (
            seen_target >= np.maximum(24, 0.22 * regions[:, cv2.CC_STAT_AREA])
        ) & (seen_target > 2 * seen_exterior)
        restore[0] = False
        return revised | restore[removed]

    def predict(
        self,
        frame,
        rgb,
        K,
        pose,
        semantic=None,
        *,
        metric_support=None,
        anchor_hull=None,
    ):
        import torch

        h, w = rgb.shape[:2]
        source = min(self.cache, key=lambda other: abs(int(other) - int(frame)))
        old, prior, points = self.cache[source]
        labels = np.zeros((h, w), np.int16)
        if abs(int(frame) - int(source)) <= self.max_gap:
            labels = motion_labels(old, prior, _gray(rgb), rgb.shape)
        moved, background = labels > 0, labels < 0

        def dilate(mask, size):
            return cv2.dilate(
                mask.astype(np.uint8), np.ones((size, size), np.uint8)
            ).astype(bool)

        def projected(cloud):
            uv = reproject(cloud, K, pose, rgb.shape)
            p = np.zeros((h, w), np.uint8)
            if len(uv):
                p[uv[:, 1], uv[:, 0]] = 1
            return p

        support = metric_support
        if support is None or not support.any():
            support = dilate(projected(points), 9)
        if not support.any():
            support = dilate(projected(self.all_points), 9)

        hull = None
        if anchor_hull is not None:
            raster = dilate(projected(anchor_hull), 9).astype(np.uint8)
            raster = cv2.morphologyEx(
                raster, cv2.MORPH_CLOSE, np.ones((13, 13), np.uint8)
            )
            cs, _ = cv2.findContours(raster, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if cs:
                cv2.drawContours(
                    raster, [max(cs, key=cv2.contourArea)], -1, 1, cv2.FILLED
                )
                hull = raster.astype(bool)
        if hull is None:
            hull = dilate(support, 19) if support.any() else None
        if hull is None and not moved.any() and semantic is None:
            return None
        # Bound touching same-class vehicles using a hull from checked training
        # outlines. The larger margin is reserved for independently visible accessories.
        close = dilate(hull, 19) if hull is not None else np.ones((h, w), bool)
        margin = dilate(close, 31)
        appearance = (semantic & close) if semantic is not None else None
        if appearance is not None and appearance.sum() < 120:
            appearance = None
        checked = source in self.anchors and labels.any()
        if appearance is not None:
            contour = appearance | (moved & margin & (semantic | support))
            seed = appearance & (support | moved)
        else:
            contour = (moved & margin) | support
            seed = support & moved
        if seed.sum() < 45:
            seed = support if support.any() else contour
        if contour.sum() < 64:
            contour = seed if seed.any() else close
        y, x = np.nonzero(contour | seed)
        if len(x) < 4:
            return None
        pad = max(12, int(0.06 * max(np.ptp(x), np.ptp(y))))
        left, top = max(0, x.min() - pad), max(0, y.min() - pad)
        right, bottom = min(w - 1, x.max() + pad), min(h - 1, y.max() + pad)
        box = np.asarray([left, top, right, bottom], np.float32)
        spacing = max(12, round(0.14 * max(right - left, bottom - top)))
        pos = prompt_points(seed, 5, spacing)
        if appearance is not None:
            pos += prompt_points(appearance & ~dilate(seed, 15), 3, spacing)
        if not pos:
            return None
        ring = np.zeros((h, w), bool)
        ring[top : bottom + 1, left : right + 1] = True
        danger = ring & (~margin | (background & ~dilate(contour, 9) & ~support))
        if checked:
            danger |= ring & background & ~dilate(contour, 5)
        neg = (
            prompt_points(danger & semantic, 4, spacing) if semantic is not None else []
        )
        neg += prompt_points(danger, 5, spacing)
        with torch.inference_mode():
            self.predictor.set_image(rgb)

            def select(plus, minus):
                options = list(self.candidates(box, plus, minus))
                scores = []
                for mask, q in options:
                    core = (mask & seed).sum() / max(1, seed.sum())
                    overlap = (mask & contour).sum() / max(1, (mask | contour).sum())
                    spill = (mask & danger).sum() / max(1, mask.sum())
                    scores.append(
                        0.24 * core + 0.60 * overlap + 0.16 * float(q) - spill
                    )
                return options[int(np.argmax(scores))][0]

            mask = select(pos, neg)
            extra = prompt_points(mask & danger, 3, spacing)
            lost = contour & ~mask
            more = prompt_points(lost, 3, spacing)
            if extra or more:
                mask = select(pos + more, neg + extra)
        # Fuse independent pixel classifications only inside the projected instance.
        # A conservative outer band still permits parts supported by the RGB instance
        # and an adjacent view. Checked background at a touching boundary wins.
        result = mask & (
            margin | (moved & (semantic if semantic is not None else close))
        )
        if appearance is not None:
            core = (
                appearance & (hull | moved | support)
                if hull is not None
                else appearance & (moved | support)
            )
            if checked:
                core &= ~(background & ~mask & ~support)
            result |= core
        if checked:
            result |= moved & (close | (semantic if semantic is not None else mask))
            result &= ~(background & ~close & ~support)
        return result


def checked_accessories(source, rgb):
    """Transport isolated parts of a checked outline across large image displacements."""
    old = cv2.cvtColor(source.rgb, cv2.COLOR_RGB2GRAY)
    new = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    n, ids, stats, _ = cv2.connectedComponentsWithStats(source.mask.astype(np.uint8))
    out = np.zeros_like(source.mask)
    if n < 3:
        return out
    main = 1 + stats[1:, 4].argmax()
    height, width = new.shape
    for idx in range(1, n):
        x, y, w, h, area = map(int, stats[idx])
        if idx == main or area < 56 or area > 0.16 * stats[main, 4] or min(w, h) < 6:
            continue
        pad = max(4, min(w, h) // 8)
        left, top = max(0, x - pad), max(0, y - pad)
        right, bottom = min(width, x + w + pad), min(height, y + h + pad)
        template = old[top:bottom, left:right]
        if template.std() < 10:
            continue
        dx, dy = max(65, int(0.25 * width)), max(50, int(0.20 * height))
        x0, y0 = max(0, left - dx), max(0, top - dy)
        x1, y1 = min(width, right + dx), min(height, bottom + dy)
        search = new[y0:y1, x0:x1]
        best = None
        for scale in (0.80, 0.90, 1.0, 1.10, 1.20):
            size = (round(template.shape[1] * scale), round(template.shape[0] * scale))
            if size[0] > search.shape[1] or size[1] > search.shape[0]:
                continue
            patch = cv2.resize(template, size)
            corr = cv2.matchTemplate(search, patch, cv2.TM_CCOEFF_NORMED)
            _, value, _, (bx, by) = cv2.minMaxLoc(corr)
            # Test against the next spatially distinct object at this scale.
            ry, rx = max(5, size[1] // 3), max(5, size[0] // 3)
            corr[max(0, by - ry) : by + ry + 1, max(0, bx - rx) : bx + rx + 1] = -1
            if value < 0.72 or value - float(corr.max()) < 0.035:
                continue
            if best is None or value > best[0]:
                best = (value, x0 + bx, y0 + by, size)
        if best is None:
            continue
        _, bx, by, size = best
        current = cv2.resize(
            new[by : by + size[1], bx : bx + size[0]], template.shape[::-1]
        )
        reverse = cv2.matchTemplate(old[y0:y1, x0:x1], current, cv2.TM_CCOEFF_NORMED)
        _, score, _, (rx, ry) = cv2.minMaxLoc(reverse)
        if score < 0.70 or np.hypot(x0 + rx - left, y0 + ry - top) > max(
            7, min(w, h) * 0.22
        ):
            continue
        binary = (ids[top:bottom, left:right] == idx).astype(np.uint8)
        # Align the interior texture after compensating the large translation and scale.
        flow = cv2.calcOpticalFlowFarneback(
            current, template, None, 0.5, 3, 15, 3, 5, 1.2, 0
        )
        yy, xx = np.indices(current.shape, dtype=np.float32)
        moved = cv2.remap(
            binary, xx + flow[..., 0], yy + flow[..., 1], cv2.INTER_NEAREST
        )
        part = cv2.resize(moved, size, interpolation=cv2.INTER_NEAREST) > 0
        out[by : by + size[1], bx : bx + size[0]] |= part
    return out


def confirm_temporal(views, anchor_ids, max_gap):
    """Compare both adjacent views before modifying any provisional outline."""
    grays = [_gray(v.rgb) for v in views]
    result = {}
    for i, view in enumerate(views):
        if view.frame_id in anchor_ids:
            result[view.frame_id] = (view.mask, view.mask, view.mask)
            continue
        votes, checked = [], []
        accessories = np.zeros_like(view.mask)
        for j in (i - 1, i + 1):
            if (
                not 0 <= j < len(views)
                or abs(int(views[j].frame_id) - int(view.frame_id)) > max_gap
                or views[j].mask.shape != view.mask.shape
            ):
                continue
            label = motion_labels(grays[j], views[j].mask, grays[i], view.mask.shape)
            votes.append(label)
            if views[j].frame_id in anchor_ids:
                checked.append(label)
                accessories |= checked_accessories(views[j], view.rgb)
        fg = np.zeros_like(view.mask)
        bg = np.zeros_like(view.mask)
        if len(votes) == 2:
            fg = (votes[0] > 0) & (votes[1] > 0)
            bg = (votes[0] < 0) & (votes[1] < 0)
        if checked:
            confirmed = np.sum(checked, axis=0)
            fg |= confirmed > 0
            bg |= confirmed < 0
            fg &= confirmed >= 0
            bg &= confirmed <= 0
        fg |= accessories
        bg &= ~accessories
        # One ordinary neighbour can corroborate an existing image hypothesis,
        # but cannot insert an accessory or erase a different object by itself.
        agree = view.mask & (np.maximum.reduce(votes) > 0) if votes else fg
        verified = accessories | (confirmed > 0) if checked else accessories
        result[view.frame_id] = (
            (view.mask | fg) & ~bg,
            (fg | agree) & ~bg,
            verified & ~bg,
        )
    return result


def predictor_path(model_dir):
    path = Path(model_dir) / "sam_vit_b_01ec64.pth"
    if not path.is_file():
        path = Path(model_dir).parent / "SAM-ViT-B" / "sam_vit_b_01ec64.pth"
    if not path.is_file():
        raise FileNotFoundError(f"Missing SAM ViT-B weights: {path}")
    return path
