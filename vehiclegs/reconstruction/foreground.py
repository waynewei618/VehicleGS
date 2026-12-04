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


def nearby_annotation_support(source_rgb, source_mask, rgb):
    """Transport a checked outline only where the two RGB flows and brightness agree."""
    old = cv2.cvtColor(cv2.resize(source_rgb, None, fx=0.5, fy=0.5), cv2.COLOR_RGB2GRAY)
    new = cv2.cvtColor(
        cv2.resize(rgb, (old.shape[1], old.shape[0])), cv2.COLOR_RGB2GRAY
    )
    flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    forward = flow.calc(old, new, None)
    back = flow.calc(new, old, None)
    y, x = np.indices(new.shape, dtype=np.float32)
    pre_x, pre_y = x + back[..., 0], y + back[..., 1]

    def transfer(a, interp=cv2.INTER_LINEAR):
        return cv2.remap(a, pre_x, pre_y, interp, borderMode=cv2.BORDER_CONSTANT)

    cycle = np.linalg.norm(back + transfer(forward), axis=2)
    grey_delta = abs(new.astype(float) - transfer(old).astype(float))
    mask = cv2.resize(
        source_mask.astype(np.uint8), old.shape[::-1], interpolation=cv2.INTER_NEAREST
    )
    keep = (transfer(mask, cv2.INTER_NEAREST) > 0) & (cycle < 2.5) & (grey_delta < 40)
    return cv2.resize(
        keep.astype(np.uint8), rgb.shape[1::-1], interpolation=cv2.INTER_NEAREST
    ).astype(bool)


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
        self.cache = {}
        self.flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
        seed_points = np.concatenate([v[2] for v in anchors.values()])
        # The capture can span a long truck, an open cart, or a compact passenger car.
        # This loose radius only rejects remote depth. Final clipping uses measured dimensions.
        self.center = np.median(seed_points, axis=0)
        self.radius = max(
            2.5,
            np.quantile(np.linalg.norm(seed_points - self.center, axis=1), 0.985) * 1.8,
        )
        self.all_points = seed_points[:: max(1, len(seed_points) // 10000)]

    def remember(self, frame, rgb, mask, xyz, depth):
        points = observed_surface(xyz, depth, mask)
        distances = np.linalg.norm(points - self.center, axis=1)
        points = points[distances < self.radius]
        if len(points) < 40:
            return
        self.radius = max(
            self.radius,
            min(float(np.quantile(distances, 0.93)) * 1.15, self.radius + 0.15),
        )
        gray = cv2.cvtColor(cv2.resize(rgb, None, fx=0.5, fy=0.5), cv2.COLOR_RGB2GRAY)
        self.cache[frame] = (gray, mask, points[:: max(1, len(points) // 3000)])
        # Only the last accepted view on each side of each seed is needed for tracking.
        origin = self.parent[frame]
        sign = np.sign(self.index[frame] - self.index[origin])
        for f in list(self.cache):
            if (
                f != frame
                and f not in self.anchors
                and self.parent[f] == origin
                and np.sign(self.index[f] - self.index[origin]) == sign
            ):
                del self.cache[f]

    def predict(
        self,
        frame,
        rgb,
        K,
        pose,
        semantic=None,
        *,
        isolate_instance=False,
        metric_support=None,
    ):
        import torch

        source = min(self.cache, key=lambda f: abs(self.index[frame] - self.index[f]))
        prev_gray, prior, world = self.cache[source]
        h, w = rgb.shape[:2]
        gray = cv2.cvtColor(
            cv2.resize(rgb, (prev_gray.shape[1], prev_gray.shape[0])),
            cv2.COLOR_RGB2GRAY,
        )
        # Backward optical flow maps the previous accepted silhouette into this view.
        flow = self.flow.calc(gray, prev_gray, None)
        yy, xx = np.indices(gray.shape, dtype=np.float32)
        prior_small = cv2.resize(
            prior.astype(np.uint8),
            (gray.shape[1], gray.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        )
        moved = cv2.remap(
            prior_small, xx + flow[..., 0], yy + flow[..., 1], cv2.INTER_NEAREST
        )
        moved = cv2.resize(moved, (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
        support = np.zeros((h, w), np.uint8)
        uv = reproject(world, K, pose, rgb.shape)
        if len(uv):
            support[uv[:, 1], uv[:, 0]] = 1
        support = cv2.dilate(support, np.ones((11, 11), np.uint8)).astype(bool)
        # Large jumps have little usable optical flow; the recent static object's
        # reprojected points still locate the right instance in the new camera.
        if not support.any():
            uv = reproject(self.all_points, K, pose, rgb.shape)
            if len(uv):
                support[uv[:, 1], uv[:, 0]] = 1
        if metric_support is not None:
            # Current measured depth in a training-annotated metric envelope is
            # available even when the temporal track has drifted behind an object.
            support = metric_support
            moved = metric_support
        if not support.any():
            return None
        if semantic is not None:
            # Use the whole recognized vehicle as long as it covers the geometrically
            # reprojected recent surface. Remaining touching objects are removed by
            # multiview metric refinement before this view is published.
            agreement = (semantic & support).sum() / max(1, support.sum())
            overlap = (semantic & moved).sum() / max(
                1, min(semantic.sum(), moved.sum())
            )
            if not isolate_instance and agreement > 0.25 and overlap > 0.35:
                return semantic
        seed = support & moved
        if seed.sum() < 50:
            seed = support
        y, x = np.where(seed)
        halo = max(10.0, 0.18 * max(x.max() - x.min(), y.max() - y.min()))
        y0, x0 = np.where(moved)
        if len(y0) and (moved & support).sum() > 0.12 * support.sum():
            x = np.r_[x, x0]
            y = np.r_[y, y0]
        box = np.array(
            [
                max(0, x.min() - halo),
                max(0, y.min() - halo),
                min(w - 1, x.max() + halo),
                min(h - 1, y.max() + halo),
            ],
            np.float32,
        )
        interior = cv2.distanceTransform(seed.astype(np.uint8), cv2.DIST_L2, 3)
        prompts = []
        for _ in range(4):
            y, x = np.unravel_index(np.argmax(interior), interior.shape)
            if interior[y, x] < 1.5:
                break
            prompts.append([x, y])
            cv2.circle(
                interior,
                (x, y),
                int(max(10, 0.15 * max(box[2] - box[0], box[3] - box[1]))),
                0,
                -1,
            )
        if not prompts:
            return None
        with torch.inference_mode():
            self.predictor.set_image(rgb)
            masks, quality, _ = self.predictor.predict(
                point_coords=np.array(prompts, np.float32),
                point_labels=np.ones(len(prompts), np.int32),
                box=box,
                multimask_output=True,
            )
        # One positive prompt may fall on an accessory. Rank whole-object hypotheses
        # against both independent metric support and the recent 2-D outline.
        scores = []
        for mask, q in zip(masks, quality):
            overlap = (mask & moved).sum() / max(1, (mask | moved).sum())
            coverage = (mask & support).sum() / max(1, support.sum())
            scores.append(0.45 * overlap + 0.35 * coverage + 0.20 * float(q))
        best = int(np.argmax(scores))
        if semantic is not None and not np.any(semantic & masks[best]):
            return None
        if metric_support is not None:
            close = cv2.dilate(
                metric_support.astype(np.uint8), np.ones((41, 41), np.uint8)
            ).astype(bool)
            interior = cv2.erode(
                metric_support.astype(np.uint8), np.ones((5, 5), np.uint8)
            ).astype(bool)
            return (masks[best] & close) | interior
        return masks[best].copy() if scores[best] > 0.42 else None


def predictor_path(model_dir):
    path = Path(model_dir) / "sam_vit_b_01ec64.pth"
    if not path.is_file():
        path = Path(model_dir).parent / "SAM-ViT-B" / "sam_vit_b_01ec64.pth"
    if not path.is_file():
        raise FileNotFoundError(f"Missing SAM ViT-B weights: {path}")
    return path
