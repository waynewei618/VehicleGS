"""Comparable foreground descriptors for photographs and Gaussian renders."""

from dataclasses import dataclass
from itertools import combinations

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter


# All dimension arrays use the published library order: width, length, height (m).
TOLERANCE = np.array([0.15, 0.30, 0.15])
VISUAL_LIMITS = np.array([0.85, 0.90, 0.90])
SIDE = 64


def level_view(rgb, mask, roll):
    height, width = mask.shape
    rot = cv2.getRotationMatrix2D((width / 2, height / 2), roll, 1)
    return (
        cv2.warpAffine(rgb, rot, (width, height)),
        cv2.warpAffine(mask.astype("uint8"), rot, (width, height), flags=cv2.INTER_NEAREST) != 0,
    )


def view_features(rgb, mask):
    """Aspect-preserving crop, silhouette, interior gradients and body-colour histogram."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype("uint8"))
    if count < 2:
        return None
    part = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    x, y, w, h, area = stats[part]
    if min(w, h) < 12 or area < 180 or area < 0.85 * mask.sum():
        return None
    if x == 0 or y == 0 or x + w == mask.shape[1] or y + h == mask.shape[0]:
        return None  # A clipped silhouette cannot establish an external outline.
    scale = (SIDE - 4) / max(w, h)
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    crop = rgb[y : y + h, x : x + w]
    inside = (labels[y : y + h, x : x + w] == part).astype("uint8")
    crop = cv2.resize(crop, size, interpolation=cv2.INTER_AREA)
    inside = cv2.resize(inside, size, interpolation=cv2.INTER_NEAREST)
    image = np.zeros((SIDE, SIDE, 3), np.uint8)
    mask = np.zeros((SIDE, SIDE), np.uint8)
    left, top = (SIDE - size[0]) // 2, (SIDE - size[1]) // 2
    region = np.s_[top : top + size[1], left : left + size[0]]
    image[region], mask[region] = crop, inside

    interior = cv2.erode(mask, np.ones((3, 3), np.uint8)).astype(bool)
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32)
    dx, dy = (cv2.Sobel(gray, cv2.CV_32F, i, 1 - i, ksize=3) for i in (1, 0))
    mag, angle = cv2.cartToPolar(dx, dy, angleInDegrees=True)
    yy, xx = np.indices(mask.shape)
    grid = (yy // 16 * 4 + xx // 16) * 8
    bins = grid + (angle % 180 / 22.5).astype(int).clip(0, 7)
    feature = np.bincount(bins[interior], weights=mag[interior], minlength=128)
    feature = np.sqrt(feature)  # Hellinger-normalized, unsigned gradient histogram.
    norm = np.linalg.norm(feature)
    if norm < 1e-6:
        return None
    # The middle bodywork strip suppresses windows, road and black tyres in both domains.
    paint = interior & (yy >= top + 0.42 * size[1]) & (yy < top + 0.78 * size[1])
    if paint.sum() < 24:
        return None
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)[paint]
    hist, _ = np.histogramdd(lab, bins=(12, 10, 10), range=[(0, 256)] * 3)
    # Smooth adjacent bins to reduce small exposure and white-balance changes.
    hist = gaussian_filter(hist, sigma=(0.8, 0.55, 0.55))
    return (
        mask.astype(bool),
        (feature / norm).astype("float32"),
        np.sqrt(hist.ravel() / hist.sum()).astype("float32"),
    )


@dataclass
class Descriptor:
    wlh: np.ndarray
    error: np.ndarray
    angles: np.ndarray
    masks: np.ndarray
    features: np.ndarray
    colors: np.ndarray
    cameras: tuple = ()  # Only live raw observations need their original camera matrices.

    @classmethod
    def from_views(cls, wlh, error, views):
        return cls(
            np.asarray(wlh, float),
            np.asarray(error, float),
            np.array([a for a, _ in views], float).reshape(-1, 2),
            np.array([v[0] for _, v in views], bool).reshape(-1, SIDE, SIDE),
            np.array([v[1] for _, v in views], np.float32).reshape(-1, 128),
            np.array([v[2] for _, v in views], np.float32).reshape(-1, 1200),
        )

    def save(self, path):
        with open(path, "wb") as stream:
            np.savez_compressed(stream, **{k: v for k, v in vars(self).items() if k != "cameras"})

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            result = cls(**{key: data[key] for key in cls.__annotations__ if key != "cameras"})
        n = len(result.angles)
        if (
            result.wlh.shape != (3,)
            or result.error.shape != (3,)
            or result.angles.shape != (n, 2)
            or result.masks.shape != (n, SIDE, SIDE)
            or result.masks.dtype != bool
            or result.features.shape != (n, 128)
            or result.colors.shape != (n, 1200)
            or not all(np.isfinite(a).all() for a in (result.angles, result.features, result.colors))
            or np.any(result.error < 0)
        ):
            raise ValueError(f"Invalid vehicle descriptor: {path}")
        return result


def angular_distance(a, b):
    return np.abs((a - b + 180) % 360 - 180)


def paired_score(observed, reference, pairs, reversal):
    if not any(
        angular_distance(observed.angles[i, 0], observed.angles[k, 0]) >= 50
        and angular_distance(reference.angles[j, 0], reference.angles[m, 0]) >= 50
        for (i, j), (k, m) in combinations(pairs, 2)
    ):
        return None
    scores = []
    for i, j in pairs:
        a, b = observed.masks[i], reference.masks[j]
        scores.append(
            [
                np.count_nonzero(a & b) / max(1, np.count_nonzero(a | b)),
                observed.features[i] @ reference.features[j],
                observed.colors[i] @ reference.colors[j],
            ]
        )
    if np.all(np.asarray(scores) >= VISUAL_LIMITS):
        return float(np.mean(scores)), dict(
            heading_offset_deg=reversal,
            scores=np.asarray(scores).tolist(),
            views=[[observed.angles[i].tolist(), reference.angles[j].tolist()] for i, j in pairs],
        )
    return None


def visual_score(observed, reference):
    if min(len(observed.angles), len(reference.angles)) < 2:
        return None
    best = None
    for reversal in (0, 180):  # One vehicle heading for every observation.
        az = angular_distance(observed.angles[:, None, 0] + reversal, reference.angles[None, :, 0])
        el = np.abs(observed.angles[:, None, 1] - reference.angles[None, :, 1])
        cost = np.where((az <= 15) & (el <= 12), np.hypot(az, el), np.inf)
        pairs = []
        while np.isfinite(cost).any():
            i, j = np.unravel_index(cost.argmin(), cost.shape)
            pairs.append((i, j))
            cost[i, :] = np.inf
            cost[:, j] = np.inf
        result = paired_score(observed, reference, pairs, reversal)
        if result and (best is None or result[0] > best[0]):
            best = result
    return best


def compare(group, observed, representatives, compare_views=None):
    decision = dict(status="needs_build", reason="size_not_covered", size_candidates=0)
    if group is None:
        return dict(decision, reason="unclassified")
    if (
        not np.isfinite(observed.wlh).all()
        or np.any(observed.wlh <= 0)
        or not np.all(observed.error <= TOLERANCE)
    ):
        return dict(decision, reason="uncertain_dimensions")
    separated_views = any(angular_distance(a, b) >= 50 for a, b in combinations(observed.angles[:, 0], 2))
    matches, borderline = [], False
    for asset_id, (body_group, reference) in representatives.items():
        if group != body_group:
            continue
        delta = np.abs(observed.wlh - reference.wlh)
        # An uncertainty interval crossing any limit cannot justify skipping a build.
        if not np.all(delta + observed.error + reference.error <= TOLERANCE + 1e-9):
            borderline |= bool(np.all(delta <= TOLERANCE + 1e-9))
            continue
        decision["size_candidates"] += 1
        if not separated_views:
            continue
        visual = compare_views(asset_id, observed) if compare_views else visual_score(observed, reference)
        if visual is not None:
            score, evidence = visual
            matches.append(
                (
                    float(np.max(delta / TOLERANCE)),
                    -score,
                    asset_id,
                    dict(delta_wlh_m=delta.tolist(), **evidence),
                )
            )
    if matches:
        _, _, asset_id, evidence = min(matches, key=lambda m: m[:3])
        return dict(decision, status="similar", reason="matched", asset_id=asset_id, comparison=evidence)
    if decision["size_candidates"]:
        decision["reason"] = "visual_match_unconfirmed" if separated_views else "insufficient_views"
    elif borderline:
        decision["reason"] = "uncertain_dimensions"
    return decision
