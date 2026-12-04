"""Recover extra measured surfaces between consecutive training photographs."""

from dataclasses import replace
import json
import re
from zipfile import ZipFile

import numpy as np
from scipy.spatial import cKDTree

from .data import downsample, metric_depth, points_in_world, rotate_calibration


def middle_frames(paired, train, depths):
    """Only a raw depth strictly between two consecutive accepted training RGBs is eligible."""
    eligible = []
    for left, right in zip(paired, paired[1:]):
        if left not in train or right not in train:
            continue
        lo, hi = int(left), int(right)
        options = [str(i).zfill(len(left)) for i in range(lo + 1, hi)]
        options = [i for i in options if i in depths]
        if options:
            eligible.append(
                (left, min(options, key=lambda i: abs(2 * int(i) - lo - hi)), right)
            )
    return eligible


def sample_view(view, points):
    camera = (points - view.camera_to_asset[:3, 3]) @ view.camera_to_asset[:3, :3]
    z = camera[:, 2]
    projected = camera @ view.intrinsic.T
    uv = np.floor(projected[:, :2] / np.maximum(z[:, None], 0.01)).astype(int)
    h, w = view.mask.shape
    x, y = uv.T
    valid = (z > 0.05) & (x >= 0) & (y >= 0) & (x < w) & (y < h)
    x, y = np.clip(x, 0, w - 1), np.clip(y, 0, h - 1)
    depth = view.depth_m[y, x]
    valid &= view.mask[y, x] & ((depth == 0) | (abs(z - depth) <= 0.14))
    return valid, view.rgb[y, x]


def add_intermediate_depth(capture):
    meta = capture.evidence
    prefix = meta["capture_key"] + "/"
    train = {v.frame_id: v for v in capture.views}
    xyz, colors, used = [], [], []
    with ZipFile(meta["archive"]) as raw:

        def ids(pattern):
            match = re.compile(re.escape(prefix) + pattern).fullmatch
            return {m[1] for name in raw.NameToInfo if (m := match(name))}

        depths = ids(r"depth_(\d+)\.png")
        poses = ids(r"frame_(\d+)\.json")
        colors_available = ids(r"frame_(\d+)\.jpg")
        paired = sorted(depths & poses & colors_available)
        triples = middle_frames(paired, train, depths & poses & ids(r"conf_(\d+)\.png"))
        for left, frame, right in triples:
            source = json.loads(raw.read(prefix + "frame_" + frame + ".json"))
            k = np.asarray(source["intrinsics"]).reshape(3, 3)
            neighbour = json.loads(raw.read(prefix + "frame_" + left + ".json"))
            reference_k = np.asarray(neighbour["intrinsics"]).reshape(3, 3)
            k[:2] *= (
                train[left].intrinsic.diagonal()[:2] / reference_k.diagonal()[:2]
            )[:, None]
            pose = (
                np.asarray(meta["asset_from_world"])
                @ np.asarray(source["cameraPoseARFrame"]).reshape(4, 4)
                @ np.diag([1, -1, -1, 1])
            )
            rotated = (
                meta.get("raster_alignment", {}).get("depth_and_camera_rotation_deg")
                == 180
            )
            if rotated:
                k, pose = rotate_calibration(k, pose, train[left].mask.shape)
            depth = metric_depth(raw, prefix, frame, rotated, minimum_confidence=2)
            points = points_in_world(depth, k, pose, train[left].mask.shape)
            keep = depth > 0
            keep &= np.all(abs(points) < capture.dimensions_wlh_m / 2 + 0.035, axis=-1)
            points = points[keep]
            a, ca = sample_view(train[left], points)
            b, cb = sample_view(train[right], points)
            # Strong colour disagreement across the two training views often indicates an occluder.
            valid = a & b & (np.abs(ca.astype(float) - cb).mean(axis=1) < 32)
            if np.any(valid):
                xyz.append(points[valid].astype(np.float32))
                colors.append(
                    ((ca[valid].astype(np.uint16) + cb[valid]) // 2).astype(np.uint8)
                )
                used.append(frame)
    if xyz:
        extra, rgb = downsample(np.concatenate(xyz), np.concatenate(colors), 0.014)
        nearest = cKDTree(capture.xyz).query(extra, workers=4)[0]
        valid = (nearest > 0.016) & (nearest < 0.24)
        extra, rgb = extra[valid], rgb[valid]
        capture = replace(
            capture,
            xyz=np.concatenate((capture.xyz, extra)),
            colors=np.concatenate((capture.colors, rgb)),
        )
    return capture, {
        "depth_only_training_frames": used,
        "added_points": len(extra) if xyz else 0,
    }
