"""Refine training-camera geometry from RGB-D feature tracks in the shared metric object frame."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import cv2
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.spatial.transform import Rotation


def tracked_offsets(i, j, views, images, corners):
    src, dst = views[i], views[j]
    uv = corners[i]
    if uv is None or len(uv) < 16:
        return None
    pix = uv[:, 0]
    x, y = np.rint(pix).astype(int).T
    ks, kt = src.intrinsic.copy(), dst.intrinsic.copy()
    ks[:2, 2] -= 0.5
    kt[:2, 2] -= 0.5
    ray = np.c_[pix, np.ones(len(x))] @ np.linalg.inv(ks).T
    obj = (ray * src.depth_m[y, x, None]) @ src.camera_to_asset[
        :3, :3
    ].T + src.camera_to_asset[:3, 3]
    cam = (obj - dst.camera_to_asset[:3, 3]) @ dst.camera_to_asset[:3, :3]
    projection = cam @ kt.T
    h, w = images[j].shape
    good = cam[:, 2] > 0.1
    pr = projection[:, :2] / np.maximum(0.1, projection[:, 2:])
    good &= (pr[:, 0] >= 3) & (pr[:, 1] >= 3) & (pr[:, 0] < w - 3) & (pr[:, 1] < h - 3)
    if good.sum() < 16:
        return None
    uv, obj, cam, pr = uv[good], obj[good], cam[good], pr[good].astype(np.float32)
    options = dict(flags=cv2.OPTFLOW_USE_INITIAL_FLOW, winSize=(19, 19), maxLevel=3)
    a, b = images[i], images[j]
    tracked, ok, _ = cv2.calcOpticalFlowPyrLK(a, b, uv, pr[:, None].copy(), **options)
    reverse, back, _ = cv2.calcOpticalFlowPyrLK(b, a, tracked, uv.copy(), **options)
    observed = tracked[:, 0]
    x, y = np.rint(observed).astype(int).T
    good = ok[:, 0].astype(bool) & back[:, 0].astype(bool)
    good &= np.linalg.norm(reverse[:, 0] - uv[:, 0], axis=1) < 0.8
    good &= (x >= 0) & (y >= 0) & (x < w) & (y < h)
    x, y = np.clip(x, 0, w - 1), np.clip(y, 0, h - 1)
    good &= dst.mask[y, x] & (np.abs(dst.depth_m[y, x] - cam[:, 2]) < 0.16)
    residual = observed - pr
    good &= np.linalg.norm(residual, axis=1) < 24
    if good.sum() < 16:
        return None
    obj, cam, pr, residual = (v[good] for v in (obj, cam, pr, residual))
    camera_jacobian = (kt[:2] - pr[:, :, None] * kt[2]) / cam[:, 2, None, None]
    translation = camera_jacobian @ dst.camera_to_asset[:3, :3].T
    # A left world-frame perturbation displaces p by w cross p + t.
    rotation = np.cross(obj[:, None, :], translation)
    return i, j, np.concatenate((rotation, translation), axis=2), residual


def solve_offsets(pairs, count):
    jacobians, offsets, columns, test = [], [], [], []
    for i, j, jac, offset in pairs:
        jacobians.append(np.concatenate((jac, -jac), axis=2))
        offsets.append(offset)
        columns.append(
            np.broadcast_to(
                np.r_[6 * i : 6 * i + 6, 6 * j : 6 * j + 6], (len(jac), 2, 12)
            )
        )
        # Keep a reproducible quarter of tracks out of the solve for its own diagnostic.
        test.append(np.arange(len(jac)) % 4 == 3)
    jac = np.concatenate(jacobians).reshape(-1, 12)
    target = np.concatenate(offsets).ravel()
    ids = np.concatenate(columns).reshape(-1, 12)
    held = np.repeat(np.concatenate(test), 2)
    mat = sparse.csr_matrix(
        (jac.ravel(), (np.repeat(np.arange(len(jac)), 12), ids.ravel())),
        shape=(len(jac), 6 * count),
    )
    A, b = mat[~held], target[~held]
    # Zero-centred priors keep absolute pose tied to the recorded coordinate frame.
    prior = sparse.diags(np.tile([1 / 0.002**2] * 3 + [1 / 0.005**2] * 3, count))
    delta = np.zeros(6 * count)
    for _ in range(4):
        error = (A @ delta - b).reshape(-1, 2)
        weight = np.repeat(
            np.minimum(1, 2.0 / np.maximum(np.linalg.norm(error, axis=1), 1e-6)), 2
        )
        atw = A.T.multiply(weight).tocsr()
        delta = spsolve((atw @ A + prior).tocsc(), atw @ b)
    d = delta.reshape(count, 6)
    # Guard an isolated low-parallax camera with insufficient depth leverage.
    ratio = np.maximum(
        np.linalg.norm(d[:, :3], axis=1) / np.deg2rad(2),
        np.linalg.norm(d[:, 3:], axis=1) / 0.08,
    )
    d /= np.maximum(1.0, ratio)[:, None]
    before = np.linalg.norm(target[held].reshape(-1, 2), axis=1)
    after = np.linalg.norm(
        (mat[held] @ d.ravel() - target[held]).reshape(-1, 2), axis=1
    )
    return d, float(np.median(before)), float(np.median(after))


def align_training(views):
    """Use only training photographs, depth and poses. Returned poses stay local to the fit."""
    images = [cv2.cvtColor(v.rgb, cv2.COLOR_RGB2GRAY) for v in views]
    kernel = np.ones((7, 7), np.uint8)
    corners = [
        cv2.goodFeaturesToTrack(
            im,
            180,
            0.012,
            7,
            mask=cv2.erode((v.mask & (v.depth_m > 0)).astype("uint8"), kernel),
        )
        for im, v in zip(images, views)
    ]
    pairs = {
        (i, j) for i in range(len(views)) for j in (i + 1, i + 4) if j < len(views)
    }
    centers = np.array([v.camera_to_asset[:3, 3] for v in views])
    for i, origin in enumerate(centers):
        dist = np.linalg.norm(centers - origin, axis=1)
        dist[np.abs(np.arange(len(views)) - i) < 12] = np.inf
        j = int(dist.argmin())
        if dist[j] < 1.25:
            pairs.add((min(i, j), max(i, j)))

    def tracks(pair):
        return tracked_offsets(*pair, views, images, corners)

    with ThreadPoolExecutor(max_workers=4) as executor:
        tracks = [v for v in executor.map(tracks, sorted(pairs)) if v is not None]
    report = dict(
        training_pairs=len(tracks),
        feature_tracks=sum(len(pair[2]) for pair in tracks),
        applied=False,
    )
    if not tracks:
        return views, report
    delta, before, after = solve_offsets(tracks, len(views))
    report.update(
        median_crosschecked_residual_before_px=before,
        median_crosschecked_residual_after_px=after,
    )
    if before - after < 0.10:
        return views, report
    corrections = []
    aligned = []
    for v, d in zip(views, delta):
        corr = np.eye(4)
        corr[:3, :3] = Rotation.from_rotvec(d[:3]).as_matrix()
        corr[:3, 3] = d[3:]
        corrections.append(
            dict(
                frame_id=v.frame_id,
                rotation_vector_rad=d[:3].tolist(),
                translation_m=d[3:].tolist(),
            )
        )
        aligned.append(replace(v, camera_to_asset=corr @ v.camera_to_asset))
    report.update(applied=True, corrections=corrections)
    return aligned, report
