"""Score explicitly selected independent real photographs using a frozen direct model."""

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from .compare import checked_partition, frame_metrics, render
from ..assets import model_inputs
from ..reconstruction.data import load_view


def interior_residual(view, rgb, alpha):
    # Evaluate the same well-covered pixels for every shift. Sampling at stride four
    # reduces dispatch and keeps the diagnostic unrelated to the formal pixel sum.
    supported = cv2.erode(
        (view.mask & (alpha >= 0.5)).astype(np.uint8),
        np.ones((11, 11), np.uint8),
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    y, x = np.nonzero(supported[::4, ::4])
    y, x = y * 4, x * 4
    if len(y) < 30:
        return dict(
            sample_pixels=len(y),
            rgb_offset=None,
            offset_mse_reduction=None,
            best_shift_xy_px=None,
            shift_mse_reduction=None,
        )
    actual = view.rgb[y, x].astype(np.float32) / 255
    delta = actual - rgb[y, x]
    mse = float(np.square(delta).mean())
    offset = delta.mean(axis=0)
    best, shift = mse, (0, 0)
    for dy in range(-3, 4):
        for dx in range(-3, 4):
            loss = float(np.square(actual - rgb[y + dy, x + dx]).mean())
            if loss < best:
                best, shift = loss, (dx, dy)
    return dict(
        sample_pixels=len(y),
        rgb_offset=offset.tolist(),
        offset_mse_reduction=float(np.square(offset).mean() / mse) if mse else 0.0,
        best_shift_xy_px=shift,
        shift_mse_reduction=1.0 - best / mse if mse else 0.0,
    )


def direct_source(prepared, direct, frame_ids, gpu, *, training_review=False):
    prepared, direct = Path(prepared), Path(direct)
    capture_bytes = (prepared / "capture.json").read_bytes()
    capture = json.loads(capture_bytes)
    asset = json.loads((direct / "asset.json").read_text())
    fit_bytes = (direct / asset["training_report"]).read_bytes()
    fit = json.loads(fit_bytes)
    key = capture["capture_key"]
    digest = hashlib.sha256(capture_bytes).hexdigest()
    if any(r["capture_key"] != key for r in (fit, asset)) or (
        fit.get("prepared_manifest_sha256", digest) != digest
    ):
        raise ValueError(f"Frozen weight and prepared data disagree for {key}")
    checked_partition(capture, fit)
    requested = list(frame_ids)
    source_rows = capture["train"] if training_review else capture["holdout"]
    labels = {row["frame_id"]: row for row in source_rows}
    if (
        not requested
        or len(set(requested)) != len(requested)
        or not set(requested) <= set(labels)
    ):
        raise ValueError(
            "Scoring requires unique frames from the selected capture split"
        )
    if set(requested).intersection(capture.get("split_excluded_neighbors", [])):
        raise ValueError("A guard frame was requested as an independent observation")
    device = torch.device("cuda", gpu)
    torch.cuda.set_device(device)
    torch.set_num_threads(2)
    model, transform, _ = model_inputs(direct, asset, device)
    binding = dict(
        capture_key=key,
        prepared_manifest_sha256=digest,
        training_report_sha256=hashlib.sha256(fit_bytes).hexdigest(),
        checkpoint=str(direct.resolve() / asset["checkpoint"]),
        checkpoint_bytes=(direct / asset["checkpoint"]).stat().st_size,
        recipe=fit.get("recipe", "baseline"),
        budget=asset["budget"],
        gaussians=asset["gaussians"],
        steps=fit["steps"],
        training_seconds=fit["seconds"],
        peak_cuda_allocated_bytes=fit["peak_cuda_allocated_bytes"],
        training_frames=len(fit["training_frames"]),
        input_dimensions_wlh_m=asset["dimensions_wlh_m"],
        visible_dimensions_wlh_m=asset["visible_geometry"]["dimensions_wlh_m"],
        asset_from_world=capture["asset_from_world"],
    )

    def views():
        for frame in requested:
            v = load_view(prepared, labels[frame])
            h, w = v.mask.shape
            tensors = render(
                model,
                [np.linalg.solve(v.camera_to_asset, transform)],
                [v.intrinsic],
                w,
                h,
            )
            rgb, alpha, depth = [t[0].cpu().numpy() for t in tensors]
            metrics = frame_metrics(v, rgb, alpha, depth)
            metrics["interior_residual"] = interior_residual(v, rgb, alpha)
            yield v, rgb, alpha, metrics

    return binding, views()


def score_direct(prepared, direct, frame_ids, gpu):
    """Only load the selected photographs. Development and final sets can be scored separately."""
    result, views = direct_source(prepared, direct, frame_ids, gpu)
    result["per_frame"] = {v.frame_id: metrics for v, _, _, metrics in views}
    return result
