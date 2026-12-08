"""Finalize metric object coordinates from connected returns and the observed road surface."""

import json
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np


def measured_ground(samples, dimensions, expected_bottom):
    """Fit nearby ground in metres, retaining the observed bottom when support is weak."""
    clouds = []
    for xyz, mask in samples:
        h, w = xyz.shape[:2]
        outside = ~cv2.dilate(
            cv2.resize(mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST),
            np.ones((3, 3), np.uint8),
        ).astype(bool)
        p = xyz[outside & np.isfinite(xyz).all(axis=2)]
        half = np.asarray(dimensions)[:2] / 2
        relative = np.abs(p[:, :2]) - half
        # Forward/rear and both side strips around the object, only near axle height.
        strip = (relative.max(axis=1) > -0.15) & (relative.max(axis=1) < 1.25)
        strip &= (p[:, 2] > expected_bottom - 0.65) & (p[:, 2] < expected_bottom + 0.35)
        q = p[strip]
        if len(q) > 40:
            clouds.append(q[:: max(1, len(q) // 600)])
    if len(clouds) < 4:
        return None
    data = np.concatenate(clouds)
    edges = np.arange(expected_bottom - 0.67, expected_bottom + 0.38, 0.035)
    hist, _ = np.histogram(data[:, 2], edges)
    idx = int(np.argmax(hist))
    level = np.mean(edges[idx : idx + 2])
    ok = abs(data[:, 2] - level) < 0.12
    if ok.sum() < 200:
        return None
    design = np.c_[data[:, :2], np.ones(len(data))]
    for _ in range(3):
        coeff = np.linalg.lstsq(design[ok], data[ok, 2], rcond=None)[0]
        ok = np.abs(design @ coeff - data[:, 2]) < 0.065
    if ok.sum() < 200 or ok.mean() < 0.3 or np.linalg.norm(coeff[:2]) > 0.25:
        return None
    if np.any(
        np.ptp(np.quantile(data[ok, :2], [0.05, 0.95], axis=0), axis=0)
        < np.minimum(1.0, np.asarray(dimensions[:2]) * 0.55)
    ):
        return None
    return dict(
        z_at_center_m=float(coeff[2]),
        slope_xy=coeff[:2].tolist(),
        support_points=int(ok.sum()),
        nearby_ground_views=len(clouds),
        median_residual_m=float(np.median(np.abs(design[ok] @ coeff - data[ok, 2]))),
    )


def distant_car_fragments(xyz, dimensions):
    """Identify disconnected training returns well beyond the measured passenger-car body."""
    from .data import vehicle_component

    far = np.any(np.abs(xyz) > np.asarray(dimensions) / 2 + 0.45, axis=1)
    if far.all():
        return np.zeros(len(xyz), dtype=bool)
    if far.any():
        far &= ~vehicle_component(xyz, [xyz[~far]])
    return far


def finalize_geometry(prepared):
    from .data import metric_depth, points_in_world

    prepared = Path(prepared)
    manifest = prepared / "capture.json"
    meta = json.loads(manifest.read_text())
    if "final_metric_frame" in meta:
        return meta
    dimensions = np.array(meta["dimensions_wlh_m"], float)
    with np.load(prepared / "points.npz") as file:
        xyz, colors = file["xyz"], file["colors"]
    if meta["family"] is None:
        bounds = np.quantile(xyz, [0.002, 0.998], axis=0)
    else:
        from vehiclegs.captures import visible_bounds

        bounds = visible_bounds(xyz)
    indices = np.unique(
        np.linspace(0, len(meta["train"]) - 1, min(16, len(meta["train"])), dtype=int)
    )
    with ZipFile(meta["archive"]) as raw:

        def surrounding():
            for idx in indices:
                row = meta["train"][idx]
                frame = row["frame_id"]
                base = meta["capture_key"] + "/"
                rotated = (
                    meta.get("raster_alignment", {}).get(
                        "depth_and_camera_rotation_deg"
                    )
                    == 180
                )
                depth = metric_depth(raw, base, frame, rotated)
                with np.load(prepared / "views" / (frame + ".npz")) as view:
                    mask = view["mask"]
                    cloud = points_in_world(
                        depth,
                        view["intrinsic"],
                        view["camera_to_asset"],
                        mask.shape,
                    )
                    cloud[depth == 0] = np.nan
                    yield cloud, mask

        ground = measured_ground(surrounding(), dimensions, bounds[0, 2])
    # A permissive silhouette volume can extend below the road. The lower
    # extent is always observed depth, clipped only if a reliable road supports it.
    low = float(bounds[0, 2])
    if ground is not None:
        min_ground = ground["z_at_center_m"] - np.dot(
            np.abs(ground["slope_xy"]), np.ptp(bounds, axis=0)[:2] / 2
        )
        low = max(low, min_ground - 0.025)
        ground["lower_contact_limit_m"] = float(min_ground - 0.025)
    high = float(bounds[1, 2])
    if meta.get("training_silhouette_shell_samples"):
        high = max(high, dimensions[2] / 2)
    verified = bounds.copy()
    verified[:, 2] = [low, high]
    shift = verified.mean(axis=0)
    new_dimensions = np.ptp(verified, axis=0)
    xyz_new = (xyz.astype(float) - shift).astype(np.float32)
    transform = np.eye(4)
    transform[:3, 3] = -shift
    # A refit that does not move the previously published support by a depth
    # sample (2 cm) need not relabel an otherwise identical object coordinate frame.
    if np.max(np.abs(verified - np.stack([-dimensions / 2, dimensions / 2]))) < 0.02:
        shift = np.zeros(3)
        transform = np.eye(4)
        xyz_new = xyz
        new_dimensions = dimensions
    test_points = np.linspace(0, len(xyz) - 1, min(97, len(xyz)), dtype=int)
    max_camera_err = 0.0
    max_pixel_err = 0.0
    if np.any(shift):
        for row in meta["train"] + meta["holdout"]:
            path = prepared / "views" / (row["frame_id"] + ".npz")
            with np.load(path) as saved:
                arrays = {k: saved[k] for k in saved.files}
            before = arrays["camera_to_asset"]
            after = transform @ before
            old_cam = (xyz[test_points] - before[:3, 3]) @ before[:3, :3]
            new_cam = (xyz_new[test_points] - after[:3, 3]) @ after[:3, :3]
            max_camera_err = max(max_camera_err, float(np.max(abs(new_cam - old_cam))))
            K = arrays["intrinsic"]
            uv0 = old_cam @ K.T
            uv1 = new_cam @ K.T
            ok = uv0[:, 2] > 0.1
            if np.any(ok):
                a = uv0[ok, :2] / uv0[ok, 2:]
                b = uv1[ok, :2] / uv1[ok, 2:]
                h, w = arrays["mask"].shape
                inside = (a[:, 0] >= 0) & (a[:, 0] < w) & (a[:, 1] >= 0) & (a[:, 1] < h)
                if np.any(inside):
                    max_pixel_err = max(
                        max_pixel_err, float(np.max(abs(a[inside] - b[inside])))
                    )
            arrays["camera_to_asset"] = after
            if "registered_camera_to_asset" in arrays:
                arrays["registered_camera_to_asset"] = transform @ arrays["registered_camera_to_asset"]
            np.savez_compressed(path, **arrays)
    if max_camera_err > 1.0e-5 or max_pixel_err > 0.005:
        raise ValueError(
            f"Metric frame update changed RGB-D correspondence: {max_camera_err} m, {max_pixel_err} pixels"
        )
    removed = 0
    selection = meta.get("automatic_selection", {})
    if meta["family"] == "car" and selection.get("camera_registration", {}).get("status") == "registered":
        far = distant_car_fragments(xyz_new, new_dimensions)
        removed = int(far.sum())
        if removed:
            xyz_new, colors = xyz_new[~far], colors[~far]
            meta["points"] = len(xyz_new)
            selection["distant_initialization_points_removed"] = removed
    if np.any(shift) or removed:
        np.savez_compressed(prepared / "points.npz", xyz=xyz_new, colors=colors)
    meta["asset_from_world"] = (
        transform @ np.asarray(meta["asset_from_world"])
    ).tolist()
    meta["dimensions_wlh_m"] = new_dimensions.tolist()
    meta["final_metric_frame"] = dict(
        source_dimensions_wlh_m=dimensions.tolist(),
        center_shift_in_previous_asset_m=shift.tolist(),
        final_measured_bounds_in_previous_asset_m=bounds.tolist(),
        ground_plane=ground,
        roof_source="training_silhouettes_and_depth"
        if meta.get("training_silhouette_shell_samples")
        else "measured_depth",
        camera_space_max_error_m=max_camera_err,
        visible_pixel_max_error=max_pixel_err,
    )
    manifest.write_text(json.dumps(meta, indent=2) + "\n")
    return meta
