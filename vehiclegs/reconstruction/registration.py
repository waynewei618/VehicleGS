"""Calibrate the photographed trajectory from training images and measured depth."""

from pathlib import Path
import subprocess

import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from .data import metric_depth, observation


def training_model(raw, prefix, frames, poses, upright, gpu, directory):
    """Register training photographs with fixed calibrated intrinsics and temporal and orbital matches."""
    directory = Path(directory)
    images = directory / "images"
    images.mkdir(parents=True)
    intrinsics = []
    for frame in frames:
        rgb, _, k, _ = observation(raw, prefix, frame, upright)
        intrinsics.append([k[0, 0], k[1, 1], k[0, 2] + 0.5, k[1, 2] + 0.5])
        if not cv2.imwrite(
            str(images / (frame + ".jpg")),
            rgb[:, :, ::-1],
            [cv2.IMWRITE_JPEG_QUALITY, 97],
        ):
            raise OSError(f"Could not stage training photograph {frame}")
    centers = np.asarray([poses[f][:3, 3] for f in frames])
    axes = np.asarray([poses[f][:3, 2] for f in frames])
    pairs = {
        (i, j)
        for i in range(len(frames))
        for j in range(i + 1, min(i + 9, len(frames)))
    }
    for i in range(len(frames)):
        distance = np.linalg.norm(centers - centers[i], axis=1)
        distance[(np.abs(np.arange(len(frames)) - i) < 9) | (axes @ axes[i] < 0.70)] = (
            np.inf
        )
        for j in np.argsort(distance)[:10]:
            if distance[j] < 3:
                pairs.add(tuple(sorted((i, int(j)))))
    pairfile = directory / "pairs.txt"
    pairfile.write_text(
        "".join(f"{frames[i]}.jpg {frames[j]}.jpg\n" for i, j in sorted(pairs))
    )
    db, model, txt = directory / "features.db", directory / "model", directory / "txt"
    model.mkdir()
    txt.mkdir()
    commands = [
        (
            "feature_extractor",
            "--database_path",
            db,
            "--image_path",
            images,
            "--ImageReader.single_camera",
            1,
            "--ImageReader.camera_model",
            "PINHOLE",
            "--ImageReader.camera_params",
            ",".join(map(str, np.median(intrinsics, axis=0))),
            "--FeatureExtraction.gpu_index",
            gpu,
            "--FeatureExtraction.num_threads",
            4,
            "--SiftExtraction.max_num_features",
            4096,
        ),
        (
            "matches_importer",
            "--database_path",
            db,
            "--match_list_path",
            pairfile,
            "--FeatureMatching.gpu_index",
            gpu,
            "--FeatureMatching.num_threads",
            4,
        ),
        (
            "mapper",
            "--database_path",
            db,
            "--image_path",
            images,
            "--output_path",
            model,
            "--Mapper.multiple_models",
            0,
            "--Mapper.num_threads",
            6,
            "--Mapper.ba_refine_focal_length",
            0,
            "--Mapper.ba_refine_principal_point",
            0,
            "--Mapper.ba_refine_extra_params",
            0,
        ),
        (
            "model_converter",
            "--input_path",
            model / "0",
            "--output_path",
            txt,
            "--output_type",
            "TXT",
        ),
    ]
    for command in commands:
        with (directory / (command[0] + ".log")).open("w") as stream:
            subprocess.run(
                ["colmap", *map(str, command)],
                stdout=stream,
                stderr=subprocess.STDOUT,
                check=True,
            )
    return txt


def metric_trajectory(raw, prefix, model, training, poses, times, upright):
    """Recover metric scale using training-side RGB-D tracks and transfer corrections in source time."""
    optical = np.diag([1.0, -1.0, -1.0, 1.0])
    if upright:
        optical = optical @ np.diag([-1.0, -1.0, 1.0, 1.0])
    point_positions = {}
    with (model / "points3D.txt").open() as stream:
        for line in stream:
            if line.startswith("#"):
                continue
            fields = line.split(maxsplit=8)
            point_positions[int(fields[0])] = list(map(float, fields[1:4]))
    with (model / "cameras.txt").open() as stream:
        dimensions = {
            int(s[0]): (int(s[2]), int(s[3]))
            for line in stream
            if not line.startswith("#") and (s := line.split())
        }
    cameras, scales = {}, {}
    with (model / "images.txt").open() as stream:
        for line in stream:
            if line.startswith("#") or not line.strip():
                continue
            fields = line.split()
            frame = Path(fields[9]).stem
            if frame not in training:
                raise ValueError(
                    f"A camera outside the training partition entered registration: {frame}"
                )
            w, h = dimensions[int(fields[8])]
            quat = np.asarray(fields[1:5], float)
            rotation = Rotation.from_quat(quat[[1, 2, 3, 0]]).as_matrix()
            offset = np.asarray(fields[5:8], float)
            pose = np.eye(4)
            pose[:3, :3], pose[:3, 3] = rotation.T, -rotation.T @ offset
            cameras[frame] = pose
            tracks = np.fromstring(next(stream), sep=" ").reshape(-1, 3)
            tracks = tracks[tracks[:, 2] >= 0]
            if len(tracks) < 16:
                continue
            tracks = tracks[:: max(1, len(tracks) // 400)]
            xyz = np.array([point_positions[int(t)] for t in tracks[:, 2]])
            sfm_z = xyz @ rotation[2] + offset[2]
            sensor = metric_depth(raw, prefix, frame, upright)
            dh, dw = sensor.shape
            x, y = np.floor(tracks[:, :2] * [dw / w, dh / h]).astype(int).T
            inside = (x >= 0) & (y >= 0) & (x < dw) & (y < dh)
            z = sensor[np.clip(y, 0, dh - 1), np.clip(x, 0, dw - 1)]
            reliable = inside & (z > 0.30) & (z < 8.0) & (sfm_z > 0.01)
            if reliable.sum() >= 16:
                scales[frame] = float(np.median(z[reliable] / sfm_z[reliable]))
    if len(cameras) < max(12, 0.90 * len(training)) or len(scales) < max(
        8, 0.5 * len(training)
    ):
        raise ValueError(
            f"Insufficient training-side camera and metric coverage: {len(cameras)} cameras and {len(scales)} depth views for {len(training)} photographs"
        )
    frames = sorted(cameras, key=times.__getitem__)
    scale = float(np.median(list(scales.values())))
    source = np.asarray([poses[f] @ optical for f in frames])
    reconstructed = np.asarray([cameras[f] for f in frames])
    world = (
        Rotation.from_matrix(
            source[:, :3, :3] @ reconstructed[:, :3, :3].transpose(0, 2, 1)
        )
        .mean()
        .as_matrix()
    )
    centers = scale * reconstructed[:, :3, 3] @ world.T
    centers += np.median(source[:, :3, 3] - centers, axis=0)
    corrected_axes = world @ reconstructed[:, :3, :3]
    center_delta = centers - source[:, :3, 3]
    turn = Rotation.from_matrix(corrected_axes @ source[:, :3, :3].transpose(0, 2, 1))
    stamps = np.asarray([times[f] for f in frames])
    if np.any(np.diff(stamps) <= 0):
        raise ValueError("Non-increasing source time in registered cameras")
    interp = Slerp(stamps, turn)
    corrected = {}
    for f, pose in poses.items():
        t = np.clip(times[f], stamps[0], stamps[-1])
        camera = pose @ optical
        camera[:3, :3] = interp(t).as_matrix() @ camera[:3, :3]
        camera[:3, 3] += [np.interp(t, stamps, values) for values in center_delta.T]
        corrected[f] = camera @ optical.T
    # Simulate the same isolation interval using only solved training exposures.
    translation_error, angle_error = [], []
    for i in range(3, len(frames) - 3):
        sides = [i - 3, i + 3]
        t = stamps[i]
        offset = np.array(
            [np.interp(t, stamps[sides], axis[sides]) for axis in center_delta.T]
        )
        predicted = Slerp(stamps[sides], turn[sides])(t)
        translation_error.append(np.linalg.norm(offset - center_delta[i]))
        angle_error.append(np.rad2deg((predicted.inv() * turn[i]).magnitude()))
    evidence = dict(
        method="fixed_intrinsics_training_sfm_metric_rgbd",
        training_registered=len(frames),
        training_metric_scale_views=len(scales),
        scale_m_per_sfm_unit=scale,
        relative_scale_mad=float(
            np.median(np.abs(np.array(list(scales.values())) / scale - 1))
        ),
        center_correction_m_p50_p90=np.percentile(
            np.linalg.norm(center_delta, axis=1), [50, 90]
        ).tolist(),
        rotation_correction_deg_p50_p90=np.percentile(
            np.rad2deg(turn.magnitude()), [50, 90]
        ).tolist(),
        isolated_training_prediction_m_p50_p90=np.percentile(
            translation_error, [50, 90]
        ).tolist(),
        isolated_training_prediction_deg_p50_p90=np.percentile(
            angle_error, [50, 90]
        ).tolist(),
        evaluation_camera_source="recorded_pose_plus_time_interpolated_training_correction",
        unregistered_training=sorted(set(training) - set(cameras)),
    )
    return corrected, evidence
