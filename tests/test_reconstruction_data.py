"""Regression checks for held-out capture identity and metric RGB-D backprojection."""

import numpy as np
import pytest

from vehiclegs.reconstruction.data import choose_component, partition, points_in_world


def test_holdout_window_uses_paired_photo_order():
    ids = [f"{i * 5:05}" for i in range(20)]
    train, excluded = partition(ids, (ids[6], ids[15]), ids[0])
    assert train == ids[:4] + ids[9:13] + ids[18:]
    assert set(excluded) == set(ids[4:9] + ids[13:18]) - {ids[6], ids[15]}
    with pytest.raises(ValueError, match="overlaps"):
        partition(ids, (ids[6],), ids[5])


def test_metric_target_beats_larger_distractor():
    mask = np.zeros((60, 80), bool)
    mask[10:30, 5:20] = True
    mask[10:55, 35:75] = True
    depth = np.full((60, 80), 18.0, np.float32)
    depth[10:30, 5:20] = 4
    K = np.array([[40.0, 0, 40.0], [0, 40.0, 30.0], [0, 0, 1.0]])
    T = np.eye(4)
    T[:3, 3] = [2, 3, 4]
    xyz = points_in_world(depth, K, T, mask.shape)
    np.testing.assert_allclose(xyz[20, 10], [-1.0, 2.0, 8.0])
    selected = choose_component(mask, xyz, depth, xyz[20, 10])
    assert selected[20, 10] and not selected[25, 60]


def test_metric_envelope_removes_touching_remote_car_but_keeps_depth_holes():
    from vehiclegs.reconstruction.data import refine_vehicle_mask

    K = np.array([[60.0, 0, 40.0], [0, 60.0, 30.0], [0, 0, 1.0]])
    pose = np.eye(4)
    pose[2, 3] = -5
    y, x = np.mgrid[-0.7:0.71:0.01, -1.0:1.01:0.01]
    cloud = np.column_stack([x.ravel(), y.ravel(), -np.ones(x.size)])
    mask = np.zeros((60, 80), bool)
    mask[20:41, 25:56] = True
    mask[24:28, 5:26] = True
    depth = np.full(mask.shape, 12.0, np.float32)
    depth[20:41, 25:56] = 4
    depth[24:30, 38:44] = 0
    corrected, metric = refine_vehicle_mask(
        mask, depth, K, pose, np.array([2.0, 1.4, 2.0]), cloud
    )
    assert corrected[26, 40] and metric[26, 40] == 0
    assert corrected[35, 35] and metric[35, 35] == 4
    assert not np.any(corrected[24:28, :17])
    assert np.count_nonzero(metric[~corrected]) == 0


def test_prompted_masks_use_nearest_training_anchor_and_preserve_cutouts(tmp_path):
    import cv2
    from vehiclegs.reconstruction.foreground import read_supplementary_mask, train_order

    ids = [f"{i:05}" for i in range(8)]
    order, parent = train_order(ids, [ids[2], ids[6]])
    assert order[:2] == [ids[2], ids[6]]
    assert parent[ids[0]] == ids[2] and parent[ids[7]] == ids[6]
    image = np.zeros((60, 80, 3), np.uint8)
    shape = np.zeros((120, 160), np.uint8)
    shape[20:100, 20:140] = 255
    shape[40:60, 80:100] = 0
    path = tmp_path / "train.png"
    assert cv2.imwrite(str(path), shape)
    loaded = read_supplementary_mask(path, image)
    assert loaded[35, 48] and not loaded[21, 43]
    assert cv2.imwrite(str(path), shape[:50])
    with pytest.raises(ValueError, match="cropped"):
        read_supplementary_mask(path, image)


def test_near_plane_crossing_preserves_visible_side_of_long_vehicle():
    from vehiclegs.reconstruction.data import refine_vehicle_mask

    # From beside the long box, its two rear edges are behind the lens. The front
    # face alone projects near image centre but the side continues to the left edge.
    pose = np.eye(4)
    pose[0, 3] = 2.0
    K = np.array([[40.0, 0, 40.0], [0, 40.0, 30.0], [0, 0, 1.0]])
    x, y = np.meshgrid(np.arange(80), np.arange(60))
    depth = 40 / np.maximum(40 - x, 1)
    mask = (x < 32) & (np.abs((y - 30) * depth / 40) < 0.45)
    depth = np.where(mask, depth, 0).astype(np.float32)
    points = points_in_world(depth, K, pose, mask.shape)[mask]
    refined, metric = refine_vehicle_mask(
        mask, depth, K, pose, np.array([2.0, 1.0, 12.0]), np.repeat(points, 8, axis=0)
    )
    assert refined[30, 4] and refined[30, 9] and refined[30, 27]
    assert metric[30, 9] > 0 and np.count_nonzero(refined) == np.count_nonzero(mask)


def test_ground_level_needs_repeated_surrounding_depth():
    from vehiclegs.reconstruction.geometry import measured_ground

    y, x = np.mgrid[-2:2:0.08, -2:2:0.08]
    ground = np.dstack((x, y, -0.64 + 0.025 * x))
    mask = (abs(x) < 0.55) & (abs(y) < 0.9)
    assert measured_ground([(ground, mask)] * 3, [1.1, 1.8, 1.3], -0.7) is None
    result = measured_ground([(ground, mask)] * 6, [1.1, 1.8, 1.3], -0.7)
    assert result["z_at_center_m"] == pytest.approx(-0.64, abs=0.01)
    assert result["slope_xy"][0] == pytest.approx(0.025, abs=0.005)


def test_manual_fork_surface_survives_sparse_automatic_masks():
    from scipy.spatial import cKDTree
    from vehiclegs.reconstruction.data import TrainingView, carve

    K = np.array([[10.0, 0, 10], [0, 10.0, 10], [0, 0, 1.0]])
    image = np.zeros((20, 20, 3), np.uint8)
    zero = np.zeros((20, 20), bool)
    view = TrainingView("00001", image, zero, zero, K, np.eye(4), "train")
    point = np.array([[0.0, 0.0, 1.0], [0.5, 0.0, 1.0]])
    assert not carve(point, [view] * 9).any()
    protected = carve(point, [view] * 9, cKDTree([[0.02, 0.01, 1.0]]))
    assert protected.tolist() == [True, False]


def test_separate_fork_receives_supervision_from_registered_training_views():
    from vehiclegs.reconstruction.data import (
        implement_depth_support,
        refine_vehicle_mask,
    )

    K = np.array([[20.0, 0, 25.0], [0, 20.0, 25.0], [0, 0, 1.0]])
    pose = np.eye(4)
    mask = np.zeros((50, 50), bool)
    mask[20:32, 20:32] = True
    tine = np.zeros_like(mask)
    tine[25:28, 34:40] = True
    photo = (mask | tine).astype(np.uint8)
    depth = np.full(mask.shape, 2.0)
    xyz = points_in_world(depth, K, pose, mask.shape)
    protected = implement_depth_support(
        xyz,
        depth,
        np.eye(3),
        np.array([[-2, -2, 1.9], [2, 2, 2.1]]),
        [(K, pose, photo)] * 2 + [(K, pose, mask.astype(np.uint8))],
        mask.shape,
    )
    assert not protected[26, 36]
    protected = implement_depth_support(
        xyz,
        depth,
        np.eye(3),
        np.array([[-2, -2, 1.9], [2, 2, 2.1]]),
        [(K, pose, photo)] * 3 + [(K, pose, mask.astype(np.uint8))],
        mask.shape,
    )
    assert protected[26, 36] and not protected[8, 8]
    surface = xyz[mask]
    pred, observed = refine_vehicle_mask(
        mask,
        depth,
        K,
        pose,
        np.array([5.0, 5.0, 5.0]),
        np.repeat(surface, 8, axis=0),
        protected=protected,
    )
    assert pred[26, 36] and observed[26, 36] == 2 and not pred[8, 8]


@pytest.mark.parametrize("half_turn", [False, True])
def test_capture_rotation_uses_training_tracks_and_rotates_registered_confidence(
    tmp_path, half_turn
):
    import json
    from zipfile import ZipFile
    import cv2
    from vehiclegs.reconstruction.data import (
        observation,
        rotate_calibration,
        training_raster_alignment,
    )

    height, width = 128, 768
    intrinsics = np.array([[160.0, 0, 371.0], [0, 160.0, 61.0], [0, 0, 1.0]])
    # A fronto-parallel wall at 2 m moves eight pixels per frame under 10 cm of camera translation.
    wall = np.random.default_rng(154).integers(0, 256, (height, width + 64), np.uint8)
    frames = [str(i) for i in range(8)]
    path = tmp_path / "raw.zip"
    with ZipFile(path, "w") as archive:
        for i, frame in enumerate(frames):
            pose = np.eye(4)
            pose[0, 3] = i * 0.1
            k, p = (
                rotate_calibration(intrinsics, pose, (height, width))
                if half_turn
                else (intrinsics, pose)
            )
            rep = {
                "intrinsics": k.ravel().tolist(),
                "cameraPoseARFrame": (p @ np.diag([1, -1, -1, 1])).ravel().tolist(),
            }
            archive.writestr(f"frame_{frame}.json", json.dumps(rep))
            archive.writestr(
                f"frame_{frame}.jpg",
                cv2.imencode(".jpg", wall[:, 8 * i : width + 8 * i])[1].tobytes(),
            )
            depth = np.full((16, 96), 2000, np.uint16)
            conf = np.full(depth.shape, 2, np.uint8)
            depth[1, 3], conf[2, 4] = 1500, 0
            for name, img in (("depth", depth), ("conf", conf)):
                encoded = cv2.imencode(".png", np.flip(img) if half_turn else img)[1]
                archive.writestr(f"{name}_{frame}.png", encoded.tobytes())
    with ZipFile(path) as archive:
        alignment = training_raster_alignment(archive, "", frames)
        assert alignment["depth_and_camera_rotation_deg"] == (180 if half_turn else 0)
        rgb, d, k, pose = observation(archive, "", frames[2], half_turn)
    assert rgb.shape[:2] == (height, width)
    assert d[1, 3] == pytest.approx(1.5) and d[2, 4] == 0 and d[-3, -5] == 2
    np.testing.assert_array_equal(k, intrinsics)
    np.testing.assert_allclose(pose[:3, :3], np.eye(3))
    assert pose[0, 3] == pytest.approx(0.2)
