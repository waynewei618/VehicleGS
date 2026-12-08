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


def test_training_anchor_bodies_separate_a_neighbor_in_an_overwide_car_cloud():
    import cv2
    from vehiclegs.reconstruction.data import single_car_bounds

    rng = np.random.default_rng(916)
    surface = rng.uniform([-0.9, -0.7, -2.2], [0.9, 0.7, 2.2], (6000, 3))
    corners = np.array(np.meshgrid([-0.9, 0.9], [-0.7, 0.7], [-2.2, 2.2])).reshape(3, -1).T
    intrinsic = np.array([[120.0, 0, 90], [0, 120.0, 80], [0, 0, 1.0]])
    reference, cameras = {}, []
    for angle in range(0, 360, 45):
        theta = np.deg2rad(angle)
        origin = np.array([8 * np.sin(theta), 0, 8 * np.cos(theta)])
        forward = -origin / np.linalg.norm(origin)
        right = np.cross([0, 1, 0], forward)
        pose = np.eye(4)
        pose[:3, :3] = np.column_stack([right, [0, 1, 0], forward])
        pose[:3, 3] = origin
        projected = (corners - origin) @ pose[:3, :3] @ intrinsic.T
        xy = np.rint(projected[:, :2] / projected[:, 2:]).astype(np.int32)
        mask = np.zeros((160, 180), np.uint8)
        cv2.fillConvexPoly(mask, cv2.convexHull(xy), 1)
        mask[8:14, 12:26] = 1
        reference[angle] = (None, mask.astype(bool), np.vstack([surface, surface[:1000] + [3.7, 0, 0]]))
        cameras.append((intrinsic, pose, mask))
    axes, bounds = single_car_bounds(reference, cameras, [4.50, 4.55, 1.60])
    assert np.linalg.norm(axes @ bounds.mean(axis=0)) < 0.15
    assert 2.0 < np.ptp(bounds, axis=0)[0] < 2.4
    assert 4.5 < np.ptp(bounds, axis=0)[1] < 5.0
    assert single_car_bounds(reference, cameras, [2.1, 4.55, 1.60]) is None


def test_sparse_neighbor_points_are_removed_while_attached_surfaces_stay():
    from vehiclegs.reconstruction.geometry import distant_car_fragments

    x = np.arange(-0.5, 1.4, 0.03)
    attached = np.column_stack((x, np.zeros_like(x), np.zeros_like(x)))
    neighbor = np.array([[2.4, 0, 0], [2.41, 0.02, 0]])
    rejected = distant_car_fragments(np.vstack((attached, neighbor)), [1.0, 2.0, 1.0])
    assert not rejected[:len(attached)].any()
    assert rejected[len(attached):].all()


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


def test_visible_mirror_survives_missing_depth_and_depth_behind_glass():
    from vehiclegs.reconstruction.data import refine_vehicle_mask

    y, x = np.mgrid[-0.75:0.76:0.02, -1.0:1.01:0.02]
    cloud = np.column_stack((x.ravel(), y.ravel(), np.full(x.size, -1.0)))
    pose = np.eye(4)
    pose[2, 3] = -5
    K = np.array([[60.0, 0.0, 40.0], [0.0, 60.0, 30.0], [0.0, 0.0, 1.0]])
    mask = np.zeros((60, 80), bool)
    mask[20:41, 25:56] = True
    mask[8:12, 60:65] = True
    depth = np.zeros(mask.shape, np.float32)
    depth[20:41, 25:56] = 4
    depth[27:32, 38:43] = 5.1
    outline, metric = refine_vehicle_mask(
        mask, depth, K, pose, np.array([2.0, 1.4, 3.0]), cloud, image_support=mask
    )
    assert np.all(outline[8:12, 60:65]) and not metric[8:12, 60:65].any()
    assert outline[29, 40] and metric[29, 40] == 0 and metric[31, 33] == 4


def test_motion_checks_anchors_on_both_sides_without_crossing_a_gap(monkeypatch):
    from types import SimpleNamespace
    from vehiclegs.reconstruction import foreground

    def aligned(old, mask, new, shape):
        return np.where(mask, 1, -1)

    monkeypatch.setattr(foreground, "motion_labels", aligned)
    rgb = np.zeros((20, 30, 3), np.uint8)
    body = np.zeros(rgb.shape[:2], bool)
    body[6:17, 8:21] = True
    full = body.copy()
    full[3:5, 22:25] = True
    views = [
        SimpleNamespace(frame_id=f, mask=m.copy(), rgb=rgb)
        for f, m in [("00000", full), ("00005", body), ("00010", full), ("00045", body)]
    ]
    confirmed = foreground.confirm_temporal(views, {"00000"}, 9)
    assert confirmed["00005"][0][3, 22] and not confirmed["00045"][0][3, 22]
    assert not views[1].mask[3, 22]


def test_displaced_checked_accessory_requires_a_unique_reciprocal_match():
    from types import SimpleNamespace
    from vehiclegs.reconstruction.foreground import checked_accessories

    source = np.full((160, 260, 3), 115, dtype=np.uint8)
    mask = np.zeros(source.shape[:2], bool)
    mask[40:148, 110:250] = True
    mask[21:45, 47:61] = True
    patch = np.random.default_rng(71).integers(5, 245, (24, 14, 3), np.uint8)
    source[21:45, 47:61] = patch
    target = np.full_like(source, 115)
    target[26:50, 102:116] = patch
    checked = SimpleNamespace(rgb=source, mask=mask)
    assert checked_accessories(checked, target)[28:48, 104:114].all()
    target[26:50, 16:30] = patch
    assert not checked_accessories(checked, target).any()


def test_incompatible_image_grids_cast_no_foreground_or_background_votes():
    from types import SimpleNamespace
    from vehiclegs.reconstruction import foreground

    views = []
    for frame_id, height in [("00010", 70), ("00011", 48)]:
        rgb = np.zeros((height, 64, 3), np.uint8)
        mask = np.zeros(rgb.shape[:2], bool)
        mask[10:35, 9:25] = True
        views.append(SimpleNamespace(frame_id=frame_id, rgb=rgb, mask=mask))
    source, view = views
    labels = foreground.motion_labels(
        foreground._gray(source.rgb), source.mask, foreground._gray(view.rgb), view.rgb.shape
    )
    assert labels.shape == view.mask.shape and labels.dtype == np.int16
    assert not labels.any()
    current, agreeing, checked = foreground.confirm_temporal(views, {source.frame_id}, 4)[view.frame_id]
    assert np.array_equal(current, view.mask)
    assert not agreeing.any() and not checked.any()


def test_metric_instance_reselection_removes_touching_car_and_keeps_checked_mirror():
    from types import SimpleNamespace
    from vehiclegs.reconstruction.foreground import AnchoredForeground

    rgb = np.zeros((80, 110, 3), np.uint8)
    mask = np.zeros(rgb.shape[:2], bool)
    body = mask.copy()
    body[17:68, 18:66] = True
    mask[:] = body
    mask[25:56, 66:100] = True
    checked = np.zeros_like(mask)
    checked[7:11, 77:81] = True
    mask |= checked
    returns = np.zeros((*mask.shape, 3), np.float32)
    returns[~body, 0] = 4
    returns[29:38, 34:44, 0] = 6
    sensor = np.ones(mask.shape, np.float32)
    instance = object.__new__(AnchoredForeground)
    instance.predictor = SimpleNamespace(set_image=lambda rgb: None)
    prompts = []

    def candidates(box, positive, negative):
        prompts.extend(negative)
        yield mask.copy(), 0.94
        yield body.copy(), 0.91

    instance.candidates = candidates
    cleaned = instance.refine_instance(
        rgb, mask, returns, sensor, np.array([2.0, 4.0, 2.0]), checked
    )
    assert prompts and all(not body[y, x] for x, y in prompts)
    assert np.all(cleaned[checked]) and np.all(cleaned[body])
    assert not cleaned[30:50, 77:98].any()

    cropped = body.copy()
    cropped[:, :36] = False
    instance.candidates = lambda box, positive, negative: [(cropped, 0.93)]
    repaired = instance.refine_instance(
        rgb, mask, returns, sensor, np.array([2.0, 4.0, 2.0]), checked
    )
    assert repaired[40, 25] and repaired[checked].all() and not repaired[40, 88]


def test_observed_fork_faces_survive_missing_range_and_respect_occlusion():
    from types import SimpleNamespace

    from vehiclegs.reconstruction.equipment import fork_annotations, visible_blades

    intrinsic = np.array([[40.0, 0, 30.0], [0, 40.0, 20.0], [0, 0, 1.0]])
    view = SimpleNamespace(
        frame_id="train",
        intrinsic=intrinsic,
        camera_to_asset=np.eye(4),
        mask=np.ones((40, 60), bool),
        depth_m=np.zeros((20, 30), np.float32),
    )
    face = np.array([[-1, -0.1, 3], [1, -0.1, 3], [1, 0.1, 3], [-1, 0.1, 3.0]])
    both = [face, face + [0, 0.7, 0]]
    record = {"fork_faces": {"training_frame": "train", "quads_world_m": both}}
    assert np.array_equal(fork_annotations(record, [view]), both)
    assert visible_blades(view, both)[20, 20]
    view.depth_m[:, :15] = 1
    mask = visible_blades(view, both)
    assert not mask[20, 20] and mask[20, 38]
    assert not np.any(view.depth_m[:, 15:])
    with pytest.raises(ValueError, match="training photo"):
        fork_annotations(record, [])
    crossing = np.array(
        [[-0.1, -0.1, -0.1], [1, -0.1, 2], [1, 0.1, 2], [-0.1, 0.1, -0.1]]
    )
    assert visible_blades(view, [crossing]).any()


def test_checked_mirror_region_uses_photos_and_current_occlusion():
    from types import SimpleNamespace

    from vehiclegs.reconstruction.equipment import mirror_annotations, observed_mirrors

    outline = np.zeros((32, 40), bool)
    outline[10:21, 13:27] = True
    view = SimpleNamespace(
        frame_id="a",
        mask=outline,
        depth_m=np.zeros((16, 20), np.float32),
        intrinsic=np.array([[40.0, 0.0, 20.0], [0.0, 40.0, 16.0], [0.0, 0.0, 1.0]]),
        camera_to_asset=np.eye(4),
    )
    other = SimpleNamespace(**{**vars(view), "frame_id": "b"})
    vertices = [[x, y, z] for x in (-0.4, 0.4) for y in (-0.4, 0.4) for z in (2.8, 3.2)]
    record = {"training_frames": ["a", "b"], "regions_world_m": [vertices]}
    regions = mirror_annotations(record, [view, other], {"a", "b"})
    verified = np.zeros_like(outline)
    verified[14:19, 14:26] = True
    verified[16, 16] = False
    view.depth_m[:, 10:] = 1
    parts = observed_mirrors(view, regions, verified)
    assert parts[16, 16] and parts[16, 18] and not parts[16, 22]
    assert not parts[12, 16] and not parts[5, 18]
    assert not observed_mirrors(view, regions, np.zeros_like(outline)).any()
    assert not view.depth_m[:, :10].any()
    with pytest.raises(ValueError, match="training photos"):
        mirror_annotations(
            {**record, "training_frames": ["a", "holdout"]}, [view, other], {"a", "b"}
        )
    with pytest.raises(ValueError, match="lacks support"):
        mirror_annotations(
            {**record, "regions_world_m": [np.array(vertices) + [20, 0, 0]]},
            [view, other],
            {"a", "b"},
        )


def test_mirror_surface_uses_separate_rays_and_photographic_evidence_only():
    from types import SimpleNamespace

    from vehiclegs.reconstruction.equipment import mirror_surface, photographed_mirror_pixels

    k = np.array([[70., 0., 32.], [0., 70., 32.], [0., 0., 1.]])
    observations = []
    for origin_x in (-0.6, 0.0, 0.6):
        pose = np.eye(4)
        pose[0, 3] = origin_x
        center_x = round(32 - 70 * origin_x / 3)
        outline = np.zeros((64, 64), bool)
        outline[29:36, center_x - 3:center_x + 4] = True
        view = SimpleNamespace(camera_to_asset=pose, intrinsic=k, mask=outline,
                               rgb=np.full((64, 64, 3), 140, np.uint8),
                               depth_m=np.zeros((64, 64), np.float32))
        observations.append((view, outline))
    points, colors = mirror_surface(observations)
    assert len(points) > 0 and np.abs(np.median(points, axis=0) - [0, 0, 3]).max() < 0.6
    np.testing.assert_array_equal(colors, np.full_like(colors, 140))
    view = observations[1][0]
    assert photographed_mirror_pixels(view, points, colors)[32, 32]
    assert not view.depth_m.any()
    view.rgb.fill(0)
    assert not photographed_mirror_pixels(view, points, colors).any()
    with pytest.raises(ValueError, match="angular separation"):
        mirror_surface([observations[0]] * 3)
    for view, _ in observations:
        view.depth_m.fill(1.0)
    with pytest.raises(ValueError, match="no common visible surface"):
        mirror_surface(observations)
