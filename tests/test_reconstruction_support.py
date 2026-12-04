import numpy as np

from vehiclegs.reconstruction.support import surface_visibility


def test_missing_depth_only_admits_front_surface_and_measured_occluders_veto_reseeding():
    pose = np.eye(4)
    intrinsic = np.array([[4, 0, 4.5], [0, 4, 4.5], [0, 0, 1.0]])
    mask = np.ones((9, 9), bool)
    points = np.array(
        [[0, 0, 2.0], [0, 0, 3.0], [1, 0, 2.0], [-1, 0, 2.0], [0, 0, -1.0]]
    )
    measured = np.array([False, False, True, True, True])
    depth = np.zeros_like(mask, np.float32)
    depth[4, 6] = 1.2
    mask[4, 2] = False
    ids, pixels = surface_visibility(points, measured, pose, intrinsic, mask, depth)
    np.testing.assert_array_equal(ids, [0])
    np.testing.assert_array_equal(pixels, [40])

    depth[4, 4] = 1.0
    ids, _ = surface_visibility(points, measured, pose, intrinsic, mask, depth)
    assert len(ids) == 0


def test_depth_only_observations_do_not_bridge_an_excluded_photograph():
    from vehiclegs.reconstruction.intermediate_depth import middle_frames

    ids = ["00002", "00008", "00012", "00020", "00021", "00027"]
    train = set(ids) - {"00012"}
    depths = {str(i).zfill(5) for i in range(30)}
    assert middle_frames(ids, train, depths) == [
        ("00002", "00005", "00008"),
        ("00021", "00024", "00027"),
    ]
