from types import SimpleNamespace

import numpy as np
import open3d as o3d
import pytest
import torch

from vehiclegs.reconstruction.data import raster_intrinsic
from vehiclegs.reconstruction.human_surface import (
    SurfaceCamera,
    intersect,
    supervise_boundaries,
    surface_supervision,
)


def test_only_virtual_contours_omit_the_uncertain_band_from_supervision():
    mask = torch.zeros((25, 25), dtype=torch.bool)
    mask[7:18, 7:18] = True
    views = [
        dict(
            mask=mask.clone(), boundary=torch.ones_like(mask), depth_valid=mask.clone()
        )
        for _ in range(2)
    ]
    sources = [
        SimpleNamespace(mask_source=name)
        for name in ("source_dataset_mask", "training_rgbd_fusion")
    ]
    supervise_boundaries(sources, views)
    observed, projected = views
    assert observed["observed_rim"][7, 12] and not observed["observed_rim"][12, 12]
    assert "color_mask" not in observed
    assert projected["color_mask"][12, 12] and not projected["color_mask"][7, 12]
    assert not projected["outside"][6, 12] and projected["outside"][0, 0]
    assert all(v["mask"].equal(mask) for v in views)


def test_fusion_rejects_a_reserved_camera_before_reading_its_pixels():
    view = SimpleNamespace(frame_id="kinect_001")
    evidence = dict(
        source_dataset="HuMMan-Recon",
        train=[
            {"frame_id": name} for name in ("kinect_000", "kinect_002", "kinect_003")
        ],
        holdout=[{"frame_id": view.frame_id}],
    )
    with pytest.raises(ValueError, match="training partition"):
        surface_supervision(SimpleNamespace(views=(view,), evidence=evidence), None)


def test_virtual_depth_roundtrips_to_integer_source_pixel_centres():
    # The off-axis, tilted surface separates camera-axis depth from range.
    corners = np.array(
        [[-2, -2, 1.5], [2, -2, 2.5], [2, 2, 2.5], [-2, 2, 1.5]], dtype="f"
    )
    scene = o3d.t.geometry.RaycastingScene(nthreads=1)
    scene.add_triangles(
        o3d.core.Tensor(corners),
        o3d.core.Tensor([[0, 1, 2], [0, 2, 3]], dtype=o3d.core.Dtype.UInt32),
    )
    k = np.array([[8.0, 0, 3.2], [0, 7.0, 1.7], [0, 0, 1.0]])
    mask, xyz, _, z = intersect(scene, np.eye(4), k, (5, 7))
    assert mask.all()
    cam = SimpleNamespace(pose=np.eye(4), intrinsic=k)
    pixels, depth = SurfaceCamera.project(cam, xyz)
    y, x = np.nonzero(mask)
    np.testing.assert_allclose(pixels, np.c_[x, y], atol=1e-5)
    raster = raster_intrinsic(k)
    projected = xyz @ raster.T
    np.testing.assert_allclose(
        projected[:, :2] / projected[:, 2:], np.c_[x, y] + 0.5, atol=1e-5
    )
    np.testing.assert_allclose(z[mask], depth, atol=1e-5)
    np.testing.assert_allclose(depth, 2 + 0.25 * xyz[:, 0], atol=1e-5)
