from types import SimpleNamespace

import numpy as np
import pytest

from vehiclegs.evaluation.compare import frame_metrics


def test_silhouette_metrics_include_soft_far_spill_and_missing_thin_parts():
    mask = np.zeros((25, 29), dtype=bool)
    mask[4:19, 6:17] = True
    mask[10, 17:21] = True
    rgb = np.ones((*mask.shape, 3), dtype=np.float32)
    ref = SimpleNamespace(
        frame_id="object",
        mask=mask,
        rgb=(rgb * 255).astype(np.uint8),
        depth_m=np.ones(mask.shape),
    )
    alpha = mask.astype(np.float32)
    alpha[10, 20] = 0
    alpha[10, 21] = 1
    alpha[24, 28] = 0.75
    alpha[23, 27] = 0.25
    result = frame_metrics(ref, rgb, alpha, ref.depth_m)
    assert result["exterior_visible_pixels"] == 2
    assert result["far_exterior_visible_pixels"] == 1
    assert result["far_exterior_alpha_mass"] == 1.0
    assert (
        result["missed_foreground_pixels"] == result["thin_boundary_missed_pixels"] == 1
    )
    assert result["exterior_visible_per_foreground"] == 2 / mask.sum()


def photograph():
    return SimpleNamespace(
        frame_id="00001",
        rgb=np.full((8, 8, 3), 255, dtype=np.uint8),
        mask=np.ones((8, 8), dtype=bool),
        depth_m=np.ones((8, 8), dtype=np.float32),
    )


def test_unrendered_manual_foreground_is_black_even_with_matching_rgb():
    view = photograph()
    alpha = np.ones((8, 8), dtype=np.float32)
    alpha[:4] = 0
    result = frame_metrics(view, np.ones((8, 8, 3)), alpha, view.depth_m)
    assert result["foreground_psnr_db"] == pytest.approx(-10 * np.log10(0.5))
    assert result["iou"] == result["depth_coverage_of_trusted"] == 0.5
    assert result["depth_median_abs_m"] == 0
    assert result["compared_depth_pixels"] == 32
    assert not result["passed"]


def test_missing_depth_evidence_fails_with_perfect_foreground_rgb_and_silhouette():
    view = photograph()
    rgb = np.ones((8, 8, 3), dtype=np.float32)
    alpha = np.ones((8, 8), dtype=np.float32)
    assert frame_metrics(view, rgb, alpha, view.depth_m)["passed"]
    result = frame_metrics(view, rgb, alpha, np.zeros_like(view.depth_m))
    assert result["depth_median_abs_m"] is None
    assert result["depth_coverage_of_trusted"] == 0
    assert result["trusted_depth_pixels"] == 64
    assert not result["passed"]
    view.depth_m[:] = 0
    result = frame_metrics(view, rgb, alpha, alpha)
    assert result["depth_median_abs_m"] is None
    assert result["depth_coverage_of_trusted"] is None
    assert not result["passed"]


def test_only_independent_holdout_is_admitted():
    from vehiclegs.evaluation.compare import checked_partition

    manifest = {
        "train": [{"frame_id": "00100"}],
        "holdout": [
            {"frame_id": "00150", "mask_source": "official_parts"},
            {"frame_id": "00300", "mask_source": "supplementary_silhouette"},
        ],
    }
    fit = {"training_frames": ["00100"]}
    checked_partition(manifest, fit)
    for key in ("reserved_holdout", "split_excluded_neighbors"):
        with pytest.raises(ValueError, match="disjoint"):
            checked_partition({**manifest, key: ["00100"]}, fit)
    manifest["holdout"][1]["mask_source"] = "propagated_mask"
    with pytest.raises(ValueError, match="independent"):
        checked_partition(manifest, fit)
    manifest["holdout"][1] = {"frame_id": "00100", "mask_source": "official_parts"}
    with pytest.raises(ValueError, match="disjoint"):
        checked_partition(manifest, fit)


def test_external_holdout_preserves_source_and_independence():
    from vehiclegs.evaluation.compare import checked_partition

    manifest = dict(
        train=[{"frame_id": "a"}],
        holdout=[{"frame_id": "b", "mask_source": "source_mesh_silhouette"}],
    )
    fit = {"training_frames": ["a"]}
    with pytest.raises(ValueError, match="independent"):
        checked_partition(manifest, fit)
    manifest["source_dataset"] = "textured_mesh"
    checked_partition(manifest, fit)
    manifest["holdout"][0]["frame_id"] = "a"
    with pytest.raises(ValueError, match="disjoint"):
        checked_partition(manifest, fit)


def test_unmatched_capture_cannot_borrow_same_named_reference(tmp_path):
    import json
    from vehiclegs.evaluation.compare import same_vehicle

    (tmp_path / "dedup").mkdir()
    rows = {
        "0-200/repeated": {},
        "400-600/repeated": {},
        "HQ200/unique": {"seed_asset_id": "a"},
    }
    (tmp_path / "dedup/inventory.json").write_text(json.dumps({"captures": rows}))
    (tmp_path / "catalog.json").write_text(
        json.dumps(
            {
                "assets": [
                    {
                        "id": "a",
                        "source_dataset": "3DRealCar",
                        "eligible": True,
                        "source_id": "unique",
                    }
                ]
            }
        )
    )
    assert same_vehicle("HQ200/unique", tmp_path)["id"] == "a"
    assert same_vehicle("0-200/repeated", tmp_path) is None
    assert same_vehicle("400-600/repeated", tmp_path) is None


def test_unmapped_body_has_separate_downstream_result(tmp_path):
    from vehiclegs.evaluation.placement import check_placement

    result = check_placement(
        tmp_path, {"family": None, "capture_key": "sample/forklift"}, "cpu"
    )
    assert result["status"] == "unsupported"
    assert result["passed"] is None


def test_same_vehicle_photometry_pools_views_and_preserves_ties():
    from vehiclegs.evaluation.overview import paired_photometry

    views = [
        {"hugsim_full": 15.0, "hugsim_compact": 14.0, "direct": 20.0},
        {"hugsim_full": 17.0, "hugsim_compact": 17.0, "direct": 16.0},
        {"hugsim_full": 18.0, "hugsim_compact": 15.0, "direct": 14.0},
    ]
    comparison = paired_photometry(views)
    assert comparison["median_foreground_psnr_db"] == {
        "hugsim_full": 17.0,
        "hugsim_compact": 15.0,
        "direct": 16.0,
    }
    assert comparison["sole_highest_views"] == {
        "hugsim_full": 1,
        "hugsim_compact": 0,
        "direct": 1,
    }
    assert comparison["ties_for_highest"] == 1


def test_error_regions_partition_the_full_reference_foreground():
    n = 40
    view = SimpleNamespace(
        frame_id="001",
        rgb=np.full((n, n, 3), 255, np.uint8),
        mask=np.zeros((n, n), bool),
        depth_m=np.ones((n, n), np.float32),
    )
    view.mask[2:-2, 2:-2] = True
    rgb = np.full((n, n, 3), 0.5, np.float32)
    alpha = np.ones((n, n), np.float32)
    alpha[:, :7] = 0.49
    result = frame_metrics(view, rgb, alpha, view.depth_m)
    regions = result["foreground_error"]
    assert regions["missed"]["pixels"] == 5 * 36
    assert regions["interior"]["pixels"] == 26 * 26
    assert sum(r["pixels"] for r in regions.values()) == view.mask.sum()
    assert sum(r["error_fraction"] for r in regions.values()) == pytest.approx(1.0)
    mse = sum(r["rgb_sse"] for r in regions.values()) / (3 * view.mask.sum())
    assert result["foreground_psnr_db"] == pytest.approx(-10 * np.log10(mse))


def test_offset_oracle_is_only_a_diagnostic_on_covered_pixels():
    from vehiclegs.evaluation.photometry import interior_residual

    view = SimpleNamespace(
        mask=np.ones((64, 64), bool), rgb=np.zeros((64, 64, 3), np.uint8)
    )
    alpha = np.ones_like(view.mask, np.float32)
    rgb = np.full((64, 64, 3), 0.25, np.float32)
    residual = interior_residual(view, rgb, alpha)
    assert residual["offset_mse_reduction"] == pytest.approx(1.0)
    assert residual["shift_mse_reduction"] == pytest.approx(0.0)
    np.testing.assert_allclose(rgb, 0.25)
