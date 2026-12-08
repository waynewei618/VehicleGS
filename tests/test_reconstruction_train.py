"""Regression cases for selecting and reusing one trained asset per body group."""

import json

import pytest

from vehiclegs.reconstruction import train as fitting
from vehiclegs.workspace import HISTORY, INPUT, MODEL, PENDING, vehicle


@pytest.mark.parametrize(
    ("second_group", "second_key", "reason"),
    [
        ("van", "volume/other", "Repeated body group"),
        ("bus", "volume/first", "repeated capture key"),
    ],
)
def test_duplicate_manifest_rejected_before_training(
    tmp_path, second_group, second_key, reason
):
    manifest = tmp_path / "cases.json"
    manifest.write_text(
        json.dumps(
            {
                "cases": [
                    {"body_group": "van", "capture_key": "volume/first"},
                    {"body_group": second_group, "capture_key": second_key},
                ]
            }
        )
    )
    # The entire manifest is validated even when only one group was requested.
    with pytest.raises(ValueError, match=reason):
        fitting.train_batch(manifest, ["van"], "cuda:0")
    assert not (tmp_path / "volume").exists()


def test_refitting_adopted_weights_trains_a_new_single_candidate(tmp_path, monkeypatch):
    row = {"body_group": "van", "capture_key": "volume/one"}
    car = vehicle(tmp_path, row["capture_key"], row)
    prepared = car / INPUT
    prepared.mkdir()
    (prepared / "capture.json").write_text(json.dumps(row))
    binding = fitting.prepared_digest(prepared)
    current = car / MODEL
    current.mkdir()
    fit = {"budget": 1000, "recipe": "baseline", "prepared_manifest_sha256": binding}
    (current / "training.json").write_text(json.dumps(fit))
    (current / "gs.pth").write_bytes(b"current weights")

    def new_fit(data, output, device, budget, recipe):
        assert data == prepared
        (output / "training.json").write_text(json.dumps(fit))
        (output / "gs.pth").write_bytes(b"fresh fit")

    monkeypatch.setattr(fitting, "train", new_fit)
    run = fitting.train_candidate(prepared, "cpu", 1000)
    assert run.parent == car / PENDING
    assert (run / MODEL / "gs.pth").read_bytes() == b"fresh fit"
    assert (current / "gs.pth").read_bytes() == b"current weights"


def test_same_frame_ids_do_not_authorize_changed_foreground(tmp_path, monkeypatch):
    row = dict(body_group="van", capture_key="volume/first", family="car", budget=1000)
    manifest = tmp_path / "cases.json"
    manifest.write_text(json.dumps({"cases": [row]}))
    case = vehicle(tmp_path, row["capture_key"], row)
    prepared = case / INPUT
    prepared.mkdir(parents=True)
    capture = {**row, "train": [{"frame_id": "00001", "foreground_px": 42}]}
    manifest_file = prepared / "capture.json"
    manifest_file.write_text(json.dumps(capture))
    original = fitting.prepared_digest(prepared)

    def replace_prepared_during_fit(prepared, output, device, budget, recipe):
        (output / "training.json").write_text(
            json.dumps({"prepared_manifest_sha256": original})
        )
        capture["train"][0]["foreground_px"] = 43
        manifest_file.write_text(json.dumps(capture))

    monkeypatch.setattr(fitting, "train", replace_prepared_during_fit)
    with pytest.raises(ValueError, match="changed before publishing"):
        fitting.train_batch(manifest, [], "cuda:0")
    output = case / HISTORY / "冻结" / MODEL
    assert not (case / MODEL).exists() and not list((case / PENDING).glob("*/" + MODEL))
    output.mkdir(parents=True)
    (output / "gs.pth").touch()
    row["candidate"] = (output / "gs.pth").relative_to(tmp_path).as_posix()
    manifest.write_text(json.dumps({"cases": [row]}))
    (output / "asset.json").write_text(
        json.dumps({**row, "training_report": "training.json"})
    )
    (output / "training.json").write_text(
        json.dumps(
            {
                **row,
                "training_frames": ["00001"],
                "prepared_manifest_sha256": original,
            }
        )
    )
    with pytest.raises(ValueError, match="Existing direct model disagrees"):
        fitting.train_batch(manifest, [], "cuda:0")


def test_foreground_loss_includes_single_pixel_structures_and_ignores_background():
    import torch

    rgb = torch.zeros(1, 2, 3, requires_grad=True)
    alpha = torch.tensor([[0.2, 0.1]], requires_grad=True)
    target = torch.ones_like(rgb)
    mask = torch.tensor([[True, False]])
    error = fitting.foreground_error(rgb, alpha, target, mask)
    error.backward()
    assert error > 1
    assert (rgb.grad[0, 0] < 0).all() and (rgb.grad[0, 1] == 0).all()
    assert alpha.grad[0, 0] < 0 and alpha.grad[0, 1] == 0


def test_reviewed_manifest_resolves_candidate_and_preserves_original_label(
    tmp_path, monkeypatch
):
    from hashlib import sha256

    key = "volume/vehicle"
    row = dict(capture_key=key, family="truck", body_group="truck", budget=1000)
    case = vehicle(tmp_path, key, row)
    prepared = case / INPUT
    prepared.mkdir()
    evidence = dict(
        **row,
        annotation={"model": "垃圾车"},
        train=[{"frame_id": "01"}],
        holdout=[{"frame_id": "20"}],
    )
    (prepared / "capture.json").write_text(json.dumps(evidence))
    digest = fitting.prepared_digest(prepared)
    old = case / HISTORY / "首轮/direct"
    old.mkdir(parents=True)
    (old / "gs.pth").touch()
    asset = dict(
        **row, training_report="training.json", checkpoint="gs.pth", gaussians=1000
    )
    fit = dict(**row, training_frames=["01"], gaussians=1000)
    (old / "asset.json").write_text(json.dumps(asset))
    (old / "training.json").write_text(json.dumps(fit))
    (case / "evaluation").mkdir()
    (case / "evaluation/metrics.json").write_text(
        json.dumps(
            dict(
                capture_key=key,
                models={"direct": str(old / "gs.pth")},
                prepared_manifest_sha256=digest,
                training_report_sha256=sha256(
                    (old / "training.json").read_bytes()
                ).hexdigest(),
            )
        )
    )
    original_manifest = tmp_path / "representatives.json"
    proof = json.loads((case / "evaluation/metrics.json").read_text())
    original_manifest.write_text(
        json.dumps(
            {
                "cases": [
                    {
                        **row,
                        "baseline": str((old / "gs.pth").relative_to(tmp_path)),
                        "verified_baseline": proof,
                    }
                ]
            }
        )
    )
    checked = []
    monkeypatch.setattr(
        fitting, "model_inputs", lambda path, *args: checked.append(path)
    )
    fitting.train_batch(original_manifest, [], "cuda:0")
    assert checked == [old]

    current = case / HISTORY / "通用配方/direct"
    current.mkdir(parents=True)
    (current / "gs.pth").touch()
    (current / "asset.json").write_text(
        json.dumps({**asset, "body_group": "garbage_truck"})
    )
    (current / "training.json").write_text(
        json.dumps({**fit, "recipe": "silhouette", "prepared_manifest_sha256": digest})
    )
    manifest = tmp_path / "reviewed.json"
    manifest.write_text(
        json.dumps(
            {
                "cases": [
                    {
                        **row,
                        "body_group": "garbage_truck",
                        "holdout": ["20"],
                        "prepared": str(prepared.relative_to(tmp_path)),
                        "candidate": str((current / "gs.pth").relative_to(tmp_path)),
                    }
                ]
            }
        )
    )
    fitting.train_batch(manifest, [], "cuda:0", "silhouette")
    assert checked == [old, current]
    assert json.loads((old / "asset.json").read_text())["body_group"] == "truck"
    chosen = sorted((case / PENDING).glob("*/" + MODEL + "/training.json"))
    assert len(chosen) == 2
    assert json.loads(chosen[0].read_text())["prepared_manifest_sha256"] == digest
    broken = json.loads(manifest.read_text())
    broken["cases"][0]["candidate"] = "../foreign/gs.pth"
    manifest.write_text(json.dumps(broken))
    with pytest.raises(ValueError, match="归属本车"):
        fitting.train_batch(manifest, [], "cuda:0", "silhouette")


def test_silhouette_loss_separates_thin_support_boundary_and_full_image():
    from types import SimpleNamespace
    import numpy as np
    import torch

    mask = np.zeros((120, 180), bool)
    mask[40:70, 72:100] = True
    mask[26:40, 86] = True
    sample = SimpleNamespace(
        mask=mask,
        rgb=np.zeros((*mask.shape, 3), np.uint8),
        depth_m=np.ones(mask.shape, np.float32),
        intrinsic=np.array([[90, 0, 90], [0, 90, 60], [0, 0, 1.0]]),
        camera_to_asset=np.eye(4),
        frame_id="thin_guard",
    )
    crop = fitting.training_view(sample, "cpu", "full_silhouette")
    x, y = (sample.intrinsic[:2, 2] - crop["K"][0, :2, 2].numpy()).astype(int)
    alpha = torch.full(crop["mask"].shape, 0.4, requires_grad=True)
    fitting.silhouette_error(alpha, crop).backward()
    assert alpha.grad[30 - y, 86 - x] < 0  # A single-pixel mirror support
    assert alpha.grad[36 - y, 85 - x] == 0  # Anti-aliasing guard
    assert alpha.grad[55 - y, 68 - x] > 0 and alpha.grad[55 - y, 57 - x] > 0
    assert crop["full_far"][0, 0] and not crop["full_far"][30, 86]
    np.testing.assert_array_equal(crop["full_K"][0], sample.intrinsic)
    assert crop["full_far"].numel() > crop["mask"].numel()
    guarded = fitting.training_view(sample, "cpu", "guarded_silhouette")
    assert crop["edge_fg_weight"][44 - y, 90 - x] == 0
    assert guarded["edge_fg_weight"][44 - y, 90 - x] > 0
    assert (
        0
        < guarded["outside_weight"][55 - y, 68 - x]
        < crop["outside_weight"][55 - y, 68 - x]
    )
    assert (
        guarded["outside_weight"][55 - y, 57 - x]
        == crop["outside_weight"][55 - y, 57 - x]
    )


def test_camera_alignment_keeps_common_world_frame_and_predicts_unused_tracks():
    import numpy as np
    from vehiclegs.reconstruction.alignment import solve_offsets

    rng = np.random.default_rng(89)
    jac = rng.normal(size=(100, 2, 6)) * 150
    target = jac @ np.array([0.003, -0.004, 0.002, 0.015, 0, -0.02])
    offsets, before, after = solve_offsets([(0, 1, jac, target)], 3)
    assert after < 0.1 * before
    np.testing.assert_allclose(offsets[0] + offsets[1], 0, atol=1e-7)
    np.testing.assert_allclose(offsets[2], 0)
