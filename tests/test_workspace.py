from pathlib import Path

import pytest

from vehiclegs.workspace import (
    CARD,
    HISTORY,
    INPUT,
    MODEL,
    PENDING,
    REVIEW,
    SOURCE,
    adopt,
    bound_input,
    cars,
    digest,
    next_round,
    read,
    vehicle,
    vehicle_lock,
    write_json,
)


def test_same_capture_name_in_two_volumes(tmp_path):
    meta = {"body_group": "sedan", "annotation": {"brand": "大众", "model": "宝来"}}
    first = vehicle(tmp_path, "vol-a/trip suffix", meta)
    second = vehicle(tmp_path, "vol-b/trip suffix", meta)
    assert first.name == "trip suffix_轿车_大众宝来"
    assert second.name == "trip suffix_vol-b_轿车_大众宝来"
    assert vehicle(tmp_path, "vol-a/trip suffix", {"body_group": "van"}) == first
    assert cars(tmp_path) == {"vol-a/trip suffix": first, "vol-b/trip suffix": second}


def candidate(car, label, *, new_input=False):
    key = read(car / CARD)["capture_key"]
    run = next_round(car, label)
    data = run / INPUT if new_input else car / INPUT
    capture = {"capture_key": key, "holdout": [{"frame_id": label}]}
    write_json(data / "capture.json", capture)
    write_json(data.parent / SOURCE / "case.json", capture)
    fit = {
        "capture_key": key,
        "prepared_manifest_sha256": digest(data / "capture.json"),
    }
    write_json(run / MODEL / "training.json", fit)
    write_json(run / MODEL / "asset.json", {"capture_key": key})
    checkpoint = run / MODEL / "gs.pth"
    checkpoint.write_bytes(label.encode())
    metrics = {
        **fit,
        "training_report_sha256": digest(run / MODEL / "training.json"),
        "checkpoint_sha256": digest(checkpoint),
        "comparison": "comparison.jpg",
        "per_frame": {label: {}},
    }
    return run, metrics


def review(run, metrics):
    write_json(run / REVIEW / "metrics.json", metrics)
    (run / REVIEW / "comparison.jpg").write_bytes(b"review")


def test_adoption_requires_review_of_the_exact_checkpoint(tmp_path):
    car = vehicle(tmp_path, "volume/one", {"body_group": "sedan"})
    run, metrics = candidate(car, "baseline")
    with pytest.raises(ValueError, match="实拍验收"):
        adopt(run)
    review(run, metrics)
    (run / MODEL / "gs.pth").write_bytes(b"another checkpoint")
    with pytest.raises(ValueError, match="不一致"):
        adopt(run)
    assert not (car / MODEL).exists()
    assert (run / MODEL / "gs.pth").is_file()


def test_restart_mid_adoption_keeps_both_rounds_and_their_inputs(tmp_path, monkeypatch):
    car = vehicle(tmp_path, "volume/one", {"body_group": "sedan"})
    first, original = candidate(car, "baseline")
    review(first, original)
    adopt(first)
    second, revised = candidate(car, "revised", new_input=True)
    review(second, revised)
    old = car / HISTORY / first.name
    real_rename = Path.rename

    def interrupted(src, dst):
        # The previous weights were already moved when the process lost its place.
        result = real_rename(src, dst)
        if src == car / MODEL and dst == old / MODEL:
            raise OSError("interrupted")
        return result

    with monkeypatch.context() as patch:
        patch.setattr(Path, "rename", interrupted)
        with pytest.raises(OSError, match="interrupted"):
            adopt(second)
    with vehicle_lock(car):
        assert not (car / ".采用中").exists()
        assert not (car / ".采用完成").exists()
    assert adopt(second) == car / MODEL
    assert (old / MODEL / "gs.pth").read_bytes() == b"baseline"
    assert (car / MODEL / "gs.pth").read_bytes() == b"revised"
    assert read(old / REVIEW / "采用.json")["round"] == first.name
    assert read(car / REVIEW / "采用.json")["round"] == second.name
    initial_input = bound_input(car, original["prepared_manifest_sha256"])
    assert initial_input.is_relative_to(car / HISTORY)
    assert bound_input(car, revised["prepared_manifest_sha256"]) == car / INPUT
    assert (
        read(initial_input.parent / SOURCE / "case.json")["holdout"][0]["frame_id"]
        == "baseline"
    )
    assert read(car / SOURCE / "case.json")["holdout"][0]["frame_id"] == "revised"
    assert not list((car / PENDING).iterdir())
    assert not (car / HISTORY / second.name / MODEL).exists()
