from zipfile import ZipFile

import cv2
import numpy as np
from PIL import Image
import pytest
import torch

from vehiclegs.build import capture_binding, check_regions
from vehiclegs.compact import FILES, METHOD, publish
from vehiclegs.evaluation.compare import checked_partition
from vehiclegs.library import write_json
from vehiclegs.reconstruction.automatic import distributed, unregistered_rasters
from vehiclegs.reconstruction.data import annotated_mask
from vehiclegs.workspace import digest, read


def test_orbit_screen_requires_a_large_component_with_a_clear_gap():
    from vehiclegs.compact import detached_components

    mask = np.zeros((150, 240), bool)
    mask[30:110, 35:185] = True
    mask[34:40, 184:195] = True  # Mirror attached to the car.
    mask[80:84, 213:218] = True  # Tiny isolated speck.
    assert detached_components(mask) == []
    mask[65:85, 186:197] = True  # Narrow raster gap next to the body.
    assert detached_components(mask) == []
    mask[50:80, 210:227] = True
    separate = detached_components(mask)
    assert len(separate) == 1 and separate[0]["area_fraction"] > 0.04
    assert separate[0]["gap_fraction"] > 0.10


def test_small_seed_needs_train_only_instance_support():
    from vehiclegs.reconstruction.automatic import unconfirmed_small_anchors

    coords = np.stack(np.meshgrid(np.arange(31, 41), np.arange(45, 55)), -1).reshape(-1, 2)
    surface = np.column_stack([coords, np.ones(len(coords))])
    target = np.zeros((100, 100), bool)
    target[44:56, 30:42] = True
    lawn = np.zeros_like(target)
    lawn[4:16, 72:84] = True
    points = {frame: surface for frame in ("a", "b", "c", "d")}
    views = {frame: (np.eye(3), np.eye(4), lawn if frame == "a" else target) for frame in points}
    bad = unconfirmed_small_anchors(points, views)
    assert list(bad) == ["a"] and bad["a"]["other_training_views"] == 3
    assert bad["a"]["median_projected_vehicle_coverage"] == 0
    del points["d"]
    assert unconfirmed_small_anchors(points, {"a": views["a"]}) == {}


def test_multiview_mask_screen_preserves_a_small_mirror_and_detects_extra_and_missing_body():
    from vehiclegs.reconstruction.foreground import review_training_outline

    x, y = np.meshgrid(np.linspace(-1, 1, 70), np.linspace(-0.6, 0.6, 50))
    hull = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size)))
    camera = np.eye(4)
    camera[2, 3] = -4
    k = np.array([[200.0, 0, 100], [0, 200.0, 80], [0, 0, 1.0]])
    dims = np.array([2.0, 1.2, 1.5])
    depth = np.full((160, 200), 4, np.float32)
    mask = np.zeros(depth.shape, bool)
    mask[50:111, 50:151] = True
    mask[60:68, 148:159] = True
    assert review_training_outline(mask, mask, depth, k, camera, hull, dims)[1] is None
    merged = mask.copy()
    merged[60:100, 146:194] = True
    depth[60:100, 156:194] = 7
    assert (
        review_training_outline(merged, merged, depth, k, camera, hull, dims)[1][
            "reason"
        ]
        == "foreground_outside_multiview_vehicle"
    )
    mask[62:95, 63:98] = False
    assert (
        review_training_outline(mask, mask, depth, k, camera, hull, dims)[1]["reason"]
        == "measured_vehicle_surface_missing"
    )
    proposed = mask.copy()
    proposed[62:95, 63:98] = True
    proposed[60:100, 146:194] = True
    depth[62:95, 63:98] = 7  # Return behind the window.
    depth[65:68, 68:72] = 2  # Measured nearer occluder.
    depth[69:75, 75:80] = 0  # Glass without a return.
    repaired, conflict = review_training_outline(
        mask, proposed, depth, k, camera, hull, dims
    )
    assert conflict is None and repaired[72, 77] and repaired[82, 86]
    assert not repaired[66, 70] and not repaired[75, 182]


def test_close_neighbour_requires_an_outer_patch_and_independent_metric_support():
    from vehiclegs.reconstruction.foreground import instance_border_conflict

    body = np.zeros((164, 204), bool)
    body[30:134, 24:159] = True
    mask = body.copy()
    mask[56:88, 158:190] = True
    distant = mask & ~body
    result = instance_border_conflict(mask, body, body, distant, 0.97)
    assert result["reason"] == "independent_instance_and_depth_disagree_at_border"
    assert result["measured_exterior_rays"] > 700
    assert instance_border_conflict(mask, body, mask, ~mask, 0.97) is None

    mirror = body.copy()
    mirror[64:70, 158:175] = True
    assert instance_border_conflict(mirror, body, body, mirror & ~body, 0.97) is None
    window = body.copy()
    window[51:73, 50:99] = False
    assert instance_border_conflict(body, window, window, body & ~window, 0.97) is None


@pytest.mark.parametrize("local_confidence", [0.94, 0.65])
def test_partly_visible_mirror_uses_local_photo_or_discards_frame(
    monkeypatch, local_confidence
):
    from types import SimpleNamespace
    from vehiclegs.reconstruction import foreground

    h, w = 150, 200
    car = np.zeros((h, w), bool)
    car[30:120, 28:156] = True
    mirror = np.zeros_like(car)
    mirror[48:55, 155:164] = True
    outline = car | mirror
    partial = car.copy()
    partial[49:52, 155:160] = True
    depth = np.full((h, w), 4, np.float32)
    intrinsic = np.array([[290.0, 0, 100], [0, 290.0, 75], [0, 0, 1.0]])
    camera = np.eye(4)
    camera[2, 3] = -4
    instance = object.__new__(foreground.AnchoredForeground)
    instance.predictor = SimpleNamespace(set_image=lambda rgb: None)
    proposals = iter([(car, 0.97), (partial, 0.96), (mirror, local_confidence)])
    monkeypatch.setattr(instance, "candidates", lambda *args: iter([next(proposals)]))
    monkeypatch.setattr(foreground, "mirror_prompts", lambda *args: [(158, 51)])
    output, conflict = instance.isolate_road_car(
        np.zeros((h, w, 3), np.uint8),
        outline,
        depth,
        intrinsic,
        camera,
        [2.0, 4.0, 1.6],
        True,
    )
    if local_confidence > 0.9:
        assert conflict is None and np.array_equal(output, outline)
    else:
        assert conflict["reason"] == "unresolved_visible_accessory"
        assert conflict["region_xywh"] == [156, 48, 8, 7]


def test_metric_camera_scale_and_isolated_pose_do_not_read_the_heldout(
    tmp_path, monkeypatch
):
    from vehiclegs.reconstruction import registration

    x, y = np.meshgrid(np.linspace(-0.15, 0.15, 6), np.linspace(-0.15, 0.15, 5))
    xyz = np.column_stack((x.ravel(), y.ravel(), np.full(x.size, 2.0)))
    frames = [f"{i:05}" for i in range(17)]
    withheld = frames[7]
    train = set(frames) - {withheld}
    poses, times, image_lines = {}, {}, []
    for i, f in enumerate(frames):
        times[f] = i * 0.5
        center = 0.01 * (i - 8)
        poses[f] = np.diag([1.0, -1.0, -1.0, 1.0])
        poses[f][0, 3] = center * 2 + 0.005 * i
        if f in train:
            uv = (xyz[:, :2] - [center, 0]) / 2 * 100 + [50, 40]
            image_lines.extend(
                [
                    f"{i + 1} 1 0 0 0 {-center} 0 0 1 {f}.jpg",
                    " ".join(f"{u} {v} {j + 1}" for j, (u, v) in enumerate(uv)),
                ]
            )
    (tmp_path / "points3D.txt").write_text(
        "".join(f"{i + 1} {a} {b} {z} 0 0 0 0\n" for i, (a, b, z) in enumerate(xyz))
    )
    (tmp_path / "cameras.txt").write_text("1 PINHOLE 100 80 100 100 50 40\n")
    (tmp_path / "images.txt").write_text("\n".join(image_lines) + "\n")

    def sensor(raw, prefix, frame, upright):
        assert frame in train
        return np.full((80, 100), 4, np.float32)

    monkeypatch.setattr(registration, "metric_depth", sensor)
    fitted, audit = registration.metric_trajectory(
        None, "", tmp_path, train, poses, times, False
    )
    assert audit["scale_m_per_sfm_unit"] == pytest.approx(2.0)
    assert audit["training_registered"] == 16
    assert fitted[withheld][0, 3] == pytest.approx(
        (fitted[frames[6]][0, 3] + fitted[frames[8]][0, 3]) / 2
    )
    with pytest.raises(ValueError, match="outside the training partition"):
        registration.metric_trajectory(
            None, "", tmp_path, train - {frames[0]}, poses, times, False
        )


def test_rgb_depth_grid_preserves_native_portrait_and_rejects_unregistered_frame(
    tmp_path,
):
    path = tmp_path / "raw.zip"
    with ZipFile(path, "w") as raw:
        for f, rgb_hw, depth_hw in [
            ("00000", (48, 64), (12, 16)),
            ("00001", (64, 48), (16, 12)),
            ("00002", (64, 48), (12, 16)),
        ]:
            for field, ext, hw in (
                ("frame", ".jpg", rgb_hw),
                ("depth", ".png", depth_hw),
            ):
                raw.writestr(
                    f"scan/{field}_{f}{ext}",
                    cv2.imencode(ext, np.zeros(hw, np.uint8))[1].tobytes(),
                )
    with ZipFile(path) as raw:
        assert unregistered_rasters(raw, "scan/", ["00000", "00001", "00002"]) == {
            "00002": {"rgb_wh": [48, 64], "depth_wh": [16, 12]}
        }


@pytest.mark.parametrize("turns", [0, 1, 2, 3])
@pytest.mark.parametrize("label_turns", [0, 2])
def test_photograph_verified_official_mask_rotation(tmp_path, turns, label_turns):
    y, x = np.indices((96, 128))
    rgb = np.stack((x * 2, y * 2, (x + y) % 256), axis=2).astype(np.uint8)
    parts = np.zeros(rgb.shape[:2], np.uint8)
    parts[19:51, 25:75] = 7
    rgb[parts > 0] = [245, 248, 250]
    path = tmp_path / "parts.zip"
    with ZipFile(path, "w") as z:
        for folder, im in [("images", rgb[:, :, ::-1]), ("annotations", parts)]:
            rotation = turns if folder == "images" else label_turns
            ok, encoded = cv2.imencode(".png", np.rot90(im, rotation))
            assert ok
            z.writestr(f"set/{folder}/scan_frame_00011.png", encoded.tobytes())
    with ZipFile(path) as z:
        mask, evidence = annotated_mask(
            z, "vol/scan/", "00011", rgb, with_alignment=True
        )
        assert np.array_equal(mask, parts > 0)
        assert evidence["photograph_rotation_deg"] == ((-turns) % 4) * 90
        assert evidence["label_rotation_deg"] == ((-label_turns) % 4) * 90
        with pytest.raises(ValueError, match="photograph-matched"):
            annotated_mask(z, "vol/scan/", "00011", 255 - rgb)


def package(path, key, aid, binding, eligible):
    path.mkdir()
    n = 12
    weights = (
        3,
        torch.zeros(n, 3),
        torch.zeros(n, 1, 3),
        torch.zeros(n, 15, 3),
        torch.zeros(n, 20),
        torch.zeros(n, 3),
        torch.ones(n, 4),
        torch.zeros(n, 1),
        None,
    )
    checkpoint = path / "gs.pth"
    torch.save((weights, 1), checkpoint)
    dims = [1.2, 3.8, 1.6]
    asset = dict(
        id=aid,
        capture_key=key,
        checkpoint="gs.pth",
        family="car",
        dimensions_wlh_m=dims,
        visible_geometry={"dimensions_wlh_m": dims},
        native_to_me_object=np.eye(4).tolist(),
        gaussians=n,
        budget=1000,
        sh_degree=3,
        sh_coordinate_frame="asset_native",
        eligible=eligible,
        quality={"basis": "real_rgbd_holdout"},
    )
    write_json(
        path / FILES["report"],
        dict(
            method=METHOD,
            capture_key=key,
            id=aid,
            binding=binding,
            asset=asset,
            weight_bytes=checkpoint.stat().st_size,
            checkpoint_sha256=digest(checkpoint),
            preparation={"holdout": [{"frame_id": "00020"}]},
        ),
    )
    write_json(path / FILES["dimensions"], dims)
    write_json(path / FILES["validation"], [{"view": "00020"}])
    Image.new("RGB", (64, 48)).save(path / FILES["preview"])
    return path


def test_recover_publish_replace_own_capture_and_protect_existing_asset(tmp_path):
    root = tmp_path
    box = root / "realcar3d"
    box.mkdir()
    seed = box / "same"
    seed.mkdir()
    (seed / "gs.pth").write_bytes(b"seed")
    write_json(
        root / "catalog.json",
        dict(
            assets=[dict(id="same", family="car", gaussians=1)],
            candidate_assets=[],
            summary={},
        ),
    )
    key, aid = "A/same", "same__A"
    p = package(root / "fresh", key, aid, "first", False)
    p.rename(
        box / aid
    )  # Interrupted between the directory rename and catalog registration.
    assert publish(root, key, aid, "first")["status"] == "candidate"
    assert publish(root, key, aid, "first")["status"] == "candidate"
    cat = read(root / "catalog.json")
    assert len(cat["candidate_assets"]) == cat["summary"]["candidate_assets"] == 1
    p = package(root / "new", key, aid, "second", True)
    assert publish(root, key, aid, "second", p)["status"] == "me_eligible"
    cat = read(root / "catalog.json")
    assert not cat["candidate_assets"] and len(cat["assets"]) == 2
    assert (
        read(box / aid / "report.json")["binding"] == "second"
        and read(p / "report.json")["binding"] == "first"
    )
    other = "B/same"
    with pytest.raises((ValueError, FileExistsError)):
        publish(
            root,
            other,
            aid,
            "different",
            package(root / "conflict", other, aid, "different", False),
        )
    assert read(box / aid / "report.json")["capture_key"] == key
    assert (seed / "gs.pth").read_bytes() == b"seed"


def test_visual_rejection_follows_checkpoint_through_republication(tmp_path):
    root = tmp_path
    (root / "realcar3d").mkdir()
    write_json(root / "catalog.json", dict(assets=[], candidate_assets=[], summary={}))
    key, aid = "volume/car", "car"
    original = package(root / "old", key, aid, "old", True)
    old_digest = digest(original / "gs.pth")
    decision = {"decision": "rejected", "checkpoint_sha256": old_digest}
    write_json(
        root / "build/quality_review/visual_decisions.json",
        {key: {old_digest: decision}},
    )
    assert publish(root, key, aid, "old", original)["status"] == "candidate"
    assert publish(root, key, aid, "old")["status"] == "candidate"
    entry = read(root / "catalog.json")["candidate_assets"][0]
    assert entry["quality"]["visual_review"] == decision

    replacement = package(root / "new", key, aid, "new", True)
    ckpt = replacement / "gs.pth"
    weights, step = torch.load(ckpt, weights_only=True)
    weights[1][0, 0] = 0.1
    torch.save((weights, step), ckpt)
    report = read(replacement / FILES["report"])
    report.update(checkpoint_sha256=digest(ckpt), weight_bytes=ckpt.stat().st_size)
    write_json(replacement / FILES["report"], report)
    assert publish(root, key, aid, "new", replacement)["status"] == "me_eligible"
    result = read(root / "realcar3d" / aid / FILES["report"])
    assert result["visual_review_history"] == [decision]
    assert "visual_review" not in result["asset"]["quality"]
    assert read(root / "catalog.json")["candidate_assets"] == []


def test_automatic_reference_cannot_pass_independent_scoring_or_cross_partition():
    fit = {"training_frames": ["00"]}
    manifest = dict(
        train=[{"frame_id": "00"}],
        holdout=[dict(frame_id="10", mask_source="automatic_silhouette")],
        automatic_selection={},
    )
    with pytest.raises(ValueError, match="independent"):
        checked_partition(manifest, fit)
    checked_partition(manifest, fit, allow_automatic=True)
    manifest["split_excluded_neighbors"] = ["00"]
    with pytest.raises(ValueError, match="disjoint"):
        checked_partition(manifest, fit, allow_automatic=True)


def test_split_and_resume_bind_each_capture(tmp_path):
    ids = [f"{i:03d}" for i in range(48)]
    theta = np.linspace(0, 2 * np.pi, len(ids), endpoint=False)
    bearings = dict(zip(ids, np.c_[np.cos(theta), np.sin(theta)]))
    index = {f: i for i, f in enumerate(ids)}
    selected = distributed(ids, bearings, 3, indices=index)
    assert len(selected) == 3 and all(
        abs(index[a] - index[b]) > 4 for a in selected for b in selected if a != b
    )
    row = dict(archive="A.zip", directory="same")
    inv = {"captures": {"A/same": row, "B/same": row}, "sources": {"A.zip": [100, 20]}}
    settings = dict(fit="fit", prepare="auto")
    a = capture_binding(settings, inv, "A/same", {})
    assert a != capture_binding(settings, inv, "B/same", {})
    assert a != capture_binding(dict(settings, prepare="updated"), inv, "A/same", {})
    checked = {"A/same": dict(binding="independent", prepared="old", recipe="baseline")}
    a = capture_binding(settings, inv, "A/same", checked)
    checked["A/same"]["prepared"] = "moved"
    assert a == capture_binding(
        dict(settings, prepare="updated"), inv, "A/same", checked
    )
    (tmp_path / "views").mkdir()
    np.savez(
        tmp_path / "views/f.npz", mask=np.zeros((6, 5), bool), depth_m=np.ones((6, 5))
    )
    with pytest.raises(ValueError, match="regression"):
        check_regions(tmp_path, {"f": [["ground", "多收", 1, 4, 1, 5]]})


def test_reviewed_preparation_binds_only_its_own_capture(tmp_path, monkeypatch):
    from vehiclegs import build
    from vehiclegs.reconstruction import automatic, foreground
    from vehiclegs.workspace import digest

    library = tmp_path / "library"
    dataset = tmp_path / "dataset"
    models = tmp_path / "models"
    for directory in (library, dataset, models):
        directory.mkdir()
    for name in ("A.zip", "B.zip", build.SEGMENTS):
        (dataset / name).touch()
    for name in ("sam.pth", "model.safetensors", "config.json", "preprocessor_config.json"):
        (models / name).touch()
    write_json(library / "catalog.json", {"assets": [], "candidate_assets": []})
    captures = {f"{v}/car": {"archive": f"{v}.zip", "directory": "car"} for v in ("A", "B")}
    monkeypatch.setattr(build, "scan", lambda *_: captures)
    monkeypatch.setattr(build, "reviewed_inputs", lambda: {})
    monkeypatch.setattr(automatic, "heading_reference", lambda _: {})
    monkeypatch.setattr(build, "MODEL_DIR", models)
    monkeypatch.setattr(foreground, "predictor_path", lambda path: path / "sam.pth")
    inventory, original, _, before = build.inputs(library, dataset)

    owner = library / "build/reviewed_inputs/A/car"
    prepared = owner / "rounds/accepted/prepared"
    prepared.mkdir(parents=True)
    manifest = prepared / "capture.json"
    write_json(manifest, {"capture_key": "A/car"})
    receipt = dict(capture_key="A/car", prepared="rounds/accepted/prepared",
                   prepared_manifest_sha256=digest(manifest), recipe="balanced_silhouette")
    write_json(owner / "review.json", receipt)
    _, approved, _, after = build.inputs(library, dataset)
    assert before == after
    assert approved["A/car"]["binding"] == digest(manifest)
    assert approved["A/car"]["prepared"] == str(prepared)
    for key in captures:
        changed = capture_binding(before, inventory, key, original) != capture_binding(after, inventory, key, approved)
        assert changed == (key == "A/car")

    write_json(manifest, {"capture_key": "B/car"})
    with pytest.raises(ValueError, match="does not match"):
        build.inputs(library, dataset)
    write_json(owner / "review.json", {**receipt, "prepared": "../../B/car"})
    with pytest.raises(ValueError, match="outside this capture"):
        build.inputs(library, dataset)
