"""Exercise real ZIPs, CUDA renders, subprocess publication and process restart in a temp library."""

import json
import shutil
import sys
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
import pytest
import torch

if __name__ == "__main__":
    # The fixture is an already accepted compact reconstruction, never a production build.
    args = json.loads(Path(sys.argv[-2]).read_text())
    template = Path(args["archive"]).parent / "fixture"
    for name in ("asset.json", "gs.pth"):
        shutil.copyfile(template / name, Path(sys.argv[-1]) / name)
    if sys.argv[1] == "corrupt":
        (Path(sys.argv[-1]) / "gs.pth").write_bytes(b"truncated")
    sys.exit(0)


from vehiclegs.assets import camera
from vehiclegs.inventory import SEGMENTS
from vehiclegs.library import Library, write_json
from vehiclegs.workflow import inventory, run

SOURCE = Path("/data/vehicle_assets")
NAMES = [f"2099_01_01_00_00_{k:02d}" for k in range(1, 5)]
VOLUME = "0-200"
KEYS = [VOLUME + "/" + n for n in NAMES]


def spreadsheets(dataset):
    tag = 'xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"'
    rows = []
    for i, name in enumerate(NAMES, 2):
        cells = [(c, name if c == "B" else "Sedan") for c in ("B", "F")]
        xml = "".join(f'<c r="{col}{i}" t="inlineStr"><is><t>{value}</t></is></c>' for col, value in cells)
        rows.append(f'<row r="{i}">{xml}</row>')
    for name in ("annotation2000", "annotation200", "annotation300"):
        with ZipFile(dataset / (name + ".xlsx"), "w") as z:
            content = "".join(rows) if name == "annotation2000" else ""
            z.writestr(
                "xl/worksheets/sheet1.xml", f"<worksheet {tag}><sheetData>{content}</sheetData></worksheet>"
            )


def test_equal_folder_names_in_two_volumes_are_distinct_candidates(tmp_path):
    from types import SimpleNamespace

    dataset = tmp_path / "dataset"
    dataset.mkdir()
    spreadsheets(dataset)
    for volume in ("0-200", "200-400"):
        with ZipFile(dataset / (volume + ".zip"), "w") as archive:
            archive.writestr(volume + "/" + NAMES[0] + "/frame_00000.json", "{}")
    lib = SimpleNamespace(directory=tmp_path / "dedup", review={}, seeds={NAMES[0]: "seed"}, index={})
    rows = inventory(lib, dataset)["captures"]
    assert set(rows) == {volume + "/" + NAMES[0] for volume in ("0-200", "200-400")}
    assert all("seed_asset_id" not in row for row in rows.values())


@torch.no_grad()
def synthetic_observations(raw, seg, row, key):
    from gsplat.rendering import rasterization

    p, _ = torch.load(SOURCE / row["checkpoint"], map_location="cuda", weights_only=True, mmap=True)
    radius = np.linalg.norm(row["visible_geometry"]["dimensions_wlh_m"]) * 1.6
    intrinsic = np.array([[320.0, 0, 128], [0, 320.0, 128], [0, 0, 1.0]])
    world_from_body = np.eye(4)
    world_from_body[:3, :3] = [[1, 0, 0], [0, 0, 1], [0, -1, 0]]
    raw.writestr(key + "/info.json", json.dumps({"numImages": 24}))
    for i in range(24):
        body_view = camera(i * 15, 15, radius)
        native_view = body_view @ row["native_to_me_object"]
        rgbd, alpha, _ = rasterization(
            means=p[1],
            quats=torch.nn.functional.normalize(p[6], dim=1),
            scales=p[5].exp(),
            opacities=p[7].sigmoid().flatten(),
            colors=torch.cat(p[2:4], dim=1),
            sh_degree=3,
            viewmats=p[1].new_tensor(native_view)[None],
            Ks=p[1].new_tensor(intrinsic)[None],
            width=256,
            height=256,
            packed=False,
            render_mode="RGB+ED",
        )
        rgb = (rgbd[0, :, :, :3] / alpha[0].clamp_min(0.01)).clamp(0, 1).mul(255).byte().cpu().numpy()
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        mask = (alpha[0, :, :, 0] >= 0.5).cpu().numpy()
        depth = np.where(mask, rgbd[0, :, :, 3].cpu().numpy() * 1000, 0).astype("uint16")
        num = f"{i:05d}"
        pose = world_from_body @ np.linalg.inv(body_view) @ np.diag([1, -1, -1, 1])
        raw.writestr(
            f"{key}/frame_{num}.json",
            json.dumps(dict(intrinsics=intrinsic.ravel().tolist(), cameraPoseARFrame=pose.ravel().tolist())),
        )
        for stem, arr in (("depth", depth), ("conf", mask.astype("uint8") * 2)):
            raw.writestr(f"{key}/{stem}_{num}.png", cv2.imencode(".png", arr)[1].tobytes())
        if i % 6 == 1:
            raw.writestr(f"{key}/frame_{num}.jpg", cv2.imencode(".jpg", bgr)[1].tobytes())
            suffix = f"/train/{key.split('/')[1]}_frame_{num}.png"
            seg.writestr(
                "release/annotations" + suffix, cv2.imencode(".png", mask.astype("uint8"))[1].tobytes()
            )
            seg.writestr("release/images" + suffix, cv2.imencode(".png", bgr)[1].tobytes())


@pytest.mark.skipif(
    not torch.cuda.is_available() or not (SOURCE / "catalog.json").exists(),
    reason="requires a CUDA GPU and the compact library",
)
def test_build_reuse_failure_and_recovery(tmp_path, monkeypatch):
    root, dataset = tmp_path / "library", tmp_path / "captures"
    root.mkdir()
    dataset.mkdir()
    catalog = json.loads((SOURCE / "catalog.json").read_text())
    seed = next(
        r.copy() for r in catalog["assets"] if (r.get("annotation") or {}).get("vehicle_type") == "SUV"
    )
    sedan = next(
        r.copy() for r in catalog["assets"] if (r.get("annotation") or {}).get("vehicle_type") == "Sedan"
    )
    (root / "stock").mkdir()
    shutil.copyfile(SOURCE / seed["checkpoint"], root / "stock/gs.pth")
    seed.update(checkpoint="stock/gs.pth", source_id=NAMES[0], files={})
    catalog["assets"] = [seed]
    write_json(root / "catalog.json", catalog)
    fixture = dataset / "fixture"
    fixture.mkdir()
    shutil.copyfile(SOURCE / sedan["checkpoint"], fixture / "gs.pth")
    write_json(fixture / "asset.json", dict(sedan, checkpoint="gs.pth", files={}))
    spreadsheets(dataset)
    with ZipFile(dataset / (VOLUME + ".zip"), "w") as raw, ZipFile(dataset / SEGMENTS, "w") as seg:
        for key in KEYS:
            raw.writestr(key + "/", "")
        synthetic_observations(raw, seg, sedan, KEYS[2])
    lib = Library(root, "cuda:0")
    assert run(lib, dataset, KEYS[:1], "/bin/false") == {"known": 1}
    assert run(lib, dataset, KEYS[1:2], "/bin/false") == {"failed": 1}
    assert len(lib.representatives) == 1
    builder = f"{sys.executable} {Path(__file__).resolve()}"
    assert run(lib, dataset, KEYS[1:2], builder + " corrupt") == {"failed": 1}
    assert len(Library(root, "cuda:0").representatives) == 1
    assert run(lib, dataset, KEYS[1:3], builder) == {"built": 1, "similar": 1}
    target = lib.built[KEYS[1]]
    assert json.loads((lib.directory / "decisions" / (KEYS[2] + ".json")).read_text())["asset_id"] == target
    restored = Library(root, "cuda:0")
    assert run(restored, dataset, KEYS[:3], "/bin/false") == {"known": 2, "similar": 1}
    assert len(restored.representatives) == 2
    # Simulate interruption after staged files passed verification but before the catalog swap.
    import vehiclegs.library as module

    original_write = module.write_json

    def interrupt_catalog(path, value):
        if path == restored.catalog_path:
            raise KeyboardInterrupt
        original_write(path, value)

    monkeypatch.setattr(module, "write_json", interrupt_catalog)
    with pytest.raises(KeyboardInterrupt):
        run(restored, dataset, KEYS[3:], builder)
    monkeypatch.setattr(module, "write_json", original_write)
    again = Library(root, "cuda:0")
    assert run(again, dataset, KEYS[3:], "/bin/false") == {"known": 1}
    assert len(again.representatives) == 3
    assert len({r["id"] for r in again.catalog["assets"]}) == 3
