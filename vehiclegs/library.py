"""Publish accepted compact assets and recover an interrupted single-writer run."""

import json
import os
import shutil
from collections import Counter
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from .assets import describe_asset, library_file, photograph_score
from .inventory import body_group, reviews, source_attributes
from .similarity import Descriptor


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temp.replace(path)


def component(name):
    if not isinstance(name, str) or not name or name in (".", "..") or Path(name).name != name:
        raise ValueError(f"Invalid asset path component: {name!r}")
    return name


class Library:
    def __init__(self, root, device):
        self.root, self.device = root.resolve(), device
        self.directory = self.root / "dedup"
        self.directory.mkdir(exist_ok=True)
        self.catalog_path = self.root / "catalog.json"
        self.catalog = json.loads(self.catalog_path.read_text())
        if self.catalog["protocol"]["type"] != "vehicle_asset_library":
            raise ValueError("Expected the published compact vehicle library")
        self.review = reviews(self.root)
        self.stage = self.directory / "staging"
        self.journal = self.directory / "publication.json"
        if self.journal.exists():
            self.finish_publication()
        path = self.directory / "representatives.json"
        self.index = json.loads(path.read_text()) if path.exists() else {}
        self.representatives, self.seeds, self.built, self.rows = {}, {}, {}, {}
        rows = self.catalog["assets"]
        if len({r["id"] for r in rows}) != len(rows):
            raise ValueError("Duplicate asset ID in the compact catalog")
        for row in rows:
            if row.get("source_dataset") == "3DRealCar" and row.get("eligible") is True:
                self.register(row)
        self.index = {key: self.index[key] for key in self.representatives}
        write_json(path, self.index)

    def register(self, row, descriptor=None):
        aid = component(row["id"])
        path = library_file(self.root, row["checkpoint"])
        stat = path.stat()
        if not path.is_file() or stat.st_size == 0:
            raise ValueError(f"Empty compact checkpoint {path}")
        # Invalidate the descriptor when its render inputs or extraction protocol change.
        stamp = [
            1,
            row["checkpoint"],
            stat.st_size,
            stat.st_mtime_ns,
            row["gaussians"],
            row["budget"],
            row["family"],
            row["sh_degree"],
            row["sh_coordinate_frame"],
            row["native_to_me_object"],
            row["visible_geometry"]["dimensions_wlh_m"],
        ]
        rel = f"dedup/descriptors/{aid}.npz"
        cache = self.root / rel
        if descriptor is None and self.index.get(aid, {}).get("stamp") == stamp and cache.is_file():
            try:
                descriptor = Descriptor.load(cache)
                if (
                    len(descriptor.angles) < 4
                    or np.any(descriptor.error != 0)
                    or not np.allclose(descriptor.wlh, row["visible_geometry"]["dimensions_wlh_m"])
                ):
                    raise ValueError(f"Descriptor disagrees with compact catalog: {aid}")
            except (OSError, KeyError, ValueError, EOFError, BadZipFile):
                descriptor = None
            else:
                self._remember(row, descriptor, rel, stamp)
                return
        if descriptor is None:
            descriptor = describe_asset(self.root, row, self.device)
        cache.parent.mkdir(parents=True, exist_ok=True)
        temp = cache.with_suffix(".tmp")
        descriptor.save(temp)
        descriptor = Descriptor.load(temp)
        temp.replace(cache)
        self._remember(row, descriptor, rel, stamp)

    def _remember(self, row, descriptor, rel, stamp):
        aid = row["id"]
        self.rows[aid] = row
        key = row.get("capture_key")
        name = row["source_id"]
        annotation = row.get("annotation") or {}
        if key:
            group = self.review.get(key, row["body_group"])
        else:
            group = self.review.get("asset/" + aid, body_group(annotation, name, family=row.get("family")))
        self.representatives[aid] = (group, descriptor)
        target, identity = (self.built, key) if key else (self.seeds, name)
        if identity in target and target[identity] != aid:
            raise ValueError(f"Ambiguous compact source identity {identity!r}")
        target[identity] = aid
        self.index[aid] = dict(
            source_id=name,
            capture_key=key,
            body_group=group,
            attributes=source_attributes(annotation),
            checkpoint=row["checkpoint"],
            dimensions_wlh_m=descriptor.wlh.tolist(),
            descriptor=rel,
            stamp=stamp,
        )

    def photo_score(self, asset_id, observed):
        return photograph_score(self.root, self.rows[asset_id], self.device, observed)

    def publish(self, key, capture):
        """The builder has exited successfully. Verify all inputs before the commit point."""
        stage = self.stage / "asset"
        row = json.loads((stage / "asset.json").read_text())
        if row.get("eligible") is not True or not isinstance(row.get("family"), str) or not row["family"]:
            raise ValueError("Builder must supply an eligible, classified compact asset")
        aid = component(key.replace("/", "--", 1))
        target = self.root / "realcar3d" / aid
        if target.exists() or any(r["id"] == aid for r in self.catalog["assets"]):
            raise FileExistsError(f"Existing asset already owns {aid}")
        if row["checkpoint"] != "gs.pth":
            raise ValueError("The builder output must contain gs.pth")
        descriptor = describe_asset(stage, row, self.device)
        nominal = np.asarray(row.get("dimensions_wlh_m", descriptor.wlh), float)
        if nominal.shape != (3,) or not np.isfinite(nominal).all() or nominal.min() <= 0:
            raise ValueError("Invalid nominal dimensions in builder output")
        # Read back the staged descriptor before making the model visible to other candidates.
        staged_features = self.stage / "descriptor.npz"
        descriptor.save(staged_features)
        Descriptor.load(staged_features)
        prefix = target.relative_to(self.root)
        files = row.get("files", {})
        for name in files.values():
            if not library_file(stage, name).is_file():
                raise FileNotFoundError(name)
        if any(p.is_symlink() for p in stage.rglob("*")):
            raise ValueError("A published asset must contain standalone files")
        row.update(
            id=aid,
            capture_key=key,
            source_dataset="3DRealCar",
            source_id=capture["directory"],
            annotation=capture["annotation"],
            body_group=capture["body_group"],
            checkpoint=str(prefix / "gs.pth"),
            dimensions_wlh_m=nominal.tolist(),
            files={k: str(prefix / v) for k, v in files.items()},
        )
        write_json(self.journal, row)
        self.finish_publication()
        self.register(row, descriptor)
        write_json(self.directory / "representatives.json", self.index)
        return aid

    def finish_publication(self):
        row = json.loads(self.journal.read_text())
        target = library_file(self.root, row["checkpoint"]).parent
        model = self.stage / "asset"
        if model.exists():
            if target.exists():
                raise FileExistsError(f"Publication target already exists: {target}")
            target.parent.mkdir(parents=True, exist_ok=True)
            model.rename(target)
        if not (target / "gs.pth").is_file():
            raise FileNotFoundError(target / "gs.pth")
        existing = next((r for r in self.catalog["assets"] if r["id"] == row["id"]), None)
        if existing is None:
            self.catalog["assets"].append(row)
            rows = self.catalog["assets"]
            self.catalog["summary"].update(
                assets=len(rows),
                families=dict(Counter(r["family"] for r in rows)),
                gaussians=sum(r["gaussians"] for r in rows),
            )
            write_json(self.catalog_path, self.catalog)
        elif existing != row:
            raise ValueError(f"Conflicting publication: {row['id']}")
        self.journal.unlink()
        if self.stage.exists():
            shutil.rmtree(self.stage)
