import hashlib
import json
import pickle
import shlex
import shutil
import subprocess
from collections import Counter
from contextlib import ExitStack
from itertools import groupby
from zipfile import BadZipFile, ZipFile

import numpy as np

from .captures import describe_capture, segment_index
from .inventory import SEGMENTS, scan
from .library import write_json
from .similarity import compare


def fingerprint(data):
    return hashlib.sha256(json.dumps(data, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def inventory(library, dataset):
    files = {
        p.name: [p.stat().st_size, p.stat().st_mtime_ns]
        for p in dataset.iterdir()
        if p.suffix in (".zip", ".xlsx")
    }
    signature = fingerprint(
        [
            2,
            files,
            library.review,
            {
                k: (v["source_id"], v["body_group"], library.rows[k].get("annotation"))
                for k, v in library.index.items()
                if v["capture_key"] is None
            },
        ]
    )
    path = library.directory / "inventory.json"
    saved = json.loads(path.read_text()) if path.exists() else {}
    if saved.get("signature") == signature:
        return saved
    rows = scan(dataset, library.review)
    names = Counter(r["directory"] for r in rows.values())
    for row in rows.values():
        aid = library.seeds.get(row["directory"])
        if aid is not None and names[row["directory"]] == 1:
            row.update(
                seed_asset_id=aid,
                body_group=library.index[aid]["body_group"],
                body_group_source="compact_library",
                annotation=library.rows[aid].get("annotation") or {},
                attributes=library.index[aid]["attributes"],
            )
    saved = dict(signature=signature, sources=files, captures=rows)
    write_json(path, saved)
    return saved


def finite_values(array):
    return [float(x) if np.isfinite(x) else None for x in array]


def decide(library, key, capture, previous, stamp, observe):
    group = capture["body_group"]
    record = dict(capture=key, body_group=group, stamp=stamp)
    aid = library.built.get(key) or capture.get("seed_asset_id")
    if aid:
        return dict(record, status="known", asset_id=aid)
    if previous.get("status") == "similar" and previous.get("stamp") == stamp:
        target = library.index.get(previous["asset_id"])
        if (
            target is not None
            and group is not None
            and target["body_group"] == group
            and previous.get("target_stamp") == fingerprint(target["stamp"])
        ):
            return previous
    if group is None:
        return dict(record, status="needs_build", reason="unclassified")
    if not any(g == group for g, _ in library.representatives.values()):
        return dict(record, status="needs_build", reason="new_body_group")
    if observe is None:
        return dict(record, status="needs_build", reason="missing_segmentation_archive")
    observed, reason = observe(key)
    record.update(
        measurement=reason,
        wlh_m=finite_values(observed.wlh),
        uncertainty_wlh_m=finite_values(observed.error),
        registered_views=len(observed.angles),
    )
    record.update(compare(group, observed, library.representatives, library.photo_score))
    if record["status"] == "similar":
        record["target_stamp"] = fingerprint(library.index[record["asset_id"]]["stamp"])
    return record


def build(library, dataset, key, capture, builder):
    if library.stage.exists():
        shutil.rmtree(library.stage)
    output = library.stage / "asset"
    output.mkdir(parents=True)
    request = library.stage / "request.json"
    segments = dataset / SEGMENTS
    write_json(
        request,
        dict(
            capture_key=key,
            archive=str(dataset / capture["archive"]),
            prefix=key + "/",
            annotation=capture["annotation"],
            body_group=capture["body_group"],
            segment_archive=str(segments) if segments.exists() else None,
        ),
    )
    subprocess.run([*shlex.split(builder), str(request), str(output)], check=True)
    return library.publish(key, capture)


def run(library, dataset, selected=(), builder=None):
    dataset = dataset.resolve()
    manifest = inventory(library, dataset)
    captures = manifest["captures"]
    unknown = set(selected) - captures.keys()
    if unknown:
        raise ValueError(f"Unknown capture selection: {sorted(unknown)}")
    wanted = set(selected)
    keys = [key for key in captures if not wanted or key in wanted]
    counts = Counter()
    with ExitStack() as stack:
        segments, masks = None, None
        for archive, items in groupby(keys, key=lambda key: captures[key]["archive"]):
            with ExitStack() as volume:
                raw = None

                def observe(key):
                    nonlocal raw, segments, masks
                    if segments is None:
                        segments = stack.enter_context(ZipFile(dataset / SEGMENTS))
                        masks = segment_index(segments)
                    if raw is None:
                        raw = volume.enter_context(ZipFile(dataset / archive))
                    return describe_capture(raw, segments, masks, key)

                for key in items:
                    capture = captures[key]
                    path = library.directory / "decisions" / (key + ".json")
                    previous = json.loads(path.read_text()) if path.is_file() else {}
                    stamp = fingerprint(
                        [
                            2,
                            manifest["sources"][archive],
                            manifest["sources"].get(SEGMENTS),
                            capture["body_group"],
                        ]
                    )
                    record = dict(capture=key, body_group=capture["body_group"], stamp=stamp)
                    try:
                        record = decide(
                            library,
                            key,
                            capture,
                            previous,
                            stamp,
                            observe if SEGMENTS in manifest["sources"] else None,
                        )
                        if record["status"] == "needs_build" and builder is not None:
                            aid = build(library, dataset, key, capture, builder)
                            record.update(status="built", asset_id=aid)
                    except (
                        OSError,
                        KeyError,
                        ValueError,
                        TypeError,
                        EOFError,
                        IndexError,
                        RuntimeError,
                        BadZipFile,
                        pickle.UnpicklingError,
                        subprocess.CalledProcessError,
                    ) as exc:
                        if library.journal.exists() or any(
                            r.get("capture_key") == key for r in library.catalog["assets"]
                        ):
                            raise  # Finish interrupted publication before comparing another vehicle.
                        record.update(status="failed", error=f"{type(exc).__name__}: {exc}")
                    write_json(path, record)
                    counts[record["status"]] += 1
                    print(key, record["status"], record.get("asset_id", record.get("error", "")), flush=True)
    return dict(counts)
