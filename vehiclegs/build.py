"""Bounded one-process-per-GPU construction of every selected 3DRealCar capture."""

from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from contextlib import ExitStack, redirect_stdout, redirect_stderr
from datetime import datetime, timezone
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import traceback

import numpy as np

from .compact import METHOD, catalog_entry, inspect_package, pack, publish
from .inventory import SEGMENTS, reviews, scan
from .library import component, write_json
from .workspace import DEFAULT_ROOT, INPUT, MODEL, REVIEW, digest, locked, read


MODEL_DIR = (
    DEFAULT_ROOT.parents[1] / "local_assets/semantics/Mask2Former-Swin-L-Mapillary"
)
AUTOMATIC_RECIPE = "balanced_silhouette"


def fingerprint(value):
    data = json.dumps(
        value, ensure_ascii=False, sort_keys=True, allow_nan=False
    ).encode()
    return hashlib.sha256(data).hexdigest()


def source_stat(path):
    stat = path.stat()
    return [stat.st_size, stat.st_mtime_ns]


def reviewed_inputs():
    summary = DEFAULT_ROOT / "mask_review/候选复核汇总.json"
    if not summary.is_file():
        return {}
    result = {}
    for item in read(summary)["cars"].values():
        car = DEFAULT_ROOT / component(item["car"])
        adopted = car / REVIEW / "采用.json"
        run = (
            car
            if adopted.is_file() and read(adopted).get("round") == item["round"]
            else DEFAULT_ROOT / item["run"]
        )
        fit = read(run / MODEL / "training.json")
        prepared = run / INPUT
        binding = digest(prepared / "capture.json")
        if (
            fit["prepared_manifest_sha256"] != binding
            or read(prepared / "capture.json")["capture_key"] != fit["capture_key"]
        ):
            raise ValueError(f"Reviewed input does not match its fit: {car}")
        result[fit["capture_key"]] = dict(
            prepared=str(prepared),
            binding=binding,
            recipe=fit["recipe"],
            budget=fit["budget"],
            round=item["round"],
            regions=read(run / REVIEW / "掩码取样.json"),
        )
    return result


def check_regions(prepared, regions):
    results = []
    for frame, boxes in regions.items():
        with np.load(prepared / "views" / (frame + ".npz"), allow_pickle=False) as v:
            mask, depth = v["mask"], v["depth_m"]
        for part, kind, x0, x1, y0, y1 in boxes:
            if not (0 <= x0 < x1 <= mask.shape[1] and 0 <= y0 < y1 <= mask.shape[0]):
                raise ValueError(f"Region outside {frame}: {part}")
            roi = np.s_[y0:y1, x0:x1]
            foreground = int(mask[roi].sum())
            measured = int(np.count_nonzero(depth[roi]))
            expected = 0 if kind == "多收" else (x1 - x0) * (y1 - y0)
            if foreground != expected or (expected == 0 and measured):
                raise ValueError(
                    f"Reviewed mask regression at {frame} {part}: {foreground}/{expected}, depth={measured}"
                )
            results.append(
                dict(
                    frame=frame,
                    part=part,
                    box=[x0, x1, y0, y1],
                    foreground=foreground,
                    depth=measured,
                )
            )
    return results


def inputs(root, dataset):
    from .reconstruction.automatic import heading_reference

    state = root / "build"
    state.mkdir(exist_ok=True)
    sources = {
        p.name: source_stat(p)
        for p in dataset.iterdir()
        if p.suffix in (".zip", ".xlsx")
    }
    if SEGMENTS not in sources:
        raise FileNotFoundError(dataset / SEGMENTS)
    annotations = reviews(root)
    inventory_path = state / "inventory.json"
    signature = fingerprint(
        [
            str(dataset),
            sources,
            annotations,
            digest(Path(__file__).with_name("inventory.py")),
        ]
    )
    inventory = read(inventory_path) if inventory_path.exists() else {}
    if inventory.get("signature") != signature:
        captures = scan(dataset, annotations)
        catalog = read(root / "catalog.json")
        reserved = {
            r["id"]
            for group in ("assets", "candidate_assets")
            for r in catalog.get(group, [])
            if r.get("quality", {}).get("basis") != "real_rgbd_holdout"
        }
        counts = Counter(r["directory"] for r in captures.values())
        for key, r in captures.items():
            name = r["directory"]
            r["asset_id"] = component(
                name + "__" + key.split("/")[0]
                if name in reserved or counts[name] > 1
                else name
            )
        if len({r["asset_id"] for r in captures.values()}) != len(captures):
            raise ValueError(
                "Two capture keys resolve to the same compact asset directory"
            )
        inventory = dict(signature=signature, sources=sources, captures=captures)
        write_json(inventory_path, inventory)
    approved = reviewed_inputs()
    source_dir = Path(__file__).parent
    from .reconstruction.foreground import predictor_path

    recon = source_dir / "reconstruction"
    prep_code = {
        p.name: digest(p)
        for p in (
            source_dir / "captures.py",
            *(
                recon / (name + ".py")
                for name in ("data", "automatic", "foreground", "geometry", "equipment", "registration")
            ),
        )
    }
    models = {
        p.name: source_stat(p)
        for p in (
            predictor_path(MODEL_DIR),
            MODEL_DIR / "model.safetensors",
            MODEL_DIR / "config.json",
            MODEL_DIR / "preprocessor_config.json",
        )
    }
    heading_path = state / "heading.json"
    heading_source = fingerprint(
        [{k: v["binding"] for k, v in approved.items()}, prep_code["automatic.py"]]
    )
    direction = read(heading_path) if heading_path.is_file() else {}
    if direction.get("source") != heading_source:
        direction = dict(source=heading_source, families=heading_reference(approved))
        write_json(heading_path, direction)
    settings = dict(
        fit=fingerprint(
            [
                str(dataset),
                digest(recon / "train.py"),
                digest(source_dir / "assets.py"),
                digest(source_dir / "evaluation/compare.py"),
                digest(source_dir / "evaluation/placement.py"),
                digest(source_dir / "compact.py"),
            ]
        ),
        prepare=fingerprint([prep_code, models, sources[SEGMENTS], direction, AUTOMATIC_RECIPE]),
    )
    # A reviewed single-car input stays bound to that capture on selected and full builds.
    # Keep the common automatic heading reference independent of these targeted corrections.
    reviewed_root = state / "reviewed_inputs"
    for receipt in sorted(reviewed_root.glob("*/*/review.json")):
        key = receipt.parent.relative_to(reviewed_root).as_posix()
        item = read(receipt)
        prepared = (receipt.parent / item["prepared"]).resolve()
        if not prepared.is_relative_to(receipt.parent.resolve()):
            raise ValueError(f"Reviewed input belongs outside this capture: {key}")
        manifest = prepared / "capture.json"
        binding = digest(manifest)
        if (
            key not in inventory["captures"]
            or item["capture_key"] != key
            or read(manifest)["capture_key"] != key
            or item["prepared_manifest_sha256"] != binding
        ):
            raise ValueError(f"Reviewed preparation does not match its capture and receipt: {key}")
        approved[key] = dict(
            prepared=str(prepared),
            binding=binding,
            recipe=item["recipe"],
            budget=item.get("budget"),
            regions=item.get("regions", {}),
        )
    return inventory, approved, direction["families"], settings


def capture_binding(settings, inventory, key, approved):
    row = inventory["captures"][key]
    pinned = {k: v for k, v in approved.get(key, {}).items() if k != "prepared"}
    return fingerprint(
        [
            settings["fit"],
            None if pinned else settings["prepare"],
            key,
            row,
            inventory["sources"][row["archive"]],
            pinned,
        ]
    )


def worker(root, dataset, key, row, binding, approved, gpu, reference):
    import cv2
    import torch
    from .reconstruction.automatic import select_case
    from .reconstruction.data import prepare_case
    from .reconstruction.train import train

    torch.cuda.set_device(gpu)
    torch.set_num_threads(4)
    cv2.setNumThreads(3)
    work = root / "build/staging" / key
    log = root / "build/logs" / (key + ".log")
    log.parent.mkdir(parents=True, exist_ok=True)
    with (
        log.open("a", buffering=1) as log_file,
        redirect_stdout(log_file),
        redirect_stderr(log_file),
    ):
        try:
            if work.exists():
                shutil.rmtree(work)
            work.mkdir(parents=True)
            if approved:
                prepared = Path(approved["prepared"])
                regions = check_regions(prepared, approved["regions"])
                recipe, budget = approved["recipe"], approved["budget"]
            else:
                case = select_case(
                    dataset, key, row, work / "source", MODEL_DIR, gpu, reference
                )
                prepared = work / "prepared"
                prepare_case(dataset, case, prepared, model_dir=MODEL_DIR, gpu=gpu)
                recipe, budget, regions = AUTOMATIC_RECIPE, None, []
            train(prepared, work / "model", f"cuda:{gpu}", budget, recipe)
            pack(prepared, work, key, row["asset_id"], binding, gpu, regions)
        except Exception:
            traceback.print_exc()
            raise
        finally:
            torch.cuda.empty_cache()


def run_build(root, dataset, selected, gpus):
    import torch

    # Spawned interpreters inherit the bare container locale, including on non-ASCII captures.
    os.environ["PYTHONUTF8"] = "1"

    root, dataset = root.resolve(), dataset.resolve()
    state = root / "build"
    state.mkdir(exist_ok=True)
    if (
        len(gpus) not in (1, 2)
        or len(set(gpus)) != len(gpus)
        or any(g < 0 or g >= torch.cuda.device_count() for g in gpus)
    ):
        raise ValueError("Select one or two distinct available CUDA devices")
    with locked(state), ExitStack() as stack:
        inventory, approved, reference, settings = inputs(root, dataset)
        captures = inventory["captures"]
        keys = list(dict.fromkeys(selected or captures))
        if unknown := set(keys) - captures.keys():
            raise ValueError(f"Unknown capture keys: {sorted(unknown)}")
        catalog = read(root / "catalog.json")
        registered = {
            r["id"]: (pool, r)
            for pool in ("assets", "candidate_assets")
            for r in catalog.get(pool, [])
        }
        counts, pending = Counter(), []

        def record(key, binding, result):
            write_json(
                state / "records" / (key + ".json"),
                dict(capture_key=key, binding=binding, **result),
            )
            counts[result["status"]] += 1
            print(
                key,
                result["status"],
                result.get("error", result.get("asset_id", "")),
                flush=True,
            )

        for key in keys:
            row = captures[key]
            aid = row["asset_id"]
            target = root / "realcar3d" / aid
            binding = capture_binding(settings, inventory, key, approved)
            path = state / "records" / (key + ".json")
            prior = read(path) if path.is_file() else {}
            if not target.exists():
                pending.append((key, binding))
                continue
            try:
                identity = read(target / "report.json")
                if (
                    identity.get("method"),
                    identity.get("capture_key"),
                    identity.get("id"),
                ) != (METHOD, key, aid):
                    raise ValueError(
                        f"Another asset owns the output directory {target}"
                    )
            except (OSError, ValueError) as exc:
                record(key, binding, dict(status="failed", error=str(exc)))
                continue
            if identity.get("binding") != binding:
                pending.append((key, binding))
                continue
            try:
                if (
                    prior.get("binding") == binding
                    and prior.get("asset_id") == aid
                    and prior.get("status") in {"candidate", "me_eligible"}
                    and registered.get(aid)
                    == catalog_entry(identity["asset"], target.relative_to(root))
                    and (target / "gs.pth").is_file()
                    and prior.get("checkpoint_mtime_ns")
                    == (target / "gs.pth").stat().st_mtime_ns
                ):
                    inspect_package(target, key, aid, binding, load_weights=False)
                    counts[prior["status"]] += 1
                else:
                    record(key, binding, publish(root, key, aid, binding))
                stage = state / "staging" / key
                if stage.exists():
                    shutil.rmtree(stage)
            except (OSError, ValueError, KeyError, RuntimeError, EOFError):
                # The directory is owned by this capture. Repair a damaged package from RGB-D.
                pending.append((key, binding))
        pending = iter(pending)
        futures = {}

        def pool():
            return stack.enter_context(
                ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn"))
            )

        pools = {g: pool() for g in gpus}
        restarted = set()

        def submit(g, next_item=None):
            if next_item is None:
                next_item = next(pending, None)
            if next_item:
                key, binding = next_item
                future = pools[g].submit(
                    worker,
                    root,
                    dataset,
                    key,
                    captures[key],
                    binding,
                    approved.get(key),
                    g,
                    reference,
                )
                futures[future] = (g, key, binding)

        progress_path = state / ("selection.json" if selected else "summary.json")
        scope = fingerprint(keys)
        earlier = read(progress_path) if progress_path.is_file() else {}
        peak = (
            earlier.get("staging_peak_sampled_bytes", 0)
            if earlier.get("scope") == scope
            else 0
        )

        def progress():
            write_json(
                progress_path,
                dict(
                    total=len(keys),
                    scope=scope,
                    status="running" if futures else "finished",
                    updated_at=datetime.now(timezone.utc).isoformat(),
                    completed=sum(counts.values()),
                    counts=dict(counts),
                    running={str(g): k for g, k, _ in futures.values()},
                    staging_peak_sampled_bytes=peak,
                ),
            )

        for gpu in gpus:
            submit(gpu)
        progress()
        while futures:
            completed, _ = wait(futures, timeout=30, return_when=FIRST_COMPLETED)
            used = 0
            for p in (state / "staging").rglob("*"):
                try:
                    if p.is_file():
                        used += p.stat().st_size
                except FileNotFoundError:
                    continue
            peak = max(peak, used)
            for future in completed:
                gpu, key, binding = futures.pop(future)
                work = state / "staging" / key
                try:
                    future.result()
                    record(
                        key,
                        binding,
                        publish(
                            root,
                            key,
                            captures[key]["asset_id"],
                            binding,
                            work / "package",
                        ),
                    )
                except Exception as exc:
                    if isinstance(exc, BrokenProcessPool):
                        pools[gpu] = pool()
                        if key not in restarted:
                            restarted.add(key)
                            submit(gpu, (key, binding))
                            continue
                    record(
                        key,
                        binding,
                        dict(status="failed", error=f"{type(exc).__name__}: {exc}"),
                    )
                if work.is_dir():
                    shutil.rmtree(work)
                submit(gpu)
            progress()
        if not selected:
            outcomes = {}
            for key in keys:
                result = read(state / "records" / (key + ".json"))
                if result["capture_key"] != key or result["binding"] != capture_binding(
                    settings, inventory, key, approved
                ):
                    raise ValueError(
                        f"Final receipt is not bound to this capture and configuration: {key}"
                    )
                outcomes[key] = {
                    field: result[field]
                    for field in ("status", "asset_id", "error")
                    if field in result
                }
            if Counter(r["status"] for r in outcomes.values()) != counts:
                raise ValueError(
                    "Final per-capture receipts disagree with the batch counts"
                )
            write_json(
                state / "results.json", dict(counts=dict(counts), captures=outcomes)
            )
        return dict(counts)
