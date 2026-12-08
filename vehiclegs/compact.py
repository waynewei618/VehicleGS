"""Publish independently trained RGB-D captures using the five-file compact layout."""

from collections import Counter
import ctypes
import fcntl
import os
import shutil

from PIL import Image

from .library import component, write_json
from .workspace import digest, read


FILES = dict(
    dimensions="wlh.json",
    report="report.json",
    validation="validation_views.json",
    preview="comparison.jpg",
)
METHOD = "direct_rgbd_full_inventory"


def detached_components(mask):
    """Measure large opaque components separated from the projected car body."""
    import cv2
    import numpy as np

    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    if len(stats) < 3:
        return []
    area = stats[:, cv2.CC_STAT_AREA]
    main = 1 + np.argmax(area[1:])
    indices = np.flatnonzero(area >= 0.01 * area[main])
    indices = indices[(indices != main) & (indices != 0)]
    if not len(indices):
        return []
    span = max(stats[main, cv2.CC_STAT_WIDTH], stats[main, cv2.CC_STAT_HEIGHT])
    distance = cv2.distanceTransform((labels != main).astype(np.uint8), cv2.DIST_L2, 5)
    regions = []
    for index in indices:
        gap = float(distance[labels == index].min() / span)
        if gap >= 0.04:
            regions.append(
                dict(area_fraction=float(area[index] / area[main]), gap_fraction=gap)
            )
    return regions


def check_orbit_foreground(directory, asset, gpu):
    import numpy as np

    from .assets import camera, model_inputs
    from .evaluation.compare import render

    model, transform, dimensions = model_inputs(directory, asset, f"cuda:{gpu}")
    radius = 1.5 * np.linalg.norm(dimensions)
    intrinsic = np.array([[330.0, 0.0, 145.0], [0.0, 330.0, 100.0], [0.0, 0.0, 1.0]])
    views = {}
    for angle in range(0, 360, 45):
        view = camera(angle, 12, radius) @ transform
        _, alpha, _ = render(model, [view], [intrinsic], 290, 200)
        views[str(angle)] = detached_components(alpha[0].cpu().numpy() >= 0.5)
    return dict(
        elevation_deg=12,
        views=views,
        suspected=sum(bool(v) for v in views.values()) >= 2,
    )


def pack(prepared, work, key, aid, binding, gpu, regions):
    from .evaluation.compare import MANUAL_SOURCES, evaluate_capture
    from .evaluation.placement import check_placement

    model = work / "model"
    asset = read(model / "asset.json")
    fit = read(model / "training.json")
    capture = read(prepared / "capture.json")
    if any(doc["capture_key"] != key for doc in (fit, asset, capture)):
        raise ValueError(
            "The fit and the prepared photographs belong to different captures"
        )
    evaluation = work / "evaluation"
    metrics = evaluate_capture(
        prepared,
        model,
        evaluation,
        asset_id=key.split("/")[1],
        gpu=gpu,
        direct_only=True,
    )
    try:
        placement = check_placement(model, asset, f"cuda:{gpu}")
    except (ValueError, RuntimeError) as exc:
        placement = dict(
            status="failed",
            passed=False,
            reason=str(exc),
            capture_key=key,
            family=asset["family"],
        )
    automatic = capture.get("automatic_selection")
    verified = automatic is None or automatic["heading_verified"]
    views = []
    for f, models in metrics["per_frame"].items():
        source = metrics["holdout_mask_sources"][f]
        views.append(
            dict(
                view=f,
                mask_source=source,
                independent=source in MANUAL_SOURCES,
                **models["direct"],
            )
        )
        if "direct_calibrated" in models:
            views[-1]["calibrated_camera"] = models["direct_calibrated"]
    passed = sum(v["independent"] and v["passed"] is True for v in views)
    orbit = check_orbit_foreground(model, asset, gpu) if asset["family"] == "car" else None
    eligible = bool(
        len(views) >= 3
        and passed == len(views)
        and verified
        and placement["passed"] is True
        and not (orbit and orbit["suspected"])
        and (automatic is None or automatic.get("camera_registration", {}).get("status") != "inconclusive")
    )
    asset.pop("training_report")
    asset.update(
        id=aid,
        source_dataset="3DRealCar",
        source_id=key.split("/")[1],
        category="MotorVehicle" if asset["family"] else None,
        contains_rider=False,
        annotation=capture.get("annotation", {}),
        eligible=eligible,
        coordinate_system="metres, X lateral, +Z up, +Y points forward"
        if verified
        else "metres, +Z up, longitudinal sign provisional",
        dimensions_scope="metric training RGB-D foreground",
        quality=dict(
            status="me_eligible" if eligible else "candidate",
            basis="real_rgbd_holdout",
            passed_views=passed,
            evaluated_views=sum(v["independent"] for v in views),
            heading_verified=verified,
            placement=placement["passed"],
        ),
    )
    package = work / "package"
    package.mkdir()
    shutil.copyfile(model / "gs.pth", package / "gs.pth")
    shutil.copyfile(evaluation / "comparison.jpg", package / FILES["preview"])
    write_json(package / FILES["dimensions"], asset["dimensions_wlh_m"])
    write_json(package / FILES["validation"], views)
    fields = (
        "anchor",
        "anchor_role",
        "heading_source",
        "train_anchors",
        "holdout",
        "split_excluded_neighbors",
        "reserved_holdout",
        "rejected_train_ids",
        "foreground_method",
        "mirror_surface",
        "asset_from_world",
        "raster_alignment",
        "automatic_selection",
    )
    training = {k: v for k, v in fit.items() if k != "training_review"}
    report = dict(
        method=METHOD,
        id=aid,
        capture_key=key,
        binding=binding,
        asset=asset,
        source_archive=capture["archive"],
        preparation={k: capture[k] for k in fields if k in capture},
        training=training,
        thresholds=metrics["thresholds"],
        placement=placement,
        mask_regions=regions,
        weight_bytes=(package / "gs.pth").stat().st_size,
        checkpoint_sha256=digest(package / "gs.pth"),
    )
    if orbit is not None:
        report["orbit_foreground"] = orbit
    write_json(package / FILES["report"], report)
    return package


def inspect_package(package, key, aid, binding, *, load_weights=True):
    from .assets import model_inputs

    if package.is_symlink() or {p.name for p in package.iterdir()} != {
        "gs.pth",
        *FILES.values(),
    }:
        raise ValueError(f"Invalid compact package file set: {package}")
    if any(
        p.is_symlink() or not p.is_file() or not p.stat().st_size
        for p in package.iterdir()
    ):
        raise ValueError(f"Missing or non-standalone package member: {package}")
    report = read(package / FILES["report"])
    asset = report["asset"]
    if (report["method"], report["capture_key"], report["id"], report["binding"]) != (
        METHOD,
        key,
        aid,
        binding,
    ):
        raise ValueError(
            f"Published package has a different source or training configuration: {package}"
        )
    if (asset["capture_key"], asset["id"], asset["checkpoint"]) != (key, aid, "gs.pth"):
        raise ValueError(f"Invalid checkpoint binding in {package}")
    checkpoint = package / "gs.pth"
    if (
        checkpoint.stat().st_size != report["weight_bytes"]
        or read(package / FILES["dimensions"]) != asset["dimensions_wlh_m"]
    ):
        raise ValueError(f"Checkpoint or dimensions disagree with report: {package}")
    views = read(package / FILES["validation"])
    if [v["view"] for v in views] != [
        v["frame_id"] for v in report["preparation"]["holdout"]
    ]:
        raise ValueError(
            f"Validation views disagree with the frozen partition: {package}"
        )
    if load_weights:
        if digest(checkpoint) != report["checkpoint_sha256"]:
            raise ValueError(f"Checkpoint content disagrees with report: {package}")
        model_inputs(package, asset, "cpu")
        with Image.open(package / FILES["preview"]) as preview:
            preview.verify()
    return asset


def catalog_entry(asset, prefix):
    row = dict(
        asset,
        checkpoint=str(prefix / "gs.pth"),
        files={k: str(prefix / v) for k, v in FILES.items()},
    )
    return ("assets" if row["eligible"] else "candidate_assets"), row


def publish(root, key, aid, binding, staged=None):
    """A directory rename commits the files. Replaying the catalog update is idempotent."""
    target = root / "realcar3d" / component(aid)
    package = staged if staged is not None else target
    asset = inspect_package(package, key, aid, binding)
    decisions_path = root / "build/quality_review/visual_decisions.json"
    if decisions_path.is_file():
        decisions = read(decisions_path).get(key, {})
        if decisions:
            report_path = package / FILES["report"]
            report = read(report_path)
            decision = decisions.get(report["checkpoint_sha256"])
            if decision and decision["decision"] == "rejected":
                asset["eligible"] = False
                asset["quality"].update(status="candidate", visual_review=decision)
            report["asset"] = asset
            report["visual_review_history"] = list(decisions.values())
            write_json(report_path, report)
    pool, row = catalog_entry(asset, target.relative_to(root))
    lock_dir = root / "dedup"
    lock_dir.mkdir(exist_ok=True)
    with (lock_dir / "writer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        catalog = read(root / "catalog.json")
        existing = [
            (k, r)
            for k in ("assets", "candidate_assets")
            for r in catalog.get(k, [])
            if r["id"] == aid
        ]
        if existing and existing != [(pool, row)]:
            if (
                len(existing) != 1
                or existing[0][1].get("capture_key") != key
                or existing[0][1].get("quality", {}).get("basis") != "real_rgbd_holdout"
            ):
                raise FileExistsError(f"Another catalog entry owns {aid}")
            old_pool, old_row = existing[0]
            catalog[old_pool].remove(old_row)
            existing = []
        if package != target:
            if target.exists():
                prior = read(target / FILES["report"])
                if (prior.get("method"), prior.get("capture_key"), prior.get("id")) != (
                    METHOD,
                    key,
                    aid,
                ):
                    raise FileExistsError(target)
                # Linux renameat2 exchanges two directories atomically, including their contents.
                libc = ctypes.CDLL(None, use_errno=True)
                if (
                    libc.renameat2(
                        -100, os.fsencode(package), -100, os.fsencode(target), 2
                    )
                    != 0
                ):
                    err = ctypes.get_errno()
                    raise OSError(err, os.strerror(err), str(target))
            else:
                package.rename(target)
        if not existing:
            catalog.setdefault(pool, []).append(row)
            assets = catalog["assets"]
            catalog["summary"].update(
                assets=len(assets),
                candidate_assets=len(catalog.get("candidate_assets", [])),
                families=dict(Counter(r["family"] for r in assets)),
                gaussians=sum(r["gaussians"] for r in assets),
            )
            write_json(root / "catalog.json", catalog)
    return dict(
        status="me_eligible" if row["eligible"] else "candidate",
        asset_id=aid,
        catalog_pool=pool,
        checkpoint_mtime_ns=(target / "gs.pth").stat().st_mtime_ns,
    )
