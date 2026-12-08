"""调查固定实拍中前景 PSNR 低于 19 dB 的车辆，并逐帧比较冻结的新模型。"""

import argparse
import os
from collections import Counter
import hashlib
import json
from pathlib import Path
from statistics import median
from urllib.parse import quote

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from .compare import LIMITS, panel_image
from .overview import GROUP_NAMES, paired_photometry, reviewed_group
from .photometry import direct_source, score_direct
from .placement import check_placement
from ..library import write_json
from ..workspace import HISTORY, bound_input, digest, vehicle


SCREEN_DB = 19.0
REGIONS = ("missed", "boundary", "interior")
REGION_LABEL = {
    "missed": "漏渲染",
    "boundary": "覆盖的轮廓边缘",
    "interior": "覆盖的前景内部",
}


def read(path):
    return json.loads(path.read_text())


def baseline(root, study, cases, gpu):
    records = []
    for case in cases:
        key = case["capture_key"]
        car = vehicle(root, key)
        source = car / HISTORY / "首轮"
        prepared = bound_input(
            car,
            (case.get("verified_baseline") or read(source / "direct/training.json"))[
                "prepared_manifest_sha256"
            ],
        )
        legacy = read(source / "evaluation" / "metrics.json")
        result = score_direct(
            prepared, source / "direct", list(legacy["per_frame"]), gpu
        )
        for frame, measured in result["per_frame"].items():
            old = legacy["per_frame"][frame]["direct"]
            if abs(measured["foreground_psnr_db"] - old["foreground_psnr_db"]) > 0.01:
                raise ValueError(f"Baseline photometry has changed at {key}, {frame}")
            records.append(
                dict(
                    capture_key=key,
                    body_group=case["body_group"],
                    frame=frame,
                    **measured,
                )
            )
        fit = read(source / "direct" / "training.json")
        review_ids = [r["frame"] for r in fit["training_review"]]
        _, reviewed = direct_source(
            prepared,
            source / "direct",
            review_ids,
            gpu,
            training_review=True,
        )
        result["training_review_rescored"] = {
            v.frame_id: dict(mask_source=v.mask_source, **m) for v, _, _, m in reviewed
        }
        area = car / HISTORY / "低分复验/evaluation"
        area.mkdir(parents=True, exist_ok=True)
        write_json(area / "baseline.json", result)
    weak = [r for r in records if r["foreground_psnr_db"] < SCREEN_DB]
    summary = dict(
        threshold_db=SCREEN_DB,
        frames=len(records),
        low_frames=len(weak),
        low_groups=len({r["body_group"] for r in weak}),
        largest_error_regions=dict(Counter(dominant(r) for r in weak)),
        rows=records,
    )
    write_json(study / "baseline_summary.json", summary)
    print(
        json.dumps(
            {k: v for k, v in summary.items() if k != "rows"}, ensure_ascii=False
        )
    )


def dominant(metrics):
    return max(REGIONS, key=lambda r: metrics["foreground_error"][r]["rgb_sse"])


def camera_coverage(prepared):
    """Locate each original evaluation camera relative to the accepted training cameras."""
    capture = read(prepared / "capture.json")

    def centers(rows):
        result = []
        for row in rows:
            with np.load(prepared / "views" / (row["frame_id"] + ".npz")) as saved:
                result.append(saved["camera_to_asset"][:3, 3])
        return np.asarray(result)

    train = centers(capture["train"])
    held = centers(capture["holdout"])
    az = np.sort(np.arctan2(train[:, 0], train[:, 1]))
    gaps = np.rad2deg(np.diff(np.r_[az, az[0] + 2 * np.pi]))
    support = {}
    for row, p in zip(capture["holdout"], held):
        delta = np.arctan2(p[0], p[1]) - az
        support[row["frame_id"]] = {
            "nearest_azimuth_deg": float(
                np.rad2deg(np.abs(np.angle(np.exp(1j * delta))).min())
            ),
            "nearest_camera_center_m": float(np.linalg.norm(train - p, axis=1).min()),
        }
    return float(gaps.max()), support


def worst_crop(view, rgb, alpha):
    """Center the detailed comparison on the same high-error patch of the baseline."""
    covered_rgb = np.where(alpha[..., None] >= 0.5, rgb, 0)
    error = (
        np.square(view.rgb.astype(np.float32) / 255 - covered_rgb).mean(axis=2)
        * view.mask
    )
    h, w = view.mask.shape
    size = min(160, h, w)
    summed = cv2.integral(error)
    sse = (
        summed[size:, size:]
        - summed[:-size, size:]
        - summed[size:, :-size]
        + summed[:-size, :-size]
    )
    y, x = np.unravel_index(np.argmax(sse), sse.shape)
    return (int(x), int(y), int(x + size), int(y + size))


def shown(rgb, alpha):
    neutral = np.clip((rgb + (1 - alpha[..., None]) * 0.36) * 255, 0, 255)
    return Image.fromarray(neutral.astype(np.uint8))


def frame_panel(frames, folder):
    # The upper panels retain the same scale and full annotation as the previous evaluation.
    # The three crops use the same original-image rectangle, determined before comparison.
    width, cell = 1044, 348
    image = Image.new("RGB", (width, len(frames) * 408 + 32), "#eef1f4")
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 15)
    for i, heading in enumerate(
        ["Observed photograph", "Frozen baseline", "Optimized candidate"]
    ):
        draw.text((i * cell + 8, 5), heading, fill="#183449", font=font)
    for i, (
        view,
        base_rgb,
        base_alpha,
        metrics,
        opt_rgb,
        opt_alpha,
        updated,
        crop,
    ) in enumerate(frames):
        y = i * 408 + 31
        overview = [
            panel_image(view, None, None),
            panel_image(view, base_rgb, base_alpha),
            panel_image(view, opt_rgb, opt_alpha),
        ]
        photo = Image.fromarray(view.rgb)
        patches = [
            photo.crop(crop),
            shown(base_rgb, base_alpha).crop(crop),
            shown(opt_rgb, opt_alpha).crop(crop),
        ]
        for col, (panel, patch) in enumerate(zip(overview, patches)):
            panel.thumbnail((cell - 8, 207), Image.Resampling.LANCZOS)
            image.paste(
                panel,
                (cell * col + (cell - panel.width) // 2, y + (207 - panel.height) // 2),
            )
            patch.thumbnail((170, 155), Image.Resampling.LANCZOS)
            image.paste(patch, (col * cell + (cell - patch.width) // 2, y + 226))
        draw.text(
            (8, y + 207),
            f"Frame {view.frame_id} | patch x{crop[0]} y{crop[1]}",
            font=font,
            fill="#163449",
        )
        for j, score in enumerate([metrics, updated], 1):
            draw.text(
                (j * cell + 8, y + 207),
                f"IoU {score['iou']:.3f} | FG {score['foreground_psnr_db']:.2f} dB",
                font=font,
                fill="#163449",
            )
    image.save(folder / "comparison.jpg", quality=92, subsampling=0)


def compare_candidate(root, study, case, new_prepared, gpu):
    key = case["capture_key"]
    car = vehicle(root, key)
    src, dest = car / HISTORY / "首轮", car / HISTORY / "低分复验"
    folder = dest / "evaluation"
    baseline_record = read(folder / "baseline.json")
    frame_ids = list(baseline_record["per_frame"])
    frozen = bound_input(
        car,
        (case.get("verified_baseline") or read(src / "direct/training.json"))[
            "prepared_manifest_sha256"
        ],
    )
    if new_prepared is None:
        new_prepared = (
            dest / "prepared" if (dest / "prepared/capture.json").is_file() else frozen
        )
    new_prepared = Path(new_prepared).resolve()
    before, base_views = direct_source(frozen, src / "direct", frame_ids, gpu)
    if before["training_report_sha256"] != baseline_record["training_report_sha256"]:
        raise ValueError(f"The baseline training record changed for {key}")
    after, candidate_views = direct_source(
        new_prepared, dest / "direct", frame_ids, gpu
    )
    choice = read(study / "selection.json")["cases"][case["body_group"]]
    if any(
        choice[k] != after[k]
        for k in ("capture_key", "recipe", "budget", "prepared_manifest_sha256")
    ):
        raise ValueError(
            f"Candidate disagrees with the frozen development decision for {key}"
        )
    if before["budget"] != after["budget"] or before["gaussians"] != after["gaussians"]:
        raise ValueError(f"Comparison must use the original point budget for {key}")
    initial_capture, candidate_capture = (
        read(frozen / "capture.json"),
        read(new_prepared / "capture.json"),
    )
    for field in ("holdout", "split_excluded_neighbors"):
        a, b = initial_capture[field], candidate_capture[field]
        if field == "holdout":
            a, b = (
                [(v["frame_id"], v["mask_source"]) for v in rows] for rows in (a, b)
            )
        if a != b:
            raise ValueError(f"Final evaluation split differs at {key}/{field}")
    frames, rows = [], []
    for old, new in zip(base_views, candidate_views, strict=True):
        v, rgb, alpha, m = old
        v2, pred, opacity, n = new
        if (
            abs(
                m["foreground_psnr_db"]
                - baseline_record["per_frame"][v.frame_id]["foreground_psnr_db"]
            )
            > 0.01
        ):
            raise ValueError(f"Baseline rendering changed at {key}/{v.frame_id}")
        support_changed = (
            v.frame_id != v2.frame_id
            or any(
                not np.array_equal(getattr(v, k), getattr(v2, k))
                for k in ("rgb", "mask", "depth_m", "intrinsic")
            )
            or not np.allclose(
                np.linalg.solve(before["asset_from_world"], v.camera_to_asset),
                np.linalg.solve(after["asset_from_world"], v2.camera_to_asset),
                atol=1e-5,
                rtol=0,
            )
        )
        if support_changed:
            raise ValueError(
                f"Original held-out evidence or world camera changed at {key}/{v.frame_id}"
            )
        crop = worst_crop(v, rgb, alpha)
        frames.append((v, rgb, alpha, m, pred, opacity, n, crop))
        rows.append(
            dict(
                frame=v.frame_id,
                mask_source=v.mask_source,
                baseline=m,
                candidate=n,
                crop_pixels=crop,
            )
        )
    metadata = read(dest / "direct" / "asset.json")
    placement = check_placement(dest / "direct", metadata, torch.device("cuda", gpu))
    write_json(dest / "direct" / "placement.json", placement)
    result = dict(
        capture_key=key,
        body_group=case["body_group"],
        baseline=before,
        candidate=after,
        candidate_prepared=str(new_prepared),
        rows=rows,
        placement=placement,
        formal_thresholds=LIMITS,
        screening_psnr_db=SCREEN_DB,
    )
    frame_panel(frames, folder)
    write_json(folder / "comparison.json", result)
    print(
        case["body_group"],
        [(r["frame"], round(r["candidate"]["foreground_psnr_db"], 2)) for r in rows],
        placement["status"],
        placement["passed"],
        flush=True,
    )


def summarize_scores(rows, model):
    metrics = [r[model] for r in rows]
    return dict(
        views=len(metrics),
        median_db=median(x["foreground_psnr_db"] for x in metrics),
        min_db=min(x["foreground_psnr_db"] for x in metrics),
        below19=sum(x["foreground_psnr_db"] < SCREEN_DB for x in metrics),
        passed_23db=sum(
            x["foreground_psnr_db"] >= LIMITS["foreground_psnr_db_min"] for x in metrics
        ),
        passed_iou=sum(x["iou"] >= LIMITS["iou_min"] for x in metrics),
        passed_depth=sum(
            x["depth_median_abs_m"] is not None
            and x["depth_median_abs_m"] <= LIMITS["depth_median_abs_m_max"]
            for x in metrics
        ),
        passed_all=sum(x["passed"] for x in metrics),
    )


def low_frame_sheet(study, weak, frame_order, *, panels=None, filename="low_views.jpg"):
    """Gather the same 160-pixel crops as each full case panel into a single comparison sheet."""
    card_w, card_h = 500, 195
    sheet = Image.new(
        "RGB", (2 * card_w, ((len(weak) + 1) // 2) * card_h + 29), "#eef1f4"
    )
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 13)
    for column in range(2):
        for i, title in enumerate(("Photograph", "Baseline", "Candidate")):
            draw.text(
                (column * card_w + i * 162 + 13, 6), title, font=font, fill="#153648"
            )
    for j, row in enumerate(weak):
        key = row["capture_key"]
        idx = frame_order[key].index(row["frame"])
        y, x = 29 + (j // 2) * card_h, (j % 2) * card_w
        a = row["baseline"]["foreground_psnr_db"]
        b = row["candidate"]["foreground_psnr_db"]
        draw.text(
            (x + 8, y + 1),
            f"{reviewed_group(key, row['group'])} {row['frame']}   {a:.2f} → {b:.2f} dB",
            font=font,
            fill="#153648",
        )
        path = (
            panels[key]
            if panels is not None
            else vehicle(study.parents[1], key)
            / HISTORY
            / "低分复验/evaluation/comparison.jpg"
        )
        with Image.open(path) as panel:
            crop_top = 31 + idx * 408 + 226
            for col in range(3):
                center = col * 348 + 174
                patch = panel.crop((center - 78, crop_top, center + 77, crop_top + 155))
                sheet.paste(patch, (x + col * 162 + 7, y + 25))
    sheet.save(study / filename, quality=94, subsampling=0)


def report(root, study, cases):
    selection = read(study / "selection.json")
    vehicles, frames, same_capture = [], [], []
    for case in sorted(cases, key=lambda c: list(GROUP_NAMES).index(c["body_group"])):
        group, key = case["body_group"], case["capture_key"]
        car = vehicle(root, key)
        source = car / HISTORY / "首轮"
        prepared = bound_input(
            car,
            (case.get("verified_baseline") or read(source / "direct/training.json"))[
                "prepared_manifest_sha256"
            ],
        )
        area = car / HISTORY / "低分复验/evaluation"
        baseline_record = read(area / "baseline.json")
        frame_ids = list(baseline_record["per_frame"])
        optimize = any(
            x["foreground_psnr_db"] < SCREEN_DB
            for x in baseline_record["per_frame"].values()
        )
        if optimize:
            doc = read(area / "comparison.json")
            fit_bytes = (car / HISTORY / "低分复验/direct/training.json").read_bytes()
            expected = doc["candidate"]["prepared_manifest_sha256"]
            candidate = Path(doc["candidate_prepared"]) / "capture.json"
            if not candidate.is_file() or digest(candidate) != expected:
                candidate = bound_input(car, expected) / "capture.json"
            prepared_bytes = candidate.read_bytes()
            if (
                doc["baseline"]["training_report_sha256"]
                != baseline_record["training_report_sha256"]
                or hashlib.sha256(fit_bytes).hexdigest()
                != doc["candidate"]["training_report_sha256"]
                or hashlib.sha256(prepared_bytes).hexdigest()
                != doc["candidate"]["prepared_manifest_sha256"]
                or json.loads(fit_bytes)["training_frames"]
                != [r["frame_id"] for r in json.loads(prepared_bytes)["train"]]
            ):
                raise ValueError(
                    f"Comparison must bind the final prepared data at {key}"
                )
            rows = doc["rows"]
            if [r["frame"] for r in rows] != frame_ids:
                raise ValueError(f"Comparison is missing a frozen frame for {key}")
            after, placement = doc["candidate"], doc["placement"]
            choice = selection["cases"][group]
            if (
                after["recipe"] != choice["recipe"]
                or after["prepared_manifest_sha256"]
                != choice["prepared_manifest_sha256"]
            ):
                raise ValueError(
                    f"The report is bound to a different frozen decision for {group}"
                )
            relative = os.path.relpath(area / "comparison.jpg", study)
        else:
            placement = read(source / "direct" / "placement.json")
            after = baseline_record
            rows = [
                dict(frame=f, baseline=m, candidate=m)
                for f, m in baseline_record["per_frame"].items()
            ]
            relative = os.path.relpath(source / "evaluation/comparison.jpg", study)
        max_gap, camera_support = camera_coverage(prepared)
        for r in rows:
            r.update(group=group, capture_key=key)
            r["original_training_camera_support"] = camera_support[r["frame"]]
            r["delta_db"] = (
                r["candidate"]["foreground_psnr_db"]
                - r["baseline"]["foreground_psnr_db"]
            )
        if case.get("reference_asset_id"):
            original = read(source / "evaluation/metrics.json")["per_frame"]
            for row in rows:
                scores = original[row["frame"]]
                same_capture.append(
                    {
                        "hugsim_full": scores["hugsim_full"]["foreground_psnr_db"],
                        "hugsim_compact": scores["hugsim_compact"][
                            "foreground_psnr_db"
                        ],
                        "direct": row["candidate"]["foreground_psnr_db"],
                    }
                )
        review_path = source / "evaluation" / "visual_review.json"
        visual = read(review_path) if review_path.is_file() else None
        if (
            visual
            and visual["training_report_sha256"]
            != baseline_record["training_report_sha256"]
        ):
            raise ValueError(
                f"Published visual review belongs to a different baseline: {key}"
            )
        frames.extend(rows)
        vehicles.append(
            dict(
                body_group=group,
                capture_key=key,
                original_training_max_azimuth_gap_deg=max_gap,
                optimized=optimize,
                recipe=after.get("recipe", "baseline"),
                checkpoint_bytes=Path(after["checkpoint"]).stat().st_size,
                comparison=relative,
                baseline=summarize_scores(rows, "baseline"),
                candidate=summarize_scores(rows, "candidate"),
                placement=placement,
                gaussians=after["gaussians"],
                baseline_sizes=baseline_record["visible_dimensions_wlh_m"],
                candidate_sizes=after["visible_dimensions_wlh_m"],
                training_seconds=after["training_seconds"] if optimize else 0.0,
                training_steps=after["steps"] if optimize else 0,
                baseline_visual_review=visual["observations"] if visual else None,
                training_review_median_db=median(
                    r["foreground_psnr_db"]
                    for r in baseline_record["training_review_rescored"].values()
                ),
                all_frames_pass=all(r["candidate"]["passed"] for r in rows),
            )
        )
    weak = [r for r in frames if r["baseline"]["foreground_psnr_db"] < SCREEN_DB]
    if {c["body_group"] for c in vehicles if c["optimized"]} != set(selection["cases"]):
        raise ValueError(
            "The frozen training plan must cover exactly the original low groups"
        )
    frame_order = {
        c["capture_key"]: [
            r["frame"] for r in frames if r["capture_key"] == c["capture_key"]
        ]
        for c in vehicles
    }
    low_frame_sheet(study, weak, frame_order)
    regress = [
        r
        for r in frames
        if r["baseline"]["foreground_psnr_db"]
        >= SCREEN_DB
        > r["candidate"]["foreground_psnr_db"]
    ]
    count_up = sum(r["candidate"]["foreground_psnr_db"] >= SCREEN_DB for r in weak)
    previously_clear = [
        r for r in frames if r["baseline"]["foreground_psnr_db"] >= SCREEN_DB
    ]
    result = dict(
        threshold_db=SCREEN_DB,
        formal_thresholds=LIMITS,
        baseline=summarize_scores(frames, "baseline"),
        candidate=summarize_scores(frames, "candidate"),
        initial_weak_baseline=summarize_scores(weak, "baseline"),
        initial_weak_candidate=summarize_scores(weak, "candidate"),
        median_paired_delta_low_db=median(r["delta_db"] for r in weak),
        rose_to_19=count_up,
        improved_low_frames=sum(r["delta_db"] > 0 for r in weak),
        previously_at_19={
            "frames": len(previously_clear),
            "still_at_19": len(previously_clear) - len(regress),
            "decreased": sum(r["delta_db"] < 0 for r in previously_clear),
            "median_paired_delta_db": median(r["delta_db"] for r in previously_clear),
        },
        vehicles_all_three_at_19_before=sum(
            c["baseline"]["below19"] == 0 for c in vehicles
        ),
        vehicles_all_three_at_19_after=sum(
            c["candidate"]["below19"] == 0 for c in vehicles
        ),
        fell_below_19=[(r["group"], r["frame"]) for r in regress],
        passed_vehicles=sum(c["all_frames_pass"] for c in vehicles),
        largest_original_error_sources=dict(
            Counter(dominant(r["baseline"]) for r in weak)
        ),
        placement=dict(
            Counter(
                "unsupported"
                if c["placement"].get("status") == "unsupported"
                else "passed"
                if c["placement"]["passed"]
                else "failed"
                for c in vehicles
            )
        ),
        final_refit_seconds=sum(c["training_seconds"] for c in vehicles),
        development_fits=sum(
            len(trials) for trials in selection["development"].values()
        ),
        development_fit_seconds=sum(
            r["seconds"]
            for trials in selection["development"].values()
            for r in trials.values()
        ),
        same_capture_hugsim=paired_photometry(same_capture) if same_capture else None,
        vehicles=vehicles,
        frames=frames,
    )
    inside = [
        r["baseline"]["interior_residual"]
        for r in weak
        if dominant(r["baseline"]) == "interior"
    ]
    supported = [v for v in inside if v["shift_mse_reduction"] is not None]
    if supported:
        result["interior_model_median_explained_fractions"] = {
            "rgb_offset": median(v["offset_mse_reduction"] for v in supported),
            "xy_shift": median(v["shift_mse_reduction"] for v in supported),
        }
    write_json(study / "results.json", result)
    b, a = result["baseline"], result["candidate"]
    info = [
        "# 前景 PSNR 低分调查与优化结果",
        "",
        f"对 {len(vehicles)} 辆车的 {len(frames)} 张正式留出按相同照片和标注计分。原有 {len(weak)} 张低于 19 dB，涉及 {sum(c['optimized'] for c in vehicles)} 辆，其他车辆复用冻结模型。优化后原低分中 {count_up} 张达到 19 dB，原达线中 {len(regress)} 张回落，全部留出中低于 19 dB 的帧数由 {b['below19']} 变为 {a['below19']}。原低分组的逐帧 PSNR 变化中位数为 {result['median_paired_delta_low_db']:+.2f} dB。",
        "",
        f"原低分中 {result['improved_low_frames']} 帧提高。原已达到 19 dB 的 {len(previously_clear)} 帧中，{len(previously_clear) - len(regress)} 帧仍达线。三个视角均达到 19 dB 的车辆由 {result['vehicles_all_three_at_19_before']} 辆变为 {result['vehicles_all_three_at_19_after']} 辆。表中每车型仅代表本次采集。",
        "",
        "[原低分视角的实拍、原模型和新候选局部对照](low_views.jpg)",
        "",
        f"正式达标继续要求完整前景 PSNR ≥ 23 dB、轮廓 IoU ≥ 0.90 且可信重叠深度中位误差 ≤ 10 cm。48 张中 PSNR 通过 {b['passed_23db']} → {a['passed_23db']}，IoU 通过 {b['passed_iou']} → {a['passed_iou']}，深度通过 {b['passed_depth']} → {a['passed_depth']}，三项同时通过 {b['passed_all']} → {a['passed_all']}。新结果共有 {result['passed_vehicles']} 辆车的三个视角全部通过。",
        "",
        f"正式候选拟合用时合计 {result['final_refit_seconds'] / 60:.1f} GPU 分钟，计入各候选训练报告中的单车耗时。开发与数据准备另计。放置检查通过 {result['placement'].get('passed', 0)} 辆，失败 {result['placement'].get('failed', 0)} 辆，缺少下游映射 {result['placement'].get('unsupported', 0)} 辆。每辆新训模型使用该车原点数预算。",
        "",
        "## 每车结果",
        "",
        "| 车型 | 方法 | 点数 | 权重（MiB） | 最低 PSNR 原 → 新（dB） | 三帧 PSNR 中位数原 → 新（dB） | 低于 19 dB 原 → 新 | 正式三项达标帧 | 实拍对照 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    control_path = study / "fixed_camera_results.json"
    if control_path.is_file():
        control = read(control_path)
        info[2:2] = [
            f"统一保留记录相机并加强完整前景监督后，原 48 张实拍达到 19 dB 的帧数由 {control['baseline']['views'] - control['baseline']['below19']} 变为 {control['candidate']['views'] - control['candidate']['below19']}。30 张原低分帧的逐帧增益中位数为 {control['median_low_paired_delta_db']:+.2f} dB。此轮在新留出的六张实拍中有 {control['confirmation_improved']} 张提高，原 48 张为回顾性比较。逐车成绩、仍未达线的视角和对应权重见[固定相机复验](固定相机复验.md)。",
            "",
            "## 首轮按车型选择配方",
            "",
        ]
    for c in vehicles:
        group, before, after = c["body_group"], c["baseline"], c["candidate"]
        info.append(
            f"| {GROUP_NAMES[reviewed_group(c['capture_key'], group)]} | {c['recipe'] if c['optimized'] else '复用'} | {c['gaussians']:,} | {c['checkpoint_bytes'] / 2**20:.1f} | "
            f"{before['min_db']:.2f} → {after['min_db']:.2f} | {before['median_db']:.2f} → {after['median_db']:.2f} | "
            f"{before['below19']} → {after['below19']} | {before['passed_all']} → {after['passed_all']} | [看板]({quote(c['comparison'])}) |"
        )
    info.extend(
        [
            "",
            "## 如何选择训练方法",
            "",
            f"叉车、客车、旅行车和三轮车各留出另外三张独立标注照片。原验收帧、开发帧及各自前后两张原序列相邻照片，从轮廓传播、三维初始化和开发训练中共同排除。{result['development_fits']} 次开发拟合的单卡用时合计 {result['development_fit_seconds'] / 60:.1f} 分钟。以下是三张开发实拍中的最低 PSNR。最终选择还检查另两个视角的变化、成本和几何证据。开发结束后冻结方法，按原训练划分重训并读取正式留出。[开发逐帧结果与逐车训练决定](selection.json)",
            "",
            "| 独立开发车辆 | 原训练（dB） | 完整前景（dB） | 训练相机校正（dB） | 颜色精调（dB） | 其他对照的最低 PSNR（dB） |",
            "|---|---:|---:|---:|---:|---|",
        ]
    )
    for group, trials in selection["development"].items():
        core = ("baseline", "foreground", "aligned", "appearance")
        primary = " | ".join(f"{trials[k]['min_db']:.2f}" for k in core)
        more = "、".join(
            f"{k} {v['min_db']:.2f}" for k, v in trials.items() if k not in core
        )
        info.append(f"| {GROUP_NAMES[group]} | {primary} | {more or '—'} |")
    info.extend(
        [
            "",
            "foreground 在完整前景内优化黑底颜色误差和低透明度造成的缺失。aligned 再用训练照片与可信深度的跨视角特征校正训练相机。appearance 在固定几何后精调三阶球谐颜色。support 把低贡献高斯移到多个训练相机共同漏渲染的表面。intermediate_depth 仅增加相邻训练照片之间、两张照片均支持的实测深度。geometry 表示叉车多用了四个训练轮廓锚。foreground_36000 是三轮车由 18,000 点改为 36,000 点的独立容量对照。",
        ]
    )
    if same_capture:
        paired = result["same_capture_hugsim"]["median_foreground_psnr_db"]
        info.extend(
            [
                "",
                f"有同采集 HUGSIM 对照的 {len(same_capture)} 张固定实拍上，三个模型的前景 PSNR 中位数分别为直接候选 {paired['direct']:.2f} dB、HUGSIM 原模型 {paired['hugsim_full']:.2f} dB、已发布压缩模型 {paired['hugsim_compact']:.2f} dB。HUGSIM 两项沿用原对照按训练侧估计的同一配准，其原始训练帧清单未知。",
            ]
        )
    info.extend(["", "## 基线误差与实拍证据", ""])
    counts = result["largest_original_error_sources"]
    info.append(
        "按各低分帧误差份额最大的区段统计，"
        + "，".join(f"{REGION_LABEL[r]} {counts.get(r, 0)} 帧" for r in REGIONS)
        + "。"
    )
    if supported:
        fractions = result["interior_model_median_explained_fractions"]
        info.extend(
            [
                "",
                f"在内部误差占比最大的 {len(supported)} 帧中，统一 RGB 通道偏差可解释的内部误差比例中位数为 {100 * fractions['rgb_offset']:.1f}%，水平和垂直各 ±3 像素内的一次平移可解释 {100 * fractions['xy_shift']:.1f}%。前者用于判断整体颜色偏差，后者检验错位能解释的比例。两项都没有进入正式评价。",
            ]
        )
    regions = [
        ("forklift", "open_cab", "叉车护顶支柱之间的通孔中可见建筑和绿化"),
        ("three_wheeler", "curtain", "三轮车雨帘的透明面中可见环境和反光"),
    ]
    for group, name, evidence in regions:
        area = (
            vehicle(root, selection["cases"][group]["capture_key"])
            / HISTORY
            / "低分复验/evaluation"
        )
        path = area / f"{name}_audit.json"
        if not path.is_file():
            continue
        audit = read(path)["models"]
        details = []
        for frame, values in audit["baseline"]["rows"].items():
            new = audit["candidate"]["rows"][frame]
            details.append(
                f"{frame} 帧占前景面积 {100 * values['share_of_foreground_pixels']:.1f}%，占该帧前景平方误差的比例由 {100 * values['share_of_total_foreground_sse']:.1f}% 变为 {100 * new['share_of_total_foreground_sse']:.1f}%"
            )
        photo = quote(os.path.relpath(area / f"{name}_regions.jpg", study))
        info.extend(
            [
                "",
                f"{evidence}。在独立实拍上圈出可辨认的内部区域后，按原计分方式测量。{'。'.join(details)}。这些比例说明误差所在位置，几何、纹理和视角效应均可能有贡献。[实拍标记]({photo}) · [逐帧像素与误差]({quote(os.path.relpath(path, study))})",
            ]
        )
    info.extend(
        [
            "",
            "以下照片观察来自原批次绑定权重的看板。训练四向为同一原模型在实际参与训练的四种视角上的完整前景 PSNR 中位数，已按相同黑底、透明度和曝光重新测量。训练侧轮廓含模型传播结果。",
            "",
        ]
    )
    for c in vehicles:
        if c["optimized"] and c["baseline_visual_review"]:
            info.append(
                f"- {GROUP_NAMES[reviewed_group(c['capture_key'], c['body_group'])]}。训练四向 {c['training_review_median_db']:.2f} dB，留出三帧 {c['baseline']['median_db']:.2f} dB。{c['baseline_visual_review']}"
            )
    info.extend(
        [
            "",
            "## 逐帧误差",
            "",
            "误差按完整标注前景内的 RGB 平方和分为三部分。漏渲染像素取黑色，已覆盖像素按到标注轮廓的距离分为不超过 5 像素的边缘与其余内部区域。以下三项百分数为原模型的误差份额，受四舍五入影响。内部误差同时可能来自颜色、局部结构、姿态和纹理，误差集中位置仅用于定位。",
            "",
            "偏色与位移两列为诊断量。在原图与渲染均覆盖且有 5 像素余量的内部固定采样点上，分别考察减去 RGB 通道均值差、在水平和垂直各 ±3 像素内平移渲染时可消除的均方误差比例。这些操作分别计算，只提供相应简单误差模型的解释程度。表内正式 PSNR 均使用原曝光、原相机。",
            "",
            "最近训练方位角以车体中心为原点，计算该留出相机与全部原训练相机之间的最小水平方位角差。它描述拍摄位置的覆盖，具体部件还受遮挡、裁切和测深支撑影响。",
            "",
            "| 车身组 | 留出帧 | PSNR 原 → 新（dB） | 变化（dB） | 原误差占比（漏 / 边 / 内） | 偏色可解释 | 位移可解释 | 最近训练方位角差 | 新覆盖率 |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )

    def pct(x):
        return f"{100 * x:.0f}%" if x is not None else "缺测"

    for r in weak + regress:
        m, n = r["baseline"], r["candidate"]
        shares = " / ".join(
            f"{100 * m['foreground_error'][k]['error_fraction']:.0f}%" for k in REGIONS
        )
        oracle = m["interior_residual"]
        info.append(
            f"| {GROUP_NAMES[reviewed_group(r['capture_key'], r['group'])]} | {r['frame']} | {m['foreground_psnr_db']:.2f} → {n['foreground_psnr_db']:.2f} | {r['delta_db']:+.2f} | {shares} | {pct(oracle['offset_mse_reduction'])} | {pct(oracle['shift_mse_reduction'])} | {r['original_training_camera_support']['nearest_azimuth_deg']:.1f}° | {100 * n['foreground_coverage']:.1f}% |"
        )
    info.extend(
        [
            "",
            "逐车看板以同一相机显示实拍、原权重和候选权重。下排局部窗取原模型在完整标注前景内平方误差之和最高的 160 像素窗口，两份模型共用同一坐标。渲染图用灰底显示透明区域，计分时漏渲染像素取黑色。每帧的误差像素数、平方和、覆盖率、候选训练时长、可见尺寸、放置及正式验收结果均可查阅。[全部 48 帧的原始结果](results.json) · [从源序列核查训练、留出及邻帧隔离](protocol.json)",
            "",
        ]
    )
    (study / "调查与优化.md").write_text("\n".join(info))
    print(
        json.dumps(
            {k: v for k, v in result.items() if k not in {"vehicles", "frames"}},
            ensure_ascii=False,
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    command = parser.add_subparsers(dest="action", required=True)
    for action in ("baseline", "candidate", "report"):
        sub = command.add_parser(action)
        sub.add_argument("root", type=Path, help="包含原 16 车冻结汇总的工作根目录")
        if action != "report":
            sub.add_argument("--gpu", type=int, required=True)
        if action == "candidate":
            sub.add_argument("--group", required=True)
            sub.add_argument(
                "--prepared", type=Path, help="本次新模型绑定的完整训练准备目录"
            )
    args = parser.parse_args()
    cv2.setNumThreads(1)
    root = args.root.resolve()
    study = root / "generalization/低分复验"
    cases = read(root / "generalization/首轮汇总/representatives.json")["cases"]
    if args.action == "baseline":
        baseline(root, study, cases, args.gpu)
    elif args.action == "candidate":
        case = next(row for row in cases if row["body_group"] == args.group)
        compare_candidate(root, study, case, args.prepared, args.gpu)
    else:
        report(root, study, cases)


if __name__ == "__main__":
    main()
