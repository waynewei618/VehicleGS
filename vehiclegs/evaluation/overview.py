"""从冻结的单车实拍指标和实际放置检查生成类型对照表。"""

import argparse
from collections import Counter
import hashlib
import os
import json
from pathlib import Path
from statistics import median
from urllib.parse import quote

from PIL import Image, ImageDraw, ImageFont

from .compare import LIMITS, checked_partition
from ..library import write_json
from ..inventory import photo_reviews
from ..workspace import GROUP_NAMES, HISTORY, bound_input, vehicle


PHOTO_GROUPS = photo_reviews()


def reviewed_group(key, recorded):
    return PHOTO_GROUPS.get(key) or recorded


def summarize(directory, case):
    key = case["capture_key"]
    car = vehicle(directory.parents[1], key)
    root = car / HISTORY / "首轮"

    def read(relative):
        return json.loads((root / relative).read_text())

    initial = case.get("verified_baseline") or read("direct/training.json")
    prepared = bound_input(car, initial["prepared_manifest_sha256"])
    capture = json.loads((prepared / "capture.json").read_text())
    asset = read("direct/asset.json")
    train = read("direct/training.json")
    report = read("evaluation/metrics.json")
    placement = read("direct/placement.json")
    checked_partition(capture, train)
    ids = [r["frame_id"] for r in capture["holdout"]]
    training = set(train["training_frames"])
    excluded = set(capture["split_excluded_neighbors"])
    if len(ids) < 3 or excluded & (training | set(ids)):
        raise ValueError(
            f"Expected at least three independent holdouts and disjoint excluded neighbours for {key}"
        )
    prior_baseline = "verified_baseline" in case
    current_binding = {
        "prepared_manifest_sha256": hashlib.sha256(
            (prepared / "capture.json").read_bytes()
        ).hexdigest(),
        "training_report_sha256": hashlib.sha256(
            (root / "direct/training.json").read_bytes()
        ).hexdigest(),
    }
    if prior_baseline:
        binding = case["verified_baseline"]
    else:
        binding = {k: report[k] for k in current_binding}
        if (
            train["prepared_manifest_sha256"]
            != current_binding["prepared_manifest_sha256"]
        ):
            raise ValueError(
                f"Direct fit evaluated on a different prepared manifest for {key}"
            )
    if current_binding != binding:
        raise ValueError(
            f"Image evaluation must refer to the final frozen direct fit for {key}"
        )
    if not prior_baseline:
        spec = json.loads((prepared.parent / "来源标注/case.json").read_text())
        if (
            any(
                spec[k] != case[k]
                for k in (
                    "capture_key",
                    "body_group",
                    "family",
                    "reference_asset_id",
                    "budget",
                )
            )
            or spec["holdout"] != ids
        ):
            raise ValueError(
                f"Prepared holdouts or body group differ from the selected case: {key}"
            )
        if (
            asset["body_group"] != case["body_group"]
            or report["body_group"] != case["body_group"]
        ):
            raise ValueError(
                f"Direct model and image evaluation must agree on the body group for {key}"
            )
    if (
        capture["body_group"] != case["body_group"]
        or capture["family"] != case["family"]
    ):
        raise ValueError(
            f"Prepared body group or ME family does not match case selection: {key}"
        )
    if (
        any(r["capture_key"] != key for r in (capture, train, asset, report))
        or asset["family"] != case["family"]
    ):
        raise ValueError(f"Reports do not belong to the same selected capture: {key}")
    if (
        placement.get("capture_key", key) != key
        or placement.get("family", asset["family"]) != asset["family"]
    ):
        raise ValueError(f"ME placement report does not correspond to {key}")
    if (
        report["points"]["direct"] != asset["gaussians"]
        or not 0 < asset["gaussians"] <= asset["budget"] <= 100000
    ):
        raise ValueError(f"Model point count or budget differs from evaluation: {key}")
    if case["budget"] is not None and case["budget"] != asset["budget"]:
        raise ValueError(
            f"Expected the selected same-vehicle reference budget for {key}"
        )
    ref = case["reference_asset_id"]
    expected_models = {"direct", "hugsim_full", "hugsim_compact"} if ref else {"direct"}
    if (
        set(report["models"]) != expected_models
        or report.get("reference_asset_id", report["asset_id"] if ref else None) != ref
    ):
        raise ValueError(f"Reference model mismatch at {key}")
    frames = report["per_frame"]
    masks = {row["frame_id"]: row["mask_source"] for row in capture["holdout"]}
    if (
        frames.keys() != masks.keys()
        or report.get("holdout_mask_sources", masks) != masks
        or report["thresholds"] != LIMITS
    ):
        raise ValueError(f"Holdout protocol differs at {key}")
    direct = [v["direct"] for v in frames.values()]
    # A missing rendered or observed depth support prevents a per-view depth pass.
    depths = [v["depth_median_abs_m"] for v in direct]
    coverages = [v["depth_coverage_of_trusted"] for v in direct]
    worst_frame = min(frames, key=lambda k: frames[k]["direct"]["foreground_psnr_db"])
    review_path = root / "evaluation" / "visual_review.json"
    observations = None
    if review_path.is_file():
        review = read("evaluation/visual_review.json")
        if review["training_report_sha256"] != current_binding[
            "training_report_sha256"
        ] or set(review["frames"]) != set(ids):
            raise ValueError(
                f"Picture review must use the current model and all held-out frames for {key}"
            )
        observations = review["observations"]
    return dict(
        visual_review=observations,
        capture_key=key,
        body_group=reviewed_group(key, case["body_group"]),
        recorded_body_group=case["body_group"],
        family=case["family"],
        reference_asset_id=ref,
        gaussians=asset["gaussians"],
        budget=asset["budget"],
        training_complete=True,
        reused_prior_result=prior_baseline,
        training_steps=train["steps"],
        training_frames=len(train["training_frames"]),
        holdout_frames=len(frames),
        mask_sources=dict(Counter(masks.values())),
        visible_dimensions_wlh_m=asset["visible_geometry"]["dimensions_wlh_m"],
        minimum_iou=min(v["iou"] for v in direct),
        minimum_foreground_psnr_db=min(v["foreground_psnr_db"] for v in direct),
        maximum_depth_median_abs_m=max(depths)
        if all(x is not None for x in depths)
        else None,
        minimum_depth_coverage_of_trusted=min(coverages)
        if all(x is not None for x in coverages)
        else None,
        paired_foreground_psnr_db={
            k: {name: v[name]["foreground_psnr_db"] for name in expected_models}
            for k, v in frames.items()
        }
        if ref
        else None,
        all_frames_pass=report["all_frames_pass"],
        views_passing={
            name: sum(v[name]["passed"] for v in frames.values())
            for name in expected_models
        },
        direct_metric_views_passing={
            "iou": sum(v["iou"] >= LIMITS["iou_min"] for v in direct),
            "psnr": sum(
                v["foreground_psnr_db"] >= LIMITS["foreground_psnr_db_min"]
                for v in direct
            ),
            "depth": sum(
                x is not None and x <= LIMITS["depth_median_abs_m_max"] for x in depths
            ),
        },
        placement="unsupported"
        if placement.get("status") == "unsupported"
        else ("passed" if placement["passed"] else "failed"),
        displayed_frame=worst_frame,
        displayed_frame_index=list(frames).index(worst_frame),
        metrics=os.path.relpath(root / "evaluation/metrics.json", directory),
        comparison=os.path.relpath(
            root / "evaluation" / report["comparison"], directory
        ),
    )


def contact_sheet(directory, cases):
    # Extract the same photograph and rendering displayed in each individual review.
    font_dir = Path("/usr/share/fonts/truetype/dejavu")
    title = ImageFont.truetype(str(font_dir / "DejaVuSans-Bold.ttf"), 16)
    small = ImageFont.truetype(str(font_dir / "DejaVuSans.ttf"), 14)
    w, h = 530, 236
    canvas = Image.new("RGB", (2 * w, ((len(cases) + 1) // 2) * h), "#e9edf2")
    draw = ImageDraw.Draw(canvas)
    for i, case in enumerate(cases):
        x, y = (i % 2) * w, (i // 2) * h
        with Image.open(directory / case["comparison"]) as panel:
            n = 4 if case["reference_asset_id"] else 2
            col = panel.width // n
            top = 46 + case["displayed_frame_index"] * 306
            for j, ref in enumerate((0, n - 1)):
                im = panel.crop((ref * col, top, (ref + 1) * col, top + 258))
                im.thumbnail((w // 2 - 8, 180), Image.Resampling.LANCZOS)
                canvas.paste(
                    im,
                    (
                        x + j * w // 2 + (w // 2 - im.width) // 2,
                        y + 25 + (180 - im.height) // 2,
                    ),
                )
        draw.text(
            (x + 8, y + 3),
            f"{case['body_group'].replace('_', ' ')}   |   frame {case['displayed_frame']}",
            font=title,
            fill="#163246",
        )
        draw.text((x + 8, y + 208), "Capture", font=small, fill="#24435a")
        draw.text(
            (x + w // 2 + 8, y + 208),
            f"Direct model   {case['minimum_foreground_psnr_db']:.2f} dB",
            font=small,
            fill="#24435a",
        )
    canvas.save(directory / "overview.jpg", quality=94, subsampling=0)


def paired_photometry(views):
    names = ("hugsim_full", "hugsim_compact", "direct")
    if not views:
        return None
    return {
        "frames": len(views),
        "median_foreground_psnr_db": {
            name: median(v[name] for v in views) for name in names
        },
        "sole_highest_views": {
            name: sum(
                v[name] > max(v[other] for other in names if other != name)
                for v in views
            )
            for name in names
        },
        "ties_for_highest": sum(
            sum(x == max(v.values()) for x in v.values()) > 1 for v in views
        ),
    }


def write_overview(root):
    directory = root / "generalization/首轮汇总"
    selection = json.loads((directory / "representatives.json").read_text())["cases"]
    if len({v["capture_key"] for v in selection}) != len(selection) or len(
        {v["body_group"] for v in selection}
    ) != len(selection):
        raise ValueError(
            "A type overview requires one unique representative per body group"
        )
    cases = sorted(
        (summarize(directory, v) for v in selection),
        key=lambda v: list(GROUP_NAMES).index(v["body_group"]),
    )
    n = len(cases)
    passed = sum(v["all_frames_pass"]["direct"] for v in cases)
    placements = dict(Counter(v["placement"] for v in cases))
    references = sum(bool(v["reference_asset_id"]) for v in cases)
    total_views = sum(v["holdout_frames"] for v in cases)
    label_counts = Counter()
    for c in cases:
        label_counts.update(c["mask_sources"])
    score_views = {
        metric: sum(c["direct_metric_views_passing"][metric] for c in cases)
        for metric in ("iou", "psnr", "depth")
    }
    matched = [c for c in cases if c["reference_asset_id"]]
    for c in matched:
        c["paired_photometry"] = paired_photometry(
            list(c["paired_foreground_psnr_db"].values())
        )
    comparison = paired_photometry(
        [view for c in matched for view in c["paired_foreground_psnr_db"].values()]
    )
    result = dict(
        same_vehicle_photometry=comparison,
        groups=n,
        training_complete=n,
        newly_trained=n - sum(c["reused_prior_result"] for c in cases),
        reused_prior_results=sum(c["reused_prior_result"] for c in cases),
        same_vehicle_reference_groups=references,
        direct_all_views_pass_groups=passed,
        placement_groups=placements,
        holdout_views=total_views,
        holdout_mask_sources=dict(label_counts),
        direct_all_metrics_pass_views=sum(v["views_passing"]["direct"] for v in cases),
        direct_passing_views_by_metric=score_views,
        thresholds=LIMITS,
        cases=cases,
    )
    contact_sheet(directory, cases)
    write_json(directory / "overview.json", result)
    text = [
        "# 各车身组的实拍重建验收",
        "",
        f"{n} 个车身组各选一辆实车，本轮新增 {result['newly_trained']} 辆直训，复用既有哈弗 H6 结果 {result['reused_prior_results']} 辆，共 {total_views} 张独立实拍留出评价。{passed} 辆在每张留出图上同时达到预定的三项指标。{placements.get('passed', 0)} 辆通过 RoadSceneGS 放置检查，{placements.get('failed', 0)} 辆放置检查失败，{placements.get('unsupported', 0)} 辆的车身类别暂缺下游映射。",
        "",
        f"{references} 辆有同一采集的 HUGSIM 原始与压缩权重，其余 {n - references} 辆以实拍和独立复核的实拍轮廓验收直接训练模型。总览展示各车型前景 PSNR 最低的留出视角，左为实拍，右为 VehicleGS。{label_counts['official_parts']} 张留出取官方部件轮廓并集，{label_counts['supplementary_silhouette']} 张由实拍框点提示 SAM 后逐图复核。完整逐帧结果见各行的指标与看板。",
        "",
        "本批东风垃圾车的历史清单记录为 truck，表中按复核后的完整车身列为垃圾车。普通栏板货车另见[新版代表清单](../../representatives.json)。",
        "",
        "![各车型的实拍和直训结果](overview.jpg)",
        "",
        "表中分别列出每辆车的最小轮廓 IoU、最低前景 PSNR、最大逐帧深度中位误差及最小可信深度覆盖率。这些值可能来自不同留出视角。尺寸取冻结模型的可见几何，顺序为宽、长、高，单位为米。",
        "",
        "| 车身组 | 尺寸（米） | 点数 / 预算 | 同车参考 | 最小 IoU | 最低 PSNR（dB） | 最大误差（cm） | 最低深度覆盖 | 实拍达标帧 | ME 放置 | 证据 |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|---|---|",
    ]
    status = {"passed": "通过", "failed": "失败", "unsupported": "无类别映射"}
    for c in cases:
        depth = c["maximum_depth_median_abs_m"]
        coverage = c["minimum_depth_coverage_of_trusted"]
        text.append(
            "| "
            + " | ".join(
                [
                    GROUP_NAMES[c["body_group"]],
                    " × ".join(f"{x:.2f}" for x in c["visible_dimensions_wlh_m"]),
                    f"{c['gaussians']:,} / {c['budget']:,}",
                    "有" if c["reference_asset_id"] else "无",
                    f"{c['minimum_iou']:.3f}",
                    f"{c['minimum_foreground_psnr_db']:.2f}",
                    f"{100 * depth:.2f}" if depth is not None else "缺测",
                    f"{100 * coverage:.1f}%" if coverage is not None else "缺测",
                    f"{c['views_passing']['direct']} / {c['holdout_frames']}",
                    status[c["placement"]],
                    f"[看板]({quote(c['comparison'])}) · [指标]({quote(c['metrics'])})",
                ]
            )
            + " |"
        )
    text += [
        "",
        "实拍达标要求每帧轮廓 IoU ≥ 0.90、完整标注前景的 PSNR ≥ 23 dB、可信重叠前景的深度绝对误差中位数 ≤ 10 cm。按单项统计，"
        + f"IoU、PSNR、深度通过的帧数分别为 {score_views['iou']}、{score_views['psnr']}、{score_views['depth']}，分母均为 {total_views}。每组只验证本次代表车辆。",
        "",
        "HUGSIM 原始实拍训练帧划分未知。同车已有原始与压缩权重共享只用本次训练视角估计的刚体配准。[完整索引、留出标注来源与逐项统计](overview.json)",
        "",
    ]
    if comparison:
        text.extend(
            [
                "## 同一采集、相同留出帧的三模型前景 PSNR",
                "",
                f"下表比较同时有两份 HUGSIM 权重的 {references} 辆车、{comparison['frames']} 张实拍。每行给出同一辆车所有留出帧的前景 PSNR 中位数。末行把各车全部帧合并再取中位数。胜出数按未舍入数值逐帧统计，每列对应一个模型，仅计唯一最高者。",
                "",
                "| 车身组 | HUGSIM 原始（dB） | HUGSIM 压缩（dB） | VehicleGS 直训（dB） | 逐帧胜出数（原始 / 压缩 / 直训） | 并列帧 |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        names = ("hugsim_full", "hugsim_compact", "direct")
        for label, sample in [
            (GROUP_NAMES[c["body_group"]], c["paired_photometry"]) for c in matched
        ] + [("全部同车留出", comparison)]:
            columns = [label] + [
                f"{sample['median_foreground_psnr_db'][name]:.2f}" for name in names
            ]
            columns += [
                " / ".join(str(sample["sole_highest_views"][name]) for name in names),
                str(sample["ties_for_highest"]),
            ]
            text.append("| " + " | ".join(columns) + " |")
        text.extend(
            [
                "",
                "HUGSIM 原训练划分未知，可能包含这些实拍帧。三模型比较反映给定权重和评测条件下的重建质量；要量化教师模型的增益，还需固定训练和留出视角、模型预算及训练配置，对有、无教师监督分别实验。",
                "",
            ]
        )
    observed = [c for c in cases if c["visual_review"]]
    if observed:
        text.extend(["## 看板与训练证据的目视核对", ""])
        for c in observed:
            text.append(f"- {GROUP_NAMES[c['body_group']]}　{c['visual_review']}")
        text.append("")
    (directory / "车型验收汇总.md").write_text("\n".join(text))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "directory", type=Path, help="含 representatives.json 与各组结果的工作根目录"
    )
    result = write_overview(parser.parse_args().directory.resolve())
    print(
        json.dumps(
            {k: v for k, v in result.items() if k != "cases"}, ensure_ascii=False
        )
    )
