"""Publish one reviewed checkpoint per body group and separate cross-vehicle results."""

import argparse
import os
import hashlib
from collections import Counter
from pathlib import Path
from statistics import median
from urllib.parse import quote

from ..workspace import HISTORY, vehicle
from ..library import write_json
from .compare import LIMITS
from .generalization import MODELS, read
from .overview import GROUP_NAMES


LABELS = {"baseline": "原", "previous": "上一轮", "general": "通用"}


def summarize(rows):
    depths = [
        m["depth_median_abs_m"] for m in rows if m["depth_median_abs_m"] is not None
    ]
    return {
        "views": len(rows),
        "foreground_psnr_db": median(m["foreground_psnr_db"] for m in rows),
        "iou": median(m["iou"] for m in rows),
        "depth_median_abs_m": median(depths) if depths else None,
        "exterior_visible_pixels": sum(m["exterior_visible_pixels"] for m in rows),
        "exterior_visible_per_foreground": median(
            m["exterior_visible_per_foreground"] for m in rows
        ),
        "far_exterior_alpha_per_foreground": median(
            m["far_exterior_alpha_per_foreground"] for m in rows
        ),
        "missed_foreground_fraction": median(
            m["missed_foreground_fraction"] for m in rows
        ),
        "screen_passed_views": sum(m["foreground_psnr_db"] >= 19 for m in rows),
        "formally_passed_views": sum(m["passed"] for m in rows),
        "depth_failed_views": sum(
            m["depth_median_abs_m"] is None
            or m["depth_median_abs_m"] > LIMITS["depth_median_abs_m_max"]
            for m in rows
        ),
    }


def report(root):
    study = root / "generalization"
    established = {
        r["capture_key"]: r
        for r in read(study / "首轮汇总/representatives.json")["cases"]
    }
    blind = [row["capture_key"] for row in read(study / "new/cases.json")["cases"]]
    representatives = {
        row["capture_key"]: row["body_group"]
        for row in read(root / "representatives.json")["cases"]
    }
    if set(established) & set(blind):
        raise ValueError("Independent evaluation requires new captures")
    cases, frame_rows = [], []
    for key in [*established, *blind]:
        area = (
            vehicle(root, key)
            / HISTORY
            / ("独立新车" if key in blind else "通用配方")
            / "evaluation"
        )
        doc = read(area / "comparison.json")
        review = read(area / "visual_review.json")
        ids = [r["frame"] for r in doc["frames"]]
        chosen = review["adopt"]
        bindings = doc["models"]
        verified = established.get(key, {}).get("verified_baseline", {})
        if any(
            bindings["baseline"][name] != digest for name, digest in verified.items()
        ):
            raise ValueError(
                f"Earlier verified training and prepared manifests changed at {key}"
            )
        if (
            doc["capture_key"] != key
            or review["capture_key"] != key
            or set(review["frames"]) != set(ids)
            or chosen not in bindings
            or any(
                not isinstance(review["frames"][idx], str)
                or not review["frames"][idx].strip()
                for idx in ids
            )
            or not review["reason"].strip()
            or type(review["general_visual_regression"]) is not bool
            or (chosen == "general" and review["general_visual_regression"])
            or review["training_report_sha256"]
            != {k: v["training_report_sha256"] for k, v in bindings.items()}
        ):
            raise ValueError(
                f"Visual decisions must cover every frozen frame and weight at {key}"
            )
        for binding in bindings.values():
            if not (study / binding["checkpoint"]).is_file():
                raise FileNotFoundError(binding["checkpoint"])
        if not all((area / f"{idx}.jpg").is_file() for idx in ids):
            raise ValueError(f"Missing full-frame review evidence for {key}")
        for row in doc["frames"]:
            frame_rows.append(
                dict(
                    capture_key=key,
                    body_group=doc["body_group"],
                    independent_vehicle=key in blind,
                    **row,
                    selected=chosen,
                    visual_observation=review["frames"][row["frame"]],
                )
            )
        numbers = {
            role: summarize([row["metrics"][role] for row in doc["frames"]])
            for role in bindings
        }
        correction = area.parent / "raw_orientation/diagnosis.json"
        cases.append(
            {
                "capture_key": key,
                "body_group": doc["body_group"],
                "independent_vehicle": key in blind,
                "representative": key in representatives,
                "adopt": chosen,
                "checkpoint": bindings[chosen]["checkpoint"],
                "models": bindings,
                "metrics": numbers,
                "placement": doc["placements"][chosen],
                "placements": doc["placements"],
                "review": review,
                "directory": os.path.relpath(area, study),
                "frames": ids,
                "prepared_correction": (
                    os.path.relpath(correction, study) if correction.is_file() else None
                ),
            }
        )
    reps = [c for c in cases if c["representative"]]
    if (
        len(reps) != len({c["body_group"] for c in reps})
        or {c["capture_key"]: c["body_group"] for c in reps} != representatives
        or len(reps) != len(established) + 1
    ):
        raise ValueError(
            "Every representative must have one unique corrected body group"
        )
    cohorts = {}
    for name, blind_status in (("historical", False), ("independent", True)):
        subset = [r for r in frame_rows if r["independent_vehicle"] == blind_status]
        summary = {
            k: summarize([r["metrics"][k] for r in subset])
            for k in MODELS
            if all(k in r["metrics"] for r in subset)
        }
        summary["selected"] = summarize([r["metrics"][r["selected"]] for r in subset])
        cohorts[name] = summary
    blind_regressions = [
        c["capture_key"]
        for c in cases
        if c["independent_vehicle"] and c["review"]["general_visual_regression"]
    ]
    history = [r for r in frame_rows if not r["independent_vehicle"]]
    below = [r for r in history if r["metrics"]["baseline"]["foreground_psnr_db"] < 19]
    above = [r for r in history if r["metrics"]["baseline"]["foreground_psnr_db"] >= 19]
    transitions = {}
    for name in ("previous", "general", "selected"):

        def psnr(row):
            role = row["selected"] if name == "selected" else name
            return row["metrics"][role]["foreground_psnr_db"]

        transitions[name] = dict(
            low_views=len(below),
            low_improved=sum(
                psnr(r) > r["metrics"]["baseline"]["foreground_psnr_db"] for r in below
            ),
            low_reached_19=sum(psnr(r) >= 19 for r in below),
            original_at_least_19=len(above),
            fell_below_19=sum(psnr(r) < 19 for r in above),
        )
    freeze = read(study / "selection.json")
    new_manifest_digest = hashlib.sha256(
        (study / "new/cases.json").read_bytes()
    ).hexdigest()
    if new_manifest_digest != freeze["external_cases_manifest_sha256"]:
        raise ValueError(
            "Independent captures or holdout declaration changed after freezing"
        )
    candidate_recipe = freeze["recipe"]
    # A blind visual regression vetoes global promotion. Existing-vehicle
    # selections are retrospective and cannot act as independent evidence.
    blind_wins = any(c["adopt"] == "general" for c in cases if c["independent_vehicle"])
    promote = not blind_regressions and blind_wins and candidate_recipe != "baseline"
    default_decision = dict(
        promote_general=promote,
        recipe=(candidate_recipe if promote else "baseline"),
        blind_captures=len(blind),
        general_visually_regressed_on=blind_regressions,
        scope="tested captures; independent raw general fits before model selection",
    )
    result = dict(
        recipe=candidate_recipe,
        default_decision=default_decision,
        historical_19db_transitions=transitions,
        formal_thresholds=LIMITS,
        blind_visual_regressions=blind_regressions,
        cohorts=cohorts,
        cases=cases,
        frames=frame_rows,
        representatives=[
            {k: c[k] for k in ("capture_key", "body_group", "adopt", "checkpoint")}
            for c in reps
        ],
    )
    counts = Counter(c["adopt"] for c in reps)
    passed = sum(
        c["metrics"][c["adopt"]]["formally_passed_views"] == len(c["frames"])
        and c["placement"].get("passed") is True
        for c in reps
    )
    lines = [
        "# 通用车辆重建实拍验收",
        "",
        f"同一配方在 {len(cases)} 辆车、{len(frame_rows)} 张原相机留出实拍上评价。原批次 {len(established)} 辆的结果用于回归。独立新车 {len(blind)} 辆及其留出帧于 {freeze['external_cases_frozen_at_utc'][:19].replace('T', ' ')} UTC 登记，通用配方于 {freeze['frozen_at_utc'][:19].replace('T', ' ')} UTC 冻结，之后才评价新车留出。普通栏板货车同时计入新车验证与车型代表，在总计中只算一辆。按整车审阅，{len(reps)} 个车身组采用通用权重 {counts['general']} 份、原权重 {counts['baseline']} 份、上一轮权重 {counts['previous']} 份。",
        "",
        f"四辆新车中有 {len(blind_regressions)} 辆在通用模型上出现新增可见退化。表中采用的权重供本轮实验使用，{passed} 辆代表在三个视角均达到轮廓 IoU ≥ 0.90、前景 PSNR ≥ 23 dB、可信重叠深度中位误差 ≤ 10 厘米并通过下游放置检查。[逐帧指标、训练绑定和视觉证据](results.json) · [独立新车与冻结帧号](new/cases.json) · [开发消融与冻结配方](selection.json)",
        "",
        f"**默认{'采用通用配方' if promote else '保留原配方'} `{default_decision['recipe']}`。** 新车表中的“通用”行在任何逐车选择前计算。“逐车采用”行在看完留出照片后择优，只表示这批已审车辆的结果。",
        "",
        "## 回归与独立新车",
        "",
        "PSNR、IoU、深度和三个面积指标给出该组照片的中位数。外溢、远处透明度及漏掉车体均除以该照片的标注前景面积。深度误差使用相机轴向可信重叠像素。最后三列统计帧数，正式通过帧同时达到颜色、轮廓与深度门槛。",
        "",
        "| 数据 | 模型 | 帧数 | 前景 PSNR（dB） | IoU | 深度误差（cm） | 外溢 / 前景 | 远处透明度 / 前景 | 漏掉前景 | ≥19 dB | 深度超限或缺失帧 | 正式通过帧 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for subset, data in cohorts.items():
        for role, m in data.items():
            depth = (
                "无有效深度"
                if m["depth_median_abs_m"] is None
                else f"{100 * m['depth_median_abs_m']:.1f}"
            )
            lines.append(
                f"| {'新车' if subset == 'independent' else '原批次'} | {LABELS.get(role, '逐车采用')} | {m['views']} | {m['foreground_psnr_db']:.2f} | {m['iou']:.3f} | {depth} | {m['exterior_visible_per_foreground']:.2%} | {m['far_exterior_alpha_per_foreground']:.2%} | {m['missed_foreground_fraction']:.2%} | {m['screen_passed_views']} | {m['depth_failed_views']} | {m['formally_passed_views']} |"
            )
    for c in (c for c in cases if c["prepared_correction"]):
        correction_path = study / c["prepared_correction"]
        correction = read(correction_path)
        diagnostics = read(correction_path.parent / correction["diagnostics"])
        errors = diagnostics["results"]
        raw = " × ".join(
            f"{x:.2f}" for x in correction["original_estimated_dimensions_wlh_m"]
        )
        repaired = " × ".join(
            f"{x:.2f}" for x in c["models"]["baseline"]["input_dimensions_wlh_m"]
        )
        lines.extend(
            [
                "",
                f"独立轿车大众宝来的原准备资料估计宽长高仅 {raw} 米。揭盲前用 {len(diagnostics['training_pairs'])} 对训练照片核查深度重投影，按训练侧证据纠正相机光轴与深度栅格方向后，训练对的中位残差由 {errors['original']['median_px']:.1f} 降至 {errors['pose_depth_180']['median_px']:.2f} 像素，准备资料估计宽长高为 {repaired} 米。该车两种配方在相同修正资料、相同预算上从头训练，只检验此输入上的训练方法迁移。[训练侧诊断及原始输入记录]({quote(c['prepared_correction'])})",
            ]
        )
    lines.extend(
        [
            "",
            "## 原始低分帧追踪",
            "",
            f"固定原批次 {len(history)} 张实拍，以原模型分为 {len(below)} 张低于 19 dB 和 {len(above)} 张达到 19 dB。下表中的“提高”要求同一帧前景 PSNR 严格上升。视觉复核后的逐车采用允许保留原权重，因此可能与未经筛选的通用配方不同。",
            "",
            "| 模型 | 原低分帧中分数提高 | 原低分帧跨过 19 dB | 原达线帧回落至 19 dB 以下 |",
            "|---|---:|---:|---:|",
        ]
    )
    for role, t in transitions.items():
        lines.append(
            f"| {LABELS.get(role, '逐车采用')} | {t['low_improved']}/{len(below)} | {t['low_reached_19']}/{len(below)} | {t['fell_below_19']}/{len(above)} |"
        )
    lines.extend(
        [
            "",
            "## 复核已知退化视角",
            "",
            "每个三元组按原、上一轮、通用的顺序列值。外溢和漏掉前景以像素计，远处透明度按等效不透明像素计。观察与采用权重以逐车三帧共同判断。",
            "",
            "| 车型与实拍 | 轮廓外可见像素 | 远处透明度 | 漏掉前景 | 逐帧观察 |",
            "|---|---:|---:|---:|---|",
        ]
    )
    for group, frame in (("cart", "00789"), ("bus", "00745"), ("road_roller", "00467")):
        row = next(
            r
            for r in frame_rows
            if r["body_group"] == group
            and r["frame"] == frame
            and not r["independent_vehicle"]
        )
        item = next(c for c in reps if c["body_group"] == group)
        metrics = [
            " / ".join(f"{row['metrics'][role][name]:,.0f}" for role in MODELS)
            for name in (
                "exterior_visible_pixels",
                "far_exterior_alpha_mass",
                "missed_foreground_pixels",
            )
        ]
        lines.append(
            f"| [{GROUP_NAMES[group]} {frame}]({quote(item['directory'] + '/' + frame + '.jpg')}) | {' | '.join(metrics)} | {row['visual_observation']} |"
        )
    for heading, subset in (
        ("17 个车型代表", reps),
        ("其余独立新车", [c for c in cases if not c["representative"]]),
    ):
        lines.extend(
            [
                "",
                f"## {heading}",
                "",
                "| 车型 | 三帧 PSNR 中位数原 / 上一轮 / 通用（dB） | 采用 | 权重 | 全幅与局部窗 | 取舍依据 |",
                "|---|---|---|---|---|---|",
            ]
        )
        for item in subset:
            group = item["body_group"]
            label = GROUP_NAMES.get(group, group)
            measures = item["metrics"]
            scores = " / ".join(
                f"{measures[k]['foreground_psnr_db']:.2f}" if k in measures else "—"
                for k in MODELS
            )
            links = " · ".join(
                f"[{f}]({quote(item['directory'] + '/' + f + '.jpg')})"
                for f in item["frames"]
            )
            lines.append(
                f"| {label} | {scores} | {LABELS[item['adopt']]} | [权重]({quote(item['checkpoint'])}) | {links} | {item['review']['reason']} |"
            )
    lines.extend(
        [
            "",
            "## 同一采集的 HUGSIM 参考",
            "",
            "原先已配准的完整与压缩 HUGSIM 模型按同三张实拍的历史评价读取，训练时使用的源照片划分未公开。比较采用同一前景 PSNR 定义，三帧取中位数。链接指向含固定配准、各帧轮廓及深度误差的逐车原始报告。",
            "",
            "| 车型 | HUGSIM 完整（dB） | HUGSIM 压缩（dB） | 通用（dB） | 逐车采用（dB） |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for c in reps:
        key = c["capture_key"]
        if not established.get(key, {}).get("reference_asset_id"):
            continue
        source = vehicle(root, key) / HISTORY / "首轮/evaluation/metrics.json"
        prior = read(source)
        if prior["capture_key"] != key or set(prior["per_frame"]) != set(c["frames"]):
            raise ValueError(
                f"HUGSIM report does not match the same capture and frames at {key}"
            )
        scores = [
            median(m[model]["foreground_psnr_db"] for m in prior["per_frame"].values())
            for model in ("hugsim_full", "hugsim_compact")
        ]
        scores += [
            c["metrics"][model]["foreground_psnr_db"]
            for model in ("general", c["adopt"])
        ]
        lines.append(
            f"| [{GROUP_NAMES[c['body_group']]}]({quote(os.path.relpath(source, study))}) | {' | '.join(f'{n:.2f}' for n in scores)} |"
        )
    lines.extend(
        [
            "",
            "## 采用权重的尺寸、成本与场景放置",
            "",
            "宽、长、高来自训练视角中有透明度支撑的可见深度分位数，单位为米。采集深度推算的宽长高另存在逐模型 JSON 中。训练用时和显存取自实际训练记录，双卡并行、机器负载与数据规模会影响跨车对比。ME 放置使用实际权重、旋转、非单位缩放，在三个方位检验轮廓与球谐颜色。",
            "",
            "| 车型 | 采集 | 高斯点数 | 可见宽 × 长 × 高（m） | 训练（分钟） | 峰值显存（GiB） | 权重（MiB） | ME 放置 |",
            "|---|---|---:|---|---:|---:|---:|---|",
        ]
    )
    for c in cases:
        b = c["models"][c["adopt"]]
        dims = " × ".join(f"{v:.2f}" for v in b["visible_dimensions_wlh_m"])
        placement = (
            "通过"
            if c["placement"]["passed"]
            else ("无类别映射" if c["placement"]["passed"] is None else "失败")
        )
        lines.append(
            f"| {GROUP_NAMES[c['body_group']]} | {'独立新车' if c['independent_vehicle'] else '原批次'} | {b['gaussians']:,} | {dims} | {b['training_seconds'] / 60:.2f} | {b['peak_cuda_allocated_bytes'] / 2**30:.2f} | {b['checkpoint_bytes'] / 2**20:.1f} | {placement} |"
        )
    lines.extend(
        [
            "",
            "## 读图与验收",
            "",
            "每张图第一列为来源实拍，其他列为同一相机下的模型。前两排分别使用黑底和白底展示全视幅。第三排绿色为标注轮廓，橙色为轮廓以外透明度至少 0.5 的区域，粉色为相对原模型新增的外溢，蓝色为模型遗漏的标注前景。透明度图与白底、黑底需一并观察，低于 0.5 的拉丝仍可能肉眼可见。远处透明度总量按标注以外欧氏距离大于 5 像素的所有像素累加，包含微弱及半透明部分。",
            "",
            "下两排用同一原图坐标放大车内和车外。内窗选取各模型前景误差最大值之和最集中的位置。外窗优先显示相对原模型新增透明度最集中的位置，同时纳入原有外溢。逐车审阅综合全幅结构、轮廓外漂浮与缺掉的部件，最后比较已通过视觉复核模型的尺寸、重叠深度、纹理和 PSNR。单张图的分数不能代表全车或整个车身类别。",
            "",
        ]
    )
    write_json(study / "results.json", result)
    draft = study / "车型与实拍验收.md.tmp"
    draft.write_text("\n".join(lines))
    draft.replace(study / "车型与实拍验收.md")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    report(parser.parse_args().root.resolve())


if __name__ == "__main__":
    main()
