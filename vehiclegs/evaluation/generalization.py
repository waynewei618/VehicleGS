"""Compare complete held-out camera frames and inspect silhouette regressions."""

import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from .photometry import direct_source
from .placement import check_placement
from ..inventory import photo_reviews
from ..workspace import HISTORY, bound_input, vehicle
from ..library import write_json


MODELS = ("baseline", "previous", "general")
HEADINGS = ("Photograph", "Original", "Previous round", "General recipe")


def read(path):
    return json.loads(path.read_text())


def peak_window(error):
    h, w = error.shape
    side = min(144, h, w)
    sums = cv2.integral(error.astype(np.float32))
    window = (
        sums[side:, side:]
        - sums[:-side, side:]
        - sums[side:, :-side]
        + sums[:-side, :-side]
    )
    y, x = np.unravel_index(np.argmax(window), window.shape)
    return (int(x), int(y), int(x + side), int(y + side))


def comparable_views(view, reference, transform, reference_transform):
    if view.frame_id != reference.frame_id or view.mask_source != reference.mask_source:
        return False
    return all(
        np.array_equal(getattr(view, key), getattr(reference, key))
        for key in ("mask", "rgb", "intrinsic", "depth_m")
    ) and np.allclose(
        np.linalg.solve(transform, view.camera_to_asset),
        np.linalg.solve(reference_transform, reference.camera_to_asset),
        atol=1e-5,
        rtol=0,
    )


def tiles(view, outputs):
    mask = view.mask.astype(bool)
    target = view.rgb.astype(np.float32) / 255
    inside = np.zeros_like(mask, np.float32)
    outside = np.zeros_like(inside)
    base_alpha = outputs["baseline"][1]
    for rgb, alpha, _ in outputs.values():
        covered = np.where((alpha >= 0.5)[..., None], rgb, 0)
        inside = np.maximum(inside, ((covered - target) ** 2).mean(2))
        # Highlight added floaters even when the old model already spilled elsewhere.
        outside = np.maximum(outside, (alpha - base_alpha).clip(0) + 0.15 * alpha)
    inner, outer = peak_window(inside * mask), peak_window(outside * ~mask)
    contour = cv2.findContours(
        mask.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
    )[0]
    original = Image.fromarray(view.rgb)
    marked = view.rgb.copy()
    cv2.drawContours(marked, contour, -1, (65, 240, 160), 1)
    columns = [
        [
            original,
            original,
            Image.fromarray(marked),
            original.crop(inner),
            original.crop(outer),
        ]
    ]
    for name in MODELS:
        if name not in outputs:
            columns.append(None)
            continue
        rgb, alpha, _ = outputs[name]
        black, white, neutral = [
            Image.fromarray(
                np.uint8(np.clip(rgb + (1 - alpha[..., None]) * background, 0, 1) * 255)
            )
            for background in (0.0, 1.0, 0.38)
        ]
        overlap = np.uint8(np.asarray(neutral) * 0.60)
        visible = alpha >= 0.5
        overlap[visible & ~mask] = [233, 99, 26]
        overlap[visible & ~mask & (base_alpha < 0.5)] = [255, 42, 171]
        overlap[~visible & mask] = [53, 171, 255]
        cv2.drawContours(overlap, contour, -1, (65, 240, 160), 1)
        columns.append(
            [
                black,
                white,
                Image.fromarray(overlap),
                neutral.crop(inner),
                neutral.crop(outer),
            ]
        )
    return columns, inner, outer


def board(frame, columns, metrics, inner, outer, destination):
    width, margin, gap = 408, 8, 5
    heights = (300, 300, 300, 205, 205)
    total = sum(heights) + 25 * 5 + 58
    output = Image.new("RGB", (4 * width, total), "#f3f5f5")
    pen = ImageDraw.Draw(output)
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 16)
    y = 7
    for i, heading in enumerate(HEADINGS):
        pen.text((i * width + margin, y), heading, font=font, fill="#192e41")
    labels = (
        f"{frame}   Full frame / black",
        "Full frame / white",
        "Green = annotation; orange = spill; pink = added vs original; blue = missing",
        f"Interior error window   x {inner[0]}  y {inner[1]}",
        f"Exterior opacity window   x {outer[0]}  y {outer[1]}",
    )
    y += 29
    for row, h in enumerate(heights):
        pen.text((margin, y), labels[row], font=font, fill="#192e41")
        y += 23
        for i, column in enumerate(columns):
            if column is None:
                pen.text(
                    (i * width + 24, y + h // 2),
                    "No previous model",
                    font=font,
                    fill="#617185",
                )
                continue
            source = column[row]
            ratio = min((width - 2 * gap) / source.width, h / source.height)
            tile = source.resize(
                (int(source.width * ratio), int(source.height * ratio)),
                Image.Resampling.LANCZOS,
            )
            output.paste(
                tile,
                (i * width + (width - tile.width) // 2, y + (h - tile.height) // 2),
            )
        y += h + 2
    for i, name in enumerate(MODELS, start=1):
        if name in metrics:
            m = metrics[name]
            pen.text(
                (i * width + margin, y),
                f"IoU {m['iou']:.3f}   FG {m['foreground_psnr_db']:.2f} dB   spill {m['exterior_visible_pixels']} px",
                font=font,
                fill="#192e41",
            )
    output.save(destination, quality=88, subsampling=0)
    # Compact all-view review preserves the full frame plus both detailed windows.
    preview = Image.new("RGB", (4 * 285, 355), "white")
    for i, column in enumerate(columns):
        if column is None:
            continue
        fit_preview(preview, column[1], i * 285, 0, 285, 211)
        for j in range(2):
            fit_preview(preview, column[3 + j], i * 285 + j * 142, 213, 142, 142)
    return preview


def fit_preview(canvas, source, x, y, w, h):
    scale = min(w / source.width, h / source.height)
    tile = source.resize(
        (int(source.width * scale), int(source.height * scale)),
        Image.Resampling.LANCZOS,
    )
    canvas.paste(tile, (x + (w - tile.width) // 2, y + (h - tile.height) // 2))


def evaluate(root, key, gpu):
    study = root / "generalization"
    car = vehicle(root, key)
    archived = car / HISTORY
    independent = (archived / "独立新车").is_dir()
    original = archived / ("独立新车" if independent else "首轮")
    work = original if independent else archived / "通用配方"
    prepared = bound_input(
        car, read(work / "direct/training.json")["prepared_manifest_sha256"]
    )
    capture = read(prepared / "capture.json")
    freeze = read(study / "selection.json")
    folder = work / "evaluation"
    folder.mkdir(parents=True, exist_ok=True)
    case_group = photo_reviews().get(key, capture["body_group"])
    paths = {
        "baseline": (prepared, original / ("baseline" if independent else "direct"))
    }
    if not independent:
        prior = study / "低分复验"
        entry = next(
            v
            for v in read(prior / "fixed_camera_results.json")["vehicles"]
            if v["capture_key"] == key
        )
        prev = (prior / entry["checkpoint_relative_to_study"]).resolve().parent
        prev_prep = archived / "低分复验/prepared"
        paths["previous"] = (
            prev_prep if (prev_prep / "capture.json").is_file() else prepared,
            prev,
        )
    paths["general"] = (prepared, work / "direct")
    frames = [v["frame_id"] for v in capture["holdout"]]
    if independent:
        cohort = read(study / "new/cases.json")["cases"]
        frozen_case = next(case for case in cohort if case["capture_key"] == key)
        if (
            frozen_case["holdout"] != frames
            or set(frozen_case["guard_frames"])
            != set(capture["split_excluded_neighbors"])
            or frozen_case["body_group"] != case_group
        ):
            raise ValueError(
                f"Blind evaluation differs from the preregistered capture at {key}"
            )
    bindings, streams = {}, {}
    for name, (prep, asset) in paths.items():
        binding, stream = direct_source(prep, asset, frames, gpu)
        bindings[name], streams[name] = binding, iter(stream)
        binding["checkpoint"] = os.path.relpath(binding["checkpoint"], study)
        if (
            binding["budget"] != bindings["baseline"]["budget"]
            or binding["gaussians"] != bindings["baseline"]["gaussians"]
        ):
            raise ValueError(f"Unequal point budgets in {key}")
        partition = read(prep / "capture.json")
        if partition["split_excluded_neighbors"] != capture["split_excluded_neighbors"]:
            raise ValueError(f"Unequal guarded holdout in {key}")
    if bindings["general"]["recipe"] != freeze["recipe"]:
        raise ValueError(
            f"General checkpoint recipe differs from frozen selection for {key}"
        )
    if not independent:
        locked = freeze["cases"][key]
        historically_verified = next(
            row.get("verified_baseline", {})
            for row in read(study / "首轮汇总/representatives.json")["cases"]
            if row["capture_key"] == key
        )
        if (
            bindings["general"]["budget"] != locked["budget"]
            or bindings["general"]["prepared_manifest_sha256"]
            != locked["prepared_manifest_sha256"]
            or locked["body_group"] != case_group
            or any(
                bindings["baseline"][name] != value
                for name, value in historically_verified.items()
            )
        ):
            raise ValueError(f"Final evaluation differs from the frozen case at {key}")
    if (
        bindings["baseline"]["prepared_manifest_sha256"]
        != bindings["general"]["prepared_manifest_sha256"]
    ):
        raise ValueError(f"General and original fitting data differ at {key}")
    scored, previews = [], []
    for frame in frames:
        rendered = {}
        for name, stream in streams.items():
            view, rgb, alpha, m = next(stream)
            if name == "baseline":
                reference = view
            elif not comparable_views(
                view,
                reference,
                bindings[name]["asset_from_world"],
                bindings["baseline"]["asset_from_world"],
            ):
                raise ValueError(
                    f"Evaluation cameras or evidence differ at {key}/{frame}"
                )
            rendered[name] = (rgb, alpha, m)
        columns, inner, outer = tiles(reference, rendered)
        metrics = {name: values[2] for name, values in rendered.items()}
        previews.append(
            board(frame, columns, metrics, inner, outer, folder / f"{frame}.jpg")
        )
        scored.append(
            dict(
                frame=frame,
                mask_source=reference.mask_source,
                interior_roi=inner,
                exterior_roi=outer,
                metrics=metrics,
            )
        )
    summary = Image.new("RGB", (1140, len(frames) * 381 + 23), "#f3f5f5")
    pen = ImageDraw.Draw(summary)
    for i, heading in enumerate(HEADINGS):
        pen.text((i * 285 + 4, 4), heading, fill="black")
    for i, (frame, preview) in enumerate(zip(frames, previews)):
        y = 23 + i * 381
        pen.text(
            (4, y),
            f"{key}   {frame}   |   below: interior / exterior detail",
            fill="black",
        )
        summary.paste(preview, (0, y + 18))
    summary.save(folder / "review.jpg", quality=88)
    tested = {}
    placements = {}
    for role, (_, directory) in paths.items():
        directory = directory.resolve()
        if directory not in tested:
            tested[directory] = check_placement(
                directory, read(directory / "asset.json"), torch.device("cuda", gpu)
            )
        placements[role] = tested[directory]
    write_json(work / "direct/placement.json", placements["general"])
    write_json(
        folder / "comparison.json",
        dict(
            capture_key=key,
            body_group=case_group,
            independent_vehicle=independent,
            models=bindings,
            placements=placements,
            frames=scored,
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--case", required=True, help="Complete source capture key")
    parser.add_argument("--gpu", required=True, type=int)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    evaluate(args.root.resolve(), args.case, args.gpu)


if __name__ == "__main__":
    main()
