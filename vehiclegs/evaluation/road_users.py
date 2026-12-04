"""验收固定姿态的行人和带骑手两轮车，并从物体坐标渲染环绕视频。"""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw
import torch

from roadscenegs.train.review.media import Video, verify_video
from ..assets import camera, model_inputs
from ..library import write_json
from .compare import evaluate_capture, render
from .placement import check_placement


@torch.inference_mode()
def orbit(direct, metadata, device, out):
    model, transform, _ = model_inputs(direct, metadata, device)
    size = 512
    k = np.array([[550.0, 0, size / 2], [0, 550.0, size / 2], [0, 0, 1]])
    radius = np.linalg.norm(metadata["dimensions_wlh_m"]) * 1.38
    grid = Image.new("RGB", (size * 2, size * 2))
    draw = ImageDraw.Draw(grid)
    cardinal = {0: "Front (+Y)", 90: "Right (+X)", 180: "Rear (-Y)", 270: "Left (-X)"}
    with Video(out / "orbit.mp4", (size, size)) as writer:
        for az in range(0, 360, 5):
            matrix = camera(az, 8, radius) @ transform
            rgb, alpha, _ = render(model, [matrix], [k], size, size)
            coverage = (alpha[0] >= 0.5).cpu().numpy()
            if not coverage.any():
                raise ValueError(f"Empty canonical rendering at azimuth {az}")
            frame = (rgb[0] + (1 - alpha[0, ..., None]) * 0.36).clamp(0, 1) * 255
            frame = frame.round().byte().cpu().numpy()
            writer.write(frame, 1)
            if az in cardinal:
                index = az // 90
                x, y = size * (index % 2), size * (index // 2)
                grid.paste(Image.fromarray(frame), (x, y))
                draw.text((x + 12, y + 12), cardinal[az], fill="white")
    check = verify_video(out / "orbit.mp4", 72, (size, size))
    grid.save(out / "four_views.jpg", quality=93)
    return check


def evaluate(case, gpu):
    prepared, direct, out = case / "prepared", case / "direct", case / "evaluation"
    meta = json.loads((direct / "asset.json").read_text())
    capture = json.loads((prepared / "capture.json").read_text())
    if (
        meta["family"] not in {"two_wheels", "pedestrian"}
        or capture["family"] != meta["family"]
    ):
        raise ValueError(
            "Expected a rider-and-cycle or pedestrian asset of the prepared family"
        )
    if not capture.get("source_dataset") or capture["source_dataset"] == "3DRealCar":
        raise ValueError("Expected the external RGB-D or mesh dataset name")
    # Validate the supplied camera basis before using it for metric depth.
    for row in capture["train"] + capture["holdout"]:
        with np.load(
            prepared / "views" / (row["frame_id"] + ".npz"), allow_pickle=False
        ) as f:
            pose, k = f["camera_to_asset"], f["intrinsic"]
        if (
            pose.shape != (4, 4)
            or not np.isfinite(pose).all()
            or not np.allclose(pose[3], [0, 0, 0, 1], atol=1e-5)
            or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-4)
            or not np.isclose(np.linalg.det(pose[:3, :3]), 1, atol=1e-4)
            or k.shape != (3, 3)
            or not np.isfinite(k).all()
            or min(k[0, 0], k[1, 1]) <= 0
        ):
            raise ValueError(f"Invalid metric projection for {row['frame_id']}")
    device = torch.device("cuda", gpu)
    out.mkdir(exist_ok=True)
    # Stage the bundle so interrupted encodes can be retried in the same case.
    with TemporaryDirectory(dir=out) as tmp, torch.cuda.device(device):
        stage = Path(tmp)
        report = evaluate_capture(
            prepared,
            direct,
            stage,
            asset_id=capture["capture_key"].split("/", 1)[1],
            gpu=gpu,
        )
        report["reference_kind"] = sorted(set(report["holdout_mask_sources"].values()))
        report["nominal_dimensions_wlh_m"] = meta["dimensions_wlh_m"]
        report["visible_geometry"] = meta["visible_geometry"]
        report["coordinate_system"] = meta["coordinate_system"]
        report["orbit"] = orbit(direct, meta, device, stage)
        placement = check_placement(direct, meta, device)
        report["placement_status"] = placement["status"]
        report["placement_passed"] = placement["passed"]
        write_json(stage / "placement.json", placement)
        write_json(stage / "metrics.json", report)
        for name in (
            "comparison.jpg",
            "four_views.jpg",
            "orbit.mp4",
            "placement.json",
            "metrics.json",
        ):
            (stage / name).replace(out / name)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path)
    parser.add_argument("--gpu", type=int, required=True)
    args = parser.parse_args()
    report = evaluate(args.case.resolve(), args.gpu)
    print(
        json.dumps(
            {
                "held_out": report["all_frames_pass"],
                "placement": report["placement_status"],
            }
        )
    )
    return int(
        not report["all_frames_pass"]["direct"] or report["placement_passed"] is False
    )


if __name__ == "__main__":
    raise SystemExit(main())
