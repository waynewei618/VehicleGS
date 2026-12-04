"""从一个 3DRealCar 采集直接重建车辆，结果写到独立的工作目录。"""

import argparse
from pathlib import Path

import roadscenegs


def main():
    from .train import RECIPES, train

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", help="来源采集键，格式为 分卷/完整采集目录")
    parser.add_argument("--output", type=Path, required=True, help="本车空工作目录")
    parser.add_argument(
        "--dataset", type=Path, default=Path("/mnt/data-seagate/3DRealCar_Dataset")
    )
    parser.add_argument(
        "--front-frame", required=True, help="人工确认车头且有部件标注的训练帧号"
    )
    parser.add_argument(
        "--holdout", nargs="+", required=True, help="带人工前景标注的独立验收帧号"
    )
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument(
        "--recipe",
        choices=RECIPES,
        default="baseline",
        help="训练目标及训练侧几何处理方式",
    )
    parser.add_argument(
        "--budget", type=int, help="同点数对照实验的预算；省略时按车身尺寸计算"
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path(roadscenegs.__file__).resolve().parent.parent
        / "local_assets/semantics/Mask2Former-Swin-L-Mapillary",
    )
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("请为新重建指定空工作目录")
    if len(args.holdout) != len(set(args.holdout)) or args.front_frame in args.holdout:
        parser.error("留出帧须唯一，且与车头训练帧分开")
    if args.budget is not None and not 1000 <= args.budget <= 100000:
        parser.error("点数预算应在 1000 至 100000 之间")
    from .data import prepare_capture

    prepared = args.output / "prepared"
    prepare_capture(
        args.dataset,
        args.capture,
        prepared,
        anchor=args.front_frame,
        holdout=tuple(args.holdout),
        model_dir=args.model_dir,
        gpu=args.gpu,
    )
    train(
        prepared, args.output / "direct", f"cuda:{args.gpu}", args.budget, args.recipe
    )


if __name__ == "__main__":
    main()
