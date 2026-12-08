"""从一个 3DRealCar 采集直接重建车辆，结果写到独立的工作目录。"""

import argparse
from pathlib import Path

import roadscenegs


def main():
    from ..workspace import DEFAULT_ROOT
    from .train import RECIPES, train_candidate

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", help="来源采集键，格式为 分卷/完整采集目录")
    parser.add_argument(
        "--output-root", type=Path, default=DEFAULT_ROOT, help="逐车工作根目录"
    )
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
    if len(args.holdout) != len(set(args.holdout)) or args.front_frame in args.holdout:
        parser.error("留出帧须唯一，且与车头训练帧分开")
    if args.budget is not None and not 1000 <= args.budget <= 100000:
        parser.error("点数预算应在 1000 至 100000 之间")
    from .data import prepare_vehicle

    prepared = prepare_vehicle(
        args.output_root,
        args.dataset,
        args.capture,
        anchor=args.front_frame,
        holdout=args.holdout,
        model_dir=args.model_dir,
        gpu=args.gpu,
    )
    run = train_candidate(prepared, f"cuda:{args.gpu}", args.budget, args.recipe)
    print(run)


if __name__ == "__main__":
    main()
