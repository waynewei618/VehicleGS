import argparse
import fcntl
import json
from collections import Counter
from pathlib import Path

from .library import Library
from .workflow import inventory, run


def main():
    parser = argparse.ArgumentParser(description="3DRealCar 车辆资产建库")
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build", help="每次采集分别训练、实拍验收并发布紧凑资产")
    build.add_argument("--dataset", type=Path, default=Path("/mnt/data-seagate/3DRealCar_Dataset"))
    build.add_argument("--library", type=Path, default=Path("/data/vehicle_assets"))
    build.add_argument("--gpus", type=int, nargs="+", required=True, help="一张或两张空闲 GPU")
    build.add_argument("--capture", action="append", default=[], help="可重复的 分卷/完整采集目录，默认遍历全库")
    for command, help_text in [
        ("seed", "登记压缩库，生成已有资产特征"),
        ("inventory", "预先分类全部采集"),
        ("run", "逐车判重，登记复用或调用构建程序"),
    ]:
        sub = commands.add_parser(command, help=help_text)
        sub.add_argument("--library", type=Path, default=Path("/data/vehicle_assets"))
        sub.add_argument("--gpu", type=int, required=True, help="当前容器内的 GPU 编号")
        if command != "seed":
            sub.add_argument("--dataset", type=Path, default=Path("/mnt/data-seagate/3DRealCar_Dataset"))
        if command == "run":
            sub.add_argument(
                "--capture", action="append", default=[], help="仅处理这个 分卷/完整目录，可重复"
            )
            sub.add_argument(
                "--builder", help="单车构建命令，末尾将传入请求 JSON 和输出目录。省略时登记待构建项"
            )
    args = parser.parse_args()
    if args.command == "build":
        from .build import run_build

        counts = run_build(args.library, args.dataset, args.capture, args.gpus)
        print(json.dumps(counts, ensure_ascii=False))
        return int(bool(counts.get("failed")))
    directory = args.library.resolve() / "dedup"
    directory.mkdir(exist_ok=True)
    with (directory / "writer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        library = Library(args.library, f"cuda:{args.gpu}")
        if args.command == "seed":
            summary = {"representatives": len(library.representatives)}
        elif args.command == "inventory":
            rows = inventory(library, args.dataset.resolve())["captures"]
            summary = dict(
                captures=len(rows),
                known=sum("seed_asset_id" in r for r in rows.values()),
                groups=dict(Counter(r["body_group"] or "unclassified" for r in rows.values())),
            )
        else:
            summary = run(library, args.dataset.resolve(), args.capture, args.builder)
        print(json.dumps(summary, ensure_ascii=False))
        return int(bool(summary.get("failed")))


if __name__ == "__main__":
    raise SystemExit(main())
