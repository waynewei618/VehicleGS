"""用独立实拍留出评价直训模型，有同车参考时并列比较原始及压缩权重。"""

import argparse
import json
from pathlib import Path

from . import evaluate_capture


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "case", type=Path, help="工作根下含 prepared/ 和 direct/ 的单车目录"
    )
    parser.add_argument("--gpu", type=int, required=True)
    args = parser.parse_args()
    root = args.case.resolve()
    result = evaluate_capture(
        root / "prepared",
        root / "direct",
        root / "evaluation",
        asset_id=root.name,
        gpu=args.gpu,
    )
    print(json.dumps(result["all_frames_pass"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
