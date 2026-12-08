"""用独立实拍复核一轮候选，或采用已完成复核的权重。"""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from ..workspace import (
    MODEL,
    REVIEW,
    adopt,
    digest,
    read,
    round_car,
    round_input,
    vehicle_lock,
    update_index,
    write_json,
)
from . import evaluate_capture


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("round", type=Path, help="训练返回的待复核轮次目录")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--gpu", type=int, help="实拍验收使用的 GPU")
    action.add_argument("--adopt", action="store_true", help="采用已复核的本轮权重")
    args = parser.parse_args()
    run = args.round.resolve()
    if args.adopt:
        print(adopt(run))
        return
    car = round_car(run)
    with vehicle_lock(car):
        prepared = round_input(car, run)
        key = read(prepared / "capture.json")["capture_key"]
        if read(car / "车辆.json")["capture_key"] != key:
            raise ValueError("候选与车目录的采集身份不符")
        with TemporaryDirectory(prefix=".验收-", dir=run) as temp:
            staged = Path(temp)
            result = evaluate_capture(
                prepared, run / MODEL, staged, asset_id=key.split("/")[1], gpu=args.gpu
            )
            if read(prepared / "capture.json").get("foreground_method"):
                from .candidate import holdout_review, mask_evidence, write_page

                masks = mask_evidence(car, run, prepared)
                held = holdout_review(car, run, prepared, result, args.gpu)
                write_page(run, masks, held)
            result["models"]["direct"] = "../" + MODEL + "/gs.pth"
            result["checkpoint_sha256"] = digest(run / MODEL / "gs.pth")
            write_json(staged / "metrics.json", result)
            destination = run / REVIEW
            destination.mkdir(exist_ok=True)
            # Write the evidence first, then publish the bound metrics as the completion record.
            for path in sorted(
                staged.iterdir(), key=lambda p: p.name == "metrics.json"
            ):
                path.replace(destination / path.name)
    update_index(car.parent)
    print(destination / "metrics.json")


if __name__ == "__main__":
    main()
