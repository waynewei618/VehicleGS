"""用 RoadSceneGS 加载并放置紧凑资产，检查非单位变换下的投影与球谐颜色。"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from gsplat.rendering import rasterization
from scipy.spatial.transform import Rotation

from roadscenegs.train.scene.assets import CATALOG, native_parameters, place_asset
from roadscenegs.train.scene.render import asset_layers, blend
from roadscenegs.train.source import Scene
from vehiclegs.assets import camera, library_file, model_inputs
from vehiclegs.library import write_json


@torch.inference_mode()
def check_placement(directory, metadata, device):
    if metadata["family"] not in {"car", "truck", "bus", "two_wheels"}:
        return dict(
            status="unsupported",
            family=metadata["family"],
            capture_key=metadata["capture_key"],
            passed=None,
            reason="RoadSceneGS has no matching vehicle semantic family",
        )
    # The ME loader resolves paths relative to its published catalog. Give it a
    # relative reference to the standalone candidate without publishing a row.
    checkpoint = library_file(directory, metadata["checkpoint"])
    row = dict(metadata, checkpoint=os.path.relpath(checkpoint, CATALOG.parent))
    source = Scene(path=directory / "asset.json", document={}, roots={})
    params, step = native_parameters(source, row, device)
    native, object_from_native, dimensions = model_inputs(directory, metadata, device)

    scale = 1.18
    turn = Rotation.from_euler("zy", [37, 8], degrees=True).as_matrix()
    translation = np.array([2.3, -1.7, 0.45])
    transform = np.eye(4)
    transform[:3, :3] = scale * turn
    transform[:3, 3] = translation
    placed = place_asset(params, transform @ object_from_native, scale, row["family"])

    tensor = params["xyz"].new_tensor
    shape = 320
    intrinsic = tensor([[340, 0, 160], [0, 340, 160], [0, 0, 1]])
    scores = []
    for angle in (25, 145, 265):
        view = camera(angle, 12, np.linalg.norm(dimensions) * 1.25)
        original, original_alpha, _ = rasterization(
            **native,
            viewmats=tensor(view @ object_from_native)[None],
            Ks=intrinsic[None],
            width=shape,
            height=shape,
        )
        scene_view = np.eye(4)
        scene_view[:3, :3] = view[:3, :3] @ turn.T
        scene_view[:3, 3] = scale * view[:3, 3] - scene_view[:3, :3] @ translation
        matrix = tensor(scene_view)
        layers, colors = asset_layers(
            {"vehicle": placed},
            {"vehicle": tensor(np.eye(4))},
            matrix,
            torch.linalg.inv(matrix),
            intrinsic,
            shape,
            shape,
            color=True,
        )
        if not layers:
            raise ValueError("Placed asset is invisible to the ME renderer")
        rendered, alpha, _ = blend(layers, colors, shape, shape, False)
        ref_mask, mask = original_alpha[0, ..., 0] >= 0.5, alpha >= 0.5
        union = ref_mask | mask
        if int(union.sum()) < 100:
            raise ValueError("Expected a visible vehicle at the verification camera")
        iou = float((ref_mask & mask).sum() / union.sum())
        mae = float((original[0] - rendered).abs()[union].mean())
        scores.append(dict(azimuth_deg=angle, silhouette_iou=iou, rgb_mae=mae))
    return dict(
        status="checked",
        family=metadata["family"],
        capture_key=metadata["capture_key"],
        checkpoint=metadata["checkpoint"],
        saved_step=step,
        gaussians=row["gaussians"],
        object_transform=transform.tolist(),
        views=scores,
        passed=all(
            s["silhouette_iou"] >= 0.99 and s["rgb_mae"] <= 1 / 255 for s in scores
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("asset", type=Path, help="含 asset.json 和 gs.pth 的输出目录")
    parser.add_argument("--gpu", type=int, required=True)
    args = parser.parse_args()
    device = torch.device("cuda", args.gpu)
    torch.cuda.set_device(device)
    folder = args.asset.resolve()
    result = check_placement(
        folder, json.loads((folder / "asset.json").read_text()), device
    )
    write_json(folder / "placement.json", result)
    print(json.dumps(result, ensure_ascii=False))
    return int(result["passed"] is False)


if __name__ == "__main__":
    raise SystemExit(main())
