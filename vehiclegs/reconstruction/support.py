"""Place low-contribution Gaussians on training surfaces missed by the current opacity."""

import cv2
import numpy as np
import torch
from gsplat.rendering import rasterization
from torch.nn import functional as F

from .data import silhouette_envelope


def surface_visibility(xyz, measured, pose, intrinsic, mask, depth):
    """Return visible surface samples supported by this camera's foreground and depth."""
    h, w = mask.shape
    camera = (xyz - pose[:3, 3]) @ pose[:3, :3]
    z = camera[:, 2]
    projected = camera @ intrinsic.T
    # gsplat places pixel centres at half-integer coordinates.
    xy = np.floor(projected[:, :2] / np.maximum(z[:, None], 0.01)).astype(np.int32)
    x, y = xy.T
    ids = np.flatnonzero((z > 0.05) & (x >= 0) & (x < w) & (y >= 0) & (y < h))
    x, y = x[ids], y[ids]
    nearest = np.full(h * w, np.inf, np.float32)
    np.minimum.at(nearest, y * w + x, z[ids])
    observed = depth[y, x]
    surface = z[ids] <= nearest[y * w + x] + 0.065
    agrees = (observed > 0) & (abs(observed - z[ids]) < 0.075)
    # A depth hole can be supported by the multiview silhouette shell. A nearer
    # measured occluder always vetoes it. Restrict shell samples to the front surface.
    hole = (observed == 0) | ((~measured[ids]) & (observed > z[ids] + 0.075))
    keep = mask[y, x] & ((agrees & (measured[ids] | surface)) | (surface & hole))
    return ids[keep], y[keep] * w + x[keep]


class ResidualSupport:
    def __init__(self, capture, device):
        views = capture.views
        half = capture.dimensions_wlh_m / 2
        surface = capture.xyz[:: max(1, len(capture.xyz) // 150000)]
        shell = silhouette_envelope(np.eye(3), np.stack([-half, half]), views)
        if shell is None:
            shell = np.empty((0, 3))
        xyz = np.vstack((surface, shell)).astype(np.float32)
        measured = np.arange(len(xyz)) < len(surface)
        valid = np.all(abs(xyz) <= half + [0.065, 0.065, 0.04], axis=1)
        xyz, measured = xyz[valid], measured[valid]
        # A metric cell contributes at most one replacement, with measured support
        # taking precedence over the conservative silhouette envelope.
        cells = np.floor(xyz / 0.022).astype(np.int32)
        _, keep = np.unique(cells, axis=0, return_index=True)
        xyz, measured = xyz[keep], measured[keep]
        self.xyz = torch.as_tensor(xyz, device=device)
        self.measured = torch.as_tensor(measured, device=device)
        self.generator = torch.Generator(device=device).manual_seed(20261203)
        self.history = []
        self.cameras = []
        centres = np.stack([v.camera_to_asset[:3, 3] for v in views])
        angles = np.arctan2(centres[:, 0], centres[:, 1])
        selected = {
            int(np.argmin(abs(np.angle(np.exp(1j * (angles - target))))))
            for target in np.linspace(-np.pi, np.pi, 20, endpoint=False)
        }
        selected.update(
            i
            for i, v in enumerate(views)
            if v.mask_source in {"official_parts", "supplementary_silhouette"}
        )
        for i in sorted(selected):
            v = views[i]
            height, width = v.mask.shape
            size = (width // 2, height // 2)
            k = v.intrinsic.copy()
            k[:2] *= np.asarray(size)[:, None] / [[width], [height]]
            mask = cv2.resize(
                v.mask.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST
            ).astype(bool)
            depth = cv2.resize(v.depth_m, size, interpolation=cv2.INTER_NEAREST)
            ids, pixels = surface_visibility(
                xyz, measured, v.camera_to_asset, k, mask, depth
            )
            rgb = cv2.resize(v.rgb, size, interpolation=cv2.INTER_AREA).reshape(-1, 3)

            def tensor(arr):
                return torch.as_tensor(arr, device=device)

            self.cameras.append(
                (
                    tensor(ids),
                    tensor(pixels.astype(np.int64)),
                    tensor(rgb[pixels]).float() / 255,
                    tensor(np.linalg.inv(v.camera_to_asset).astype(np.float32))[None],
                    tensor(k.astype(np.float32))[None],
                    size,
                )
            )

    @torch.no_grad()
    def refresh(self, params, optimizer, priority):
        score = torch.zeros_like(self.xyz[:, 0])
        evidence = torch.zeros_like(score)
        colours = torch.zeros_like(self.xyz)
        for ids, pixels, reference, pose, k, (w, h) in self.cameras:
            rgb, alpha, _ = rasterization(
                means=params["xyz"],
                quats=F.normalize(params["quat"], dim=1),
                scales=params["scale"].exp(),
                opacities=params["alpha"].sigmoid(),
                colors=torch.cat((params["dc"], params["sh"]), dim=1),
                sh_degree=3,
                packed=False,
                viewmats=pose,
                Ks=k,
                width=w,
                height=h,
                near_plane=0.05,
                far_plane=100.0,
            )
            opacity = alpha.reshape(-1)[pixels]
            error = (rgb.reshape(-1, 3)[pixels] - reference).square().mean(1)
            weight = (0.90 - opacity).clamp_min(0) * (0.1 + error)
            score[ids] += weight
            evidence[ids] += (opacity < 0.85).float()
            colours[ids] += reference * weight[:, None]
        # Require undercoverage from two cameras. The same rule applies to
        # measurements and to inferred surfaces where training depth is unavailable.
        weights = torch.where(evidence >= 2, score, 0)
        count = min(len(priority) // 40, int(torch.count_nonzero(weights)))
        self.history.append({"replaced": count, "measured": 0})
        if not count:
            return
        src = torch.multinomial(
            weights, count, replacement=False, generator=self.generator
        )
        alpha = params["alpha"].sigmoid()
        dst = torch.topk(priority * alpha, count, largest=False).indices
        params["xyz"][dst] = self.xyz[src]
        params["dc"][dst, 0] = (
            colours[src] / score[src, None] - 0.5
        ) / 0.28209479177387814
        params["sh"][dst] = 0
        params["scale"][dst] = torch.where(self.measured[src], 0.019, 0.030).log()[
            :, None
        ]
        params["quat"][dst] = 0
        params["quat"][dst, 0] = 1
        params["alpha"][dst] = -0.4
        for param in params.values():
            for key in ("exp_avg", "exp_avg_sq"):
                optimizer.state[param][key][dst] = 0
        priority[dst] = priority.mean()
        self.history[-1]["measured"] = int(self.measured[src].sum())
