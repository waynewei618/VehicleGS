"""Prepare training and held-out RGB-D views from a fixed, coloured two-wheeler mesh."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import open3d as o3d

from ..assets import camera
from .data import raster_intrinsic


def build_ray_scene(meshes, transform):
    rays = o3d.t.geometry.RaycastingScene(nthreads=8)
    parts = []
    for name, mesh in meshes.items():
        mesh.apply_transform(transform)
        vertices = np.ascontiguousarray(mesh.vertices, dtype=np.float32)
        faces = np.ascontiguousarray(mesh.faces, dtype=np.uint32)
        idx = rays.add_triangles(o3d.core.Tensor(vertices), o3d.core.Tensor(faces))
        if idx != len(parts):
            raise RuntimeError("Unexpected raycasting geometry ID")
        visual = mesh.visual
        mat = visual.material
        base_factor = mat.baseColorFactor
        factor = np.ones(3) if base_factor is None else base_factor[:3] / 255
        parts.append(
            dict(
                name=name,
                faces=faces,
                normals=np.asarray(mesh.vertex_normals),
                factor=factor,
                vertex_color=visual.vertex_attributes.get("color"),
                uv=visual.uv,
                image=np.asarray(mat.baseColorTexture.convert("RGB"))
                if mat.baseColorTexture is not None
                else None,
            )
        )
    return rays, parts


def shade(part, triangle_ids, barycentric):
    index = part["faces"][triangle_ids]

    def interpolate(attr):
        return np.einsum("nk,nkc->nc", barycentric, attr[index])

    normal = interpolate(part["normals"])
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-8)
    sun = np.array([-0.46, 0.35, 0.816])
    # Fixed neutral studio lighting in object coordinates. Texture RGB is sRGB,
    # whereas glTF vertex COLOR_0 and baseColorFactor are linear light.
    light = 0.72 + 0.28 * np.maximum(normal @ sun, 0)
    color = np.broadcast_to(part["factor"], (len(index), 3)).copy()
    if part["vertex_color"] is not None:
        color *= interpolate(part["vertex_color"])[:, :3]
    if part["image"] is not None:
        uv = interpolate(part["uv"])
        im = part["image"]
        # Trimesh flips glTF V coordinates on load. Texel centers are half-integers.
        pix = (uv * [1, -1] + [0, 1]) * [im.shape[1], im.shape[0]] - 0.5
        base = np.floor(pix).astype(int)
        x, y = (pix - base).T
        sample = np.zeros((len(pix), 3))
        for dx, dy, w in (
            (0, 0, (1 - x) * (1 - y)),
            (1, 0, x * (1 - y)),
            (0, 1, (1 - x) * y),
            (1, 1, x * y),
        ):
            sample += (
                w[:, None]
                * im[(base[:, 1] + dy) % im.shape[0], (base[:, 0] + dx) % im.shape[1]]
            )
        s = sample / 255
        color *= np.where(s < 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4)
    color = np.clip(color * light[:, None], 0, 1)
    srgb = np.where(
        color <= 0.0031308, 12.92 * color, 1.055 * color ** (1 / 2.4) - 0.055
    )
    return np.uint8(np.round(255 * srgb))


def render_capture(
    case,
    rays,
    parts,
    provenance,
    *,
    capture_key,
    body_group,
    camera_radius,
    thin_part_ids=(),
):
    if (case / "prepared").exists():
        raise FileExistsError(f"Prepared capture already exists: {case / 'prepared'}")
    train = [
        (az, el) for el, start in ((4, 0), (24, 7)) for az in range(start, 360, 15)
    ]
    holdout = [
        (12, 10),
        (58, 14),
        (96, 10),
        (146, 13),
        (195, 11),
        (242, 14),
        (280, 12),
        (324, 11),
    ]
    side, factor = 512, 2
    f, c = 755.0, (side - 1) / 2
    k = np.array([[f, 0, c], [0, f, c], [0, 0, 1]], dtype=np.float32)
    coord = (np.arange(side * factor, dtype=np.float32) + 0.5) / factor - 0.5
    xx, yy = np.meshgrid((coord - c) / f, (coord - c) / f)
    local = np.stack([xx, yy, np.ones_like(xx)], axis=-1)
    rng = np.random.default_rng(20261203)
    clouds, colors, parts_observed = [], [], []
    meta = dict(
        **provenance,
        capture_key=capture_key,
        family="two_wheels",
        body_group=body_group,
        paired_rgbd_count=len(train) + len(holdout),
        train=[],
        holdout=[],
        split_excluded_neighbors=[],
    )
    with TemporaryDirectory(prefix=".mesh-", dir=case) as staging:
        output = Path(staging) / "prepared"
        (output / "views").mkdir(parents=True)
        for split, angles in (("train", train), ("holdout", holdout)):
            for az, el in angles:
                pose = np.linalg.inv(camera(az, el, camera_radius)).astype(np.float32)
                origin = pose[:3, 3]
                direction = local @ pose[:3, :3].T
                ray_data = np.concatenate(
                    [np.broadcast_to(origin, direction.shape), direction], axis=2
                )
                hit = rays.cast_rays(o3d.core.Tensor(ray_data), nthreads=8)
                depth = hit["t_hit"].numpy()
                ids = hit["geometry_ids"].numpy()
                tri = hit["primitive_ids"].numpy()
                uv = hit["primitive_uvs"].numpy()
                mask = np.isfinite(depth)
                rgb = np.zeros((*mask.shape, 3), np.uint8)
                for part_id in np.unique(ids[mask]):
                    select = ids == part_id
                    weights = uv[select]
                    bary = np.column_stack([1 - weights.sum(axis=1), weights])
                    rgb[select] = shade(parts[part_id], tri[select], bary)
                if split == "train":
                    coords = np.argwhere(mask)
                    pick = coords[
                        rng.choice(len(coords), min(6500, len(coords)), replace=False)
                    ]
                    sy, sx = pick.T
                    clouds.append(origin + direction[sy, sx] * depth[sy, sx, None])
                    colors.append(rgb[sy, sx])
                    parts_observed.append(ids[sy, sx])
                # Store the nearest valid subpixel depth. Black outside pixels contribute
                # their coverage to color, preserving antialiased spokes and wheel holes.
                rgb = cv2.resize(rgb, (side, side), interpolation=cv2.INTER_AREA)
                mask = mask.reshape(side, factor, side, factor).mean(axis=(1, 3)) >= 0.5
                depth = np.where(
                    mask, depth.reshape(side, factor, side, factor).min(axis=(1, 3)), 0
                )
                if (
                    mask[0].any()
                    or mask[-1].any()
                    or mask[:, 0].any()
                    or mask[:, -1].any()
                ):
                    raise ValueError("Source silhouette crosses the frame")
                frame = f"{split}_{az:03d}_{el:+03d}"
                np.savez_compressed(
                    output / "views" / (frame + ".npz"),
                    rgb=rgb,
                    mask=mask,
                    depth_m=depth,
                    intrinsic=raster_intrinsic(k),
                    camera_to_asset=pose,
                )
                meta[split].append(
                    dict(
                        frame_id=frame,
                        mask_source="source_mesh_silhouette",
                        azimuth_deg=az,
                        elevation_deg=el,
                        foreground_px=int(mask.sum()),
                    )
                )
        xyz, rgb, ids = map(np.concatenate, (clouds, colors, parts_observed))
        # Shared voxels keep repeated sight lines from concentrating seeds in the same
        # patches. Thin structures receive a reserved share of initial Gaussians.
        order = rng.permutation(len(xyz))
        _, first = np.unique(
            np.floor(xyz[order] / 0.0025).astype(np.int32), axis=0, return_index=True
        )
        selected = order[first]
        if thin_part_ids:
            thin = np.isin(ids[selected], thin_part_ids)
            n_thin = min(10500, int(thin.sum()))
            seeds = np.r_[
                rng.choice(selected[thin], n_thin, replace=False),
                rng.choice(selected[~thin], 30000 - n_thin, replace=False),
            ]
        else:
            seeds = rng.choice(selected, 30000, replace=False)
        np.savez_compressed(output / "points.npz", xyz=xyz[seeds], colors=rgb[seeds])
        meta.update(
            points=len(seeds),
            initialization="Training-view subpixel RGB-D backprojection",
        )
        (output / "capture.json").write_text(json.dumps(meta, indent=2) + "\n")
        (case / "source" / "attribution.json").write_text(
            json.dumps(provenance, indent=2) + "\n"
        )
        output.rename(case / "prepared")
    return meta
