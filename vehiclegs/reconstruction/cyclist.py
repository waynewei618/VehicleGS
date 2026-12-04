"""Render the attributed racing cyclist scan-style RGB-D views in ME coordinates."""

import argparse
from pathlib import Path

import numpy as np
import trimesh

from .mesh_capture import build_ray_scene, render_capture


UID = "f97acacd76be484dbf0243d82f6a1c44"
SOURCE = (
    "https://sketchfab.com/3d-models/cyclist-racing-position-free-3d-printable-" + UID
)
ARCHIVE = f"https://huggingface.co/datasets/allenai/objaverse/resolve/main/glbs/000-122/{UID}.glb"
BASE = "Cyclist_1020_rider_dec_Cyclist_1020_rider_dec_0"
WHEEL_DIAMETER_M = 0.68


def scene_geometry(path):
    scene = trimesh.load_scene(path, process=False)
    if BASE not in scene.graph.nodes_geometry:
        raise ValueError("Expected the separate cobblestone plinth")
    meshes = {}
    for node in scene.graph.nodes_geometry:
        if node == BASE:
            continue
        transform, geometry = scene.graph[node]
        # TextureVisuals.copy() drops glTF COLOR_0 on this trimesh version.
        # Each mesh in this fixed source is referenced by exactly one node.
        mesh = scene.geometry[geometry]
        mesh.apply_transform(transform)
        meshes[node] = mesh
    tires = meshes["Tyres_Tyres_0"]
    diameter = np.ptp(tires.vertices[:, 1])
    bounds = np.array([m.bounds for m in meshes.values()])
    low, high = bounds[:, 0].min(axis=0), bounds[:, 1].max(axis=0)
    # Original axes are X forward, Y up, Z across. ME is right, forward, up.
    scale = WHEEL_DIAMETER_M / diameter
    transform = np.eye(4)
    transform[:3, :3] = scale * np.eye(3)[[2, 0, 1]]
    transform[:3, 3] = -transform[:3, :3] @ ((low + high) / 2)
    rays, parts = build_ray_scene(meshes, transform)
    return rays, parts, (high - low)[[2, 0, 1]] * scale, transform, float(diameter)


def prepare(case):
    if (case / "prepared").exists():
        raise FileExistsError(f"Prepared capture already exists: {case / 'prepared'}")
    mesh_file = case / "source" / "andy_woodhead_racing_cyclist.glb"
    rays, parts, dims, transform, wheel_diameter = scene_geometry(mesh_file)
    provenance = dict(
        source_dataset="Objaverse 1.0 / Sketchfab",
        source_id=UID,
        source_url=SOURCE,
        asset_download_url=ARCHIVE,
        author="Andy Woodhead",
        license="CC BY 4.0",
        license_url="https://creativecommons.org/licenses/by/4.0/",
        source_file=str(mesh_file.relative_to(case)),
        source_type="artist-authored textured mesh",
        modifications="Removed cobblestone plinth, reoriented and uniformly scaled, rendered posed RGB-D.",
        excluded_node=BASE,
        scale_source="assumed nominal outer road-wheel diameter",
        wheel_diameter_model_units=wheel_diameter,
        assumed_wheel_diameter_m=WHEEL_DIAMETER_M,
        asset_from_source=transform.tolist(),
        dimensions_wlh_m=dims.tolist(),
        coordinate_system="metres; bounding-box center; X across, +Y forward, +Z upward",
        camera_model="OpenCV camera axes, stored intrinsics use half-integer pixel centres, camera-axis Z in metres",
        pixel_center_offset=0.5,
        reference="Source mesh renderings under fixed neutral studio lighting; synthetic depth.",
    )
    thin_parts = [
        i
        for i, part in enumerate(parts)
        if part["name"].startswith(
            ("Spokes", "Frame", "Rims", "Tyres", "Chain", "Handlebars", "Saddle")
        )
    ]
    return render_capture(
        case,
        rays,
        parts,
        provenance,
        capture_key="objaverse/" + UID,
        body_group="cyclist",
        camera_radius=3.65,
        thin_part_ids=thin_parts,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path)
    result = prepare(parser.parse_args().case)
    print(
        result["dimensions_wlh_m"],
        len(result["train"]),
        len(result["holdout"]),
        flush=True,
    )
