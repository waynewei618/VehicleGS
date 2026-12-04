"""Prepare novusod's static road motorcycle and helmeted rider as one metric asset."""

import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
import trimesh

from .mesh_capture import build_ray_scene, render_capture


UID = "f1a7290f39a44a7caa51ec87ac92cf86"
REVISION = "556637099bf4fa79ea7b239d0d9c328b8a2e9ac8"
FRONT_WHEEL = "Object_8"
REAR_WHEEL = "Object_10"


def prepare(case):
    if (case / "prepared").exists():
        raise FileExistsError(f"Prepared capture already exists: {case / 'prepared'}")
    mesh_file = case / "source" / "novusod_low_poly_male_biker.glb"
    scene = trimesh.load_scene(mesh_file, process=False)
    meshes = {}
    # The four source nodes have independent geometries and authored UVs.
    for name in scene.graph.nodes_geometry:
        world, geometry = scene.graph[name]
        mesh = scene.geometry[geometry]
        mesh.apply_transform(world)
        meshes[name] = mesh
    if set(meshes) != {"Object_4", "Object_6", FRONT_WHEEL, REAR_WHEEL}:
        raise ValueError("Expected the rider, motorcycle frame and two wheel nodes")
    if any(m.visual.material.baseColorTexture is None for m in meshes.values()):
        raise ValueError("Missing an embedded rider or motorcycle texture")
    front, rear = (
        np.asarray(meshes[name].vertices) for name in (FRONT_WHEEL, REAR_WHEEL)
    )

    def up_vector(pitch):
        return np.array([0.0, np.cos(pitch), -np.sin(pitch)])

    def contact_difference(pitch):
        up = up_vector(pitch)
        return (front @ up).min() - (rear @ up).min()

    # The headlights and front fork face source +Z. Rotate rigidly until both
    # tyre minima share a support plane, preserving their diameters and wheelbase.
    pitch = brentq(contact_difference, -np.deg2rad(5), np.deg2rad(5))
    axes = np.array([[-1, 0, 0], [0, np.sin(pitch), np.cos(pitch)], up_vector(pitch)])
    vertices = np.concatenate([np.asarray(mesh.vertices) for mesh in meshes.values()])
    aligned = vertices @ axes.T
    low, high = aligned.min(0), aligned.max(0)
    transform = np.eye(4)
    transform[:3, :3] = axes
    transform[:3, 3] = -(high + low) / 2
    wheels = (front @ axes.T, rear @ axes.T)
    centers = [(w.max(0) + w.min(0)) / 2 for w in wheels]
    floor_gaps = [float(w[:, 2].min() - low[2]) for w in wheels]
    if max(np.abs(floor_gaps)) > 0.001:
        raise ValueError("A tyre is off the object's support plane")
    provenance = dict(
        source_dataset="Objaverse 1.0 / Sketchfab",
        source_id=UID,
        title="Low Poly Male Biker",
        author="novusod",
        source_url=f"https://sketchfab.com/3d-models/low-poly-male-biker-{UID}",
        asset_download_url=f"https://huggingface.co/datasets/allenai/objaverse/resolve/{REVISION}/glbs/000-131/{UID}.glb",
        source_file=str(mesh_file.relative_to(case)),
        license="CC BY 4.0",
        license_url="https://creativecommons.org/licenses/by/4.0/",
        source_type="Artist-authored textured polygon mesh, fixed riding pose",
        modifications="Retained all four mesh nodes and the original base-colour textures. Rigidly levelled the tyres, recentered the mesh and rendered RGB-D for Gaussian fitting.",
        scale_source="Native glTF metres, uniform scale 1; physical dimensions have not been independently measured",
        dimensions_wlh_m=(high - low).tolist(),
        asset_from_source=transform.tolist(),
        tyre_nodes_front_rear=[FRONT_WHEEL, REAR_WHEEL],
        tyre_vertical_diameters_m=[float(np.ptp(w[:, 2])) for w in wheels],
        wheelbase_m=float(np.linalg.norm(centers[0] - centers[1])),
        levelling_pitch_deg=float(np.rad2deg(pitch)),
        tyre_ground_gaps_m=floor_gaps,
        coordinate_system="metres; bounding-box center; X across, +Y forward, +Z upward",
        camera_model="OpenCV camera axes, stored intrinsics use half-integer pixel centres, camera-axis Z in metres",
        pixel_center_offset=0.5,
        reference="Source mesh RGB-D with fixed neutral studio lighting; synthetic held-out views",
    )
    rays, parts = build_ray_scene(meshes, transform)
    return render_capture(
        case,
        rays,
        parts,
        provenance,
        capture_key="objaverse/" + UID,
        body_group="motorcycle",
        camera_radius=4.6,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path)
    result = prepare(parser.parse_args().case)
    print(result["dimensions_wlh_m"], len(result["train"]), len(result["holdout"]))
