"""Select one RGB-D target, training anchors and isolated verification views offline."""

import json
from pathlib import Path
from subprocess import CalledProcessError
from zipfile import ZipFile

import cv2
import numpy as np
from PIL import Image

from ..captures import body_axes, segment_index
from ..inventory import SEGMENTS
from ..library import write_json
from .data import (
    VehicleSegmenter,
    annotated_mask,
    choose_component,
    observation,
    paired_frames,
    points_in_world,
    training_raster_alignment,
)
from .foreground import observed_surface, predictor_path, prompt_points, reproject


def unregistered_rasters(raw, prefix, ids):
    """Identify frames whose depth grid cannot be scaled onto the encoded photograph."""
    excluded = {}
    for f in ids:
        with raw.open(prefix + f"frame_{f}.jpg") as src, Image.open(src) as image:
            w, h = image.size
        with raw.open(prefix + f"depth_{f}.png") as src, Image.open(src) as image:
            dw, dh = image.size
        if abs(h * dw / w - dh) > 1:
            excluded[f] = dict(rgb_wh=[w, h], depth_wh=[dw, dh])
    return excluded


def family_for(group):
    if group in {
        "sedan",
        "hatchback",
        "wagon",
        "coupe",
        "convertible",
        "suv",
        "mpv",
        "van",
    }:
        return "car"
    if group in {"truck", "pickup", "garbage_truck"}:
        return "truck"
    return "bus" if group == "bus" else None


def appearance(rgb, mask):
    """Symmetric spatial layout of the masked face, shared by training and inference."""
    y, x = np.nonzero(mask)
    crop = rgb[y.min() : y.max() + 1, x.min() : x.max() + 1].copy()
    crop[~mask[y.min() : y.max() + 1, x.min() : x.max() + 1]] = 90
    small = (
        cv2.resize(crop, (64, 40), interpolation=cv2.INTER_AREA).astype(np.float32)
        / 255
    )
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    red = np.maximum(small[:, :, 0] - np.maximum(small[:, :, 1], small[:, :, 2]), 0)
    edges = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    channels = [gray - np.mean(gray), red * 3, edges]
    layout = np.stack(
        [cv2.resize(x, (12, 8), interpolation=cv2.INTER_AREA) for x in channels]
    )
    vector = ((layout + layout[:, :, ::-1]) * 0.5).ravel()
    return vector / max(1e-6, np.linalg.norm(vector))


def heading_reference(reviewed):
    """Fit front-minus-rear appearance using approved training views, one vote per vehicle."""
    examples = {}
    for item in reviewed.values():
        prepared = Path(item["prepared"])
        meta = json.loads((prepared / "capture.json").read_text())
        sides = {1: [], -1: []}
        for row in meta["train"]:
            path = prepared / "views" / (row["frame_id"] + ".npz")
            with np.load(path, allow_pickle=False) as v:
                origin = v["camera_to_asset"][:2, 3]
            cosine = origin[1] / max(1e-6, np.linalg.norm(origin))
            if abs(cosine) >= 0.72:
                sides[int(np.sign(cosine))].append(path)
        means = []
        for paths in sides.values():
            if len(paths) < 2:
                break
            samples = []
            for i in np.linspace(0, len(paths) - 1, min(8, len(paths)), dtype=int):
                with np.load(paths[i], allow_pickle=False) as v:
                    samples.append(appearance(v["rgb"], v["mask"]))
            means.append(np.mean(samples, axis=0))
        if len(means) == 2 and meta["family"]:
            examples.setdefault(meta["family"], []).append(
                (meta["capture_key"], means[0] - means[1])
            )
    result = {}
    for family, pairs in examples.items():
        if len(pairs) < 3:
            continue
        keys, values = zip(*pairs)
        values = np.array(values)

        def fit(rows):
            return rows.T @ np.linalg.solve(
                rows @ rows.T + 0.1 * np.eye(len(rows)), np.ones(len(rows))
            )

        scores = np.array(
            [row @ fit(np.delete(values, i, axis=0)) for i, row in enumerate(values)]
        )
        result[family] = dict(
            weights=fit(values).tolist(),
            captures=list(keys),
            leave_one_vehicle_out=scores.tolist(),
            minimum_margin=max(0.25, float(-scores.min()) + 0.05),
            reliable=bool(np.mean(scores > 0) >= 0.8),
        )
    return result


def distributed(frames, bearings, limit, selected=(), indices=None):
    selected = list(selected)
    remaining = [f for f in frames if f not in selected]
    while remaining and len(selected) < limit:
        if indices and selected:
            remaining = [
                f
                for f in remaining
                if all(abs(indices[f] - indices[s]) > 4 for s in selected)
            ]
            if not remaining:
                break
        frame = max(
            remaining,
            key=lambda f: min(
                (1 - np.dot(bearings[f], bearings[s]) for s in selected), default=0
            ),
        )
        selected.append(frame)
        remaining.remove(frame)
    return selected


def orbit_center(poses):
    """Robust intersection of the training cameras' optical rays in ARKit world metres."""
    origins = np.array([p[:3, 3] for p in poses])
    rays = np.array([-p[:3, 2] for p in poses])
    project = np.eye(3) - rays[:, :, None] * rays[:, None, :]
    keep = np.ones(len(poses), bool)
    for _ in range(3):
        lhs = project[keep].sum(axis=0)
        if np.linalg.cond(lhs) > 1e5:
            raise ValueError("Training camera rays do not locate the scanned target")
        center = np.linalg.solve(
            lhs, np.einsum("nij,nj->i", project[keep], origins[keep])
        )
        residual = np.linalg.norm(
            np.einsum("nij,nj->ni", project, center - origins), axis=1
        )
        keep = residual <= np.quantile(residual, 0.8) + 1e-6
    if np.mean(np.einsum("ni,ni->n", rays, center - origins) > 0) < 0.75:
        raise ValueError("Camera-ray intersection is behind the training cameras")
    return center


def prompted_outline(rgb, depth, intrinsic, pose, center, radius, semantic, predictor):
    xyz = points_in_world(depth, intrinsic, pose, rgb.shape)
    near = (depth > 0) & (np.linalg.norm(xyz - center, axis=2) < radius)
    if near.sum() < 60:
        return None
    # Discard the low ground band when choosing prompts. SAM still sees the wheels.
    floor = np.quantile(xyz[:, :, 1][near], 0.1)
    support = near & (xyz[:, :, 1] > floor + 0.06)
    metric = (
        cv2.resize(
            support.astype(np.uint8), rgb.shape[1::-1], interpolation=cv2.INTER_NEAREST
        )
        > 0
    )
    prior = (
        None
        if semantic is None
        else choose_component(semantic.mask(rgb), xyz, depth, center, radius)
    )
    if prior is None:
        prior = choose_component(metric, xyz, depth, center, radius)
    if prior is None:
        return None
    y, x = np.nonzero(prior)
    positive = prompt_points(prior & metric, 6, max(4, rgb.shape[1] // 35))
    if not positive:
        return None
    radius_px = max(5, rgb.shape[1] // 40)
    exterior = cv2.dilate(
        prior.astype(np.uint8), np.ones((2 * radius_px + 1,) * 2, np.uint8)
    ).astype(bool)
    negative = prompt_points(exterior & ~prior & ~metric, 5, radius_px)
    box = np.array(
        [
            max(0, x.min() - radius_px),
            max(0, y.min() - radius_px),
            min(rgb.shape[1] - 1, x.max() + radius_px),
            min(rgb.shape[0] - 1, y.max() + radius_px),
        ]
    )
    predictor.set_image(rgb)
    masks, scores, _ = predictor.predict(
        point_coords=np.array(positive + negative, np.float32),
        point_labels=np.array([1] * len(positive) + [0] * len(negative)),
        box=box,
        multimask_output=True,
    )
    overlap = np.array([np.sum(m & prior) / max(1, np.sum(m | prior)) for m in masks])
    i = int(np.argmax(overlap + 0.20 * scores))
    if overlap[i] < 0.32 or np.count_nonzero(masks[i] & metric) < 150:
        return None
    return masks[i]


def unconfirmed_small_anchors(points, views):
    """A small patch can seed the wrong instance even when it has valid depth."""
    rejected = {}
    for frame, (intrinsic, pose, mask) in views.items():
        if mask.mean() >= 0.10:
            continue
        margin = cv2.dilate(mask.astype(np.uint8), np.ones((9, 9), np.uint8))
        coverage = []
        for other, surface in points.items():
            if other == frame:
                continue
            uv = reproject(surface, intrinsic, pose, mask.shape)
            if len(uv) >= max(30, 0.12 * len(surface)):
                coverage.append(float(margin[uv[:, 1], uv[:, 0]].mean()))
        if len(coverage) >= 3 and np.median(coverage) < 0.20 and np.mean(coverage) < 0.25:
            x, y, w, h = cv2.boundingRect(mask.astype(np.uint8))
            rejected[frame] = dict(
                reason="training_anchor_misses_other_views_vehicle",
                region_xywh=[x, y, w, h],
                other_training_views=len(coverage),
                median_projected_vehicle_coverage=float(np.median(coverage)),
                mean_projected_vehicle_coverage=float(np.mean(coverage)),
                proposed_area_fraction=float(mask.mean()),
            )
    return rejected


def select_case(dataset, key, row, directory, model_dir, gpu, reference):
    from segment_anything import SamPredictor, sam_model_registry
    from .registration import metric_trajectory, training_model

    volume, name = key.split("/")
    prefix = key + "/"
    group = row["body_group"]
    family = family_for(group)
    directory.mkdir(parents=True, exist_ok=True)
    with (
        ZipFile(dataset / (volume + ".zip")) as raw,
        ZipFile(dataset / SEGMENTS) as segments,
    ):
        paired = paired_frames(raw, key)
        index = {f: i for i, f in enumerate(paired)}
        excluded = unregistered_rasters(raw, prefix, paired)
        ids = [f for f in paired if f not in excluded]
        if len(ids) < 17:
            raise ValueError(
                f"Only {len(ids)} of {len(paired)} paired RGB-D photographs have compatible raster dimensions"
            )
        metadata = {f: json.loads(raw.read(prefix + f"frame_{f}.json")) for f in ids}
        poses = {f: np.asarray(m["cameraPoseARFrame"]).reshape(4, 4) for f, m in metadata.items()}
        origins = np.array([p[[0, 2], 3] for p in poses.values()])
        vec = origins - np.median(origins, axis=0)
        bearings = dict(
            zip(ids, vec / np.maximum(1e-8, np.linalg.norm(vec, axis=1)[:, None]))
        )
        names = {name, name.replace(" 2", "-2")}
        if volume == "HQ200":
            names.add(name[:19])
        labels = segment_index(segments)
        official = []
        official_alignment = {}
        for f in sorted({f for n in names for f, _ in labels[n]} & set(ids)):
            rgb = observation(raw, prefix, f)[0]
            try:
                _, evidence = annotated_mask(
                    segments, prefix, f, rgb, with_alignment=True
                )
            except ValueError:
                continue
            official.append(f)
            official_alignment[f] = evidence
        holdout = distributed(official, bearings, 3, indices=index)
        holdout = distributed(ids, bearings, 3, holdout, index)
        train = [f for f in ids if all(abs(index[f] - index[h]) > 2 for h in holdout)]
        if len(holdout) != 3 or len(train) < 12:
            raise ValueError(
                "Insufficient isolated RGB-D views for training and three holdouts"
            )
        alignment = training_raster_alignment(raw, prefix, train)
        rotated = alignment["depth_and_camera_rotation_deg"] == 180
        corrected = {}
        try:
            model = training_model(raw, prefix, train, poses, rotated, gpu, directory / "registration")
            registered, registration = metric_trajectory(
                raw, prefix, model, set(train), poses, {f: m["time"] for f, m in metadata.items()}, rotated
            )
            if registration["relative_scale_mad"] > 0.06:
                raise ValueError("Metric scale from the training depths is inconsistent across cameras")
            train = [f for f in train if f not in registration["unregistered_training"]]
            poses = registered
            corrected = {f: pose.tolist() for f, pose in poses.items()}
            registration["status"] = "registered"
        except (CalledProcessError, ValueError) as exc:
            registration = dict(status="inconclusive", reason=str(exc))
        center = orbit_center([poses[f] for f in train])
        training_rays = {f: poses[f][[0, 2], 3] - center[[0, 2]] for f in train}
        train_bearings = {
            f: v / max(1e-8, np.linalg.norm(v)) for f, v in training_rays.items()
        }
        options = distributed(
            train, train_bearings, 16, [f for f in official if f in train]
        )
        radius = float(
            np.clip(
                np.quantile(
                    [
                        np.linalg.norm(poses[f][[0, 2], 3] - center[[0, 2]])
                        for f in train
                    ],
                    0.5,
                )
                * 0.76,
                1.5,
                6.5,
            )
        )
        semantic = None
        if family:
            classes = {
                "bus": ("Bus", "Truck"),
                "truck": ("Truck", "Car"),
                "car": ("Car", "Truck"),
            }[family]
            semantic = VehicleSegmenter(model_dir, gpu, classes)
        predictor = SamPredictor(
            sam_model_registry["vit_b"](checkpoint=str(predictor_path(model_dir)))
            .to(f"cuda:{gpu}")
            .eval()
        )
        masks, sources, points, looks, anchor_views = {}, {}, {}, {}, {}

        def outline(frame):
            rgb, depth, intrinsic, pose = observation(raw, prefix, frame, rotated, camera_poses=corrected)
            if frame in official:
                mask = annotated_mask(segments, prefix, frame, rgb)
            else:
                mask = prompted_outline(
                    rgb, depth, intrinsic, pose, center, radius, semantic, predictor
                )
            return rgb, depth, intrinsic, pose, mask

        def save(frame, mask):
            filename = frame + ".png"
            if not cv2.imwrite(str(directory / filename), mask.astype(np.uint8) * 255):
                raise OSError(f"Could not save automatic outline {frame}")
            masks[frame] = filename
            sources[frame] = "automatic_silhouette"

        for f in options:
            rgb, depth, intrinsic, pose, mask = outline(f)
            if mask is None:
                continue
            try:
                world = observed_surface(
                    points_in_world(depth, intrinsic, pose, rgb.shape), depth, mask
                )
            except ValueError:
                continue
            world = world[np.linalg.norm(world - center, axis=1) < radius * 1.35]
            if len(world) < 45:
                continue
            if f not in official:
                save(f, mask)
            points[f] = world[:: max(1, len(world) // 2000)]
            looks[f] = appearance(rgb, mask)
            anchor_views[f] = (intrinsic, pose, mask)
        rejected = unconfirmed_small_anchors(points, anchor_views) if corrected else {}
        for f in rejected:
            del points[f]
            masks.pop(f, None)
            sources.pop(f, None)
        train = [f for f in train if f not in rejected]
        if len(points) < 3:
            raise ValueError(
                "Fewer than three training views locate the same measured target"
            )
        cloud = np.concatenate(list(points.values()))
        center = np.median(cloud, axis=0)
        axis = body_axes(cloud)[:, 1]
        rays = {f: poses[f][:3, 3] - center for f in points}
        cos = {
            f: float(r @ axis / max(1e-6, np.linalg.norm(r[[0, 2]])))
            for f, r in rays.items()
        }
        ends = [[f for f in cos if sign * cos[f] >= 0.65] for sign in (1, -1)]
        model = reference.get(family)
        margin, verified = 0.0, False
        if model and all(ends):
            delta = np.mean([looks[f] for f in ends[0]], axis=0) - np.mean(
                [looks[f] for f in ends[1]], axis=0
            )
            margin = float(delta @ model["weights"])
            verified = bool(
                model["reliable"]
                and min(map(len, ends)) >= 2
                and abs(margin) >= model["minimum_margin"]
            )
        sign = 1 if margin >= 0 else -1
        if not ends[0] or not ends[1]:
            sign = 1 if max(cos.values()) >= -min(cos.values()) else -1
        anchor = max(cos, key=lambda f: sign * cos[f])
        # Held-out images have never supplied training prompts, depth, or the heading decision.
        for f in holdout:
            if f not in official:
                mask = outline(f)[-1]
                if mask is None:
                    sources[f] = "unavailable"
                else:
                    save(f, mask)
    case = dict(
        capture_key=key,
        family=family,
        body_group=group,
        body_group_source=row["body_group_source"],
        annotation=row["annotation"],
        anchor=anchor,
        train_anchors=list(points),
        holdout=holdout,
        training_frames=train,
        masks=masks,
        mask_sources=sources,
        camera_poses=corrected,
        raster_alignment=alignment,
        automatic_selection=dict(
            camera_registration=registration,
            unregistered_rgb_depth_rasters=excluded,
            heading_verified=verified,
            signed_appearance_margin=margin,
            end_views=ends,
            official_frames=official,
            official_alignment=official_alignment,
            training_anchor_sources={
                f: sources.get(f, "official_parts") for f in points
            },
        ),
    )
    if rejected:
        case["automatic_selection"]["excluded_training_masks"] = rejected
    path = directory / "case.json"
    write_json(path, case)
    return path
