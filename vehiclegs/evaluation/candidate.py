"""逐车候选的训练掩码、可回读的 PLY 与同一留出相机的新旧对照。"""

from html import escape
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from plyfile import PlyData, PlyElement
import torch

from ..assets import model_inputs
from ..reconstruction.data import load_view
from ..workspace import INPUT, MODEL, REVIEW, digest, read, write_json
from .compare import frame_metrics, render


def write_vertices(path, columns):
    count = len(next(iter(columns.values())))
    vertices = np.empty(
        count, dtype=[(name, value.dtype) for name, value in columns.items()]
    )
    for name, value in columns.items():
        vertices[name] = value
    with TemporaryDirectory(dir=path.parent) as temp:
        staged = Path(temp) / path.name
        PlyData([PlyElement.describe(vertices, "vertex")], byte_order="<").write(staged)
        staged.replace(path)


def export_plys(prepared, model, device):
    """The interchange format stores native log-scales, logits and channel-major SH."""
    with np.load(prepared / "points.npz") as init:
        columns = dict(zip("xyz", init["xyz"].astype(np.float32).T))
        columns.update(zip(("red", "green", "blue"), init["colors"].T))
        initial_path = model / "初始化点云.ply"
        write_vertices(initial_path, columns)
        initial = PlyData.read(initial_path)["vertex"]
        if any(not np.array_equal(initial[k], v) for k, v in columns.items()):
            raise ValueError("初始化 PLY 回读的坐标或颜色与融合点云不一致")
    weights, _ = torch.load(
        model / "gs.pth", map_location="cpu", mmap=True, weights_only=True
    )
    arrays = [weights[i].numpy() for i in (1, 2, 3, 5, 6, 7)]
    xyz, dc, sh, scales, rotation, alpha = arrays
    columns = dict(zip("xyz", xyz.T))

    def add(prefix, values):
        columns.update({f"{prefix}_{i}": col for i, col in enumerate(values.T)})

    add("f_dc", dc[:, 0])
    add("f_rest", sh.transpose(0, 2, 1).reshape(len(xyz), 45))
    columns["opacity"] = alpha[:, 0]
    add("scale", scales)
    add("rot", rotation)
    path = model / "高斯模型.ply"
    write_vertices(path, columns)
    vertex = PlyData.read(path)["vertex"]
    if len(vertex) != len(xyz) or any(
        not np.array_equal(vertex[k], v) for k, v in columns.items()
    ):
        raise ValueError("高斯 PLY 回读字段与候选权重不一致")

    def tensor(names):
        return torch.from_numpy(np.stack([vertex[k] for k in names], axis=1)).to(device)

    def group(prefix, n):
        return tensor([f"{prefix}_{i}" for i in range(n)])

    return dict(
        means=tensor("xyz"),
        quats=torch.nn.functional.normalize(group("rot", 4), dim=1),
        scales=group("scale", 3).exp(),
        opacities=tensor(["opacity"])[:, 0].sigmoid(),
        colors=torch.cat(
            (
                group("f_dc", 3)[:, None],
                group("f_rest", 45).reshape(-1, 3, 15).transpose(1, 2),
            ),
            dim=1,
        ),
        sh_degree=3,
        packed=False,
        near_plane=0.01,
        far_plane=1000.0,
    )


def audit_views(prepared, exclude):
    meta = read(prepared / "capture.json")
    rows = [r for r in meta["train"] if r["frame_id"] not in exclude]
    directions = []
    for row in rows:
        with np.load(prepared / "views" / (row["frame_id"] + ".npz")) as v:
            x, y = v["camera_to_asset"][:2, 3]
        directions.append(np.arctan2(x, y))
    result = {}
    for name, bearing in (("车头", 0), ("车侧", np.pi / 2), ("车尾", np.pi)):
        if not rows:
            break
        i = int(
            np.argmin(abs(np.angle(np.exp(1j * (np.asarray(directions) - bearing)))))
        )
        result[rows.pop(i)["frame_id"]] = name
        directions.pop(i)
    return result


def rgb_jpeg(path, image):
    ok, data = cv2.imencode(
        ".jpg", cv2.cvtColor(image, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 86]
    )
    if not ok:
        raise OSError(path)
    temp = path.with_suffix(".tmp")
    temp.write_bytes(data.tobytes())
    temp.replace(path)


def save_sample_sheet(media, out, frames):
    if not frames:
        return
    tile_w, tile_h = 300, 225
    canvas = np.full(
        (((len(frames) + 3) // 4) * (tile_h + 24), 4 * tile_w, 3), 250, np.uint8
    )
    for index, frame in enumerate(frames):
        raw = cv2.imread(str(media / (frame + ".jpg")))
        height, width = raw.shape[:2]
        cut = raw[: height // 2, 2 * (width // 3) :]
        scale = min(tile_w / cut.shape[1], tile_h / cut.shape[0])
        thumb = cv2.resize(cut, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        x, y = (index % 4) * tile_w, (index // 4) * (tile_h + 24)
        canvas[y + 24 : y + 24 + thumb.shape[0], x : x + thumb.shape[1]] = cv2.cvtColor(
            thumb, cv2.COLOR_BGR2RGB
        )
        cv2.putText(
            canvas,
            frame,
            (x + 5, y + 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (35, 43, 49),
            1,
            cv2.LINE_AA,
        )
    rgb_jpeg(out / "等距训练抽查.jpg", canvas)


def mask_evidence(car, run, prepared):
    out = run / REVIEW
    out.mkdir(exist_ok=True)
    source = out / "掩码取样.json"
    regions = read(source) if source.is_file() else {}
    meta = read(prepared / "capture.json")
    old = car / INPUT
    baseline = (
        old
        if (old / "capture.json").is_file() and old.resolve() != prepared.resolve()
        else None
    )
    binding = digest(prepared / "capture.json")
    previous_binding = digest(baseline / "capture.json") if baseline else None
    path = out / "掩码复核.json"
    ids = [row["frame_id"] for row in meta["train"]]
    media = out / "逐帧"
    media.mkdir(exist_ok=True)
    unmarked = [f for f in ids if f not in regions and f not in meta["train_anchors"]]
    time_samples = [
        unmarked[i]
        for i in np.linspace(0, len(unmarked) - 1, min(12, len(unmarked)), dtype=int)
    ]
    if path.is_file():
        saved = read(path)
        if (
            saved["input"] == binding
            and saved["previous_input"] == previous_binding
            and saved["regions"] == regions
            and all((media / (f + ".jpg")).is_file() for f in ids)
        ):
            if (
                saved.get("time_samples") != time_samples
                or not (out / "等距训练抽查.jpg").is_file()
            ):
                save_sample_sheet(media, out, time_samples)
                saved.update(
                    train_anchors=meta["train_anchors"], time_samples=time_samples
                )
                write_json(path, saved)
            return saved
    audits = audit_views(prepared, set(regions) | set(meta["train_anchors"]))
    old_ids = (
        {r["frame_id"] for r in read(baseline / "capture.json")["train"]}
        if baseline
        else set()
    )
    rows = {}
    for f in ids:
        with np.load(prepared / "views" / (f + ".npz")) as v:
            rgb, mask, depth = v["rgb"], v["mask"], v["depth_m"]
            sam = v["instance_mask"] if "instance_mask" in v else mask
            before = v["pre_geometry_mask"] if "pre_geometry_mask" in v else mask
        if f in old_ids:
            with np.load(baseline / "views" / (f + ".npz")) as v:
                prior = v["mask"]
                if not np.array_equal(rgb, v["rgb"]):
                    raise ValueError(f"不同训练实拍 {f}")
        else:
            prior = None

        def cut(m):
            return np.where(m[:, :, None], rgb, 0)

        overlay = rgb // 3
        overlay[before & ~mask] = [255, 82, 73]
        overlay[~before & mask] = [63, 210, 180]
        silhouette = rgb.copy()
        for value, color in [(sam, (255, 183, 42)), (mask, (29, 255, 145))]:
            cs, _ = cv2.findContours(
                value.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
            )
            cv2.drawContours(silhouette, cs, -1, color, 1)
        labelled = rgb.copy()
        for _, _, x0, x1, y0, y1 in regions.get(f, []):
            cv2.rectangle(labelled, (x0 - 1, y0 - 1), (x1, y1), (255, 122, 32), 2)
        panes = [
            [
                labelled,
                cut(prior) if prior is not None else np.zeros_like(rgb),
                cut(mask),
            ],
            [silhouette, cut(before), overlay],
        ]
        rgb_jpeg(media / (f + ".jpg"), np.vstack([np.hstack(row) for row in panes]))
        checks = []
        for name, kind, x0, x1, y0, y1 in regions.get(f, []):
            roi = np.s_[y0:y1, x0:x1]
            n = (x1 - x0) * (y1 - y0)
            count = int(mask[roi].sum())
            wanted = 0 if kind == "多收" else n
            checks.append(
                dict(
                    part=name,
                    expect=wanted,
                    total=n,
                    foreground=count,
                    old_foreground=int(prior[roi].sum()) if prior is not None else None,
                    depth=int(np.count_nonzero(depth[roi])),
                    passed=count == wanted,
                    box=[x0, x1, y0, y1],
                )
            )
        rows[f] = dict(
            checks=checks,
            added=int((mask & ~prior).sum()) if prior is not None else None,
            removed=int((prior & ~mask).sum()) if prior is not None else None,
        )
    result = dict(
        capture_key=meta["capture_key"],
        input=binding,
        previous_input=previous_binding,
        regions=regions,
        extra_views=audits,
        train_anchors=meta["train_anchors"],
        time_samples=time_samples,
        frames=rows,
        missing_old_train=sorted(old_ids - set(ids)),
    )
    save_sample_sheet(media, out, time_samples)
    write_json(path, result)
    return result


def holdout_review(car, run, prepared, metrics, gpu):
    device = f"cuda:{gpu}"
    model = run / MODEL
    assets = read(model / "asset.json")
    original, transform, _ = model_inputs(model, assets, device)
    ply = export_plys(prepared, model, device)
    current = car / MODEL
    previous = None
    if (current / "gs.pth").is_file():
        previous, old_transform, _ = model_inputs(
            current, read(current / "asset.json"), device
        )
    meta = read(prepared / "capture.json")
    oldmeta = read(car / INPUT / "capture.json") if previous else None
    old_rows = {r["frame_id"]: r for r in oldmeta["holdout"]} if previous else {}
    rows = {}
    out = run / REVIEW
    for row in meta["holdout"]:
        f = row["frame_id"]
        v = load_view(prepared, row)
        h, w = v.mask.shape

        def image_values(m, pose, intrinsic):
            return [
                t[0].detach().cpu().numpy()
                for t in render(m, [pose], [intrinsic], w, h)
            ]

        pose = np.linalg.solve(v.camera_to_asset, transform)
        rgb, alpha, z = image_values(original, pose, v.intrinsic)
        restored = image_values(ply, pose, v.intrinsic)
        differences = [
            float(np.max(abs(a - b))) for a, b in zip((rgb, alpha, z), restored)
        ]
        if max(differences[:2]) > 1.0e-5 or differences[2] > 1.0e-4:
            raise ValueError(f"高斯 PLY 在原相机回读不一致 {f} {differences}")
        photos = [v.rgb]
        item = dict(
            candidate=metrics["per_frame"][f]["direct"],
            ply_render_max_error=differences,
        )
        if previous and f in old_rows:
            ref = load_view(car / INPUT, old_rows[f])
            old_pose = np.linalg.solve(ref.camera_to_asset, old_transform)
            if not np.array_equal(v.rgb, ref.rgb) or not np.array_equal(
                v.mask, ref.mask
            ):
                raise ValueError(f"留出照片或独立标注发生变化 {f}")
            # Render both at the exact source exposure even if the new metric object centre differs.
            world = np.linalg.solve(
                np.asarray(meta["asset_from_world"]), v.camera_to_asset
            )
            old_world = np.linalg.solve(
                np.asarray(oldmeta["asset_from_world"]), ref.camera_to_asset
            )
            if not np.allclose(world, old_world, atol=1e-5) or not np.allclose(
                v.intrinsic, ref.intrinsic, atol=1e-5
            ):
                raise ValueError(f"原始留出相机发生变化 {f}")
            if not np.allclose(v.depth_m, ref.depth_m, atol=1e-5):
                raise ValueError(f"留出测深发生变化 {f}")
            old_rgb, old_a, old_z = image_values(previous, old_pose, ref.intrinsic)
            item["previous"] = frame_metrics(v, old_rgb, old_a, old_z)
            photos.append(np.clip(old_rgb * 255, 0, 255).astype(np.uint8))
        photos.append(np.clip(rgb * 255, 0, 255).astype(np.uint8))
        rgb_jpeg(out / (f + "-留出.jpg"), np.hstack(photos))
        rows[f] = item
    write_json(
        out / "留出新旧对照.json", dict(capture_key=meta["capture_key"], frames=rows)
    )
    return rows


def write_page(run, masks, held=None):
    out = run / REVIEW
    frames = masks["frames"]
    if held is None and (out / "留出新旧对照.json").is_file():
        held = read(out / "留出新旧对照.json")["frames"]

    def link(f, label):
        return f'<a href="#f{escape(f)}">{escape(label)}</a>'

    chips = " ".join(
        link(f, f + " " + "、".join(c["part"] for c in r["checks"]))
        for f, r in frames.items()
        if r["checks"]
    )
    extra = " ".join(
        link(f, where + " " + f) for f, where in masks["extra_views"].items()
    )
    options = "".join(f"<option>{escape(f)}</option>" for f in frames)
    cards = []
    for f, row in (held or {}).items():

        def score(val):
            dep = val["depth_median_abs_m"]
            depth = "无重叠" if dep is None else f"{100 * dep:.1f} cm"
            return f"IoU {val['iou']:.3f}　前景 PSNR {val['foreground_psnr_db']:.2f} dB　深度中位误差 {depth}"

        old = row.get("previous")
        caption = "实拍、采用版、候选版" if old else "实拍、候选版"
        cards.append(
            f'<h3>{f}　{caption}</h3><img src="{f}-留出.jpg"><p>{("采用版 " + score(old) + "<br>") if old else ""}候选版 {score(row["candidate"])}</p>'
        )
    models = (
        '<a href="../模型/初始化点云.ply">初始化点云 PLY</a>　<a href="../模型/高斯模型.ply">候选高斯 PLY</a>'
        if held
        else ""
    )
    doc = """<!doctype html><html lang="zh-CN"><meta charset="UTF-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>掩码与重建对照</title><style>body{font:16px system-ui,sans-serif;max-width:1440px;margin:auto;padding:1.3rem;color:#18252d;background:#fafafa}img{width:100%;height:auto}a{color:#085879}button,select{font:inherit}a:focus,button:focus{outline:2px solid #177c61}nav a{display:inline-block;margin:.25em .65em .25em 0}p{line-height:1.6}h2{margin-top:1.8rem}</style>"""
    doc += f"<h1>{escape(masks['capture_key'])} · 掩码与重建对照</h1><p>{len(frames)} 张训练实拍　{models}</p><nav>{chips}</nav><p>其他视角　{extra}</p>"
    doc += f'<label>训练帧 <select id="frame">{options}</select></label> <button id="back">上一帧</button> <button id="next">下一帧</button><p id="counts"></p>'
    doc += '<p>上排从左至右为原图、上一版掩码、候选掩码。橙框标出人工取样区域。下排为初步实例轮廓与终版轮廓（黄、绿）、几何修整前的前景、几何修整差异（红色删除、绿色新增）。点击图片可查看原分辨率。</p><a id="full"><img id="sheet" alt="当前训练帧的六项对照"></a>'
    samples = masks["time_samples"]
    if samples:
        doc += (
            "<h2>沿采集顺序等距抽查</h2><p>从其余训练照片中按序号等距取样，排除标注锚帧与已知取样框。</p><nav>"
            + " ".join(link(f, f) for f in samples)
            + '</nav><a href="等距训练抽查.jpg"><img src="等距训练抽查.jpg" alt="等距训练帧的本车前景"></a>'
        )
    doc += ("<h2>独立留出实拍与渲染</h2>" + "".join(cards)) if cards else ""
    annotations = set(masks["train_anchors"])
    data = json.dumps(
        {f: {**v, "anchor": f in annotations} for f, v in frames.items()},
        ensure_ascii=False,
    ).replace("<", "\\u003c")
    doc += (
        "<script>const rows="
        + data
        + """;const ids=Object.keys(rows).sort();const sel=document.getElementById('frame');function paint(){let id=location.hash.slice(2);if(!ids.includes(id)) id=ids[0];sel.value=id;const src='逐帧/'+id+'.jpg';sheet.src=src;full.href=src;const r=rows[id];const msg=r.checks.map(c=>c.part+'　旧版 '+(c.old_foreground??'—')+' → 本轮 '+c.foreground+'/'+c.total+'，期望 '+c.expect+'，有效深度 '+c.depth);counts.textContent=(r.anchor?'本帧使用核对过的训练轮廓。':'本帧由实例分割与相邻视角推断。')+msg.join('　')+(r.added===null?'':'　相对旧版新增 '+r.added+'、删除 '+r.removed+' 像素');}sel.onchange=()=>location.hash='f'+sel.value;function move(n){location.hash='f'+ids[Math.min(ids.length-1,Math.max(0,ids.indexOf(sel.value)+n))]}back.onclick=()=>move(-1);next.onclick=()=>move(1);window.onhashchange=paint;paint();</script></html>"""
    )
    tmp = out / ".对照.tmp"
    tmp.write_text(doc, encoding="utf-8")
    tmp.replace(out / "掩码与重建对照.html")
