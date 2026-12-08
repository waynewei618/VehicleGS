"""3DRealCar 单车工作目录、候选复核与采用。"""

from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from urllib.parse import quote

from .inventory import photo_reviews
from .library import component, write_json


DEFAULT_ROOT = Path(__file__).resolve().parents[3] / "outputs/vehiclegs"
INPUT, MODEL, REVIEW = "训练输入", "模型", "实拍验收"
PENDING, HISTORY, SOURCE = "待复核", "历史实验", "来源标注"
CARD = "车辆.json"
GROUP_NAMES = {
    "sedan": "轿车",
    "hatchback": "两厢车",
    "wagon": "旅行车",
    "coupe": "双门轿跑",
    "convertible": "敞篷车",
    "suv": "SUV",
    "mpv": "MPV",
    "van": "厢式车",
    "pickup": "皮卡",
    "truck": "普通货车",
    "garbage_truck": "垃圾车",
    "bus": "客车",
    "three_wheeler": "三轮车",
    "forklift": "叉车",
    "road_roller": "压路机",
    "cart": "小型接驳车",
    "loader": "装载机",
    "excavator": "挖掘机",
    "motorcycle": "摩托车",
    "tractor": "拖拉机",
    "street_sweeper": "扫路车",
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@contextmanager
def locked(directory):
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def cars(root):
    result = {}
    for card in sorted(root.glob("*/" + CARD)):
        if card.parent.name.startswith("."):
            continue
        key = read(card)["capture_key"]
        if key in result:
            raise ValueError(f"同一采集登记在两个目录：{key}")
        result[key] = card.parent
    return result


def source_parts(key):
    volume, name = key.split("/")
    return component(volume), component(name)


def vehicle(root, key, metadata=None):
    volume, name = source_parts(key)
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    with locked(root):
        known = cars(root)
        if key in known:
            return known[key]
        if metadata is None:
            raise ValueError(f"未登记的采集 {key}")
        group = photo_reviews().get(key) or metadata["body_group"]
        annotation = metadata.get("annotation") or {}
        words = [str(annotation.get(k) or "").strip() for k in ("brand", "model")]
        label = "".join(w for w in dict.fromkeys(words) if w and w.upper() != "N/A")
        title = GROUP_NAMES[group]
        if label and label != title:
            title += "_" + label.replace("/", "／").replace("\\", "＼")
        target = root / component(f"{name}_{title}")
        if target.exists():
            target = root / component(f"{name}_{volume}_{title}")
        if target.exists():
            raise FileExistsError(target)
        with TemporaryDirectory(prefix=".建车-", dir=root) as tmp:
            staged = Path(tmp) / "车辆"
            staged.mkdir()
            write_json(staged / CARD, {"capture_key": key})
            staged.rename(target)
        return target


def update_index(root):
    with locked(root):
        lines = [
            "# 车辆索引",
            "",
            "每行对应一次完整采集，按原始采集目录名排序。进入车目录可以找到从训练输入到采用权重的全部资料。",
            "",
            "- **找原始实拍**　`车辆.json` 保存“分卷/完整采集目录名”。表中的“采集与划分”打开 `训练输入/capture.json`，其中的 `archive` 指向外部原始 RGB-D 分卷 ZIP，`train` 和 `holdout` 列出训练帧与独立验收帧。使用补充标注的车辆在 `来源标注/` 保留案例和掩码。",
            "",
            "- **找训练资料**　`训练输入/points.npz` 是米制初始化点云，`训练输入/views/<帧号>.npz` 保存训练或验收使用的颜色、前景掩码、深度与相机参数。",
            "",
            "- **找当前结果**　`模型/gs.pth` 是已采用的权重，`实拍验收/` 保存同一版本的原相机对照和采用记录。后续训练先写入 `待复核/`，旧版本和对照实验在本车的 `历史实验/`。",
            "",
            "| 车辆 | 训练输入 | 待复核 | 采用模型 | 实拍验收 |",
            "| --- | --- | --- | --- | --- |",
        ]
        for car in sorted(cars(root).values(), key=lambda entry: entry.name):

            def link(label, path):
                return (
                    f"[{label}]({quote(path.relative_to(root).as_posix())})"
                    if path.exists()
                    else "—"
                )

            rounds = sorted(p for p in (car / PENDING).glob("*") if p.is_dir())
            entries = []
            for run in rounds:
                page = run / REVIEW / "掩码与重建对照.html"
                entries.append(link(run.name, page if page.is_file() else run))
            pending = "、".join(entries) or "—"
            review = car / REVIEW
            picture = next(
                (
                    review / n
                    for n in ("review.jpg", "comparison.jpg")
                    if (review / n).is_file()
                ),
                review,
            )
            lines.append(
                "| "
                + " | ".join(
                    (
                        link(car.name.replace("|", "｜"), car),
                        link("采集与划分", car / INPUT / "capture.json"),
                        pending,
                        link("gs.pth", car / MODEL / "gs.pth"),
                        link("实拍对照", picture),
                    )
                )
                + " |"
            )
        for label, rel in (
            (
                "单车训练与采用命令",
                "../../submodules/VehicleGS/vehiclegs/reconstruction/README.md",
            ),
            ("跨车实拍报告", "generalization/车型与实拍验收.md"),
            ("历史掩码逐帧证据", "mask_review/index.html"),
            ("实例掩码修正与同相机重建对照", "mask_review/候选复核汇总.html"),
            ("骑手与行人", "road_users/index.html"),
        ):
            if (root / rel).is_file():
                lines.extend(["", f"[{label}]({quote(rel)})"])
        tmp = root / ".车辆索引.tmp"
        tmp.write_text("\n".join(lines) + "\n")
        tmp.replace(root / "车辆索引.md")


def next_round(car, label):
    component(label)
    numbers = [
        int(p.name.split("_", 1)[0])
        for area in (PENDING, HISTORY)
        for p in (car / area).glob("*")
        if p.name.split("_", 1)[0].isdigit()
    ]
    return car / PENDING / f"{1 + max(numbers, default=0):03d}_{label}"


def round_car(run):
    run = Path(run).resolve()
    if run.parent.name != PENDING or not (run.parent.parent / CARD).is_file():
        raise ValueError(f"需要本车待复核轮次目录：{run}")
    return run.parent.parent


def bound_input(car, binding):
    # A newly adopted preparation may have displaced this round's shared input.
    options = [car / INPUT, car / HISTORY / ("输入-" + binding) / INPUT]
    for parent in (HISTORY, PENDING):
        options.extend((car / parent).glob("*/" + INPUT))
    for folder in options:
        path = folder / "capture.json"
        if path.is_file() and digest(path) == binding:
            return folder
    raise ValueError(f"找不到与训练记录绑定的输入：{car} {binding}")


def round_input(car, run):
    if (run / INPUT / "capture.json").is_file():
        return run / INPUT
    report = read(run / MODEL / "training.json")
    return bound_input(car, report["prepared_manifest_sha256"])


def recover(car):
    transaction = car / ".采用中"
    if not transaction.exists():
        return
    journal = transaction / "步骤.json"
    state = read(journal)
    for i in range(state["next"], len(state["moves"])):
        src, dst = (car / s for s in state["moves"][i])
        if src.exists():
            if dst.exists():
                raise FileExistsError(dst)
            dst.parent.mkdir(parents=True, exist_ok=True)
            src.rename(dst)
        elif not dst.exists():
            raise FileNotFoundError(src)
        state["next"] = i + 1
        write_json(journal, state)
    # Rename the finished transaction before removing it so recovery always sees a journal.
    finished = transaction.with_name(".采用完成")
    transaction.rename(finished)
    shutil.rmtree(finished)


@contextmanager
def vehicle_lock(car):
    with locked(car):
        if (car / ".采用完成").exists():
            shutil.rmtree(car / ".采用完成")
        recover(car)
        yield


def adopt(run):
    run = Path(run).resolve()
    car = round_car(run)
    with vehicle_lock(car):
        marker = car / REVIEW / "采用.json"
        if not run.exists() and marker.is_file() and read(marker)["round"] == run.name:
            update_index(car.parent)
            return car / MODEL
        prep = round_input(car, run)
        fit = read(run / MODEL / "training.json")
        asset = read(run / MODEL / "asset.json")
        metrics_path = run / REVIEW / "metrics.json"
        if not metrics_path.is_file():
            raise ValueError(f"本轮尚未完成实拍验收：{run}")
        metrics = read(metrics_path)
        capture = read(prep / "capture.json")
        key = read(car / CARD)["capture_key"]
        binding = digest(prep / "capture.json")
        fit_hash = digest(run / MODEL / "training.json")
        if (
            any(row["capture_key"] != key for row in (fit, asset, metrics, capture))
            or fit["prepared_manifest_sha256"] != binding
            or metrics["prepared_manifest_sha256"] != binding
            or metrics["training_report_sha256"] != fit_hash
            or metrics["checkpoint_sha256"] != digest(run / MODEL / "gs.pth")
            or set(metrics["per_frame"]) != {v["frame_id"] for v in capture["holdout"]}
            or not (run / REVIEW / metrics["comparison"]).is_file()
        ):
            raise ValueError("采用所需的采集、训练输入、权重或实拍验收不一致")
        archived = car / HISTORY / run.name
        if archived.exists():
            raise FileExistsError(archived)
        with TemporaryDirectory(prefix=".采用准备-", dir=car) as temp:
            staging = Path(temp) / "事务"
            staging.mkdir()
            transaction = car / ".采用中"
            moves = []

            def move(src, dst):
                moves.append([str(src.relative_to(car)), str(dst.relative_to(car))])

            previous = None
            if (car / MODEL).exists() or (car / REVIEW).exists():
                decision = read(marker)
                # The migrated comparison reports retain their own frozen trial paths.
                previous = (
                    car
                    / HISTORY
                    / (
                        "迁移时采用"
                        if "role" in decision
                        else component(decision["round"])
                    )
                )
                if not (car / MODEL / "gs.pth").is_file() or any(
                    (previous / n).exists() for n in (MODEL, REVIEW)
                ):
                    raise ValueError(f"上次采用的模型与归档位置不一致：{previous}")
            move(run, archived)
            for name in (MODEL, REVIEW):
                if previous is not None:
                    move(car / name, previous / name)
                move(archived / name, car / name)
            write_json(
                staging / "采用.json",
                {
                    "capture_key": key,
                    "round": run.name,
                    "training_report_sha256": fit_hash,
                },
            )
            move(transaction / "采用.json", car / REVIEW / "采用.json")
            if prep != car / INPUT and digest(car / INPUT / "capture.json") != binding:
                prior = digest(car / INPUT / "capture.json")
                saved = car / HISTORY / ("输入-" + prior)
                for name in (INPUT, SOURCE):
                    if (car / name).exists():
                        destination = saved / name
                        if destination.exists():
                            destination = archived / ("先前" + name)
                        move(car / name, destination)
                    src = prep if name == INPUT else prep.parent / SOURCE
                    if not src.is_dir():
                        continue
                    if src.parent == run:
                        move(archived / name, car / name)
                    elif src.parent == car / HISTORY / ("输入-" + binding):
                        move(src, car / name)
                    else:
                        shutil.copytree(src, staging / name)
                        move(transaction / name, car / name)
            write_json(staging / "步骤.json", {"moves": moves, "next": 0})
            staging.rename(transaction)
            recover(car)
    update_index(car.parent)
    return car / MODEL
