"""Read the released spreadsheets and ZIP directories without unpacking captures."""

import json
import re
from collections import defaultdict
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile


TIMESTAMP = re.compile(r"\d{4}(?:_\d{2}){5}")
SHEET_TIME = re.compile(r"^(\d{4})_(\d{1,2})_(\d{1,2})_(\d{1,2})_(\d{1,2})_(\d{1,2})(.*)$")
SEGMENTS = "3DRealCar_Segment_Dataset.zip"
GROUPS = {
    "sedan",
    "hatchback",
    "wagon",
    "coupe",
    "convertible",
    "suv",
    "mpv",
    "van",
    "pickup",
    "truck",
    "garbage_truck",
    "bus",
    "three_wheeler",
    "forklift",
    "excavator",
    "road_roller",
    "street_sweeper",
    "tractor",
    "loader",
    "motorcycle",
    "cart",
}
LABELS = {
    "sedan": "sedan",
    "vehicle_sedan_car": "sedan",
    "suv": "suv",
    "vehicle_suv": "suv",
    "mpv": "mpv",
    "vehicle_mpv": "mpv",
    "van": "van",
    "vehicle_minivan": "van",
    "pickup": "pickup",
    "big truck": "truck",
    "bus": "bus",
    "特殊车型-三轮车": "three_wheeler",
}


def spreadsheets(dataset):
    """Read sheet1 cells only. The 1 GB of embedded photos never enters memory."""
    ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    tables = {}
    for name in ("annotation2000", "annotation200", "annotation300"):
        table = defaultdict(list)
        path = dataset / f"{name}.xlsx"
        if not path.is_file():
            tables[name] = table
            continue
        with ZipFile(path) as archive:
            strings = (
                ["".join(s.itertext()).strip() for s in ET.fromstring(archive.read("xl/sharedStrings.xml"))]
                if "xl/sharedStrings.xml" in archive.NameToInfo
                else []
            )
            sheet = ET.fromstring(archive.read("xl/worksheets/sheet1.xml"))
            for row in sheet.iter(ns + "row"):
                cells = {}
                for cell in row.iter(ns + "c"):
                    val = cell.find(ns + "v")
                    if val is not None and val.text:
                        value = strings[int(val.text)] if cell.get("t") == "s" else val.text
                    else:
                        value = "".join(t.text or "" for t in cell.iter(ns + "t"))
                    cells[cell.get("r").rstrip("0123456789")] = value.strip()
                if name == "annotation300":
                    fields = ("A", "E", "", "B", "D")
                else:
                    fields = ("B", "C", "D", "F", "G")
                capture, brand, model, label, color = (cells.get(k, "") for k in fields)
                match = SHEET_TIME.match(capture)
                if match:
                    normalized = "_".join(x.zfill(2) for x in match.groups()[:6]) + match[7]
                    table[normalized].append(
                        dict(
                            brand=brand,
                            model=model,
                            vehicle_type=label,
                            color=color,
                            source=name,
                            row=int(row.get("r")),
                            source_name=capture,
                        )
                    )
        tables[name] = table
    return tables


def body_group(annotation, name="", family=None, reviewed=None):
    if reviewed is not None:
        if reviewed not in GROUPS:
            raise ValueError(f"Unknown body group {reviewed!r}")
        return reviewed
    model = "".join((annotation.get("model") or "").lower().split())
    if model == "垃圾车":
        return "garbage_truck"
    if family in ("bus", "truck"):
        return family
    label = re.split(r"[（(]", (annotation.get("vehicle_type") or "").strip().lower())[0]
    if model in {
        "高尔夫",
        "polo",
        "飞度",
        "fit",
        "骐达",
        "致炫",
        "晶锐",
        "甲壳虫",
        "雨燕",
        "kiwiev",
        "iev6e",
        "minev",
        "易至ev3",
        "威驰fs",
    }:
        return "hatchback"
    if model in {"model3", "汉ev", "汉"}:
        return "sedan"
    if model in {"坦克300", "坦克500"} or (model == "h2" and annotation.get("brand") in {"哈佛", "哈弗"}):
        return "suv"
    if model in {"brz", "supra", "rcz", "挑战者", "酷派"}:
        return "coupe"
    if model in {"星卡", "小卡", "五菱宏光小卡"}:
        return "truck"
    if model == "730" and annotation.get("brand") == "宝骏":
        return "mpv"
    if label in LABELS:
        return LABELS[label]
    suffix = name[19:].strip("_ ").lower().replace("anonymous", "").strip("_ ")
    if suffix.startswith("tricycl"):
        return "three_wheeler"
    return LABELS.get(suffix)


def photo_reviews():
    return json.loads(Path(__file__).with_name("body_review.json").read_text())


def reviews(library):
    """Checked-in photo decisions plus subsequent library-local corrections."""
    data = photo_reviews()
    override = library / "dedup" / "body_groups.json"
    if override.exists():
        data.update(json.loads(override.read_text()))
    for key, value in data.items():
        if not isinstance(key, str) or (value is not None and value not in GROUPS):
            raise ValueError(f"Invalid body group decision {key!r}: {value!r}")
    return data


def source_attributes(annotation):
    label = (annotation.get("vehicle_type") or "").strip().lower()
    if label == "ev":
        return {"powertrain": "electric"}
    if label == "sports car":
        return {"sports_car": True}
    return {}


def scan(dataset, review):
    tables = spreadsheets(dataset)
    captures = {}
    files = sorted(
        dataset.glob("*.zip"),
        key=lambda p: (int(p.stem.split("-")[0]) if re.fullmatch(r"\d+-\d+", p.stem) else 10**9, p.name),
    )
    for path in files:
        if path.name == SEGMENTS:
            continue
        sheet = {"HQ200": "annotation200", "HQ339": "annotation300"}.get(path.stem, "annotation2000")
        table = tables[sheet]
        with ZipFile(path) as archive:
            # Directory records are present in the release. Also support ZIPs without them.
            names = set()
            for item in archive.infolist():
                volume, sep, rest = item.filename.partition("/")
                if sep and volume == path.stem:
                    name, sep, _ = rest.partition("/")
                    if sep and TIMESTAMP.match(name):
                        names.add(name)
        for name in sorted(names):
            key = f"{path.stem}/{name}"
            records = table.get(name, [])
            if not records and ("anonymous" in name or path.stem == "HQ200"):
                records = table.get(name[:19], [])
            annotation = (
                records[0]
                if len({(r["brand"], r["model"], r["vehicle_type"], r["color"]) for r in records}) == 1
                else {}
            )
            group = review[key] if key in review else body_group(annotation, name)
            basis = "photo_review" if key in review else ("annotation" if annotation else "directory")
            captures[key] = dict(
                archive=path.name,
                directory=name,
                annotation=annotation,
                body_group=group,
                body_group_source=basis,
                attributes=source_attributes(annotation),
            )
            if len(records) > 1:
                captures[key]["annotation_candidates"] = records
    if not captures:
        raise ValueError(f"No 3DRealCar capture directories in {dataset}")
    return captures
