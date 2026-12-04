from dataclasses import replace

import cv2
import numpy as np

from vehiclegs.inventory import body_group
from vehiclegs.similarity import Descriptor, compare, view_features
from vehiclegs.workflow import decide


def car(color=(170, 55, 45), roof=16):
    rgb = np.zeros((95, 150, 3), np.uint8)
    mask = np.zeros(rgb.shape[:2], np.uint8)
    cv2.fillPoly(
        mask,
        [
            np.array(
                [[10, 65], [12, 48], [45, 40], [60, roof], [94, roof], [111, 38], [139, 48], [140, 65]],
                np.int32,
            )
        ],
        1,
    )
    rgb[mask != 0] = color
    cv2.rectangle(rgb, (60, roof + 3), (93, 38), (55, 70, 80), -1)
    for x in (38, 112):
        cv2.circle(rgb, (x, 60), 9, (25, 25, 25), -1)
    f = view_features(rgb, mask)
    return Descriptor.from_views([1.8, 4.5, 1.5], [0, 0, 0], [((a, 10), f) for a in (0, 90, 180, 270)])


def test_all_dimensions_before_visuals_and_stable_ranking():
    d = car()
    near = replace(d, wlh=d.wlh + [0.03, 0.15, 0.02])
    edge = replace(d, wlh=d.wlh + [0.15, 0.30, 0.15])
    assert (
        compare("sedan", d, {"z": ("sedan", near), "b": ("sedan", edge), "a": ("sedan", near)})["asset_id"]
        == "a"
    )
    assert compare("sedan", d, {"b": ("sedan", edge)})["asset_id"] == "b"
    for i in range(3):
        extra = np.eye(3)[i] * 0.001
        assert (
            compare("sedan", d, {"id": ("sedan", replace(edge, wlh=edge.wlh + extra))})["reason"]
            == "size_not_covered"
        )
    assert (
        compare("sedan", replace(d, error=np.array([0.01, 0, 0])), {"id": ("sedan", edge)})["reason"]
        == "uncertain_dimensions"
    )
    assert compare("sedan", d, {"suv": ("suv", d)})["size_candidates"] == 0
    assert compare(None, d, {"unknown": (None, d)})["reason"] == "unclassified"


def test_visual_veto_and_independent_views():
    d = car()
    for other in [car((40, 70, 190)), car(roof=35)]:
        assert compare("sedan", d, {"ref": ("sedan", other)})["reason"] == "visual_match_unconfirmed"
    for angles in [np.array([[3, 10], [7, 10], [10, 10], [15, 10]]), d.angles + [0, 30]]:
        assert compare("sedan", replace(d, angles=angles), {"ref": ("sedan", d)})["status"] == "needs_build"
    single = replace(d, angles=d.angles[:1], masks=d.masks[:1], features=d.features[:1], colors=d.colors[:1])
    assert compare("sedan", single, {"ref": ("sedan", d)})["reason"] == "insufficient_views"


def test_front_and_rear_must_use_one_heading_for_every_view():
    d = car()
    features = np.eye(4, 128, dtype=np.float32)
    observed = replace(d, features=features)
    reversed_asset = replace(d, features=features[[2, 3, 0, 1]])
    match = compare("sedan", observed, {"ref": ("sedan", reversed_asset)})
    assert match["comparison"]["heading_offset_deg"] == 180
    mixed = replace(d, features=features[[2, 1, 0, 3]])
    assert compare("sedan", observed, {"ref": ("sedan", mixed)})["status"] == "needs_build"


def test_source_labels_and_body_forms():
    garbage = body_group({"vehicle_type": "Big Truck", "model": "垃圾车"}, family="truck")
    ordinary = body_group({"vehicle_type": "Big Truck"}, family="truck")
    assert (garbage, ordinary) == ("garbage_truck", "truck")
    assert compare(ordinary, car(), {"garbage": (garbage, car())})["size_candidates"] == 0
    assert body_group({"vehicle_type": "Sports Car", "model": "Model3"}) == "sedan"
    assert body_group({"vehicle_type": "Sports Car", "model": "BRZ"}) == "coupe"
    assert body_group({"vehicle_type": "EV", "model": "汉EV"}) == "sedan"
    assert body_group({"vehicle_type": "EV", "model": "unspecified"}) is None
    assert body_group({"vehicle_type": "特殊车型"}, reviewed="forklift") == "forklift"
    assert [body_group({"vehicle_type": x}) for x in ("Pickup", "Big Truck", "Bus")] == [
        "pickup",
        "truck",
        "bus",
    ]


def test_unconfirmed_special_and_removed_representative_do_not_block_construction():
    from types import SimpleNamespace

    library = SimpleNamespace(index={}, representatives={}, built={})
    previous = dict(status="similar", stamp="old", asset_id="deleted")
    for group, reason in [(None, "unclassified"), ("forklift", "new_body_group")]:
        result = decide(library, "HQ200/a", dict(body_group=group), previous, "old", None)
        assert (result["status"], result["reason"]) == ("needs_build", reason)
