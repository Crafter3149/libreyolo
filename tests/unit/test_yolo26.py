"""Unit tests for LibreYOLO26 (NMS-free YOLO26 detection, inference only).

PR-gate safe: no real weights, no network. Numerical parity against the
official checkpoints is ``weights/parity_yolo26.py``; these tests pin the
layout those checkpoints need, the key mapping, decoding and the factory.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pytest
import torch
from PIL import Image

from libreyolo import LibreYOLO, LibreYOLO26
from libreyolo.models.base import BaseModel
from libreyolo.models.yolo26.convert import (
    UPSTREAM_PREFIXES,
    convert_upstream,
    is_upstream_state_dict,
    upstream_to_native_key,
)
from libreyolo.models.yolo26.nn import YOLO26_SIZES, LibreYOLO26Model, YOLO26Head
from libreyolo.utils.serialization import build_class_names, wrap_libreyolo_checkpoint

pytestmark = [pytest.mark.unit, pytest.mark.yolo26]

# Parameter and state-tensor counts of the official yolo26{n,s,m,l,x}.pt.
OFFICIAL_COUNTS = {
    "n": (2_572_280, 708),
    "s": (10_009_784, 708),
    "m": (21_896_248, 768),
    "l": (26_299_704, 1092),
    "x": (58_993_368, 1092),
}


@lru_cache(maxsize=None)
def _state_dict(size: str) -> dict:
    torch.manual_seed(0)
    return LibreYOLO26Model(size).state_dict()


def _official_layout(native: dict) -> dict:
    """Rename native keys back to the official ``model.<i>.`` names, in fp16."""
    inverse = {v: k for k, v in UPSTREAM_PREFIXES.items()}
    out = {}
    for key, value in native.items():
        prefix = next(p for p in inverse if key.startswith(p))
        out[inverse[prefix] + key[len(prefix):]] = value.half() if value.is_floating_point() else value
    return out


@pytest.mark.parametrize("size", list(YOLO26_SIZES))
def test_every_size_has_the_official_parameter_layout(size):
    model = LibreYOLO26Model(size)
    n_params, n_tensors = OFFICIAL_COUNTS[size]
    assert sum(p.numel() for p in model.parameters()) == n_params
    assert len(model.state_dict()) == n_tensors


@pytest.mark.parametrize("size", list(YOLO26_SIZES))
def test_detect_size_and_classes_from_tensors(size):
    sd = _state_dict(size)
    assert LibreYOLO26.detect_size(sd) == size
    assert LibreYOLO26.detect_nb_classes(sd) == 80


def test_eval_forward_returns_one_to_one_predictions():
    model = LibreYOLO26Model("n").eval()
    with torch.no_grad():
        out = model(torch.zeros(1, 3, 320, 320))
    assert out["predictions"].shape == (1, 84, 40 * 40 + 20 * 20 + 10 * 10)
    assert [tuple(r.shape) for r in out["raw_outputs"]] == [
        (1, 84, 40, 40),
        (1, 84, 20, 20),
        (1, 84, 10, 10),
    ]
    model.head.export = True
    with torch.no_grad():
        assert model(torch.zeros(1, 3, 320, 320)).shape == (1, 84, 2100)


def test_training_forward_returns_both_branches():
    model = LibreYOLO26Model("n").train()
    out = model(torch.zeros(2, 3, 64, 64))
    assert set(out) == {"one_to_many", "one_to_one"}
    assert [tuple(r.shape) for r in out["one_to_one"]] == [(2, 84, 8, 8), (2, 84, 4, 4), (2, 84, 2, 2)]


def test_decode_offsets_distances_from_cell_centers():
    # One cell per level; distances (l, t, r, b) = (1, 2, 3, 4) stride units.
    raw = []
    for _ in range(3):
        level = torch.zeros(1, 4 + 2, 1, 1)
        level[0, :4, 0, 0] = torch.tensor([1.0, 2.0, 3.0, 4.0])
        raw.append(level)
    decoded = YOLO26Head.decode(raw)
    expected_boxes = torch.tensor(
        [[(0.5 - 1) * s, (0.5 - 2) * s, (0.5 + 3) * s, (0.5 + 4) * s] for s in (8, 16, 32)]
    ).T
    torch.testing.assert_close(decoded[0, :4], expected_boxes)
    torch.testing.assert_close(decoded[0, 4:], torch.full((2, 3), 0.5))


def test_decode_uses_row_major_cell_order():
    level = torch.zeros(1, 5, 2, 3)  # H=2, W=3
    decoded = YOLO26Head.decode([level, torch.zeros(1, 5, 1, 1), torch.zeros(1, 5, 1, 1)])
    centers_x = decoded[0, 0, :6] / 8
    centers_y = decoded[0, 1, :6] / 8
    assert centers_x.tolist() == [0.5, 1.5, 2.5, 0.5, 1.5, 2.5]
    assert centers_y.tolist() == [0.5, 0.5, 0.5, 1.5, 1.5, 1.5]


@pytest.mark.parametrize(
    ("official", "native"),
    [
        ("model.0.conv.weight", "backbone.stem.conv.weight"),
        ("model.6.m.0.m.1.cv2.bn.running_var", "backbone.stage3.m.0.m.1.cv2.bn.running_var"),
        ("model.10.m.0.attn.qkv.conv.weight", "backbone.psa.m.0.attn.qkv.conv.weight"),
        ("model.22.m.0.1.ffn.0.bn.num_batches_tracked", "neck.bottom_up_p5.m.0.1.ffn.0.bn.num_batches_tracked"),
        ("model.23.cv2.1.2.bias", "head.one_to_many_box.1.2.bias"),
        ("model.23.cv3.0.0.0.conv.weight", "head.one_to_many_cls.0.0.0.conv.weight"),
        ("model.23.one2one_cv2.2.2.weight", "head.one_to_one_box.2.2.weight"),
        ("model.23.one2one_cv3.2.2.weight", "head.one_to_one_cls.2.2.weight"),
    ],
)
def test_official_keys_map_to_native_names(official, native):
    assert upstream_to_native_key(official) == native


def test_convert_upstream_strict_loads_and_casts_to_float32():
    official = _official_layout(_state_dict("n"))
    assert is_upstream_state_dict(official)
    native = convert_upstream(official)
    assert all(v.dtype == torch.float32 for v in native.values() if v.is_floating_point())
    LibreYOLO26Model("n").load_state_dict(native, strict=True)


def test_upstream_recognizer_rejects_other_layouts():
    official = _official_layout(_state_dict("n"))
    distribution_head = dict(official)
    distribution_head["model.23.one2one_cv2.0.2.weight"] = torch.zeros(64, 16, 1, 1)
    assert not is_upstream_state_dict(distribution_head)
    assert not is_upstream_state_dict({**official, "model.24.conv.weight": torch.zeros(1)})
    assert not is_upstream_state_dict(_state_dict("n"))
    with pytest.raises(KeyError):
        convert_upstream({"model.24.conv.weight": torch.zeros(1)})


def test_exactly_one_family_claims_yolo26_tensors():
    sd = _state_dict("n")
    assert [cls for cls in BaseModel._registry if cls.can_load(sd)] == [LibreYOLO26]


def test_yolo26_rejects_yolo9_e2e_tensors():
    from libreyolo.models.yolo9_e2e.nn import LibreYOLO9E2EModel

    assert not LibreYOLO26.can_load(LibreYOLO9E2EModel(config="t").state_dict())


def test_factory_loads_converted_checkpoint_and_predicts(tmp_path):
    ckpt = wrap_libreyolo_checkpoint(
        _state_dict("n"), model_family="yolo26", size="n", task="detect",
        nc=80, names=build_class_names(80), imgsz=640,
    )
    path = tmp_path / "LibreYOLO26n.pt"
    torch.save(ckpt, path)

    model = LibreYOLO(str(path), device="cpu")
    assert type(model) is LibreYOLO26
    assert (model.size, model.nb_classes, model.task) == ("n", 80, "detect")
    for key, value in model.model.state_dict().items():
        assert torch.equal(value, ckpt["model"][key])

    image = Image.fromarray((np.random.default_rng(0).random((360, 500, 3)) * 255).astype(np.uint8))
    result = model.predict(image, conf=0.0)
    result = result[0] if isinstance(result, list) else result
    assert result.boxes is not None and len(result.boxes) <= 300


def test_factory_autoconverts_an_official_state_dict(tmp_path):
    path = tmp_path / "yolo26n-state.pt"
    torch.save(_official_layout(_state_dict("n")), path)

    model = LibreYOLO(str(path), device="cpu")
    assert type(model) is LibreYOLO26
    assert model.size == "n"


def test_train_and_export_are_not_supported():
    model = LibreYOLO26(size="n", device="cpu")
    with pytest.raises(NotImplementedError, match="inference-only"):
        model.train(data="coco8.yaml")
    with pytest.raises(NotImplementedError):
        model.export(format="onnx")


def test_missing_weights_point_to_the_converter():
    with pytest.raises(FileNotFoundError, match="convert_yolo26_weights.py"):
        LibreYOLO26.get_download_url("LibreYOLO26n.pt")
