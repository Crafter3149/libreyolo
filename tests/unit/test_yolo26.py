"""Unit tests for LibreYOLO26 (YOLO26 detection and segmentation inference; training is test_yolo26_train.py).

PR-gate safe: no real weights, no network. Numerical parity against the
official checkpoints is ``weights/parity_yolo26.py`` (network) and
``weights/parity_yolo26_predict.py`` (``predict()`` and ``val()``); these
tests pin the layout those checkpoints need, the key mapping, decoding, the
letterbox and NMS rules the official predictor and validator follow, and the
factory.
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
    upstream_task,
    upstream_to_native_key,
)
from libreyolo.models.yolo26.nn import (
    NUM_MASKS,
    YOLO26_SIZES,
    LibreYOLO26Model,
    YOLO26Head,
    fused_network,
    official_memory_format,
)
from libreyolo.postprocess.yolo26 import PREDICT_MASKS, VAL_MASKS, canvas_masks, postprocess
from libreyolo.preprocess.yolo26 import Letterbox, ValBatch, val_batches, val_letterbox
from libreyolo.utils.serialization import build_class_names, wrap_libreyolo_checkpoint
from libreyolo.validation.preprocessors import YOLO26ValPreprocessor

pytestmark = [pytest.mark.unit, pytest.mark.yolo26]

# Parameter and state-tensor counts of the official yolo26{n,s,m,l,x}.pt
# and yolo26{n,s,m,l,x}-seg.pt.
OFFICIAL_COUNTS = {
    "detect": {
        "n": (2_572_280, 708),
        "s": (10_009_784, 708),
        "m": (21_896_248, 768),
        "l": (26_299_704, 1092),
        "x": (58_993_368, 1092),
    },
    "segment": {
        "n": (3_126_280, 844),
        "s": (11_505_800, 844),
        "m": (27_112_072, 904),
        "l": (31_515_528, 1228),
        "x": (70_693_800, 1228),
    },
}
TASKS = tuple(OFFICIAL_COUNTS)


@lru_cache(maxsize=None)
def _state_dict(size: str, task: str = "detect") -> dict:
    torch.manual_seed(0)
    return LibreYOLO26Model(size, task=task).state_dict()


def _official_layout(native: dict) -> dict:
    """Rename native keys back to the official ``model.<i>.`` names, in fp16."""
    inverse = {v: k for k, v in UPSTREAM_PREFIXES.items()}
    out = {}
    for key, value in native.items():
        prefix = next(p for p in inverse if key.startswith(p))
        out[inverse[prefix] + key[len(prefix):]] = value.half() if value.is_floating_point() else value
    return out


@pytest.mark.parametrize("task", TASKS)
@pytest.mark.parametrize("size", list(YOLO26_SIZES))
def test_every_size_has_the_official_parameter_layout(size, task):
    model = LibreYOLO26Model(size, task=task)
    n_params, n_tensors = OFFICIAL_COUNTS[task][size]
    assert sum(p.numel() for p in model.parameters()) == n_params
    assert len(model.state_dict()) == n_tensors


@pytest.mark.parametrize("task", TASKS)
@pytest.mark.parametrize("size", list(YOLO26_SIZES))
def test_detect_size_classes_and_task_from_tensors(size, task):
    sd = _state_dict(size, task)
    assert LibreYOLO26.detect_size(sd) == size
    assert LibreYOLO26.detect_nb_classes(sd) == 80
    assert LibreYOLO26.detect_checkpoint_task(sd) == task


@pytest.mark.parametrize(
    ("end2end", "box", "cls"),
    [(False, "one_to_many_box", "one_to_many_cls"), (True, "one_to_one_box", "one_to_one_cls")],
)
def test_eval_forward_decodes_the_selected_branch(end2end, box, cls):
    model = _model_with_distinct_branches()
    x = torch.rand(1, 3, 320, 320)
    with torch.no_grad():
        out = model(x, end2end=end2end)
        features = model.neck(*model.backbone(x))
        expected = YOLO26Head.branch(features, (getattr(model.head, box), getattr(model.head, cls)))
    assert out["predictions"].shape == (1, 84, 40 * 40 + 20 * 20 + 10 * 10)
    for got, want in zip(out["raw_outputs"], expected):
        torch.testing.assert_close(got, want)
    torch.testing.assert_close(out["predictions"], model.head.decode(expected))
    model.head.export = True
    with torch.no_grad():
        assert model(x, end2end=end2end).shape == (1, 84, 2100)


def _model_with_distinct_branches() -> LibreYOLO26Model:
    """A random network whose one-to-one branch no longer equals the one-to-many
    branch it is initialized from, as after training."""
    torch.manual_seed(0)
    model = LibreYOLO26Model("n").eval()
    with torch.no_grad():
        for p in model.head.one_to_one_cls.parameters():
            p.add_(torch.randn_like(p) * 0.1)
    return model


def test_branches_differ():
    model = _model_with_distinct_branches()
    x = torch.rand(1, 3, 64, 64)
    with torch.no_grad():
        assert not torch.equal(model(x)["predictions"], model(x, end2end=True)["predictions"])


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
    decoded = YOLO26Head((8, 8, 8), num_classes=2).decode(raw)
    expected_boxes = torch.tensor(
        [[(0.5 - 1) * s, (0.5 - 2) * s, (0.5 + 3) * s, (0.5 + 4) * s] for s in (8, 16, 32)]
    ).T
    torch.testing.assert_close(decoded[0, :4], expected_boxes)
    torch.testing.assert_close(decoded[0, 4:], torch.full((2, 3), 0.5))


def test_decode_uses_row_major_cell_order():
    level = torch.zeros(1, 5, 2, 3)  # H=2, W=3
    decoded = YOLO26Head((8, 8, 8), num_classes=1).decode([level, torch.zeros(1, 5, 1, 1), torch.zeros(1, 5, 1, 1)])
    centers_x = decoded[0, 0, :6] / 8
    centers_y = decoded[0, 1, :6] / 8
    assert centers_x.tolist() == [0.5, 1.5, 2.5, 0.5, 1.5, 2.5]
    assert centers_y.tolist() == [0.5, 0.5, 0.5, 1.5, 1.5, 1.5]


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA"))])
def test_cpu_trace_runs_at_other_canvases_and_devices(device):
    model = LibreYOLO26Model("n").eval()
    model.head.export = True
    with torch.no_grad():
        traced = torch.jit.trace(model, torch.rand(1, 3, 64, 64), check_trace=False)
        model.to(device)
        traced.to(device)
        x = torch.rand(1, 3, 96, 64, device=device)
        torch.testing.assert_close(traced(x), model(x))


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


def test_missing_weights_point_to_the_converter():
    with pytest.raises(FileNotFoundError, match="convert_yolo26_weights.py"):
        LibreYOLO26.get_download_url("LibreYOLO26n.pt")


def test_port_constants_are_declared_on_the_class():
    assert LibreYOLO26.__dict__["WEIGHT_EXT"] == ".pt"
    assert LibreYOLO26.__dict__["SUPPORTED_TASKS"][:2] == ("detect", "segment")
    assert {task: LibreYOLO26.__dict__["TASK_INPUT_SIZES"][task] for task in TASKS} == {
        task: {s: 640 for s in YOLO26_SIZES} for task in TASKS
    }


# =============================================================================
# Segmentation network: the detection network plus mask coefficients and prototypes
# =============================================================================


def _seg_model_with_distinct_branches() -> LibreYOLO26Model:
    torch.manual_seed(0)
    model = LibreYOLO26Model("n", task="segment").eval()
    with torch.no_grad():
        for p in model.head.one_to_one_mask.parameters():
            p.add_(torch.randn_like(p) * 0.1)
    return model


@pytest.mark.parametrize(("end2end", "mask"), [(False, "one_to_many_mask"), (True, "one_to_one_mask")])
def test_segment_eval_appends_the_branch_mask_coefficients_and_emits_prototypes(end2end, mask):
    model = _seg_model_with_distinct_branches()
    detect = LibreYOLO26Model("n").eval()
    detect.load_state_dict({k: v for k, v in model.state_dict().items() if k in detect.state_dict()})
    x = torch.rand(1, 3, 128, 160)
    with torch.no_grad():
        out = model(x, end2end=end2end)
        boxes_scores = detect(x, end2end=end2end)["predictions"]
        features = model.neck(*model.backbone(x))
        coefficients = torch.cat([tower(f).flatten(2) for tower, f in zip(getattr(model.head, mask), features)], 2)
    anchors = 16 * 20 + 8 * 10 + 4 * 5
    assert out["predictions"].shape == (1, 84 + NUM_MASKS, anchors)
    # The detection channels are the detection network's; the mask channels are raw tower outputs.
    torch.testing.assert_close(out["predictions"][:, :84], boxes_scores)
    torch.testing.assert_close(out["predictions"][:, 84:], coefficients)
    assert out["protos"].shape == (1, NUM_MASKS, 32, 40)
    model.head.export = True
    with torch.no_grad():
        predictions, protos = model(x, end2end=end2end)
    torch.testing.assert_close(predictions, out["predictions"])
    torch.testing.assert_close(protos, out["protos"])


def test_segment_prototypes_do_not_depend_on_the_branch():
    model = _seg_model_with_distinct_branches()
    x = torch.rand(1, 3, 64, 96)
    with torch.no_grad():
        assert not torch.equal(model(x)["predictions"], model(x, end2end=True)["predictions"])
        assert torch.equal(model(x)["protos"], model(x, end2end=True)["protos"])


def test_segment_training_forward_adds_prototypes_and_semantic_logits():
    model = LibreYOLO26Model("n", nb_classes=3, task="segment").train()
    out = model(torch.zeros(2, 3, 64, 96))
    assert set(out) == {"one_to_many", "one_to_one", "protos", "semantic"}
    assert [tuple(r.shape) for r in out["one_to_one"]] == [(2, 7 + NUM_MASKS, 8, 12), (2, 7 + NUM_MASKS, 4, 6), (2, 7 + NUM_MASKS, 2, 3)]
    assert out["protos"].shape == (2, NUM_MASKS, 16, 24)
    assert out["semantic"].shape == (2, 3, 8, 12)


def test_segment_fused_network_computes_the_loaded_one():
    model = _seg_model_with_distinct_branches()
    for module in model.modules():
        if isinstance(module, torch.nn.BatchNorm2d):
            module.running_mean.uniform_(-0.5, 0.5)
            module.running_var.uniform_(0.5, 2.0)
    fused = fused_network(model)
    assert _batchnorms(fused) == 0
    x = torch.rand(1, 3, 96, 128)
    with torch.no_grad():
        for end2end in (False, True):
            want, got = model(x, end2end=end2end), fused(x, end2end=end2end)
            torch.testing.assert_close(got["predictions"], want["predictions"], rtol=1e-4, atol=1e-4)
            torch.testing.assert_close(got["protos"], want["protos"], rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize(
    ("official", "native"),
    [
        ("model.23.cv4.0.0.conv.weight", "head.one_to_many_mask.0.0.conv.weight"),
        ("model.23.one2one_cv4.2.2.bias", "head.one_to_one_mask.2.2.bias"),
        ("model.23.proto.feat_refine.1.bn.running_var", "head.proto.feat_refine.1.bn.running_var"),
        ("model.23.proto.upsample.weight", "head.proto.upsample.weight"),
        ("model.23.proto.semseg.2.weight", "head.proto.semseg.2.weight"),
    ],
)
def test_official_segment_keys_map_to_native_names(official, native):
    assert upstream_to_native_key(official) == native


def test_convert_upstream_segment_strict_loads_and_names_the_task():
    official = _official_layout(_state_dict("n", "segment"))
    assert is_upstream_state_dict(official)
    assert upstream_task(official) == "segment"
    assert upstream_task(_official_layout(_state_dict("n"))) == "detect"
    LibreYOLO26Model("n", task="segment").load_state_dict(convert_upstream(official), strict=True)


def test_exactly_one_family_claims_yolo26_segment_tensors():
    sd = _state_dict("n", "segment")
    assert [cls for cls in BaseModel._registry if cls.can_load(sd)] == [LibreYOLO26]


@pytest.mark.parametrize("source", ["checkpoint", "official state dict"])
def test_factory_loads_a_segment_checkpoint_as_the_segment_task(tmp_path, source):
    if source == "checkpoint":
        payload = wrap_libreyolo_checkpoint(
            _state_dict("n", "segment"), model_family="yolo26", size="n", task="segment",
            nc=80, names=build_class_names(80), imgsz=640,
        )
        expected = payload["model"]
        path = tmp_path / "LibreYOLO26n-seg.pt"
    else:
        payload = _official_layout(_state_dict("n", "segment"))
        expected = convert_upstream(payload)
        path = tmp_path / "yolo26n-seg-state.pt"
    torch.save(payload, path)
    model = LibreYOLO(str(path), device="cpu")
    assert type(model) is LibreYOLO26
    assert (model.size, model.task) == ("n", "segment")
    assert model._is_segmentation
    for key, value in model.model.state_dict().items():
        assert torch.equal(value, expected[key])


@pytest.mark.parametrize(("held", "asked"), [("segment", "detect"), ("detect", "segment")])
def test_loading_a_checkpoint_into_the_other_task_names_the_task_it_holds(held, asked):
    model = LibreYOLO26(None, size="n", task=asked, device="cpu")
    with pytest.raises(RuntimeError, match=f"holds a {held} head"):
        model._validate_loaded_state_dict_for_task(_state_dict("n", held))


def test_missing_segment_weights_point_to_the_converter():
    with pytest.raises(FileNotFoundError, match="convert_yolo26_weights.py"):
        LibreYOLO26.get_download_url("LibreYOLO26n-seg.pt")


# =============================================================================
# Letterbox: the official predictor's and validator's placement rules
# =============================================================================


@pytest.mark.parametrize(
    ("hw", "resized", "canvas", "pad"),
    [
        # 1194 * 640/1536 = 497.5 rounds to 498; the canvas stops at 512.
        ((1194, 1536), (498, 640), (512, 640), (7, 0)),
        # 333 * 1.28 = 426.24 -> 426, padded to 448 with the odd pixel right.
        ((500, 333), (640, 426), (640, 448), (0, 11)),
        ((640, 640), (640, 640), (640, 640), (0, 0)),
    ],
)
def test_predict_letterbox_rounds_and_pads_to_the_next_stride(hw, resized, canvas, pad):
    placement = Letterbox.fit(*hw, 640, stride=32)
    assert (placement.resized, placement.canvas, placement.pad) == (resized, canvas, pad)
    assert placement.ratio == (resized[0] / hw[0], resized[1] / hw[1])


@pytest.mark.parametrize(
    ("hw", "resized", "pad"),
    [
        ((259, 500), (332, 640), (154, 0)),  # 259 * 1.28 = 331.52 rounds up
        ((281, 281), (640, 640), (0, 0)),  # 281 * 640/281 lands above 640: capped
    ],
)
def test_val_letterbox_rounds_up_on_the_full_canvas(hw, resized, pad):
    placement = val_letterbox(*hw, 640)
    assert (placement.resized, placement.canvas, placement.pad) == (resized, (640, 640), pad)


def test_letterbox_draws_the_resized_image_centered_on_gray():
    image = np.full((50, 100, 3), 7, dtype=np.uint8)
    canvas = Letterbox.fit(50, 100, 64).apply(image)
    assert canvas.shape == (64, 64, 3)
    assert (canvas[16:48] == 7).all()
    assert (canvas[:16] == 114).all() and (canvas[48:] == 114).all()


def test_letterbox_restore_maps_canvas_boxes_back_per_side():
    placement = Letterbox.fit(234, 500, 640, stride=32)  # resized 300 x 640, pad 10 on top
    (ratio_h, ratio_w), (top, left) = placement.ratio, placement.pad
    original = torch.tensor([[10.0, 20.0, 400.0, 200.0]])
    on_canvas = original * torch.tensor([ratio_w, ratio_h, ratio_w, ratio_h])
    on_canvas += torch.tensor([left, top, left, top])
    torch.testing.assert_close(placement.restore(on_canvas), original)


def test_val_preprocessor_draws_rgb_on_the_canvas_and_keeps_targets_in_original_pixels():
    preproc = YOLO26ValPreprocessor(img_size=(640, 640))
    bgr = np.zeros((259, 500, 3), dtype=np.uint8)
    bgr[..., 0] = 200  # blue
    targets = np.array([[50.0, 40.0, 150.0, 140.0, 3.0]], dtype=np.float32)
    for canvas, padded, top, left in (
        (*preproc(bgr, targets, (640, 640)), 154, 0),
        (*preproc.draw(bgr, targets, val_letterbox(259, 500, 640, canvas=(352, 672))), 10, 16),
    ):
        content = canvas[:, top : top + 332, left : left + 640]
        torch.testing.assert_close(torch.from_numpy(content[2]), torch.full((332, 640), 200 / 255))
        np.testing.assert_allclose(canvas[:, :top], 114 / 255, rtol=1e-6)
        ratio, off_x, off_y = preproc.letterbox_scale(259, 500, 640)
        restored = (padded[0, :4] - [off_x, off_y, off_x, off_y]) / ratio
        np.testing.assert_array_equal(restored, targets[0, :4])
        assert padded[0, 4] == 3 and not padded[1:].any()


# =============================================================================
# Postprocess: NMS (one-to-many) and top-K (one-to-one)
# =============================================================================


def _decoded(rows):
    """``(1, 4 + nc, A)`` from per-anchor ``(box, scores)`` rows."""
    return torch.tensor([list(box) + list(scores) for box, scores in rows]).T.unsqueeze(0)


# Anchors 0 and 1 overlap at IoU 90 / 110 = 0.82; anchor 2 lies elsewhere.
_ROWS = [
    ((0, 0, 10, 10), (0.9, 0.6)),
    ((1, 0, 11, 10), (0.8, 0.1)),
    ((50, 50, 60, 60), (0.25, 0.3)),
]


def test_nms_suppresses_overlaps_of_one_class_above_iou():
    out = postprocess(_decoded(_ROWS), conf_thres=0.25, iou_thres=0.7)
    # Anchor 1 is suppressed by anchor 0; anchor 2's best class is 1.
    assert out["scores"].tolist() == pytest.approx([0.9, 0.3])
    assert out["classes"].tolist() == [0, 1]
    loose = postprocess(_decoded(_ROWS), conf_thres=0.25, iou_thres=0.9)
    assert loose["num_detections"] == 3


def _class_score_pairs(out) -> list:
    return sorted((c, round(s, 4)) for c, s in zip(out["classes"].tolist(), out["scores"].tolist()))


def test_nms_multi_label_lets_an_anchor_enter_once_per_class():
    single = postprocess(_decoded(_ROWS), conf_thres=0.2, iou_thres=0.7)
    multi = postprocess(_decoded(_ROWS), conf_thres=0.2, iou_thres=0.7, multi_label=True)
    assert _class_score_pairs(single) == [(0, 0.9), (1, 0.3)]
    # Anchor 0 also enters as class 1 (0.6); anchor 2 also as class 0 (0.25).
    assert _class_score_pairs(multi) == [(0, 0.25), (0, 0.9), (1, 0.3), (1, 0.6)]


def test_one_to_one_keeps_overlaps_and_the_top_pairs():
    out = postprocess(_decoded(_ROWS), conf_thres=0.25, end2end=True, max_det=3)
    assert out["scores"].tolist() == pytest.approx([0.9, 0.8, 0.6])
    assert out["classes"].tolist() == [0, 0, 1]
    torch.testing.assert_close(out["boxes"][2], torch.tensor([0.0, 0.0, 10.0, 10.0]))


def test_postprocess_maps_boxes_through_the_letterbox_and_clips():
    placement = Letterbox.fit(320, 640, 640, stride=32)  # ratio 1, pad 0
    rows = [((-5, 10, 700, 50), (0.9,))]
    out = postprocess(_decoded(rows), letterbox=placement, original_size=(640, 320))
    torch.testing.assert_close(out["boxes"][0], torch.tensor([0.0, 10.0, 640.0, 50.0]))


@pytest.mark.parametrize("end2end", [False, True])
def test_half_precision_predictions_are_postprocessed_in_float32(end2end):
    placement = Letterbox.fit(853, 1280, 640, stride=32)
    half = _decoded([((300.3, 200.7, 600.9, 500.1), (0.9,)), ((10.2, 20.6, 90.4, 80.8), (0.6,))]).half()
    kwargs = {"letterbox": placement, "original_size": (1280, 853), "end2end": end2end}
    out, reference = postprocess(half, **kwargs), postprocess(half.float(), **kwargs)
    assert out["boxes"].dtype == out["scores"].dtype == torch.float32
    torch.testing.assert_close(out["boxes"], reference["boxes"], rtol=0, atol=0)


# =============================================================================
# LibreYOLO26: the end2end switch and the official defaults
# =============================================================================


def _random_model(**kwargs) -> LibreYOLO26:
    model = LibreYOLO26(size="n", device="cpu", **kwargs)
    model.model.eval()
    return model


def _biased_model(**kwargs) -> LibreYOLO26:
    """Random network whose one-to-one classes all fire and one-to-many ones never do."""
    model = _random_model(**kwargs)
    with torch.no_grad():
        for towers, bias in ((model.model.head.one_to_one_cls, 10.0), (model.model.head.one_to_many_cls, -10.0)):
            for tower in towers:
                tower[2].weight.zero_()
                tower[2].bias.fill_(bias)
    return model


def test_end2end_selects_the_one_to_one_branch():
    image = Image.new("RGB", (320, 320))
    assert len(_biased_model().predict(image).boxes) == 0
    assert len(_biased_model(end2end=True).predict(image, max_det=7).boxes) == 7
    model = _biased_model()
    model.end2end = True
    assert len(model.predict(image, max_det=7).boxes) == 7


def test_end2end_must_be_a_bool():
    with pytest.raises(TypeError, match="end2end"):
        LibreYOLO26(size="n", device="cpu", end2end="yes")


def test_predict_runs_on_the_smallest_stride_canvas():
    model = _random_model()
    shapes = []
    model.inference_network().register_forward_pre_hook(lambda mod, args: shapes.append(tuple(args[0].shape)))
    model.predict(Image.new("RGB", (1536, 1194)))
    assert shapes == [(1, 3, 512, 640)]


def test_predict_defaults_to_the_official_nms_iou(monkeypatch):
    # Two class-0 boxes at IoU 0.6: suppressed at the official 0.5, kept at 0.7.
    rows = [((0, 0, 100, 100), (0.9,)), ((0, 25, 100, 125), (0.8,))]
    model = _random_model(nb_classes=1)
    monkeypatch.setattr(model, "_forward", lambda x: {"predictions": _decoded(rows)})
    image = Image.new("RGB", (640, 640))
    assert len(model.predict(image).boxes) == 1
    assert len(model.predict(image, iou=0.7).boxes) == 2


# =============================================================================
# Conv+BatchNorm fusion: the network inference runs
# =============================================================================


def _model_with_trained_batchnorm(**kwargs) -> LibreYOLO26:
    """Random network whose BatchNorm layers hold non-trivial statistics, so folding them matters."""
    model = _random_model(**kwargs)
    generator = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for bn in (m for m in model.model.modules() if isinstance(m, torch.nn.BatchNorm2d)):
            for tensor, low, high in ((bn.running_mean, -0.5, 0.5), (bn.running_var, 0.5, 2.0),
                                      (bn.weight, 0.5, 1.5), (bn.bias, -0.2, 0.2)):
                tensor.copy_(torch.empty(tensor.shape).uniform_(low, high, generator=generator))
    return model


def _batchnorms(network: torch.nn.Module) -> int:
    return sum(isinstance(m, torch.nn.BatchNorm2d) for m in network.modules())


def _input(height: int = 128, width: int = 160) -> torch.Tensor:
    return torch.rand((1, 3, height, width), generator=torch.Generator().manual_seed(1))


@pytest.mark.parametrize("end2end", [False, True])
def test_inference_runs_a_fused_network_that_computes_the_loaded_one(end2end):
    model = _model_with_trained_batchnorm(end2end=end2end)
    fused = model.inference_network()
    assert fused is not model.model
    assert _batchnorms(model.model) > 0 and _batchnorms(fused) == 0
    x = _input()
    with torch.no_grad():
        ran = model._forward(x)["predictions"]
        unfused = model.model(x, end2end=end2end)["predictions"]
    torch.testing.assert_close(ran, fused(x, end2end=end2end)["predictions"], rtol=0, atol=0)
    torch.testing.assert_close(ran, unfused, rtol=1e-4, atol=1e-3)


def test_fusion_leaves_the_checkpoint_network_and_saved_file_unfused(tmp_path):
    model = _model_with_trained_batchnorm()
    before = {k: v.clone() for k, v in model.model.state_dict().items()}
    model.predict(Image.new("RGB", (200, 160)))
    after = model.model.state_dict()
    assert before.keys() == after.keys() and all(torch.equal(before[k], after[k]) for k in before)

    saved = torch.load(model.save(str(tmp_path / "LibreYOLO26n.pt")), map_location="cpu", weights_only=False)
    fresh = LibreYOLO26Model("n")
    fresh.load_state_dict(saved["model"], strict=True)
    assert all(torch.equal(saved["model"][k], before[k]) for k in before)


def test_fuse_false_runs_the_loaded_network():
    model = _model_with_trained_batchnorm(fuse=False)
    assert model.inference_network() is model.model
    x = _input()
    with torch.no_grad():
        torch.testing.assert_close(
            model._forward(x)["predictions"], model.model(x)["predictions"], rtol=0, atol=0
        )
    model.fuse = True
    assert _batchnorms(model.inference_network()) == 0


def test_fuse_must_be_a_bool():
    with pytest.raises(TypeError, match="fuse"):
        LibreYOLO26(size="n", device="cpu", fuse=1)


def test_fused_network_follows_changes_to_the_loaded_one():
    model = _model_with_trained_batchnorm()
    first = model.inference_network()
    assert model.inference_network() is first  # built once while nothing changes
    with torch.no_grad():
        model.model.backbone.stem.bn.running_mean.add_(0.25)
    rebuilt = model.inference_network()
    assert rebuilt is not first
    x = _input()
    with torch.no_grad():
        expected = fused_network(model.model)(x)["predictions"]
        torch.testing.assert_close(rebuilt(x)["predictions"], expected, rtol=0, atol=0)
        assert not torch.equal(first(x)["predictions"], expected)


def test_training_mode_runs_the_loaded_network():
    model = _model_with_trained_batchnorm()
    model.model.train()
    assert model.inference_network() is model.model


def test_layer_hooks_see_the_forward_inference_runs():
    model = _model_with_trained_batchnorm()
    seen = []
    model._get_available_layers()["backbone_psa"].register_forward_hook(lambda m, i, o: seen.append(o.shape))
    model.predict(Image.new("RGB", (320, 320)))
    assert len(seen) == 1


@pytest.mark.parametrize(
    ("device", "machine", "system", "mkldnn", "channels_last"),
    [
        ("cpu", "AMD64", "Windows", True, True),
        ("cpu", "x86_64", "Linux", True, True),
        ("cpu", "x86_64", "Linux", False, False),
        ("cpu", "arm64", "Darwin", True, False),
        ("cpu", "x86_64", "Darwin", True, False),
        ("cuda", "x86_64", "Linux", True, False),
    ],
)
def test_fused_network_takes_the_official_memory_layout(monkeypatch, device, machine, system, mkldnn, channels_last):
    from libreyolo.models.yolo26 import nn as yolo26_nn

    monkeypatch.setattr(yolo26_nn.platform, "machine", lambda: machine)
    monkeypatch.setattr(yolo26_nn.platform, "system", lambda: system)
    monkeypatch.setattr(yolo26_nn.torch.backends.mkldnn, "is_available", lambda: mkldnn)
    expected = torch.channels_last if channels_last else torch.contiguous_format
    assert official_memory_format(torch.device(device)) == expected


# =============================================================================
# Validation batches: the official validator's per-batch canvases
# =============================================================================


def test_val_batches_sort_by_aspect_and_give_each_batch_its_canvas():
    # Aspect ratios (height / width): 0.75, 1.0, 0.492, 1.499, 1.333.
    sizes = [(480, 640), (500, 500), (315, 640), (640, 427), (640, 480)]
    batches = val_batches(sizes, 2, 640)
    assert [batch.indices for batch in batches] == [(2, 0), (1, 4), (3,)]
    # Wide batch: ceil(0.75 * 20 + 0.5) = 16 strides high, ceil(20.5) = 21 wide.
    # Mixed batch: the 21-stride square. Tall batch: ceil(20 / 1.499 + 0.5) = 14 wide.
    assert [batch.canvas for batch in batches] == [(512, 672), (672, 672), (672, 448)]


def test_val_batches_place_each_image_centered_on_its_batch_canvas():
    # The official validator's record for 000000001490.jpg (315 x 640) in a
    # batch drawn on 448 x 672: content rows 66..381, columns 16..656.
    placement = val_letterbox(315, 640, 640, canvas=(448, 672))
    assert (placement.resized, placement.pad, placement.ratio) == ((315, 640), (66, 16), (1.0, 1.0))
    # Alone in a batch it gets ceil(315 / 640 * 20 + 0.5) = 11 strides of height.
    (batch,) = val_batches([(315, 640)], 1, 640)
    assert (batch.canvas, batch.letterboxes[0].pad) == ((352, 672), (18, 16))
    (batch,) = val_batches([(259, 500)], 1, 640)
    assert batch.letterboxes[0].resized == (332, 640)  # 259 * 1.28 = 331.52 rounds up


def test_val_batches_follow_the_paths_not_the_dataset_order():
    # Ties in aspect ratio: the order depends on how the images are listed
    # before the (unstable) sort, which the paths fix, not the dataset order.
    sizes = [(480, 640)] * 20 + [(240, 640)] * 20
    paths = [f"{i:03d}.jpg" for i in range(40)]
    shuffled = list(np.random.default_rng(0).permutation(40))

    def path_order(sizes, paths):
        return [paths[i] for batch in val_batches(sizes, 16, 640, paths=paths) for i in batch.indices]

    assert path_order(sizes, paths) == path_order([sizes[i] for i in shuffled], [paths[i] for i in shuffled])


def test_val_batches_without_rect_keep_order_on_the_square():
    sizes = [(480, 640), (640, 427), (315, 640)]
    batches = val_batches(sizes, 2, 640, rect=False)
    assert [batch.indices for batch in batches] == [(0, 1), (2,)]
    assert {batch.canvas for batch in batches} == {(640, 640)}
    assert batches[1].letterboxes[0].pad == (162, 0)  # (640 - 315) // 2


def test_a_batch_holds_one_canvas_and_one_placement_per_image():
    a, b = val_letterbox(480, 640, 640), val_letterbox(480, 640, 640, canvas=(512, 672))
    with pytest.raises(ValueError, match="same canvas"):
        ValBatch((0, 1), (a, b))
    with pytest.raises(ValueError, match="one placement per image"):
        ValBatch((0, 1), (a,))
    with pytest.raises(ValueError, match="cannot hold"):
        val_letterbox(480, 640, 640, canvas=(448, 640))
    with pytest.raises(ValueError, match="placement is for"):
        a.apply(np.zeros((481, 640, 3), dtype=np.uint8))


def _yolo_val_split(root, sizes, label: str = "0 0.5 0.5 0.5 0.5"):
    """A YOLO-format val split: one flat gray image per size, each holding one class-0
    object, by default the box of the image's central half."""
    import cv2

    images, labels = root / "images" / "val", root / "labels" / "val"
    images.mkdir(parents=True)
    labels.mkdir(parents=True)
    for i, (height, width) in enumerate(sizes):
        cv2.imwrite(str(images / f"{i}.png"), np.full((height, width, 3), 30 + 40 * i, np.uint8))
        (labels / f"{i}.txt").write_text(label + "\n")
    data = root / "data.yaml"
    data.write_text(f"path: {root.as_posix()}\nval: images/val\nnames:\n  0: thing\n")
    return data


def _box_on_drawn_content(images):
    """Detections at the label box of each image, located from the drawn pixels alone."""
    content = (images - 114 / 255).abs().amax(dim=1) > 1e-3  # (B, H, W)
    rows, cols = content.any(dim=2), content.any(dim=1)
    boxes = []
    for r, c in zip(rows, cols):
        top, bottom = r.nonzero()[[0, -1]].flatten().tolist()
        left, right = c.nonzero()[[0, -1]].flatten().tolist()
        h, w = bottom + 1 - top, right + 1 - left
        boxes.append([left + w / 4, top + h / 4, left + 3 * w / 4, top + 3 * h / 4, 0.9])
    return torch.tensor(boxes).unsqueeze(-1)  # (B, 4 + 1 class, 1 anchor)


@pytest.mark.parametrize(
    ("rect", "canvases"),
    [(True, [(512, 672), (672, 672)]), (False, [(640, 640), (640, 640)])],
)
def test_val_draws_each_batch_on_its_canvas_and_restores_through_it(tmp_path, monkeypatch, rect, canvases):
    # Aspects 0.75, 0.492, 1.499, 1.0: batches (1, 0) all wide and (3, 2) mixed.
    data = _yolo_val_split(tmp_path / "data", [(480, 640), (315, 640), (640, 427), (500, 500)])
    model = _random_model(nb_classes=1)
    ran = []

    def forward(images):
        if images.any():  # skip the validator's all-zero warmup passes
            ran.append(tuple(images.shape[-2:]))
        return {"predictions": _box_on_drawn_content(images)}

    monkeypatch.setattr(model, "_forward", forward)
    metrics = model.val(
        data=str(data), batch=2, workers=0, rect=rect, verbose=False,
        project=str(tmp_path / "runs"), name="val",
    )
    assert ran == canvases
    assert metrics["metrics/mAP50-95"] > 0.99


def test_val_rect_must_be_a_bool(tmp_path):
    with pytest.raises(TypeError, match="rect"):
        _random_model().val(data=str(tmp_path / "data.yaml"), rect="no")


# =============================================================================
# Segmentation postprocessing: canvas masks, the mask rules, the letterbox restore
# =============================================================================


def _seg_output(boxes_scores, coefficients, protos):
    """A decoded segmentation output: ``(1, 4 + nc + 32, A)`` predictions and ``(1, 32, Hp, Wp)`` prototypes."""
    predictions = torch.cat((torch.as_tensor(boxes_scores, dtype=torch.float32).T, torch.as_tensor(coefficients, dtype=torch.float32).T))
    return {"predictions": predictions[None], "protos": torch.as_tensor(protos, dtype=torch.float32)[None]}


def _one_hot_protos(height: int = 8, width: int = 8) -> torch.Tensor:
    """Prototype 0 is +1 on the left half and -1 on the right half; the others are 0."""
    protos = torch.zeros(NUM_MASKS, height, width)
    protos[0, :, : width // 2] = 1.0
    protos[0, :, width // 2 :] = -1.0
    return protos


def test_canvas_mask_is_the_positive_upsampled_sum_inside_the_box():
    protos = _one_hot_protos()  # canvas 32 x 32
    coefficients = torch.zeros(2, NUM_MASKS)
    coefficients[0, 0] = 1.0  # left half positive
    coefficients[1, 0] = -1.0  # right half positive
    boxes = torch.tensor([[2.0, 4.0, 30.0, 20.0], [0.0, 0.0, 32.0, 32.0]])
    masks = canvas_masks(protos, coefficients, boxes)
    assert masks.shape == (2, 32, 32) and masks.dtype == torch.uint8
    expected = torch.zeros(2, 32, 32, dtype=torch.uint8)
    expected[0, 4:20, 2:16] = 1  # left half, inside the box
    expected[1, :, 16:] = 1
    assert torch.equal(masks, expected)


def test_canvas_masks_do_not_depend_on_the_chunk_size(monkeypatch):
    import libreyolo.postprocess.yolo26 as post

    generator = torch.Generator().manual_seed(0)
    protos = torch.randn(NUM_MASKS, 16, 20, generator=generator)
    coefficients = torch.randn(7, NUM_MASKS, generator=generator)
    boxes = torch.tensor([[3.0, 5.0, 70.0, 60.0]]).repeat(7, 1)
    whole = canvas_masks(protos, coefficients, boxes)
    monkeypatch.setattr(post, "MASK_CHUNK_PIXELS", 1)
    assert torch.equal(post.canvas_masks(protos, coefficients, boxes), whole)


def test_restore_masks_cuts_the_drawn_span_and_resizes_it():
    letterbox = Letterbox.fit(20, 40, 32)  # resized (16, 32) on the 32 x 32 canvas, pad (8, 0)
    assert (letterbox.resized, letterbox.pad) == ((16, 32), (8, 0))
    canvas = torch.zeros(1, 32, 32, dtype=torch.uint8)
    canvas[0, 8:24, :16] = 1  # the left half of the drawn image
    restored = letterbox.restore_masks(canvas)
    assert restored.shape == (1, 20, 40) and restored.dtype == torch.float32
    assert torch.equal(restored[0, :, :19] > 0.5, torch.ones(20, 19, dtype=torch.bool))
    assert not (restored[0, :, 21:] > 0).any()
    # A span already at the original size is returned unchanged.
    same = Letterbox.fit(16, 32, 32)
    assert torch.equal(same.restore_masks(canvas), canvas[:, 8:24].float())


def test_predict_and_val_mask_rules_binarize_a_blended_edge_differently():
    letterbox = Letterbox.fit(48, 48, 32)  # upsampled 1.5x: edges blend
    canvas = torch.zeros(1, 32, 32, dtype=torch.uint8)
    canvas[0, 4:20, 4:20] = 1
    values = letterbox.restore_masks(canvas)
    assert ((values > 0) & (values < 1)).any()
    predict, val = PREDICT_MASKS.binarize(values), VAL_MASKS.binarize(values)
    assert torch.equal(predict, values > 0.5) and torch.equal(val, values >= 1.0)
    assert int(val.sum()) < int(predict.sum())


@pytest.mark.parametrize("end2end", [False, True])
def test_segment_postprocess_returns_masks_on_the_original_image(end2end):
    protos = _one_hot_protos(16, 16)  # canvas 64 x 64
    # anchor 0: class 0, left-half mask; anchor 1: class 1, right-half mask; anchor 2: below conf.
    boxes_scores = [[0, 0, 64, 64, 0.9, 0.0], [32, 0, 64, 64, 0.0, 0.8], [0, 0, 8, 8, 0.1, 0.1]]
    coefficients = torch.zeros(3, NUM_MASKS)
    coefficients[0, 0], coefficients[1, 0] = 1.0, -1.0
    letterbox = Letterbox.fit(32, 64, 64)  # resized (32, 64), pad (16, 0)
    out = postprocess(
        _seg_output(boxes_scores, coefficients, protos), conf_thres=0.25, iou_thres=0.5,
        letterbox=letterbox, original_size=(64, 32), end2end=end2end,
    )
    assert out["num_detections"] == 2 and out["classes"].tolist() == [0, 1]
    masks = out["masks"]
    assert masks.shape == (2, 32, 64) and masks.dtype == torch.bool
    assert masks[0, :, :32].all() and not masks[0, :, 32:].any()
    assert masks[1, :, 32:].all() and not masks[1, :, :32].any()


def test_predict_drops_detections_whose_mask_is_empty_and_val_keeps_them():
    protos = _one_hot_protos(16, 16)
    boxes_scores = [[0, 0, 64, 64, 0.9], [0, 0, 64, 63, 0.8]]  # IoU 0.984
    coefficients = torch.zeros(2, NUM_MASKS)
    coefficients[0, 0] = 1.0  # second detection: all-zero logits, no positive pixel
    output = _seg_output(boxes_scores, coefficients, protos)
    letterbox = Letterbox.fit(64, 64, 64)
    kwargs = dict(conf_thres=0.25, iou_thres=0.99, letterbox=letterbox, original_size=(64, 64), multi_label=True)
    assert postprocess(output, masks=PREDICT_MASKS, **kwargs)["num_detections"] == 1
    kept = postprocess(output, masks=VAL_MASKS, **kwargs)
    assert kept["num_detections"] == 2 and not kept["masks"][1].any()


def test_segment_postprocess_without_detections_returns_empty_masks():
    out = postprocess(
        _seg_output([[0, 0, 8, 8, 0.1]], torch.zeros(1, NUM_MASKS), _one_hot_protos()),
        conf_thres=0.25, letterbox=Letterbox.fit(30, 40, 32), original_size=(40, 30),
    )
    assert out["num_detections"] == 0 and out["masks"].shape == (0, 30, 40)


def test_segment_predict_returns_boolean_masks_aligned_with_boxes():
    torch.manual_seed(0)
    model = _random_model(task="segment")
    image = Image.fromarray((np.random.default_rng(0).random((150, 200, 3)) * 255).astype(np.uint8))
    result = model.predict(image, conf=0.0, max_det=20)
    assert len(result.boxes) > 0
    assert result.masks is not None
    assert result.masks.data.shape == (len(result.boxes), 150, 200)
    assert result.masks.data.dtype == torch.bool
    assert all(m.any() for m in result.masks.data)  # predict keeps only detections with a mask


def test_detection_predict_has_no_masks():
    model = _random_model()
    image = Image.fromarray(np.zeros((64, 64, 3), dtype=np.uint8))
    assert model.predict(image, conf=0.0, max_det=5).masks is None


# =============================================================================
# Segmentation validation
# =============================================================================


@pytest.mark.parametrize(("task", "validator"), [("detect", "YOLO26Validator"), ("segment", "YOLO26SegValidator")])
def test_val_picks_the_validator_of_the_task(tmp_path, monkeypatch, task, validator):
    import libreyolo.models.base.model as base

    model = _random_model(task=task)
    seen = {}

    def stop(self, *args, **kwargs):
        seen["validator"] = self.validator_class
        raise RuntimeError("stop")

    monkeypatch.setattr(base.BaseModel, "val", stop)
    with pytest.raises(RuntimeError, match="stop"):
        model.val(data=str(tmp_path / "data.yaml"))
    assert seen["validator"].func.__name__ == validator


def test_segment_val_scores_boxes_and_masks_on_the_official_batches(tmp_path, monkeypatch):
    # The label is the polygon of the box the forward predicts; its mask fills that box.
    square = "0 0.25 0.25 0.75 0.25 0.75 0.75 0.25 0.75"
    data = _yolo_val_split(tmp_path / "data", [(480, 640), (315, 640), (640, 427), (500, 500)], label=square)
    model = _random_model(nb_classes=1, task="segment")
    rules = []

    def forward(images):
        batch, _, height, width = images.shape
        coefficients = torch.zeros(batch, NUM_MASKS, 1)
        coefficients[:, 0] = 1.0
        protos = torch.zeros(batch, NUM_MASKS, height // 4, width // 4)
        protos[:, 0] = 1.0  # positive everywhere: the mask is the box
        predictions = torch.cat((_box_on_drawn_content(images), coefficients), dim=1)
        return {"predictions": predictions, "protos": protos}

    postprocess = model._postprocess

    def recording(*args, **kwargs):
        rules.append(kwargs.get("masks"))
        return postprocess(*args, **kwargs)

    monkeypatch.setattr(model, "_forward", forward)
    monkeypatch.setattr(model, "_postprocess", recording)
    metrics = model.val(
        data=str(data), batch=2, workers=0, verbose=False, project=str(tmp_path / "runs"), name="val",
    )
    assert rules and all(rule is VAL_MASKS for rule in rules)
    assert metrics["metrics/mAP50(B)"] > 0.99
    assert metrics["metrics/mAP50(M)"] > 0.99
    assert metrics["metrics/mAP50-95(M)"] > 0.8
