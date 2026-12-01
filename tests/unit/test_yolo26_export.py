"""Unit tests for YOLO26 export to ONNX and TorchScript and the exported backends.

PR-gate safe: random weights, small canvases, CPU. The class biases are zeroed
so most anchors score near 0.5, which sends hundreds of overlapping boxes
through NMS and top-K. Parity on the converted official weights and real
images is ``weights/parity_yolo26_export.py``.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
import torch
from PIL import Image

from libreyolo import LibreYOLO, LibreYOLO26
from libreyolo.models.yolo26.export import YOLO26Runtime, read_runtime
from libreyolo.preprocess.yolo26 import Letterbox, preprocess_image

pytestmark = [pytest.mark.unit, pytest.mark.yolo26]

IMGSZ = 160
NAMES = {0: "cat", 1: "dog", 2: "bird"}
FORMATS = ["torchscript", pytest.param("onnx", marks=pytest.mark.onnx)]


def _model(end2end: bool) -> LibreYOLO26:
    torch.manual_seed(0)
    model = LibreYOLO26(None, size="n", nb_classes=3, device="cpu", end2end=end2end)
    model.model.eval()
    model.names = dict(NAMES)
    with torch.no_grad():
        for p in model.model.head.one_to_one_cls.parameters():
            p.add_(torch.randn_like(p) * 0.1)
        for tower in (*model.model.head.one_to_many_cls, *model.model.head.one_to_one_cls):
            tower[-1].bias.zero_()
    return model


@pytest.fixture(scope="module")
def image() -> Image.Image:
    rng = np.random.default_rng(0)
    return Image.fromarray(rng.integers(0, 256, (130, 200, 3), dtype=np.uint8))


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    """(format, end2end, canvas) -> (model, path), exported once per module."""
    cache = {}

    def get(fmt: str, end2end: bool, canvas: str):
        if fmt == "onnx":
            pytest.importorskip("onnxruntime")
        key = (fmt, end2end, canvas)
        if key not in cache:
            model = _model(end2end)
            out = tmp_path_factory.mktemp("yolo26") / f"m-{end2end}-{canvas}.{fmt}"
            cache[key] = (model, model.export(format=fmt, imgsz=IMGSZ, canvas=canvas, output_path=str(out)))
        return cache[key]

    return get


def _detections(results) -> tuple:
    return results.boxes.xyxy, results.boxes.conf, results.boxes.cls


def _assert_same_detections(got, want, *, exact: bool):
    got_boxes, got_scores, got_classes = got
    want_boxes, want_scores, want_classes = want
    assert len(want_scores) > 10, "the test model should produce many detections"
    assert torch.equal(got_classes, want_classes)
    if exact:
        assert torch.equal(got_boxes, want_boxes) and torch.equal(got_scores, want_scores)
    else:
        torch.testing.assert_close(got_boxes, want_boxes, atol=1e-3, rtol=1e-5)
        torch.testing.assert_close(got_scores, want_scores, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("canvas", ["fixed", "stride"])
@pytest.mark.parametrize("end2end", [False, True])
def test_backend_reads_branch_canvas_and_names_from_the_file(exported, fmt, canvas, end2end):
    _, path = exported(fmt, end2end, canvas)
    backend = LibreYOLO(path, device="cpu")
    assert backend.model_family == "yolo26"
    assert backend.yolo26 == YOLO26Runtime(end2end=end2end, canvas=canvas, stride=32)
    assert backend.names == NAMES
    assert backend.imgsz == IMGSZ


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("end2end", [False, True])
def test_exported_graph_equals_the_inference_network(exported, fmt, end2end):
    model, path = exported(fmt, end2end, "stride")
    backend = LibreYOLO(path, device="cpu")
    for height, width in ((IMGSZ, IMGSZ), (96, IMGSZ), (IMGSZ, 128)):
        x = torch.rand(1, 3, height, width)
        with torch.no_grad():
            want = model.inference_network()(x, end2end=end2end)["predictions"]
        got = torch.from_numpy(np.asarray(backend._run_inference(x.numpy())[0]))
        if fmt == "torchscript":
            assert torch.equal(got, want)
        else:
            torch.testing.assert_close(got, want, atol=1e-3, rtol=1e-5)


def _native_postprocess(model, raw, image, canvas):
    """Native YOLO26 postprocess of ``raw`` (a network output, or ``None`` for
    the model's own forward) on the canvas ``canvas`` names for ``image``."""
    x, _, size, letterbox = preprocess_image(image, input_size=IMGSZ, stride=32 if canvas == "stride" else None)
    # This 130 x 200 image: 128 x 160 on the stride canvas, the 160 square otherwise.
    assert letterbox.canvas == ((128, IMGSZ) if canvas == "stride" else (IMGSZ, IMGSZ))
    with torch.no_grad():
        output = model._forward(x) if raw is None else raw(x)
        det = model._postprocess(output, 0.25, 0.5, size, ratio=letterbox)
    return det["boxes"], det["scores"], det["classes"].float()


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("canvas", ["fixed", "stride"])
@pytest.mark.parametrize("end2end", [False, True])
def test_backend_predict_is_the_native_postprocess_of_the_graph(exported, image, fmt, canvas, end2end):
    """Exactly, for both runtimes: the backend draws the canvas the metadata
    names, runs the exported branch's selection and restores the boxes as
    native postprocessing does (graph output parity is the test above)."""
    model, path = exported(fmt, end2end, canvas)
    backend = LibreYOLO(path, device="cpu")

    def graph(x):
        return torch.from_numpy(np.asarray(backend._run_inference(x.numpy())[0]))

    want = _native_postprocess(model, graph, image, canvas)
    _assert_same_detections(_detections(backend(image)), want, exact=True)


@pytest.mark.parametrize("canvas", ["fixed", "stride"])
@pytest.mark.parametrize("end2end", [False, True])
def test_torchscript_predicts_as_the_native_model(exported, image, canvas, end2end):
    model, path = exported("torchscript", end2end, canvas)
    want = _native_postprocess(model, None, image, canvas)
    if canvas == "stride":
        assert all(torch.equal(a, b) for a, b in zip(_detections(model(image, imgsz=IMGSZ)), want))
    _assert_same_detections(_detections(LibreYOLO(path, device="cpu")(image)), want, exact=True)


def test_backend_selects_as_the_exported_branch_says(exported, image):
    model, path = exported("torchscript", False, "stride")
    backend = LibreYOLO(path, device="cpu")
    want = _detections(model(image, imgsz=IMGSZ))
    backend.yolo26 = dataclasses.replace(backend.yolo26, end2end=True)
    flipped = _detections(backend(image))
    assert len(flipped[1]) != len(want[1]) or not torch.equal(flipped[0], want[0])


def test_backend_defaults_to_the_native_predict_iou(exported, image):
    _, path = exported("torchscript", False, "stride")
    backend = LibreYOLO(path, device="cpu")
    default = _detections(backend(image))
    assert torch.equal(default[0], _detections(backend(image, iou=0.5))[0])
    assert len(default[1]) != len(_detections(backend(image, iou=0.3))[1])


def test_trace_follows_the_device_it_runs_on(exported, image):
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    _, path = exported("torchscript", False, "stride")
    cpu = _detections(LibreYOLO(path, device="cpu")(image))
    cuda = _detections(LibreYOLO(path, device="cuda")(image))
    assert torch.equal(cpu[2], cuda[2])
    torch.testing.assert_close(cuda[0], cpu[0], atol=1e-2, rtol=1e-4)


def test_export_rejects_an_unknown_canvas():
    with pytest.raises(ValueError, match="canvas must be one of"):
        LibreYOLO26(None, size="n", device="cpu").export(format="onnx", canvas="dynamic")


@pytest.mark.parametrize("fmt", ["openvino", "tensorrt", "ncnn", "tflite", "executorch"])
def test_unmeasured_formats_stay_blocked(fmt):
    with pytest.raises(NotImplementedError, match="not been run or measured"):
        LibreYOLO26(None, size="n", device="cpu").export(format=fmt)


@pytest.mark.parametrize(
    ("end2end", "canvas", "stride", "expected"),
    [
        ("true", "stride", "32", YOLO26Runtime(True, "stride", 32)),
        (False, "fixed", 32, YOLO26Runtime(False, "fixed", 32)),
    ],
)
def test_runtime_reads_onnx_strings_and_torchscript_values(end2end, canvas, stride, expected):
    assert read_runtime(end2end, canvas, stride) == expected
    assert expected.letterbox_stride == (32 if canvas == "stride" else None)


def test_runtime_refuses_metadata_without_the_branch():
    with pytest.raises(ValueError, match="lacks end2end"):
        read_runtime(None, "fixed", 32)


def test_letterbox_record_is_what_the_backend_restores_through(exported, image):
    _, path = exported("torchscript", False, "fixed")
    backend = LibreYOLO(path, device="cpu")
    _, _, _, letterbox = backend._preprocess(image, backend.imgsz, "auto")
    assert isinstance(letterbox, Letterbox) and letterbox.canvas == (IMGSZ, IMGSZ)
    with pytest.raises(TypeError, match="Letterbox"):
        backend._parse_yolo26([np.zeros((1, 7, 525), np.float32)], (200, 130), 0.25, 1.0, 0.5, 300, False)
