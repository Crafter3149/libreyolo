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


def _model(end2end: bool, task: str = "detect") -> LibreYOLO26:
    torch.manual_seed(0)
    model = LibreYOLO26(None, size="n", nb_classes=3, device="cpu", end2end=end2end, task=task)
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
    """(format, end2end, canvas, task) -> (model, path), exported once per module."""
    cache = {}

    def get(fmt: str, end2end: bool, canvas: str, task: str = "detect"):
        if fmt == "onnx":
            pytest.importorskip("onnxruntime")
        key = (fmt, end2end, canvas, task)
        if key not in cache:
            model = _model(end2end, task)
            out = tmp_path_factory.mktemp("yolo26") / f"m-{task}-{end2end}-{canvas}.{fmt}"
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


@pytest.mark.parametrize("task", ["detect", "segment"])
@pytest.mark.parametrize("fmt", ["openvino", "tensorrt", "ncnn", "tflite", "executorch"])
def test_unmeasured_formats_stay_blocked(fmt, task):
    with pytest.raises(NotImplementedError, match="not been run or measured"):
        LibreYOLO26(None, size="n", device="cpu", task=task).export(format=fmt)


@pytest.mark.parametrize("task", ["detect", "segment"])
def test_every_format_but_onnx_and_torchscript_is_blocked(task):
    from libreyolo.export.support import EXPORT_FORMATS, get_support

    statuses = {fmt: get_support("yolo26", task, fmt).tier for fmt in EXPORT_FORMATS}
    assert statuses == {fmt: "validated" if fmt in ("onnx", "torchscript") else "blocked" for fmt in EXPORT_FORMATS}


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


# =============================================================================
# Segmentation: two outputs, masks through the backends
# =============================================================================


def test_onnx_outputs_of_detection_keep_their_name_and_axes():
    from libreyolo.models.yolo26.export import onnx_outputs

    assert onnx_outputs("detect", "fixed", False) == (["output"], None)
    assert onnx_outputs("detect", "fixed", True) == (["output"], {"images": {0: "batch"}, "output": {0: "batch"}})
    assert onnx_outputs("detect", "stride", False) == (
        ["output"], {"images": {2: "height", 3: "width"}, "output": {2: "anchors"}}
    )


@pytest.mark.onnx
@pytest.mark.parametrize(("canvas", "free"), [("fixed", False), ("stride", True)])
def test_segment_onnx_names_two_outputs_whose_canvas_axes_follow_the_policy(exported, canvas, free):
    onnx = pytest.importorskip("onnx")
    _, path = exported("onnx", False, canvas, "segment")
    graph = onnx.load(path).graph
    shapes = {
        value.name: [d.dim_param or d.dim_value for d in value.type.tensor_type.shape.dim]
        for value in (*graph.input, *graph.output)
    }
    assert [output.name for output in graph.output] == ["output", "protos"]
    # export() defaults to a dynamic batch.
    if free:
        assert shapes["images"] == ["batch", 3, "height", "width"]
        assert shapes["protos"] == ["batch", 32, "proto_height", "proto_width"]
        assert shapes["output"][::2] == ["batch", "anchors"]
    else:
        assert shapes["images"] == ["batch", 3, IMGSZ, IMGSZ]
        assert shapes["protos"] == ["batch", 32, IMGSZ // 4, IMGSZ // 4]
        assert shapes["output"][0] == "batch" and "anchors" not in shapes["output"]
    metadata = {p.key: p.value for p in onnx.load(path).metadata_props}
    assert metadata["task"] == "segment" and metadata["canvas"] == canvas


@pytest.mark.parametrize("fmt", FORMATS)
def test_backend_reads_the_segment_task_from_the_file(exported, fmt):
    _, path = exported(fmt, False, "stride", "segment")
    backend = LibreYOLO(path, device="cpu")
    assert backend.task == "segment" and backend.names == NAMES


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("end2end", [False, True])
def test_exported_segment_graph_equals_the_inference_network(exported, fmt, end2end):
    model, path = exported(fmt, end2end, "stride", "segment")
    backend = LibreYOLO(path, device="cpu")
    for height, width in ((IMGSZ, IMGSZ), (96, IMGSZ), (IMGSZ, 128)):
        x = torch.rand(1, 3, height, width)
        with torch.no_grad():
            out = model.inference_network()(x, end2end=end2end)
        got = [torch.from_numpy(np.asarray(o)) for o in backend._run_inference(x.numpy())]
        assert [tuple(g.shape) for g in got] == [tuple(out["predictions"].shape), (1, 32, height // 4, width // 4)]
        for g, want in zip(got, (out["predictions"], out["protos"])):
            if fmt == "torchscript":
                assert torch.equal(g, want)
            else:
                torch.testing.assert_close(g, want, atol=1e-3, rtol=1e-5)


def _segments(results) -> tuple:
    return (*_detections(results), results.masks.data)


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("canvas", ["fixed", "stride"])
@pytest.mark.parametrize("end2end", [False, True])
def test_backend_segment_predict_is_the_native_postprocess_of_the_graph(exported, image, fmt, canvas, end2end):
    """Boxes, scores, classes and original-image masks, exactly, for both runtimes."""
    model, path = exported(fmt, end2end, canvas, "segment")
    backend = LibreYOLO(path, device="cpu")

    def graph(x):
        predictions, protos = (torch.from_numpy(np.asarray(o)) for o in backend._run_inference(x.numpy()))
        return {"predictions": predictions, "protos": protos}

    x, _, size, letterbox = preprocess_image(image, input_size=IMGSZ, stride=32 if canvas == "stride" else None)
    with torch.no_grad():
        want = model._postprocess(graph(x), 0.25, 0.5, size, ratio=letterbox)
    got = _segments(backend(image))
    _assert_same_detections(got[:3], (want["boxes"], want["scores"], want["classes"].float()), exact=True)
    assert got[3].shape == (len(want["scores"]), 130, 200) and torch.equal(got[3], want["masks"])
    assert got[3].flatten(1).any(1).sum() > 10, "the test model should draw many masks"


@pytest.mark.parametrize("end2end", [False, True])
def test_torchscript_segments_as_the_native_model(exported, image, end2end):
    model, path = exported("torchscript", end2end, "stride", "segment")
    want = _segments(model(image, imgsz=IMGSZ))
    got = _segments(LibreYOLO(path, device="cpu")(image))
    assert len(want[1]) > 10
    assert all(torch.equal(a, b) for a, b in zip(got, want))


def test_backend_refuses_outputs_that_do_not_match_its_task(exported, image):
    _, path = exported("torchscript", False, "stride", "detect")
    backend = LibreYOLO(path, device="cpu", task="segment")
    with pytest.raises(ValueError, match="segment export returns 2 output"):
        backend(image)


def _val_split(root, sizes, label: str):
    """A YOLO-format val split: one flat gray image per size with one class-0 object."""
    import cv2

    images, labels = root / "images" / "val", root / "labels" / "val"
    images.mkdir(parents=True)
    labels.mkdir(parents=True)
    for i, (height, width) in enumerate(sizes):
        cv2.imwrite(str(images / f"{i}.png"), np.full((height, width, 3), 30 + 40 * i, np.uint8))
        (labels / f"{i}.txt").write_text(label + "\n")
    data = root / "data.yaml"
    names = "".join(f"  {k}: {v}\n" for k, v in NAMES.items())
    data.write_text(f"path: {root.as_posix()}\nval: images/val\nnames:\n{names}")
    return data


def _planted_segments(images):
    """One class-0 detection at the central half of the drawn image, whose mask is its box."""
    content = (images - 114 / 255).abs().amax(dim=1) > 1e-3
    batch, _, height, width = images.shape
    predictions = torch.zeros(batch, 4 + len(NAMES) + 32, 1)
    for i, (rows, cols) in enumerate(zip(content.any(dim=2), content.any(dim=1))):
        top, bottom = rows.nonzero()[[0, -1]].flatten().tolist()
        left, right = cols.nonzero()[[0, -1]].flatten().tolist()
        h, w = bottom + 1 - top, right + 1 - left
        predictions[i, :5, 0] = torch.tensor([left + w / 4, top + h / 4, left + 3 * w / 4, top + 3 * h / 4, 0.9])
    predictions[:, 4 + len(NAMES)] = 1.0
    protos = torch.zeros(batch, 32, height // 4, width // 4)
    protos[:, 0] = 1.0  # positive everywhere: the mask is the box
    return {"predictions": predictions, "protos": protos}


@pytest.mark.parametrize("canvas", ["fixed", "stride"])
def test_backend_segment_val_scores_boxes_and_masks_as_native_val(exported, tmp_path, monkeypatch, canvas):
    """The task's validator, its mask rule and the canvas policy's batches:
    native and backend val() draw the same canvases and score the same."""
    from libreyolo.postprocess.yolo26 import VAL_MASKS

    square = "0 0.25 0.25 0.75 0.25 0.75 0.75 0.25 0.75"
    data = _val_split(tmp_path / "data", [(480, 640), (315, 640), (640, 427), (500, 500)], square)
    model, path = exported("torchscript", False, canvas, "segment")
    backend = LibreYOLO(path, device="cpu")
    canvases = {"native": [], "backend": []}
    rules = []

    def planted(run):
        def forward(images):
            if images.any():  # skip the validator's all-zero warmup passes
                canvases[run].append(tuple(images.shape[-2:]))
            return _planted_segments(images)

        return forward

    postprocess = backend._postprocess

    def recording(*args, **kwargs):
        rules.append(kwargs.get("masks"))
        return postprocess(*args, **kwargs)

    monkeypatch.setattr(model, "_forward", planted("native"))
    run_backend = planted("backend")
    monkeypatch.setattr(backend, "_run_inference", lambda blob: [t.numpy() for t in run_backend(torch.from_numpy(blob)).values()])
    monkeypatch.setattr(backend, "_postprocess", recording)
    options = dict(data=str(data), batch=2, workers=0, verbose=False, project=str(tmp_path / "runs"))
    want = model.val(imgsz=IMGSZ, rect=canvas == "stride", name="native", **options)
    got = backend.val(name="backend", **options)
    assert canvases["backend"] == canvases["native"]
    assert (len(set(canvases["native"])) > 1) == (canvas == "stride")
    assert rules and all(rule is VAL_MASKS for rule in rules)
    assert want["metrics/mAP50(M)"] > 0.99 and want["metrics/mAP50(B)"] > 0.99
    assert {k: v for k, v in got.items() if k.startswith("metrics/")} == {k: v for k, v in want.items() if k.startswith("metrics/")}
