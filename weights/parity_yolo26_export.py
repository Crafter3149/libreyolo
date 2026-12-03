"""Parity of LibreYOLO26 ONNX and TorchScript exports with the native model and the official YOLO26.

Runs in the LibreYOLO environment (onnx, onnxruntime) except ``reference-export``,
which needs ``ultralytics`` and does not import LibreYOLO. A bundle is a
``parity_yolo26_predict.py reference-predict`` file (``--rect false`` for the
official square run). Every step takes a detection or a segmentation
checkpoint; for segmentation the graphs also return the mask coefficients
and the prototypes, and ``predict``, ``val`` and ``trained`` compare masks.

1. ``export`` writes, for one checkpoint, ONNX and TorchScript x canvas
   ``fixed`` / ``stride`` x branch ``default`` / ``end2end``, plus single-factor
   variants: TorchScript traced on CUDA, ONNX without simplification, ONNX at
   opset 17.

       python weights/parity_yolo26_export.py export --weights LibreYOLO26n.pt --out exp-n

2. ``raw``: each exported graph against ``inference_network()`` on the same
   tensors (the official stride canvases of a bundle's images for ``stride``
   exports, the 640 square for ``fixed``), on CPU and CUDA; then the
   single-factor rows that isolate each nonzero difference and a negative row
   (another branch must differ).

       python weights/parity_yolo26_export.py raw --weights LibreYOLO26n.pt --exports exp-n --bundle ref-n.pt

3. ``predict``: ``predict()`` of every export loaded through LibreYOLO's
   backends on the bundle's images, both branches, against native
   ``predict()`` at the same canvas policy (the stride canvas; for ``fixed``
   exports native postprocessing on the 640 square) and against the official
   detections (rect bundle; ``--square-bundle`` for the official square run).
   For segmentation the masks on the original image are compared too (count of
   differing pixels, IoU). Each ONNX image over target is rerun on its canvas
   through the same fused weights in float64, and for segmentation the canvas
   pixels where the masks differ are located: an image passes only when each
   is a sign flip of an upsampled mask logit lying within the two runs' logit
   difference (float32 rounding at a mask edge). Negative row: the end2end
   TorchScript export against native's default branch must differ.

       python weights/parity_yolo26_export.py predict --weights LibreYOLO26n.pt --exports exp-n --bundle ref-n.pt --square-bundle ref-n-square.pt --threads 8

4. ``val``: ``val()`` of one export through its backend with ``save_json``,
   recording its batches as ``parity_yolo26_predict.py libre-val`` does;
   score with ``parity_yolo26_predict.py score`` and compare the batches with
   its ``compare-batches``. ``--ort-tf32 false`` gives onnxruntime's CUDA
   convolutions TF32 off, as torch runs here. ``compare-val`` compares two
   runs' predictions image by image: counts, classes, boxes, scores and, for
   segmentation, the mask RLEs.

       python weights/parity_yolo26_export.py val --export exp-n/onnx-default-stride.onnx --data coco-seg-val.yaml --out val-onnx --batch 8 --workers 0 --ort-tf32 false
       python weights/parity_yolo26_export.py compare-val --ref val-native --ours val-onnx

5. ``trained``: optionally train a checkpoint, then export it (stride canvas),
   reload, check the class names travel, and compare ``predict()``.

6. ``reference-export`` (official environment): the official
   ``export(format="torchscript")`` and ``export(format="onnx")`` with their
   defaults, and what each emits. ``compare-official`` runs those files and our
   fixed-canvas exports on the same 640 tensors.

       python weights/parity_yolo26_export.py reference-export --official yolo26n.pt --out official   # ref env
       python weights/parity_yolo26_export.py compare-official --official-dir official --exports exp-n --bundle ref-n.pt

The native side runs with TF32 off. On CUDA the exported files convolve in
TF32 by default: a trace records torch's cuDNN TF32 flag (default on) in each
convolution, and onnxruntime's CUDA provider defaults to ``use_tf32``; the
``raw`` step isolates both with files traced with TF32 off and onnxruntime
sessions with it off.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import torch
from parity_yolo26_predict import (
    _bool,
    _detections,
    _fp32_only,
    _mask_diff,
    _match,
    _on_target,
    _unpack,
)

FORMATS = ("onnx", "torchscript")
CANVASES = ("fixed", "stride")
MODES = ("default", "end2end")
SUFFIX = {"onnx": ".onnx", "torchscript": ".torchscript"}


def _libreyolo():
    from _conversion_utils import add_repo_root_to_path

    add_repo_root_to_path()
    import libreyolo

    return libreyolo


def _name(fmt: str, mode: str, canvas: str, variant: str = "") -> str:
    return f"{fmt}{'-' + variant if variant else ''}-{mode}-{canvas}{SUFFIX[fmt]}"


class _TF32:
    """Set torch's cuDNN TF32 flag inside the block. A trace records it in every
    convolution node, so a TorchScript file keeps the value it was traced with
    (torch's default: on); matmul TF32 is read when the graph runs."""

    def __init__(self, enabled: bool):
        self.enabled = enabled

    def __enter__(self):
        self.saved = torch.backends.cudnn.allow_tf32
        torch.backends.cudnn.allow_tf32 = self.enabled

    def __exit__(self, *exc):
        torch.backends.cudnn.allow_tf32 = self.saved


# =============================================================================
# 1. export
# =============================================================================


def export(weights: str, out_dir: str) -> None:
    libreyolo = _libreyolo()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    model = libreyolo.LibreYOLO(weights, device="cpu")
    # The files a user gets: torch's default flags while tracing.
    jobs = [(fmt, mode, canvas, "", {}, True) for fmt in FORMATS for mode in MODES for canvas in CANVASES]
    # Single-factor variants.
    jobs += [("onnx", "default", "stride", "nosimplify", {"simplify": False}, True)]
    jobs += [("onnx", "default", "stride", "opset17", {"opset": 17}, True)]
    jobs += [("torchscript", "default", "stride", "fp32", {}, False)]
    if torch.cuda.is_available():
        jobs += [("torchscript", mode, "stride", "cuda", {"device": "cuda"}, True) for mode in MODES]
        jobs += [("torchscript", mode, "stride", "cuda-fp32", {"device": "cuda"}, False) for mode in MODES]
    record = {}
    for fmt, mode, canvas, variant, options, tf32 in jobs:
        model.end2end = mode == "end2end"
        name = _name(fmt, mode, canvas, variant)
        start = time.perf_counter()
        with _TF32(tf32):
            model.export(format=fmt, canvas=canvas, output_path=str(out / name), **options)
        record[name] = {"format": fmt, "mode": mode, "canvas": canvas, "variant": variant, "options": options, "tf32_at_trace": tf32}
        print(f"{name}: {time.perf_counter() - start:.1f}s")
    (out / "exports.json").write_text(json.dumps({"weights": str(weights), "task": model.task, "exports": record}, indent=1))


# =============================================================================
# 2. raw graph parity
# =============================================================================


def _ort_runner(path: Path, device: str, *, tf32: bool = True, optimize: bool = True):
    import onnxruntime as ort

    options = ort.SessionOptions()
    if not optimize:
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    providers = [("CUDAExecutionProvider", {"use_tf32": int(tf32)})] if device == "cuda" else ["CPUExecutionProvider"]
    session = ort.InferenceSession(str(path), options, providers=providers)
    if session.get_providers()[0] != ("CUDAExecutionProvider" if device == "cuda" else "CPUExecutionProvider"):
        raise RuntimeError(f"onnxruntime runs {session.get_providers()} for device {device}")
    return lambda x: tuple(torch.from_numpy(o) for o in session.run(None, {"images": x.cpu().numpy()}))


def _outputs(y) -> tuple:
    """A graph's outputs as a tuple: ``(predictions,)``, or ``(predictions, protos)`` for segmentation."""
    if isinstance(y, dict):
        return (y["predictions"], *([y["protos"]] if "protos" in y else []))
    return tuple(y) if isinstance(y, (tuple, list)) else (y,)


def _ts_runner(path: Path, device: str):
    """The file run as the TorchScript backend runs it: under ``torch.no_grad()``."""
    module = torch.jit.load(str(path), map_location=device)

    def run(x):
        with torch.no_grad():
            return tuple(t.float().cpu() for t in _outputs(module(x.to(device))))

    return run


def _net_runner(net, device: str, end2end: bool, dtype=torch.float32, tf32: bool = False):
    def run(x):
        with torch.no_grad(), _TF32(tf32):
            return tuple(t.cpu() for t in _outputs(net(x.to(device, dtype), end2end=end2end)))

    return run


def _inputs(bundle: dict, n: int, canvas: str) -> list:
    """``n`` images spread over the bundle: the official stride canvases, or the 640 square."""
    libreyolo = _libreyolo()
    from libreyolo.preprocess.yolo26 import preprocess_image

    rows = bundle["rows"][:: max(1, len(bundle["rows"]) // n)][:n]
    if canvas == "stride":
        return [row["canvas"].float().div(255).unsqueeze(0) for row in rows]
    del libreyolo
    return [preprocess_image(row["file"], input_size=640)[0] for row in rows]


DIFF_KEYS = ("box", "score", "coef", "protos")
NEGATIVE = "native default branch (negative: must differ)"


def _diff(run_a, run_b, inputs: list, nc: int) -> dict:
    """Largest absolute differences: boxes (px), class scores, and for segmentation
    the mask coefficients and the prototypes (``None`` without them)."""
    d = {"box": 0.0, "score": 0.0, "coef": None, "protos": None}
    for x in inputs:
        a, b = run_a(x), run_b(x)
        if [t.shape for t in a] != [t.shape for t in b]:
            return dict.fromkeys(DIFF_KEYS, float("inf"))
        pa, pb = a[0].double(), b[0].double()
        d["box"] = max(d["box"], float((pa[:, :4] - pb[:, :4]).abs().max()))
        d["score"] = max(d["score"], float((pa[:, 4 : 4 + nc] - pb[:, 4 : 4 + nc]).abs().max()))
        if pa.shape[1] > 4 + nc:
            d["coef"] = max(d["coef"] or 0.0, float((pa[:, 4 + nc :] - pb[:, 4 + nc :]).abs().max()))
        if len(a) > 1:
            d["protos"] = max(d["protos"] or 0.0, float((a[1].double() - b[1].double()).abs().max()))
    return d


def _cell(value) -> str:
    return "-" if value is None else f"{value:.3g}"


def raw(weights: str, exports: str, bundle_path: str, n: int) -> int:
    libreyolo = _libreyolo()
    from libreyolo.models.yolo26.nn import fused_network

    _fp32_only()
    folder = Path(exports)
    bundle = torch.load(bundle_path, map_location="cpu", weights_only=False)
    inputs = {canvas: _inputs(bundle, n, canvas) for canvas in CANVASES}
    shapes = sorted({tuple(x.shape[-2:]) for x in inputs["stride"]})
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    models = {device: libreyolo.LibreYOLO(weights, device=device) for device in devices}
    nc = models["cpu"].nb_classes
    rows = []

    def row(device, label, compared, canvas, mode, run_a, run_b, expected):
        d = _diff(run_a, run_b, inputs[canvas], nc)
        measured = [v for v in d.values() if v is not None]
        ok = {
            "equal": all(v == 0 for v in measured),
            "differ": d["box"] > 1 or d["score"] > 1e-2,
            "every output differs": d["box"] > 1 and all(v > 1e-2 for v in measured[1:]),
        }.get(expected, True)
        rows.append((device, label, compared, canvas, mode, len(inputs[canvas]), d, expected, ok))

    for device in devices:
        model = models[device]
        native = model.inference_network()
        for fmt in FORMATS:
            for mode in MODES:
                for canvas in CANVASES:
                    path = folder / _name(fmt, mode, canvas)
                    runner = _ort_runner(path, device) if fmt == "onnx" else _ts_runner(path, device)
                    # TorchScript runs torch's kernels: on CPU, where the file was traced, it
                    # must equal the network bit for bit.
                    expected = "equal" if fmt == "torchscript" and device == "cpu" else "measured"
                    row(device, fmt, "inference_network()", canvas, mode, runner, _net_runner(native, device, mode == "end2end"), expected)
        # Negative: the other branch must differ.
        path = folder / _name("torchscript", "end2end", "stride")
        row(device, "torchscript end2end", "inference_network() default branch", "stride", "-", _ts_runner(path, device), _net_runner(native, device, False), "differ")
        # Negative for every output, the prototypes included (both branches share them): a mirrored input.
        path = folder / _name("torchscript", "default", "stride")
        mirrored = _ts_runner(path, device)
        row(device, "torchscript, input mirrored", "inference_network()", "stride", "default",
            lambda x, run=mirrored: run(x.flip(-1)), _net_runner(native, device, False), "every output differs")

    # Single factors, one per row.
    cpu_net = models["cpu"].inference_network()
    stride_default = folder / _name("onnx", "default", "stride")
    row("cpu", "onnx, graph optimizations off", "inference_network()", "stride", "default",
        _ort_runner(stride_default, "cpu", optimize=False), _net_runner(cpu_net, "cpu", False), "measured")
    for variant in ("nosimplify", "opset17"):
        row("cpu", f"onnx {variant}", "inference_network()", "stride", "default",
            _ort_runner(folder / _name("onnx", "default", "stride", variant), "cpu"), _net_runner(cpu_net, "cpu", False), "measured")
    # A float64 run of the same fused weights: how far each float32 run is from exact arithmetic.
    net64 = fused_network(models["cpu"].model).double()
    for label, runner in (("inference_network() fp32", _net_runner(cpu_net, "cpu", False)), ("onnx cpu", _ort_runner(stride_default, "cpu"))):
        row("cpu", label, "same fused weights in float64", "stride", "default", runner, _net_runner(net64, "cpu", False, torch.float64), "measured")
    if "cuda" in devices:
        # On CUDA both runtimes convolve in TF32 by default (onnxruntime's
        # use_tf32, the flag a trace records), the native side here in
        # float32. Each factor below changes one thing.
        cuda_net = models["cuda"].inference_network()
        row("cuda", "onnx, onnxruntime TF32 off", "inference_network()", "stride", "default",
            _ort_runner(stride_default, "cuda", tf32=False), _net_runner(cuda_net, "cuda", False), "measured")
        # The CPU-traced files hold weights folded on CPU in channels-last layout: an eager network
        # with exactly those weights and that layout, run on CUDA.
        cpu_folded = fused_network(models["cpu"].model).to("cuda").to(memory_format=torch.channels_last)
        row("cuda", "torchscript traced on cpu, TF32 off at trace", "eager net, weights folded on cpu, channels-last", "stride", "default",
            _ts_runner(folder / _name("torchscript", "default", "stride", "fp32"), "cuda"), _net_runner(cpu_folded, "cuda", False), "equal")
        row("cuda", "torchscript traced on cpu, TF32 off at trace", "inference_network()", "stride", "default",
            _ts_runner(folder / _name("torchscript", "default", "stride", "fp32"), "cuda"), _net_runner(cuda_net, "cuda", False), "measured")
        row("cuda", "torchscript traced on cpu", "eager net, weights folded on cpu, channels-last, TF32 on", "stride", "default",
            _ts_runner(folder / _name("torchscript", "default", "stride"), "cuda"), _net_runner(cpu_folded, "cuda", False, tf32=True), "equal")
        row("cuda", "onnx, onnxruntime TF32 off", "eager net, weights folded on cpu, channels-last", "stride", "default",
            _ort_runner(stride_default, "cuda", tf32=False), _net_runner(cpu_folded, "cuda", False), "measured")
        for mode in MODES:
            row("cuda", "torchscript traced on cuda, TF32 off at trace", "inference_network()", "stride", mode,
                _ts_runner(folder / _name("torchscript", mode, "stride", "cuda-fp32"), "cuda"), _net_runner(cuda_net, "cuda", mode == "end2end"), "equal")
            row("cuda", "torchscript traced on cuda", "inference_network(), TF32 on", "stride", mode,
                _ts_runner(folder / _name("torchscript", mode, "stride", "cuda"), "cuda"), _net_runner(cuda_net, "cuda", mode == "end2end", tf32=True), "equal")

    import onnxruntime

    print(f"torch {torch.__version__}, onnxruntime {onnxruntime.__version__}, threads {torch.get_num_threads()}, "
          f"stride canvases {shapes}, weights {Path(weights).name}, task {models['cpu'].task}")
    print("| device | export / run | compared with | canvas | branch | inputs | max abs box px | max abs score | "
          "max abs mask coefficient | max abs prototype | expected | result |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for device, label, compared, canvas, mode, count, d, expected, ok in rows:
        cells = " | ".join(_cell(d[key]) for key in DIFF_KEYS)
        print(f"| {device} | {label} | {compared} | {canvas} | {mode} | {count} | {cells} | {expected} | {'ok' if ok else 'FAIL'} |")
    ok = all(r[-1] for r in rows)
    print("RAW EXPORT PARITY OK" if ok else "RAW EXPORT PARITY: rows marked FAIL")
    return 0 if ok else 1


# =============================================================================
# 3. predict() through the backends
# =============================================================================


def _canvas_logits(outputs, nc: int, end2end: bool, conf: float, iou: float):
    """The detections a segmentation graph's outputs select (as predict() selects them)
    and each one's mask logits upsampled to the canvas, before the crop and the threshold."""
    import torch.nn.functional as F

    from libreyolo.postprocess.yolo26 import _nms, _top_pairs

    predictions, protos = outputs[0][0].float(), outputs[1][0].float()
    boxes, scores = predictions[:4].T, predictions[4 : 4 + nc].T
    anchors, best, classes = _top_pairs(scores, conf, 300) if end2end else _nms(boxes, scores, conf, iou, 300, False)
    channels, height, width = protos.shape
    logits = (predictions[4 + nc :, anchors].T @ protos.view(channels, -1)).view(-1, height, width)
    logits = F.interpolate(logits[None], (4 * height, 4 * width), mode="bilinear")[0]
    return _detections(boxes[anchors], best, classes), logits


def _canvas_flips(a, b, nc: int, end2end: bool, conf: float, iou: float) -> dict:
    """Where the canvas masks of two runs of a segmentation graph differ, per matched
    detection: pixels whose mask logit changes sign, and pixels inside one run's crop
    box only (same sign: the box edges differ). A sign flip is float32 rounding when
    its logit lies within the two runs' largest logit difference on that detection's
    box (``flip_logit_max`` <= ``logit_diff_max``)."""
    from libreyolo.postprocess.yolo26 import crop_masks

    da, la = _canvas_logits(a, nc, end2end, conf, iou)
    db, lb = _canvas_logits(b, nc, end2end, conf, iou)
    m = _match(da, db)
    out = {"canvas_px": 0, "sign_flips": 0, "crop_edge": 0, "flip_logit_max": 0.0, "logit_diff_max": 0.0, "rounding": True}
    for i, j in m.get("pairs", []):
        mask_a = crop_masks((la[i : i + 1] > 0).to(torch.uint8), da["xyxy"][i : i + 1])[0].bool()
        mask_b = crop_masks((lb[j : j + 1] > 0).to(torch.uint8), db["xyxy"][j : j + 1])[0].bool()
        diff = mask_a ^ mask_b
        if not diff.any():
            continue
        flip = diff & ((la[i] > 0) != (lb[j] > 0))
        box = crop_masks(torch.ones_like(mask_a, dtype=torch.uint8)[None], da["xyxy"][i : i + 1])[0].bool()
        scale = float((la[i] - lb[j])[box].abs().max())
        out["canvas_px"] += int(diff.sum())
        out["sign_flips"] += int(flip.sum())
        out["crop_edge"] += int((diff & ~flip).sum())
        out["logit_diff_max"] = max(out["logit_diff_max"], scale)
        if flip.any():
            worst = max(float(la[i][flip].abs().max()), float(lb[j][flip].abs().max()))
            out["flip_logit_max"] = max(out["flip_logit_max"], worst)
            out["rounding"] &= worst <= scale
    out["explained"] = m["n_ref"] == m["n_ours"] and m["unmatched"] == 0 and out["canvas_px"] > 0 and out["rounding"]
    return out


def predict(weights: str, exports: str, bundle_path: str, square_bundle: str | None, n: int | None, threads: int | None, json_out: str | None) -> int:
    libreyolo = _libreyolo()
    from libreyolo.preprocess.yolo26 import preprocess_image

    _fp32_only()
    if threads is not None:
        torch.set_num_threads(threads)
    folder = Path(exports)
    bundle = torch.load(bundle_path, map_location="cpu", weights_only=False)
    square = torch.load(square_bundle, map_location="cpu", weights_only=False) if square_bundle else None
    rows = bundle["rows"][:n] if n else bundle["rows"]
    native = libreyolo.LibreYOLO(weights, device="cpu")
    segment = native.task == "segment"
    backends = {
        (fmt, mode, canvas): libreyolo.LibreYOLO(str(folder / _name(fmt, mode, canvas)), device="cpu")
        for fmt in FORMATS for mode in MODES for canvas in CANVASES
    }
    settings = bundle["settings"]["default"]
    results: dict = {}

    def add(key, image, m):
        results.setdefault(key, []).append((image, m))

    def predicted(r) -> dict:
        out = _detections(r.boxes.xyxy, r.boxes.conf, r.boxes.cls)
        if segment:
            h, w = r.orig_shape
            out["masks"] = torch.zeros((0, h, w), dtype=torch.bool) if r.masks is None else r.masks.data.bool().cpu()
        return out

    def official(entry: dict, orig_hw) -> dict:
        if not segment:
            return entry
        masks = entry.get("masks")
        return {**entry, "masks": torch.zeros((0, *orig_hw), dtype=torch.bool) if masks is None else _unpack(masks["original"])}

    def compare(want: dict, got: dict) -> dict:
        """Matched detections, and for segmentation their masks on the original image."""
        m = _match(want, got)
        if segment:
            m.update(_mask_diff(want["masks"], got["masks"], m.get("pairs", [])))
            m["masks"] = len(got["masks"])
        m.pop("pairs", None)
        return m

    for index, ref in enumerate(rows):
        image = Path(ref["file"]).name
        square_canvas = tuple(ref["canvas"].shape[1:]) == (640, 640)
        stride_runs = {}  # (run, mode) -> stride-canvas predictions, for the negative row
        for mode in MODES:
            theirs = official(ref[mode], tuple(ref.get("orig_hw", ())))
            native.end2end = mode == "end2end"
            on_stride = predicted(native.predict(ref["file"]))
            x, _, size, letterbox = preprocess_image(ref["file"], input_size=640)
            with torch.no_grad():
                det = native._postprocess(native._forward(x), settings["conf"], settings["iou"], size, ratio=letterbox)
            on_square = _detections(det["boxes"], det["scores"], det["classes"])
            if segment:
                on_square["masks"] = det["masks"].bool().cpu()
            add(("native", mode, "stride", "official rect"), image, compare(theirs, on_stride))
            if square is not None:
                add(("native", mode, "fixed", "official square"), image, compare(official(square["rows"][index][mode], tuple(ref.get("orig_hw", ()))), on_square))
            for fmt in FORMATS:
                for canvas, want in (("stride", on_stride), ("fixed", on_square)):
                    got = predicted(backends[(fmt, mode, canvas)](ref["file"]))
                    if canvas == "stride":
                        stride_runs[(fmt, mode)], stride_runs[("native", mode)] = got, want
                    add((fmt, mode, canvas, "native, same canvas"), image, compare(want, got))
                    add((fmt, mode, canvas, "official rect"), image, {**compare(theirs, got), "square_canvas": square_canvas})
                    if square is not None and canvas == "fixed":
                        add((fmt, mode, canvas, "official square"), image, compare(official(square["rows"][index][mode], tuple(ref.get("orig_hw", ()))), got))
        # Negative: the end2end export against native's default branch must differ.
        add(("torchscript", "end2end", "stride", NEGATIVE), image, compare(stride_runs[("native", "default")], stride_runs[("torchscript", "end2end")]))

    print(f"torch {torch.__version__}, threads {torch.get_num_threads()}, images {len(rows)}, weights {Path(weights).name}, "
          f"task {native.task}, official settings {json.dumps(settings, default=str)}")
    mask_head = " masks | images with all masks equal | max differing mask px | min mask IoU |" if segment else ""
    print("| run | branch | canvas | compared with | images | count equal | classes equal | over target | of them float32 rounding at a mask edge | "
          f"max box px | max score |{mask_head} over target on images whose stride canvas is 640x640 |")
    print("|---" * (12 + 4 * segment) + "|")
    # Single-factor reruns of each ONNX image over target, on the same canvas: the
    # same fused weights in float64 (when torch's and onnxruntime's float32 outputs
    # sit at the same distance from it, the difference is rounding), and for
    # segmentation the canvas pixels where the masks differ (_canvas_flips).
    from libreyolo.models.yolo26.nn import fused_network

    net64 = fused_network(native.model).double()
    explained = set()  # (mode, canvas, image): ONNX differences that are float32 rounding at a mask edge
    reruns = []
    for (run, mode, canvas, compared), ms in results.items():
        if run != "onnx" or compared != "native, same canvas":
            continue
        for image, m in ms:
            if _on_target(m):
                continue
            file = next(r["file"] for r in rows if Path(r["file"]).name == image)
            x = preprocess_image(file, input_size=640, stride=32 if canvas == "stride" else None)[0]
            native.end2end = mode == "end2end"
            run32 = _net_runner(native.inference_network(), "cpu", native.end2end)
            run64 = _net_runner(net64, "cpu", native.end2end, torch.float64)
            ort32 = _ort_runner(folder / _name("onnx", mode, canvas), "cpu")
            pairs = (("torch32-f64", run32, run64), ("onnx-f64", ort32, run64), ("onnx-torch32", ort32, run32))
            parts = []
            for label, a, b in pairs:
                d = _diff(a, b, [x], native.nb_classes)
                parts.append(f"{label} " + ", ".join(f"{k} {_cell(d[k])}" for k in DIFF_KEYS[1:] if d[k] is not None))
            reruns.append(f"    float64 rerun [{mode} {canvas}] {image}: max abs " + "; ".join(parts))
            if segment:
                flips = _canvas_flips(run32(x), ort32(x), native.nb_classes, native.end2end, settings["conf"], settings["iou"])
                reruns.append(f"    canvas masks [{mode} {canvas}] {image}: {json.dumps(flips)}")
                if flips["explained"] and _on_target({**m, "mask_pixels": 0}):
                    explained.add((mode, canvas, image))

    ok = True
    for (run, mode, canvas, compared), ms in results.items():
        over = [(f, m) for f, m in ms if not _on_target(m)]
        square_over = sum(1 for _, m in over if m.get("square_canvas"))
        known = run != "native" and canvas == "fixed" and compared == "official rect"
        negative = compared == NEGATIVE
        # Native equals the official rect run, so an ONNX image explained against native is explained against it too.
        unexplained = [(f, m) for f, m in over if not (run == "onnx" and (mode, canvas, f) in explained)]
        mask_cells = (
            f" {sum(m['masks'] for _, m in ms)} | {sum(m['mask_pixels'] == 0 for _, m in ms)} | "
            f"{max(m['mask_pixels'] for _, m in ms)} | {min(m['mask_iou_min'] for _, m in ms):.6f} |"
            if segment else ""
        )
        print(
            f"| {run} | {mode} | {canvas} | {compared} | {len(ms)} | {sum(m['n_ref'] == m['n_ours'] for _, m in ms)} | "
            f"{sum(m['classes_equal'] for _, m in ms)} | {len(over)} | {len(over) - len(unexplained)} | "
            f"{max(m['box'] for _, m in ms):.2e} | {max(m['score'] for _, m in ms):.2e} |{mask_cells} {square_over if known else '-'} |"
        )
        # The fixed canvas differs from the official rect canvas by design: those rows
        # must differ only on images whose rect canvas is not the 640 square.
        if negative:
            ok &= 2 * len(over) >= len(ms)  # most images must differ
        else:
            ok &= (square_over == 0) if known else not unexplained
        if over and not known and not negative:
            for f, m in over[:5]:
                print(f"    over target [{run} {mode} {canvas} vs {compared}] {f}: {json.dumps(m)}")
    for line in reruns:
        print(line)
    print("EXPORT PREDICT PARITY OK" if ok else "EXPORT PREDICT PARITY: rows over target listed above")
    if json_out:
        Path(json_out).write_text(json.dumps({" | ".join(k): v for k, v in results.items()}, indent=1, default=str))
    return 0 if ok else 1


# =============================================================================
# 4. val() through a backend
# =============================================================================


def _ort_tf32_off() -> None:
    import onnxruntime as ort

    session = ort.InferenceSession

    def without_tf32(path, sess_options=None, providers=None, **kwargs):
        providers = [("CUDAExecutionProvider", {"use_tf32": 0}) if p == "CUDAExecutionProvider" else p for p in providers or []]
        return session(path, sess_options, providers=providers, **kwargs)

    ort.InferenceSession = without_tf32


def _record_batches(batches: list) -> None:
    """Record each val batch's canvas and files, as ``parity_yolo26_predict.py libre-val`` does."""
    _libreyolo()
    from libreyolo.models.yolo26.validator import YOLO26Validator

    postprocess = YOLO26Validator._postprocess_predictions

    def recording(validator, preds, b):
        images, _, _, img_ids = b
        source = validator.dataloader.dataset.dataset
        files = [
            source.coco.imgs[int(i)]["file_name"] if hasattr(source, "coco") else Path(source.img_files[int(i)]).name
            for i in img_ids
        ]
        batches.append({"canvas": list(images.shape[-2:]), "files": files})
        return postprocess(validator, preds, b)

    YOLO26Validator._postprocess_predictions = recording


def val(export_path: str, data: str, out_dir: str, ort_tf32: bool, batch: int, workers: int) -> None:
    libreyolo = _libreyolo()
    import yaml

    _fp32_only()
    if not ort_tf32:
        _ort_tf32_off()
    backend = libreyolo.LibreYOLO(export_path, device="cuda" if torch.cuda.is_available() else "cpu")
    batches: list = []
    _record_batches(batches)
    out = Path(out_dir)
    start = time.perf_counter()
    metrics = backend.val(
        data=data, batch=batch, save_json=True, plots=False, workers=workers, project=str(out), name="run", exist_ok=True
    )
    run = out / "run"
    if backend.task == "segment":  # boxes and masks in separate files
        shutil.copy(run / "predictions_bbox.json", out / "predictions.json")
        shutil.copy(run / "predictions_masks.json", out / "predictions_masks.json")
    else:
        shutil.copy(run / "predictions.json", out / "predictions.json")
    config = yaml.safe_load((run / "config.yaml").read_text())
    names = ("batch_size", "imgsz", "conf_thres", "iou_thres", "max_det", "device")
    keys = ("metrics/mAP50-95", "metrics/mAP50", "metrics/mAP50-95(B)", "metrics/mAP50(B)", "metrics/mAP50-95(M)", "metrics/mAP50(M)")
    summary = {
        "export": Path(export_path).name,
        "backend": type(backend).__name__,
        "task": backend.task,
        "runtime": str(backend.yolo26),
        "ort_tf32": ort_tf32,
        "seconds": round(time.perf_counter() - start, 1),
        "settings": {k: config.get(k) for k in names},
        "own_metrics": {k: float(v) for k, v in metrics.items() if k in keys},
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    (out / "batches.json").write_text(json.dumps(batches))
    print(json.dumps(summary))
    print(f"{len(batches)} batches, canvases {sorted({tuple(b['canvas']) for b in batches})}")


def _by_image(path: Path) -> dict:
    """Detections of a predictions file per image, best first."""
    out: dict = {}
    for d in json.loads(path.read_text()):
        out.setdefault(d["image_id"], []).append(d)
    for dets in out.values():
        dets.sort(key=lambda d: -d["score"])
    return out


def _pairs(a: list, b: list) -> list:
    """Greedy pairs ``(i, j)`` of two runs' detections on one image: same category,
    each detection of ``a`` (best first) with the unused one of ``b`` it overlaps most, IoU >= 0.5."""
    import numpy as np

    def xyxy(dets, idx):
        boxes = np.array([dets[k]["bbox"] for k in idx], dtype=np.float64).reshape(-1, 4)
        return np.concatenate([boxes[:, :2], boxes[:, :2] + boxes[:, 2:]], axis=1)

    by_cat: dict = {}
    for j, d in enumerate(b):
        by_cat.setdefault(d["category_id"], []).append(j)
    rows: dict = {}
    for i, d in enumerate(a):
        rows.setdefault(d["category_id"], []).append(i)
    pairs = []
    for cat, ia in rows.items():
        ib = by_cat.get(cat, [])
        if not ib:
            continue
        ba, bb = xyxy(a, ia), xyxy(b, ib)
        lt, rb = np.maximum(ba[:, None, :2], bb[None, :, :2]), np.minimum(ba[:, None, 2:], bb[None, :, 2:])
        inter = np.clip(rb - lt, 0, None).prod(-1)
        area = lambda x: np.clip(x[:, 2:] - x[:, :2], 0, None).prod(-1)
        iou = inter / np.maximum(area(ba)[:, None] + area(bb)[None, :] - inter, 1e-9)
        for r in range(len(ia)):  # ia is best first
            c = int(np.argmax(iou[r]))
            if iou[r, c] >= 0.5:
                pairs.append((ia[r], ib[c]))
                iou[:, c] = -1
    return pairs


def compare_val(ref_dir: str, ours_dir: str, conf: float = 0.001, max_det: int = 300) -> int:
    """Two val runs' predictions image by image: detections paired by category and
    IoU, the largest box and score differences of the pairs, the pairs' masks (RLE
    equal, else differing pixels and IoU), and each unpaired detection placed at the
    confidence threshold, at the ``max_det`` cut of a full image, or elsewhere."""
    from pycocotools import mask as mask_utils

    files = ["predictions.json"] + (["predictions_masks.json"] if (Path(ref_dir) / "predictions_masks.json").exists() else [])
    ok = True
    print("| file | detections ref / ours | paired | max abs box px | max abs score | unpaired ref / ours | "
          "of them under conf + 1e-4 | of them at the max_det cut | other | max unpaired score | "
          "masks RLE equal | masks differing | max differing px | min mask IoU |")
    print("|---" * 14 + "|")
    for name in files:
        ref, ours = _by_image(Path(ref_dir) / name), _by_image(Path(ours_dir) / name)
        paired = box = score = 0.0
        unpaired = {"ref": 0, "ours": 0}
        near_conf = at_cut = other = 0
        top_unpaired = 0.0
        rle_equal = differing = pixels = 0
        iou_min = 1.0
        for image in ref.keys() | ours.keys():
            a, b = ref.get(image, []), ours.get(image, [])
            pairs = _pairs(a, b)
            paired += len(pairs)
            for i, j in pairs:
                box = max(box, max(abs(x - y) for x, y in zip(a[i]["bbox"], b[j]["bbox"])))
                score = max(score, abs(a[i]["score"] - b[j]["score"]))
                if "segmentation" in a[i]:
                    ra, rb = a[i]["segmentation"], b[j]["segmentation"]
                    if ra["counts"] == rb["counts"]:
                        rle_equal += 1
                        continue
                    differing += 1
                    ma, mb = (mask_utils.decode({**r, "counts": r["counts"].encode()}).astype(bool) for r in (ra, rb))
                    pixels = max(pixels, int((ma ^ mb).sum()))
                    union = int((ma | mb).sum())
                    iou_min = min(iou_min, int((ma & mb).sum()) / union if union else 1.0)
            for side, dets, used in (("ref", a, {i for i, _ in pairs}), ("ours", b, {j for _, j in pairs})):
                cut = dets[-1]["score"] if len(dets) >= max_det else None
                for k, d in enumerate(dets):
                    if k in used:
                        continue
                    unpaired[side] += 1
                    top_unpaired = max(top_unpaired, d["score"])
                    if d["score"] < conf + 1e-4:
                        near_conf += 1
                    elif cut is not None and d["score"] <= cut + 1e-4:
                        at_cut += 1
                    else:
                        other += 1
        count = (sum(map(len, ref.values())), sum(map(len, ours.values())))
        masks = f"{rle_equal} | {differing} | {pixels} | {iou_min:.6f}" if "masks" in name else "- | - | - | -"
        print(f"| {name} | {count[0]} / {count[1]} | {int(paired)} | {box:.3g} | {score:.3g} | {unpaired['ref']} / {unpaired['ours']} | "
              f"{near_conf} | {at_cut} | {other} | {top_unpaired:.4g} | {masks} |")
        ok &= count[0] == count[1] == paired and differing == 0
    print("VAL PREDICTIONS EQUAL" if ok else "VAL PREDICTIONS DIFFER (see the table)")
    return 0 if ok else 1


# =============================================================================
# 5. a trained checkpoint
# =============================================================================


def trained(weights: str, data: str, out_dir: str, train_from: str | None, epochs: int, image: str, batch: int, workers: int) -> int:
    libreyolo = _libreyolo()
    import yaml

    _fp32_only()
    out = Path(out_dir)
    if train_from:
        model = libreyolo.LibreYOLO(train_from)
        result = model.train(data=data, epochs=epochs, batch=batch, workers=workers, project=str(out), name="train", exist_ok=True)
        weights = str(result["best_checkpoint"])
        print(f"trained {epochs} epoch(s): best {weights}")
    names = yaml.safe_load(Path(data).read_text())["names"]
    names = dict(enumerate(names)) if isinstance(names, list) else {int(k): v for k, v in names.items()}
    model = libreyolo.LibreYOLO(weights, device="cpu")
    ok = model.names == names
    print(f"checkpoint task {model.task}; names are the dataset's: {ok}")

    def predicted(r) -> dict:
        out = _detections(r.boxes.xyxy, r.boxes.conf, r.boxes.cls)
        if model.task == "segment":
            out["masks"] = r.masks.data.bool().cpu() if r.masks is not None else torch.zeros((0, *r.orig_shape), dtype=torch.bool)
        return out

    want = predicted(model.predict(image))
    for fmt in FORMATS:
        path = model.export(format=fmt, canvas="stride", output_path=str(out / f"trained{SUFFIX[fmt]}"))
        backend = libreyolo.LibreYOLO(path, device="cpu")
        got = predicted(backend(image))
        m = _match(want, got)
        masks = ""
        if model.task == "segment":
            m.update(_mask_diff(want["masks"], got["masks"], m.get("pairs", [])))
            masks = f", masks native {len(want['masks'])} export {len(got['masks'])}, max differing px {m['mask_pixels']}, min IoU {m['mask_iou_min']:.6f}"
        same_names = backend.names == names
        print(f"{fmt}: task {backend.task}; names from metadata are the dataset's: {same_names}; runtime {backend.yolo26}; "
              f"detections native {m['n_ref']} export {m['n_ours']}, max box {m['box']:.2e} px, max score {m['score']:.2e}{masks}")
        ok &= same_names and backend.task == model.task and _on_target(m) and m["n_ours"] > 0
    print("TRAINED EXPORT OK" if ok else "TRAINED EXPORT: see above")
    return 0 if ok else 1


# =============================================================================
# 6. the official export (reference environment) and the comparison
# =============================================================================


def reference_export(official: str, out_dir: str) -> None:
    import ultralytics
    from ultralytics import YOLO

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    source = out / Path(official).name
    shutil.copy(official, source)
    record = {"ultralytics": ultralytics.__version__, "torch": torch.__version__, "files": {}}
    for fmt in ("torchscript", "onnx"):
        model = YOLO(str(source))
        path = Path(model.export(format=fmt))
        head = model.model.model[-1]
        entry = {"file": path.name, "task": model.task, "head_end2end": bool(getattr(head, "end2end", False))}
        if fmt == "onnx":
            import onnx

            proto = onnx.load(str(path))
            dims = lambda v: [d.dim_value or d.dim_param for d in v.type.tensor_type.shape.dim]
            entry["inputs"] = {i.name: dims(i) for i in proto.graph.input}
            entry["outputs"] = {o.name: dims(o) for o in proto.graph.output}
            entry["metadata"] = {p.key: p.value for p in proto.metadata_props}
            entry["opset"] = [o.version for o in proto.opset_import if o.domain in ("", "ai.onnx")]
            entry["ops"] = sorted({node.op_type for node in proto.graph.node})
        else:
            files = {"config.txt": ""}
            module = torch.jit.load(str(path), _extra_files=files)
            with torch.no_grad():
                y = module(torch.zeros(1, 3, 640, 640))
            entry["output_shape"] = list(y.shape) if isinstance(y, torch.Tensor) else [list(t.shape) for t in y]
            entry["metadata"] = json.loads(files["config.txt"] or "{}")
        record["files"][fmt] = entry
    (out / "official-export.json").write_text(json.dumps(record, indent=1, default=str))
    print(json.dumps(record, indent=1, default=str))


def _cxcywh_to_xyxy(predictions: torch.Tensor) -> torch.Tensor:
    center, size = predictions[:, :2], predictions[:, 2:4]
    return torch.cat((center - size / 2, center + size / 2, predictions[:, 4:]), dim=1)


def compare_official(official_dir: str, exports: str, bundle_path: str, n: int) -> None:
    """The official default exports against our fixed-canvas exports on the same 640 tensors.

    The official default (``nms=None``) holds the one-to-many branch and no
    postprocessing, like our default branch; its boxes are compared as emitted
    and after a center/size to corner conversion. Detections run the same
    postprocess (conf 0.25, NMS 0.5) on both. Our ``end2end`` file is the
    negative row.
    """
    _libreyolo()
    from libreyolo.postprocess.yolo26 import postprocess

    record = json.loads((Path(official_dir) / "official-export.json").read_text())
    bundle = torch.load(bundle_path, map_location="cpu", weights_only=False)
    inputs = _inputs(bundle, n, "fixed")
    official = {
        "onnx": _ort_runner(Path(official_dir) / record["files"]["onnx"]["file"], "cpu"),
        "torchscript": _ts_runner(Path(official_dir) / record["files"]["torchscript"]["file"], "cpu"),
    }

    def detected(outputs, end2end: bool, xyxy) -> dict:
        """Detections (and canvas masks) of graph outputs: conf 0.25, NMS 0.5."""
        y = {"predictions": xyxy, **({"protos": outputs[1]} if len(outputs) > 1 else {})}
        det = postprocess(y, conf_thres=0.25, iou_thres=0.5, end2end=end2end)
        out = _detections(det["boxes"], det["scores"], det["classes"])
        if "protos" in y:
            out["masks"] = det["masks"]
        return out

    print("| official file | its outputs | its branch | our file | inputs compared | max abs box as emitted | max abs box, official converted to xyxy | "
          "max abs score and mask coefficient | max abs prototype | images with equal detections (and canvas masks) |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for fmt in FORMATS:
        for mode in MODES:
            ours = (_ort_runner if fmt == "onnx" else _ts_runner)(Path(exports) / _name(fmt, mode, "fixed"), "cpu")
            box = box_xyxy = score = 0.0
            protos = None
            equal = compared = 0
            shapes = set()
            for x in inputs:
                theirs, mine = official[fmt](x), ours(x)
                shapes.add(tuple(tuple(t.shape) for t in theirs))
                if [t.shape for t in theirs] != [t.shape for t in mine]:
                    continue  # another layout: recorded by its shapes, not compared
                compared += 1
                converted = _cxcywh_to_xyxy(theirs[0])
                box = max(box, float((theirs[0][:, :4] - mine[0][:, :4]).abs().max()))
                box_xyxy = max(box_xyxy, float((converted[:, :4] - mine[0][:, :4]).abs().max()))
                score = max(score, float((theirs[0][:, 4:] - mine[0][:, 4:]).abs().max()))
                if len(theirs) > 1:
                    protos = max(protos or 0.0, float((theirs[1] - mine[1]).abs().max()))
                a, b = detected(theirs, False, converted), detected(mine, mode == "end2end", mine[0])
                m = _match(a, b)
                if "masks" in a:
                    m.update(_mask_diff(a["masks"], b["masks"], m.get("pairs", [])))
                equal += _on_target(m)
            branch = "one-to-one" if record["files"][fmt]["head_end2end"] else "one-to-many"
            cells = f"{box:.3g} | {box_xyxy:.3g} | {score:.3g} | {_cell(protos)} | {equal}" if compared else "- | - | - | - | -"
            print(f"| {record['files'][fmt]['file']} | {sorted(shapes)} | {branch} | {_name(fmt, mode, 'fixed')} | "
                  f"{compared} of {len(inputs)} | {cells} |")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    steps = parser.add_subparsers(dest="step", required=True)
    p = steps.add_parser("export")
    p.add_argument("--weights", required=True)
    p.add_argument("--out", required=True)
    p = steps.add_parser("raw")
    p.add_argument("--weights", required=True)
    p.add_argument("--exports", required=True)
    p.add_argument("--bundle", required=True)
    p.add_argument("--n", type=int, default=12)
    p = steps.add_parser("predict")
    p.add_argument("--weights", required=True)
    p.add_argument("--exports", required=True)
    p.add_argument("--bundle", required=True)
    p.add_argument("--square-bundle")
    p.add_argument("--n", type=int, default=None, help="first n images of the bundle (default all)")
    p.add_argument("--threads", type=int, default=None)
    p.add_argument("--json", dest="json_out")
    p = steps.add_parser("val")
    p.add_argument("--export", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--ort-tf32", type=_bool, default=True)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--workers", type=int, default=2)
    p = steps.add_parser("compare-val")
    p.add_argument("--ref", required=True)
    p.add_argument("--ours", required=True)
    p = steps.add_parser("trained")
    p.add_argument("--weights")
    p.add_argument("--train-from")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--image", default=str(Path(__file__).resolve().parents[1] / "libreyolo" / "assets" / "guggenheim-bilbao.jpg"))
    p = steps.add_parser("reference-export", help="(ref) the official default torchscript and onnx exports")
    p.add_argument("--official", required=True)
    p.add_argument("--out", required=True)
    p = steps.add_parser("compare-official")
    p.add_argument("--official-dir", required=True)
    p.add_argument("--exports", required=True)
    p.add_argument("--bundle", required=True)
    p.add_argument("--n", type=int, default=12)
    args = parser.parse_args()
    if args.step == "export":
        export(args.weights, args.out)
    elif args.step == "raw":
        return raw(args.weights, args.exports, args.bundle, args.n)
    elif args.step == "predict":
        return predict(args.weights, args.exports, args.bundle, args.square_bundle, args.n, args.threads, args.json_out)
    elif args.step == "val":
        val(args.export, args.data, args.out, args.ort_tf32, args.batch, args.workers)
    elif args.step == "compare-val":
        return compare_val(args.ref, args.ours)
    elif args.step == "trained":
        return trained(args.weights, args.data, args.out, args.train_from, args.epochs, args.image, args.batch, args.workers)
    elif args.step == "reference-export":
        reference_export(args.official, args.out)
    else:
        compare_official(args.official_dir, args.exports, args.bundle, args.n)
    return 0


if __name__ == "__main__":
    sys.exit(main())
