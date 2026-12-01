"""Parity of LibreYOLO26 ONNX and TorchScript exports with the native model and the official YOLO26.

Runs in the LibreYOLO environment (onnx, onnxruntime) except ``reference-export``,
which needs ``ultralytics`` and does not import LibreYOLO. A bundle is a
``parity_yolo26_predict.py reference-predict`` file (``--rect false`` for the
official square run).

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

       python weights/parity_yolo26_export.py predict --weights LibreYOLO26n.pt --exports exp-n --bundle ref-n.pt --square-bundle ref-n-square.pt --threads 8

4. ``val``: ``val()`` of one export through its backend with ``save_json``;
   score with ``parity_yolo26_predict.py score``. ``--ort-tf32 false`` gives
   onnxruntime's CUDA convolutions TF32 off, as torch runs here.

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
from parity_yolo26_predict import _bool, _detections, _fp32_only, _match, _on_target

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
    (out / "exports.json").write_text(json.dumps({"weights": str(weights), "exports": record}, indent=1))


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
    return lambda x: torch.from_numpy(session.run(None, {"images": x.cpu().numpy()})[0])


def _ts_runner(path: Path, device: str):
    """The file run as the TorchScript backend runs it: under ``torch.no_grad()``."""
    module = torch.jit.load(str(path), map_location=device)

    def run(x):
        with torch.no_grad():
            return module(x.to(device)).float().cpu()

    return run


def _net_runner(net, device: str, end2end: bool, dtype=torch.float32, tf32: bool = False):
    def run(x):
        with torch.no_grad(), _TF32(tf32):
            return net(x.to(device, dtype), end2end=end2end)["predictions"].cpu()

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


def _diff(run_a, run_b, inputs: list) -> tuple[float, float]:
    box = score = 0.0
    for x in inputs:
        a, b = run_a(x).double(), run_b(x).double()
        if a.shape != b.shape:
            return float("inf"), float("inf")
        box = max(box, float((a[:, :4] - b[:, :4]).abs().max()))
        score = max(score, float((a[:, 4:] - b[:, 4:]).abs().max()))
    return box, score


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
    rows = []

    def row(device, label, compared, canvas, mode, run_a, run_b, expected):
        box, score = _diff(run_a, run_b, inputs[canvas])
        ok = {"equal": box == 0 and score == 0, "differ": box > 1 or score > 1e-2}.get(expected, True)
        rows.append((device, label, compared, canvas, mode, len(inputs[canvas]), box, score, expected, ok))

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
          f"stride canvases {shapes}, weights {Path(weights).name}")
    print("| device | export / run | compared with | canvas | branch | inputs | max abs box px | max abs score | expected | result |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for device, label, compared, canvas, mode, count, box, score, expected, ok in rows:
        print(f"| {device} | {label} | {compared} | {canvas} | {mode} | {count} | {box:.3g} | {score:.3g} | {expected} | {'ok' if ok else 'FAIL'} |")
    ok = all(r[-1] for r in rows)
    print("RAW EXPORT PARITY OK" if ok else "RAW EXPORT PARITY: rows marked FAIL")
    return 0 if ok else 1


# =============================================================================
# 3. predict() through the backends
# =============================================================================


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
    backends = {
        (fmt, mode, canvas): libreyolo.LibreYOLO(str(folder / _name(fmt, mode, canvas)), device="cpu")
        for fmt in FORMATS for mode in MODES for canvas in CANVASES
    }
    settings = bundle["settings"]["default"]
    results: dict = {}

    def add(key, image, m):
        results.setdefault(key, []).append((image, m))

    for index, ref in enumerate(rows):
        image = Path(ref["file"]).name
        square_canvas = tuple(ref["canvas"].shape[1:]) == (640, 640)
        for mode in MODES:
            native.end2end = mode == "end2end"
            r = native.predict(ref["file"])
            on_stride = _detections(r.boxes.xyxy, r.boxes.conf, r.boxes.cls)
            x, _, size, letterbox = preprocess_image(ref["file"], input_size=640)
            with torch.no_grad():
                det = native._postprocess(native._forward(x), settings["conf"], settings["iou"], size, ratio=letterbox)
            on_square = _detections(det["boxes"], det["scores"], det["classes"])
            add(("native", mode, "stride", "official rect"), image, _match(ref[mode], on_stride))
            if square is not None:
                add(("native", mode, "fixed", "official square"), image, _match(square["rows"][index][mode], on_square))
            for fmt in FORMATS:
                for canvas, want in (("stride", on_stride), ("fixed", on_square)):
                    r = backends[(fmt, mode, canvas)](ref["file"])
                    got = _detections(r.boxes.xyxy, r.boxes.conf, r.boxes.cls)
                    add((fmt, mode, canvas, "native, same canvas"), image, _match(want, got))
                    add((fmt, mode, canvas, "official rect"), image, {**_match(ref[mode], got), "square_canvas": square_canvas})
                    if square is not None and canvas == "fixed":
                        add((fmt, mode, canvas, "official square"), image, _match(square["rows"][index][mode], got))

    print(f"torch {torch.__version__}, threads {torch.get_num_threads()}, images {len(rows)}, weights {Path(weights).name}, "
          f"official settings {json.dumps(settings, default=str)}")
    print("| run | branch | canvas | compared with | images | count equal | classes equal | over target | max box px | max score | over target on images whose stride canvas is 640x640 |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    ok = True
    for (run, mode, canvas, compared), ms in results.items():
        over = [(f, m) for f, m in ms if not _on_target(m)]
        square_over = sum(1 for _, m in over if m.get("square_canvas"))
        known = run != "native" and canvas == "fixed" and compared == "official rect"
        print(
            f"| {run} | {mode} | {canvas} | {compared} | {len(ms)} | {sum(m['n_ref'] == m['n_ours'] for _, m in ms)} | "
            f"{sum(m['classes_equal'] for _, m in ms)} | {len(over)} | {max(m['box'] for _, m in ms):.2e} | "
            f"{max(m['score'] for _, m in ms):.2e} | {square_over if known else '-'} |"
        )
        # The fixed canvas differs from the official rect canvas by design: those rows
        # must differ only on images whose rect canvas is not the 640 square.
        ok &= (square_over == 0) if known else not over
        if over and not known:
            for f, m in over[:5]:
                print(f"    over target [{run} {mode} {canvas} vs {compared}] {f}: {json.dumps(m)}")
    # Single-factor rerun of each ONNX image over target: the same canvas through
    # the same fused weights in float64. When torch's and onnxruntime's float32
    # scores sit on either side of the float64 one, the difference is rounding.
    from libreyolo.models.yolo26.nn import fused_network

    net64 = fused_network(native.model).double()
    for (run, mode, canvas, compared), ms in results.items():
        if run != "onnx" or compared != "native, same canvas":
            continue
        for image, m in ms:
            if _on_target(m):
                continue
            file = next(r["file"] for r in rows if Path(r["file"]).name == image)
            x = preprocess_image(file, input_size=640, stride=32 if canvas == "stride" else None)[0]
            native.end2end = mode == "end2end"
            with torch.no_grad():
                t32 = native.inference_network()(x, end2end=native.end2end)["predictions"][0, 4:].double()
                t64 = net64(x.double(), end2end=native.end2end)["predictions"][0, 4:]
            o32 = _ort_runner(folder / _name("onnx", mode, canvas), "cpu")(x)[0, 4:].double()
            print(f"    float64 rerun [{mode} {canvas}] {image}: max |score| torch32-f64 {float((t32 - t64).abs().max()):.2e}, "
                  f"onnx-f64 {float((o32 - t64).abs().max()):.2e}, onnx-torch32 {float((o32 - t32).abs().max()):.2e}")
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


def val(export_path: str, data: str, out_dir: str, ort_tf32: bool) -> None:
    libreyolo = _libreyolo()
    import yaml

    _fp32_only()
    if not ort_tf32:
        _ort_tf32_off()
    backend = libreyolo.LibreYOLO(export_path, device="cuda" if torch.cuda.is_available() else "cpu")
    out = Path(out_dir)
    start = time.perf_counter()
    metrics = backend.val(data=data, save_json=True, plots=False, workers=2, project=str(out), name="run", exist_ok=True)
    run = out / "run"
    shutil.copy(run / "predictions.json", out / "predictions.json")
    config = yaml.safe_load((run / "config.yaml").read_text())
    names = ("batch_size", "imgsz", "conf_thres", "iou_thres", "max_det", "device")
    summary = {
        "export": Path(export_path).name,
        "backend": type(backend).__name__,
        "runtime": str(backend.yolo26),
        "ort_tf32": ort_tf32,
        "seconds": round(time.perf_counter() - start, 1),
        "settings": {k: config.get(k) for k in names},
        "own_metrics": {k: float(v) for k, v in metrics.items() if k in ("metrics/mAP50-95", "metrics/mAP50")},
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary))


# =============================================================================
# 5. a trained checkpoint
# =============================================================================


def trained(weights: str, data: str, out_dir: str, train_from: str | None, epochs: int, image: str) -> int:
    libreyolo = _libreyolo()
    import yaml

    _fp32_only()
    out = Path(out_dir)
    if train_from:
        model = libreyolo.LibreYOLO(train_from)
        result = model.train(data=data, epochs=epochs, batch=16, workers=2, project=str(out), name="train", exist_ok=True)
        weights = str(result["best_checkpoint"])
        print(f"trained {epochs} epoch(s): best {weights}")
    names = yaml.safe_load(Path(data).read_text())["names"]
    names = dict(enumerate(names)) if isinstance(names, list) else {int(k): v for k, v in names.items()}
    model = libreyolo.LibreYOLO(weights, device="cpu")
    ok = model.names == names
    print(f"checkpoint names are the dataset's: {ok}")
    r = model.predict(image)
    want = _detections(r.boxes.xyxy, r.boxes.conf, r.boxes.cls)
    for fmt in FORMATS:
        path = model.export(format=fmt, canvas="stride", output_path=str(out / f"trained{SUFFIX[fmt]}"))
        backend = libreyolo.LibreYOLO(path, device="cpu")
        r = backend(image)
        m = _match(want, _detections(r.boxes.xyxy, r.boxes.conf, r.boxes.cls))
        same_names = backend.names == names
        print(f"{fmt}: names from metadata are the dataset's: {same_names}; runtime {backend.yolo26}; "
              f"detections native {m['n_ref']} export {m['n_ours']}, max box {m['box']:.2e} px, max score {m['score']:.2e}")
        ok &= same_names and _on_target(m)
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
        entry = {"file": path.name, "head_end2end": bool(getattr(head, "end2end", False))}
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
    print("| official file | its output | its branch | our file | inputs | max abs box as emitted | max abs box, official converted to xyxy | max abs score | images with equal detections |")
    print("|---|---|---|---|---|---|---|---|---|")
    for fmt in FORMATS:
        for mode in MODES:
            ours = (_ort_runner if fmt == "onnx" else _ts_runner)(Path(exports) / _name(fmt, mode, "fixed"), "cpu")
            box = box_xyxy = score = 0.0
            equal = 0
            shapes = set()
            for x in inputs:
                theirs, mine = official[fmt](x), ours(x)
                shapes.add(tuple(theirs.shape))
                converted = _cxcywh_to_xyxy(theirs)
                box = max(box, float((theirs[:, :4] - mine[:, :4]).abs().max()))
                box_xyxy = max(box_xyxy, float((converted[:, :4] - mine[:, :4]).abs().max()))
                score = max(score, float((theirs[:, 4:] - mine[:, 4:]).abs().max()))
                a = postprocess(converted, conf_thres=0.25, iou_thres=0.5)
                b = postprocess(mine, conf_thres=0.25, iou_thres=0.5, end2end=mode == "end2end")
                equal += _on_target(_match(_detections(a["boxes"], a["scores"], a["classes"]), _detections(b["boxes"], b["scores"], b["classes"])))
            branch = "one-to-one" if record["files"][fmt]["head_end2end"] else "one-to-many"
            print(f"| {record['files'][fmt]['file']} | {sorted(shapes)} | {branch} | {_name(fmt, mode, 'fixed')} | {len(inputs)} | "
                  f"{box:.3g} | {box_xyxy:.3g} | {score:.3g} | {equal} |")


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
    p = steps.add_parser("trained")
    p.add_argument("--weights")
    p.add_argument("--train-from")
    p.add_argument("--epochs", type=int, default=1)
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
        val(args.export, args.data, args.out, args.ort_tf32)
    elif args.step == "trained":
        return trained(args.weights, args.data, args.out, args.train_from, args.epochs, args.image)
    elif args.step == "reference-export":
        reference_export(args.official, args.out)
    else:
        compare_official(args.official_dir, args.exports, args.bundle, args.n)
    return 0


if __name__ == "__main__":
    sys.exit(main())
