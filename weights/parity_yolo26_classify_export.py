"""Parity of LibreYOLO26 classification ONNX and TorchScript exports with the native model and the official YOLO26.

Runs in the LibreYOLO environment (onnx, onnxruntime) except
``reference-export``, which needs ``ultralytics`` and does not import
LibreYOLO. A bundle is a ``parity_yolo26_classify.py reference-predict`` file.

1. ``export`` writes, for one checkpoint, ONNX and TorchScript, plus
   single-factor variants (TorchScript traced on CUDA, files traced with TF32
   off, ONNX without simplification, ONNX with a dynamic batch) and one
   deliberately wrong file whose graph returns probabilities instead of
   logits.

       python weights/parity_yolo26_classify_export.py export --weights LibreYOLO26n-cls.pt --out exp-n

2. ``raw``: each exported graph against ``inference_network()`` on the
   bundle's input tensors, on CPU and CUDA: the logits and their softmax,
   and the distance of each to the same network in float64. A TorchScript
   file run on the device it was traced on, with TF32 off there, must equal
   native exactly. The other rows isolate what moves a file: onnxruntime's
   own convolution kernels, BatchNorm folded on the other device, and TF32.

       python weights/parity_yolo26_classify_export.py raw --weights LibreYOLO26n-cls.pt --exports exp-n --bundle ref-n.pt --threads 8

3. ``predict``: ``predict()`` of every export loaded through LibreYOLO's
   backends on the bundle's images against native ``predict()`` and against
   the official probabilities, with what the backend read from the file's
   metadata (task, class names, eval settings). Negative row: the file that
   returns probabilities must differ, because the backend takes the softmax
   of what the graph returns. TorchScript must equal native exactly; ONNX
   must give the same classes and probabilities within 1e-5.

       python weights/parity_yolo26_classify_export.py predict --weights LibreYOLO26n-cls.pt --exports exp-n --bundle ref-n.pt --threads 8

4. ``trained``: export a trained checkpoint, reload both files, check that
   the task and the dataset's class names travel, and compare ``predict()``
   on the dataset's validation images.

       python weights/parity_yolo26_classify_export.py trained --weights last.pt --data mnist160 --out exp-trained

5. ``reference-export`` (official environment): the official
   ``export(format="torchscript")`` and ``export(format="onnx")`` with their
   defaults, and what each emits. ``compare-official`` runs those files and
   ours on the bundle's tensors; ``--weights`` adds the single factor that
   isolates what the softmax does not explain (the weight layout).

       python weights/parity_yolo26_classify_export.py reference-export --official yolo26n-cls.pt --out official   # ref env
       python weights/parity_yolo26_classify_export.py compare-official --official-dir official --exports exp-n --bundle ref-n.pt --weights LibreYOLO26n-cls.pt --threads 8

The native side runs with TF32 off. On CUDA the exported files convolve in
TF32 by default: a trace records torch's cuDNN TF32 flag (default on) in each
convolution, and onnxruntime's CUDA provider defaults to ``use_tf32``; the
``raw`` step isolates both.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import torch

from parity_yolo26_export import FORMATS, SUFFIX, _libreyolo, _ort_runner, _TF32, _ts_runner
from parity_yolo26_predict import _fp32_only

_WRONG = "torchscript-probs"  # the deliberately wrong file


def _name(fmt: str, variant: str = "") -> str:
    return f"{fmt}{'-' + variant if variant else ''}{SUFFIX[fmt]}"


# =============================================================================
# 1. export
# =============================================================================


def export(weights: str, out_dir: str) -> None:
    libreyolo = _libreyolo()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    model = libreyolo.LibreYOLO(weights, device="cpu")
    # The files a user gets: torch's default flags while tracing.
    jobs = [(fmt, "", {}, True) for fmt in FORMATS]
    # Single-factor variants.
    jobs += [("onnx", "nosimplify", {"simplify": False}, True), ("onnx", "dynamic", {"dynamic": True}, True)]
    jobs += [("torchscript", "fp32", {}, False)]
    if torch.cuda.is_available():
        jobs += [("torchscript", "cuda", {"device": "cuda"}, True), ("torchscript", "cuda-fp32", {"device": "cuda"}, False)]
    record = {}
    for fmt, variant, options, tf32 in jobs:
        name = _name(fmt, variant)
        start = time.perf_counter()
        with _TF32(tf32):
            model.export(format=fmt, output_path=str(out / name), **options)
        record[name] = {"format": fmt, "variant": variant, "options": options, "tf32_at_trace": tf32}
        print(f"{name}: {time.perf_counter() - start:.1f}s")

    # Negative: a graph that returns the head's softmax.
    from libreyolo.models.yolo26.nn import ClassifyHead

    emitted = ClassifyHead.export_outputs
    ClassifyHead.export_outputs = lambda self, out: out["probs"]
    try:
        model.export(format="torchscript", output_path=str(out / f"{_WRONG}.torchscript"))
    finally:
        ClassifyHead.export_outputs = emitted
    record[f"{_WRONG}.torchscript"] = {"format": "torchscript", "variant": "probs", "options": {}, "tf32_at_trace": True}
    (out / "exports.json").write_text(json.dumps({"weights": str(weights), "task": model.task, "exports": record}, indent=1))


# =============================================================================
# 2. raw graph parity
# =============================================================================


def _inputs(bundle: dict, n: int | None) -> list:
    rows = bundle["rows"] if n is None else bundle["rows"][:n]
    return [row["input"].float().div(255).unsqueeze(0) for row in rows]


def _logits(run, inputs: list) -> torch.Tensor:
    return torch.cat([run(x)[0].float().cpu() for x in inputs])


# What a row must show. ``equal``: the same file arithmetic as native, so 0.
# ``close``: FP32 rounding of another kernel or of a fold on another device.
# ``tf32``: TF32 convolutions; the same classes, and the file must sit as far
# from native as native with TF32 on does. ``differ``: the wrong file.
_CLOSE_TOL = 1e-5
_TF32_TOL = 2e-2


def raw(weights: str, exports: str, bundle_path: str, n: int | None, threads: int | None) -> int:
    import copy

    libreyolo = _libreyolo()
    _fp32_only()
    if threads is not None:
        torch.set_num_threads(threads)
    record = json.loads((Path(exports) / "exports.json").read_text())["exports"]
    bundle = torch.load(bundle_path, map_location="cpu", weights_only=False)
    inputs = _inputs(bundle, n)
    ok = True
    print(f"{len(inputs)} inputs of {bundle['official']}; torch {torch.__version__}; CPU threads {torch.get_num_threads()}")
    print(
        "| export | device | runtime setting | max abs logits vs native | max abs probabilities vs native "
        "| max abs probabilities vs native with TF32 on | max abs logits vs float64 | top-1 equal | expected | result |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|")
    for device in ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]:
        model = libreyolo.LibreYOLO(weights, device=device)
        net = model.inference_network()
        net64 = copy.deepcopy(net).double()

        def native(x, tf32: bool = False, net=net, device=device):
            with torch.no_grad(), _TF32(tf32):
                return (net(x.to(device))["logits"],)

        def float64(x, net64=net64, device=device):
            with torch.no_grad():
                return (net64(x.to(device).double())["logits"],)

        want = _logits(native, inputs)
        exact = torch.cat([float64(x)[0].cpu() for x in inputs])
        want_tf32 = _logits(lambda x: native(x, True), inputs) if device == "cuda" else None
        rows = [("(native)", "torch", native, "equal")]
        for name, entry in record.items():
            path = Path(exports) / name
            if name.startswith(_WRONG):
                rows.append((name, "as loaded", _ts_runner(path, device), "differ"))
            elif entry["format"] == "torchscript":
                # A trace keeps the device its BatchNorm was folded on and the
                # TF32 flag of its convolutions, which matters on CUDA only.
                traced_here = ("cuda" in entry["variant"]) == (device == "cuda")
                runs_tf32 = device == "cuda" and entry["tf32_at_trace"]
                rows.append((name, "as loaded", _ts_runner(path, device), "tf32" if runs_tf32 else "equal" if traced_here else "close"))
            elif device == "cuda":
                rows.append((name, "onnxruntime TF32 on (its default)", _ort_runner(path, device), "tf32"))
                rows.append((name, "onnxruntime TF32 off", _ort_runner(path, device, tf32=False), "close"))
            else:
                rows.append((name, "onnxruntime", _ort_runner(path, device), "close"))
                rows.append((name, "onnxruntime, graph optimizations off", _ort_runner(path, device, optimize=False), "close"))
        if device == "cuda":
            rows.append(("(native, TF32 on)", "torch TF32 on", lambda x: native(x, True), "tf32"))
        for name, setting, run, expected in rows:
            got = _logits(run, inputs)
            logit = float((got - want).abs().max())
            prob = float((got.softmax(1) - want.softmax(1)).abs().max())
            prob_tf32 = None if want_tf32 is None else float((got.softmax(1) - want_tf32.softmax(1)).abs().max())
            to_exact = float((got.double() - exact).abs().max())
            top1 = int((got.argmax(1) == want.argmax(1)).sum())
            all_top1 = top1 == len(inputs)
            passed = {
                "equal": logit == 0,
                "close": all_top1 and prob <= _CLOSE_TOL,
                "tf32": all_top1 and prob <= _TF32_TOL,
                "differ": prob > _TF32_TOL,
            }[expected]
            ok &= passed
            cell = "-" if prob_tf32 is None else f"{prob_tf32:.3g}"
            print(
                f"| {name} | {device} | {setting} | {logit:.3g} | {prob:.3g} | {cell} | {to_exact:.3g} | {top1}/{len(inputs)} | "
                f"{expected} | {'ok' if passed else 'FAIL'} |"
            )
    print("RAW EXPORT PARITY OK" if ok else "RAW EXPORT PARITY: rows marked FAIL")
    return 0 if ok else 1


# =============================================================================
# 3. predict through the backends
# =============================================================================


def _top5(probs: torch.Tensor) -> list:
    return probs.argsort(descending=True)[:5].tolist()


def predict(weights: str, exports: str, bundle_path: str, n: int | None, threads: int | None, json_out: str | None) -> int:
    libreyolo = _libreyolo()
    _fp32_only()
    if threads is not None:
        torch.set_num_threads(threads)
    record = json.loads((Path(exports) / "exports.json").read_text())["exports"]
    bundle = torch.load(bundle_path, map_location="cpu", weights_only=False)
    rows = bundle["rows"] if n is None else bundle["rows"][:n]
    model = libreyolo.LibreYOLO(weights, device="cpu")
    native = [model.predict(row["file"]).probs.data.float().cpu() for row in rows]
    settings = {name: getattr(model, name) for name in ("crop_pct", "interpolation", "norm_mean", "norm_std")}
    report, ok = {}, True
    print(f"{len(rows)} images; native settings {settings}; CPU threads {torch.get_num_threads()}")
    print(
        "| export | task | class names equal | eval settings equal | detection runtime | top-1 equal native | top-5 equal native "
        "| max abs probability vs native | top-1 equal official | max abs probability vs official | expected | result |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for name, entry in record.items():
        if "cuda" in entry["variant"]:
            continue  # the same graph as the CPU trace; the raw step compares them
        backend = libreyolo.LibreYOLO(str(Path(exports) / name), device="cpu")
        got = [backend(row["file"]).probs.data.float().cpu() for row in rows]
        names_equal = backend.names == model.names
        settings_equal = all(
            tuple(getattr(backend, key)) == tuple(value) if isinstance(value, tuple) else getattr(backend, key) == value
            for key, value in settings.items()
        )
        top1 = sum(int(a.argmax()) == int(b.argmax()) for a, b in zip(got, native))
        top5 = sum(_top5(a) == _top5(b) for a, b in zip(got, native))
        prob = max(float((a - b).abs().max()) for a, b in zip(got, native))
        official_top1 = sum(int(a.argmax()) == row["top1"] for a, row in zip(got, rows))
        official_prob = max(float((a - row["probs"]).abs().max()) for a, row in zip(got, rows))
        wrong = name.startswith(_WRONG)
        metadata_ok = backend.task == "classify" and names_equal and settings_equal and backend.yolo26 is None
        if wrong:
            passed = prob > _TF32_TOL
        else:
            # TorchScript runs torch's own kernels: the same numbers. onnxruntime
            # rounds in its own, as the raw step shows against float64.
            exact = entry["format"] == "torchscript"
            passed = metadata_ok and top1 == len(rows) and top5 == len(rows) and (prob == 0 if exact else prob <= _CLOSE_TOL)
        ok &= passed
        report[name] = {"top1": top1, "top5": top5, "prob": prob, "official_top1": official_top1, "official_prob": official_prob}
        print(
            f"| {name} | {backend.task} | {names_equal} | {settings_equal} | {backend.yolo26} | {top1}/{len(rows)} | {top5}/{len(rows)} | "
            f"{prob:.3g} | {official_top1}/{len(rows)} | {official_prob:.3g} | {'differ' if wrong else 'equal'} | {'ok' if passed else 'FAIL'} |"
        )
    print("EXPORT PREDICT PARITY OK" if ok else "EXPORT PREDICT PARITY: rows marked FAIL")
    if json_out:
        Path(json_out).write_text(json.dumps(report, indent=1))
    return 0 if ok else 1


# =============================================================================
# 4. a trained checkpoint
# =============================================================================


def trained(weights: str, data: str, out_dir: str, n: int) -> int:
    libreyolo = _libreyolo()
    from libreyolo.data.classify_dataset import get_class_names

    _fp32_only()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    classes = get_class_names(data, split="train")
    model = libreyolo.LibreYOLO(weights, device="cpu")
    ok = [model.names[i] for i in range(model.nb_classes)] == classes
    print(f"checkpoint task {model.task}, {model.nb_classes} classes; names are the dataset's folders: {ok}")
    images = sorted(p for p in (Path(data) / "val").glob("*/*") if p.is_file())[:: max(1, len(list((Path(data) / "val").glob("*/*"))) // n)][:n]
    want = [model.predict(str(image)).probs.data.float().cpu() for image in images]
    for fmt in FORMATS:
        path = model.export(format=fmt, output_path=str(out / f"trained{SUFFIX[fmt]}"))
        backend = libreyolo.LibreYOLO(path, device="cpu")
        got = [backend(str(image)).probs.data.float().cpu() for image in images]
        same_names = backend.names == model.names
        top1 = sum(int(a.argmax()) == int(b.argmax()) for a, b in zip(got, want))
        prob = max(float((a - b).abs().max()) for a, b in zip(got, want))
        print(
            f"{fmt}: task {backend.task}; names from metadata are the dataset's: {same_names}; classes {backend.nb_classes}; "
            f"top-1 equal native {top1}/{len(images)}; max abs probability {prob:.3g}"
        )
        ok &= same_names and backend.task == "classify" and backend.nb_classes == len(classes)
        ok &= top1 == len(images) and prob <= _CLOSE_TOL
    print("TRAINED EXPORT OK" if ok else "TRAINED EXPORT: see above")
    return 0 if ok else 1


# =============================================================================
# 5. the official export (reference environment) and the comparison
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
        entry = {"file": path.name, "task": model.task}
        if fmt == "onnx":
            import onnx

            proto = onnx.load(str(path))
            dims = lambda v: [d.dim_value or d.dim_param for d in v.type.tensor_type.shape.dim]  # noqa: E731
            entry["inputs"] = {i.name: dims(i) for i in proto.graph.input}
            entry["outputs"] = {o.name: dims(o) for o in proto.graph.output}
            entry["metadata"] = {p.key: p.value[:200] for p in proto.metadata_props}
            entry["opset"] = [o.version for o in proto.opset_import if o.domain in ("", "ai.onnx")]
            entry["last_ops"] = [node.op_type for node in proto.graph.node][-3:]
        else:
            files = {"config.txt": ""}
            module = torch.jit.load(str(path), _extra_files=files)
            with torch.no_grad():
                y = module(torch.zeros(1, 3, 224, 224))
            entry["output_shape"] = list(y.shape)
            entry["output_sum"] = float(y.sum())
            metadata = json.loads(files["config.txt"] or "{}")
            entry["metadata"] = {k: (v if k != "names" else f"{len(v)} names") for k, v in metadata.items()}
        record["files"][fmt] = entry
    (out / "official-export.json").write_text(json.dumps(record, indent=1, default=str))
    print(json.dumps(record, indent=1, default=str))


def compare_official(
    official_dir: str, exports: str, bundle_path: str, n: int | None, weights: str | None, threads: int | None
) -> None:
    """The official default exports against ours on the same tensors: the
    official graphs end in a softmax, ours in the logits.

    With ``weights``, one more row per official file isolates what is left
    after the softmax: the official exporter traces the fused network with
    contiguous weights, ours the channels-last layout ``predict()`` runs on
    an x86 CPU. The row compares the official file with LibreYOLO26's fused
    network laid out contiguously.
    """
    libreyolo = _libreyolo()
    if threads is not None:
        torch.set_num_threads(threads)
    record = json.loads((Path(official_dir) / "official-export.json").read_text())
    bundle = torch.load(bundle_path, map_location="cpu", weights_only=False)
    inputs = _inputs(bundle, n)
    runners = {"onnx": _ort_runner, "torchscript": _ts_runner}
    contiguous = None
    if weights:
        net = libreyolo.LibreYOLO(weights, device="cpu").inference_network().to(memory_format=torch.contiguous_format)
        with torch.no_grad():
            contiguous = torch.cat([net(x)["probs"] for x in inputs])
    print(
        "| official file | its output | sums to 1 | our file | max abs, both as emitted | max abs, official against the softmax of ours "
        "| top-1 equal | max abs, official against LibreYOLO26 fused with contiguous weights |"
    )
    print("|---|---|---|---|---|---|---|---|")
    for fmt in FORMATS:
        theirs = _logits(runners[fmt](Path(official_dir) / record["files"][fmt]["file"], "cpu"), inputs)
        ours = _logits(runners[fmt](Path(exports) / _name(fmt), "cpu"), inputs)
        sums = float((theirs.sum(1) - 1).abs().max())
        layout = "-" if contiguous is None else f"{float((theirs - contiguous).abs().max()):.3g}"
        print(
            f"| {record['files'][fmt]['file']} | {list(theirs.shape[1:])} per image | {sums <= 1e-5} | {_name(fmt)} | "
            f"{float((theirs - ours).abs().max()):.3g} | {float((theirs - ours.softmax(1)).abs().max()):.3g} | "
            f"{int((theirs.argmax(1) == ours.argmax(1)).sum())}/{len(inputs)} | {layout} |"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    steps = parser.add_subparsers(dest="step", required=True)

    p = steps.add_parser("export", help="write the exports of one checkpoint")
    p.add_argument("--weights", required=True)
    p.add_argument("--out", required=True)

    for name in ("raw", "predict"):
        p = steps.add_parser(name)
        p.add_argument("--weights", required=True)
        p.add_argument("--exports", required=True)
        p.add_argument("--bundle", required=True)
        p.add_argument("--n", type=int, default=None, help="images of the bundle to use (default: all)")
        p.add_argument("--threads", type=int, default=None)
        if name == "predict":
            p.add_argument("--json", dest="json_out")

    p = steps.add_parser("trained", help="export a trained checkpoint and reload it")
    p.add_argument("--weights", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=20)

    p = steps.add_parser("reference-export", help="(ref) the official default exports")
    p.add_argument("--official", required=True)
    p.add_argument("--out", required=True)

    p = steps.add_parser("compare-official", help="the official exports against ours")
    p.add_argument("--official-dir", required=True)
    p.add_argument("--exports", required=True)
    p.add_argument("--bundle", required=True)
    p.add_argument("--n", type=int, default=None)
    p.add_argument("--weights", default=None, help="converted checkpoint, for the weight-layout single factor")
    p.add_argument("--threads", type=int, default=None)

    args = parser.parse_args()
    if args.step == "export":
        export(args.weights, args.out)
        return 0
    if args.step == "raw":
        return raw(args.weights, args.exports, args.bundle, args.n, args.threads)
    if args.step == "predict":
        return predict(args.weights, args.exports, args.bundle, args.n, args.threads, args.json_out)
    if args.step == "trained":
        return trained(args.weights, args.data, args.out, args.n)
    if args.step == "reference-export":
        reference_export(args.official, args.out)
        return 0
    compare_official(args.official_dir, args.exports, args.bundle, args.n, args.weights, args.threads)
    return 0


if __name__ == "__main__":
    sys.exit(main())
