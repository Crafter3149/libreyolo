"""Parity of LibreYOLO26 classification with the official YOLO26 classification models.

Two environments, so the official package and LibreYOLO never share a
process. Steps marked (ref) need ``ultralytics`` and do not import LibreYOLO;
the others run in the LibreYOLO environment.

The network, on fixed tensors:

0. (ref) ``reference-raw`` runs the network the official predictor and
   validator build (AutoBackend: Conv+BatchNorm fused on the device, the
   memory layout it picks there) and its single-factor variants (unfused,
   contiguous layout) on fixed uint8 inputs, on CPU and CUDA: the repository
   sample image and seeded COCO val2017 images through the official
   classification transform, one of them at another input size, a batch of
   16 and seeded noise. It stores the probabilities and logits with the
   parameter and tensor counts, the BatchNorm count, the layout and the CPU
   thread count.
   ``compare-raw`` strict-loads the converted checkpoint, compares the
   counts, and runs LibreYOLO26 fused and unfused on the same tensors: fused
   must equal the official network bit for bit, unfused the official unfused
   contiguous one, and each negative row (one factor changed: fusion, layout,
   CPU thread count, the batch-norm ``eps`` of the detection models) must
   differ where its factor applies.

       python weights/parity_yolo26_classify.py reference-raw --official yolo26n-cls.pt --coco coco --out raw-n.pt
       python weights/parity_yolo26_classify.py compare-raw --ref raw-n.pt --weights LibreYOLO26n-cls.pt

predict(), on real images:

1. (ref) ``reference-predict`` picks the repository sample image plus COCO
   val2017 images by fixed seeds (the 101 images of the detection evidence
   first, then further seeds up to ``--n``) and runs the official
   ``predict()`` at its defaults on each. It stores the network input as
   uint8, whether that input equals the uint8 pixels divided by 255 on the
   CPU, the probability vector and the predictor settings.

       python weights/parity_yolo26_classify.py reference-predict --official yolo26n-cls.pt --coco coco --out ref-n.pt

2. ``compare-predict`` runs ``LibreYOLO26.predict()`` on the same files and
   reports per image and in total: the input pixel difference, whether the
   float input is the official one, the top-1 class, the five top classes in
   order and the largest probability difference. An image over target is
   rerun on the official input, which isolates preprocessing from the
   network, and on a cv2-decoded image, which isolates the decoder.
   ``--negative bicubic`` resizes with another filter, so the inputs and the
   probabilities must then differ.

   Single factors for CUDA, where the official ``predict()`` differs from
   LibreYOLO26 in two ways: it fuses Conv+BatchNorm on the CPU and then moves
   the network to the device (``--fuse-on cpu``), and it scales the uint8
   input to 0-1 on the device (``--scale-on device``).

       python weights/parity_yolo26_classify.py compare-predict --bundle ref-n.pt --weights LibreYOLO26n-cls.pt --threads 8

   ``--threads`` sets torch's CPU thread count to the official predictor's.

val(), on a folder-per-class dataset whose class folders are ImageNet
WordNet ids (``--data`` is the dataset root holding ``train/`` and ``val/``):

3. (ref) ``reference-val`` runs the official ``val()`` at its defaults and
   writes, per image, the label, the five classes its validator ranked first
   and the probability vector, with its own top-1 and top-5 accuracy, its
   settings and the network that ran. The official validation loader
   shuffles the images, so the step reads them in the main process
   (``workers=0``) and records the order they are drawn in. By default it
   validates as ``YOLO(checkpoint).val()`` does: the model is loaded on the
   CPU and its BatchNorm folded there before it moves to the device.
   ``--from-path`` hands the official validator the checkpoint path instead,
   as the ``yolo val`` command does: it then loads the weights onto the
   device and folds there.
4. ``libre-val`` runs ``LibreYOLO26.val()`` at its defaults and writes the
   same. Two single factors separate its probabilities from the official
   ones on CUDA: ``--fuse-on cpu`` folds BatchNorm where the official
   validator folds it, and ``--order-of ref-val`` reads the images in the
   order the official loader drew them, so every batch holds the same
   images. ``--negative folder-order`` numbers the classes by
   folder order instead of mapping the WordNet ids onto the ImageNet
   indices, so the labels must then differ.
5. ``compare-val`` pairs the two runs by file and reports whether the labels
   are equal, the counts of top-1 and top-5 correct images on each side, the
   images whose top-1 class or five top classes differ and the largest
   probability difference. For an image whose probabilities differ it decodes
   the file with cv2 and with Pillow and reports their pixel difference.

       python weights/parity_yolo26_classify.py reference-val --official yolo26n-cls.pt --data imagenette160 --out ref-val
       python weights/parity_yolo26_classify.py libre-val --weights LibreYOLO26n-cls.pt --data imagenette160 --out our-val
       python weights/parity_yolo26_classify.py compare-val --ref ref-val --ours our-val

TF32 is disabled on both sides. Defaults run predict on CPU, val on CUDA.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

from parity_yolo26_predict import _fp32_only, _network_record, _official_cuda_factors, _select_images, _to_uint8

_RAW_KEYS = ("probs", "logits")
_BATCH = 16
# Images of the detection evidence: the sample plus 100 by seed 0.
_DETECTION_EVIDENCE_IMAGES = 100
_PROB_TOL = 1e-6


def _predict_images(coco: Path, n: int, seed: int) -> list[Path]:
    """``n`` distinct images: those of the detection evidence at ``seed``, then
    the picks of the following seeds, in order."""
    files: list[Path] = []
    while len(files) < n:
        for file in _select_images(coco, _DETECTION_EVIDENCE_IMAGES, seed):
            if file not in files and len(files) < n:
                files.append(file)
        seed += 1
    return files


# =============================================================================
# predict(): reference (official package)
# =============================================================================


def reference_predict(official: str, coco: Path, n: int, seed: int, device: str, out: str) -> None:
    import ultralytics
    from ultralytics import YOLO

    _fp32_only()
    files = _predict_images(coco, n, seed)
    model = YOLO(official)
    model.predict(str(files[0]), device=device, verbose=False)  # builds the predictor
    predictor = model.predictor
    net = predictor.model.model
    seen: dict = {}
    hook = net.register_forward_pre_hook(lambda mod, a: seen.__setitem__("x", a[0].detach()))
    settings = {
        **{k: getattr(predictor.args, k, None) for k in ("imgsz", "half", "batch", "augment")},
        "transforms": [str(t) for t in predictor.transforms.transforms],
        "network": _network_record(net),
        "threads": torch.get_num_threads(),
    }
    rows = []
    for f in files:
        r = model.predict(str(f), device=device, verbose=False)[0]
        pixels = _to_uint8(seen["x"])
        rows.append(
            {
                "file": str(f),
                "orig_hw": tuple(r.orig_shape),
                "input": pixels,
                "input_is_cpu_division": bool(torch.equal(seen["x"][0].cpu(), pixels.float().div(255))),
                "probs": r.probs.data.float().cpu(),
                "top1": int(r.probs.top1),
                "top5": [int(i) for i in r.probs.top5],
            }
        )
    hook.remove()
    bundle = {
        "official": Path(official).name,
        "seed": seed,
        "device": device,
        "settings": settings,
        "names": {int(i): str(name) for i, name in model.names.items()},
        "rows": rows,
        "versions": {"torch": str(torch.__version__), "ultralytics": str(ultralytics.__version__)},
    }
    torch.save(bundle, out)
    print(f"Wrote {out}: {len(rows)} images, settings {settings}")


# =============================================================================
# predict(): compare (LibreYOLO)
# =============================================================================


def _probs_row(ref: dict, probs: torch.Tensor) -> dict:
    probs = probs.float().cpu()
    top5 = probs.argsort(descending=True)[:5].tolist()
    return {
        "top1_ref": ref["top1"],
        "top1_ours": int(probs.argmax()),
        "top5_equal": top5 == ref["top5"],
        "probs_max_abs": float((probs.double() - ref["probs"].double()).abs().max()),
    }


def _on_target(m: dict) -> bool:
    return m["top1_ref"] == m["top1_ours"] and m["top5_equal"] and m["probs_max_abs"] <= _PROB_TOL


def compare_predict(
    bundle_path: str,
    weights: str,
    device: str,
    json_out: str | None,
    threads: int | None,
    fuse: bool,
    negative: str | None = None,
    fuse_on: str = "device",
    scale_on: str = "cpu",
) -> int:
    import cv2

    from _conversion_utils import add_repo_root_to_path

    add_repo_root_to_path()
    from libreyolo import LibreYOLO

    _fp32_only()
    if threads is not None:
        # CPU convolutions round differently per thread count; the official
        # CPU predictor runs with the count its select_device sets.
        torch.set_num_threads(threads)
    bundle = torch.load(bundle_path, map_location="cpu", weights_only=False)
    model = LibreYOLO(weights, device=device)
    model.fuse = fuse
    if negative == "bicubic":
        model.interpolation = "bicubic"
    _official_cuda_factors(model, fuse_on, scale_on, "as-drawn")
    seen: dict = {}
    forward = model._forward

    def recording_forward(x):
        seen["x"] = x.detach()
        return forward(x)

    model._forward = recording_forward

    report = {"settings_ref": bundle["settings"], "rows": []}
    names_equal = sum(model.names[i] == bundle["names"][i] for i in bundle["names"])
    for ref in bundle["rows"]:
        r = model.predict(ref["file"])
        x = seen["x"][0].cpu()
        pixels = _to_uint8(seen["x"])
        same_shape = pixels.shape == ref["input"].shape
        m = _probs_row(ref, r.probs.data)
        m.update(
            file=Path(ref["file"]).name,
            input_ref=list(ref["input"].shape),
            input_ours=list(pixels.shape),
            pixel_max_diff=int((pixels.int() - ref["input"].int()).abs().max()) if same_shape else None,
            # Our float input against the official uint8 pixels divided by 255 on the CPU.
            input_is_cpu_division=bool(same_shape and torch.equal(x, ref["input"].float().div(255))),
            input_is_cpu_division_ref=ref["input_is_cpu_division"],
        )
        if not _on_target(m):
            # Single factors: our network on the official input, scaled on the CPU
            # and on the device; our whole predict() on a cv2-decoded image.
            inputs = {
                "on_official_pixels": ref["input"].float().div(255).unsqueeze(0).to(model.device),
                "on_official_input": ref["input"].to(model.device).float().div_(255).unsqueeze(0),
            }
            for name, tensor in inputs.items():
                with torch.no_grad():
                    m[name] = _probs_row(ref, model._postprocess(forward(tensor), 0.25, 0.5, None, ratio=None)["probs"])
            m["on_cv2_decode"] = _probs_row(ref, model.predict(cv2.imread(ref["file"]), color_format="bgr").probs.data)
        report["rows"].append(m)

    rows = report["rows"]
    over = [m for m in rows if not _on_target(m)]
    pixel = [m["pixel_max_diff"] for m in rows if m["pixel_max_diff"] is not None]
    worst = max(rows, key=lambda m: (m["top1_ref"] != m["top1_ours"], not m["top5_equal"], m["probs_max_abs"]))
    print(f"reference settings: {json.dumps(bundle['settings'], default=str)}")
    print(
        f"reference versions: {bundle['versions']}; reference device {bundle['device']}; torch here {torch.__version__}; "
        f"device {device}; threads {torch.get_num_threads()}; fuse {model.fuse}; class names equal {names_equal}/{len(bundle['names'])}"
    )
    print(
        "| images | input shape equal | max pixel diff | float input identical | official input is uint8 / 255 on the CPU "
        "| top-1 equal | top-5 equal | over target | max abs probability | worst image |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|")
    print(
        f"| {len(rows)} | {sum(m['input_ref'] == m['input_ours'] for m in rows)} | {max(pixel) if pixel else '-'} | "
        f"{sum(m['input_is_cpu_division'] for m in rows)} | {sum(m['input_is_cpu_division_ref'] for m in rows)} | "
        f"{sum(m['top1_ref'] == m['top1_ours'] for m in rows)} | {sum(m['top5_equal'] for m in rows)} | {len(over)} | "
        f"{max(m['probs_max_abs'] for m in rows):.3g} | {worst['file']} ({worst['probs_max_abs']:.3g}) |"
    )
    for m in over:
        print(f"    over target {m['file']}: {json.dumps(m)}")
    ok = not over
    print("PREDICT PARITY OK" if ok else "PREDICT PARITY: images over target listed above")
    if json_out:
        Path(json_out).write_text(json.dumps(report, indent=1, default=str))
    return 0 if ok else 1


# =============================================================================
# Raw network outputs on fixed tensors: official fused network vs LibreYOLO26
# =============================================================================


def _raw_inputs(coco: Path, seed: int) -> list:
    """Named uint8 ``(B, 3, S, S)`` RGB inputs drawn by the official classification transform."""
    import torchvision.transforms as T
    from PIL import Image
    from ultralytics.data.augment import classify_transforms
    from ultralytics.utils.patches import imread

    files = _select_images(coco, _BATCH, seed)

    def crop(file: Path, size: int) -> torch.Tensor:
        resize, center_crop = classify_transforms(size).transforms[:2]
        rgb = Image.fromarray(imread(str(file))[..., ::-1].copy())
        return T.functional.pil_to_tensor(center_crop(resize(rgb)))

    generator = torch.Generator().manual_seed(seed)
    return [
        {"name": f"{files[0].name} 224", "x": crop(files[0], 224)[None]},
        {"name": f"{files[1].name} 224", "x": crop(files[1], 224)[None]},
        {"name": f"{files[2].name} 320", "x": crop(files[2], 320)[None]},
        {"name": f"batch {_BATCH} 224", "x": torch.stack([crop(f, 224) for f in files[1:]])},
        {"name": "noise 224", "x": torch.randint(0, 256, (1, 3, 224, 224), generator=generator, dtype=torch.uint8)},
    ]


def reference_raw(official: str, coco: Path, seed: int, devices: list[str], out: str) -> None:
    """(ref) Probabilities and logits of the network the official predictor and
    validator run, and of the single-factor variants."""
    import os

    os.environ.setdefault("YOLO_AUTOINSTALL", "False")
    import ultralytics
    from ultralytics.nn.autobackend import AutoBackend

    _fp32_only()
    inputs = _raw_inputs(coco, seed)
    variants = {
        "official": {"fuse": True},
        "unfused": {"fuse": False},
        "fused_contiguous": {"fuse": True, "channels_last": False},
        "unfused_contiguous": {"fuse": False, "channels_last": False},
    }
    runs: dict = {}
    counts: dict = {}
    for device in devices:
        for variant, extra in variants.items():
            backend = AutoBackend(official, device=torch.device(device), verbose=False, **extra)
            net = backend.model.eval()
            if variant.startswith("unfused"):
                counts = {
                    "n_params": sum(p.numel() for p in net.parameters()),
                    "n_tensors": len(net.state_dict()),
                    "batchnorm_eps": sorted({m.eps for m in net.modules() if isinstance(m, torch.nn.BatchNorm2d)}),
                }
            outputs = []
            for item in inputs:
                with torch.no_grad():
                    probs, logits = net(item["x"].to(device).float() / 255)
                outputs.append({"probs": probs.cpu(), "logits": logits.cpu()})
            # On CPU the official loader sets torch's thread count, and CPU
            # convolutions round differently per thread count.
            runs[(device, variant)] = {
                "network": _network_record(net),
                "threads": torch.get_num_threads(),
                "outputs": outputs,
            }
            print(device, variant, runs[(device, variant)]["network"], "threads", torch.get_num_threads())
            del backend, net
    bundle = {
        "official": Path(official).name,
        "inputs": inputs,
        "runs": runs,
        **counts,
        "versions": {"torch": str(torch.__version__), "ultralytics": str(ultralytics.__version__)},
    }
    torch.save(bundle, out)
    print(f"Wrote {out}: {len(inputs)} inputs, {len(runs)} runs, {counts}")


def _raw_rows(device: str, run: dict, default_threads: int) -> list:
    """``(LibreYOLO26 setting, threads, official run, expected)`` rows for one device.

    The first two must be equal bit for bit. The others are negative checks
    and single factors: each changes one thing that separates two networks
    and must differ where it applies.
    """
    threads = run["threads"]
    rows = [
        ("fused", threads, "official", "equal"),
        ("unfused", threads, "unfused_contiguous", "equal"),
        ("unfused", threads, "official", "differ"),
        ("fused", threads, "fused_contiguous", "differ" if run["network"]["channels_last"] else "equal"),
        ("fused, detection batch-norm eps", threads, "official", "differ"),
        ("unfused, detection batch-norm eps", threads, "unfused_contiguous", "differ"),
    ]
    if device == "cpu" and default_threads != threads:
        rows.append(("fused", default_threads, "official", "differ"))
    return rows


def _libre_raw(model, inputs: list, device: str, setting: str, threads: int) -> list:
    """LibreYOLO26 probabilities and logits for ``inputs`` under one setting."""
    import dataclasses

    from libreyolo.models.yolo26 import nn as yolo26_nn

    model.fuse = setting.startswith("fused")
    network = yolo26_nn.HEADS[model.task]
    previous = torch.get_num_threads()
    torch.set_num_threads(threads)
    try:
        if "detection batch-norm eps" in setting:
            # Negative: the eps of the detection and segmentation networks.
            detection = yolo26_nn.HEADS["detect"]
            yolo26_nn.HEADS[model.task] = dataclasses.replace(network, bn_eps=detection.bn_eps)
            net = yolo26_nn.LibreYOLO26Model(model.size, model.nb_classes, model.task).to(device)
            net.load_state_dict(model.model.state_dict())
            net = yolo26_nn.fused_network(net) if model.fuse else net.eval()
        else:
            net = model.inference_network()
        outs = []
        with torch.no_grad():
            for item in inputs:
                out = net(item["x"].to(device).float() / 255)
                outs.append({key: out[key].cpu() for key in _RAW_KEYS})
    finally:
        yolo26_nn.HEADS[model.task] = network
        torch.set_num_threads(previous)
    return outs


def compare_raw(ref_path: str, weights: str) -> int:
    from _conversion_utils import add_repo_root_to_path

    add_repo_root_to_path()
    from libreyolo import LibreYOLO
    from libreyolo.utils.serialization import load_untrusted_torch_file

    _fp32_only()
    ref = torch.load(ref_path, map_location="cpu", weights_only=False)
    devices = sorted({device for device, _ in ref["runs"]})
    default_threads = torch.get_num_threads()

    model = LibreYOLO(weights, device="cpu")
    checkpoint = load_untrusted_torch_file(weights, map_location="cpu", context="parity")
    load = model.model.load_state_dict(checkpoint["model"], strict=True)
    eps = sorted({m.eps for m in model.model.modules() if isinstance(m, torch.nn.BatchNorm2d)})
    counts = {
        "family": model.family,
        "task": model.task,
        "size": model.size,
        "missing": len(load.missing_keys),
        "unexpected": len(load.unexpected_keys),
        "n_params": sum(p.numel() for p in model.model.parameters()),
        "n_params_ref": ref["n_params"],
        "n_tensors": len(model.model.state_dict()),
        "n_tensors_ref": ref["n_tensors"],
        "batchnorm_eps": eps,
        "batchnorm_eps_ref": ref["batchnorm_eps"],
    }
    ok = (
        model.family == "yolo26"
        and model.task == "classify"
        and not load.missing_keys
        and not load.unexpected_keys
        and counts["n_params"] == ref["n_params"]
        and counts["n_tensors"] == ref["n_tensors"]
        and eps == ref["batchnorm_eps"]
    )
    print(f"load: {counts} -> {'ok' if ok else 'FAIL'}")
    print(
        f"reference {ref['official']} ({ref['versions']}), here torch {torch.__version__}, "
        f"default threads {default_threads}"
    )
    print(
        "| device | LibreYOLO26 | threads | official run | inputs | max abs probabilities | max abs logits "
        "| top-1 equal | expected | result |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|")
    for device in devices:
        model = LibreYOLO(weights, device=device)
        official = ref["runs"][(device, "official")]
        ours: dict = {}
        for setting, threads, variant, expected in _raw_rows(device, official, default_threads):
            if (setting, threads) not in ours:
                ours[(setting, threads)] = _libre_raw(model, ref["inputs"], device, setting, threads)
            pairs = list(zip(ours[(setting, threads)], ref["runs"][(device, variant)]["outputs"]))
            diff = {
                key: max(
                    float((o[key] - t[key]).abs().max()) if o[key].shape == t[key].shape else float("inf")
                    for o, t in pairs
                )
                for key in _RAW_KEYS
            }
            top1 = sum(int((o["probs"].argmax(1) == t["probs"].argmax(1)).sum()) for o, t in pairs)
            images = sum(len(t["probs"]) for _, t in pairs)
            passed = all(v == 0 for v in diff.values()) == (expected == "equal")
            ok &= passed
            print(
                f"| {device} | {setting} | {threads} | {variant} | {len(pairs)} | {diff['probs']:.3g} | "
                f"{diff['logits']:.3g} | {top1}/{images} | {expected} | {'ok' if passed else 'FAIL'} |"
            )
        del model
    print("RAW PARITY OK" if ok else "RAW PARITY: rows marked FAIL")
    return 0 if ok else 1


# =============================================================================
# val(): both sides, then one comparison
# =============================================================================


def _relative(files: list, root: str) -> list[str]:
    return [Path(f).resolve().relative_to(Path(root).resolve()).as_posix() for f in files]


def reference_val(official: str, data: str, out_dir: str, batch: int | None, from_path: bool = False) -> None:
    import os

    os.environ.setdefault("YOLO_AUTOINSTALL", "False")
    import ultralytics
    from ultralytics import YOLO
    from ultralytics.models.yolo.classify import ClassificationValidator

    _fp32_only()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    kwargs = {
        "data": data, "plots": False, "device": 0, "workers": 0,
        "project": str(out), "name": "run", "exist_ok": True,
    }
    if batch is not None:
        kwargs["batch"] = batch
    used: dict = {}
    probs: list = []
    drawn: list = []
    record: dict = {}

    def start(validator) -> None:
        names = ("imgsz", "batch", "half", "split", "rect", "augment", "single_cls", "fraction")
        used.update({k: getattr(validator.args, k, None) for k in names})
        dataset = validator.dataloader.dataset
        used["transforms"] = [str(t) for t in dataset.torch_transforms.transforms]
        used["shuffled"] = type(validator.dataloader.sampler).__name__
        read = dataset.get_image_and_label

        def recording(index, *args, **kwargs):
            drawn.append(index)
            return read(index, *args, **kwargs)

        dataset.get_image_and_label = recording
        # Each batch's network output passes through here, after the warmup.
        postprocess = validator.postprocess

        def recording_postprocess(preds):
            probs.append(preds[0].float().cpu())
            return postprocess(preds)

        validator.postprocess = recording_postprocess

    def end(validator) -> None:
        samples = validator.dataloader.dataset.samples
        record["files"] = [samples[index][0] for index in drawn]
        record["targets"] = torch.cat(validator.targets).long()
        record["top5"] = torch.cat(validator.pred).long()

    if from_path:
        validator = ClassificationValidator(args={"model": official, "imgsz": 224, **kwargs})
        validator.add_callback("on_val_start", start)
        validator.add_callback("on_val_end", end)
        validator()
        metrics = validator.metrics
    else:
        model = YOLO(official)
        model.add_callback("on_val_start", start)
        model.add_callback("on_val_end", end)
        metrics = model.val(**kwargs)
    summary = {
        "settings": {**kwargs, **used},
        "loaded": "checkpoint path (weights loaded onto the device)" if from_path else "YOLO(checkpoint) (model loaded on the CPU)",
        "top1": float(metrics.top1),
        "top5": float(metrics.top5),
        "versions": {"torch": str(torch.__version__), "ultralytics": str(ultralytics.__version__)},
    }
    torch.save(
        {
            "files": _relative(record["files"], data),
            "targets": record["targets"],
            "top5": record["top5"],
            "probs": torch.cat(probs),
            "summary": summary,
        },
        out / "val.pt",
    )
    print(json.dumps(summary, default=str))


def libre_val(
    weights: str,
    data: str,
    out_dir: str,
    batch: int | None,
    workers: int,
    fuse_on: str,
    negative: str | None,
    order_of: str | None = None,
) -> None:
    from _conversion_utils import add_repo_root_to_path

    add_repo_root_to_path()
    from libreyolo import LibreYOLO
    from libreyolo.models.yolo26 import validator as yolo26_validator

    _fp32_only()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    model = LibreYOLO(weights, device="cuda")
    _official_cuda_factors(model, fuse_on, "cpu", "as-drawn")
    if negative == "folder-order":
        model.names = {index: f"class_{index}" for index in model.names}
    seen: dict = {"probs": [], "logits": [], "targets": []}
    order = torch.load(Path(order_of) / "val.pt", map_location="cpu", weights_only=False)["files"] if order_of else None

    class Recording(yolo26_validator.VALIDATORS["classify"]):
        def _setup_dataloader(self):
            loader = super()._setup_dataloader()
            if order is not None:  # single factor: the official loader's batches
                folder = loader.dataset._impl
                by_file = dict(zip(_relative([path for path, _ in folder.samples], data), folder.samples))
                folder.samples = [by_file[file] for file in order]
                folder.targets = [label for _, label in folder.samples]
            return loader

        def _update_metrics(self, preds, targets, img_info, img_ids=None):
            seen["validator"] = self
            seen["probs"].append(preds["probs"].float().cpu())
            seen["logits"].append(preds["logits"].float().cpu())
            seen["targets"].append(targets.long().cpu())
            super()._update_metrics(preds, targets, img_info, img_ids)

    validator = yolo26_validator.VALIDATORS["classify"]
    yolo26_validator.VALIDATORS["classify"] = Recording
    try:
        kwargs = {} if batch is None else {"batch": batch}
        metrics = model.val(data=data, workers=workers, project=str(out), name="run", exist_ok=True, plots=False, **kwargs)
    finally:
        yolo26_validator.VALIDATORS["classify"] = validator
    ran = seen["validator"]
    logits = torch.cat(seen["logits"])
    summary = {
        "settings": {
            "data": data, "batch": ran.config.batch_size, "imgsz": ran.config.imgsz, "half": ran.config.half,
            "fuse_on": fuse_on, "order_of": order_of,
        },
        "network": _network_record(model.inference_network()),
        "top1": float(metrics["metrics/accuracy_top1"]),
        "top5": float(metrics["metrics/accuracy_top5"]),
        "transforms": [str(t) for t in ran.dataloader.dataset.transform.transforms],
    }
    torch.save(
        {
            "files": _relative([path for path, _ in ran.dataloader.dataset._impl.samples], data),
            "targets": torch.cat(seen["targets"]),
            # The classes the validator ranks first: the largest logits.
            "top5": logits.topk(min(5, logits.shape[1]), dim=1).indices,
            "probs": torch.cat(seen["probs"]),
            "summary": summary,
        },
        out / "val.pt",
    )
    print(json.dumps(summary, default=str))


def _decoder_difference(path: Path) -> int:
    """Largest pixel difference between the cv2 and the Pillow decode of a file (-1: shapes differ)."""
    import cv2
    import numpy as np
    from PIL import Image

    bgr = cv2.imread(str(path))
    rgb = np.asarray(Image.open(path).convert("RGB"))
    if bgr is None or bgr.shape != rgb.shape:
        return -1
    return int(np.abs(bgr[..., ::-1].astype(np.int16) - rgb.astype(np.int16)).max())


def compare_val(ref_dir: str, ours_dir: str, data: str | None) -> int:
    ref = torch.load(Path(ref_dir) / "val.pt", map_location="cpu", weights_only=False)
    ours = torch.load(Path(ours_dir) / "val.pt", map_location="cpu", weights_only=False)
    print(f"reference: {json.dumps(ref['summary'], default=str)}")
    print(f"ours: {json.dumps(ours['summary'], default=str)}")
    position = {file: i for i, file in enumerate(ours["files"])}
    same_files = set(position) == set(ref["files"]) and len(position) == len(ref["files"])
    same_order = ours["files"] == ref["files"]
    if not same_files:
        print(f"FILES DIFFER: reference {len(ref['files'])}, ours {len(ours['files'])}")
        return 1
    order = torch.tensor([position[file] for file in ref["files"]])
    o_targets, o_top5, o_probs = ours["targets"][order], ours["top5"][order], ours["probs"][order]
    r_targets, r_top5, r_probs = ref["targets"], ref["top5"], ref["probs"]
    n = len(r_targets)
    labels_equal = int((o_targets == r_targets).sum())

    def correct(top5, targets):
        hits = top5 == targets[:, None]
        return int(hits[:, 0].sum()), int(hits.any(1).sum())

    r_top1, r_top5_hits = correct(r_top5, r_targets)
    o_top1, o_top5_hits = correct(o_top5, o_targets)
    top1_differs = (o_top5[:, 0] != r_top5[:, 0]).nonzero().flatten().tolist()
    top5_differs = (o_top5 != r_top5).any(1).nonzero().flatten().tolist()
    prob_diff = (o_probs.double() - r_probs.double()).abs().amax(1)
    moved = (prob_diff > 0).nonzero().flatten().tolist()
    print(
        "| images | same order | labels equal | top-1 correct official / ours | top-5 correct official / ours "
        "| own top-1 official / ours | own top-5 official / ours | top-1 class differs | top-5 classes differ "
        "| images with another probability | max abs probability |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    print(
        f"| {n} | {same_order} | {labels_equal} | {r_top1} / {o_top1} | {r_top5_hits} / {o_top5_hits} | "
        f"{ref['summary']['top1']:.6f} / {ours['summary']['top1']:.6f} | {ref['summary']['top5']:.6f} / {ours['summary']['top5']:.6f} | "
        f"{len(top1_differs)} | {len(top5_differs)} | {len(moved)} | {float(prob_diff.max()):.3g} |"
    )
    for i in sorted(set(top1_differs + top5_differs))[:20]:
        print(
            f"    {ref['files'][i]}: label {int(r_targets[i])}, official top-5 {r_top5[i].tolist()}, ours {o_top5[i].tolist()}, "
            f"max abs probability {float(prob_diff[i]):.3g}"
        )
    if data and moved:
        worst = sorted(moved, key=lambda i: -float(prob_diff[i]))[:20]
        decoders = {ref["files"][i]: _decoder_difference(Path(data) / ref["files"][i]) for i in worst}
        differing = {file: diff for file, diff in decoders.items() if diff != 0}
        print(
            f"decoders (cv2 against Pillow) on the {len(worst)} images whose probabilities moved most: "
            f"{len(differing)} decode to other pixels {differing}"
        )
    ok = labels_equal == n and (r_top1, r_top5_hits) == (o_top1, o_top5_hits)
    print("VAL PARITY OK" if ok else "VAL PARITY FAILED")
    return 0 if ok else 1


def _bool(text: str) -> bool:
    return text.lower() in ("1", "true", "yes")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    steps = parser.add_subparsers(dest="step", required=True)

    p = steps.add_parser("reference-raw", help="(ref) official network outputs on fixed tensors")
    p.add_argument("--official", required=True, help="official yolo26{n,s,m,l,x}-cls.pt")
    p.add_argument("--coco", type=Path, required=True, help="folder with images/val2017 and annotations/")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--devices", nargs="+", default=["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
    p.add_argument("--out", required=True)

    p = steps.add_parser("compare-raw", help="LibreYOLO26 on the tensors of a reference-raw bundle")
    p.add_argument("--ref", required=True)
    p.add_argument("--weights", required=True, help="converted LibreYOLO26 classification checkpoint")

    p = steps.add_parser("reference-predict", help="(ref) official predict() on the selected images")
    p.add_argument("--official", required=True)
    p.add_argument("--coco", type=Path, required=True)
    p.add_argument("--n", type=int, default=201)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", required=True)

    p = steps.add_parser("compare-predict", help="LibreYOLO26 predict() against a reference bundle")
    p.add_argument("--bundle", required=True)
    p.add_argument("--weights", required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--json", dest="json_out")
    p.add_argument("--threads", type=int, default=None, help="torch CPU threads (the official CPU predictor: min(8, cpus - 1))")
    p.add_argument("--fuse", type=_bool, default=True)
    p.add_argument("--negative", choices=("bicubic",), default=None, help="change one preprocessing factor on purpose")
    p.add_argument("--fuse-on", choices=("device", "cpu"), default="device", help="single factor: where BatchNorm is folded")
    p.add_argument("--scale-on", choices=("cpu", "device"), default="cpu", help="single factor: where the input is scaled to 0-1")

    p = steps.add_parser("reference-val", help="(ref) official val() on a folder-per-class dataset")
    p.add_argument("--official", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--batch", type=int, default=None)
    p.add_argument("--from-path", action="store_true", help="give the official validator the checkpoint path, as `yolo val` does")

    p = steps.add_parser("libre-val", help="LibreYOLO26 val() on a folder-per-class dataset")
    p.add_argument("--weights", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--batch", type=int, default=None)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--fuse-on", choices=("device", "cpu"), default="device", help="single factor: where BatchNorm is folded")
    p.add_argument("--order-of", default=None, help="single factor: a reference-val folder whose image order to read in")
    p.add_argument("--negative", choices=("folder-order",), default=None, help="break the label mapping on purpose")

    p = steps.add_parser("compare-val", help="per-image comparison of two val runs")
    p.add_argument("--ref", required=True)
    p.add_argument("--ours", required=True)
    p.add_argument("--data", default=None, help="dataset root, to compare the decoders on images that differ")

    args = parser.parse_args()
    if args.step == "reference-val":
        reference_val(args.official, args.data, args.out, args.batch, args.from_path)
        return 0
    if args.step == "libre-val":
        libre_val(args.weights, args.data, args.out, args.batch, args.workers, args.fuse_on, args.negative, args.order_of)
        return 0
    if args.step == "compare-val":
        return compare_val(args.ref, args.ours, args.data)
    if args.step == "reference-raw":
        reference_raw(args.official, args.coco, args.seed, args.devices, args.out)
        return 0
    if args.step == "compare-raw":
        return compare_raw(args.ref, args.weights)
    if args.step == "reference-predict":
        reference_predict(args.official, args.coco, args.n, args.seed, args.device, args.out)
        return 0
    return compare_predict(
        args.bundle, args.weights, args.device, args.json_out, args.threads, args.fuse, args.negative, args.fuse_on, args.scale_on
    )


if __name__ == "__main__":
    sys.exit(main())
