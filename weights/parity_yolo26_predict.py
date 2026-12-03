"""End-to-end parity of LibreYOLO26 ``predict()`` and ``val()`` with the official YOLO26.

Two environments, so the official package and LibreYOLO never share a
process. Steps marked (ref) need ``ultralytics`` and do not import LibreYOLO;
the others run in the LibreYOLO environment (``pycocotools`` for ``score``).

The network, on fixed canvases:

0. (ref) ``reference-raw`` runs the network the official predictor and
   validator build (AutoBackend: Conv+BatchNorm fused on the device, the
   memory layout it picks there) and its single-factor variants (unfused,
   contiguous layout) on the predict canvases of a ``reference-predict``
   bundle and on the validator's rect canvases, on CPU and CUDA, and stores
   their raw outputs (boxes and class logits; for a segmentation model also
   the mask coefficients and the prototypes) with the BatchNorm count,
   layout and CPU thread count.
   ``compare-raw`` runs LibreYOLO26 fused and unfused on the same tensors:
   fused must equal the official network bit for bit, unfused the official
   unfused contiguous one, and each negative row (one factor changed) must
   differ where its factor applies.

       python weights/parity_yolo26_predict.py reference-raw --official yolo26n.pt --bundle ref-n.pt --out raw-n.pt
       python weights/parity_yolo26_predict.py compare-raw --ref raw-n.pt --weights LibreYOLO26n.pt

   On CPU the outputs depend on torch's thread count: the official loader
   sets ``min(8, cpus - 1)``, LibreYOLO leaves torch's default, so the
   LibreYOLO side runs at the reference's count and adds a row at its own.

predict(), on real images:

1. (ref) ``reference-predict`` picks the repository sample image plus ``--n``
   COCO val2017 images by a fixed seed, an equal share from each aspect-ratio
   decile, and runs the official ``predict()`` twice per image: with its
   defaults (one-to-many branch and NMS) and with ``nms=False`` (one-to-one
   branch). It stores the input canvas, the detections, the head branch that
   ran and the predictor settings; for a segmentation model also each
   detection's mask on the original image, as the official ``Results`` draws
   it there (``scale_masks`` above one half, or ``Masks.crops`` for the
   box-local masks it returns past a pixel budget), its mask on the canvas
   (``Masks.data``) and which of the two mask paths the predictor took.

       python weights/parity_yolo26_predict.py reference-predict --official yolo26n.pt --coco coco --out ref-n.pt

2. ``compare-predict`` runs ``LibreYOLO26.predict()`` with its defaults and
   with ``end2end=True`` on the same files and reports, per image and in
   total: the canvas shape and pixel difference, the detection count, the
   classes, the largest box difference (original-image pixels, matched
   detections) and the largest score difference; for segmentation, per
   matched detection, the mask IoU and the count of differing pixels on the
   original image. An image over target is rerun on the official canvas,
   which isolates preprocessing from the network and postprocessing, and
   once more on that canvas scaled to 0-1 on the device as the official
   predictor scales it (``div_(255)`` there; on CUDA that multiplies by the
   rounded reciprocal); an image whose masks differ is compared again on the
   canvas, which isolates the mask drawn there from its resize to the
   original image.
   ``--negative nearest`` upsamples the prototypes by nearest neighbour
   instead of bilinearly, so the masks must then differ.

   Two single factors for CUDA, where the official ``YOLO(...).predict()``
   differs from LibreYOLO26 in two ways: it fuses Conv+BatchNorm on the CPU
   and then moves the network to the device (``--fuse-on cpu``; LibreYOLO26
   fuses on the device), and it scales the uint8 canvas to 0-1 on the device
   (``--scale-on device``; on CUDA a multiplication by the rounded
   reciprocal of 255, LibreYOLO26 divides on the CPU). A third: its input is
   a contiguous tensor, LibreYOLO26's the channels-last strided view of the
   HWC canvas (``--layout contiguous``), which on CUDA carries the
   channels-last layout through the convolutions.

       python weights/parity_yolo26_predict.py compare-predict --bundle ref-n.pt --weights LibreYOLO26n.pt --threads 8 --json n.json

   ``--threads`` sets torch's CPU thread count to the official predictor's
   (its bundles are made on CPU); ``--fuse false`` runs the unfused network.

val(), COCO val2017 (``--data`` is a dataset yaml whose ``path`` holds
``images/val2017``, ``labels/val2017``, ``val2017.txt`` and
``annotations/instances_val2017.json``):

3. (ref) ``reference-val`` runs the official ``val()`` (defaults unless
   ``--rect false`` / ``--batch`` are given) and writes its COCO predictions
   JSON, its own metrics, the BatchNorm count and layout of the network
   that ran, and each batch's canvas and image files (``batches.json``).
4. ``libre-val`` runs ``LibreYOLO26.val()`` with its defaults (``--rect
   false`` for the square canvas) and writes the same files; ``--fuse-on
   cpu`` and ``--scale-on device`` are the official CUDA single factors of
   ``compare-predict`` (its batches are contiguous already).
   ``compare-batches`` compares two ``batches.json``: the canvas of every
   batch, the images each batch holds and their order. An image at another
   position counts as equal only when it swapped with one of the same aspect
   ratio (the official sort is not stable).
5. ``score`` scores any number of predictions JSON files with one
   pycocotools call each against the same annotations, so the evaluator is
   not a difference; ``--iou-type segm`` scores their masks. A segmentation
   run writes the boxes to ``predictions.json`` and, on the LibreYOLO side,
   the masks to ``predictions_masks.json``; the official file holds both.

TF32 is disabled on both sides. Defaults run predict on CPU, val on CUDA.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import torch

_SAMPLE_IMAGE = Path(__file__).resolve().parents[1] / "libreyolo" / "assets" / "guggenheim-bilbao.jpg"
_MODES = ("default", "end2end")
# Targets of a matched detection pair. Both sides run the fused network; on
# CPU the network outputs are equal only at the official thread count
# (``--threads``), off it fused scores move by up to ~1e-4.
_BOX_TOL = 0.1
_SCORE_TOL = 1e-4


def _fp32_only() -> None:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def _select_images(coco: Path, n: int, seed: int) -> list[Path]:
    """The sample image plus ``n`` val2017 images, ``n // 10`` from each aspect-ratio decile."""
    images = json.loads((coco / "annotations" / "instances_val2017.json").read_text())["images"]
    images = sorted(images, key=lambda im: (im["width"] / im["height"], im["file_name"]))
    rng = random.Random(seed)
    bins = 10
    chosen = []
    for b in range(bins):
        decile = images[b * len(images) // bins : (b + 1) * len(images) // bins]
        chosen += rng.sample(decile, n // bins + (1 if b < n % bins else 0))
    return [_SAMPLE_IMAGE] + [coco / "images" / "val2017" / im["file_name"] for im in chosen]


def _detections(boxes, scores, classes) -> dict:
    return {
        "xyxy": torch.as_tensor(boxes, dtype=torch.float32).reshape(-1, 4).cpu(),
        "conf": torch.as_tensor(scores, dtype=torch.float32).reshape(-1).cpu(),
        "cls": torch.as_tensor(classes).reshape(-1).long().cpu(),
    }


def _to_uint8(x: torch.Tensor) -> torch.Tensor:
    return (x[0].float() * 255).round().clamp(0, 255).to(torch.uint8).cpu()


def _pack(masks: torch.Tensor) -> dict:
    """``(N, H, W)`` bool masks as packed bits."""
    import numpy as np

    masks = torch.as_tensor(masks).bool().cpu()
    return {"shape": tuple(masks.shape), "bits": np.packbits(masks.numpy().reshape(-1))}


def _unpack(packed: dict) -> torch.Tensor:
    import numpy as np

    n = int(np.prod(packed["shape"]))
    return torch.from_numpy(np.unpackbits(packed["bits"])[:n].reshape(packed["shape"]).astype(bool))


def _official_masks(result) -> dict:
    """The masks of an official segmentation ``Results`` on the original image, as
    its ``plot()`` draws them, and on the canvas (``Masks.data``)."""
    from ultralytics.utils import ops

    masks = result.masks
    h, w = result.orig_shape
    local = hasattr(masks, "local")
    if local:  # box-local masks, resized inside their boxes
        original = torch.zeros((len(masks), h, w), dtype=torch.bool)
        for i, ((x1, y1, x2, y2), m) in enumerate(masks.crops((h, w))):
            original[i, y1:y2, x1:x2] = torch.as_tensor(m).bool().cpu()
    else:
        original = ops.scale_masks(masks.data[None].float(), (h, w))[0] > 0.5
    return {"local": local, "original": _pack(original), "canvas": _pack(masks.data)}


# =============================================================================
# predict(): reference (official package)
# =============================================================================


def reference_predict(
    official: str, coco: Path, n: int, seed: int, device: str, out: str, rect: bool | None = None
) -> None:
    import ultralytics
    from ultralytics import YOLO

    _fp32_only()
    files = _select_images(coco, n, seed)
    # rect=False: every image on the imgsz square instead of the smallest stride canvas.
    extra = {} if rect is None else {"rect": rect}
    calls = {"default": {**extra}, "end2end": {"nms": False, **extra}}
    seen: dict = {}
    rows = []
    settings = {}
    for mode, extra in calls.items():
        model = YOLO(official)
        model.predict(files[0], device=device, verbose=False, **extra)  # builds the predictor
        net = model.predictor.model.model
        head = net.model[-1]
        hooks = [
            net.register_forward_pre_hook(lambda mod, a: seen.__setitem__("x", a[0].detach())),
            head.register_forward_pre_hook(lambda mod, a: seen.__setitem__("end2end", bool(mod.end2end))),
        ]
        args = model.predictor.args
        settings[mode] = {
            k: getattr(args, k, None) for k in ("conf", "iou", "max_det", "imgsz", "agnostic_nms", "half", "nms", "rect")
        }
        for i, f in enumerate(files):
            r = model.predict(str(f), device=device, verbose=False, **extra)[0]
            if mode == "default":
                rows.append({"file": str(f), "canvas": _to_uint8(seen["x"]), "orig_hw": tuple(r.orig_shape)})
            else:
                rows[i]["canvas_end2end_equal"] = bool(torch.equal(rows[i]["canvas"], _to_uint8(seen["x"])))
            rows[i][mode] = {**_detections(r.boxes.xyxy, r.boxes.conf, r.boxes.cls), "head_end2end": seen["end2end"]}
            if r.masks is not None:
                rows[i][mode]["masks"] = _official_masks(r)
            elif model.task == "segment":
                rows[i][mode]["masks"] = None  # no detection
        for h in hooks:
            h.remove()
    bundle = {
        "official": Path(official).name,
        "seed": seed,
        "device": device,
        "settings": settings,
        "task": model.task,
        "rows": rows,
        "versions": {"torch": str(torch.__version__), "ultralytics": str(ultralytics.__version__)},
    }
    torch.save(bundle, out)
    print(f"Wrote {out}: {len(rows)} images, settings {settings}")


# =============================================================================
# predict(): compare (LibreYOLO)
# =============================================================================


def _iou(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    lt = torch.max(a[:, None, :2], b[None, :, :2])
    rb = torch.min(a[:, None, 2:], b[None, :, 2:])
    inter = (rb - lt).clamp(min=0).prod(-1)
    area = lambda x: (x[:, 2:] - x[:, :2]).clamp(min=0).prod(-1)  # noqa: E731
    return inter / (area(a)[:, None] + area(b)[None, :] - inter).clamp(min=1e-9)


def _match(ref: dict, ours: dict) -> dict:
    """Pair each reference detection with the same-class detection of ours it overlaps most."""
    n_ref, n_ours = len(ref["conf"]), len(ours["conf"])
    out = {
        "n_ref": n_ref,
        "n_ours": n_ours,
        "classes_equal": sorted(ref["cls"].tolist()) == sorted(ours["cls"].tolist()),
        "unmatched": 0,
        "box": 0.0,
        "score": 0.0,
    }
    if n_ref == 0 or n_ours == 0:
        out["unmatched"] = max(n_ref, n_ours)
        return out
    iou = _iou(ref["xyxy"].double(), ours["xyxy"].double())
    iou[ref["cls"][:, None] != ours["cls"][None, :]] = -1
    used = set()
    for i in torch.argsort(ref["conf"], descending=True).tolist():
        order = [j for j in torch.argsort(iou[i], descending=True).tolist() if j not in used]
        if not order or iou[i, order[0]] < 0.5:
            out["unmatched"] += 1
            continue
        j = order[0]
        used.add(j)
        out.setdefault("pairs", []).append((i, j))
        out["box"] = max(out["box"], float((ref["xyxy"][i].double() - ours["xyxy"][j].double()).abs().max()))
        out["score"] = max(out["score"], abs(float(ref["conf"][i]) - float(ours["conf"][j])))
    out["unmatched"] += n_ours - len(used)
    return out


def _on_target(m: dict) -> bool:
    return (
        m["n_ref"] == m["n_ours"]
        and m["classes_equal"]
        and m["unmatched"] == 0
        and m["box"] <= _BOX_TOL
        and m["score"] <= _SCORE_TOL
        and m.get("mask_pixels", 0) == 0
    )


def _mask_diff(theirs: torch.Tensor, ours: torch.Tensor, pairs: list) -> dict:
    """Differing pixels and IoU of the masks of matched detections ``(i, j)``."""
    out = {"mask_pixels": 0, "mask_iou_min": 1.0, "masks_differing": 0}
    if theirs.shape[1:] != ours.shape[1:]:
        return {"mask_pixels": -1, "mask_iou_min": 0.0, "masks_differing": len(pairs)}
    for i, j in pairs:
        a, b = theirs[i], ours[j]
        diff = int((a ^ b).sum())
        union = int((a | b).sum())
        out["mask_pixels"] = max(out["mask_pixels"], diff)
        out["masks_differing"] += diff > 0
        out["mask_iou_min"] = min(out["mask_iou_min"], (int((a & b).sum()) / union) if union else 1.0)
    return out


def _break_mask_upsampling() -> None:
    """Negative check: every bilinear resize becomes nearest neighbour. The
    network upsamples by nearest neighbour already, so only the masks change."""
    import torch.nn.functional as F

    interpolate = F.interpolate

    def nearest(x, size=None, scale_factor=None, mode="nearest", align_corners=None, **kwargs):
        return interpolate(x, size, scale_factor, mode="nearest")

    F.interpolate = nearest


def _official_cuda_factors(model, fuse_on: str, scale_on: str, layout: str) -> None:
    """Single factors: make ``model`` fold BatchNorm on the CPU before moving the
    network to its device, scale its input to 0-1 on the device, or make its
    input contiguous, as the official ``YOLO(...).predict()`` and ``val()`` do."""
    if fuse_on == "cpu":
        import copy

        from libreyolo.models.yolo26.nn import fused_network

        on_cpu = fused_network(copy.deepcopy(model.model).cpu()).to(model.device, memory_format=torch.contiguous_format)
        model.inference_network = lambda: on_cpu
    if scale_on == "cpu" and layout == "as-drawn":
        return
    forward = model._forward

    def official_input(x):
        if scale_on == "device":  # the exact uint8 values, scaled where the official code scales them
            x = (x * 255).round().div_(255)
        if layout == "contiguous":
            x = x.contiguous()
        return forward(x)

    model._forward = official_input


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
    layout: str = "as-drawn",
) -> int:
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
    segment = bundle.get("task") == "segment"
    if segment and model.task != "segment":
        raise SystemExit(f"{bundle_path} holds segmentation results; {weights} is a {model.task} model")
    if negative == "nearest":
        _break_mask_upsampling()
    _official_cuda_factors(model, fuse_on, scale_on, layout)
    seen: dict = {}
    forward = model._forward

    def recording_forward(x):
        seen["x"] = x.detach()
        return forward(x)

    model._forward = recording_forward

    def run(mode: str, source) -> dict:
        model.end2end = mode == "end2end"
        r = model.predict(source)
        out = _detections(r.boxes.xyxy, r.boxes.conf, r.boxes.cls)
        if segment:
            h, w = r.orig_shape
            out["masks"] = torch.zeros((0, h, w), dtype=torch.bool) if r.masks is None else r.masks.data.bool().cpu()
        return out

    def ref_masks(entry: dict, key: str, shape) -> torch.Tensor:
        masks = entry.get("masks")
        return torch.zeros((0, *shape), dtype=torch.bool) if masks is None else _unpack(masks[key])

    report = {"settings_ref": bundle["settings"], "rows": []}
    for ref in bundle["rows"]:
        row = {"file": Path(ref["file"]).name, "orig_hw": list(ref["orig_hw"])}
        for mode in _MODES:
            ours = run(mode, ref["file"])
            canvas = _to_uint8(seen["x"])
            same_shape = canvas.shape == ref["canvas"].shape
            m = _match(ref[mode], ours)
            m["canvas_ref"] = list(ref["canvas"].shape[1:])
            m["canvas_ours"] = list(canvas.shape[1:])
            m["pixel_max_diff"] = (
                int((canvas.int() - ref["canvas"].int()).abs().max()) if same_shape else None
            )
            m["head_end2end_ref"] = ref[mode]["head_end2end"]
            if segment:
                theirs = ref_masks(ref[mode], "original", tuple(ref["orig_hw"]))
                m.update(_mask_diff(theirs, ours["masks"], m.get("pairs", [])))
                m["mask_path_ref"] = "local" if (ref[mode].get("masks") or {}).get("local") else "dense"
                if m["mask_pixels"] and same_shape:
                    # Single factor: the masks on the canvas, before their resize to the original image.
                    settings = bundle["settings"][mode]
                    from libreyolo.postprocess.yolo26 import postprocess

                    with torch.no_grad():
                        x = ref["canvas"].float().div(255).unsqueeze(0).to(model.device)
                        det = postprocess(
                            model._forward(x), settings["conf"], settings["iou"], end2end=model.end2end
                        )
                    m["on_canvas"] = _mask_diff(
                        ref_masks(ref[mode], "canvas", tuple(ref["canvas"].shape[1:])), det["masks"], m.get("pairs", [])
                    )
            m.pop("pairs", None)
            if not _on_target(m) and same_shape:
                # Single-factor rerun: our network and postprocess on the official canvas.
                from libreyolo.preprocess.yolo26 import Letterbox

                settings = bundle["settings"][mode]
                h, w = ref["orig_hw"]
                letterbox = Letterbox.fit(h, w, model._get_input_size(), stride=32)
                # The canvas scaled to 0-1 as LibreYOLO does (on the CPU), and as the
                # official predictor does (uint8 on the device, then div_(255) there).
                inputs = {
                    "on_official_canvas": ref["canvas"].float().div(255).unsqueeze(0).to(model.device),
                    "on_official_input": ref["canvas"].to(model.device).float().div_(255).unsqueeze(0),
                }
                for name, x in inputs.items():
                    with torch.no_grad():
                        det = model._postprocess(
                            model._forward(x), settings["conf"], settings["iou"], (w, h), ratio=letterbox
                        )
                    rerun = _match(ref[mode], _detections(det["boxes"], det["scores"], det["classes"]))
                    if segment:
                        rerun.update(_mask_diff(theirs, det["masks"], rerun.get("pairs", [])))
                    rerun.pop("pairs", None)
                    m[name] = rerun
            row[mode] = m
        report["rows"].append(row)

    ok = True
    print(f"reference settings: {json.dumps(bundle['settings'], default=str)}")
    print(
        f"reference versions: {bundle['versions']}; torch here {torch.__version__}; device {device}; "
        f"threads {torch.get_num_threads()}; fuse {model.fuse}"
    )
    print("| mode | images | count equal | classes equal | over target | max box px | max score | canvas shape equal | max pixel diff | worst image |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for mode in _MODES:
        ms = [(r["file"], r[mode]) for r in report["rows"]]
        over = [(f, m) for f, m in ms if not _on_target(m)]
        worst = max(ms, key=lambda fm: (fm[1]["n_ref"] != fm[1]["n_ours"], fm[1]["unmatched"], fm[1]["box"], fm[1]["score"]))
        pixel = [m["pixel_max_diff"] for _, m in ms if m["pixel_max_diff"] is not None]
        print(
            f"| {mode} | {len(ms)} | {sum(m['n_ref'] == m['n_ours'] for _, m in ms)} | "
            f"{sum(m['classes_equal'] for _, m in ms)} | {len(over)} | {max(m['box'] for _, m in ms):.2e} | "
            f"{max(m['score'] for _, m in ms):.2e} | {sum(m['canvas_ref'] == m['canvas_ours'] for _, m in ms)} | "
            f"{max(pixel) if pixel else '-'} | {worst[0]} (n {worst[1]['n_ref']}/{worst[1]['n_ours']}, "
            f"box {worst[1]['box']:.2e}, score {worst[1]['score']:.2e}) |"
        )
        for f, m in over:
            print(f"    over target [{mode}] {f}: {json.dumps(m)}")
        ok &= not over
    if segment:
        print("| mode | images | masks | images with all masks equal | masks differing | max differing px | min mask IoU | images on the official box-local path |")
        print("|---|---|---|---|---|---|---|---|")
        for mode in _MODES:
            ms = [r[mode] for r in report["rows"]]
            print(
                f"| {mode} | {len(ms)} | {sum(m['n_ours'] for m in ms)} | {sum(m['mask_pixels'] == 0 for m in ms)} | "
                f"{sum(m['masks_differing'] for m in ms)} | {max(m['mask_pixels'] for m in ms)} | "
                f"{min(m['mask_iou_min'] for m in ms):.6f} | {sum(m['mask_path_ref'] == 'local' for m in ms)} |"
            )
    print("PREDICT PARITY OK" if ok else "PREDICT PARITY: images over target listed above")
    if json_out:
        Path(json_out).write_text(json.dumps(report, indent=1, default=str))
    return 0 if ok else 1


# =============================================================================
# val(): both sides, then one scorer
# =============================================================================


def _network_record(module: torch.nn.Module) -> dict:
    """BatchNorm layers left and the weight memory format of a network that runs."""
    conv = next(m for m in module.modules() if isinstance(m, torch.nn.Conv2d))
    return {
        "batchnorm": sum(isinstance(m, torch.nn.BatchNorm2d) for m in module.modules()),
        "channels_last": bool(conv.weight.is_contiguous(memory_format=torch.channels_last))
        and not conv.weight.is_contiguous(),
    }


def reference_val(
    official: str,
    data: str,
    out_dir: str,
    rect: bool | None,
    batch: int | None,
    eval_json: bool = True,
    workers: int = 2,
) -> None:
    import os
    import shutil

    os.environ.setdefault("YOLO_AUTOINSTALL", "False")
    from ultralytics import YOLO

    _fp32_only()
    out = Path(out_dir)
    kwargs = {
        "data": data, "save_json": True, "plots": False, "device": 0, "workers": workers,
        "project": str(out), "name": "run", "exist_ok": True,
    }
    if rect is not None:
        kwargs["rect"] = rect
    if batch is not None:
        kwargs["batch"] = batch
    model = YOLO(official)
    used: dict = {}
    batches: list = []
    networks: list = []

    def record(validator) -> None:
        names = ("conf", "iou", "max_det", "imgsz", "batch", "rect", "half", "agnostic_nms", "single_cls")
        used.update({k: getattr(validator.args, k, None) for k in names})
        preprocess = validator.preprocess

        def recording(b):
            b = preprocess(b)
            batches.append({"canvas": list(b["img"].shape[-2:]), "files": [Path(f).name for f in b["im_file"]]})
            return b

        validator.preprocess = recording
        if not eval_json:
            # Keep the validator's own scorer and the saved predictions.json, skip its
            # faster-coco-eval pass over that file (score it with ``score`` instead).
            validator.eval_json = lambda stats: stats

    # The validator fuses this module in place; the hook sees the network that runs.
    model.model.register_forward_pre_hook(lambda mod, a: networks.append(_network_record(mod)) if not networks else None)
    model.add_callback("on_val_start", record)
    metrics = model.val(**kwargs)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy(Path(metrics.save_dir) / "predictions.json", out / "predictions.json")
    own = {"mAP50-95": float(metrics.box.map), "mAP50": float(metrics.box.map50)}
    if hasattr(metrics, "seg"):  # segmentation: the mask metrics too
        own.update({"mask mAP50-95": float(metrics.seg.map), "mask mAP50": float(metrics.seg.map50)})
    summary = {
        "settings": {**kwargs, **used},
        "network": networks[0],
        "own_metrics": own,
        # The numbers val() prints: faster-coco-eval on predictions.json when it is installed.
        "results_dict": {k: float(v) for k, v in metrics.results_dict.items()},
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    (out / "batches.json").write_text(json.dumps(batches))
    print(json.dumps(summary))
    print(f"{len(batches)} batches, canvases {sorted({tuple(b['canvas']) for b in batches})}")


# =============================================================================
# Raw network outputs on fixed canvases: official fused network vs LibreYOLO26
# =============================================================================

# Canvases of the official validator's rect batches (batch 1 each), plus one
# full batch of 16 on the most common one.
_VAL_CANVASES = ((448, 672), (512, 672), (672, 672), (672, 512), (672, 448))
_BATCHED = ((448, 672), 16)


def _raw_inputs(bundle_path: str) -> list:
    """Named uint8 ``(B, 3, H, W)`` inputs: the predict canvases of distinct shapes in
    the bundle, then images letterboxed onto the validator's rect canvases."""
    from ultralytics.data.augment import LetterBox
    from ultralytics.utils.patches import imread

    rows = torch.load(bundle_path, map_location="cpu", weights_only=False)["rows"]
    inputs, shapes = [], set()
    for row in rows:
        if tuple(row["canvas"].shape) not in shapes:
            shapes.add(tuple(row["canvas"].shape))
            inputs.append({"name": f"predict {Path(row['file']).name}", "x": row["canvas"][None]})

    def on_canvas(file: str, shape) -> torch.Tensor:
        bgr = LetterBox(new_shape=shape, auto=False)(image=imread(file))
        return torch.from_numpy(bgr[..., ::-1].transpose(2, 0, 1).copy())

    files = [row["file"] for row in rows[1:]]
    for i, shape in enumerate(_VAL_CANVASES):
        inputs.append({"name": f"val {shape[0]}x{shape[1]}", "x": on_canvas(files[i], shape)[None]})
    shape, n = _BATCHED
    inputs.append({"name": f"val batch {n} {shape[0]}x{shape[1]}", "x": torch.stack([on_canvas(f, shape) for f in files[:n]])})
    return inputs


# Raw outputs compared, official names. Segmentation adds the per-anchor mask
# coefficients and the prototypes.
_RAW_KEYS = ("boxes", "scores", "mask_coefficient", "proto")


def _flat_raw(out: dict, nc: int) -> dict:
    """LibreYOLO raw outputs under the official names: ``(B, 4, A)`` boxes,
    ``(B, nc, A)`` logits and, for segmentation, ``(B, 32, A)`` mask
    coefficients and the ``(B, 32, H / 4, W / 4)`` prototypes."""
    flat = torch.cat([level.flatten(2) for level in out["raw_outputs"]], dim=2)
    raw = {"boxes": flat[:, :4], "scores": flat[:, 4 : 4 + nc]}
    if "protos" in out:
        raw.update(mask_coefficient=flat[:, 4 + nc :], proto=out["protos"])
    return raw


def reference_raw(official: str, bundle_path: str, devices: list[str], out: str) -> None:
    """(ref) Raw outputs of the network the official predictor and validator run
    (AutoBackend: fused on its device, channels_last as it decides), and of the
    single-factor variants (unfused, contiguous memory format)."""
    import os

    os.environ.setdefault("YOLO_AUTOINSTALL", "False")
    from ultralytics.nn.autobackend import AutoBackend

    _fp32_only()
    inputs = _raw_inputs(bundle_path)
    variants = {
        "official": {"fuse": True},
        "unfused": {"fuse": False},
        "fused_contiguous": {"fuse": True, "channels_last": False},
        "unfused_contiguous": {"fuse": False, "channels_last": False},
    }
    runs: dict = {}
    for device in devices:
        for end2end in (False, True):
            branch = "end2end" if end2end else "default"
            for variant, extra in variants.items():
                backend = AutoBackend(official, device=torch.device(device), end2end=end2end, verbose=False, **extra)
                net = backend.model.eval()
                outputs = []
                for item in inputs:
                    if device == "cpu" and item["x"].shape[0] > 1:
                        outputs.append(None)  # the batched input runs on CUDA only
                        continue
                    x = item["x"].to(device).float() / 255
                    with torch.no_grad():
                        _, preds = net(x)
                    # A fused head keeps only the branch it runs; an unfused one keeps both.
                    raw = preds if "boxes" in preds else preds["one2one" if end2end else "one2many"]
                    outputs.append({k: raw[k].cpu() for k in _RAW_KEYS if k in raw})
                # On CPU the official loader sets torch's thread count (select_device),
                # and CPU convolutions round differently per thread count.
                runs[(device, branch, variant)] = {
                    "network": _network_record(net),
                    "threads": torch.get_num_threads(),
                    "outputs": outputs,
                }
                print(device, branch, variant, runs[(device, branch, variant)]["network"])
                del backend, net
    torch.save({"official": Path(official).name, "inputs": inputs, "runs": runs, "torch": str(torch.__version__)}, out)
    print(f"Wrote {out}: {len(inputs)} inputs, {len(runs)} runs")


def _raw_rows(device: str, run: dict, default_threads: int) -> list:
    """``(LibreYOLO26 setting, threads, official run, expected)`` rows for one device and branch.

    The first two must be equal bit for bit. The others are negative checks
    and single factors: each changes one thing that separates two networks
    (fusion, memory layout, CPU thread count) and must differ where it applies.
    """
    threads = run["threads"]
    rows = [
        ("fused", threads, "official", "equal"),
        ("unfused", threads, "unfused_contiguous", "equal"),
        ("unfused", threads, "official", "differ"),
        ("fused", threads, "fused_contiguous", "differ" if run["network"]["channels_last"] else "equal"),
    ]
    if device == "cpu" and default_threads != threads:
        rows.append(("fused", default_threads, "official", "differ"))
    return rows


def _libre_raw(model, inputs: list, wanted: list, device: str, fuse: bool, threads: int) -> list:
    """LibreYOLO26 raw outputs (:func:`_flat_raw`) for the inputs whose ``wanted`` entry is not None."""
    model.fuse = fuse
    previous = torch.get_num_threads()
    torch.set_num_threads(threads)
    outs = []
    with torch.no_grad():
        for item, theirs in zip(inputs, wanted):
            if theirs is None:
                outs.append(None)
                continue
            raw = _flat_raw(model._forward(item["x"].to(device).float() / 255), model.nb_classes)
            outs.append({k: v.cpu() for k, v in raw.items()})
    torch.set_num_threads(previous)
    return outs


def compare_raw(ref_path: str, weights: str) -> int:
    from _conversion_utils import add_repo_root_to_path

    add_repo_root_to_path()
    from libreyolo import LibreYOLO

    _fp32_only()
    ref = torch.load(ref_path, map_location="cpu", weights_only=False)
    devices = sorted({device for device, _, _ in ref["runs"]})
    default_threads = torch.get_num_threads()
    ok = True
    print(f"reference {ref['official']} (torch {ref['torch']}), here torch {torch.__version__}, default threads {default_threads}")
    print(
        "| device | branch | LibreYOLO26 | threads | official run | inputs | max abs boxes | max abs logits "
        "| max abs mask coefficients | max abs prototypes | expected | result |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for device in devices:
        model = LibreYOLO(weights, device=device)
        for branch in _MODES:
            model.end2end = branch == "end2end"
            official = ref["runs"][(device, branch, "official")]
            ours: dict = {}
            for setting, threads, variant, expected in _raw_rows(device, official, default_threads):
                if (setting, threads) not in ours:
                    ours[(setting, threads)] = _libre_raw(
                        model, ref["inputs"], official["outputs"], device, setting == "fused", threads
                    )
                theirs = ref["runs"][(device, branch, variant)]["outputs"]
                pairs = [(o, t) for o, t in zip(ours[(setting, threads)], theirs) if t is not None]
                # Every raw output the official network returns, under the same name and shape.
                diff = {}
                for key in _RAW_KEYS:
                    present = [(key in o, key in t) for o, t in pairs]
                    if not any(a or b for a, b in present):
                        continue
                    if not all(a and b for a, b in present):
                        diff[key] = float("inf")  # one side lacks the output
                        continue
                    diff[key] = max(
                        float((o[key] - t[key]).abs().max()) if o[key].shape == t[key].shape else float("inf")
                        for o, t in pairs
                    )
                passed = all(v == 0 for v in diff.values()) == (expected == "equal")
                ok &= passed
                cells = " | ".join(f"{diff[k]:.3g}" if k in diff else "-" for k in _RAW_KEYS)
                print(
                    f"| {device} | {branch} | {setting} | {threads} | {variant} | {len(pairs)} | {cells} | "
                    f"{expected} | {'ok' if passed else 'FAIL'} |"
                )
        del model
    print("RAW PARITY OK" if ok else "RAW PARITY: rows marked FAIL")
    return 0 if ok else 1


def libre_val(
    weights: str,
    data: str,
    out_dir: str,
    end2end: bool,
    batch: int | None,
    rect: bool,
    fuse_on: str = "device",
    scale_on: str = "cpu",
    workers: int = 2,
) -> None:
    import shutil

    from _conversion_utils import add_repo_root_to_path

    add_repo_root_to_path()
    from libreyolo import LibreYOLO
    from libreyolo.models.yolo26.validator import YOLO26Validator

    _fp32_only()
    model = LibreYOLO(weights, device="cuda" if torch.cuda.is_available() else "cpu")
    model.end2end = end2end
    _official_cuda_factors(model, fuse_on, scale_on, "as-drawn")
    batches: list = []
    networks: list = []
    postprocess = YOLO26Validator._postprocess_predictions

    def recording(validator, preds, b):
        images, _, _, img_ids = b
        # The files the batch holds, by the ids its items carry (COCO ids for a COCO dataset).
        source = validator.dataloader.dataset.dataset
        files = [
            source.coco.imgs[int(i)]["file_name"] if hasattr(source, "coco") else Path(source.img_files[int(i)]).name
            for i in img_ids
        ]
        batches.append({"canvas": list(images.shape[-2:]), "files": files})
        if not networks:
            networks.append(_network_record(model.inference_network()))
        return postprocess(validator, preds, b)

    YOLO26Validator._postprocess_predictions = recording
    out = Path(out_dir)
    kwargs = {"data": data, "save_json": True, "plots": False, "workers": workers, "project": str(out), "name": "run", "exist_ok": True, "rect": rect}
    if batch is not None:
        kwargs["batch"] = batch
    metrics = model.val(**kwargs)
    run = out / "run"
    if model.task == "segment":  # boxes and masks in separate files
        shutil.copy(run / "predictions_bbox.json", out / "predictions.json")
        shutil.copy(run / "predictions_masks.json", out / "predictions_masks.json")
    else:
        shutil.copy(run / "predictions.json", out / "predictions.json")
    import yaml

    config = yaml.safe_load((run / "config.yaml").read_text())
    names = ("batch_size", "imgsz", "conf_thres", "iou_thres", "max_det", "half", "device")
    summary = {
        "settings": {
            **kwargs, "end2end": end2end, "fuse": model.fuse, "fuse_on": fuse_on, "scale_on": scale_on,
            **{k: config.get(k) for k in names},
        },
        "network": networks[0],
        "own_metrics": {
            k: float(v)
            for k, v in metrics.items()
            if k in ("metrics/mAP50-95", "metrics/mAP50", "metrics/mAP50-95(B)", "metrics/mAP50(B)", "metrics/mAP50-95(M)", "metrics/mAP50(M)")
        },
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    (out / "batches.json").write_text(json.dumps(batches))
    print(json.dumps(summary))
    print(f"{len(batches)} batches, canvases {sorted({tuple(b['canvas']) for b in batches})}")


def compare_batches(ref_path: str, ours_path: str, annotations: str) -> int:
    """Per-batch canvases and image order of two val runs (batches.json of each side)."""
    ref, ours = json.loads(Path(ref_path).read_text()), json.loads(Path(ours_path).read_text())
    sizes = {im["file_name"]: (im["height"], im["width"]) for im in json.loads(Path(annotations).read_text())["images"]}
    aspect = lambda name: sizes[name][0] / sizes[name][1]  # noqa: E731
    pairs = list(zip(ref, ours))
    canvases = sum(r["canvas"] == o["canvas"] for r, o in pairs)
    members = sum(sorted(r["files"]) == sorted(o["files"]) for r, o in pairs)
    order_ref = [f for r in ref for f in r["files"]]
    order_ours = [f for o in ours for f in o["files"]]
    moved = [(i, a, b) for i, (a, b) in enumerate(zip(order_ref, order_ours)) if a != b]
    ties = sum(aspect(a) == aspect(b) for _, a, b in moved)
    print("| batches ref / ours | canvas equal | same images | images ref / ours | same position | moved, same aspect |")
    print("|---|---|---|---|---|---|")
    print(
        f"| {len(ref)} / {len(ours)} | {canvases} | {members} | {len(order_ref)} / {len(order_ours)} | "
        f"{len(order_ref) - len(moved)} | {len(moved)}, {ties} |"
    )
    for i, a, b in moved[:10]:
        print(f"    position {i}: ref {a} ({aspect(a):.6f}) ours {b} ({aspect(b):.6f})")
    ok = len(ref) == len(ours) and canvases == len(ref) and members == len(ref) and ties == len(moved)
    print("BATCHES EQUAL" if ok else "BATCHES DIFFER")
    return 0 if ok else 1


def score(annotations: str, predictions: list[str], iou_type: str = "bbox") -> None:
    import contextlib
    import io

    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(annotations)
    cat_ids = sorted(gt.getCatIds())
    print(f"| predictions | detections | {iou_type} mAP50-95 | {iou_type} mAP50 |")
    print("|---|---|---|---|")
    for path in predictions:
        dets = json.loads(Path(path).read_text())
        if dets and max(d["category_id"] for d in dets) < len(cat_ids) and min(d["category_id"] for d in dets) == 0:
            for d in dets:  # 0-based class indices -> COCO category ids
                d["category_id"] = cat_ids[d["category_id"]]
        with contextlib.redirect_stdout(io.StringIO()):
            ev = COCOeval(gt, gt.loadRes(dets), iou_type)
            ev.evaluate()
            ev.accumulate()
            ev.summarize()
        print(f"| {path} | {len(dets)} | {ev.stats[0]:.6f} | {ev.stats[1]:.6f} |")


def _bool(text: str) -> bool:
    return text.lower() in ("1", "true", "yes")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    steps = parser.add_subparsers(dest="step", required=True)
    p = steps.add_parser("reference-predict", help="(ref) official predict() on the selected images")
    p.add_argument("--official", required=True)
    p.add_argument("--coco", type=Path, required=True)
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", required=True)
    p.add_argument("--rect", type=_bool, default=None, help="false: every image on the imgsz square")
    p = steps.add_parser("compare-predict", help="LibreYOLO26 predict() against a reference bundle")
    p.add_argument("--bundle", required=True)
    p.add_argument("--weights", required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--json", dest="json_out")
    p.add_argument("--threads", type=int, default=None, help="torch CPU threads (the official CPU predictor: min(8, cpus - 1))")
    p.add_argument("--fuse", type=_bool, default=True)
    p.add_argument("--negative", choices=("nearest",), default=None, help="break one mask factor on purpose")
    p.add_argument("--fuse-on", choices=("device", "cpu"), default="device", help="single factor: where BatchNorm is folded")
    p.add_argument("--scale-on", choices=("cpu", "device"), default="cpu", help="single factor: where the canvas is scaled to 0-1")
    p.add_argument("--layout", choices=("as-drawn", "contiguous"), default="as-drawn", help="single factor: input memory layout")
    p = steps.add_parser("reference-val", help="(ref) official val() with save_json")
    p.add_argument("--official", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--rect", type=_bool, default=None)
    p.add_argument("--batch", type=int, default=None)
    p.add_argument("--eval-json", type=_bool, default=True, help="false: skip the official faster-coco-eval pass over predictions.json")
    p.add_argument("--workers", type=int, default=2)
    p = steps.add_parser("reference-raw", help="(ref) official fused raw outputs on fixed canvases")
    p.add_argument("--official", required=True)
    p.add_argument("--bundle", required=True, help="a reference-predict bundle (its canvases and files)")
    p.add_argument("--devices", nargs="+", default=["cpu", "cuda"])
    p.add_argument("--out", required=True)
    p = steps.add_parser("compare-raw", help="LibreYOLO26 raw outputs against a reference-raw file")
    p.add_argument("--ref", required=True)
    p.add_argument("--weights", required=True)
    p = steps.add_parser("libre-val", help="LibreYOLO26 val() with save_json")
    p.add_argument("--weights", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--end2end", type=_bool, default=False)
    p.add_argument("--batch", type=int, default=None)
    p.add_argument("--rect", type=_bool, default=True)
    p.add_argument("--fuse-on", choices=("device", "cpu"), default="device", help="single factor: where BatchNorm is folded")
    p.add_argument("--scale-on", choices=("cpu", "device"), default="cpu", help="single factor: where the canvas is scaled to 0-1")
    p.add_argument("--workers", type=int, default=2)
    p = steps.add_parser("compare-batches", help="per-batch canvases and image order of two val runs")
    p.add_argument("--ref", required=True, help="batches.json of the reference run")
    p.add_argument("--ours", required=True, help="batches.json of the LibreYOLO26 run")
    p.add_argument("--annotations", required=True)
    p = steps.add_parser("score", help="score predictions JSON files with one pycocotools call each")
    p.add_argument("--annotations", required=True)
    p.add_argument("--iou-type", choices=("bbox", "segm"), default="bbox")
    p.add_argument("predictions", nargs="+")
    args = parser.parse_args()
    if args.step == "reference-predict":
        reference_predict(args.official, args.coco, args.n, args.seed, args.device, args.out, args.rect)
    elif args.step == "compare-predict":
        return compare_predict(
            args.bundle, args.weights, args.device, args.json_out, args.threads, args.fuse, args.negative,
            args.fuse_on, args.scale_on, args.layout,
        )
    elif args.step == "reference-val":
        reference_val(args.official, args.data, args.out, args.rect, args.batch, args.eval_json, args.workers)
    elif args.step == "reference-raw":
        reference_raw(args.official, args.bundle, args.devices, args.out)
    elif args.step == "compare-raw":
        return compare_raw(args.ref, args.weights)
    elif args.step == "libre-val":
        libre_val(
            args.weights, args.data, args.out, args.end2end, args.batch, args.rect, args.fuse_on, args.scale_on, args.workers
        )
    elif args.step == "compare-batches":
        return compare_batches(args.ref, args.ours, args.annotations)
    else:
        score(args.annotations, args.predictions, args.iou_type)
    return 0


if __name__ == "__main__":
    sys.exit(main())
