"""End-to-end parity of LibreYOLO26 ``predict()`` and ``val()`` with the official YOLO26.

Two environments, so the official package and LibreYOLO never share a
process. Steps marked (ref) need ``ultralytics`` and do not import LibreYOLO;
the others run in the LibreYOLO environment (``pycocotools`` for ``score``).

predict(), on real images:

1. (ref) ``reference-predict`` picks the repository sample image plus ``--n``
   COCO val2017 images by a fixed seed, an equal share from each aspect-ratio
   decile, and runs the official ``predict()`` twice per image: with its
   defaults (one-to-many branch and NMS) and with ``nms=False`` (one-to-one
   branch). It stores the input canvas, the detections, the head branch that
   ran and the predictor settings.

       python weights/parity_yolo26_predict.py reference-predict --official yolo26n.pt --coco coco --out ref-n.pt

2. ``compare-predict`` runs ``LibreYOLO26.predict()`` with its defaults and
   with ``end2end=True`` on the same files and reports, per image and in
   total: the canvas shape and pixel difference, the detection count, the
   classes, the largest box difference (original-image pixels, matched
   detections) and the largest score difference. An image over target is
   rerun on the official canvas, which isolates preprocessing from the
   network and postprocessing.

       python weights/parity_yolo26_predict.py compare-predict --bundle ref-n.pt --weights LibreYOLO26n.pt --json n.json

val(), COCO val2017 (``--data`` is a dataset yaml whose ``path`` holds
``images/val2017``, ``labels/val2017``, ``val2017.txt`` and
``annotations/instances_val2017.json``):

3. (ref) ``reference-val`` runs the official ``val()`` (defaults unless
   ``--rect false`` / ``--batch`` are given) and writes its COCO predictions
   JSON and its own metrics.
4. ``libre-val`` runs ``LibreYOLO26.val()`` with its defaults and writes the
   same files.
5. ``score`` scores any number of predictions JSON files with one
   pycocotools call each against the same annotations, so the evaluator is
   not a difference.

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
# Targets of a matched detection pair. The official predictor fuses
# Conv+BatchNorm, which alone moves scores by up to ~3e-5.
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


# =============================================================================
# predict(): reference (official package)
# =============================================================================


def reference_predict(official: str, coco: Path, n: int, seed: int, device: str, out: str) -> None:
    import ultralytics
    from ultralytics import YOLO

    _fp32_only()
    files = _select_images(coco, n, seed)
    calls = {"default": {}, "end2end": {"nms": False}}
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
        for h in hooks:
            h.remove()
    bundle = {
        "official": Path(official).name,
        "seed": seed,
        "device": device,
        "settings": settings,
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
    )


def compare_predict(bundle_path: str, weights: str, device: str, json_out: str | None) -> int:
    from _conversion_utils import add_repo_root_to_path

    add_repo_root_to_path()
    from libreyolo import LibreYOLO

    _fp32_only()
    bundle = torch.load(bundle_path, map_location="cpu", weights_only=False)
    model = LibreYOLO(weights, device=device)
    seen: dict = {}
    model.model.register_forward_pre_hook(lambda mod, a: seen.__setitem__("x", a[0].detach()))

    def run(mode: str, source) -> dict:
        model.end2end = mode == "end2end"
        r = model.predict(source)
        return _detections(r.boxes.xyxy, r.boxes.conf, r.boxes.cls)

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
            if not _on_target(m) and same_shape:
                # Single-factor rerun: our network and postprocess on the official canvas.
                from libreyolo.preprocess.yolo26 import Letterbox

                settings = bundle["settings"][mode]
                h, w = ref["orig_hw"]
                letterbox = Letterbox.fit(h, w, model._get_input_size(), stride=32)
                with torch.no_grad():
                    x = ref["canvas"].float().div(255).unsqueeze(0).to(model.device)
                    det = model._postprocess(
                        model._forward(x), settings["conf"], settings["iou"], (w, h), ratio=letterbox
                    )
                m["on_official_canvas"] = _match(ref[mode], _detections(det["boxes"], det["scores"], det["classes"]))
            row[mode] = m
        report["rows"].append(row)

    ok = True
    print(f"reference settings: {json.dumps(bundle['settings'], default=str)}")
    print(f"reference versions: {bundle['versions']}; torch here {torch.__version__}; device {device}")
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
    print("PREDICT PARITY OK" if ok else "PREDICT PARITY: images over target listed above")
    if json_out:
        Path(json_out).write_text(json.dumps(report, indent=1, default=str))
    return 0 if ok else 1


# =============================================================================
# val(): both sides, then one scorer
# =============================================================================


def reference_val(official: str, data: str, out_dir: str, rect: bool | None, batch: int | None) -> None:
    import os
    import shutil

    os.environ.setdefault("YOLO_AUTOINSTALL", "False")
    from ultralytics import YOLO

    _fp32_only()
    kwargs = {"data": data, "save_json": True, "plots": False, "device": 0, "workers": 2}
    if rect is not None:
        kwargs["rect"] = rect
    if batch is not None:
        kwargs["batch"] = batch
    model = YOLO(official)
    used: dict = {}

    def record_settings(validator) -> None:
        names = ("conf", "iou", "max_det", "imgsz", "batch", "rect", "half", "agnostic_nms", "single_cls")
        used.update({k: getattr(validator.args, k, None) for k in names})

    model.add_callback("on_val_start", record_settings)
    metrics = model.val(**kwargs)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy(Path(metrics.save_dir) / "predictions.json", out / "predictions.json")
    summary = {
        "settings": {**kwargs, **used},
        "own_metrics": {"mAP50-95": float(metrics.box.map), "mAP50": float(metrics.box.map50)},
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary))


def libre_val(weights: str, data: str, out_dir: str, end2end: bool, batch: int | None) -> None:
    import shutil

    from _conversion_utils import add_repo_root_to_path

    add_repo_root_to_path()
    from libreyolo import LibreYOLO

    _fp32_only()
    model = LibreYOLO(weights, device="cuda" if torch.cuda.is_available() else "cpu")
    model.end2end = end2end
    out = Path(out_dir)
    kwargs = {"data": data, "save_json": True, "plots": False, "workers": 2, "project": str(out), "name": "run", "exist_ok": True}
    if batch is not None:
        kwargs["batch"] = batch
    metrics = model.val(**kwargs)
    run = out / "run"
    shutil.copy(run / "predictions.json", out / "predictions.json")
    import yaml

    config = yaml.safe_load((run / "config.yaml").read_text())
    names = ("batch_size", "imgsz", "conf_thres", "iou_thres", "max_det", "half", "device")
    summary = {
        "settings": {**kwargs, "end2end": end2end, **{k: config.get(k) for k in names}},
        "own_metrics": {k: float(v) for k, v in metrics.items() if k in ("metrics/mAP50-95", "metrics/mAP50")},
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary))


def score(annotations: str, predictions: list[str]) -> None:
    import contextlib
    import io

    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(annotations)
    cat_ids = sorted(gt.getCatIds())
    print("| predictions | detections | mAP50-95 | mAP50 |")
    print("|---|---|---|---|")
    for path in predictions:
        dets = json.loads(Path(path).read_text())
        if dets and max(d["category_id"] for d in dets) < len(cat_ids) and min(d["category_id"] for d in dets) == 0:
            for d in dets:  # 0-based class indices -> COCO category ids
                d["category_id"] = cat_ids[d["category_id"]]
        with contextlib.redirect_stdout(io.StringIO()):
            ev = COCOeval(gt, gt.loadRes(dets), "bbox")
            ev.evaluate()
            ev.accumulate()
            ev.summarize()
        print(f"| {path} | {len(dets)} | {ev.stats[0]:.5f} | {ev.stats[1]:.5f} |")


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
    p = steps.add_parser("compare-predict", help="LibreYOLO26 predict() against a reference bundle")
    p.add_argument("--bundle", required=True)
    p.add_argument("--weights", required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--json", dest="json_out")
    p = steps.add_parser("reference-val", help="(ref) official val() with save_json")
    p.add_argument("--official", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--rect", type=_bool, default=None)
    p.add_argument("--batch", type=int, default=None)
    p = steps.add_parser("libre-val", help="LibreYOLO26 val() with save_json")
    p.add_argument("--weights", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--end2end", type=_bool, default=False)
    p.add_argument("--batch", type=int, default=None)
    p = steps.add_parser("score", help="score predictions JSON files with one pycocotools call each")
    p.add_argument("--annotations", required=True)
    p.add_argument("predictions", nargs="+")
    args = parser.parse_args()
    if args.step == "reference-predict":
        reference_predict(args.official, args.coco, args.n, args.seed, args.device, args.out)
    elif args.step == "compare-predict":
        return compare_predict(args.bundle, args.weights, args.device, args.json_out)
    elif args.step == "reference-val":
        reference_val(args.official, args.data, args.out, args.rect, args.batch)
    elif args.step == "libre-val":
        libre_val(args.weights, args.data, args.out, args.end2end, args.batch)
    else:
        score(args.annotations, args.predictions)
    return 0


if __name__ == "__main__":
    sys.exit(main())
