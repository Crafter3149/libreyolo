"""Load and output parity of LibreYOLO26 against the official YOLO26 models.

Two steps in two environments, so the official package and LibreYOLO never
share a process:

1. ``reference`` (environment with ``ultralytics``; LibreYOLO not imported)
   runs the official model with its one-to-one (NMS-free) head selected, in
   FP32 eval mode on CPU and on CUDA when present, and writes a tensor-only
   bundle: the input tensors, the raw one-to-one head outputs (for a
   segmentation model also the mask coefficients and the prototypes), the
   decoded predictions, the final detections and the parameter count.

       python weights/parity_yolo26.py reference --official yolo26n.pt --out ref-n.pt

2. ``compare`` (LibreYOLO environment; ``ultralytics`` not needed) loads the
   converted checkpoint through ``LibreYOLO(...)``, checks the strict load and
   the parameter count, feeds the same tensors and prints the max absolute
   differences. It exits non-zero when a raw head output differs by more
   than ``--tol`` (default 1e-4) or the load check fails.

       python weights/parity_yolo26.py compare --bundle ref-n.pt --weights LibreYOLO26n.pt

Inputs: the repository sample image (letterboxed to 640, centered, gray 114
padding, RGB, 0-1) and one seeded uniform-noise tensor. TF32 is disabled on
both sides so CUDA runs are plain FP32. Final detections are compared at the
default predict confidence (0.25), boxes in input pixels.

End-to-end ``predict()`` and ``val()`` parity, both head branches, is
``weights/parity_yolo26_predict.py``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

_SAMPLE_IMAGE = Path(__file__).resolve().parents[1] / "libreyolo" / "assets" / "guggenheim-bilbao.jpg"
_CONF = 0.25
_MAX_DET = 300


def _fp32_only() -> None:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def _devices() -> list[str]:
    return ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]


def _letterbox(path: Path, size: int = 640) -> torch.Tensor:
    import cv2

    bgr = cv2.imread(str(path))
    h, w = bgr.shape[:2]
    ratio = min(size / h, size / w)
    new_w, new_h = int(round(w * ratio)), int(round(h * ratio))
    resized = cv2.resize(bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    top, left = (size - new_h) // 2, (size - new_w) // 2
    canvas[top : top + new_h, left : left + new_w] = resized
    rgb = np.ascontiguousarray(canvas[:, :, ::-1].transpose(2, 0, 1), dtype=np.float32) / 255.0
    return torch.from_numpy(rgb).unsqueeze(0)


def _inputs(image: Path) -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(0)
    return {
        "image": _letterbox(image),
        "noise": torch.rand(1, 3, 640, 640, generator=generator),
    }


# =============================================================================
# reference (official package)
# =============================================================================


def reference(official: str, out: str, image: Path) -> None:
    import ultralytics
    from ultralytics import YOLO

    _fp32_only()
    model = YOLO(official).model.float().eval()
    head = model.model[-1]
    head.end2end = True  # the one-to-one branch, as with predict(nms=False)
    head.max_det = _MAX_DET
    inputs = _inputs(image)
    outputs: dict[str, dict] = {}
    for device in _devices():
        model.to(device)
        outputs[device] = {}
        for name, x in inputs.items():
            with torch.no_grad():
                detections, raw = model(x.to(device))
                decoded = head._inference(raw["one2one"])
            outputs[device][name] = {
                "boxes_raw": raw["one2one"]["boxes"].cpu(),
                "scores_raw": raw["one2one"]["scores"].cpu(),
                "decoded": decoded.cpu(),
            }
            if isinstance(detections, tuple):  # segmentation: (detections, prototypes)
                detections, proto = detections
                outputs[device][name].update(
                    masks_raw=raw["one2one"]["mask_coefficient"].cpu(), proto=proto.cpu()
                )
            outputs[device][name]["detections"] = detections.cpu()
    bundle = {
        "official": Path(official).name,
        "n_params": sum(p.numel() for p in model.parameters()),
        "inputs": inputs,
        "outputs": outputs,
        "versions": {
            "torch": str(torch.__version__),
            "ultralytics": str(ultralytics.__version__),
            "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        },
    }
    torch.save(bundle, out)
    print(f"Wrote {out}: {bundle['official']}, {bundle['n_params']} parameters, devices {list(outputs)}")


# =============================================================================
# compare (LibreYOLO)
# =============================================================================


def _max_abs(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.double() - b.double()).abs().max())


def _final_detections(reference_rows: torch.Tensor, predictions: torch.Tensor, conf: float, nc: int) -> dict:
    """Compare the reference's boxes, scores and classes above ``conf`` with LibreYOLO's postprocess output."""
    from libreyolo.postprocess.yolo26 import postprocess

    ours = postprocess(predictions[:, : 4 + nc], conf_thres=conf, original_size=None, max_det=_MAX_DET, end2end=True)
    rows = reference_rows[0]
    rows = rows[rows[:, 4] > conf]
    result = {"n_ref": len(rows), "n_ours": int(ours["num_detections"])}
    if result["n_ref"] != result["n_ours"]:
        return result
    if not len(rows):
        return {**result, "class_mismatch": 0, "box_max_abs": 0.0, "score_max_abs": 0.0}
    classes = torch.as_tensor(ours["classes"])
    return {
        **result,
        "class_mismatch": int((classes != rows[:, 5].long()).sum()),
        "box_max_abs": _max_abs(torch.as_tensor(ours["boxes"]), rows[:, :4]),
        "score_max_abs": _max_abs(torch.as_tensor(ours["scores"]), rows[:, 4]),
    }


def compare(bundle_path: str, weights: str, tol: float, json_out: str | None) -> int:
    from _conversion_utils import add_repo_root_to_path

    add_repo_root_to_path()
    from libreyolo import LibreYOLO
    from libreyolo.utils.serialization import load_untrusted_torch_file

    _fp32_only()
    bundle = torch.load(bundle_path, map_location="cpu", weights_only=True)
    model = LibreYOLO(weights, device="cpu")
    checkpoint = load_untrusted_torch_file(weights, map_location="cpu", context="parity")
    load = model.model.load_state_dict(checkpoint["model"], strict=True)
    n_params = sum(p.numel() for p in model.model.parameters())
    load_report = {
        "family": model.family,
        "size": model.size,
        "task": model.task,
        "missing": len(load.missing_keys),
        "unexpected": len(load.unexpected_keys),
        "n_params": n_params,
        "n_params_ref": bundle["n_params"],
    }
    ok = (
        model.family == "yolo26"
        and not load.missing_keys
        and not load.unexpected_keys
        and n_params == bundle["n_params"]
    )

    rows = []
    for device, per_input in bundle["outputs"].items():
        if device == "cuda" and not torch.cuda.is_available():
            continue
        net = model.model.to(device).eval()
        for name, ref in per_input.items():
            x = bundle["inputs"][name].to(device)
            with torch.no_grad():
                out = net(x, end2end=True)
            flat = torch.cat([level.flatten(2) for level in out["raw_outputs"]], dim=2).cpu()
            predictions = out["predictions"].cpu()
            nc = model.nb_classes
            row = {
                "device": device,
                "input": name,
                "boxes_raw": _max_abs(flat[:, :4], ref["boxes_raw"]),
                "scores_raw": _max_abs(flat[:, 4 : 4 + nc], ref["scores_raw"]),
                "decoded": _max_abs(predictions, ref["decoded"]),
                "final": {
                    f"conf>{conf}": _final_detections(ref["detections"], predictions, conf, nc)
                    for conf in (_CONF, 0.0)
                },
            }
            ok &= row["boxes_raw"] <= tol and row["scores_raw"] <= tol
            # Segmentation: both sides must emit the mask outputs.
            ok &= ("masks_raw" in ref) == ("protos" in out)
            if "masks_raw" in ref and "protos" in out:
                row["masks_raw"] = _max_abs(flat[:, 4 + nc :], ref["masks_raw"])
                row["proto"] = _max_abs(out["protos"].cpu(), ref["proto"])
                ok &= row["masks_raw"] <= tol and row["proto"] <= tol
            for final in row["final"].values():
                ok &= final["n_ref"] == final["n_ours"] and final.get("class_mismatch", 1) == 0
            rows.append(row)

    print(f"load: {json.dumps(load_report)}")
    print(
        "| device | input | boxes_raw | scores_raw | masks_raw | proto | decoded | detections | ref/ours "
        "| class mismatch | box | score |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        seg = " | ".join(f"{r[k]:.2e}" if k in r else "-" for k in ("masks_raw", "proto"))
        for threshold, f in r["final"].items():
            print(
                f"| {r['device']} | {r['input']} | {r['boxes_raw']:.2e} | {r['scores_raw']:.2e} | {seg} | "
                f"{r['decoded']:.2e} | {threshold} | {f['n_ref']}/{f['n_ours']} | "
                f"{f.get('class_mismatch', '-')} | {f.get('box_max_abs', float('nan')):.2e} | "
                f"{f.get('score_max_abs', float('nan')):.2e} |"
            )
    print(f"reference: {json.dumps(bundle['versions'])}; torch here {torch.__version__}")
    print("PARITY OK" if ok else "PARITY FAILED")
    if json_out:
        Path(json_out).write_text(
            json.dumps({"load": load_report, "rows": rows, "reference": bundle["versions"], "ok": ok}, indent=1)
        )
    return 0 if ok else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    steps = parser.add_subparsers(dest="step", required=True)
    ref = steps.add_parser("reference", help="run the official model (needs ultralytics)")
    ref.add_argument("--official", required=True, help="official yolo26{n,s,m,l,x}.pt")
    ref.add_argument("--out", required=True, help="bundle to write")
    ref.add_argument("--image", type=Path, default=_SAMPLE_IMAGE)
    cmp_ = steps.add_parser("compare", help="compare LibreYOLO26 with a reference bundle")
    cmp_.add_argument("--bundle", required=True)
    cmp_.add_argument("--weights", required=True, help="converted LibreYOLO26 checkpoint")
    cmp_.add_argument("--tol", type=float, default=1e-4)
    cmp_.add_argument("--json", dest="json_out")
    args = parser.parse_args()
    if args.step == "reference":
        reference(args.official, args.out, args.image)
        return 0
    return compare(args.bundle, args.weights, args.tol, args.json_out)


if __name__ == "__main__":
    sys.exit(main())
