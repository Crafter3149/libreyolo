"""Training parity of LibreYOLO26 against the official YOLO26 training code.

Two environments, two steps per check, so the official package and LibreYOLO
never share a process. The reference step (environment with ``ultralytics``)
writes a tensor-only bundle; the compare step (LibreYOLO environment) replays
the same inputs and exits non-zero when a target is missed.

1. Loss and assignment (``loss-reference`` / ``loss-compare``). Same weights,
   same batch, training mode, FP32 (TF32 off): every loss term of both head
   branches, the step's total, both branches' assignments (foreground
   anchors, their boxes, box index and soft class targets) and the gradient
   of the total w.r.t. named parameters, at three points of the progressive
   branch weighting (first, middle and last epoch of ``--epochs``).

       python weights/parity_yolo26_train.py loss-reference --official yolo26n.pt --out loss-n.pt
       python weights/parity_yolo26_train.py loss-compare --bundle loss-n.pt --weights LibreYOLO26n.pt

   Targets: assignments identical, loss terms and total within 1e-5
   relative, gradients within 1e-4 relative (max abs difference over the
   tensor's max abs). ``--break`` makes LibreYOLO deliberately wrong in one
   way (``stal``: no small-box widening; ``topk``: the one-to-one branch
   keeps 7 anchors per box; ``gain``: L1 gain 1.0; ``schedule``: the next
   epoch's branch weights) and the compare must then fail.

The batch: the repository sample image (no boxes) and three COCO val2017
images with their labels, each letterboxed to 640 (centered, gray 114).
Boxes are snapped to a 5-pixel grid with even 10-pixel sides so that the
official normalized center/size form and LibreYOLO's normalized corner form
describe exactly the same pixel boxes.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

_SAMPLE_IMAGE = Path(__file__).resolve().parents[1] / "libreyolo" / "assets" / "guggenheim-bilbao.jpg"
_COCO_IMAGES = ("000000000139", "000000000632", "000000001000")
_IMGSZ = 640
# Official parameter names whose gradients are compared.
_GRAD_PARAMS = (
    "model.0.conv.weight",
    "model.9.cv2.conv.weight",
    "model.10.m.0.attn.qkv.conv.weight",
    "model.22.cv2.conv.weight",
    "model.23.cv2.0.2.weight",
    "model.23.cv3.2.2.bias",
    "model.23.one2one_cv2.1.0.conv.weight",
    "model.23.one2one_cv3.0.2.weight",
)
_BRANCHES = {"one2many": "one_to_many", "one2one": "one_to_one"}


def _deterministic() -> None:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def _letterbox(bgr: np.ndarray, size: int = _IMGSZ):
    import cv2

    h, w = bgr.shape[:2]
    ratio = min(size / h, size / w)
    new_w, new_h = round(w * ratio), round(h * ratio)
    resized = cv2.resize(bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    top, left = (size - new_h) // 2, (size - new_w) // 2
    canvas[top : top + new_h, left : left + new_w] = resized
    rgb = np.ascontiguousarray(canvas[:, :, ::-1].transpose(2, 0, 1), dtype=np.float32) / 255.0
    return torch.from_numpy(rgb), ratio, left, top


def _snap(boxes: np.ndarray) -> np.ndarray:
    """Corners on a 5 px grid, sides multiples of 10 px (at least 10), inside the canvas."""
    x1 = np.clip(np.round(boxes[:, 0] / 5) * 5, 0, _IMGSZ - 10)
    y1 = np.clip(np.round(boxes[:, 1] / 5) * 5, 0, _IMGSZ - 10)
    w = np.maximum(np.round((boxes[:, 2] - boxes[:, 0]) / 10) * 10, 10)
    h = np.maximum(np.round((boxes[:, 3] - boxes[:, 1]) / 10) * 10, 10)
    w = np.minimum(w, np.floor((_IMGSZ - x1) / 10) * 10)
    h = np.minimum(h, np.floor((_IMGSZ - y1) / 10) * 10)
    return np.stack((x1, y1, x1 + w, y1 + h), 1)


def _loss_batch(coco: Path) -> dict:
    """Images ``(4, 3, 640, 640)`` and per-image pixel xyxy boxes and classes."""
    import cv2

    images, boxes, classes = [], [], []
    sample, *_ = _letterbox(cv2.imread(str(_SAMPLE_IMAGE)))
    images.append(sample)
    boxes.append(torch.zeros(0, 4))
    classes.append(torch.zeros(0))
    for stem in _COCO_IMAGES:
        bgr = cv2.imread(str(coco / "images" / "val2017" / f"{stem}.jpg"))
        h, w = bgr.shape[:2]
        image, ratio, left, top = _letterbox(bgr)
        rows = np.loadtxt(coco / "labels" / "val2017" / f"{stem}.txt", ndmin=2)
        cx, cy, bw, bh = rows[:, 1] * w, rows[:, 2] * h, rows[:, 3] * w, rows[:, 4] * h
        xyxy = np.stack((cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2), 1) * ratio
        xyxy[:, [0, 2]] += left
        xyxy[:, [1, 3]] += top
        images.append(image)
        boxes.append(torch.from_numpy(_snap(xyxy)).float())
        classes.append(torch.from_numpy(rows[:, 0]).float())
    return {"images": torch.stack(images), "boxes": boxes, "classes": classes}


def _official_batch(data: dict, device: str) -> dict:
    """The official loss's batch: image index, class, normalized center/size."""
    index, cls, xywh = [], [], []
    for i, (boxes, classes) in enumerate(zip(data["boxes"], data["classes"])):
        b = boxes.double()
        center = (b[:, :2] + b[:, 2:]) / 2
        size = b[:, 2:] - b[:, :2]
        xywh.append((torch.cat((center, size), 1) / _IMGSZ).float())
        index.append(torch.full((len(boxes),), float(i)))
        cls.append(classes)
    return {
        "img": data["images"].to(device),
        "batch_idx": torch.cat(index).to(device),
        "cls": torch.cat(cls).view(-1, 1).to(device),
        "bboxes": torch.cat(xywh).to(device),
    }


def libreyolo_targets(data: dict) -> torch.Tensor:
    """LibreYOLO's training targets: ``(B, N, 5)`` class and normalized xyxy, class -1 on padding."""
    width = max(len(b) for b in data["boxes"])
    targets = torch.zeros(len(data["boxes"]), width, 5)
    targets[..., 0] = -1
    for i, (boxes, classes) in enumerate(zip(data["boxes"], data["classes"])):
        targets[i, : len(boxes), 0] = classes
        targets[i, : len(boxes), 1:] = (boxes.double() / _IMGSZ).float()
    return targets


# =============================================================================
# 1. loss and assignment
# =============================================================================


def loss_reference(official: str, out: str, coco: Path, epochs: int, device: str) -> None:
    import ultralytics
    from ultralytics import YOLO
    from ultralytics.cfg import get_cfg
    from ultralytics.utils import DEFAULT_CFG
    from ultralytics.utils.loss import E2ELoss

    _deterministic()
    model = YOLO(official).model.float().to(device)
    model.args = get_cfg(DEFAULT_CFG, {"epochs": epochs})
    model.train()
    for p in model.parameters():
        p.requires_grad_(True)
    named = dict(model.named_parameters())
    data = _loss_batch(coco)
    batch = _official_batch(data, device)

    points = []
    for epoch in (0, epochs // 2, epochs - 1):
        criterion = E2ELoss(model)
        if epoch:  # the resume path: the schedule state of this epoch
            criterion.updates = epoch - 1
            criterion.update()
        record: dict = {}
        for key, branch in (("one2many", criterion.one2many), ("one2one", criterion.one2one)):
            _capture(branch, record.setdefault(key, {}))
        model.zero_grad(set_to_none=True)
        preds = model(batch["img"])
        loss, items = criterion(preds, batch)
        total = loss.sum()
        total.backward()
        points.append(
            {
                "epoch": epoch,
                "weights": (float(criterion.o2m), float(criterion.o2o)),
                "total": total.detach().cpu(),
                "items": {k: v.detach().cpu() for k, v in items.items()},
                "branches": record,
                "grads": {name: named[name].grad.detach().cpu().clone() for name in _GRAD_PARAMS},
            }
        )
        print(f"epoch {epoch}: o2m {criterion.o2m:.4f} o2o {criterion.o2o:.4f} total {float(total.detach()):.6f}")
    torch.save(
        {
            "official": Path(official).name,
            "epochs": epochs,
            "device": device,
            "data": data,
            "points": points,
            "versions": _versions(ultralytics.__version__),
        },
        out,
    )
    print(f"Wrote {out}")


def _capture(branch, record: dict) -> None:
    """Record a branch's assignment and loss vector while the official code runs unchanged."""
    assigner_forward = branch.assigner.forward
    assigned = branch.get_assigned_targets_and_loss

    def forward(*args, **kwargs):
        result = assigner_forward(*args, **kwargs)
        record["scores"] = result[2].detach().cpu()
        return result

    def get_assigned(preds, batch, **kwargs):
        result = assigned(preds, batch, **kwargs)
        (foreground, gt_index, boxes, _, _), loss, _ = result
        record.update(
            foreground=foreground.cpu(), gt_index=gt_index.cpu(), boxes=boxes.detach().cpu(), terms=loss.detach().cpu()
        )
        return result

    branch.assigner.forward = forward
    branch.get_assigned_targets_and_loss = get_assigned


def _versions(ultralytics_version: str | None = None) -> dict:
    return {
        "torch": str(torch.__version__),
        "ultralytics": ultralytics_version,
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    scale = float(b.double().abs().max())
    return float((a.double() - b.double()).abs().max()) / (scale if scale > 0 else 1.0)


def _max_abs(a: torch.Tensor, b: torch.Tensor) -> float:
    if a.numel() == 0 and b.numel() == 0:
        return 0.0
    return float((a.double() - b.double()).abs().max())


def _broken(mode: str | None):
    """Apply one deliberate error to the LibreYOLO loss; return the loss and weight functions."""
    from libreyolo.models.yolo26 import loss as loss_module

    gains = loss_module.LossGains()
    epoch_shift = 0
    if mode == "stal":
        loss_module.MIN_CANDIDATE_SIDE = 0.0
    elif mode == "topk":
        loss_module.YOLO26Loss.SPECS = {**loss_module.YOLO26Loss.SPECS, "one_to_one": loss_module.AssignerSpec(7, 7)}
    elif mode == "gain":
        gains = loss_module.LossGains(l1=1.0)
    elif mode == "schedule":
        epoch_shift = 1
    return gains, epoch_shift


def loss_compare(bundle_path: str, weights: str, device: str, broken: str | None, json_out: str | None) -> int:
    from _conversion_utils import add_repo_root_to_path

    add_repo_root_to_path()
    from libreyolo import LibreYOLO
    from libreyolo.models.yolo26.convert import upstream_to_native_key
    from libreyolo.models.yolo26.loss import YOLO26Loss, progressive_weights

    _deterministic()
    bundle = torch.load(bundle_path, map_location="cpu", weights_only=True)
    gains, epoch_shift = _broken(broken)
    wrapper = LibreYOLO(weights, device=device)
    net = wrapper.model.to(device).train()
    for p in net.parameters():
        p.requires_grad_(True)
    named = dict(net.named_parameters())
    images = bundle["data"]["images"].to(device)
    targets = libreyolo_targets(bundle["data"]).to(device)
    criterion = YOLO26Loss(wrapper.nb_classes, gains)

    rows, ok = [], True
    for point in bundle["points"]:
        weights_ = progressive_weights(point["epoch"] + epoch_shift, bundle["epochs"])
        net.zero_grad(set_to_none=True)
        result = criterion(net(images), targets, weights_)
        result["total_loss"].backward()
        row = {
            "epoch": point["epoch"],
            "weights": (weights_.one_to_many, weights_.one_to_one),
            "weights_ref": point["weights"],
            "total_rel": _rel(result["total_loss"].detach().cpu(), point["total"]),
        }
        for ref_name, name in _BRANCHES.items():
            ref = point["branches"][ref_name]
            ours = result["branches"][name]
            fg_ours, fg_ref = ours.assignment.foreground.cpu(), ref["foreground"]
            common = fg_ours & fg_ref
            row[name] = {
                "foreground": int(fg_ref.sum()),
                "foreground_mismatch": int((fg_ours != fg_ref).sum()),
                "gt_index_mismatch": int((ours.assignment.gt_index.cpu()[common] != ref["gt_index"][common]).sum()),
                "boxes_max_abs": _max_abs(ours.assignment.boxes.cpu()[common], ref["boxes"][common]),
                "scores_max_abs": _max_abs(ours.assignment.scores.cpu(), ref["scores"]),
                "terms_rel": [
                    abs(float(a) - float(b)) / max(abs(float(b)), 1e-12)
                    for a, b in zip(torch.stack(ours.terms).detach().cpu(), ref["terms"])
                ],
            }
            r = row[name]
            ok &= r["foreground_mismatch"] == 0 and r["gt_index_mismatch"] == 0 and r["boxes_max_abs"] == 0.0
            ok &= r["scores_max_abs"] <= 1e-6 and max(r["terms_rel"]) <= 1e-5
        row["grads_rel"] = {
            name: _rel(named[upstream_to_native_key(name)].grad.detach().cpu(), grad)
            for name, grad in point["grads"].items()
        }
        ok &= row["total_rel"] <= 1e-5 and max(row["grads_rel"].values()) <= 1e-4
        rows.append(row)

    print(f"bundle {bundle['official']} on {bundle['device']}, here {device}; break={broken}")
    print("| epoch | o2m/o2o ours (ref) | branch | fg | fg mism | idx mism | box max abs | score max abs | box/cls/l1 rel | total rel |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for row in rows:
        for name in _BRANCHES.values():
            r = row[name]
            print(
                f"| {row['epoch']} | {row['weights'][0]:.4f}/{row['weights'][1]:.4f} "
                f"({row['weights_ref'][0]:.4f}/{row['weights_ref'][1]:.4f}) | {name} | {r['foreground']} | "
                f"{r['foreground_mismatch']} | {r['gt_index_mismatch']} | {r['boxes_max_abs']:.1e} | "
                f"{r['scores_max_abs']:.1e} | {'/'.join(f'{t:.1e}' for t in r['terms_rel'])} | {row['total_rel']:.1e} |"
            )
    print("| epoch | parameter | grad rel |")
    print("|---|---|---|")
    for row in rows:
        for name, value in row["grads_rel"].items():
            print(f"| {row['epoch']} | {name} | {value:.1e} |")
    print(f"reference: {json.dumps(bundle['versions'])}; torch here {torch.__version__}")
    print("LOSS PARITY OK" if ok else "LOSS PARITY FAILED")
    if json_out:
        Path(json_out).write_text(json.dumps({"rows": rows, "ok": ok, "break": broken}, indent=1))
    return 0 if ok else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    steps = parser.add_subparsers(dest="step", required=True)
    default_device = "cuda" if torch.cuda.is_available() else "cpu"

    ref = steps.add_parser("loss-reference", help="official loss on the parity batch (needs ultralytics)")
    ref.add_argument("--official", required=True, help="official yolo26{n,s,m,l,x}.pt")
    ref.add_argument("--out", required=True)
    ref.add_argument("--coco", type=Path, default=Path("D:/claude-scratch/libreyolo26/coco"))
    ref.add_argument("--epochs", type=int, default=100)
    ref.add_argument("--device", default=default_device)

    cmp_ = steps.add_parser("loss-compare", help="LibreYOLO26 loss against a loss bundle")
    cmp_.add_argument("--bundle", required=True)
    cmp_.add_argument("--weights", required=True, help="converted LibreYOLO26 checkpoint")
    cmp_.add_argument("--device", default=default_device)
    cmp_.add_argument("--break", dest="broken", choices=("stal", "topk", "gain", "schedule"))
    cmp_.add_argument("--json", dest="json_out")

    args = parser.parse_args()
    if args.step == "loss-reference":
        loss_reference(args.official, args.out, args.coco, args.epochs, args.device)
        return 0
    return loss_compare(args.bundle, args.weights, args.device, args.broken, args.json_out)


if __name__ == "__main__":
    sys.exit(main())
