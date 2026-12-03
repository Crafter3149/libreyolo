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

   A ``yolo26*-seg.pt`` checkpoint makes it the segmentation loss
   (``E2ELoss(model, SegmentLoss26)``) on the same images with their COCO
   polygons. The reference rasterizes them with the official functions
   (one index map per image, instances ordered by mask area, and the
   semantic class map) and stores each instance's full mask, which is what
   LibreYOLO's pipeline hands its loss. The compare also checks that
   LibreYOLO derives exactly the official per-instance masks and one-hot
   semantic target from them (pixel mismatches 0), and compares the five
   terms (box, seg, cls, l1, sem) of each branch. Segmentation breaks:
   ``mask-iou`` (assignment overlap without the mask IoU), ``overlap`` (each
   instance's full mask instead of the pixels it owns), ``detach`` (the
   one-to-one branch reads the prototypes attached). ``--mask-iou-dtype
   float`` computes the assignment's mask intersections in FP32 instead of
   the official FP16 on CUDA, which isolates what that FP16 path changes.
   ``loss-reference --all-grads`` stores every parameter's gradient;
   ``loss-compare --official-layout`` hands each output convolution its
   gradient in the memory layout the official loss gives it, which isolates
   what that layout changes in the gradients.

2. Optimizer steps (``step-reference`` / ``step-compare``). The official
   trainer's own loop and LibreYOLO's ``YOLO26Trainer.train()`` each run
   ``--epochs`` epochs over the same four fixed batches of 16 coco128 images,
   from the same weights, with the default hyperparameters, AMP and EMA off,
   validation and augmentation out of the way. ``--run-length short`` makes
   ``optimizer="auto"`` pick AdamW (64 images), ``long`` makes it pick MuSGD
   (the run is counted as 10^6 images). With 3 epochs of 4 batches the
   warmup spans 8 batches: accumulation ramps from 1 to 4, learning rates
   rise from 0 and momentum from 0.8. The compare checks every optimizer
   step's learning rate and momentum per group, every batch's loss, and the
   weights and buffers after the last step (max abs difference within
   ``--tol``). ``--amp`` runs both sides with mixed precision instead.
   ``--break bias-warmup`` (bias warmup starting at 0.1) and
   ``--break accumulate`` (nbs 32) must fail. A ``-seg`` checkpoint trains
   segmentation on coco128-seg (the ``coco128-seg`` folder under
   ``--coco128``), its masks made as in 1; ``step-compare --owned-masks``
   gives LibreYOLO each instance's owned pixels instead of its full mask,
   as ``train_yolo26_e2e.py libreyolo-replay`` must.

       python weights/parity_yolo26_train.py step-reference --official yolo26n.pt --out step-n.pt
       python weights/parity_yolo26_train.py step-compare --bundle step-n.pt --weights LibreYOLO26n.pt

Batches: images letterboxed to 640 (centered, gray 114); the loss batch is
the repository sample image (no boxes) and three COCO val2017 images. Boxes
are snapped to a 5-pixel grid with even 10-pixel sides so that the official
normalized center/size form and LibreYOLO's normalized corner form describe
exactly the same pixel boxes; a polygon's box is its snapped extent.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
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
# Segmentation adds the mask coefficient towers and the prototype module.
_SEG_GRAD_PARAMS = (
    "model.23.cv4.0.2.weight",
    "model.23.one2one_cv4.2.1.conv.weight",
    "model.23.proto.cv3.conv.weight",
    "model.23.proto.feat_fuse.conv.weight",
    "model.23.proto.semseg.2.weight",
)
_BRANCHES = {"one2many": "one_to_many", "one2one": "one_to_one"}
_MASK_RATIO = 4  # masks at a quarter of the input, the prototypes' size
_SEG_TERMS = ("box", "seg", "cls", "l1", "sem")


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
    rgb = np.ascontiguousarray(canvas[:, :, ::-1].transpose(2, 0, 1))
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


def _labelled(image: Path, labels: Path):
    """A letterboxed uint8 RGB image with its YOLO labels as snapped pixel boxes."""
    import cv2

    bgr = cv2.imread(str(image))
    h, w = bgr.shape[:2]
    canvas, ratio, left, top = _letterbox(bgr)
    rows = np.loadtxt(labels, ndmin=2) if labels.is_file() else np.zeros((0, 5))
    rows = rows.reshape(-1, 5)
    cx, cy, bw, bh = rows[:, 1] * w, rows[:, 2] * h, rows[:, 3] * w, rows[:, 4] * h
    xyxy = np.stack((cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2), 1) * ratio
    xyxy[:, [0, 2]] += left
    xyxy[:, [1, 3]] += top
    return canvas, torch.from_numpy(_snap(xyxy)).float().reshape(-1, 4), torch.from_numpy(rows[:, 0]).float()


def _loss_batch(coco: Path) -> dict:
    """Images ``(4, 3, 640, 640)`` and per-image pixel xyxy boxes and classes."""
    import cv2

    sample, *_ = _letterbox(cv2.imread(str(_SAMPLE_IMAGE)))
    images, boxes, classes = [sample], [torch.zeros(0, 4)], [torch.zeros(0)]
    for stem in _COCO_IMAGES:
        image, b, c = _labelled(coco / "images" / "val2017" / f"{stem}.jpg", coco / "labels" / "val2017" / f"{stem}.txt")
        images.append(image)
        boxes.append(b)
        classes.append(c)
    return {"images": torch.stack(images).float() / 255, "boxes": boxes, "classes": classes}


def _labelled_segments(image: Path, labels: Path):
    """A letterboxed uint8 RGB image with its YOLO polygon labels: canvas
    polygons (float32 pixels), the snapped boxes of their extents, classes."""
    import cv2

    bgr = cv2.imread(str(image))
    h, w = bgr.shape[:2]
    canvas, ratio, left, top = _letterbox(bgr)
    polygons, classes = [], []
    for line in labels.read_text().splitlines() if labels.is_file() else []:
        values = line.split()
        if len(values) < 7:
            continue
        points = np.asarray(values[1:], dtype=np.float64).reshape(-1, 2) * (w, h) * ratio + (left, top)
        polygons.append(points.astype(np.float32))
        classes.append(float(values[0]))
    extents = np.asarray([[p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()] for p in polygons])
    boxes = torch.from_numpy(_snap(extents.reshape(-1, 4))).float().reshape(-1, 4)
    return canvas, boxes, torch.tensor(classes).float(), polygons


def _official_masks(polygons: list, boxes: torch.Tensor, classes: torch.Tensor) -> dict:
    """The official overlap rasterization (needs ultralytics): the index map,
    the semantic class map, and each instance's full mask, with boxes and
    classes, in the official order (by mask area, largest first)."""
    from ultralytics.data.utils import polygon2mask, polygons2masks_overlap

    size, side = (_IMGSZ, _IMGSZ), _IMGSZ // _MASK_RATIO
    if not polygons:
        empty = torch.zeros(side, side)
        return {"planes": torch.zeros(0, side, side, dtype=torch.uint8), "map": empty.to(torch.uint8), "sem": empty,
                "boxes": boxes, "classes": classes}
    index_map, order = polygons2masks_overlap(size, polygons, downsample_ratio=_MASK_RATIO)
    planes = np.stack([polygon2mask(size, [p.reshape(-1)], color=1, downsample_ratio=_MASK_RATIO) for p in polygons])
    order = torch.from_numpy(order)
    index_map = torch.from_numpy(index_map)
    classes = classes[order]
    # Format: each pixel's class is its instance's; uncovered pixels read index -1 and are masked in the loss.
    sem = classes[index_map.long() - 1]
    return {"planes": torch.from_numpy(planes)[order], "map": index_map, "sem": sem.float(), "boxes": boxes[order], "classes": classes}


def _seg_loss_batch(coco: Path) -> dict:
    """The loss batch with polygons: :func:`_loss_batch` plus the masks of
    :func:`_official_masks`, boxes and classes in the official order."""
    import cv2

    sample, *_ = _letterbox(cv2.imread(str(_SAMPLE_IMAGE)))
    rows = [(sample, torch.zeros(0, 4), torch.zeros(0), [])]
    for stem in _COCO_IMAGES:
        rows.append(
            _labelled_segments(coco / "images" / "val2017" / f"{stem}.jpg", coco / "seg" / "labels" / "val2017" / f"{stem}.txt")
        )
    return _with_masks(torch.stack([image for image, *_ in rows]).float() / 255, rows)


def _with_masks(images: torch.Tensor, rows: list) -> dict:
    """Images with the official masks of their ``(image, boxes, classes, polygons)`` rows."""
    masks = [_official_masks(polygons, boxes, classes) for _, boxes, classes, polygons in rows]
    return {
        "images": images,
        "boxes": [m["boxes"] for m in masks],
        "classes": [m["classes"] for m in masks],
        "planes": [m["planes"] for m in masks],
        "maps": torch.stack([m["map"] for m in masks]),
        "sem": torch.stack([m["sem"] for m in masks]),
    }


def libreyolo_masks(data: dict) -> torch.Tensor:
    """The instance masks LibreYOLO's pipeline gives the loss: ``(B, N, H/4, W/4)``
    uint8, row ``i`` the full mask of target row ``i``, zero-padded."""
    width = max(len(p) for p in data["planes"])
    masks = torch.zeros(len(data["planes"]), width, *data["planes"][0].shape[1:], dtype=torch.uint8)
    for i, planes in enumerate(data["planes"]):
        masks[i, : len(planes)] = planes
    return masks


def _official_batch(data: dict, device: str) -> dict:
    """The official loss's batch: image index, class, normalized center/size,
    and with polygons the index maps and semantic class maps."""
    index, cls, xywh = [], [], []
    for i, (boxes, classes) in enumerate(zip(data["boxes"], data["classes"])):
        b = boxes.double()
        center = (b[:, :2] + b[:, 2:]) / 2
        size = b[:, 2:] - b[:, :2]
        xywh.append((torch.cat((center, size), 1) / _IMGSZ).float())
        index.append(torch.full((len(boxes),), float(i)))
        cls.append(classes)
    batch = {
        "img": data["images"].to(device),
        "batch_idx": torch.cat(index).to(device),
        "cls": torch.cat(cls).view(-1, 1).to(device),
        "bboxes": torch.cat(xywh).to(device),
    }
    if "maps" in data:
        batch.update(masks=data["maps"].to(device), sem_masks=data["sem"].to(device))
    return batch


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


def loss_reference(official: str, out: str, coco: Path, epochs: int, device: str, all_grads: bool = False) -> None:
    import ultralytics
    from ultralytics import YOLO
    from ultralytics.cfg import get_cfg
    from ultralytics.utils import DEFAULT_CFG
    from ultralytics.utils import loss as official_loss

    _deterministic()
    yolo = YOLO(official)
    task = yolo.task
    model = yolo.model.float().to(device)
    model.args = get_cfg(DEFAULT_CFG, {"epochs": epochs})
    model.train()
    for p in model.parameters():
        p.requires_grad_(True)
    named = dict(model.named_parameters())
    data = _seg_loss_batch(coco) if task == "segment" else _loss_batch(coco)
    batch = _official_batch(data, device)
    loss_fn = official_loss.SegmentLoss26 if task == "segment" else official_loss.v8DetectionLoss
    grad_params = _GRAD_PARAMS + (_SEG_GRAD_PARAMS if task == "segment" else ())
    if all_grads:
        grad_params = tuple(named)

    points = []
    for epoch in (0, epochs // 2, epochs - 1):
        criterion = official_loss.E2ELoss(model, loss_fn)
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
                "grads": {name: named[name].grad.detach().cpu().clone() for name in grad_params},
            }
        )
        print(f"epoch {epoch}: o2m {criterion.o2m:.4f} o2o {criterion.o2o:.4f} total {float(total.detach()):.6f}")
    torch.save(
        {
            "official": Path(official).name,
            "task": task,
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
    branch_loss = branch.loss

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

    def loss(preds, batch):
        result = branch_loss(preds, batch)
        record["items"] = torch.stack(list(result[1].values())).detach().cpu()
        return result

    branch.assigner.forward = forward
    branch.get_assigned_targets_and_loss = get_assigned
    branch.loss = loss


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


_SEG_BREAKS = ("mask-iou", "overlap", "detach")


def _broken(mode: str | None):
    """Apply one deliberate error to the LibreYOLO loss; return the loss gains and the epoch shift."""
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
    elif mode == "mask-iou":
        loss_module.MaskOverlap.__call__ = lambda self, spec, scores, pred_boxes, gt, pairs, iou, eps: iou
    elif mode == "overlap":
        owned = loss_module.SegmentTruth.from_targets

        def full_masks(targets, masks, input_hw, num_classes):
            # The batch's masks are in the official order already, so row j is instance j's full mask.
            truth = owned(targets, masks, input_hw, num_classes)
            return truth._replace(masks=masks[:, : truth.masks.shape[1]].bool())

        loss_module.SegmentTruth.from_targets = staticmethod(full_masks)
    elif mode == "detach":
        loss_module.YOLO26SegLoss.DETACHED = frozenset()
    return gains, epoch_shift


def _official_output_layout() -> None:
    """Hand each output convolution its gradient in channels-last memory, the
    layout the official loss gives it: it reads boxes, scores and mask
    coefficients as per-output (B, C, A) tensors and permutes them to
    (B, A, C), so their gradients run along the channels. A diagnostic: the
    values are unchanged."""
    from libreyolo.models.yolo26.nn import YOLO26Head

    def channels_last(grad):
        return grad.contiguous(memory_format=torch.channels_last)

    def branch(features, towers):
        levels = []
        for i, f in enumerate(features):
            maps = [tower[i](f) for tower in towers]
            for m in maps:
                if m.requires_grad:
                    m.register_hook(channels_last)
            levels.append(torch.cat(maps, dim=1))
        return levels

    YOLO26Head.branch = staticmethod(branch)


def _check_masks(truth, data: dict, device: str) -> dict:
    """Pixels where LibreYOLO's per-instance masks and one-hot semantic target
    differ from the official ones (index map ``== i + 1``; scatter of the
    semantic class map over covered pixels)."""
    maps = data["maps"].to(device)
    owned = maps[:, None] == torch.arange(1, truth.masks.shape[1] + 1, device=device)[:, None, None]
    semantic = torch.zeros_like(truth.semantic).scatter_(
        1, data["sem"].to(device).long().unsqueeze(1), (maps != 0).unsqueeze(1).float()
    )
    return {
        "instances": int(truth.masks.shape[1]),
        "mask_pixels_mismatch": int((truth.masks != owned).sum()),
        "semantic_mismatch": int((truth.semantic != semantic).sum()),
    }


def loss_compare(
    bundle_path: str,
    weights: str,
    device: str,
    broken: str | None,
    json_out: str | None,
    iou_dtype: str = "official",
    official_layout: bool = False,
) -> int:
    from _conversion_utils import add_repo_root_to_path

    add_repo_root_to_path()
    from libreyolo import LibreYOLO
    from libreyolo.models.yolo26 import loss as loss_module
    from libreyolo.models.yolo26.convert import upstream_to_native_key

    _deterministic()
    bundle = torch.load(bundle_path, map_location="cpu", weights_only=True)
    task = bundle.get("task", "detect")
    if broken in _SEG_BREAKS and task != "segment":
        raise SystemExit(f"--break {broken} needs a segmentation bundle")
    gains, epoch_shift = _broken(broken)
    if iou_dtype == "float":
        loss_module.mask_iou_dtype = lambda device: torch.float
    if official_layout:
        _official_output_layout()
    wrapper = LibreYOLO(weights, device=device)
    net = wrapper.model.to(device).train()
    for p in net.parameters():
        p.requires_grad_(True)
    named = dict(net.named_parameters())
    images = bundle["data"]["images"].to(device)
    targets = libreyolo_targets(bundle["data"]).to(device)
    masks = libreyolo_masks(bundle["data"]).to(device) if task == "segment" else None
    criterion = loss_module.LOSSES[task](gains)
    rows, ok, mask_check = [], True, None
    if task == "segment":
        input_hw = torch.tensor(images.shape[2:], device=device, dtype=torch.float32)
        truth = loss_module.SegmentTruth.from_targets(targets, masks, input_hw, wrapper.nb_classes)
        mask_check = _check_masks(truth, bundle["data"], device)
        ok &= mask_check["mask_pixels_mismatch"] == 0 and mask_check["semantic_mismatch"] == 0

    for point in bundle["points"]:
        weights_ = loss_module.progressive_weights(point["epoch"] + epoch_shift, bundle["epochs"])
        net.zero_grad(set_to_none=True)
        result = criterion(net(images), targets, weights_, masks)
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
            ref_terms = ref["items"] if task == "segment" else ref["terms"]
            row[name] = {
                "foreground": int(fg_ref.sum()),
                "foreground_mismatch": int((fg_ours != fg_ref).sum()),
                "gt_index_mismatch": int((ours.assignment.gt_index.cpu()[common] != ref["gt_index"][common]).sum()),
                "boxes_max_abs": _max_abs(ours.assignment.boxes.cpu()[common], ref["boxes"][common]),
                "scores_max_abs": _max_abs(ours.assignment.scores.cpu(), ref["scores"]),
                "terms_rel": [
                    abs(float(a) - float(b)) / max(abs(float(b)), 1e-12)
                    for a, b in zip(torch.stack(ours.terms).detach().cpu(), ref_terms)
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

    terms = "/".join(_SEG_TERMS if task == "segment" else ("box", "cls", "l1"))
    print(f"bundle {bundle['official']} ({task}) on {bundle['device']}, here {device}; break={broken}; mask IoU dtype {iou_dtype}")
    if mask_check is not None:
        print(f"masks: {mask_check}")
    print(f"| epoch | o2m/o2o ours (ref) | branch | fg | fg mism | idx mism | box max abs | score max abs | {terms} rel | total rel |")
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
        listed = sorted(row["grads_rel"].items(), key=lambda item: -item[1])
        if len(listed) > len(_GRAD_PARAMS) + len(_SEG_GRAD_PARAMS):  # all parameters: the worst ten
            nonzero = sum(value > 0 for _, value in listed)
            print(f"| {row['epoch']} | {nonzero} of {len(listed)} gradients differ; the largest: | |")
            listed = listed[:10]
        for name, value in listed:
            print(f"| {row['epoch']} | {name} | {value:.1e} |")
    print(f"reference: {json.dumps(bundle['versions'])}; torch here {torch.__version__}")
    print("LOSS PARITY OK" if ok else "LOSS PARITY FAILED")
    if json_out:
        Path(json_out).write_text(
            json.dumps({"rows": rows, "masks": mask_check, "ok": ok, "break": broken, "iou_dtype": iou_dtype}, indent=1)
        )
    return 0 if ok else 1


# =============================================================================
# 2. optimizer steps
# =============================================================================

_STEP_BATCHES, _STEP_BATCH = 4, 16
# Images the "auto" optimizer rule is told the run has: a short run picks
# AdamW, a long one MuSGD.
_RUN_LENGTHS = {"short": _STEP_BATCHES * _STEP_BATCH, "long": 1_000_000}
_GROUP_KINDS = {"bn": "norm"}  # official group names that LibreYOLO names differently


def _deterministic_training() -> None:
    """What the official trainer sets for ``deterministic=True``, plus FP32 only."""
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    _deterministic()
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.utils.deterministic.fill_uninitialized_memory = False


# The step batches' dataset folder (under --coco128) and parity YAML, per task.
_STEP_DATA = {"detect": ("coco128", "coco128-parity.yaml"), "segment": ("coco128-seg", "coco128-seg-parity.yaml")}


def _step_batches(coco128: Path, task: str) -> list[dict]:
    """Four batches of 16 letterboxed coco128 images: uint8 images, pixel
    boxes, classes and, for segmentation, the masks of :func:`_official_masks`."""
    root = coco128 / _STEP_DATA[task][0]
    stems = sorted(p.stem for p in (root / "images" / "train2017").glob("*.jpg"))[: _STEP_BATCHES * _STEP_BATCH]
    labelled = _labelled_segments if task == "segment" else _labelled
    batches = []
    for start in range(0, len(stems), _STEP_BATCH):
        files = stems[start : start + _STEP_BATCH]
        rows = [
            labelled(root / "images" / "train2017" / f"{stem}.jpg", root / "labels" / "train2017" / f"{stem}.txt")
            for stem in files
        ]
        images = torch.stack([row[0] for row in rows])
        if task == "segment":
            batch = _with_masks(images, rows)
        else:
            batch = {"images": images, "boxes": [row[1] for row in rows], "classes": [row[2] for row in rows]}
        batches.append({**batch, "files": files})
    return batches


def _data_yaml(coco128: Path, project: str, task: str) -> str:
    folder, name = _STEP_DATA[task]
    names = "\n".join(f"  {i}: class{i}" for i in range(80))
    path = Path(project) / name
    path.parent.mkdir(parents=True, exist_ok=True)
    root = (coco128 / folder).as_posix()
    path.write_text(f"path: {root}\ntrain: images/train2017\nval: images/train2017\nnc: 80\nnames:\n{names}\n")
    return str(path)


class _Images:
    """A dataset stand-in: only its length and labels are read."""

    labels: tuple = ()

    def __init__(self, length: int):
        self.length = length

    def __len__(self) -> int:
        return self.length


class _FixedLoader:
    """The same batches every epoch, in order."""

    num_workers = 0
    drop_last = False

    def __init__(self, batches: list, run_images: int, make):
        self.batches, self.make = batches, make
        self.dataset = _Images(run_images)
        self.batch_size = _STEP_BATCH
        self.sampler = range(_STEP_BATCHES * _STEP_BATCH)

    def __len__(self) -> int:
        return len(self.batches)

    def __iter__(self):
        return (self.make(batch) for batch in self.batches)

    def reset(self) -> None:
        pass


def _record_steps(optimizer, steps: list, kind_key: str) -> None:
    step = optimizer.step

    def recorded(*args, **kwargs):
        steps.append(
            [
                {
                    "kind": _GROUP_KINDS.get(group.get(kind_key), group.get(kind_key)),
                    "lr": float(group["lr"]),
                    "momentum": float(group["momentum"]) if "momentum" in group else None,
                    "params": len(group["params"]),
                }
                for group in optimizer.param_groups
            ]
        )
        return step(*args, **kwargs)

    optimizer.step = recorded


def step_reference(
    official: str, out: str, coco128: Path, run_length: str, epochs: int, project: str, device: str, amp: bool = False
) -> None:
    from types import SimpleNamespace

    import ultralytics
    from ultralytics import YOLO
    from ultralytics.models.yolo.detect import DetectionTrainer
    from ultralytics.models.yolo.segment import SegmentationTrainer
    from ultralytics.utils.torch_utils import unwrap_model

    _deterministic_training()
    task = YOLO(official).task
    batches = _step_batches(coco128, task)

    def make(batch: dict) -> dict:
        data = _official_batch({k: v for k, v in batch.items() if k != "files"}, "cpu")
        data.update(im_file=batch["files"], ori_shape=[(640, 640)] * _STEP_BATCH, resized_shape=[(640, 640)] * _STEP_BATCH)
        data["img"] = batch["images"].clone()  # uint8; the trainer divides by 255 on the device
        return data

    trainer = (SegmentationTrainer if task == "segment" else DetectionTrainer)(
        overrides={
            "model": official,
            "data": _data_yaml(coco128, project, task),
            "epochs": epochs,
            "batch": _STEP_BATCH,
            "imgsz": _IMGSZ,
            "amp": amp,
            "val": False,
            "plots": False,
            "workers": 0,
            "project": project,
            "name": f"step-official-{task}-{run_length}{'-amp' if amp else ''}",
            "exist_ok": True,
            "device": "cpu" if device == "cpu" else "0",
            "verbose": False,
        }
    )
    _deterministic()  # the trainer seeds and sets determinism; keep TF32 off as well
    trainer.get_dataloader = lambda *args, **kwargs: _FixedLoader(batches, _RUN_LENGTHS[run_length], make)
    trainer.get_validator = lambda: SimpleNamespace(metrics=SimpleNamespace(keys=[]))
    trainer.validate = lambda: ({}, 0.0)
    trainer.save_model = lambda: False
    trainer.final_eval = lambda: None
    steps, losses = [], []

    def after_setup(t):
        t.ema.enabled = False
        _record_steps(t.optimizer, steps, "param_group")

    trainer.add_callback("on_pretrain_routine_end", after_setup)
    trainer.add_callback(
        "on_train_batch_end", lambda t: losses.append({"loss": float(t.loss.detach()), "accumulate": int(t.accumulate)})
    )
    trainer.train()
    model = unwrap_model(trainer.model)
    torch.save(
        {
            "official": Path(official).name,
            "task": task,
            "run_length": run_length,
            "amp": amp,
            "epochs": epochs,
            "device": device,
            "batches": batches,
            "optimizer": type(trainer.optimizer).__name__,
            "args": {k: getattr(trainer.args, k) for k in ("optimizer", "lr0", "momentum", "warmup_bias_lr", "nbs")},
            "steps": steps,
            "losses": losses,
            "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
            "versions": _versions(ultralytics.__version__),
        },
        out,
    )
    print(f"{type(trainer.optimizer).__name__}: {len(steps)} steps over {len(losses)} batches; wrote {out}")


def step_compare(
    bundle_path: str,
    weights: str,
    project: str,
    device: str,
    tol: float,
    broken: str | None,
    json_out: str | None,
    owned_masks: bool = False,
) -> int:
    from _conversion_utils import add_repo_root_to_path

    add_repo_root_to_path()
    from libreyolo import LibreYOLO
    from libreyolo.models.yolo26.convert import upstream_to_native_key
    from libreyolo.models.yolo26.trainer import YOLO26Trainer

    _deterministic_training()
    bundle = torch.load(bundle_path, map_location="cpu", weights_only=True)
    task = bundle.get("task", "detect")
    wrapper = LibreYOLO(weights, device=device)
    overrides = {"nbs": 32} if broken == "accumulate" else {}
    trainer = YOLO26Trainer(
        model=wrapper.model,
        wrapper_model=wrapper,
        size=wrapper.size,
        num_classes=wrapper.nb_classes,
        data=str(Path(project) / _STEP_DATA[task][1]),
        epochs=bundle["epochs"],
        batch=_STEP_BATCH,
        imgsz=_IMGSZ,
        amp=bool(bundle.get("amp", False)),
        ema=False,
        eval_interval=0,
        workers=0,
        device=device,
        project=project,
        name=f"step-libreyolo-{task}-{bundle['run_length']}{'-amp' if bundle.get('amp') else ''}",
        exist_ok=True,
        **overrides,
    )
    def make(batch: dict):
        data = {"boxes": batch["boxes"], "classes": batch["classes"]}
        # Divided on the device, as the official trainer does (a reciprocal multiply on CUDA).
        images = batch["images"].to(device).float() / 255
        made = (images, libreyolo_targets(data), [(640, 640)] * _STEP_BATCH, list(range(_STEP_BATCH)))
        if "planes" not in batch:
            return made
        if owned_masks:  # what libreyolo-replay can recover from a recorded official batch
            instance = torch.arange(1, max(len(p) for p in batch["planes"]) + 1)[:, None, None]
            return (*made, (batch["maps"][:, None] == instance).to(torch.uint8))
        return (*made, libreyolo_masks(batch))

    def setup_data():
        trainer.num_classes = wrapper.nb_classes
        trainer.train_loader = _FixedLoader(bundle["batches"], _RUN_LENGTHS[bundle["run_length"]], make)
        return trainer.train_loader.dataset

    trainer._setup_data = setup_data
    trainer.setup()
    if broken == "bias-warmup":  # bias groups warm up from 0.1 although "auto" starts them at 0
        trainer.lr_scheduler = dataclasses.replace(trainer.lr_scheduler, warmup_bias_lr=0.1)
    _deterministic()
    steps, losses = [], []
    _record_steps(trainer.optimizer, steps, "kind")
    forward = trainer.on_forward

    def on_forward(imgs, targets, polygons=None):
        outputs = forward(imgs, targets, polygons)
        losses.append({"loss": float(outputs["total_loss"].detach()), "accumulate": int(trainer._accumulate)})
        return outputs

    trainer.on_forward = on_forward
    trainer.train()

    state = wrapper.model.state_dict()
    diffs = {}
    for name, ref in bundle["state"].items():
        if ref.is_floating_point():
            diffs[name] = _max_abs(state[upstream_to_native_key(name)].detach().cpu(), ref)
    moved = {name: _max_abs(bundle["state"][name], _initial(weights)[upstream_to_native_key(name)]) for name in diffs}
    step_rows = []
    ok = len(steps) == len(bundle["steps"]) and len(losses) == len(bundle["losses"])
    for i, (ours, ref) in enumerate(zip(steps, bundle["steps"])):
        groups_ok = [
            (a["kind"], a["params"]) == (b["kind"], b["params"])
            and a["lr"] == b["lr"]
            and a["momentum"] == b["momentum"]
            for a, b in zip(ours, ref)
        ]
        ok &= len(ours) == len(ref) and all(groups_ok)
        step_rows.append({"step": i, "groups_equal": sum(groups_ok), "groups": len(ref), "lr": [g["lr"] for g in ours if g["params"]]})
    loss_rows = []
    for i, (ours, ref) in enumerate(zip(losses, bundle["losses"])):
        rel = abs(ours["loss"] - ref["loss"]) / max(abs(ref["loss"]), 1e-12)
        ok &= ours["accumulate"] == ref["accumulate"]
        loss_rows.append({"batch": i, "loss": ours["loss"], "loss_ref": ref["loss"], "rel": rel, "accumulate": (ours["accumulate"], ref["accumulate"])})
    worst = max(diffs, key=diffs.get)
    ok &= diffs[worst] <= tol

    print(f"bundle {bundle['official']} ({task}) {bundle['optimizer']} ({bundle['run_length']} run), args {bundle['args']}; break={broken}")
    print(f"optimizer steps: ours {len(steps)}, official {len(bundle['steps'])}; batches ours {len(losses)}, official {len(bundle['losses'])}")
    print("| step | groups equal (kind, size, lr, momentum) | lr of non-empty groups |")
    print("|---|---|---|")
    for r in step_rows:
        print(f"| {r['step']} | {r['groups_equal']}/{r['groups']} | {', '.join(f'{v:.6g}' for v in r['lr'])} |")
    print("| batch | loss ours | loss official | rel | accumulate ours/official |")
    print("|---|---|---|---|---|")
    for r in loss_rows:
        print(f"| {r['batch']} | {r['loss']:.6f} | {r['loss_ref']:.6f} | {r['rel']:.1e} | {r['accumulate'][0]}/{r['accumulate'][1]} |")
    print(
        f"weights after the last step: max abs diff {diffs[worst]:.3e} ({worst}); "
        f"largest official change from the start {max(moved.values()):.3e}; tensors compared {len(diffs)}"
    )
    print(f"reference: {json.dumps(bundle['versions'])}; torch here {torch.__version__}")
    print("STEP PARITY OK" if ok else "STEP PARITY FAILED")
    if json_out:
        Path(json_out).write_text(
            json.dumps(
                {"steps": step_rows, "losses": loss_rows, "max_abs": diffs[worst], "worst": worst, "moved": max(moved.values()), "ok": ok, "break": broken},
                indent=1,
            )
        )
    return 0 if ok else 1


def _initial(weights: str) -> dict:
    from libreyolo.utils.serialization import load_untrusted_torch_file

    return load_untrusted_torch_file(weights, map_location="cpu", context="parity")["model"]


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
    ref.add_argument("--all-grads", action="store_true", help="store every parameter's gradient (large for big sizes)")

    cmp_ = steps.add_parser("loss-compare", help="LibreYOLO26 loss against a loss bundle")
    cmp_.add_argument("--bundle", required=True)
    cmp_.add_argument("--weights", required=True, help="converted LibreYOLO26 checkpoint")
    cmp_.add_argument("--device", default=default_device)
    cmp_.add_argument("--break", dest="broken", choices=("stal", "topk", "gain", "schedule", *_SEG_BREAKS))
    cmp_.add_argument("--official-layout", action="store_true",
                      help="diagnostic: output convolutions get their gradient channels-last, as from the official loss")
    cmp_.add_argument("--mask-iou-dtype", choices=("official", "float"), default="official",
                      help="assignment mask intersections: official (FP16 on CUDA) or FP32")
    cmp_.add_argument("--json", dest="json_out")

    sref = steps.add_parser("step-reference", help="official optimizer steps on fixed batches (needs ultralytics)")
    sref.add_argument("--official", required=True)
    sref.add_argument("--out", required=True)
    sref.add_argument("--coco128", type=Path, default=Path("D:/claude-scratch/libreyolo26/coco128"))
    sref.add_argument("--run-length", choices=tuple(_RUN_LENGTHS), default="short")
    sref.add_argument("--epochs", type=int, default=3)
    sref.add_argument("--project", default="D:/claude-scratch/libreyolo26/train/runs")
    sref.add_argument("--device", default=default_device)
    sref.add_argument("--amp", action="store_true", help="mixed precision (fp16 autocast and gradient scaling) on both sides")

    scmp = steps.add_parser("step-compare", help="LibreYOLO26 trainer steps against a step bundle")
    scmp.add_argument("--bundle", required=True)
    scmp.add_argument("--weights", required=True)
    scmp.add_argument("--project", default="D:/claude-scratch/libreyolo26/train/runs")
    scmp.add_argument("--device", default=default_device)
    scmp.add_argument("--tol", type=float, default=1e-5)
    scmp.add_argument("--break", dest="broken", choices=("bias-warmup", "accumulate"))
    scmp.add_argument("--owned-masks", action="store_true",
                      help="segmentation: give LibreYOLO each instance's owned pixels (the official index map) "
                      "instead of its full mask, as libreyolo-replay does")
    scmp.add_argument("--json", dest="json_out")

    args = parser.parse_args()
    if args.step == "loss-reference":
        loss_reference(args.official, args.out, args.coco, args.epochs, args.device, args.all_grads)
        return 0
    if args.step == "loss-compare":
        return loss_compare(
            args.bundle, args.weights, args.device, args.broken, args.json_out, args.mask_iou_dtype, args.official_layout
        )
    if args.step == "step-reference":
        step_reference(
            args.official, args.out, args.coco128, args.run_length, args.epochs, args.project, args.device, args.amp
        )
        return 0
    return step_compare(
        args.bundle, args.weights, args.project, args.device, args.tol, args.broken, args.json_out, args.owned_masks
    )


if __name__ == "__main__":
    sys.exit(main())
