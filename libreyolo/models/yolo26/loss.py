"""YOLO26 training loss: per-branch task-aligned assignment and box/class terms,
plus mask terms for segmentation; for classification, cross-entropy
(:class:`YOLO26ClassifyLoss`). The rest of this text is the detection loss.

Each head branch is supervised on its own. A branch picks positive anchors
for every ground-truth box with a task-aligned assignment
(:func:`assign`): candidates are anchors whose cell center lies inside the
box, a box side shorter than the middle stride is widened to that stride for
this test so small objects still get candidates, candidates are ranked by
``score ** alpha * CIoU ** beta``, the top ``topk`` per box are kept, an
anchor claimed by several boxes goes to the one it overlaps most, and each box
then keeps its best ``keep`` anchors. The one-to-many branch keeps up to ten
anchors per box; the one-to-one branch keeps one, so its predictions need no
NMS. Assigned anchors carry soft class targets scaled by their normalized
alignment.

The branch loss has three terms (:class:`LossTerms`): CIoU on the decoded
boxes, binary cross-entropy on every anchor's class logits, and an L1 term on
the four box distances measured in input-size units (the head regresses
distances directly, without a distribution). The step's total weights the two
branches by :func:`progressive_weights`, which moves weight from the
one-to-many branch to the one-to-one branch over the run.

Segmentation (:class:`YOLO26SegLoss`) changes two things per branch. The
assignment's overlap of a candidate becomes the mean of its CIoU and the IoU
of its predicted mask with the instance's mask (:class:`MaskOverlap`), for
each box's ``3 * topk`` best candidates by box alignment (0 for the rest).
Two terms join (:class:`SegLossTerms`): a per-instance BCE between each
foreground anchor's mask logits and its instance's mask, inside the target box
and weighted by the box's inverse area; and a BCE plus Dice term on the
per-class semantic logits. Instances are ordered by mask area and each pixel
belongs to the smallest instance covering it (:class:`SegmentTruth`). The
one-to-one branch reads the prototypes and semantic logits detached.

The arithmetic follows the official YOLO26 training loss operation for
operation, so losses, assignments and gradients agree with it to float
rounding (``weights/parity_yolo26_train.py``).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import ClassVar, NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor

from ...postprocess.yolo26 import crop_masks
from .nn import NUM_MASKS, STRIDES


@dataclass(frozen=True)
class AssignerSpec:
    """How one head branch chooses the anchors that predict a box.

    Attributes:
        topk: Candidates kept per box, ranked by alignment metric.
        keep: Anchors a box keeps after anchors claimed by several boxes
            have chosen one.
        alpha: Exponent of the class score in the alignment metric.
        beta: Exponent of the CIoU in the alignment metric.
    """

    topk: int
    keep: int
    alpha: float = 0.5
    beta: float = 6.0


ONE_TO_MANY = AssignerSpec(topk=10, keep=10)
ONE_TO_ONE = AssignerSpec(topk=7, keep=1)
# A box side shorter than this is widened to it when choosing candidate anchors.
MIN_CANDIDATE_SIDE = float(STRIDES[1])


@dataclass(frozen=True)
class LossGains:
    """Weights of the three loss terms (official ``box``, ``cls``, ``dfl``)."""

    box: float = 7.5
    cls: float = 0.5
    l1: float = 1.5


@dataclass(frozen=True)
class BranchWeights:
    """Share of the step's loss each head branch carries."""

    one_to_many: float
    one_to_one: float


def progressive_weights(
    epoch: int, epochs: int, initial: float = 0.8, final: float = 0.1
) -> BranchWeights:
    """Branch weights for ``epoch`` (0-based) of a run of ``epochs``.

    The one-to-many share falls linearly from ``initial`` in the first epoch
    to ``final`` in the last; the one-to-one branch carries the rest.
    """
    one_to_many = max(1 - epoch / max(epochs - 1, 1), 0) * (initial - final) + final
    return BranchWeights(one_to_many=one_to_many, one_to_one=max(1.0 - one_to_many, 0))


class GroundTruth(NamedTuple):
    """The boxes of a batch, padded to the most boxes any image holds.

    Attributes:
        labels: ``(B, M, 1)`` class ids, 0 on padding.
        boxes: ``(B, M, 4)`` xyxy in input pixels, 0 on padding.
        valid: ``(B, M, 1)`` float, 1 where a box is present.
    """

    labels: Tensor
    boxes: Tensor
    valid: Tensor

    @classmethod
    def from_targets(cls, targets: Tensor, input_hw: Tensor) -> GroundTruth:
        """From the training targets: ``(B, N, 5)`` rows of class and xyxy
        normalized to the input, class -1 on padding rows."""
        present = targets[..., 0] >= 0
        width = int(present.sum(1).max()) if targets.numel() else 0
        # Each image's boxes first, in their order; padding rows after them.
        order = torch.sort((~present).to(torch.int8), dim=1, stable=True).indices[:, :width]
        rows = targets.gather(1, order[..., None].expand(-1, -1, 5)).float()
        rows = rows * present.gather(1, order)[..., None]
        labels, boxes = rows.split((1, 4), dim=2)
        height_px, width_px = input_hw[0], input_hw[1]
        boxes = boxes * torch.stack((width_px, height_px, width_px, height_px))
        return cls(labels, boxes, boxes.sum(2, keepdim=True).gt_(0.0))


class SegmentTruth(NamedTuple):
    """The instances of a batch, with their masks at prototype resolution.

    Each image's instances are ordered by mask area, largest first, and a
    pixel belongs to the smallest instance covering it (ties: the later one),
    as the official ``overlap_mask`` encoding orders and draws them.

    Attributes:
        boxes: The instances' classes and boxes, in that order.
        masks: ``(B, M, h, w)`` bool, the pixels each instance owns.
        semantic: ``(B, nc, h, w)`` float, 1 at the class of each owned
            pixel's instance, 0 elsewhere.
    """

    boxes: GroundTruth
    masks: Tensor
    semantic: Tensor

    @classmethod
    def from_targets(cls, targets: Tensor, masks: Tensor, input_hw: Tensor, num_classes: int) -> SegmentTruth:
        """From the training targets (:meth:`GroundTruth.from_targets`) and
        ``(B, N', h, w)`` instance masks, row ``i`` the full mask of target
        row ``i`` (target rows past ``N'`` have an empty mask)."""
        batch = targets.shape[0]
        present = targets[..., 0] >= 0
        width = int(present.sum(1).max()) if targets.numel() else 0
        rows = torch.sort((~present).to(torch.int8), dim=1, stable=True).indices[:, :width]
        image = torch.arange(batch, device=targets.device)[:, None]
        planes = masks.new_zeros((batch, width, *masks.shape[2:]), dtype=torch.bool)
        if masks.shape[1]:
            planes = masks[image, rows.clamp(max=masks.shape[1] - 1)].bool()
        planes &= present.gather(1, rows)[..., None, None]
        by_area = torch.sort(planes.sum((2, 3)), dim=1, descending=True, stable=True).indices
        rows, planes = rows.gather(1, by_area), planes[image, by_area]
        boxes = GroundTruth.from_targets(targets.gather(1, rows[..., None].expand(-1, -1, targets.shape[2])), input_hw)

        owner = torch.zeros((batch, *planes.shape[2:]), dtype=torch.int64, device=planes.device)
        for j in range(width):
            owner.masked_fill_(planes[:, j], j + 1)
        semantic = torch.zeros((batch, num_classes, *owner.shape[1:]), device=owner.device)
        if width:
            classes = boxes.labels[..., 0].long().gather(1, (owner - 1).clamp_(min=0).flatten(1)).view_as(owner)
            semantic.scatter_(1, classes[:, None], (owner > 0)[:, None].float())
        instance = torch.arange(1, width + 1, device=owner.device)[:, None, None]
        return cls(boxes, owner[:, None] == instance, semantic)


class Assignment(NamedTuple):
    """The targets one branch's assignment gives every anchor.

    Attributes:
        foreground: ``(B, A)`` bool, anchors assigned a box.
        gt_index: ``(B, A)`` the assigned box's index in its image.
        boxes: ``(B, A, 4)`` the assigned box, xyxy input pixels.
        scores: ``(B, A, nc)`` soft class targets, 0 on background.
    """

    foreground: Tensor
    gt_index: Tensor
    boxes: Tensor
    scores: Tensor


class LossTerms(NamedTuple):
    """One branch's loss terms, each already multiplied by its gain."""

    box: Tensor
    cls: Tensor
    l1: Tensor


class SegLossTerms(NamedTuple):
    """One segmentation branch's loss terms, each already multiplied by its
    gain, in the official order. ``seg`` and ``sem`` take the ``box`` gain."""

    box: Tensor
    seg: Tensor
    cls: Tensor
    l1: Tensor
    sem: Tensor


class BranchResult(NamedTuple):
    terms: LossTerms | SegLossTerms
    assignment: Assignment


def complete_iou(box1: Tensor, box2: Tensor, eps: float = 1e-7) -> Tensor:
    """CIoU of xyxy boxes, element by element (``(..., 4)`` -> ``(..., 1)``).

    The operation order is fixed: assignment ranks anchors by this value, so
    it must round exactly as the official implementation does.
    """
    b1_x1, b1_y1, b1_x2, b1_y2 = box1.chunk(4, -1)
    b2_x1, b2_y1, b2_x2, b2_y2 = box2.chunk(4, -1)
    w1, h1 = b1_x2 - b1_x1, b1_y2 - b1_y1 + eps
    w2, h2 = b2_x2 - b2_x1, b2_y2 - b2_y1 + eps
    inter = (b1_x2.minimum(b2_x2) - b1_x1.maximum(b2_x1)).clamp_(0) * (
        b1_y2.minimum(b2_y2) - b1_y1.maximum(b2_y1)
    ).clamp_(0)
    union = w1 * h1 + w2 * h2 - inter + eps
    iou = inter / union
    enclosing_w = b1_x2.maximum(b2_x2) - b1_x1.minimum(b2_x1)
    enclosing_h = b1_y2.maximum(b2_y2) - b1_y1.minimum(b2_y1)
    diagonal = enclosing_w.pow(2) + enclosing_h.pow(2) + eps
    center_distance = (
        (b2_x1 + b2_x2 - b1_x1 - b1_x2).pow(2) + (b2_y1 + b2_y2 - b1_y1 - b1_y2).pow(2)
    ) / 4
    aspect = (4 / math.pi**2) * ((w2 / h2).atan() - (w1 / h1).atan()).pow(2)
    with torch.no_grad():
        trade_off = aspect / (1 - iou + aspect + eps)
    return iou - (center_distance / diagonal + aspect * trade_off)


def anchor_grid(raw: Sequence[Tensor], strides: Sequence[int] = STRIDES):
    """Cell centers in grid units ``(A, 2)`` and each one's stride ``(A, 1)``."""
    points, stride_column = [], []
    for level, stride in zip(raw, strides):
        height, width = level.shape[2:]
        xs = torch.arange(width).type_as(level) + 0.5
        ys = torch.arange(height).type_as(level) + 0.5
        ys, xs = torch.meshgrid(ys, xs, indexing="ij")
        points.append(torch.stack((xs, ys), -1).view(-1, 2))
        stride_column.append(level.new_full((height * width, 1), stride, dtype=level.dtype))
    return torch.cat(points), torch.cat(stride_column)


# The overlap of candidate (image, box, anchor) pairs given their clamped CIoU:
# (spec, scores, pred_boxes, gt, pairs, ciou, eps) -> overlap per pair.
PairOverlap = Callable[[AssignerSpec, Tensor, Tensor, GroundTruth, tuple, Tensor, float], Tensor]


@torch.no_grad()
def assign(
    spec: AssignerSpec,
    scores: Tensor,
    pred_boxes: Tensor,
    anchors: Tensor,
    gt: GroundTruth,
    eps: float = 1e-9,
    pair_overlap: PairOverlap | None = None,
) -> Assignment:
    """Task-aligned assignment of one branch.

    Args:
        spec: The branch's assignment rule.
        scores: ``(B, A, nc)`` predicted class probabilities.
        pred_boxes: ``(B, A, 4)`` predicted xyxy boxes, input pixels.
        anchors: ``(A, 2)`` cell centers, input pixels.
        gt: The batch's boxes, input pixels.
        pair_overlap: The overlap of each candidate pair; the clamped CIoU
            when ``None`` (detection), :class:`MaskOverlap` for segmentation.
    """
    batch, num_anchors, num_classes = scores.shape
    max_boxes = gt.boxes.shape[1]
    if max_boxes == 0:
        return Assignment(
            torch.zeros_like(scores[..., 0], dtype=torch.bool),
            torch.zeros_like(scores[..., 0]),
            torch.zeros_like(pred_boxes),
            torch.zeros_like(scores),
        )

    candidates = _anchors_inside(anchors, gt.boxes, gt.valid, eps)
    metric, overlaps = _alignment(spec, scores, pred_boxes, gt, candidates * gt.valid, eps, pair_overlap)
    chosen = _top_candidates(metric, spec.topk, gt.valid.expand(-1, -1, spec.topk).bool())
    positive = chosen.mul_(candidates).mul_(gt.valid.bool())

    # An anchor several boxes chose keeps the box it overlaps most.
    claims = positive.sum(-2)
    contested = (claims.unsqueeze(1) > 1).expand(-1, max_boxes, -1)
    best_box = overlaps.max(1).indices
    best_only = torch.zeros(positive.shape, dtype=positive.dtype, device=positive.device)
    best_only.scatter_(1, best_box.unsqueeze(1), 1)
    positive = torch.where(contested, best_only, positive)
    if spec.keep != spec.topk:
        kept = torch.topk(metric * positive, spec.keep, dim=-1, largest=True).indices
        keep_mask = torch.zeros(positive.shape, dtype=positive.dtype, device=positive.device)
        keep_mask.scatter_(-1, kept, 1.0)
        positive *= keep_mask
    foreground, gt_index = positive.max(-2)

    image = torch.arange(end=batch, dtype=torch.int64, device=gt.labels.device)[..., None]
    flat_index = gt_index + image * max_boxes
    labels = gt.labels.long().flatten()[flat_index].clamp_(0)
    boxes = gt.boxes.view(-1, gt.boxes.shape[-1])[flat_index]
    one_hot = torch.zeros((batch, num_anchors, num_classes), dtype=torch.int8, device=labels.device)
    one_hot.scatter_(2, labels.unsqueeze(-1), 1)
    one_hot = one_hot * (foreground[:, :, None] > 0)

    # Soft targets: each box's alignment, rescaled so its best anchor gets its best CIoU.
    metric *= positive
    best_metric = metric.amax(dim=-1, keepdim=True)
    overlaps *= positive
    best_overlap = overlaps.amax(dim=-1, keepdim=True)
    metric.mul_(best_overlap).div_(best_metric + eps)
    scale = metric.amax(-2).unsqueeze(-1)
    return Assignment(foreground.bool(), gt_index, boxes, one_hot * scale)


def _anchors_inside(anchors: Tensor, gt_boxes: Tensor, valid: Tensor, eps: float) -> Tensor:
    """``(B, M, A)``: anchor centers strictly inside each box, short sides widened."""
    center = (gt_boxes[..., :2] + gt_boxes[..., 2:]) / 2
    size = gt_boxes[..., 2:] - gt_boxes[..., :2]
    short = size < MIN_CANDIDATE_SIDE
    size = torch.where(
        (short * valid).bool(),
        torch.tensor(MIN_CANDIDATE_SIDE, dtype=size.dtype, device=size.device),
        size,
    )
    half = size / 2
    left_top, right_bottom = (center - half).unsqueeze(2), (center + half).unsqueeze(2)
    inside = anchors[:, 0] - left_top[..., 0] > eps
    inside &= anchors[:, 1] - left_top[..., 1] > eps
    inside &= right_bottom[..., 0] - anchors[:, 0] > eps
    inside &= right_bottom[..., 1] - anchors[:, 1] > eps
    return inside


def _alignment(spec: AssignerSpec, scores, pred_boxes, gt: GroundTruth, pairs: Tensor, eps, pair_overlap):
    """Alignment metric and overlap of every candidate pair, zero elsewhere (``(B, M, A)``)."""
    num_anchors = pred_boxes.shape[-2]
    pairs = pairs.bool()
    image, box, anchor = pairs.nonzero(as_tuple=True)
    class_scores = scores[image, anchor, gt.labels[image, box, 0].long()]
    overlap = complete_iou(gt.boxes[image, box], pred_boxes[image, anchor]).squeeze(-1).clamp_(0)
    if pair_overlap is not None:
        overlap = pair_overlap(spec, scores, pred_boxes, gt, (image, box, anchor), overlap, eps)
    metric = class_scores.pow(spec.alpha) * overlap.pow(spec.beta)
    flat = (image * gt.boxes.shape[1] + box) * num_anchors + anchor
    overlaps = overlap.new_zeros(pairs.numel()).scatter_(0, flat, overlap).view_as(pairs)
    metrics = metric.new_zeros(pairs.numel()).scatter_(0, flat, metric).view_as(pairs)
    return metrics, overlaps


def _top_candidates(metric: Tensor, topk: int, present: Tensor) -> Tensor:
    """``(B, M, A)`` int8: 1 on each present box's ``topk`` best anchors."""
    _, index = torch.topk(metric, topk, dim=-1, largest=True)
    index.masked_fill_(~present, 0)
    count = torch.zeros(metric.shape, dtype=torch.int8, device=index.device)
    count.scatter_add_(-1, index, torch.ones_like(index, dtype=torch.int8))
    # Absent boxes point every slot at anchor 0; drop those duplicates.
    count.masked_fill_(count > 1, 0)
    return count


# Mask IoUs count intersections over blocks of this many pixels: in FP16 a
# block's count (at most this) is an exact integer.
_IOU_BLOCK = 2048
# Predicted mask pixels decoded at once while scoring candidates.
_IOU_CHUNK_PIXELS = 1 << 27


def mask_iou_dtype(device: torch.device) -> torch.dtype:
    """dtype of the intersection products: FP16 on CUDA, as the official assigner."""
    return torch.half if device.type == "cuda" else torch.float


@dataclass(frozen=True)
class MaskOverlap:
    """Segmentation pair overlap: ``(CIoU + mask IoU) / 2``.

    The mask IoU is computed for each box's ``3 * topk`` best candidates by
    box alignment (``score^alpha * CIoU^beta``) and is 0 for the others. A
    candidate's mask is its coefficients times the prototypes, positive,
    inside its predicted box; it is compared with the instance's owned pixels.

    Attributes:
        coefficients: ``(B, A, NUM_MASKS)`` mask coefficients, detached.
        protos: ``(B, NUM_MASKS, h, w)`` prototypes, detached.
        scale: Prototype pixels per input pixel.
        masks: :attr:`SegmentTruth.masks`.
    """

    coefficients: Tensor
    protos: Tensor
    scale: float
    masks: Tensor

    def __call__(self, spec, scores, pred_boxes, gt: GroundTruth, pairs, iou, eps) -> Tensor:
        image, box, anchor = pairs
        batch, max_boxes = gt.boxes.shape[:2]
        num_anchors = pred_boxes.shape[1]
        dense = iou.new_zeros(batch, max_boxes, num_anchors)
        # eps keeps candidates whose alignment is 0 eligible
        metric = scores[image, anchor, gt.labels[image, box, 0].long()].pow(spec.alpha) * iou.pow(spec.beta) + eps
        dense.view(-1).scatter_(0, (image * max_boxes + box) * num_anchors + anchor, metric)
        best = dense.topk(min(3 * spec.topk, num_anchors), dim=-1).indices
        chosen = torch.zeros_like(dense, dtype=torch.bool).scatter_(-1, best, True)[pairs].nonzero().squeeze(1)
        mask_iou = torch.zeros_like(iou)
        if len(chosen):
            mask_iou.scatter_(0, chosen, self._mask_ious(image[chosen], box[chosen], anchor[chosen], pred_boxes, iou))
        return (iou + mask_iou) / 2

    def _mask_ious(self, image, box, anchor, pred_boxes, iou) -> Tensor:
        """IoU of each listed pair's predicted mask with its instance's mask.

        Each (image, anchor) mask is decoded once: anchors are packed into
        per-image slots, images taken in decreasing anchor count so a chunk
        pads only to its own first image's count.
        """
        batch, num_anchors = pred_boxes.shape[:2]
        mask_h, mask_w = self.protos.shape[-2:]
        key, inverse = (image * num_anchors + anchor).unique(return_inverse=True)
        key_image, key_anchor = key // num_anchors, key % num_anchors
        per_image = torch.bincount(key_image, minlength=batch)
        slot = torch.arange(len(key), device=key.device) - (per_image.cumsum(0) - per_image)[key_image]
        order = per_image.argsort(descending=True)
        rank, counts = order.argsort()[key_image], per_image[order].tolist()
        width = counts[0]
        channels = self.coefficients.shape[-1]
        coefficients = self.coefficients.new_zeros(batch, width, channels)
        boxes = pred_boxes.new_zeros(batch, width, 4)
        row = (rank * width + slot)[:, None]
        coefficients.view(-1, channels).scatter_(0, row.expand(-1, channels), self.coefficients[key_image, key_anchor])
        boxes.view(-1, 4).scatter_(0, row.expand(-1, 4), pred_boxes[key_image, key_anchor] * self.scale)
        dtype = mask_iou_dtype(self.protos.device)
        ious = iou.new_zeros(batch, self.masks.shape[1], width)
        start = 0
        while start < batch and counts[start]:
            count = counts[start]
            chunk = slice(start, start + max(1, _IOU_CHUNK_PIXELS // (count * mask_h * mask_w)))
            images = order[chunk]
            predicted = (coefficients[chunk, :count] @ self.protos[images].flatten(2)) > 0
            predicted = crop_masks(predicted.view(-1, mask_h, mask_w), boxes[chunk, :count].reshape(-1, 4))
            predicted = predicted.view(len(images), count, -1)
            truth, candidates = self.masks[images].flatten(2).to(dtype), predicted.to(dtype).transpose(1, 2)
            with torch.autocast(self.protos.device.type, enabled=False):
                inter = sum(
                    (truth[..., k : k + _IOU_BLOCK] @ candidates[:, k : k + _IOU_BLOCK]).float()
                    for k in range(0, mask_h * mask_w, _IOU_BLOCK)
                )
            union = truth.sum(-1, dtype=torch.float)[..., None] + predicted.sum(-1)[:, None] - inter
            ious[chunk, :, :count] = inter / union.clamp(min=1)
            start = chunk.stop
        return ious[rank[inverse], box, slot[inverse]]


def _anchor_major(raw: Sequence[Tensor], channels: Sequence[int]) -> list[Tensor]:
    """Per-level ``(B, C, H, W)`` maps as ``(B, A, c)`` tensors, one per channel group."""
    flat = torch.cat([level.flatten(2) for level in raw], dim=2)
    return [part.permute(0, 2, 1).contiguous() for part in flat.split(list(channels), dim=1)]


def _input_size(raw: Sequence[Tensor]) -> Tensor:
    """``(H, W)`` of the input in pixels, in the maps' dtype."""
    return torch.tensor(raw[0].shape[2:], device=raw[0].device, dtype=raw[0].dtype) * STRIDES[0]


class YOLO26Loss:
    """Two-branch YOLO26 detection loss.

    Args:
        gains: Weights of the box, class and L1 terms.

    Call it with the training forward's ``{"one_to_many": raw, "one_to_one":
    raw}`` (per-level ``(B, 4 + nc, H, W)`` maps), the batch targets
    (:meth:`GroundTruth.from_targets`) and the epoch's
    :class:`BranchWeights`. It returns ``total_loss`` (the branch-weighted sum
    of every term, times the batch size, which is what gets back-propagated),
    the one-to-one branch's terms (``box``, ``cls``, ``l1``) for logging, and
    each branch's :class:`BranchResult` under ``branches``.
    """

    SPECS: ClassVar[dict[str, AssignerSpec]] = {"one_to_many": ONE_TO_MANY, "one_to_one": ONE_TO_ONE}
    TERMS: ClassVar[tuple[str, ...]] = LossTerms._fields

    def __init__(self, gains: LossGains = LossGains()):
        self.gains = gains

    def __call__(
        self, outputs: dict, targets: Tensor, weights: BranchWeights, masks: Tensor | None = None
    ) -> dict:
        branches = self.branches(outputs, targets, masks)
        batch = targets.shape[0]
        many = torch.stack(branches["one_to_many"].terms) * batch
        one = torch.stack(branches["one_to_one"].terms) * batch
        total = (many * weights.one_to_many + one * weights.one_to_one).sum()
        logged = branches["one_to_one"].terms
        return {
            "total_loss": total,
            **{name: term.detach() for name, term in zip(self.TERMS, logged)},
            "branches": branches,
        }

    def branches(self, outputs: dict, targets: Tensor, masks: Tensor | None = None) -> dict[str, BranchResult]:
        return {name: self.branch(outputs[name], targets, spec) for name, spec in self.SPECS.items()}

    def branch(self, raw: Sequence[Tensor], targets: Tensor, spec: AssignerSpec) -> BranchResult:
        """Assignment and gain-weighted loss terms of one branch."""
        distances, logits = _anchor_major(raw, (4, raw[0].shape[1] - 4))
        input_hw = _input_size(raw)
        gt = GroundTruth.from_targets(targets.to(logits.device), input_hw)
        box, cls, l1, assignment = self._detection(spec, raw, distances, logits, gt, input_hw)
        gains = torch.tensor((self.gains.box, self.gains.cls, self.gains.l1), device=cls.device)
        terms = torch.stack((box.float(), cls.float(), l1.float())) * gains
        return BranchResult(LossTerms(*terms.unbind()), assignment)

    def _detection(self, spec, raw, distances, logits, gt: GroundTruth, input_hw, pair_overlap=None):
        """The assignment and the CIoU, class and L1 terms before their gains."""
        anchors, stride = anchor_grid(raw)
        left_top, right_bottom = distances.chunk(2, -1)
        pred_boxes = torch.cat((anchors - left_top, anchors + right_bottom), -1)  # grid units
        assignment = assign(
            spec,
            logits.detach().sigmoid(),
            (pred_boxes.detach() * stride).type(gt.boxes.dtype),
            anchors * stride,
            gt,
            pair_overlap=pair_overlap,
        )
        score_sum = assignment.scores.sum().clamp_(min=1)
        cls = F.binary_cross_entropy_with_logits(
            logits, assignment.scores.to(logits.dtype), reduction="none"
        ).sum() / score_sum
        box, l1 = self._box_terms(distances, pred_boxes, anchors, assignment, score_sum, input_hw, stride)
        return box, cls, l1, assignment

    @staticmethod
    def _box_terms(distances, pred_boxes, anchors, assignment: Assignment, score_sum, input_hw, stride):
        """CIoU and L1 terms over the foreground anchors, weighted by their targets."""
        target_boxes = assignment.boxes / stride  # grid units
        foreground = assignment.foreground.nonzero(as_tuple=True)
        weight = assignment.scores[foreground].sum(-1, keepdim=True)
        iou = complete_iou(pred_boxes[foreground], target_boxes[foreground])
        box = ((1.0 - iou) * weight).sum() / score_sum

        x1y1, x2y2 = target_boxes.chunk(2, -1)
        target_distances = torch.cat((anchors - x1y1, x2y2 - anchors), -1) * stride
        target_distances[..., 0::2] /= input_hw[1]
        target_distances[..., 1::2] /= input_hw[0]
        pred_distances = distances * stride
        pred_distances[..., 0::2] /= input_hw[1]
        pred_distances[..., 1::2] /= input_hw[0]
        l1 = (
            F.l1_loss(pred_distances[foreground], target_distances[foreground], reduction="none").mean(-1, keepdim=True)
            * weight
        )
        return box, l1.sum() / score_sum


class YOLO26SegLoss(YOLO26Loss):
    """Two-branch YOLO26 segmentation loss.

    Called as :class:`YOLO26Loss`, with the segmentation forward's outputs
    (per-level ``(B, 4 + nc + NUM_MASKS, H, W)`` maps, ``"protos"`` and
    ``"semantic"``) and the targets' instance masks: ``(B, N', H / 4, W / 4)``,
    row ``i`` the mask of target row ``i`` (:meth:`SegmentTruth.from_targets`).
    The logged terms are ``box``, ``seg``, ``cls``, ``l1`` and ``sem``.
    """

    TERMS: ClassVar[tuple[str, ...]] = SegLossTerms._fields
    # Branches that read the prototypes and semantic logits detached, as they read the features.
    DETACHED: ClassVar[frozenset[str]] = frozenset({"one_to_one"})

    def branches(self, outputs: dict, targets: Tensor, masks: Tensor | None = None) -> dict[str, BranchResult]:
        protos, semantic = outputs["protos"], outputs["semantic"]
        if masks is None or tuple(masks.shape[-2:]) != tuple(protos.shape[-2:]):
            found = None if masks is None else tuple(masks.shape)
            raise ValueError(
                f"segmentation training needs instance masks at the prototypes' size "
                f"{tuple(protos.shape[-2:])}, got {found}"
            )
        input_hw = _input_size(outputs["one_to_many"])
        truth = SegmentTruth.from_targets(
            targets.to(protos.device), masks.to(protos.device), input_hw, semantic.shape[1]
        )
        results = {}
        for name, spec in self.SPECS.items():
            reads = (protos.detach(), semantic.detach()) if name in self.DETACHED else (protos, semantic)
            results[name] = self.segment_branch(outputs[name], spec, truth, *reads)
        return results

    def segment_branch(
        self, raw: Sequence[Tensor], spec: AssignerSpec, truth: SegmentTruth, protos: Tensor, semantic: Tensor
    ) -> BranchResult:
        """Assignment and gain-weighted loss terms of one branch."""
        distances, logits, coefficients = _anchor_major(raw, (4, semantic.shape[1], NUM_MASKS))
        input_hw = _input_size(raw)
        overlap = MaskOverlap(
            coefficients.detach(), protos.detach(), protos.shape[2] / (raw[0].shape[2] * STRIDES[0]), truth.masks
        )
        box, cls, l1, assignment = self._detection(spec, raw, distances, logits, truth.boxes, input_hw, overlap)
        if assignment.foreground.sum():
            seg = instance_mask_loss(assignment, coefficients, protos, truth.masks, input_hw)
            sem = semantic_loss(semantic, truth.semantic)
        else:  # keeps the mask outputs in the graph
            seg = (protos * 0).sum() + (coefficients * 0).sum()
            sem = (semantic * 0).sum()
        box_gain = self.gains.box
        gains = torch.tensor((box_gain, box_gain, self.gains.cls, self.gains.l1, box_gain), device=cls.device)
        terms = torch.stack((box.float(), seg.float(), cls.float(), l1.float(), sem.float())) * gains
        return BranchResult(SegLossTerms(*terms.unbind()), assignment)


def instance_mask_loss(assignment: Assignment, coefficients, protos, masks, input_hw) -> Tensor:
    """Per-instance mask term of one branch, before its gain.

    For each foreground anchor: the BCE between its mask logits
    (coefficients times its image's prototypes) and its instance's owned
    pixels, averaged over the prototype pixels inside the target box (pixels
    outside count as 0), divided by the box's area as a fraction of the input.
    Summed over the anchors and divided by their number.
    """
    mask_h, mask_w = protos.shape[2:]
    normalized = assignment.boxes / input_hw[[1, 0, 1, 0]]
    area = (normalized[..., 2:] - normalized[..., :2]).prod(2)
    boxes = normalized * torch.tensor([mask_w, mask_h, mask_w, mask_h], device=protos.device)
    foreground = assignment.foreground
    per_image = foreground.nonzero(as_tuple=True)[1].split(foreground.sum(1).tolist())
    loss = 0
    for i, anchors in enumerate(per_image):
        if anchors.numel():
            instance = masks[i][assignment.gt_index[i][anchors]].float()
            logits = torch.einsum("in,nhw->ihw", coefficients[i][anchors], protos[i])
            bce = F.binary_cross_entropy_with_logits(logits, instance, reduction="none")
            loss = loss + (crop_masks(bce, boxes[i][anchors]).mean(dim=(1, 2)) / area[i][anchors]).sum()
        else:  # keeps the mask outputs in the graph
            loss = loss + (protos * 0).sum() + (coefficients * 0).sum()
    return loss / foreground.sum()


def semantic_loss(logits: Tensor, target: Tensor) -> Tensor:
    """Semantic term of one branch, before its gain: 0.5 BCE + 0.5 Dice.

    ``target`` (one-hot, :attr:`SegmentTruth.semantic`) is resized to the
    logits by nearest neighbour. The Dice loss (smoothing 1) is averaged over
    classes, then images.
    """
    if tuple(target.shape[-2:]) != tuple(logits.shape[-2:]):
        target = F.interpolate(target, tuple(logits.shape[-2:]), mode="nearest")
    probabilities = logits.sigmoid()
    intersection = (probabilities * target).sum(dim=(2, 3))
    union = probabilities.sum(dim=(2, 3)) + target.sum(dim=(2, 3))
    dice = 1.0 - (2.0 * intersection + 1) / (union + 1)
    return 0.5 * F.binary_cross_entropy_with_logits(logits, target) + 0.5 * dice.mean(dim=1).mean()


class YOLO26ClassifyLoss:
    """Classification loss: the cross-entropy of the batch, averaged over its images.

    Call it with the training forward's ``{"logits": (B, nc)}``, the targets
    (the class index of each image, or ``(B, nc)`` class probabilities as
    batch mixing produces them) and, optionally, one weight per class; with
    weights the mean is the weighted one. It returns ``total_loss``, which
    is what gets back-propagated, and the same value as ``loss`` for logging.
    """

    TERMS: ClassVar[tuple[str, ...]] = ("loss",)

    def __call__(self, outputs: dict, targets: Tensor, class_weights: Tensor | None = None) -> dict:
        loss = F.cross_entropy(outputs["logits"], targets, weight=class_weights, reduction="mean")
        return {"total_loss": loss, "loss": loss.detach()}


# The loss of each task.
LOSSES = {"detect": YOLO26Loss, "segment": YOLO26SegLoss, "classify": YOLO26ClassifyLoss}


__all__ = [
    "LOSSES",
    "ONE_TO_MANY",
    "ONE_TO_ONE",
    "AssignerSpec",
    "Assignment",
    "BranchResult",
    "BranchWeights",
    "GroundTruth",
    "LossGains",
    "LossTerms",
    "MaskOverlap",
    "SegLossTerms",
    "SegmentTruth",
    "YOLO26ClassifyLoss",
    "YOLO26Loss",
    "YOLO26SegLoss",
    "anchor_grid",
    "assign",
    "complete_iou",
    "instance_mask_loss",
    "mask_iou_dtype",
    "progressive_weights",
    "semantic_loss",
]
