"""YOLO26 detection loss: per-branch task-aligned assignment and box/class terms.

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

The arithmetic follows the official YOLO26 training loss operation for
operation, so losses, assignments and gradients agree with it to float
rounding (``weights/parity_yolo26_train.py``).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import ClassVar, NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor

from .nn import STRIDES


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


class BranchResult(NamedTuple):
    terms: LossTerms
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


@torch.no_grad()
def assign(
    spec: AssignerSpec,
    scores: Tensor,
    pred_boxes: Tensor,
    anchors: Tensor,
    gt: GroundTruth,
    eps: float = 1e-9,
) -> Assignment:
    """Task-aligned assignment of one branch.

    Args:
        spec: The branch's assignment rule.
        scores: ``(B, A, nc)`` predicted class probabilities.
        pred_boxes: ``(B, A, 4)`` predicted xyxy boxes, input pixels.
        anchors: ``(A, 2)`` cell centers, input pixels.
        gt: The batch's boxes, input pixels.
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
    metric, overlaps = _alignment(spec, scores, pred_boxes, gt, candidates * gt.valid)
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


def _alignment(spec: AssignerSpec, scores, pred_boxes, gt: GroundTruth, pairs: Tensor):
    """Alignment metric and CIoU of every candidate pair, zero elsewhere (``(B, M, A)``)."""
    num_anchors = pred_boxes.shape[-2]
    pairs = pairs.bool()
    image, box, anchor = pairs.nonzero(as_tuple=True)
    class_scores = scores[image, anchor, gt.labels[image, box, 0].long()]
    overlap = complete_iou(gt.boxes[image, box], pred_boxes[image, anchor]).squeeze(-1).clamp_(0)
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


class YOLO26Loss:
    """Two-branch YOLO26 training loss.

    Args:
        num_classes: Classes the head predicts.
        gains: Weights of the box, class and L1 terms.

    Call it with the training forward's ``{"one_to_many": raw, "one_to_one":
    raw}`` (per-level ``(B, 4 + nc, H, W)`` maps), the batch targets
    (:meth:`GroundTruth.from_targets`) and the epoch's
    :class:`BranchWeights`. It returns ``total_loss`` (the branch-weighted sum
    of every term, times the batch size, which is what gets back-propagated),
    the one-to-one branch's terms ``box``, ``cls``, ``l1`` for logging, and
    each branch's :class:`BranchResult` under ``branches``.
    """

    SPECS: ClassVar[dict[str, AssignerSpec]] = {"one_to_many": ONE_TO_MANY, "one_to_one": ONE_TO_ONE}

    def __init__(self, num_classes: int, gains: LossGains = LossGains()):
        self.num_classes = num_classes
        self.gains = gains

    def __call__(self, outputs: dict[str, Sequence[Tensor]], targets: Tensor, weights: BranchWeights) -> dict:
        branches = {name: self.branch(outputs[name], targets, spec) for name, spec in self.SPECS.items()}
        batch = targets.shape[0]
        many = torch.stack(branches["one_to_many"].terms) * batch
        one = torch.stack(branches["one_to_one"].terms) * batch
        total = (many * weights.one_to_many + one * weights.one_to_one).sum()
        logged = branches["one_to_one"].terms
        return {
            "total_loss": total,
            "box": logged.box.detach(),
            "cls": logged.cls.detach(),
            "l1": logged.l1.detach(),
            "branches": branches,
        }

    def branch(self, raw: Sequence[Tensor], targets: Tensor, spec: AssignerSpec) -> BranchResult:
        """Assignment and gain-weighted loss terms of one branch."""
        flat = torch.cat([level.flatten(2) for level in raw], dim=2)
        distances = flat[:, :4].permute(0, 2, 1).contiguous()
        logits = flat[:, 4:].permute(0, 2, 1).contiguous()
        anchors, stride = anchor_grid(raw)
        dtype = logits.dtype
        input_hw = torch.tensor(raw[0].shape[2:], device=logits.device, dtype=dtype) * STRIDES[0]
        gt = GroundTruth.from_targets(targets.to(logits.device), input_hw)

        left_top, right_bottom = distances.chunk(2, -1)
        pred_boxes = torch.cat((anchors - left_top, anchors + right_bottom), -1)  # grid units
        assignment = assign(
            spec,
            logits.detach().sigmoid(),
            (pred_boxes.detach() * stride).type(gt.boxes.dtype),
            anchors * stride,
            gt,
        )
        score_sum = assignment.scores.sum().clamp_(min=1)
        cls = F.binary_cross_entropy_with_logits(
            logits, assignment.scores.to(dtype), reduction="none"
        ).sum() / score_sum
        box, l1 = self._box_terms(distances, pred_boxes, anchors, assignment, score_sum, input_hw, stride)
        gains = torch.tensor((self.gains.box, self.gains.cls, self.gains.l1), device=cls.device)
        terms = torch.stack((box.float(), cls.float(), l1.float())) * gains
        return BranchResult(LossTerms(*terms.unbind()), assignment)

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


__all__ = [
    "ONE_TO_MANY",
    "ONE_TO_ONE",
    "AssignerSpec",
    "Assignment",
    "BranchResult",
    "BranchWeights",
    "GroundTruth",
    "LossGains",
    "LossTerms",
    "YOLO26Loss",
    "anchor_grid",
    "assign",
    "complete_iou",
    "progressive_weights",
]
