"""Unit tests for YOLO26 training: loss, assignment and branch weighting.

PR-gate safe: no weights, no network, CPU. Numerical parity with the official
training code is ``weights/parity_yolo26_train.py``; these tests pin the
rules that parity depends on, on hand-built inputs.
"""

from __future__ import annotations

import pytest
import torch

from libreyolo.models.yolo26.loss import (
    ONE_TO_MANY,
    ONE_TO_ONE,
    GroundTruth,
    YOLO26Loss,
    assign,
    progressive_weights,
)
from libreyolo.models.yolo26.nn import STRIDES, LibreYOLO26Model

pytestmark = [pytest.mark.unit, pytest.mark.yolo26]

SIDE = 64  # input side of the hand-built cases: 8x8, 4x4 and 2x2 cells


def _anchors(side: int = SIDE) -> torch.Tensor:
    """Cell centers in input pixels, level by level, row-major."""
    points = []
    for stride in STRIDES:
        cells = side // stride
        ys, xs = torch.meshgrid(torch.arange(cells) + 0.5, torch.arange(cells) + 0.5, indexing="ij")
        points.append(torch.stack((xs, ys), -1).view(-1, 2) * stride)
    return torch.cat(points)


def _ground_truth(boxes, classes) -> GroundTruth:
    targets = torch.tensor([[[c, *(v / SIDE for v in b)] for b, c in zip(boxes, classes)]])
    return GroundTruth.from_targets(targets, torch.tensor([SIDE, SIDE]))


def _perfect_predictions(gt: GroundTruth, num_classes: int = 2):
    """Every anchor predicts the first box; class probabilities fall with the anchor index."""
    anchors = _anchors()
    scores = torch.linspace(0.9, 0.1, len(anchors))[None, :, None].expand(1, -1, num_classes).clone()
    pred_boxes = gt.boxes[:, :1].expand(1, len(anchors), 4).clone()
    return scores, pred_boxes, anchors


def test_branch_weights_move_from_one_to_many_to_one_to_one():
    first, middle, last = (progressive_weights(epoch, 100) for epoch in (0, 50, 99))
    assert (first.one_to_many, first.one_to_one) == pytest.approx((0.8, 0.2))
    assert (last.one_to_many, last.one_to_one) == pytest.approx((0.1, 0.9))
    assert first.one_to_many > middle.one_to_many > last.one_to_many
    for weights in (first, middle, last):
        assert weights.one_to_many + weights.one_to_one == pytest.approx(1.0)
    assert progressive_weights(0, 1).one_to_many == pytest.approx(0.8)


def test_one_to_one_assigns_each_box_one_anchor_and_one_to_many_up_to_ten():
    gt = _ground_truth([(0, 0, 40, 40)], [1])
    scores, pred_boxes, anchors = _perfect_predictions(gt)
    many = assign(ONE_TO_MANY, scores, pred_boxes, anchors, gt)
    one = assign(ONE_TO_ONE, scores, pred_boxes, anchors, gt)
    assert int(one.foreground.sum()) == 1
    assert 1 < int(many.foreground.sum()) <= 10
    assert bool((many.foreground | ~one.foreground).all()), "the one-to-one anchor is a one-to-many candidate"
    foreground_scores = one.scores[one.foreground]
    assert foreground_scores[:, 1].item() > 0 and foreground_scores[:, 0].item() == 0


def test_a_box_smaller_than_a_cell_still_gets_anchors():
    # 2 px wide, between P3 cell centers (4, 12, 20, ...): no center lies inside it.
    gt = _ground_truth([(13, 13, 15, 15)], [0])
    scores, pred_boxes, anchors = _perfect_predictions(gt)
    assert int(assign(ONE_TO_ONE, scores, pred_boxes, anchors, gt).foreground.sum()) == 1
    assert int(assign(ONE_TO_MANY, scores, pred_boxes, anchors, gt).foreground.sum()) >= 1


def test_an_anchor_inside_two_boxes_goes_to_the_one_it_overlaps_most():
    # Every anchor predicts box 0; the P3 anchor at (20, 20) lies in both boxes
    # and is the most confident, so it is both boxes' best candidate.
    gt = _ground_truth([(0, 0, 32, 32), (8, 8, 40, 40)], [0, 1])
    anchors = _anchors()
    shared = 2 * (SIDE // STRIDES[0]) + 2
    assert anchors[shared].tolist() == [20.0, 20.0]
    scores = torch.full((1, len(anchors), 2), 0.1)
    scores[0, shared] = 0.9
    pred_boxes = gt.boxes[:, :1].expand(1, len(anchors), 4).clone()
    for spec in (ONE_TO_MANY, ONE_TO_ONE):
        result = assign(spec, scores, pred_boxes, anchors, gt)
        assert result.foreground[0, shared] and result.gt_index[0, shared] == 0


def test_targets_with_padding_between_boxes_give_the_same_loss():
    torch.manual_seed(0)
    model = LibreYOLO26Model("n", nb_classes=3).train()
    images = torch.rand(2, 3, SIDE, SIDE)
    boxes = [[0, 0.1, 0.1, 0.5, 0.6], [2, 0.4, 0.3, 0.9, 0.9]]
    compact = torch.tensor([boxes + [[-1, 0, 0, 0, 0]], [[1, 0.2, 0.2, 0.7, 0.5], [-1, 0, 0, 0, 0], [-1, 0, 0, 0, 0]]])
    spread = torch.tensor([[boxes[0], [-1, 0, 0, 0, 0], boxes[1]], [[-1, 0, 0, 0, 0], [1, 0.2, 0.2, 0.7, 0.5], [-1, 0, 0, 0, 0]]])
    loss = YOLO26Loss(3)
    with torch.no_grad():
        outputs = model(images)
        weights = progressive_weights(0, 10)
        assert loss(outputs, compact, weights)["total_loss"] == loss(outputs, spread, weights)["total_loss"]


def test_an_image_without_boxes_trains_only_the_class_term():
    torch.manual_seed(0)
    model = LibreYOLO26Model("n", nb_classes=3).train()
    empty = torch.full((1, 4, 5), -1.0)
    result = YOLO26Loss(3)(model(torch.rand(1, 3, SIDE, SIDE)), empty, progressive_weights(0, 10))
    for branch in result["branches"].values():
        assert not branch.assignment.foreground.any()
        assert branch.terms.box == 0 and branch.terms.l1 == 0 and branch.terms.cls > 0
    result["total_loss"].backward()
    assert torch.isfinite(result["total_loss"])


def test_the_one_to_one_branch_does_not_train_the_backbone():
    torch.manual_seed(0)
    model = LibreYOLO26Model("n", nb_classes=3).train()
    targets = torch.tensor([[[1, 0.1, 0.1, 0.6, 0.7]]])
    result = YOLO26Loss(3)(model(torch.rand(1, 3, SIDE, SIDE)), targets, progressive_weights(99, 100))
    one_to_one_only = result["branches"]["one_to_one"].terms
    torch.stack(one_to_one_only).sum().backward()
    assert model.head.one_to_one_cls[0][-1].weight.grad.abs().sum() > 0
    assert model.head.one_to_many_cls[0][-1].weight.grad is None
    assert model.backbone.stem.conv.weight.grad is None


def test_the_one_to_one_branch_starts_as_a_copy_of_the_one_to_many_branch():
    torch.manual_seed(0)
    head = LibreYOLO26Model("n", nb_classes=5).head
    for many, one in ((head.one_to_many_box, head.one_to_one_box), (head.one_to_many_cls, head.one_to_one_cls)):
        for (name, a), b in zip(many.state_dict().items(), one.state_dict().values()):
            assert torch.equal(a, b), name
        assert {id(p) for p in many.parameters()}.isdisjoint(id(p) for p in one.parameters())
    for level, stride in enumerate(STRIDES):
        assert torch.all(head.one_to_one_box[level][-1].bias == 2.0)
        expected = torch.log(torch.tensor(5 / 5 / (640 / stride) ** 2))
        torch.testing.assert_close(head.one_to_one_cls[level][-1].bias, expected.expand(5))
