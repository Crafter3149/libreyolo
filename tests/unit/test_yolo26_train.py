"""Unit tests for YOLO26 training: loss, assignment, branch weighting,
optimizer, step schedule and the ``train()`` entry point, for detection and
segmentation.

PR-gate safe: no weights, no network, CPU. Numerical parity with the official
training code is ``weights/parity_yolo26_train.py``; these tests pin the
rules that parity depends on, on hand-built inputs.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from PIL import Image

from libreyolo import LibreYOLO, LibreYOLO26
from libreyolo.models.yolo26.config import YOLO26Config
from libreyolo.models.yolo26.loss import (
    ONE_TO_MANY,
    ONE_TO_ONE,
    Assignment,
    GroundTruth,
    MaskOverlap,
    SegmentTruth,
    YOLO26Loss,
    YOLO26SegLoss,
    assign,
    instance_mask_loss,
    progressive_weights,
)
from libreyolo.models.yolo26.nn import STRIDES, LibreYOLO26Model
from libreyolo.models.yolo26.optim import (
    MuSGD,
    build_optimizer,
    choose_optimizer,
    orthogonalize,
)
from libreyolo.models.yolo26.trainer import StepSchedule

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
    loss = YOLO26Loss()
    with torch.no_grad():
        outputs = model(images)
        weights = progressive_weights(0, 10)
        assert loss(outputs, compact, weights)["total_loss"] == loss(outputs, spread, weights)["total_loss"]


def test_an_image_without_boxes_trains_only_the_class_term():
    torch.manual_seed(0)
    model = LibreYOLO26Model("n", nb_classes=3).train()
    empty = torch.full((1, 4, 5), -1.0)
    result = YOLO26Loss()(model(torch.rand(1, 3, SIDE, SIDE)), empty, progressive_weights(0, 10))
    for branch in result["branches"].values():
        assert not branch.assignment.foreground.any()
        assert branch.terms.box == 0 and branch.terms.l1 == 0 and branch.terms.cls > 0
    result["total_loss"].backward()
    assert torch.isfinite(result["total_loss"])


def test_the_one_to_one_branch_does_not_train_the_backbone():
    torch.manual_seed(0)
    model = LibreYOLO26Model("n", nb_classes=3).train()
    targets = torch.tensor([[[1, 0.1, 0.1, 0.6, 0.7]]])
    result = YOLO26Loss()(model(torch.rand(1, 3, SIDE, SIDE)), targets, progressive_weights(99, 100))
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


# =============================================================================
# Segmentation loss
# =============================================================================

MASK_SIDE = SIDE // 4  # prototype and mask side of the hand-built cases


def test_instances_are_ordered_by_mask_area_and_an_overlap_belongs_to_the_smaller():
    # Row 0: a small class-0 instance; row 1: padding; row 2: a class-1 instance covering the image.
    targets = torch.tensor([[[0, 0.0, 0.0, 0.25, 0.25], [-1, 0, 0, 0, 0], [1, 0.0, 0.0, 1.0, 1.0]]])
    masks = torch.zeros(1, 3, 4, 4, dtype=torch.uint8)
    masks[0, 0, :2, :2] = 1
    masks[0, 2] = 1
    truth = SegmentTruth.from_targets(targets, masks, torch.tensor([16.0, 16.0]), num_classes=2)
    assert truth.boxes.labels[0, :, 0].tolist() == [1, 0], "largest mask first"
    assert truth.boxes.boxes[0].tolist() == [[0, 0, 16, 16], [0, 0, 4, 4]]
    small, large = truth.masks[0, 1], truth.masks[0, 0]
    assert small[:2, :2].all() and int(small.sum()) == 4
    assert not large[:2, :2].any() and int(large.sum()) == 12
    assert torch.equal(truth.semantic[0, 0], small.float()) and torch.equal(truth.semantic[0, 1], large.float())


def _mask_case():
    """One 32 px box in the top-left quadrant whose mask is the box itself;
    prototype 0 is +1 on the mask and -1 elsewhere, prototype 1 is -1."""
    gt = _ground_truth([(0, 0, 32, 32)], [0])
    masks = torch.zeros(1, 1, MASK_SIDE, MASK_SIDE, dtype=torch.bool)
    masks[0, 0, :8, :8] = True
    protos = torch.zeros(1, 32, MASK_SIDE, MASK_SIDE)
    protos[0, 0] = masks[0, 0].float() * 2 - 1
    protos[0, 1] = -1
    return gt, masks, protos


def test_assignment_prefers_the_anchor_whose_mask_matches_the_instance():
    gt, masks, protos = _mask_case()
    anchors = _anchors()
    good = 9  # P3 cell (1, 1), center (12, 12), inside the box
    scores = torch.full((1, len(anchors), 2), 0.5)
    pred_boxes = gt.boxes[:, :1].expand(1, len(anchors), 4).clone()
    pred_boxes[0, good] = torch.tensor([2.0, 2.0, 34.0, 34.0])  # a worse box than every other anchor's
    coefficients = torch.zeros(1, len(anchors), 32)
    coefficients[0, :, 1] = 1  # every other anchor predicts an empty mask
    coefficients[0, good] = torch.eye(32)[0]  # the good anchor predicts the instance's mask
    overlap = MaskOverlap(coefficients, protos, 0.25, masks)
    by_box = assign(ONE_TO_ONE, scores, pred_boxes, anchors, gt)
    by_mask = assign(ONE_TO_ONE, scores, pred_boxes, anchors, gt, pair_overlap=overlap)
    assert not by_box.foreground[0, good]
    assert by_mask.foreground[0].nonzero().flatten().tolist() == [good]


def test_the_mask_term_scores_the_instance_inside_the_target_box_only():
    gt, masks, protos = _mask_case()
    anchors = len(_anchors())
    foreground = torch.zeros(1, anchors, dtype=torch.bool)
    foreground[0, 0] = True
    assignment = Assignment(foreground, torch.zeros(1, anchors, dtype=torch.long), gt.boxes.expand(1, anchors, 4), None)
    input_hw = torch.tensor([float(SIDE), float(SIDE)])
    right = torch.zeros(1, anchors, 32)
    right[0, 0, 0] = 30
    perfect = instance_mask_loss(assignment, right, protos, masks, input_hw)
    assert perfect < 1e-6
    assert instance_mask_loss(assignment, -right, protos, masks, input_hw) > 10
    outside = protos.clone()
    outside[0, 0, 8:, :] = 5  # wrong logits, all outside the target box
    assert instance_mask_loss(assignment, right, outside, masks, input_hw) == perfect


def _segment_batch():
    targets = torch.tensor([[[1, 0.1, 0.1, 0.6, 0.7], [2, 0.5, 0.4, 0.9, 0.9]]])
    masks = torch.zeros(1, 2, MASK_SIDE, MASK_SIDE, dtype=torch.uint8)
    masks[0, 0, 2:11, 2:9] = 1
    masks[0, 1, 7:14, 8:14] = 1
    return targets, masks


def test_the_one_to_one_mask_terms_train_only_its_own_coefficient_towers():
    torch.manual_seed(0)
    model = LibreYOLO26Model("n", nb_classes=3, task="segment").train()
    targets, masks = _segment_batch()
    images = torch.rand(1, 3, SIDE, SIDE)
    head = model.head
    result = YOLO26SegLoss()(model(images), targets, progressive_weights(0, 10), masks)
    one = result["branches"]["one_to_one"]
    assert one.assignment.foreground.any() and one.terms.seg > 0 and one.terms.sem > 0
    (one.terms.seg + one.terms.sem).backward()
    assert head.one_to_one_mask[0][-1].weight.grad.abs().sum() > 0
    assert head.proto.cv3.conv.weight.grad is None and head.proto.semseg[-1].weight.grad is None
    assert head.one_to_many_mask[0][-1].weight.grad is None

    model.zero_grad(set_to_none=True)
    many = YOLO26SegLoss()(model(images), targets, progressive_weights(0, 10), masks)["branches"]["one_to_many"]
    (many.terms.seg + many.terms.sem).backward()
    assert head.proto.cv3.conv.weight.grad.abs().sum() > 0 and head.proto.semseg[-1].weight.grad.abs().sum() > 0
    assert head.one_to_one_mask[0][-1].weight.grad is None


def test_an_image_without_instances_gives_zero_mask_terms_and_finite_gradients():
    torch.manual_seed(0)
    model = LibreYOLO26Model("n", nb_classes=3, task="segment").train()
    empty = torch.full((1, 4, 5), -1.0)
    masks = torch.zeros(1, 0, MASK_SIDE, MASK_SIDE, dtype=torch.uint8)
    result = YOLO26SegLoss()(model(torch.rand(1, 3, SIDE, SIDE)), empty, progressive_weights(0, 10), masks)
    for branch in result["branches"].values():
        assert branch.terms.seg == 0 and branch.terms.sem == 0 and branch.terms.cls > 0
    result["total_loss"].backward()
    assert torch.isfinite(result["total_loss"])
    assert model.head.proto.cv3.conv.weight.grad is not None  # kept in the graph, as zeros
    assert set(YOLO26SegLoss.TERMS) <= result.keys()


def test_segmentation_needs_masks_at_the_prototype_size():
    model = LibreYOLO26Model("n", nb_classes=3, task="segment").train()
    targets, masks = _segment_batch()
    outputs = model(torch.rand(1, 3, SIDE, SIDE))
    with pytest.raises(ValueError, match="instance masks"):
        YOLO26SegLoss()(outputs, targets, progressive_weights(0, 10))
    with pytest.raises(ValueError, match="instance masks"):
        YOLO26SegLoss()(outputs, targets, progressive_weights(0, 10), masks[..., :8, :8])


# =============================================================================
# Optimizer
# =============================================================================


def test_auto_picks_adamw_for_short_runs_and_musgd_for_long_runs():
    short = choose_optimizer("auto", 0.01, 0.937, num_classes=80, iterations=10_000)
    assert (short.name, short.lr, short.momentum, short.auto) == ("adamw", 0.000119, 0.9, True)
    long = choose_optimizer("AUTO", 0.01, 0.937, num_classes=80, iterations=10_001)
    assert (long.name, long.lr, long.momentum) == ("musgd", 0.01, 0.9)
    explicit = choose_optimizer("SGD", 0.02, 0.937, num_classes=80, iterations=1)
    assert (explicit.name, explicit.lr, explicit.momentum, explicit.auto) == ("sgd", 0.02, 0.937, False)
    with pytest.raises(ValueError, match="Unknown optimizer"):
        choose_optimizer("lion", 0.01, 0.9, num_classes=80, iterations=1)


def test_musgd_orthogonalizes_convolutions_and_trains_class_towers_three_times_faster():
    model = LibreYOLO26Model("n", nb_classes=3)
    head = model.head
    optimizer = build_optimizer(model, choose_optimizer("musgd", 0.01, 0.9, 3, 1), 5e-4)
    assert isinstance(optimizer, MuSGD)
    group_of = {id(p): g for g in optimizer.param_groups for p in g["params"]}
    stem = group_of[id(model.backbone.stem.conv.weight)]
    assert (stem["kind"], stem["use_muon"], stem["weight_decay"], stem["lr"]) == ("muon", True, 5e-4, 0.01)
    tower = group_of[id(head.one_to_one_cls[0][-1].weight)]
    assert tower["kind"] == "muon" and tower["lr"] == pytest.approx(0.03)
    tower_bias = group_of[id(head.one_to_many_cls[1][-1].bias)]
    assert tower_bias["kind"] == "bias" and tower_bias["lr"] == pytest.approx(0.03) and tower_bias["weight_decay"] == 0
    norm = group_of[id(model.backbone.stem.bn.weight)]
    assert norm["kind"] == "norm" and norm["weight_decay"] == 0 and not norm["use_muon"]
    assert all(g["initial_lr"] == g["lr"] for g in optimizer.param_groups)
    assert len(group_of) == len(list(model.parameters()))


def test_musgd_also_trains_the_semantic_tower_three_times_faster():
    model = LibreYOLO26Model("n", nb_classes=3, task="segment")
    optimizer = build_optimizer(model, choose_optimizer("musgd", 0.01, 0.9, 3, 1), 5e-4)
    lr_of = {id(p): g["lr"] for g in optimizer.param_groups for p in g["params"]}
    semantic, prototypes = model.head.proto.semseg, model.head.proto.cv3
    assert all(lr_of[id(p)] == pytest.approx(0.03) for p in semantic.parameters())
    assert all(lr_of[id(p)] == pytest.approx(0.01) for p in prototypes.parameters())
    assert all(lr_of[id(p)] == pytest.approx(0.01) for p in model.head.one_to_one_mask.parameters())


def test_adamw_decays_only_weights():
    model = LibreYOLO26Model("n", nb_classes=3)
    optimizer = build_optimizer(model, choose_optimizer("adamw", 0.001, 0.9, 3, 1), 5e-4)
    assert {g["kind"]: g["weight_decay"] for g in optimizer.param_groups} == {"weight": 5e-4, "norm": 0.0, "bias": 0.0}
    assert all(g["betas"] == (0.9, 0.999) for g in optimizer.param_groups)


def test_orthogonalize_flattens_the_spectrum():
    torch.manual_seed(0)
    matrix = torch.randn(64, 32) @ torch.diag(torch.logspace(-2, 1, 32))
    result = orthogonalize(matrix)
    before, after = torch.linalg.svdvals(matrix), torch.linalg.svdvals(result.float())
    assert result.shape == matrix.shape
    assert before.max() / before.min() > 500
    assert after.max() / after.min() < 10 and 0.5 < after.max() < 1.5


def test_musgd_without_muon_steps_as_nesterov_sgd():
    torch.manual_seed(0)
    start = torch.randn(8, 4)
    ours, reference = torch.nn.Parameter(start.clone()), torch.nn.Parameter(start.clone())
    musgd = MuSGD([{"params": [ours], "lr": 0.1, "momentum": 0.9, "nesterov": True, "weight_decay": 0.01}])
    sgd = torch.optim.SGD([reference], lr=0.1, momentum=0.9, nesterov=True, weight_decay=0.01)
    for _ in range(3):
        grad = torch.randn(8, 4)
        ours.grad, reference.grad = grad.clone(), grad.clone()
        musgd.step()
        sgd.step()
    torch.testing.assert_close(ours, reference)


# =============================================================================
# Step schedule
# =============================================================================


def test_warmup_ramps_accumulation_learning_rate_and_momentum_then_hands_over():
    schedule = StepSchedule.from_config(YOLO26Config(epochs=10, batch=16), batches_per_epoch=8)
    assert (schedule.warmup_iters, schedule.accumulate) == (24, 4)
    bias, weight = {"kind": "bias", "initial_lr": 0.01}, {"kind": "weight", "initial_lr": 0.01}
    assert schedule.warmup_accumulate(0) == 1 and schedule.warmup_accumulate(24) == 4
    assert schedule.warmup_lr(0, 0, weight) == 0.0 and schedule.warmup_lr(0, 0, bias) == 0.1
    for group in (bias, weight):
        assert schedule.warmup_lr(24, 3, group) == pytest.approx(0.01 * schedule.lr_factor(3))
    assert schedule.warmup_momentum_at(0) == 0.8 and schedule.warmup_momentum_at(24) == pytest.approx(0.937)
    assert schedule.in_warmup(24) and not schedule.in_warmup(25)
    assert schedule.lr_factor(0) == 1.0 and schedule.lr_factor(10) == pytest.approx(0.01)


def test_warmup_leaves_the_last_epoch_out_and_cosine_decays_to_lrf():
    assert StepSchedule.from_config(YOLO26Config(epochs=2), batches_per_epoch=8).warmup_iters == 8
    assert StepSchedule.from_config(YOLO26Config(epochs=1), batches_per_epoch=8).warmup_iters == 0
    cosine = StepSchedule.from_config(YOLO26Config(epochs=10, cos_lr=True), batches_per_epoch=8)
    assert cosine.lr_factor(0) == 1.0 and cosine.lr_factor(10) == pytest.approx(0.01)
    assert cosine.lr_factor(5) == pytest.approx(0.505)


# =============================================================================
# train()
# =============================================================================


def _tiny_dataset(root) -> str:
    rng = np.random.default_rng(0)
    for split in ("train", "val"):
        (root / "images" / split).mkdir(parents=True)
        (root / "labels" / split).mkdir(parents=True)
        for i in range(4):
            pixels = rng.integers(0, 255, (96, 128, 3), dtype=np.uint8)
            Image.fromarray(pixels).save(root / "images" / split / f"{i}.jpg")
            (root / "labels" / split / f"{i}.txt").write_text(f"{i % 2} 0.5 0.5 0.4 0.5\n1 0.2 0.3 0.1 0.1\n")
    data = root / "data.yaml"
    data.write_text(f"path: {root.as_posix()}\ntrain: images/train\nval: images/val\nnames:\n  0: a\n  1: b\n")
    return str(data)


def test_train_writes_a_checkpoint_that_reloads_predicts_and_resumes(tmp_path):
    torch.manual_seed(0)
    run = {"project": str(tmp_path / "runs"), "name": "run", "workers": 0, "device": "cpu"}
    results = LibreYOLO26(size="n", device="cpu").train(
        data=_tiny_dataset(tmp_path / "data"), epochs=1, batch=2, imgsz=64, exist_ok=True, **run
    )
    assert len(results["epoch_losses"]) == 1 and np.isfinite(results["epoch_losses"][0])
    last = tmp_path / "runs" / "run" / "weights" / "last.pt"
    checkpoint = torch.load(last, map_location="cpu", weights_only=False)
    assert checkpoint["model_family"] == "yolo26" and checkpoint["epoch"] == 0
    assert checkpoint["config"]["optimizer"] == "adamw"  # what "auto" chose, so a resume rebuilds it

    trained = LibreYOLO26(str(last), size="n", device="cpu")
    assert trained.nb_classes == 2 and trained.names == {0: "a", 1: "b"}
    trained.model.load_state_dict(checkpoint["model"], strict=True)
    trained.predict(Image.new("RGB", (128, 96)), conf=0.0)

    resumed = trained.train(resume=True, epochs=2, workers=0, device="cpu")
    assert len(resumed["epoch_losses"]) == 1
    assert torch.load(last, map_location="cpu", weights_only=False)["epoch"] == 1


def _tiny_segment_dataset(root) -> str:
    rng = np.random.default_rng(0)
    for split in ("train", "val"):
        (root / "images" / split).mkdir(parents=True)
        (root / "labels" / split).mkdir(parents=True)
        for i in range(4):
            pixels = rng.integers(0, 255, (96, 128, 3), dtype=np.uint8)
            Image.fromarray(pixels).save(root / "images" / split / f"{i}.jpg")
            (root / "labels" / split / f"{i}.txt").write_text(
                f"{i % 2} 0.3 0.3 0.7 0.3 0.7 0.7 0.3 0.7\n1 0.1 0.1 0.25 0.1 0.25 0.3\n"
            )
    data = root / "data.yaml"
    data.write_text(f"path: {root.as_posix()}\ntrain: images/train\nval: images/val\nnames:\n  0: a\n  1: b\n")
    return str(data)


def test_train_segments_and_validates_with_the_official_batches(tmp_path, monkeypatch):
    from libreyolo.models.yolo26.validator import YOLO26SegValidator

    runs = []
    setup = YOLO26SegValidator._setup_dataloader
    monkeypatch.setattr(YOLO26SegValidator, "_setup_dataloader", lambda self: runs.append(self) or setup(self))
    torch.manual_seed(0)
    run = {"project": str(tmp_path / "runs"), "name": "seg", "workers": 0, "device": "cpu"}
    results = LibreYOLO26(size="n", task="segment", device="cpu").train(
        data=_tiny_segment_dataset(tmp_path / "data"), epochs=1, batch=2, imgsz=64, exist_ok=True, **run
    )
    assert np.isfinite(results["epoch_losses"][0])
    assert set(YOLO26SegLoss.TERMS) <= set(results["epoch_loss_items"][0])
    assert runs, "training validated with YOLO26SegValidator"
    last = tmp_path / "runs" / "seg" / "weights" / "last.pt"
    checkpoint = torch.load(last, map_location="cpu", weights_only=False)
    trained = LibreYOLO(str(last), device="cpu")
    assert trained.task == "segment" and checkpoint["task"] == "segment"
    trained.model.load_state_dict(checkpoint["model"], strict=True)
    trained.predict(Image.new("RGB", (128, 96)), conf=0.0)


@pytest.mark.parametrize(("clip", "expected"), [(0.0, -1.0), (0.5, -0.5)])
def test_a_step_clips_the_gradient_norm_unless_clipping_is_off(clip, expected):
    from libreyolo.models.yolo26.trainer import YOLO26Trainer

    trainer = YOLO26Trainer.__new__(YOLO26Trainer)
    trainer.model = torch.nn.Linear(1, 1, bias=False)
    torch.nn.init.zeros_(trainer.model.weight)
    trainer.config = YOLO26Config(clip_max_norm=clip)
    trainer.scaler, trainer.ema_model = None, None
    trainer.optimizer = torch.optim.SGD(trainer.model.parameters(), lr=1.0)
    trainer.model.weight.grad = torch.ones(1, 1)
    trainer._optimizer_step()
    assert trainer.model.weight.item() == pytest.approx(expected)
    assert trainer.model.weight.grad is None
