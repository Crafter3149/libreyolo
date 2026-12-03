"""YOLO26 postprocessing: detections of either head branch, with masks for
segmentation, and the probabilities of a classification model.

A classification output needs no selection: :func:`probabilities` hands on
the softmax the network computed.

Detection and segmentation:

The decoded output of both branches is ``(B, 4 + nc + E, A)``: xyxy boxes in
canvas pixels, per-class sigmoid scores, then ``E`` extra channels: none for
detection, the ``NUM_MASKS`` mask coefficients for segmentation, whose
output also carries the ``(B, NUM_MASKS, H / 4, W / 4)`` prototypes.

* One-to-many branch (``end2end=False``, the default): each anchor keeps its
  best class (every class with ``multi_label``) scoring above ``conf_thres``,
  the candidates go through class-aware NMS at ``iou_thres``, and the
  ``max_det`` best survivors are kept. The official YOLO26 predictor runs
  this with one class per anchor, the official validator with every class.
* One-to-one branch (``end2end=True``): the ``max_det`` best
  ``(anchor, class)`` pairs scoring above ``conf_thres``, no NMS. Selecting
  the K best pairs directly equals first keeping the K anchors with the best
  class score and then the K best pairs among them, up to ties.

Boxes are mapped back to the original image through the preprocessing's
:class:`~libreyolo.preprocess.yolo26.Letterbox` and clipped to it.

Masks follow the official segmentation predictor and validator: each kept
detection's coefficients weight the prototypes, the sum is bilinearly
upsampled to the canvas, and its positive pixels inside the detection's
canvas box form the canvas mask (:func:`canvas_masks`). The span of the
canvas the image was drawn on is then resized to the original image through
the same ``Letterbox`` and binarized by a :class:`MaskRule`:
:data:`PREDICT_MASKS` or :data:`VAL_MASKS`.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Callable, Dict, Optional, Tuple

from ..utils.lazy import lazy_module

torch = lazy_module("torch")

# Most candidates handed to NMS, highest scores first.
NMS_PRE = 30000
# NMS IoU thresholds the official YOLO26 predictor and validator default to.
PREDICT_IOU = 0.5
VAL_IOU = 0.7
# Float pixels of one chunk of mask intermediates; bounds memory, not results.
MASK_CHUNK_PIXELS = 16_000_000


@dataclass(frozen=True)
class MaskRule:
    """How the canvas masks of a consumer's detections become original-image masks.

    Attributes:
        drop_empty: Drop the detections whose canvas mask has no pixel.
        binarize: Maps the resized canvas mask values (0 to 1) to mask pixels.
    """

    drop_empty: bool
    binarize: Callable


# The official predictor keeps only detections with a mask; the masks it
# draws on the original image are the resized canvas masks above one half.
PREDICT_MASKS = MaskRule(drop_empty=True, binarize=lambda values: values > 0.5)
# The official validator keeps every detection and casts the resized values
# to uint8, which keeps the pixels whose value reaches 1.
VAL_MASKS = MaskRule(drop_empty=False, binarize=lambda values: values >= 1.0)


def _empty(masks_shape: Optional[Tuple[int, int]] = None) -> Dict:
    out = {"boxes": [], "scores": [], "classes": [], "num_detections": 0}
    if masks_shape is not None:
        out["masks"] = torch.zeros((0, *masks_shape), dtype=torch.bool)
    return out


def _nms(boxes, scores, conf_thres: float, iou_thres: float, max_det: int, multi_label: bool):
    """``(anchors, scores, classes)`` of the kept detections, best first."""
    from torchvision.ops import batched_nms

    if multi_label:
        anchors, classes = (scores > conf_thres).nonzero(as_tuple=True)
        best = scores[anchors, classes]
    else:
        best, classes = scores.max(dim=1)
        anchors = (best > conf_thres).nonzero(as_tuple=True)[0]
        best, classes = best[anchors], classes[anchors]
    if len(best) == 0:
        return anchors, best, classes
    if len(best) > NMS_PRE:
        top = best.topk(NMS_PRE).indices
        anchors, best, classes = anchors[top], best[top], classes[top]
    candidates = boxes[anchors]
    # Class-aware NMS separates classes by offsetting their boxes, which needs
    # non-negative coordinates; IoU does not change under the shift.
    keep = batched_nms(candidates - candidates.min().clamp(max=0), best, classes, iou_thres)[:max_det]
    return anchors[keep], best[keep], classes[keep]


def _top_pairs(scores, conf_thres: float, max_det: int):
    """``(anchors, scores, classes)`` of the best ``(anchor, class)`` pairs, best first."""
    num_classes = scores.shape[1]
    k = min(int(max_det), scores.numel())
    best, flat = scores.flatten().topk(k)
    keep = best > conf_thres
    best, flat = best[keep], flat[keep]
    return flat // num_classes, best, flat % num_classes


def crop_masks(masks, boxes):
    """Zero, in place, the pixels of ``(N, H, W)`` masks outside their xyxy boxes:
    a pixel stays when its column ``c`` has ``x1 <= c < x2`` and its row
    ``r`` has ``y1 <= r < y2``. Training crops the same way (:mod:`libreyolo.models.yolo26.loss`)."""
    _, height, width = masks.shape
    x1, y1, x2, y2 = torch.chunk(boxes[:, :, None].to(masks.device), 4, 1)
    columns = torch.arange(width, device=masks.device, dtype=x1.dtype)[None, None, :]
    rows = torch.arange(height, device=masks.device, dtype=x1.dtype)[None, :, None]
    masks *= (columns >= x1) * (columns < x2)
    masks *= (rows >= y1) * (rows < y2)
    return masks


def canvas_masks(protos, coefficients, boxes):
    """``(N, 4 Hp, 4 Wp)`` uint8 masks on the canvas of ``(NUM_MASKS, Hp, Wp)`` prototypes.

    Each row of ``(N, NUM_MASKS)`` coefficients weights the prototypes; the
    sum is upsampled bilinearly to the canvas, and its positive pixels inside
    the row's ``(N, 4)`` canvas box are 1.
    """
    import torch.nn.functional as F

    channels, height, width = protos.shape
    canvas = (4 * height, 4 * width)
    masks = torch.empty((len(coefficients), *canvas), dtype=torch.uint8, device=protos.device)
    if len(coefficients) == 0:
        return masks
    logits = (coefficients.float() @ protos.float().view(channels, -1)).view(-1, height, width)
    step = max(1, MASK_CHUNK_PIXELS // (canvas[0] * canvas[1]))
    for start in range(0, len(logits), step):
        upsampled = F.interpolate(logits[None, start : start + step], canvas, mode="bilinear")[0]
        torch.gt(upsampled, 0, out=masks[start : start + step])
    return crop_masks(masks, boxes)


def _original_masks(masks, letterbox, rule: MaskRule):
    """``(N, H, W)`` bool masks on the original image of ``letterbox``."""
    height, width = letterbox.original
    out = torch.empty((len(masks), height, width), dtype=torch.bool, device=masks.device)
    step = max(1, MASK_CHUNK_PIXELS // (height * width))
    for start in range(0, len(masks), step):
        out[start : start + step] = rule.binarize(letterbox.restore_masks(masks[start : start + step]))
    return out


def postprocess(
    output,
    conf_thres: float = 0.25,
    iou_thres: float = 0.7,
    letterbox=None,
    original_size: Optional[Tuple[int, int]] = None,
    max_det: int = 300,
    end2end: bool = False,
    multi_label: bool = False,
    masks: MaskRule = PREDICT_MASKS,
) -> Dict:
    """Detections for the first image of a decoded YOLO26 output.

    Args:
        output: Eval output dict (its ``"predictions"``, and ``"protos"`` for
            segmentation) or the bare ``(B, 4 + nc, A)`` detection
            predictions tensor.
        conf_thres: Keep detections scoring strictly above this.
        iou_thres: NMS IoU threshold (one-to-many branch only).
        letterbox: The :class:`~libreyolo.preprocess.yolo26.Letterbox` the
            input was drawn with; ``None`` keeps boxes and masks on the canvas.
        original_size: Source image ``(width, height)`` to clip boxes to.
        max_det: Maximum number of detections.
        end2end: Whether ``output`` comes from the one-to-one branch.
        multi_label: One-to-many branch: let an anchor enter NMS once for
            every class above ``conf_thres``, not only for its best one.
        masks: Segmentation only: how canvas masks become the returned masks.

    Returns:
        ``{"boxes", "scores", "classes", "num_detections"}`` in descending
        score order, plus for segmentation ``"masks"``: ``(N, H, W)`` bool
        on the original image (on the canvas without ``letterbox``).
    """
    # Selection and restoring run in float32 after half-precision inference
    # too: in float16 they cost 0.012 to 0.015 mAP50-95 on coco128.
    is_mapping = isinstance(output, Mapping)
    predictions = (output["predictions"] if is_mapping else output).float()
    protos = output.get("protos") if is_mapping else None
    if predictions.dim() == 3:
        predictions = predictions[0]
    num_masks = 0
    masks_shape = None
    if protos is not None:
        protos = protos[0] if protos.dim() == 4 else protos
        num_masks = protos.shape[0]
        masks_shape = letterbox.original if letterbox is not None else (4 * protos.shape[1], 4 * protos.shape[2])
    boxes = predictions[:4].T
    scores = predictions[4 : predictions.shape[0] - num_masks].T
    if boxes.shape[0] == 0 or max_det <= 0:
        return _empty(masks_shape)

    if end2end:
        anchors, scores, classes = _top_pairs(scores, conf_thres, max_det)
    else:
        anchors, scores, classes = _nms(boxes, scores, conf_thres, iou_thres, max_det, multi_label)
    boxes = boxes[anchors]
    drawn = None
    if protos is not None:
        coefficients = predictions[predictions.shape[0] - num_masks :, anchors].T.contiguous()
        drawn = canvas_masks(protos, coefficients, boxes)
        if masks.drop_empty:
            keep = drawn.flatten(1).amax(1) > 0
            boxes, scores, classes, drawn = boxes[keep], scores[keep], classes[keep], drawn[keep]
    if len(scores) == 0:
        return _empty(masks_shape)

    if letterbox is not None:
        boxes = letterbox.restore(boxes)
    if original_size is not None:
        width, height = original_size
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clamp(0, width)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clamp(0, height)

    result = {
        "boxes": boxes.cpu(),
        "scores": scores.cpu(),
        "classes": classes.cpu(),
        "num_detections": len(scores),
    }
    if drawn is not None:
        result["masks"] = (drawn.bool() if letterbox is None else _original_masks(drawn, letterbox, masks)).cpu()
    return result


def probabilities(output) -> Dict:
    """The class probabilities of the first image of a classification output.

    Args:
        output: Eval output dict of the classification network; its
            ``"probs"`` is the ``(B, nc)`` softmax the head computed.

    Returns:
        ``{"probs": (nc,) float32}``, on the device of the output.
    """
    return {"probs": output["probs"][0].float()}


__all__ = [
    "MASK_CHUNK_PIXELS",
    "MaskRule",
    "NMS_PRE",
    "PREDICT_IOU",
    "PREDICT_MASKS",
    "VAL_IOU",
    "VAL_MASKS",
    "canvas_masks",
    "crop_masks",
    "postprocess",
    "probabilities",
]
