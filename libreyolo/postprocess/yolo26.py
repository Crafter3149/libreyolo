"""YOLO26 postprocessing for either head branch.

The decoded output of both branches is ``(B, 4 + nc, A)``: xyxy boxes in
canvas pixels, then per-class sigmoid scores.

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
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Dict, Optional, Tuple

from ..utils.lazy import lazy_module

torch = lazy_module("torch")

# Most candidates handed to NMS, highest scores first.
NMS_PRE = 30000
# NMS IoU thresholds the official YOLO26 predictor and validator default to.
PREDICT_IOU = 0.5
VAL_IOU = 0.7


def _empty() -> Dict:
    return {"boxes": [], "scores": [], "classes": [], "num_detections": 0}


def _nms(boxes, scores, conf_thres: float, iou_thres: float, max_det: int, multi_label: bool):
    from torchvision.ops import batched_nms

    if multi_label:
        anchors, classes = (scores > conf_thres).nonzero(as_tuple=True)
        boxes, best = boxes[anchors], scores[anchors, classes]
    else:
        best, classes = scores.max(dim=1)
        keep = best > conf_thres
        boxes, best, classes = boxes[keep], best[keep], classes[keep]
    if len(best) == 0:
        return boxes, best, classes
    if len(best) > NMS_PRE:
        top = best.topk(NMS_PRE).indices
        boxes, best, classes = boxes[top], best[top], classes[top]
    # Class-aware NMS separates classes by offsetting their boxes, which needs
    # non-negative coordinates; IoU does not change under the shift.
    keep = batched_nms(boxes - boxes.min().clamp(max=0), best, classes, iou_thres)[:max_det]
    return boxes[keep], best[keep], classes[keep]


def _top_pairs(boxes, scores, conf_thres: float, max_det: int):
    num_classes = scores.shape[1]
    k = min(int(max_det), scores.numel())
    best, flat = scores.flatten().topk(k)
    keep = best > conf_thres
    best, flat = best[keep], flat[keep]
    return boxes[flat // num_classes], best, flat % num_classes


def postprocess(
    output,
    conf_thres: float = 0.25,
    iou_thres: float = 0.7,
    letterbox=None,
    original_size: Optional[Tuple[int, int]] = None,
    max_det: int = 300,
    end2end: bool = False,
    multi_label: bool = False,
) -> Dict:
    """Detections for the first image of a decoded YOLO26 output.

    Args:
        output: Eval output dict (its ``"predictions"``) or the bare
            ``(B, 4 + nc, A)`` predictions tensor.
        conf_thres: Keep detections scoring strictly above this.
        iou_thres: NMS IoU threshold (one-to-many branch only).
        letterbox: The :class:`~libreyolo.preprocess.yolo26.Letterbox` the
            input was drawn with; ``None`` keeps boxes in canvas pixels.
        original_size: Source image ``(width, height)`` to clip boxes to.
        max_det: Maximum number of detections.
        end2end: Whether ``output`` comes from the one-to-one branch.
        multi_label: One-to-many branch: let an anchor enter NMS once for
            every class above ``conf_thres``, not only for its best one.

    Returns:
        ``{"boxes", "scores", "classes", "num_detections"}`` in descending
        score order.
    """
    # Selection and restoring run in float32 after half-precision inference
    # too: in float16 they cost 0.012 to 0.015 mAP50-95 on coco128.
    predictions = (output["predictions"] if isinstance(output, Mapping) else output).float()
    if predictions.dim() == 3:
        predictions = predictions[0]
    boxes = predictions[:4].T
    scores = predictions[4:].T
    if boxes.shape[0] == 0 or max_det <= 0:
        return _empty()

    if end2end:
        boxes, scores, classes = _top_pairs(boxes, scores, conf_thres, max_det)
    else:
        boxes, scores, classes = _nms(boxes, scores, conf_thres, iou_thres, max_det, multi_label)
    if len(scores) == 0:
        return _empty()

    if letterbox is not None:
        boxes = letterbox.restore(boxes)
    if original_size is not None:
        width, height = original_size
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clamp(0, width)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clamp(0, height)

    return {
        "boxes": boxes.cpu(),
        "scores": scores.cpu(),
        "classes": classes.cpu(),
        "num_detections": len(scores),
    }


__all__ = ["NMS_PRE", "PREDICT_IOU", "VAL_IOU", "postprocess"]
