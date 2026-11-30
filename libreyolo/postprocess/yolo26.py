"""YOLO26 postprocessing: top-K over the one-to-one branch, no NMS.

The decoded YOLO26 output has the YOLOv9-E2E contract, ``(B, 4 + nc, A)``
xyxy boxes in input pixels followed by per-class sigmoid scores, so the family
uses that flat top-K selection unchanged. Selecting the K best
``(anchor, class)`` pairs directly equals first keeping the K anchors with the
best class score and then the K best pairs among them, up to ties.
"""

from .yolo9_e2e import postprocess

__all__ = ["postprocess"]
