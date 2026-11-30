"""YOLO26 input preprocessing: the letterbox the official YOLO26 models run with.

Two rules set it apart from the shared helper in :mod:`.letterbox`, and each
moves YOLO26 detections measurably (``weights/parity_yolo26_predict.py``):

* the resized sides are rounded, not truncated: to the nearest pixel for
  prediction, up (``math.ceil``, capped at the input size) for validation,
  as the official predictor and validator do;
* for prediction the canvas is the smallest multiple of the network stride
  that holds the resized image (a 1536x1194 photo runs at 640x512), not the
  full square.

The pad is split as in the shared ``center`` mode, the odd pixel going to the
bottom and right, and the resize is bilinear in both directions.

:class:`Letterbox` records one placement. Preprocessing draws the canvas from
it and postprocessing maps boxes back through the same object, so both
directions use the same numbers.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Optional, Tuple

import cv2
import numpy as np

from ..postprocess.yolo9 import ImageSize, _input_size_hw
from ..utils.image_loader import ImageInput, ImageLoader
from . import as_batched_input

PAD_VALUE = 114


@dataclass(frozen=True)
class Letterbox:
    """Where an aspect-preserving resize of an image sits on the network canvas.

    Attributes:
        ratio: ``(height, width)`` scale from original to resized pixels, per
            side: the resized side over the original one. Rounding the
            resized sides makes the two differ slightly.
        resized: ``(height, width)`` of the resized image.
        canvas: ``(height, width)`` of the network input.
        pad: ``(top, left)`` offset of the resized image on the canvas.
    """

    ratio: Tuple[float, float]
    resized: Tuple[int, int]
    canvas: Tuple[int, int]
    pad: Tuple[int, int]

    @classmethod
    def fit(
        cls,
        height: int,
        width: int,
        size: ImageSize,
        *,
        stride: Optional[int] = None,
        round_side: Callable[[float], int] = round,
    ) -> "Letterbox":
        """Place a ``height x width`` image in ``size``, keeping its aspect.

        Each resized side is ``round_side(side * min(size / original))``,
        kept within ``[1, size]``. Without ``stride`` the canvas is ``size``.
        With it, the canvas is the smallest multiple of ``stride`` on each
        side that holds the resized image (``size`` itself being a multiple
        of ``stride``).
        """
        if height <= 0 or width <= 0:
            raise ValueError(f"image size must be positive, got {(height, width)}")
        size_h, size_w = _input_size_hw(size)
        scale = min(size_h / height, size_w / width)
        resized = (
            min(max(round_side(height * scale), 1), size_h),
            min(max(round_side(width * scale), 1), size_w),
        )
        if stride is None:
            canvas = (size_h, size_w)
        else:
            canvas = tuple(math.ceil(side / stride) * stride for side in resized)
        pad = ((canvas[0] - resized[0]) // 2, (canvas[1] - resized[1]) // 2)
        ratio = (resized[0] / height, resized[1] / width)
        return cls(ratio, resized, canvas, pad)

    def apply(self, image: np.ndarray, fill: int = PAD_VALUE) -> np.ndarray:
        """Resize an HWC uint8 image and pad it onto the canvas."""
        height, width = self.resized
        if image.shape[:2] != self.resized:
            image = cv2.resize(image, (width, height), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((*self.canvas, *image.shape[2:]), fill, dtype=np.uint8)
        top, left = self.pad
        canvas[top : top + height, left : left + width] = image
        return canvas

    def restore(self, boxes):
        """Map ``(..., 4)`` xyxy boxes from canvas pixels to original pixels."""
        (top, left), (ratio_h, ratio_w) = self.pad, self.ratio
        boxes = boxes.clone() if hasattr(boxes, "clone") else boxes.copy()
        boxes[..., [0, 2]] = (boxes[..., [0, 2]] - left) / ratio_w
        boxes[..., [1, 3]] = (boxes[..., [1, 3]] - top) / ratio_h
        return boxes


def _to_chw(canvas: np.ndarray) -> np.ndarray:
    return (np.ascontiguousarray(canvas, dtype=np.float32) / 255.0).transpose(2, 0, 1)


def preprocess_numpy(
    img_rgb_hwc: np.ndarray, input_size: ImageSize = 640
) -> Tuple[np.ndarray, float]:
    """Letterbox an RGB HWC uint8 image onto the full ``input_size`` canvas.

    Returns the CHW float32 RGB 0-1 array and the smaller per-side resize
    ratio. Fixed-shape consumers (calibration, exported graphs) use this
    square canvas.
    """
    letterbox = Letterbox.fit(*img_rgb_hwc.shape[:2], input_size)
    return _to_chw(letterbox.apply(img_rgb_hwc)), min(letterbox.ratio)


def preprocess_image(
    image: ImageInput,
    input_size: ImageSize = 640,
    color_format: str = "auto",
    stride: Optional[int] = None,
):
    """Load and letterbox one prediction image.

    Returns ``(tensor, original_image, original_size, letterbox)``, with
    ``original_size`` as ``(width, height)``.
    """
    img = ImageLoader.load(image, color_format=color_format)
    letterbox = Letterbox.fit(img.height, img.width, input_size, stride=stride)
    chw = _to_chw(letterbox.apply(np.asarray(img)))
    return as_batched_input(chw), img.copy(), img.size, letterbox


__all__ = ["Letterbox", "PAD_VALUE", "preprocess_image", "preprocess_numpy"]
