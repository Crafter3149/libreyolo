"""YOLO26 input preprocessing: what the official YOLO26 models run with.

Classification models take a center crop (:class:`CenterCrop`). Detection
and segmentation models take a letterbox. Two rules set it apart from the
shared helper in :mod:`.letterbox`, and each moves YOLO26 detections
measurably (``weights/parity_yolo26_predict.py``):

* the resized sides are rounded, not truncated: to the nearest pixel for
  prediction, up (``math.ceil``, capped at the input size) for validation,
  as the official predictor and validator do;
* the canvas is not always the full square: prediction uses the smallest
  multiple of the network stride that holds the resized image (a 1536x1194
  photo runs at 640x512), and validation gives every batch its own canvas
  (:func:`val_batches`).

The pad is split as in the shared ``center`` mode, the odd pixel going to the
bottom and right, and the resize is bilinear in both directions.

:class:`Letterbox` records one placement. Preprocessing draws the canvas from
it and postprocessing maps boxes back through the same object, so both
directions use the same numbers.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Optional, Sequence, Tuple

import cv2
import numpy as np

from ..postprocess.yolo9 import ImageSize, _input_size_hw
from ..utils.image_loader import ImageInput, ImageLoader
from . import as_batched_input

PAD_VALUE = 114
# The official validator pads each rect batch canvas by half a stride.
VAL_RECT_PAD = 0.5


@dataclass(frozen=True)
class Letterbox:
    """Where an aspect-preserving resize of an image sits on the network canvas.

    Attributes:
        original: ``(height, width)`` of the source image.
        resized: ``(height, width)`` of the resized image.
        canvas: ``(height, width)`` of the network input.
        pad: ``(top, left)`` offset of the resized image on the canvas.
    """

    original: Tuple[int, int]
    resized: Tuple[int, int]
    canvas: Tuple[int, int]
    pad: Tuple[int, int]

    @property
    def ratio(self) -> Tuple[float, float]:
        """``(height, width)`` scale from original to resized pixels, per side.

        Rounding the resized sides makes the two differ slightly.
        """
        return (self.resized[0] / self.original[0], self.resized[1] / self.original[1])

    @classmethod
    def fit(
        cls,
        height: int,
        width: int,
        size: ImageSize,
        *,
        stride: Optional[int] = None,
        canvas: Optional[Tuple[int, int]] = None,
        round_side: Callable[[float], int] = round,
    ) -> "Letterbox":
        """Place a ``height x width`` image in ``size``, keeping its aspect.

        Each resized side is ``round_side(side * min(size / original))``,
        kept within ``[1, size]``. The canvas is ``size``; with ``stride``,
        the smallest multiple of ``stride`` on each side that holds the
        resized image (``size`` itself being a multiple of ``stride``); with
        ``canvas``, that canvas, which must hold the resized image.
        """
        if height <= 0 or width <= 0:
            raise ValueError(f"image size must be positive, got {(height, width)}")
        if stride is not None and canvas is not None:
            raise ValueError("give stride or canvas, not both")
        size_h, size_w = _input_size_hw(size)
        scale = min(size_h / height, size_w / width)
        resized = (
            min(max(round_side(height * scale), 1), size_h),
            min(max(round_side(width * scale), 1), size_w),
        )
        if canvas is None:
            canvas = (size_h, size_w) if stride is None else tuple(math.ceil(side / stride) * stride for side in resized)
        elif canvas[0] < resized[0] or canvas[1] < resized[1]:
            raise ValueError(f"canvas {canvas} cannot hold the resized image {resized}")
        pad = ((canvas[0] - resized[0]) // 2, (canvas[1] - resized[1]) // 2)
        return cls((height, width), resized, (int(canvas[0]), int(canvas[1])), pad)

    def apply(self, image: np.ndarray, fill: int = PAD_VALUE) -> np.ndarray:
        """Resize an HWC uint8 image of the original size and pad it onto the canvas."""
        if image.shape[:2] != self.original:
            raise ValueError(f"image is {image.shape[:2]}, this placement is for {self.original}")
        height, width = self.resized
        if self.resized != self.original:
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

    def restore_masks(self, masks):
        """Map ``(N, H, W)`` masks from the canvas to float32 ``(N, h, w)`` on the original image.

        The span the resized image covers is cut out of each mask and resized
        bilinearly to the original size, as the official ``scale_masks`` does:
        on CUDA without autograd by the ATen kernel it calls directly, else by
        ``F.interpolate``. Values are fractions where the resize blends mask
        and background; a span already at the original size is returned as is.
        """
        import torch
        import torch.nn.functional as F

        (top, left), (height, width) = self.pad, self.resized
        span = masks[:, top : top + height, left : left + width].float()
        if (height, width) == self.original or len(span) == 0:
            return span.new_zeros((len(span), *self.original)) if len(span) == 0 else span
        if span.is_cuda and not torch.is_grad_enabled():
            return torch.ops.aten.upsample_bilinear2d(span[None], self.original, False)[0]
        return F.interpolate(span[None], self.original, mode="bilinear")[0]


def val_letterbox(height: int, width: int, imgsz: ImageSize, canvas: Optional[Tuple[int, int]] = None) -> Letterbox:
    """The official validator's placement of one image: each side resized to
    ``ceil(side * imgsz / longest side)``, capped at ``imgsz``, centered on
    ``canvas`` (default: the ``imgsz`` square)."""
    return Letterbox.fit(height, width, imgsz, canvas=canvas, round_side=math.ceil)


@dataclass(frozen=True)
class ValBatch:
    """One validation batch: the images it holds and the canvas they share.

    Attributes:
        indices: Dataset indices of the images, in batch order.
        letterboxes: Each image's placement on the batch canvas, in the same
            order. Drawing the batch and restoring its boxes read these.
    """

    indices: Tuple[int, ...]
    letterboxes: Tuple[Letterbox, ...]

    def __post_init__(self) -> None:
        if not self.indices or len(self.indices) != len(self.letterboxes):
            raise ValueError("a batch needs one placement per image and at least one image")
        if len({letterbox.canvas for letterbox in self.letterboxes}) != 1:
            raise ValueError("every image of a batch must be placed on the same canvas")

    @property
    def canvas(self) -> Tuple[int, int]:
        return self.letterboxes[0].canvas


def val_batches(
    sizes: Sequence[Tuple[int, int]],
    batch_size: int,
    imgsz: int,
    *,
    rect: bool = True,
    stride: int = 32,
    paths: Optional[Sequence[str]] = None,
) -> Tuple[ValBatch, ...]:
    """Batches of images with ``sizes`` (``(height, width)`` per dataset index)
    as the official YOLO26 validator forms them.

    With ``rect`` (the official ``val()`` default) the images are sorted by
    aspect ratio ``a = height / width`` and cut into batches in that order.
    The sort is numpy's default ``argsort``, which is not stable, over the
    images in the order the official dataset lists them: sorted by
    ``paths`` when given. Each side of a batch canvas is
    ``ceil(s * imgsz / stride + 0.5) * stride`` with ``s`` per side
    ``(max a, 1)`` when every image of the batch is wide (``a < 1``),
    ``(1, 1 / min a)`` when every image is tall (``a > 1``) and ``(1, 1)``
    otherwise. Without ``rect`` the images keep dataset order and every
    canvas is the ``imgsz`` square. Each image is placed by
    :func:`val_letterbox`.
    """
    if batch_size < 1:
        raise ValueError(f"batch_size must be at least 1, got {batch_size}")
    if not sizes:
        return ()
    order = list(range(len(sizes)))
    if rect:
        if paths is not None:
            order.sort(key=lambda index: paths[index])
        shapes = np.array([sizes[index] for index in order], dtype=np.float64)
        aspect = shapes[:, 0] / shapes[:, 1]
        by_aspect = aspect.argsort()
        order, aspect = [order[i] for i in by_aspect], aspect[by_aspect]
    batches = []
    for start in range(0, len(order), batch_size):
        members = order[start : start + batch_size]
        canvas = (imgsz, imgsz)
        if rect:
            low, high = aspect[start : start + batch_size].min(), aspect[start : start + batch_size].max()
            shape = [high, 1] if high < 1 else [1, 1 / low] if low > 1 else [1, 1]
            sides = np.ceil(np.array(shape) * imgsz / stride + VAL_RECT_PAD).astype(int) * stride
            canvas = (int(sides[0]), int(sides[1]))
        batches.append(
            ValBatch(tuple(members), tuple(val_letterbox(*sizes[index], imgsz, canvas) for index in members))
        )
    return tuple(batches)


@dataclass(frozen=True)
class CenterCrop:
    """The input of an official YOLO26 classification model, for prediction and validation alike.

    The shorter side is resized to the input size by Pillow's bilinear
    filter, which averages the source pixels it covers when it shrinks. The
    central square of that size is cut out and its pixels become RGB 0-1.
    The official transform ends in a normalization by ``norm_mean`` and
    ``norm_std``, which leave those values as they are.

    The attributes are the classification eval settings LibreYOLO's shared
    code reads from a model and builds the transform from
    (``BaseModel._get_eval_transform``): prediction, validation, training,
    export metadata and the exported backends all go through them.
    ``crop_pct`` is the input size over the resized shorter side.
    """

    crop_pct: float = 1.0
    interpolation: str = "bilinear"
    norm_mean: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    norm_std: Tuple[float, float, float] = (1.0, 1.0, 1.0)


CLASSIFY_INPUT = CenterCrop()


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


__all__ = [
    "CLASSIFY_INPUT",
    "CenterCrop",
    "Letterbox",
    "PAD_VALUE",
    "ValBatch",
    "preprocess_image",
    "preprocess_numpy",
    "val_batches",
    "val_letterbox",
]
