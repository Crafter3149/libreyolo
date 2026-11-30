"""LibreYOLO26: YOLO26 detection wired into the LibreYOLO factory.

NMS-free, anchor-free detector: the one-to-one head branch is decoded and
reduced by top-K selection (no NMS, no distribution focal regression).
Inference only; ``train()`` and ``export()`` raise.

Color space: RGB 0-1, centered letterbox with gray (114) padding, as the
official models are evaluated. Sizes: n / s / m / l / x, all at 640.

LibreYOLO publishes no YOLO26 weights. Convert an official checkpoint with
``weights/convert_yolo26_weights.py`` and load the result by path.
"""

from __future__ import annotations

import re
from functools import partial
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
from PIL import Image

from ...postprocess.yolo26 import postprocess
from ...preprocess.letterbox import LETTERBOX_CENTER
from ...preprocess.yolo9 import preprocess_image, preprocess_numpy
from ...utils.image_loader import ImageInput
from ...validation.preprocessors import YOLO26ValPreprocessor
from ..base import BaseModel
from .nn import YOLO26_SIZES, LibreYOLO26Model

_STEM_KEY = "backbone.stem.conv.weight"
_STAGE1_BLOCK_KEY_RE = re.compile(r"backbone\.stage1\.m\.\d+\.cv1\.conv\.weight")
_CLASS_OUTPUT_KEY = "head.one_to_one_cls.0.2.weight"
_UNPUBLISHED_REASON = (
    "Convert an official yolo26 checkpoint with weights/convert_yolo26_weights.py "
    "and load the converted file by path."
)


class LibreYOLO26(BaseModel):
    """YOLO26 object detector (NMS-free one-to-one head).

    Args:
        model_path: Path to a converted LibreYOLO26 checkpoint, a state dict,
            or None for a randomly initialized network.
        size: Model size ("n", "s", "m", "l", "x").
        nb_classes: Number of classes (default: 80).
        device: Device for inference.

    Example::

        >>> model = LibreYOLO26("LibreYOLO26n.pt", size="n")
        >>> results = model("image.jpg", conf=0.25)
    """

    FAMILY = "yolo26"
    FILENAME_PREFIX = "LibreYOLO26"
    INPUT_SIZES = {size: 640 for size in YOLO26_SIZES}
    SUPPORTED_TASKS = ("detect",)
    DEFAULT_TASK = "detect"
    TRAIN_CONFIG = None
    val_preprocessor_class = YOLO26ValPreprocessor
    # P5 maps are concatenated with upsampled ones: sides must be multiples of 32.
    IMGSZ_STRIDE = 32
    UNPUBLISHED_WEIGHTS = {f"LibreYOLO26{size}": _UNPUBLISHED_REASON for size in YOLO26_SIZES}

    # =====================================================================
    # Registry classmethods
    # =====================================================================

    @classmethod
    def can_load(cls, weights_dict: dict) -> bool:
        return _CLASS_OUTPUT_KEY in weights_dict and any(
            isinstance(k, str) and k.startswith("head.one_to_one_box.") for k in weights_dict
        )

    @classmethod
    def detect_size(cls, weights_dict: dict) -> Optional[str]:
        """Match the stem width and the shallow-stage repeat count against the size table."""
        stem = weights_dict.get(_STEM_KEY)
        if stem is None:
            return None
        width = int(stem.shape[0])
        repeats = sum(1 for k in weights_dict if isinstance(k, str) and _STAGE1_BLOCK_KEY_RE.fullmatch(k))
        for size, spec in YOLO26_SIZES.items():
            if spec.channels(64) == width and spec.repeats(2) == repeats:
                return size
        return None

    @classmethod
    def detect_nb_classes(cls, weights_dict: dict) -> Optional[int]:
        tensor = weights_dict.get(_CLASS_OUTPUT_KEY)
        return None if tensor is None else int(tensor.shape[0])

    @classmethod
    def convert_upstream_state_dict(cls, state_dict: dict) -> Optional[dict]:
        """Rename an official YOLO26 state dict; pass native-keyed dicts through."""
        from .convert import convert_upstream, is_upstream_state_dict

        if is_upstream_state_dict(state_dict):
            return convert_upstream(state_dict)
        return dict(state_dict) if cls.can_load(state_dict) else None

    # =====================================================================
    # Model lifecycle
    # =====================================================================

    def __init__(
        self,
        model_path=None,
        size: str = "n",
        nb_classes: int = 80,
        device: str = "auto",
        **kwargs,
    ):
        super().__init__(
            model_path=model_path,
            size=size,
            nb_classes=nb_classes,
            device=device,
            **kwargs,
        )
        if isinstance(model_path, str):
            self._load_weights(model_path)

    def _init_model(self) -> nn.Module:
        return LibreYOLO26Model(size=self.size, nb_classes=self.nb_classes)

    def _get_available_layers(self) -> Dict[str, nn.Module]:
        backbone, neck = self.model.backbone, self.model.neck
        return {
            "backbone_stage2": backbone.stage2,
            "backbone_stage3": backbone.stage3,
            "backbone_psa": backbone.psa,
            "neck_top_down_p3": neck.top_down_p3,
            "neck_bottom_up_p4": neck.bottom_up_p4,
            "neck_bottom_up_p5": neck.bottom_up_p5,
        }

    # =====================================================================
    # Inference pipeline
    # =====================================================================

    @staticmethod
    def _get_preprocess_numpy():
        return partial(preprocess_numpy, letterbox_pad=LETTERBOX_CENTER)

    def _preprocess(
        self,
        image: ImageInput,
        color_format: str = "auto",
        input_size: Optional[int] = None,
    ) -> Tuple[torch.Tensor, Image.Image, Tuple[int, int], float]:
        size = input_size if input_size is not None else self._get_input_size()
        tensor, img, original_size = preprocess_image(
            image,
            input_size=size,
            color_format=color_format,
            letterbox_pad=LETTERBOX_CENTER,
        )
        return tensor, img, original_size, 1.0

    def _forward(self, input_tensor: torch.Tensor) -> Any:
        return self.model(input_tensor)

    def _postprocess(
        self,
        output: Any,
        conf_thres: float,
        iou_thres: float,
        original_size: Tuple[int, int],
        max_det: int = 300,
        **kwargs,
    ) -> Dict:
        return postprocess(
            output,
            conf_thres=conf_thres,
            iou_thres=iou_thres,
            input_size=kwargs.get("input_size", self._get_input_size()),
            original_size=original_size,
            max_det=max_det,
            letterbox=kwargs.get("letterbox", True),
            letterbox_pad=LETTERBOX_CENTER,
        )

    # =====================================================================
    # Unsupported workflows
    # =====================================================================

    def train(self, *args, **kwargs):
        raise NotImplementedError(
            "YOLO26 is inference-only in LibreYOLO: its loss, label assignment "
            "and trainer are not implemented yet."
        )

    def export(self, format: str = "onnx", **kwargs) -> str:
        raise NotImplementedError(
            "YOLO26 export is not supported yet: exported runtimes have no "
            "YOLO26 preprocessing or NMS-free postprocessing wired and no "
            "export parity has been measured."
        )


__all__ = ["LibreYOLO26"]
