"""LibreYOLO26: YOLO26 detection wired into the LibreYOLO factory.

Anchor-free detector with two head branches and no distribution focal
regression. By default it runs as the official predictor and validator do:
the one-to-many branch with class-aware NMS at their default IoU (0.5 for
``predict()``, 0.7 for ``val()``), on their Conv+BatchNorm-fused network.
``end2end=True`` selects the one-to-one branch, reduced by top-K selection
without NMS (the official ``predict(nms=False)``). ``fuse=False`` runs the
loaded network as it is. Inference only; ``train()`` and ``export()`` raise.

Input: RGB 0-1, centered letterbox with gray (114) padding and the official
rounding; prediction pads only to the next multiple of 32, validation gives
each batch of images its own canvas (:mod:`libreyolo.preprocess.yolo26`).
Sizes: n / s / m / l / x, all at 640.

LibreYOLO publishes no YOLO26 weights. Convert an official checkpoint with
``weights/convert_yolo26_weights.py`` and load the result by path.
"""

from __future__ import annotations

import re
from functools import partial
from itertools import chain
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
from PIL import Image

from ...postprocess.yolo26 import postprocess
from ...preprocess.yolo26 import Letterbox, preprocess_image, preprocess_numpy
from ...utils.image_loader import ImageInput
from ...validation.preprocessors import YOLO26ValPreprocessor
from ..base import BaseModel
from .nn import STRIDES, YOLO26_SIZES, LibreYOLO26Model, fused_network
from .validator import YOLO26Validator

_STEM_KEY = "backbone.stem.conv.weight"
_STAGE1_BLOCK_KEY_RE = re.compile(r"backbone\.stage1\.m\.\d+\.cv1\.conv\.weight")
_CLASS_OUTPUT_KEY = "head.one_to_one_cls.0.2.weight"
_UNPUBLISHED_REASON = (
    "Convert an official yolo26 checkpoint with weights/convert_yolo26_weights.py "
    "and load the converted file by path."
)
# NMS IoU thresholds the official YOLO26 predictor and validator default to.
PREDICT_IOU = 0.5
VAL_IOU = 0.7


class LibreYOLO26(BaseModel):
    """YOLO26 object detector.

    Args:
        model_path: Path to a converted LibreYOLO26 checkpoint, a state dict,
            or None for a randomly initialized network.
        size: Model size ("n", "s", "m", "l", "x").
        nb_classes: Number of classes (default: 80).
        device: Device for inference.
        end2end: Run the one-to-one branch with top-K selection and no NMS
            instead of the default one-to-many branch with NMS. Read at every
            ``predict()`` and ``val()``, so it can also be set on a loaded
            model.
        fuse: Run inference on the network the official predictor and
            validator run (see :meth:`inference_network`) rather than on
            ``self.model`` as loaded. Read at every ``predict()`` and
            ``val()``, like ``end2end``.

    ``self.model`` always holds the unfused network: checkpoints load into it
    strictly and :meth:`save` writes it.

    Example::

        >>> model = LibreYOLO26("LibreYOLO26n.pt", size="n")
        >>> results = model("image.jpg", conf=0.25)
        >>> nms_free = LibreYOLO26("LibreYOLO26n.pt", size="n", end2end=True)
        >>> unfused = LibreYOLO26("LibreYOLO26n.pt", size="n", fuse=False)
    """

    FAMILY = "yolo26"
    FILENAME_PREFIX = "LibreYOLO26"
    WEIGHT_EXT = ".pt"
    INPUT_SIZES = {size: 640 for size in YOLO26_SIZES}
    TASK_INPUT_SIZES = {"detect": INPUT_SIZES}
    SUPPORTED_TASKS = ("detect",)
    DEFAULT_TASK = "detect"
    TRAIN_CONFIG = None
    val_preprocessor_class = YOLO26ValPreprocessor
    validator_class = YOLO26Validator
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
        *,
        end2end: bool = False,
        fuse: bool = True,
        **kwargs,
    ):
        for name, value in (("end2end", end2end), ("fuse", fuse)):
            if not isinstance(value, bool):
                raise TypeError(f"{name} must be True or False, got {value!r}")
        super().__init__(
            model_path=model_path,
            size=size,
            nb_classes=nb_classes,
            device=device,
            **kwargs,
        )
        self.end2end = end2end
        self.fuse = fuse
        if isinstance(model_path, str):
            self._load_weights(model_path)

    def __call__(self, source=None, **kwargs):
        """Predict with the official predictor's NMS IoU (0.5) unless ``iou`` is given."""
        kwargs.setdefault("iou", PREDICT_IOU)
        return super().__call__(source, **kwargs)

    def val(
        self,
        data: str | None = None,
        batch: int = 16,
        imgsz: int | tuple[int, int] | None = None,
        conf: float = 0.001,
        iou: float = VAL_IOU,
        *args,
        rect: bool = True,
        **kwargs,
    ) -> Dict:
        """:meth:`BaseModel.val` with the official validator's defaults.

        NMS IoU 0.7, and with ``rect`` the official batches: images sorted by
        aspect ratio, each batch on its own stride-aligned canvas
        (:class:`~.validator.YOLO26Validator`). ``rect=False`` puts every
        image on the ``imgsz`` square, in dataset order.
        """
        if not isinstance(rect, bool):
            raise TypeError(f"rect must be True or False, got {rect!r}")
        self.validator_class = partial(YOLO26Validator, rect=rect)
        return super().val(data, batch, imgsz, conf, iou, *args, **kwargs)

    def _init_model(self) -> nn.Module:
        return LibreYOLO26Model(size=self.size, nb_classes=self.nb_classes)

    # The fused network and the state of self.model it was built from.
    _fused: Optional[Tuple[tuple, LibreYOLO26Model]] = None

    def inference_network(self) -> nn.Module:
        """The network ``predict()`` and ``val()`` run.

        With ``fuse`` (the default) it is :func:`~.nn.fused_network` of
        ``self.model``: a separate network with every Conv+BatchNorm folded
        on ``self.model``'s device and laid out as the official predictor and
        validator do, so its outputs equal theirs. It is built when inference
        first needs it and again whenever a parameter or buffer of
        ``self.model`` changes (loading weights, moving devices, editing
        tensors in place). Without ``fuse``, or while ``self.model`` is in
        training mode, it is ``self.model`` itself.
        """
        if not self.fuse or self.model.training:
            return self.model
        tensors = chain(self.model.parameters(), self.model.buffers())
        state = (self.model, tuple((t.device, t.data_ptr(), t._version) for t in tensors))
        if self._fused is None or self._fused[0] != state:
            self._fused = None  # release the stale copy before building the new one
            self._fused = (state, fused_network(self.model))
        return self._fused[1]

    def _get_available_layers(self) -> Dict[str, nn.Module]:
        # Hooks on these layers see the forward that inference runs.
        network = self.inference_network()
        backbone, neck = network.backbone, network.neck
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
        return preprocess_numpy

    def _preprocess(
        self,
        image: ImageInput,
        color_format: str = "auto",
        input_size: Optional[int] = None,
    ) -> Tuple[torch.Tensor, Image.Image, Tuple[int, int], Letterbox]:
        """Letterbox onto the smallest stride-32 canvas holding the image.

        The fourth value, which the predict paths hand back to
        :meth:`_postprocess` as ``ratio``, is the :class:`Letterbox` itself.
        """
        size = input_size if input_size is not None else self._get_input_size()
        return preprocess_image(
            image, input_size=size, color_format=color_format, stride=STRIDES[-1]
        )

    def _forward(self, input_tensor: torch.Tensor) -> Any:
        return self.inference_network()(input_tensor, end2end=self.end2end)

    def _postprocess(
        self,
        output: Any,
        conf_thres: float,
        iou_thres: float,
        original_size: Tuple[int, int],
        max_det: int = 300,
        *,
        ratio: Letterbox,
        multi_label: bool = False,
        **kwargs,
    ) -> Dict:
        """Detections in original-image pixels.

        ``ratio`` is the :class:`Letterbox` the input was drawn with: the
        predict paths hand back the one :meth:`_preprocess` returned, the
        validator the one of the image's batch. ``multi_label`` lets an
        anchor enter NMS once per class above ``conf_thres``, as the official
        validator does; the official predictor keeps one class per anchor.
        """
        if not isinstance(ratio, Letterbox):
            raise TypeError(f"ratio must be the Letterbox the input was drawn with, got {type(ratio).__name__}")
        return postprocess(
            output,
            conf_thres=conf_thres,
            iou_thres=iou_thres,
            letterbox=ratio,
            original_size=original_size,
            max_det=max_det,
            end2end=self.end2end,
            multi_label=multi_label,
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
