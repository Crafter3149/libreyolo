"""LibreYOLO26: YOLO26 detection, segmentation and classification wired into the LibreYOLO factory.

One family, the task selected by ``task`` (:data:`TASKS`). Every task runs
by default as the official predictor and validator run it, on their
Conv+BatchNorm-fused network; ``fuse=False`` runs the loaded network as it
is.

Detection and segmentation: an anchor-free detector with two head branches
and no distribution focal regression. The default is the one-to-many branch
with class-aware NMS at the official IoU (0.5 for ``predict()``, 0.7 for
``val()``). ``end2end=True`` selects the one-to-one branch, reduced by top-K
selection without NMS (the official ``predict(nms=False)``). ``train()``
trains both branches with the official YOLO26 loss, optimizer and schedule
(:mod:`.trainer`). ``export()`` writes that network to ONNX or TorchScript
(:mod:`.export`). Input: RGB 0-1, centered letterbox with gray (114) padding
and the official rounding; prediction pads only to the next multiple of 32,
validation gives each batch of images its own canvas
(:mod:`libreyolo.preprocess.yolo26`). Sizes: n / s / m / l / x, all at 640.

Classification: the head's softmax over the classes, as ``Results.probs``.
Input: RGB 0-1, the shorter side resized to the input size, center crop
(:class:`~libreyolo.preprocess.yolo26.CenterCrop`). Sizes: n / s / m / l / x,
all at 224. The options of the detection head (:data:`DETECTION_OPTIONS`)
do not apply and are refused.

LibreYOLO publishes no YOLO26 weights. Convert an official checkpoint with
``weights/convert_yolo26_weights.py`` and load the result by path.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from functools import partial
from itertools import chain
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional, Tuple

import torch
import torch.nn as nn
from PIL import Image

from ...data.imagenet import imagenet1k_names
from ...postprocess.yolo26 import PREDICT_IOU, PREDICT_MASKS, VAL_IOU, MaskRule, postprocess, probabilities
from ...preprocess.yolo26 import CLASSIFY_INPUT, Letterbox, preprocess_image, preprocess_numpy
from ...tasks import normalize_task, task_to_suffix
from ...training.callbacks import TrainCallbacks
from ...training.ddp_spawn import ddp_aware
from ...utils.image_loader import ImageInput, ImageLoader
from ...validation.preprocessors import YOLO26ValPreprocessor
from ..base import BaseModel
from .config import YOLO26Config
from .nn import HEADS, STRIDES, YOLO26_SIZES, LibreYOLO26Model, fused_network
from .validator import VALIDATORS, YOLO26Validator

_STEM_KEY = "backbone.stem.conv.weight"
_STAGE1_BLOCK_KEY_RE = re.compile(r"backbone\.stage1\.m\.\d+\.cv1\.conv\.weight")
_UNPUBLISHED_REASON = (
    "Convert an official yolo26 checkpoint with weights/convert_yolo26_weights.py "
    "and load the converted file by path."
)
_TRAIN_DEFAULTS = YOLO26Config()
_NECK_LAYERS = ("top_down_p3", "bottom_up_p4", "bottom_up_p5")


# Options of the two-branch detection head: the branch (``end2end``), the
# validator's per-batch canvases (``rect``) and the export's canvas policy
# (``canvas``). A task without that head takes none of them.
DETECTION_OPTIONS = ("end2end", "rect", "canvas")


def _letterboxed(model, image: ImageInput, *, input_size, color_format: str):
    """The image on the smallest stride-32 canvas holding it, and its :class:`Letterbox`."""
    return preprocess_image(image, input_size=input_size, color_format=color_format, stride=STRIDES[-1])


def _center_cropped(model, image: ImageInput, *, input_size, color_format: str):
    """The image through the model's classification eval transform; a crop has no placement."""
    img = ImageLoader.load(image, color_format=color_format)
    return model._get_eval_transform(input_size)(img).unsqueeze(0), img, img.size, None


def _center_crop_numpy(model) -> Callable:
    def crop(img_rgb_hwc, input_size):
        return model._get_eval_transform(input_size)(Image.fromarray(img_rgb_hwc)).numpy(), 1.0

    return crop


def _detections(
    output,
    *,
    placement,
    conf_thres: float,
    iou_thres: float,
    original_size: Tuple[int, int],
    max_det: int,
    end2end: bool,
    multi_label: bool = False,
    masks: MaskRule = PREDICT_MASKS,
    **_,
) -> Dict:
    if not isinstance(placement, Letterbox):
        raise TypeError(f"ratio must be the Letterbox the input was drawn with, got {type(placement).__name__}")
    return postprocess(
        output,
        conf_thres=conf_thres,
        iou_thres=iou_thres,
        letterbox=placement,
        original_size=original_size,
        max_det=max_det,
        end2end=end2end,
        multi_label=multi_label,
        masks=masks,
    )


def _probabilities(output, **_) -> Dict:
    return probabilities(output)


@dataclass(frozen=True)
class TaskInterface:
    """What the wrapper knows about one task of the family (:data:`TASKS`).

    Attributes:
        input_size: Side of the square input, at every size.
        nb_classes: Class count of the official checkpoints.
        class_key: State-dict tensor with one row per class.
        marker_keys: State-dict keys every checkpoint of the task holds, with
            ``class_key``. A checkpoint belongs to the task with the most
            keys among those it holds all of.
        preprocess: ``(model, image, input_size=, color_format=)`` to
            ``(tensor, image, (width, height), placement)``, the placement
            being what ``postprocess`` maps results back through.
        preprocess_numpy: ``(model)`` to the calibration preprocessing,
            ``(rgb hwc uint8, input_size)`` to ``(chw float32, ratio)``.
        postprocess: The network's eval output to the result dict of one
            image. It is called with the placement, the thresholds, the
            original size and the head options.
        detection: The task has the two-branch detection head, so
            :data:`DETECTION_OPTIONS` apply to it.
        predict_defaults: ``predict()`` arguments that default to the
            official predictor's value.
        eval_settings: The classification eval settings the model declares:
            its eval transform is built from them
            (``BaseModel._get_eval_transform``).
        official_names: The class names of the official checkpoints, when
            they are not the COCO names.
    """

    input_size: int
    nb_classes: int
    class_key: str
    marker_keys: Tuple[str, ...]
    preprocess: Callable[..., tuple]
    preprocess_numpy: Callable[..., tuple]
    postprocess: Callable[..., Dict]
    detection: bool = True
    predict_defaults: Mapping[str, Any] = field(default_factory=dict)
    eval_settings: Mapping[str, Any] = field(default_factory=dict)
    official_names: Optional[Callable[[], Dict[int, str]]] = None

    def holds(self, weights_dict: dict) -> bool:
        return all(key in weights_dict for key in (self.class_key, *self.marker_keys))


_BOX_OUTPUT_KEY = "head.one_to_one_box.0.2.weight"
_DETECTION = dict(
    input_size=640,
    nb_classes=80,
    class_key="head.one_to_one_cls.0.2.weight",
    preprocess=_letterboxed,
    preprocess_numpy=lambda model: preprocess_numpy,
    postprocess=_detections,
    predict_defaults={"iou": PREDICT_IOU},
)
TASKS: Dict[str, TaskInterface] = {
    "detect": TaskInterface(marker_keys=(_BOX_OUTPUT_KEY,), **_DETECTION),
    "segment": TaskInterface(marker_keys=(_BOX_OUTPUT_KEY, "head.proto.cv1.conv.weight"), **_DETECTION),
    "classify": TaskInterface(
        input_size=224,
        nb_classes=1000,
        class_key="head.linear.weight",
        marker_keys=("head.conv.conv.weight", "backbone.psa.cv1.conv.weight"),
        preprocess=_center_cropped,
        preprocess_numpy=_center_crop_numpy,
        postprocess=_probabilities,
        detection=False,
        eval_settings=asdict(CLASSIFY_INPUT),
        official_names=imagenet1k_names,
    ),
}
assert set(TASKS) == set(HEADS) == set(VALIDATORS)


def _weight_name(size: str, task: str) -> str:
    suffix = task_to_suffix(task)
    return f"LibreYOLO26{size}" + (f"-{suffix}" if suffix else "")


class LibreYOLO26(BaseModel):
    """YOLO26 detection, segmentation or classification model.

    Args:
        model_path: Path to a converted LibreYOLO26 checkpoint, a state dict,
            or None for a randomly initialized network.
        size: Model size ("n", "s", "m", "l", "x").
        nb_classes: Number of classes (default: that of the task's official
            checkpoints, 80 for detection and segmentation, 1000 for
            classification).
        device: Device for inference.
        end2end: Run the one-to-one branch with top-K selection and no NMS
            instead of the default one-to-many branch with NMS. Read at every
            ``predict()`` and ``val()``, so it can also be set on a loaded
            model. An option of the detection head: a classification model
            refuses it and reads ``None``.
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
        >>> classifier = LibreYOLO26("LibreYOLO26n-cls.pt", size="n", task="classify")
        >>> classifier("image.jpg").probs.top5
    """

    FAMILY = "yolo26"
    FILENAME_PREFIX = "LibreYOLO26"
    WEIGHT_EXT = ".pt"
    DEFAULT_TASK = "detect"
    INPUT_SIZES = dict.fromkeys(YOLO26_SIZES, TASKS[DEFAULT_TASK].input_size)
    TASK_INPUT_SIZES = {task: dict.fromkeys(YOLO26_SIZES, spec.input_size) for task, spec in TASKS.items()}
    SUPPORTED_TASKS = tuple(TASKS)
    TRAIN_CONFIG = YOLO26Config
    RESUME_RESTORES_TRAIN_ARGS = True
    val_preprocessor_class = YOLO26ValPreprocessor
    validator_class = YOLO26Validator
    # P5 maps are concatenated with upsampled ones: sides must be multiples of 32.
    IMGSZ_STRIDE = 32
    UNPUBLISHED_WEIGHTS = {_weight_name(size, task): _UNPUBLISHED_REASON for size in YOLO26_SIZES for task in TASKS}

    # =====================================================================
    # Registry classmethods
    # =====================================================================

    @classmethod
    def can_load(cls, weights_dict: dict) -> bool:
        return cls.detect_checkpoint_task(weights_dict) is not None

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
        task = cls.detect_checkpoint_task(weights_dict)
        return None if task is None else int(weights_dict[TASKS[task].class_key].shape[0])

    @classmethod
    def detect_checkpoint_task(cls, weights_dict: dict) -> Optional[str]:
        """The task whose head the tensors hold (:data:`TASKS`), or ``None`` for another family's."""
        held = [task for task, spec in TASKS.items() if spec.holds(weights_dict)]
        return max(held, key=lambda task: len(TASKS[task].marker_keys), default=None)

    @classmethod
    def default_checkpoint_names(cls, nc: int, task: Optional[str] = None) -> Optional[Dict[int, str]]:
        """The official class names of ``task`` for a checkpoint that carries none."""
        spec = TASKS.get(task)
        if spec is None or spec.official_names is None or nc != spec.nb_classes:
            return None
        return spec.official_names()

    def _validate_loaded_state_dict_for_task(self, state_dict: dict, checkpoint: dict | None = None) -> None:
        held = self.detect_checkpoint_task(state_dict)
        if held is not None and held != self.task:
            raise RuntimeError(
                f"This YOLO26 checkpoint holds a {held} head, but the model was initialized "
                f"for task='{self.task}'. Pass task='{held}' or load it with LibreYOLO(path)."
            )

    @property
    def _is_segmentation(self) -> bool:
        return self.task == "segment"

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
        nb_classes: Optional[int] = None,
        device: str = "auto",
        *,
        end2end: Optional[bool] = None,
        fuse: bool = True,
        **kwargs,
    ):
        if not isinstance(fuse, bool):
            raise TypeError(f"fuse must be True or False, got {fuse!r}")
        if nb_classes is None:
            # An unsupported task is refused by the base constructor.
            task = normalize_task(kwargs.get("task"), default=self.DEFAULT_TASK)
            nb_classes = TASKS.get(task, TASKS[self.DEFAULT_TASK]).nb_classes
        super().__init__(
            model_path=model_path,
            size=size,
            nb_classes=nb_classes,
            device=device,
            **kwargs,
        )
        spec = TASKS[self.task]
        for name, value in spec.eval_settings.items():
            setattr(self, name, value)
        self.validator_class = VALIDATORS[self.task]
        self.end2end = end2end
        self.fuse = fuse
        if isinstance(model_path, str):
            self._load_weights(model_path)

    def _detection_option(self, name: str, value, default):
        """The value of one of :data:`DETECTION_OPTIONS`: ``default`` when ``value`` is None.

        A task without the detection head has no such option: it refuses a
        value and reads ``None``.
        """
        if TASKS[self.task].detection:
            return default if value is None else value
        if value is not None:
            with_head = ", ".join(task for task, spec in TASKS.items() if spec.detection)
            raise ValueError(
                f"{name}={value!r}: {name} is an option of the YOLO26 detection head ({with_head}); "
                f"a {self.task} model has no such head. Leave {name} unset."
            )
        return None

    @property
    def end2end(self) -> Optional[bool]:
        return self._end2end

    @end2end.setter
    def end2end(self, value: Optional[bool]) -> None:
        if value is not None and not isinstance(value, bool):
            raise TypeError(f"end2end must be True or False, got {value!r}")
        self._end2end = self._detection_option("end2end", value, False)

    def _head_options(self) -> Dict[str, Any]:
        """The keyword arguments the task's head takes: the branch, for the two-branch heads."""
        return {"end2end": self.end2end} if TASKS[self.task].detection else {}

    def __call__(self, source=None, **kwargs):
        """Predict with the official predictor's defaults (NMS IoU 0.5 for the detection head) unless given."""
        for name, value in TASKS[self.task].predict_defaults.items():
            kwargs.setdefault(name, value)
        return super().__call__(source, **kwargs)

    def val(
        self,
        data: str | None = None,
        batch: int = 16,
        imgsz: int | tuple[int, int] | None = None,
        conf: float = 0.001,
        iou: float = VAL_IOU,
        *args,
        rect: Optional[bool] = None,
        **kwargs,
    ) -> Dict:
        """:meth:`BaseModel.val` with the official validator's defaults.

        Detection and segmentation: NMS IoU 0.7, and with ``rect`` (the
        default) the official batches: images sorted by aspect ratio, each
        batch on its own stride-aligned canvas
        (:class:`~.validator.YOLO26Validator`). ``rect=False`` puts every
        image on the ``imgsz`` square, in dataset order. A segment model is
        validated with :class:`~.validator.YOLO26SegValidator`: box and mask
        metrics, the masks as the official validator draws them.

        Classification: top-1 and top-5 accuracy over a folder-per-class
        split (:class:`~.validator.YOLO26ClassifyValidator`); ``rect`` does
        not apply and is refused.
        """
        if rect is not None and not isinstance(rect, bool):
            raise TypeError(f"rect must be True or False, got {rect!r}")
        rect = self._detection_option("rect", rect, True)
        validator = VALIDATORS[self.task]
        self.validator_class = validator if rect is None else partial(validator, rect=rect)
        return super().val(data, batch, imgsz, conf, iou, *args, **kwargs)

    def _init_model(self) -> nn.Module:
        return LibreYOLO26Model(size=self.size, nb_classes=self.nb_classes, task=self.task)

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
        backbone = network.backbone
        return {
            "backbone_stage2": backbone.stage2,
            "backbone_stage3": backbone.stage3,
            "backbone_psa": backbone.psa,
            # A network without a neck has none of these.
            **{f"neck_{name}": layer for name, layer in network.neck.named_children() if name in _NECK_LAYERS},
        }

    # =====================================================================
    # Inference pipeline
    # =====================================================================

    def _get_preprocess_numpy(self):
        return TASKS[self.task].preprocess_numpy(self)

    def _preprocess(
        self,
        image: ImageInput,
        color_format: str = "auto",
        input_size: Optional[int] = None,
    ) -> Tuple[torch.Tensor, Image.Image, Tuple[int, int], Optional[Letterbox]]:
        """The task's input: a letterbox onto the smallest stride-32 canvas
        holding the image, or the center crop of a classification model.

        The fourth value, which the predict paths hand back to
        :meth:`_postprocess` as ``ratio``, is the :class:`Letterbox` itself;
        a crop has none.
        """
        size = input_size if input_size is not None else self._get_input_size()
        return TASKS[self.task].preprocess(self, image, input_size=size, color_format=color_format)

    def _forward(self, input_tensor: torch.Tensor) -> Any:
        return self.inference_network()(input_tensor, **self._head_options())

    def _postprocess(
        self,
        output: Any,
        conf_thres: float,
        iou_thres: float,
        original_size: Tuple[int, int],
        max_det: int = 300,
        *,
        ratio: Optional[Letterbox],
        **options,
    ) -> Dict:
        """The task's result for one image.

        Detection and segmentation: detections in original-image pixels,
        with ``(N, H, W)`` bool masks on the original image for
        segmentation. ``ratio`` is the :class:`Letterbox` the input was drawn
        with: the predict paths hand back the one :meth:`_preprocess`
        returned, the validator the one of the image's batch. Two options:
        ``multi_label`` lets an anchor enter NMS once per class above
        ``conf_thres``, as the official validator does (the official
        predictor keeps one class per anchor); ``masks`` is the official
        predictor's mask rule unless the validator passes its own
        (:mod:`libreyolo.postprocess.yolo26`).

        Classification: ``{"probs": (nc,)}``, the head's softmax; the
        thresholds and ``ratio`` are not read.
        """
        return TASKS[self.task].postprocess(
            output,
            placement=ratio,
            conf_thres=conf_thres,
            iou_thres=iou_thres,
            original_size=original_size,
            max_det=max_det,
            **self._head_options(),
            **options,
        )

    # =====================================================================
    # Training
    # =====================================================================

    @ddp_aware()
    def train(
        self,
        data: str,
        *,
        epochs: int = _TRAIN_DEFAULTS.epochs,
        batch: int = _TRAIN_DEFAULTS.batch,
        imgsz: Optional[int] = None,
        lr0: float = _TRAIN_DEFAULTS.lr0,
        optimizer: str = _TRAIN_DEFAULTS.optimizer,
        device: str = "",
        workers: int = _TRAIN_DEFAULTS.workers,
        seed: int = _TRAIN_DEFAULTS.seed,
        project: str = _TRAIN_DEFAULTS.project,
        name: str = _TRAIN_DEFAULTS.name,
        exist_ok: bool = _TRAIN_DEFAULTS.exist_ok,
        pretrained: bool = True,
        resume: bool | str | Path = _TRAIN_DEFAULTS.resume,
        amp: bool = _TRAIN_DEFAULTS.amp,
        patience: int = _TRAIN_DEFAULTS.patience,
        allow_download_scripts: bool = False,
        callbacks: TrainCallbacks = None,
        loggers=None,
        **kwargs,
    ) -> dict:
        """Train the model's task (detection, segmentation or classification) on a dataset.

        Every task trains with the official YOLO26 step: its optimizer
        (``optimizer="auto"``: MuSGD for runs over 10000 nominal steps, else
        AdamW), warmup, per-epoch learning-rate decay, gradient accumulation
        to ``nbs=64``, gradient clipping and EMA. Further options are the
        :class:`~.config.YOLO26Config` fields (``lrf``, ``momentum``,
        ``weight_decay``, ``warmup_epochs``, ``warmup_bias_lr``,
        ``warmup_momentum``, ``cos_lr``, and per task the loss gains and
        augmentation strengths).

        Detection and segmentation train both head branches with the
        official YOLO26 loss of the task (segmentation: mask-aware
        assignment, instance mask and semantic terms), label assignment and
        progressive branch weighting. Images and augmentation come from
        LibreYOLO's YOLO9 pipeline.

        Classification trains with the cross-entropy of the batch, on
        LibreYOLO's folder-per-class pipeline at the official augmentation
        strengths (:class:`~.config.YOLO26ClassifyConfig`: ``scale``,
        ``flip_prob``, ``auto_augment``, ``erasing``; ``dropout`` for the
        head, ``cls_pw`` for class weights). The head is rebuilt for the
        dataset's classes.

        Args:
            data: Path to the dataset YAML; for classification the dataset
                root holding ``train/`` and ``val/`` with one folder per
                class, or a known dataset name.
            epochs: Number of epochs.
            batch: Global batch size.
            imgsz: Square training size, a multiple of 32 (default: the
                task's input size, 640 or 224).
            lr0: Initial learning rate (replaced by the ``auto`` choice).
            optimizer: ``auto``, ``MuSGD``, ``SGD``, ``AdamW``, ``Adam``,
                ``Adamax``, ``NAdam``, ``RAdam`` or ``RMSprop``.
            device: Device to train on ('' = auto-detect).
            workers: Number of dataloader workers.
            seed: Random seed.
            project: Root directory for training runs.
            name: Experiment name.
            exist_ok: Reuse an existing experiment directory.
            pretrained: ``False`` trains a freshly initialized network;
                otherwise training starts from the loaded weights.
            resume: ``True`` resumes the loaded training checkpoint, a path
                resumes that one, with its saved training arguments and run
                directory; explicit arguments override the saved ones.
            amp: Automatic mixed precision.
            patience: Epochs without improvement before stopping early.
            allow_download_scripts: Allow embedded Python in dataset YAML downloads.
            callbacks: Optional training callback or iterable of callbacks.
            loggers: Optional built-in experiment loggers.

        Returns:
            Training results dict with final_loss, best_mAP50, best_mAP50_95, etc.
            For classification ``best_mAP50`` is the best epoch's top-1
            accuracy and ``best_mAP50_95`` the score it was picked by, the
            mean of top-1 and top-5.
        """
        from .trainer import TRAINERS

        if not isinstance(pretrained, bool):
            raise TypeError(f"pretrained must be True or False, got {pretrained!r}")
        if seed >= 0:
            import random

            import numpy as np

            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            if str(device).lower() not in ("cpu", "mps") and torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
        resume_path = self._resume_checkpoint(resume) if resume else None
        trainer_class = TRAINERS[self.task]
        data = trainer_class.prepare_data(
            self,
            data,
            allow_download_scripts=allow_download_scripts,
            single_cls=bool(kwargs.get("single_cls", False)),
        )
        trainer = trainer_class(
            model=self.model,
            wrapper_model=self,
            size=self.size,
            num_classes=self.nb_classes,
            data=data,
            epochs=epochs,
            batch=batch,
            imgsz=TASKS[self.task].input_size if imgsz is None else imgsz,
            lr0=lr0,
            optimizer=optimizer.lower(),
            device=device if device else "auto",
            workers=workers,
            seed=seed,
            project=project,
            name=name,
            exist_ok=exist_ok,
            resume=bool(resume_path),
            amp=amp,
            patience=patience,
            allow_download_scripts=allow_download_scripts,
            callbacks=callbacks,
            loggers=loggers,
            **kwargs,
        )
        if resume_path:
            trainer.setup()
            trainer.resume(resume_path)
        results = trainer.train()
        best = results.get("best_checkpoint")
        if best and Path(best).exists():
            self._load_weights(best)
        return results

    # =====================================================================
    # Export
    # =====================================================================

    # Export options the exporter accepts for this family besides its own.
    EXPORT_OPTIONS = frozenset({"canvas"})

    def export(self, format: str = "onnx", *, canvas: Optional[str] = None, **kwargs) -> str:
        """Export to ONNX or TorchScript (:meth:`BaseModel.export` options).

        The graph is :meth:`inference_network` (the unfused network with
        ``fuse=False``); the backend that loads the file reads the task and
        the class names from its metadata (:mod:`.export`).

        Detection and segmentation: the graph holds the branch ``end2end``
        selects now and returns the decoded predictions, and for
        segmentation the prototypes; the backend runs this family's NMS or
        top-K selection, masks and letterbox restore, reading the branch,
        the canvas policy and the stride from the metadata.

        Classification: the graph returns the logits; the backend takes
        their softmax on the model's center crop, which it rebuilds from the
        eval settings in the metadata.

        Args:
            canvas: ``"fixed"`` (the default) letterboxes every image onto
                the ``imgsz`` square (a fixed-shape ONNX graph); ``"stride"``
                onto the smallest multiple of 32 holding the image, as
                ``predict()`` does (an ONNX graph with dynamic height and
                width). An option of the detection head: a classification
                model refuses it.
        """
        from .export import check_canvas

        canvas = self._detection_option("canvas", canvas, "fixed")
        options = {} if canvas is None else {"canvas": check_canvas(canvas)}
        return super().export(format=format, **options, **kwargs)


__all__ = ["LibreYOLO26"]
