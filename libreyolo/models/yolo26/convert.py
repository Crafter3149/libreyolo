"""Official YOLO26 state-dict key mapping.

The official checkpoints index their layers ``model.<i>.``; the native port
names them. Each official layer maps to one native module whose inner
parameter names are the official ones, so conversion is a prefix table plus
a cast to float32: no tensor is reshaped, split or merged. A segmentation
checkpoint is a detection one plus the mask-coefficient towers and the
prototype module of the head. A classification checkpoint has the same
layers 0 to 8, then C2PSA as layer 9 (no SPPF) and the head as layer 10, so
it has a table of its own (:data:`LAYOUTS`).

Shared by the runtime auto-converter (``LibreYOLO26.convert_upstream_state_dict``)
and ``weights/convert_yolo26_weights.py``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Optional

import torch

# Official layer prefix -> native module prefix, for the layers every task has.
_STAGES: Dict[str, str] = {
    "model.0.": "backbone.stem.",
    "model.1.": "backbone.down1.",
    "model.2.": "backbone.stage1.",
    "model.3.": "backbone.down2.",
    "model.4.": "backbone.stage2.",
    "model.5.": "backbone.down3.",
    "model.6.": "backbone.stage3.",
    "model.7.": "backbone.down4.",
    "model.8.": "backbone.stage4.",
}

# Detection and segmentation. Layers 11, 12, 14, 15, 18 and 21 (upsampling
# and concatenation) carry no parameters.
UPSTREAM_PREFIXES: Dict[str, str] = {
    **_STAGES,
    "model.9.": "backbone.sppf.",
    "model.10.": "backbone.psa.",
    "model.13.": "neck.top_down_p4.",
    "model.16.": "neck.top_down_p3.",
    "model.17.": "neck.down_p3.",
    "model.19.": "neck.bottom_up_p4.",
    "model.20.": "neck.down_p4.",
    "model.22.": "neck.bottom_up_p5.",
    "model.23.cv2.": "head.one_to_many_box.",
    "model.23.cv3.": "head.one_to_many_cls.",
    "model.23.one2one_cv2.": "head.one_to_one_box.",
    "model.23.one2one_cv3.": "head.one_to_one_cls.",
    # Segmentation only.
    "model.23.cv4.": "head.one_to_many_mask.",
    "model.23.one2one_cv4.": "head.one_to_one_mask.",
    "model.23.proto.": "head.proto.",
}

# Classification: C2PSA follows the last stage directly, then the head.
CLASSIFY_PREFIXES: Dict[str, str] = {
    **_STAGES,
    "model.9.": "backbone.psa.",
    "model.10.": "head.",
}

_BOX_OUTPUT_KEY = "model.23.one2one_cv2.0.2.weight"
_PROTO_PREFIX = "model.23.proto."
_CLASSIFY_OUTPUT_KEY = "model.10.linear.weight"
_CLASSIFY_CONV_KEY = "model.10.conv.conv.weight"


def _four_box_distances(state_dict: dict) -> bool:
    # No distribution bins: YOLOv10-style checkpoints share the ``one2one_cv2``
    # naming but regress 64 bins per box.
    box = state_dict.get(_BOX_OUTPUT_KEY)
    return isinstance(box, torch.Tensor) and box.ndim == 4 and box.shape[0] == 4


def _linear_over_head_convolution(state_dict: dict) -> bool:
    linear, conv = state_dict.get(_CLASSIFY_OUTPUT_KEY), state_dict.get(_CLASSIFY_CONV_KEY)
    return (
        isinstance(linear, torch.Tensor)
        and isinstance(conv, torch.Tensor)
        and linear.ndim == 2
        and conv.ndim == 4
        and linear.shape[1] == conv.shape[0]
    )


@dataclass(frozen=True)
class Layout:
    """The official state-dict layout of one task.

    Attributes:
        prefixes: Official layer prefix -> native module prefix.
        has_output: Whether a state dict holds the output layer of the
            task's official head.
    """

    prefixes: Dict[str, str]
    has_output: Callable[[dict], bool]


LAYOUTS: Dict[str, Layout] = {
    "detect": Layout(UPSTREAM_PREFIXES, _four_box_distances),
    "segment": Layout(UPSTREAM_PREFIXES, _four_box_distances),
    "classify": Layout(CLASSIFY_PREFIXES, _linear_over_head_convolution),
}


def upstream_task(state_dict: dict) -> str:
    """The task of an official state dict: ``"classify"`` when layer 10 is the
    classification head, ``"segment"`` when the head holds the prototype
    module, else ``"detect"``."""
    if _CLASSIFY_OUTPUT_KEY in state_dict:
        return "classify"
    return "segment" if any(isinstance(k, str) and k.startswith(_PROTO_PREFIX) for k in state_dict) else "detect"


def upstream_to_native_key(key: str, task: str = "detect") -> Optional[str]:
    """Native name of an official key of a ``task`` checkpoint, or ``None``
    when that task's table has no entry."""
    for prefix, native in LAYOUTS[task].prefixes.items():
        if key.startswith(prefix):
            return native + key[len(prefix):]
    return None


def is_upstream_state_dict(state_dict: dict) -> bool:
    """True only for an official YOLO26 detection, segmentation or classification layout.

    The tensors must hold the output layer of their task's head (four box
    distances per anchor; for classification a linear layer over the head's
    convolution), and every key must map through that task's table.
    """
    task = upstream_task(state_dict)
    return LAYOUTS[task].has_output(state_dict) and all(
        isinstance(k, str) and upstream_to_native_key(k, task) is not None for k in state_dict
    )


def readable_names(names: Dict[int, str]) -> Dict[int, str]:
    """``names`` with the ImageNet-1k class names in place of its WordNet ids.

    The official classification checkpoints name their classes by WordNet id
    (``n01440764``); LibreYOLO classification checkpoints carry the readable
    names, in the same class order, which is also how validation recognizes
    an ImageNet head. Any other names are returned as they are.
    """
    from ...data.imagenet import imagenet1k_names, imagenet1k_synset_list

    if [names.get(index) for index in range(len(names))] == imagenet1k_synset_list():
        return imagenet1k_names()
    return names


def convert_upstream(state_dict: dict) -> Dict[str, torch.Tensor]:
    """Rename official keys to the native layout and cast floating tensors to float32."""
    task = upstream_task(state_dict)
    converted: Dict[str, torch.Tensor] = {}
    for key, value in state_dict.items():
        native = upstream_to_native_key(key, task)
        if native is None:
            raise KeyError(f"No YOLO26 {task} mapping for checkpoint key {key!r}")
        converted[native] = value.float() if value.is_floating_point() else value
    return converted


__all__ = [
    "CLASSIFY_PREFIXES",
    "LAYOUTS",
    "Layout",
    "UPSTREAM_PREFIXES",
    "convert_upstream",
    "is_upstream_state_dict",
    "readable_names",
    "upstream_task",
    "upstream_to_native_key",
]
