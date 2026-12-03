"""Official YOLO26 state-dict key mapping.

The official detection and segmentation checkpoints index their layers
``model.<i>.``; the native port names them. Each official layer maps to one
native module whose inner parameter names are the official ones, so
conversion is this prefix table plus a cast to float32: no tensor is
reshaped, split or merged. A segmentation checkpoint is a detection one plus
the mask-coefficient towers and the prototype module of the head.

Shared by the runtime auto-converter (``LibreYOLO26.convert_upstream_state_dict``)
and ``weights/convert_yolo26_weights.py``.
"""

from __future__ import annotations

from typing import Dict, Optional

import torch

# Official layer prefix -> native module prefix. Layers 11, 12, 14, 15, 18
# and 21 (upsampling and concatenation) carry no parameters.
UPSTREAM_PREFIXES: Dict[str, str] = {
    "model.0.": "backbone.stem.",
    "model.1.": "backbone.down1.",
    "model.2.": "backbone.stage1.",
    "model.3.": "backbone.down2.",
    "model.4.": "backbone.stage2.",
    "model.5.": "backbone.down3.",
    "model.6.": "backbone.stage3.",
    "model.7.": "backbone.down4.",
    "model.8.": "backbone.stage4.",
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

_BOX_OUTPUT_KEY = "model.23.one2one_cv2.0.2.weight"
_PROTO_PREFIX = "model.23.proto."


def upstream_task(state_dict: dict) -> str:
    """``"segment"`` for an official segmentation state dict, else ``"detect"``."""
    return "segment" if any(isinstance(k, str) and k.startswith(_PROTO_PREFIX) for k in state_dict) else "detect"


def upstream_to_native_key(key: str) -> Optional[str]:
    """Native name of an official key, or ``None`` when the table has no entry."""
    for prefix, native in UPSTREAM_PREFIXES.items():
        if key.startswith(prefix):
            return native + key[len(prefix):]
    return None


def is_upstream_state_dict(state_dict: dict) -> bool:
    """True only for the official YOLO26 detection or segmentation layout.

    Every key must map through the table, and the one-to-one box output must
    emit four distances (no distribution bins). YOLOv10-style checkpoints share
    the ``one2one_cv2`` naming but regress 64 bins per box, so they fail here.
    """
    box = state_dict.get(_BOX_OUTPUT_KEY)
    if not isinstance(box, torch.Tensor) or box.ndim != 4 or box.shape[0] != 4:
        return False
    return all(isinstance(k, str) and upstream_to_native_key(k) is not None for k in state_dict)


def convert_upstream(state_dict: dict) -> Dict[str, torch.Tensor]:
    """Rename official keys to the native layout and cast floating tensors to float32."""
    converted: Dict[str, torch.Tensor] = {}
    for key, value in state_dict.items():
        native = upstream_to_native_key(key)
        if native is None:
            raise KeyError(f"No YOLO26 mapping for checkpoint key {key!r}")
        converted[native] = value.float() if value.is_floating_point() else value
    return converted


__all__ = [
    "UPSTREAM_PREFIXES",
    "convert_upstream",
    "is_upstream_state_dict",
    "upstream_task",
    "upstream_to_native_key",
]
