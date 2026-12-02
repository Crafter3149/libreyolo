"""Training defaults of LibreYOLO26: the official YOLO26 training defaults."""

from __future__ import annotations

from dataclasses import dataclass

from ...training.config import TrainConfig


@dataclass(kw_only=True)
class YOLO26Config(TrainConfig):
    """YOLO26 training configuration.

    Optimizer, schedule and loss fields carry the official defaults and mean
    what they mean there. ``optimizer="auto"`` picks MuSGD (lr 0.01) for runs
    of more than 10000 steps at the nominal batch ``nbs``, else AdamW with a
    learning rate fitted to the class count, and starts the bias warmup at 0.
    ``lrf`` is the final learning-rate fraction of the per-epoch linear (or
    ``cos_lr``) decay. ``box``, ``cls`` and ``dfl`` weigh the CIoU, class and
    box-distance L1 terms (YOLO26 has no distribution, so ``dfl`` weighs L1).
    Augmentation uses LibreYOLO's YOLO9 pipeline at the official strengths
    where it has the knob; ``no_aug_epochs`` is the official ``close_mosaic``.
    Segmentation trains with the same defaults; its masks follow the official
    ``overlap_mask=True`` and ``mask_ratio=4``, which are fixed.
    """

    size: str = "n"
    epochs: int = 100
    patience: int = 100
    optimizer: str = "auto"
    lr0: float = 0.01
    lrf: float = 0.01
    momentum: float = 0.937
    weight_decay: float = 5e-4
    warmup_epochs: float = 3.0
    warmup_momentum: float = 0.8
    warmup_bias_lr: float = 0.1
    cos_lr: bool = False
    nbs: int = 64
    clip_max_norm: float = 10.0
    box: float = 7.5
    cls: float = 0.5
    dfl: float = 1.5
    ema_decay: float = 0.9999
    # Augmentation
    no_aug_epochs: int = 10
    mosaic_prob: float = 1.0
    mixup_prob: float = 0.0
    degrees: float = 0.0
    translate: float = 0.1
    mosaic_scale: tuple[float, float] = (0.5, 1.5)
    shear: float = 0.0
    max_labels: int = 300
    # Run
    eval_interval: int = 1
    save_period: int = -1
    workers: int = 8
    name: str = "yolo26_exp"


__all__ = ["YOLO26Config"]
