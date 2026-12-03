"""YOLO26 trainer: the official YOLO26 training step on LibreYOLO's trainer.

LibreYOLO's :class:`~libreyolo.training.trainer.BaseTrainer` provides the
data pipeline, validation, checkpoints, resume and callbacks. This subclass
supplies what YOLO26 training does differently:

- the loss of the task (:data:`~.loss.LOSSES`) with the epoch's branch
  weights; segmentation also reads the batch's instance masks;
- validation with the task's official batches (:data:`~.validator.VALIDATORS`);
- the optimizer: the ``auto`` rule, the parameter groups and MuSGD
  (:mod:`.optim`), weight decay scaled to the nominal batch ``nbs``;
- the step (:class:`StepSchedule`): gradients add up over ``nbs / batch``
  batches (fewer while warming up) without normalization, each batch's loss
  being its sum over images; the learning rate is set once per epoch from a
  linear (or cosine) decay; during warmup every group's learning rate,
  momentum and the accumulation count are interpolated per batch, bias groups
  falling from ``warmup_bias_lr``; each optimizer step clips the gradient norm
  to ``clip_max_norm`` and updates the EMA. Accumulated gradients carry over
  epoch boundaries.

The official classification trainer runs that same step.
:class:`YOLO26ClassifyTrainer` changes what classification changes: the
loss (the batch mean of the cross-entropy, so a batch's loss does not grow
with its size), the folder-per-class data of LibreYOLO's classification
pipeline, the head's dropout, and the score the best epoch is picked by.
:data:`TRAINERS` holds the trainer of each task.
"""

from __future__ import annotations

import contextlib
import logging
import math
import sys
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from tqdm import tqdm

from ...data.augment.yolo9 import YOLO9MosaicMixupDataset, YOLO9TrainTransform
from ...training.distributed import is_distributed, is_main_process
from ...training.trainer import BaseTrainer
from .config import YOLO26ClassifyConfig, YOLO26Config
from .loss import LOSSES, LossGains, progressive_weights
from .optim import build_optimizer, choose_optimizer, nominal_iterations
from .validator import VALIDATORS

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class StepSchedule:
    """Learning rate, momentum and gradient accumulation of every training batch.

    Batch ``ni`` counts batches from the start of the run. Up to batch
    ``warmup_iters`` the values are interpolated from their warmup start to
    their regular value; after it, ``accumulate`` batches make one step and
    group ``g`` trains at ``g["initial_lr"] * lr_factor(epoch)``.
    """

    epochs: int
    warmup_iters: int
    accumulate: int
    lrf: float
    cos: bool
    warmup_bias_lr: float
    warmup_momentum: float
    momentum: float

    @classmethod
    def from_config(cls, config: YOLO26Config, batches_per_epoch: int) -> StepSchedule:
        accumulate = max(round(config.nbs / config.batch), 1)
        warmup_epochs = min(config.warmup_epochs, max(config.epochs - 1, 0))
        return cls(
            epochs=config.epochs,
            warmup_iters=round(warmup_epochs * batches_per_epoch) if warmup_epochs > 0 else 0,
            accumulate=min(accumulate, batches_per_epoch * config.epochs),
            lrf=config.lrf,
            cos=config.cos_lr,
            warmup_bias_lr=config.warmup_bias_lr,
            warmup_momentum=config.warmup_momentum,
            momentum=config.momentum,
        )

    def lr_factor(self, epoch: int) -> float:
        """Fraction of each group's initial learning rate in ``epoch``."""
        if self.cos:
            return max((1 - math.cos(epoch * math.pi / self.epochs)) / 2, 0) * (self.lrf - 1) + 1
        return max(1 - epoch / self.epochs, 0) * (1.0 - self.lrf) + self.lrf

    def in_warmup(self, ni: int) -> bool:
        return bool(self.warmup_iters) and ni <= self.warmup_iters

    def _ramp(self, ni: int, start: float, end: float) -> float:
        return float(np.interp(ni, [0, self.warmup_iters], [start, end]))

    def warmup_accumulate(self, ni: int) -> int:
        return max(1, int(np.interp(ni, [0, self.warmup_iters], [1, self.accumulate]).round()))

    def warmup_lr(self, ni: int, epoch: int, group: dict) -> float:
        start = self.warmup_bias_lr if group["kind"] == "bias" else 0.0
        return self._ramp(ni, start, group["initial_lr"] * self.lr_factor(epoch))

    def warmup_momentum_at(self, ni: int) -> float:
        return self._ramp(ni, self.warmup_momentum, self.momentum)


class YOLO26Trainer(BaseTrainer):
    """YOLO26 detection and segmentation trainer."""

    detection_validator_class = VALIDATORS["detect"]
    segmentation_validator_class = VALIDATORS["segment"]
    validation_iou_thres = 0.7  # the official validator's NMS IoU

    @classmethod
    def _config_class(cls):
        return YOLO26Config

    def get_model_family(self) -> str:
        return "yolo26"

    def get_model_tag(self) -> str:
        return f"YOLO26-{self.config.size}"

    @staticmethod
    def prepare_data(wrapper, data: str, *, allow_download_scripts: bool = False, single_cls: bool = False) -> str:
        """Resolve the dataset YAML and give ``wrapper`` its class count and
        names before the trainer is built. Returns the YAML's path."""
        from libreyolo.data import load_data_config

        try:
            data_config = load_data_config(
                data, autodownload=True, allow_scripts=allow_download_scripts, single_cls=single_cls
            )
            data = data_config.get("yaml_file", data)
        except Exception as e:
            raise FileNotFoundError(f"Failed to load dataset config '{data}': {e}") from e

        yaml_nc = data_config.get("nc")
        yaml_names = data_config.get("names")
        if yaml_nc is None and yaml_names is not None:
            yaml_nc = len(yaml_names)
        if yaml_nc is not None and int(yaml_nc) != wrapper.nb_classes:
            wrapper._rebuild_for_new_classes(int(yaml_nc))
        if yaml_names is not None:
            if isinstance(yaml_names, list):
                yaml_names = dict(enumerate(yaml_names))
            wrapper.names = wrapper._sanitize_names(yaml_names, wrapper.nb_classes)
        return data

    def on_setup(self):
        loss = LOSSES[getattr(self.wrapper_model, "task", "detect")]
        self.criterion = loss(LossGains(box=self.config.box, cls=self.config.cls, l1=self.config.dfl))
        self.on_epoch(self.start_epoch)

    def on_epoch(self, epoch: int) -> None:
        """Set what the loss reads per epoch: the weights of the two head branches."""
        self.branch_weights = progressive_weights(epoch, self.config.epochs)

    def create_transforms(self):
        transform = YOLO9TrainTransform(
            max_labels=self.config.max_labels,
            flip_prob=self.config.flip_prob,
            vertical_flip_prob=self.config.flipud,
            hsv_prob=self.config.hsv_prob,
            letterbox_pad="center",
        )
        return transform, YOLO9MosaicMixupDataset

    def _setup_optimizer(self) -> torch.optim.Optimizer:
        config = self.config
        choice = choose_optimizer(
            config.optimizer,
            config.lr0,
            config.momentum,
            num_classes=self.num_classes,
            iterations=nominal_iterations(len(self.train_loader.dataset), config.batch, config.nbs, config.epochs),
        )
        if choice.auto:
            # Recorded so a resumed run rebuilds the same optimizer.
            config.optimizer, config.lr0, config.warmup_bias_lr = choice.name, choice.lr, 0.0
        weight_decay = config.weight_decay * config.batch * self._accum_steps / config.nbs
        optimizer = build_optimizer(self.model, choice, weight_decay)
        if is_main_process():
            sizes = ", ".join(f"{g['kind']}: {len(g['params'])}" for g in optimizer.param_groups if g["params"])
            logger.info(
                "Optimizer: %s (lr=%s, momentum=%s, weight decay=%g); groups %s",
                choice.name, choice.lr, choice.momentum, weight_decay, sizes,
            )
        return optimizer

    def create_scheduler(self, iters_per_epoch: int) -> StepSchedule:
        schedule = StepSchedule.from_config(self.config, len(self.train_loader))
        self._accumulate = schedule.accumulate
        self._last_opt_step = -1
        self.optimizer.zero_grad()
        return schedule

    def _initialize_scheduler_lr(self) -> None:
        if self.optimizer is None or self.lr_scheduler is None:
            return
        self._set_epoch_lr(self.start_epoch)

    def _set_epoch_lr(self, epoch: int) -> None:
        factor = self.lr_scheduler.lr_factor(epoch)
        for group in self.optimizer.param_groups:
            group["lr"] = group["initial_lr"] * factor

    def get_loss_components(self, outputs: dict) -> dict[str, float]:
        names = self.criterion.TERMS
        stacked = torch.stack([outputs[name].reshape(()).float() for name in names]).cpu()
        return {name: float(value) for name, value in zip(names, stacked)}

    def on_forward(self, imgs: torch.Tensor, targets: torch.Tensor, polygons=None) -> dict:
        # For segmentation the YOLO9 pipeline puts the targets' instance masks
        # in this slot: (B, N, H / 4, W / 4), row i the mask of target row i.
        return self.criterion(self.model(imgs), targets, self.branch_weights, polygons)

    def _optimizer_step(self) -> None:
        if self.scaler is not None:
            self.scaler.unscale_(self.optimizer)
        max_norm = self._get_clip_max_norm()
        if max_norm > 0:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=max_norm)
        if self.scaler is not None:
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            self.optimizer.step()
        self.optimizer.zero_grad()
        if self.ema_model is not None:
            self.ema_model.update(self.model)

    def _train_epoch(self, epoch: int) -> tuple[float, dict[str, Any] | None, dict[str, float], dict[str, float]]:
        self.model.train()
        self._enforce_frozen_bn_eval()
        if is_distributed() and hasattr(self.train_loader, "sampler"):
            sampler = self.train_loader.sampler
            if hasattr(sampler, "set_epoch"):
                sampler.set_epoch(epoch)
        schedule: StepSchedule = self.lr_scheduler
        batches = len(self.train_loader)
        self._set_epoch_lr(epoch)
        self.on_epoch(epoch)
        # Each image's loss is summed, so data-parallel averaging needs the
        # global batch back.
        loss_scale = self.world_size if self.is_distributed else 1

        pbar = tqdm(
            self.train_loader,
            desc=f"Epoch {epoch + 1}/{self.config.epochs}",
            total=batches,
            disable=not sys.stderr.isatty() or not is_main_process(),
            file=sys.stderr,
        )
        prof = getattr(self, "_profiler", None)
        loader = prof.wrap_loader(pbar) if prof is not None else pbar
        total_loss, num_batches, component_sums = 0.0, 0, {}
        for i, batch in enumerate(loader):
            imgs, targets = batch[0], batch[1]
            masks = batch[4] if len(batch) == 5 else None
            ni = i + batches * epoch
            self.current_iter = ni
            if schedule.in_warmup(ni):
                self._accumulate = schedule.warmup_accumulate(ni)
                for group in self.optimizer.param_groups:
                    group["lr"] = schedule.warmup_lr(ni, epoch, group)
                    if "momentum" in group:
                        group["momentum"] = schedule.warmup_momentum_at(ni)

            with self._prof_phase("to_device"):
                imgs = imgs.to(self.device, non_blocking=True)
                targets = targets.to(self.device, non_blocking=True)
                if masks is not None:
                    masks = masks.to(self.device, non_blocking=True)
            precision = self._autocast_context() if self.scaler is not None else contextlib.nullcontext()
            with self._prof_phase("forward"), precision:
                outputs = self._forward_train(imgs, targets, masks)
                loss = outputs["total_loss"] * loss_scale
            with self._prof_phase("backward"):
                if self.scaler is not None:
                    self.scaler.scale(loss).backward()
                else:
                    loss.backward()
            if ni - self._last_opt_step >= self._accumulate:
                with self._prof_phase("optimizer"):
                    self._optimizer_step()
                self._last_opt_step = ni

            loss_val, components = self._training_loss_values(outputs, outputs["total_loss"])
            total_loss += loss_val
            num_batches += 1
            for name, value in components.items():
                component_sums[name] = component_sums.get(name, 0.0) + value
            del outputs, loss
            pbar.set_postfix(
                {"loss": f"{loss_val:.4f}", **{k: f"{v:.4f}" for k, v in components.items()}}
            )
            if prof is not None:
                prof.step()
                if prof.finished:
                    if getattr(self.config, "profile_then_stop", False):
                        self._stop_training = True
                        break
                    self._profiler = prof = None

        avg_loss = total_loss / max(num_batches, 1)
        avg_components = {name: value / max(num_batches, 1) for name, value in component_sums.items()}
        if is_main_process():
            logger.info("Epoch %d - Average loss: %.4f", epoch + 1, avg_loss)
        self._maybe_precise_bn(epoch)
        val_metrics = None
        if not getattr(self, "_stop_training", False) and self._should_validate_epoch(epoch):
            val_metrics = self._validate_epoch(epoch)
        return avg_loss, val_metrics, avg_components, self._current_lrs()


class YOLO26ClassifyTrainer(YOLO26Trainer):
    """YOLO26 classification trainer: the YOLO26 step on the classification loss and data."""

    best_metric_key = "fitness"
    supports_class_weights = True

    @classmethod
    def _config_class(cls):
        return YOLO26ClassifyConfig

    def get_model_tag(self) -> str:
        return f"YOLO26-{self.config.size}-cls"

    @staticmethod
    def _classify_normalization(wrapper) -> dict:
        """Train on the normalization the model predicts with (the official
        YOLO26 classifier's 0-1 scaling), not the ImageNet statistics."""
        return {"mean": tuple(wrapper.norm_mean), "std": tuple(wrapper.norm_std)}

    @staticmethod
    def prepare_data(wrapper, data: str, **_) -> str:
        """Nothing to resolve: the classes are the dataset's folders, which
        the trainer reads when it builds its data."""
        return data

    def on_setup(self):
        self.criterion = LOSSES["classify"]()

    def on_epoch(self, epoch: int) -> None:
        """The classification loss reads nothing per epoch."""

    def create_transforms(self):
        return None, None

    def _setup_classify_data(self):
        dataset = super()._setup_classify_data()
        # Set here: the head was just rebuilt for the dataset's classes.
        self.model.head.drop.p = self.config.dropout
        return dataset

    def on_forward(self, imgs: torch.Tensor, targets: torch.Tensor, polygons=None) -> dict:
        return self.criterion(self.model(imgs), targets, self.class_weights)

    def _run_classify_validation(self, epoch: int):
        """Pick the best epoch by the validator's fitness, the mean of top-1
        and top-5 accuracy, as the official trainer does."""
        metrics = super()._run_classify_validation(epoch)
        if metrics is not None:
            metrics.update(best_metric=metrics["metrics"][self.best_metric_key], best_metric_key=self.best_metric_key)
        return metrics


# The trainer of each task.
TRAINERS = {"detect": YOLO26Trainer, "segment": YOLO26Trainer, "classify": YOLO26ClassifyTrainer}


__all__ = ["StepSchedule", "TRAINERS", "YOLO26ClassifyTrainer", "YOLO26Trainer"]
