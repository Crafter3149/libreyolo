"""Optimizers of the YOLO26 training recipe.

:class:`MuSGD` adds an orthogonalized momentum step (Muon: five quintic
Newton-Schulz iterations in bfloat16, after Keller Jordan's Muon) to SGD with
Nesterov momentum for matrix and convolution weights, and plain SGD for
everything else. :func:`choose_optimizer` is the recipe's ``optimizer="auto"``
rule, and :func:`build_optimizer` forms its parameter groups. Every group
carries a ``kind`` (:data:`GROUP_KINDS`) that the learning-rate warmup reads,
and an ``initial_lr`` that the per-epoch schedule scales.

The update arithmetic, including how Muon batches matrices of equal width,
follows the official YOLO26 training code operation for operation, so a step
from the same gradients gives the same weights to float rounding
(``weights/parity_yolo26_train.py``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn

#: Parameter-group kinds: weights with decay, normalization weights and biases
#: without decay, and the matrix/convolution weights MuSGD orthogonalizes.
GROUP_KINDS = ("weight", "norm", "bias", "muon")
_NORM_TYPES = tuple(value for name, value in vars(nn).items() if "Norm" in name and isinstance(value, type))
# Newton-Schulz quintic coefficients (Muon).
_NS_COEFFICIENTS = (3.4445, -4.7750, 2.0315)
# MuSGD's share of the step from each component, and the learning-rate factor
# of BOOSTED_MODULES when MuSGD fine-tunes.
MUON_SHARE, SGD_SHARE, CLASS_HEAD_LR_FACTOR = 0.2, 1.0, 3.0
# The modules MuSGD trains at CLASS_HEAD_LR_FACTOR times the learning rate, as
# the official rule names them: the class towers (cv3, one2one_cv3) and the
# segmentation head's semantic tower (proto.semseg). A model without one has
# nothing to boost there.
BOOSTED_MODULES = ("head.one_to_many_cls", "head.one_to_one_cls", "head.proto.semseg")
# ``auto`` picks MuSGD for runs longer than this many nominal steps.
AUTO_MUSGD_ITERATIONS = 10_000


def orthogonalize(matrices: Tensor, eps: float = 1e-7) -> Tensor:
    """Approximate ``U V^T`` of each matrix (``(r, c)`` or ``(n, r, c)``), in bfloat16."""
    x = matrices.reshape(-1, matrices.size(-2), matrices.size(-1)).bfloat16()
    x /= x.norm(dim=(-2, -1), keepdim=True) + eps
    tall = matrices.size(-2) > matrices.size(-1)
    if tall:
        x = x.transpose(-2, -1)
    a, b, c = _NS_COEFFICIENTS
    for _ in range(5):
        gram = x @ x.transpose(-2, -1)
        poly = torch.baddbmm(gram, gram, gram, beta=b, alpha=c)
        x = torch.baddbmm(x, poly, x, beta=a)
    if tall:
        x = x.transpose(-2, -1)
    return x.reshape(matrices.shape)


def muon_updates(grads: list[Tensor], momentums: list[Tensor], beta: float, nesterov: bool = True) -> list[Tensor]:
    """Orthogonalized momentum updates; ``momentums`` are updated in place.

    Momentum is an exponential average of the gradients. Each update is
    flattened to a matrix in the tensor's own memory order; matrices of equal
    width are zero-padded to a common height and orthogonalized in one batch
    (heights within 16x of each other), then written back in the update's
    layout and scaled by ``sqrt(max(1, size[-2] / size[-1]))`` of the tensor.
    """
    torch._foreach_mul_(momentums, beta)
    torch._foreach_add_(momentums, grads, alpha=1 - beta)
    if nesterov:
        updates = list(torch._foreach_mul(momentums, beta))
        torch._foreach_add_(updates, grads, alpha=1 - beta)
    else:
        updates = list(momentums)

    buckets: dict[tuple, list] = {}
    for i, update in enumerate(updates):
        dense = update.is_contiguous()
        nhwc = not dense and update.ndim == 4 and update.is_contiguous(memory_format=torch.channels_last)
        if nhwc:
            matrix = update.permute(0, 2, 3, 1).flatten(1)
        else:
            matrix = update.flatten(1) if update.ndim > 2 else update.contiguous()
        scale = max(1, grads[i].size(-2) / grads[i].size(-1)) ** 0.5
        layout = update.stride() if dense or nhwc else None
        buckets.setdefault((matrix.size(1), scale, matrix.device, matrix.dtype), []).append((i, matrix, layout))

    batches = []
    for key, items in buckets.items():
        items.sort(key=lambda item: -item[1].size(0))
        start = 0
        for end in range(1, len(items) + 1):
            if end == len(items) or items[start][1].size(0) > 16 * items[end][1].size(0):
                batches.append((key, items[start:end]))
                start = end
    for (cols, scale, device, dtype), items in batches:
        stacked = torch.zeros(len(items), items[0][1].size(0), cols, device=device, dtype=dtype)
        torch._foreach_add_(
            [stacked[j, : matrix.size(0)] for j, (_, matrix, _) in enumerate(items)],
            [matrix for _, matrix, _ in items],
        )
        stacked = orthogonalize(stacked).contiguous().to(grads[items[0][0]].dtype).mul_(scale)
        for j, (i, matrix, layout) in enumerate(items):
            rows = stacked[j, : matrix.size(0)]
            updates[i] = rows.as_strided(grads[i].shape, layout) if layout else rows.reshape(grads[i].shape)
    return updates


class MuSGD(torch.optim.Optimizer):
    """SGD with Nesterov momentum, plus a Muon step for groups with ``use_muon``.

    A ``use_muon`` group moves by ``lr * muon`` along the orthogonalized
    momentum (:func:`muon_updates`, without weight decay) and by ``lr * sgd``
    along an SGD step with weight decay and its own momentum buffer. Other
    groups take the SGD step at ``lr``.
    """

    def __init__(
        self,
        params,
        lr: float = 1e-3,
        momentum: float = 0.0,
        weight_decay: float = 0.0,
        nesterov: bool = False,
        use_muon: bool = False,
        muon: float = MUON_SHARE,
        sgd: float = SGD_SHARE,
    ):
        defaults = {
            "lr": lr,
            "momentum": momentum,
            "weight_decay": weight_decay,
            "nesterov": nesterov,
            "use_muon": use_muon,
        }
        super().__init__(params, defaults)
        self.muon = muon
        self.sgd = sgd

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            params = [p for p in group["params"] if p.grad is not None]
            if not params:
                continue
            lr, momentum, nesterov = group["lr"], group["momentum"], group["nesterov"]
            for p in params:
                if not self.state[p]:
                    self.state[p]["momentum_buffer"] = torch.zeros_like(p)
                    if group["use_muon"]:
                        self.state[p]["momentum_buffer_SGD"] = torch.zeros_like(p)
            if group["use_muon"]:
                updates = muon_updates(
                    [p.grad for p in params],
                    [self.state[p]["momentum_buffer"] for p in params],
                    beta=momentum,
                    nesterov=nesterov,
                )
                torch._foreach_add_(params, updates, alpha=-(lr * self.muon))
                buffers = [self.state[p]["momentum_buffer_SGD"] for p in params]
                lr *= self.sgd
            else:
                buffers = [self.state[p]["momentum_buffer"] for p in params]
            grads = [p.grad for p in params]
            if group["weight_decay"] != 0:
                grads = torch._foreach_add(grads, params, alpha=group["weight_decay"])
            torch._foreach_mul_(buffers, momentum)
            torch._foreach_add_(buffers, grads)
            steps = torch._foreach_add(grads, buffers, alpha=momentum) if nesterov else buffers
            torch._foreach_add_(params, steps, alpha=-lr)
        return loss


@dataclass(frozen=True)
class OptimizerChoice:
    """The optimizer a run uses and the values it was chosen with."""

    name: str  # a key of OPTIMIZERS
    lr: float
    momentum: float
    auto: bool = False  # chosen by the "auto" rule, which starts the bias warmup at 0


# name -> (class, argument style)
OPTIMIZERS = {
    "sgd": (torch.optim.SGD, "sgd"),
    "musgd": (MuSGD, "sgd"),
    "adam": (torch.optim.Adam, "adam"),
    "adamw": (torch.optim.AdamW, "adam"),
    "adamax": (torch.optim.Adamax, "adam"),
    "nadam": (torch.optim.NAdam, "adam"),
    "radam": (torch.optim.RAdam, "adam"),
    "rmsprop": (torch.optim.RMSprop, "rmsprop"),
}


def choose_optimizer(name: str, lr0: float, momentum: float, num_classes: int, iterations: int) -> OptimizerChoice:
    """Resolve ``name``; ``"auto"`` picks MuSGD (lr 0.01) for runs of more than
    :data:`AUTO_MUSGD_ITERATIONS` nominal steps, else AdamW with a learning
    rate fitted to the class count, both with momentum 0.9."""
    name = name.lower()
    if name == "auto":
        if iterations > AUTO_MUSGD_ITERATIONS:
            return OptimizerChoice("musgd", 0.01, 0.9, auto=True)
        return OptimizerChoice("adamw", round(0.002 * 5 / (4 + num_classes), 6), 0.9, auto=True)
    if name not in OPTIMIZERS:
        raise ValueError(f"Unknown optimizer {name!r}; choose 'auto' or one of {sorted(OPTIMIZERS)}")
    return OptimizerChoice(name, lr0, momentum)


def nominal_iterations(num_images: int, batch: int, nbs: int, epochs: int) -> int:
    """Optimizer steps of a run at the nominal batch, as ``auto`` counts them."""
    return math.ceil(num_images / max(batch, nbs)) * epochs


def _group_kind(module: nn.Module, name: str, param: Tensor, use_muon: bool) -> str:
    if use_muon and param.ndim in (2, 4):
        return "muon"
    if name == "bias":
        return "bias"
    if isinstance(module, _NORM_TYPES):
        return "norm"
    return "weight"


def build_optimizer(
    model: nn.Module,
    choice: OptimizerChoice,
    weight_decay: float,
) -> torch.optim.Optimizer:
    """The optimizer over ``model``'s parameters, grouped by kind.

    Weight decay applies to ``weight`` and ``muon`` groups. With MuSGD each
    kind is split once more: parameters of :data:`BOOSTED_MODULES` train at
    :data:`CLASS_HEAD_LR_FACTOR` times the learning rate. Every group records
    its ``kind`` and its ``initial_lr``.
    """
    optim_cls, style = OPTIMIZERS[choice.name]
    use_muon = choice.name == "musgd"
    kinds: dict[str, list] = {kind: [] for kind in GROUP_KINDS}
    for _, module in model.named_modules():
        for name, param in module.named_parameters(recurse=False):
            kinds[_group_kind(module, name, param, use_muon)].append(param)

    if style == "adam":
        args = {"lr": choice.lr, "betas": (choice.momentum, 0.999), "weight_decay": 0.0}
    elif style == "rmsprop":
        args = {"lr": choice.lr, "momentum": choice.momentum}
    else:
        args = {"lr": choice.lr, "momentum": choice.momentum, "nesterov": True}
    decay = {"weight": weight_decay, "norm": 0.0, "muon": weight_decay}
    groups = []
    for kind in ("weight", "norm", "bias", "muon") if use_muon else ("weight", "norm", "bias"):
        group = {"params": kinds[kind], **args, "kind": kind}
        if kind in decay:
            group["weight_decay"] = decay[kind]
        if kind == "muon":
            group["use_muon"] = True
        groups.append(group)

    if use_muon:
        boosted = {
            id(p) for name, module in model.named_modules() if name in BOOSTED_MODULES for p in module.parameters()
        }
        split = []
        for group in groups:
            params = group.pop("params")
            split.append({"params": [p for p in params if id(p) in boosted], **group, "lr": choice.lr * CLASS_HEAD_LR_FACTOR})
            split.append({"params": [p for p in params if id(p) not in boosted], **group})
        groups = split

    fused = {"fused": True} if choice.name in ("adam", "adamw") and next(model.parameters()).is_cuda else {}
    if use_muon:
        optimizer = MuSGD(groups, muon=MUON_SHARE, sgd=SGD_SHARE)
    else:
        optimizer = optim_cls(groups, **fused)
    for group in optimizer.param_groups:
        group["initial_lr"] = group["lr"]
    return optimizer


__all__ = [
    "AUTO_MUSGD_ITERATIONS",
    "BOOSTED_MODULES",
    "GROUP_KINDS",
    "OPTIMIZERS",
    "MuSGD",
    "OptimizerChoice",
    "build_optimizer",
    "choose_optimizer",
    "muon_updates",
    "nominal_iterations",
    "orthogonalize",
]
