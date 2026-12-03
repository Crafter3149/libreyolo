"""Training parity of LibreYOLO26 classification against the official YOLO26 training code.

Two environments, two steps per check, so the official package and LibreYOLO
never share a process. The reference step (environment with ``ultralytics``)
writes a tensor-only bundle; the compare step (LibreYOLO environment) replays
the same inputs and exits non-zero when a target is missed.

1. Loss (``loss-reference`` / ``loss-compare``). Same weights, same batch of
   16 images and labels, training mode, FP32 (TF32 off). Three cases: the
   plain loss; the loss with one weight per class; the loss with the head's
   dropout at 0.5, drawn from the same seed. Each case compares the loss,
   the gradient of every parameter and the batch-norm running statistics
   after the forward.

       python weights/parity_yolo26_classify_train.py loss-reference --official yolo26n-cls.pt --coco coco --out loss-n.pt
       python weights/parity_yolo26_classify_train.py loss-compare --bundle loss-n.pt --weights LibreYOLO26n-cls.pt

   Targets: loss within 1e-6 relative, gradients within 1e-4 relative (max
   abs difference over the tensor's max abs), running statistics within
   1e-6 relative. ``--break`` makes LibreYOLO deliberately wrong in one way
   (``sum``: the loss summed over the images, as the detection loss is;
   ``eps``: the batch-norm eps of the detection models; ``momentum``: their
   batch-norm momentum; ``unweighted``: class weights ignored) and the
   compare must then fail.

2. Optimizer steps (``step-reference`` / ``step-compare``). The official
   classification trainer's own loop and LibreYOLO's
   ``YOLO26ClassifyTrainer.train()`` each run ``--epochs`` epochs over the
   same four fixed batches of 16 images, from the same weights, with the
   default hyperparameters, AMP off, validation and augmentation out of the
   way. ``--data`` is a dataset root with 1000 class folders, so neither
   side rebuilds the head. ``--run-length short`` makes ``optimizer="auto"``
   pick AdamW, ``long`` makes it pick MuSGD. With 3 epochs of 4 batches the
   warmup spans 8 batches: accumulation ramps from 1 to 4, learning rates
   rise from 0 and momentum from 0.8. The compare checks every optimizer
   step's learning rate and momentum per group, every batch's loss (within
   1e-5 relative) and accumulation count, and the weights and buffers after
   the last step (max abs difference within ``--tol``), and the EMA weights
   the same way. ``--amp`` runs both sides with mixed precision instead.
   ``--break bias-warmup`` (bias warmup starting at 0.1), ``--break
   accumulate`` (nbs 32) and ``--break sum`` (the loss summed over the
   images) must fail. ``--ema-lerp`` is a single factor: LibreYOLO's EMA
   computes ``d * ema + (1 - d) * model`` and the official one
   ``ema + (1 - d) * (model - ema)``; with the flag LibreYOLO's EMA takes
   the official form, which isolates what the form changes.

       python weights/parity_yolo26_classify_train.py step-reference --official yolo26n-cls.pt --coco coco --data imagenet1000 --out step-n.pt
       python weights/parity_yolo26_classify_train.py step-compare --bundle step-n.pt --weights LibreYOLO26n-cls.pt --data imagenet1000

Batches: seeded COCO val2017 images through the official training-size
crop (the eval transform: shorter side to 224, center crop), as float 0-1
RGB, with seeded labels.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

import torch

from parity_yolo26_predict import _select_images
from parity_yolo26_train import (
    _RUN_LENGTHS,
    _STEP_BATCH,
    _STEP_BATCHES,
    _deterministic,
    _deterministic_training,
    _FixedLoader,
    _initial,
    _max_abs,
    _record_steps,
    _rel,
    _versions,
)

_IMGSZ = 224
_DROPOUT = 0.5
_BREAKS = ("sum", "eps", "momentum", "unweighted")


def _batches(coco: Path, count: int, seed: int, num_classes: int) -> list[dict]:
    """``count`` batches of 16 images: float 0-1 RGB ``(16, 3, 224, 224)`` and a label per image."""
    from PIL import Image
    from torchvision import transforms as T

    files = _select_images(coco, count * _STEP_BATCH, seed)[1:]
    crop = T.Compose([T.Resize(_IMGSZ), T.CenterCrop(_IMGSZ), T.ToTensor()])
    generator = torch.Generator().manual_seed(seed)
    batches = []
    for start in range(0, len(files), _STEP_BATCH):
        chunk = files[start : start + _STEP_BATCH]
        batches.append(
            {
                "images": torch.stack([crop(Image.open(f).convert("RGB")) for f in chunk]),
                "labels": torch.randint(0, num_classes, (len(chunk),), generator=generator),
                "files": [f.name for f in chunk],
            }
        )
    return batches


def _class_weights(num_classes: int, seed: int) -> torch.Tensor:
    weights = torch.rand(num_classes, generator=torch.Generator().manual_seed(seed + 1)) + 0.5
    return weights / weights.mean()


def _running_stats(model: torch.nn.Module) -> dict:
    return {
        name: buffer.detach().cpu().clone()
        for name, buffer in model.named_buffers()
        if name.endswith(("running_mean", "running_var"))
    }


# =============================================================================
# 1. loss
# =============================================================================


def loss_reference(official: str, out: str, coco: Path, seed: int, device: str) -> None:
    import copy

    import ultralytics
    from ultralytics import YOLO

    _deterministic()
    source = YOLO(official).model.float()
    num_classes = source.model[-1].linear.out_features
    data = _batches(coco, 1, seed, num_classes)[0]
    weights = _class_weights(num_classes, seed)
    cases: dict = {}
    for case, (class_weights, dropout) in {"plain": (None, 0.0), "weighted": (weights, 0.0), "dropout": (None, _DROPOUT)}.items():
        model = copy.deepcopy(source).to(device).train()
        for p in model.parameters():
            p.requires_grad_(True)
        model.model[-1].drop.p = dropout
        if class_weights is not None:
            model.class_weights = class_weights.to(device)
        model.criterion = model.init_criterion()
        batch = {"img": data["images"].to(device), "cls": data["labels"].to(device)}
        torch.manual_seed(seed)
        loss, items = model(batch)
        loss.sum().backward()
        cases[case] = {
            "loss": float(loss.detach()),
            "item": float(items["loss"]),
            "grads": {name: p.grad.detach().cpu().clone() for name, p in model.named_parameters()},
            "running": _running_stats(model),
        }
        print(case, cases[case]["loss"], len(cases[case]["grads"]), "gradients")
    torch.save(
        {
            "official": Path(official).name,
            "device": device,
            "seed": seed,
            "data": data,
            "class_weights": weights,
            "dropout": _DROPOUT,
            "cases": cases,
            "versions": _versions(ultralytics.__version__),
        },
        out,
    )
    print(f"Wrote {out}")


def _broken(mode: str | None):
    """Apply one deliberate difference; returns the loss to use and the model edit."""
    from libreyolo.models.yolo26 import nn as yolo26_nn
    from libreyolo.models.yolo26.loss import YOLO26ClassifyLoss

    detection = yolo26_nn.HEADS["detect"]

    def edit(model) -> None:
        for module in model.modules():
            if isinstance(module, torch.nn.BatchNorm2d):
                if mode == "eps":
                    module.eps = detection.bn_eps
                if mode == "momentum":
                    module.momentum = detection.bn_momentum

    class Broken(YOLO26ClassifyLoss):
        def __call__(self, outputs, targets, class_weights=None):
            if mode == "unweighted":
                class_weights = None
            out = super().__call__(outputs, targets, class_weights)
            if mode == "sum":
                out["total_loss"] = out["total_loss"] * len(targets)
            return out

    return Broken(), edit


def loss_compare(bundle_path: str, weights: str, device: str, broken: str | None, json_out: str | None) -> int:
    import copy

    from _conversion_utils import add_repo_root_to_path

    add_repo_root_to_path()
    from libreyolo import LibreYOLO
    from libreyolo.models.yolo26.convert import upstream_to_native_key

    _deterministic()
    bundle = torch.load(bundle_path, map_location="cpu", weights_only=True)
    source = LibreYOLO(weights, device=device).model
    criterion, edit = _broken(broken)
    data = bundle["data"]
    images, labels = data["images"].to(device), data["labels"].to(device)
    settings = {"plain": (None, 0.0), "weighted": (bundle["class_weights"].to(device), 0.0), "dropout": (None, bundle["dropout"])}
    rows, ok = [], True
    for case, ref in bundle["cases"].items():
        class_weights, dropout = settings[case]
        model = copy.deepcopy(source).train()
        edit(model)
        model.head.drop.p = dropout
        torch.manual_seed(bundle["seed"])
        out = criterion(model(images), labels, class_weights)
        out["total_loss"].backward()
        named = dict(model.named_parameters())
        grads = {name: _rel(named[upstream_to_native_key(name, "classify")].grad.detach().cpu(), g) for name, g in ref["grads"].items()}
        buffers = dict(model.named_buffers())
        running = {name: _rel(buffers[upstream_to_native_key(name, "classify")].detach().cpu(), b) for name, b in ref["running"].items()}
        loss = float(out["total_loss"].detach())
        row = {
            "case": case,
            "loss": loss,
            "loss_ref": ref["loss"],
            "loss_rel": abs(loss - ref["loss"]) / max(abs(ref["loss"]), 1e-12),
            "grads": len(grads),
            "grad_rel_max": max(grads.values()),
            "grad_worst": max(grads, key=grads.get),
            "grads_identical": sum(v == 0 for v in grads.values()),
            "running_rel_max": max(running.values()),
            "running_identical": sum(v == 0 for v in running.values()),
            "running": len(running),
        }
        row["ok"] = row["loss_rel"] <= 1e-6 and row["grad_rel_max"] <= 1e-4 and row["running_rel_max"] <= 1e-6
        ok &= row["ok"]
        rows.append(row)

    print(f"bundle {bundle['official']} on {bundle['device']}; here {device}; break={broken}")
    print("| case | loss ours | loss official | rel | gradients | identical | max rel (worst) | running statistics | identical | max rel | result |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        print(
            f"| {r['case']} | {r['loss']:.8f} | {r['loss_ref']:.8f} | {r['loss_rel']:.1e} | {r['grads']} | {r['grads_identical']} | "
            f"{r['grad_rel_max']:.1e} ({r['grad_worst']}) | {r['running']} | {r['running_identical']} | {r['running_rel_max']:.1e} | "
            f"{'ok' if r['ok'] else 'FAIL'} |"
        )
    print(f"reference: {json.dumps(bundle['versions'])}; torch here {torch.__version__}")
    print("LOSS PARITY OK" if ok else "LOSS PARITY FAILED")
    if json_out:
        Path(json_out).write_text(json.dumps({"rows": rows, "ok": ok, "break": broken}, indent=1))
    return 0 if ok else 1


# =============================================================================
# 2. optimizer steps
# =============================================================================


def step_reference(
    official: str, out: str, coco: Path, data: str, run_length: str, epochs: int, project: str, device: str, amp: bool, seed: int
) -> None:
    from types import SimpleNamespace

    import ultralytics
    from ultralytics.models.yolo.classify import ClassificationTrainer
    from ultralytics.utils.torch_utils import unwrap_model

    _deterministic_training()
    trainer = ClassificationTrainer(
        overrides={
            "model": official,
            "data": data,
            "epochs": epochs,
            "batch": _STEP_BATCH,
            "imgsz": _IMGSZ,
            "amp": amp,
            "val": False,
            "plots": False,
            "workers": 0,
            "project": project,
            "name": f"step-official-classify-{run_length}{'-amp' if amp else ''}",
            "exist_ok": True,
            "device": "cpu" if device == "cpu" else "0",
            "verbose": False,
        }
    )
    _deterministic()  # the trainer seeds and sets determinism; keep TF32 off as well
    holder: dict = {}

    def make(batch: dict) -> dict:
        return {"img": batch["images"].clone(), "cls": batch["labels"].clone()}

    def loader(*args, **kwargs):
        if "batches" not in holder:
            holder["batches"] = _batches(coco, _STEP_BATCHES, seed, trainer.data["nc"])
        return _FixedLoader(holder["batches"], _RUN_LENGTHS[run_length], make)

    trainer.get_dataloader = loader
    trainer.get_validator = lambda: SimpleNamespace(metrics=SimpleNamespace(keys=[]))
    trainer.validate = lambda: ({}, 0.0)
    trainer.save_model = lambda: False
    trainer.final_eval = lambda: None
    steps, losses = [], []

    def after_setup(t):
        _record_steps(t.optimizer, steps, "param_group")
        holder["initial"] = {k: v.detach().cpu().clone() for k, v in unwrap_model(t.model).state_dict().items()}

    trainer.add_callback("on_pretrain_routine_end", after_setup)
    trainer.add_callback(
        "on_train_batch_end", lambda t: losses.append({"loss": float(t.loss.detach()), "accumulate": int(t.accumulate)})
    )
    trainer.train()
    model = unwrap_model(trainer.model)
    torch.save(
        {
            "official": Path(official).name,
            "run_length": run_length,
            "amp": amp,
            "epochs": epochs,
            "device": device,
            "batches": holder["batches"],
            "optimizer": type(trainer.optimizer).__name__,
            "args": {k: getattr(trainer.args, k) for k in ("optimizer", "lr0", "momentum", "warmup_bias_lr", "nbs", "weight_decay")},
            "steps": steps,
            "losses": losses,
            "initial": holder["initial"],
            "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
            "ema": {k: v.detach().cpu().float().clone() for k, v in trainer.ema.ema.state_dict().items()},
            "ema_updates": int(trainer.ema.updates),
            "versions": _versions(ultralytics.__version__),
        },
        out,
    )
    print(f"{type(trainer.optimizer).__name__}: {len(steps)} steps over {len(losses)} batches; wrote {out}")


def _official_ema_form(ema) -> None:
    """Make a LibreYOLO ``ModelEMA`` interpolate as the official one does."""

    def update(model) -> None:
        with torch.no_grad():
            ema.updates += 1
            decay = ema.decay(ema.updates)
            state = model.state_dict()
            pairs = [(v, state[k]) for k, v in ema.ema.state_dict().items() if v.dtype.is_floating_point]
            torch._foreach_lerp_([a for a, _ in pairs], [b for _, b in pairs], 1 - decay)

    ema.update = update


def step_compare(
    bundle_path: str,
    weights: str,
    data: str,
    project: str,
    device: str,
    tol: float,
    broken: str | None,
    json_out: str | None,
    ema_lerp: bool = False,
) -> int:
    from _conversion_utils import add_repo_root_to_path

    add_repo_root_to_path()
    from libreyolo import LibreYOLO
    from libreyolo.models.yolo26.convert import upstream_to_native_key
    from libreyolo.models.yolo26.trainer import YOLO26ClassifyTrainer

    _deterministic_training()
    bundle = torch.load(bundle_path, map_location="cpu", weights_only=True)
    wrapper = LibreYOLO(weights, device=device)
    overrides = {"nbs": 32} if broken == "accumulate" else {}
    trainer = YOLO26ClassifyTrainer(
        model=wrapper.model,
        wrapper_model=wrapper,
        size=wrapper.size,
        num_classes=wrapper.nb_classes,
        data=data,
        epochs=bundle["epochs"],
        batch=_STEP_BATCH,
        imgsz=_IMGSZ,
        amp=bool(bundle.get("amp", False)),
        eval_interval=0,
        workers=0,
        device=device,
        project=project,
        name=f"step-libreyolo-classify-{bundle['run_length']}{'-amp' if bundle.get('amp') else ''}",
        exist_ok=True,
        **overrides,
    )

    def make(batch: dict):
        return (batch["images"].to(device), batch["labels"].to(device), [{}] * _STEP_BATCH, list(range(_STEP_BATCH)))

    def setup_data():
        trainer.num_classes = wrapper.nb_classes
        trainer.train_loader = _FixedLoader(bundle["batches"], _RUN_LENGTHS[bundle["run_length"]], make)
        return trainer.train_loader.dataset

    trainer._setup_data = setup_data
    trainer.setup()
    if broken == "bias-warmup":  # bias groups warm up from 0.1 although "auto" starts them at 0
        trainer.lr_scheduler = dataclasses.replace(trainer.lr_scheduler, warmup_bias_lr=0.1)
    if ema_lerp:
        _official_ema_form(trainer.ema_model)
    _deterministic()
    steps, losses = [], []
    _record_steps(trainer.optimizer, steps, "kind")
    forward = trainer.on_forward

    def on_forward(imgs, targets, polygons=None):
        outputs = forward(imgs, targets, polygons)
        if broken == "sum":
            outputs["total_loss"] = outputs["total_loss"] * len(targets)
        losses.append({"loss": float(outputs["total_loss"].detach()), "accumulate": int(trainer._accumulate)})
        return outputs

    trainer.on_forward = on_forward
    trainer.train()

    def differences(ours: dict, theirs: dict) -> dict:
        return {
            name: _max_abs(ours[upstream_to_native_key(name, "classify")].detach().cpu().float(), ref)
            for name, ref in theirs.items()
            if ref.is_floating_point()
        }

    initial = _initial(weights)
    start = differences(initial, bundle["initial"])
    diffs = differences(wrapper.model.state_dict(), bundle["state"])
    ema = differences(trainer.ema_model.ema.state_dict(), bundle["ema"])
    moved = {name: _max_abs(bundle["state"][name], bundle["initial"][name]) for name in diffs}
    ema_moved = {name: _max_abs(bundle["ema"][name], bundle["initial"][name].float()) for name in ema}
    step_rows = []
    ok = len(steps) == len(bundle["steps"]) and len(losses) == len(bundle["losses"]) and max(start.values()) == 0
    for i, (ours, ref) in enumerate(zip(steps, bundle["steps"])):
        groups_ok = [
            (a["kind"], a["params"]) == (b["kind"], b["params"]) and a["lr"] == b["lr"] and a["momentum"] == b["momentum"]
            for a, b in zip(ours, ref)
        ]
        ok &= len(ours) == len(ref) and all(groups_ok)
        step_rows.append({"step": i, "groups_equal": sum(groups_ok), "groups": len(ref), "lr": [g["lr"] for g in ours if g["params"]]})
    loss_rows = []
    for i, (ours, ref) in enumerate(zip(losses, bundle["losses"])):
        rel = abs(ours["loss"] - ref["loss"]) / max(abs(ref["loss"]), 1e-12)
        ok &= ours["accumulate"] == ref["accumulate"] and rel <= 1e-5
        loss_rows.append({"batch": i, "loss": ours["loss"], "loss_ref": ref["loss"], "rel": rel, "accumulate": (ours["accumulate"], ref["accumulate"])})
    worst, ema_worst = max(diffs, key=diffs.get), max(ema, key=ema.get)
    ok &= diffs[worst] <= tol and ema[ema_worst] <= tol

    print(
        f"bundle {bundle['official']} {bundle['optimizer']} ({bundle['run_length']} run), args {bundle['args']}; "
        f"break={broken}; EMA form {'official (lerp)' if ema_lerp else 'LibreYOLO (mul, add)'}"
    )
    print(f"starting weights equal: max abs diff {max(start.values()):.1e} over {len(start)} tensors")
    print(f"optimizer steps: ours {len(steps)}, official {len(bundle['steps'])}; batches ours {len(losses)}, official {len(bundle['losses'])}")
    print("| step | groups equal (kind, size, lr, momentum) | lr of non-empty groups |")
    print("|---|---|---|")
    for r in step_rows:
        print(f"| {r['step']} | {r['groups_equal']}/{r['groups']} | {', '.join(f'{v:.6g}' for v in r['lr'])} |")
    print("| batch | loss ours | loss official | rel | accumulate ours/official |")
    print("|---|---|---|---|---|")
    for r in loss_rows:
        print(f"| {r['batch']} | {r['loss']:.6f} | {r['loss_ref']:.6f} | {r['rel']:.1e} | {r['accumulate'][0]}/{r['accumulate'][1]} |")
    print(
        f"weights after the last step: max abs diff {diffs[worst]:.3e} ({worst}); "
        f"largest official change from the start {max(moved.values()):.3e}; tensors compared {len(diffs)}"
    )
    print(
        f"EMA weights after the last step: max abs diff {ema[ema_worst]:.3e} ({ema_worst}); "
        f"largest official change from the start {max(ema_moved.values()):.3e}; official updates {bundle['ema_updates']}, "
        f"ours {trainer.ema_model.updates}"
    )
    print(f"reference: {json.dumps(bundle['versions'])}; torch here {torch.__version__}")
    print("STEP PARITY OK" if ok else "STEP PARITY FAILED")
    if json_out:
        Path(json_out).write_text(
            json.dumps(
                {
                    "steps": step_rows, "losses": loss_rows, "max_abs": diffs[worst], "worst": worst,
                    "ema_max_abs": ema[ema_worst], "ema_worst": ema_worst, "moved": max(moved.values()), "ok": ok, "break": broken,
                },
                indent=1,
            )
        )
    return 0 if ok else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    steps = parser.add_subparsers(dest="step", required=True)
    default_device = "cuda" if torch.cuda.is_available() else "cpu"

    p = steps.add_parser("loss-reference", help="(ref) official classification loss and gradients")
    p.add_argument("--official", required=True)
    p.add_argument("--coco", type=Path, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default=default_device)
    p.add_argument("--out", required=True)

    p = steps.add_parser("loss-compare", help="LibreYOLO26 loss and gradients against a bundle")
    p.add_argument("--bundle", required=True)
    p.add_argument("--weights", required=True)
    p.add_argument("--device", default=default_device)
    p.add_argument("--break", dest="broken", choices=_BREAKS, default=None)
    p.add_argument("--json", dest="json_out")

    p = steps.add_parser("step-reference", help="(ref) the official trainer over fixed batches")
    p.add_argument("--official", required=True)
    p.add_argument("--coco", type=Path, required=True)
    p.add_argument("--data", required=True, help="dataset root with 1000 class folders")
    p.add_argument("--run-length", choices=tuple(_RUN_LENGTHS), default="short")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--project", default="D:/claude-scratch/libreyolo26/cls/runs/step")
    p.add_argument("--device", default=default_device)
    p.add_argument("--amp", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)

    p = steps.add_parser("step-compare", help="YOLO26ClassifyTrainer over the bundle's batches")
    p.add_argument("--bundle", required=True)
    p.add_argument("--weights", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--project", default="D:/claude-scratch/libreyolo26/cls/runs/step")
    p.add_argument("--device", default=default_device)
    p.add_argument("--tol", type=float, default=1e-5)
    p.add_argument("--break", dest="broken", choices=("bias-warmup", "accumulate", "sum"), default=None)
    p.add_argument("--ema-lerp", action="store_true", help="single factor: the official EMA interpolation form")
    p.add_argument("--json", dest="json_out")

    args = parser.parse_args()
    if args.step == "loss-reference":
        loss_reference(args.official, args.out, args.coco, args.seed, args.device)
        return 0
    if args.step == "loss-compare":
        return loss_compare(args.bundle, args.weights, args.device, args.broken, args.json_out)
    if args.step == "step-reference":
        step_reference(
            args.official, args.out, args.coco, args.data, args.run_length, args.epochs, args.project, args.device, args.amp, args.seed
        )
        return 0
    return step_compare(
        args.bundle, args.weights, args.data, args.project, args.device, args.tol, args.broken, args.json_out, args.ema_lerp
    )


if __name__ == "__main__":
    sys.exit(main())
