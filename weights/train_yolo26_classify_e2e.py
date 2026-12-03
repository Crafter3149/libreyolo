"""End-to-end YOLO26 classification training: LibreYOLO26 against the official trainer, and the lifecycle.

Two environments, so the official package and LibreYOLO never share a
process. Every step writes into ``--root`` (one folder per run). ``--data``
is a folder-per-class dataset root holding ``train/`` and ``val/``.

1. ``official-train`` (environment with ``ultralytics``): fine-tunes the
   official checkpoint with ``YOLO(...).train`` and writes the run, its
   per-epoch curve (``curve.json``) and the final EMA weights as a plain
   state dict (``final.pt``). Run it from the folder holding the official
   ``yolo26n-cls.pt``: the official AMP check may look it up.
   ``--record`` also saves the weights the run starts from, with the head
   it built for the dataset's classes (``initial.pt``), and every batch the
   run trains on.
2. ``libreyolo-train``: the same with ``LibreYOLO26(...).train`` from the
   converted checkpoint. ``libreyolo-replay`` trains
   ``YOLO26ClassifyTrainer`` from a recorded run's starting weights on
   exactly its batches, which leaves the data pipeline and the draw of the
   new head as the only differences between the two runs.

   Both take ``--seed``, ``--epochs``, ``--batch``, ``--imgsz``,
   ``--workers`` and ``--augment``: ``default`` (each side's defaults) or
   ``none`` (no flip, no RandAugment, no erasing, no colour jitter, and the
   random crop over the whole image area on either side: the closest
   like-for-like comparison).
3. ``evaluate`` (LibreYOLO): one evaluator for every run,
   ``LibreYOLO26.val`` on ``--data``, for each run's final weights. Weights
   are rounded to float16 first on both sides, as the official checkpoint
   stores them. Prints the loss curves and the final top-1 and top-5.
4. ``lifecycle`` (LibreYOLO): a short fine-tune on a dataset with its own
   class names; its checkpoint is reloaded strictly into a new model,
   validated and used to predict; ``save()`` writes a checkpoint that
   reloads to the same tensors, names and prediction; a run stopped after
   one epoch is resumed with ``resume=True``; a network trained from scratch
   (``pretrained=False``) runs one epoch.

       python weights/train_yolo26_classify_e2e.py official-train --official yolo26n-cls.pt --data imagenette160 --seed 0
       python weights/train_yolo26_classify_e2e.py libreyolo-train --weights LibreYOLO26n-cls.pt --data imagenette160 --seed 0
       python weights/train_yolo26_classify_e2e.py evaluate --data imagenette160
       python weights/train_yolo26_classify_e2e.py lifecycle --weights LibreYOLO26n-cls.pt --data mnist160
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import torch

from train_yolo26_e2e import _export_final, _libreyolo, _load, _run_name, _StopAfter, _Stopped, _val_output

_NO_AUGMENT = {
    "official": {"auto_augment": None, "erasing": 0.0, "fliplr": 0.0, "scale": 0.0, "hsv_h": 0.0, "hsv_s": 0.0, "hsv_v": 0.0},
    "libreyolo": {"auto_augment": None, "erasing": 0.0, "flip_prob": 0.0, "scale": (1.0, 1.0)},
}
_SCORES = ("metrics/accuracy_top1", "metrics/accuracy_top5")


def official_train(args) -> None:
    from ultralytics import YOLO

    name = _run_name("official", args.augment, args.seed) + ("-recorded" if args.record else "")
    overrides = dict(_NO_AUGMENT["official"]) if args.augment == "none" else {}
    official = YOLO(args.official)
    if args.record:
        overrides["trainer"] = _recording_trainer(args.root / name)
    start = time.time()
    official.train(
        data=args.data,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        seed=args.seed,
        workers=args.workers,
        project=str(args.root),
        name=name,
        exist_ok=True,
        plots=False,
        **overrides,
    )
    run = args.root / name
    rows = list(csv.DictReader((run / "results.csv").open(encoding="utf-8")))
    clean = [{key.strip(): value for key, value in row.items()} for row in rows]
    curve = {
        "loss": [float(row["train/loss"]) for row in clean],
        "val_top1": [float(row["metrics/accuracy_top1"]) for row in clean],
        "batches_per_epoch": len(official.trainer.train_loader),
        "optimizer": type(official.trainer.optimizer).__name__,
        "seconds": time.time() - start,
    }
    (run / "curve.json").write_text(json.dumps(curve, indent=1))
    _export_final(run)
    print(f"{name}: {len(rows)} epochs in {curve['seconds']:.0f}s; wrote {run / 'final.pt'}")


def _recording_trainer(run: Path):
    """The official classification trainer, saving the weights it starts from
    and every batch it trains on, in order. A batch's images are 0-1 floats
    of 8-bit pixels, so they are stored as those pixels."""
    from ultralytics.models.yolo.classify import ClassificationTrainer
    from ultralytics.utils.torch_utils import unwrap_model

    folder = run / "batches"

    class RecordingTrainer(ClassificationTrainer):
        recorded = 0

        def preprocess_batch(self, batch):
            if self.model.training:
                folder.mkdir(parents=True, exist_ok=True)
                if RecordingTrainer.recorded == 0:
                    state = {k: v.detach().cpu().clone() for k, v in unwrap_model(self.model).state_dict().items()}
                    torch.save({"state_dict": state, "names": dict(self.data["names"])}, run / "initial.pt")
                pixels = (batch["img"] * 255).round().to(torch.uint8)
                if not torch.equal(pixels.float() / 255, batch["img"]):
                    raise RuntimeError("a training image is not made of 8-bit pixels; store it as floats")
                torch.save({"img": pixels, "cls": batch["cls"].clone()}, folder / f"{RecordingTrainer.recorded:05d}.pt")
                RecordingTrainer.recorded += 1
            return super().preprocess_batch(batch)

    return RecordingTrainer


def libreyolo_train(args) -> None:
    name = _run_name("libreyolo", args.augment, args.seed)
    overrides = _NO_AUGMENT["libreyolo"] if args.augment == "none" else {}
    start = time.time()
    model = _load(args.weights)
    results = model.train(
        data=args.data,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        seed=args.seed,
        workers=args.workers,
        project=str(args.root),
        name=name,
        exist_ok=True,
        **overrides,
    )
    _write_run(args.root / name, results, start)


def _write_run(run: Path, results: dict, start: float) -> None:
    """A LibreYOLO run's curve.json and final.pt (its last weights)."""
    curve = {
        "loss": [float(items["loss"]) for items in results["epoch_loss_items"]],
        "val_top1": [float(m.get(_SCORES[0], float("nan"))) for m in results["val_metrics"]],
        "seconds": time.time() - start,
    }
    (run / "curve.json").write_text(json.dumps(curve, indent=1))
    checkpoint = torch.load(run / "weights" / "last.pt", map_location="cpu", weights_only=False)
    torch.save({"state_dict": checkpoint["model"]}, run / "final.pt")
    print(f"{run.name}: {len(curve['loss'])} epochs in {curve['seconds']:.0f}s; wrote {run / 'final.pt'}")


def _from_official_state(state: dict, device: str):
    """A LibreYOLO26 classification model holding an official state dict."""
    LibreYOLO26 = _libreyolo()
    from libreyolo.models.yolo26.convert import convert_upstream

    native = convert_upstream(state)
    model = LibreYOLO26(
        None, size=LibreYOLO26.detect_size(native), nb_classes=LibreYOLO26.detect_nb_classes(native), task="classify", device=device
    )
    model.model.load_state_dict(native, strict=True)
    return model


def libreyolo_replay(args) -> None:
    """YOLO26ClassifyTrainer on the batches a recorded official run trained on.

    Everything but the data pipeline is LibreYOLO's: the run starts from the
    recorded run's starting weights, sees the same images and labels in the
    same order, and validates on ``--data`` every epoch. The official run
    used deterministic algorithms; so does this one.
    """
    import os

    _libreyolo()
    from libreyolo.models.yolo26.trainer import YOLO26ClassifyTrainer

    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    files = sorted((args.recorded / "batches").glob("*.pt"))
    per_epoch = len(files) // args.epochs
    name = f"libreyolo-replay-of-{args.recorded.name}"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    initial = torch.load(args.recorded / "initial.pt", map_location="cpu", weights_only=True)
    wrapper = _from_official_state(initial["state_dict"], device)
    wrapper.model.train()
    images = sum(len(torch.load(path, weights_only=True)["cls"]) for path in files[:per_epoch])
    trainer = YOLO26ClassifyTrainer(
        model=wrapper.model,
        wrapper_model=wrapper,
        size=wrapper.size,
        num_classes=wrapper.nb_classes,
        data=args.data,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        seed=args.seed,
        workers=args.workers,
        device=device,
        project=str(args.root),
        name=name,
        exist_ok=True,
    )

    class Replay:
        """The recorded batches, one epoch's worth per pass."""

        num_workers = 0

        def __init__(self):
            self.epoch = 0
            self.dataset = range(images)

        def __len__(self):
            return per_epoch

        def __iter__(self):
            start, self.epoch = self.epoch * per_epoch, self.epoch + 1
            for path in files[start : start + per_epoch]:
                batch = torch.load(path, weights_only=True)
                count = len(batch["cls"])
                yield (batch["img"].float() / 255, batch["cls"].long(), [{}] * count, list(range(count)))

    def setup_data():
        trainer.num_classes = wrapper.nb_classes
        trainer.train_loader = Replay()
        return trainer.train_loader.dataset

    trainer._setup_data = setup_data
    start = time.time()
    results = trainer.train()
    _write_run(args.root / name, results, start)


def _validate(state: dict, official: bool, args) -> dict:
    LibreYOLO26 = _libreyolo()
    from libreyolo.models.yolo26.convert import convert_upstream

    if official:
        state = convert_upstream(state)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = LibreYOLO26(
        None, size=LibreYOLO26.detect_size(state), nb_classes=LibreYOLO26.detect_nb_classes(state), task="classify", device=device
    )
    model.model.load_state_dict({k: v.half().float() if v.is_floating_point() else v for k, v in state.items()}, strict=True)
    model.model.eval()
    metrics = model.val(data=args.data, batch=16, verbose=False, **_val_output(args))
    return {"top1": float(metrics[_SCORES[0]]), "top5": float(metrics[_SCORES[1]])}


def evaluate(args) -> int:
    rows = {}
    for run in sorted(p for p in args.root.iterdir() if (p / "final.pt").is_file()):
        state = torch.load(run / "final.pt", map_location="cpu", weights_only=True)["state_dict"]
        curve = json.loads((run / "curve.json").read_text())
        rows[run.name] = {"metrics": _validate(state, run.name.startswith("official"), args), "curve": curve}

    print("| run | top-1 | top-5 | loss first/last | own val top-1 last | minutes |")
    print("|---|---|---|---|---|---|")
    for name, row in rows.items():
        m, curve = row["metrics"], row["curve"]
        print(
            f"| {name} | {m['top1']:.4f} | {m['top5']:.4f} | {curve['loss'][0]:.4f}/{curve['loss'][-1]:.4f} | "
            f"{curve['val_top1'][-1]:.4f} | {curve['seconds'] / 60:.1f} |"
        )
    groups: dict = {}
    for name, row in rows.items():
        if "-seed" in name:
            groups.setdefault(name.split("-seed")[0], []).append(row["metrics"])
    print("\nPer side and augmentation, over seeds: mean [min, max]")
    for group, members in groups.items():
        cells = []
        for k in ("top1", "top5"):
            values = [m[k] for m in members]
            cells.append(f"{k} {sum(values) / len(values):.4f} [{min(values):.4f}, {max(values):.4f}]")
        print(f"  {group} ({len(members)} runs): " + "; ".join(cells))
    print("\nLoss curve (epoch mean) and own validation top-1 per epoch:")
    for name, row in rows.items():
        curve = row["curve"]
        print(f"  {name}: loss " + " ".join(f"{v:.3f}" for v in curve["loss"]) + " | top-1 " + " ".join(f"{v:.3f}" for v in curve["val_top1"]))
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(rows, indent=1))
    return 0


def lifecycle(args) -> int:
    LibreYOLO26 = _libreyolo()
    from PIL import Image

    from libreyolo.data.classify_dataset import get_class_names
    from libreyolo.utils.serialization import validate_checkpoint_metadata

    run = {"data": args.data, "batch": 16, "imgsz": args.imgsz, "workers": args.workers, "project": str(args.root)}
    classes = get_class_names(args.data, split="train")
    report, ok = {}, True

    # Fine-tune 2 epochs; reload the checkpoint strictly; validate; predict.
    _load(args.weights).train(epochs=2, name="lifecycle-finetune", exist_ok=True, **run)
    last = args.root / "lifecycle-finetune" / "weights" / "last.pt"
    checkpoint = torch.load(last, map_location="cpu", weights_only=False)
    reloaded = _load(last)
    load = reloaded.model.load_state_dict(checkpoint["model"], strict=True)
    metrics = reloaded.val(data=args.data, batch=16, verbose=False, **_val_output(args))
    image = Image.open(Path(__file__).resolve().parents[1] / "libreyolo" / "assets" / "guggenheim-bilbao.jpg")
    predicted = reloaded.predict(image)
    report["finetune"] = {
        "task": reloaded.task,
        "checkpoint_task": checkpoint.get("task"),
        "checkpoint_keys": sorted(k for k in checkpoint if k not in ("model", "train_model", "ema", "optimizer")),
        "schema_errors": validate_checkpoint_metadata(checkpoint, strict=False),
        "strict_load_missing": len(load.missing_keys),
        "strict_load_unexpected": len(load.unexpected_keys),
        "classes": reloaded.nb_classes,
        "names": [reloaded.names[i] for i in range(reloaded.nb_classes)],
        "val_top1": float(metrics[_SCORES[0]]),
        "val_top5": float(metrics[_SCORES[1]]),
        "predict_probabilities": list(predicted.probs.data.shape),
        "predict_top1_name": reloaded.names[predicted.probs.top1],
    }
    ok &= not load.missing_keys and not load.unexpected_keys and not report["finetune"]["schema_errors"]
    ok &= reloaded.task == "classify" == checkpoint.get("task")
    ok &= reloaded.nb_classes == len(classes) and report["finetune"]["names"] == classes
    ok &= report["finetune"]["predict_probabilities"] == [len(classes)]

    # save(): the written checkpoint reloads to the same tensors, names and prediction.
    saved = _load(reloaded.save(str(args.root / "lifecycle-saved-cls.pt")))
    state, again = reloaded.model.state_dict(), saved.model.state_dict()
    report["save"] = {
        "task": saved.task,
        "tensors_equal": sum(torch.equal(again[key], value) for key, value in state.items()),
        "tensors": len(state),
        "names_equal": saved.names == reloaded.names,
        "eval_settings_equal": all(
            getattr(saved, name) == getattr(reloaded, name) for name in ("crop_pct", "interpolation", "norm_mean", "norm_std")
        ),
        "predict_max_abs": float((saved.predict(image).probs.data - predicted.probs.data).abs().max()),
    }
    ok &= saved.task == "classify" and report["save"]["tensors_equal"] == len(state) and report["save"]["names_equal"]
    ok &= report["save"]["eval_settings_equal"] and report["save"]["predict_max_abs"] == 0

    # A run of 3 epochs stopped after the first, then resume=True from its last.pt.
    try:
        _load(args.weights).train(epochs=3, name="lifecycle-resume", exist_ok=True, callbacks=_StopAfter(1), **run)
    except _Stopped:
        pass
    resume_last = args.root / "lifecycle-resume" / "weights" / "last.pt"
    epoch_stopped = int(torch.load(resume_last, map_location="cpu", weights_only=False)["epoch"])
    resumed = _load(resume_last).train(resume=True, workers=args.workers)
    epoch_resumed = int(torch.load(resume_last, map_location="cpu", weights_only=False)["epoch"])
    report["resume"] = {
        "last_epoch_after_stop": epoch_stopped,
        "epochs_run_after_resume": len(resumed["epoch_losses"]),
        "last_epoch_after_resume": epoch_resumed,
    }
    ok &= epoch_stopped == 0 and len(resumed["epoch_losses"]) == 2 and epoch_resumed == 2

    # From scratch: a fresh network, one short epoch.
    scratch = LibreYOLO26(size="n", task="classify").train(
        pretrained=False, epochs=1, name="lifecycle-scratch", exist_ok=True, **run
    )
    report["scratch"] = {"epoch_losses": scratch["epoch_losses"]}
    ok &= all(torch.isfinite(torch.tensor(scratch["epoch_losses"])))

    print(json.dumps(report, indent=1))
    print("LIFECYCLE OK" if ok else "LIFECYCLE FAILED")
    if args.json_out:
        Path(args.json_out).write_text(json.dumps({"report": report, "ok": ok}, indent=1))
    return 0 if ok else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    steps = parser.add_subparsers(dest="step", required=True)
    for name in ("official-train", "libreyolo-train", "libreyolo-replay", "evaluate", "lifecycle"):
        step = steps.add_parser(name)
        step.add_argument("--data", required=True, help="dataset root with train/ and val/, one folder per class")
        step.add_argument("--root", type=Path, default=Path("D:/claude-scratch/libreyolo26/cls/e2e"))
        step.add_argument("--imgsz", type=int, default=224)
        step.add_argument("--workers", type=int, default=2)
        step.add_argument("--json", dest="json_out")
        if name == "official-train":
            step.add_argument("--official", required=True)
            step.add_argument("--record", action="store_true", help="save the starting weights and every training batch")
        if name in ("libreyolo-train", "lifecycle"):
            step.add_argument("--weights", required=True, help="converted LibreYOLO26 classification checkpoint")
        if name == "libreyolo-replay":
            step.add_argument("--recorded", type=Path, required=True, help="a recorded official run's folder")
        if name.endswith(("train", "replay")):
            step.add_argument("--seed", type=int, default=0)
            step.add_argument("--epochs", type=int, default=8)
            step.add_argument("--batch", type=int, default=16)
            step.add_argument("--augment", choices=("default", "none"), default="default")
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    if args.step == "official-train":
        official_train(args)
        return 0
    if args.step == "libreyolo-train":
        libreyolo_train(args)
        return 0
    if args.step == "libreyolo-replay":
        libreyolo_replay(args)
        return 0
    if args.step == "evaluate":
        return evaluate(args)
    return lifecycle(args)


if __name__ == "__main__":
    sys.exit(main())
