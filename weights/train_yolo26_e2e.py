"""End-to-end YOLO26 training: LibreYOLO26 against the official trainer, and the lifecycle.

Two environments, so the official package and LibreYOLO never share a
process. Every step writes into ``--root`` (one folder per run).

1. ``official-train`` (environment with ``ultralytics``): fine-tunes the
   official checkpoint with ``YOLO(...).train`` and writes the run, its
   per-epoch loss curve (``curve.json``) and the final EMA weights as a plain
   state dict (``final.pt``). Run it from the folder holding the official
   ``yolo26n.pt``: the official AMP check and nothing else may look it up.
2. ``libreyolo-train``: the same with ``LibreYOLO26(...).train`` from the
   converted checkpoint. ``official-train --record`` also saves every batch
   the official run trains on; ``libreyolo-replay`` then trains
   ``YOLO26Trainer`` on exactly those batches, which leaves the data pipeline
   as the only difference between the two runs.

   Both take ``--seed``, ``--epochs``, ``--batch``, ``--imgsz``,
   ``--workers`` and ``--augment``: ``default`` (each side's defaults) or
   ``none`` (no mosaic, colour jitter, flips, translation or scaling on
   either side: the closest like-for-like comparison).
3. ``evaluate`` (LibreYOLO): one evaluator for every run, ``LibreYOLO26.val``
   on ``--data`` (the official validator's defaults), for the starting
   weights and each run's final weights. Weights are rounded to float16
   first on both sides, as the official checkpoint stores them. Prints the
   loss curves and the final mAPs.
4. ``lifecycle`` (LibreYOLO): a short fine-tune; its checkpoint is reloaded
   strictly into a new model, validated and used to predict; a run stopped
   after one epoch is resumed with ``resume=True``; a network trained from
   scratch (``pretrained=False``) runs a few iterations.

       python weights/train_yolo26_e2e.py official-train --official yolo26n.pt --data coco128.yaml --seed 0
       python weights/train_yolo26_e2e.py libreyolo-train --weights LibreYOLO26n.pt --data coco128.yaml --seed 0
       python weights/train_yolo26_e2e.py evaluate --weights LibreYOLO26n.pt --data coco128.yaml
       python weights/train_yolo26_e2e.py lifecycle --weights LibreYOLO26n.pt --data coco128.yaml
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import torch

_NO_AUGMENT = {
    "official": {"mosaic": 0.0, "hsv_h": 0.0, "hsv_s": 0.0, "hsv_v": 0.0, "translate": 0.0, "scale": 0.0, "fliplr": 0.0},
    "libreyolo": {"mosaic": 0.0, "hsv_prob": 0.0, "fliplr": 0.0, "translate": 0.0, "mosaic_scale": (1.0, 1.0)},
}
_CURVE = ("box", "cls", "l1")


def _run_name(side: str, augment: str, seed: int) -> str:
    return f"{side}-{augment}-seed{seed}"


def official_train(args) -> None:
    from ultralytics import YOLO

    name = _run_name("official", args.augment, args.seed) + ("-recorded" if args.record else "")
    overrides = _NO_AUGMENT["official"] if args.augment == "none" else {}
    if args.record:
        overrides["trainer"] = _recording_trainer(args.root / name / "batches")
    start = time.time()
    YOLO(args.official).train(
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
        "loss": [{k: float(row[f"train/{k}_loss"]) for k in _CURVE} for row in clean],
        "val_mAP50_95": [float(row["metrics/mAP50-95(B)"]) for row in clean],
        "seconds": time.time() - start,
    }
    (run / "curve.json").write_text(json.dumps(curve, indent=1))
    _export_final(run)
    print(f"{name}: {len(rows)} epochs in {curve['seconds']:.0f}s; wrote {run / 'final.pt'}")


def _recording_trainer(folder: Path):
    """The official detection trainer, saving every batch it trains on (before
    the division by 255), in order, as tensors."""
    from ultralytics.models.yolo.detect import DetectionTrainer

    class RecordingTrainer(DetectionTrainer):
        recorded = 0

        def preprocess_batch(self, batch):
            if self.model.training:
                folder.mkdir(parents=True, exist_ok=True)
                torch.save(
                    {key: batch[key].clone() for key in ("img", "batch_idx", "cls", "bboxes")},
                    folder / f"{RecordingTrainer.recorded:05d}.pt",
                )
                RecordingTrainer.recorded += 1
            return super().preprocess_batch(batch)

    return RecordingTrainer


def _export_final(run: Path) -> None:
    """The final EMA weights as a plain float32 state dict (the finished
    official checkpoint keeps them under ``model``, a stopped one under ``ema``)."""
    checkpoint = torch.load(run / "weights" / "last.pt", map_location="cpu", weights_only=False)
    network = checkpoint.get("ema") or checkpoint["model"]
    torch.save({"state_dict": {k: v.float() for k, v in network.state_dict().items()}}, run / "final.pt")


def _libreyolo():
    from _conversion_utils import add_repo_root_to_path

    add_repo_root_to_path()
    from libreyolo import LibreYOLO26

    return LibreYOLO26


def libreyolo_train(args) -> None:
    LibreYOLO26 = _libreyolo()
    name = _run_name("libreyolo", args.augment, args.seed)
    overrides = _NO_AUGMENT["libreyolo"] if args.augment == "none" else {}
    start = time.time()
    results = LibreYOLO26(args.weights, size="n").train(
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
    run = args.root / name
    curve = {
        "loss": [{k: float(items[k]) for k in _CURVE} for items in results["epoch_loss_items"]],
        "val_mAP50_95": [float(m.get("metrics/mAP50-95", float("nan"))) for m in results["val_metrics"]],
        "seconds": time.time() - start,
    }
    (run / "curve.json").write_text(json.dumps(curve, indent=1))
    checkpoint = torch.load(run / "weights" / "last.pt", map_location="cpu", weights_only=False)
    torch.save({"state_dict": checkpoint["model"]}, run / "final.pt")
    print(f"{name}: {len(curve['loss'])} epochs in {curve['seconds']:.0f}s; wrote {run / 'final.pt'}")


def libreyolo_replay(args) -> None:
    """YOLO26Trainer on the batches a recorded official run trained on.

    Everything but the data pipeline is LibreYOLO's: the run starts from the
    same weights, sees the same images and boxes in the same order, and
    validates on ``--data`` every epoch. The official run used deterministic
    algorithms; so does this one.
    """
    import os

    LibreYOLO26 = _libreyolo()
    from libreyolo.models.yolo26.trainer import YOLO26Trainer

    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    files = sorted(args.batches.glob("*.pt"))
    per_epoch = len(files) // args.epochs
    name = f"libreyolo-replay-of-{args.batches.parent.name}"
    wrapper = LibreYOLO26(args.weights, size="n")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    trainer = YOLO26Trainer(
        model=wrapper.model,
        wrapper_model=wrapper,
        size="n",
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
            self.dataset = range(args.images)

        def __len__(self):
            return per_epoch

        def __iter__(self):
            start, self.epoch = self.epoch * per_epoch, self.epoch + 1
            for path in files[start : start + per_epoch]:
                yield _libreyolo_batch(torch.load(path, weights_only=True), device)

    def setup_data():
        trainer.num_classes = wrapper.nb_classes
        trainer.train_loader = Replay()
        return trainer.train_loader.dataset

    trainer._setup_data = setup_data
    start = time.time()
    results = trainer.train()
    run = args.root / name
    curve = {
        "loss": [{k: float(items[k]) for k in _CURVE} for items in results["epoch_loss_items"]],
        "val_mAP50_95": [float(m.get("metrics/mAP50-95", float("nan"))) for m in results["val_metrics"]],
        "seconds": time.time() - start,
    }
    (run / "curve.json").write_text(json.dumps(curve, indent=1))
    checkpoint = torch.load(run / "weights" / "last.pt", map_location="cpu", weights_only=False)
    torch.save({"state_dict": checkpoint["model"]}, run / "final.pt")
    print(f"{name}: {len(files)} batches, {args.epochs} epochs in {curve['seconds']:.0f}s; wrote {run / 'final.pt'}")


def _libreyolo_batch(batch: dict, device: str):
    """An official batch as LibreYOLO's trainer takes it: images in 0-1 (divided
    on the device, as the official trainer does) and padded normalized xyxy rows."""
    images = batch["img"].to(device).float() / 255
    index = batch["batch_idx"].long()
    count = int(index.bincount(minlength=len(images)).max()) if len(index) else 0
    targets = torch.zeros(len(images), max(count, 1), 5)
    targets[..., 0] = -1
    xywh = batch["bboxes"]
    xyxy = torch.cat((xywh[:, :2] - xywh[:, 2:] / 2, xywh[:, :2] + xywh[:, 2:] / 2), 1)
    for i in range(len(images)):
        rows = index == i
        targets[i, : int(rows.sum()), 0] = batch["cls"].view(-1)[rows]
        targets[i, : int(rows.sum()), 1:] = xyxy[rows]
    return images, targets, [images.shape[-2:]] * len(images), list(range(len(images)))


def _validate(LibreYOLO26, state: dict, args) -> dict:
    model = LibreYOLO26(None, size="n", device="cuda" if torch.cuda.is_available() else "cpu")
    model.model.load_state_dict({k: v.half().float() if v.is_floating_point() else v for k, v in state.items()}, strict=True)
    metrics = model.val(data=args.data, batch=16, verbose=False, **_val_output(args))
    return {"mAP50_95": float(metrics["metrics/mAP50-95"]), "mAP50": float(metrics["metrics/mAP50"])}


def evaluate(args) -> int:
    LibreYOLO26 = _libreyolo()
    from libreyolo.models.yolo26.convert import convert_upstream
    from libreyolo.utils.serialization import load_untrusted_torch_file

    start = load_untrusted_torch_file(args.weights, map_location="cpu", context="e2e evaluate")["model"]
    rows = {"start": {"metrics": _validate(LibreYOLO26, start, args)}}
    for run in sorted(p for p in args.root.iterdir() if (p / "final.pt").is_file()):
        state = torch.load(run / "final.pt", map_location="cpu", weights_only=True)["state_dict"]
        if run.name.startswith("official"):
            state = convert_upstream(state)
        curve = json.loads((run / "curve.json").read_text())
        rows[run.name] = {"metrics": _validate(LibreYOLO26, state, args), "curve": curve}

    epochs = max(len(r["curve"]["loss"]) for r in rows.values() if "curve" in r) if len(rows) > 1 else 0
    marks = sorted({0, epochs // 3, 2 * epochs // 3, epochs - 1} - {-1})
    print("| run | mAP50-95 | mAP50 | change vs start | box first/last | cls first/last | l1 first/last | minutes |")
    print("|---|---|---|---|---|---|---|---|")
    base = rows["start"]["metrics"]["mAP50_95"]
    for name, row in rows.items():
        m = row["metrics"]
        line = f"| {name} | {m['mAP50_95']:.4f} | {m['mAP50']:.4f} | {m['mAP50_95'] - base:+.4f} |"
        if "curve" in row:
            loss = row["curve"]["loss"]
            line += " " + " | ".join(f"{loss[0][k]:.4f}/{loss[-1][k]:.4f}" for k in _CURVE)
            line += f" | {row['curve']['seconds'] / 60:.1f} |"
        else:
            line += " - | - | - | - |"
        print(line)
    print(f"\nLoss curve (one-to-one branch terms, epoch mean) at epochs {[e + 1 for e in marks]}:")
    for name, row in rows.items():
        if "curve" in row:
            loss = row["curve"]["loss"]
            print(f"  {name}: " + "; ".join(
                f"e{e + 1} " + "/".join(f"{loss[e][k]:.3f}" for k in _CURVE) for e in marks if e < len(loss)
            ))
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(rows, indent=1))
    return 0


def _val_output(args) -> dict:
    return {"workers": args.workers, "project": str(args.root / "val"), "exist_ok": True}


def lifecycle(args) -> int:
    LibreYOLO26 = _libreyolo()
    from PIL import Image

    from libreyolo.utils.serialization import validate_checkpoint_metadata

    run = {"data": args.data, "batch": 16, "imgsz": args.imgsz, "workers": args.workers, "project": str(args.root)}
    report, ok = {}, True

    # Fine-tune 2 epochs; reload the checkpoint strictly; validate; predict.
    LibreYOLO26(args.weights, size="n").train(epochs=2, name="lifecycle-finetune", exist_ok=True, **run)
    last = args.root / "lifecycle-finetune" / "weights" / "last.pt"
    checkpoint = torch.load(last, map_location="cpu", weights_only=False)
    reloaded = LibreYOLO26(str(last), size="n")
    load = reloaded.model.load_state_dict(checkpoint["model"], strict=True)
    metrics = reloaded.val(data=args.data, batch=16, verbose=False, **_val_output(args))
    image = Image.open(Path(__file__).resolve().parents[1] / "libreyolo" / "assets" / "guggenheim-bilbao.jpg")
    detections = len(reloaded.predict(image).boxes)
    report["finetune"] = {
        "checkpoint_keys": sorted(k for k in checkpoint if k not in ("model", "train_model", "ema", "optimizer")),
        "schema_errors": validate_checkpoint_metadata(checkpoint, strict=False),
        "strict_load_missing": len(load.missing_keys),
        "strict_load_unexpected": len(load.unexpected_keys),
        "val_mAP50_95": float(metrics["metrics/mAP50-95"]),
        "predict_detections": detections,
    }
    ok &= not load.missing_keys and not load.unexpected_keys and detections > 0
    ok &= not report["finetune"]["schema_errors"]

    # A run of 3 epochs stopped after the first, then resume=True from its last.pt.
    try:
        LibreYOLO26(args.weights, size="n").train(
            epochs=3, name="lifecycle-resume", exist_ok=True, callbacks=_StopAfter(1), **run
        )
    except _Stopped:
        pass
    resume_last = args.root / "lifecycle-resume" / "weights" / "last.pt"
    epoch_stopped = int(torch.load(resume_last, map_location="cpu", weights_only=False)["epoch"])
    resumed = LibreYOLO26(str(resume_last), size="n").train(resume=True, workers=args.workers)
    epoch_resumed = int(torch.load(resume_last, map_location="cpu", weights_only=False)["epoch"])
    report["resume"] = {
        "last_epoch_after_stop": epoch_stopped,
        "epochs_run_after_resume": len(resumed["epoch_losses"]),
        "last_epoch_after_resume": epoch_resumed,
    }
    ok &= epoch_stopped == 0 and len(resumed["epoch_losses"]) == 2 and epoch_resumed == 2

    # From scratch: a fresh network, a few iterations (one short epoch).
    scratch = LibreYOLO26(size="n").train(pretrained=False, epochs=1, name="lifecycle-scratch", exist_ok=True, **run)
    report["scratch"] = {"epoch_losses": scratch["epoch_losses"]}
    ok &= all(torch.isfinite(torch.tensor(scratch["epoch_losses"])))

    print(json.dumps(report, indent=1))
    print("LIFECYCLE OK" if ok else "LIFECYCLE FAILED")
    if args.json_out:
        Path(args.json_out).write_text(json.dumps({"report": report, "ok": ok}, indent=1))
    return 0 if ok else 1


class _StopAfter:
    """A training callback that raises after ``epochs`` epochs, as a crash would."""

    def __init__(self, epochs: int):
        self.epochs = epochs

    def on_train_epoch_end(self, event) -> None:
        if event.epoch + 1 >= self.epochs:
            raise _Stopped


class _Stopped(Exception):
    pass


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    steps = parser.add_subparsers(dest="step", required=True)
    for name in ("official-train", "libreyolo-train", "libreyolo-replay", "evaluate", "lifecycle"):
        step = steps.add_parser(name)
        step.add_argument("--data", required=True, help="dataset YAML with absolute paths")
        step.add_argument("--root", type=Path, default=Path("D:/claude-scratch/libreyolo26/train/e2e"))
        step.add_argument("--imgsz", type=int, default=640)
        step.add_argument("--workers", type=int, default=2)
        step.add_argument("--json", dest="json_out")
        if name == "official-train":
            step.add_argument("--official", required=True)
        else:
            step.add_argument("--weights", required=True, help="converted LibreYOLO26n checkpoint")
        if name == "official-train":
            step.add_argument("--record", action="store_true", help="save every training batch")
        if name == "libreyolo-replay":
            step.add_argument("--batches", type=Path, required=True, help="a recorded official run's batches folder")
            step.add_argument("--images", type=int, default=128, help="training images of the recorded run")
        if name.endswith(("train", "replay")):
            step.add_argument("--seed", type=int, default=0)
            step.add_argument("--epochs", type=int, default=30)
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
