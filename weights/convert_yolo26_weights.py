"""Convert an official YOLO26 detection, segmentation or classification checkpoint to LibreYOLO format.

The official ``yolo26{n,s,m,l,x}.pt``, ``yolo26{n,s,m,l,x}-seg.pt`` and
``yolo26{n,s,m,l,x}-cls.pt`` files are pickles of Ultralytics model
objects, so reading them needs the ``ultralytics`` package, which LibreYOLO
does not depend on. Conversion is therefore two steps:

1. ``export`` (in an environment with ``ultralytics``; LibreYOLO not needed)
   writes the checkpoint's tensors as a plain state dict:

       python weights/convert_yolo26_weights.py export yolo26n.pt yolo26n-state.pt

2. ``convert`` (in the LibreYOLO environment; ``ultralytics`` not needed) maps
   the keys with the table in ``libreyolo/models/yolo26/convert.py``, casts to
   float32, strict-loads the result into a fresh native model and writes the
   LibreYOLO checkpoint:

       python weights/convert_yolo26_weights.py convert yolo26n-state.pt LibreYOLO26n.pt

The task is read from the tensors and written into the checkpoint, with the
task's input size; name a segmentation result with the ``-seg`` suffix
(``LibreYOLO26n-seg.pt``) and a classification result with ``-cls``
(``LibreYOLO26n-cls.pt``). The WordNet ids the official ImageNet classifiers
name their classes by become the readable ImageNet-1k names, in the same
order. Load the result by path: ``LibreYOLO("LibreYOLO26n.pt")``.
"""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import torch

from _conversion_utils import add_repo_root_to_path, save_checkpoint, wrap_libreyolo_checkpoint


def export_state_dict(official_path: str, output_path: str) -> None:
    """Write the tensors and class names of an official checkpoint as plain data."""
    checkpoint = torch.load(official_path, map_location="cpu", weights_only=False)
    model = checkpoint.get("ema") or checkpoint["model"]
    state_dict = {
        key: value.float() if value.is_floating_point() else value
        for key, value in model.state_dict().items()
    }
    names = {int(i): str(name) for i, name in dict(getattr(model, "names", {}) or {}).items()}
    out = Path(output_path)
    save_checkpoint({"state_dict": state_dict, "names": names, "source": Path(official_path).name}, out)
    print(f"Exported {len(state_dict)} tensors and {len(names)} class names to {out}")


def convert(state_path: str, output_path: str) -> dict:
    """Map an exported official state dict to a LibreYOLO26 checkpoint."""
    add_repo_root_to_path()
    from libreyolo.models.yolo26.convert import convert_upstream, is_upstream_state_dict, readable_names, upstream_task
    from libreyolo.models.yolo26.model import LibreYOLO26
    from libreyolo.models.yolo26.nn import LibreYOLO26Model
    from libreyolo.utils.serialization import build_class_names

    try:
        payload = torch.load(state_path, map_location="cpu", weights_only=True)
    except pickle.UnpicklingError as exc:
        raise SystemExit(
            f"{state_path} is not a plain state dict (an official checkpoint?). "
            "Run the 'export' step on it first, in an environment with ultralytics."
        ) from exc
    state_dict = payload.get("state_dict", payload)
    if not is_upstream_state_dict(state_dict):
        raise SystemExit(
            f"{state_path} does not hold an official YOLO26 detection, segmentation or classification state dict."
        )

    task = upstream_task(state_dict)
    native = convert_upstream(state_dict)
    size = LibreYOLO26.detect_size(native)
    nc = LibreYOLO26.detect_nb_classes(native)
    if size is None:
        raise SystemExit("The checkpoint matches no size in the YOLO26 size table.")
    model = LibreYOLO26Model(size=size, nb_classes=nc, task=task)
    model.load_state_dict(native, strict=True)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"size={size} nc={nc} task={task}: {len(native)} tensors strict-loaded, {n_params} parameters")

    names = readable_names(payload.get("names") or build_class_names(nc))
    wrapped = wrap_libreyolo_checkpoint(
        native,
        model_family="yolo26",
        size=size,
        nc=nc,
        names=names,
        task=task,
        imgsz=LibreYOLO26.TASK_INPUT_SIZES[task][size],
    )
    out = Path(output_path)
    tmp = out.with_suffix(out.suffix + ".tmp")
    save_checkpoint(wrapped, tmp)
    tmp.replace(out)
    print(f"Wrote {out}")
    return wrapped


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    steps = parser.add_subparsers(dest="step", required=True)
    export = steps.add_parser("export", help="official checkpoint -> plain state dict (needs ultralytics)")
    export.add_argument("official")
    export.add_argument("output")
    conv = steps.add_parser("convert", help="plain state dict -> LibreYOLO26 checkpoint")
    conv.add_argument("state")
    conv.add_argument("output")
    args = parser.parse_args()
    if args.step == "export":
        export_state_dict(args.official, args.output)
    else:
        convert(args.state, args.output)


if __name__ == "__main__":
    main()
