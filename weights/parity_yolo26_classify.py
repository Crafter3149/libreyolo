"""Parity of LibreYOLO26 classification with the official YOLO26 classification models.

Two environments, so the official package and LibreYOLO never share a
process. Steps marked (ref) need ``ultralytics`` and do not import LibreYOLO;
the others run in the LibreYOLO environment.

The network, on fixed tensors:

0. (ref) ``reference-raw`` runs the network the official predictor and
   validator build (AutoBackend: Conv+BatchNorm fused on the device, the
   memory layout it picks there) and its single-factor variants (unfused,
   contiguous layout) on fixed uint8 inputs, on CPU and CUDA: the repository
   sample image and seeded COCO val2017 images through the official
   classification transform, one of them at another input size, a batch of
   16 and seeded noise. It stores the probabilities and logits with the
   parameter and tensor counts, the BatchNorm count, the layout and the CPU
   thread count.
   ``compare-raw`` strict-loads the converted checkpoint, compares the
   counts, and runs LibreYOLO26 fused and unfused on the same tensors: fused
   must equal the official network bit for bit, unfused the official unfused
   contiguous one, and each negative row (one factor changed: fusion, layout,
   CPU thread count, the batch-norm ``eps`` of the detection models) must
   differ where its factor applies.

       python weights/parity_yolo26_classify.py reference-raw --official yolo26n-cls.pt --coco coco --out raw-n.pt
       python weights/parity_yolo26_classify.py compare-raw --ref raw-n.pt --weights LibreYOLO26n-cls.pt

TF32 is disabled on both sides.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

from parity_yolo26_predict import _fp32_only, _network_record, _select_images

_RAW_KEYS = ("probs", "logits")
_BATCH = 16


# =============================================================================
# Raw network outputs on fixed tensors: official fused network vs LibreYOLO26
# =============================================================================


def _raw_inputs(coco: Path, seed: int) -> list:
    """Named uint8 ``(B, 3, S, S)`` RGB inputs drawn by the official classification transform."""
    import torchvision.transforms as T
    from PIL import Image
    from ultralytics.data.augment import classify_transforms
    from ultralytics.utils.patches import imread

    files = _select_images(coco, _BATCH, seed)

    def crop(file: Path, size: int) -> torch.Tensor:
        resize, center_crop = classify_transforms(size).transforms[:2]
        rgb = Image.fromarray(imread(str(file))[..., ::-1].copy())
        return T.functional.pil_to_tensor(center_crop(resize(rgb)))

    generator = torch.Generator().manual_seed(seed)
    return [
        {"name": f"{files[0].name} 224", "x": crop(files[0], 224)[None]},
        {"name": f"{files[1].name} 224", "x": crop(files[1], 224)[None]},
        {"name": f"{files[2].name} 320", "x": crop(files[2], 320)[None]},
        {"name": f"batch {_BATCH} 224", "x": torch.stack([crop(f, 224) for f in files[1:]])},
        {"name": "noise 224", "x": torch.randint(0, 256, (1, 3, 224, 224), generator=generator, dtype=torch.uint8)},
    ]


def reference_raw(official: str, coco: Path, seed: int, devices: list[str], out: str) -> None:
    """(ref) Probabilities and logits of the network the official predictor and
    validator run, and of the single-factor variants."""
    import os

    os.environ.setdefault("YOLO_AUTOINSTALL", "False")
    import ultralytics
    from ultralytics.nn.autobackend import AutoBackend

    _fp32_only()
    inputs = _raw_inputs(coco, seed)
    variants = {
        "official": {"fuse": True},
        "unfused": {"fuse": False},
        "fused_contiguous": {"fuse": True, "channels_last": False},
        "unfused_contiguous": {"fuse": False, "channels_last": False},
    }
    runs: dict = {}
    counts: dict = {}
    for device in devices:
        for variant, extra in variants.items():
            backend = AutoBackend(official, device=torch.device(device), verbose=False, **extra)
            net = backend.model.eval()
            if variant.startswith("unfused"):
                counts = {
                    "n_params": sum(p.numel() for p in net.parameters()),
                    "n_tensors": len(net.state_dict()),
                    "batchnorm_eps": sorted({m.eps for m in net.modules() if isinstance(m, torch.nn.BatchNorm2d)}),
                }
            outputs = []
            for item in inputs:
                with torch.no_grad():
                    probs, logits = net(item["x"].to(device).float() / 255)
                outputs.append({"probs": probs.cpu(), "logits": logits.cpu()})
            # On CPU the official loader sets torch's thread count, and CPU
            # convolutions round differently per thread count.
            runs[(device, variant)] = {
                "network": _network_record(net),
                "threads": torch.get_num_threads(),
                "outputs": outputs,
            }
            print(device, variant, runs[(device, variant)]["network"], "threads", torch.get_num_threads())
            del backend, net
    bundle = {
        "official": Path(official).name,
        "inputs": inputs,
        "runs": runs,
        **counts,
        "versions": {"torch": str(torch.__version__), "ultralytics": str(ultralytics.__version__)},
    }
    torch.save(bundle, out)
    print(f"Wrote {out}: {len(inputs)} inputs, {len(runs)} runs, {counts}")


def _raw_rows(device: str, run: dict, default_threads: int) -> list:
    """``(LibreYOLO26 setting, threads, official run, expected)`` rows for one device.

    The first two must be equal bit for bit. The others are negative checks
    and single factors: each changes one thing that separates two networks
    and must differ where it applies.
    """
    threads = run["threads"]
    rows = [
        ("fused", threads, "official", "equal"),
        ("unfused", threads, "unfused_contiguous", "equal"),
        ("unfused", threads, "official", "differ"),
        ("fused", threads, "fused_contiguous", "differ" if run["network"]["channels_last"] else "equal"),
        ("fused, detection batch-norm eps", threads, "official", "differ"),
        ("unfused, detection batch-norm eps", threads, "unfused_contiguous", "differ"),
    ]
    if device == "cpu" and default_threads != threads:
        rows.append(("fused", default_threads, "official", "differ"))
    return rows


def _libre_raw(model, inputs: list, device: str, setting: str, threads: int) -> list:
    """LibreYOLO26 probabilities and logits for ``inputs`` under one setting."""
    import dataclasses

    from libreyolo.models.yolo26 import nn as yolo26_nn

    model.fuse = setting.startswith("fused")
    network = yolo26_nn.HEADS[model.task]
    previous = torch.get_num_threads()
    torch.set_num_threads(threads)
    try:
        if "detection batch-norm eps" in setting:
            # Negative: the eps of the detection and segmentation networks.
            detection = yolo26_nn.HEADS["detect"]
            yolo26_nn.HEADS[model.task] = dataclasses.replace(network, bn_eps=detection.bn_eps)
            net = yolo26_nn.LibreYOLO26Model(model.size, model.nb_classes, model.task).to(device)
            net.load_state_dict(model.model.state_dict())
            net = yolo26_nn.fused_network(net) if model.fuse else net.eval()
        else:
            net = model.inference_network()
        outs = []
        with torch.no_grad():
            for item in inputs:
                out = net(item["x"].to(device).float() / 255)
                outs.append({key: out[key].cpu() for key in _RAW_KEYS})
    finally:
        yolo26_nn.HEADS[model.task] = network
        torch.set_num_threads(previous)
    return outs


def compare_raw(ref_path: str, weights: str) -> int:
    from _conversion_utils import add_repo_root_to_path

    add_repo_root_to_path()
    from libreyolo import LibreYOLO
    from libreyolo.utils.serialization import load_untrusted_torch_file

    _fp32_only()
    ref = torch.load(ref_path, map_location="cpu", weights_only=False)
    devices = sorted({device for device, _ in ref["runs"]})
    default_threads = torch.get_num_threads()

    model = LibreYOLO(weights, device="cpu")
    checkpoint = load_untrusted_torch_file(weights, map_location="cpu", context="parity")
    load = model.model.load_state_dict(checkpoint["model"], strict=True)
    eps = sorted({m.eps for m in model.model.modules() if isinstance(m, torch.nn.BatchNorm2d)})
    counts = {
        "family": model.family,
        "task": model.task,
        "size": model.size,
        "missing": len(load.missing_keys),
        "unexpected": len(load.unexpected_keys),
        "n_params": sum(p.numel() for p in model.model.parameters()),
        "n_params_ref": ref["n_params"],
        "n_tensors": len(model.model.state_dict()),
        "n_tensors_ref": ref["n_tensors"],
        "batchnorm_eps": eps,
        "batchnorm_eps_ref": ref["batchnorm_eps"],
    }
    ok = (
        model.family == "yolo26"
        and model.task == "classify"
        and not load.missing_keys
        and not load.unexpected_keys
        and counts["n_params"] == ref["n_params"]
        and counts["n_tensors"] == ref["n_tensors"]
        and eps == ref["batchnorm_eps"]
    )
    print(f"load: {counts} -> {'ok' if ok else 'FAIL'}")
    print(
        f"reference {ref['official']} ({ref['versions']}), here torch {torch.__version__}, "
        f"default threads {default_threads}"
    )
    print(
        "| device | LibreYOLO26 | threads | official run | inputs | max abs probabilities | max abs logits "
        "| top-1 equal | expected | result |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|")
    for device in devices:
        model = LibreYOLO(weights, device=device)
        official = ref["runs"][(device, "official")]
        ours: dict = {}
        for setting, threads, variant, expected in _raw_rows(device, official, default_threads):
            if (setting, threads) not in ours:
                ours[(setting, threads)] = _libre_raw(model, ref["inputs"], device, setting, threads)
            pairs = list(zip(ours[(setting, threads)], ref["runs"][(device, variant)]["outputs"]))
            diff = {
                key: max(
                    float((o[key] - t[key]).abs().max()) if o[key].shape == t[key].shape else float("inf")
                    for o, t in pairs
                )
                for key in _RAW_KEYS
            }
            top1 = sum(int((o["probs"].argmax(1) == t["probs"].argmax(1)).sum()) for o, t in pairs)
            images = sum(len(t["probs"]) for _, t in pairs)
            passed = all(v == 0 for v in diff.values()) == (expected == "equal")
            ok &= passed
            print(
                f"| {device} | {setting} | {threads} | {variant} | {len(pairs)} | {diff['probs']:.3g} | "
                f"{diff['logits']:.3g} | {top1}/{images} | {expected} | {'ok' if passed else 'FAIL'} |"
            )
        del model
    print("RAW PARITY OK" if ok else "RAW PARITY: rows marked FAIL")
    return 0 if ok else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    steps = parser.add_subparsers(dest="step", required=True)

    p = steps.add_parser("reference-raw", help="(ref) official network outputs on fixed tensors")
    p.add_argument("--official", required=True, help="official yolo26{n,s,m,l,x}-cls.pt")
    p.add_argument("--coco", type=Path, required=True, help="folder with images/val2017 and annotations/")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--devices", nargs="+", default=["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
    p.add_argument("--out", required=True)

    p = steps.add_parser("compare-raw", help="LibreYOLO26 on the tensors of a reference-raw bundle")
    p.add_argument("--ref", required=True)
    p.add_argument("--weights", required=True, help="converted LibreYOLO26 classification checkpoint")

    args = parser.parse_args()
    if args.step == "reference-raw":
        reference_raw(args.official, args.coco, args.seed, args.devices, args.out)
        return 0
    return compare_raw(args.ref, args.weights)


if __name__ == "__main__":
    sys.exit(main())
