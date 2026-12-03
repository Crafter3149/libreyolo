"""Unit tests for LibreYOLO26 classification (detection and segmentation are test_yolo26.py).

PR-gate safe: no real weights, no network. Numerical parity against the
official ``yolo26{n,s,m,l,x}-cls.pt`` is ``weights/parity_yolo26_classify.py``;
these tests pin the layout those checkpoints need, the key mapping and the
factory.
"""

from __future__ import annotations

from functools import lru_cache

import pytest
import torch

from libreyolo import LibreYOLO, LibreYOLO26
from libreyolo.data.imagenet import imagenet1k_names, imagenet1k_synset_list
from libreyolo.models.base import BaseModel
from libreyolo.models.yolo26.convert import (
    CLASSIFY_PREFIXES,
    convert_upstream,
    is_upstream_state_dict,
    readable_names,
    upstream_task,
    upstream_to_native_key,
)
from libreyolo.models.yolo26.nn import CLASSIFY_WIDTH, YOLO26_SIZES, LibreYOLO26Model, fused_network
from libreyolo.utils.serialization import wrap_libreyolo_checkpoint

pytestmark = [pytest.mark.unit, pytest.mark.yolo26]

# Parameter and state-tensor counts of the official yolo26{n,s,m,l,x}-cls.pt.
OFFICIAL_COUNTS = {
    "n": (2_812_104, 236),
    "s": (6_724_008, 236),
    "m": (11_634_216, 296),
    "l": (14_115_624, 494),
    "x": (29_637_064, 494),
}


@lru_cache(maxsize=None)
def _state_dict(size: str = "n", nb_classes: int = 1000) -> dict:
    torch.manual_seed(0)
    return LibreYOLO26Model(size, nb_classes=nb_classes, task="classify").state_dict()


def _official_layout(native: dict) -> dict:
    """Rename native keys back to the official ``model.<i>.`` names, in fp16."""
    inverse = {v: k for k, v in CLASSIFY_PREFIXES.items()}
    out = {}
    for key, value in native.items():
        prefix = next(p for p in inverse if key.startswith(p))
        out[inverse[prefix] + key[len(prefix):]] = value.half() if value.is_floating_point() else value
    return out


def _trained_batchnorm(model: LibreYOLO26Model) -> LibreYOLO26Model:
    for module in model.modules():
        if isinstance(module, torch.nn.BatchNorm2d):
            module.running_mean.uniform_(-0.5, 0.5)
            module.running_var.uniform_(0.5, 2.0)
    return model


# =============================================================================
# Network
# =============================================================================


@pytest.mark.parametrize("size", list(YOLO26_SIZES))
def test_every_size_has_the_official_parameter_layout(size):
    model = LibreYOLO26Model(size, nb_classes=1000, task="classify")
    n_params, n_tensors = OFFICIAL_COUNTS[size]
    assert sum(p.numel() for p in model.parameters()) == n_params
    assert len(model.state_dict()) == n_tensors


def test_the_network_has_neither_sppf_nor_neck():
    keys = _state_dict()
    assert not any(key.startswith(("backbone.sppf.", "neck.")) for key in keys)
    assert keys["head.conv.conv.weight"].shape == (CLASSIFY_WIDTH, YOLO26_SIZES["n"].channels(1024), 1, 1)
    assert keys["head.linear.weight"].shape == (1000, CLASSIFY_WIDTH)


@pytest.mark.parametrize(("task", "eps", "momentum"), [("classify", 1e-5, 0.1), ("detect", 1e-3, 0.03), ("segment", 1e-3, 0.03)])
def test_batch_norm_constants_follow_the_task(task, eps, momentum):
    norms = [m for m in LibreYOLO26Model("n", task=task).modules() if isinstance(m, torch.nn.BatchNorm2d)]
    assert norms and {(m.eps, m.momentum) for m in norms} == {(eps, momentum)}


def test_eval_forward_returns_the_softmax_of_its_logits():
    model = LibreYOLO26Model("n", nb_classes=7, task="classify").eval()
    with torch.no_grad():
        out = model(torch.rand(3, 3, 96, 96))
    assert set(out) == {"probs", "logits"}
    assert out["logits"].shape == (3, 7)
    assert torch.equal(out["probs"], out["logits"].softmax(1))


def test_training_forward_returns_logits_only():
    model = LibreYOLO26Model("n", nb_classes=7, task="classify").train()
    out = model(torch.rand(2, 3, 64, 64))
    assert set(out) == {"logits"} and out["logits"].shape == (2, 7)


def test_export_mode_returns_the_logits():
    model = LibreYOLO26Model("n", nb_classes=7, task="classify").eval()
    x = torch.rand(1, 3, 64, 64)
    with torch.no_grad():
        logits = model(x)["logits"]
        model.head.export = True
        assert torch.equal(model(x), logits)


def test_the_head_takes_no_branch_option():
    model = LibreYOLO26Model("n", nb_classes=7, task="classify").eval()
    with pytest.raises(TypeError, match="end2end"):
        model(torch.rand(1, 3, 64, 64), end2end=True)


def test_fused_network_computes_the_loaded_one():
    torch.manual_seed(0)
    model = _trained_batchnorm(LibreYOLO26Model("n", nb_classes=7, task="classify").eval())
    fused = fused_network(model)
    assert not any(isinstance(m, torch.nn.BatchNorm2d) for m in fused.modules())
    x = torch.rand(2, 3, 96, 96)
    with torch.no_grad():
        torch.testing.assert_close(fused(x)["logits"], model(x)["logits"], rtol=1e-4, atol=1e-4)


# =============================================================================
# Official layout and checkpoints
# =============================================================================


@pytest.mark.parametrize("size", list(YOLO26_SIZES))
def test_size_classes_and_task_from_tensors(size):
    sd = _state_dict(size)
    assert LibreYOLO26.detect_size(sd) == size
    assert LibreYOLO26.detect_nb_classes(sd) == 1000
    assert LibreYOLO26.detect_checkpoint_task(sd) == "classify"


@pytest.mark.parametrize(
    ("official", "native"),
    [
        ("model.0.conv.weight", "backbone.stem.conv.weight"),
        ("model.8.m.0.m.1.cv2.bn.running_var", "backbone.stage4.m.0.m.1.cv2.bn.running_var"),
        ("model.9.m.0.attn.qkv.conv.weight", "backbone.psa.m.0.attn.qkv.conv.weight"),
        ("model.10.conv.bn.num_batches_tracked", "head.conv.bn.num_batches_tracked"),
        ("model.10.linear.bias", "head.linear.bias"),
    ],
)
def test_official_keys_map_to_native_names(official, native):
    assert upstream_to_native_key(official, "classify") == native
    # Layer 9 is SPPF and layer 10 C2PSA in the detection layout.
    assert upstream_to_native_key(official, "detect") != native or official.startswith(("model.0.", "model.8."))


def test_convert_upstream_strict_loads_and_names_the_task():
    official = _official_layout(_state_dict())
    assert is_upstream_state_dict(official)
    assert upstream_task(official) == "classify"
    native = convert_upstream(official)
    assert all(v.dtype == torch.float32 for v in native.values() if v.is_floating_point())
    LibreYOLO26Model("n", nb_classes=1000, task="classify").load_state_dict(native, strict=True)


def test_upstream_recognizer_rejects_other_classifier_layouts():
    official = _official_layout(_state_dict())
    assert not is_upstream_state_dict({**official, "model.11.conv.weight": torch.zeros(1)})
    # A linear layer that does not read the head's convolution.
    assert not is_upstream_state_dict({**official, "model.10.linear.weight": torch.zeros(1000, 7)})
    # The head one layer earlier, as in classifiers without C2PSA.
    earlier = {key.replace("model.10.", "model.9."): value for key, value in official.items() if not key.startswith("model.9.")}
    assert not is_upstream_state_dict(earlier)
    assert not is_upstream_state_dict(_state_dict())


def test_exactly_one_family_claims_classification_tensors():
    sd = _state_dict()
    assert [cls for cls in BaseModel._registry if cls.can_load(sd)] == [LibreYOLO26]


def test_wordnet_ids_become_the_readable_imagenet_names():
    wordnet = dict(enumerate(imagenet1k_synset_list()))
    assert readable_names(wordnet) == imagenet1k_names()
    other = {0: "ok", 1: "scratch"}
    assert readable_names(other) == other
    assert readable_names({0: wordnet[1], 1: wordnet[0]}) == {0: wordnet[1], 1: wordnet[0]}


@pytest.mark.parametrize("source", ["checkpoint", "official state dict"])
def test_factory_loads_a_classification_checkpoint(tmp_path, source):
    if source == "checkpoint":
        path = tmp_path / "LibreYOLO26n-cls.pt"
        ckpt = wrap_libreyolo_checkpoint(
            _state_dict(), model_family="yolo26", size="n", task="classify",
            nc=1000, names=imagenet1k_names(), imgsz=224,
        )
        torch.save(ckpt, path)
    else:
        path = tmp_path / "yolo26n-cls-state.pt"
        torch.save(_official_layout(_state_dict()), path)

    model = LibreYOLO(str(path), device="cpu")
    assert type(model) is LibreYOLO26
    assert (model.size, model.nb_classes, model.task, model.input_size) == ("n", 1000, "classify", 224)
    assert model.names == imagenet1k_names()
    for key, value in model.model.state_dict().items():
        expected = _state_dict()[key]
        if source != "checkpoint" and expected.is_floating_point():
            expected = expected.half().float()  # the official layout holds fp16
        assert torch.equal(value, expected)


@pytest.mark.parametrize(("held", "asked"), [("classify", "detect"), ("detect", "classify"), ("segment", "classify")])
def test_loading_a_checkpoint_into_another_task_names_the_task_it_holds(held, asked):
    torch.manual_seed(0)
    state = LibreYOLO26Model("n", task=held).state_dict()
    with pytest.raises(RuntimeError, match=f"holds a {held} head"):
        LibreYOLO26(state, size="n", device="cpu", task=asked)


def test_the_class_count_defaults_to_the_task_s_official_one():
    assert LibreYOLO26(size="n", device="cpu", task="classify").nb_classes == 1000
    assert LibreYOLO26(size="n", device="cpu").nb_classes == 80
    assert LibreYOLO26(size="n", device="cpu", task="classify", nb_classes=3).nb_classes == 3


def test_missing_classification_weights_point_to_the_converter():
    with pytest.raises(FileNotFoundError, match="convert_yolo26_weights.py"):
        LibreYOLO26.get_download_url("LibreYOLO26n-cls.pt")


def test_port_constants_cover_the_task():
    assert LibreYOLO26.__dict__["SUPPORTED_TASKS"] == ("detect", "segment", "classify")
    assert LibreYOLO26.__dict__["TASK_INPUT_SIZES"]["classify"] == {size: 224 for size in YOLO26_SIZES}
    assert LibreYOLO26.detect_task_from_filename("LibreYOLO26s-cls.pt") == "classify"
