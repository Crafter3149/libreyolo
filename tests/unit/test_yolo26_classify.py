"""Unit tests for LibreYOLO26 classification (detection and segmentation are test_yolo26.py).

PR-gate safe: no real weights, no network. Numerical parity against the
official ``yolo26{n,s,m,l,x}-cls.pt`` is ``weights/parity_yolo26_classify.py``;
these tests pin the layout those checkpoints need, the key mapping, the
factory, the input and output of ``predict()``, the labels and scores of
``val()``, the loss and entry point of ``train()`` and what ``export()``
writes for the backends.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pytest
import torch
from PIL import Image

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
from libreyolo.models.yolo26.config import YOLO26ClassifyConfig, YOLO26Config
from libreyolo.models.yolo26.loss import YOLO26ClassifyLoss
from libreyolo.models.yolo26.nn import CLASSIFY_WIDTH, YOLO26_SIZES, LibreYOLO26Model, fused_network
from libreyolo.models.yolo26.optim import build_optimizer, choose_optimizer
from libreyolo.models.yolo26.trainer import YOLO26ClassifyTrainer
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


# =============================================================================
# predict(): the official center crop, the head's softmax, no detection options
# =============================================================================


def _random_model(nb_classes: int = 5, **kwargs) -> LibreYOLO26:
    torch.manual_seed(0)
    model = LibreYOLO26(size="n", nb_classes=nb_classes, device="cpu", task="classify", **kwargs)
    _trained_batchnorm(model.model)
    model.model.eval()
    return model


def _image(width: int, height: int) -> Image.Image:
    return Image.fromarray((np.random.default_rng(0).random((height, width, 3)) * 255).astype(np.uint8))


def test_predict_returns_probabilities_and_no_boxes():
    model = _random_model()
    result = model.predict(_image(500, 360))
    assert result.boxes is None and result.masks is None
    assert result.probs.data.shape == (5,)
    assert float(result.probs.data.sum()) == pytest.approx(1.0, abs=1e-5)
    assert result.probs.top1 == int(result.probs.data.argmax())
    assert result.orig_shape == (360, 500)


def test_the_input_is_the_center_square_of_the_image_at_0_to_1_rgb():
    # 448 x 224: the shorter side already has the input size, so nothing is
    # resized and the crop is the middle 224 columns.
    pixels = np.zeros((224, 448, 3), dtype=np.uint8)
    pixels[:, :112] = (255, 0, 0)
    pixels[:, 112:336] = (0, 51, 0)
    pixels[:, 336:] = (0, 0, 255)
    tensor, _, original_size, placement = _random_model()._preprocess(Image.fromarray(pixels))
    assert tensor.shape == (1, 3, 224, 224) and tensor.dtype == torch.float32
    assert original_size == (448, 224) and placement is None
    expected = torch.zeros(1, 3, 224, 224)
    expected[:, 1] = 51 / 255
    assert torch.equal(tensor, expected)


def test_the_shorter_side_is_resized_to_the_input_size_before_the_crop():
    pixels = np.zeros((100, 300, 3), dtype=np.uint8)
    pixels[:, 100:200] = 255  # the middle third, which is the center square
    tensor = _random_model()._preprocess(Image.fromarray(pixels))[0]
    assert tensor.shape == (1, 3, 224, 224)
    # Away from the square's left and right edges the bilinear resize sees white only.
    assert torch.equal(tensor[..., 8:-8], torch.ones(1, 3, 224, 208))


def test_numpy_bgr_input_is_read_as_bgr():
    model = _random_model()
    bgr = np.zeros((224, 224, 3), dtype=np.uint8)
    bgr[..., 0] = 255
    tensor = model._preprocess(bgr)[0]
    assert tensor[0, :, 0, 0].tolist() == [0.0, 0.0, 1.0]


def test_predict_builds_its_input_from_the_declared_eval_settings():
    model = _random_model()
    assert (model.crop_pct, model.interpolation) == (1.0, "bilinear")
    assert (model.norm_mean, model.norm_std) == ((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
    image = _image(320, 256)
    default = model._preprocess(image)[0]
    assert torch.equal(default, model._get_eval_transform(224)(image)[None])
    model.interpolation = "bicubic"
    assert not torch.equal(model._preprocess(image)[0], default)


def test_a_detection_model_declares_no_classification_eval_settings():
    model = LibreYOLO26(size="n", device="cpu")
    assert not any(hasattr(model, name) for name in ("crop_pct", "interpolation", "norm_mean", "norm_std"))


def test_the_result_is_the_softmax_the_network_computed():
    model = _random_model()
    x = model._preprocess(_image(300, 300))[0]
    with torch.no_grad():
        output = model._forward(x)
    result = model._postprocess(output, 0.25, 0.5, (300, 300), ratio=None)
    assert set(result) == {"probs"}
    assert torch.equal(result["probs"], output["probs"][0])


def test_inference_runs_the_fused_network_unless_fuse_is_off():
    model = _random_model()
    fused = model.inference_network()
    assert fused is not model.model
    assert not any(isinstance(m, torch.nn.BatchNorm2d) for m in fused.modules())
    x = torch.rand(1, 3, 224, 224)
    with torch.no_grad():
        torch.testing.assert_close(model._forward(x)["logits"], model.model(x)["logits"], rtol=1e-4, atol=1e-4)
    model.fuse = False
    assert model.inference_network() is model.model


def test_a_list_of_images_gets_one_result_each():
    model = _random_model()
    results = model.predict([_image(300, 240), _image(240, 300), _image(224, 224)], batch=2)
    assert [r.probs.data.shape for r in results] == [(5,)] * 3
    assert [r.orig_shape for r in results] == [(240, 300), (300, 240), (224, 224)]


def test_hook_layers_are_the_backbone_s():
    assert _random_model().get_available_layer_names() == ["backbone_psa", "backbone_stage2", "backbone_stage3"]


@pytest.mark.parametrize("value", [True, False])
def test_end2end_is_refused(value):
    with pytest.raises(ValueError, match="end2end is an option of the YOLO26 detection head"):
        LibreYOLO26(size="n", device="cpu", task="classify", end2end=value)
    model = _random_model()
    assert model.end2end is None
    with pytest.raises(ValueError, match="a classify model has no such head"):
        model.end2end = value
    model.end2end = None


# =============================================================================
# val(): top-1 and top-5 over a folder-per-class split
# =============================================================================


def _folder_dataset(root, classes, per_class: int = 2, size=(96, 80)):
    """A folder-per-class dataset: ``per_class`` images per class in ``train`` and ``val``."""
    rng = np.random.default_rng(0)
    for split in ("train", "val"):
        for name in classes:
            folder = root / split / name
            folder.mkdir(parents=True)
            for i in range(per_class):
                Image.fromarray(rng.integers(0, 255, (size[1], size[0], 3), dtype=np.uint8)).save(folder / f"{i}.jpg")
    return str(root)


def _always_predicting(model: LibreYOLO26, index: int) -> LibreYOLO26:
    """``model`` with a head that scores class ``index`` first and ``index + 1`` second on any image."""
    with torch.no_grad():
        linear = model.model.head.linear
        linear.weight.zero_()
        linear.bias.zero_()
        linear.bias[index], linear.bias[index + 1] = 5.0, 1.0
    return model


def test_val_scores_top1_and_top5_and_the_official_fitness(tmp_path):
    data = _folder_dataset(tmp_path / "data", [f"c{i}" for i in range(8)])
    model = _always_predicting(_random_model(nb_classes=8), 2)
    metrics = model.val(data=data, batch=4, workers=0, device="cpu", project=str(tmp_path / "val"), plots=False)
    # Every image gets class 2 first and class 3 second; four more classes complete the five.
    assert metrics["metrics/accuracy_top1"] == pytest.approx(1 / 8)
    assert 2 / 8 <= metrics["metrics/accuracy_top5"] <= 5 / 8
    assert metrics["fitness"] == pytest.approx((metrics["metrics/accuracy_top1"] + metrics["metrics/accuracy_top5"]) / 2)


def test_val_maps_wordnet_folders_onto_the_imagenet_indices(tmp_path):
    synsets = imagenet1k_synset_list()
    data = _folder_dataset(tmp_path / "data", [synsets[5], synsets[700]])
    model = _random_model(nb_classes=1000)
    model.names = imagenet1k_names()
    _always_predicting(model, 700)
    metrics = model.val(data=data, batch=4, workers=0, device="cpu", project=str(tmp_path / "val"), plots=False)
    # The labels are 5 and 700, not the folder positions 0 and 1.
    assert metrics["metrics/accuracy_top1"] == pytest.approx(0.5)


def test_val_reads_the_images_through_the_declared_eval_settings(tmp_path, monkeypatch):
    data = _folder_dataset(tmp_path / "data", ["a", "b"], per_class=1)
    model = _random_model(nb_classes=2)
    batches = []
    forward = model._forward
    monkeypatch.setattr(model, "_forward", lambda x: batches.append(x.cpu()) or forward(x))
    model.val(data=data, batch=4, workers=0, device="cpu", project=str(tmp_path / "val"), plots=False)
    files = sorted((tmp_path / "data" / "val").glob("*/*.jpg"))
    expected = torch.stack([model._preprocess(str(f))[0][0] for f in files])
    # The batches before the last one are the validator's warmup.
    assert torch.equal(batches[-1], expected)


@pytest.mark.parametrize("rect", [True, False])
def test_rect_is_refused_in_val(tmp_path, rect):
    with pytest.raises(ValueError, match="rect is an option of the YOLO26 detection head"):
        _random_model().val(data=str(tmp_path), rect=rect)


# =============================================================================
# train(): cross-entropy on the YOLO26 step
# =============================================================================


def test_the_loss_is_the_mean_cross_entropy_of_the_batch():
    logits = torch.tensor([[2.0, 0.0, -1.0], [0.5, 0.5, 0.5]], requires_grad=True)
    targets = torch.tensor([0, 2])
    out = YOLO26ClassifyLoss()({"logits": logits}, targets)
    expected = -(logits.log_softmax(1)[0, 0] + logits.log_softmax(1)[1, 2]) / 2
    torch.testing.assert_close(out["total_loss"], expected)
    assert out["loss"].item() == pytest.approx(expected.item()) and not out["loss"].requires_grad
    # Twice the batch, the same loss: it is a mean, not the detection loss's sum over images.
    doubled = YOLO26ClassifyLoss()({"logits": logits.repeat(2, 1)}, targets.repeat(2))
    torch.testing.assert_close(doubled["total_loss"], expected)


def test_class_weights_give_the_weighted_mean():
    logits = torch.tensor([[2.0, 0.0], [0.0, 1.0]])
    targets = torch.tensor([0, 1])
    weights = torch.tensor([3.0, 1.0])
    out = YOLO26ClassifyLoss()({"logits": logits}, targets, weights)
    per_image = -logits.log_softmax(1)[[0, 1], targets]
    torch.testing.assert_close(out["total_loss"], (per_image * weights).sum() / weights.sum())


def test_class_probability_targets_are_accepted():
    logits = torch.tensor([[2.0, 0.0, -1.0]])
    soft = torch.tensor([[0.7, 0.3, 0.0]])
    out = YOLO26ClassifyLoss()({"logits": logits}, soft)
    torch.testing.assert_close(out["total_loss"], -(soft * logits.log_softmax(1)).sum())


def test_the_classification_config_carries_the_official_defaults():
    config = YOLO26ClassifyConfig()
    assert (config.imgsz, config.scale, config.flip_prob) == (224, (0.5, 1.0), 0.5)
    assert (config.auto_augment, config.erasing, config.no_aug_epochs, config.dropout) == ("randaugment", 0.4, 0, 0.0)
    # The step is the detection one.
    base = YOLO26Config()
    step = ("optimizer", "lr0", "lrf", "momentum", "weight_decay", "warmup_epochs", "warmup_bias_lr", "nbs", "clip_max_norm", "ema_decay")
    assert all(getattr(config, name) == getattr(base, name) for name in step)


def test_musgd_has_no_boosted_group_without_class_towers():
    model = LibreYOLO26Model("n", nb_classes=4, task="classify")
    optimizer = build_optimizer(model, choose_optimizer("musgd", 0.01, 0.9, num_classes=4, iterations=1), 5e-4)
    boosted = [g for g in optimizer.param_groups if g["lr"] != 0.01]
    assert all(not g["params"] for g in boosted)
    assert sum(len(g["params"]) for g in optimizer.param_groups) == len(list(model.parameters()))


def test_train_writes_a_checkpoint_that_reloads_validates_predicts_and_resumes(tmp_path):
    torch.manual_seed(0)
    data = _folder_dataset(tmp_path / "data", ["ok", "scratch", "dent"], per_class=4)
    run = {"project": str(tmp_path / "runs"), "name": "run", "workers": 0, "device": "cpu"}
    model = LibreYOLO26(size="n", device="cpu", task="classify")
    results = model.train(data=data, epochs=1, batch=4, imgsz=64, dropout=0.2, exist_ok=True, **run)
    assert len(results["epoch_losses"]) == 1 and np.isfinite(results["epoch_losses"][0])
    assert results["epoch_loss_items"][0].keys() == {"loss"}
    last = tmp_path / "runs" / "run" / "weights" / "last.pt"
    checkpoint = torch.load(last, map_location="cpu", weights_only=False)
    assert (checkpoint["model_family"], checkpoint["task"], checkpoint["epoch"]) == ("yolo26", "classify", 0)
    assert checkpoint["nc"] == 3 and checkpoint["names"] == {0: "dent", 1: "ok", 2: "scratch"}
    assert checkpoint["config"]["optimizer"] == "adamw"  # what "auto" chose, so a resume rebuilds it
    assert checkpoint["model"]["head.linear.weight"].shape == (3, 1280)

    trained = LibreYOLO26(str(last), size="n", device="cpu", task="classify")
    assert trained.nb_classes == 3 and trained.names == {0: "dent", 1: "ok", 2: "scratch"}
    trained.model.load_state_dict(checkpoint["model"], strict=True)
    assert trained.predict(Image.new("RGB", (128, 96))).probs.data.shape == (3,)
    metrics = trained.val(data=data, batch=4, workers=0, device="cpu", project=str(tmp_path / "val"), plots=False)
    assert 0.0 <= metrics["metrics/accuracy_top1"] <= 1.0

    resumed = trained.train(resume=True, epochs=2, workers=0, device="cpu")
    assert len(resumed["epoch_losses"]) == 1
    assert torch.load(last, map_location="cpu", weights_only=False)["epoch"] == 1


def test_training_draws_the_images_without_imagenet_normalization(tmp_path, monkeypatch):
    data = _folder_dataset(tmp_path / "data", ["a", "b"], per_class=4)
    model = LibreYOLO26(size="n", device="cpu", task="classify")
    seen = []
    forward = YOLO26ClassifyTrainer.on_forward

    def recording(self, imgs, targets, polygons=None):
        seen.append((float(imgs.min()), float(imgs.max()), self.model.head.drop.p))
        return forward(self, imgs, targets, polygons)

    monkeypatch.setattr(YOLO26ClassifyTrainer, "on_forward", recording)
    model.train(
        data=data, epochs=1, batch=4, imgsz=64, dropout=0.3, auto_augment=None, erasing=0.0, amp=False,
        project=str(tmp_path / "runs"), name="run", workers=0, device="cpu", exist_ok=True,
    )
    # 0-1 pixels, as the model predicts on; ImageNet statistics would reach below 0 and above 1.
    assert seen and all(low >= 0.0 and high <= 1.0 for low, high, _ in seen)
    assert {p for _, _, p in seen} == {0.3}


def test_the_default_train_transform_is_the_official_one(tmp_path, monkeypatch):
    data = _folder_dataset(tmp_path / "data", ["a", "b"], per_class=4)
    seen = []
    forward = YOLO26ClassifyTrainer.on_forward

    def recording(self, imgs, targets, polygons=None):
        seen.append([str(step) for step in self.train_loader.dataset.transform.transforms])
        return forward(self, imgs, targets, polygons)

    monkeypatch.setattr(YOLO26ClassifyTrainer, "on_forward", recording)
    LibreYOLO26(size="n", device="cpu", task="classify").train(
        data=data, epochs=1, batch=4, amp=False, project=str(tmp_path / "runs"), name="run", workers=0, device="cpu", exist_ok=True
    )
    # What the official trainer builds at its defaults, as torchvision prints it.
    assert seen[0] == [
        "RandomResizedCrop(size=(224, 224), scale=(0.5, 1.0), ratio=(0.75, 1.3333), interpolation=bilinear, antialias=True)",
        "RandomHorizontalFlip(p=0.5)",
        "RandAugment(num_ops=2, magnitude=9, num_magnitude_bins=31, interpolation=InterpolationMode.BILINEAR, fill=None)",
        "ToTensor()",
        "Normalize(mean=(0.0, 0.0, 0.0), std=(1.0, 1.0, 1.0))",
        "RandomErasing(p=0.4, scale=(0.02, 0.33), ratio=(0.3, 3.3), value=0, inplace=True)",
    ]
    # No epoch switches the augmentation off.
    assert seen[-1] == seen[0]


# =============================================================================
# export(): the logits; the backend takes the softmax on the model's crop
# =============================================================================

EXPORT_FORMATS = ["torchscript", pytest.param("onnx", marks=pytest.mark.onnx)]
EXPORT_NAMES = {0: "ok", 1: "scratch", 2: "dent", 3: "stain", 4: "crack"}


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    """format -> (model, path), exported once per module."""
    cache = {}

    def get(fmt: str):
        if fmt == "onnx":
            pytest.importorskip("onnxruntime")
        if fmt not in cache:
            model = _random_model()
            model.names = dict(EXPORT_NAMES)
            out = tmp_path_factory.mktemp("yolo26-cls") / f"m.{fmt}"
            cache[fmt] = (model, model.export(format=fmt, output_path=str(out)))
        return cache[fmt]

    return get


@pytest.mark.parametrize("fmt", EXPORT_FORMATS)
def test_backend_reads_the_task_names_and_eval_settings_from_the_file(exported, fmt):
    _, path = exported(fmt)
    backend = LibreYOLO(path, device="cpu")
    assert (backend.task, backend.model_family, backend.nb_classes) == ("classify", "yolo26", 5)
    assert backend.names == EXPORT_NAMES
    assert (backend.crop_pct, backend.interpolation) == (1.0, "bilinear")
    assert (tuple(backend.norm_mean), tuple(backend.norm_std)) == ((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
    # No head branch and no canvas policy: those belong to the detection head.
    assert backend.yolo26 is None


@pytest.mark.parametrize("fmt", EXPORT_FORMATS)
def test_exported_graph_returns_the_logits_of_the_inference_network(exported, fmt):
    model, path = exported(fmt)
    x = torch.rand(1, 3, 224, 224)
    with torch.no_grad():
        want = model.inference_network()(x)["logits"]
    if fmt == "onnx":
        import onnxruntime as ort

        session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        assert [o.name for o in session.get_outputs()] == ["output"]
        got = torch.from_numpy(session.run(None, {"images": x.numpy()})[0])
        torch.testing.assert_close(got, want, atol=1e-4, rtol=1e-4)
    else:
        with torch.no_grad():
            assert torch.equal(torch.jit.load(path)(x), want)


@pytest.mark.parametrize("fmt", EXPORT_FORMATS)
def test_backend_predicts_as_the_native_model(exported, fmt):
    model, path = exported(fmt)
    image = _image(320, 256)
    want = model.predict(image).probs.data
    got = LibreYOLO(path, device="cpu")(image).probs.data
    assert got.shape == (5,)
    if fmt == "onnx":
        torch.testing.assert_close(got, want, atol=1e-5, rtol=1e-4)
    else:
        assert torch.equal(got, want)


@pytest.mark.parametrize("canvas", ["fixed", "stride"])
def test_canvas_is_refused_in_export(canvas):
    with pytest.raises(ValueError, match="canvas is an option of the YOLO26 detection head"):
        _random_model().export(format="torchscript", canvas=canvas)


def test_export_metadata_has_no_detection_keys():
    from libreyolo.models.yolo26.export import OUTPUTS, emits_detections, export_metadata, onnx_outputs, read_runtime

    assert [output.key for output in OUTPUTS["classify"]] == ["logits"]
    assert not emits_detections("classify") and emits_detections("detect") and emits_detections("segment")
    assert export_metadata(_random_model()) == {}
    assert read_runtime(None, None, None, task="classify") is None
    assert onnx_outputs("classify", "fixed", dynamic=False) == (["output"], None)
    assert onnx_outputs("classify", "fixed", dynamic=True) == (["output"], {"images": {0: "batch"}, "output": {0: "batch"}})


def test_only_onnx_and_torchscript_are_open():
    from libreyolo.export.support import EXPORT_FORMATS as ALL_FORMATS
    from libreyolo.export.support import get_support

    statuses = {fmt: get_support("yolo26", "classify", fmt).tier for fmt in ALL_FORMATS}
    assert statuses == {fmt: "validated" if fmt in ("onnx", "torchscript") else "blocked" for fmt in ALL_FORMATS}
    with pytest.raises(NotImplementedError, match="not been run or measured"):
        _random_model().export(format="openvino")


def test_other_families_keep_the_imagenet_training_normalization():
    """Only the YOLO26 classify trainer trains on the model's own normalization;
    a family declaring norm_mean/norm_std (ViT, CLIP, ...) keeps the shared default."""
    from types import SimpleNamespace

    from libreyolo.training.trainer import BaseTrainer

    wrapper = SimpleNamespace(norm_mean=(0.5, 0.5, 0.5), norm_std=(0.5, 0.5, 0.5))
    assert BaseTrainer._classify_normalization(wrapper) == {}
    assert YOLO26ClassifyTrainer._classify_normalization(wrapper) == {
        "mean": (0.5, 0.5, 0.5),
        "std": (0.5, 0.5, 0.5),
    }
