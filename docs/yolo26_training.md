# YOLO26 training

`LibreYOLO26(...).train(data=...)` trains YOLO26 detection, instance
segmentation for a `task="segment"` model, or classification for a
`task="classify"` model, with the training step of the official YOLO26
models (ultralytics 8.4.222): the same loss, label assignment, branch
weighting, optimizer, schedule and defaults. Images and augmentation come
from LibreYOLO's pipelines (YOLO9 for detection and segmentation, the
folder-per-class one for classification), which differ from the official
ones in the ways listed below. Classification has [its own section](#classification).

```python
from libreyolo import LibreYOLO, LibreYOLO26

model = LibreYOLO26("LibreYOLO26n.pt", size="n")  # converted official checkpoint
model.train(data="coco128.yaml", epochs=100, batch=16, imgsz=640)

seg = LibreYOLO("LibreYOLO26n-seg.pt")  # the segment task, read from the checkpoint
seg.train(data="coco128-seg.yaml", epochs=100, batch=16, imgsz=640)  # polygon labels

cls = LibreYOLO("LibreYOLO26n-cls.pt")  # the classify task, read from the checkpoint
cls.train(data="path/to/dataset", epochs=100, batch=16)  # train/ and val/, one folder per class
```

## What a training step does

| Part | Behaviour | Code |
|---|---|---|
| Assignment | Per branch, task-aligned: anchors whose cell center lies inside a box (sides under 16 px widened to 16 for this test) ranked by `score^0.5 * CIoU^6`; one-to-many keeps 10 per box, one-to-one 7 and then 1; an anchor claimed by several boxes keeps the one it overlaps most | `models/yolo26/loss.py` `assign` |
| Loss | Per branch: CIoU (gain `box=7.5`), BCE on soft class targets (`cls=0.5`), L1 on the box distances in input-size units (`dfl=1.5`); each summed over the batch | `YOLO26Loss` |
| Branch weighting | The one-to-many share falls linearly from 0.8 in the first epoch to 0.1 in the last; the one-to-one branch carries the rest | `progressive_weights` |
| Optimizer | `optimizer="auto"`: MuSGD (lr 0.01) when `ceil(images / max(batch, nbs)) * epochs > 10000`, else AdamW with lr `0.002 * 5 / (4 + nc)`, both momentum 0.9, bias warmup from 0. MuSGD adds an orthogonalized (Muon) step to Nesterov SGD for convolution weights; class towers (and a segmentation model's semantic tower) train at 3x lr under it. Weight decay `5e-4 * batch * accumulate / nbs` on weights only | `models/yolo26/optim.py` |
| Schedule | Learning rate set per epoch, linear (or `cos_lr`) to `lrf=0.01`. For `warmup_epochs=3` (never the last epoch) the accumulation count rises from 1 to `nbs / batch`, each group's lr from 0 (bias groups from `warmup_bias_lr`) and momentum from 0.8, per batch | `models/yolo26/trainer.py` `StepSchedule` |
| Step | Gradients of `nbs / batch` batches add up (also across epoch boundaries), the norm is clipped to 10, then the optimizer and the EMA (decay 0.9999, ramp 2000) step | `YOLO26Trainer._train_epoch` |
| Validation | Every epoch, `YOLO26Validator` (the official batches) at NMS IoU 0.7 on the EMA weights; `best.pt` by mAP50-95 | `YOLO26Trainer` |

Segmentation changes the assignment and adds two loss terms; everything else
above is shared.

| Part | Behaviour | Code |
|---|---|---|
| Masks | Each image's instances ordered by mask area, largest first; a pixel belongs to the smallest instance covering it (official `overlap_mask=True`); masks at a quarter of the input, the prototypes' size (`mask_ratio=4`); the semantic target is the one-hot class of each pixel's instance, 0 where none covers it | `models/yolo26/loss.py` `SegmentTruth` |
| Assignment | As above, with each candidate's overlap `(CIoU + mask IoU) / 2`: for each box's `3 * topk` best candidates by `score^0.5 * CIoU^6`, the IoU of the anchor's predicted mask (coefficients times prototypes, positive, inside its predicted box) with the pixels the instance owns; 0 for the other candidates. Intersections are counted in FP16 on CUDA over 2048-pixel blocks (exact integers) | `MaskOverlap` |
| Loss | Per branch the detection terms plus `seg`: per foreground anchor, the BCE of its mask logits against its instance's pixels, zeroed outside the target box, averaged over the prototype pixels and divided by the box's area as a fraction of the input, then averaged over the anchors; and `sem`: 0.5 BCE + 0.5 Dice (smoothing 1) of the per-class semantic logits against the semantic target resized to them by nearest neighbour. Both take the `box` gain. The one-to-one branch reads the prototypes and semantic logits detached | `YOLO26SegLoss` |
| Validation | `YOLO26SegValidator`: box and mask metrics, the masks as the official validator draws them; `best.pt` by mask mAP50-95 | `YOLO26Trainer` |

`no_aug_epochs=10` turns mosaic off for the last 10 epochs (official
`close_mosaic`). `pretrained=False` trains a fresh network: the one-to-one
branch starts as a copy of the one-to-many branch and the output biases take
the official initial values. `resume=True` continues a stopped run with its
saved arguments; the optimizer chosen by `auto` is stored in the checkpoint.

## Differences from the official training pipeline

The step above is the official one; the data that reaches it is not:

- **Image load**: no EXIF rotation; resized sizes are truncated (`int`) where
  the official loader rounds up.
- **Mosaic partners**: drawn from the whole dataset, preferring annotated
  images, instead of from a buffer of recently loaded images.
- **Affine warp after mosaic**: scale and translation act about the canvas
  origin (the output shows the top-left part of the 2x canvas), not its center.
- **Box filter after the warp**: sides above 2 px only; no minimum kept area
  (10 %) and no aspect-ratio limit.
- **HSV**: additive integer offsets (hue ±5, saturation and value ±30, each
  applied with probability 0.5) instead of multiplicative gains (0.015, 0.7,
  0.4).
- **Last 10 epochs**: a plain centered letterbox with HSV and flips; the
  official pipeline keeps its random scale and translation.
- **Labels**: at most `max_labels=300` boxes per image; boxes are clamped at
  load instead of dropping the image.
- **Loader**: the last partial batch is dropped; workers are re-created and
  re-seeded each epoch.
- **Determinism**: the official default `deterministic=True` (deterministic
  algorithms) is not set.
- **Not implemented**: class-head remapping by class name when the dataset's
  names differ in order from the checkpoint's (`cls_remap`), `max_det` raised
  to the dataset's most objects per image, the time budget (`time`), NaN
  recovery from `last.pt`, out-of-memory batch halving, `multi_scale`, and the
  CUDA-graph and `compile` paths (requests for them train eagerly). For
  segmentation also: `overlap_mask=False`, a `mask_ratio` other than 4,
  `copy_paste` (YOLO26's configuration has no such field; the official
  default is 0), and `best.pt` chosen by box plus mask mAP50-95 (the official
  fitness; here mask mAP50-95).

### Segmentation data

The segment path of the YOLO9 pipeline (`libreyolo/data/augment/yolo9.py`,
`segments.py`, `libreyolo/data/dataset.py`) against the official one
(`ultralytics/data/augment.py`, `data/utils.py`, `data/dataset.py`,
`utils/instance.py`). Each item changes the masks or boxes the loss sees
unless it says otherwise.

- **No warp after mosaic**: the 2x mosaic is resized to 1x at scale 0.5, so
  `degrees`, `translate`, `mosaic_scale`, `shear` and `perspective` have no
  effect and objects keep half size with all four tiles whole
  (`yolo9.py:622-630`); official `RandomPerspective` on the segments with
  scale U(0.5, 1.5) and translate ±0.1 (`augment.py:2875-2885`, `1132-1175`).
- **No MixUp** on segment data (`yolo9.py:675-681`); official MixUp joins the
  instances (`augment.py:2909`). Both default to 0.
- **Polygon points**: the label's own vertices, clamped at load, to the 2x
  canvas and at letterbox (`yolo_coco_api.py:84-87`, `segments.py:28-36`);
  official resampling to 1000 points per ring (`dataset.py:436-443`),
  clipping after the warp (`augment.py:1252`, `instance.py:426-429`). A ring
  cut by an image edge keeps its clamped vertices here, a true cut there.
- **Boxes**: the label box from the polygon's extent at load, then scaled and
  clipped as a box (`yolo_coco_api.py:79`, `yolo9.py:594-598`); official
  boxes recomputed from the warped, clipped segment (`augment.py:1245-1246`).
- **Small-instance filter**: sides above 2 px after the mosaic resize and
  above 1 px after letterbox (`yolo9.py:650-657`, `263-270`); official
  `box_candidates` with sides above 2 px, area kept above 1 % for segments
  and aspect ratio below 100 (`augment.py:1257-1259`). Both drop the matching
  polygons.
- **Rasterization**: coordinates scaled to a quarter, rounded and filled at
  that size (`segments.py:92-107`); official fill at full size with
  truncated coordinates, then a bilinear resize to a quarter
  (`data/utils.py:584-590`). Edges move by up to about one mask pixel.
- **Instance order**: label order, tile by tile; the loss then orders each
  image's instances by mask area (`models/yolo26/loss.py` `SegmentTruth`),
  as the official `polygons2masks_overlap` does (`data/utils.py:641-648`),
  with a stable sort where the official `argsort` is not stable for more than
  16 instances (ties only).
- **Mask layout**: one uint8 plane per instance, row `i` the mask of label
  row `i` (`dataset.py:1051-1066`); official one index map per image and the
  semantic class map (`augment.py:2460-2477`). The loss derives the official
  per-instance pixels and semantic target from the planes, so this changes
  nothing by itself.
- **Label reading**: box-only rows in a segment dataset become rectangles
  and duplicate rows are kept (`dataset.py:497-505`); official mixed files
  are rejected and duplicates removed (`data/utils.py:471-472`, `496-504`).
- **Last 10 epochs**: a centered letterbox only (`yolo9.py:254-261`); the
  official tail keeps the warp, the exact boxes and the 1 % area rule.
- **Flips** come before the letterbox here and after the warp there, in
  another order of random draws; HSV, image load, loader and determinism are
  as for detection.

## Classification

`train()` on a `task="classify"` model takes a dataset root with `train/` and
`val/`, one folder per class. The head's linear layer is rebuilt for the
dataset's classes and the class names are the folder names. The input size
defaults to 224.

### What a classification training step does

The official classification trainer runs the loop of the detection one, so
the rows **Optimizer**, **Schedule** and **Step** of the first table apply
unchanged. These rows replace the others:

| Part | Behaviour | Code |
|---|---|---|
| Loss | The cross-entropy of the batch, averaged over its images (the detection loss is a sum over images); with `cls_pw > 0` the weighted mean over per-class weights `count^-cls_pw`, normalized to mean 1 | `models/yolo26/loss.py` `YOLO26ClassifyLoss` |
| Head | `dropout` sets the dropout probability before the linear layer (default 0) | `YOLO26ClassifyTrainer` |
| Input | RGB 0-1 without mean or standard-deviation normalization, as the model predicts on | `preprocess/yolo26.py` `CenterCrop` |
| Augmentation | A random crop of 50 % to 100 % of the image area (aspect 3/4 to 4/3) resized to `imgsz`, a horizontal flip (0.5), RandAugment, random erasing (0.4), for the whole run (`no_aug_epochs=0`) | `models/yolo26/config.py` `YOLO26ClassifyConfig` |
| Validation | Every epoch, top-1 and top-5 accuracy on the EMA weights, each image through the eval transform (shorter side to `imgsz`, center crop); `best.pt` by the mean of top-1 and top-5 | `YOLO26ClassifyValidator` |

The batch norms of the classification network use eps 1e-5 and momentum 0.1;
the detection and segmentation networks use 1e-3 and 0.03.

For every task the EMA interpolates as `d * ema + (1 - d) * model`
(`libreyolo/training/ema.py`); the official one as
`ema + (1 - d) * (model - ema)`. The two forms round differently in float32.

### Differences from the official classification pipeline

LibreYOLO's classification data pipeline (`libreyolo/data/classify_dataset.py`,
`libreyolo/data/augment/classify.py`, `libreyolo/training/trainer.py`
`_setup_classify_data`) against the official one
(`ultralytics/data/dataset.py` `ClassificationDataset`,
`ultralytics/data/augment.py` `classify_augmentations`,
`ultralytics/data/build.py`, `ultralytics/models/yolo/classify/train.py`).
The transform classes, their order and their default strengths are the same
on both sides.

- **Image load**: Pillow, without EXIF rotation (`classify_dataset.py:231`,
  torchvision's `ImageFolder` loader); official OpenCV decode with the EXIF
  orientation applied (`dataset.py:1367-1373`, `utils/patches.py:23-70`). An
  image that carries an orientation tag reaches the network rotated here.
- **Image list**: every file `ImageFolder` accepts; the official dataset
  verifies each image first, drops unreadable ones and writes a
  `<split>.cache` file next to the split (`dataset.py:1421-1460`).
- **Class order**: the sorted folder names of `train/`, and `val/` must hold
  the same folders (`trainer.py` `_setup_classify_data`,
  `classify_dataset.py:233-256`); the official dataset aligns each split's
  folders to the model's class names by name and drops folders the model
  lacks (`dataset.py:1294-1310`).
- **Colour jitter**: none; with `auto_augment` off the official pipeline
  adds `ColorJitter` from `hsv_h`, `hsv_s` and `hsv_v` (`augment.py:3061-3062`).
- **Random erasing at 0**: no transform (`classify.py:293-294`); the
  official pipeline keeps `RandomErasing(p=0)`, which changes nothing but
  draws one random number per image (`augment.py:3067`).
- **Batch mixing**: `mixup` and `cutmix` mix batches into soft labels
  (off by default, `classify.py` `ClassifyBatchMixer`); the official
  classification trainer has none.
- **Loader**: the last partial batch is dropped (`trainer.py:1310`), the
  shuffle draws from torch's global generator and workers are re-created
  each epoch; the official loader keeps the last batch, shuffles from its
  own seeded generator and keeps its workers (`build.py:354-420`). An epoch
  here has `floor(images / batch)` batches, there `ceil(images / batch)`,
  which also moves the end of the warmup by that many batches.
- **Validation batches**: `batch` images in dataset order; official
  `2 * batch`, shuffled (`engine/trainer.py:321`, `build.py:358`). Both
  validate in half precision when AMP is on.
- **Validation split**: `val/` is required; the official trainer also
  accepts `validation/` or `valid/` and falls back to `test/`
  (`data/utils.py:909-926`).
- **Class weights**: `cls_pw > 0` needs images in every class
  (`trainer.py:1259-1260`); the official trainer gives a class without
  images the mean weight (`engine/trainer.py:1003-1007`).
- **New head**: the network is rebuilt for the dataset's class count and
  every tensor of the same shape is copied back
  (`models/base/model.py` `_rebuild_for_new_classes`); the official trainer
  replaces the linear layer alone (`nn/tasks.py:923-929`). The
  layers are the same, the random draw of the new layer is not.
- **Determinism**: the official default `deterministic=True` is not set.
- **Not implemented**: `fraction`, `cache`, tiled classification (`tile`),
  the time budget (`time`), NaN recovery from `last.pt`, out-of-memory batch
  halving, and the CUDA-graph and `compile` paths.

## Verification

```bash
# loss, assignment and gradients (FP32, same weights and batch); then optimizer steps
python weights/parity_yolo26_train.py loss-reference --official yolo26n.pt --out loss-n.pt      # with ultralytics
python weights/parity_yolo26_train.py loss-compare --bundle loss-n.pt --weights LibreYOLO26n.pt
python weights/parity_yolo26_train.py step-reference --official yolo26n.pt --out step-n.pt      # with ultralytics
python weights/parity_yolo26_train.py step-compare --bundle step-n.pt --weights LibreYOLO26n.pt
# segmentation: the same steps with the -seg checkpoints (the task is read from them)
python weights/parity_yolo26_train.py loss-reference --official yolo26n-seg.pt --out loss-seg-n.pt  # with ultralytics
python weights/parity_yolo26_train.py loss-compare --bundle loss-seg-n.pt --weights LibreYOLO26n-seg.pt
python weights/parity_yolo26_train.py step-reference --official yolo26n-seg.pt --coco128 <folder holding coco128-seg> --out step-seg-n.pt
python weights/parity_yolo26_train.py step-compare --bundle step-seg-n.pt --weights LibreYOLO26n-seg.pt
# fine-tuning runs of both, one evaluator; checkpoint, resume and scratch lifecycle
python weights/train_yolo26_e2e.py --help
# classification: loss, gradients and running statistics; optimizer steps; fine-tuning runs and lifecycle
python weights/parity_yolo26_classify_train.py loss-reference --official yolo26n-cls.pt --coco <coco> --out loss-cls-n.pt  # with ultralytics
python weights/parity_yolo26_classify_train.py loss-compare --bundle loss-cls-n.pt --weights LibreYOLO26n-cls.pt
python weights/parity_yolo26_classify_train.py step-reference --official yolo26n-cls.pt --coco <coco> --data <1000-class folder dataset> --out step-cls-n.pt
python weights/parity_yolo26_classify_train.py step-compare --bundle step-cls-n.pt --weights LibreYOLO26n-cls.pt --data <1000-class folder dataset>
python weights/train_yolo26_classify_e2e.py --help
```
