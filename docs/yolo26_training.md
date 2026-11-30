# YOLO26 training

`LibreYOLO26(...).train(data=...)` trains YOLO26 detection with the training
step of the official YOLO26 models (ultralytics 8.4.222): the same loss, label
assignment, branch weighting, optimizer, schedule and defaults. Images and
augmentation come from LibreYOLO's YOLO9 pipeline, which differs from the
official one in the ways listed below.

```python
from libreyolo import LibreYOLO26

model = LibreYOLO26("LibreYOLO26n.pt", size="n")  # converted official checkpoint
model.train(data="coco128.yaml", epochs=100, batch=16, imgsz=640)
```

## What a training step does

| Part | Behaviour | Code |
|---|---|---|
| Assignment | Per branch, task-aligned: anchors whose cell center lies inside a box (sides under 16 px widened to 16 for this test) ranked by `score^0.5 * CIoU^6`; one-to-many keeps 10 per box, one-to-one 7 and then 1; an anchor claimed by several boxes keeps the one it overlaps most | `models/yolo26/loss.py` `assign` |
| Loss | Per branch: CIoU (gain `box=7.5`), BCE on soft class targets (`cls=0.5`), L1 on the box distances in input-size units (`dfl=1.5`); each summed over the batch | `YOLO26Loss` |
| Branch weighting | The one-to-many share falls linearly from 0.8 in the first epoch to 0.1 in the last; the one-to-one branch carries the rest | `progressive_weights` |
| Optimizer | `optimizer="auto"`: MuSGD (lr 0.01) when `ceil(images / max(batch, nbs)) * epochs > 10000`, else AdamW with lr `0.002 * 5 / (4 + nc)`, both momentum 0.9, bias warmup from 0. MuSGD adds an orthogonalized (Muon) step to Nesterov SGD for convolution weights; class towers train at 3x lr under it. Weight decay `5e-4 * batch * accumulate / nbs` on weights only | `models/yolo26/optim.py` |
| Schedule | Learning rate set per epoch, linear (or `cos_lr`) to `lrf=0.01`. For `warmup_epochs=3` (never the last epoch) the accumulation count rises from 1 to `nbs / batch`, each group's lr from 0 (bias groups from `warmup_bias_lr`) and momentum from 0.8, per batch | `models/yolo26/trainer.py` `StepSchedule` |
| Step | Gradients of `nbs / batch` batches add up (also across epoch boundaries), the norm is clipped to 10, then the optimizer and the EMA (decay 0.9999, ramp 2000) step | `YOLO26Trainer._train_epoch` |
| Validation | Every epoch, `YOLO26Validator` (the official batches) at NMS IoU 0.7 on the EMA weights; `best.pt` by mAP50-95 | `YOLO26Trainer` |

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
  CUDA-graph and `compile` paths (requests for them train eagerly).

## Verification

```bash
# loss, assignment and gradients (FP32, same weights and batch); then optimizer steps
python weights/parity_yolo26_train.py loss-reference --official yolo26n.pt --out loss-n.pt      # with ultralytics
python weights/parity_yolo26_train.py loss-compare --bundle loss-n.pt --weights LibreYOLO26n.pt
python weights/parity_yolo26_train.py step-reference --official yolo26n.pt --out step-n.pt      # with ultralytics
python weights/parity_yolo26_train.py step-compare --bundle step-n.pt --weights LibreYOLO26n.pt
# fine-tuning runs of both, one evaluator; checkpoint, resume and scratch lifecycle
python weights/train_yolo26_e2e.py --help
```
