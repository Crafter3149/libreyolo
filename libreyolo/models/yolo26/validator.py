"""YOLO26 validation as the official validators run it, for every task.

Classification is validated by :class:`YOLO26ClassifyValidator`: top-1 and
top-5 accuracy over a folder-per-class split, each image through the
model's own eval transform. The rest of this module is detection and
segmentation.

The official YOLO26 validator does not put every image on one square canvas:
it sorts the images by aspect ratio and gives each batch the smallest
stride-aligned rectangle its images fit in, plus half a stride
(:func:`libreyolo.preprocess.yolo26.val_batches`). :class:`YOLO26Validator`
forms the same batches before the first image is read, draws every image on
its batch's canvas, and maps every detection back through the
:class:`~libreyolo.preprocess.yolo26.Letterbox` its image was drawn with.
:class:`YOLO26SegValidator` adds the official validator's masks
(:data:`~libreyolo.postprocess.yolo26.VAL_MASKS`), scored as COCO ``segm``
next to the boxes; :data:`VALIDATORS` holds the validator of each task.
"""

from __future__ import annotations

from itertools import accumulate
from typing import Any, Dict, List, Sequence, Tuple

import torch
from torch.utils.data import DataLoader, Subset

from ...postprocess.yolo26 import VAL_MASKS
from ...preprocess.yolo26 import ValBatch, val_batches
from ...validation.classify_validator import ClassifyValidator
from ...validation.detection_validator import DetectionValidator, SegmentationValidator
from .nn import STRIDES


class BatchCanvasDataset(Subset):
    """A validation dataset in batch order, each image drawn on its batch's canvas.

    A :class:`~torch.utils.data.Subset` whose ``indices`` list the dataset
    images batch after batch, so a position in the run maps back to its
    dataset image as for any subset.
    """

    def __init__(self, dataset, batches: Sequence[ValBatch], preproc):
        super().__init__(dataset, [index for batch in batches for index in batch.indices])
        self.letterboxes = [letterbox for batch in batches for letterbox in batch.letterboxes]
        self.preproc = preproc

    def __getitem__(self, position: int):
        img, targets, img_info, img_id = self.dataset.pull_item(self.indices[position])[:4]
        canvas, targets = self.preproc.draw(img, targets, self.letterboxes[position])
        return canvas, targets, img_info, img_id

    def __getitems__(self, positions: List[int]) -> list:
        return [self[position] for position in positions]


class YOLO26Validator(DetectionValidator):
    """Detection validation with the official YOLO26 validator's batches.

    Args:
        rect: Batch by aspect ratio, each batch on its own canvas (the
            official ``val()`` default). ``False`` keeps dataset order on the
            ``imgsz`` square.

    Attributes:
        batches: The batches of the current run, in run order.
        postprocess_options: Extra keyword arguments of the model's postprocess.
    """

    postprocess_options: Dict[str, Any] = {}

    def __init__(self, model, config=None, *, rect: bool = True, **kwargs) -> None:
        super().__init__(model, config, **kwargs)
        self.rect = rect
        self.batches: Tuple[ValBatch, ...] = ()
        self._batch_at: Dict[int, ValBatch] = {}

    def _setup_dataloader(self) -> DataLoader:
        loader = super()._setup_dataloader()
        dataset = loader.dataset
        imgsz = self._actual_imgsz
        if isinstance(imgsz, (list, tuple)):
            if imgsz[0] != imgsz[1]:
                raise ValueError(f"YOLO26 validation takes a square imgsz, got {imgsz}")
            imgsz = imgsz[0]
        self.batches = val_batches(
            [dataset.annotations[index][1] for index in range(len(dataset))],
            self.config.batch_size,
            int(imgsz),
            rect=self.rect,
            stride=STRIDES[-1],
            paths=[str(dataset._image_path(index)) for index in range(len(dataset))],
        )
        starts = [0, *accumulate(len(batch.indices) for batch in self.batches)]
        self._batch_at = dict(zip(starts, self.batches))
        return DataLoader(
            BatchCanvasDataset(dataset, self.batches, self.val_preproc),
            batch_sampler=[list(range(start, start + len(batch.indices))) for start, batch in zip(starts, self.batches)],
            num_workers=loader.num_workers,
            pin_memory=loader.pin_memory,
            prefetch_factor=loader.prefetch_factor,
            persistent_workers=loader.persistent_workers,
            collate_fn=loader.collate_fn,
        )

    def _postprocess_predictions(self, preds: Any, batch: Tuple) -> List[Dict[str, torch.Tensor]]:
        images, _, img_info, _ = batch
        # The base loop counts the images of earlier batches in self.seen.
        planned = self._batch_at.get(self.seen)
        if planned is None or tuple(images.shape[-2:]) != planned.canvas or len(img_info) != len(planned.indices):
            raise RuntimeError(f"batch at image {self.seen} does not match the planned batches")
        conf_thres = 0.0 if self._uses_topk_coco_scoring() else self.config.conf_thres
        detections = []
        for i, letterbox in enumerate(planned.letterboxes):
            orig_h, orig_w = img_info[i]
            # As the official validator does, an anchor enters NMS once per class above conf.
            result = self.model._postprocess(
                self._slice_batch_predictions(preds, i),
                conf_thres=conf_thres,
                iou_thres=self.config.iou_thres,
                original_size=(orig_w, orig_h),
                max_det=self._postprocess_max_det(),
                ratio=letterbox,
                multi_label=True,
                **self.postprocess_options,
            )
            detections.append(self._detection(result))
        return detections

    def _detection(self, result: Dict) -> Dict[str, torch.Tensor]:
        """Boxes, scores and classes on the validator's device; masks stay where
        the postprocess left them (CPU), which is where the scorer encodes them."""
        if result["num_detections"] == 0:
            detection = {
                "boxes": torch.zeros((0, 4), dtype=torch.float32, device=self.device),
                "scores": torch.zeros(0, dtype=torch.float32, device=self.device),
                "classes": torch.zeros(0, dtype=torch.int64, device=self.device),
            }
        else:
            detection = {key: result[key].to(self.device) for key in ("boxes", "scores", "classes")}
        if "masks" in result:
            detection["masks"] = result["masks"]
        return detection


class YOLO26SegValidator(YOLO26Validator, SegmentationValidator):
    """Segmentation validation with the official YOLO26 validator's batches and masks.

    Every detection keeps its mask (none is dropped for being empty), and a
    mask on the original image holds the pixels whose resized canvas value
    reaches 1, as the official validator's cast to uint8 keeps them
    (:data:`~libreyolo.postprocess.yolo26.VAL_MASKS`). Boxes and masks are
    scored by COCO ``bbox`` and ``segm`` evaluation.
    """

    postprocess_options = {"masks": VAL_MASKS}


class YOLO26ClassifyValidator(ClassifyValidator):
    """Classification validation: top-1 and top-5 accuracy of the logits.

    LibreYOLO's classification validator, on the model's eval transform
    (:class:`~libreyolo.preprocess.yolo26.CenterCrop`). The official
    validator ranks the head's softmax instead of its logits, which orders
    the classes the same way. ``fitness`` is the official one: the mean of
    top-1 and top-5 accuracy.
    """

    def _compute_metrics(self) -> Dict[str, float]:
        metrics = super()._compute_metrics()
        metrics["fitness"] = (metrics["metrics/accuracy_top1"] + metrics["metrics/accuracy_top5"]) / 2
        return metrics


# The validator of each task.
VALIDATORS = {"detect": YOLO26Validator, "segment": YOLO26SegValidator, "classify": YOLO26ClassifyValidator}


__all__ = [
    "BatchCanvasDataset",
    "VALIDATORS",
    "YOLO26ClassifyValidator",
    "YOLO26SegValidator",
    "YOLO26Validator",
]
