"""YOLO26 validation on the official validator's batches.

The official YOLO26 validator does not put every image on one square canvas:
it sorts the images by aspect ratio and gives each batch the smallest
stride-aligned rectangle its images fit in, plus half a stride
(:func:`libreyolo.preprocess.yolo26.val_batches`). :class:`YOLO26Validator`
forms the same batches before the first image is read, draws every image on
its batch's canvas, and maps every detection back through the
:class:`~libreyolo.preprocess.yolo26.Letterbox` its image was drawn with.
"""

from __future__ import annotations

from itertools import accumulate
from typing import Any, Dict, List, Sequence, Tuple

import torch
from torch.utils.data import DataLoader, Subset

from ...preprocess.yolo26 import ValBatch, val_batches
from ...validation.detection_validator import DetectionValidator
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
    """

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
            )
            detections.append(self._detection(result))
        return detections

    def _detection(self, result: Dict) -> Dict[str, torch.Tensor]:
        if result["num_detections"] == 0:
            return {
                "boxes": torch.zeros((0, 4), dtype=torch.float32, device=self.device),
                "scores": torch.zeros(0, dtype=torch.float32, device=self.device),
                "classes": torch.zeros(0, dtype=torch.int64, device=self.device),
            }
        return {key: result[key].to(self.device) for key in ("boxes", "scores", "classes")}


__all__ = ["BatchCanvasDataset", "YOLO26Validator"]
