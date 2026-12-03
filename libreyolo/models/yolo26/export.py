"""YOLO26 export: the graph exported runtimes run and the metadata they read.

The graph is the network ``predict()`` runs (fused unless the model was
loaded with ``fuse=False``), holding the head branch the model's ``end2end``
selects at export time. It maps an ``images`` input, a ``(B, 3, H, W)`` RGB
0-1 letterboxed canvas, to the outputs :data:`OUTPUTS` lists for the task:

* ``output``: the decoded ``(B, 4 + nc + E, A)`` predictions: xyxy boxes in
  canvas pixels, sigmoid scores, then ``E`` mask coefficients (none for
  detection, ``NUM_MASKS`` for segmentation).
* ``protos`` (segmentation): the ``(B, NUM_MASKS, H / 4, W / 4)`` prototypes.

Selection, masks and the letterbox restore stay outside the graph: backends
hand the outputs, as :func:`postprocess_input` names them, to
:func:`libreyolo.postprocess.yolo26.postprocess` with the
:class:`~libreyolo.preprocess.yolo26.Letterbox` they drew the input with.

The metadata says how to draw that input and read those outputs
(:func:`export_metadata`, read back by :func:`read_runtime`; the shared
``task`` key names the outputs):

* ``end2end``: the branch the graph holds; ``True`` selects top-K without
  NMS, ``False`` class-aware NMS.
* ``canvas``: ``"fixed"`` letterboxes every image onto the export ``imgsz``
  square; ``"stride"`` onto the smallest multiple of ``stride`` holding the
  resized image, as ``predict()`` does. ONNX graphs exported with
  ``"stride"`` take any height and width (:func:`onnx_outputs`).
* ``stride``: the network stride the canvas sides are multiples of.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field

import torch

from .nn import STRIDES, fused_network

CANVASES = ("fixed", "stride")


@dataclass(frozen=True)
class ExportOutput:
    """One output of the exported graph.

    Attributes:
        name: Its ONNX output name.
        key: The key of the postprocess input it is.
        canvas_axes: Its axes that follow the canvas, dynamic in ONNX graphs
            exported with ``canvas="stride"``.
    """

    name: str
    key: str
    canvas_axes: dict = field(default_factory=dict)


PREDICTIONS = ExportOutput("output", "predictions", {2: "anchors"})
PROTOS = ExportOutput("protos", "protos", {2: "proto_height", 3: "proto_width"})
# The outputs of each task's graph, in order.
OUTPUTS = {"detect": (PREDICTIONS,), "segment": (PREDICTIONS, PROTOS)}


def check_canvas(canvas: str) -> str:
    if canvas not in CANVASES:
        raise ValueError(f"canvas must be one of {CANVASES}, got {canvas!r}")
    return canvas


def onnx_outputs(task: str, canvas: str, dynamic: bool) -> tuple[list[str], dict | None]:
    """The ONNX output names of a task's graph and its dynamic axes: the batch
    with ``dynamic``, the canvas-following axes with ``canvas="stride"``."""
    batch = {0: "batch"} if dynamic else {}
    stride = check_canvas(canvas) == "stride"
    axes = {"images": {**batch, **({2: "height", 3: "width"} if stride else {})}}
    for output in OUTPUTS[task]:
        axes[output.name] = {**batch, **(output.canvas_axes if stride else {})}
    return [output.name for output in OUTPUTS[task]], axes if any(axes.values()) else None


def postprocess_input(task: str, outputs) -> dict:
    """The postprocess input dict of a task's graph outputs, in graph order."""
    expected = OUTPUTS[task]
    if len(outputs) != len(expected):
        raise ValueError(
            f"a YOLO26 {task} export returns {len(expected)} output(s) "
            f"({', '.join(output.name for output in expected)}), got {len(outputs)}"
        )
    return {output.key: value for output, value in zip(expected, outputs)}


class YOLO26ExportGraph(torch.nn.Module):
    """A YOLO26 network returning the outputs of one head branch (:data:`OUTPUTS`)."""

    def __init__(self, network: torch.nn.Module, end2end: bool):
        super().__init__()
        self.network = network
        self.end2end = end2end

    def forward(self, x):
        return self.network(x, end2end=self.end2end)


def export_graph(model) -> YOLO26ExportGraph:
    """The module the exporter traces for a :class:`~.model.LibreYOLO26`.

    A new network on ``model.model``'s device: the fused copy ``predict()``
    runs, or with ``fuse=False`` a copy of ``model.model``. ``model`` is not
    changed.
    """
    network = fused_network(model.model) if model.fuse else copy.deepcopy(model.model).eval()
    network.head.export = True
    return YOLO26ExportGraph(network, model.end2end).eval()


def export_metadata(model, canvas: str = "fixed") -> dict:
    """The YOLO26 keys of the export metadata, in native types."""
    return {"end2end": bool(model.end2end), "canvas": check_canvas(canvas), "stride": STRIDES[-1]}


@dataclass(frozen=True)
class YOLO26Runtime:
    """How a backend draws the input of a YOLO26 export and reads its output."""

    end2end: bool
    canvas: str
    stride: int

    @property
    def letterbox_stride(self) -> int | None:
        """The ``stride`` argument of :meth:`Letterbox.fit`: ``None`` keeps the fixed square."""
        return self.stride if self.canvas == "stride" else None


def _read_bool(value) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.lower() in ("true", "false"):
        return value.lower() == "true"
    raise ValueError(f"end2end must be true or false, got {value!r}")


def read_runtime(end2end, canvas, stride) -> YOLO26Runtime:
    """Parse the YOLO26 keys of export metadata: strings in ONNX, native types in TorchScript."""
    missing = [name for name, value in (("end2end", end2end), ("canvas", canvas), ("stride", stride)) if value is None]
    if missing:
        raise ValueError(
            f"YOLO26 export metadata lacks {', '.join(missing)}; re-export the model with this LibreYOLO version."
        )
    return YOLO26Runtime(_read_bool(end2end), check_canvas(str(canvas)), int(stride))


__all__ = [
    "CANVASES",
    "OUTPUTS",
    "ExportOutput",
    "YOLO26ExportGraph",
    "YOLO26Runtime",
    "check_canvas",
    "export_graph",
    "export_metadata",
    "onnx_outputs",
    "postprocess_input",
    "read_runtime",
]
