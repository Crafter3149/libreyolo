"""YOLO26 network: size table, building blocks, the head of each task.

The layer graph, the widths, depths and kernels of every size, the attention
head counts and the parameter layout follow the official YOLO26 detection,
segmentation and classification models (``yolo26{n,s,m,l,x}.pt``,
``yolo26{n,s,m,l,x}-seg.pt``, ``yolo26{n,s,m,l,x}-cls.pt``), read from their
model definition, module tree and state dicts so that the official
checkpoints load by renaming keys alone (:mod:`.convert`). The forward code
is LibreYOLO code written against that layout. The convolution block is the
YOLO9 :class:`~..yolo9.nn.Conv` (convolution, batch norm, SiLU), whose
parameter names match the official ones.

The tasks share the backbone stages (:data:`HEADS`). Detection and
segmentation continue with SPPF, the neck and the two-branch head, whose box
and class towers they share; the segmentation head adds, per branch, a
mask-coefficient tower and, once, the prototype module. Classification has
neither SPPF nor neck: :class:`ClassifyHead` reads the last backbone map, and
its batch norms keep torch's constants where the other two tasks use
eps 1e-3 and momentum 0.03.
"""

from __future__ import annotations

import copy
import math
import platform
from dataclasses import dataclass
from typing import Callable, Dict, List, Literal, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.nn.utils.fusion import fuse_conv_bn_weights

from ..yolo9.nn import Conv

InnerBlock = Literal["bottleneck", "c3k", "attention"]


@dataclass(frozen=True)
class YOLO26Size:
    """Compound scaling of one YOLO26 size.

    Every layer is declared once with a base width and repeat count; a size
    only rescales them. The one structural choice that differs per size is the
    inner block of the two shallow backbone stages.

    Attributes:
        depth: Multiplier on the base repeat count of a stage.
        width: Multiplier on the base channel count of a layer.
        max_channels: Cap on a base channel count before ``width`` applies.
        shallow_block: Inner block of backbone stages 1 and 2.
    """

    depth: float
    width: float
    max_channels: int
    shallow_block: InnerBlock

    def channels(self, base: int) -> int:
        """Scaled width, rounded up to a multiple of 8."""
        return math.ceil(min(base, self.max_channels) * self.width / 8) * 8

    def repeats(self, base: int) -> int:
        """Scaled repeat count, at least one."""
        return max(round(base * self.depth), 1)


YOLO26_SIZES: Dict[str, YOLO26Size] = {
    "n": YOLO26Size(depth=0.50, width=0.25, max_channels=1024, shallow_block="bottleneck"),
    "s": YOLO26Size(depth=0.50, width=0.50, max_channels=1024, shallow_block="bottleneck"),
    "m": YOLO26Size(depth=0.50, width=1.00, max_channels=512, shallow_block="c3k"),
    "l": YOLO26Size(depth=1.00, width=1.00, max_channels=512, shallow_block="c3k"),
    "x": YOLO26Size(depth=1.00, width=1.50, max_channels=512, shallow_block="c3k"),
}

STRIDES = (8, 16, 32)
HEAD_DIM = 64  # channels per attention head
NUM_MASKS = 32  # mask coefficients per anchor, prototypes per image
PROTO_BASE = 256  # base width of the prototype module, scaled per size
CLASSIFY_WIDTH = 1280  # channels the classification head pools, at every size


# =============================================================================
# Building blocks
# =============================================================================


class Bottleneck(nn.Module):
    """Two 3x3 convolutions through ``hidden`` channels, plus the input."""

    def __init__(self, channels: int, hidden: int):
        super().__init__()
        self.cv1 = Conv(channels, hidden, 3)
        self.cv2 = Conv(hidden, channels, 3)

    def forward(self, x: Tensor) -> Tensor:
        return x + self.cv2(self.cv1(x))


class C3k(nn.Module):
    """CSP block: one half-width branch through two bottlenecks, one direct."""

    def __init__(self, channels: int):
        super().__init__()
        half = channels // 2
        self.cv1 = Conv(channels, half, 1)
        self.cv2 = Conv(channels, half, 1)
        self.cv3 = Conv(2 * half, channels, 1)
        self.m = nn.Sequential(Bottleneck(half, half), Bottleneck(half, half))

    def forward(self, x: Tensor) -> Tensor:
        return self.cv3(torch.cat((self.m(self.cv1(x)), self.cv2(x)), dim=1))


class Attention(nn.Module):
    """Multi-head self-attention over a feature map with a depthwise position term.

    One 1x1 projection packs, per head, a query and a key of ``head_dim / 2``
    channels and a value of ``head_dim`` channels. The position term is a 3x3
    depthwise convolution of the values, added to the attended values before
    the output projection.
    """

    def __init__(self, channels: int):
        super().__init__()
        self.num_heads = channels // HEAD_DIM
        self.key_dim = HEAD_DIM // 2
        self.scale = self.key_dim**-0.5
        packed = channels + 2 * self.key_dim * self.num_heads
        self.qkv = Conv(channels, packed, 1, activation=False)
        self.proj = Conv(channels, channels, 1, activation=False)
        self.pe = Conv(channels, channels, 3, groups=channels, activation=False)

    def forward(self, x: Tensor) -> Tensor:
        batch, channels, height, width = x.shape
        query, key, value = (
            self.qkv(x)
            .view(batch, self.num_heads, -1, height * width)
            .split((self.key_dim, self.key_dim, HEAD_DIM), dim=2)
        )
        # Scaling the query before the product (not the scores after it) keeps
        # FP32 rounding identical to the official models.
        weights = ((query * self.scale).transpose(-2, -1) @ key).softmax(dim=-1)
        attended = (value @ weights.transpose(-2, -1)).view(batch, channels, height, width)
        value_map = value.reshape(batch, channels, height, width)
        return self.proj(attended + self.pe(value_map))


class PSABlock(nn.Module):
    """Residual attention followed by a residual two-layer 1x1 feed-forward."""

    def __init__(self, channels: int):
        super().__init__()
        self.attn = Attention(channels)
        self.ffn = nn.Sequential(
            Conv(channels, 2 * channels, 1),
            Conv(2 * channels, channels, 1, activation=False),
        )

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.attn(x)
        return x + self.ffn(x)


def _inner_block(kind: InnerBlock, channels: int) -> nn.Module:
    if kind == "bottleneck":
        return Bottleneck(channels, channels // 2)
    if kind == "c3k":
        return C3k(channels)
    return nn.Sequential(Bottleneck(channels, channels // 2), PSABlock(channels))


class C3k2(nn.Module):
    """Split a projection in two, chain inner blocks on one half, fuse all parts."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        repeats: int,
        inner: InnerBlock,
        expansion: float = 0.5,
    ):
        super().__init__()
        hidden = int(out_channels * expansion)
        self.cv1 = Conv(in_channels, 2 * hidden, 1)
        self.cv2 = Conv((2 + repeats) * hidden, out_channels, 1)
        self.m = nn.ModuleList(_inner_block(inner, hidden) for _ in range(repeats))

    def forward(self, x: Tensor) -> Tensor:
        parts = list(self.cv1(x).chunk(2, dim=1))
        for block in self.m:
            parts.append(block(parts[-1]))
        return self.cv2(torch.cat(parts, dim=1))


class SPPF(nn.Module):
    """Linear 1x1 projection, three chained 5x5 max pools, fusion, plus the input."""

    POOLS = 3

    def __init__(self, channels: int):
        super().__init__()
        half = channels // 2
        self.cv1 = Conv(channels, half, 1, activation=False)
        self.cv2 = Conv(half * (self.POOLS + 1), channels, 1)
        self.m = nn.MaxPool2d(kernel_size=5, stride=1, padding=2)

    def forward(self, x: Tensor) -> Tensor:
        parts = [self.cv1(x)]
        for _ in range(self.POOLS):
            parts.append(self.m(parts[-1]))
        return x + self.cv2(torch.cat(parts, dim=1))


class C2PSA(nn.Module):
    """Split a projection in two, attention blocks on one half, fuse."""

    def __init__(self, channels: int, repeats: int):
        super().__init__()
        half = channels // 2
        self.cv1 = Conv(channels, 2 * half, 1)
        self.cv2 = Conv(2 * half, channels, 1)
        self.m = nn.Sequential(*(PSABlock(half) for _ in range(repeats)))

    def forward(self, x: Tensor) -> Tensor:
        direct, attended = self.cv1(x).chunk(2, dim=1)
        return self.cv2(torch.cat((direct, self.m(attended)), dim=1))


# =============================================================================
# Backbone, neck, head
# =============================================================================


def _upsample(x: Tensor) -> Tensor:
    return F.interpolate(x, scale_factor=2.0, mode="nearest")


class Backbone26(nn.Module):
    """Strided stem, four C3k2 stages, SPPF (unless ``sppf`` is off) and C2PSA; returns P3, P4, P5."""

    def __init__(self, size: YOLO26Size, sppf: bool = True):
        super().__init__()
        c, r = size.channels, size.repeats
        self.stem = Conv(3, c(64), 3, stride=2)
        self.down1 = Conv(c(64), c(128), 3, stride=2)
        self.stage1 = C3k2(c(128), c(256), repeats=r(2), inner=size.shallow_block, expansion=0.25)
        self.down2 = Conv(c(256), c(256), 3, stride=2)
        self.stage2 = C3k2(c(256), c(512), repeats=r(2), inner=size.shallow_block, expansion=0.25)
        self.down3 = Conv(c(512), c(512), 3, stride=2)
        self.stage3 = C3k2(c(512), c(512), repeats=r(2), inner="c3k")
        self.down4 = Conv(c(512), c(1024), 3, stride=2)
        self.stage4 = C3k2(c(1024), c(1024), repeats=r(2), inner="c3k")
        self.sppf = SPPF(c(1024)) if sppf else nn.Identity()
        self.psa = C2PSA(c(1024), repeats=r(2))
        self.out_channels = (c(512), c(512), c(1024))

    def forward(self, x: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        x = self.stage1(self.down1(self.stem(x)))
        p3 = self.stage2(self.down2(x))
        p4 = self.stage3(self.down3(p3))
        p5 = self.psa(self.sppf(self.stage4(self.down4(p4))))
        return p3, p4, p5


class Neck26(nn.Module):
    """Top-down then bottom-up path aggregation over P3, P4, P5."""

    def __init__(self, size: YOLO26Size):
        super().__init__()
        c, r = size.channels, size.repeats
        self.top_down_p4 = C3k2(c(1024) + c(512), c(512), repeats=r(2), inner="c3k")
        self.top_down_p3 = C3k2(c(512) + c(512), c(256), repeats=r(2), inner="c3k")
        self.down_p3 = Conv(c(256), c(256), 3, stride=2)
        self.bottom_up_p4 = C3k2(c(256) + c(512), c(512), repeats=r(2), inner="c3k")
        self.down_p4 = Conv(c(512), c(512), 3, stride=2)
        self.bottom_up_p5 = C3k2(c(512) + c(1024), c(1024), repeats=1, inner="attention")
        self.out_channels = (c(256), c(512), c(1024))

    def forward(self, p3: Tensor, p4: Tensor, p5: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        t4 = self.top_down_p4(torch.cat((_upsample(p5), p4), dim=1))
        n3 = self.top_down_p3(torch.cat((_upsample(t4), p3), dim=1))
        n4 = self.bottom_up_p4(torch.cat((self.down_p3(n3), t4), dim=1))
        n5 = self.bottom_up_p5(torch.cat((self.down_p4(n4), p5), dim=1))
        return n3, n4, n5


class LastMap(nn.Module):
    """Stands where the neck does in a network whose head reads the last backbone map."""

    def __init__(self, backbone_channels: Sequence[int]):
        super().__init__()
        self.out_channels = tuple(backbone_channels[-1:])

    def forward(self, p3: Tensor, p4: Tensor, p5: Tensor) -> Tuple[Tensor]:
        return (p5,)


def _box_towers(in_channels: Sequence[int], width: int) -> nn.ModuleList:
    return nn.ModuleList(
        nn.Sequential(Conv(ch, width, 3), Conv(width, width, 3), nn.Conv2d(width, 4, 1))
        for ch in in_channels
    )


def _class_towers(in_channels: Sequence[int], width: int, num_classes: int) -> nn.ModuleList:
    def separable(c_in: int, c_out: int) -> nn.Sequential:
        return nn.Sequential(Conv(c_in, c_in, 3, groups=c_in), Conv(c_in, c_out, 1))

    return nn.ModuleList(
        nn.Sequential(separable(ch, width), separable(width, width), nn.Conv2d(width, num_classes, 1))
        for ch in in_channels
    )


def _mask_towers(in_channels: Sequence[int], num_masks: int) -> nn.ModuleList:
    width = max(in_channels[0] // 4, num_masks)
    return nn.ModuleList(
        nn.Sequential(Conv(ch, width, 3), Conv(width, width, 3), nn.Conv2d(width, num_masks, 1))
        for ch in in_channels
    )


class Proto26(nn.Module):
    """Mask prototypes at a quarter of the input size, from all three levels.

    The P4 and P5 maps are projected to the P3 width by 1x1 convolutions,
    upsampled to P3 by nearest neighbour and added to it. The sum passes a
    3x3 convolution to ``hidden`` channels, a 3x3 convolution, a 2x transposed
    convolution, a 3x3 convolution and a 1x1 convolution to ``num_masks``
    prototypes. While training, a second tower reads the same sum and emits
    per-class semantic logits at the P3 resolution for an auxiliary loss
    (:mod:`.loss`); inference does not run it.
    """

    def __init__(self, in_channels: Sequence[int], hidden: int, num_masks: int, num_classes: int):
        super().__init__()
        p3 = in_channels[0]
        # Declared in the official order, so parameters iterate as theirs do.
        self.cv1 = Conv(hidden, hidden, 3)
        self.upsample = nn.ConvTranspose2d(hidden, hidden, 2, 2, 0, bias=True)
        self.cv2 = Conv(hidden, hidden, 3)
        self.cv3 = Conv(hidden, num_masks, 1)
        self.feat_refine = nn.ModuleList(Conv(ch, p3, 1) for ch in in_channels[1:])
        self.feat_fuse = Conv(p3, hidden, 3)
        self.semseg = nn.Sequential(Conv(p3, hidden, 3), Conv(hidden, hidden, 3), nn.Conv2d(hidden, num_classes, 1))

    def forward(self, features: Sequence[Tensor]) -> Tuple[Tensor, Optional[Tensor]]:
        """``(prototypes, semantic)``: ``(B, num_masks, 4 H3, 4 W3)`` prototypes and,
        in training mode only, ``(B, nc, H3, W3)`` semantic logits (else ``None``)."""
        fused = features[0]
        for level, refine in enumerate(self.feat_refine, start=1):
            # A constant scale factor, as the official module uses.
            fused = fused + F.interpolate(refine(features[level]), scale_factor=2**level, mode="nearest")
        protos = self.cv3(self.cv2(self.upsample(self.cv1(self.feat_fuse(fused)))))
        return protos, self.semseg(fused) if self.training else None


class YOLO26Head(nn.Module):
    """Anchor-free detection head with a one-to-many and a one-to-one branch.

    Each branch has, per pyramid level, a box tower emitting the four
    left/top/right/bottom distances from the cell center (in stride units, no
    distribution) and a class tower emitting per-class logits. Training
    supervises both branches (:mod:`.loss`); inference decodes one of them: the one-to-many
    branch, whose predictions go through NMS, or with ``end2end`` the
    one-to-one branch, reduced by top-K selection instead
    (:mod:`libreyolo.postprocess.yolo26`).

    Forward contract (``E`` extra channels per anchor: 0 here, the mask
    coefficients in :class:`YOLO26SegHead`):
        * training: ``{"one_to_many": raw, "one_to_one": raw}``, each a list of
          per-level ``(B, 4 + nc + E, H, W)`` maps; the one-to-one branch reads
          detached features.
        * eval: ``{"predictions": decoded, "raw_outputs": raw}`` of the
          selected branch, ``decoded`` being ``(B, 4 + nc + E, A)``: xyxy boxes
          in input pixels, sigmoid scores, then the extra channels as emitted.
    """

    # Channels per anchor after the class logits.
    extra_channels = 0

    def __init__(self, in_channels: Sequence[int], num_classes: int):
        super().__init__()
        self.num_classes = num_classes
        self.export = False
        box_width = max(16, in_channels[0] // 4, 4)
        class_width = max(in_channels[0], min(num_classes, 100))
        self.one_to_many_box = _box_towers(in_channels, box_width)
        self.one_to_many_cls = _class_towers(in_channels, class_width, num_classes)
        # Initial output biases as the official init sets them: box distances
        # of 2 strides, and class logits for ~5 objects per 640 image per level.
        for box, cls, stride in zip(self.one_to_many_box, self.one_to_many_cls, STRIDES):
            nn.init.constant_(box[-1].bias, 2.0)
            nn.init.constant_(cls[-1].bias, math.log(5 / num_classes / (640 / stride) ** 2))
        # The one-to-one branch starts as a copy of the one-to-many branch.
        self.one_to_one_box = copy.deepcopy(self.one_to_many_box)
        self.one_to_one_cls = copy.deepcopy(self.one_to_many_cls)

    def towers(self, one_to_one: bool) -> Tuple[nn.ModuleList, ...]:
        """The per-level towers of one branch, in output channel order."""
        if one_to_one:
            return self.one_to_one_box, self.one_to_one_cls
        return self.one_to_many_box, self.one_to_many_cls

    @staticmethod
    def branch(features: Sequence[Tensor], towers: Sequence[nn.ModuleList]) -> List[Tensor]:
        return [
            torch.cat([level[i](f) for level in towers], dim=1) for i, f in enumerate(features)
        ]

    def decode(self, raw: Sequence[Tensor]) -> Tensor:
        """``(B, 4 + nc + E, A)``: xyxy boxes in input pixels, sigmoid scores,
        then the extra channels unchanged.

        The cell grid is computed from each level's map, so a traced graph
        takes the device, dtype and size of the input it runs on.
        """
        centers, strides = [], []
        for level, stride in zip(raw, STRIDES):
            plane = torch.ones_like(level[0, :1])  # (1, H, W)
            centers.append(torch.cat((plane.cumsum(2) - 0.5, plane.cumsum(1) - 0.5)).flatten(1))
            strides.append((plane * stride).flatten(1))
        center = torch.cat(centers, dim=1)
        stride = torch.cat(strides, dim=1)
        flat = torch.cat([level.flatten(2) for level in raw], dim=2)
        left_top, right_bottom, logits, *rest = flat.split(
            [s for s in (2, 2, self.num_classes, self.extra_channels) if s], dim=1
        )
        boxes = torch.cat((center - left_top, center + right_bottom), dim=1) * stride
        return torch.cat((boxes, logits.sigmoid(), *rest), dim=1)

    def forward(self, features: Sequence[Tensor], end2end: bool = False) -> Dict:
        if self.training:
            return {
                "one_to_many": self.branch(features, self.towers(False)),
                "one_to_one": self.branch([f.detach() for f in features], self.towers(True)),
            }
        raw = self.branch(features, self.towers(end2end))
        return {"predictions": self.decode(raw), "raw_outputs": raw}

    def export_outputs(self, out: Dict) -> Tensor:
        """What an exported graph returns: the predictions tensor."""
        return out["predictions"]


class YOLO26SegHead(YOLO26Head):
    """:class:`YOLO26Head` plus instance masks.

    Each branch gains, per level, a mask tower emitting ``NUM_MASKS``
    coefficients per anchor after the class logits, and one
    :class:`Proto26` emits the prototypes those coefficients weight into a
    mask. The output dicts gain ``"protos"``: ``(B, NUM_MASKS, H / 4, W / 4)``
    for an ``H x W`` input; in training also ``"semantic"``, the
    ``(B, nc, H / 8, W / 8)`` auxiliary logits. As in the official head, the
    prototypes enter the one-to-one loss detached (:mod:`.loss`).
    """

    extra_channels = NUM_MASKS

    def __init__(self, in_channels: Sequence[int], num_classes: int, proto_width: int):
        super().__init__(in_channels, num_classes)
        self.proto = Proto26(in_channels, proto_width, NUM_MASKS, num_classes)
        self.one_to_many_mask = _mask_towers(in_channels, NUM_MASKS)
        self.one_to_one_mask = copy.deepcopy(self.one_to_many_mask)

    def towers(self, one_to_one: bool) -> Tuple[nn.ModuleList, ...]:
        return (*super().towers(one_to_one), self.one_to_one_mask if one_to_one else self.one_to_many_mask)

    def forward(self, features: Sequence[Tensor], end2end: bool = False) -> Dict:
        out = super().forward(features, end2end)
        out["protos"], semantic = self.proto(features)
        if semantic is not None:
            out["semantic"] = semantic
        return out

    def export_outputs(self, out: Dict) -> Tuple[Tensor, Tensor]:
        """What an exported graph returns: the predictions and the prototypes."""
        return out["predictions"], out["protos"]


class ClassifyHead(nn.Module):
    """Classification head: a 1x1 convolution to :data:`CLASSIFY_WIDTH` channels,
    global average pooling, dropout and a linear layer to the classes.

    Forward contract, on ``features`` ending in the last backbone map:
        * training: ``{"logits": (B, nc)}``.
        * eval: ``{"probs": (B, nc), "logits": (B, nc)}``, ``probs`` being the
          softmax of the logits, computed here as the official head computes
          it: on the network's device, in its dtype.
    """

    def __init__(self, in_channels: Sequence[int], num_classes: int):
        super().__init__()
        self.num_classes = num_classes
        self.export = False
        self.conv = Conv(in_channels[-1], CLASSIFY_WIDTH, 1)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.drop = nn.Dropout(p=0.0, inplace=True)
        self.linear = nn.Linear(CLASSIFY_WIDTH, num_classes)

    def forward(self, features: Sequence[Tensor]) -> Dict[str, Tensor]:
        logits = self.linear(self.drop(self.pool(self.conv(features[-1])).flatten(1)))
        if self.training:
            return {"logits": logits}
        return {"probs": logits.softmax(1), "logits": logits}

    def export_outputs(self, out: Dict) -> Tensor:
        """What an exported graph returns: the logits."""
        return out["logits"]


def _detect_head(in_channels: Sequence[int], num_classes: int, size: YOLO26Size) -> YOLO26Head:
    return YOLO26Head(in_channels, num_classes)


def _segment_head(in_channels: Sequence[int], num_classes: int, size: YOLO26Size) -> YOLO26SegHead:
    return YOLO26SegHead(in_channels, num_classes, size.channels(PROTO_BASE))


def _classify_head(in_channels: Sequence[int], num_classes: int, size: YOLO26Size) -> ClassifyHead:
    return ClassifyHead(in_channels, num_classes)


@dataclass(frozen=True)
class TaskNetwork:
    """The network of one task after the backbone stages every task shares.

    Attributes:
        head: Builds the head from the channels of the maps it reads, the
            class count and the size.
        pyramid: The backbone ends in SPPF and C2PSA and the neck hands the
            head P3, P4 and P5. Without it there is no SPPF and no neck, and
            the head reads the last backbone map.
        bn_eps: ``eps`` of every batch norm.
        bn_momentum: ``momentum`` of every batch norm.
    """

    head: Callable[[Sequence[int], int, YOLO26Size], nn.Module]
    pyramid: bool = True
    bn_eps: float = 1e-3
    bn_momentum: float = 0.03


# The head of each task, and what its network has between the backbone stages and it.
HEADS = {
    "detect": TaskNetwork(_detect_head),
    "segment": TaskNetwork(_segment_head),
    "classify": TaskNetwork(_classify_head, pyramid=False, bn_eps=1e-5, bn_momentum=0.1),
}


class LibreYOLO26Model(nn.Module):
    """The YOLO26 network of one task (:data:`HEADS`), for one size of the table."""

    def __init__(self, size: str = "n", nb_classes: int = 80, task: str = "detect"):
        super().__init__()
        if size not in YOLO26_SIZES:
            raise ValueError(f"Invalid size: {size}. Must be one of: {list(YOLO26_SIZES)}")
        if task not in HEADS:
            raise ValueError(f"Invalid task: {task}. Must be one of: {list(HEADS)}")
        self.size = size
        self.nc = nb_classes
        self.task = task
        spec, network = YOLO26_SIZES[size], HEADS[task]
        self.backbone = Backbone26(spec, sppf=network.pyramid)
        self.neck = Neck26(spec) if network.pyramid else LastMap(self.backbone.out_channels)
        self.head = network.head(self.neck.out_channels, nb_classes, spec)
        for module in self.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eps, module.momentum = network.bn_eps, network.bn_momentum

    def forward(self, x: Tensor, **head_options):
        """The head's output dict on the maps its task reads; ``head_options``
        go to the head (the two-branch heads take ``end2end``: the one-to-one
        branch instead of the one-to-many). With ``head.export`` set in eval
        mode, the head's ``export_outputs`` of that dict."""
        out = self.head(self.neck(*self.backbone(x)), **head_options)
        if not self.training and self.head.export:
            return self.head.export_outputs(out)
        return out


# =============================================================================
# The network the official predictor and validator run
# =============================================================================


def official_memory_format(device: torch.device) -> torch.memory_format:
    """The weight layout the official loader gives a network on ``device``:
    channels-last on an x86 CPU with oneDNN under Linux or Windows, contiguous
    everywhere else (CUDA included)."""
    channels_last = (
        device.type == "cpu"
        and platform.machine() in ("AMD64", "x86_64")
        and platform.system() in ("Linux", "Windows")
        and torch.backends.mkldnn.is_available()
        and torch.backends.mkldnn.enabled
    )
    return torch.channels_last if channels_last else torch.contiguous_format


def fused_network(model: LibreYOLO26Model) -> LibreYOLO26Model:
    """A new network computing what the official fused YOLO26 network computes.

    Built from ``model``'s state on ``model``'s device, in eval mode, with the
    batch norm of every convolution block folded into its convolution by
    :func:`torch.nn.utils.fusion.fuse_conv_bn_weights` on that device, then
    laid out in :func:`official_memory_format`: the official predictor and
    validator load, fuse and lay out their network the same way. ``model`` is
    not changed, and no hook registered on it is carried over.
    """
    device = next(model.parameters()).device
    with torch.device(device):
        fused = LibreYOLO26Model(size=model.size, nb_classes=model.nc, task=model.task)
    fused.load_state_dict(model.state_dict())
    fused.head.export = model.head.export
    fused.eval()
    with torch.no_grad():
        for block in fused.modules():
            if isinstance(block, Conv) and isinstance(block.bn, nn.BatchNorm2d):
                conv, bn = block.conv, block.bn
                conv.weight, conv.bias = fuse_conv_bn_weights(
                    conv.weight, conv.bias, bn.running_mean, bn.running_var, bn.eps, bn.weight, bn.bias
                )
                block.bn = nn.Identity()
    return fused.to(memory_format=official_memory_format(device)).requires_grad_(False)


__all__ = [
    "CLASSIFY_WIDTH",
    "HEADS",
    "NUM_MASKS",
    "YOLO26_SIZES",
    "YOLO26Size",
    "ClassifyHead",
    "TaskNetwork",
    "YOLO26Head",
    "YOLO26SegHead",
    "Proto26",
    "LibreYOLO26Model",
    "fused_network",
    "official_memory_format",
]
