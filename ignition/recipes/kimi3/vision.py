# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""MoonViT image execution with learned positions, axial RoPE, and spatial merging."""

from dataclasses import dataclass, replace
from functools import partial
from types import SimpleNamespace

import torch
from torch import nn
from transformers.models.kimi_k25.modeling_kimi_k25 import Kimi_K25VisionEncoderLayer

from ignition.components.linear import QuantizedProjection, UnquantizedProjection, prepare_projection
from ignition.components.parallel import TensorParallelShard
from ignition.components.rotary import apply_cached_rotary, prepare_cached_rotary
from ignition.components.varlen_attention import PreparedVarlenAttention
from ignition.components.weights import DirectWeightLoader, quantize_bf16_linear_as_mxfp8
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import RecordedPreparationSession, declare, register_finalizer

# Captured patch capacities. The largest is the image limit of a prepared package: Helios admits an
# image of at most that many patches (16,384 patches are 4,096 image tokens, about 1,790 x 1,790
# pixels) and rejects a larger one. VisionInputs keeps 588 float32 pixels per patch of the largest
# capacity, and the encoder workspace, the attention storage and the temporaries of an uncompiled
# capture are sized by it on every rank that holds the replicated encoder.
PATCH_CAPACITIES = (256, 1024, 4096, 16384)
FEATURES = 16384
HIDDEN = 7168
VISION_HEADS = 12
HEAD_SIZE = 128
INTERMEDIATE = 4096


def head_range(shard):
    """Contiguous, unpadded MoonViT heads; empty ranks still join feature exchanges."""
    width, extra = divmod(VISION_HEADS, shard.world_size)
    first = shard.rank * width + min(shard.rank, extra)
    return first, first + width + int(shard.rank < extra)


def partitions_evenly(shard):
    """Whether MoonViT's projection extents divide into this shard's aligned rank partitions.

    The 4,096-channel MLP divides in 128-channel units and the 1,024-channel hidden state and
    7,168-channel merger output in 64-channel units, which holds for 1, 2, 4, 8 and 16 ranks.
    """
    world = shard.world_size
    return not (INTERMEDIATE % (world * 128) or 1024 % (world * 64) or HIDDEN % (world * 64))


# MoonViT preparation layouts. "replicated" keeps the deployed selection: the MXFP8 rank partition
# when online conversion applies and the projection extents divide, otherwise the complete BF16
# encoder on every rank. The reduction layouts partition attention and (in "reduction") the MLP with
# exact BF16 checkpoint slices at nine ranks, compute local projection partials in FP32, reduce them
# in FP32 over the copy-engine ring, and round the completed sum once to BF16.
VISION_LAYOUTS = ("replicated", "attention-reduction", "reduction")
REDUCTION_LAYOUTS = VISION_LAYOUTS[1:]
REDUCTION_WORLD = 9
# One reduction packet holds a local partial matrix: 1,024 MoonViT hidden columns of FP32 values.
REDUCTION_COLUMNS = 1024
# The 4,096-row fc0 slice: eight 448-row ranks and a 512-row last rank cover it exactly, so the
# local GEMM keeps its logical N and the reduction keeps the 1,024 output columns.
MLP_ROWS = 448


def select_vision_layout(shard, online_mxfp8, layout="replicated"):
    """Select the MoonViT preparation layout of one rank.

    "replicated" keeps the deployed selection. The reduction layouts are explicit: they require
    nine ranks and BF16 checkpoint precision because they slice, rather than convert, the checkpoint
    matrices, and they reduce FP32 partials through a caller-owned copy-engine channel.
    """
    if layout not in VISION_LAYOUTS:
        raise ValueError("vision layout must be " + ", ".join(VISION_LAYOUTS))
    if layout in REDUCTION_LAYOUTS:
        if shard.world_size != REDUCTION_WORLD:
            raise ValueError("vision reduction layouts are prepared only on nine ranks")
        return layout
    return "mxfp8-sharded" if encoder_shard(shard, online_mxfp8) is not None else "replicated"


def reduction_rows(patches):
    """Rows of one rank's padded FP32 reduction packet.

    The copy-engine ring addresses eight-element FP32 groups of each rank's shard, so a packet
    stores ceil(patches / 9) * 9 rows of 1,024 columns: the local partials in the first patches
    rows and a zero tail that only the transport carries. Every element of one packet is reduced by
    the ring; the tail's results are never copied into an activation.
    """
    if type(patches) is not int or patches <= 0:
        raise ValueError("vision reduction packets require a positive patch capacity")
    rows = -(-patches // REDUCTION_WORLD) * REDUCTION_WORLD
    if rows * REDUCTION_COLUMNS % (REDUCTION_WORLD * 8):
        raise ValueError("vision reduction packets must cover whole eight-element FP32 groups")
    return rows


def reduction_packet_bytes(patches):
    """Bytes of the padded FP32 packet of one patch capacity: the channel must cover the largest."""
    return reduction_rows(patches) * REDUCTION_COLUMNS * 4


#: The dedicated vision channel's capacity: the padded FP32 packet of the largest captured capacity.
FP32_REDUCTION_BYTES = reduction_packet_bytes(PATCH_CAPACITIES[-1])


def mlp_row_range(shard):
    """The exact fc0 rows of one reduction-layout rank: 448 on ranks 0-7 and 512 on rank 8."""
    if shard.world_size != REDUCTION_WORLD:
        raise ValueError("vision reduction layouts are prepared only on nine ranks")
    first = shard.rank * MLP_ROWS
    rows = INTERMEDIATE - (shard.world_size - 1) * MLP_ROWS if shard.rank == shard.world_size - 1 else MLP_ROWS
    return first, first + rows


def reference_attention_required(layout, packed_partition, heads):
    """Whether a preparation must tune and inherit the unpartitioned twelve-head schedule.

    BF16 tile-probability rounding depends on the attention reduction tile, so a layout that
    executes fewer than twelve heads per rank inherits the unpartitioned schedule's selection.
    """
    return packed_partition or (layout in REDUCTION_LAYOUTS and heads < VISION_HEADS)


def reduction_partitions(name, shard, *, mlp):
    """Exact BF16 checkpoint slices of one reduction-layout rank.

    Attention keeps head-complete rows of the fused QKV matrix and the matching input columns of
    the output projection. The full layout additionally takes the exact fc0 rows and the matching
    fc1 input columns of the same range, so the local MLP consumes its own activation slice.
    """
    first, last = head_range(shard)
    head_columns = first * HEAD_SIZE, last * HEAD_SIZE
    if name.endswith('.wqkv.weight'):
        return tuple((offset + head_columns[0], offset + head_columns[1])
                     for offset in (0, VISION_HEADS * HEAD_SIZE, 2 * VISION_HEADS * HEAD_SIZE)), None
    if name.endswith('.wo.weight'):
        return (None,), head_columns
    if mlp and name.endswith('.mlp.fc0.weight'):
        return (mlp_row_range(shard),), None
    if mlp and name.endswith('.mlp.fc1.weight'):
        rows = mlp_row_range(shard)
        return (None,), rows
    return None


def encoder_shard(shard, online_mxfp8):
    """The MoonViT partition prepared beside a decoder shard, or None for the replicated encoder.

    Sharded vision stores packed MXFP8 projections and exchanges head and output-row partitions,
    so it needs MXFP8 conversion and extents that divide among the ranks. Every other plan keeps
    the complete BF16 encoder on each rank, which computes all features without an exchange; the
    rank then publishes the columns of its padded hidden partition. Nine ranks take this layout.
    """
    return shard if online_mxfp8 and partitions_evenly(shard) else None


def projection_partitions(name, shard):
    """Checkpoint row groups and columns for one MoonViT or merger projection."""
    first, last = head_range(shard)
    channels = first * HEAD_SIZE, last * HEAD_SIZE
    intermediate = shard.partition(INTERMEDIATE, alignment=128)
    if name.endswith('.wqkv.weight'):
        return tuple((offset + channels[0], offset + channels[1])
                     for offset in (0, VISION_HEADS * HEAD_SIZE, 2 * VISION_HEADS * HEAD_SIZE)), None
    if name.endswith('.wo.weight'):
        return (shard.partition(1024, alignment=64),), None
    if name.endswith('.mlp.fc0.weight') or name == 'mm_projector.proj.0.weight':
        return (intermediate,), None
    if name.endswith('.mlp.fc1.weight'):
        return (shard.partition(1024, alignment=64),), None
    if name == 'mm_projector.proj.2.weight':
        return (shard.partition(HIDDEN, alignment=64),), None
    return None


@dataclass(frozen=True)
class VisionWeights:
    """MoonViT tensors in one prepared layout.

    layout is "replicated" (the complete BF16 encoder on every rank), "mxfp8-sharded" (packed MXFP8
    projections partitioned beside a divisible decoder shard), or "attention-reduction" / "reduction"
    (exact BF16 slices reduced through FP32 partials). shard is the partition the tensors were
    prepared with, which is the decoder shard for a reduction layout.
    """
    tensors: dict[str, object]
    shard: TensorParallelShard = TensorParallelShard(0, 1)
    layout: str | None = None

    def __post_init__(self):
        layout = self.layout
        if layout is None:
            layout = "mxfp8-sharded" if self.shard.world_size > 1 else "replicated"
        if layout not in ("replicated", "mxfp8-sharded", *REDUCTION_LAYOUTS):
            raise ValueError("unknown MoonViT preparation layout")
        object.__setattr__(self, "layout", layout)

    @property
    def reduction(self):
        """Whether the layout reduces FP32 local partials across ranks."""
        return self.layout in REDUCTION_LAYOUTS

    @classmethod
    def load(cls, manifest, device, progress=None, *, shard=None, online_mxfp8=False, layout="replicated"):
        """Load head and MLP partitions before optional MXFP8 conversion.

        Conversion covers attention QKV/output, encoder MLPs and merger linears.
        Patch convolution, learned positions and normalization retain their stored precision.
        Omitting ``shard`` retains the replicated encoder layout.
        """
        shard = TensorParallelShard(0, 1) if shard is None else shard
        # The plan's online MXFP8 conversion applies to the target and draft model; a MoonViT
        # reduction layout always keeps the checkpoint's BF16 projections.
        convert = online_mxfp8 and layout not in REDUCTION_LAYOUTS
        if layout in REDUCTION_LAYOUTS:
            if shard.world_size != REDUCTION_WORLD:
                raise ValueError("vision reduction layouts are prepared only on nine ranks")
            partition = lambda name: reduction_partitions(name, shard, mlp=layout == "reduction")
        else:
            shard.partition(INTERMEDIATE, alignment=128)
            partition = lambda name: projection_partitions(name, shard)
        tensors = {}
        with DirectWeightLoader(manifest, device, prefixes=('vision_tower.', 'mm_projector.'), progress=progress) as loader:
            for name in sorted(loader._selected_names()):
                partitions = partition(name)
                if partitions is None:
                    tensors[name] = loader.load_tensor(name)
                    continue
                rows, columns = partitions
                source = loader._sources[name]
                if source.ndim != 2 or source.dtype != torch.bfloat16:
                    raise ValueError(f"{name}: expected unquantized BF16 vision projection")
                if (rows[0] is not None and rows[0][0] == rows[0][1]) or (
                        columns is not None and columns[0] == columns[1]):
                    # Empty-head ranks still join feature exchanges but execute no local attention.
                    tensors[name] = None
                    continue
                # Routed-expert checkpoint metadata does not describe these BF16 vision matrices.
                pieces = tuple(loader.load_tensor(name, extent=(
                    slice(*(extent or (0, source.shape[0]))),
                    slice(*(columns or (0, source.shape[1]))))) for extent in rows)
                weight = pieces[0] if len(pieces) == 1 else torch.cat(pieces)
                del pieces
                if convert:
                    weight = quantize_bf16_linear_as_mxfp8(weight, retain_scale_rows=False)
                tensors[name] = weight
        return cls(tensors, shard, layout if layout in REDUCTION_LAYOUTS
                   else ("mxfp8-sharded" if shard.world_size > 1 else "replicated"))


@dataclass(frozen=True)
class VisionInputs:
    vision_pixel_values: torch.Tensor
    vision_position_ids: torch.Tensor
    vision_interpolation_indices: torch.Tensor
    vision_interpolation_weights: torch.Tensor
    vision_merge_indices: torch.Tensor
    vision_cu_seqlens: torch.Tensor
    vision_num_patches: torch.Tensor
    vision_num_features: torch.Tensor
    vision_slot: torch.Tensor
    vision_generation: torch.Tensor
    vision_feature_offset: torch.Tensor

    @classmethod
    def allocate(cls, device):
        def zeros(shape, dtype=torch.int32):
            return torch.zeros(shape, dtype=dtype, device=device)
        n = PATCH_CAPACITIES[-1]
        return cls(zeros((n, 588), torch.float32), zeros((n, 2), torch.int64),
            zeros((n, 4), torch.int64), zeros((n, 4), torch.float32), zeros((n // 4, 4)),
            zeros(2), zeros(1), zeros(1), zeros(1) - 1, zeros(1, torch.int64), zeros(1))

    def buffers(self):
        return {name: getattr(self, name) for name in self.__dataclass_fields__}


@dataclass(frozen=True)
class VisionScratch:
    """Caller-owned MoonViT storage of one patch capacity and preparation layout.

    Attention output, MLP output, and the merger staging alias serially. A reduction layout also
    owns one padded FP32 owner packet whose leading patch rows hold local partials and whose zero
    tail only the ring carries; other layouts hold an empty storage.
    """

    patches: torch.Tensor
    hidden: torch.Tensor
    qkv: torch.Tensor
    query: torch.Tensor
    key: torch.Tensor
    value: torch.Tensor
    attended: torch.Tensor
    projected: torch.Tensor
    mlp_up: torch.Tensor
    mlp_down: torch.Tensor
    merged: torch.Tensor
    activated: torch.Tensor
    output: torch.Tensor
    normalized: torch.Tensor
    reduction: torch.Tensor | None = None

    @staticmethod
    def workspace_elements(patches, shard=None, layout="replicated"):
        shard = TensorParallelShard(0, 1) if shard is None else shard
        if layout not in VISION_LAYOUTS:
            raise ValueError("vision layout must be " + ", ".join(VISION_LAYOUTS))
        if type(patches) is not int or patches <= 0 or patches % 4:
            raise ValueError("vision patch capacity must be a positive multiple of four")
        heads = -(-VISION_HEADS // shard.world_size)
        if layout in REDUCTION_LAYOUTS:
            if shard.world_size != REDUCTION_WORLD:
                raise ValueError("vision reduction layouts are prepared only on nine ranks")
            # The merger stays replicated. The attention-only layout keeps the MLP complete; the
            # full layout's largest local slice is the last rank's.
            intermediate = (INTERMEDIATE if layout == "attention-reduction"
                            else INTERMEDIATE - (shard.world_size - 1) * MLP_ROWS)
        else:
            shard.partition(INTERMEDIATE, alignment=128)
            intermediate = INTERMEDIATE // shard.world_size
        return max(patches * width for width in (588, 3 * heads * HEAD_SIZE, intermediate,
                   INTERMEDIATE // 4, HIDDEN // 4))

    @classmethod
    def allocate(cls, patches, device, *, shard=None, layout="replicated", work=None, buffers=None):
        shard = TensorParallelShard(0, 1) if shard is None else shard
        if layout not in VISION_LAYOUTS:
            raise ValueError("vision layout must be " + ", ".join(VISION_LAYOUTS))
        reduction = layout in REDUCTION_LAYOUTS
        if reduction:
            if shard.world_size != REDUCTION_WORLD:
                raise ValueError("vision reduction layouts are prepared only on nine ranks")
            first, last = head_range(shard)
            heads = last - first
            heads_max = -(-VISION_HEADS // shard.world_size)
            intermediate = (INTERMEDIATE if layout == "attention-reduction"
                            else INTERMEDIATE - (shard.world_size - 1) * MLP_ROWS
                            if shard.rank == shard.world_size - 1 else MLP_ROWS)
        else:
            shard.partition(INTERMEDIATE, alignment=128)
            first, last = head_range(shard)
            heads = last - first
            # The attention storage reserves the widest local head partition on every rank.
            heads_max = -(-VISION_HEADS // shard.world_size)
            intermediate = INTERMEDIATE // shard.world_size
        elements = cls.workspace_elements(patches, shard, layout)
        def zeros(*shape):
            return (torch.zeros(shape, dtype=torch.bfloat16, device=device) if buffers is None
                    else buffers.zeros(shape, torch.bfloat16))
        work = zeros(elements) if work is None else work
        if (work.ndim != 1 or work.numel() < elements or not work.is_contiguous()
                or work.dtype != torch.bfloat16 or work.device != torch.device(device)):
            raise ValueError("vision workspace requires contiguous BF16 storage for its projection and merge capacities")
        projected = zeros(patches, 1024)
        # Reserve identical pool offsets on all ranks, including the smaller head shards.
        attention_width = patches * heads_max * HEAD_SIZE
        attention_storage = zeros(max(3 * attention_width, patches * 1024))
        attention = attention_storage[:3 * attention_width].view(3, attention_width)
        q, k, v = (plane[:patches * heads * HEAD_SIZE].view(patches, heads, HEAD_SIZE) for plane in attention)
        def view(rows, width):
            return work[:rows * width].view(rows, width)
        packet = None
        if reduction:
            shape = (reduction_rows(patches), REDUCTION_COLUMNS)
            packet = (torch.zeros(shape, dtype=torch.float32, device=device) if buffers is None
                      else buffers.zeros(shape, torch.float32))
        merger = INTERMEDIATE if reduction else intermediate
        # Patch projection, attention output, MLP activation, and spatial merging execute serially.
        return cls(view(patches, 588), projected, view(patches, 3 * heads * HEAD_SIZE), q, k, v,
            view(patches, heads * HEAD_SIZE), projected, view(patches, intermediate), projected,
            view(patches // 4, INTERMEDIATE), projected.view(-1)[:patches // 4 * merger].view(patches // 4, merger),
            view(patches // 4, HIDDEN), attention_storage[:patches * 1024].view(patches, 1024), packet)

    def rows(self, patches):
        def cut(name, value):
            if name == 'reduction':
                return None if value is None else value[:reduction_rows(patches)]
            return value[:patches // 4 if name in ('merged', 'activated', 'output') else patches]
        return type(self)(*(cut(name, getattr(self, name)) for name in self.__dataclass_fields__))


def _projection(source, weight, output, *, session, workspace, name, retain_packed_weights=False,
                output_partition=None):
    if retain_packed_weights or output_partition is not None:
        return QuantizedProjection(source, weight, output, session=session, workspace=workspace,
            activation_mode='a16', retain_packed_weights=retain_packed_weights,
            output_partition=output_partition, name=name)
    return prepare_projection(source, weight, output, session=session, workspace=workspace,
                              activation_mode='a16', name=name)


class _Projection(nn.Module):
    def __init__(self, weight, source, output, *, session, workspace, name, retain_packed_weights=False):
        super().__init__()
        self.operation = _projection(source, weight, output, session=session, workspace=workspace,
            name=name, retain_packed_weights=retain_packed_weights)

    def forward(self, source):
        return self.operation(source)


@dataclass(frozen=True)
class _ReductionOutput:
    """One padded FP32 owner packet and the reduction the encoder's output projections share.

    Every output projection of a graph writes the packet's leading patch rows before its own
    reduction, so the packet is serial storage rather than per-layer state. Calls on the channel
    run in graph order.
    """

    packet: torch.Tensor
    rows: int
    reduce: object

    @classmethod
    def prepare(cls, scratch, reduction_factory, *, name):
        packet = scratch.reduction
        if packet is None:
            raise ValueError("reduction vision layouts require a padded FP32 packet in their scratch")
        if packet.dtype != torch.float32 or not packet.is_contiguous() or packet.data_ptr() % 16:
            raise ValueError("vision reduction packets require contiguous 16-byte-aligned FP32 storage")
        return cls(packet, scratch.patches.shape[0],
                   reduction_factory(packet, scratch.projected, name=name))


class _ReductionProjection(nn.Module):
    """A local FP32 projection partial reduced once to BF16 across ranks.

    The projection writes rows [:rows] of the padded packet. The ring reduces the whole packet in
    FP32 arithmetic and returns the packet's single BF16 rounding, so the output copy converts no
    value again. The packet's zero padding rows are reduced but never read.
    """

    def __init__(self, weight, source, reduction, *, session, name):
        super().__init__()
        partial = reduction.packet[:reduction.rows]
        if (partial.shape != (reduction.rows, reduction.packet.shape[1]) or partial.data_ptr() % 16
                or not partial.is_contiguous()):
            raise ValueError("reduced projection partials require a contiguous 16-byte-aligned prefix")
        self.partial = partial
        self.projection = UnquantizedProjection(source, weight, partial, session=session, name=name + '.gemm')
        self.reduce = reduction.reduce

    def forward(self, source):
        self.projection(source)
        return self.reduce()


@dataclass(frozen=True)
class ProjectionGatherScratch:
    """Bounded, serially reused storage, disjoint from live encoder inputs and outputs."""

    input: torch.Tensor
    head_send: torch.Tensor
    head_received: torch.Tensor
    output: torch.Tensor
    head_columns: torch.Tensor
    rows: int

    @classmethod
    def allocate(cls, rows, shard, device, *, buffers=None):
        if type(rows) is not int or not 0 < rows <= 1024:
            raise ValueError("vision gather scratch requires one through 1024 rows")
        heads = -(-VISION_HEADS // shard.world_size)
        def zeros(width):
            shape = (rows * width,)
            return (torch.zeros(shape, dtype=torch.bfloat16, device=device) if buffers is None
                    else buffers.zeros(shape, torch.bfloat16))
        columns = [rank * heads * HEAD_SIZE + column for rank in range(shard.world_size)
                   for column in range((head_range(TensorParallelShard(rank, shard.world_size))[1]
                                        - head_range(TensorParallelShard(rank, shard.world_size))[0]) * HEAD_SIZE)]
        return cls(zeros(INTERMEDIATE), zeros(heads * HEAD_SIZE),
                   zeros(heads * shard.world_size * HEAD_SIZE), zeros(HIDDEN // shard.world_size),
                   torch.tensor(columns, dtype=torch.int64, device=device), rows)


class _GatherProjection(nn.Module):
    """Gather full-K inputs, compute output-row shards, and gather their BF16 results.

    Projection partial sums never cross ranks. Transport padding applies only to
    uneven head partitions; checkpoint weights and the GEMM input remain unpadded.
    """

    def __init__(self, weight, source, output, *, shard, scratch, gather_factory,
                 session, workspace, name, heads=False):
        super().__init__()
        columns = weight.shape[1] if isinstance(weight, torch.Tensor) else weight.in_features
        local_output = weight.shape[0] if isinstance(weight, torch.Tensor) else weight.out_features
        if (source.ndim != 2 or output.shape != (source.shape[0], local_output * shard.world_size)
                or source.dtype != torch.bfloat16 or output.dtype != source.dtype
                or source.device != output.device or not source.is_contiguous() or not output.is_contiguous()
                or columns > INTERMEDIATE or local_output > HIDDEN // shard.world_size):
            raise ValueError("vision output-row projection requires matching contiguous BF16 rows")
        if source.numel() and (source.data_ptr() < output.data_ptr() + output.nbytes
                              and output.data_ptr() < source.data_ptr() + source.nbytes):
            raise ValueError("vision output-row projection requires disjoint input and output storage")
        self.heads, self.output, self.source_columns = heads, output, source.shape[1]
        self.head_columns = scratch.head_columns
        padding = -(-VISION_HEADS // shard.world_size) * HEAD_SIZE
        if (heads and (columns != VISION_HEADS * HEAD_SIZE or source.shape[1] > padding)
                or not heads and source.shape[1] * shard.world_size != columns):
            raise ValueError("vision input partitions do not cover the projection's full reduction dimension")
        self.parts = []
        projections = {}
        for index, begin in enumerate(range(0, source.shape[0], scratch.rows)):
            end = min(begin + scratch.rows, source.shape[0])
            rows = end - begin
            x = scratch.input[:rows * columns].view(rows, columns)
            y = scratch.output[:rows * local_output].view(rows, local_output)
            send = scratch.head_send[:rows * padding].view(rows, padding) if heads else None
            gathered = (scratch.head_received[:rows * padding * shard.world_size]
                        .view(rows, padding * shard.world_size)) if heads else x
            input_gather = gather_factory(send if heads else source[begin:end], gathered,
                                          name=f'{name}.input.{index}')
            if rows not in projections:
                packed = not isinstance(weight, torch.Tensor)
                # Small expanded GEMMs change accumulation when N is partitioned.
                # Preserve the full reference geometry only when M is unchunked;
                # stored weights and the input/output exchanges stay partitioned.
                full_extent = packed and source.shape[0] <= scratch.rows and rows >= 128
                partition = ((output.shape[1], shard.rank * local_output,
                              (shard.rank + 1) * local_output) if full_extent else None)
                projections[rows] = _projection(x, weight, y, session=session, workspace=workspace,
                    name=f'{name}.rows{rows}', retain_packed_weights=packed and not full_extent,
                    output_partition=partition)
            output_gather = gather_factory(y, output[begin:end], name=f'{name}.output.{index}')
            self.parts.append((begin, end, send, gathered, x, y, input_gather, projections[rows], output_gather))

    def forward(self, source):
        for begin, end, send, gathered, x, y, input_gather, projection, output_gather in self.parts:
            if self.heads:
                if self.source_columns < send.shape[1]:
                    send.zero_()
                if self.source_columns:
                    send[:, :self.source_columns].copy_(source[begin:end])
                input_gather(send)
                torch.index_select(gathered, 1, self.head_columns, out=x)
            else:
                input_gather(source[begin:end])
            projection(x)
            output_gather(y)
        return self.output


class _InplaceGELU(nn.Module):
    def forward(self, source):
        return torch.ops.aten.gelu.out(source, approximate="tanh", out=source)


class _RMSNorm(nn.Module):
    """Prepared normalization with caller storage and native Torch rounding."""

    def __init__(self, weight, source, output, eps=None, *, session, name):
        super().__init__()
        from ignition.components.rms_norm import PreparedTorchRMSNorm

        self.weight = nn.Parameter(weight, requires_grad=False)
        self.output, self.eps = output, eps
        self.operation = PreparedTorchRMSNorm(source, self.weight, output, eps=eps, session=session, name=name)

    def forward(self, source):
        return self.operation(source)


class _Attention(nn.Module):
    def __init__(self, weights, scratch, cu, positions, *, session, workspace, name,
                 shard, gather_scratch, gather_factory, reduction=None):
        super().__init__()
        s = scratch
        self.scratch = scratch
        self.positions = positions
        self.heads = s.query.shape[1]
        self.attention_name = name + '.attention'
        if self.heads:
            self.qkv = _Projection(weights['wqkv.weight'], s.hidden, s.qkv,
                session=session, workspace=workspace, name=name + '.qkv',
                retain_packed_weights=shard.world_size > 1 and not isinstance(weights['wqkv.weight'], torch.Tensor))
        if reduction is not None:
            # The local output partial is reduced across ranks and stored as BF16.
            self.output = _ReductionProjection(weights['wo.weight'], s.attended, reduction,
                session=session, name=name + '.output')
        elif shard.world_size == 1:
            self.output = _Projection(weights['wo.weight'], s.attended, s.projected,
                session=session, workspace=workspace, name=name + '.output')
        else:
            self.output = _GatherProjection(weights['wo.weight'], s.attended, s.projected,
                shard=shard, scratch=gather_scratch, gather_factory=gather_factory,
                session=session, workspace=workspace, name=name + '.output', heads=True)
        if self.heads:
            self.attend = PreparedVarlenAttention(s.query, s.key, s.value, cu, s.attended.view_as(s.query),
                session=session, workspace=workspace, name=name + '.attention')
        elif isinstance(workspace, ScratchArena):
            # Varlen attention binds one byte-buffer view per layer on head-owning ranks.
            # Empty ranks reserve the corresponding view without launching attention.
            register_finalizer(session, lambda: workspace.views(((0,), torch.uint8)), workspace=workspace)

    def forward(self, source, *, cu_seqlens, position_embeddings):
        s = self.scratch
        if self.heads:
            q, k, v = self.qkv(source).view(-1, 3, self.heads, HEAD_SIZE).unbind(1)
            apply_cached_rotary(q, k, position_embeddings, self.positions, s.query, s.key, True)
            s.value.copy_(v)
            self.attend()
        return self.output(s.attended)


def _declare_reference_attention(rows, device, *, session, workspace, name):
    """Tune the unpartitioned head geometry without retaining its Q/K/V storage."""
    from torch._subclasses.fake_tensor import FakeTensorMode
    from b12x.attention import varlen
    from b12x.preparation import PreparedCall
    from ignition.preparation.fixtures import varlen_attention as fixtures

    # Declarations need only metadata. Private benchmark operands belong to
    # one live tuning race and are released before serving capture.
    with FakeTensorMode():
        q, k, v, out = (torch.empty((rows, VISION_HEADS, HEAD_SIZE),
            dtype=torch.bfloat16, device=device) for _ in range(4))
        cu = torch.empty((2,), dtype=torch.int32, device=device)
        plan = varlen.plan(q, k, v, cu, max_seqlen_q=rows, max_seqlen_k=rows, causal=False)
    arguments = dict(q=q, k=k, v=v, out=out, cu_seqlens_q=cu,
        max_seqlen_q=rows, max_seqlen_k=rows, softmax_scale=HEAD_SIZE**-.5, causal=False)
    inputs = fixtures.input_factory(arguments, storage=session.benchmark_storage, session=session)
    call = partial(fixtures.benchmark_call, arguments=arguments, inputs=inputs, workspace=workspace)

    def retain_selection(state):
        # This declaration supplies a numerical schedule, not a serving call.
        # Only the tuning races need Q/K/V operands; retain no reference binding.
        return PreparedCall(run=lambda: None)

    declare(session, (plan.request(name=name, prepare_call=retain_selection, benchmark_call=call),))


def resolve_reference_attention(session, requests, finalists, *, encoders, coordinator=None):
    """Make local head partitions inherit the unpartitioned numerical schedule.

    BF16 tile-probability rounding depends on the attention reduction tile.
    Independently tuning one, two, and twelve heads can change image features.
    The unpartitioned shape is tuned normally; its legal tile selection is
    transferred to local heads through the existing contextual preparation phase.
    """
    from b12x.attention import varlen
    from b12x.preparation import FrozenMapping

    del finalists
    choices, obligations, replacements, schedules = {}, [], {}, []
    references = tuple(encoder.reference_attention_name for encoder in encoders
                       if encoder.reference_attention_name is not None)
    if coordinator is not None and not coordinator.same_on_every_rank(references):
        raise ValueError('vision ranks declared different unpartitioned attention schedules')
    for encoder in encoders:
        name = encoder.reference_attention_name
        if name is None:
            continue
        reference = requests[name].plan
        config = reference.selection.config
        payload = reference.contract.config_payload(config).to_dict()
        source_rank = None
        if coordinator is not None:
            import torch.distributed as dist

            # Head partitions need one unpartitioned schedule even when the
            # enclosing preparation session uses rank-local tuning.
            source_rank = coordinator.ranks[0]
            selected = [payload if dist.get_rank() == source_rank else None]
            dist.broadcast_object_list(selected, src=source_rank, group=coordinator.group)
            payload = selected[0]
            config = reference.contract.decode_config(FrozenMapping(payload))
        schedules.append(dict(reference=name, reference_rank=source_rank, config=payload))
        for block in encoder.blocks:
            attention = getattr(block.attn, 'attend', None)
            if attention is None:
                continue
            request_name = block.attn.attention_name
            request = requests[request_name]
            original = request.plan
            key = id(original)
            if key not in replacements:
                alternative = varlen.plan(attention.q, attention.k, attention.v, attention.cu,
                    max_seqlen_q=attention.max_seqlen, max_seqlen_k=attention.max_seqlen,
                    causal=False, override=config)
                if not original.same_declaration_except_override(alternative):
                    raise ValueError('head partition scheduling changed the attention operation contract')
                replacements[key] = alternative
                obligations.append(replace(request, name=request_name + '.unpartitioned_schedule',
                    plan=alternative, benchmark_call=None, finalist_policy=None))
            elif replacements[key].override != config:
                raise ValueError('one shared attention plan cannot inherit different reduction schedules')
            choices[request_name] = replacements[key]
    if obligations:
        result = session.prepare_context_plans(obligations)
        result.close()
    for encoder in encoders:
        encoder.attention_schedule_ready = True
        encoder.reference_attention_name = None
    return choices, dict(objective='Preserve unpartitioned attention arithmetic across head shards',
                         schedules=schedules, partitioned_operators=len(choices))


class PreparedVision:
    """MoonViT with the prepared layout's output projections, attention, and exchanges.

    gather_factory(source, output, name=...) prepares a column all-gather into caller-owned
    output; reduction_factory(packet, output, name=...) prepares one FP32 owner-packet reduction
    into a BF16 matrix. Every runtime must hold at least chunk_rows rows; serial projections reuse
    bounded input, local-output, and reduction-packet staging.
    """

    def __init__(self, weights, scratch, inputs, *, session, workspace, name, buffers=None,
                 gather_factory=None, reduction_factory=None, chunk_rows=1024):
        self.scratch, self.inputs = scratch, inputs
        s, tensors = scratch, weights.tensors
        layout = weights.layout
        reduction = weights.reduction
        gathered = not reduction and weights.shard.world_size > 1
        # Output projections remain present even on ranks with no local heads.
        packed_partition = (gathered
                            and not isinstance(tensors.get('vision_tower.encoder.blocks.0.wo.weight'), torch.Tensor))
        first, last = head_range(weights.shard)
        heads = last - first
        if reduction:
            if reduction_factory is None:
                raise ValueError("reduction vision layouts require a caller-owned FP32 reduction factory")
            intermediate = (INTERMEDIATE if layout == "attention-reduction"
                            else mlp_row_range(weights.shard)[1] - mlp_row_range(weights.shard)[0])
        else:
            intermediate = INTERMEDIATE // weights.shard.world_size
        if s.query.shape[1] != heads or s.mlp_up.shape[1] != intermediate:
            raise ValueError("vision scratch does not match the checkpoint's head and intermediate partitions")
        if gathered and gather_factory is None:
            raise ValueError("sharded vision requires a caller-owned prepared all-gather factory")
        if type(chunk_rows) is not int or not 0 < chunk_rows <= 1024:
            raise ValueError("vision projection chunks require one through 1024 rows")
        if reduction:
            self.compilation_variant = f'{layout}-heads{heads}-intermediate{intermediate}'
            self.reduction = _ReductionOutput.prepare(s, reduction_factory, name=name + '.reduction')
        else:
            self.compilation_variant = f'heads{heads}-intermediate{s.mlp_up.shape[1]}'
            self.reduction = None
        n, device = s.patches.shape[0], s.patches.device
        def zeros(shape, dtype=torch.int32):
            return (torch.zeros(shape, dtype=dtype, device=device) if buffers is None
                    else buffers.zeros(shape, dtype))
        self.positions = zeros((n, 2), torch.int64)
        self.interpolation_indices = zeros((n, 4), torch.int64)
        self.interpolation_weights = zeros((n, 4), torch.float32)
        self.merge_indices = zeros((n // 4, 4), torch.int64)
        self.cu = zeros((2,))
        self.num_patches, self.num_features = zeros((1,)), zeros((1,))
        gather_scratch = (ProjectionGatherScratch.allocate(min(n, chunk_rows), weights.shard, device,
                                                           buffers=buffers) if gathered else None)

        def output_projection(weight, source, output, *, name):
            if gather_scratch is None:
                return _Projection(weight, source, output, session=session, workspace=workspace, name=name)
            return _GatherProjection(weight, source, output, shard=weights.shard, scratch=gather_scratch,
                gather_factory=gather_factory, session=session, workspace=workspace, name=name)

        self.frequencies = 1. / (10000 ** (torch.arange(0, 128, 4, dtype=torch.float32, device=device) / 128))
        angles = torch.arange(512, dtype=torch.float32, device=device)[:, None] * self.frequencies
        self.rotary = torch.view_as_real(torch.polar(torch.ones_like(angles), angles))
        self.rotary_positions = torch.arange(n, dtype=torch.int32, device=device)
        prepare_cached_rotary(session)
        self.position_weight = tensors['vision_tower.patch_embed.pos_emb.weight'].reshape(-1, 1024)
        self.patch = UnquantizedProjection(s.patches, tensors['vision_tower.patch_embed.proj.weight'].flatten(1),
            s.hidden, session=session, name=name + '.patch')
        self.blocks = []
        config = SimpleNamespace(hidden_size=1024, num_attention_heads=12, intermediate_size=4096, hidden_act='gelu_pytorch_tanh')
        for layer in range(27):
            prefix = f'vision_tower.encoder.blocks.{layer}.'
            w = {key.removeprefix(prefix): value for key, value in tensors.items() if key.startswith(prefix)}
            with torch.device('meta'):
                block = Kimi_K25VisionEncoderLayer(config)
            block.norm1 = _RMSNorm(w['norm0.weight'], s.hidden, s.normalized,
                                  session=session, name=f'{name}.{layer}.norm1')
            block.norm2 = _RMSNorm(w['norm1.weight'], s.hidden, s.normalized,
                                  session=session, name=f'{name}.{layer}.norm2')
            block.attn = _Attention(w, s, self.cu, self.rotary_positions,
                session=session, workspace=workspace, name=f'{name}.{layer}', shard=weights.shard,
                gather_scratch=gather_scratch, gather_factory=gather_factory, reduction=self.reduction)
            block.mlp.fc1 = _Projection(w['mlp.fc0.weight'], s.hidden, s.mlp_up,
                session=session, workspace=workspace, name=f'{name}.{layer}.up',
                retain_packed_weights=packed_partition)
            # The activation is the only consumer of the up projection's output.
            block.mlp.act = _InplaceGELU()
            if reduction and layout == "reduction":
                # The local fc0 row slice feeds the matching fc1 input columns; the reduced
                # output is the MLP's contribution to the unchanged residual path.
                block.mlp.fc2 = _ReductionProjection(w['mlp.fc1.weight'], s.mlp_up, self.reduction,
                    session=session, name=f'{name}.{layer}.down')
            else:
                block.mlp.fc2 = output_projection(w['mlp.fc1.weight'], s.mlp_up, s.mlp_down,
                                                  name=f'{name}.{layer}.down')
            block.eval()
            self.blocks.append(block)
        self.norm = _RMSNorm(tensors['vision_tower.encoder.final_layernorm.weight'], s.hidden, s.normalized,
                             session=session, name=name + '.norm')
        self.up = _Projection(tensors['mm_projector.proj.0.weight'], s.merged, s.activated,
                             session=session, workspace=workspace, name=name + '.merge_up',
                             retain_packed_weights=packed_partition)
        self.down = output_projection(tensors['mm_projector.proj.2.weight'], s.activated, s.output,
                                      name=name + '.merge_down')
        self.post_norm = _RMSNorm(tensors['mm_projector.post_norm.weight'], s.output, s.output, 1e-5,
                                  session=session, name=name + '.post_norm')
        self.reference_attention_name = None
        self.attention_schedule_ready = True
        if reference_attention_required(layout, packed_partition, heads):
            # A local head partition inherits the unpartitioned schedule: BF16 tile-probability
            # rounding depends on the attention reduction tile.
            if not isinstance(session, RecordedPreparationSession):
                raise ValueError("sharded vision requires recorded reference-attention preparation")
            self.reference_attention_name = name + '.unpartitioned_attention'
            _declare_reference_attention(n, device, session=session, workspace=workspace,
                                         name=self.reference_attention_name)
            self.attention_schedule_ready = False

    def rotary_embeddings(self):
        rotary = self.rotary[self.positions.flip((1,))].transpose(1, 2).flatten(1, 2)
        return torch.cat((rotary[..., 0], rotary[..., 1]), dim=-1)

    def __call__(self):
        if not self.attention_schedule_ready:
            raise RuntimeError('sharded vision requires resolve_reference_attention during session.tune')
        s = self.scratch
        positions = (self.position_weight[self.interpolation_indices].float()
                     * self.interpolation_weights[:, :, None]).sum(1).to(s.hidden.dtype)
        hidden = self.patch(s.patches) + positions
        embeddings = self.rotary_embeddings()
        for block in self.blocks:
            hidden = block(hidden, self.cu, position_embeddings=embeddings)
        hidden = self.norm(hidden)
        s.merged.copy_(hidden[self.merge_indices].flatten(1))
        return self.post_norm(self.down(torch.nn.functional.gelu(self.up(s.merged))))
