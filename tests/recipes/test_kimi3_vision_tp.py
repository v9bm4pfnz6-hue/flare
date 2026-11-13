# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""MoonViT checkpoint partitions and caller-owned storage, without CUDA execution."""

from dataclasses import dataclass
import json
from types import SimpleNamespace

import pytest
import torch

from ignition.components.parallel import TensorParallelShard
from ignition.components.weights import DirectWeightLoader
from ignition.preparation.scratch import GraphBufferPool
from ignition.recipes.kimi3.vision import (
    FP32_REDUCTION_BYTES, HEAD_SIZE, HIDDEN, INTERMEDIATE, MLP_ROWS, PATCH_CAPACITIES, REDUCTION_COLUMNS,
    REDUCTION_LAYOUTS, REDUCTION_WORLD, VISION_HEADS, PreparedVision, ProjectionGatherScratch,
    VisionInputs, VisionScratch, VisionWeights, encoder_shard, head_range, mlp_row_range, partitions_evenly,
    projection_partitions, reduction_packet_bytes, reduction_partitions, reduction_rows, select_vision_layout,
)


def tensors(scratch):
    """Every tensor field of a scratch dataclass, skipping non-storage metadata."""
    return tuple(value for name in scratch.__dataclass_fields__
                 for value in (getattr(scratch, name),) if isinstance(value, torch.Tensor))


@pytest.mark.parametrize('world', (1, 2, 4, 8, 16))
def test_head_partitions_cover_without_padding_or_replication(world):
    partitions = [head_range(TensorParallelShard(rank, world)) for rank in range(world)]
    assert [head for first, last in partitions for head in range(first, last)] == list(range(VISION_HEADS))
    counts = [last - first for first, last in partitions]
    assert max(counts) - min(counts) <= 1
    if world == 8:
        assert counts == [2] * 4 + [1] * 4
    if world == 16:
        assert counts == [1] * 12 + [0] * 4


@pytest.mark.parametrize('world,even', ((1, True), (2, True), (4, True), (8, True), (16, True),
                                        (3, False), (9, False), (12, False)))
def test_projection_extents_divide_only_among_declared_rank_counts(world, even):
    for rank in range(world):
        shard = TensorParallelShard(rank, world)
        assert partitions_evenly(shard) is even
        if even:
            assert all(projection_partitions(name, shard) is not None for name in (
                'vision_tower.encoder.blocks.0.wo.weight', 'vision_tower.encoder.blocks.0.mlp.fc0.weight',
                'vision_tower.encoder.blocks.0.mlp.fc1.weight', 'mm_projector.proj.2.weight'))
        else:
            with pytest.raises(ValueError, match='aligned rank partitions'):
                VisionScratch.workspace_elements(256, shard)


@pytest.mark.parametrize('rank,world,online_mxfp8,sharded', (
    (0, 8, True, True), (7, 8, True, True), (15, 16, True, True), (0, 1, True, True),
    (0, 8, False, False), (15, 16, False, False),
    (0, 9, True, False), (8, 9, True, False), (4, 9, False, False)))
def test_encoder_layout_follows_conversion_and_rank_count(rank, world, online_mxfp8, sharded):
    shard = TensorParallelShard(rank, world)
    assert encoder_shard(shard, online_mxfp8) == (shard if sharded else None)


def test_nine_ranks_publish_disjoint_feature_columns_of_the_replicated_encoder():
    # Each rank computes all 7,168 feature columns and keeps those of its padded hidden partition.
    scratch = VisionScratch.allocate(256, 'cpu', shard=encoder_shard(TensorParallelShard(8, 9), True))
    assert scratch.query.shape == (256, VISION_HEADS, HEAD_SIZE)
    assert scratch.mlp_up.shape == (256, INTERMEDIATE)
    assert scratch.output.shape == (64, HIDDEN)
    ranges = [TensorParallelShard(rank, 9).padded_partition(HIDDEN, alignment=64) for rank in range(9)]
    assert all(last - first == 832 for first, last in ranges)
    valid = [column for first, last in ranges for column in range(first, min(last, HIDDEN))]
    assert valid == list(range(HIDDEN))
    assert ranges[8] == (6656, 7488)


@pytest.mark.parametrize('world', (1, 8, 16))
def test_fused_qkv_rows_preserve_head_order(world):
    weight = torch.arange(3 * VISION_HEADS * HEAD_SIZE)[:, None]
    pieces = []
    for rank in range(world):
        shard = TensorParallelShard(rank, world)
        ranges, columns = projection_partitions('vision_tower.encoder.blocks.0.wqkv.weight', shard)
        assert columns is None
        piece = torch.cat([weight[first:last] for first, last in ranges])
        first, last = head_range(shard)
        assert piece.shape == (3 * (last - first) * HEAD_SIZE, 1)
        pieces.append(piece.view(3, last - first, HEAD_SIZE, 1))
    torch.testing.assert_close(torch.cat(pieces, dim=1).reshape_as(weight), weight)


@pytest.mark.parametrize('name,rows,columns', (
    ('vision_tower.encoder.blocks.0.wo.weight', 1024, 1536),
    ('vision_tower.encoder.blocks.0.mlp.fc0.weight', 4096, 1024),
    ('vision_tower.encoder.blocks.0.mlp.fc1.weight', 1024, 4096),
    ('mm_projector.proj.0.weight', 4096, 4096),
    ('mm_projector.proj.2.weight', 7168, 4096),
))
@pytest.mark.parametrize('world', (8, 16))
def test_partitioned_linear_matches_unpartitioned_arithmetic(name, rows, columns, world):
    # Dyadic entries make these FP32 sums exact, isolating checkpoint slicing from GEMM rounding.
    source = ((torch.arange(2 * columns).view(2, columns) % 5) - 2).float() / 8
    weight = (((torch.arange(rows) % 11) - 5).float()[:, None]
              * ((torch.arange(columns) % 7) - 3).float()[None, :]) / 8
    expected = torch.nn.functional.linear(source, weight)
    partials = []
    row_partitioned = None
    for rank in range(world):
        ranges, selected_columns = projection_partitions(name, TensorParallelShard(rank, world))
        assert len(ranges) == 1
        selected_rows = ranges[0]
        row_partitioned = selected_rows is not None
        local_weight = weight[slice(None) if selected_rows is None else slice(*selected_rows),
                              slice(None) if selected_columns is None else slice(*selected_columns)]
        local_source = source if selected_columns is None else source[:, slice(*selected_columns)]
        partials.append(torch.nn.functional.linear(local_source, local_weight))
    actual = torch.cat(partials, dim=1) if row_partitioned else torch.stack(partials).sum(0)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.parametrize('world', (1, 8, 16))
def test_scratch_layout_and_pool_offsets_agree_on_all_ranks(world):
    pool = GraphBufferPool('cpu', chunk_bytes=1 << 20)
    allocated = None
    after_pointer = None
    for rank in range(world):
        shard = TensorParallelShard(rank, world)
        cursor = pool.cursor()
        scratch = VisionScratch.allocate(256, 'cpu', shard=shard, buffers=cursor)
        trailing = cursor.zeros((256, HIDDEN // world), torch.bfloat16)
        if allocated is None:
            allocated, after_pointer = pool.nbytes, trailing.data_ptr()
        assert pool.nbytes == allocated
        assert trailing.data_ptr() == after_pointer
        first, last = head_range(shard)
        heads = last - first
        assert scratch.query.shape == (256, heads, HEAD_SIZE)
        assert scratch.qkv.shape == (256, 3 * heads * HEAD_SIZE)
        assert scratch.attended.shape == (256, heads * HEAD_SIZE)
        assert scratch.mlp_up.shape == (256, INTERMEDIATE // world)
        assert scratch.activated.shape == (64, INTERMEDIATE // world)
        assert scratch.output.shape == (64, HIDDEN)
        assert all(value.is_contiguous() for value in tensors(scratch))
        for stage in ((scratch.query, scratch.key, scratch.value, scratch.qkv, scratch.projected),
                      (scratch.query, scratch.key, scratch.value, scratch.attended, scratch.projected),
                      (scratch.mlp_up, scratch.mlp_down), (scratch.merged, scratch.activated),
                      (scratch.activated, scratch.output)):
            intervals = sorted((value.data_ptr(), value.data_ptr() + value.nbytes) for value in stage if value.numel())
            assert all(left[1] <= right[0] for left, right in zip(intervals, intervals[1:]))
        smaller = scratch.rows(64)
        assert smaller.query.shape == (64, heads, HEAD_SIZE)
        assert smaller.activated.shape == (16, INTERMEDIATE // world)


def test_largest_patch_capacity_bounds_image_inputs_and_replicated_workspace():
    from ignition.recipes.kimi3.contract import VISION

    assert PATCH_CAPACITIES == (256, 1024, 4096, 16384)
    assert VISION['patch_capacities'][-1] == 16384 and VISION['patches_per_feature'] == 4
    inputs = VisionInputs.allocate('cpu')
    assert inputs.vision_pixel_values.shape == (16384, 588)
    assert inputs.vision_merge_indices.shape == (4096, 4)
    # The replicated encoder runs twelve heads and the complete MLP on each rank.
    assert VisionScratch.workspace_elements(PATCH_CAPACITIES[-1]) == 16384 * 4608


def test_sharded_workspace_is_bounded_by_merger_output():
    assert VisionScratch.workspace_elements(65536) == 65536 * 4608
    assert VisionScratch.workspace_elements(65536, TensorParallelShard(0, 8)) == 65536 * 1792
    assert VisionScratch.workspace_elements(65536, TensorParallelShard(7, 8)) == 65536 * 1792


def test_sharded_encoder_rejects_missing_gather_before_preparation():
    shard = TensorParallelShard(0, 8)
    scratch = VisionScratch.allocate(4, 'cpu', shard=shard)
    with pytest.raises(ValueError, match='caller-owned prepared all-gather'):
        PreparedVision(VisionWeights({}, shard), scratch, None, session=None, workspace=None, name='vision')
    with pytest.raises(ValueError, match='scratch does not match'):
        PreparedVision(VisionWeights({}), scratch, None, session=None, workspace=None, name='vision')


def _cpu_projection(source, weight, output, **kwargs):
    def run(value):
        output.copy_(torch.nn.functional.linear(value.float(), weight.float()).bfloat16())
        return output
    return run


def _gather_fixture(full_source, full_weight, shard, chunk_rows, *, heads, calls):
    def factory(source, output, *, name):
        index = int(name.rsplit('.', 1)[1])
        begin, end = index * chunk_rows, index * chunk_rows + source.shape[0]

        def gather(value):
            calls.append(name)
            complete = full_source[begin:end]
            if '.input.' in name:
                if heads:
                    capacity = -(-VISION_HEADS // shard.world_size) * HEAD_SIZE
                    first, last = head_range(shard)
                    width = (last - first) * HEAD_SIZE
                    torch.testing.assert_close(value[:, :width], complete[:, first * HEAD_SIZE:last * HEAD_SIZE],
                                               atol=0, rtol=0)
                    assert torch.count_nonzero(value[:, width:]) == 0
                    for rank in range(shard.world_size):
                        first, last = head_range(TensorParallelShard(rank, shard.world_size))
                        offset = rank * capacity
                        output[:, offset:offset + capacity].zero_()
                        output[:, offset:offset + (last - first) * HEAD_SIZE].copy_(
                            complete[:, first * HEAD_SIZE:last * HEAD_SIZE])
                else:
                    first, last = shard.partition(full_source.shape[1])
                    torch.testing.assert_close(value, complete[:, first:last], atol=0, rtol=0)
                    output.copy_(complete)
            else:
                expected = torch.nn.functional.linear(complete.float(), full_weight.float()).bfloat16()
                first, last = shard.partition(expected.shape[1])
                torch.testing.assert_close(value, expected[:, first:last], atol=0, rtol=0)
                output.copy_(expected)
            return output
        return gather
    return factory


@pytest.mark.parametrize('rank,world,heads', ((0, 8, True), (7, 8, True), (15, 16, True), (3, 8, False)))
def test_full_k_projection_gathers_rows_without_partial_sum_rounding(monkeypatch, rank, world, heads):
    from ignition.recipes.kimi3 import vision

    shard = TensorParallelShard(rank, world)
    rows, chunk = 9, 4
    width = VISION_HEADS * HEAD_SIZE if heads else 64
    source = ((torch.arange(rows * width).view(rows, width) % 5 - 2).float() / 8).bfloat16()
    weight = (((torch.arange(64) % 11 - 5).float()[:, None]
              * (torch.arange(width) % 7 - 3).float()[None, :]) / 8).bfloat16()
    first, last = head_range(shard) if heads else shard.partition(width)
    first, last = (first * HEAD_SIZE, last * HEAD_SIZE) if heads else (first, last)
    local = source[:, first:last].contiguous()
    out_first, out_last = shard.partition(64)
    output = torch.empty((rows, 64), dtype=torch.bfloat16)
    scratch = ProjectionGatherScratch.allocate(chunk, shard, 'cpu')
    calls = []
    monkeypatch.setattr(vision, 'prepare_projection', _cpu_projection)
    operation = vision._GatherProjection(weight[out_first:out_last], local, output, shard=shard,
        scratch=scratch, gather_factory=_gather_fixture(source, weight, shard, chunk, heads=heads, calls=calls),
        session=None, workspace=None, name='projection', heads=heads)
    assert [(part[0], part[1]) for part in operation.parts] == [(0, 4), (4, 8), (8, 9)]
    for scale in (1, -2, .5):
        source.mul_(scale)
        local.copy_(source[:, first:last])
        for field in ('input', 'head_send', 'head_received', 'output'):
            getattr(scratch, field).fill_(float('nan'))
        output.fill_(float('nan'))
        expected = torch.nn.functional.linear(source.float(), weight.float()).bfloat16()
        torch.testing.assert_close(operation(local), expected, atol=0, rtol=0)
    assert len(calls) == 18


def test_empty_head_rank_computes_output_channels_from_peer_heads(monkeypatch):
    from ignition.recipes.kimi3 import vision

    shard = TensorParallelShard(15, 16)
    scratch = VisionScratch.allocate(4, 'cpu', shard=shard)
    gathered = ProjectionGatherScratch.allocate(4, shard, 'cpu')
    source = torch.ones((4, 1536), dtype=torch.bfloat16)
    weight = torch.full((1024, 1536), 1 / 64, dtype=torch.bfloat16)
    first, last = shard.partition(1024)
    calls = []
    monkeypatch.setattr(vision, 'prepare_projection', _cpu_projection)
    attention = vision._Attention({'wo.weight': weight[first:last]}, scratch, None, None,
        session=None, workspace=None, name='vision.0', shard=shard, gather_scratch=gathered,
        gather_factory=_gather_fixture(source, weight, shard, 4, heads=True, calls=calls))
    output = attention(scratch.hidden, cu_seqlens=None, position_embeddings=None)
    assert calls == ['vision.0.output.input.0', 'vision.0.output.output.0']
    torch.testing.assert_close(output, torch.full_like(output, 24), atol=0, rtol=0)


def test_empty_head_rank_keeps_attention_scratch_binding_order(monkeypatch):
    from ignition.preparation.scratch import ScratchArena, _shared_views
    from ignition.recipes.kimi3.vision import _Attention

    arena = ScratchArena('cpu', overlap=False)
    shard = TensorParallelShard(15, 16)
    scratch = VisionScratch.allocate(4, 'cpu', shard=shard)
    gathered = ProjectionGatherScratch.allocate(4, shard, 'cpu')
    monkeypatch.setattr('ignition.recipes.kimi3.vision.prepare_projection', _cpu_projection)
    arena.register_finalizer(lambda: arena.views(((32,), torch.uint8)))
    for layer in range(3):
        _Attention({'wo.weight': torch.zeros((64, 1536), dtype=torch.bfloat16)}, scratch, None, None,
            session=None, workspace=arena, shard=shard, gather_scratch=gathered,
            name=f'vision.{layer}', gather_factory=lambda source, output, **kwargs: lambda value: value)
    arena.register_finalizer(lambda: arena.views(((64,), torch.uint8)))
    arena._recorded_views = []
    for callback in arena._finalizers:
        callback()
    empty_layout = arena._recorded_views
    arena._recorded_views = None
    assert empty_layout == [(((size,), torch.uint8),) for size in (32, 0, 0, 0, 64)]
    populated_layout = [(((size,), torch.uint8),) for size in (32, 256, 512, 256, 64)]
    shared = _shared_views([populated_layout, empty_layout])
    assert shared == populated_layout
    arena._binding_views = iter(shared)
    for callback in arena._finalizers:
        callback()
    assert next(arena._binding_views, None) is None
    arena._binding_views = None


@dataclass
class _Packed:
    shape: tuple


class _CPUTransfer:
    def __call__(self, destination, source):
        destination.copy_(source)
        return True

    def flush(self):
        pass


class _CPUWeightLoader(DirectWeightLoader):
    """Replace only checkpoint transport; retain real tensor slicing and quantization APIs."""

    def __enter__(self):
        self._sources = self.manifest.tensors
        self._session = _CPUTransfer()
        return self

    def __exit__(self, *args):
        self._session = None


def _manifest(tmp_path, tensors):
    (tmp_path / 'config.json').write_text(json.dumps({'quantization_config': {'quant_method': 'exl3'}}))
    return SimpleNamespace(tensors=tensors, metadata_path=tmp_path, snapshot=tmp_path)


@pytest.mark.parametrize('rank,world', ((0, 1), (0, 8), (7, 8), (15, 16)))
@pytest.mark.parametrize('online_mxfp8', (False, True))
def test_loader_shards_before_quantizing_and_retains_unquantized_parameters(monkeypatch, tmp_path, rank, world, online_mxfp8):
    from ignition.recipes.kimi3 import vision

    prefix = 'vision_tower.encoder.blocks.0.'
    shapes = {
        prefix + 'wqkv.weight': (4608, 1024),
        prefix + 'wo.weight': (1024, 1536),
        prefix + 'mlp.fc0.weight': (4096, 1024),
        prefix + 'mlp.fc1.weight': (1024, 4096),
        prefix + 'norm0.weight': (1024,),
        prefix + 'norm1.weight': (1024,),
        'mm_projector.proj.0.weight': (4096, 4096),
        'mm_projector.proj.2.weight': (HIDDEN, 4096),
        'mm_projector.post_norm.weight': (HIDDEN,),
        'vision_tower.patch_embed.proj.weight': (1024, 3, 14, 14),
        'vision_tower.patch_embed.pos_emb.weight': (64, 64, 1024),
    }
    source = {name: (torch.arange(shape[0]) % 251).bfloat16().view(shape[0], *((1,) * (len(shape) - 1))).expand(shape)
              for name, shape in shapes.items()}
    converted = []

    def quantize(weight, *, retain_scale_rows=True):
        assert weight.ndim == 2 and weight.shape[1] % 128 == 0 and weight.numel() > 0
        assert retain_scale_rows is False
        converted.append(tuple(weight.shape))
        return _Packed(tuple(weight.shape))

    monkeypatch.setattr(vision, 'DirectWeightLoader', _CPUWeightLoader)
    monkeypatch.setattr(vision, 'quantize_bf16_linear_as_mxfp8', quantize)
    shard = TensorParallelShard(rank, world)
    manifest = _manifest(tmp_path, source)
    weights = VisionWeights.load(manifest, 'cpu', shard=shard, online_mxfp8=online_mxfp8)
    assert weights.shard == shard
    heads = head_range(shard)[1] - head_range(shard)[0]
    assert len(converted) == ((6 if heads else 5) if online_mxfp8 else 0)
    for name in shapes:
        weight = weights.tensors[name]
        if projection_partitions(name, shard) is None:
            torch.testing.assert_close(weight, source[name], atol=0, rtol=0)
        elif not heads and name.endswith('.wqkv.weight'):
            assert weight is None
        else:
            assert isinstance(weight, _Packed if online_mxfp8 else torch.Tensor)
            if not online_mxfp8:
                ranges, columns = projection_partitions(name, shard)
                expected = torch.cat([source[name][slice(None) if extent is None else slice(*extent),
                    slice(None) if columns is None else slice(*columns)] for extent in ranges])
                torch.testing.assert_close(weight, expected, atol=0, rtol=0)
    if heads:
        assert weights.tensors[prefix + 'wqkv.weight'].shape == (3 * heads * HEAD_SIZE, 1024)
    assert weights.tensors[prefix + 'wo.weight'].shape == (1024 // world, 1536)
    assert weights.tensors['mm_projector.proj.2.weight'].shape == (HIDDEN // world, INTERMEDIATE)


def test_exl3_metadata_reproduces_generic_linear_loader_rejection(tmp_path):
    prefix = 'vision_tower.encoder.blocks.0.wqkv'
    manifest = _manifest(tmp_path, {prefix + '.weight': torch.zeros((4608, 1024), dtype=torch.bfloat16)})
    with _CPUWeightLoader(manifest, 'cpu') as loader:
        with pytest.raises(ValueError, match='expected modelopt MIXED_PRECISION'):
            loader.load_linear_group((prefix,))


@pytest.mark.parametrize('rank,world', ((0, 8), (15, 16)))
@pytest.mark.parametrize('shape,dtype', (((4608, 1024), torch.float32), ((4608, 1024), torch.uint8),
                                       ((4608,), torch.bfloat16)))
def test_loader_rejects_non_bf16_projection_even_on_empty_head_rank(monkeypatch, tmp_path, rank, world, shape, dtype):
    from ignition.recipes.kimi3 import vision

    name = 'vision_tower.encoder.blocks.0.wqkv.weight'
    manifest = _manifest(tmp_path, {name: torch.zeros(1, dtype=dtype).expand(shape)})
    monkeypatch.setattr(vision, 'DirectWeightLoader', _CPUWeightLoader)
    with pytest.raises(ValueError, match='expected unquantized BF16 vision projection'):
        VisionWeights.load(manifest, 'cpu', shard=TensorParallelShard(rank, world))

# Reduction preparation layouts: exact BF16 checkpoint slices, padded FP32 owner packets, and one
# BF16 store into the unchanged residual path.


@pytest.mark.parametrize('world,online_mxfp8', ((1, False), (1, True), (2, True), (8, True), (16, True),
                                                (9, False), (9, True), (8, False)))
def test_replicated_layout_keeps_the_deployed_vision_selection(world, online_mxfp8):
    shard = TensorParallelShard(0, world)
    deployed = 'mxfp8-sharded' if encoder_shard(shard, online_mxfp8) is not None else 'replicated'
    assert select_vision_layout(shard, online_mxfp8) == deployed
    assert select_vision_layout(shard, online_mxfp8, 'replicated') == deployed


@pytest.mark.parametrize('layout', REDUCTION_LAYOUTS)
def test_reduction_layout_is_selected_only_for_nine_ranks(layout):
    shard = TensorParallelShard(0, REDUCTION_WORLD)
    # The plan's online MXFP8 conversion stays enabled for the target and draft model; only the
    # MoonViT encoder stays BF16, so layout selection accepts either conversion flag.
    assert select_vision_layout(shard, False, layout) == layout
    assert select_vision_layout(shard, True, layout) == layout
    with pytest.raises(ValueError, match='nine ranks'):
        select_vision_layout(TensorParallelShard(0, 8), False, layout)
    with pytest.raises(ValueError, match='nine ranks'):
        select_vision_layout(TensorParallelShard(0, 16), True, layout)
    with pytest.raises(ValueError, match='vision layout'):
        select_vision_layout(shard, False, 'padded')


def test_reduction_packets_pad_only_the_ring_transport():
    assert [reduction_rows(patches) for patches in PATCH_CAPACITIES] == [261, 1026, 4104, 16389]
    assert reduction_packet_bytes(PATCH_CAPACITIES[-1]) == FP32_REDUCTION_BYTES == 67_129_344
    for patches in PATCH_CAPACITIES:
        rows = reduction_rows(patches)
        assert rows >= patches and rows - patches < REDUCTION_WORLD
        assert rows * REDUCTION_COLUMNS % (REDUCTION_WORLD * 8) == 0
        assert reduction_packet_bytes(patches) % (REDUCTION_WORLD * 8 * 4) == 0
        assert reduction_packet_bytes(patches) <= FP32_REDUCTION_BYTES
    with pytest.raises(ValueError):
        reduction_rows(0)


def test_reduction_mlp_slices_share_one_exact_range():
    ranges = [mlp_row_range(TensorParallelShard(rank, REDUCTION_WORLD)) for rank in range(REDUCTION_WORLD)]
    assert [last - first for first, last in ranges] == [MLP_ROWS] * 8 + [512]
    assert ranges[0] == (0, MLP_ROWS) and ranges[-1] == (3584, INTERMEDIATE)
    assert [column for first, last in ranges for column in range(first, last)] == list(range(INTERMEDIATE))
    for rank in range(REDUCTION_WORLD):
        shard = TensorParallelShard(rank, REDUCTION_WORLD)
        assert reduction_partitions('vision_tower.encoder.blocks.0.mlp.fc0.weight', shard, mlp=True) == (
            (mlp_row_range(shard),), None)
        assert reduction_partitions('vision_tower.encoder.blocks.0.mlp.fc1.weight', shard, mlp=True) == (
            (None,), mlp_row_range(shard))
        # The attention-only layout keeps the complete MLP on every rank.
        assert reduction_partitions('vision_tower.encoder.blocks.0.mlp.fc0.weight', shard, mlp=False) is None
        assert reduction_partitions('vision_tower.encoder.blocks.0.mlp.fc1.weight', shard, mlp=False) is None
        assert reduction_partitions('mm_projector.proj.0.weight', shard, mlp=True) is None
        first, last = head_range(shard)
        assert reduction_partitions('vision_tower.encoder.blocks.0.wqkv.weight', shard, mlp=False) == (
            tuple((offset + first * HEAD_SIZE, offset + last * HEAD_SIZE)
                  for offset in (0, VISION_HEADS * HEAD_SIZE, 2 * VISION_HEADS * HEAD_SIZE)), None)
        assert reduction_partitions('vision_tower.encoder.blocks.0.wo.weight', shard, mlp=False) == (
            (None,), (first * HEAD_SIZE, last * HEAD_SIZE))


@pytest.mark.parametrize('layout', REDUCTION_LAYOUTS)
def test_reduction_scratch_keeps_rank_independent_pool_offsets(layout):
    pool = GraphBufferPool('cpu', chunk_bytes=1 << 20)
    reference = None
    for member in range(REDUCTION_WORLD):
        shard = TensorParallelShard(member, REDUCTION_WORLD)
        cursor = pool.cursor()
        scratch = VisionScratch.allocate(64, 'cpu', shard=shard, layout=layout, buffers=cursor)
        trailing = cursor.zeros((64, HIDDEN // REDUCTION_WORLD), torch.bfloat16)
        if reference is None:
            reference = pool.nbytes, trailing.data_ptr()
        assert (pool.nbytes, trailing.data_ptr()) == reference
        first, last = head_range(shard)
        heads = last - first
        assert scratch.query.shape == (64, heads, HEAD_SIZE)
        assert scratch.qkv.shape == (64, 3 * heads * HEAD_SIZE)
        assert scratch.attended.shape == (64, heads * HEAD_SIZE)
        local_mlp = (INTERMEDIATE if layout == 'attention-reduction'
                     else INTERMEDIATE - 8 * MLP_ROWS if member == REDUCTION_WORLD - 1 else MLP_ROWS)
        assert scratch.mlp_up.shape == (64, local_mlp)
        assert scratch.merged.shape == (16, INTERMEDIATE)
        assert scratch.activated.shape == (16, INTERMEDIATE)
        assert scratch.output.shape == (16, HIDDEN)
        assert scratch.reduction.shape == (reduction_rows(64), REDUCTION_COLUMNS)
        assert scratch.reduction.dtype == torch.float32 and scratch.reduction.is_contiguous()
        assert int(scratch.reduction[64:].count_nonzero()) == 0
        assert all(tensor.is_contiguous() for tensor in tensors(scratch))
    largest = VisionScratch.allocate(PATCH_CAPACITIES[-1], 'cpu', shard=TensorParallelShard(0, REDUCTION_WORLD),
                                     layout=layout)
    assert largest.reduction.numel() * largest.reduction.element_size() == FP32_REDUCTION_BYTES
    shard = TensorParallelShard(0, REDUCTION_WORLD)
    heads = -(-VISION_HEADS // REDUCTION_WORLD)
    intermediate = (INTERMEDIATE if layout == 'attention-reduction'
                    else INTERMEDIATE - (REDUCTION_WORLD - 1) * MLP_ROWS)
    width = max(588, 3 * heads * HEAD_SIZE, intermediate, INTERMEDIATE // 4, HIDDEN // 4)
    # The attention-only layout's complete MLP workspace dominates; the full layout's largest
    # slice is the last rank's 512 channels, so the merger's 1,792-channel row dominates.
    assert width == (INTERMEDIATE if layout == 'attention-reduction' else HIDDEN // 4)
    assert VisionScratch.workspace_elements(64, shard, layout) == 64 * width


_REDUCTION_SHAPES = {
    'vision_tower.encoder.blocks.0.wqkv.weight': (4608, 1024),
    'vision_tower.encoder.blocks.0.wo.weight': (1024, 1536),
    'vision_tower.encoder.blocks.0.mlp.fc0.weight': (INTERMEDIATE, 1024),
    'vision_tower.encoder.blocks.0.mlp.fc1.weight': (1024, INTERMEDIATE),
    'vision_tower.encoder.blocks.0.norm0.weight': (1024,),
    'vision_tower.encoder.blocks.0.norm1.weight': (1024,),
    'mm_projector.proj.0.weight': (INTERMEDIATE, INTERMEDIATE),
    'mm_projector.proj.2.weight': (HIDDEN, INTERMEDIATE),
    'mm_projector.post_norm.weight': (HIDDEN,),
    'vision_tower.patch_embed.proj.weight': (1024, 3, 14, 14),
    'vision_tower.patch_embed.pos_emb.weight': (64, 64, 1024),
}


def _reduction_source():
    return {name: (torch.arange(shape[0]) % 251).bfloat16().view(
        shape[0], *((1,) * (len(shape) - 1))).expand(shape) for name, shape in _REDUCTION_SHAPES.items()}


@pytest.mark.parametrize('layout', REDUCTION_LAYOUTS)
@pytest.mark.parametrize('online_mxfp8', (False, True))
def test_reduction_loader_takes_exact_bf16_slices_and_never_converts(monkeypatch, tmp_path, layout, online_mxfp8):
    from ignition.recipes.kimi3 import vision

    prefix = 'vision_tower.encoder.blocks.0.'
    source = _reduction_source()
    converted = []
    monkeypatch.setattr(vision, 'DirectWeightLoader', _CPUWeightLoader)
    monkeypatch.setattr(vision, 'quantize_bf16_linear_as_mxfp8',
                        lambda weight, retain_scale_rows=True:
                        converted.append(tuple(weight.shape)) or _Packed(tuple(weight.shape)))
    loaded = []
    for rank in range(REDUCTION_WORLD):
        shard = TensorParallelShard(rank, REDUCTION_WORLD)
        weights = VisionWeights.load(_manifest(tmp_path, source), 'cpu', shard=shard,
                                     online_mxfp8=online_mxfp8, layout=layout)
        assert weights.layout == layout and weights.reduction and weights.shard == shard
        loaded.append(weights.tensors)
    # MoViT stays BF16 even when the plan converts target and draft projections.
    assert converted == []
    full_wqkv = torch.empty_like(source[prefix + 'wqkv.weight'])
    full_wo = torch.empty_like(source[prefix + 'wo.weight'])
    full_fc0 = torch.empty_like(source[prefix + 'mlp.fc0.weight'])
    full_fc1 = torch.empty_like(source[prefix + 'mlp.fc1.weight'])
    for rank, tensors in enumerate(loaded):
        first, last = head_range(TensorParallelShard(rank, REDUCTION_WORLD))
        width = (last - first) * HEAD_SIZE
        wqkv = tensors[prefix + 'wqkv.weight']
        assert wqkv.dtype == torch.bfloat16 and wqkv.shape == (3 * width, 1024)
        for segment in range(3):
            base = segment * width
            full_wqkv[segment * VISION_HEADS * HEAD_SIZE + first * HEAD_SIZE:
                       segment * VISION_HEADS * HEAD_SIZE + last * HEAD_SIZE] = wqkv[base:base + width]
        wo = tensors[prefix + 'wo.weight']
        assert wo.dtype == torch.bfloat16 and wo.shape == (1024, width)
        full_wo[:, first * HEAD_SIZE:last * HEAD_SIZE] = wo
        if layout == 'reduction':
            rows = mlp_row_range(TensorParallelShard(rank, REDUCTION_WORLD))
            fc0 = tensors[prefix + 'mlp.fc0.weight']
            fc1 = tensors[prefix + 'mlp.fc1.weight']
            assert fc0.shape == (rows[1] - rows[0], 1024) and fc1.shape == (1024, rows[1] - rows[0])
            torch.testing.assert_close(fc0, source[prefix + 'mlp.fc0.weight'][rows[0]:rows[1]], atol=0, rtol=0)
            torch.testing.assert_close(fc1, source[prefix + 'mlp.fc1.weight'][:, rows[0]:rows[1]], atol=0, rtol=0)
            full_fc0[rows[0]:rows[1]] = fc0
            full_fc1[:, rows[0]:rows[1]] = fc1
        else:
            torch.testing.assert_close(tensors[prefix + 'mlp.fc0.weight'],
                                       source[prefix + 'mlp.fc0.weight'], atol=0, rtol=0)
            torch.testing.assert_close(tensors[prefix + 'mlp.fc1.weight'],
                                       source[prefix + 'mlp.fc1.weight'], atol=0, rtol=0)
        for name in ('mm_projector.proj.0.weight', 'mm_projector.proj.2.weight',
                     'mm_projector.post_norm.weight', 'vision_tower.patch_embed.proj.weight',
                     'vision_tower.patch_embed.pos_emb.weight'):
            torch.testing.assert_close(tensors[name], source[name], atol=0, rtol=0)
    torch.testing.assert_close(full_wqkv, source[prefix + 'wqkv.weight'], atol=0, rtol=0)
    torch.testing.assert_close(full_wo, source[prefix + 'wo.weight'], atol=0, rtol=0)
    if layout == 'reduction':
        torch.testing.assert_close(full_fc0, source[prefix + 'mlp.fc0.weight'], atol=0, rtol=0)
        torch.testing.assert_close(full_fc1, source[prefix + 'mlp.fc1.weight'], atol=0, rtol=0)


def test_reduction_vision_layout_keeps_target_mxfp8_conversion():
    from ignition.recipes.kimi3.bootstrap import PreparationConfig

    assert PreparationConfig().vision_layout == 'replicated'
    reduced = PreparationConfig(online_mxfp8=True, vision_layout='reduction', devices=tuple(range(9)))
    assert reduced.online_mxfp8 is True and reduced.vision_layout == 'reduction'
    with pytest.raises(ValueError, match='nine ranks'):
        PreparationConfig(online_mxfp8=True, vision_layout='reduction')
    with pytest.raises(ValueError, match='vision layout'):
        PreparationConfig(vision_layout='padded')
    with pytest.raises(ValueError, match='vision encoder'):
        PreparationConfig(online_mxfp8=True, vision_layout='reduction', devices=tuple(range(9)), vision=False)


def test_text_only_preparation_has_no_vision_reduction_layout():
    from types import SimpleNamespace

    from ignition.recipes.kimi3.bootstrap import vision_reduction_layout

    # A language-model-only preparation loads no vision weights, so bootstrap must not read a
    # layout or allocate the dedicated reduction channel for it.
    assert vision_reduction_layout(SimpleNamespace(vision=None)) is None
    assert vision_reduction_layout(
        SimpleNamespace(vision=SimpleNamespace(reduction=False, layout='replicated'))) is None
    assert vision_reduction_layout(
        SimpleNamespace(vision=SimpleNamespace(reduction=True, layout='reduction'))) == 'reduction'


class _FakeReduction:
    def __init__(self, packet, output, rows):
        self.packet, self.output, self.rows, self.calls = packet, output, rows, 0

    def __call__(self):
        self.calls += 1
        self.output.copy_(self.packet[:self.rows])
        return self.output


def test_reduction_projection_writes_an_fp32_prefix_then_stores_the_ring_rounding(monkeypatch):
    from types import SimpleNamespace

    from ignition.recipes.kimi3 import vision

    rows, columns, in_features = 5, 4, 3
    packet = torch.zeros((18, columns))
    output = torch.empty((rows, columns), dtype=torch.bfloat16)
    scratch = SimpleNamespace(reduction=packet, projected=output, patches=torch.zeros((rows, 1)))

    class FakeProjection:
        def __init__(self, source, weight, out, *, session, name):
            assert out.dtype == torch.float32 and out.shape == (rows, columns)
            self.weight, self.out, self.name = weight, out, name

        def __call__(self, source):
            self.out.copy_(torch.nn.functional.linear(source.float(), self.weight.float()))
            return self.out

    monkeypatch.setattr(vision, 'UnquantizedProjection', FakeProjection)
    factory_calls = []

    def factory(packet_arg, output_arg, *, name):
        factory_calls.append((name, packet_arg.data_ptr(), output_arg.data_ptr()))
        return _FakeReduction(packet_arg, output_arg, rows)

    reduction = vision._ReductionOutput.prepare(scratch, factory, name='vision64.reduction')
    source = (torch.arange(rows * in_features).view(rows, in_features).bfloat16() / 8)
    weight = (torch.arange(columns * in_features).view(columns, in_features).bfloat16() / 8)
    operation = vision._ReductionProjection(weight, source, reduction, session=None, name='vision0.output')
    result = operation(source)
    expected = torch.nn.functional.linear(source.float(), weight.float())
    assert result is output
    torch.testing.assert_close(packet[:rows], expected, atol=0, rtol=0)
    assert int(packet[rows:].count_nonzero()) == 0
    assert torch.equal(output, expected.bfloat16())
    assert factory_calls == [('vision64.reduction', packet.data_ptr(), output.data_ptr())]
    with pytest.raises(ValueError, match='padded FP32 packet'):
        vision._ReductionOutput.prepare(
            SimpleNamespace(reduction=None, projected=output, patches=torch.zeros((rows, 1))),
            factory, name='x')


def test_reduction_attention_keeps_local_heads_and_the_reference_schedule_hook(monkeypatch):
    from ignition.recipes.kimi3 import vision

    shard = TensorParallelShard(0, REDUCTION_WORLD)
    scratch = VisionScratch.allocate(8, 'cpu', shard=shard, layout='attention-reduction')
    reduction = _FakeReduction(scratch.reduction, scratch.projected, 8)
    reduction_output = vision._ReductionOutput(scratch.reduction, 8, reduction)

    class FakeAttention:
        def __init__(self, q, k, v, cu, out, *, session, workspace, name):
            self.q, self.k, self.v, self.cu, self.out, self.name = q, k, v, cu, out, name

        def __call__(self):
            self.out.copy_(self.q.reshape(self.out.shape))

    def fake_rotary(q, k, embeddings, positions, q_out, k_out, flag):
        q_out.copy_(q)
        k_out.copy_(k)

    class FakeProjection:
        def __init__(self, source, weight, out, *, session, name):
            self.weight, self.out = weight, out

        def __call__(self, source):
            self.out.copy_(torch.nn.functional.linear(source.float(), self.weight.float()))
            return self.out

    monkeypatch.setattr(vision, 'PreparedVarlenAttention', FakeAttention)
    monkeypatch.setattr(vision, 'apply_cached_rotary', fake_rotary)
    monkeypatch.setattr(vision, 'UnquantizedProjection', FakeProjection)
    # The fused QKV projection goes through the shared projection component.
    monkeypatch.setattr(vision, 'prepare_projection',
                        lambda source, weight, output, *, session, workspace, activation_mode, name:
                        FakeProjection(source, weight, output, session=session, name=name))
    heads = head_range(shard)[1] - head_range(shard)[0]
    weights = {'wqkv.weight': torch.zeros((3 * heads * HEAD_SIZE, 1024)),
               'wo.weight': torch.zeros((1024, heads * HEAD_SIZE))}
    attention = vision._Attention(weights, scratch, None, None, session=None, workspace=None,
                                  name='vision.0', shard=shard, gather_scratch=None, gather_factory=None,
                                  reduction=reduction_output)
    assert attention.heads == heads == 2
    assert attention.attention_name == 'vision.0.attention'
    assert isinstance(attention.output, vision._ReductionProjection)
    assert attention.output.partial.shape == (8, 1024)
    output = attention(scratch.hidden, cu_seqlens=None, position_embeddings=None)
    assert output is scratch.projected
    assert reduction.calls == 1


@pytest.mark.parametrize('layout,packed,heads,expected', (
    ('replicated', False, 12, False),
    ('mxfp8-sharded', True, 2, True),
    ('mxfp8-sharded', False, 12, False),
    ('attention-reduction', False, 2, True),
    ('reduction', False, 1, True),
))
def test_reference_attention_inheritance_covers_every_head_partition(layout, packed, heads, expected):
    from ignition.recipes.kimi3.vision import reference_attention_required

    assert reference_attention_required(layout, packed, heads) is expected


@pytest.mark.parametrize('layout', REDUCTION_LAYOUTS)
def test_reduction_encoder_requires_a_packet_and_a_reduction_factory(layout):
    from dataclasses import replace as dataclass_replace

    shard = TensorParallelShard(0, REDUCTION_WORLD)
    scratch = VisionScratch.allocate(8, 'cpu', shard=shard, layout=layout)
    weights = VisionWeights({}, shard, layout)
    with pytest.raises(ValueError, match='FP32 reduction factory'):
        PreparedVision(weights, scratch, None, session=None, workspace=None, name='vision')
    with pytest.raises(ValueError, match='padded FP32 packet'):
        PreparedVision(weights, dataclass_replace(scratch, reduction=None), None, session=None, workspace=None,
                       name='vision', reduction_factory=lambda packet, output, *, name: None)
