# SPDX-License-Identifier: Apache-2.0

"""Sparse prefill with gathered FP8 context and query-row-sharded index selection."""

import torch
import triton
import triton.language as tl
from b12x.attention import dense_mla, dsa_indexer
from b12x.attention.dsa_indexer import glm_pool
from b12x.attention.dsa_indexer._glm_pool_kernels import _write_pool
from b12x.preparation import PreparedCall

from ignition.components.collectives import PreparedAllGather, PreparedRingGather
from ignition.components.dense_mla import PreparedDenseMLA
from ignition.components.fp8_indexer import PreparedFP8Indexer
from ignition.components.indexer import PreparedSparseIndexer
from ignition.components.peer_rows import PreparedOwnerRows
from ignition.components.weights import OutputPartitionedBF16Weight
from ignition.preparation.scratch import GraphBufferPool
from ignition.preparation.tensor_metadata import record_numeric_tensor
from ignition.preparation.tuning import declare

from .dcp import RECORD_BYTES, _launch, pull_context, pull_index_context, write_records
from .projections import prepare_projection
from .routing import RING_GATHER_MIN_BYTES


@triton.jit
def _filter_sort_selected(Source, Physical, Counts, Positions, slot_stride, begin, count, total_rows,
                          FIRST_RANK: tl.constexpr, LOCAL_ROWS: tl.constexpr, RING: tl.constexpr,
                          WORLD: tl.constexpr, TOPK: tl.constexpr):
    local_r = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, TOPK)
    if RING:
        global_r = begin + local_r
        slice_idx = global_r // (LOCAL_ROWS * WORLD)
        rem_r = global_r - slice_idx * (LOCAL_ROWS * WORLD)
        owner = rem_r % WORLD
        in_slice_r = rem_r // WORLD
        slot = (owner - FIRST_RANK + WORLD) % WORLD
        val = tl.load(Source + slot * slot_stride + (slice_idx * LOCAL_ROWS + in_slice_r) * TOPK + cols)
    else:
        val = tl.load(Source + local_r * TOPK + cols)
    safe_r = tl.minimum(begin + local_r, total_rows - 1)
    pos = tl.load(Positions + safe_r)
    live = (val >= 0) & (val <= pos) & (local_r < count)
    cnt = tl.sum(live.to(tl.int32), axis=0)
    key = tl.where(live, val, 2147483647)
    sorted_key = tl.sort(key)
    out = tl.where(sorted_key != 2147483647, sorted_key, -1)
    tl.store(Physical + local_r * TOPK + cols, out)
    tl.store(Counts + local_r, cnt)


@triton.jit
def _layer_norm_128_bf16(Input, Weight, Bias, Output, in_stride, out_stride, eps):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, 128)
    x = tl.load(Input + row * in_stride + cols).to(tl.float32)
    mean = tl.sum(x, axis=0) / 128.0
    diff = x - mean
    var = tl.sum(diff * diff, axis=0) / 128.0
    inv = tl.rsqrt(var + eps)
    w = tl.load(Weight + cols).to(tl.float32)
    b = tl.load(Bias + cols).to(tl.float32)
    out = diff * inv * w + b
    tl.store(Output + row * out_stride + cols, out.to(Output.dtype.element_ty))


@triton.jit
def _layernorm128_write_two_pools(Input, Weight, Bias, KeyOut, in_stride, key_stride,
                                  CacheA, ScaleA, SlotsA, stride_a,
                                  CacheB, ScaleB, SlotsB, stride_b, eps):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, 128)
    x = tl.load(Input + row * in_stride + cols).to(tl.float32)
    mean = tl.sum(x, axis=0) / 128.0
    diff = x - mean
    var = tl.sum(diff * diff, axis=0) / 128.0
    inv = tl.rsqrt(var + eps)
    w = tl.load(Weight + cols).to(tl.float32)
    b = tl.load(Bias + cols).to(tl.float32)
    y_bf16 = (diff * inv * w + b).to(KeyOut.dtype.element_ty)
    tl.store(KeyOut + row * key_stride + cols, y_bf16)
    slot_a = tl.load(SlotsA + row)
    _write_pool(CacheA, ScaleA, slot_a, y_bf16, cols, cols < 128, slot_a >= 0,
                stride_a, 64, 128, 448.0, False)
    slot_b = tl.load(SlotsB + row)
    _write_pool(CacheB, ScaleB, slot_b, y_bf16, cols, cols < 128, slot_b >= 0,
                stride_b, 64, 128, 448.0, False)


@triton.jit
def _prepare_owned_dsa_queries(IndexQuery, HeadWeights, Positions, OwnerPtr,
                               OwnedQOut, OwnedWOut, OwnedLenOut,
                               q_row_stride, w_row_stride,
                               ROWS: tl.constexpr, LOCAL_ROWS: tl.constexpr,
                               WORLD: tl.constexpr, TENSOR_OWNER: tl.constexpr):
    s = tl.program_id(0).to(tl.int64)
    owner = tl.load(OwnerPtr).to(tl.int64) if TENSOR_OWNER else tl.zeros((), dtype=tl.int64)
    slice_idx = s // LOCAL_ROWS
    lane = s - slice_idx * LOCAL_ROWS
    global_r = slice_idx * (LOCAL_ROWS * WORLD) + lane * WORLD + owner
    valid_r = global_r < ROWS
    safe_r = tl.minimum(global_r, ROWS - 1)

    # Copy 32 * 128 = 4096 BF16 query elements in 4 x 1024 chunks
    q_src = IndexQuery + safe_r * q_row_stride
    q_dst = OwnedQOut + s * 4096
    for c_idx in tl.static_range(0, 4):
        cols = c_idx * 1024 + tl.arange(0, 1024)
        tl.store(q_dst + cols, tl.load(q_src + cols))

    # Copy & widen 32 BF16 head weights -> FP32
    h_cols = tl.arange(0, 32)
    hw = tl.load(HeadWeights + safe_r * w_row_stride + h_cols).to(tl.float32)
    tl.store(OwnedWOut + s * 32 + h_cols, hw)

    # Visible candidate length for this row
    pos = tl.load(Positions + safe_r).to(tl.int64)
    length = tl.where(valid_r, tl.maximum(pos + 1, 0), 0).to(tl.int32)
    tl.store(OwnedLenOut + s, length)


@triton.jit
def _compute_max_owned_length(Lengths, ActiveOut, total_rows, BLOCK: tl.constexpr):
    acc = tl.zeros((BLOCK,), dtype=tl.int32)
    base = 0
    while base < total_rows:
        offs = base + tl.arange(0, BLOCK)
        vals = tl.load(Lengths + offs, mask=offs < total_rows, other=0)
        acc = tl.maximum(acc, vals)
        base += BLOCK
    tl.store(ActiveOut, tl.max(acc, axis=0))


@triton.jit
def _quantize_prefill_queries(Query, Quantized, begin, count, q_row_stride, out_row_stride,
                              TOTAL_COLS: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    block = tl.program_id(1).to(tl.int64)
    cols = block * BLOCK + tl.arange(0, BLOCK)
    valid_col = cols < TOTAL_COLS
    active = valid_col & (row < count)
    val = tl.load(Query + (begin + row) * q_row_stride + cols, mask=active, other=0.0).to(tl.float32)
    val = tl.minimum(tl.maximum(val, -448.0), 448.0)
    tl.store(Quantized + row * out_row_stride + cols, val.to(Quantized.dtype.element_ty), mask=valid_col)


class PreparedGatheredDSA:
    """Each rank selects a disjoint strided subset of query rows over the whole context."""

    def __init__(self, weights, residual, key_input, head_weights, query, output, slots,
                 metadata, cache, index_cache, *, context, session, coordinator, name,
                 workspace, buffers, latent, peers, index_peers, eps, gather_ring=None, pcp_owner_rows=False):
        if (metadata.starts.numel() != 1 or latent is None or peers is None or index_peers is None
                or context.slab is None or context.index_slab is None or context.selections is None):
            raise ValueError("query-sharded sparse prefill requires one request and shared index/latent context")
        self.metadata, self.context, self.output = metadata, context, output
        self.peers, self.index_peers, self.latent, self.slots = peers, index_peers, latent, slots
        self.query, self.residual, self.key_input, self.head_weights = query, residual, key_input, head_weights
        self.norm_weight, self.norm_bias, self.eps = weights["index_norm"], weights["index_bias"], eps
        rows, heads, _ = query.shape
        device = query.device
        if "gathered_prefill_pool" not in buffers:
            buffers["gathered_prefill_pool"] = GraphBufferPool(device, chunk_bytes=2 << 20)
        cursor = buffers["gathered_prefill_pool"].cursor()

        def zeros(shape, dtype=torch.bfloat16):
            return cursor.zeros(shape, dtype)

        self.partitioned = isinstance(weights["index_query"], OutputPartitionedBF16Weight)
        if self.partitioned:
            self.select_shards = context.shards
            world = self.select_shards.world
            self.local_rows = min(32, (rows + world - 1) // world)
        else:
            # 16 rows per slice keeps every slice on 1-launch DSAFusedIndexerKernel (paged_fused),
            # avoiding the 32-supertile paged_tiled loop and its 80 MiB tile_logits scratch.
            self.select_shards = getattr(context, 'tp_shards', None) or context.shards
            world = self.select_shards.world
            self.local_rows = min(16, (rows + world - 1) // world)

        self.rows, self.world, self.heads = rows, world, heads
        self.step = self.local_rows * world
        self.num_slices = -(-rows // self.step)
        total_local_rows = self.num_slices * self.local_rows
        self.total_local_rows = total_local_rows

        local_heads = 32 // world if self.partitioned else 32
        if self.partitioned and (context.index_exchange is None or rows % world):
            raise ValueError("partitioned index prefill requires complete owner rows and peer query staging")
        self.index_query = zeros((rows, local_heads, 128))
        self.key = zeros((rows, 128))
        self.project = prepare_projection(residual, weights["index_query"], self.index_query.view(rows, -1),
            session=session, name=name + ".index_query", workspace=workspace)
        self.window = zeros((2,), torch.int64)
        self.active = zeros((1,), torch.int32)
        self.index_cache = index_cache

        ring_nbytes = total_local_rows * 2048 * 4
        self.ring_gather = None
        self.owned_selected = None
        if (gather_ring is not None and world > 1 and world == getattr(gather_ring, 'world_size', world)
                and ring_nbytes % 16 == 0 and RING_GATHER_MIN_BYTES <= ring_nbytes <= gather_ring.gather_capacity):
            self.ring_gather = PreparedRingGather((total_local_rows, 2048), torch.int32, runtime=gather_ring,
                session=session, coordinator=coordinator, name=name + ".selected_positions.ring")
            self.gather = None
            self.gathered = None
        else:
            sel_rt = (context.selections if self.partitioned or self.select_shards is context.shards
                      or getattr(context, 'prefill_selections', None) is None else context.prefill_selections)
            gather_rows = self.local_rows if self.partitioned else total_local_rows
            self.gathered = zeros((gather_rows, world * 2048), torch.int32)
            self.selected = zeros((gather_rows, 2048), torch.int32)
            self.gather = PreparedAllGather(self.selected.view(torch.float32), self.gathered.view(torch.float32),
                runtime=sel_rt, session=session, coordinator=coordinator, name=name + ".selected_positions")

        if self.partitioned:
            self.row_ids = torch.arange(self.local_rows, dtype=torch.int64, device=device) * world
            self.selected_rows = zeros((self.local_rows,), torch.int64)
            self.local_query = zeros((self.local_rows, 32, 128), torch.float8_e4m3fn)
            self.local_weights = zeros((self.local_rows, 32), torch.float32)
            self.lengths = zeros((self.local_rows,), torch.int32)
            self.pages = zeros((self.local_rows, context.index_slab.shape[0]), torch.int32)
            self.page_ids = torch.arange(context.index_slab.shape[0], dtype=torch.int32, device=device)
            if self.ring_gather is not None:
                self.selected = zeros((self.local_rows, 2048), torch.int32)
            self.head_columns = torch.arange(local_heads, device=device, dtype=torch.int64)
            self.local_quantized = zeros((rows, local_heads, 128), torch.float8_e4m3fn)
            self.query_scales = zeros((rows, local_heads), torch.float32)
            self.folded_weights = zeros((rows, local_heads), torch.float32)
            self.owned_query = zeros((rows // world, 32, 128), torch.float8_e4m3fn)
            self.owned_weights = zeros((rows // world, 32), torch.float32)
            self.query_arguments = (self.index_query.view(-1, 128), self.local_quantized.view(-1, 128),
                                    self.query_scales.view(-1), self.folded_weights.view(-1))
            self.query_plan = glm_pool.plan_queries(*self.query_arguments, rotation="none")
            declare(session, (self.query_plan.request(name=name + ".index_quantize", prepare_call=lambda state:
                PreparedCall(run=lambda: state.quantize(*self.query_arguments))),))
            self.exchange = PreparedOwnerRows(self.local_quantized.view(rows, -1), self.folded_weights,
                self.owned_query.view(rows // world, -1), self.owned_weights, shared=context.index_exchange,
                session=session, coordinator=coordinator, name=name + ".index_queries", buffers=cursor)
            index_caps = dsa_indexer.Caps(device=device, num_q_heads=32, max_q_rows=self.local_rows,
                max_page_table_width=self.pages.shape[1], topk=2048, mode="decode")
            self.selector = PreparedSparseIndexer(self.local_query, self.local_weights, context.index_slab,
                self.pages, self.lengths, self.active, self.selected, caps=index_caps, session=session,
                name=name + ".index.select", workspace=workspace)
            self.slice_selectors = None
        else:
            # Every layer and graph of the rank reads one immutable identity page table [local_rows, n_pages].
            # The context owns it: `buffers` is decoder scratch, which package export declares disposable and
            # a native process restores zero-filled, and a zero table resolves every index page to page 0.
            n_idx_pages = context.index_slab.shape[0]
            pkey = ("index_identity_pages", self.local_rows, n_idx_pages)
            if pkey not in context.constants:
                pt = torch.arange(n_idx_pages, dtype=torch.int32, device=device)[None, :].repeat(self.local_rows, 1).contiguous()
                record_numeric_tensor(pt)
                context.constants[pkey] = pt
            self.pages = context.constants[pkey]
            self.owned_q_bf16 = zeros((total_local_rows, 32, 128), torch.bfloat16)
            self.owned_q_fp8 = zeros((total_local_rows, 32, 128), torch.float8_e4m3fn)
            self.owned_scales = zeros((total_local_rows, 32), torch.float32)
            self.owned_scaled_w = zeros((total_local_rows, 32), torch.float32)
            self.owned_lengths = zeros((total_local_rows,), torch.int32)
            self.query_arguments = (self.owned_q_bf16.view(-1, 128), self.owned_q_fp8.view(-1, 128),
                                    self.owned_scales.view(-1), self.owned_scaled_w.view(-1))
            self.query_plan = glm_pool.plan_queries(*self.query_arguments, rotation="none")
            declare(session, (self.query_plan.request(name=name + ".index.query_all", prepare_call=lambda state:
                PreparedCall(run=lambda: state.quantize(*self.query_arguments))),))
            index_caps = dsa_indexer.Caps(device=device, num_q_heads=32, max_q_rows=self.local_rows,
                max_page_table_width=n_idx_pages, topk=2048, mode="decode")
            if self.ring_gather is not None:
                if pcp_owner_rows:
                    self.owned_selected = zeros((total_local_rows, 2048), torch.int32)
                own = self.ring_gather.slots[self.ring_gather.own_slot] if self.owned_selected is None else self.owned_selected
                self.slice_selectors = tuple(
                    PreparedSparseIndexer(
                        self.owned_q_fp8[s * self.local_rows : (s + 1) * self.local_rows],
                        self.owned_scaled_w[s * self.local_rows : (s + 1) * self.local_rows],
                        context.index_slab, self.pages,
                        self.owned_lengths[s * self.local_rows : (s + 1) * self.local_rows],
                        self.active,
                        own[s * self.local_rows : (s + 1) * self.local_rows],
                        caps=index_caps, session=session, name=f"{name}.index.s{s}", workspace=workspace)
                    for s in range(self.num_slices)
                )
            else:
                self.slice_selectors = tuple(
                    PreparedSparseIndexer(
                        self.owned_q_fp8[s * self.local_rows : (s + 1) * self.local_rows],
                        self.owned_scaled_w[s * self.local_rows : (s + 1) * self.local_rows],
                        context.index_slab, self.pages,
                        self.owned_lengths[s * self.local_rows : (s + 1) * self.local_rows],
                        self.active,
                        self.selected[s * self.local_rows : (s + 1) * self.local_rows],
                        caps=index_caps, session=session, name=f"{name}.index.s{s}", workspace=workspace)
                    for s in range(self.num_slices)
                )

        self.wave_attentions = None
        self.project_halves = None
        if not self.partitioned:
            self.all_physical = zeros((rows, 2048), torch.int32)
            self.all_counts = zeros((rows,), torch.int32)
            self.all_quantized = zeros((rows, heads, RECORD_BYTES), torch.float8_e4m3fn)
            self.all_offsets = torch.arange(rows + 1, dtype=torch.int32, device=device)
            full_caps = dense_mla.Caps(device=device, mode='decode', q_dtype=self.all_quantized.dtype,
                kv_dtype=context.slab.dtype, num_q_heads=heads, max_total_q=rows, max_batch=rows,
                page_size=1, max_cache_tokens=2048, max_page_table_width=2048, num_cache_pages=context.slab.shape[0],
                use_cuda_graph=True, partial_dtype=torch.float32)
            self.full_attention = PreparedDenseMLA(
                self.all_quantized, context.slab.view(-1, 1, RECORD_BYTES), output,
                self.all_physical, self.all_counts, self.all_offsets, caps=full_caps, scale=192 ** -0.5,
                session=session, name=name + '.sparse_attention.full', workspace=workspace)
            if rows >= 2048 and rows % 2 == 0:
                half = rows // 2
                self.project_halves = (
                    prepare_projection(residual[:half], weights["index_query"], self.index_query[:half].view(half, -1),
                                       session=session, name=name + ".index_query.w0", workspace=workspace),
                    prepare_projection(residual[half:], weights["index_query"], self.index_query[half:].view(half, -1),
                                       session=session, name=name + ".index_query.w1", workspace=workspace),
                )
                self.half_offsets = torch.arange(half + 1, dtype=torch.int32, device=device)
                half_caps = dense_mla.Caps(device=device, mode='decode', q_dtype=self.all_quantized.dtype,
                    kv_dtype=context.slab.dtype, num_q_heads=heads, max_total_q=half, max_batch=half,
                    page_size=1, max_cache_tokens=2048, max_page_table_width=2048, num_cache_pages=context.slab.shape[0],
                    use_cuda_graph=True, partial_dtype=torch.float32)
                self.wave_attentions = (
                    PreparedDenseMLA(
                        self.all_quantized[:half], context.slab.view(-1, 1, RECORD_BYTES), output[:half],
                        self.all_physical[:half], self.all_counts[:half], self.half_offsets,
                        caps=half_caps, scale=192 ** -0.5, session=session, name=name + '.sparse_attention.w0', workspace=workspace),
                    PreparedDenseMLA(
                        self.all_quantized[half:], context.slab.view(-1, 1, RECORD_BYTES), output[half:],
                        self.all_physical[half:], self.all_counts[half:], self.half_offsets,
                        caps=half_caps, scale=192 ** -0.5, session=session, name=name + '.sparse_attention.w1', workspace=workspace),
                )
        else:
            if self.ring_gather is not None:
                self.saved_slots = zeros((world, total_local_rows, 2048), torch.int32)
            self.physical = zeros((self.step, 2048), torch.int32)
            self.counts = zeros((self.step,), torch.int32)
            self.offsets = torch.arange(self.step + 1, dtype=torch.int32, device=device)
            self.quantized = zeros((self.step, heads, RECORD_BYTES), torch.float8_e4m3fn)
            self.attended = zeros((self.step, heads, 512))
            caps = dense_mla.Caps(device=device, mode='decode', q_dtype=self.quantized.dtype,
                kv_dtype=context.slab.dtype, num_q_heads=heads, max_total_q=self.step, max_batch=self.step,
                page_size=1, max_cache_tokens=2048, max_page_table_width=2048, num_cache_pages=context.slab.shape[0],
                use_cuda_graph=True, partial_dtype=torch.float32)
            self.attention = PreparedDenseMLA(self.quantized, context.slab.view(-1, 1, RECORD_BYTES), self.attended,
                self.physical, self.counts, self.offsets, caps=caps, scale=192 ** -0.5, session=session,
                name=name + '.sparse_attention', workspace=workspace)

    def run_project_half(self, wave: int):
        half = self.rows // 2
        sl = slice(0, half) if wave == 0 else slice(half, self.rows)
        self.project_halves[wave](self.residual[sl])

    def _prepare_context_and_queries(self, *, skip_project: bool = False):
        m, c = self.metadata, self.context
        if not skip_project:
            self.project(self.residual)
        self.window[0:1].zero_()
        self.window[1:].copy_(m.starts * (m.lengths > 0))
        pull_context(self.peers, m.page_table[0], self.window, c.slab.view(torch.int32), c.shards)
        pull_index_context(self.index_peers, m.page_table[0], self.window[1:], c.index_slab, c.shards)
        write_records(self.latent, m.positions, c.slab)
        _launch(_layernorm128_write_two_pools, (self.rows,),
                (self.key_input, self.norm_weight, self.norm_bias, self.key,
                 self.key_input.stride(0), self.key.stride(0),
                 self.index_cache.view(torch.float8_e4m3fn), self.index_cache.view(torch.float32),
                 self.slots, self.index_cache.stride(0),
                 c.index_slab.view(torch.float8_e4m3fn), c.index_slab.view(torch.float32),
                 m.positions, c.index_slab.stride(0), float(self.eps)),
                num_warps=4)
        owner = self.select_shards.owner
        tensor_owner = isinstance(owner, torch.Tensor)
        _launch(_prepare_owned_dsa_queries, (self.total_local_rows,),
                (self.index_query.view(self.rows, -1), self.head_weights, m.positions,
                 owner if tensor_owner else m.positions,
                 self.owned_q_bf16.view(self.total_local_rows, -1), self.owned_scaled_w, self.owned_lengths,
                 self.index_query.view(self.rows, -1).stride(0), self.head_weights.stride(0)),
                ROWS=self.rows, LOCAL_ROWS=self.local_rows, WORLD=self.world,
                TENSOR_OWNER=tensor_owner, num_warps=4)
        _launch(_compute_max_owned_length, (1,),
                (self.owned_lengths, self.active, self.total_local_rows),
                BLOCK=min(1024, max(32, triton.next_power_of_2(self.total_local_rows))), num_warps=4)
        glm_pool.quantize_queries(*self.query_arguments, plan=self.query_plan)

    def _select_slice_partitioned(self, begin):
        m = self.metadata
        self.selected_rows.copy_(begin + self.row_ids + self.select_shards.owner)
        safe = self.selected_rows.clamp_max(self.rows - 1)
        first = begin // self.world
        self.local_query.copy_(self.owned_query[first:first + self.local_rows])
        self.local_weights.copy_(self.owned_weights[first:first + self.local_rows])
        self.lengths.copy_(torch.where(self.selected_rows < self.rows, (m.positions[safe] + 1).clamp_min(0), 0))
        self.active.copy_(self.lengths.max().reshape(1))
        self.selector()

    def select_only(self, *, skip_project: bool = False):
        self._prepare_context_and_queries(skip_project=skip_project)
        for sel in self.slice_selectors:
            sel()

    def gather_and_filter(self):
        m = self.metadata
        slots = self.ring_gather.slots
        self.ring_gather()
        _launch(_filter_sort_selected, (self.rows,),
                (slots, self.all_physical, self.all_counts, m.positions, slots.stride(0), 0, self.rows, self.rows),
                FIRST_RANK=self.ring_gather.first_rank, LOCAL_ROWS=self.local_rows, RING=True,
                WORLD=self.world, TOPK=2048, num_warps=8)
        self.ring_gather.release()

    def select_and_gather(self):
        self.select_only()
        self.gather_and_filter()

    def attend_range(self, row_begin: int, row_end: int):
        count = row_end - row_begin
        total_q_cols = self.heads * RECORD_BYTES
        q_flat = self.query.view(self.rows, total_q_cols)
        quant_flat = self.all_quantized.view(self.rows, total_q_cols)[row_begin:row_end]
        q_block = 512
        _launch(_quantize_prefill_queries, (count, triton.cdiv(total_q_cols, q_block)),
                (q_flat, quant_flat, row_begin, count, q_flat.stride(0), quant_flat.stride(0)),
                TOTAL_COLS=total_q_cols, BLOCK=q_block, num_warps=4)
        wave_idx = 0 if row_begin == 0 else 1
        self.wave_attentions[wave_idx]()

    def __call__(self):
        m, c = self.metadata, self.context
        if self.partitioned:
            from ignition.components.fp8_indexer import _write_keys
            self.project(self.residual)
            columns = self.head_columns + c.shards.owner * self.head_columns.numel()
            self.folded_weights.copy_(self.head_weights[:, columns])
            glm_pool.quantize_queries(*self.query_arguments, plan=self.query_plan)
            self.exchange(self.local_quantized.view(self.rows, -1), self.folded_weights)
            _launch(_layer_norm_128_bf16, (self.rows,),
                    (self.key_input, self.norm_weight, self.norm_bias, self.key,
                     self.key_input.stride(0), self.key.stride(0), float(self.eps)), num_warps=4)
            torch.library.wrap_triton(_write_keys)[(self.rows,)](self.key,
                self.index_cache.view(torch.float8_e4m3fn), self.index_cache.view(torch.float32),
                self.slots, self.index_cache.stride(0), False, num_warps=4)
            self.window[0:1].zero_()
            self.window[1:].copy_(m.starts * (m.lengths > 0))
            pull_context(self.peers, m.page_table[0], self.window, c.slab.view(torch.int32), c.shards)
            pull_index_context(self.index_peers, m.page_table[0], self.window[1:], c.index_slab, c.shards)
            write_records(self.latent, m.positions, c.slab)
            torch.library.wrap_triton(_write_keys)[(self.rows,)](self.key,
                c.index_slab.view(torch.float8_e4m3fn), c.index_slab.view(torch.float32),
                m.positions, c.index_slab.stride(0), False, num_warps=4)
            self.pages.copy_(self.page_ids[None])
            total_q_cols = self.heads * RECORD_BYTES
            q_flat = self.query.view(self.rows, total_q_cols)
            quant_flat = self.quantized.view(self.step, total_q_cols)
            q_block = 512
            for begin in range(0, self.rows, self.step):
                self._select_slice_partitioned(begin)
                self.gather(self.selected.view(torch.float32))
                end = min(begin + self.step, self.rows)
                count = end - begin
                _launch(_filter_sort_selected, (self.step,),
                        (self.gathered.view(self.step, 2048), self.physical, self.counts, m.positions, 0, begin, count, self.rows),
                        FIRST_RANK=0, LOCAL_ROWS=self.local_rows, RING=False,
                        WORLD=self.world, TOPK=2048, num_warps=8)
                _launch(_quantize_prefill_queries, (self.step, triton.cdiv(total_q_cols, q_block)),
                        (q_flat, quant_flat, begin, count, q_flat.stride(0), quant_flat.stride(0)),
                        TOTAL_COLS=total_q_cols, BLOCK=q_block, num_warps=4)
                self.attention()
                self.output[begin:end].copy_(self.attended[:count])
            return self.output

        self._prepare_context_and_queries()
        total_q_cols = self.heads * RECORD_BYTES
        q_flat = self.query.view(self.rows, total_q_cols)
        q_block = 512
        if self.ring_gather is not None:
            for sel in self.slice_selectors:
                sel()
            slots = self.ring_gather.slots
            self.ring_gather()
            _launch(_filter_sort_selected, (self.rows,),
                    (slots, self.all_physical, self.all_counts, m.positions, slots.stride(0), 0, self.rows, self.rows),
                    FIRST_RANK=self.ring_gather.first_rank, LOCAL_ROWS=self.local_rows, RING=True,
                    WORLD=self.world, TOPK=2048, num_warps=8)
            self.ring_gather.release()
            quant_flat = self.all_quantized.view(self.rows, total_q_cols)
            _launch(_quantize_prefill_queries, (self.rows, triton.cdiv(total_q_cols, q_block)),
                    (q_flat, quant_flat, 0, self.rows, q_flat.stride(0), quant_flat.stride(0)),
                    TOTAL_COLS=total_q_cols, BLOCK=q_block, num_warps=4)
            self.full_attention()
            return self.output

        for sel in self.slice_selectors:
            sel()
        self.gather(self.selected.view(torch.float32))
        _launch(_filter_sort_selected, (self.rows,),
                (self.gathered.view(self.total_local_rows * self.world, 2048), self.all_physical, self.all_counts,
                 m.positions, 0, 0, self.rows, self.rows),
                FIRST_RANK=0, LOCAL_ROWS=self.local_rows, RING=False,
                WORLD=self.world, TOPK=2048, num_warps=8)
        quant_flat = self.all_quantized.view(self.rows, total_q_cols)
        _launch(_quantize_prefill_queries, (self.rows, triton.cdiv(total_q_cols, q_block)),
                (q_flat, quant_flat, 0, self.rows, q_flat.stride(0), quant_flat.stride(0)),
                TOTAL_COLS=total_q_cols, BLOCK=q_block, num_warps=4)
        self.full_attention()
        return self.output
