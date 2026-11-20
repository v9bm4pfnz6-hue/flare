# SPDX-License-Identifier: Apache-2.0

"""Kimi MLA DFlash2 with bounded accepted-context rings and sharded projections."""

from dataclasses import dataclass, field
from functools import partial
from types import SimpleNamespace

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice
from b12x.attention import dense_mla

from ignition.components.collectives import PreparedAllReduce, PreparedChunkedAllGather
from ignition.components.dense_mla import PreparedDenseMLA
from ignition.components.dflash2 import PreparedDraft as BlockDraft
from ignition.components.kda_speculation import KDARecords
from ignition.components.linear import BatchedUnquantizedProjection, prepare_projection
from ignition.components.mlp import MLPScratch
from ignition.components.speculation import SpeculativeRngState
from ignition.preparation.scratch import GraphBufferPool
from ignition.recipes.kimi3.decoder import PreparedDecoder
from ignition.recipes.kimi3.config import padded_width
from ignition.recipes.kimi3.dcp import write_records
from ignition.recipes.kimi3.latent_dspark import YarnRotary
from ignition.recipes.kimi3.pointwise import rms_norm_columns, unpack_and_rms_norm_qkv


@triton.jit
def _context_5layers_kernel(KV, Positions, Slots, Frequencies,
                            W0, W1, W2, W3, W4, H0, H1, H2, H3, H4,
                            kv_row_stride, kv_rank_stride, page_stride, eps,
                            LOCAL_KV: tl.constexpr, RECORDS: tl.constexpr, SCALE: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    layer_id = tl.program_id(1)
    slot = tl.load(Slots + row).to(tl.int64)
    if slot < 0:
        return
    col = tl.arange(0, 512)
    rk = col // LOCAL_KV
    off = layer_id * LOCAL_KV + (col % LOCAL_KV)
    val = tl.load(KV + row * kv_row_stride + rk * kv_rank_stride + off).to(tl.float32)
    normed = (val * tl.rsqrt(tl.sum(val * val) / 512 + eps)).to(KV.dtype.element_ty)
    w_ptr = tl.where(layer_id == 0, W0, tl.where(layer_id == 1, W1,
            tl.where(layer_id == 2, W2, tl.where(layer_id == 3, W3, W4))))
    weight = tl.load(w_ptr + col).to(tl.float32)
    kv_bf16 = (weight * normed.to(tl.float32)).to(KV.dtype.element_ty)
    kv_clamped = tl.minimum(tl.maximum(kv_bf16.to(tl.float32), -448.0), 448.0)
    h_ptr = tl.where(layer_id == 0, H0, tl.where(layer_id == 1, H1,
            tl.where(layer_id == 2, H2, tl.where(layer_id == 3, H3, H4))))
    record = h_ptr + (slot // RECORDS) * page_stride + (slot % RECORDS) * 576
    tl.store(record + col, kv_clamped.to(H0.dtype.element_ty))
    pair = tl.arange(0, 32)
    angle = tl.maximum(tl.load(Positions + row), 0).to(tl.float32) * tl.load(Frequencies + pair)
    cos, sin = libdevice.cos(angle) * SCALE, libdevice.sin(angle) * SCALE
    c0 = 512 + 2 * pair
    c1 = c0 + 1
    first = tl.load(KV + row * kv_row_stride + (c0 // LOCAL_KV) * kv_rank_stride + layer_id * LOCAL_KV + (c0 % LOCAL_KV)).to(tl.float32)
    second = tl.load(KV + row * kv_row_stride + (c1 // LOCAL_KV) * kv_rank_stride + layer_id * LOCAL_KV + (c1 % LOCAL_KV)).to(tl.float32)
    r0 = (first * cos - second * sin).to(KV.dtype.element_ty).to(tl.float32)
    r1 = (second * cos + first * sin).to(KV.dtype.element_ty).to(tl.float32)
    r0 = tl.minimum(tl.maximum(r0, -448.0), 448.0)
    r1 = tl.minimum(tl.maximum(r1, -448.0), 448.0)
    tl.store(record + c0, r0.to(H0.dtype.element_ty))
    tl.store(record + c1, r1.to(H0.dtype.element_ty))


@triton.jit
def _stage_latent_window_kernel(History, Latent, Output, Starts, Lengths, StateRows, QueryStartLoc,
                                hist_row_stride, hist_pos_stride, lat_stride, out_row_stride, out_pos_stride,
                                WINDOW: tl.constexpr, CAPACITY: tl.constexpr, LAT_ROWS: tl.constexpr,
                                WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    off = tl.program_id(1).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < WIDTH
    length = tl.load(Lengths + row).to(tl.int64)
    start = tl.load(Starts + row).to(tl.int64)
    prefix = tl.minimum(start, WINDOW)
    valid = (length > 0) & (off < prefix + length)
    if not valid:
        z = tl.zeros((BLOCK,), dtype=tl.float32).to(Output.dtype.element_ty)
        tl.store(Output + row * out_row_stride + off * out_pos_stride + cols, z, mask=mask)
        return
    if off < prefix:
        s_row = tl.load(StateRows + row).to(tl.int64)
        pos = start - prefix + off
        rem = pos % WINDOW
        rem = tl.where(rem < 0, rem + WINDOW, rem)
        h_val = tl.load(History + s_row * hist_row_stride + rem * hist_pos_stride + cols, mask=mask, other=0.0)
        val = h_val.to(tl.bfloat16).to(tl.float32)
    else:
        q_start = tl.load(QueryStartLoc + row).to(tl.int64)
        idx = tl.minimum(tl.maximum(q_start + off - prefix, 0), LAT_ROWS - 1)
        val = tl.load(Latent + idx * lat_stride + cols, mask=mask, other=0.0).to(tl.float32)
    clamped = tl.minimum(tl.maximum(val, -448.0), 448.0)
    tl.store(Output + row * out_row_stride + off * out_pos_stride + cols, clamped.to(Output.dtype.element_ty), mask=mask)


def stage_latent_window(history, latent, output, metadata):
    """Materialize a private chronological window; rejected candidates never mutate accepted history."""
    m, window, rows = metadata, history.shape[1], metadata.lengths.numel()
    capacity = output.shape[0] * output.shape[1] // rows
    out_view = output.view(rows, capacity, 576)
    torch.library.wrap_triton(_stage_latent_window_kernel)[(rows, capacity)](
        history, latent, out_view, m.starts, m.lengths, m.state_rows, m.query_start_loc,
        history.stride(0), history.stride(1), latent.stride(0), out_view.stride(0), out_view.stride(1),
        window, capacity, latent.shape[0], 576, 1024, num_warps=4)


@dataclass
class DraftScratch:
    local_embedding: torch.Tensor
    embedding: torch.Tensor
    normalized: torch.Tensor
    output: torch.Tensor
    mlp: MLPScratch
    hidden: torch.Tensor
    local_logits: torch.Tensor
    gathered_logits: torch.Tensor
    logits: torch.Tensor
    convolution: dict
    attention: dict
    block_size: int
    retained: list = field(default_factory=list)
    selectors: dict = field(default_factory=dict)

    @classmethod
    def allocate(cls, config, shard, tokens, block, device, buffers):
        if tokens <= 0 or tokens % block:
            raise ValueError("MLA DFlash2 requires complete proposal blocks")
        cursor = buffers.cursor()
        h, vocab = config.hidden, config.vocabulary
        def zeros(columns, dtype=torch.bfloat16):
            return cursor.zeros((tokens, columns), dtype)
        return cls(zeros(padded_width(h, shard.world_size, 64)), zeros(h), zeros(h), zeros(h),
            MLPScratch.allocate(tokens, h, padded_width(config.draft.text["intermediate_size"], shard.world_size, 32), device, buffers=cursor),
            zeros(h), zeros(padded_width(vocab, shard.world_size, 64)), zeros(vocab), zeros(vocab, torch.float32),
            dict(coefficients=zeros(4*h//16), before=zeros(h), after=zeros(h),
                 local_coefficients=zeros(padded_width(4*h//16, shard.world_size, 8))), {}, block)

    def rows(self, tokens, samples):
        if samples != tokens or not 0 < tokens <= self.embedding.shape[0] or tokens % self.block_size:
            raise ValueError("MLA DFlash2 scratch requires complete proposal blocks")
        return type(self)(*(getattr(self, name) if name in ("attention", "convolution", "block_size", "retained", "selectors")
            else self.mlp.rows(tokens) if name == "mlp" else getattr(self, name)[:tokens]
            for name in self.__dataclass_fields__))

    def scratch_tensors(self):
        return tuple(getattr(self, name) for name in self.__dataclass_fields__ if name not in ("selectors", "block_size"))


class PreparedContext:
    """Project only accepted target features and retain one 1024-token latent ring per draft layer."""

    def __init__(self, weights, auxiliary, metadata, pool, *, session, name, workspace,
                 runtime, coordinator, latent_runtime, buffers):
        self.metadata, self.weights = metadata, weights
        c, shard = weights.config.draft, weights.shard
        rows, h = auxiliary.shape[0], weights.config.hidden
        self.window, self.world, self.eps = c.window, shard.world_size, c.text["rms_norm_eps"]
        cursor = buffers.cursor() if isinstance(buffers, GraphBufferPool) else buffers.fork()
        self.compact_offsets = self.compact_positions = None
        if rows < metadata.positions.numel():
            from .dflash_config import CONTEXT_ROW_ALIGNMENT
            if metadata.starts.numel() != 1 or rows != self.window + CONTEXT_ROW_ALIGNMENT:
                raise ValueError("bounded Kimi draft features must cover one prefill suffix window")
            self.row_alignment = CONTEXT_ROW_ALIGNMENT
            self.compact_offsets = torch.arange(rows, device=auxiliary.device)
            self.compact_positions = cursor.full((rows,), -1, metadata.positions.dtype)
        reference_rows = metadata.positions.numel() if self.compact_positions is not None else None
        self.local = cursor.zeros((rows, padded_width(h, shard.world_size, 64)), torch.bfloat16)
        self.projected = cursor.zeros((rows, h), torch.bfloat16)
        self.normalized = cursor.zeros((rows, h), torch.bfloat16)
        local_width = padded_width(c.layers * 576, shard.world_size, 8)
        self.kv_local = cursor.zeros((rows, local_width), torch.bfloat16)
        self.kv = cursor.zeros((rows, local_width*shard.world_size), torch.bfloat16)
        self.latent = cursor.zeros((rows, 576), torch.bfloat16)
        self.slots = cursor.full((rows,), -1, torch.int64)
        self.project = prepare_projection(auxiliary, weights.draft.projection, self.local,
            session=session, name=name+".project", workspace=workspace, activation_mode="a16",
            reference_rows=reference_rows)
        self.gather = PreparedChunkedAllGather(self.local, self.projected, runtime=runtime,
            coordinator=coordinator, session=session, name=name+".gather")
        self.project_kv = prepare_projection(self.normalized, weights.draft.context_kv, self.kv_local,
            session=session, name=name+".kv", workspace=workspace, activation_mode="a16",
            reference_rows=reference_rows)
        self.gather_kv = PreparedChunkedAllGather(self.kv_local, self.kv, runtime=latent_runtime,
            coordinator=coordinator, session=session, name=name+".kv_gather")
        self.rotary = YarnRotary(weights.config, auxiliary.device)
        self.histories = tuple(pool.reserved_region(f"draft{i}.latent") for i in range(c.layers))

    def __call__(self, auxiliary, counts):
        m, c = self.metadata, self.weights.config.draft
        if self.compact_positions is None:
            positions = m.positions
            offset = positions - m.starts[m.requests]
            count = counts[m.requests]
            live = (positions >= 0) & (offset >= 0) & (offset < count) & (offset >= (count-self.window).clamp_min(0))
            states = m.state_rows[m.requests]
        else:
            count = counts[0].long()
            begin = (count-self.window).clamp_min(0)
            origin = begin // self.row_alignment * self.row_alignment
            offsets = origin + self.compact_offsets
            indices = (m.query_start_loc[0] + offsets).clamp(0, m.positions.numel() - 1)
            positions = m.positions[indices]
            live = (offsets >= begin) & (offsets < count) & (positions >= 0)
            self.compact_positions.copy_(torch.where(live, positions, -1))
            positions, states = self.compact_positions, m.state_rows[0]
        self.slots.copy_(torch.where(live, states*self.window + positions.remainder(self.window), -1))
        self.gather(self.project(auxiliary))
        rms_norm_columns(self.projected, self.weights.draft.hidden_norm, self.normalized, self.eps)
        self.gather_kv(self.project_kv(self.normalized))
        # Each rank contributes the same channel slice of every layer's latent projection.
        if (len(self.weights.draft.layers) == 5 and 576 % self.world == 0
                and all(h.ndim == 3 and h.shape[2] == 576 and h.stride(2) == 1
                        and (h.shape[1] == 1 or h.stride(1) == 576) for h in self.histories)):
            h0, h1, h2, h3, h4 = self.histories
            w0, w1, w2, w3, w4 = (layer.attention["kv_norm"] for layer in self.weights.draft.layers)
            torch.library.wrap_triton(_context_5layers_kernel)[(self.kv.shape[0], 5)](
                self.kv, positions, self.slots, self.rotary.inverse,
                w0, w1, w2, w3, w4, h0, h1, h2, h3, h4,
                self.kv.stride(0), self.kv_local.shape[1], h0.stride(0), float(self.eps),
                576 // self.world, h0.shape[1], self.rotary.scale,
                num_warps=4, enable_fp_fusion=False)
            return
        kv = self.kv.view(-1, self.world, self.kv_local.shape[1])[:, :, :c.layers*576//self.world]
        kv = kv.view(-1, self.world, c.layers, 576//self.world)
        for index, layer in enumerate(self.weights.draft.layers):
            self.latent.view(-1, self.world, 576//self.world).copy_(kv[:, :, index])
            rms_norm_columns(self.latent[:, :512], layer.attention["kv_norm"], self.latent[:, :512], self.eps)
            self.rotary.apply(self.latent, positions)
            write_records(self.latent, self.slots, self.histories[index])

    def scratch_tensors(self):
        tensors = (self.local, self.projected, self.normalized, self.kv_local, self.kv, self.latent, self.slots)
        return tensors if self.compact_positions is None else (*tensors, self.compact_positions)


class DraftAttention:
    def __init__(self, index, weights, source, config, shard, scratch, metadata, pool, *,
                 runtime, coordinator, session, name, workspace, buffers, latent_runtime):
        self.metadata, self.weights = metadata, weights.attention
        self.window, self.world, self.eps = config.window, shard.world_size, config.text["rms_norm_eps"]
        n, h = source.shape
        heads = padded_width(config.heads, shard.world_size)
        self.local_q, self.local_kv = padded_width(1536, shard.world_size), padded_width(576, shard.world_size)
        width = -(-(self.local_q + self.local_kv) // 8) * 8
        cursor = buffers.fork()
        def storage(key, shape, dtype=torch.bfloat16):
            if key not in scratch.attention:
                capacity = scratch.convolution["before"].shape[0]
                scratch.attention[key] = cursor.zeros((shape[0]*capacity//n, *shape[1:]), dtype)
            value = scratch.attention[key]
            if value.shape[0] < shape[0] or value.shape[1:] != shape[1:] or value.dtype != dtype:
                raise ValueError("MLA draft attention scratch must be prepared at one complete proposal capacity")
            return value[:shape[0]]
        self.local = storage("local", (n, width))
        self.gathered = storage("gathered", (n, width*shard.world_size))
        self.q_latent = storage("q_latent", (n, shard.world_size * self.local_q))
        self.q_norm = storage("q_norm", (n, 1536))
        self.latent = storage("latent", (n, 576))
        self.query = storage("query", (n, heads, 192))
        self.absorbed = storage("absorbed", (n, heads, 576))
        self.attended = storage("attended", (n, heads, 512))
        self.expanded = storage("expanded", (n, heads*128))
        self.partial = storage("partial", (n, h))
        pages = (config.window + scratch.block_size + 127)//128
        rows = metadata.lengths.numel()
        self.staged = storage("staged", (rows*pages, 128, 576), torch.float8_e4m3fn)
        self.history = pool.reserved_region(f"draft{index}.latent")
        self.page_table = torch.arange(rows*pages, dtype=torch.int32, device=source.device).view(rows, pages)
        self.lengths = storage("lengths", (rows,), torch.int32)
        self.project = prepare_projection(source, self.weights["latent_gate"], self.local,
            session=session, name=name+".qkv", workspace=workspace, activation_mode="a16")
        self.gather = PreparedChunkedAllGather(self.local, self.gathered, runtime=latent_runtime,
            session=session, coordinator=coordinator, name=name+".qkv_gather")
        self.query_project = prepare_projection(self.q_norm, self.weights["q_b"], self.query.view(n, -1),
            session=session, name=name+".query", workspace=workspace, activation_mode="a16")
        self.absorb = BatchedUnquantizedProjection(self.query[:, :, :128].transpose(0, 1),
            self.weights["key"], self.absorbed[:, :, :512].transpose(0, 1),
            major="n", session=session, name=name+".absorb")
        self.expand = BatchedUnquantizedProjection(self.attended.transpose(0, 1), self.weights["value"],
            self.expanded.view(n, heads, 128).transpose(0, 1), major="n", session=session, name=name+".expand")
        self.rotary = YarnRotary(SimpleNamespace(draft=config), source.device)
        caps = dense_mla.Caps(mode="verify", device=source.device, q_dtype=torch.bfloat16,
            kv_dtype=torch.float8_e4m3fn, num_q_heads=heads, max_total_q=n, max_batch=rows,
            max_cache_tokens=pages*128, max_page_table_width=pages, num_cache_pages=rows*pages,
            page_size=128, use_cuda_graph=True, partial_dtype=torch.float32, window_size=config.window, causal=True)
        self.attention = PreparedDenseMLA(self.absorbed, self.staged, self.attended, self.page_table,
            self.lengths, metadata.query_start_loc, caps=caps, scale=config.attention_scale,
            session=session, name=name+".attention", workspace=workspace)
        self.project_output = prepare_projection(self.expanded, self.weights["output"], self.partial,
            session=session, name=name+".output", workspace=workspace, activation_mode="a16")
        self.reduce = PreparedAllReduce(self.partial, scratch.output, runtime=runtime,
            coordinator=coordinator, session=session, name=name+".reduce")

    def __call__(self, source):
        m, w = self.metadata, self.weights
        gathered = self.gather(self.project(source)).view(source.shape[0], self.world, -1)
        unpack_and_rms_norm_qkv(
            gathered, self.local_q, self.local_kv,
            w['query_norm'], w['kv_norm'], self.q_norm, self.latent, self.eps)
        self.query_project(self.q_norm)
        self.rotary.apply_pair_and_copy_tail(self.query, self.latent, self.absorbed, m.positions)
        self.absorb(self.query[:, :, :128].transpose(0, 1))
        stage_latent_window(self.history, self.latent, self.staged, m)
        self.lengths.copy_(torch.where(m.lengths > 0, m.starts.clamp(max=self.window)+m.lengths, 0).int())
        self.attention()
        self.expand(self.attended.transpose(0, 1))
        return self.reduce(self.project_output(self.expanded))


class SpeculativePreparation:
    def __init__(self, weights, pool, requests, inputs, scratch, *, completion, frame, sequence, session, workspace,
                 collectives, decoder_buffers, draft_tokens, context_runtime, page_tokens,
                 latent_runtime, context_latent_runtime, convolution_runtime, context_buffers=None,
                 draft_temperature=1., result_runtime=None):
        self.page_tokens = page_tokens
        self.weights, self.tables, self.pool = weights, None, pool
        self.requests, self.inputs, self.scratch = requests, inputs, scratch
        self.completion, self.frame, self.sequence = completion, frame, sequence
        self.session, self.workspace = session, workspace
        coordinator = collectives["coordinator"]
        self.collectives = {key: collectives[key] for key in ("runtime", "vocabulary_runtime", "coordinator")}
        self.markov_runtime = None
        self.result_runtime = result_runtime
        self.draft_temperature = draft_temperature
        self.block_proposal_broadcast = True
        self.trim_target_head = True
        self.trim_draft_head = True
        layers = {i: w["attention"] for i, w in enumerate(weights.layers) if weights.config.layers[i] == "kda"}
        heads = padded_width(weights.config.text["linear_attn_config"]["num_heads"], weights.shard.world_size)
        self.kda_records = KDARecords.allocate(layers, requests.capacity+1, heads, pool.backing.device, window=draft_tokens+1)
        def decoder(weights, tables, scratch, metadata, pool, *, mode, **kwargs):
            return PreparedDecoder(weights, scratch, metadata, pool, mode=mode, buffers=decoder_buffers,
                kda_records=self.kda_records if mode == "verify" else None, **{**collectives, **kwargs})
        self.block_size, self.logit_offset = draft_tokens+1, 1
        self.context_buffers = (GraphBufferPool(pool.backing.device, chunk_bytes=2 << 20)
                                if context_buffers is None else context_buffers)
        self.draft_buffers = GraphBufferPool(pool.backing.device, chunk_bytes=2 << 20)
        self.draft_scratch = DraftScratch.allocate(weights.config, weights.shard,
            requests.capacity*self.block_size, self.block_size, pool.backing.device, self.draft_buffers)
        # Attention scratch is separate from activations, logits and convolution inputs that remain live.
        self.attention_buffers = GraphBufferPool(pool.backing.device, chunk_bytes=2 << 20)
        self.forwards = SimpleNamespace(decoder=decoder,
            context=partial(PreparedContext, runtime=context_runtime, coordinator=coordinator,
                latent_runtime=context_latent_runtime, buffers=self.context_buffers),
            draft=partial(BlockDraft, embedding=weights.embedding,
                head=weights.head if weights.draft.head is None else weights.draft.head,
                embedding_runtime=collectives["embedding_runtime"], output_multiplier=1., final_logit_softcapping=None,
                buffers=self.attention_buffers.cursor(), attention_factory=partial(DraftAttention, latent_runtime=latent_runtime),
                convolution_runtime=convolution_runtime), markov=None)
        self.rng = SpeculativeRngState.allocate(pool.backing.device, capacity=requests.capacity)
        self.generation, self.offset = torch.zeros_like(requests.generation), torch.zeros_like(requests.generation)
