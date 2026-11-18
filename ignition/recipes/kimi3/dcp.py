# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Decode context parallel placement of Kimi K3 latent records.

As in vLLM's Kimi K3 serving (decode context parallel size 16, KV interleave 1), ranks own single
interleaved tokens: global position t belongs to rank t % W at local index t // W. Every rank addresses
its local records through the shared page tables: a page holds PAGE_TOKENS local records, which cover
PAGE_TOKENS * W global positions. Decode and verification gather every rank's query heads, attend over
local records and combine the partial outputs by their log-sum-exp; prefill copies the request's earlier
context from every rank's cache into a slab one window at a time and attends with this rank's heads only.
"""

from dataclasses import dataclass, field

import torch
import triton
import triton.language as tl

from .config import PAGE_TOKENS

# One E4M3 latent record: 512 normalized latent values and 64 unrotated key values.
RECORD_BYTES = 576
# Earlier context positions a prefill layer gathers from every rank at once.
CONTEXT_WINDOW = 131072

# Topology-aligned 3-rank DCP groups on the 2+2+2+2+1 PCIe switch tree (TP ranks 0-3,8 on Left,
# 4-7 on Right; PIX leaf pairs (0,1), (2,3), (4,5), (6,7) and single 8): Groups (0,1,8) and (4,5,6)
# stay 100% within one switch subtree (zero cross-link traffic), and (2,3,7) keeps PIX pair (2,3).
TP9_DCP3_GROUPS = ((0, 1, 8), (2, 3, 7), (4, 5, 6))


def dcp_groups(world_size: int, dcp_size: int) -> tuple[tuple[int, ...], ...]:
    """Partition `world_size` tensor-parallel ranks into disjoint `dcp_size` context-parallel groups."""
    if type(world_size) is not int or type(dcp_size) is not int or dcp_size < 1 or world_size < dcp_size or world_size % dcp_size:
        raise ValueError(f"dcp_size {dcp_size} must be a positive divisor of world_size {world_size}")
    if world_size == 9 and dcp_size == 3:
        return TP9_DCP3_GROUPS
    return tuple(tuple(range(g * dcp_size, (g + 1) * dcp_size)) for g in range(world_size // dcp_size))


@dataclass(frozen=True)
class ContextShards:
    """One rank's share of the context. Compiled forwards are shared by every rank, so the rank they use
    is a device tensor bound per rank rather than a traced constant."""

    rank: int = 0
    world: int = 1
    index: torch.Tensor | None = None

    def __post_init__(self):
        if self.world < 1 or not 0 <= self.rank < self.world:
            raise ValueError("Kimi K3 context shards require a rank within a positive world")
        if self.world > 1 and (self.index is None or self.index.shape != (1,) or self.index.dtype != torch.int64):
            raise ValueError("Kimi K3 context shards require the rank as a one-element int64 device tensor")

    @classmethod
    def on(cls, rank, world, device):
        return cls(rank, world, torch.tensor([rank], dtype=torch.int64, device=device))

    @property
    def owner(self):
        return 0 if self.index is None else self.index

    @property
    def page_tokens(self):
        return PAGE_TOKENS * self.world

    def token_slots(self, positions, tables):
        """Local physical record of each global position on this rank, -1 where another rank owns it.

        `tables` holds the page-table row of every position; negative positions are inactive.
        """
        local = positions.clamp(min=0) // self.world
        column = (local // PAGE_TOKENS).clamp(0, tables.shape[-1] - 1)
        page = tables.gather(-1, column[..., None].long()).squeeze(-1).long()
        live = (positions >= 0) & (positions % self.world == self.owner) & (page >= 0)
        return torch.where(live, page * PAGE_TOKENS + local % PAGE_TOKENS, -1)

    def local_tokens(self, lengths):
        """This rank's share of the first `lengths` global positions."""
        return lengths // self.world + (lengths % self.world > self.owner).to(lengths.dtype)


@triton.jit
def _pull_context(Addresses, Table, Window, Slab, columns, WORLD: tl.constexpr, PAGE: tl.constexpr,
                  WARP_TOKENS: tl.constexpr, WORDS: tl.constexpr):
    # Each CTA reads a tile from one owner. Expose the complete records to the compiler so
    # independent peer reads can be outstanding together instead of issuing five load/store pairs.
    begin = tl.load(Window).to(tl.int64)
    end = tl.load(Window + 1).to(tl.int64)
    if begin >= end:
        return
    pid = tl.program_id(0).to(tl.int64)
    num_programs = tl.num_programs(0).to(tl.int64)
    owner = pid % WORLD
    worker = pid // WORLD
    workers_per_owner = tl.maximum(num_programs // WORLD, 1)
    source = tl.load(Addresses + owner).to(tl.pointer_type(tl.int32))
    rem = begin % WORLD
    delta = (owner - rem + WORLD) % WORLD
    first_token_for_owner = begin + delta
    token_id = tl.arange(0, WARP_TOKENS).to(tl.int64)
    word = tl.arange(0, triton.next_power_of_2(WORDS)).to(tl.int64)
    base_k = worker * WARP_TOKENS
    step_k = workers_per_owner * WARP_TOKENS
    while first_token_for_owner + base_k * WORLD < end:
        token = first_token_for_owner + (base_k + token_id) * WORLD
        live = token < end
        local = token // WORLD
        page = tl.load(Table + tl.minimum(local // PAGE, columns - 1), mask=live, other=0).to(tl.int64)
        src_base = (page * PAGE + local % PAGE) * WORDS
        dst_base = (token - begin) * WORDS
        mask = live[:, None] & (word[None, :] < WORDS)
        values = tl.load(source + src_base[:, None] + word[None, :], mask=mask, other=0)
        tl.store(Slab + dst_base[:, None] + word[None, :], values, mask=mask)
        base_k += step_k


@triton.jit
def _write_records(Latent, Indices, Table, latent_stride, page_stride, WIDTH: tl.constexpr, RECORDS: tl.constexpr,
                   BLOCK: tl.constexpr):
    # Write one token's record, saturated to E4M3 with a unit scale, at its slot: one record of a page of RECORDS.
    row = tl.program_id(0)
    index = tl.load(Indices + row).to(tl.int64)
    if index >= 0:
        column = tl.arange(0, BLOCK)
        values = tl.load(Latent + row * latent_stride + column, mask=column < WIDTH, other=0.).to(tl.float32)
        values = tl.minimum(tl.maximum(values, -448.), 448.)
        record = Table + index // RECORDS * page_stride + index % RECORDS * WIDTH
        tl.store(record + column, values.to(Table.dtype.element_ty), mask=column < WIDTH)


@triton.jit
def _write_records_and_rope(Latent, Indices, Table, RopeSrc, RopeDst,
                            latent_stride, page_stride, src_row_stride, src_head_stride,
                            dst_row_stride, dst_head_stride,
                            WIDTH: tl.constexpr, RECORDS: tl.constexpr, BLOCK: tl.constexpr,
                            ROPE_ELEMS: tl.constexpr, ROPE_DIM: tl.constexpr, ROPE_BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    index = tl.load(Indices + row).to(tl.int64)
    if index >= 0:
        column = tl.arange(0, BLOCK)
        values = tl.load(Latent + row * latent_stride + column, mask=column < WIDTH, other=0.).to(tl.float32)
        values = tl.minimum(tl.maximum(values, -448.), 448.)
        record = Table + index // RECORDS * page_stride + index % RECORDS * WIDTH
        tl.store(record + column, values.to(Table.dtype.element_ty), mask=column < WIDTH)
    r_col = tl.arange(0, ROPE_BLOCK)
    r_mask = r_col < ROPE_ELEMS
    h = r_col // ROPE_DIM
    d = r_col % ROPE_DIM
    r_val = tl.load(RopeSrc + row * src_row_stride + h * src_head_stride + d, mask=r_mask, other=0.)
    tl.store(RopeDst + row * dst_row_stride + h * dst_head_stride + d, r_val, mask=r_mask)


def _launch(kernel, grid, args, **meta):
    from torch.fx.experimental.proxy_tensor import get_proxy_mode

    if torch.compiler.is_compiling() or get_proxy_mode() is not None:
        torch.library.wrap_triton(kernel)[grid](*args, **meta)
    else:
        kernel[grid](*args, **meta)


_PULL_TOKENS = 16


def pull_context(addresses, table, window, slab, shards):
    """Copy every rank's records of the positions in `window`, a [begin, end) int64 pair no wider than the slab,
    into the slab [rows, 144] int32 words from its first row."""
    rows = slab.shape[0]
    max_ctas = shards.world * (96 if shards.world <= 3 else 64)
    grid_ctas = min(max_ctas, max(shards.world, triton.cdiv(rows, _PULL_TOKENS)))
    grid_ctas = max(shards.world, (grid_ctas // shards.world) * shards.world)
    _launch(_pull_context, (grid_ctas,), (addresses, table, window, slab, table.shape[0]),
            WORLD=shards.world, PAGE=PAGE_TOKENS, WARP_TOKENS=_PULL_TOKENS, WORDS=RECORD_BYTES // 4,
            num_warps=4)


@triton.jit
def _pull_index_context(Addresses, Table, End, Destination, columns, max_records,
                        WORLD: tl.constexpr, PAGE: tl.constexpr, WARP_TOKENS: tl.constexpr):
    # Consecutive groups of 32 lanes read one key and its scale from the same peer. A CTA
    # carries several keys per warp to overlap independent peer reads across records.
    end = tl.load(End).to(tl.int64)
    limit = tl.minimum(end, max_records.to(tl.int64))
    if limit <= 0:
        return
    pid = tl.program_id(0).to(tl.int64)
    num_programs = tl.num_programs(0).to(tl.int64)
    owner = pid % WORLD
    worker = pid // WORLD
    workers_per_owner = tl.maximum(num_programs // WORLD, 1)
    source = tl.load(Addresses + owner).to(tl.pointer_type(tl.int32))
    tid = tl.arange(0, WARP_TOKENS * 32)
    warp_id = (tid // 32).to(tl.int64)
    lane = (tid % 32).to(tl.int64)
    base_k = worker * WARP_TOKENS
    step_k = workers_per_owner * WARP_TOKENS
    while owner + base_k * WORLD < limit:
        token = owner + (base_k + warp_id) * WORLD
        live = token < limit
        local = base_k + warp_id
        block = local // PAGE
        page = tl.load(Table + tl.minimum(block, columns - 1), mask=live, other=-1).to(tl.int64)
        live &= (block < columns) & (page >= 0)
        index_page = page * 2 + (local % PAGE) // 64
        src = index_page * (64 * 33) + (local % 64) * 32
        dst = (token // 64) * (64 * 33) + (token % 64) * 32
        key_word = tl.load(source + src + lane, mask=live, other=0)
        tl.store(Destination + dst + lane, key_word, mask=live)
        scale_mask = live & (lane == 0)
        scale = tl.load(source + index_page * (64 * 33) + 64 * 32 + (local % 64), mask=scale_mask, other=0)
        tl.store(Destination + (token // 64) * (64 * 33) + 64 * 32 + (token % 64), scale, mask=scale_mask)
        base_k += step_k


def pull_index_context(addresses, table, end, destination, shards):
    """Copy committed index history into a contiguous, byte-identical planar index cache."""
    records = destination.shape[0] * 64
    max_ctas = shards.world * (96 if shards.world <= 3 else 64)
    grid_ctas = min(max_ctas, max(shards.world, triton.cdiv(records, 16)))
    grid_ctas = max(shards.world, (grid_ctas // shards.world) * shards.world)
    _launch(_pull_index_context, (grid_ctas,),
            (addresses, table, end, destination.view(torch.int32), table.numel(), records),
            WORLD=shards.world, PAGE=PAGE_TOKENS, WARP_TOKENS=_PULL_TOKENS, num_warps=4)


@triton.jit
def _compute_token_slots_kernel(Positions, Table, OwnerPtr, SlotsOut, table_row_stride, table_col_stride,
                                rows, WIDTH: tl.constexpr, WORLD: tl.constexpr, PAGE: tl.constexpr,
                                TENSOR_OWNER: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < rows
    owner = tl.load(OwnerPtr).to(tl.int64) if TENSOR_OWNER else tl.zeros((), dtype=tl.int64)
    pos = tl.load(Positions + offs, mask=mask, other=-1).to(tl.int64)
    clamped = tl.maximum(pos, 0)
    local = clamped // WORLD
    col = tl.minimum(local // PAGE, WIDTH - 1)
    page = tl.load(Table + offs * table_row_stride + col * table_col_stride, mask=mask, other=-1).to(tl.int64)
    rem = pos - (pos // WORLD) * WORLD
    live = mask & (pos >= 0) & (rem == owner) & (page >= 0)
    slot = tl.where(live, page * PAGE + (local % PAGE), -1)
    tl.store(SlotsOut + offs, slot, mask=mask)


def compute_token_slots(positions, table, shards, out):
    """Compute shards.token_slots(positions, table) into `out` [rows] int64 in one Triton launch."""
    rows = out.shape[0]
    owner = shards.owner
    tensor_owner = isinstance(owner, torch.Tensor)
    block = 256
    _launch(_compute_token_slots_kernel, (triton.cdiv(rows, block),),
            (positions, table, owner if tensor_owner else positions, out,
             table.stride(0), table.stride(1), rows),
            WIDTH=table.shape[1], WORLD=shards.world, PAGE=PAGE_TOKENS,
            TENSOR_OWNER=tensor_owner, BLOCK=block, num_warps=4)
    return out


def write_records(latent, indices, table, *, rope_src=None, rope_dst=None):
    """Write each token's BF16 record [tokens, 576], saturated to E4M3 as vLLM's FP8 cache stores it, at its
    slot of `table`: a row of [rows, 576], or page * records + record of [pages, records, 576] with any page
    stride, such as rings in continuation rows; negative indices skip their tokens."""
    pages = table if table.ndim == 3 else table[:, None]
    if pages.shape[2] != RECORD_BYTES or pages.stride(2) != 1 or pages.shape[1] > 1 and pages.stride(1) != RECORD_BYTES:
        raise ValueError("record tables hold contiguous 576-byte records")
    if rope_src is not None and rope_dst is not None:
        heads, rope_dim = rope_src.shape[1], rope_src.shape[2]
        rope_elems = heads * rope_dim
        if rope_elems <= 2048 and rope_src.stride(2) == 1 and rope_dst.stride(2) == 1:
            _launch(_write_records_and_rope, (latent.shape[0],),
                    (latent, indices, pages, rope_src, rope_dst,
                     latent.stride(0), pages.stride(0),
                     rope_src.stride(0), rope_src.stride(1),
                     rope_dst.stride(0), rope_dst.stride(1)),
                    WIDTH=RECORD_BYTES, RECORDS=pages.shape[1], BLOCK=triton.next_power_of_2(RECORD_BYTES),
                    ROPE_ELEMS=rope_elems, ROPE_DIM=rope_dim,
                    ROPE_BLOCK=max(64, triton.next_power_of_2(rope_elems)), num_warps=4)
            return
        rope_dst.copy_(rope_src)
    _launch(_write_records, (latent.shape[0],), (latent, indices, pages, latent.stride(0), pages.stride(0)),
            WIDTH=RECORD_BYTES, RECORDS=pages.shape[1], BLOCK=triton.next_power_of_2(RECORD_BYTES), num_warps=4)


@dataclass(frozen=True)
class ContextParallel:
    """Shared context placement and head/LSE exchanges for latent attention.

    Peer page addresses are {layer: [world] int64}. Dense prefill uses a bounded
    E4M3 context slab [window + chunk, 576]. Gathered sparse prefill instead uses
    full-context latent/index slabs and exchanges final selected positions;
    decode and verification retain context-sharded candidates and head/LSE exchange.

    `constants` holds immutable tensors that the layers and graphs of one rank share,
    keyed by role and geometry. The context owns them because package export declares
    every tensor reachable from a decoder buffer dictionary disposable, and a native
    process restores disposable storage zero-filled.
    """

    shards: ContextShards
    heads: object
    coordinator: object
    peers: dict
    slab: torch.Tensor
    window: int = CONTEXT_WINDOW
    candidates: object = None
    prefill_layout: str = "dcp"
    index_peers: dict | None = None
    index_slab: torch.Tensor | None = None
    selections: object = None
    paired_queries: object = None
    index_exchange: object = None
    tp_shards: ContextShards | None = None
    pcp_packets: object = None
    prefill_selections: object = None
    dcp_group: object = None
    constants: dict = field(default_factory=dict, compare=False, repr=False)


# Measured on the nine-GPU RTX PRO 6000 TP9 topology; every geometry matched 512x8 bitwise.
# Rows 1 to 6 and 16 come from one sweep of the quad transport on 2026-11-11 (21 samples of
# 24-call graphs per geometry, a change kept from 2% of the previous entry's time, not repeated;
# optimization-team/lead/evidence/M-20261111-22/bench/lse-quad-sweep.json in the candidate tree).
# The other rows did not regress in two interleaved 50-sample runs of the push transport on
# 2026-11-09 (validation/lse-geometry-summary-20261109.json). Rows 21 to 32 share one geometry.
_LSE_GEOMETRY_BY_ROWS = {
    1: (128, 32),
    2: (128, 16),
    3: (128, 32),
    4: (256, 8),
    5: (256, 8),
    6: (384, 8),
    7: (384, 16),
    9: (384, 16),
    10: (128, 32),
    11: (384, 16),
    12: (256, 32),
    13: (384, 32),
    14: (384, 32),
    15: (384, 16),
    16: (256, 32),
    17: (384, 16),
    18: (512, 16),
    19: (512, 16),
    20: (512, 16),
}


_LSE_GEOMETRY_DCP3_BY_ROWS = {
    1: (128, 4),
    2: (128, 8),
    3: (128, 16),
    4: (128, 8),
    5: (128, 32),
    6: (128, 32),
    8: (128, 16),
    12: (128, 16),
    16: (128, 16),
    20: (128, 8),
}


def lse_geometry(rows, world):
    """Return the measured TP9 DCP LSE reduce-scatter launcher geometry."""
    if world == 3:
        if 21 <= rows <= 32:
            return 256, 32
        return _LSE_GEOMETRY_DCP3_BY_ROWS.get(rows, (256, 16))
    if world != 9:
        return 512, 8
    if 21 <= rows <= 32:
        return 384, 32
    return _LSE_GEOMETRY_BY_ROWS.get(rows, (512, 8))
