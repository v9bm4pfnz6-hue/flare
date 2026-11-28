# SPDX-License-Identifier: Apache-2.0

"""A rank's share of a top-k over every rank's candidates, taken from the gathered scores alone."""
from dataclasses import dataclass

import torch
import triton
import triton.language as tl
from b12x._lib.compile_plan import attach_programs, compile_only_launches, launch_triton, load_programs
from b12x._lib.compile_pool import CompileJob
from b12x._lib.program_cache import program_cache
from b12x.attention.dsa_indexer.tiled_topk import run_row_topk
from b12x.preparation import PreparedCall
from b12x.preparation.types import plan_from_handle, require_prepared

from ignition.preparation.scratch import planned_scratch, prime_owners
from ignition.preparation.tuning import benchmark_resource, declare, register_finalizer
from .native_operator import native_contract, native_plan


@triton.jit
def _select_intra_rank_ties(equal, index, col, total, places, K: tl.constexpr):
    """Break cutoff score ties within this rank by smallest local index.

    When more than `places` local candidates tie at the global cutoff, pick the
    `places` candidates with smallest `index`, making selection invariant to
    upstream indexer CTA/slot arrival order (zero sort overhead otherwise).
    """
    eq_count = tl.sum(equal.to(tl.int32), 0)
    if (total > K) & (places > 0) & (eq_count > places):
        tie_sorted = tl.sort(tl.where(equal, index, 2147483647), descending=False)
        tie_cutoff = tl.max(tl.where(col < places, tie_sorted, -1), 0)
        lt_tie = equal & (index < tie_cutoff)
        eq_tie = equal & (index == tie_cutoff)
        tie_rem = places - tl.sum(lt_tie.to(tl.int32), 0)
        chosen_tie = lt_tie | (eq_tie & (tl.cumsum(eq_tie.to(tl.int32), 0) <= tie_rem))
    else:
        chosen_tie = equal & (places > 0)
    return chosen_tie


@triton.jit
def _select_share(TopValues, Keys, Indices, Scores, Rank, Output, row_stride,
                  K: tl.constexpr, WORLD: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    mask = col < K
    rank = tl.load(Rank).to(tl.int32)
    top = tl.load(TopValues + row*K + col, mask=mask, other=float("inf"))
    cutoff = tl.min(top, 0)
    total = 0
    greater = 0
    earlier = 0
    for peer in tl.static_range(WORLD):
        value = tl.load(Keys + (row*WORLD + peer)*K + col, mask=mask, other=-float("inf"))
        total += tl.sum((value > -float("inf")).to(tl.int32), 0)
        greater += tl.sum((value > cutoff).to(tl.int32), 0)
        earlier += tl.sum((value == cutoff).to(tl.int32), 0) * (rank > peer).to(tl.int32)
    index = tl.load(Indices + row*row_stride + col, mask=mask, other=-1)
    score = tl.load(Scores + row*row_stride + col, mask=mask, other=-float("inf"))
    valid = mask & (index >= 0) & (score > -float("inf"))
    equal = valid & (score == cutoff)
    places = K - greater - earlier
    chosen_tie = _select_intra_rank_ties(equal, index, col, total, places, K)
    chosen = valid & ((total <= K) | (score > cutoff) | chosen_tie)
    tl.store(Output + row*K + col, tl.where(chosen, index*WORLD + rank, -1), mask=mask)


@triton.jit
def _score_to_u32(v):
    b = tl.where(v == 0.0, 0.0, v).to(tl.uint32, bitcast=True)
    neg = (b & tl.full([], 0x80000000, tl.uint32)) != 0
    return tl.where(neg, b ^ tl.full([], 0xFFFFFFFF, tl.uint32), b ^ tl.full([], 0x80000000, tl.uint32))


@triton.jit
def _u32_to_score(u):
    pos = (u & tl.full([], 0x80000000, tl.uint32)) != 0
    b = tl.where(pos, u ^ tl.full([], 0x80000000, tl.uint32), u ^ tl.full([], 0xFFFFFFFF, tl.uint32))
    return b.to(tl.float32, bitcast=True)


@triton.jit
def _fused_select_share_and_records(Keys, Indices, Scores, Rank, Positions, Pages, Output, Counts,
                                    row_stride, position_stride, page_row_stride, page_col_stride,
                                    K: tl.constexpr, COLUMNS: tl.constexpr, WORLD: tl.constexpr,
                                    PAGE: tl.constexpr, BLOCK: tl.constexpr):
    # Single-launch DCP candidate share + record mapping for WORLD == 3: keeps all 3 peers in registers,
    # skips cutoff selection completely when total <= K, and uses 4-pass 8-bit tl.histogram radix selection
    # when total > K (eliminating DSATiledTopkKernel at every context length).
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, BLOCK)
    mask = col < K
    rank = tl.load(Rank).to(tl.int32)
    base = Keys + (row * WORLD) * K
    v0 = tl.load(base + 0 * K + col, mask=mask, other=-float("inf"))
    v1 = tl.load(base + 1 * K + col, mask=mask, other=-float("inf"))
    v2 = tl.load(base + 2 * K + col, mask=mask, other=-float("inf"))
    n_inf = -float("inf")
    total = (tl.sum((v0 > n_inf).to(tl.int32), 0)
             + tl.sum((v1 > n_inf).to(tl.int32), 0)
             + tl.sum((v2 > n_inf).to(tl.int32), 0))
    cutoff = tl.full((), -float("inf"), tl.float32)
    greater = tl.full((), 0, tl.int32)
    earlier = tl.full((), 0, tl.int32)
    if total > K:
        u0 = _score_to_u32(v0)
        u1 = _score_to_u32(v1)
        u2 = _score_to_u32(v2)
        prefix = tl.full((), 0, tl.uint32)
        rem_k = tl.full((), K, tl.int32)
        bins = tl.arange(0, 256)
        for shift in tl.static_range(24, -1, -8):
            if shift < 24:
                p_shift = shift + 8
                p_val = prefix >> p_shift
                m0 = mask & ((u0 >> p_shift) == p_val)
                m1 = mask & ((u1 >> p_shift) == p_val)
                m2 = mask & ((u2 >> p_shift) == p_val)
            else:
                m0 = mask
                m1 = mask
                m2 = mask
            b0 = ((u0 >> shift) & 255).to(tl.int32)
            b1 = ((u1 >> shift) & 255).to(tl.int32)
            b2 = ((u2 >> shift) & 255).to(tl.int32)
            h = tl.histogram(b0, 256, mask=m0) + tl.histogram(b1, 256, mask=m1) + tl.histogram(b2, 256, mask=m2)
            tot = tl.sum(h, 0)
            ge = tot - (tl.cumsum(h, 0) - h)
            chosen_bin = tl.max(tl.where(ge >= rem_k, bins, 0), 0)
            gt_chosen = tl.sum(tl.where(bins > chosen_bin, h, 0), 0)
            rem_k = rem_k - gt_chosen
            prefix = prefix | (chosen_bin.to(tl.uint32) << shift)
        cutoff = _u32_to_score(prefix)
        greater = (tl.sum((v0 > cutoff).to(tl.int32), 0)
                   + tl.sum((v1 > cutoff).to(tl.int32), 0)
                   + tl.sum((v2 > cutoff).to(tl.int32), 0))
        earlier = (tl.sum((v0 == cutoff).to(tl.int32), 0) * (rank > 0).to(tl.int32)
                   + tl.sum((v1 == cutoff).to(tl.int32), 0) * (rank > 1).to(tl.int32)
                   + tl.sum((v2 == cutoff).to(tl.int32), 0) * (rank > 2).to(tl.int32))
    index = tl.load(Indices + row * row_stride + col, mask=mask, other=-1)
    score = tl.load(Scores + row * row_stride + col, mask=mask, other=-float("inf"))
    valid = mask & (index >= 0) & (score > n_inf)
    equal = valid & (score == cutoff)
    places = K - greater - earlier
    chosen_tie = _select_intra_rank_ties(equal, index, col, total, places, K)
    chosen = valid & ((total <= K) | (score > cutoff) | chosen_tie)
    position = tl.load(Positions + row * position_stride)
    logical = index.to(tl.int64) * WORLD + rank.to(tl.int64)
    live = chosen & (logical >= 0) & (logical <= position)
    count = tl.sum(live.to(tl.int32), 0)
    local = tl.sort(tl.where(live, index, 2147483647), descending=False).to(tl.int64)
    page_col = tl.minimum(local // PAGE, COLUMNS - 1)
    page = tl.load(Pages + row * page_row_stride + page_col * page_col_stride,
                   mask=mask & (col < count), other=-1).to(tl.int64)
    physical = tl.where((col < count) & (page >= 0), page * PAGE + local % PAGE, -1)
    tl.store(Output + row * K + col, physical.to(tl.int32), mask=mask)
    tl.store(Counts + row, count)


@triton.jit
def _select_share_and_records(TopValues, Keys, Indices, Scores, Rank, Positions, Pages, Output, Counts,
                              row_stride, position_stride, page_row_stride, page_col_stride,
                              K: tl.constexpr, COLUMNS: tl.constexpr, WORLD: tl.constexpr,
                              PAGE: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    mask = col < K
    rank = tl.load(Rank).to(tl.int32)
    top = tl.load(TopValues + row*K + col, mask=mask, other=float("inf"))
    cutoff = tl.min(top, 0)
    total = 0
    greater = 0
    earlier = 0
    for peer in tl.static_range(WORLD):
        value = tl.load(Keys + (row*WORLD + peer)*K + col, mask=mask, other=-float("inf"))
        total += tl.sum((value > -float("inf")).to(tl.int32), 0)
        greater += tl.sum((value > cutoff).to(tl.int32), 0)
        earlier += tl.sum((value == cutoff).to(tl.int32), 0) * (rank > peer).to(tl.int32)
    index = tl.load(Indices + row*row_stride + col, mask=mask, other=-1)
    score = tl.load(Scores + row*row_stride + col, mask=mask, other=-float("inf"))
    valid = mask & (index >= 0) & (score > -float("inf"))
    equal = valid & (score == cutoff)
    places = K - greater - earlier
    chosen_tie = _select_intra_rank_ties(equal, index, col, total, places, K)
    chosen = valid & ((total <= K) | (score > cutoff) | chosen_tie)
    position = tl.load(Positions + row*position_stride)
    logical = index.to(tl.int64) * WORLD + rank.to(tl.int64)
    live = chosen & (logical >= 0) & (logical <= position)
    count = tl.sum(live.to(tl.int32), 0)
    local = tl.sort(tl.where(live, index, 2147483647), descending=False).to(tl.int64)
    page_col = tl.minimum(local // PAGE, COLUMNS - 1)
    page = tl.load(Pages + row*page_row_stride + page_col*page_col_stride,
                   mask=mask & (col < count), other=-1).to(tl.int64)
    physical = tl.where((col < count) & (page >= 0), page * PAGE + local % PAGE, -1)
    tl.store(Output + row*K + col, physical.to(tl.int32), mask=mask)
    tl.store(Counts + row, count)


@dataclass(frozen=True)
class Query:
    rows: int
    world: int
    topk: int

    @property
    def width(self):
        return self.world*self.topk

    @property
    def scratch_bytes(self):
        return 2*self.rows*self.topk*4


CONTRACT = native_contract(component_id="flare.candidate_share", query_type=Query,
                           tactics=lambda q: (0,), semantic_version=2)


def _buffers(scratch, query):
    count = query.rows*query.topk
    return (scratch.view(torch.int32)[:count].view(query.rows, query.topk),
            scratch.view(torch.float32)[count:2*count].view(query.rows, query.topk))


@program_cache(scope="preparation")
def compile_share(payload, ordinal):
    q = Query(**dict(payload))
    gathered = torch.empty((q.rows, q.width), dtype=torch.float32, device="meta")
    lengths = torch.empty((q.rows,), dtype=torch.int32, device="meta")
    indices = torch.empty((q.rows, q.topk), dtype=torch.int32, device="meta")
    scores = torch.empty((q.rows, q.topk), dtype=torch.float32, device="meta")
    rank = torch.empty((1,), dtype=torch.int64, device="meta")
    output = torch.empty((q.rows, q.topk), dtype=torch.int32, device="meta")
    order, top_values = _buffers(torch.empty(q.scratch_bytes, dtype=torch.uint8, device="meta"), q)
    with torch.cuda.device(ordinal), compile_only_launches():
        topk = {}
        run_row_topk(row_logits=gathered, lengths=lengths, topk=q.topk, output_values=top_values,
                     output_indices=order, write_values=True, launcher_sink=topk)
        select = launch_triton(_select_share, (q.rows, 1, 1), top_values, gathered, indices, scores, rank, output,
                               q.topk, q.topk, q.world, triton.next_power_of_2(q.topk), num_warps=4)
    return dict(topk=topk, select=select)


@dataclass(frozen=True)
class State:
    query: Query
    programs: dict

    def run(self, gathered, lengths, indices, scores, rank, output, scratch):
        q, p = self.query, self.programs
        order, top_values = _buffers(scratch, q)
        run_row_topk(row_logits=gathered, lengths=lengths, topk=q.topk, output_values=top_values,
                     output_indices=order, write_values=True, launcher=p["topk"])
        p["select"][(q.rows, 1, 1)](top_values, gathered, indices, scores, rank, output, indices.stride(0),
                                    q.topk, q.world, triton.next_power_of_2(q.topk))

    def run_records(self, gathered, lengths, indices, scores, rank, positions, pages, page_size, output, counts, scratch):
        q, p = self.query, self.programs
        if q.world == 3 and gathered.device.type == "cuda":
            torch.library.wrap_triton(_fused_select_share_and_records)[(q.rows,)](
                gathered, indices, scores, rank, positions, pages, output, counts,
                indices.stride(0), positions.stride(0), pages.stride(0), pages.stride(1),
                q.topk, pages.shape[1], q.world, page_size, triton.next_power_of_2(q.topk), num_warps=8)
            return
        order, top_values = _buffers(scratch, q)
        run_row_topk(row_logits=gathered, lengths=lengths, topk=q.topk, output_values=top_values,
                     output_indices=order, write_values=True, launcher=p["topk"])
        torch.library.wrap_triton(_select_share_and_records)[(q.rows,)](
            top_values, gathered, indices, scores, rank, positions, pages, output, counts,
            indices.stride(0), positions.stride(0), pages.stride(0), pages.stride(1),
            q.topk, pages.shape[1], q.world, page_size, triton.next_power_of_2(q.topk), num_warps=8)


@torch.library.custom_op("flare::select_candidate_share", mutates_args=("output", "scratch"))
def _execute(gathered: torch.Tensor, lengths: torch.Tensor, indices: torch.Tensor, scores: torch.Tensor,
             rank: torch.Tensor, output: torch.Tensor, scratch: torch.Tensor, handle: int) -> None:
    plan = plan_from_handle(handle)
    require_prepared(plan, plan.component_id, gathered.device).run(
        gathered, lengths, indices, scores, rank, output, scratch)


@_execute.register_fake
def _fake(gathered, lengths, indices, scores, rank, output, scratch, handle):
    pass


@torch.library.custom_op("flare::select_candidate_share_records", mutates_args=("output", "counts", "scratch"))
def _execute_records(gathered: torch.Tensor, lengths: torch.Tensor, indices: torch.Tensor, scores: torch.Tensor,
                     rank: torch.Tensor, positions: torch.Tensor, pages: torch.Tensor, page_size: int,
                     output: torch.Tensor, counts: torch.Tensor, scratch: torch.Tensor, handle: int) -> None:
    plan = plan_from_handle(handle)
    require_prepared(plan, plan.component_id, gathered.device).run_records(
        gathered, lengths, indices, scores, rank, positions, pages, page_size, output, counts, scratch)


@_execute_records.register_fake
def _fake_records(gathered, lengths, indices, scores, rank, positions, pages, page_size, output, counts, scratch, handle):
    pass


class PreparedCandidateShare:
    """This rank's candidates among the top-k of every rank's candidates."""

    def __init__(self, gathered, indices, scores, rank, output, *, world, session, workspace, name):
        if (indices.ndim != 2 or indices.dtype != torch.int32 or scores.shape != indices.shape
                or scores.dtype != torch.float32 or indices.stride() != scores.stride() or indices.stride(1) != 1
                or indices.shape[1] not in (512, 1024, 2048) or world < 2
                or gathered.shape != (indices.shape[0], world*indices.shape[1]) or gathered.dtype != torch.float32
                or not gathered.is_contiguous() or output.shape != indices.shape or output.dtype != torch.int32
                or not output.is_contiguous() or rank.shape != (1,) or rank.dtype != torch.int64
                or any(value.device != gathered.device for value in (indices, scores, rank, output))):
            raise ValueError("a candidate share requires the FP32 scores of every rank's slots, this rank's int32 "
                             "positions and FP32 scores, its int64 rank and an int32 output of the same slots")
        self.gathered, self.indices, self.scores, self.rank, self.output = gathered, indices, scores, rank, output
        q = Query(indices.shape[0], world, indices.shape[1])
        self.lengths = lengths = torch.full((q.rows,), q.width, dtype=torch.int32, device=gathered.device)
        payload = CONTRACT.encode_query(q)

        def materialize(tactic):
            programs = compile_share(payload, gathered.device.index)
            load_programs(programs)
            return attach_programs(State(q, programs), *programs["topk"].values(), programs["select"])

        self.plan = native_plan(contract=CONTRACT, query=q, device=gathered.device,
            scratch_bytes=lambda tactic: q.scratch_bytes, materialize=materialize,
            compile_jobs=lambda tactic, device: (CompileJob.create(
                "ignition.components.candidate_share:compile_share", payload, device.ordinal),))

        def call(state):
            def inputs():
                keys = torch.empty_like(gathered).normal_()
                own = torch.arange(q.topk, dtype=torch.int32, device=gathered.device).repeat(q.rows, 1)
                return keys, own, keys[:, :q.topk].clone(), torch.zeros_like(rank), torch.empty_like(output)
            keys, own, values, first, target = benchmark_resource(session, ("candidate_share", name), inputs)
            scratch = planned_scratch(self.plan.scratch_specs(), workspace)
            return PreparedCall(run=lambda: state.run(keys, lengths, own, values, first, target, scratch),
                                output=target,
                                owners=prime_owners(workspace, scratch, keys, lengths, own, values, first, target))

        def prepare(state):
            scratch = planned_scratch(self.plan.scratch_specs(), workspace)
            return PreparedCall(run=lambda: state.run(gathered, lengths, indices, scores, rank, output, scratch),
                                owners=prime_owners(workspace, scratch, gathered, lengths, indices, scores, rank,
                                                    output))

        declare(session, (self.plan.request(name=name, prepare_call=prepare, benchmark_call=call),))
        register_finalizer(session, lambda: self._bind(workspace), workspace=workspace)

    def _bind(self, workspace):
        self.scratch = planned_scratch(self.plan.scratch_specs(), workspace)

    def map_records(self, positions, pages, *, page_size: int, output: torch.Tensor, counts: torch.Tensor):
        _execute_records(self.gathered, self.lengths, self.indices, self.scores, self.rank,
                         positions, pages, int(page_size), output, counts, self.scratch, self.plan.handle)
        return output, counts

    def __call__(self):
        _execute(self.gathered, self.lengths, self.indices, self.scores, self.rank, self.output, self.scratch,
                 self.plan.handle)
        return self.output
