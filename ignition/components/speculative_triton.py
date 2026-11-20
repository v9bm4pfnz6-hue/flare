# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Fused single-launch Triton kernels for paged-batch metadata, block verification, and speculative state commit."""

import torch
import triton
import triton.language as tl
# Pure Triton math (no libdevice) so both SM120 PTX and TRITON_INTERPRET=1 execute identically.

_BV_BLOCK = 4096


# ---------------------------------------------------------------------------
# D2: Metadata.set, PreparedBatch.validate (decode), PreparedBatch.begin (decode),
#     DeltaMetadata preparation, and draft RNG commit
# ---------------------------------------------------------------------------


@triton.jit
def _metadata_set_kernel(
    StartsIn, LengthsIn, StateRowsIn, TokensIn, LiveRowsIn,
    QueryStartLoc, LengthsOut, StartsOut, StateRowsOut, LiveCounts,
    RequestsOut, PositionsOut, TokenIdsOut, SampleIndicesOut,
    ROWS: tl.constexpr, TOKENS: tl.constexpr, WIDTH: tl.constexpr, SAMPLES_PER_ROW: tl.constexpr,
):
    if tl.program_id(0) != 0:
        return
    tl.store(QueryStartLoc, 0)
    running = tl.full((), 0, tl.int32)
    for r in tl.static_range(ROWS):
        ln = tl.load(LengthsIn + r).to(tl.int32)
        st = tl.load(StartsIn + r).to(tl.int64)
        sr = tl.load(StateRowsIn + r).to(tl.int64)
        running = running + ln
        tl.store(QueryStartLoc + (r + 1), running)
        tl.store(LengthsOut + r, ln)
        tl.store(StartsOut + r, st)
        tl.store(StateRowsOut + r, tl.where(ln > 0, sr, tl.full((), 0, tl.int64)))
        beg = (running - ln).to(tl.int64)
        for c in tl.static_range(SAMPLES_PER_ROW):
            sidx = beg + c
            sidx = tl.minimum(tl.maximum(sidx, tl.full((), 0, tl.int64)), tl.full((), TOKENS - 1, tl.int64))
            tl.store(SampleIndicesOut + r * SAMPLES_PER_ROW + c, sidx)
    total = running
    tl.store(LiveCounts, total)
    lr = tl.load(LiveRowsIn).to(tl.int32)
    lr = tl.minimum(tl.maximum(lr, 0), ROWS)
    tl.store(LiveCounts + 1, lr)
    max_tok_idx = ROWS * WIDTH - 1
    for t in tl.static_range(TOKENS):
        req = tl.full((), 0, tl.int64)
        for r in tl.static_range(ROWS):
            end_r = tl.load(QueryStartLoc + (r + 1)).to(tl.int64)
            req = req + (t >= end_r).to(tl.int64)
        req = tl.minimum(req, tl.full((), ROWS - 1, tl.int64))
        beg_r = tl.load(QueryStartLoc + req).to(tl.int64)
        col = t - beg_r
        live = t < total.to(tl.int64)
        st_r = tl.load(StartsIn + req).to(tl.int64)
        tl.store(RequestsOut + t, req)
        tl.store(PositionsOut + t, tl.where(live, st_r + col, tl.full((), -1, tl.int64)))
        tidx = tl.minimum(tl.maximum(req * WIDTH + col, tl.full((), 0, tl.int64)), tl.full((), max_tok_idx, tl.int64))
        tok = tl.load(TokensIn + tidx).to(tl.int64)
        tl.store(TokenIdsOut + t, tl.where(live, tok, tl.full((), 0, tl.int64)))


@triton.jit
def _copy_token_page_table_kernel(PagesIn, Requests, TokenPagesOut, in_stride, out_stride, BLOCKS: tl.constexpr,
                                  BLOCK_B: tl.constexpr):
    tok = tl.program_id(0).to(tl.int64)
    blk_tile = tl.program_id(1).to(tl.int64)
    offs = blk_tile * BLOCK_B + tl.arange(0, BLOCK_B)
    valid = offs < BLOCKS
    req = tl.load(Requests + tok).to(tl.int64)
    val = tl.load(PagesIn + req * in_stride + offs, mask=valid, other=-1)
    tl.store(TokenPagesOut + tok * out_stride + offs, val, mask=valid)


@triton.jit
def _validate_decode_batch_kernel(
    RowSlotIds, RowGenerations, LiveRows, QueryLengths, PageTables, RequestStateRows,
    ReqGeneration, ReqConsumed, ReqStatus, ReqPending, MemoryCapacity,
    PresentOut, ValInputOut,
    pt_stride, sr_stride, consumed_stride,
    ROWS: tl.constexpr, CAP: tl.constexpr, BLOCKS: tl.constexpr, PAGE_TOKENS: tl.constexpr,
    VERIF_WIDTH: tl.constexpr, TARGET_TOKEN_CAP: tl.constexpr,
    VOCAB: tl.constexpr, RUNNING: tl.constexpr, BLOCK_B: tl.constexpr,
):
    if tl.program_id(0) != 0:
        return
    live_rows = tl.load(LiveRows).to(tl.int64)
    max_states = tl.load(MemoryCapacity).to(tl.int64)
    max_pages = tl.load(MemoryCapacity + 1).to(tl.int64)
    # Pass 1: compute offered_sum over resident RUNNING rows.
    offered_sum = tl.full((), 0, tl.int64)
    for r in tl.static_range(ROWS):
        sl = tl.load(RowSlotIds + r).to(tl.int64)
        safe = tl.minimum(tl.maximum(sl, 0), CAP - 1)
        res = (r < live_rows) & (sl >= 0) & (sl < CAP) & (tl.load(RowGenerations + r) == tl.load(ReqGeneration + safe))
        ln = tl.load(QueryLengths + r).to(tl.int64) if VERIF_WIDTH > 1 else tl.full((), 1, tl.int64)
        is_run = tl.load(ReqStatus + safe) == RUNNING
        offered_sum = offered_sum + tl.where(res & is_run, ln, 0)
    # Pass 2: clear outputs for 0..CAP-1
    for s in tl.static_range(CAP):
        tl.store(PresentOut + s, False)
        tl.store(ValInputOut + s, tl.full((), 0.0, tl.float32).to(tl.bfloat16))
        tl.store(ValInputOut + CAP + s, tl.full((), 0.0, tl.float32).to(tl.bfloat16))
    # Pass 3: evaluate each row and OR into slot present/bad flags.
    max_pos = BLOCKS * PAGE_TOKENS
    for r in tl.static_range(ROWS):
        sl = tl.load(RowSlotIds + r).to(tl.int64)
        safe = tl.minimum(tl.maximum(sl, 0), CAP - 1)
        res = (r < live_rows) & (sl >= 0) & (sl < CAP) & (tl.load(RowGenerations + r) == tl.load(ReqGeneration + safe))
        is_run = tl.load(ReqStatus + safe) == RUNNING
        pres = res & is_run
        if pres:
            # Check duplicate among resident rows
            dup_cnt = tl.full((), 0, tl.int32)
            for r2 in tl.static_range(ROWS):
                sl2 = tl.load(RowSlotIds + r2).to(tl.int64)
                safe2 = tl.minimum(tl.maximum(sl2, 0), CAP - 1)
                res2 = (r2 < live_rows) & (sl2 >= 0) & (sl2 < CAP) & (tl.load(RowGenerations + r2) == tl.load(ReqGeneration + safe2))
                dup_cnt = dup_cnt + (res2 & (sl2 == sl)).to(tl.int32)
            ln = tl.load(QueryLengths + r).to(tl.int64) if VERIF_WIDTH > 1 else tl.full((), 1, tl.int64)
            pos = tl.load(ReqConsumed + safe * consumed_stride).to(tl.int64)
            end = pos + ln
            st_row = tl.load(RequestStateRows + safe * sr_stride).to(tl.int64)
            pend = tl.load(ReqPending + safe).to(tl.int64)
            valid = (
                (dup_cnt <= 1)
                & (live_rows <= ROWS)
                & (ln > 0)
                & (ln <= VERIF_WIDTH)
                & (offered_sum <= TARGET_TOKEN_CAP)
                & (pos >= 0)
                & (end <= max_pos)
                & (st_row > 0)
                & (st_row < max_states)
                & (pend >= 0)
                & (pend < VOCAB)
            )
            # Check required page table entries in vectorized tiles
            need_pages = (end + PAGE_TOKENS - 1) // PAGE_TOKENS
            need_pages = tl.minimum(tl.maximum(need_pages, 0), BLOCKS)
            base_pt = PageTables + safe * pt_stride
            b = 0
            while b < need_pages:
                offs = b + tl.arange(0, BLOCK_B)
                chk = offs < need_pages
                pg = tl.load(base_pt + offs, mask=chk, other=0)
                bad_pg = chk & ((pg < 0) | (pg >= max_pages))
                if tl.sum(bad_pg.to(tl.int32), 0) > 0:
                    valid = False
                b += BLOCK_B
            tl.store(PresentOut + safe, True)
            tl.store(ValInputOut + CAP + safe, tl.full((), 1.0, tl.float32).to(tl.bfloat16))
            if not valid:
                tl.store(ValInputOut + safe, tl.full((), 1.0, tl.float32).to(tl.bfloat16))


@triton.jit
def _begin_apply_errors_kernel(Present, Totals, ReqStatus, ReqError, CAP: tl.constexpr, WORLD: tl.constexpr,
                               ERROR: tl.constexpr):
    if tl.program_id(0) != 0:
        return
    for s in tl.static_range(CAP):
        pres = tl.load(Present + s) != 0
        t_bad = tl.load(Totals + s).to(tl.float32)
        t_part = tl.load(Totals + CAP + s).to(tl.float32)
        bad = pres & ((t_bad > 0.0) | ((t_part > 0.0) & (t_part < float(WORLD))))
        if bad:
            tl.store(ReqStatus + s, ERROR)
            tl.store(ReqError + s, 32)


@triton.jit
def _begin_decode_metadata_kernel(
    Active, RowSlotIds, LiveRows, RequestStateRows, PositionsIn, PendingTokensIn,
    QueryStartLoc, LengthsOut, StartsOut, StateRowsOut, LiveCounts, SampleIndicesOut,
    RequestsOut, PositionsOut, TokenIdsOut,
    sr_stride, ROWS: tl.constexpr, TOKENS: tl.constexpr, CAP: tl.constexpr,
):
    if tl.program_id(0) != 0:
        return
    tl.store(QueryStartLoc, 0)
    running = tl.full((), 0, tl.int32)
    for r in tl.static_range(ROWS):
        act = tl.load(Active + r) != 0
        sl = tl.minimum(tl.maximum(tl.load(RowSlotIds + r).to(tl.int64), 0), CAP - 1)
        ln = tl.where(act, 1, 0)
        running = running + ln
        tl.store(QueryStartLoc + (r + 1), running)
        tl.store(LengthsOut + r, ln)
        tl.store(StartsOut + r, tl.load(PositionsIn + r).to(tl.int64))
        sr = tl.load(RequestStateRows + sl * sr_stride).to(tl.int64)
        tl.store(StateRowsOut + r, tl.where(act, sr, tl.full((), 0, tl.int64)))
        sidx = tl.maximum(running - 1, 0).to(tl.int64)
        tl.store(SampleIndicesOut + r, sidx)
    total = running
    tl.store(LiveCounts, total)
    lr = tl.minimum(tl.maximum(tl.load(LiveRows).to(tl.int32), 0), ROWS)
    tl.store(LiveCounts + 1, lr)
    for t in tl.static_range(TOKENS):
        req = tl.full((), 0, tl.int64)
        for r in tl.static_range(ROWS):
            end_r = tl.load(QueryStartLoc + (r + 1)).to(tl.int64)
            req = req + (t >= end_r).to(tl.int64)
        req = tl.minimum(req, tl.full((), ROWS - 1, tl.int64))
        beg_r = tl.load(QueryStartLoc + req).to(tl.int64)
        live = t < total.to(tl.int64)
        pos_r = tl.load(PositionsIn + req).to(tl.int64)
        tok_r = tl.load(PendingTokensIn + req).to(tl.int64)
        tl.store(RequestsOut + t, req)
        tl.store(PositionsOut + t, tl.where(live, pos_r + (t - beg_r), tl.full((), -1, tl.int64)))
        tl.store(TokenIdsOut + t, tl.where(live, tok_r, tl.full((), 0, tl.int64)))


@triton.jit
def _begin_copy_pages_kernel(Active, RowSlotIds, PageTablesIn, PageTableOut, TokenPageTableOut, Requests,
                             in_stride, out_stride, tok_stride,
                             ROWS: tl.constexpr, TOKENS: tl.constexpr, CAP: tl.constexpr,
                             BLOCKS: tl.constexpr, BLOCK_B: tl.constexpr, COPY_TOK: tl.constexpr):
    blk_tile = tl.program_id(0).to(tl.int64)
    offs = blk_tile * BLOCK_B + tl.arange(0, BLOCK_B)
    valid = offs < BLOCKS
    for r in tl.static_range(ROWS):
        act = tl.load(Active + r) != 0
        sl = tl.minimum(tl.maximum(tl.load(RowSlotIds + r).to(tl.int64), 0), CAP - 1)
        pg = tl.load(PageTablesIn + sl * in_stride + offs, mask=valid, other=-1)
        tl.store(PageTableOut + r * out_stride + offs, tl.where(act, pg, -1), mask=valid)
    if COPY_TOK:
        for t in tl.static_range(TOKENS):
            req = tl.load(Requests + t).to(tl.int64)
            act = tl.load(Active + req) != 0
            sl = tl.minimum(tl.maximum(tl.load(RowSlotIds + req).to(tl.int64), 0), CAP - 1)
            pg = tl.load(PageTablesIn + sl * in_stride + offs, mask=valid, other=-1)
            tl.store(TokenPageTableOut + t * tok_stride + offs, tl.where(act, pg, -1), mask=valid)


@triton.jit
def _prepare_delta_metadata_kernel(
    QueryStartLocIn, LengthsIn, StartsIn, StateRowsIn, LiveCountsIn,
    QueryStartLocOut, ConvSlotsOut, FreshOut, StateIndicesOut, InitStateOut, FinalStateOut,
    NumTokensOut, NumSeqsOut, si_stride, ROWS: tl.constexpr,
):
    if tl.program_id(0) != 0:
        return
    tl.store(QueryStartLocOut, tl.load(QueryStartLocIn))
    for r in tl.static_range(ROWS):
        tl.store(QueryStartLocOut + (r + 1), tl.load(QueryStartLocIn + (r + 1)))
        ln = tl.load(LengthsIn + r)
        st = tl.load(StartsIn + r)
        sr = tl.load(StateRowsIn + r)
        tl.store(ConvSlotsOut + r, tl.where(ln > 0, sr, -1))
        tl.store(FreshOut + r, st == 0)
        tl.store(StateIndicesOut + r * si_stride, sr)
        tl.store(InitStateOut + r, tl.where(st > 0, sr, 0))
        tl.store(FinalStateOut + r, sr)
    tl.store(NumTokensOut, tl.load(LiveCountsIn))
    tl.store(NumSeqsOut, tl.load(LiveCountsIn + 1))


@triton.jit
def _prepare_propose_inputs_kernel(
    RowSlotIds, QueryLengths, RequestStateRows, TokenStateActive, Allowed,
    ReqConsumed, ReqPending, ReqGeneration, ReqSeed, OwnerGen, OwnerOffset,
    ActiveOut, BeforeOut, LimitsOut, StatesOut, CandidatesOut, DraftInputsOut,
    BaseOffsetOut, SeedOut, DraftLengthsOut,
    sr_stride, cand_stride, din_stride, consumed_stride,
    ROWS: tl.constexpr, CAP: tl.constexpr, BLOCK_SIZE: tl.constexpr,
    HAS_ALLOWED: tl.constexpr, HAS_DRAFT: tl.constexpr, RNG_DOMAIN: tl.constexpr,
):
    if tl.program_id(0) != 0:
        return
    for r in tl.static_range(ROWS):
        sl = tl.load(RowSlotIds + r).to(tl.int64)
        safe = tl.minimum(tl.maximum(sl, 0), CAP - 1)
        act = tl.load(TokenStateActive + r) != 0
        if HAS_ALLOWED:
            act = act & (tl.load(Allowed + r) != 0)
        tl.store(ActiveOut + r, act)
        bef = tl.load(ReqConsumed + safe * consumed_stride).to(tl.int64)
        tl.store(BeforeOut + r, bef)
        ql = tl.load(QueryLengths + r).to(tl.int32)
        tl.store(LimitsOut + r, tl.where(act, ql, 0))
        sr = tl.load(RequestStateRows + safe * sr_stride).to(tl.int64)
        tl.store(StatesOut + r, sr)
        pend = tl.load(ReqPending + safe).to(tl.int64)
        tl.store(CandidatesOut + r * cand_stride, pend)
        same_gen = tl.load(OwnerGen + safe) == tl.load(ReqGeneration + safe)
        boff = tl.where(same_gen, tl.load(OwnerOffset + safe).to(tl.int64), tl.full((), 0, tl.int64))
        tl.store(BaseOffsetOut + r, boff)
        sd = tl.load(ReqSeed + safe).to(tl.int64) ^ tl.full((), RNG_DOMAIN, tl.int64)
        tl.store(SeedOut + r, sd)
        if HAS_DRAFT:
            tl.store(DraftInputsOut + r * din_stride, pend)
            tl.store(DraftLengthsOut + r, tl.where(act, BLOCK_SIZE, 0))


@triton.jit
def _commit_draft_rng_kernel(
    RowSlotIds, Active, BaseOffset, ReqGeneration, OwnerOffset, OwnerGen,
    ROWS: tl.constexpr, CAP: tl.constexpr, DRAFTS: tl.constexpr,
):
    if tl.program_id(0) != 0:
        return
    for s in tl.static_range(CAP):
        any_m = False
        base_sum = tl.full((), 0, tl.int64)
        for r in tl.static_range(ROWS):
            act = tl.load(Active + r) != 0
            sl = tl.load(RowSlotIds + r).to(tl.int64)
            m = act & (sl == s)
            any_m = any_m | m
            base_sum = base_sum + tl.where(m, tl.load(BaseOffset + r).to(tl.int64), tl.full((), 0, tl.int64))
        if any_m:
            tl.store(OwnerOffset + s, base_sum + 4 * DRAFTS)
            tl.store(OwnerGen + s, tl.load(ReqGeneration + s))


# ---------------------------------------------------------------------------
# D1: PreparedSpeculativeStateCommit fused single-launch kernel
# ---------------------------------------------------------------------------


@triton.jit
def _speculative_state_commit_kernel(
    Slots, Generations, LiveRows, Inputs, TokenLimits, CopyOfferedMask,
    AccTokenIds, AccProposed, AccAccepted, AccOffered, AccValid, AccRngInc, AccSurvival,
    ReqGeneration, ReqConsumed, ReqGenerated, ReqPending, ReqMaxNew, ReqStatus, ReqError,
    ReqRngCounter, ReqEosIds, ReqEosCount, ReqHistogram,
    RngGen, RngTargetOffset,
    ConsumedBeforeOut, GeneratedBeforeOut,
    EmittedIdsOut, CommittedInputsOut, EmittedCountOut, AcceptedCountOut, AcceptedDraftsOut, CommitColOut,
    OwnersOut, ConsumedAfterOut,
    RecordsScratch, RecordsRing, SurvivalScratch, SurvivalRing, FrameIndex, Sequence,
    in_stride, acc_tok_stride, acc_surv_stride, eos_stride, hist_stride,
    rec_stride, surv_stride, consumed_stride,
    BATCH: tl.constexpr, WIDTH: tl.constexpr, CAP: tl.constexpr, VOCAB: tl.constexpr,
    EOS_COLS: tl.constexpr, TOKEN_CAP: tl.constexpr, REC_FIELDS: tl.constexpr,
    VEC_TOK_FIELD: tl.constexpr,
    RUNNING: tl.constexpr, FINISHED: tl.constexpr, ERROR: tl.constexpr,
    DUP_SLOT: tl.constexpr, INV_DIST: tl.constexpr, INV_SPEC: tl.constexpr,
    HAS_LIMITS: tl.constexpr, HAS_RNG: tl.constexpr, HAS_RECORDS: tl.constexpr,
    HAS_SURVIVAL: tl.constexpr, HAS_LAG: tl.constexpr, DRAFT_LAG: tl.constexpr,
):
    if tl.program_id(0) != 0:
        return
    live_n = tl.load(LiveRows).to(tl.int64)
    # Initialize owners = -1
    for s in tl.static_range(CAP + 1):
        tl.store(OwnersOut + s, tl.full((), -1, tl.int64))
    # Snapshot initial consumed_tokens into ConsumedAfterOut (preserving untouched slots!)
    for s in tl.static_range(CAP):
        tl.store(ConsumedAfterOut + s, tl.load(ReqConsumed + s * consumed_stride).to(tl.int64))
    frame = tl.load(FrameIndex).to(tl.int64) if (HAS_RECORDS or HAS_SURVIVAL) else tl.full((), 0, tl.int64)
    seq_val = tl.load(Sequence).to(tl.int64) if HAS_RECORDS else tl.full((), 0, tl.int64)
    # Initialize idle records & survival for all slots before overwriting owned slots
    if HAS_RECORDS:
        for s in tl.static_range(CAP):
            base_r = RecordsScratch + s * rec_stride
            for f in range(REC_FIELDS):
                idle_v = tl.full((), 0, tl.int64)
                if f == 4 or f == 12 or f >= VEC_TOK_FIELD or (f == 13 and not HAS_LAG):
                    idle_v = tl.full((), -1, tl.int64)
                tl.store(base_r + f, idle_v)
    if HAS_SURVIVAL:
        for s in tl.static_range(CAP):
            base_s = SurvivalScratch + s * surv_stride
            for c in tl.static_range(TOKEN_CAP - 1):
                tl.store(base_s + c, tl.full((), -1.0, tl.float32))

    # First pass over batch rows: compute per-row emitted/status/etc. BEFORE mutating request state!
    # Since BATCH <= 4 and each slot has at most one leader (its highest selected row), we process
    # each row r reading ONLY the pre-round state from Req* (except we store per-row outputs now
    # and apply slot state updates ONLY after all rows have read Req* -> use two static passes!).
    # Wait: store pre-round consumed/generated per row first, and defer all Req* mutations to Pass 2!
    for r in tl.static_range(BATCH):
        sl = tl.load(Slots + r).to(tl.int64)
        safe = tl.minimum(tl.maximum(sl, 0), CAP - 1)
        tl.store(ConsumedBeforeOut + r, tl.load(ReqConsumed + safe * consumed_stride).to(tl.int64))
        tl.store(GeneratedBeforeOut + r, tl.load(ReqGenerated + safe).to(tl.int64))
        sel = ((r < live_n) & (live_n >= 0) & (live_n <= BATCH)
               & (sl >= 0) & (sl < CAP)
               & (tl.load(ReqGeneration + safe) == tl.load(Generations + r)))
        # Find count and highest matching selected row for this slot
        cnt = tl.full((), 0, tl.int32)
        owner_row = tl.full((), 0, tl.int64)
        for r2 in tl.static_range(BATCH):
            sl2 = tl.load(Slots + r2).to(tl.int64)
            safe2 = tl.minimum(tl.maximum(sl2, 0), CAP - 1)
            sel2 = ((r2 < live_n) & (live_n >= 0) & (live_n <= BATCH)
                    & (sl2 >= 0) & (sl2 < CAP)
                    & (tl.load(ReqGeneration + safe2) == tl.load(Generations + r2)))
            m = sel & sel2 & (sl == sl2)
            cnt = cnt + m.to(tl.int32)
            owner_row = tl.where(m, tl.full((), r2, tl.int64), owner_row)
        leader = sel & (owner_row == r)
        if leader:
            tl.store(OwnersOut + safe, tl.full((), r, tl.int64))

        proposed = tl.load(AccProposed + owner_row).to(tl.int64)
        accepted = tl.load(AccAccepted + owner_row).to(tl.int64)
        offered = tl.load(AccOffered + owner_row).to(tl.int64)
        acc_val = tl.load(AccValid + owner_row) != 0
        inc = tl.load(AccRngInc + owner_row).to(tl.int64)
        st_bef = tl.load(ReqStatus + safe).to(tl.int32)
        gen_bef = tl.load(ReqGenerated + safe).to(tl.int64)
        pend_bef = tl.load(ReqPending + safe).to(tl.int64)
        max_new = tl.load(ReqMaxNew + safe).to(tl.int64)
        rem = tl.maximum(max_new - gen_bef, tl.full((), 0, tl.int64))
        enabled = (cnt == 1) & (st_bef == RUNNING) & (rem > 0)

        shape_ok = ((proposed >= 1) & (proposed <= WIDTH) & (accepted == proposed - 1)
                    & (offered >= accepted) & (offered <= WIDTH - 1)
                    & (pend_bef >= 0))
        inp0 = tl.load(Inputs + owner_row * in_stride).to(tl.int64)
        shape_ok = shape_ok & (inp0 == pend_bef)
        if HAS_RNG:
            shape_ok = shape_ok & (inc >= 0)
        else:
            shape_ok = shape_ok & (inc == 0)
        eos_cnt = tl.load(ReqEosCount + safe).to(tl.int64)
        eos_pos = tl.full((), WIDTH + 1, tl.int64)
        for c in tl.static_range(WIDTH):
            tid = tl.load(AccTokenIds + owner_row * acc_tok_stride + c).to(tl.int64)
            inp_c = tl.load(Inputs + owner_row * in_stride + c).to(tl.int64)
            in_prop = c < proposed
            shape_ok = shape_ok & ((not in_prop) | ((tid >= 0) & (tid < VOCAB)))
            shape_ok = shape_ok & ((not in_prop) | ((inp_c >= 0) & (inp_c < VOCAB)))
            if c < WIDTH - 1:
                inp_next = tl.load(Inputs + owner_row * in_stride + (c + 1)).to(tl.int64)
                shape_ok = shape_ok & ((c >= accepted) | (tid == inp_next))
            is_eos = False
            for e in range(EOS_COLS):
                e_id = tl.load(ReqEosIds + safe * eos_stride + e).to(tl.int64)
                is_eos = is_eos | ((e < eos_cnt) & (tid == e_id))
            if is_eos & in_prop:
                eos_pos = tl.minimum(eos_pos, tl.full((), c + 1, tl.int64))
        valid = acc_val & shape_ok
        em = tl.minimum(tl.minimum(proposed, rem), eos_pos)
        if HAS_LIMITS:
            em = tl.minimum(em, tl.load(TokenLimits + owner_row).to(tl.int64))
        em = tl.where(enabled & valid, em, tl.full((), 0, tl.int64))
        em_drafts = tl.minimum(tl.maximum(accepted, tl.full((), 0, tl.int64)), em)

        # Store per-row outputs
        tl.store(EmittedCountOut + r, tl.where(sel, em.to(tl.int32), 0))
        tl.store(AcceptedCountOut + r, tl.where(sel, em.to(tl.int32), 0))
        tl.store(AcceptedDraftsOut + r, tl.where(sel, em_drafts.to(tl.int32), 0))
        tl.store(CommitColOut + r, tl.where(sel, (em - 1).to(tl.int32), -1))
        for c in tl.static_range(WIDTH):
            take = c < em
            tid = tl.load(AccTokenIds + owner_row * acc_tok_stride + c).to(tl.int64)
            inp_c = tl.load(Inputs + owner_row * in_stride + c).to(tl.int64)
            tl.store(EmittedIdsOut + r * WIDTH + c, tl.where(sel & take, tid, tl.full((), -1, tl.int64)))
            tl.store(CommittedInputsOut + r * WIDTH + c, tl.where(sel & take, inp_c, tl.full((), -1, tl.int64)))

    # Pass 2: mutate per-slot request state strictly for owned slots (each slot has at most one leader!).
    for s in tl.static_range(CAP):
        owner_r = tl.load(OwnersOut + s).to(tl.int64)
        if owner_r >= 0:
            # Recompute leader's cnt/valid/em cleanly from unchanged Req* for slot s
            cnt = tl.full((), 0, tl.int32)
            for r2 in tl.static_range(BATCH):
                sl2 = tl.load(Slots + r2).to(tl.int64)
                safe2 = tl.minimum(tl.maximum(sl2, 0), CAP - 1)
                sel2 = ((r2 < live_n) & (live_n >= 0) & (live_n <= BATCH)
                        & (sl2 >= 0) & (sl2 < CAP)
                        & (tl.load(ReqGeneration + safe2) == tl.load(Generations + r2)))
                cnt = cnt + (sel2 & (sl2 == s)).to(tl.int32)
            proposed = tl.load(AccProposed + owner_r).to(tl.int64)
            accepted = tl.load(AccAccepted + owner_r).to(tl.int64)
            offered = tl.load(AccOffered + owner_r).to(tl.int64)
            acc_val = tl.load(AccValid + owner_r) != 0
            inc = tl.load(AccRngInc + owner_r).to(tl.int64)
            st_bef = tl.load(ReqStatus + s).to(tl.int32)
            err_bef = tl.load(ReqError + s).to(tl.int32)
            cons_bef = tl.load(ReqConsumed + s * consumed_stride).to(tl.int64)
            gen_bef = tl.load(ReqGenerated + s).to(tl.int64)
            pend_bef = tl.load(ReqPending + s).to(tl.int64)
            max_new = tl.load(ReqMaxNew + s).to(tl.int64)
            req_gen = tl.load(ReqGeneration + s).to(tl.int64)
            rem = tl.maximum(max_new - gen_bef, tl.full((), 0, tl.int64))
            enabled = (cnt == 1) & (st_bef == RUNNING) & (rem > 0)

            shape_ok = ((proposed >= 1) & (proposed <= WIDTH) & (accepted == proposed - 1)
                        & (offered >= accepted) & (offered <= WIDTH - 1)
                        & (pend_bef >= 0))
            inp0 = tl.load(Inputs + owner_r * in_stride).to(tl.int64)
            shape_ok = shape_ok & (inp0 == pend_bef)
            if HAS_RNG:
                shape_ok = shape_ok & (inc >= 0)
            else:
                shape_ok = shape_ok & (inc == 0)
            eos_cnt = tl.load(ReqEosCount + s).to(tl.int64)
            eos_pos = tl.full((), WIDTH + 1, tl.int64)
            for c in tl.static_range(WIDTH):
                tid = tl.load(AccTokenIds + owner_r * acc_tok_stride + c).to(tl.int64)
                inp_c = tl.load(Inputs + owner_r * in_stride + c).to(tl.int64)
                in_prop = c < proposed
                shape_ok = shape_ok & ((not in_prop) | ((tid >= 0) & (tid < VOCAB)))
                shape_ok = shape_ok & ((not in_prop) | ((inp_c >= 0) & (inp_c < VOCAB)))
                if c < WIDTH - 1:
                    inp_next = tl.load(Inputs + owner_r * in_stride + (c + 1)).to(tl.int64)
                    shape_ok = shape_ok & ((c >= accepted) | (tid == inp_next))
                is_eos = False
                for e in range(EOS_COLS):
                    e_id = tl.load(ReqEosIds + s * eos_stride + e).to(tl.int64)
                    is_eos = is_eos | ((e < eos_cnt) & (tid == e_id))
                if is_eos & in_prop:
                    eos_pos = tl.minimum(eos_pos, tl.full((), c + 1, tl.int64))
            valid = acc_val & shape_ok
            em = tl.minimum(tl.minimum(proposed, rem), eos_pos)
            if HAS_LIMITS:
                em = tl.minimum(em, tl.load(TokenLimits + owner_r).to(tl.int64))
            em = tl.where(enabled & valid, em, tl.full((), 0, tl.int64))
            em_drafts = tl.minimum(tl.maximum(accepted, tl.full((), 0, tl.int64)), em)
            pend_idx = tl.minimum(tl.maximum(em - 1, tl.full((), 0, tl.int64)), tl.full((), WIDTH - 1, tl.int64))
            pending = tl.load(AccTokenIds + owner_r * acc_tok_stride + pend_idx).to(tl.int64)
            consumed = cons_bef + em
            generated = gen_bef + em
            hit_eos = (em > 0) & (eos_pos <= em)
            terminal = (generated >= max_new) | hit_eos
            failed = enabled & (~valid)
            duplicate = cnt > 1
            status_new = tl.where(
                duplicate | failed, ERROR,
                tl.where((cnt == 1) & (st_bef == RUNNING) & (terminal | (rem == 0)), FINISHED, st_bef),
            )
            error_new = tl.where(
                duplicate, DUP_SLOT,
                tl.where(failed, tl.where(shape_ok, INV_DIST, INV_SPEC), err_bef),
            )
            live_ok = enabled & valid

            # Update histogram for emitted tokens
            for c in tl.static_range(WIDTH):
                if c < em:
                    tid = tl.load(AccTokenIds + owner_r * acc_tok_stride + c).to(tl.int64)
                    safe_tid = tl.minimum(tl.maximum(tid, tl.full((), 0, tl.int64)), tl.full((), VOCAB - 1, tl.int64))
                    h_ptr = ReqHistogram + s * hist_stride + safe_tid
                    tl.store(h_ptr, tl.load(h_ptr) + 1)

            # Mutate request state
            tl.store(ConsumedAfterOut + s, consumed)
            tl.store(ReqConsumed + s * consumed_stride, consumed)
            tl.store(ReqGenerated + s, generated)
            tl.store(ReqPending + s, tl.where(em > 0, pending, pend_bef))
            tl.store(ReqRngCounter + s, tl.load(ReqRngCounter + s).to(tl.int64) + em)
            tl.store(ReqStatus + s, status_new)
            tl.store(ReqError + s, error_new)
            if HAS_RNG:
                off_bef = tl.load(RngTargetOffset + s).to(tl.int64)
                rgen_bef = tl.load(RngGen + s).to(tl.int64)
                base_off = tl.where(rgen_bef == req_gen, off_bef, tl.full((), 0, tl.int64))
                adv = (em > 0) & (inc > 0)
                tl.store(RngTargetOffset + s, tl.where(adv, base_off + inc, off_bef))
                tl.store(RngGen + s, tl.where(adv, req_gen, rgen_bef))

            # Write completion record
            if HAS_RECORDS:
                base_r = RecordsScratch + s * rec_stride
                tl.store(base_r + 0, req_gen)
                tl.store(base_r + 1, seq_val)
                tl.store(base_r + 2, consumed)
                tl.store(base_r + 3, generated)
                tl.store(base_r + 4, tl.where(em > 0, pending, tl.full((), -1, tl.int64)))
                tl.store(base_r + 5, status_new.to(tl.int64))
                tl.store(base_r + 6, error_new.to(tl.int64))
                tl.store(base_r + 7, tl.full((), 0, tl.int64))
                tl.store(base_r + 8, em)
                tl.store(base_r + 9, tl.where(live_ok, offered, tl.full((), 0, tl.int64)))
                tl.store(base_r + 10, em_drafts)
                tl.store(base_r + 11, tl.where(live_ok, tl.load(CopyOfferedMask + owner_r).to(tl.int64), tl.full((), 0, tl.int64)))
                tl.store(base_r + 12, tl.full((), -1, tl.int64))
                if HAS_LAG:
                    tl.store(base_r + 13, tl.maximum(consumed - DRAFT_LAG, tl.full((), 0, tl.int64)))
                else:
                    tl.store(base_r + 13, tl.full((), -1, tl.int64))
                tl.store(base_r + 14, tl.full((), 0, tl.int64))
                tl.store(base_r + 15, tl.full((), WIDTH, tl.int64))
                for c in tl.static_range(WIDTH):
                    tid = tl.load(AccTokenIds + owner_r * acc_tok_stride + c).to(tl.int64)
                    tl.store(base_r + VEC_TOK_FIELD + c, tl.where(c < em, tid, tl.full((), -1, tl.int64)))

            # Write survival
            if HAS_SURVIVAL:
                logical = tl.minimum(offered, tl.maximum(rem - 1, tl.full((), 0, tl.int64)))
                if HAS_LIMITS:
                    logical = tl.minimum(logical, tl.maximum(tl.load(TokenLimits + owner_r).to(tl.int64) - 1, tl.full((), 0, tl.int64)))
                extent = tl.minimum(logical, tl.where(em > em_drafts, logical, em_drafts))
                base_s = SurvivalScratch + s * surv_stride
                for c in tl.static_range(WIDTH - 1):
                    if live_ok & (c < extent):
                        tl.store(base_s + c, tl.load(AccSurvival + owner_r * acc_surv_stride + c).to(tl.float32))

    # Copy scratch records & survival into frame slot of ring buffers
    if HAS_RECORDS:
        ring_base = RecordsRing + frame * CAP * rec_stride
        for s in tl.static_range(CAP):
            for f in range(REC_FIELDS):
                tl.store(ring_base + s * rec_stride + f, tl.load(RecordsScratch + s * rec_stride + f))
    if HAS_SURVIVAL:
        sring_base = SurvivalRing + frame * CAP * surv_stride
        for s in tl.static_range(CAP):
            for c in tl.static_range(TOKEN_CAP - 1):
                tl.store(sring_base + s * surv_stride + c, tl.load(SurvivalScratch + s * surv_stride + c))


# ---------------------------------------------------------------------------
# D3: PreparedStochasticBlockVerification single-pass fused kernels
# ---------------------------------------------------------------------------


@triton.jit
def _bv_prep_scales_kernel(
    Slots, Generations, LiveRows, DraftIds, DraftValid, TargetValid, TokenLimits,
    DraftProbs, TargetProbs, ReqGen, ReqStatus, ReqSeed, RngGen, RngTargetOffset,
    BaseValidOut, SafeIdsOut, OfferedOut, EffectiveLimitsOut,
    SeedBitsOut, OffsetOut, SeedRepOut, OffsetRepOut, OffsetPlus1Out,
    ScalesOut, ScalesExpOut,
    dp_b_stride, dp_d_stride, tp_b_stride, tp_d_stride,
    BATCH: tl.constexpr, DEPTH: tl.constexpr, WIDTH: tl.constexpr, CAP: tl.constexpr,
    VOCAB: tl.constexpr, RUNNING: tl.constexpr, HAS_LIMITS: tl.constexpr, TARGET_RNG_DOMAIN: tl.constexpr,
):
    if tl.program_id(0) != 0:
        return
    live_n = tl.load(LiveRows).to(tl.int64)
    for r in tl.static_range(BATCH):
        sl = tl.load(Slots + r).to(tl.int64)
        safe = tl.minimum(tl.maximum(sl, 0), CAP - 1)
        sel = ((r < live_n) & (live_n >= 0) & (live_n <= BATCH)
               & (sl >= 0) & (sl < CAP)
               & (tl.load(ReqGen + safe) == tl.load(Generations + r)))
        cnt = tl.full((), 0, tl.int32)
        for r2 in tl.static_range(BATCH):
            sl2 = tl.load(Slots + r2).to(tl.int64)
            safe2 = tl.minimum(tl.maximum(sl2, 0), CAP - 1)
            sel2 = ((r2 < live_n) & (live_n >= 0) & (live_n <= BATCH)
                    & (sl2 >= 0) & (sl2 < CAP)
                    & (tl.load(ReqGen + safe2) == tl.load(Generations + r2)))
            cnt = cnt + (sel & sel2 & (sl == sl2)).to(tl.int32)
        live = sel & (cnt <= 1) & (tl.load(ReqStatus + safe) == RUNNING)

        lim = tl.load(TokenLimits + r).to(tl.int64) if HAS_LIMITS else tl.full((), WIDTH, tl.int64)
        eff_lim = tl.minimum(tl.maximum(lim, tl.full((), 0, tl.int64)), tl.full((), WIDTH, tl.int64))
        off = tl.minimum(tl.maximum(lim - 1, tl.full((), 0, tl.int64)), tl.full((), DEPTH, tl.int64)) if HAS_LIMITS else tl.full((), DEPTH, tl.int64)
        tl.store(OfferedOut + r, off.to(tl.int32))
        tl.store(EffectiveLimitsOut + r, eff_lim.to(tl.int32))

        bval = live
        if HAS_LIMITS:
            bval = bval & (lim >= 1) & (lim <= WIDTH)
        for c in tl.static_range(WIDTH):
            t_used = (c < lim) if HAS_LIMITS else True
            tv = tl.load(TargetValid + r * WIDTH + c) != 0
            bval = bval & ((not t_used) | tv)
        for d in tl.static_range(DEPTH):
            d_used = (d < lim - 1) if HAS_LIMITS else True
            dv = tl.load(DraftValid + r * DEPTH + d) != 0
            did = tl.load(DraftIds + r * DEPTH + d).to(tl.int64)
            bval = bval & ((not d_used) | (dv & (did >= 0) & (did < VOCAB)))
        tl.store(BaseValidOut + r, bval)

        seed = tl.load(ReqSeed + safe).to(tl.int64) ^ tl.full((), TARGET_RNG_DOMAIN, tl.int64)
        same_g = tl.load(RngGen + safe) == tl.load(Generations + r)
        ro = tl.where(same_g, tl.load(RngTargetOffset + safe).to(tl.int64), tl.full((), 0, tl.int64))
        tl.store(SeedBitsOut + r, seed)
        tl.store(OffsetOut + r, ro)
        tl.store(OffsetPlus1Out + r, ro + 1)
        for d in tl.static_range(DEPTH):
            tl.store(SeedRepOut + r * DEPTH + d, seed)
            tl.store(OffsetRepOut + r * DEPTH + d, ro)

        # Compute scales (log domain) and scales_exp using safe draft ids
        log_r = tl.full((), 0.0, tl.float32)
        tl.store(ScalesOut + r * WIDTH + 0, log_r)
        tl.store(ScalesExpOut + r * WIDTH + 0, tl.full((), 1.0, tl.float32))
        for d in tl.static_range(DEPTH):
            d_used = (d < lim - 1) if HAS_LIMITS else True
            raw_id = tl.load(DraftIds + r * DEPTH + d).to(tl.int64)
            sid = tl.where(bval & d_used, raw_id, tl.full((), 0, tl.int64))
            tl.store(SafeIdsOut + r * DEPTH + d, sid.to(tl.int32))
            if bval & d_used:
                qv = tl.load(DraftProbs + r * dp_b_stride + d * dp_d_stride + sid).to(tl.float32)
                pv = tl.load(TargetProbs + r * tp_b_stride + d * tp_d_stride + sid).to(tl.float32)
                pv_safe = tl.where(pv > 0.0, pv, tl.full((), 1.0, tl.float32)).to(tl.float64)
                qv_safe = tl.where(qv > 0.0, qv, tl.full((), 1.0, tl.float32)).to(tl.float64)
                log_p = tl.where(pv > 0.0, tl.log(pv_safe).to(tl.float32), tl.full((), -float("inf"), tl.float32))
                log_q = tl.log(qv_safe).to(tl.float32)
                step = tl.where(qv > 0.0, log_p - log_q,
                                tl.where(pv > 0.0, tl.full((), 0.0, tl.float32), tl.full((), -float("inf"), tl.float32)))
            else:
                # Dummy rows have p=1, q=1 at token 0 -> step = 0.0
                step = tl.full((), 0.0, tl.float32)
            log_r = tl.minimum(log_r + step, tl.full((), 0.0, tl.float32))
            tl.store(ScalesOut + r * WIDTH + (d + 1), log_r)
            tl.store(ScalesExpOut + r * WIDTH + (d + 1), tl.exp(log_r.to(tl.float64)).to(tl.float32))


@triton.jit
def _bv_pass1_kernel(
    DraftProbs, TargetProbs, EffectiveLimits, BaseValid, ScalesExp,
    DraftBadOut, DraftSumOut, TargetBadOut, TargetSumOut, ExcessMassOut,
    dp_b_stride, dp_d_stride, tp_b_stride, tp_d_stride,
    DEPTH: tl.constexpr, WIDTH: tl.constexpr, VOCAB: tl.constexpr,
    CHUNKS: tl.constexpr, BLOCK: tl.constexpr, HAS_LIMITS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    chunk = tl.program_id(1).to(tl.int64)
    offs = chunk * BLOCK + tl.arange(0, BLOCK)
    inside = offs < VOCAB
    lim = tl.load(EffectiveLimits + row).to(tl.int64) if HAS_LIMITS else tl.full((), WIDTH, tl.int64)
    bval = tl.load(BaseValid + row) != 0

    for d in tl.static_range(WIDTH):
        t_used = (d < lim) if HAS_LIMITS else True
        if bval & t_used:
            tp = tl.load(TargetProbs + row * tp_b_stride + d * tp_d_stride + offs, mask=inside, other=0.0).to(tl.float32)
            t_bad = tl.sum((inside & ((tp != tp) | (tp < 0.0) | (tp == float("inf")))).to(tl.int32), 0) > 0
            t_sum = tl.sum(tl.where(inside, tp, 0.0), 0)
            tl.store(TargetBadOut + (row * WIDTH + d) * CHUNKS + chunk, t_bad.to(tl.int8))
            tl.store(TargetSumOut + (row * WIDTH + d) * CHUNKS + chunk, t_sum)
            if d < DEPTH:
                d_used = (d < lim - 1) if HAS_LIMITS else True
                if d_used:
                    dp = tl.load(DraftProbs + row * dp_b_stride + d * dp_d_stride + offs, mask=inside, other=0.0).to(tl.float32)
                    d_bad = tl.sum((inside & ((dp != dp) | (dp < 0.0) | (dp == float("inf")))).to(tl.int32), 0) > 0
                    d_sum = tl.sum(tl.where(inside, dp, 0.0), 0)
                    tl.store(DraftBadOut + (row * DEPTH + d) * CHUNKS + chunk, d_bad.to(tl.int8))
                    tl.store(DraftSumOut + (row * DEPTH + d) * CHUNKS + chunk, d_sum)
                    se = tl.load(ScalesExp + row * WIDTH + d).to(tl.float32)
                    ex = tl.maximum(se * tp - dp, tl.full((), 0.0, tl.float32))
                    ex_mass = tl.sum(tl.where(inside, ex.to(tl.float64), tl.full((), 0.0, tl.float64)), 0)
                    tl.store(ExcessMassOut + (row * DEPTH + d) * CHUNKS + chunk, ex_mass)
                else:
                    tl.store(DraftBadOut + (row * DEPTH + d) * CHUNKS + chunk, tl.full((), 0, tl.int8))
                    tl.store(DraftSumOut + (row * DEPTH + d) * CHUNKS + chunk, tl.full((), 1.0 if chunk == 0 else 0.0, tl.float32))
                    tl.store(ExcessMassOut + (row * DEPTH + d) * CHUNKS + chunk, tl.full((), 0.0, tl.float64))
        else:
            tl.store(TargetBadOut + (row * WIDTH + d) * CHUNKS + chunk, tl.full((), 0, tl.int8))
            tl.store(TargetSumOut + (row * WIDTH + d) * CHUNKS + chunk, tl.full((), 1.0 if chunk == 0 else 0.0, tl.float32))
            if d < DEPTH:
                tl.store(DraftBadOut + (row * DEPTH + d) * CHUNKS + chunk, tl.full((), 0, tl.int8))
                tl.store(DraftSumOut + (row * DEPTH + d) * CHUNKS + chunk, tl.full((), 1.0 if chunk == 0 else 0.0, tl.float32))
                tl.store(ExcessMassOut + (row * DEPTH + d) * CHUNKS + chunk, tl.full((), 0.0, tl.float64))


@triton.jit
def _bv_outcomes_kernel(
    BaseValid, Offered, Scales, ScalesExp, SafeIds,
    DraftBad, DraftSum, TargetBad, TargetSum, ExcessMass,
    ValidOut, BonusSumOut, MassOut, OutcomesOut,
    BATCH: tl.constexpr, DEPTH: tl.constexpr, WIDTH: tl.constexpr,
    CHUNKS: tl.constexpr, CHUNK_BLOCK: tl.constexpr,
):
    if tl.program_id(0) != 0:
        return
    c_offs = tl.arange(0, CHUNK_BLOCK)
    c_mask = c_offs < CHUNKS
    for r in tl.static_range(BATCH):
        valid = tl.load(BaseValid + r) != 0
        # Validate target sums & bad flags
        for d in tl.static_range(WIDTH):
            tb = tl.sum(tl.load(TargetBad + (r * WIDTH + d) * CHUNKS + c_offs, mask=c_mask, other=0).to(tl.int32), 0)
            ts = tl.sum(tl.load(TargetSum + (r * WIDTH + d) * CHUNKS + c_offs, mask=c_mask, other=0.0).to(tl.float32), 0)
            t_ok = (tb == 0) & (ts == ts) & (tl.abs(ts) < float("inf")) & (tl.abs(ts - 1.0) <= 1e-4)
            valid = valid & t_ok
            tl.store(BonusSumOut + r * WIDTH + d, ts)
        # Validate draft sums & reduce FP64 excess masses
        for d in tl.static_range(DEPTH):
            db = tl.sum(tl.load(DraftBad + (r * DEPTH + d) * CHUNKS + c_offs, mask=c_mask, other=0).to(tl.int32), 0)
            ds = tl.sum(tl.load(DraftSum + (r * DEPTH + d) * CHUNKS + c_offs, mask=c_mask, other=0.0).to(tl.float32), 0)
            d_ok = (db == 0) & (ds == ds) & (tl.abs(ds) < float("inf")) & (tl.abs(ds - 1.0) <= 1e-4)
            valid = valid & d_ok
            em = tl.sum(tl.load(ExcessMass + (r * DEPTH + d) * CHUNKS + c_offs, mask=c_mask, other=0.0).to(tl.float64), 0)
            tl.store(MassOut + r * DEPTH + d, em)

        tl.store(ValidOut + r, valid)
        if not valid:
            # Reset safe_ids = 0, scales = 0, mass = 0, bonus_sum = 1 so dummy distribution is used!
            for d in tl.static_range(DEPTH):
                tl.store(SafeIds + r * DEPTH + d, 0)
                tl.store(MassOut + r * DEPTH + d, tl.full((), 0.0, tl.float64))
            for d in tl.static_range(WIDTH):
                tl.store(Scales + r * WIDTH + d, tl.full((), 0.0, tl.float32))
                tl.store(ScalesExp + r * WIDTH + d, tl.full((), 1.0, tl.float32))
                tl.store(BonusSumOut + r * WIDTH + d, tl.full((), 1.0, tl.float32))

        off = tl.load(Offered + r).to(tl.int64)
        for d in tl.static_range(DEPTH):
            pos = d + 1
            foll = tl.load(MassOut + r * DEPTH + (d + 1)).to(tl.float64) if d + 1 < DEPTH else tl.full((), 0.0, tl.float64)
            sc_next = tl.load(Scales + r * WIDTH + (d + 1)).to(tl.float32).to(tl.float64)
            expm1_sc = tl.where(
                tl.abs(sc_next) < 1e-4,
                sc_next * (1.0 + sc_next * (0.5 + sc_next * (1.0 / 6.0 + sc_next * (1.0 / 24.0)))),
                tl.exp(sc_next) - 1.0,
            )
            total = foll - expm1_sc
            safe_tot = tl.where(total > 0.0, total, tl.full((), 1.0, tl.float64))
            blk = tl.where(total > 0.0, foll / safe_tot, tl.full((), 1.0, tl.float64)).to(tl.float32)
            se_next = tl.load(ScalesExp + r * WIDTH + (d + 1)).to(tl.float32)
            succ = tl.where(pos < off, blk, tl.where(pos == off, se_next, tl.full((), 0.0, tl.float32)))
            succ = tl.minimum(tl.maximum(succ, tl.full((), 0.0, tl.float32)), tl.full((), 1.0, tl.float32))
            tl.store(OutcomesOut + (r * DEPTH + d) * 2 + 0, 1.0 - succ)
            tl.store(OutcomesOut + (r * DEPTH + d) * 2 + 1, succ)


@triton.jit
def _bv_accept_and_residual_prep_kernel(
    DecBits, Valid, Offered, Mass, ScalesExp,
    AcceptedOut, CorrectOut, DraftedMassOut,
    OutAccepted, OutProposed, OutRngInc, OutSurvival,
    out_surv_stride,
    BATCH: tl.constexpr, DEPTH: tl.constexpr, WIDTH: tl.constexpr, DRAW_RES: tl.constexpr,
):
    if tl.program_id(0) != 0:
        return
    for r in tl.static_range(BATCH):
        valid = tl.load(Valid + r) != 0
        off = tl.load(Offered + r).to(tl.int64)
        acc = tl.full((), 0, tl.int64)
        if DEPTH > 0:
            for d in tl.static_range(DEPTH):
                bit = tl.load(DecBits + r * DEPTH + d).to(tl.int64)
                acc = tl.maximum(acc, bit * (d + 1))
            clamped = tl.minimum(acc, tl.full((), DEPTH - 1, tl.int64))
            dm = tl.load(Mass + r * DEPTH + clamped).to(tl.float64).to(tl.float32)
            corr = (acc < off) & (dm > 0.0)
        else:
            acc = off
            dm = tl.full((), 0.0, tl.float32)
            corr = False
        tl.store(AcceptedOut + r, acc)
        tl.store(CorrectOut + r, corr)
        tl.store(DraftedMassOut + r, dm)
        tl.store(OutAccepted + r, tl.where(valid, acc.to(tl.int32), 0))
        tl.store(OutProposed + r, tl.where(valid, (acc + 1).to(tl.int32), 0))
        tl.store(OutRngInc + r, tl.where(valid, tl.full((), DRAW_RES, tl.int64), tl.full((), 0, tl.int64)))
        if DEPTH > 0:
            run_min = tl.full((), 1.0, tl.float32)
            for d in tl.static_range(DEPTH):
                se = tl.load(ScalesExp + r * WIDTH + (d + 1)).to(tl.float32)
                run_min = tl.minimum(run_min, se) if d > 0 else se
                tl.store(OutSurvival + r * out_surv_stride + d, tl.where(valid, run_min, tl.full((), -1.0, tl.float32)))


@triton.jit
def _bv_build_residual_kernel(
    DraftProbs, TargetProbs, Valid, Accepted, Correct, DraftedMass, BonusSum, ScalesExp, EffectiveLimits,
    ResidualOut,
    dp_b_stride, dp_d_stride, tp_b_stride, tp_d_stride, res_stride,
    DEPTH: tl.constexpr, WIDTH: tl.constexpr, VOCAB: tl.constexpr,
    BLOCK: tl.constexpr, HAS_LIMITS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    chunk = tl.program_id(1).to(tl.int64)
    offs = chunk * BLOCK + tl.arange(0, BLOCK)
    inside = offs < VOCAB
    valid = tl.load(Valid + row) != 0
    acc = tl.load(Accepted + row).to(tl.int64)
    corr = tl.load(Correct + row) != 0
    lim = tl.load(EffectiveLimits + row).to(tl.int64) if HAS_LIMITS else tl.full((), WIDTH, tl.int64)

    if not valid:
        val = tl.where(offs == 0, tl.full((), 1.0, tl.float32), tl.full((), 0.0, tl.float32))
    elif corr & (DEPTH > 0):
        clamped = tl.minimum(acc, tl.full((), DEPTH - 1, tl.int64))
        t_used = (clamped < lim) if HAS_LIMITS else True
        d_used = (clamped < lim - 1) if HAS_LIMITS else True
        tp = (tl.load(TargetProbs + row * tp_b_stride + clamped * tp_d_stride + offs, mask=inside, other=0.0).to(tl.float32)
              if t_used else tl.where(offs == 0, tl.full((), 1.0, tl.float32), tl.full((), 0.0, tl.float32)))
        dp = (tl.load(DraftProbs + row * dp_b_stride + clamped * dp_d_stride + offs, mask=inside, other=0.0).to(tl.float32)
              if d_used else tl.where(offs == 0, tl.full((), 1.0, tl.float32), tl.full((), 0.0, tl.float32)))
        se = tl.load(ScalesExp + row * WIDTH + clamped).to(tl.float32)
        ex = tl.maximum(se * tp - dp, tl.full((), 0.0, tl.float32))
        dm = tl.maximum(tl.load(DraftedMass + row).to(tl.float32), tl.full((), 1.1754943508222875e-38, tl.float32))
        val = tl.math.div_rn(ex, dm)
    else:
        t_used = (acc < lim) if HAS_LIMITS else True
        tp = (tl.load(TargetProbs + row * tp_b_stride + acc * tp_d_stride + offs, mask=inside, other=0.0).to(tl.float32)
              if t_used else tl.where(offs == 0, tl.full((), 1.0, tl.float32), tl.full((), 0.0, tl.float32)))
        bs = tl.load(BonusSum + row * WIDTH + acc).to(tl.float32)
        val = tl.math.div_rn(tp, bs)
    tl.store(ResidualOut + row * res_stride + offs, val, mask=inside)


@triton.jit
def _bv_finalize_tokens_kernel(
    Valid, Accepted, SafeIds, Correction, OutTokenIds,
    out_tok_stride, BATCH: tl.constexpr, DEPTH: tl.constexpr, WIDTH: tl.constexpr,
):
    if tl.program_id(0) != 0:
        return
    for r in tl.static_range(BATCH):
        valid = tl.load(Valid + r) != 0
        acc = tl.load(Accepted + r).to(tl.int64)
        corr_tok = tl.load(Correction + r).to(tl.int64)
        for c in tl.static_range(WIDTH):
            if valid & (c <= acc):
                tok = tl.load(SafeIds + r * DEPTH + c).to(tl.int64) if (c < DEPTH) else corr_tok
                tok = tl.where(c < acc, tok, corr_tok)
                tl.store(OutTokenIds + r * out_tok_stride + c, tok)
            else:
                tl.store(OutTokenIds + r * out_tok_stride + c, tl.full((), -1, tl.int64))
