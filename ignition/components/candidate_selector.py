# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Predecessor-conditioned low-rank corrections to a vocabulary shortlist."""

import torch
import triton
import triton.language as tl

from .linear import UnquantizedProjection

_TOPK_BLOCK1 = 4096


@triton.jit
def _f32_to_order_u32(x):
    # Match torch.topk ordering: NaN > +inf > finite > +0.0 == -0.0 > -inf.
    is_nan = x != x
    x_clean = tl.where(x == 0.0, 0.0, x)
    u = x_clean.to(tl.uint32, bitcast=True)
    neg = (u & tl.full([], 0x80000000, tl.uint32)) != 0
    key = tl.where(neg, u ^ tl.full([], 0xFFFFFFFF, tl.uint32), u ^ tl.full([], 0x80000000, tl.uint32))
    return tl.where(is_nan, tl.full([], 0xFFFFFFFF, tl.uint32), key)


@triton.jit
def _shortlist_topk_stage1(Logits, OutPacked, row_stride, V, CHUNKS: tl.constexpr, BLOCK: tl.constexpr, K: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    chunk = tl.program_id(1).to(tl.int64)
    offs = tl.arange(0, BLOCK)
    cols = chunk * BLOCK + offs
    valid = cols < V
    x = tl.load(Logits + row * row_stride + cols, mask=valid, other=-float("inf")).to(tl.float32)
    key = tl.where(valid, _f32_to_order_u32(x), tl.full([], 0, tl.uint32))
    inv_col = tl.where(valid, tl.full([], 0xFFFFFFFF, tl.uint32) - cols.to(tl.uint32), tl.full([], 0, tl.uint32))
    packed = (key.to(tl.uint64) << 32) | inv_col.to(tl.uint64)
    sorted_p = tl.sort(packed, descending=True)
    k_mask = offs < K
    tl.store(OutPacked + (row * CHUNKS + chunk) * K + offs, sorted_p, mask=k_mask)


@triton.jit
def _shortlist_topk_stage2(InPacked, Logits, OutVals, OutIds, row_stride, TOTAL: tl.constexpr,
                           BLOCK: tl.constexpr, K: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK)
    valid = offs < TOTAL
    p = tl.load(InPacked + row * TOTAL + offs, mask=valid, other=tl.full([], 0, tl.uint64))
    sorted_p = tl.sort(p, descending=True)
    k_mask = offs < K
    inv_col = (sorted_p & tl.full([], 0xFFFFFFFF, tl.uint64)).to(tl.uint32)
    idx = (tl.full([], 0xFFFFFFFF, tl.uint32) - inv_col).to(tl.int64)
    val = tl.load(Logits + row * row_stride + idx, mask=k_mask, other=-float("inf")).to(tl.float32)
    tl.store(OutVals + row * K + offs, val, mask=k_mask)
    tl.store(OutIds + row * K + offs, idx, mask=k_mask)


@triton.jit
def _apply_shortlist_values_kernel(PredecessorW, Projected, SuccessorW, Predecessor, Unary, Ids, OutValues,
                                   pred_w_stride, proj_b_stride, proj_p_stride, succ_w_stride,
                                   unary_b_stride, unary_p_stride, ids_b_stride, ids_p_stride,
                                   out_stride, position,
                                   RANK: tl.constexpr, K: tl.constexpr, BLOCK_R: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    k_idx = tl.program_id(1).to(tl.int64)
    r_offs = tl.arange(0, BLOCK_R)
    r_valid = r_offs < RANK
    pred_id = tl.load(Predecessor + row).to(tl.int64)
    p_w = tl.load(PredecessorW + pred_id * pred_w_stride + r_offs, mask=r_valid, other=0.0)
    proj = tl.load(Projected + row * proj_b_stride + position * proj_p_stride + r_offs, mask=r_valid, other=0.0)
    coded = (p_w.to(tl.float32) * proj.to(tl.float32)).to(PredecessorW.dtype.element_ty)
    tok_id = tl.load(Ids + row * ids_b_stride + position * ids_p_stride + k_idx).to(tl.int64)
    succ = tl.load(SuccessorW + tok_id * succ_w_stride + r_offs, mask=r_valid, other=0.0)
    # Match torch.bmm(BF16, BF16) -> BF16 -> float32 + unary.
    corr = tl.sum(succ.to(tl.float32) * coded.to(tl.float32), axis=0).to(PredecessorW.dtype.element_ty).to(tl.float32)
    u = tl.load(Unary + row * unary_b_stride + position * unary_p_stride + k_idx).to(tl.float32)
    tl.store(OutValues + row * out_stride + k_idx, u + corr)


class PreparedCandidateSelector:
    def __init__(self, hidden, weights, *, top_k, session, name):
        self.weights, self.top_k = weights, top_k
        self.projected = torch.zeros((*hidden.shape[:-1], weights["projection"].shape[0]),
                                     dtype=hidden.dtype, device=hidden.device)
        self.unary = torch.empty((*hidden.shape[:-1], top_k), dtype=torch.float32, device=hidden.device)
        self.ids = torch.empty(self.unary.shape, dtype=torch.int64, device=hidden.device)
        self._topk_packed = None
        self.projection = UnquantizedProjection(hidden.flatten(0, -2), weights["projection"],
            self.projected.flatten(0, -2), session=session, name=name + ".hidden")

    def prepare(self, hidden):
        self.projection(hidden.flatten(0, -2))

    def prepare_shortlists(self, logits):
        vocab = logits.shape[-1]
        rows = logits.numel() // vocab
        block1 = 2048 if rows >= 5 else _TOPK_BLOCK1
        chunks = triton.cdiv(vocab, block1)
        total = chunks * self.top_k
        block2 = triton.next_power_of_2(total)
        if (logits.device.type == "cuda" and logits.dtype == torch.float32 and logits.stride(-1) == 1
                and 0 < rows <= 8 and 0 < self.top_k <= 64 and vocab >= block1 and block2 <= 4096):
            flat = logits.reshape(rows, vocab)
            packed = getattr(self, "_topk_packed", None)
            if packed is None or packed.shape != (rows, total) or packed.device != logits.device:
                packed = torch.empty((rows, total), dtype=torch.uint64, device=logits.device)
                self._topk_packed = packed
            torch.library.wrap_triton(_shortlist_topk_stage1)[(rows, chunks)](
                flat, packed, flat.stride(0), vocab,
                CHUNKS=chunks, BLOCK=block1, K=self.top_k,
                num_warps=8, num_stages=1, enable_fp_fusion=False)
            torch.library.wrap_triton(_shortlist_topk_stage2)[(rows,)](
                packed, flat, self.unary.reshape(rows, self.top_k), self.ids.reshape(rows, self.top_k),
                flat.stride(0), TOTAL=total, BLOCK=block2, K=self.top_k,
                num_warps=8, num_stages=1, enable_fp_fusion=False)
            return
        torch.topk(logits, self.top_k, dim=-1, sorted=False, out=(self.unary, self.ids))

    def apply_shortlist_values(self, out_values, predecessor, position):
        pred_w = self.weights["predecessor"]
        succ_w = self.weights["successor"]
        rank = pred_w.shape[1]
        block_r = triton.next_power_of_2(rank)
        if (out_values.device.type == "cuda" and pred_w.stride(-1) == 1 and succ_w.stride(-1) == 1
                and self.projected.stride(-1) == 1 and block_r <= 2048):
            batch = out_values.shape[0]
            torch.library.wrap_triton(_apply_shortlist_values_kernel)[(batch, self.top_k)](
                pred_w, self.projected, succ_w, predecessor, self.unary, self.ids, out_values,
                pred_w.stride(0), self.projected.stride(0), self.projected.stride(1), succ_w.stride(0),
                self.unary.stride(0), self.unary.stride(1), self.ids.stride(0), self.ids.stride(1),
                out_values.stride(0), position,
                RANK=rank, K=self.top_k, BLOCK_R=block_r, num_warps=4, enable_fp_fusion=False)
            return out_values
        coded = pred_w[predecessor] * self.projected[:, position]
        successors = succ_w[self.ids[:, position]]
        correction = torch.bmm(successors, coded.unsqueeze(-1)).squeeze(-1)
        out_values.copy_(self.unary[:, position] + correction.float())
        return out_values

    def apply_shortlist(self, logits, predecessor, position):
        self._correct(logits, predecessor, position, self.unary[:, position], self.ids[:, position])

    def __call__(self, logits, predecessor, position):
        unary, ids = logits.topk(self.top_k, dim=-1, sorted=False)
        self._correct(logits, predecessor, position, unary, ids)

    def _correct(self, logits, predecessor, position, unary, ids):
        coded = self.weights["predecessor"][predecessor] * self.projected[:, position]
        successors = self.weights["successor"][ids]
        correction = torch.bmm(successors, coded.unsqueeze(-1)).squeeze(-1)
        logits.fill_(-torch.inf)
        logits.scatter_(1, ids, unary + correction.float())
