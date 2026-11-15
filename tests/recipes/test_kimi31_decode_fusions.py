# SPDX-License-Identifier: Apache-2.0
"""Triton interpreter and SM120 lowering checks for Kimi K3.1 decode fusions."""

import torch
import triton
import triton.language as tl

from tests.triton_interpreter import INTERPRETED, interpreted, run_interpreted

if INTERPRETED:
    @triton.jit
    def _div_rn(a, b):
        return a / b

    @triton.jit
    def _cos(v):
        return tl.cos(v)

    @triton.jit
    def _sin(v):
        return tl.sin(v)


def test_kimi31_decode_fusions_in_triton_interpreter():
    run_interpreted(__file__, 4,
                    "test_interpreted_select_share_and_records",
                    "test_interpreted_unpack_qkv_and_write_records_rope",
                    "test_interpreted_layernorm_widen_and_dflash_rms_norm",
                    "test_interpreted_rotary_pair_and_context_5layers")


@interpreted
def test_interpreted_select_share_and_records():
    from ignition.components.candidate_share import _select_share, _select_share_and_records
    from ignition.components.distributed_topk import _records

    torch.manual_seed(101)
    rows, world, topk = 3, 3, 512
    block = triton.next_power_of_2(topk)
    keys = torch.randint(-6, 6, (rows, world * topk), dtype=torch.int32).float() * 0.5
    keys[0, ::7] = -float("inf")
    top_vals = torch.topk(keys, k=topk, dim=1, largest=True).values
    positions = torch.tensor([4096, 90, -1], dtype=torch.int64)
    pages = torch.randint(0, 16, (rows, 16), dtype=torch.int32)
    for rk in range(world):
        rank_t = torch.tensor([rk], dtype=torch.int64)
        scores = keys[:, rk * topk:(rk + 1) * topk].contiguous()
        indices = torch.randperm(topk * 2)[:topk].to(torch.int32).unsqueeze(0).repeat(rows, 1).contiguous()
        indices[scores == -float("inf")] = -1
        selected = torch.empty((rows, topk), dtype=torch.int32)
        _select_share[(rows,)](top_vals, keys, indices, scores, rank_t, selected, scores.stride(0), topk, world, block)
        phys_ref = torch.empty((rows, topk), dtype=torch.int32)
        cnt_ref = torch.empty((rows,), dtype=torch.int32)
        _records[(rows,)](selected, positions, pages, rank_t, phys_ref, cnt_ref,
                          selected.stride(0), selected.stride(1), positions.stride(0),
                          pages.stride(0), pages.stride(1), topk, pages.shape[1], world, 128, block, True, 0)
        phys_fus = torch.empty((rows, topk), dtype=torch.int32)
        cnt_fus = torch.empty((rows,), dtype=torch.int32)
        _select_share_and_records[(rows,)](
            top_vals, keys, indices, scores, rank_t, positions, pages, phys_fus, cnt_fus,
            indices.stride(0), positions.stride(0), pages.stride(0), pages.stride(1),
            topk, pages.shape[1], world, 128, block)
        assert torch.equal(cnt_ref, cnt_fus)
        assert torch.equal(phys_ref, phys_fus)


@interpreted
def test_interpreted_unpack_qkv_and_write_records_rope():
    from ignition.recipes.kimi3.dcp import _write_records, write_records
    from ignition.recipes.kimi3.pointwise import (
        _unpack_norm_kv_and_tail,
        _unpack_norm_q,
        _unpack_norm_qkv_and_tail,
    )

    torch.manual_seed(102)
    rows, world, local_q, local_kv, width = 4, 9, 176, 64, 240
    gathered = torch.randn(rows, world, width, dtype=torch.bfloat16)
    qw = torch.randn(1536, dtype=torch.bfloat16)
    kvw = torch.randn(512, dtype=torch.bfloat16)
    q_ref = torch.empty(rows, 1536, dtype=torch.bfloat16)
    lat_ref = torch.empty(rows, 576, dtype=torch.bfloat16)
    q_new = torch.empty_like(q_ref)
    lat_new = torch.empty_like(lat_ref)
    _unpack_norm_q[(rows,)](gathered, qw, q_ref, gathered.stride(0), gathered.stride(1), q_ref.stride(0), 1e-5, local_q, 1536, 2048)
    _unpack_norm_kv_and_tail[(rows,)](gathered, kvw, lat_ref, gathered.stride(0), gathered.stride(1), lat_ref.stride(0), 1e-5, local_q, local_kv, 512, 64, 512)
    _unpack_norm_qkv_and_tail[(rows, 2)](gathered, qw, kvw, q_new, lat_new, gathered.stride(0), gathered.stride(1), q_new.stride(0), lat_new.stride(0), 1e-5, local_q, local_kv, 1536, 512, 64, 2048, 512)
    assert torch.equal(q_ref.view(torch.int16), q_new.view(torch.int16))
    assert torch.equal(lat_ref.view(torch.int16), lat_new.view(torch.int16))

    slots = torch.tensor([2, -1, 0, 9], dtype=torch.int64)
    tbl_ref = torch.zeros(16, 576, dtype=torch.float8_e4m3fn)
    tbl_new = torch.zeros_like(tbl_ref)
    query = torch.randn(rows, 11, 192, dtype=torch.bfloat16)
    abs_ref = torch.randn(rows, 11, 576, dtype=torch.bfloat16)
    abs_new = abs_ref.clone()
    _write_records[(rows,)](lat_ref, slots, tbl_ref[:, None], lat_ref.stride(0), tbl_ref[:, None].stride(0), 576, 1, 1024)
    abs_ref[:, :, 512:].copy_(query[:, :, 128:])
    write_records(lat_ref, slots, tbl_new, rope_src=query[:, :, 128:], rope_dst=abs_new[:, :, 512:])
    assert torch.equal(tbl_ref.view(torch.uint8), tbl_new.view(torch.uint8))
    assert torch.equal(abs_ref.view(torch.int16), abs_new.view(torch.int16))


@interpreted
def test_interpreted_layernorm_widen_and_dflash_rms_norm():
    from ignition.components.dflash2 import _dflash_rms_norm_kernel
    from ignition.recipes.kimi3.dsa import _layernorm128_write_keys
    from ignition.recipes.kimi3.pointwise import rms_norm_columns

    tl.math.div_rn = _div_rn
    torch.manual_seed(103)
    rows = 4
    kin = torch.randn(rows, 128, dtype=torch.bfloat16)
    nw = torch.randn(128, dtype=torch.bfloat16)
    nb = torch.randn(128, dtype=torch.bfloat16)
    kout1 = torch.empty_like(kin)
    kout2 = torch.empty_like(kin)
    ic1 = torch.zeros(2, 64 * 132, dtype=torch.uint8)
    ic2 = torch.zeros_like(ic1)
    islots = torch.tensor([0, 1, -1, 3], dtype=torch.int64)
    hwin = torch.randn(rows, 32, dtype=torch.bfloat16)
    hwout = torch.full((rows, 32), -99.0, dtype=torch.float32)
    _layernorm128_write_keys[(rows,)](kin, nw, nb, kout1, ic1.view(torch.float8_e4m3fn), ic1.view(torch.float32), islots,
        hwin, hwout, kin.stride(0), kout1.stride(0), ic1.stride(0), hwin.stride(0), hwout.stride(0), 1e-5, False, False, 32)
    _layernorm128_write_keys[(rows,)](kin, nw, nb, kout2, ic2.view(torch.float8_e4m3fn), ic2.view(torch.float32), islots,
        hwin, hwout, kin.stride(0), kout2.stride(0), ic2.stride(0), hwin.stride(0), hwout.stride(0), 1e-5, False, True, 32)
    assert torch.equal(kout1.view(torch.int16), kout2.view(torch.int16))
    assert torch.equal(ic1, ic2)
    assert torch.equal(hwin.float().view(torch.int32), hwout.view(torch.int32))

    x = torch.randn(4, 1024, dtype=torch.bfloat16)
    w = torch.randn(1024, dtype=torch.bfloat16)
    idx = torch.tensor([3, 1], dtype=torch.int64)
    ref_p = torch.empty_like(x)
    rms_norm_columns(x, w, ref_p, 1e-5)
    out_p = torch.empty_like(x)
    _dflash_rms_norm_kernel[(4,)](x, w, x, out_p, x.stride(0), out_p.stride(0), 1e-5, False, 1024, 1024)
    assert torch.equal(ref_p.view(torch.int16), out_p.view(torch.int16))
    ref_i = torch.empty(2, 1024, dtype=torch.bfloat16)
    rms_norm_columns(x[idx], w, ref_i, 1e-5)
    out_i = torch.empty_like(ref_i)
    _dflash_rms_norm_kernel[(2,)](x, w, idx, out_i, x.stride(0), out_i.stride(0), 1e-5, True, 1024, 1024)
    assert torch.equal(ref_i.view(torch.int16), out_i.view(torch.int16))


@interpreted
def test_interpreted_rotary_pair_and_context_5layers():
    from triton.language.extra.cuda import libdevice
    from ignition.recipes.kimi3.dcp import write_records
    from ignition.recipes.kimi3.latent_dspark import _rotate_yarn, _rotate_yarn_pair_copy
    from ignition.recipes.kimi3.pointwise import rms_norm_columns
    from ignition.recipes.kimi31.dflash import _context_5layers_kernel

    libdevice.cos = _cos
    libdevice.sin = _sin
    torch.manual_seed(104)
    freqs = 1.0 / (10000.0 ** (torch.arange(0, 64, 2, dtype=torch.float32) / 64.0))
    pos = torch.tensor([0, 19, 250000, -1], dtype=torch.int64)
    q1 = torch.randn(4, 11, 192, dtype=torch.bfloat16)
    q2 = q1.clone()
    l1 = torch.randn(4, 576, dtype=torch.bfloat16)
    l2 = l1.clone()
    a1 = torch.randn(4, 11, 576, dtype=torch.bfloat16)
    a2 = a1.clone()
    _rotate_yarn[(4, 11)](q1, pos, freqs, q1.stride(0), q1.stride(1), 128, 1.15)
    _rotate_yarn[(4, 1)](l1, pos, freqs, l1.stride(0), 0, 512, 1.15)
    a1[:, :, 512:].copy_(q1[:, :, 128:])
    _rotate_yarn_pair_copy[(4, 12)](q2, l2, a2, pos, freqs, q2.stride(0), q2.stride(1), l2.stride(0), a2.stride(0), a2.stride(1), 11, 128, 512, 512, 1.15)
    assert torch.equal(q1.view(torch.int16), q2.view(torch.int16))
    assert torch.equal(l1.view(torch.int16), l2.view(torch.int16))
    assert torch.equal(a1.view(torch.int16), a2.view(torch.int16))

    kv_all = (torch.randn(4, 9 * 320) * 4.0).bfloat16()
    ws = [torch.randn(512, dtype=torch.bfloat16) for _ in range(5)]
    hs_ref = [torch.zeros(2, 1024, 576, dtype=torch.float8_e4m3fn) for _ in range(5)]
    hs_new = [torch.zeros(2, 1024, 576, dtype=torch.float8_e4m3fn) for _ in range(5)]
    cslots = torch.tensor([1025, -1, 0, 1500], dtype=torch.int64)
    kv_view = kv_all.view(4, 9, 320)[:, :, :5 * 64].view(4, 9, 5, 64)
    lat_tmp = torch.zeros(4, 576, dtype=torch.bfloat16)
    for idx in range(5):
        lat_tmp.view(4, 9, 64).copy_(kv_view[:, :, idx])
        rms_norm_columns(lat_tmp[:, :512], ws[idx], lat_tmp[:, :512], 1e-5)
        _rotate_yarn[(4, 1)](lat_tmp, pos, freqs, lat_tmp.stride(0), 0, 512, 1.15)
        write_records(lat_tmp, cslots, hs_ref[idx])
    _context_5layers_kernel[(4, 5)](
        kv_all, pos, cslots, freqs, *ws, *hs_new,
        kv_all.stride(0), 320, hs_new[0].stride(0), 1e-5, 64, 1024, 1.15)
    for idx in range(5):
        assert torch.equal(hs_ref[idx].view(torch.uint8), hs_new[idx].view(torch.uint8))
