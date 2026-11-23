from dataclasses import replace

import pytest

from ignition import planning
from ignition.errors import UsageError
from ignition.recipes.kimi31.recipe import RECIPE


def test_pcp_preserves_dcp_geometry_and_accounts_for_replicas():
    cards = tuple(planning.Gpu(i, "RTX PRO 6000", f"GPU-{i}", 96 << 30, 94 << 30, (12, 0)) for i in range(9))
    checkpoint = replace(RECIPE.checkpoints[0], device_bytes=709 << 30)
    settings = dict(selected=tuple(range(9)), concurrency=4, reserve_bytes=384 << 20,
                    speculation=None, prefill_chunk=4608, context_parallel_size=3, online_mxfp8=True,
                    prefill_gather="ring", prefill_reduction="bf16-direct")
    control = planning.plan(RECIPE, checkpoint, cards, **settings)
    candidate = planning.plan(RECIPE, checkpoint, cards, prefill_context_parallel_size=9, **settings)
    assert control.prefill_context_parallel_size == 1 and candidate.prefill_context_parallel_size == 9
    assert control.page_tokens == candidate.page_tokens == 384
    # Default K3.1 online_mxfp8_scope is kda-input, keeping PCP9 q_b in pure BF16.
    assert candidate.weights_bytes - control.weights_bytes == 24 * (96*192*1536*2 + 96*256*512*2)
    assert candidate.graph_bytes - control.graph_bytes == 32 << 20
    # Scope "all" retains MXFP8 q_b replica accounting.
    control_all = planning.plan(RECIPE, checkpoint, cards, online_mxfp8_scope="all", **settings)
    candidate_all = planning.plan(RECIPE, checkpoint, cards, online_mxfp8_scope="all",
                                  prefill_context_parallel_size=9, **settings)
    assert candidate_all.weights_bytes - control_all.weights_bytes == 24 * (96*192*1536*33//32 + 96*256*512*2)
    # DCP9 + PCP9 is now supported; DCP1 + PCP9 remains rejected.
    dcp9_pcp9 = planning.plan(RECIPE, checkpoint, cards, **dict(settings, context_parallel_size=9),
                              prefill_context_parallel_size=9)
    assert dcp9_pcp9.page_tokens == 128 * 9 and dcp9_pcp9.prefill_context_parallel_size == 9
    with pytest.raises(UsageError, match="DCP3 or DCP9"):
        planning.plan(RECIPE, checkpoint, cards, **dict(settings, context_parallel_size=1),
                      prefill_context_parallel_size=9)


def test_compact_pcp_buffers_preserve_live_absorbed_queries_and_selected_indices():
    import torch
    from ignition.recipes.kimi3.pcp_prefill import pcp_scratch_views
    owned = 4
    query = torch.full((9*owned,11,192), 13, dtype=torch.bfloat16)
    absorbed = torch.full((9*owned,11,576), 7, dtype=torch.bfloat16)
    selected = torch.full((9*owned,2048), 91, dtype=torch.int32)
    norm, expanded, packets = pcp_scratch_views(query,absorbed,selected,owned)
    assert norm.shape==(owned,1536) and expanded.shape==(owned,96,128) and packets.shape==(9,owned,1408)
    norm.fill_(23)
    packets.fill_(29)
    assert (absorbed.view(-1)[:owned*96*576]==7).all() and (selected[:owned]==91).all()
    expanded.fill_(41)
    assert (query.view(-1)[:expanded.numel()]==41).all()
    assert query.untyped_storage().data_ptr()==expanded.untyped_storage().data_ptr()
    assert absorbed.untyped_storage().data_ptr()==norm.untyped_storage().data_ptr()
    assert selected.untyped_storage().data_ptr()==packets.untyped_storage().data_ptr()


def test_pcp_owned_norm_positions_and_packet_padding():
    # Execute the native Triton entry points using the CPU interpreter in a clean module context.
    import os
    import subprocess
    import sys
    script = """
import torch
from ignition.recipes.kimi3.pcp_prefill import _owner_inputs, _pack_heads
rows, norm_width = 36, 68
norm = torch.arange(rows * norm_width).reshape(rows, norm_width).bfloat16()
positions = torch.arange(rows, dtype=torch.int64) + 32768
positions[-3:] = -1
local = torch.empty((4, norm_width), dtype=norm.dtype)
local_pos = torch.empty((4,), dtype=positions.dtype)
for rank in range(9):
    _owner_inputs[(4,2)](norm, positions, torch.tensor([rank]), local, local_pos, WIDTH=norm_width, BLOCK=64)
    assert torch.equal(local,norm[rank::9]) and torch.equal(local_pos,positions[rank::9])
expanded = (torch.arange(4*96*128).view(4,96,128)%173).bfloat16()
pack = torch.full((9,4,11,128),float('nan'),dtype=torch.bfloat16)
for w in range(2):
    _pack_heads[(18,3)](expanded,pack,w*2,2,ROWS=4,COLS=1408,BLOCK=512,num_warps=4)
for r in range(9):
    h=min(11,96-r*11)
    assert torch.equal(pack[r,:,:h],expanded[:,r*11:r*11+h])
    assert not pack[r,:,h:].count_nonzero()
"""
    subprocess.run([sys.executable, "-B", "-c", script], check=True,
                   env=dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES=""))
