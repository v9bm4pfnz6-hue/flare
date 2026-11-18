import os
import subprocess
import sys
from dataclasses import replace

import pytest

from ignition.recipes.kimi3.bootstrap import PreparationConfig
from ignition.recipes.kimi3.dcp import TP9_DCP3_GROUPS
from ignition.recipes.kimi3.owner_prefill import OwnedMoEInputs


def test_side_layout_is_explicit_and_requires_the_native_full_chunk():
    config = PreparationConfig(
        devices=tuple(range(9)),
        context_parallel_size=3,
        prefill_context_parallel_size=9,
        prefill_gather="ring",
        prefill_reduction="fp32-side-ordered",
        prefill_chunk_size=4608,
        compile_decoder=False,
    )
    assert config.dcp_world == 3
    assert replace(config, prefill_reduction="fp32-side-pipeline").page_tokens == 384
    with pytest.raises(ValueError, match="nine-rank"):
        replace(config, prefill_context_parallel_size=1)
    with pytest.raises(ValueError, match="no-compile"):
        replace(config, compile_decoder=True)


def test_three_group_weight_banks_have_distinct_slots_and_cover_the_tp_shards():
    groups = TP9_DCP3_GROUPS
    for group in range(3):
        remaining = [i for i in range(3) if i != group]
        assert {OwnedMoEInputs.remote_slot(group, s) for s in remaining} == {0, 1}
        assert sorted(
            groups[source][role] for role in range(3) for source in range(3)
        ) == list(range(9))


def test_return_panels_use_ring_owners_and_preserve_raw_router_words():
    # A clean interpreter import also exercises the same reorder used by the GPU graphs.
    program = """
import torch
from ignition.recipes.kimi3.dcp import TP9_DCP3_GROUPS
from ignition.recipes.kimi3.owner_prefill import _unpack_inputs
groups=TP9_DCP3_GROUPS
owners=torch.tensor([next(3*g+i for g,m in enumerate(groups) for i,r in enumerate(m)
                          if r==(c-1)%9) for c in range(9)],dtype=torch.int32)
L,E,I=16,24,32
width=L+E+I
raw=torch.empty((3,1536,width),dtype=torch.int16)
expected=torch.arange(4608*width,dtype=torch.int64).reshape(4608,width).short()
for row in range(4608):
    wave,k=divmod(row,2304)
    slot=int(owners[k//256])
    raw[slot//3,wave*768+(slot%3)*256+k%256]=expected[row]
for wave in range(2):
    down=torch.empty((2304,L),dtype=torch.int16)
    logits=torch.empty((2304,E),dtype=torch.int16)
    shared=torch.empty((2304,I),dtype=torch.int16)
    _unpack_inputs[(2304,)](raw,owners,down,logits,shared,wave,L=L,E2=E,I=I,BLOCK=32,num_warps=4)
    assert torch.equal(torch.cat((down,logits,shared),1),expected[wave*2304:(wave+1)*2304])
"""
    subprocess.run(
        [sys.executable, "-B", "-c", program],
        check=True,
        env=dict(os.environ, CUDA_VISIBLE_DEVICES="", TRITON_INTERPRET="1"),
    )
