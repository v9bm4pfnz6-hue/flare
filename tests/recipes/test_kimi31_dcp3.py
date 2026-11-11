# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
import pytest
import torch

from ignition import planning
from ignition.errors import UsageError
from ignition.preparation.collectives import _tuning_results, _validate_subgroup_partition
from ignition.recipes.kimi3.bootstrap import PreparationConfig
from ignition.recipes.kimi3.dcp import TP9_DCP3_GROUPS, ContextShards, dcp_groups, lse_geometry
from ignition.recipes.kimi31.recipe import RECIPE


def test_tp9_dcp3_groups_align_with_switch_tree() -> None:
    groups = dcp_groups(9, 3)
    assert groups == TP9_DCP3_GROUPS == ((0, 1, 8), (2, 3, 7), (4, 5, 6))
    assert sorted(rk for grp in groups for rk in grp) == list(range(9))
    # Ranks {0,1,2,3,8} sit on the Left subtree and {4,5,6,7} on the Right subtree.
    side = lambda rk: 1 if 4 <= rk < 8 else 0
    cross_copies = sum(side(a) != side(b) for grp in groups for a in grp for b in grp if a != b)
    # Groups (0,1,8) and (4,5,6) stay 100% on one side; only (2,3)<->7 crosses (4 directed copies total vs 40 on DCP9).
    assert cross_copies == 4
    with pytest.raises(ValueError):
        dcp_groups(9, 4)
    assert lse_geometry(4, 3) == (256, 8)


def test_planning_and_preparation_config_scale_page_tokens_for_dcp3() -> None:
    gpus = tuple(
        planning.Gpu(index=i, name='RTX PRO 6000', uuid=f'GPU-{i}', total_bytes=96 << 30, free_bytes=94 << 30, capability=(12, 0))
        for i in range(9)
    )
    from dataclasses import replace
    ckpt = replace(RECIPE.checkpoints[0], device_bytes=709 << 30)
    spec = replace(RECIPE.speculation, method='dflash2')
    p_dcp9 = planning.plan(
        RECIPE, ckpt, gpus, selected=tuple(range(9)), concurrency=4, reserve_bytes=384 << 20,
        speculation=spec, language_model_only=True, online_mxfp8=True,
    )
    p_dcp3 = planning.plan(
        RECIPE, ckpt, gpus, selected=tuple(range(9)), concurrency=4, reserve_bytes=384 << 20,
        speculation=spec, context_parallel_size=3, language_model_only=True, online_mxfp8=True,
    )
    assert p_dcp9.page_tokens == 1152 and p_dcp9.effective_context_parallel_size == 9
    assert p_dcp3.page_tokens == 384 and p_dcp3.effective_context_parallel_size == 3
    assert p_dcp3.fits and p_dcp3.context == 1048576
    assert p_dcp3.to_dict()['context_parallel_size'] == 3

    with pytest.raises(UsageError, match='divide tensor-parallel size'):
        planning.plan(
            RECIPE, ckpt, gpus, selected=tuple(range(9)), concurrency=4, reserve_bytes=0,
            speculation=spec, context_parallel_size=4, language_model_only=True, online_mxfp8=True,
        )
    with pytest.raises(UsageError, match='no-context-parallel'):
        planning.plan(
            RECIPE, ckpt, gpus, selected=tuple(range(9)), concurrency=4, reserve_bytes=0,
            speculation=spec, context_parallel=False, context_parallel_size=3, language_model_only=True,
        )

    cfg = PreparationConfig(devices=tuple(range(9)), context_parallel_size=3, vision=False)
    assert cfg.dcp_world == 3 and cfg.page_tokens == 384


def test_subgroup_partition_validation_and_tuning_consolidation() -> None:
    control = tuple(range(9))
    rank_to_grp = {rk: grp for grp in TP9_DCP3_GROUPS for rk in grp}
    _validate_subgroup_partition(control, [rank_to_grp[rk] for rk in control], 'collective preparation')
    _validate_subgroup_partition(control, [control for _ in control], 'collective preparation')

    # Disagreeing subgroup declaration inside a group must fail.
    bad = [rank_to_grp[rk] for rk in control]
    bad[8] = (0, 1, 7)
    with pytest.raises(ValueError):
        _validate_subgroup_partition(control, bad, 'collective preparation')

    # Subgroup tuning consolidates per subgroup and filters to local_rank.
    contribs = [
        SimpleNamespace(key='ag', ranks=rank_to_grp[rk], finalist_policy=None,
                        assignment=f'cfg-{rank_to_grp[rk][0]}', latency_us=10.0 + rk, candidate_index=rk)
        for rk in control
    ]
    r_g0 = _tuning_results(contribs, local_rank=8)
    r_g1 = _tuning_results(contribs, local_rank=7)
    assert len(r_g0) == 1 and r_g0[0].ranks == (0, 1, 8) and r_g0[0].assignment == 'cfg-0'
    assert len(r_g1) == 1 and r_g1[0].ranks == (2, 3, 7) and r_g1[0].assignment == 'cfg-2'


from tests.triton_interpreter import interpreted, run_interpreted


def test_dcp3_selection_metadata_and_slot_parity_interpreted() -> None:
    run_interpreted(__file__, 2, "test_dcp3_selection_interpreted", "test_dcp3_pull_context_matches_dcp9_interpreted")


@interpreted
def test_dcp3_selection_interpreted() -> None:
    import torch
    from types import SimpleNamespace
    from ignition.recipes.kimi3.dcp import ContextShards, TP9_DCP3_GROUPS
    from ignition.recipes.kimi3.selection import PreparedSelectionMetadata

    rows, width = 6, 16
    table = torch.randint(0, 40, (rows, width), dtype=torch.int32)
    positions = torch.tensor([0, 1, 2, 383, 384, 2047], dtype=torch.int64)
    meta = SimpleNamespace(token_page_table=table, positions=positions)

    # Across every 3-rank DCP group, each global position >= 0 is owned by exactly ONE member,
    # and all 3 groups assign identical local physical slots and visible token counts.
    group_Reference = None
    for grp in TP9_DCP3_GROUPS:
        slots_by_lane = []
        lengths_by_lane = []
        for dcp_rk, _tp_rk in enumerate(grp):
            shards = ContextShards.on(dcp_rk, 3, torch.device('cpu'))
            psm = PreparedSelectionMetadata(meta, shards, rows=rows, device=torch.device('cpu'), slice_rows=4)
            out = psm()
            assert torch.equal(out.slots, shards.token_slots(positions, table))
            assert torch.equal(out.lengths, shards.local_tokens((positions + 1).clamp_min(0)).to(torch.int32))
            slots_by_lane.append(out.slots)
            lengths_by_lane.append(out.lengths)
        stacked_slots = torch.stack(slots_by_lane, dim=0)
        # Exactly one lane in the 3-rank group owns each live position!
        assert torch.all((stacked_slots >= 0).sum(dim=0) == 1)
        # Sum of local_tokens across the 3 lanes equals positions + 1!
        assert torch.equal(torch.stack(lengths_by_lane, dim=0).sum(dim=0).long(), positions + 1)
        if group_Reference is None:
            group_Reference = stacked_slots
        else:
            assert torch.equal(stacked_slots, group_Reference)


@interpreted
def test_dcp3_pull_context_matches_dcp9_interpreted() -> None:
    import torch
    from ignition.recipes.kimi3.config import PAGE_TOKENS
    from ignition.recipes.kimi3.dcp import RECORD_BYTES, ContextShards, TP9_DCP3_GROUPS, pull_context, write_records

    torch.manual_seed(777)
    total_tokens = 1500
    latent = torch.randn((total_tokens, RECORD_BYTES), dtype=torch.bfloat16) * 20.0
    positions = torch.arange(total_tokens, dtype=torch.int64)
    window = torch.tensor([0, total_tokens], dtype=torch.int64)

    # Reference ground-truth slab written directly at global positions
    expected_slab = torch.zeros((total_tokens, RECORD_BYTES), dtype=torch.float8_e4m3fn)
    write_records(latent, positions, expected_slab)

    # DCP3: 384 global tokens per page -> 4 pages cover 1500 tokens
    num_pages_3 = 5
    page_table_3 = torch.tensor([3, 1, 4, 0, 2], dtype=torch.int32)
    tok_table_3 = page_table_3[None, :].expand(total_tokens, -1)
    for grp in TP9_DCP3_GROUPS:
        caches = [torch.zeros((num_pages_3, PAGE_TOKENS, RECORD_BYTES), dtype=torch.float8_e4m3fn) for _ in range(3)]
        for dcp_rk in range(3):
            shards = ContextShards.on(dcp_rk, 3, torch.device('cpu'))
            slots = shards.token_slots(positions, tok_table_3)
            write_records(latent, slots, caches[dcp_rk])
        ptrs = torch.tensor([c.data_ptr() for c in caches], dtype=torch.int64)
        got_slab = torch.zeros((total_tokens, RECORD_BYTES), dtype=torch.float8_e4m3fn)
        pull_context(ptrs, page_table_3, window, got_slab.view(torch.int32), ContextShards.on(0, 3, torch.device('cpu')))
        assert torch.equal(got_slab.view(torch.uint8), expected_slab.view(torch.uint8))
