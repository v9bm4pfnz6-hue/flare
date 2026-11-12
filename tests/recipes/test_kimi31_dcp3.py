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
    assert lse_geometry(4, 3) == (128, 8)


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


def test_dcp3_query_sharded_sparse_prefill_splits_over_nine_ranks() -> None:
    from unittest.mock import patch
    import ignition.recipes.kimi3.dsa_prefill as dsap_mod
    from ignition.recipes.kimi3.dcp import RECORD_BYTES, ContextParallel

    class Dummy:
        def __init__(self, *a, **k):
            self.slots = torch.zeros((9, 64, 2048), dtype=torch.int32)
            self.first_rank = 1
            self.args = a
            self.kwargs = k

    weights = {
        'index_query': torch.ones((32 * 128, 1536), dtype=torch.bfloat16),
        'index_norm': torch.ones((128,), dtype=torch.bfloat16),
        'index_bias': torch.zeros((128,), dtype=torch.bfloat16),
    }
    pf_sel = object()
    ctx = ContextParallel(
        shards=ContextShards.on(0, 3, torch.device('cpu')),
        heads=object(), coordinator=object(), peers=torch.zeros((3,), dtype=torch.int64),
        slab=torch.zeros((1024, RECORD_BYTES), dtype=torch.float8_e4m3fn), prefill_layout='query_split',
        index_peers=torch.zeros((3,), dtype=torch.int64), index_slab=torch.zeros((16, 64 * 132), dtype=torch.uint8),
        selections=object(), tp_shards=ContextShards.on(0, 9, torch.device('cpu')), prefill_selections=pf_sel,
    )
    ring9 = SimpleNamespace(world_size=9, gather_capacity=32 << 20)
    with patch.object(dsap_mod, 'prepare_projection', Dummy), \
         patch.object(dsap_mod, 'PreparedAllGather', Dummy), \
         patch.object(dsap_mod, 'PreparedRingGather', Dummy), \
         patch.object(dsap_mod, 'PreparedSparseIndexer', Dummy), \
         patch.object(dsap_mod, 'PreparedDenseMLA', Dummy), \
         patch.object(dsap_mod, 'declare', lambda *a, **k: None), \
         patch.object(dsap_mod.glm_pool, 'plan_queries', lambda *a, **k: SimpleNamespace(request=lambda **kw: None)):
        for rows, exp_slices, exp_ring in ((128, 1, False), (256, 2, False), (512, 4, True)):
            meta = SimpleNamespace(starts=torch.zeros((1,), dtype=torch.int64), lengths=torch.tensor([rows]),
                                   positions=torch.arange(rows, dtype=torch.int64), page_table=torch.zeros((1, 4), dtype=torch.int32))
            p = dsap_mod.PreparedGatheredDSA(
                weights, torch.zeros((rows, 1536), dtype=torch.bfloat16), torch.zeros((rows, 128), dtype=torch.bfloat16),
                torch.zeros((rows, 32), dtype=torch.bfloat16), torch.zeros((rows, 11, RECORD_BYTES), dtype=torch.bfloat16),
                torch.zeros((rows, 11, 512), dtype=torch.bfloat16), torch.zeros((rows,), dtype=torch.int64),
                meta, torch.zeros((4, RECORD_BYTES), dtype=torch.float8_e4m3fn), torch.zeros((16, 64 * 132), dtype=torch.uint8),
                context=ctx, session=object(), coordinator=object(), name=f't{rows}', workspace=object(), buffers={},
                latent=torch.zeros((rows, RECORD_BYTES), dtype=torch.bfloat16), peers=ctx.peers, index_peers=ctx.index_peers,
                eps=1e-6, gather_ring=ring9 if rows >= 256 else None)
            assert p.world == 9 and p.num_slices == exp_slices
            assert (p.ring_gather is not None) == exp_ring
            if not exp_ring:
                assert p.gather.kwargs['runtime'] is pf_sel


def test_dcp3_sparse_prefill_identity_pages_outlive_disposable_scratch() -> None:
    """Package export stores nothing for decoder scratch and a native process restores it zero-filled.

    The sliced selectors read one identity index page table per geometry in every layer and graph. A zero
    table resolves every 64-key index page to page 0, so a prompt beyond 2,048 context tokens selects by the
    keys of its first 64 positions. The context owns the table, outside every decoder buffer dictionary.
    """
    from unittest.mock import patch
    import ignition.recipes.kimi3.dsa_prefill as dsap_mod
    from ignition.preparation.disposable import storage_ranges
    from ignition.recipes.kimi3.dcp import RECORD_BYTES, ContextParallel
    from ignition.recipes.kimi3.decoder import DecoderStorage

    class Dummy:
        def __init__(self, *a, **k):
            self.slots = torch.zeros((9, 64, 2048), dtype=torch.int32)
            self.first_rank = 1
            self.args = a
            self.kwargs = k

    weights = {
        'index_query': torch.ones((32 * 128, 1536), dtype=torch.bfloat16),
        'index_norm': torch.ones((128,), dtype=torch.bfloat16),
        'index_bias': torch.zeros((128,), dtype=torch.bfloat16),
    }
    index_pages = 16
    ctx = ContextParallel(
        shards=ContextShards.on(0, 3, torch.device('cpu')),
        heads=object(), coordinator=object(), peers=torch.zeros((3,), dtype=torch.int64),
        slab=torch.zeros((1024, RECORD_BYTES), dtype=torch.float8_e4m3fn), prefill_layout='query_split',
        index_peers=torch.zeros((3,), dtype=torch.int64),
        index_slab=torch.zeros((index_pages, 64 * 132), dtype=torch.uint8),
        selections=object(), tp_shards=ContextShards.on(0, 9, torch.device('cpu')), prefill_selections=object(),
    )
    ring9 = SimpleNamespace(world_size=9, gather_capacity=32 << 20)
    # The dictionaries the decoder hands its sparse layers: scratch[kind]["selection"] (decoder.py, attention.py).
    storage = DecoderStorage(scratch={}, hidden_columns=torch.zeros(1), latent_begin=torch.zeros(1))
    buffers = storage.scratch.setdefault('dsa', {}).setdefault('selection', {})
    prepared = []
    with patch.object(dsap_mod, 'prepare_projection', Dummy), \
         patch.object(dsap_mod, 'PreparedAllGather', Dummy), \
         patch.object(dsap_mod, 'PreparedRingGather', Dummy), \
         patch.object(dsap_mod, 'PreparedSparseIndexer', Dummy), \
         patch.object(dsap_mod, 'PreparedDenseMLA', Dummy), \
         patch.object(dsap_mod, 'declare', lambda *a, **k: None), \
         patch.object(dsap_mod.glm_pool, 'plan_queries', lambda *a, **k: SimpleNamespace(request=lambda **kw: None)):
        for rows in (512, 512, 128, 128):
            meta = SimpleNamespace(starts=torch.zeros((1,), dtype=torch.int64), lengths=torch.tensor([rows]),
                                   positions=torch.arange(rows, dtype=torch.int64), page_table=torch.zeros((1, 4), dtype=torch.int32))
            prepared.append(dsap_mod.PreparedGatheredDSA(
                weights, torch.zeros((rows, 1536), dtype=torch.bfloat16), torch.zeros((rows, 128), dtype=torch.bfloat16),
                torch.zeros((rows, 32), dtype=torch.bfloat16), torch.zeros((rows, 11, RECORD_BYTES), dtype=torch.bfloat16),
                torch.zeros((rows, 11, 512), dtype=torch.bfloat16), torch.zeros((rows,), dtype=torch.int64),
                meta, torch.zeros((4, RECORD_BYTES), dtype=torch.float8_e4m3fn), torch.zeros((16, 64 * 132), dtype=torch.uint8),
                context=ctx, session=object(), coordinator=object(), name=f't{rows}-{len(prepared)}', workspace=object(),
                buffers=buffers, latent=torch.zeros((rows, RECORD_BYTES), dtype=torch.bfloat16), peers=ctx.peers,
                index_peers=ctx.index_peers, eps=1e-6, gather_ring=ring9 if rows >= 256 else None))
    disposable = dict(storage_ranges(storage.scratch_tensors()))
    assert disposable
    for p in prepared:
        assert p.pages.dtype == torch.int32 and p.pages.is_contiguous()
        assert torch.equal(p.pages, torch.arange(index_pages, dtype=torch.int32)[None].expand(p.local_rows, -1))
        # Every sliced selector of the stage reads that table.
        assert p.slice_selectors and all(selector.args[3] is p.pages for selector in p.slice_selectors)
        # The stage's own execution buffers are scratch; the table is not.
        assert p.owned_q_fp8.untyped_storage().data_ptr() in disposable
        assert p.pages.untyped_storage().data_ptr() not in disposable
    # One table per geometry: layers and graphs of equal slice rows share it, other slice rows do not.
    assert prepared[0].local_rows == 16 and prepared[2].local_rows == 15
    assert prepared[0].pages is prepared[1].pages and prepared[2].pages is prepared[3].pages
    assert prepared[0].pages is not prepared[2].pages
    assert all(p.pages is table for p in prepared for key, table in ctx.constants.items()
               if key == ("index_identity_pages", p.local_rows, index_pages))
    assert len(ctx.constants) == 2


from tests.triton_interpreter import interpreted, run_interpreted


def test_dcp3_selection_metadata_and_slot_parity_interpreted() -> None:
    run_interpreted(__file__, 3, "test_dcp3_selection_interpreted", "test_dcp3_pull_context_matches_dcp9_interpreted", "test_dcp3_prefill_fusions_interpreted")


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


@interpreted
def test_dcp3_prefill_fusions_interpreted() -> None:
    import torch
    from ignition.components.fp8_indexer import _write_keys
    from ignition.recipes.kimi3.config import PAGE_TOKENS
    from ignition.recipes.kimi3.dcp import ContextShards, compute_token_slots, pull_index_context
    from ignition.recipes.kimi3.dsa_prefill import _layer_norm_128_bf16, _layernorm128_write_two_pools
    from ignition.recipes.kimi3.pointwise import rms_norm_columns, unpack_ring_and_rms_norm_qkv
    from ignition.recipes.kimi3.routing import _copy_slot_blocks

    torch.manual_seed(919)
    toks = 260
    key_in = torch.randn((toks, 128), dtype=torch.bfloat16) * 5.0
    nw = torch.randn((128,), dtype=torch.bfloat16)
    nb = torch.randn((128,), dtype=torch.bfloat16)
    key_ref = torch.empty_like(key_in)
    _layer_norm_128_bf16[(toks,)](key_in, nw, nb, key_ref, key_in.stride(0), key_ref.stride(0), 1e-6, num_warps=4)
    pos = torch.arange(toks, dtype=torch.int64)
    ref_slab = torch.zeros(((toks + 63) // 64, 64 * 132), dtype=torch.uint8)
    torch.library.wrap_triton(_write_keys)[(toks,)](
        key_ref, ref_slab.view(torch.float8_e4m3fn), ref_slab.view(torch.float32), pos, ref_slab.stride(0), False, num_warps=4)

    perm = torch.tensor([2, 0, 1], dtype=torch.int32)
    tok_table = perm[None, :].expand(toks, -1).contiguous()
    caches = [torch.zeros((6, 64 * 132), dtype=torch.uint8) for _ in range(3)]
    for rk in range(3):
        sh = ContextShards.on(rk, 3, torch.device('cpu'))
        slots = torch.empty((toks,), dtype=torch.int64)
        compute_token_slots(pos, tok_table, sh, slots)
        assert torch.equal(slots, sh.token_slots(pos, tok_table))
        k_out = torch.empty_like(key_ref)
        slab_b = torch.zeros_like(ref_slab)
        _layernorm128_write_two_pools[(toks,)](
            key_in, nw, nb, k_out, key_in.stride(0), k_out.stride(0),
            caches[rk].view(torch.float8_e4m3fn), caches[rk].view(torch.float32), slots, caches[rk].stride(0),
            slab_b.view(torch.float8_e4m3fn), slab_b.view(torch.float32), pos, slab_b.stride(0), 1e-6, num_warps=4)
        assert torch.equal(slab_b, ref_slab)
    ptrs = torch.tensor([c.data_ptr() for c in caches], dtype=torch.int64)
    got_idx = torch.zeros_like(ref_slab)
    pull_index_context(ptrs, perm, torch.tensor([toks], dtype=torch.int64), got_idx, ContextShards.on(0, 3, torch.device('cpu')))
    assert torch.equal(got_idx, ref_slab)

    ring = torch.randn((9, 5, 256), dtype=torch.bfloat16)
    qw, kvw = torch.randn((1536,), dtype=torch.bfloat16), torch.randn((512,), dtype=torch.bfloat16)
    qi, ki = torch.empty((5, 9 * 176), dtype=torch.bfloat16), torch.empty((5, 9 * 64), dtype=torch.bfloat16)
    _copy_slot_blocks(qi, ring[:, :, :176], 176, 2)
    _copy_slot_blocks(ki, ring[:, :, 176:240], 64, 2)
    q_ref, l_ref = torch.empty((5, 1536), dtype=torch.bfloat16), torch.empty((5, 576), dtype=torch.bfloat16)
    rms_norm_columns(qi[:, :1536], qw, q_ref, 1e-6)
    rms_norm_columns(ki[:, :512], kvw, l_ref[:, :512], 1e-6)
    l_ref[:, 512:].copy_(ki[:, 512:576])
    q_got, l_got = torch.empty_like(q_ref), torch.empty_like(l_ref)
    unpack_ring_and_rms_norm_qkv(ring, 2, 176, 64, qw, kvw, q_got, l_got, 1e-6)
    assert torch.equal(q_got.view(torch.int16), q_ref.view(torch.int16))
    assert torch.equal(l_got.view(torch.int16), l_ref.view(torch.int16))
