# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Row substreams of the Kimi residual stream against the whole stream.

A prefill graph that handles its rows in two halves mixes each half through `ResidualStream.substream`.
The cases run a sequence of mixes once on the whole stream and once on two substreams, in Triton's
interpreter (tests/triton_interpreter.py), and require identical bits in the running sum, the committed
blocks, both normalized outputs and the compacted mixtures. They cover the substreams' row offsets, their
shared blocks, and the window, zero fill and padding rows of a compacted mixture that both halves write.
Whether the device keeps a row program's arithmetic when the grid is halved is a property of the lowered
programs that these cases do not see.
"""
import torch

from tests.triton_interpreter import interpreted, run_interpreted

HIDDEN, BLOCKS = 320, 5


def test_substream_cases_in_triton_interpreter():
    run_interpreted(__file__, 2, "test_two_substreams_reproduce")


def _state(rows, generator, filled):
    def tensor(*shape):
        return (torch.randn(shape, generator=generator) if filled else torch.zeros(shape)).to(torch.bfloat16)

    return dict(prefix=tensor(rows, HIDDEN), blocks=tensor(rows, BLOCKS, HIDDEN),
                attention_input=torch.zeros((rows, HIDDEN), dtype=torch.bfloat16),
                mlp_input=torch.zeros((rows, HIDDEN), dtype=torch.bfloat16))


def _streams(state, rows, halves):
    from ignition.recipes.kimi3.residual import ResidualStream

    whole = ResidualStream(state["prefix"], state["blocks"], state["attention_input"], split_rows=0)
    if not halves:
        return [(whole, slice(0, rows))]
    half = rows // 2
    return [(whole.substream(0, half), slice(0, half)), (whole.substream(half, rows), slice(half, rows))]


def _assert_equal_bits(actual, expected):
    assert actual.keys() == expected.keys()
    for name, value in expected.items():
        assert torch.equal(actual[name].view(torch.int16), value.view(torch.int16)), name


# Thirty-two rows through nine layers with a block every second layer, as a decoder issues them.
ROWS, BLOCK_LAYERS, LAYERS = 32, 2, 9
MIXTURE_ROWS, WINDOW, ALIGNMENT = 24, 20, 4
# Layer -> live row count of its compacted mixture: a window across both halves with a zeroed tail, the
# last window of a full stream, whose final mixture rows are padding, and fewer live rows than a half.
COUNTS = {1: 21, 4: 32, 7: 5}


def _replay(halves):
    from ignition.recipes.kimi3.residual import ADD, REPLACE

    generator = torch.Generator().manual_seed(2111)

    def values(*shape, dtype=torch.bfloat16):
        return torch.randn(shape, generator=generator).to(dtype)

    state = _state(ROWS, generator, filled=False)
    # Stale contents: the mix writes or zeroes every mixture row.
    mixtures = {layer: torch.full((MIXTURE_ROWS, HIDDEN), 7.0, dtype=torch.bfloat16) for layer in COUNTS}
    streams = _streams(state, ROWS, halves)
    delta, mode = values(ROWS, HIDDEN), REPLACE
    for layer in range(LAYERS):
        committed, boundary = -(-layer // BLOCK_LAYERS), layer % BLOCK_LAYERS == 0
        score, norm = values(HIDDEN, dtype=torch.float32), values(HIDDEN)
        mixture = mixtures.get(layer)
        count = None if mixture is None else torch.tensor([COUNTS[layer]], dtype=torch.int32)
        for stream, rows in streams:
            stream.mix(delta[rows], mode, sources=committed, write=layer // BLOCK_LAYERS if boundary else -1,
                       score=score, norm=norm, eps=1e-6, output_eps=1e-6, mixture=mixture, mixture_count=count,
                       mixture_window=WINDOW, mixture_alignment=ALIGNMENT)
        attended, score, norm = values(ROWS, HIDDEN), values(HIDDEN, dtype=torch.float32), values(HIDDEN)
        for stream, rows in streams:
            stream.mix(attended[rows], REPLACE if boundary else ADD, sources=committed + boundary, write=-1,
                       score=score, norm=norm, eps=1e-6, output_eps=1e-6, output=state["mlp_input"][rows])
        delta, mode = values(ROWS, HIDDEN), ADD
    return dict(state, **{f"mixture{layer}": mixture for layer, mixture in mixtures.items()})


@interpreted
def test_two_substreams_reproduce_a_decoder_sequence():
    whole, halves = _replay(False), _replay(True)
    _assert_equal_bits(halves, whole)
    # The reference exercises what the case is about: five committed blocks, and in the mixtures
    assert bool(whole["blocks"][:, BLOCKS - 1].float().abs().sum() > 0)

    def live(layer):
        return whole[f"mixture{layer}"].float().abs().sum(dim=1) > 0

    # rows 0 to 20 of 21 live rows, on both sides of row 16, then zeros;
    assert live(1)[:21].all() and not live(1)[21:].any()
    # rows 12 to 31 of a full stream, then four padding rows, which the first half's programs zero;
    assert live(4)[:20].all() and not live(4)[20:].any()
    # and five live rows of the first half, then zeros from both halves.
    assert live(7)[:5].all() and not live(7)[5:].any()


@interpreted
def test_two_substreams_reproduce_wide_mixes_of_many_blocks():
    """Halves of 128 rows and four and five committed blocks: the source tile of large prefill graphs."""
    from ignition.recipes.kimi3.residual import ADD

    rows, results = 256, []
    for halves in (False, True):
        generator = torch.Generator().manual_seed(467)
        state = _state(rows, generator, filled=True)
        delta = torch.randn((rows, HIDDEN), generator=generator).to(torch.bfloat16)
        attended = torch.randn((rows, HIDDEN), generator=generator).to(torch.bfloat16)
        scores = torch.randn((2, HIDDEN), generator=generator)
        norms = torch.randn((2, HIDDEN), generator=generator).to(torch.bfloat16)
        streams = _streams(state, rows, halves)
        for stream, part in streams:
            stream.mix(delta[part], ADD, sources=4, write=4, score=scores[0], norm=norms[0], eps=1e-6,
                       output_eps=1e-6)
        for stream, part in streams:
            stream.mix(attended[part], ADD, sources=5, write=-1, score=scores[1], norm=norms[1], eps=1e-6,
                       output_eps=1e-6, output=state["mlp_input"][part])
        results.append(state)
    _assert_equal_bits(results[1], results[0])
