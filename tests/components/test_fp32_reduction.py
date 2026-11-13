# SPDX-License-Identifier: Apache-2.0

"""Dedicated FP32 owner-packet reduction channel for the nine-rank vision reduction.

The vision encoder's padded packets are sized by arithmetic, the channel carries FP32
partials with one BF16 rounding in its gather phase, and the wrapper reduces a packet
in place and stores only its BF16 payload rows.
"""

from types import SimpleNamespace

import pytest

from ignition.preparation import collectives
from ignition.preparation.collectives import create_fp32_reduction_runtime


VISION_PATCHES = (256, 1024, 4096, 16384)
VISION_COLUMNS = 1024
FP32_REDUCTION_BYTES = 67_129_344


def padded_rows(rows, world=9):
    """Rows of one graph capacity's owner packet, rounded up to whole owner chunks."""
    return -(-rows // world) * world


def packet_bytes(rows, columns=VISION_COLUMNS, world=9):
    return padded_rows(rows, world) * columns * 4


def test_vision_packet_capacities_pad_to_whole_owner_chunks():
    for patches in VISION_PATCHES:
        rows = padded_rows(patches)
        assert rows % 9 == 0
        assert rows - patches < 9
        nbytes = packet_bytes(patches)
        assert nbytes % (9 * 8 * 4) == 0
        assert nbytes <= FP32_REDUCTION_BYTES
        # Every rank owns the same number of packet elements.
        assert nbytes // 4 // 9 == rows // 9 * VISION_COLUMNS


def test_largest_vision_packet_sets_the_channel_capacity():
    assert padded_rows(16384) == 16_389
    assert packet_bytes(16384) == FP32_REDUCTION_BYTES
    assert FP32_REDUCTION_BYTES % (9 * 8 * 4) == 0
    # The ring's BF16 broadcast stage holds one fully reduced owner chunk; b12x
    # sizes that stage from max_bytes, and the largest packet fills it exactly.
    shard_elems = FP32_REDUCTION_BYTES // 4 // 9
    assert shard_elems == 1_821 * VISION_COLUMNS
    assert FP32_REDUCTION_BYTES // 9 // 2 == shard_elems * 2 == 3_729_408
    # The channel's flag slab plus 2 * (world - 1) aligned shard slots.
    assert FP32_REDUCTION_BYTES % 9 == 0
    assert 256 * 128 + 16 * (FP32_REDUCTION_BYTES // 9) == 119_373_824


@pytest.mark.parametrize("patches", VISION_PATCHES)
def test_fp32_reduction_runtime_builds_a_lossless_bf16_gather_ring(monkeypatch, patches):
    import b12x.comm.pcie as pcie

    calls = []

    class FakeDmaAllReduce:
        def __init__(self, **kwargs):
            calls.append(kwargs)

    monkeypatch.setattr(pcie, "DmaAllReduce", FakeDmaAllReduce)
    monkeypatch.setattr(collectives.dist, "get_world_size", lambda group: 9)
    group, device, ipc = object(), object(), object()

    runtime = create_fp32_reduction_runtime(group, device, max_bytes=packet_bytes(patches), ipc=ipc)

    assert isinstance(runtime, FakeDmaAllReduce)
    assert calls == [dict(exchange_group=group, device=device, max_bytes=packet_bytes(patches),
                          ipc=ipc, fp8="", bf16_gather=True, bf16_first_hop=False)]


@pytest.mark.parametrize("max_bytes", [0, -288, 67_129_344.0, True, 67_129_344 + 16])
def test_fp32_reduction_runtime_rejects_invalid_capacity(monkeypatch, max_bytes):
    monkeypatch.setattr(collectives.dist, "get_world_size", lambda group: 9)
    with pytest.raises(ValueError):
        create_fp32_reduction_runtime(object(), object(), max_bytes=max_bytes)


def test_fp32_reduction_runtime_serves_only_the_nine_rank_reduction(monkeypatch):
    monkeypatch.setattr(collectives.dist, "get_world_size", lambda group: 8)
    with pytest.raises(ValueError, match="nine-rank"):
        create_fp32_reduction_runtime(object(), object(), max_bytes=FP32_REDUCTION_BYTES)


# --- PreparedFp32Reduction -------------------------------------------------------

def fake_ring(*, max_bytes, world=9, bf16_gather=True, bf16_first_hop=False):
    """An unprepared b12x DMA channel carrying exactly the metadata the wrapper reads."""
    from b12x.comm.pcie import DmaAllReduce

    runtime = DmaAllReduce.__new__(DmaAllReduce)
    runtime.world_size = world
    runtime.max_bytes = max_bytes
    runtime._tree = None
    runtime._bf16_gather = bf16_gather
    runtime._bf16_first_hop = bf16_first_hop
    return runtime


class FakePreparedAllReduce:
    """Emulates the ring on CPU: every rank holds the same local FP32 packet."""

    instances = []

    def __init__(self, source, output, *, runtime, session, coordinator, name, **kwargs):
        self.runtime, self.name = runtime, name
        self.kwargs = kwargs
        self.source, self.output = source, output
        FakePreparedAllReduce.instances.append(self)

    def __call__(self, source):
        assert source.data_ptr() == self.source.data_ptr()
        source.mul_(self.runtime.world_size)


def _reduction(rows=20, columns=8, world=9, *, runtime=None):
    import torch

    from ignition.components.owner_packet_reduce import PreparedFp32Reduction

    padded = padded_rows(rows, world)
    packet = torch.randn((padded, columns), dtype=torch.float32)
    packet[rows:] = 0
    output = torch.zeros((rows, columns), dtype=torch.bfloat16)
    runtime = runtime if runtime is not None else fake_ring(max_bytes=packet.nbytes)
    reduce = PreparedFp32Reduction(packet, output, runtime=runtime, session="session",
                                   coordinator="coordinator", name="vision16384.block0.wo.reduce")
    return packet, output, runtime, reduce


def test_fp32_reduction_reduces_the_padded_packet_in_place_and_stores_the_payload(monkeypatch):
    import torch

    from ignition.components import owner_packet_reduce

    FakePreparedAllReduce.instances.clear()
    monkeypatch.setattr(owner_packet_reduce, "PreparedAllReduce", FakePreparedAllReduce)
    rows, columns, world = 20, 8, 9
    packet, output, runtime, reduce = _reduction(rows, columns, world)
    original = packet.clone()

    result = reduce()

    assert result is output
    assert reduce.world == world and reduce.rows == rows and reduce.columns == columns
    assert reduce.padded_rows == padded_rows(rows, world)
    [captured] = FakePreparedAllReduce.instances
    # One captured FP32 operation, in place over the whole padded packet, without
    # a BF16 value declaration: the ring's owner conversion is the only rounding.
    assert captured.source is captured.output
    assert captured.source.dtype is torch.float32
    assert captured.source.numel() == padded_rows(rows, world) * columns
    assert tuple(captured.source.shape) == (world, padded_rows(rows, world) * columns // world)
    assert captured.kwargs == {}
    assert captured.runtime is runtime and captured.name == "vision16384.block0.wo.reduce"
    # The ring's FP32 result is unchanged before the final store; only the payload
    # prefix of the packet is stored, so its zero padding rows cannot enter output.
    assert torch.equal(packet[:rows], original[:rows] * world)
    assert not packet[rows:].any()
    assert torch.equal(output, (original[:rows] * world).to(torch.bfloat16))


def test_fp32_reduction_loads_the_prepared_packet_but_rejects_other_storage(monkeypatch):
    import torch

    from ignition.components import owner_packet_reduce

    FakePreparedAllReduce.instances.clear()
    monkeypatch.setattr(owner_packet_reduce, "PreparedAllReduce", FakePreparedAllReduce)
    packet, output, runtime, reduce = _reduction()

    # The optional argument is a view of the prepared packet: any shape over the same storage,
    # dtype, device, and element count is accepted.
    assert reduce(packet) is output
    assert reduce(packet.view(reduce.padded_rows, reduce.columns)) is output
    assert reduce(packet.view(reduce.world, -1)) is output
    assert reduce(packet.view(-1)) is output
    for other in (torch.zeros_like(packet), packet.clone(), packet[: reduce.rows], packet[1:]):
        with pytest.raises(ValueError, match="view of the packet"):
            reduce(other)


def test_fp32_reduction_validates_the_packet_and_payload_geometry(monkeypatch):
    import torch

    from ignition.components import owner_packet_reduce
    from ignition.components.owner_packet_reduce import PreparedFp32Reduction

    FakePreparedAllReduce.instances.clear()
    monkeypatch.setattr(owner_packet_reduce, "PreparedAllReduce", FakePreparedAllReduce)
    packet, output, runtime, _ = _reduction()
    rows, columns = output.shape
    padded = packet.shape[0]

    def build(source, target, actual_runtime=runtime):
        return PreparedFp32Reduction(source, target, runtime=actual_runtime, session="session",
                                     coordinator="coordinator", name="reduce")

    build(packet, output)  # the well-formed pair constructs
    raw = bytearray(packet.nbytes + 16)
    misaligned = torch.frombuffer(raw, dtype=torch.uint8, offset=4, count=packet.nbytes)
    cases = [
        (packet.to(torch.bfloat16), output, "contiguous FP32 packet"),
        (packet.reshape(-1), output, "contiguous FP32 packet"),
        (torch.randn((columns, padded)).t(), output, "contiguous FP32 packet"),
        (misaligned.view(torch.float32).view(padded, columns), output, "16-byte aligned"),
        # The packet must hold exactly ceil(rows / world) owner chunks, not merely cover the payload.
        (torch.randn((padded - 1, columns)), output, "padded owner chunks"),
        (torch.randn((padded - 2, columns)), output, "padded owner chunks"),
        (torch.randn((padded + 9, columns)), output, "padded owner chunks"),
        (packet, output.to(torch.float32), "BF16 payload"),
        (packet, torch.zeros((rows, columns + 1), dtype=torch.bfloat16), "BF16 payload"),
        (packet, torch.zeros((padded + 1, columns), dtype=torch.bfloat16), "BF16 payload"),
        (packet, torch.zeros((rows, columns * 2), dtype=torch.bfloat16)[:, ::2], "BF16 payload"),
        (packet, output, "within the channel's capacity"),
    ]
    capacity = runtime.max_bytes
    for index, (source, target, match) in enumerate(cases):
        monkeypatch.setattr(runtime, "max_bytes", capacity - 16 if index == len(cases) - 1 else capacity)
        with pytest.raises(ValueError, match=match):
            build(source, target)


def test_fp32_reduction_rejects_overlapping_packet_and_output_storage(monkeypatch):
    import torch

    from ignition.components import owner_packet_reduce
    from ignition.components.owner_packet_reduce import PreparedFp32Reduction

    FakePreparedAllReduce.instances.clear()
    monkeypatch.setattr(owner_packet_reduce, "PreparedAllReduce", FakePreparedAllReduce)
    rows, columns, world = 20, 8, 9
    padded = padded_rows(rows, world)
    buffer = torch.zeros(padded * columns * 4, dtype=torch.uint8)
    packet = buffer.view(torch.float32).view(padded, columns)
    output = buffer[: rows * columns * 2].view(torch.bfloat16).view(rows, columns)
    runtime = fake_ring(max_bytes=packet.nbytes)

    with pytest.raises(ValueError, match="disjoint"):
        PreparedFp32Reduction(packet, output, runtime=runtime, session="session",
                              coordinator="coordinator", name="reduce")


def test_fp32_reduction_requires_the_dedicated_ring_channel(monkeypatch):
    from b12x.comm.pcie import DmaAllReduce

    from ignition.components import owner_packet_reduce

    FakePreparedAllReduce.instances.clear()
    monkeypatch.setattr(owner_packet_reduce, "PreparedAllReduce", FakePreparedAllReduce)
    _, _, runtime, _ = _reduction()
    plain = fake_ring(max_bytes=runtime.max_bytes)
    tree = fake_ring(max_bytes=runtime.max_bytes)
    tree._tree = SimpleNamespace(name="2+2+2+2+1")
    no_gather = fake_ring(max_bytes=runtime.max_bytes, bf16_gather=False)
    first_hop = fake_ring(max_bytes=runtime.max_bytes, bf16_first_hop=True)

    class DirectRuntime(DmaAllReduce):
        @property
        def direct_mode(self):
            return "fp32"

    direct = DirectRuntime.__new__(DirectRuntime)
    direct.world_size, direct.max_bytes = 9, runtime.max_bytes
    direct._tree, direct._bf16_gather, direct._bf16_first_hop = None, True, False

    for bad_runtime, match in ((object(), "prepared DMA ring"), (tree, "ring channel"),
                               (direct, "ring channel"), (first_hop, "first reduce hop"),
                               (no_gather, "BF16 gather")):
        with pytest.raises(ValueError, match=match):
            _reduction(runtime=bad_runtime)
    from ignition.components.owner_packet_reduce import PreparedFp32Reduction

    # The preparation arguments after the two tensors are keyword-only.
    with pytest.raises(TypeError):
        PreparedFp32Reduction(SimpleNamespace(), SimpleNamespace(), plain, "session", "coordinator", "name")
