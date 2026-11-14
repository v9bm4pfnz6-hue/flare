# SPDX-License-Identifier: Apache-2.0

"""Serial stage cursors share scratch without overwriting persistent decoder storage."""

from types import SimpleNamespace

import torch
import pytest

from ignition.components.parallel import TensorParallelShard
from ignition.preparation.scratch import GraphBufferPool
from ignition.recipes.kimi3.decoder import DecoderStorage


def test_stage_cursors_overlay_serial_but_not_simultaneous_values():
    pool = GraphBufferPool("cpu", chunk_bytes=4096)
    cursor = pool.cursor()
    persistent = cursor.full((64,), 7, torch.bfloat16)
    config = SimpleNamespace(hidden=64, text={"routed_expert_hidden_size": 64})
    storage = DecoderStorage.allocate(
        config, TensorParallelShard(0, 8), "cpu", allocator=cursor
    )
    kda = storage.stage_allocator("kda")
    attention = kda.zeros((128,), torch.bfloat16)
    simultaneous = kda.zeros((128,), torch.bfloat16)
    moe = storage.stage_allocator("moe")
    experts = moe.zeros((512,), torch.bfloat16)
    assert attention.data_ptr() == experts.data_ptr()
    assert simultaneous.data_ptr() >= attention.data_ptr() + attention.nbytes
    experts.fill_(3)
    assert torch.equal(persistent, torch.full_like(persistent, 7))
    assert storage.stage_allocator("kda") is kda
    cursor.join(*storage.stage_allocators.values())
    after = cursor.zeros((64,), torch.bfloat16)
    assert after.data_ptr() >= experts.data_ptr() + experts.nbytes


def test_unpooled_decoder_keeps_explicit_allocations():
    config = SimpleNamespace(hidden=64, text={"routed_expert_hidden_size": 64})
    storage = DecoderStorage.allocate(config, TensorParallelShard(0, 8), "cpu")
    assert storage.stage_allocator("kda") is None


@pytest.mark.parametrize("chunk_bytes", (4096, 1 << 20))
def test_growing_stages_preserve_later_graph_metadata(chunk_bytes):
    pool = GraphBufferPool("cpu", chunk_bytes=chunk_bytes)
    cursor = pool.cursor()
    config = SimpleNamespace(hidden=64, text={"routed_expert_hidden_size": 64})
    storage = DecoderStorage.allocate(
        config, TensorParallelShard(0, 9), "cpu", allocator=cursor
    )
    previous = storage.stage_allocator("dsa").zeros((4, 2048), torch.int32)
    cursor.join(*storage.stage_allocators.values())

    for rows in (24, 6, 32):
        pages = cursor.full((rows, 5462), 7, torch.int32)
        lengths = cursor.full((rows,), 1393, torch.int32)
        selected = storage.stage_allocator("dsa").zeros((rows, 2048), torch.int32)
        physical = storage.stage_allocator("dsa").zeros((rows, 2048), torch.int32)
        serial = storage.stage_allocator("moe").zeros((rows, 4096), torch.int32)

        # Replay the old and expanded stages around metadata consumed by every layer.
        previous.fill_(231125)
        selected.fill_(231125)
        physical.fill_(231125)
        assert torch.equal(pages, torch.full_like(pages, 7))
        assert torch.equal(lengths, torch.full_like(lengths, 1393))
        serial.fill_(17)
        assert torch.equal(pages, torch.full_like(pages, 7))
        assert torch.equal(lengths, torch.full_like(lengths, 1393))
        assert (physical.data_ptr() >= selected.data_ptr() + selected.nbytes
                or selected.data_ptr() >= physical.data_ptr() + physical.nbytes)
        cursor.join(*storage.stage_allocators.values())
        previous = physical
