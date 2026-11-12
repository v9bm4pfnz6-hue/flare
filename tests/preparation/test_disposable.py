# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Scalar capacity metadata does not hide disposable tensor backing."""
import pytest
import torch
from ignition.components.paged_batch import Metadata
from ignition.preparation.disposable import storage_ranges
from ignition.preparation.scratch import GraphBufferPool


def test_scalar_capacities_preserve_every_metadata_tensor_range():
    metadata = Metadata.allocate(8, 2, 2, 'cpu', samples=12, max_query_tokens=6)
    ranges = storage_ranges(metadata)
    assert len(ranges) == 11
    assert sum(size for _, size in ranges) == 428
    assert (metadata.token_ids.data_ptr(), 64) in ranges
    assert (metadata.sample_indices.data_ptr(), 96) in ranges
    with pytest.raises(TypeError, match='unsupported scratch declaration'):
        storage_ranges((metadata, object()))


def test_pool_cursors_include_unreferenced_padding_and_deduplicate_backing():
    pool = GraphBufferPool("cpu", chunk_bytes=512)
    cursor = pool.cursor()
    tensor = cursor.zeros((3,), torch.float32)
    sibling = cursor.fork()
    sibling.zeros((1,), torch.int64)
    assert storage_ranges((cursor, sibling, tensor)) == storage_ranges(pool)
    assert sum(size for _, size in storage_ranges(cursor)) == 1024


def test_recorded_numeric_tensor_in_declared_scratch_is_reported(capsys):
    """Export stores nothing for declared scratch, so recorded values there reach a native process as zeros."""
    from types import SimpleNamespace
    from ignition.preparation.runtime_package import _report_disposable_numeric
    from ignition.preparation.tensor_metadata import NumericStorage, disposable_numeric_ranges, record_numeric_tensor

    kept, lost = torch.arange(64, dtype=torch.int32), torch.arange(96, dtype=torch.int32)
    scratch = {"selection": {"constants": {"pages": lost}}, "plain": torch.zeros(8)}
    with NumericStorage() as numeric:
        record_numeric_tensor(kept)
        record_numeric_tensor(lost[8:])
    address = lost.data_ptr()
    disposable = storage_ranges(scratch)
    assert (address, 384) in disposable
    assert disposable_numeric_ranges(numeric.ranges(), disposable) == [(address + 32, address + 384)]
    # Partial declarations report only their overlap, in address order and merged.
    pieces = [(address + 300, 1000), (address, 40), (address + 36, 8)]
    assert disposable_numeric_ranges(numeric.ranges(), pieces) == [(address + 32, address + 44),
                                                                    (address + 300, address + 384)]
    storage = SimpleNamespace(rank=3, numeric_storage=numeric)
    assert _report_disposable_numeric(storage, disposable) == [(address + 32, address + 384)]
    message = capsys.readouterr().err
    assert "WARNING: rank 3" in message and "352 bytes" in message and f"{address + 32:#x}+352" in message
    assert _report_disposable_numeric(storage, storage_ranges({"plain": scratch["plain"]})) == []
    assert capsys.readouterr().err == ""
