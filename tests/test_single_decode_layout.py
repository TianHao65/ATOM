# SPDX-License-Identifier: MIT
"""A one-row layout overwrites just the live prefix and preserves request changes."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from atom.model_ops.attentions.token_layout.batch_ids import build_query_layout


@pytest.mark.parametrize(
    "lengths,rows,width,starts,batches",
    [
        ([1], 1, 1, [0, 1], [0]),
        ([1], 2, 3, [0, 1, 1], [0, -1, -1]),
        ([0], 1, 1, [0, 0], [-1]),
        ([2], 1, 2, [0, 2], [0, 0]),
        ([1, 1], 2, 2, [0, 1, 2], [0, 1]),
    ],
)
def test_decode_layout(lengths, rows, width, starts, batches):
    cu = np.full(rows + 2, 87, dtype=np.int32)
    ids = np.full(width + 1, 87, dtype=np.int32)
    build_query_layout(
        np.array(lengths, dtype=np.int32),
        rows,
        width,
        cu_seqlens_q=cu,
        batch_ids=ids,
    )
    assert cu.tolist() == [*starts, 87]
    assert ids.tolist() == [*batches, 87]


@pytest.mark.parametrize(
    "previous,current,offset,want",
    [
        (["a"], ["a"], 0, ([0], [0], [])),
        (["a"], ["b"], 0, ([], [], [0])),
        (["a"], ["b", "a"], 1, ([0], [0], [])),
        (["a", "b"], ["b", "a"], 0, ([0, 1], [1, 0], [])),
    ],
)
@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="ModelRunner imports the active ROCm target"
)
def test_decode_locations(previous, current, offset, want):
    from atom.model_engine.model_runner import tokenIDProcessor

    proc = SimpleNamespace(prev_batch=SimpleNamespace(req_ids=previous))
    batch = SimpleNamespace(req_ids=current)
    result = tokenIDProcessor.get_token_locations(proc, batch, row_offset=offset)
    assert tuple(x.tolist() for x in result) == want
    if previous == current:
        assert not any(x.flags.writeable for x in result)
