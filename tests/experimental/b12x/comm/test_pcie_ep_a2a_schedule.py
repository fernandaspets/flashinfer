# Copyright (c) 2026 FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for conflict-free peer scheduling in PCIe EP All-to-All."""

from __future__ import annotations

import pytest

from b12x.comm.pcie._ep_a2a_cute import _peer_for_step


@pytest.mark.parametrize("world_size", [2, 3, 4, 5, 6, 7, 8])
def test_peer_for_step_is_bijective_derangement(world_size: int) -> None:
    for rank in range(world_size):
        seen = [_peer_for_step(rank, step, world_size) for step in range(1, world_size)]
        assert rank not in seen
        assert sorted(seen) == [p for p in range(world_size) if p != rank]

    # Each communication step must assign every sender to a distinct receiver (no incast).
    for step in range(1, world_size):
        receivers = [
            _peer_for_step(rank, step, world_size) for rank in range(world_size)
        ]
        assert sorted(receivers) == list(range(world_size))


@pytest.mark.parametrize("world_size", [2, 4, 8])
def test_peer_for_step_is_symmetric_pairing_on_power_of_two(world_size: int) -> None:
    for step in range(1, world_size):
        for rank in range(world_size):
            peer = _peer_for_step(rank, step, world_size)
            assert _peer_for_step(peer, step, world_size) == rank
