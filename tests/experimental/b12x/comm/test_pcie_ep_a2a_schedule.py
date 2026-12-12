# Copyright (c) 2026 FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for conflict-free peer scheduling in PCIe EP All-to-All."""

from __future__ import annotations

import pytest

from b12x.comm.pcie._ep_a2a_cute import (
    _combine_should_swap,
    _order_combine_peers_by_count,
    _peer_for_step,
)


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


@pytest.mark.parametrize("world_size", [2, 4, 8])
def test_combine_peer_order_preserves_exact_xor_schedule_under_symmetric_decode(
    world_size: int,
) -> None:
    # Equal or mildly jittered per-rank decode counts (within 1.5x + 32) must
    # preserve the exact conflict-free XOR derangement schedule with zero incast.
    for base_cnt in (0, 8, 64, 256, 512):
        counts = [base_cnt + (r % 3) * 8 for r in range(world_size)]
        for rank in range(world_size):
            xor_order = [
                _peer_for_step(rank, step, world_size) for step in range(1, world_size)
            ]
            assert _order_combine_peers_by_count(rank, counts, world_size) == xor_order


def test_combine_peer_order_moves_small_and_zero_peers_ahead_of_prefill_incast() -> (
    None
):
    # HeteroSplit: rank 0 carries a 2048-token prefill while ranks 1..3 decode 128 tokens.
    counts = [2048, 128, 128, 128]
    for rank in range(1, 4):
        order = _order_combine_peers_by_count(rank, counts, 4)
        # Heavy prefill peer 0 MUST be pushed last so decoding peers 1..3 finish
        # immediately without blocking behind 3-to-1 BAR1 prefill incast.
        assert order[-1] == 0
        assert sorted(order[:-1]) == [p for p in (1, 2, 3) if p != rank]

    # Rank 0 sees 3 equal decoding peers (128 each) -> preserves exact XOR order.
    assert _order_combine_peers_by_count(0, counts, 4) == [1, 2, 3]

    # ZeroLive + HeteroSplit: zero-count peers precede decoding peers, which precede prefill.
    counts_zero = [2048, 0, 128, 0]
    order_r2 = _order_combine_peers_by_count(2, counts_zero, 4)
    assert order_r2[-1] == 0
    assert sorted(order_r2[:2]) == [1, 3]

    # Boundary check for `_combine_should_swap`: requires `cnt_a > cnt_b + (cnt_b >> 1) + 32`.
    assert not _combine_should_swap(32, 0)
    assert _combine_should_swap(33, 0)
    assert not _combine_should_swap(128 + 64 + 32, 128)
    assert _combine_should_swap(128 + 64 + 33, 128)
    assert _combine_should_swap(2048, 512)
    assert not _combine_should_swap(512, 480)


def test_combine_peer_order_matches_kernel_clamped_counts() -> None:
    # Raw recv_counts makes peer 0 look heaviest (2048 > 256), but recv_offsets[0]
    # leaves only 16 valid tokens before max_ep_tokens (clamped count = 16).
    # Clamping must move peer 0 ahead of peer 2 (256) and peer 3 (128).
    counts = [2048, 128, 256, 128]
    offsets = [1008, 0, 128, 384]
    assert _order_combine_peers_by_count(1, counts, 4) == [3, 2, 0]
    assert _order_combine_peers_by_count(
        1,
        counts,
        4,
        recv_offsets=offsets,
        max_local_tokens=512,
        max_ep_tokens=1024,
    ) == [0, 3, 2]
    # Clamping by max_local_tokens (128) equalizes peer 0 (2048 -> 128) with peers 2 & 3,
    # restoring the exact XOR order [0, 3, 2] for rank 1.
    assert _order_combine_peers_by_count(1, counts, 4, max_local_tokens=128) == [
        0,
        3,
        2,
    ]
