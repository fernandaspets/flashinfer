"""CPU contract tests for query_start_loc request-aligned group partitioning."""

from __future__ import annotations

import pytest

from b12x.attention.dsa_indexer.mxfp4 import (
    qstart_max_groups_host,
    resolve_qstart_group_host,
)


def _reference_row_to_req(rows: int, query_start_loc: list[int]) -> list[int]:
    """Reference per-row mapping matching _resolve_request_row mode 2."""
    n_req = max(len(query_start_loc) - 1, 0)
    out = [-1] * rows
    if n_req == 0:
        return out
    cur = min(max(query_start_loc[0], 0), rows)
    for req in range(n_req):
        nxt = min(max(query_start_loc[req + 1], cur), rows)
        for r in range(cur, nxt):
            out[r] = req
        cur = nxt
    return out


def _resolve_warp_chunk_sim(
    group: int, rows: int, query_start_loc: list[int], q_tile: int
) -> tuple[int, int, int]:
    """Exact 32-lane warp-scan mirror of _resolve_qstart_group_warp."""
    n_req = max(len(query_start_loc) - 1, 0)
    s0 = min(max(query_start_loc[0], 0), rows) if n_req > 0 else 0
    lead_tiles = (s0 + q_tile - 1) // q_tile
    if group < lead_tiles:
        rb = group * q_tile
        return rb, min(rb + q_tile, s0), -1
    acc_base = lead_tiles
    cur_base = s0
    chunk_start = 0
    while chunk_start < n_req and cur_base < rows:
        nxt = []
        running_max = cur_base
        for lane in range(32):
            r = chunk_start + lane
            raw_e = query_start_loc[r + 1] if r < n_req else cur_base
            clamped = min(max(raw_e, cur_base), rows)
            running_max = max(running_max, clamped)
            nxt.append(running_max)
        seg_starts = [cur_base] + nxt[:-1]
        n_tiles = []
        for lane in range(32):
            r = chunk_start + lane
            seg_len = (nxt[lane] - seg_starts[lane]) if r < n_req else 0
            n_tiles.append((seg_len + q_tile - 1) // q_tile)
        tile_end = []
        acc = 0
        for nt in n_tiles:
            acc += nt
            tile_end.append(acc)
        chunk_total = tile_end[31]
        if group < acc_base + chunk_total:
            for lane in range(32):
                r = chunk_start + lane
                tile_start = tile_end[lane] - n_tiles[lane]
                if (
                    r < n_req
                    and n_tiles[lane] > 0
                    and acc_base + tile_start <= group < acc_base + tile_end[lane]
                ):
                    local_tile = group - (acc_base + tile_start)
                    rb = seg_starts[lane] + local_tile * q_tile
                    return rb, min(rb + q_tile, nxt[lane]), r
            raise AssertionError("group within chunk_total matched no lane")
        acc_base += chunk_total
        cur_base = nxt[31]
        chunk_start += 32
    tail_len = rows - cur_base
    tail_tiles = (tail_len + q_tile - 1) // q_tile
    if group < acc_base + tail_tiles:
        local_tile = group - acc_base
        rb = cur_base + local_tile * q_tile
        return rb, min(rb + q_tile, rows), -1
    return rows, rows, -1


@pytest.mark.parametrize("q_tile", [1, 4, 8])
@pytest.mark.parametrize(
    "rows,q_starts",
    [
        # Empty / degenerate CSR cases.
        (0, [0]),
        (8, [0]),
        (8, [0, 0, 0]),
        # Leading uncovered rows (s0 > 0), empty request, trailing padding.
        (80, [3, 16, 16, 25, 42, 61]),
        (20, [0, 5, 5, 10]),
        # Non-monotonic CSR clamping.
        (24, [0, 10, 5, 20]),
        (30, [-5, 12, 4, 4, 35, 10, 40]),
        # Single-token decode across >1 warp chunk (32, 33, 64, 129, 257 requests).
        (32, list(range(33))),
        (33, list(range(34))),
        (64, list(range(65))),
        (129, list(range(130))),
        (257, list(range(258))),
        # Mixed prefill + many single-token decode lanes spanning multiple 32-lane chunks.
        (128, [0, 45] + [45 + i for i in range(1, 84)]),
        # Early cur_base >= rows saturation before n_req ends.
        (16, [0, 8, 16] + [16] * 70),
        # Multi-chunk with leading uncovered rows, empties, non-monotonic drops, and tail padding.
        (140, [5, 5, 6, 17, 11, 17, 17] + list(range(18, 95)) + [94, 120]),
    ],
)
def test_qstart_partition_complete_disjoint_and_warp_exact(
    q_tile: int, rows: int, q_starts: list[int]
):
    n_req = max(len(q_starts) - 1, 0)
    max_groups = qstart_max_groups_host(rows, n_req, q_tile)
    ref_req = _reference_row_to_req(rows, q_starts)

    seen_rows: list[int] = []
    seen_non_empty = 0
    saw_empty_tail = False
    for g in range(max_groups + 3):
        host_span = resolve_qstart_group_host(g, rows, q_starts, q_tile)
        warp_span = _resolve_warp_chunk_sim(g, rows, q_starts, q_tile)
        assert warp_span == host_span, (
            f"group={g}: warp {warp_span} != host {host_span}"
        )
        rb, rl, req_id = host_span
        if rb == rl:
            assert (rb, rl, req_id) == (rows, rows, -1)
            saw_empty_tail = True
            continue
        # Active groups must precede all empty excess groups and fit within max_groups.
        assert not saw_empty_tail, f"active group {g} appeared after empty group"
        assert g < max_groups, (
            f"active group {g} exceeded qstart_max_groups={max_groups}"
        )
        assert 0 <= rb < rl <= rows
        assert rl - rb <= q_tile
        seen_non_empty += 1
        for r in range(rb, rl):
            assert ref_req[r] == req_id, (
                f"row {r}: got req {req_id} != ref {ref_req[r]}"
            )
            seen_rows.append(r)

    assert seen_rows == list(range(rows))
    assert seen_non_empty <= max_groups


def test_qstart_max_groups_bound_tightness():
    # Worst-case fragmentation: s0=1, n_req single-token requests, 1-token tail -> n_req + 2 groups.
    for q_tile in (1, 4, 8):
        for n_req in (1, 7, 32, 64, 256):
            rows = n_req + 2
            q_starts = [1 + i for i in range(n_req + 1)]
            max_groups = qstart_max_groups_host(rows, n_req, q_tile)
            active = sum(
                1
                for g in range(max_groups)
                if resolve_qstart_group_host(g, rows, q_starts, q_tile)[0]
                < resolve_qstart_group_host(g, rows, q_starts, q_tile)[1]
            )
            assert active == n_req + 2
            assert max_groups == active
