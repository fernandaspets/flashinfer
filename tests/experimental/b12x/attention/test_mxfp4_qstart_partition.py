"""CPU contract tests for query_start_loc request-aligned group partitioning."""

from __future__ import annotations

import ast
import inspect
import textwrap
from types import SimpleNamespace

import pytest


def _qstart_max_groups_host(rows: int, num_requests: int, q_tile: int) -> int:
    """Pure-Python mirror of `_qstart_max_groups` for CPU contract verification."""
    r_pos = max(int(rows), 0)
    n_req = max(int(num_requests), 0)
    k_max = min(n_req + 2, r_pos)
    return (r_pos + k_max * (int(q_tile) - 1)) // int(q_tile)


def _resolve_qstart_group_host(
    group: int, rows: int, query_start_loc: tuple[int, ...] | list[int], q_tile: int
) -> tuple[int, int, int]:
    """Pure-Python reference for `_resolve_qstart_group_warp` partitioning math."""
    rows = int(rows)
    q_tile = int(q_tile)
    n_req = max(len(query_start_loc) - 1, 0)
    s0 = min(max(int(query_start_loc[0]), 0), rows) if n_req > 0 else 0
    lead_tiles = (s0 + q_tile - 1) // q_tile
    if group < lead_tiles:
        rb = group * q_tile
        return rb, min(rb + q_tile, s0), -1
    acc = lead_tiles
    cur = s0
    for req in range(n_req):
        if cur >= rows:
            break
        nxt = min(max(int(query_start_loc[req + 1]), cur), rows)
        seg_len = nxt - cur
        n_tiles = (seg_len + q_tile - 1) // q_tile
        if group < acc + n_tiles:
            local_tile = group - acc
            rb = cur + local_tile * q_tile
            return rb, min(rb + q_tile, nxt), req
        acc += n_tiles
        cur = nxt
    tail_len = rows - cur
    tail_tiles = (tail_len + q_tile - 1) // q_tile
    if group < acc + tail_tiles:
        local_tile = group - acc
        rb = cur + local_tile * q_tile
        return rb, min(rb + q_tile, rows), -1
    return rows, rows, -1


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


def _compile_real_warp_kernel_stepper(target_fn=None):
    """Compile the actual CUDA `_resolve_qstart_group_warp` source into a 32-lane CPU coroutine.

    Rewrites only `cute.arch.shuffle_sync_up(...)` and `cute.arch.shuffle_sync(...)`
    calls in the production function's AST into `yield` points so 32 simulated lanes
    step lockstep through the exact production implementation on CPU, catching any
    drift between `_resolve_qstart_group_warp` and the host reference.
    """
    if target_fn is None:
        from b12x.attention.dsa_indexer.mxfp4 import (
            _resolve_qstart_group_warp as target_fn,
        )

    src = textwrap.dedent(inspect.getsource(target_fn))
    tree = ast.parse(src)
    fn_def = tree.body[0]
    assert isinstance(fn_def, ast.FunctionDef)
    fn_def.decorator_list = []

    class _YieldShuffles(ast.NodeTransformer):
        def __init__(self):
            super().__init__()
            self.rewrites = 0

        def visit_Call(self, node: ast.Call):
            self.generic_visit(node)
            if isinstance(node.func, ast.Attribute) and node.func.attr in (
                "shuffle_sync_up",
                "shuffle_sync",
            ):
                self.rewrites += 1
                op = ast.Constant(value=node.func.attr)
                val_arg = node.args[0]
                if node.func.attr == "shuffle_sync_up":
                    off_arg = (
                        node.args[1]
                        if len(node.args) > 1
                        else next(
                            kw.value for kw in node.keywords if kw.arg == "offset"
                        )
                    )
                    return ast.Yield(
                        value=ast.Tuple(elts=[op, val_arg, off_arg], ctx=ast.Load())
                    )
                src_arg = node.args[1]
                return ast.Yield(
                    value=ast.Tuple(elts=[op, val_arg, src_arg], ctx=ast.Load())
                )
            return node

    transformer = _YieldShuffles()
    tree = transformer.visit(tree)
    assert transformer.rewrites > 0, (
        f"{fn_def.name} AST rewrite found no cute.arch.shuffle_sync* calls; "
        "update _compile_real_warp_kernel_stepper to match refactored warp collectives"
    )
    ast.fix_missing_locations(tree)

    ns = {
        "Int32": int,
        "Int64": int,
        "cutlass": SimpleNamespace(
            Constexpr={int: int},
            max=max,
            min=min,
            range_constexpr=range,
        ),
        "cute": SimpleNamespace(arch=SimpleNamespace()),
    }
    exec(compile(tree, f"<{fn_def.name}>", "exec"), ns)
    warp_gen_fn = ns[fn_def.name]

    def _run_32_lanes(
        group: int, rows: int, query_start_loc: list[int], q_tile: int
    ) -> tuple[int, int, int]:
        n_req = max(len(query_start_loc) - 1, 0)
        group_meta = [-999, -999, -999]
        gens = [
            warp_gen_fn(group, rows, query_start_loc, n_req, q_tile, lane, group_meta)
            for lane in range(32)
        ]
        pending: list[tuple[str, int, int] | None] = [None] * 32
        active = [True] * 32
        send_vals: list[int | None] = [None] * 32
        while any(active):
            for lane in range(32):
                if not active[lane]:
                    continue
                try:
                    pending[lane] = gens[lane].send(send_vals[lane])
                except StopIteration:
                    active[lane] = False
                    pending[lane] = None
            if not any(active):
                break
            # All 32 lanes must hit the exact same warp shuffle collective together.
            assert all(active), "warp divergence: subset of lanes exited before shuffle"
            ops = {p[0] for p in pending if p is not None}
            assert len(ops) == 1, f"warp shuffle mismatch across lanes: {ops}"
            op = next(iter(ops))
            vals = [p[1] for p in pending if p is not None]
            args = [p[2] for p in pending if p is not None]
            if op == "shuffle_sync_up":
                assert len(set(args)) == 1
                off = args[0]
                send_vals = [
                    vals[lane - off] if lane >= off else vals[lane]
                    for lane in range(32)
                ]
            else:
                assert op == "shuffle_sync"
                send_vals = [vals[args[lane]] for lane in range(32)]
        return group_meta[0], group_meta[1], group_meta[2]

    return _run_32_lanes


_REAL_WARP_STEPPER = _compile_real_warp_kernel_stepper()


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
    max_groups = _qstart_max_groups_host(rows, n_req, q_tile)
    ref_req = _reference_row_to_req(rows, q_starts)

    seen_rows: list[int] = []
    seen_non_empty = 0
    saw_empty_tail = False
    for g in range(max_groups + 3):
        host_span = _resolve_qstart_group_host(g, rows, q_starts, q_tile)
        warp_span = _REAL_WARP_STEPPER(g, rows, q_starts, q_tile)
        assert warp_span == host_span, (
            f"real CUDA AST drift at q_tile={q_tile} rows={rows} group={g}: "
            f"warp {warp_span} != host {host_span}"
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


def test_qstart_max_groups_bound_tightness_and_padded_csr_cap():
    # Worst-case fragmentation: s0=1, n_req single-token requests, 1-token tail -> n_req + 2 groups.
    for q_tile in (1, 4, 8):
        for n_req in (1, 7, 32, 64, 256):
            rows = n_req + 2
            q_starts = [1 + i for i in range(n_req + 1)]
            max_groups = _qstart_max_groups_host(rows, n_req, q_tile)
            active = sum(
                1
                for g in range(max_groups)
                if _resolve_qstart_group_host(g, rows, q_starts, q_tile)[0]
                < _resolve_qstart_group_host(g, rows, q_starts, q_tile)[1]
            )
            assert active == n_req + 2
            assert max_groups == active

    # Padded static CUDA-graph CSR buffer (num_requests >> rows) must stay capped at rows.
    assert _qstart_max_groups_host(rows=64, num_requests=4096, q_tile=8) == 64
    assert _qstart_max_groups_host(rows=0, num_requests=4096, q_tile=8) == 0


def test_qstart_smem_budget_preserves_q_tile_14_and_kernel_wiring():
    """Zero-extra-SMEM scalars alias preserves heads=32, q_tile=14, carry5b=True within 101,376 B."""
    from b12x.attention.dsa_indexer.hierarchical_fused import (
        MultiQueryHierarchicalMXFP4,
    )
    from b12x.attention.dsa_indexer.mxfp4 import (
        MultiQueryFusedMXFP4,
        _MULTIQUERY_MAX_SMEM_BYTES,
        _multiquery_dense_smem_bytes,
        _qstart_max_groups,
    )

    kernel = MultiQueryFusedMXFP4(32, 64, ctas=1, q_tile=14, carry5b=True)
    assert kernel.carry5b is True
    assert (
        _multiquery_dense_smem_bytes(32, 14, kernel.threads, carry5b=True)
        <= _MULTIQUERY_MAX_SMEM_BYTES
    )

    max_src = textwrap.dedent(inspect.getsource(_qstart_max_groups))
    assert "Int64(2)" in max_src
    assert "q_tile - 1" in max_src
    for cls in (MultiQueryFusedMXFP4, MultiQueryHierarchicalMXFP4):
        src = textwrap.dedent(inspect.getsource(cls))
        assert "_resolve_qstart_group_warp" in src
        assert "actual_q" in src


def test_qstart_host_grid_selection_preserves_decode_prefill_and_aligns_mixed():
    """Mode-2 host group estimates preserve batched decode / single-req prefill and align mixed batches."""
    from b12x.attention.dsa_indexer._mxfp4_preparation import (
        _multiquery_dense_spec,
        _multiquery_dispatch_plan,
        _query_multiquery_num_groups,
    )
    from b12x.attention.dsa_indexer._mxfp4_tuning import (
        default_fused_config,
        multiquery_ctas,
    )

    dev = SimpleNamespace(
        identity=SimpleNamespace(sm_count=188, compute_capability=(12, 0))
    )

    def _make_query(rows: int, n_req: int, width_pages: int = 512):
        return SimpleNamespace(
            max_q_rows=rows,
            num_q_heads=64,
            page_size=64,
            max_page_table_width=width_pages,
            candidate_topk_blocks=0,
            max_candidates=0,
            active_sm_count=0,
            reserve_sms=0,
            operands={
                "query_start_loc": {"shape": (n_req + 1,)},
                "page_table": {
                    "shape": (n_req, width_pages),
                    "strides": (width_pages, 1),
                },
            },
        )

    # 1-query/request batched decode (rows == num_requests): keeps packed q_tile=4 grid.
    q_dec48 = _make_query(rows=48, n_req=48)
    assert _query_multiquery_num_groups(q_dec48, q_tile=4) is None
    cfg_dec48 = SimpleNamespace(
        fused_merge="auto", mxfp4=default_fused_config(q_dec48, dev, sms=188)
    )
    assert _multiquery_dense_spec(q_dec48, cfg_dec48, dev, sms=188) == (4, 15)

    # Single-request mode-2 prefill/spec (num_requests == 1): keeps packed / exact_nwave grid.
    q_prefill1 = _make_query(rows=2048, n_req=1, width_pages=64)
    assert _query_multiquery_num_groups(q_prefill1, q_tile=8) is None
    q_spec16 = _make_query(rows=16, n_req=1)
    assert _query_multiquery_num_groups(q_spec16, q_tile=4) is None
    cfg_spec16 = SimpleNamespace(
        fused_merge="auto", mxfp4=default_fused_config(q_spec16, dev, sms=188)
    )
    assert _multiquery_dense_spec(q_spec16, cfg_spec16, dev, sms=188) == (4, 47)

    # Mixed prefill+decode where rows > n_req * 6 (rows=80, n_req=5, q_tile=8):
    # warp-scan launches capped upper bound (not ceil(80/8)=10), and weighted_split stays off.
    q_mixed = _make_query(rows=80, n_req=5, width_pages=272)
    expected_groups = _qstart_max_groups_host(80, 5, 8)
    assert expected_groups == 16
    assert _query_multiquery_num_groups(q_mixed, q_tile=8) == 16
    cfg_mixed = SimpleNamespace(
        fused_merge="auto", mxfp4=default_fused_config(q_mixed, dev, sms=188)
    )
    qt, ctas = _multiquery_dense_spec(q_mixed, cfg_mixed, dev, sms=188)
    assert qt == 8
    assert ctas == multiquery_ctas(80, 272 * 64, 188, 8, num_groups=16)
    _, weighted_split, _, _ = _multiquery_dispatch_plan(
        q_mixed, dev, qt, ctas, hierarchical=False, sms=188
    )
    assert weighted_split is False

    # Small-batch request-aligned (rows=64, n_req=11, q_tile=6): stays on req_aligned (11 groups),
    # whereas forcing q_tile=4 (64 > 11*4) switches to warp-scan (25 groups) and disables weighted_split.
    q_ra = _make_query(rows=64, n_req=11, width_pages=272)
    assert _query_multiquery_num_groups(q_ra, q_tile=6) == 11
    assert _query_multiquery_num_groups(q_ra, q_tile=4) == 25
    _, ws_q4, _, _ = _multiquery_dispatch_plan(
        q_ra, dev, 4, 7, hierarchical=False, sms=188
    )
    assert ws_q4 is False


def test_qstart_warp_stepper_asserts_nonzero_ast_rewrites():
    """Fail clearly if warp shuffles are refactored out of the target function."""

    def _no_shuffles(group, rows, query_start_loc, n_req, q_tile, lane, group_meta):
        group_meta[0] = 0
        group_meta[1] = 0
        group_meta[2] = 0

    with pytest.raises(AssertionError, match="no cute.arch.shuffle_sync"):
        _compile_real_warp_kernel_stepper(_no_shuffles)
