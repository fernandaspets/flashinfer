"""CPU & GPU verification for Wave 32 -> 32.3 W4A8 MoE prefill and SMEM prequant route."""

from __future__ import annotations

import inspect
import re

import cutlass
import cutlass.cute as cute
from cutlass.cute.runtime import make_ptr
import numpy as np
import pytest
import torch

from b12x._lib.quant import csf_inline
from b12x._lib.utils.device import current_cuda_stream
from b12x.loader._csf_blocks import export_csf_blocks
from b12x.moe import fused_moe
from b12x.moe._shared.kernels import _w4a8_mma as mma_mod
from b12x.moe._shared.kernels import w4a8_phase1 as p1_mod
from b12x.moe._shared.kernels import w4a8_phase2 as p2_mod
from b12x.moe._shared.kernels.w4a8_phase1 import W4A8MaterializedPhase1Kernel
from b12x.moe._shared.kernels.w4a8_phase2 import W4A8MaterializedPhase2Kernel
from b12x.moe.fused_moe import _impl as impl
from b12x.moe.fused_moe import _preparation as prep
from tests.experimental.b12x.conftest import require_b12x


# ---------------------------------------------------------------------------
# CPU structural & contract tests
# ---------------------------------------------------------------------------


def test_wave323_sm120_defaults_and_zero_env_sprawl() -> None:
    """Verify Gate-2-locked SM120 defaults on P1 & P2 and zero env-var sprawl."""
    p1 = W4A8MaterializedPhase1Kernel(source_tile_m=128, n64_repacked=False)
    p2 = W4A8MaterializedPhase2Kernel(source_tile_m=128, n64_repacked=False)

    # Phase 1 Wave 32.3 SM120 defaults
    assert p1.icache_opt is True
    assert p1.p1_tma_first is True
    assert p1.p1_break_mov_storm == 1
    assert p1.use_tok_smem is False  # dropped when hoist_a_gather and icache_opt
    assert p1.icache_v2 is False
    assert p1._tma_csf_codes_req is False

    # Phase 2 Wave 32.3 SM120 defaults
    assert p2.icache_opt is True
    assert p2.fused_ldsm_mma4x is True
    assert p2.l2_fix is True
    assert p2.p2_prune_k1_sync is True
    assert p2.icache_v2 is False
    assert p2._tma_csf_codes_req is False
    assert p2.p2_compact_patch is False

    # k128_bid_min_m supports 112 (matching new fine_m_ladder compute_m=112 rung).
    assert (
        W4A8MaterializedPhase1Kernel(
            source_tile_m=128, k128_bid_min_m=112
        ).k128_bid_min_m
        == 112
    )
    assert (
        W4A8MaterializedPhase2Kernel(
            source_tile_m=128, k128_bid_min_m=112
        ).k128_bid_min_m
        == 112
    )

    # Invalid options raise ValueError.
    with pytest.raises(ValueError, match="p1_break_mov_storm"):
        W4A8MaterializedPhase1Kernel(source_tile_m=128, p1_break_mov_storm=3)

    # P8 subclasses skip __init__; class defaults must expose safe values for every new attr.
    class _P8LikeP1(W4A8MaterializedPhase1Kernel):
        def __init__(self):
            pass

    class _P8LikeP2(W4A8MaterializedPhase2Kernel):
        def __init__(self):
            pass

    p8_p1 = _P8LikeP1()
    for attr in (
        "icache_opt",
        "icache_v2",
        "_tma_csf_codes_req",
        "p1_tma_first",
    ):
        assert getattr(p8_p1, attr) is False
    assert p8_p1.p1_break_mov_storm == 0

    p8_p2 = _P8LikeP2()
    for attr in (
        "icache_opt",
        "fused_ldsm_mma4x",
        "icache_v2",
        "p2_prune_k1_sync",
        "_tma_csf_codes_req",
        "l2_fix",
        "p2_compact_patch",
    ):
        assert getattr(p8_p2, attr) is False

    # Zero env-var sprawl in the ported kernel modules.
    for mod in (csf_inline, mma_mod, p1_mod, p2_mod):
        src = inspect.getsource(mod)
        assert not re.search(r"os\.environ|os\.getenv|B12X_", src), (
            f"Unexpected env var lookup in {mod.__name__}"
        )

    # Compile-spec version bump & SMEM prequant support bounds.
    impl_src = inspect.getsource(impl)
    dynamic_ver_match = re.search(r'"integration\.tp_moe\.dynamic",\s*(\d+),', impl_src)
    assert dynamic_ver_match is not None and int(dynamic_ver_match.group(1)) == 40
    from b12x.moe._shared.kernels.dynamic.kernel import (
        _compute_dynamic_frontend_clusters,
    )

    assert (
        _compute_dynamic_frontend_clusters(188, None, external_materialized_fc1=True)
        == 180
    )
    assert (
        _compute_dynamic_frontend_clusters(188, 0, external_materialized_fc1=True)
        == 180
    )
    assert (
        _compute_dynamic_frontend_clusters(188, 2, external_materialized_fc1=True)
        == 186
    )
    assert _compute_dynamic_frontend_clusters(8, 0, external_materialized_fc1=True) == 8
    assert (
        _compute_dynamic_frontend_clusters(188, 0, external_materialized_fc1=False)
        == 188
    )
    assert '"moe.smem_prequant_route_hist"' in impl_src
    assert '"moe.smem_prequant_route_prefix_scatter"' in impl_src
    assert "B12X_MOE_SMEM_PREQUANT_ROUTE" not in impl_src
    assert "B12X_MOE_SMEM_PREQUANT_ROUTE" not in inspect.getsource(prep)
    assert impl._smem_prequant_route_supported(1) is True
    assert impl._smem_prequant_route_supported(384) is True
    assert impl._smem_prequant_route_supported(3072) is True
    assert impl._smem_prequant_route_supported(0) is False
    assert impl._smem_prequant_route_supported(3073) is False


# ---------------------------------------------------------------------------
# GPU tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("num_experts", [64, 384])
@pytest.mark.parametrize("ids_is_i32", [True, False])
@pytest.mark.parametrize("full_route_plan", [True, False])
@pytest.mark.parametrize("store_pair_idx", [False, True])
def test_smem_prequant_route_exact_parity_vs_triton(
    num_experts: int,
    ids_is_i32: bool,
    full_route_plan: bool,
    store_pair_idx: bool,
) -> None:
    """Compare SMEM-privatized CuTeDSL prequant route against Triton across edge cases."""
    device = require_b12x()
    num_topk = 6
    tile_m = 128
    gate_tile_cnt = 6
    num_tokens = 2048
    live_routes = num_tokens * num_topk

    gen = torch.Generator(device="cpu").manual_seed(
        3230 + num_experts + int(ids_is_i32)
    )
    # Mix skewed hot experts + uniform spread + invalid (-1, num_experts) entries.
    raw_ids = torch.randint(
        0, num_experts, (live_routes,), generator=gen, dtype=torch.int64
    )
    raw_ids[:1500] = torch.randint(0, 4, (1500,), generator=gen, dtype=torch.int64)
    raw_ids[1500:1540] = -1
    raw_ids[1540:1580] = num_experts
    flat_ids = raw_ids.to(
        device=device, dtype=torch.int32 if ids_is_i32 else torch.int64
    )
    flat_weights = torch.rand((live_routes,), generator=gen, dtype=torch.float32).to(
        device
    )

    max_tiles = (live_routes + tile_m - 1) // tile_m + num_experts
    rows_cap = max_tiles * tile_m

    def _alloc_outputs():
        return dict(
            row_counts=torch.full((num_experts,), -7, dtype=torch.int32, device=device),
            expert_write_rows=torch.full(
                (num_experts,), -7, dtype=torch.int32, device=device
            ),
            expert_tile_base=torch.full(
                (num_experts + 1,), -7, dtype=torch.int32, device=device
            ),
            token_map=torch.full((rows_cap,), -1, dtype=torch.int32, device=device),
            token_weights=torch.full(
                (rows_cap,), -1.0, dtype=torch.float32, device=device
            ),
            task_expert=torch.full(
                (max_tiles * gate_tile_cnt,), -1, dtype=torch.int32, device=device
            ),
            task_valid_rows=torch.full(
                (max_tiles * gate_tile_cnt,), -1, dtype=torch.int32, device=device
            ),
            barrier_count=torch.tensor([99], dtype=torch.int32, device=device),
            barrier_epoch=torch.tensor([77], dtype=torch.int32, device=device),
            task_head=torch.tensor([55], dtype=torch.int32, device=device),
            p2_task_head=torch.tensor([44], dtype=torch.int32, device=device),
        )

    out_cute = _alloc_outputs()
    out_triton = _alloc_outputs()

    impl._launch_smem_prequant_route(
        flat_ids=flat_ids,
        flat_weights=flat_weights,
        **out_cute,
        live_routes=live_routes,
        gate_tile_cnt=gate_tile_cnt if full_route_plan else 1,
        num_experts=num_experts,
        num_topk=num_topk,
        tile_m=tile_m,
        full_route_plan=full_route_plan,
        store_pair_idx=store_pair_idx,
        ids_is_i32=ids_is_i32,
    )

    block_e = 1 << (num_experts - 1).bit_length()
    impl._prequant_route_init_zero_kernel[(1,)](
        out_triton["row_counts"],
        out_triton["expert_write_rows"],
        out_triton["barrier_count"],
        out_triton["barrier_epoch"],
        out_triton["task_head"],
        out_triton["p2_task_head"],
        NUM_EXPERTS=num_experts,
        BLOCK_E=block_e,
        RESET_BARRIER=not full_route_plan,
        num_warps=4,
    )
    hist_grid = max(
        1,
        (live_routes + impl._PREQUANT_ROUTE_HIST_BLOCK - 1)
        // impl._PREQUANT_ROUTE_HIST_BLOCK,
    )
    impl._prequant_route_hist_kernel[(hist_grid,)](
        flat_ids,
        out_triton["row_counts"],
        live_routes,
        NUM_EXPERTS=num_experts,
        BLOCK_ROUTES=impl._PREQUANT_ROUTE_HIST_BLOCK,
        num_warps=4,
    )
    impl._prequant_route_prefix_kernel[(1,)](
        out_triton["row_counts"],
        out_triton["expert_tile_base"],
        NUM_EXPERTS=num_experts,
        TILE_M=tile_m,
        BLOCK_E=block_e,
        num_warps=4,
    )
    if full_route_plan:
        scatter_grid = max(
            1,
            (live_routes + impl._PREQUANT_ROUTE_SCATTER_BLOCK - 1)
            // impl._PREQUANT_ROUTE_SCATTER_BLOCK,
        )
        impl._prequant_route_scatter_kernel[(scatter_grid,)](
            flat_ids,
            flat_weights,
            out_triton["row_counts"],
            out_triton["expert_write_rows"],
            out_triton["expert_tile_base"],
            out_triton["token_map"],
            out_triton["token_weights"],
            out_triton["task_expert"],
            out_triton["task_valid_rows"],
            live_routes,
            gate_tile_cnt,
            NUM_EXPERTS=num_experts,
            NUM_TOPK=num_topk,
            TILE_M=tile_m,
            BLOCK_ROUTES=impl._PREQUANT_ROUTE_SCATTER_BLOCK,
            STORE_PAIR_IDX=store_pair_idx,
            num_warps=4,
        )
    torch.cuda.synchronize()

    assert torch.equal(out_cute["row_counts"], out_triton["row_counts"])
    assert torch.equal(out_cute["expert_write_rows"], out_triton["expert_write_rows"])
    assert torch.equal(out_cute["expert_tile_base"], out_triton["expert_tile_base"])
    assert out_cute["task_head"].item() == 0
    assert out_cute["p2_task_head"].item() == 0
    if not full_route_plan:
        assert out_cute["barrier_count"].item() == 0
        assert out_cute["barrier_epoch"].item() == 0
    else:
        total_tiles = int(out_cute["expert_tile_base"][-1].item())
        assert total_tiles > 0
        # Every active physical tile's metadata must match exactly.
        meta_idx = torch.arange(total_tiles, device=device) * gate_tile_cnt
        assert torch.equal(
            out_cute["task_expert"][meta_idx], out_triton["task_expert"][meta_idx]
        )
        assert torch.equal(
            out_cute["task_valid_rows"][meta_idx],
            out_triton["task_valid_rows"][meta_idx],
        )

        # Per-expert multiset of (token_map, token_weights) must match identically.
        eb = out_cute["expert_tile_base"].cpu().tolist()
        rc = out_cute["row_counts"].cpu().tolist()
        tm_c = out_cute["token_map"].cpu()
        tw_c = out_cute["token_weights"].cpu()
        tm_t = out_triton["token_map"].cpu()
        tw_t = out_triton["token_weights"].cpu()
        for e in range(num_experts):
            cnt = rc[e]
            if cnt == 0:
                continue
            start = eb[e] * tile_m
            pairs_c = sorted(
                zip(
                    tm_c[start : start + cnt].tolist(),
                    tw_c[start : start + cnt].tolist(),
                )
            )
            pairs_t = sorted(
                zip(
                    tm_t[start : start + cnt].tolist(),
                    tw_t[start : start + cnt].tolist(),
                )
            )
            assert pairs_c == pairs_t, f"Expert {e} scatter multiset mismatch"


def test_smem_prequant_route_zero_routes_and_cudagraph_replay() -> None:
    """Verify live_routes==0 safety, zero persistent alloc leak, and CUDA graph replay."""
    device = require_b12x()
    E, num_topk, tile_m, gate_tile_cnt = 384, 6, 128, 6
    live_routes = 1024 * num_topk
    max_tiles = (live_routes + tile_m - 1) // tile_m + E
    rows_cap = max_tiles * tile_m

    flat_ids = torch.randint(0, E, (live_routes,), dtype=torch.int32, device=device)
    flat_weights = torch.rand((live_routes,), dtype=torch.float32, device=device)
    bufs = dict(
        row_counts=torch.zeros((E,), dtype=torch.int32, device=device),
        expert_write_rows=torch.zeros((E,), dtype=torch.int32, device=device),
        expert_tile_base=torch.zeros((E + 1,), dtype=torch.int32, device=device),
        token_map=torch.zeros((rows_cap,), dtype=torch.int32, device=device),
        token_weights=torch.zeros((rows_cap,), dtype=torch.float32, device=device),
        task_expert=torch.zeros(
            (max_tiles * gate_tile_cnt,), dtype=torch.int32, device=device
        ),
        task_valid_rows=torch.zeros(
            (max_tiles * gate_tile_cnt,), dtype=torch.int32, device=device
        ),
        barrier_count=torch.ones((1,), dtype=torch.int32, device=device),
        barrier_epoch=torch.ones((1,), dtype=torch.int32, device=device),
        task_head=torch.ones((1,), dtype=torch.int32, device=device),
        p2_task_head=torch.ones((1,), dtype=torch.int32, device=device),
    )

    # 1. live_routes == 0 must zero counters & set expert_tile_base[-1] == 0 cleanly.
    impl._launch_smem_prequant_route(
        flat_ids=flat_ids,
        flat_weights=flat_weights,
        **bufs,
        live_routes=0,
        gate_tile_cnt=gate_tile_cnt,
        num_experts=E,
        num_topk=num_topk,
        tile_m=tile_m,
        full_route_plan=True,
        store_pair_idx=False,
        ids_is_i32=True,
    )
    torch.cuda.synchronize()
    assert bufs["expert_tile_base"][-1].item() == 0
    assert bufs["row_counts"].sum().item() == 0
    assert bufs["task_head"].item() == 0
    assert bufs["p2_task_head"].item() == 0

    # 2. Warmup + verify eager memory returns to baseline (no leaked global cta_counts).
    def _call():
        impl._launch_smem_prequant_route(
            flat_ids=flat_ids,
            flat_weights=flat_weights,
            **bufs,
            live_routes=live_routes,
            gate_tile_cnt=gate_tile_cnt,
            num_experts=E,
            num_topk=num_topk,
            tile_m=tile_m,
            full_route_plan=True,
            store_pair_idx=False,
            ids_is_i32=True,
        )

    _call()
    torch.cuda.synchronize()
    mem_before = torch.cuda.memory_allocated(device)
    _call()
    torch.cuda.synchronize()
    assert torch.cuda.memory_allocated(device) == mem_before

    # 3. CUDA graph capture + replay on mutated inputs.
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        _call()
    new_ids = torch.randint(0, 8, (live_routes,), dtype=torch.int32, device=device)
    flat_ids.copy_(new_ids)
    g.replay()
    torch.cuda.synchronize()
    expected_counts = torch.bincount(new_ids.to(torch.int64), minlength=E).to(
        torch.int32
    )
    assert torch.equal(bufs["row_counts"], expected_counts)
    assert bufs["expert_tile_base"][-1].item() == int(
        ((expected_counts + tile_m - 1) // tile_m).sum().item()
    )


def _make_inline_csf_tensor(
    num_experts: int,
    rows: int,
    cols: int,
    *,
    group_rows: int,
    seed: int,
    device: torch.device,
):
    from b12x._lib.quant._csf_prepare import prepare_csf_payload
    from b12x._lib.quant.csf_inline import CsfInlineReader
    from b12x.loader._csf_source import upload_csf_planes

    rng = np.random.default_rng(seed)
    planes = []
    for _ in range(num_experts):
        bases = rng.integers(121, 126, rows, dtype=np.uint8)
        bits = rng.integers(0, 2, (rows, cols), dtype=np.uint8)
        positions = np.arange(0, rows * cols, 97, dtype=np.uint32)
        values = rng.integers(119, 127, len(positions), dtype=np.uint32)
        selectors = np.packbits(bits, axis=1, bitorder="little")
        fixed = torch.from_numpy(
            np.concatenate(
                (bases.reshape(-1, 16), selectors.reshape(rows // 16, -1)), 1
            )
        )
        exc = torch.from_numpy(positions | (values << 24))
        planes.append(
            export_csf_blocks(fixed, exc, rows=rows, columns=cols, quantization="mxfp4")
        )
    payload = prepare_csf_payload(
        upload_csf_planes(tuple(planes), device),
        destination=2,
        group_rows=group_rows,
    )
    sections = rows // group_rows
    reader = CsfInlineReader(
        (rows, cols, 1, 9, group_rows, cols, num_experts, 8, 1, 2, sections),
        branchless=True,
    )
    return payload.storage, reader


def _run_standalone_p1_p2(
    p1: W4A8MaterializedPhase1Kernel,
    p2: W4A8MaterializedPhase2Kernel,
    *,
    packed_a: torch.Tensor,
    scale_storage: torch.Tensor,
    w13_rp: torch.Tensor,
    w13_sfb: torch.Tensor,
    down_rp: torch.Tensor,
    down_sfb: torch.Tensor,
    token_map: torch.Tensor,
    token_weights: torch.Tensor,
    task_expert: torch.Tensor,
    task_valid: torch.Tensor,
    expert_base: torch.Tensor,
    alpha: torch.Tensor,
    input_gs: torch.Tensor,
    down_alpha: torch.Tensor,
    global_scale: torch.Tensor,
    num_tokens: int,
    K: int,
    inter_tiles: int,
    input_k128_tiles: int,
    packed_w13_tiles: int,
    packed_out_tiles: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    rows_capacity = token_map.numel()
    words_per_row = inter_tiles * 32
    inter_total_words = rows_capacity * words_per_row + inter_tiles * rows_capacity
    inter_buf = torch.zeros((inter_total_words,), dtype=torch.uint32, device=device)
    scatter_out = torch.zeros((num_tokens, K), dtype=torch.bfloat16, device=device)
    lut = torch.zeros((1,), dtype=torch.uint8, device=device)
    rot = torch.zeros((1,), dtype=torch.float16, device=device)
    p1_head = torch.zeros((1,), dtype=torch.int32, device=device)
    p2_head = torch.zeros((1,), dtype=torch.int32, device=device)
    E = alpha.numel()

    def _p(dtype, t, align=16):
        return make_ptr(
            dtype, t.data_ptr(), cute.AddressSpace.gmem, assumed_align=align
        )

    @cute.jit
    def _wrap_p1(
        pa_p,
        sc_p,
        w13_p,
        sfb_p,
        inter_p,
        tm_p,
        tw_p,
        te_p,
        tv_p,
        eb_p,
        al_p,
        gs_p,
        lut_p,
        rot_p,
        th_p,
        p2h_p,
        stream,
    ):
        p1(
            cute.make_tensor(pa_p, cute.make_layout((packed_a.numel(),), stride=(1,))),
            cute.make_tensor(
                sc_p, cute.make_layout((scale_storage.numel(),), stride=(1,))
            ),
            cute.make_tensor(w13_p, cute.make_layout((w13_rp.numel(),), stride=(1,))),
            cute.make_tensor(
                sfb_p,
                cute.make_layout((w13_sfb.numel(),), stride=(1,)),
            ),
            cute.make_tensor(
                inter_p, cute.make_layout((inter_total_words,), stride=(1,))
            ),
            cute.make_tensor(tm_p, cute.make_layout((rows_capacity,), stride=(1,))),
            cute.make_tensor(tw_p, cute.make_layout((rows_capacity,), stride=(1,))),
            cute.make_tensor(
                te_p, cute.make_layout((task_expert.numel(),), stride=(1,))
            ),
            cute.make_tensor(
                tv_p, cute.make_layout((task_valid.numel(),), stride=(1,))
            ),
            cute.make_tensor(eb_p, cute.make_layout((E + 1,), stride=(1,))),
            cute.make_tensor(al_p, cute.make_layout((E,), stride=(1,))),
            cute.make_tensor(gs_p, cute.make_layout((E,), stride=(1,))),
            cute.make_tensor(lut_p, cute.make_layout((1,), stride=(1,))),
            cute.make_tensor(rot_p, cute.make_layout((1,), stride=(1,))),
            cutlass.Int32(input_k128_tiles),
            cutlass.Int32(inter_tiles),
            cutlass.Int32(packed_w13_tiles),
            cutlass.Int32(16),
            stream,
            task_head=cute.make_tensor(th_p, cute.make_layout((1,), stride=(1,))),
            p2_task_head=cute.make_tensor(p2h_p, cute.make_layout((1,), stride=(1,))),
        )

    @cute.jit
    def _wrap_p2(
        inter_p,
        dn_p,
        sfb_p,
        sc_p,
        tm_p,
        tw_p,
        te_p,
        tv_p,
        eb_p,
        da_p,
        gs_p,
        lut_p,
        th_p,
        p1h_p,
        stream,
    ):
        p2(
            cute.make_tensor(
                inter_p, cute.make_layout((inter_total_words,), stride=(1,))
            ),
            cute.make_tensor(dn_p, cute.make_layout((down_rp.numel(),), stride=(1,))),
            cute.make_tensor(sfb_p, cute.make_layout((down_sfb.numel(),), stride=(1,))),
            cute.make_tensor(sc_p, cute.make_layout((num_tokens, K), stride=(K, 1))),
            cute.make_tensor(tm_p, cute.make_layout((rows_capacity,), stride=(1,))),
            cute.make_tensor(tw_p, cute.make_layout((rows_capacity,), stride=(1,))),
            cute.make_tensor(
                te_p, cute.make_layout((task_expert.numel(),), stride=(1,))
            ),
            cute.make_tensor(
                tv_p, cute.make_layout((task_valid.numel(),), stride=(1,))
            ),
            cute.make_tensor(eb_p, cute.make_layout((E + 1,), stride=(1,))),
            cute.make_tensor(da_p, cute.make_layout((E,), stride=(1,))),
            cute.make_tensor(gs_p, cute.make_layout((E,), stride=(1,))),
            cute.make_tensor(lut_p, cute.make_layout((1,), stride=(1,))),
            cutlass.Int32(inter_tiles),
            cutlass.Int32(packed_out_tiles),
            cutlass.Int32(16),
            cutlass.Int32(0),
            stream,
            task_head=cute.make_tensor(th_p, cute.make_layout((1,), stride=(1,))),
            p1_task_head=cute.make_tensor(p1h_p, cute.make_layout((1,), stride=(1,))),
        )

    sfb_p1_dt = cutlass.Uint8 if w13_sfb.dtype == torch.uint8 else cutlass.Uint32
    sfb_p2_dt = cutlass.Uint8 if down_sfb.dtype == torch.uint8 else cutlass.Uint32
    p1_args = (
        _p(cutlass.Uint32, packed_a),
        _p(cutlass.Uint8, scale_storage),
        _p(cutlass.Uint32, w13_rp),
        _p(sfb_p1_dt, w13_sfb),
        _p(cutlass.Uint32, inter_buf),
        _p(cutlass.Int32, token_map, 4),
        _p(cutlass.Float32, token_weights, 4),
        _p(cutlass.Int32, task_expert, 4),
        _p(cutlass.Int32, task_valid, 4),
        _p(cutlass.Int32, expert_base, 4),
        _p(cutlass.Float32, alpha, 4),
        _p(cutlass.Float32, input_gs, 4),
        _p(cutlass.Uint8, lut, 4),
        _p(cutlass.Float16, rot, 4),
        _p(cutlass.Int32, p1_head, 4),
        _p(cutlass.Int32, p2_head, 4),
        current_cuda_stream(),
    )
    fn_p1 = cute.compile(_wrap_p1, *p1_args)
    fn_p1(*p1_args)

    p2_args = (
        _p(cutlass.Uint32, inter_buf),
        _p(cutlass.Uint32, down_rp),
        _p(sfb_p2_dt, down_sfb),
        _p(cutlass.BFloat16, scatter_out),
        _p(cutlass.Int32, token_map, 4),
        _p(cutlass.Float32, token_weights, 4),
        _p(cutlass.Int32, task_expert, 4),
        _p(cutlass.Int32, task_valid, 4),
        _p(cutlass.Int32, expert_base, 4),
        _p(cutlass.Float32, down_alpha, 4),
        _p(cutlass.Float32, global_scale, 4),
        _p(cutlass.Uint8, lut, 4),
        _p(cutlass.Int32, p2_head, 4),
        _p(cutlass.Int32, p1_head, 4),
        current_cuda_stream(),
    )
    fn_p2 = cute.compile(_wrap_p2, *p2_args)
    fn_p2(*p2_args)
    torch.cuda.synchronize()
    return inter_buf, scatter_out


def test_w4a8_wave323_p1_p2_parity() -> None:
    """Verify exact/0-ULP parity across Wave 32.3 P1/P2 defaults and icache_v2."""
    device = require_b12x()
    # 11 valid tiles across 8 experts (every non-final tile of an expert is full 128 rows,
    # matching real route-plan invariants): exercises 3-tile, 2-tile, and 1-tile experts
    # AND hits every compute_m rung including 16, 32, 48, 64, 80, 96, 112, 128!
    expert_tiles = [
        (0, 128),
        (0, 128),
        (0, 108),  # compute_m=112 rung!
        (1, 128),
        (1, 75),  # compute_m=80
        (2, 92),  # compute_m=96
        (3, 64),  # compute_m=64
        (4, 45),  # compute_m=48
        (5, 28),  # compute_m=32
        (6, 10),  # compute_m=16
        (7, 128),  # single full 128 tile
    ]
    E = 8
    total_tiles = len(expert_tiles)
    rows_capacity = total_tiles * 128
    K = 512
    N = 512
    input_k128_tiles = K // 128
    inter_tiles = N // 128
    packed_w13_tiles = (2 * N) // 256
    packed_out_tiles = K // 256

    gen = torch.Generator(device="cpu").manual_seed(32399)
    packed_a = (
        torch.randint(
            0x30,
            0x46,
            (rows_capacity * input_k128_tiles * 32 * 4,),
            generator=gen,
            dtype=torch.uint8,
        )
        .view(torch.uint32)
        .to(device)
    )
    scale_storage = torch.full(
        (rows_capacity * input_k128_tiles * 4,), 0x7F, dtype=torch.uint8, device=device
    )
    w13_rp = torch.randint(
        0,
        1 << 30,
        (E * packed_w13_tiles * input_k128_tiles * 4096,),
        generator=gen,
        dtype=torch.int32,
    ).to(device=device, dtype=torch.uint32)
    w13_sfb_dense = torch.full(
        (E * packed_w13_tiles * input_k128_tiles * 256,),
        0x7F7F7F7F,
        dtype=torch.int32,
        device=device,
    ).to(torch.uint32)
    down_rp = torch.randint(
        0,
        1 << 30,
        (E * packed_out_tiles * inter_tiles * 4096,),
        generator=gen,
        dtype=torch.int32,
    ).to(device=device, dtype=torch.uint32)
    down_sfb_dense = torch.full(
        (E * packed_out_tiles * inter_tiles * 256,),
        0x7F7F7F7F,
        dtype=torch.int32,
        device=device,
    ).to(torch.uint32)

    # Distinct token per row -> deterministic non-colliding scatter-add so every variant matches 0-ULP!
    num_tokens = rows_capacity
    token_map = torch.arange(rows_capacity, dtype=torch.int32, device=device)
    token_weights = torch.full(
        (rows_capacity,), 0.25, dtype=torch.float32, device=device
    )
    task_expert = torch.repeat_interleave(
        torch.tensor([e for e, _ in expert_tiles], dtype=torch.int32, device=device),
        inter_tiles,
    )
    task_valid = torch.repeat_interleave(
        torch.tensor([v for _, v in expert_tiles], dtype=torch.int32, device=device),
        inter_tiles,
    )
    eb_list = [0]
    for e in range(E):
        eb_list.append(eb_list[-1] + sum(1 for ex, _ in expert_tiles if ex == e))
    expert_base = torch.tensor(eb_list, dtype=torch.int32, device=device)
    alpha = torch.full((E,), 0.5, dtype=torch.float32, device=device)
    input_gs = torch.ones((E,), dtype=torch.float32, device=device)
    down_alpha = torch.full((E,), 0.5, dtype=torch.float32, device=device)
    global_scale = torch.ones((E,), dtype=torch.float32, device=device)

    common = dict(
        packed_a=packed_a,
        scale_storage=scale_storage,
        w13_rp=w13_rp,
        w13_sfb=w13_sfb_dense,
        down_rp=down_rp,
        down_sfb=down_sfb_dense,
        token_map=token_map,
        token_weights=token_weights,
        task_expert=task_expert,
        task_valid=task_valid,
        expert_base=expert_base,
        alpha=alpha,
        input_gs=input_gs,
        down_alpha=down_alpha,
        global_scale=global_scale,
        num_tokens=num_tokens,
        K=K,
        inter_tiles=inter_tiles,
        input_k128_tiles=input_k128_tiles,
        packed_w13_tiles=packed_w13_tiles,
        packed_out_tiles=packed_out_tiles,
        device=device,
    )

    # 1. Baseline Wave 31.5 flags (all Wave 32+ knobs OFF)
    p1_ref = W4A8MaterializedPhase1Kernel(
        source_tile_m=128,
        num_topk=1,
        icache_opt=False,
        p1_tma_first=False,
        p1_break_mov_storm=0,
    )
    p2_ref = W4A8MaterializedPhase2Kernel(
        source_tile_m=128,
        icache_opt=False,
        fused_ldsm_mma4x=False,
        l2_fix=False,
        p2_prune_k1_sync=False,
    )
    inter_ref, out_ref = _run_standalone_p1_p2(p1_ref, p2_ref, **common)
    assert out_ref.ne(0).any()

    # 2. Wave 32.3 default SM120 flags
    p1_w323 = W4A8MaterializedPhase1Kernel(source_tile_m=128, num_topk=1)
    p2_w323 = W4A8MaterializedPhase2Kernel(source_tile_m=128)
    inter_w323, out_w323 = _run_standalone_p1_p2(p1_w323, p2_w323, **common)
    assert torch.equal(inter_w323, inter_ref), (
        "Wave 32.3 default P1 diverged from Wave 31.5 ref"
    )
    assert torch.equal(out_w323, out_ref), (
        "Wave 32.3 default P2 diverged from Wave 31.5 ref"
    )

    # 3. Optional Wave 32.3 icache_v2 knobs
    p1_opt = W4A8MaterializedPhase1Kernel(
        source_tile_m=128,
        num_topk=1,
        icache_v2=True,
    )
    p2_opt = W4A8MaterializedPhase2Kernel(
        source_tile_m=128,
        icache_v2=True,
    )
    inter_opt, out_opt = _run_standalone_p1_p2(p1_opt, p2_opt, **common)
    assert torch.equal(inter_opt, inter_ref), "Wave 32.3 optional P1 knobs diverged"
    assert torch.equal(out_opt, out_ref), "Wave 32.3 optional P2 knobs diverged"


def test_w4a8_wave323_csf_compact_patch_and_tma_codes_parity() -> None:
    """Verify inline CSF compact_patch + tma_csf_codes match baseline inline CSF on P1 & P2."""
    device = require_b12x()
    expert_tiles = [(0, 128), (0, 105), (1, 80), (2, 48), (3, 12)]
    E = 4
    rows_capacity = len(expert_tiles) * 128
    K, N = 512, 512
    input_k128_tiles, inter_tiles = K // 128, N // 128
    packed_w13_tiles, packed_out_tiles = (2 * N) // 256, K // 256

    gen = torch.Generator(device="cpu").manual_seed(32355)
    packed_a = (
        torch.randint(
            0x30,
            0x46,
            (rows_capacity * input_k128_tiles * 32 * 4,),
            generator=gen,
            dtype=torch.uint8,
        )
        .view(torch.uint32)
        .to(device)
    )
    scale_storage = torch.full(
        (rows_capacity * input_k128_tiles * 4,), 0x7F, dtype=torch.uint8, device=device
    )
    w13_rp = torch.randint(
        0,
        1 << 30,
        (E * packed_w13_tiles * input_k128_tiles * 4096,),
        generator=gen,
        dtype=torch.int32,
    ).to(device=device, dtype=torch.uint32)
    down_rp = torch.randint(
        0,
        1 << 30,
        (E * packed_out_tiles * inter_tiles * 4096,),
        generator=gen,
        dtype=torch.int32,
    ).to(device=device, dtype=torch.uint32)
    w13_csf_storage, w13_reader = _make_inline_csf_tensor(
        E, 2 * N, K // 32, group_rows=N, seed=811, device=device
    )
    down_csf_storage, down_reader = _make_inline_csf_tensor(
        E, K, N // 32, group_rows=K, seed=812, device=device
    )
    assert w13_reader.can_tma_compact_1bit_codes is True
    assert down_reader.can_tma_compact_1bit_codes is True

    token_map = torch.arange(rows_capacity, dtype=torch.int32, device=device)
    token_weights = torch.full(
        (rows_capacity,), 0.25, dtype=torch.float32, device=device
    )
    task_expert = torch.repeat_interleave(
        torch.tensor([e for e, _ in expert_tiles], dtype=torch.int32, device=device),
        inter_tiles,
    )
    task_valid = torch.repeat_interleave(
        torch.tensor([v for _, v in expert_tiles], dtype=torch.int32, device=device),
        inter_tiles,
    )
    eb_list = [0]
    for e in range(E):
        eb_list.append(eb_list[-1] + sum(1 for ex, _ in expert_tiles if ex == e))
    expert_base = torch.tensor(eb_list, dtype=torch.int32, device=device)
    alpha = torch.full((E,), 0.5, dtype=torch.float32, device=device)
    input_gs = torch.ones((E,), dtype=torch.float32, device=device)
    down_alpha = torch.full((E,), 0.5, dtype=torch.float32, device=device)
    global_scale = torch.ones((E,), dtype=torch.float32, device=device)

    common = dict(
        packed_a=packed_a,
        scale_storage=scale_storage,
        w13_rp=w13_rp,
        w13_sfb=w13_csf_storage,
        down_rp=down_rp,
        down_sfb=down_csf_storage,
        token_map=token_map,
        token_weights=token_weights,
        task_expert=task_expert,
        task_valid=task_valid,
        expert_base=expert_base,
        alpha=alpha,
        input_gs=input_gs,
        down_alpha=down_alpha,
        global_scale=global_scale,
        num_tokens=rows_capacity,
        K=K,
        inter_tiles=inter_tiles,
        input_k128_tiles=input_k128_tiles,
        packed_w13_tiles=packed_w13_tiles,
        packed_out_tiles=packed_out_tiles,
        device=device,
    )

    p1_base = W4A8MaterializedPhase1Kernel(source_tile_m=128, num_topk=1)
    p1_base.csf_inline = True
    p1_base.csf_reader = w13_reader
    p2_base = W4A8MaterializedPhase2Kernel(source_tile_m=128)
    p2_base.csf_inline = True
    p2_base.csf_reader = down_reader
    inter_base, out_base = _run_standalone_p1_p2(p1_base, p2_base, **common)
    assert out_base.ne(0).any()

    p1_tma = W4A8MaterializedPhase1Kernel(
        source_tile_m=128, num_topk=1, icache_v2=True, tma_csf_codes=True
    )
    p1_tma.csf_inline = True
    p1_tma.csf_reader = w13_reader
    assert p1_tma._use_tma_csf_codes is True

    p2_tma = W4A8MaterializedPhase2Kernel(
        source_tile_m=128, p2_compact_patch=True, tma_csf_codes=True
    )
    p2_tma.csf_inline = True
    p2_tma.csf_reader = down_reader
    assert p2_tma._use_tma_csf_codes is True

    inter_tma, out_tma = _run_standalone_p1_p2(p1_tma, p2_tma, **common)
    assert torch.equal(inter_tma, inter_base), (
        "TMA CSF codes + compact_patch diverged on P1"
    )
    assert torch.equal(out_tma, out_base), (
        "TMA CSF codes + compact_patch diverged on P2"
    )
