"""PTX/PDL, exact permutation/tie-break, and end-to-end W4A8 parity tests for longest-first routing."""

from __future__ import annotations

import glob
import os
import re
import shutil
import subprocess
import tempfile

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import pytest
import torch
from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream
from cutlass.cutlass_dsl import Int32

from b12x.moe import fused_moe
from b12x.moe._shared.kernels.prequant_route_cute import PrequantRoutePlanCute
from b12x.moe.fused_moe._tuning import MoeDecodeConfig
from b12x.preparation import PreparationSession, PreparedCall


def _is_sm120_cuda() -> bool:
    if not torch.cuda.is_available():
        return False
    major, minor = torch.cuda.get_device_capability(0)
    return major == 12 and minor == 0


def _requires_sm120():
    return pytest.mark.skipif(
        not _is_sm120_cuda(),
        reason="requires an SM120 (RTX 5090 / RTX PRO 6000) CUDA device",
    )


def _reference_longest_first(
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    num_experts: int,
    tile_m: int,
    num_topk: int,
    store_pair_idx: bool,
    sort_experts_desc: bool,
    live_tokens: int | None = None,
):
    ids_all = topk_ids.cpu().tolist()
    ws_all = topk_weights.cpu().tolist()
    max_tokens = len(ids_all) // num_topk
    active_tokens = (
        max_tokens if live_tokens is None else max(0, min(live_tokens, max_tokens))
    )
    active_routes = active_tokens * num_topk

    counts = [0] * num_experts
    per_expert: list[list[tuple[int, float]]] = [[] for _ in range(num_experts)]
    for idx in range(active_routes):
        e = ids_all[idx]
        w = ws_all[idx]
        if 0 <= e < num_experts:
            counts[e] += 1
            map_val = idx if store_pair_idx else (idx // num_topk)
            per_expert[e].append((map_val, float(w)))

    if sort_experts_desc and num_experts <= 512:
        order = sorted(range(num_experts), key=lambda e: (-counts[e], e))
    else:
        order = list(range(num_experts))

    tile_base = [0] * (num_experts + 1)
    running = 0
    for e in order:
        tile_base[e] = running
        running += (counts[e] + tile_m - 1) // tile_m
    tile_base[num_experts] = running

    expected_tiles: dict[int, tuple[int, int]] = {}
    for e in order:
        n_tiles = (counts[e] + tile_m - 1) // tile_m
        for ti in range(n_tiles):
            phys_tile = tile_base[e] + ti
            valid = min(tile_m, counts[e] - ti * tile_m)
            expected_tiles[phys_tile] = (e, valid)
    return counts, tile_base, per_expert, expected_tiles, order


@pytest.mark.parametrize("use_pdl", [True, False])
@pytest.mark.parametrize("zero_scatter", [True, False])
def test_prequant_route_longest_first_ptx_pdl_and_zero_spills(
    use_pdl: bool, zero_scatter: bool
):
    """PrequantRoutePlanCute(sort_experts_desc=True) emits 0 spills and respects PDL wait order."""
    E, M, topk, tile_m, gate_tiles = 96, 8192, 6, 128, 36
    live = M * topk
    max_tiles = (live + E * tile_m) // tile_m + E

    fake_i32 = lambda n: make_fake_compact_tensor(
        cutlass.Int32, (n,), stride_order=(0,), assumed_align=4
    )
    fake_f32 = lambda n: make_fake_compact_tensor(
        cutlass.Float32, (n,), stride_order=(0,), assumed_align=4
    )
    fake_bf16_2d = make_fake_compact_tensor(
        cutlass.BFloat16, (M, 5120), stride_order=(1, 0), assumed_align=16
    )
    stream = make_fake_stream(use_tvm_ffi_env_stream=False)

    planner = PrequantRoutePlanCute(
        tile_m=tile_m,
        num_topk=topk,
        store_pair_idx=not zero_scatter,
        zero_scatter=zero_scatter,
        use_pdl=use_pdl,
        sort_experts_desc=True,
    )

    with tempfile.TemporaryDirectory(prefix="prequant_desc_ptx_") as td:
        cute.compile(
            planner,
            fake_i32(live),
            fake_f32(live),
            fake_i32(E),
            fake_i32(E),
            fake_i32(E + 1),
            fake_i32(max_tiles * tile_m),
            fake_f32(max_tiles * tile_m),
            fake_i32(max_tiles * gate_tiles),
            fake_i32(max_tiles * gate_tiles),
            fake_bf16_2d,
            fake_i32(1),
            fake_i32(1),
            Int32(gate_tiles),
            stream,
            fake_i32(1),
            Int32(1),
            options=f"--gpu-arch=sm_120a --keep-ptx --dump-dir={td}",
        )
        ptx_files = sorted(glob.glob(os.path.join(td, "*.ptx")))
        assert ptx_files
        ptx_path = ptx_files[0]
        ptx = open(ptx_path, encoding="utf-8").read()

        if use_pdl:
            entries = re.split(r"(?=\.visible\s+\.entry\s+)", ptx)
            checked = 0
            for chunk in entries:
                m = re.match(r"\.visible\s+\.entry\s+(\S+)\(", chunk)
                if not m:
                    continue
                checked += 1
                lines = chunk.splitlines()
                wait_idxs = [
                    i for i, ln in enumerate(lines) if "griddepcontrol.wait;" in ln
                ]
                st_idxs = [
                    i for i, ln in enumerate(lines) if re.search(r"\bst\.global\b", ln)
                ]
                assert len(wait_idxs) == 1, f"{m.group(1)}: waits={wait_idxs}"
                assert all(idx > wait_idxs[0] for idx in st_idxs), (
                    f"{m.group(1)}: st.global before griddepcontrol.wait"
                )
            assert checked > 0

        ptxas = shutil.which("ptxas")
        if ptxas is not None:
            cubin_out = os.path.join(td, "out.cubin")
            res = subprocess.run(
                [ptxas, "-arch=sm_120a", "-v", ptx_path, "-o", cubin_out],
                capture_output=True,
                text=True,
                check=True,
            )
            stats = res.stderr + res.stdout
            for m_stack in re.finditer(r"(\d+)\s+bytes\s+stack\s+frame", stats):
                assert int(m_stack.group(1)) == 0, stats
            for m_st in re.finditer(r"(\d+)\s+bytes\s+spill\s+stores", stats):
                assert int(m_st.group(1)) == 0, stats
            for m_ld in re.finditer(r"(\d+)\s+bytes\s+spill\s+loads", stats):
                assert int(m_ld.group(1)) == 0, stats


@_requires_sm120()
@pytest.mark.parametrize(
    ("num_experts", "num_tokens", "topk", "live_tokens", "store_pair_idx"),
    [
        (1, 32, 1, None, False),
        (96, 64, 6, None, False),  # fused_single_cta_kernel (routes <= 512)
        (96, 64, 6, 29, True),  # fused_single_cta_kernel with live_tokens
        (96, 512, 6, 377, False),  # multi-CTA prefix_kernel with live_tokens
        (384, 512, 6, 400, False),  # E > 256 (2 scan chunks of 256)
        (512, 512, 6, 450, False),  # E == 512 exact SMEM sort cap
        (600, 512, 6, 300, False),  # E > 512 graceful fallback to ascending order
        (96, 512, 6, 0, False),  # live_tokens == 0
    ],
)
def test_prequant_route_longest_first_exact_permutation_and_ties(
    num_experts: int,
    num_tokens: int,
    topk: int,
    live_tokens: int | None,
    store_pair_idx: bool,
):
    """Verify exact descending (row_count, -expert_id) tile placement across single-CTA, multi-CTA, ties, and E>512 fallback."""
    device = torch.device("cuda:0")
    tile_m = 128
    gate_tiles = 8
    total_routes = num_tokens * topk
    max_tiles = (total_routes + num_experts * tile_m) // tile_m + num_experts

    gen = torch.Generator(device="cpu").manual_seed(700 + num_experts + num_tokens)
    # Build skewed routing with deliberate exact ties and remote (-1) sentinels.
    ids_flat = torch.full((total_routes,), -1, dtype=torch.int32)
    if num_experts == 1:
        ids_flat[:] = 0
    else:
        ranks = torch.arange(1, num_experts + 1, dtype=torch.float64)
        p = ranks.pow(-0.85)
        p = p / p.sum()
        # Reverse so high expert IDs are hottest (maximum reordering vs ascending).
        p = torch.flip(p, dims=(0,))
        sampled = torch.multinomial(
            p, total_routes, replacement=True, generator=gen
        ).to(torch.int32)
        keep_mask = torch.rand(total_routes, generator=gen) < 0.7
        ids_flat = torch.where(keep_mask, sampled, torch.full_like(sampled, -1))
        # Inject exact tie between expert 0 and expert (num_experts - 1) on first few slots.
        if total_routes >= 12:
            ids_flat[0:4] = num_experts - 1
            ids_flat[4:8] = 0
    ws_flat = torch.rand((total_routes,), generator=gen, dtype=torch.float32)

    topk_ids = ids_flat.to(device)
    topk_weights = ws_flat.to(device)
    # Dirty all output buffers with sentinels to catch missing writes.
    row_counts = torch.full((num_experts,), -77, dtype=torch.int32, device=device)
    expert_write_rows = torch.full(
        (num_experts,), -77, dtype=torch.int32, device=device
    )
    expert_tile_base = torch.full(
        (num_experts + 1,), -77, dtype=torch.int32, device=device
    )
    token_map = torch.full((max_tiles * tile_m,), -99, dtype=torch.int32, device=device)
    token_weights = torch.full(
        (max_tiles * tile_m,), -9.0, dtype=torch.float32, device=device
    )
    task_expert = torch.full(
        (max_tiles * gate_tiles,), -88, dtype=torch.int32, device=device
    )
    task_valid_rows = torch.full(
        (max_tiles * gate_tiles,), -88, dtype=torch.int32, device=device
    )
    scatter_output = torch.full(
        (num_tokens, 64), 3.0, dtype=torch.bfloat16, device=device
    )
    task_head = torch.tensor([999], dtype=torch.int32, device=device)
    p2_task_head = torch.tensor([888], dtype=torch.int32, device=device)
    live_t = torch.tensor(
        [num_tokens if live_tokens is None else live_tokens],
        dtype=torch.int32,
        device=device,
    )

    planner = PrequantRoutePlanCute(
        tile_m=tile_m,
        num_topk=topk,
        store_pair_idx=store_pair_idx,
        zero_scatter=not store_pair_idx,
        use_pdl=True,
        sort_experts_desc=True,
    )
    dl = lambda t: cute.runtime.from_dlpack(t, assumed_align=4)
    dl16 = lambda t: cute.runtime.from_dlpack(t, assumed_align=16)
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    compiled = cute.compile(
        planner,
        dl(topk_ids),
        dl(topk_weights),
        dl(row_counts),
        dl(expert_write_rows),
        dl(expert_tile_base),
        dl(token_map),
        dl(token_weights),
        dl(task_expert),
        dl(task_valid_rows),
        dl16(scatter_output),
        dl(task_head),
        dl(p2_task_head),
        Int32(gate_tiles),
        stream,
        dl(live_t),
        Int32(1 if live_tokens is not None else 0),
    )
    compiled(
        dl(topk_ids),
        dl(topk_weights),
        dl(row_counts),
        dl(expert_write_rows),
        dl(expert_tile_base),
        dl(token_map),
        dl(token_weights),
        dl(task_expert),
        dl(task_valid_rows),
        dl16(scatter_output),
        dl(task_head),
        dl(p2_task_head),
        Int32(gate_tiles),
        stream,
        dl(live_t),
        Int32(1 if live_tokens is not None else 0),
    )
    torch.cuda.synchronize()

    counts, ref_tile_base, per_expert, expected_tiles, order = _reference_longest_first(
        topk_ids,
        topk_weights,
        num_experts=num_experts,
        tile_m=tile_m,
        num_topk=topk,
        store_pair_idx=store_pair_idx,
        sort_experts_desc=True,
        live_tokens=live_tokens,
    )
    assert int(task_head.item()) == 0
    assert int(p2_task_head.item()) == 0
    assert expert_tile_base.cpu().tolist() == ref_tile_base

    # Verify non-increasing tile valid_rows across experts when E <= 512.
    total_tiles = ref_tile_base[num_experts]
    te_cpu = task_expert.cpu().tolist()
    tv_cpu = task_valid_rows.cpu().tolist()
    tm_cpu = token_map.cpu().tolist()
    tw_cpu = token_weights.cpu().tolist()
    for pt in range(total_tiles):
        exp_e, exp_v = expected_tiles[pt]
        assert te_cpu[pt * gate_tiles] == exp_e
        assert tv_cpu[pt * gate_tiles] == exp_v

    for e in range(num_experts):
        c = counts[e]
        if c == 0:
            continue
        base_row = ref_tile_base[e] * tile_m
        got_pairs = sorted(
            (tm_cpu[base_row + r], tw_cpu[base_row + r]) for r in range(c)
        )
        exp_pairs = sorted(per_expert[e])
        assert got_pairs == exp_pairs

    if not store_pair_idx:
        active_rows = (
            num_tokens if live_tokens is None else max(0, min(live_tokens, num_tokens))
        )
        if active_rows > 0:
            assert (scatter_output[:active_rows] == 0).all()
        if active_rows < num_tokens:
            assert (scatter_output[active_rows:] == 3.0).all()


@_requires_sm120()
@pytest.mark.parametrize("tile_m", [64, 128])
@pytest.mark.parametrize("deterministic", [False, True])
def test_w4a8_moe_end_to_end_parity_and_cuda_graph(tile_m: int, deterministic: bool):
    """End-to-end W4A8 MoE with internal longest-first route planner matches Triton ascending reference."""
    device = torch.device("cuda:0")
    E, K, N, topk, M_cap = 32, 1024, 512, 6, 512
    gen = torch.Generator(device="cpu").manual_seed(900 + tile_m + int(deterministic))
    w13 = torch.randint(
        0, 256, (E, 2 * N, K // 2), generator=gen, dtype=torch.uint8
    ).to(device)
    s13 = torch.randint(
        120, 126, (E, 2 * N, K // 32), generator=gen, dtype=torch.uint8
    ).to(device)
    w2 = torch.randint(0, 256, (E, K, N // 2), generator=gen, dtype=torch.uint8).to(
        device
    )
    s2 = torch.randint(120, 126, (E, K, N // 32), generator=gen, dtype=torch.uint8).to(
        device
    )
    ones = torch.ones(E, dtype=torch.float32, device=device)

    wplan = fused_moe.plan_weights(
        source=fused_moe.PackedSource(format="fp4_e8m0_k32", w13_layout="w13"),
        activation=fused_moe.ActivationSpec(
            mode="a8", nonlinearity="silu", io_dtype=torch.bfloat16, swiglu_limit=7.0
        ),
        geometry=fused_moe.MoEGeometry(
            num_experts=E, hidden_size=K, intermediate_size=N
        ),
    )
    experts = fused_moe.prepare_weights(
        plan=wplan,
        weights=fused_moe.PackedWeights(
            w13=w13,
            w2=w2,
            w13_block_scales=s13,
            w2_block_scales=s2,
            w13_global_scales=ones,
            w2_global_scales=ones.clone(),
        ),
    )

    a = (torch.randn((M_cap, K), generator=gen) * 0.25).to(
        device=device, dtype=torch.float8_e4m3fn
    )
    a_sc = torch.full((M_cap, K // 32), 125, dtype=torch.uint8, device=device)
    # Skewed routing toward high expert IDs so tile order differs maximally from ascending.
    ranks = torch.flip(torch.arange(1, E + 1, dtype=torch.float64), dims=(0,))
    p = ranks.pow(-0.9)
    p = p / p.sum()
    ids_cpu = torch.multinomial(
        p.expand(M_cap, E), topk, replacement=False, generator=gen
    ).to(torch.int32)
    ws_cpu = torch.softmax(torch.randn((M_cap, topk), generator=gen), dim=-1)
    M_live = 387
    ids_gpu = ids_cpu.to(device)
    ws_gpu = ws_cpu.to(device)
    live_t = torch.tensor([M_live], dtype=torch.int32, device=device)

    def _run_planner(
        route_planner: str, *, run_det: bool = deterministic, use_graph: bool = False
    ) -> torch.Tensor:
        cfg = MoeDecodeConfig(
            backend="dynamic",
            route_planner=route_planner,
            max_active_clusters=None,
            dynamic_tile_m=tile_m,
            dynamic_route_mode="grouped",
        )
        decl = fused_moe.plan_execution(
            experts=experts,
            capacity=fused_moe.ExecutionCapacity(
                max_tokens=M_cap, top_k=topk, input_format="mxfp8"
            ),
            routing=fused_moe.RoutingSpec(deterministic_output=run_det),
            override=cfg,
        )
        out = torch.full((M_cap, K), float("nan"), dtype=torch.bfloat16, device=device)
        holder = {}

        def prep(state):
            sc = [
                torch.zeros(sp.nbytes, dtype=sp.dtype, device=device)
                for sp in state.scratch.scratch_specs()
            ]
            b = state.bind(
                a=a,
                a_scales=a_sc,
                live_tokens=live_t,
                topk_ids=ids_gpu,
                topk_weights=ws_gpu,
                output=out,
                scratch=sc,
                input_scales_static=True,
            )
            holder["s"] = state
            holder["b"] = b
            holder["sc"] = sc
            return PreparedCall(run=lambda: state.run(b), produce=lambda: None)

        sess = PreparationSession(compile_workers=0, autotune=False)
        sess.prepare(
            (
                decl.request(
                    name=f"m_{route_planner}_{tile_m}_{int(run_det)}",
                    prepare_call=prep,
                ),
            )
        )
        holder["s"].run(holder["b"])
        if use_graph:
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                holder["s"].run(holder["b"])
            out.fill_(float("nan"))
            g.replay()
        torch.cuda.synchronize()
        return out[:M_live].clone()

    ref = _run_planner("triton", run_det=False)
    got = _run_planner("internal")
    got_graph = _run_planner("internal", use_graph=True)

    assert torch.isfinite(got).all()
    assert torch.isfinite(got_graph).all()
    if deterministic:
        assert torch.equal(got, got_graph)
    cos = torch.nn.functional.cosine_similarity(
        ref.double().flatten(), got.double().flatten(), dim=0
    ).item()
    cos_g = torch.nn.functional.cosine_similarity(
        ref.double().flatten(), got_graph.double().flatten(), dim=0
    ).item()
    assert cos > 0.9999, f"cos={cos}"
    assert cos_g > 0.9999, f"cos_g={cos_g}"
