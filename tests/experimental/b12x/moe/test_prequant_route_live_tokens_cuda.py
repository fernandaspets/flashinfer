"""SM120 PTX/PDL, numerical parity, tail-isolation, and CUDA-Graph tests for live_tokens W4A8 MoE.

Verifies runtime device-tensor ``live_tokens`` bounding in both:
- CuTe ``PrequantRoutePlanCute`` (``route_planner="internal"``)
- Triton ``_prequant_zero_scatter_live_kernel`` / ``_prequant_route_{hist,scatter}_kernel``
  (``route_planner="triton"``)
via ``b12x::prepared_moe_mxfp8_live_out`` and ``state.bind(..., live_tokens=...)``.
"""

from __future__ import annotations

import glob
import os
import re
import shutil
import subprocess
import tempfile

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
from tests.experimental.b12x.conftest import require_b12x


def _audit_ptx_entries(ptx: str, *, expect_pdl: bool) -> list[str]:
    entries = re.split(r"(?=\.visible\s+\.entry\s+)", ptx)
    entry_names = []
    for chunk in entries:
        m = re.match(r"\.visible\s+\.entry\s+(\S+)\(", chunk)
        if not m:
            continue
        name = m.group(1)
        entry_names.append(name)
        if expect_pdl:
            lines = chunk.splitlines()
            wait_idxs = [
                i for i, ln in enumerate(lines) if "griddepcontrol.wait;" in ln
            ]
            st_idxs = [
                i for i, ln in enumerate(lines) if re.search(r"\bst\.global\b", ln)
            ]
            assert len(wait_idxs) == 1, (
                f"{name}: expected 1 griddepcontrol.wait, got {wait_idxs}"
            )
            assert all(idx > wait_idxs[0] for idx in st_idxs), (
                f"{name}: st.global emitted before griddepcontrol.wait "
                f"(wait={wait_idxs[0]}, st={st_idxs})"
            )
    return entry_names


@pytest.mark.parametrize("zero_scatter", [True, False])
@pytest.mark.parametrize("use_pdl", [True, False])
def test_prequant_route_cute_live_tokens_ptx_pdl_and_zero_spills(
    zero_scatter: bool, use_pdl: bool
):
    """All PrequantRoutePlanCute kernels with live_tokens emit 0 spills and respect PDL wait ordering."""
    E, M, topk, tile_m, gate_tiles = 96, 8192, 6, 64, 16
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
    )

    with tempfile.TemporaryDirectory(prefix="prequant_live_ptx_") as td:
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
        entry_names = _audit_ptx_entries(ptx, expect_pdl=use_pdl)
        assert entry_names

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


def _build_prepared_w4a8_moe(
    *,
    device: torch.device,
    E: int,
    K: int,
    N: int,
    M: int,
    topk: int,
    tile_m: int,
    route_planner: str,
    deterministic: bool = False,
):
    gen = torch.Generator(device="cpu").manual_seed(2026 + E + M + tile_m)
    w13 = torch.randint(
        0, 256, (E, 2 * N, K // 2), generator=gen, dtype=torch.uint8
    ).to(device)
    s13 = torch.randint(
        120, 129, (E, 2 * N, K // 32), generator=gen, dtype=torch.uint8
    ).to(device)
    w2 = torch.randint(0, 256, (E, K, N // 2), generator=gen, dtype=torch.uint8).to(
        device
    )
    s2 = torch.randint(120, 129, (E, K, N // 32), generator=gen, dtype=torch.uint8).to(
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
            max_tokens=M, top_k=topk, input_format="mxfp8"
        ),
        routing=fused_moe.RoutingSpec(deterministic_output=deterministic),
        override=cfg,
    )
    a = (torch.randn((M, K), generator=gen) * 0.25).to(
        device=device, dtype=torch.float8_e4m3fn
    )
    a_sc = torch.full((M, K // 32), 127, dtype=torch.uint8, device=device)
    ids = torch.randint(0, E, (M, topk), generator=gen, dtype=torch.int32).to(device)
    ws = torch.full((M, topk), 1.0 / topk, dtype=torch.float32, device=device)
    out = torch.zeros((M, K), dtype=torch.bfloat16, device=device)
    live_t = torch.tensor([M], dtype=torch.int32, device=device)

    state_holder = {}

    def prep_call(state):
        state_holder["state"] = state
        sc = [
            torch.zeros(spec.nbytes, dtype=spec.dtype, device=device)
            for spec in state.scratch.scratch_specs()
        ]
        b = state.bind(
            a=a,
            a_scales=a_sc,
            live_tokens=live_t,
            topk_ids=ids,
            topk_weights=ws,
            output=out,
            scratch=sc,
            input_scales_static=True,
        )
        return PreparedCall(run=lambda: state.run(b), produce=lambda: None)

    sess = PreparationSession(compile_workers=0, autotune=False)
    sess.prepare(
        (
            decl.request(
                name=f"live_{E}_{M}_{tile_m}_{route_planner}_{deterministic}",
                prepare_call=prep_call,
            ),
        )
    )
    scratch = torch.zeros(
        decl.scratch_specs()[0].nbytes, dtype=torch.uint8, device=device
    )
    return sess, decl, state_holder["state"], experts, a, a_sc, ids, ws, scratch


@pytest.mark.parametrize(
    "E,K,N,M,topk,tile_m,route_planner,deterministic,live_seq",
    [
        # Small M fused-single-CTA path (zero_scatter=True, live_routes <= 512)
        (32, 512, 256, 64, 3, 64, "internal", False, [0, 1, 7, 32, 64, -3, 999]),
        # Hetero Draft M=1792, Triton route planner (production Draft hetero path)
        (
            32,
            512,
            256,
            1792,
            3,
            64,
            "triton",
            False,
            [0, 1, 28, 112, 224, 1792, 0, -1, 5000],
        ),
        # Hetero Target M=4096, CuTe internal route planner, both M64 and M128
        (
            96,
            512,
            256,
            4096,
            6,
            64,
            "internal",
            False,
            [0, 1, 8, 48, 96, 192, 1024, 4096, 0],
        ),
        (96, 512, 256, 4096, 6, 128, "internal", False, [0, 8, 96, 1024]),
        # Hetero Target M=2048, Triton route planner with M128
        (96, 512, 256, 2048, 6, 128, "triton", False, [0, 7, 64, 512, 2048]),
        # Deterministic bit-exact verification (0.0 max abs diff!)
        (32, 512, 256, 1024, 6, 64, "internal", True, [0, 7, 64, 512, 1024]),
        (32, 512, 256, 1024, 6, 128, "internal", True, [0, 7, 64, 512]),
    ],
)
def test_prepared_moe_mxfp8_live_tokens_parity_tail_isolation_and_cuda_graph(
    E: int,
    K: int,
    N: int,
    M: int,
    topk: int,
    tile_m: int,
    route_planner: str,
    deterministic: bool,
    live_seq: list[int],
):
    """CUDA Graph replay with varying live_tokens matches exact reference and leaves tail untouched."""
    device = require_b12x()
    sess, decl, state, _experts, a, a_sc, ids_full, ws_full, scratch = (
        _build_prepared_w4a8_moe(
            device=device,
            E=E,
            K=K,
            N=N,
            M=M,
            topk=topk,
            tile_m=tile_m,
            route_planner=route_planner,
            deterministic=deterministic,
        )
    )

    # Validation checks on live_tokens argument.
    out_val = torch.zeros((M, K), dtype=torch.bfloat16, device=device)
    with pytest.raises(ValueError, match="live_tokens"):
        state.bind(
            a=a,
            a_scales=a_sc,
            live_tokens=torch.tensor([1], dtype=torch.int64, device=device),
            topk_ids=ids_full,
            topk_weights=ws_full,
            output=out_val,
            scratch=scratch,
            input_scales_static=True,
        )
    with pytest.raises(ValueError, match="live_tokens"):
        state.bind(
            a=a,
            a_scales=a_sc,
            live_tokens=torch.tensor([1, 2], dtype=torch.int32, device=device),
            topk_ids=ids_full,
            topk_weights=ws_full,
            output=out_val,
            scratch=scratch,
            input_scales_static=True,
        )
    with pytest.raises(ValueError, match="live_tokens"):
        state.bind(
            a=a,
            a_scales=a_sc,
            live_tokens=torch.tensor([1], dtype=torch.int32, device="cpu"),
            topk_ids=ids_full,
            topk_weights=ws_full,
            output=out_val,
            scratch=scratch,
            input_scales_static=True,
        )

    # Freeze kernel resolution to prove zero uncached compilations on live_tokens serving path.
    sess.freeze()

    live_t = torch.tensor([live_seq[0]], dtype=torch.int32, device=device)
    out_live = torch.full((M, K), 999.0, dtype=torch.bfloat16, device=device)

    # Keep valid (unmasked!) expert IDs in ids_full[n_live:] to prove live_tokens truly bounds routing!
    def run_live():
        fused_moe.prepared_moe_mxfp8_live_out(
            a,
            a_sc,
            ws_full,
            ids_full,
            out_live,
            scratch,
            [],
            [],
            decl.handle,
            True,
            None,
            None,
            None,
            None,
            None,
            False,
            None,
            live_t,
        )

    s = torch.cuda.Stream(device=device)
    with torch.cuda.stream(s):
        run_live()
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=s):
        run_live()
    torch.cuda.synchronize()

    out_ref = torch.zeros((M, K), dtype=torch.bfloat16, device=device)
    for raw_n in live_seq:
        n_clamped = max(0, min(raw_n, M))
        sentinel = torch.tensor(999.0, dtype=torch.bfloat16, device=device)
        out_live.fill_(999.0)
        live_t.fill_(raw_n)
        g.replay()
        torch.cuda.synchronize()

        # Non-deterministic path zeroes only [0:n_clamped] and never touches [n_clamped:M].
        if not deterministic and n_clamped < M:
            assert torch.equal(
                out_live[n_clamped:], sentinel.expand_as(out_live[n_clamped:])
            ), f"tail rows [{n_clamped}:{M}] were modified when live_tokens={raw_n}"

        # Compare active slice [0:n_clamped] against un-bounded reference with tail masked to -1.
        if n_clamped > 0:
            ids_masked = ids_full.clone()
            ws_masked = ws_full.clone()
            if n_clamped < M:
                ids_masked[n_clamped:] = -1
                ws_masked[n_clamped:] = 0.0
            out_ref.zero_()
            fused_moe.prepared_moe_mxfp8_out(
                a,
                a_sc,
                ws_masked,
                ids_masked,
                out_ref,
                scratch,
                [],
                [],
                decl.handle,
                True,
                None,
                None,
                None,
                None,
                None,
                False,
                None,
            )
            torch.cuda.synchronize()
            got = out_live[:n_clamped]
            ref = out_ref[:n_clamped]
            if deterministic:
                assert torch.equal(got, ref), (
                    f"deterministic mismatch at n_live={raw_n} (clamped={n_clamped}): "
                    f"max_diff={(got.float() - ref.float()).abs().max().item()}"
                )
            else:
                cos = torch.nn.functional.cosine_similarity(
                    got.float().reshape(-1), ref.float().reshape(-1), dim=0
                ).item()
                assert cos >= 0.9999, f"cosine={cos} at n_live={raw_n}"


def test_prepared_moe_mxfp8_live_out_torch_compile_fullgraph():
    """torch.compile(fullgraph=True) lowers prepared_moe_mxfp8_live_out cleanly."""
    device = require_b12x()
    _sess, decl, _state, _experts, a, a_sc, ids, ws, scratch = _build_prepared_w4a8_moe(
        device=device,
        E=32,
        K=512,
        N=256,
        M=256,
        topk=3,
        tile_m=64,
        route_planner="internal",
        deterministic=True,
    )
    live_t = torch.tensor([37], dtype=torch.int32, device=device)

    def fn(x, sc, w, idx, lt):
        out = torch.empty((256, 512), dtype=torch.bfloat16, device=x.device)
        fused_moe.prepared_moe_mxfp8_live_out(
            x,
            sc,
            w,
            idx,
            out,
            scratch,
            [],
            [],
            decl.handle,
            True,
            None,
            None,
            None,
            None,
            None,
            False,
            None,
            lt,
        )
        return out

    eager_out = fn(a, a_sc, ws, ids, live_t)
    compiled_fn = torch.compile(fn, fullgraph=True)
    comp_out = compiled_fn(a, a_sc, ws, ids, live_t)
    torch.cuda.synchronize()
    assert torch.equal(eager_out[:37], comp_out[:37])


@pytest.mark.parametrize(
    ("case", "backend", "tile_m", "route_planner", "input_format", "output_layout"),
    [
        ("micro", "micro", None, "internal", "mxfp8", "token"),
        ("tile_m32_triton", "dynamic", 32, "triton", "mxfp8", "token"),
        ("tile_m32_internal", "dynamic", 32, "internal", "mxfp8", "token"),
        ("bf16_non_prequant", "dynamic", 64, "internal", "bf16", "token"),
        ("raw_routes", "dynamic", 64, "internal", "mxfp8", "routes"),
    ],
)
def test_live_tokens_rejects_unsupported_plans(
    case, backend, tile_m, route_planner, input_format, output_layout
):
    """TPMoEScratchPlan.bind must fail closed when live_tokens is passed to an unsupported plan."""
    device = require_b12x()
    E, K, N, M, topk = (
        16,
        512,
        (1152 if backend == "micro" or output_layout == "routes" else 256),
        16,
        2,
    )
    gen = torch.Generator(device="cpu").manual_seed(77)
    w13 = torch.randint(
        0, 256, (E, 2 * N, K // 2), generator=gen, dtype=torch.uint8
    ).to(device)
    w2 = torch.randint(0, 256, (E, K, N // 2), generator=gen, dtype=torch.uint8).to(
        device
    )
    s13 = torch.full((E, 2 * N, K // 32), 127, dtype=torch.uint8, device=device)
    s2 = torch.full((E, K, N // 32), 127, dtype=torch.uint8, device=device)
    ones = torch.ones(E, dtype=torch.float32, device=device)
    wplan = fused_moe.plan_weights(
        source=fused_moe.PackedSource(format="fp4_e8m0_k32", w13_layout="w13"),
        activation=fused_moe.ActivationSpec(
            mode="a8", nonlinearity="silu", io_dtype=torch.bfloat16, swiglu_limit=None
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
    cfg = MoeDecodeConfig(
        backend=backend,
        route_planner=route_planner,
        max_active_clusters=None,
        micro_fc1_tile_n=128,
        dynamic_tile_m=tile_m,
        dynamic_route_mode="grouped" if backend == "dynamic" else None,
    )
    decl = fused_moe.plan_execution(
        experts=experts,
        capacity=fused_moe.ExecutionCapacity(
            max_tokens=M,
            top_k=topk,
            input_format=input_format,
            output_layout=output_layout,
        ),
        routing=fused_moe.RoutingSpec(deterministic_output=False),
        override=cfg,
    )
    prequant = input_format == "mxfp8"
    a = (torch.randn((M, K), generator=gen) * 0.25).to(
        device=device, dtype=torch.float8_e4m3fn if prequant else torch.bfloat16
    )
    a_sc = (
        torch.full((M, K // 32), 127, dtype=torch.uint8, device=device)
        if prequant
        else None
    )
    ids = torch.randint(0, E, (M, topk), generator=gen, dtype=torch.int32).to(device)
    ws = torch.full((M, topk), 1.0 / topk, dtype=torch.float32, device=device)
    out = torch.zeros(
        (M, topk, K) if output_layout == "routes" else (M, K),
        dtype=torch.bfloat16,
        device=device,
    )
    live_t = torch.tensor([4], dtype=torch.int32, device=device)
    state_box = {}

    def prep_call(state):
        state_box["state"] = state
        sc = [
            torch.zeros(spec.nbytes, dtype=spec.dtype, device=device)
            for spec in state.scratch.scratch_specs()
        ]
        bind_kwargs = dict(
            a=a,
            topk_ids=ids,
            topk_weights=ws,
            output=out,
            scratch=sc,
            input_scales_static=True,
        )
        if prequant:
            bind_kwargs["a_scales"] = a_sc
        b = state.bind(**bind_kwargs)
        state_box["sc"] = sc
        return PreparedCall(run=lambda: state.run(b))

    with PreparationSession(device=device, autotune=False, compile_workers=2) as sess:
        sess.prepare((decl.request(name=f"neg-{case}", prepare_call=prep_call),))
        bind_kwargs = dict(
            a=a,
            topk_ids=ids,
            topk_weights=ws,
            output=out,
            scratch=state_box["sc"],
            input_scales_static=True,
            live_tokens=live_t,
        )
        if prequant:
            bind_kwargs["a_scales"] = a_sc
        with pytest.raises(ValueError, match="live_tokens"):
            state_box["state"].bind(**bind_kwargs)


def test_internal_prequant_fast_route_enables_w4a8_pdl_on_m128(monkeypatch):
    """Internal PrequantRoutePlanCute activates w4a8_pdl on M128 and matches non-PDL parity."""
    from b12x.moe._shared.kernels.silu import MoEDynamicKernelSilu

    device = require_b12x()
    kernel = MoEDynamicKernelSilu(
        sf_vec_size=32,
        mma_tiler_mn=(128, 128),
        quant_recipe="w4a8_mx",
        w4a8_repacked=True,
        materialize_intermediate=True,
        share_input_across_experts=True,
        prequantized_input=True,
        external_route_plan=False,
        w4a8_pdl=True,
    )
    assert kernel.internal_prequant_fast_route is True
    assert kernel.w4a8_pdl is True
    assert kernel.prequant_route_planner is not None
    assert kernel.prequant_route_planner.use_pdl is True

    outputs = {}
    for flag in ("0", "1"):
        monkeypatch.setenv("B12X_W4A8_PDL", flag)
        _sess, decl, _state, _experts, a, a_sc, ids, ws, scratch = (
            _build_prepared_w4a8_moe(
                device=device,
                E=32,
                K=512,
                N=256,
                M=256,
                topk=3,
                tile_m=128,
                route_planner="internal",
                deterministic=True,
            )
        )
        out = torch.zeros((256, 512), dtype=torch.bfloat16, device=device)
        live_t = torch.tensor([91], dtype=torch.int32, device=device)
        fused_moe.prepared_moe_mxfp8_live_out(
            a,
            a_sc,
            ws,
            ids,
            out,
            scratch,
            [],
            [],
            decl.handle,
            True,
            None,
            None,
            None,
            None,
            None,
            False,
            None,
            live_t,
        )
        torch.cuda.synchronize()
        outputs[flag] = out[:91].clone()
    assert torch.isfinite(outputs["1"]).all()
    assert torch.equal(outputs["1"], outputs["0"])


def test_bind_run_live_tokens_under_torch_compile_fullgraph():
    """fused_moe.bind(..., live_tokens=lt) + fused_moe.run(binding=...) preserves live_tokens under torch.compile."""
    device = require_b12x()
    M, K, n_live = 256, 512, 37
    _sess, decl, _state, _experts, a, a_sc, ids, ws, scratch = _build_prepared_w4a8_moe(
        device=device,
        E=32,
        K=K,
        N=256,
        M=M,
        topk=3,
        tile_m=64,
        route_planner="internal",
        deterministic=False,
    )
    # Keep tail topk_ids unmasked/valid so dropping live_tokens would route and overwrite output[n_live:].
    assert (ids[n_live:] >= 0).all()
    live_t = torch.tensor([n_live], dtype=torch.int32, device=device)
    sentinel = torch.tensor(3.25, dtype=torch.bfloat16, device=device)
    out_eager = torch.full((M, K), sentinel, dtype=torch.bfloat16, device=device)
    out_comp = torch.full((M, K), sentinel, dtype=torch.bfloat16, device=device)

    b_eager = fused_moe.bind(
        decl,
        a=a,
        a_scales=a_sc,
        topk_weights=ws,
        topk_ids=ids,
        output=out_eager,
        scratch=scratch,
        input_scales_static=True,
        live_tokens=live_t,
    )
    fused_moe.run(binding=b_eager)

    b_comp = fused_moe.bind(
        decl,
        a=a,
        a_scales=a_sc,
        topk_weights=ws,
        topk_ids=ids,
        output=out_comp,
        scratch=scratch,
        input_scales_static=True,
        live_tokens=live_t,
    )

    def compiled_step():
        return fused_moe.run(binding=b_comp)

    forward = torch.compile(compiled_step, fullgraph=True)
    forward()
    torch.cuda.synchronize()
    assert torch.isfinite(out_comp[:n_live]).all()
    assert torch.count_nonzero(out_comp[:n_live]) > 0
    cos = torch.nn.functional.cosine_similarity(
        out_comp[:n_live].float().reshape(-1),
        out_eager[:n_live].float().reshape(-1),
        dim=0,
    ).item()
    assert cos >= 0.9999, f"cosine={cos}"
    assert torch.equal(out_comp[n_live:], torch.full_like(out_comp[n_live:], sentinel))

    # Mutating live_tokens in-place must bound the compiled replay without clobbering [19:].
    n_live2 = 19
    live_t.fill_(n_live2)
    out_comp.fill_(sentinel)
    forward()
    torch.cuda.synchronize()
    assert torch.isfinite(out_comp[:n_live2]).all()
    assert torch.count_nonzero(out_comp[:n_live2]) > 0
    assert torch.equal(
        out_comp[n_live2:], torch.full_like(out_comp[n_live2:], sentinel)
    )


def test_triton_live_tokens_4b_aligned_slice_and_output_under_freeze():
    """route_planner='triton' accepts 4B-aligned live_tokens and 4B-aligned output under sess.freeze() without clobbering tail rows."""
    device = require_b12x()
    M, K, n_live = 256, 512, 53
    sess, decl, _state, _experts, a, a_sc, ids, ws, scratch = _build_prepared_w4a8_moe(
        device=device,
        E=32,
        K=K,
        N=256,
        M=M,
        topk=3,
        tile_m=64,
        route_planner="triton",
        deterministic=False,
    )
    sentinel = torch.tensor(-2.75, dtype=torch.bfloat16, device=device)
    # 4B-aligned (non-16B-aligned) live_tokens slice and 4B-aligned output view.
    meta_buf = torch.tensor([0, n_live], dtype=torch.int32, device=device)
    live_4b = meta_buf[1:2]
    assert live_4b.data_ptr() % 16 == 4
    out_slab = torch.full((M * K + 2,), sentinel, dtype=torch.bfloat16, device=device)
    out_4b = out_slab[2:].view(M, K)
    assert out_4b.data_ptr() % 16 == 4
    out_ref = torch.full((M, K), sentinel, dtype=torch.bfloat16, device=device)

    try:
        sess.freeze()
        b_ref = fused_moe.bind(
            decl,
            a=a,
            a_scales=a_sc,
            topk_weights=ws,
            topk_ids=ids,
            output=out_ref,
            scratch=scratch,
            input_scales_static=True,
            live_tokens=torch.tensor([n_live], dtype=torch.int32, device=device),
        )
        fused_moe.run(binding=b_ref)
        b_4b = fused_moe.bind(
            decl,
            a=a,
            a_scales=a_sc,
            topk_weights=ws,
            topk_ids=ids,
            output=out_4b,
            scratch=scratch,
            input_scales_static=True,
            live_tokens=live_4b,
        )
        fused_moe.run(binding=b_4b)
    finally:
        sess.close()
    torch.cuda.synchronize()
    assert torch.isfinite(out_4b[:n_live]).all()
    cos = torch.nn.functional.cosine_similarity(
        out_4b[:n_live].float().reshape(-1),
        out_ref[:n_live].float().reshape(-1),
        dim=0,
    ).item()
    assert cos >= 0.9999, f"cosine={cos}"
    assert torch.equal(out_4b[n_live:], torch.full_like(out_4b[n_live:], sentinel))
    assert torch.equal(
        out_slab[:2], torch.full((2,), sentinel, dtype=torch.bfloat16, device=device)
    )


def test_internal_live_tokens_runtime_pre_phase2_event_fails_closed_under_freeze():
    """Passing pre_phase2_event at run() on an internal live_tokens binding raises ValueError before JIT under sess.freeze()."""
    device = require_b12x()
    M, K = 256, 512
    sess, decl, state, _experts, a, a_sc, ids, ws, scratch = _build_prepared_w4a8_moe(
        device=device,
        E=32,
        K=K,
        N=256,
        M=M,
        topk=3,
        tile_m=64,
        route_planner="internal",
        deterministic=False,
    )
    out = torch.zeros((M, K), dtype=torch.bfloat16, device=device)
    live_t = torch.tensor([32], dtype=torch.int32, device=device)
    ev = torch.cuda.Event()
    ev.record()

    try:
        sess.freeze()
        binding = fused_moe.bind(
            decl,
            a=a,
            a_scales=a_sc,
            topk_weights=ws,
            topk_ids=ids,
            output=out,
            scratch=scratch,
            input_scales_static=True,
            live_tokens=live_t,
        )
        assert state.scratch._live_tokens_static_eligibility is not None
        with pytest.raises(ValueError, match="live_tokens"):
            fused_moe.run(binding=binding, pre_phase2_event=ev)
    finally:
        sess.close()
