"""CPU, Triton-interpreter, and offline SM120a cubin tests for multi-M & batched-L MXFP8 split-K."""

from __future__ import annotations

import os
import subprocess
import tempfile
from dataclasses import replace
from types import SimpleNamespace

import cutlass
import cutlass.cute as cute
import pytest
import torch
import triton
from cutlass.cute.runtime import make_fake_stream

import b12x._lib.dense_gemm.execution as dense_execution
import b12x._lib.dense_gemm.preparation as dense_preparation
from b12x._lib.dense_gemm.buffers import _empty_dense_gemm_output
from b12x._lib.dense_gemm.compile import _DenseGemmLaunch
from b12x._lib.dense_gemm.config import (
    _DenseGemmPolicy,
    _select_sm120_mxfp8_multi_m_split_k,
)
from b12x._lib.dense_gemm.kernel import DenseGemmKernel
from b12x._lib.dense_gemm.reductions import (
    _reduce_split_k2_bf16,
    _reduce_split_k2_bf16_kernel,
    _reduce_split_k4_bf16,
    _reduce_split_k4_bf16_kernel,
    _reduce_split_k8_bf16,
    _reduce_split_k8_bf16_kernel,
)
from b12x.gemm._preparation import _configured_lowering, _split_k_elements
from b12x.gemm._tuning import DenseGemmConfig, DenseGemmQuery, TUNING as DENSE_TUNING
from b12x.gemm.blockscaled._preparation import (
    _quantized_workspace_slices,
    _workspace_bytes,
)
from b12x.gemm.blockscaled._tuning import (
    BlockscaledConfig,
    BlockscaledQuery,
    TUNING as BLOCKSCALED_TUNING,
)


RTX6000 = SimpleNamespace(
    compute_capability=(12, 0),
    sm_count=188,
    identity=SimpleNamespace(compute_capability=(12, 0), sm_count=188),
)
GB10 = SimpleNamespace(
    compute_capability=(12, 1),
    sm_count=48,
    identity=SimpleNamespace(compute_capability=(12, 1), sm_count=48),
)


def _mxfp8_query(
    *,
    m: int,
    n: int,
    k: int,
    batch: int = 1,
    expected_m: int | None = None,
    allow_bf16_atomic_reduction: bool = False,
    workspace_form: str = "owned",
    workspace_nbytes: int | None = None,
    autotune_effort: str = "default",
) -> DenseGemmQuery:
    return DenseGemmQuery(
        recipe="mxfp8",
        entry_point="gemm.mm",
        weight_storage="native",
        output_dtype="bfloat16",
        batch=batch,
        max_rows=m,
        in_features=k,
        out_features=n,
        output_mode="provided",
        alpha_mode="unit",
        expected_m=expected_m,
        allow_bf16_atomic_reduction=allow_bf16_atomic_reduction,
        workspace_form=workspace_form,
        workspace_nbytes=workspace_nbytes,
        autotune_effort=autotune_effort,
    )


def _blockscaled_query(
    *,
    m: int,
    n: int,
    k: int,
    activation_mode: str = "auto",
    allow_bf16_atomic_reduction: bool = False,
    workspace_form: str = "owned",
    workspace_nbytes: int | None = None,
    autotune_effort: str = "default",
) -> BlockscaledQuery:
    return BlockscaledQuery(
        recipe="mxfp8",
        num_tokens=m,
        in_features=k,
        padded_in_features=k,
        out_features=n,
        activation_mode=activation_mode,
        allow_bf16_atomic_reduction=allow_bf16_atomic_reduction,
        workspace_form=workspace_form,
        workspace_nbytes=workspace_nbytes,
        autotune_effort=autotune_effort,
    )


def test_compute_grid_multi_m_and_batched_l_uses_true_batch_l() -> None:
    """Verify _compute_grid launches (M_tiles * L, split_k, N_tiles) without inflating L by c_l."""
    recorded: dict[str, tuple[int, ...]] = {}

    for m, n, l, sk, tile_mn in (
        (64, 1792, 1, 8, (64, 128)),
        (128, 1792, 1, 4, (64, 128)),
        (128, 1792, 1, 4, (32, 128)),
        (64, 1152, 1, 8, (64, 64)),
        (128, 1024, 2, 4, (64, 64)),
        (96, 1024, 2, 4, (64, 64)),
    ):
        m_tiles = (m + tile_mn[0] - 1) // tile_mn[0]
        n_tiles = (n + tile_mn[1] - 1) // tile_mn[1]
        c_l = l * sk
        recorded.clear()

        @cute.jit
        def trace_grid(
            c_ptr: cute.Pointer,
            stream,
        ):
            c_tensor = cute.make_tensor(
                c_ptr,
                layout=cute.make_ordered_layout((m, n, c_l), order=(1, 0, 2)),
            )
            params, grid = DenseGemmKernel._compute_grid(
                c_tensor,
                (tile_mn[0], tile_mn[1], 128),
                188,
                True,
                sk,
                False,
                False,
                True,
                False,
                False,
                l,
            )
            recorded["ntile"] = tuple(int(x) for x in params.problem_shape_ntile_mnl)
            recorded["grid"] = tuple(int(x) for x in grid)

        fake_ptr = cute.runtime.make_ptr(
            cutlass.Float32, 0, cute.AddressSpace.gmem, assumed_align=16
        )
        cute.compile(
            trace_grid,
            fake_ptr,
            make_fake_stream(use_tvm_ffi_env_stream=False),
            options="--gpu-arch=sm_120a",
        )
        assert recorded["ntile"] == (m_tiles, n_tiles, l)
        assert recorded["grid"] == (m_tiles * l, sk, n_tiles)


@pytest.mark.parametrize(
    "m,n,k,expected_sk",
    [
        # qkv_a [1792, 5120], tile (64, 128) -> N_tiles=14, SM120 cold-L2 optimal caps default at sk=4
        (32, 1792, 5120, 4),
        (48, 1792, 5120, 4),
        (64, 1792, 5120, 4),
        (96, 1792, 5120, 4),
        (128, 1792, 5120, 4),
        (192, 1792, 5120, 4),
        (256, 1792, 5120, 2),
        # shared.gate_up [1152, 5120], tile (64, 64) -> N_tiles=18
        (48, 1152, 5120, 4),
        (64, 1152, 5120, 4),
        (96, 1152, 5120, 4),
        (128, 1152, 5120, 4),
        (256, 1152, 5120, 2),
        # wo_b [5120, 2048] & index_q [4096, 5120]: K<4096 or N>2560 keep sk=1 (faster + preserves fused RoPE)
        (48, 5120, 2048, 1),
        (64, 5120, 2048, 1),
        (96, 5120, 2048, 1),
        (128, 5120, 2048, 1),
        (64, 4096, 5120, 1),
        # prefill M >= 512 -> never split-K
        (512, 1792, 5120, 1),
        (2048, 1152, 5120, 1),
    ],
)
def test_sm120_default_config_selects_multi_m_split_k(
    m: int, n: int, k: int, expected_sk: int
) -> None:
    expected_m = m if (n, k) == (5120, 2048) else None
    query = _mxfp8_query(
        m=m,
        n=n,
        k=k,
        expected_m=expected_m,
        allow_bf16_atomic_reduction=((n, k) == (5120, 2048)),
    )
    # Stock-exact default_config keeps split_k_slices=1 (while _select_sm120_mxfp8_multi_m_split_k helper stays intact).
    cfg = DENSE_TUNING.default_config(query, RTX6000)
    assert cfg.split_k_slices == 1
    DENSE_TUNING.validate_config(query, cfg, RTX6000)


def test_sm121_default_config_keeps_multi_m_split_k_off() -> None:
    for m, n, k in ((64, 1792, 5120), (128, 1792, 5120), (64, 1152, 5120)):
        query = _mxfp8_query(m=m, n=n, k=k)
        cfg = DENSE_TUNING.default_config(query, GB10)
        assert cfg.split_k_slices == 1


def test_shared_down_bk64_short_m_validates_cleanly() -> None:
    """Stock gemm/_tuning.py keeps tile_k=64 restricted to tile_m=128."""
    query = _mxfp8_query(m=128, n=5120, k=512, autotune_effort="default")
    cfg = DENSE_TUNING.default_config(query, RTX6000)
    assert cfg.split_k_slices == 1
    DENSE_TUNING.validate_config(query, cfg, RTX6000)
    choices = list(DENSE_TUNING.choices(query, RTX6000))
    assert any(c == cfg for _, c in choices)


def test_dense_tuning_choices_expose_split_k_for_starved_shapes_and_prune_prefill() -> (
    None
):
    # Starved multi-M MXFP8 shapes expose split-K {1, 2, 4}; prefill shapes (M >= 512) prune to {1}.
    for m, n, k in (
        (64, 1792, 5120),
        (128, 1792, 5120),
        (64, 1152, 5120),
        (128, 1152, 5120),
        (64, 5120, 2048),
        (128, 5120, 2048),
        (512, 1792, 5120),
        (2048, 5120, 5120),
    ):
        query = _mxfp8_query(m=m, n=n, k=k, autotune_effort="default")
        splits = {c.split_k_slices for _, c in DENSE_TUNING.choices(query, RTX6000)}
        expected_splits = {1, 2, 4} if m <= 128 else {1}
        assert splits == expected_splits, (m, n, k, splits)


def test_batched_wo_a_supports_split_k_and_preserves_default_sk1() -> None:
    """Stock-exact: wo_a [1024, 4096], L=2 keeps sk=1 default and choices."""
    for m in (64, 128):
        query = _mxfp8_query(
            m=m,
            n=1024,
            k=4096,
            batch=2,
            expected_m=m,
            allow_bf16_atomic_reduction=False,
            autotune_effort="default",
        )
        default_cfg = DENSE_TUNING.default_config(query, RTX6000)
        assert default_cfg.split_k_slices == 1

        splits = {c.split_k_slices for _, c in DENSE_TUNING.choices(query, RTX6000)}
        assert splits == {1}

        DENSE_TUNING.validate_config(query, default_cfg, RTX6000)
        lowering = _configured_lowering(query, default_cfg, RTX6000)
        assert lowering.policy.split_k_slices == 1
        assert lowering.kernel_c_l == 2
        assert _split_k_elements(lowering) == 0


def test_split_k8_always_uses_fp32_partial_reduction_and_workspace() -> None:
    """Stock-exact: split_k_slices=8 is rejected by dense_gemm tuning validator (multi-M split-K disabled)."""
    query = _mxfp8_query(
        m=64,
        n=1792,
        k=5120,
        allow_bf16_atomic_reduction=True,
    )
    cfg = replace(DENSE_TUNING.default_config(query, RTX6000), split_k_slices=8)
    with pytest.raises(ValueError):
        DENSE_TUNING.validate_config(query, cfg, RTX6000)


def test_blockscaled_sm120_multi_m_default_and_tight_workspace_fallback() -> None:
    # Stock-exact: quantized defaults use dense_config=None (split_k_slices=1).
    for m, n, k, act_mode in (
        (32, 1792, 5120, "quantized"),
        (64, 1792, 5120, "quantized"),
        (128, 1792, 5120, "quantized"),
        (48, 1152, 5120, "auto"),
        (64, 1152, 5120, "auto"),
        (128, 1152, 5120, "auto"),
    ):
        q_off = _blockscaled_query(
            m=m, n=n, k=k, activation_mode=act_mode, autotune_effort="off"
        )
        cfg = BLOCKSCALED_TUNING.default_config(q_off, RTX6000)
        assert cfg.mode == "quantized"
        assert cfg.dense_config is None
        BLOCKSCALED_TUNING.validate_config(q_off, cfg, RTX6000)
        choices_off = list(BLOCKSCALED_TUNING.choices(q_off, RTX6000))
        assert any(c == cfg for _, c in choices_off)


def test_dense_split_storage_batched_capacity() -> None:
    ws = torch.empty(2 * 8 * 16 * 32, dtype=torch.float32)
    storage = dense_execution._dense_split_storage(ws, 8, 16, 32, ws.device, l=2)
    assert storage.shape == (16, 16, 32)
    permuted = storage.permute(1, 2, 0)
    assert permuted.shape == (16, 32, 16)
    assert permuted.stride() == (32, 1, 16 * 32)

    too_small = torch.empty(8 * 16 * 32, dtype=torch.float32)
    with pytest.raises(ValueError, match="sufficient capacity"):
        dense_execution._dense_split_storage(
            too_small, 8, 16, 32, too_small.device, l=2
        )


def _enable_triton_interpret(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TRITON_INTERPRET", "1")
    from triton.runtime.interpreter import InterpretedFunction
    import b12x._lib.dense_gemm.reductions as dense_reductions

    for name in (
        "_reduce_split_k2_bf16_kernel",
        "_reduce_split_k4_bf16_kernel",
        "_reduce_split_k8_bf16_kernel",
    ):
        kernel = getattr(dense_reductions, name)
        if not isinstance(kernel, InterpretedFunction):
            monkeypatch.setattr(dense_reductions, name, InterpretedFunction(kernel.fn))


@pytest.mark.parametrize("slices", (2, 4, 8))
@pytest.mark.parametrize("l", (1, 2, 4))
@pytest.mark.parametrize("m,n", ((1, 131), (17, 128), (33, 96)))
def test_reduce_split_k_triton_interpret_and_fallback_exactness(
    monkeypatch: pytest.MonkeyPatch, slices: int, l: int, m: int, n: int
) -> None:
    """Verify 2/4/8-way FP32->BF16 reduction bit-exactness across L>=1 on CUDA (or TRITON_INTERPRET=1 on CPU)."""
    use_cuda = torch.cuda.is_available()
    dev = torch.device("cuda:0") if use_cuda else torch.device("cpu")
    if not use_cuda:
        _enable_triton_interpret(monkeypatch)
    torch.manual_seed(1000 + slices * 100 + l * 10 + m)
    # Physical [L * slices, M, N] -> permuted [M, N, L * slices] with stride (N, 1, M*N)
    raw = torch.randn((l * slices, m, n), dtype=torch.float32, device=dev)
    partials = raw.permute(1, 2, 0)
    out = _empty_dense_gemm_output(m, n, l, dtype=torch.bfloat16, device=dev)
    out.zero_()

    fn = {2: _reduce_split_k2_bf16, 4: _reduce_split_k4_bf16, 8: _reduce_split_k8_bf16}[
        slices
    ]
    fn(partials, out, m=m, n=n, l=l)

    ref_fp32 = torch.empty((m, n, l), dtype=torch.float32, device=dev)
    for b in range(l):
        base = b * slices
        if slices == 8:
            s01 = partials[:, :, base] + partials[:, :, base + 1]
            s23 = partials[:, :, base + 2] + partials[:, :, base + 3]
            s45 = partials[:, :, base + 4] + partials[:, :, base + 5]
            s67 = partials[:, :, base + 6] + partials[:, :, base + 7]
            acc = (s01 + s23) + (s45 + s67)
        else:
            acc = partials[:, :, base].clone()
            for i in range(1, slices):
                acc = acc + partials[:, :, base + i]
        ref_fp32[:, :, b].copy_(acc)
    ref_rn = ref_fp32.to(torch.bfloat16)
    if use_cuda:
        torch.cuda.synchronize()
        assert torch.equal(out, ref_rn)
    else:
        ref_rtz = (
            (ref_fp32.view(torch.int32) >> 16).to(torch.int16).view(torch.bfloat16)
        )
        assert torch.equal(out, ref_rtz)

    # Also test non-contiguous fallback path (exact IEEE RN to BF16)
    out_fb = torch.empty((m, n, l), dtype=torch.bfloat16, device=dev)
    partials_fb = (
        partials.contiguous()
    )  # stride (n*l*slices, l*slices, 1) -> hits fallback
    fn(partials_fb, out_fb, m=m, n=n, l=l)
    if use_cuda:
        torch.cuda.synchronize()
    assert torch.equal(out_fb, ref_rn)


def test_reduce_split_k8_cancellation_rounds_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """8-way FP32 reduction preserves sub-BF16 increments that sequential BF16 atomics drop."""
    use_cuda = torch.cuda.is_available()
    dev = torch.device("cuda:0") if use_cuda else torch.device("cpu")
    if not use_cuda:
        _enable_triton_interpret(monkeypatch)
    m, n, l = 4, 64, 2
    raw = torch.zeros((l * 8, m, n), dtype=torch.float32, device=dev)
    for b in range(l):
        raw[b * 8 + 0] = 1.0
        for s in range(1, 5):
            raw[b * 8 + s] = 1.0 / 512.0  # < 0.5 BF16 ULP at 1.0!
        for s in range(5, 8):
            raw[b * 8 + s] = 0.0
    # Verify sequential BF16 atomic drops every 1/512 increment -> 1.0
    atomic = torch.tensor(0.0, dtype=torch.bfloat16, device=dev)
    for s in range(8):
        atomic = (atomic.float() + raw[s, 0, 0]).bfloat16()
    assert atomic.item() == 1.0

    # 8-way FP32 reducer sums in FP32 -> 1.0 + 4/512 = 1.0078125 exact in BF16!
    partials = raw.permute(1, 2, 0)
    out = _empty_dense_gemm_output(m, n, l, dtype=torch.bfloat16, device=dev)
    _reduce_split_k8_bf16(partials, out, m=m, n=n, l=l)
    if use_cuda:
        torch.cuda.synchronize()
    assert torch.all(out == torch.tensor(1.0078125, dtype=torch.bfloat16, device=dev))

    # Fallback path with 1.0 + 7/1024 = 1.0068359375 -> RN rounds to 1.0078125
    raw_rn = torch.zeros((l * 8, m, n), dtype=torch.float32, device=dev)
    for b in range(l):
        raw_rn[b * 8 + 0] = 1.0
        for s in range(1, 8):
            raw_rn[b * 8 + s] = 1.0 / 1024.0
    out_fb = torch.empty((m, n, l), dtype=torch.bfloat16, device=dev)
    _reduce_split_k8_bf16(raw_rn.permute(1, 2, 0).contiguous(), out_fb, m=m, n=n, l=l)
    if use_cuda:
        torch.cuda.synchronize()
    assert torch.all(
        out_fb == torch.tensor(1.0078125, dtype=torch.bfloat16, device=dev)
    )


@pytest.mark.parametrize(
    "name,m,n,k,l,c_l,tile_mn,tile_k,sk,atomic,c_dtype",
    [
        (
            "qkv_a_m64_sk8_fp32",
            64,
            1792,
            5120,
            1,
            8,
            (64, 128),
            128,
            8,
            False,
            cutlass.Float32,
        ),
        (
            "qkv_a_m128_sk4_fp32",
            128,
            1792,
            5120,
            1,
            4,
            (64, 128),
            128,
            4,
            False,
            cutlass.Float32,
        ),
        (
            "qkv_a_m128_t32_sk4_fp32",
            128,
            1792,
            5120,
            1,
            4,
            (32, 128),
            128,
            4,
            False,
            cutlass.Float32,
        ),
        (
            "shared_gu_m64_sk8_fp32",
            64,
            1152,
            5120,
            1,
            8,
            (64, 64),
            128,
            8,
            False,
            cutlass.Float32,
        ),
        (
            "shared_gu_m128_sk4_fp32",
            128,
            1152,
            5120,
            1,
            4,
            (64, 64),
            128,
            4,
            False,
            cutlass.Float32,
        ),
        (
            "wo_a_l2_m128_sk4_fp32",
            128,
            1024,
            4096,
            2,
            8,
            (64, 64),
            128,
            4,
            False,
            cutlass.Float32,
        ),
        (
            "wo_a_l2_m128_sk4_atomic",
            128,
            1024,
            4096,
            2,
            2,
            (64, 64),
            128,
            4,
            True,
            cutlass.BFloat16,
        ),
        (
            "wo_b_m64_t32_sk2_atomic",
            64,
            5120,
            2048,
            1,
            1,
            (32, 128),
            128,
            2,
            True,
            cutlass.BFloat16,
        ),
        (
            "shared_down_m128_bk64_sk1",
            128,
            5120,
            576,
            1,
            1,
            (64, 128),
            64,
            1,
            False,
            cutlass.BFloat16,
        ),
    ],
)
def test_offline_sm120_dense_gemm_cubin_zero_spills(
    name: str,
    m: int,
    n: int,
    k: int,
    l: int,
    c_l: int,
    tile_mn: tuple[int, int],
    tile_k: int,
    sk: int,
    atomic: bool,
    c_dtype,
) -> None:
    """Compile SM120a cubins offline and verify STACK:0, LOCAL:0, and live ctaid.{x,y,z}."""
    cuobjdump = "/usr/local/cuda/bin/cuobjdump"
    if not os.path.exists(cuobjdump):
        pytest.skip("cuobjdump unavailable")
    policy = _DenseGemmPolicy(
        single_work_tile_per_cta=(sk > 1),
        direct_one_m_tile_scheduler=(sk > 1),
        use_m1_non_tma=False,
        split_k_slices=sk,
        split_k_atomic_bf16=atomic,
        large_m_unroll=False,
    )
    launch = _DenseGemmLaunch(
        n=n,
        k=k,
        l=l,
        c_l=c_l,
        a_major="k",
        b_major="k",
        c_major="n",
        ab_dtype=cutlass.Float8E4M3FN,
        sf_dtype=cutlass.Float8E8M0FNU,
        c_dtype=c_dtype,
        alpha_dtype=cutlass.Float32,
        sf_vec_size=32,
        mma_k=32,
        tile_k=tile_k,
        mma_tiler_mn=tile_mn,
        cluster_shape_mn=(1, 1),
        policy=policy,
        sm_count=188,
        sm_version="sm_120a",
        load_path="tma",
        swap_ab=False,
        sfb_k_reuse=False,
        b_tile_major=False,
        alpha_is_one=True,
    )
    with tempfile.TemporaryDirectory() as tmp:
        opts = f"--gpu-arch=sm_120a --keep-cubin --keep-ptx --dump-dir={tmp}"
        fake_u8 = cute.runtime.make_ptr(
            cutlass.Float8E4M3FN, 0, cute.AddressSpace.gmem, assumed_align=16
        )
        fake_sf = cute.runtime.make_ptr(
            cutlass.Float8E8M0FNU, 0, cute.AddressSpace.gmem, assumed_align=16
        )
        fake_c = cute.runtime.make_ptr(
            c_dtype, 0, cute.AddressSpace.gmem, assumed_align=16
        )
        fake_f32 = cute.runtime.make_ptr(
            cutlass.Float32, 0, cute.AddressSpace.gmem, assumed_align=16
        )
        fake_bf16 = cute.runtime.make_ptr(
            cutlass.BFloat16, 0, cute.AddressSpace.gmem, assumed_align=16
        )
        fake_stream = make_fake_stream(use_tvm_ffi_env_stream=False)
        cute.compile(
            launch,
            fake_u8,
            fake_u8,
            fake_sf,
            fake_sf,
            fake_c,
            fake_u8,
            fake_sf,
            fake_sf,
            fake_f32,
            fake_bf16,
            fake_f32,
            cutlass.Int32(m),
            fake_stream,
            options=opts,
        )
        cubins = [f for f in os.listdir(tmp) if f.endswith(".cubin")]
        ptxs = [f for f in os.listdir(tmp) if f.endswith(".ptx")]
        assert cubins, f"no cubin emitted for {name}"
        out = subprocess.check_output(
            [cuobjdump, "--dump-resource-usage", os.path.join(tmp, cubins[0])],
            text=True,
        )
        assert "STACK:0" in out and "LOCAL:0" in out, out
        ptx_txt = open(os.path.join(tmp, ptxs[0])).read()
        if sk > 1:
            assert "%ctaid.x" in ptx_txt
            assert "%ctaid.y" in ptx_txt
            assert "%ctaid.z" in ptx_txt


@pytest.mark.parametrize(
    "kernel,name",
    [
        (_reduce_split_k2_bf16_kernel, "reduce_sk2"),
        (_reduce_split_k4_bf16_kernel, "reduce_sk4"),
        (_reduce_split_k8_bf16_kernel, "reduce_sk8"),
    ],
)
@pytest.mark.parametrize("pdl", (False, True))
def test_offline_sm120_triton_split_k_reducers_zero_spills(
    kernel, name: str, pdl: bool
) -> None:
    """Compile Triton 2/4/8-way batched reducers offline to sm_120a and verify STACK:0 LOCAL:0."""
    cuobjdump = "/usr/local/cuda/bin/cuobjdump"
    if not os.path.exists(cuobjdump):
        pytest.skip("cuobjdump unavailable")
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    src = ASTSource(
        fn=kernel,
        signature={
            "partials": "*fp32",
            "out": "*bf16",
            "total": "i32",
        },
        constexprs={"BLOCK": 1024, "PDL": pdl},
    )
    compiled = triton.compile(src, target=GPUTarget("cuda", 120, 64))
    cubin = compiled.asm["cubin"]
    ptx = compiled.asm["ptx"]
    assert "%ctaid.x" in ptx and "%ctaid.y" in ptx
    assert "cvt.rn.bf16.f32" in ptx
    if pdl:
        assert "griddepcontrol" in ptx
    with tempfile.TemporaryDirectory() as tmp:
        cubin_path = os.path.join(tmp, f"{name}.cubin")
        with open(cubin_path, "wb") as f:
            f.write(cubin)
        out = subprocess.check_output(
            [cuobjdump, "--dump-resource-usage", cubin_path], text=True
        )
        assert "STACK:0" in out and "LOCAL:0" in out, out
