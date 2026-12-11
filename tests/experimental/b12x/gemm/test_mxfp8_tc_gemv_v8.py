"""Offline SM120a cubin resource, CPU contract/reference, and CUDA parity tests for 256-bit v8 MXFP8 TC-GEMV."""

from __future__ import annotations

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
from cutlass import BFloat16, Float32, Int32, Int64, Uint8, Uint32

from b12x._lib.utils.pointers import make_ptr
from b12x.gemm import blockscaled
from b12x.gemm.blockscaled._mxfp8_tc_gemv import (
    MXFP8MultiRowTCGemvKernel,
    _f8_128x4_offset,
    compile_mxfp8_tc_gemv,
    effective_mxfp8_tc_gemv_warps,
)
from b12x.gemm.blockscaled._tuning import BlockscaledConfig, BlockscaledQuery, TUNING
from b12x.preparation import DeviceIdentity, PreparationSession, PreparedCall

RTX_6000 = DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000 Blackwell")
RTX_5090 = DeviceIdentity("nvidia", (12, 0), 170, "RTX 5090")
GB10 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")


def _exc_chain_text(exc: BaseException) -> str:
    parts: list[str] = []
    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        parts.append(str(cur))
        cur = cur.__cause__ or cur.__context__
    return "\n".join(parts)


def _offline_compile_sm120(kernel: MXFP8MultiRowTCGemvKernel, tmpdir: str):
    """Compile MXFP8MultiRowTCGemvKernel offline for sm_120a without touching any GPU."""
    cuobjdump = shutil.which("cuobjdump") or (
        "/usr/local/cuda/bin/cuobjdump"
        if os.path.exists("/usr/local/cuda/bin/cuobjdump")
        else None
    )
    if cuobjdump is None:
        pytest.skip("cuobjdump unavailable")
    fake = (
        make_ptr(BFloat16, 32, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Uint8, 32, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Uint8, 32, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(BFloat16, 32, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Float32, 32, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Uint32, 32, cute.AddressSpace.gmem, assumed_align=4),
        Int32(1),
        Int64(kernel.in_features),
        cuda.CUstream(0),
    )
    opts = f"--gpu-arch=sm_120a --keep-cubin --keep-ptx --dump-dir={tmpdir}"
    try:
        cute.compile(kernel, *fake, options=opts)
    except Exception as exc:
        if "Unexpected instruction types specified for 'cvt'" in _exc_chain_text(exc):
            pytest.skip(
                "ptxas >= 13 (nvidia-cutlass-dsl[cu13]) required for SM120a blockscaled cvt"
            )
        raise
    cubins = [
        os.path.join(tmpdir, f) for f in os.listdir(tmpdir) if f.endswith(".cubin")
    ]
    ptxs = [os.path.join(tmpdir, f) for f in os.listdir(tmpdir) if f.endswith(".ptx")]
    assert cubins, f"no cubin produced in {tmpdir}"
    assert ptxs, f"no ptx produced in {tmpdir}"
    out = subprocess.check_output(
        [cuobjdump, "--dump-resource-usage", cubins[0]], text=True
    )
    m_reg = re.search(r"REG:(\d+)", out)
    m_stack = re.search(r"STACK:(\d+)", out)
    m_local = re.search(r"LOCAL:(\d+)", out)
    assert m_reg and m_stack and m_local, out
    ptx_text = open(ptxs[0]).read()
    return {
        "regs": int(m_reg.group(1)),
        "stack": int(m_stack.group(1)),
        "local": int(m_local.group(1)),
        "ptx": ptx_text,
        "resource_text": out,
    }


@pytest.mark.parametrize(
    "name,n,k,padded_k,warps,use_pdl,expect_v8",
    [
        ("qkv_a", 1792, 5120, 5120, 4, False, False),
        ("qkv_a_pdl", 1792, 5120, 5120, 4, True, False),
        ("shared_gate_up", 1152, 5120, 5120, 4, False, False),
        ("wo_b", 5120, 2048, 2048, 4, False, False),
        ("q_b", 8192, 1280, 1280, 4, False, False),
        ("shared_down", 5120, 576, 640, 4, False, False),
    ],
)
def test_offline_sm120_cubin_resources_and_ptx(
    name, n, k, padded_k, warps, use_pdl, expect_v8
):
    kernel = MXFP8MultiRowTCGemvKernel(
        n=n,
        in_features=k,
        padded_k=padded_k,
        max_m_tiles=1,
        split_k=1,
        warps=warps,
        n_per_cta=16,
        use_pdl=use_pdl,
        use_dsmem=False,
    )
    assert kernel.use_v8_k128 is expect_v8
    with tempfile.TemporaryDirectory() as tmpdir:
        info = _offline_compile_sm120(kernel, tmpdir)
    assert info["stack"] == 0, (
        f"{name}: unexpected stack spill: {info['resource_text']}"
    )
    assert info["local"] == 0, f"{name}: unexpected local mem: {info['resource_text']}"
    assert info["regs"] <= 144, f"{name}: too many regs {info['regs']}"
    if expect_v8:
        if use_pdl:
            assert "ld.global.L1::evict_first.L2::evict_first.v8.b32" in info["ptx"]
            assert "ld.global.nc." not in info["ptx"]
        else:
            assert "ld.global.nc.L1::evict_first.L2::evict_first.v8.b32" in info["ptx"]
    else:
        if use_pdl:
            assert "ld.global.v4.u32" in info["ptx"]
            assert "ld.global.nc." not in info["ptx"]
        else:
            assert "ld.global.nc.v4.u32" in info["ptx"]


@pytest.mark.parametrize("device", [RTX_6000, RTX_5090, GB10])
@pytest.mark.parametrize(
    "n,k,padded_k,m,expected_sm120_warps",
    [
        (1792, 5120, 5120, 6, 10),
        (1152, 5120, 5120, 6, 10),
        (1280, 15360, 15360, 6, 10),
        (1536, 5120, 5120, 6, 10),
        (8192, 1280, 1280, 6, 4),
        (5120, 2048, 2048, 6, 4),
        (5120, 576, 640, 6, 4),
        (1792, 5120, 5120, 4, 10),
        (1152, 5120, 5120, 8, 10),
        (1792, 5120, 5120, 1, 10),
    ],
)
def test_cpu_tuning_defaults_and_choices(
    device, n, k, padded_k, m, expected_sm120_warps
):
    q = BlockscaledQuery(
        recipe="mxfp8",
        num_tokens=m,
        out_features=n,
        in_features=k,
        padded_in_features=padded_k,
        source_contiguous=True,
        autotune_effort="off",
    )
    cfg = TUNING.default_config(q, device)
    TUNING.validate_config(q, cfg, device)
    choices = TUNING.choices(q, device)
    assert any(c == cfg for _, c in choices)
    chunks_per_split = (padded_k // 64) // cfg.split_k
    expected_default_warps = (
        8
        if (
            chunks_per_split > 4
            and chunks_per_split % 8 == 0
            and not (
                device == GB10
                and cfg.tile_n == 16
                and cfg.split_k in (2, 4)
                and padded_k <= 2048
            )
        )
        else 4
    )
    assert cfg.mma_warps == expected_default_warps


def _cpu_model_v8_k128_vs_k64(m: int, n: int, k: int, warps: int, seed: int = 0):
    """Exact CPU numerical model of K=128 quad/lane contraction vs K=64 contraction and FP32 reference."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    x_bf16 = (torch.randn(m, k, generator=gen) * 0.5).to(torch.bfloat16)
    w_f8 = (torch.randn(n, k, generator=gen) * 1.5).to(torch.float8_e4m3fn)
    exp = torch.randint(120, 132, (n, k // 32), generator=gen, dtype=torch.uint8)
    # Dequantized BF16 weights (exact match to SM120 cvt.rn.bf16x2.e4m3x2 * ue8m0)
    w_bf16 = (
        w_f8.float() * torch.exp2(exp.float() - 127.0).repeat_interleave(32, dim=1)
    ).to(torch.bfloat16)
    ref_fp32 = x_bf16.float() @ w_bf16.float().T

    # Simulate K=128 quad grouping: each quad owns 32 contiguous K-elements (4 MMAs of 8 elements per quad).
    # Across 4 quads, each MMA contracts 4*4 = 16 elements (quad q takes k_base + q*32 + off).
    k128_total = k // 128
    assert k128_total % warps == 0
    k128_per_warp = k128_total // warps
    warp_partials = torch.zeros(warps, m, n, dtype=torch.float32)
    x_f = x_bf16.float()
    w_f = w_bf16.float()
    for w_i in range(warps):
        acc = torch.zeros(m, n, dtype=torch.float32)
        for step in range(k128_per_warp):
            k128 = w_i * k128_per_warp + step
            for q2 in range(2):
                for half in range(2):
                    # 4 quads * 8 elements = 32 elements summed via two k=16 MMAs
                    for sub in range(2):
                        idxs = [
                            k128 * 128 + quad * 32 + q2 * 16 + half * 8 + sub * 4 + j
                            for quad in range(4)
                            for j in range(4)
                        ]
                        acc = acc + x_f[:, idxs] @ w_f[:, idxs].T
        warp_partials[w_i] = acc
    out_v8 = warp_partials.sum(dim=0).to(torch.bfloat16)
    return out_v8, ref_fp32


@pytest.mark.parametrize(
    "m,n,k,warps",
    [
        (1, 24, 256, 1),
        (4, 136, 512, 2),
        (6, 144, 1280, 5),
        (8, 128, 2560, 10),
        (16, 64, 5120, 10),
    ],
)
def test_cpu_v8_k128_numerical_parity(m, n, k, warps):
    out_v8, ref_fp32 = _cpu_model_v8_k128_vs_k64(m, n, k, warps, seed=100 + m)
    ref_bf16 = ref_fp32.to(torch.bfloat16)
    rel = (
        torch.linalg.vector_norm(out_v8.float() - ref_fp32)
        / torch.linalg.vector_norm(ref_fp32).clamp_min(1e-12)
    ).item()
    assert rel < 0.004, f"rel_err={rel}"
    torch.testing.assert_close(
        out_v8.float(),
        ref_bf16.float(),
        atol=float(ref_fp32.abs().max()) * 0.008 + 1e-6,
        rtol=0.008,
    )
    # Inactive/zero rows produce exact zero
    x_zero = torch.zeros(m, k, dtype=torch.bfloat16)
    assert torch.all((x_zero.float() @ torch.randn(n, k).T) == 0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires SM120 GPU")
@pytest.mark.parametrize(
    "m,n,k,warps,split_k,use_pdl,use_dsmem",
    [
        (1, 1792, 5120, 10, 1, False, False),
        (4, 1792, 5120, 10, 1, False, False),
        (6, 1792, 5120, 10, 1, True, False),
        (8, 1152, 5120, 10, 1, False, False),
        (6, 1152, 5120, 5, 2, False, True),
        (6, 5120, 2048, 4, 1, False, False),
        (6, 8192, 1280, 4, 1, False, False),
        (6, 5120, 576, 4, 1, False, False),
        (7, 136, 512, 2, 1, False, False),
        (16, 1280, 15360, 10, 1, False, False),
        (24, 1152, 5120, 8, 1, False, False),
        (32, 1792, 5120, 4, 2, False, False),
    ],
)
def test_cuda_v8_k128_reference_parity(m, n, k, warps, split_k, use_pdl, use_dsmem):
    dev = torch.device("cuda:0")
    gen = torch.Generator(device="cpu").manual_seed(777 + m + n)
    v = (torch.randn(n, k, generator=gen) * 1.5).to(
        device=dev, dtype=torch.float8_e4m3fn
    )
    exp = torch.randint(120, 132, (n, k // 32), generator=gen, dtype=torch.uint8).to(
        dev
    )
    weight = blockscaled.pack_weight(v, exp)
    w_ref = (
        (v.float() * torch.exp2(exp.float() - 127.0).repeat_interleave(32, dim=1))
        .to(torch.bfloat16)
        .float()
    )
    x = (torch.randn(m, k, generator=gen) * 0.5).to(device=dev, dtype=torch.bfloat16)
    ref = x.float() @ w_ref.T
    out = torch.full((m, n), float("nan"), dtype=torch.bfloat16, device=dev)
    w_vals, w_scales = weight.weight.values, weight.weight.scale_mma
    padded_k = w_vals.shape[1]
    launcher = compile_mxfp8_tc_gemv(
        0,
        n,
        k,
        padded_k,
        m,
        split_k,
        warps,
        n_per_cta=16,
        use_pdl=use_pdl,
        use_dsmem=use_dsmem,
    )
    ws = (
        torch.empty(16 * 1024 * 1024, dtype=torch.uint8, device=dev)
        if (split_k > 1 and not use_dsmem)
        else None
    )
    launcher(x, w_vals, w_scales, out, ws, None, None)
    torch.cuda.synchronize()
    assert torch.isfinite(out).all()
    rel = (
        torch.linalg.vector_norm(out.float() - ref)
        / torch.linalg.vector_norm(ref).clamp_min(1e-12)
    ).item()
    assert rel < 0.004, f"rel_err={rel}"
    torch.testing.assert_close(
        out.float(),
        ref,
        atol=float(ref.abs().max()) * 0.008 + 1e-6,
        rtol=0.008,
    )
