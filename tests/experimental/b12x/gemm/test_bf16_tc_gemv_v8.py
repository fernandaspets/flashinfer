"""Offline SM120a cubin resource, CPU contract/reference, and CUDA parity tests for BF16 TC-GEMV v8/10w/DSMEM."""

from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from types import SimpleNamespace

import cuda.bindings.driver as cuda
import cutlass.cute as cute
import pytest
import torch
from cutlass import BFloat16, Float32, Int32, Int64, Uint32

from b12x._lib.utils.pointers import make_ptr
from b12x.gemm import bf16_gemv
from b12x.gemm.bf16_gemv._tensor_core import (
    TensorCoreGemvKernel,
    _tc_warps,
    compile_tc_projection,
    tc_gemv_auto_dsmem,
    tc_splitk_flags_bytes,
    tc_splitk_scratch_bytes,
)
from b12x.gemm.bf16_gemv._tuning import GemvConfig, GemvQuery, TUNING
from b12x.preparation import DeviceIdentity

RTX_6000 = DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000 Blackwell")
RTX_5090 = DeviceIdentity("nvidia", (12, 0), 170, "RTX 5090")
GB10 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")


def _find_cuobjdump() -> str | None:
    """Locate cuobjdump in PATH, the CUDA toolkit, or Triton's bundled NVIDIA bin dir."""
    found = shutil.which("cuobjdump")
    if found:
        return found
    for candidate in ("/usr/local/cuda/bin/cuobjdump",):
        if os.path.exists(candidate):
            return candidate
    try:
        import triton

        cand = Path(triton.__file__).resolve().parent / "backends/nvidia/bin/cuobjdump"
        if cand.exists():
            return str(cand)
    except Exception:
        pass
    return None


def _offline_compile_sm120(
    kernel: TensorCoreGemvKernel, output_dtype: str, tmpdir: str
):
    """Compile TensorCoreGemvKernel offline for sm_120a without touching any GPU."""
    cuobjdump = _find_cuobjdump()
    if cuobjdump is None:
        pytest.skip("cuobjdump unavailable")
    ct_y = Float32 if output_dtype == "float32" else BFloat16
    y_align = 4 if output_dtype == "float32" else 2
    fake = (
        make_ptr(BFloat16, 32, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(BFloat16, 32, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=2),
        make_ptr(ct_y, 32, cute.AddressSpace.gmem, assumed_align=y_align),
        make_ptr(Float32, 32, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Uint32, 32, cute.AddressSpace.gmem, assumed_align=4),
        Int32(1),
        Int64(kernel.k),
        Int64(kernel.k),
        Int64(kernel.n),
        cuda.CUstream(0),
    )
    opts = f"--gpu-arch=sm_120a --keep-cubin --keep-ptx --dump-dir={tmpdir}"
    cute.compile(kernel, *fake, options=opts)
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
    "name,n,k,max_rows,sk,out_dt,use_pdl,use_dsmem,exp_warps,exp_v8",
    [
        ("router_dsmem", 384, 5120, 8, 4, "float32", False, True, 5, True),
        ("router_dsmem_pdl", 384, 5120, 8, 4, "float32", True, True, 5, True),
        ("compressor_dsmem", 512, 5120, 8, 4, "bfloat16", False, True, 5, True),
        ("lm_head_tc", 32320, 5120, 8, 1, "float32", False, False, 8, True),
        ("lm_head_m16_tc", 32320, 5120, 16, 1, "float32", False, False, 8, True),
        ("small_k128", 256, 128, 8, 1, "bfloat16", False, False, 4, False),
    ],
)
def test_offline_sm120_cubin_resources_and_ptx(
    name, n, k, max_rows, sk, out_dt, use_pdl, use_dsmem, exp_warps, exp_v8
):
    kernel = TensorCoreGemvKernel(
        n=n,
        k=k,
        max_rows=max_rows,
        split_k=sk,
        use_pdl=use_pdl,
        use_dsmem=use_dsmem,
    )
    assert kernel.warps == exp_warps
    with tempfile.TemporaryDirectory() as tmpdir:
        info = _offline_compile_sm120(kernel, out_dt, tmpdir)
    assert info["stack"] == 0, (
        f"{name}: unexpected stack spill: {info['resource_text']}"
    )
    assert info["local"] == 0, f"{name}: unexpected local mem: {info['resource_text']}"
    assert info["regs"] <= 96, f"{name}: too many regs {info['regs']}"
    if exp_v8:
        if use_pdl:
            assert "ld.global.L1::evict_first.L2::evict_first.v8.b32" in info["ptx"]
            assert "ld.global.nc." not in info["ptx"]
        else:
            assert "ld.global.nc.L1::evict_first.L2::evict_first.v8.b32" in info["ptx"]
    else:
        assert "v8.b32" not in info["ptx"]


@pytest.mark.parametrize("device", [RTX_6000, RTX_5090, GB10])
@pytest.mark.parametrize("max_rows", [1, 4, 6, 8, 16])
def test_sm120_default_config_selects_tc_for_lm_head_and_router(device, max_rows):
    q_lm = GemvQuery(
        source_dtype="bfloat16",
        weight_dtype="bfloat16",
        max_rows=max_rows,
        in_features=5120,
        out_features=32320,
        source_contiguous=True,
        source_aligned=True,
        weight_contiguous=True,
        weight_aligned=True,
        output_dtype="float32",
    )
    cfg_lm = TUNING.default_config(q_lm, device)
    TUNING.validate_config(q_lm, cfg_lm, device)
    assert any(c == cfg_lm for _, c in TUNING.choices(q_lm, device))
    assert cfg_lm.backend in ("simt", "torch")

    q_router = GemvQuery(
        source_dtype="bfloat16",
        weight_dtype="bfloat16",
        max_rows=max_rows,
        in_features=5120,
        out_features=384,
        source_contiguous=True,
        source_aligned=True,
        weight_contiguous=True,
        weight_aligned=True,
        output_dtype="float32",
        autotune_effort="off",
    )
    cfg_r = TUNING.default_config(q_router, device)
    TUNING.validate_config(q_router, cfg_r, device)
    if device.sm_count >= 128:
        assert cfg_r == GemvConfig(backend="tc", split_k=4)
        assert _tc_warps(5120, 4, n=384) == 5
        assert any(c == cfg_r for _, c in TUNING.choices(q_router, device))
        assert any(
            c == cfg_r
            for _, c in TUNING.choices(
                GemvQuery(**{**q_router.__dict__, "autotune_effort": "default"}), device
            )
        )


def test_tc_gemv_auto_dsmem_defaults_on_for_sm120_only(monkeypatch):
    monkeypatch.delenv("B12X_TC_GEMV_DSMEM_SPLIT", raising=False)
    monkeypatch.delenv("B12X_SM120_DSMEM_SPLIT", raising=False)
    monkeypatch.setattr(
        "b12x._lib.utils.dsmem.device_cluster_launch_supported", lambda _d: True
    )
    monkeypatch.setattr(
        "b12x._lib.utils.dsmem._stream_green_ctx_sm_count",
        lambda _o, stream=None: None,
    )
    monkeypatch.setattr(
        "b12x._lib.utils.dsmem.torch.cuda.get_device_properties",
        lambda _o: SimpleNamespace(
            major=12,
            minor=0,
            multi_processor_count=170,
            shared_memory_per_multiprocessor=101376,
            regs_per_multiprocessor=65536,
        ),
    )

    monkeypatch.setattr("b12x._lib.utils.dsmem.get_sm_version", lambda _d: 120)
    assert tc_gemv_auto_dsmem(0, 8, 4, 384, 5120) is True
    assert tc_gemv_auto_dsmem(0, 8, 4, 512, 5120) is True
    assert tc_gemv_auto_dsmem(0, 16, 4, 384, 5120) is True  # max_rows <= 16 for sk=4
    assert tc_gemv_auto_dsmem(0, 24, 4, 384, 5120) is False  # max_rows > 16 for sk=4

    # Env opt-out still disables it cleanly.
    monkeypatch.setenv("B12X_TC_GEMV_DSMEM_SPLIT", "0")
    assert tc_gemv_auto_dsmem(0, 8, 4, 384, 5120) is False
    monkeypatch.delenv("B12X_TC_GEMV_DSMEM_SPLIT", raising=False)

    # SM121 follows the default-on SM121 auto-cluster policy for <= 8 rows,
    # while keeping the split-4 row cap at 8 (unlike SM120's 16-row cap).
    monkeypatch.setattr("b12x._lib.utils.dsmem.get_sm_version", lambda _d: 121)
    assert tc_gemv_auto_dsmem(0, 8, 4, 384, 5120) is True
    assert tc_gemv_auto_dsmem(0, 16, 4, 384, 5120) is False

    # Pre-SM120 devices keep DSMEM off.
    monkeypatch.setattr("b12x._lib.utils.dsmem.get_sm_version", lambda _d: 100)
    assert tc_gemv_auto_dsmem(0, 8, 4, 384, 5120) is False


def test_cpu_v8_chunk_mapping_reference():
    """CPU numerical model of the v8.b32 chunk_k=64 layout matches FP64 matmul."""
    m, n, k, sk = 6, 384, 5120, 4
    gen = torch.Generator(device="cpu").manual_seed(42)
    x = (torch.randn((m, k), generator=gen) * 0.25).to(torch.bfloat16)
    w = (torch.randn((n, k), generator=gen) * 0.25).to(torch.bfloat16)

    warps = _tc_warps(k, sk, n=n)
    assert warps == 5
    chunks_per_split = (k // 64) // sk
    chunks_per_warp = chunks_per_split // warps
    # Reconstruct the exact K indices covered by (k_split, warp, step, quad)
    covered = set()
    acc = torch.zeros((m, n), dtype=torch.float32)
    for k_split in range(sk):
        split_base = k_split * chunks_per_split
        for warp in range(warps):
            for step in range(chunks_per_warp):
                chunk = split_base + warp * chunks_per_warp + step
                for quad in range(4):
                    k0 = chunk * 64 + quad * 16
                    for kk in range(k0, k0 + 16):
                        assert kk not in covered
                        covered.add(kk)
                    acc += x[:, k0 : k0 + 16].float() @ w[:, k0 : k0 + 16].float().T
    assert len(covered) == k
    ref = x.double() @ w.double().T
    torch.testing.assert_close(acc.double(), ref, rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(
    not (torch.cuda.is_available() and os.environ.get("FLARE_RUN_CUDA_TESTS") == "1"),
    reason="CUDA parity tests require GPU and FLARE_RUN_CUDA_TESTS=1",
)
@pytest.mark.parametrize(
    "n,k,sk,out_dt",
    [
        (384, 5120, 4, "float32"),
        (512, 5120, 4, "bfloat16"),
        (32320, 5120, 1, "float32"),
    ],
)
@pytest.mark.parametrize("m", [1, 4, 6, 8, 12, 16])
def test_cuda_bf16_tc_gemv_v8_parity(n, k, sk, out_dt, m):
    device = torch.device("cuda:0")
    ordinal = 0
    dt = getattr(torch, out_dt)
    gen = torch.Generator(device="cpu").manual_seed(700 + n + m)
    x = (torch.randn((m, k), generator=gen) * 0.15).to(
        device=device, dtype=torch.bfloat16
    )
    w = (torch.randn((n, k), generator=gen) * 0.15).to(
        device=device, dtype=torch.bfloat16
    )

    out = torch.empty((m, n), device=device, dtype=dt)
    fn = compile_tc_projection(
        ordinal, m, sk, n, k, out_dt, use_dsmem=(sk > 1 and m <= 8)
    )
    if sk > 1 and not fn.use_dsmem:
        sc = torch.empty(
            tc_splitk_scratch_bytes(m, n, sk) // 4, dtype=torch.float32, device=device
        )
        fl = torch.zeros(
            tc_splitk_flags_bytes(n, sk) // 4, dtype=torch.uint32, device=device
        )
        fn(x, w, out, scratch=sc, flags=fl)
    else:
        fn(x, w, out)
    torch.cuda.synchronize(device)

    ref = x.double() @ w.double().T
    if dt == torch.float32:
        torch.testing.assert_close(out.double(), ref, rtol=2e-5, atol=2e-5)
    else:
        ulp = ref.abs().clamp_min(1e-30) * 2.0**-7
        err = (out.double() - ref).abs()
        assert bool((err <= ulp + 1e-6 * ref.abs().max()).all())


@pytest.mark.skipif(
    not (torch.cuda.is_available() and os.environ.get("FLARE_RUN_CUDA_TESTS") == "1"),
    reason="CUDA parity tests require GPU and FLARE_RUN_CUDA_TESTS=1",
)
def test_cuda_bf16_tc_gemv_16b_aligned_weight_fallback():
    """Verify 16B-aligned (non-32B-aligned) weights safely fall back to 128-bit v4 loads."""
    device = torch.device("cuda:0")
    m, n, k, sk = 6, 384, 5120, 4
    gen = torch.Generator(device="cpu").manual_seed(999)
    x = (torch.randn((m, k), generator=gen) * 0.15).to(
        device=device, dtype=torch.bfloat16
    )
    backing = torch.empty(n * k + 8, device=device, dtype=torch.bfloat16)
    w_16b = backing[8:].view(n, k)
    assert w_16b.data_ptr() % 16 == 0 and w_16b.data_ptr() % 32 == 16
    w_16b.copy_((torch.randn((n, k), generator=gen) * 0.15).to(dtype=torch.bfloat16))

    out = torch.empty((m, n), device=device, dtype=torch.float32)
    fn = compile_tc_projection(0, m, sk, n, k, "float32", use_dsmem=True)
    fn(x, w_16b, out)
    torch.cuda.synchronize(device)
    ref = x.double() @ w_16b.double().T
    torch.testing.assert_close(out.double(), ref, rtol=2e-5, atol=2e-5)
