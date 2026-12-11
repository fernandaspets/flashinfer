"""Offline SM120 compile, CPU-interpreter reference, tuning, and CUDA parity tests
for upgraded SM120 NVFP4 TC-GEMV (256-bit L1/L2::evict_first v8.b32, DSMEM cluster
split-K, FP32 output for target lm_head, fused RoPE, and SM120 occupancy defaults).
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile

import cuda.bindings.driver as cuda
import cutlass.cute as cute
import pytest
import torch
from cutlass import BFloat16, Float32, Int32, Int64, Uint8, Uint32

from b12x._lib.intrinsics.reference import swizzle_block_scale
from b12x._lib.utils.pointers import make_ptr
from b12x.gemm import blockscaled
from b12x.gemm.blockscaled._nvfp4_tc_gemv import (
    NVFP4MultiRowTCGemvKernel,
    compile_nvfp4_tc_gemv,
    compile_nvfp4_tc_gemv_rope,
    effective_nvfp4_tc_gemv_chunk_k,
    effective_nvfp4_tc_gemv_warps,
)
from b12x.gemm.blockscaled._tuning import BlockscaledQuery, TUNING
from b12x.preparation import DeviceIdentity, PreparationSession, PreparedCall

RTX_6000 = DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000 Blackwell")
RTX_5090 = DeviceIdentity("nvidia", (12, 0), 170, "RTX 5090")
GB10 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")

_E2M1_LEVELS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_E2M1_BOUNDS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)


def _exc_chain_text(exc: BaseException) -> str:
    parts: list[str] = []
    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        parts.append(str(cur))
        cur = cur.__cause__ or cur.__context__
    return "\n".join(parts)


def _offline_compile_sm120(kernel: NVFP4MultiRowTCGemvKernel, tmpdir: str):
    """Compile NVFP4MultiRowTCGemvKernel offline for sm_120a without touching any GPU."""
    cuobjdump = shutil.which("cuobjdump") or (
        "/usr/local/cuda/bin/cuobjdump"
        if os.path.exists("/usr/local/cuda/bin/cuobjdump")
        else None
    )
    if cuobjdump is None:
        pytest.skip("cuobjdump unavailable")
    out_ty = Float32 if kernel.output_dtype == "float32" else BFloat16
    out_align = 4 if kernel.output_dtype == "float32" else 16
    opts = f"--gpu-arch=sm_120a --keep-cubin --keep-ptx --dump-dir={tmpdir}"
    try:
        if kernel.rope_head_dim > 0:
            fake = (
                make_ptr(BFloat16, 32, cute.AddressSpace.gmem, assumed_align=16),
                make_ptr(Uint8, 32, cute.AddressSpace.gmem, assumed_align=16),
                make_ptr(Uint8, 32, cute.AddressSpace.gmem, assumed_align=16),
                make_ptr(Float32, 32, cute.AddressSpace.gmem, assumed_align=4),
                make_ptr(BFloat16, 32, cute.AddressSpace.gmem, assumed_align=16),
                make_ptr(Float32, 32, cute.AddressSpace.gmem, assumed_align=4),
                make_ptr(Float32, 32, cute.AddressSpace.gmem, assumed_align=16),
                make_ptr(Uint32, 32, cute.AddressSpace.gmem, assumed_align=4),
                Int32(6),
                Int64(kernel.in_features),
                cuda.CUstream(0),
            )
            cute.compile(kernel.launch_rope, *fake, options=opts)
        else:
            fake = (
                make_ptr(BFloat16, 32, cute.AddressSpace.gmem, assumed_align=16),
                make_ptr(Uint8, 32, cute.AddressSpace.gmem, assumed_align=16),
                make_ptr(Uint8, 32, cute.AddressSpace.gmem, assumed_align=16),
                make_ptr(Float32, 32, cute.AddressSpace.gmem, assumed_align=4),
                make_ptr(out_ty, 32, cute.AddressSpace.gmem, assumed_align=out_align),
                make_ptr(Float32, 32, cute.AddressSpace.gmem, assumed_align=16),
                make_ptr(Uint32, 32, cute.AddressSpace.gmem, assumed_align=4),
                Int32(6),
                Int64(kernel.in_features),
                cuda.CUstream(0),
            )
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
    assert cubins and ptxs
    out = subprocess.check_output(
        [cuobjdump, "--dump-resource-usage", cubins[0]], text=True
    )
    m_reg = re.search(r"REG:(\d+)", out)
    m_stack = re.search(r"STACK:(\d+)", out)
    m_local = re.search(r"LOCAL:(\d+)", out)
    assert m_reg and m_stack and m_local, out
    return {
        "regs": int(m_reg.group(1)),
        "stack": int(m_stack.group(1)),
        "local": int(m_local.group(1)),
        "ptx": open(ptxs[0]).read(),
    }


@pytest.mark.parametrize(
    "label,kwargs,max_regs,expect_v8,expect_dsmem,expect_pdl,expect_f32_st",
    [
        (
            "qkv_a_n16_sk2_w5_dsmem",
            dict(
                n=1792,
                in_features=5120,
                padded_k=5120,
                max_m_tiles=1,
                split_k=2,
                warps=5,
                n_per_cta=16,
                use_dsmem=True,
            ),
            80,
            True,
            True,
            False,
            False,
        ),
        (
            "shared_gate_up_n16_sk4_w5_dsmem",
            dict(
                n=1152,
                in_features=5120,
                padded_k=5120,
                max_m_tiles=1,
                split_k=4,
                warps=5,
                n_per_cta=16,
                use_dsmem=True,
            ),
            80,
            True,
            True,
            False,
            False,
        ),
        (
            "q_b_n16_sk1_w4_rope",
            dict(
                n=8192,
                in_features=1280,
                padded_k=1280,
                max_m_tiles=1,
                split_k=1,
                warps=4,
                n_per_cta=16,
                rope_head_dim=512,
            ),
            64,
            False,
            False,
            False,
            False,
        ),
        (
            "q_b_n16_sk1_w5_rope_v8",
            dict(
                n=8192,
                in_features=1280,
                padded_k=1280,
                max_m_tiles=1,
                split_k=1,
                warps=5,
                n_per_cta=16,
                rope_head_dim=512,
            ),
            64,
            True,
            False,
            False,
            False,
        ),
        (
            "lm_head_n64_sk1_w4_fp32",
            dict(
                n=32320,
                in_features=5120,
                padded_k=5120,
                max_m_tiles=1,
                split_k=1,
                warps=4,
                n_per_cta=64,
                output_dtype="float32",
            ),
            104,
            True,
            False,
            False,
            True,
        ),
        (
            "qkv_a_m16_n32_sk2_w5_dsmem",
            dict(
                n=1792,
                in_features=5120,
                padded_k=5120,
                max_m_tiles=2,
                split_k=2,
                warps=5,
                n_per_cta=32,
                use_dsmem=True,
            ),
            144,
            True,
            True,
            False,
            False,
        ),
        (
            "qkv_a_m24_n64_sk4_dsmem",
            dict(
                n=1792,
                in_features=5120,
                padded_k=5120,
                max_m_tiles=3,
                split_k=4,
                warps=4,
                n_per_cta=64,
                use_dsmem=True,
            ),
            128,
            True,
            True,
            False,
            False,
        ),
        (
            "qkv_a_pdl_coherent",
            dict(
                n=1792,
                in_features=5120,
                padded_k=5120,
                max_m_tiles=1,
                split_k=2,
                warps=5,
                n_per_cta=16,
                use_dsmem=True,
                use_pdl=True,
            ),
            80,
            True,
            True,
            True,
            False,
        ),
    ],
)
def test_offline_sm120_cubin_resources_and_ptx(
    label, kwargs, max_regs, expect_v8, expect_dsmem, expect_pdl, expect_f32_st
):
    kern = NVFP4MultiRowTCGemvKernel(**kwargs)
    with tempfile.TemporaryDirectory() as td:
        info = _offline_compile_sm120(kern, td)
    assert info["stack"] == 0, f"{label}: non-zero stack spill {info['stack']}"
    assert info["local"] == 0, f"{label}: non-zero local spill {info['local']}"
    assert info["regs"] <= max_regs, f"{label}: regs {info['regs']} > {max_regs}"
    if expect_v8:
        if expect_pdl:
            assert "ld.global.L1::evict_first.L2::evict_first.v8.b32" in info["ptx"]
            assert (
                "ld.global.nc.L1::evict_first.L2::evict_first.v8.b32" not in info["ptx"]
            )
        else:
            assert "ld.global.nc.L1::evict_first.L2::evict_first.v8.b32" in info["ptx"]
    if expect_dsmem:
        assert "mapa.shared::cluster" in info["ptx"]
    if expect_f32_st:
        assert "st.global.b32" in info["ptx"]
        assert "st.global.b16" not in info["ptx"]


def _cpu_quantize_dequant_nvfp4(w_f32: torch.Tensor):
    n, k = w_f32.shape
    gs = (6.0 * 448.0) / w_f32.abs().amax().clamp_min(1e-8)
    blocks = w_f32.view(n, k // 16, 16)
    sf = (blocks.abs().amax(dim=-1) / 6.0 * gs).clamp(max=448.0).to(torch.float8_e4m3fn)
    step = (sf.float() / gs).clamp_min(1e-12)
    scaled = blocks / step.unsqueeze(-1)
    bounds = torch.tensor(_E2M1_BOUNDS, dtype=torch.float32)
    levels = torch.tensor(_E2M1_LEVELS, dtype=torch.float32)
    mag = torch.bucketize(scaled.abs(), bounds)
    e2m1 = torch.where(scaled < 0, -levels[mag], levels[mag])
    # Exact kernel arithmetic: (e2m1 * sf_e4m3) is exact in BF16; epilogue multiplies by gain=1/gs.
    w_bf16_unscaled = (
        (e2m1 * sf.float().unsqueeze(-1)).to(torch.bfloat16).float().view(n, k)
    )
    gain = 1.0 / gs.item()
    return w_bf16_unscaled, gain, sf, mag, (scaled < 0)


def _cpu_model_nvfp4_tc_gemv(
    x_bf16: torch.Tensor,
    w_bf16_unscaled: torch.Tensor,
    gain: float,
    *,
    split_k: int,
    warps: int,
    n_per_cta: int,
    output_dtype: str = "bfloat16",
    rope_head_dim: int = 0,
    cos_sin: torch.Tensor | None = None,
):
    """CPU-interpreter model matching exact chunk/warp/split-K partitioning, scaling & RoPE."""
    m, k = x_bf16.shape
    n = w_bf16_unscaled.shape[0]
    chunk_k = effective_nvfp4_tc_gemv_chunk_k(k, split_k, warps, n_per_cta)
    eff_warps = effective_nvfp4_tc_gemv_warps(k, split_k, warps, n_per_cta)
    chunks_per_split = (k // chunk_k) // split_k
    x_f = x_bf16.float()
    covered = set()
    split_partials = []
    for sp in range(split_k):
        sp_base = sp * chunks_per_split
        if n_per_cta == 64:
            acc = torch.zeros((m, n), dtype=torch.float32)
            for step in range(chunks_per_split):
                k0 = (sp_base + step) * chunk_k
                idxs = range(k0, k0 + chunk_k)
                covered.update(idxs)
                acc = (
                    acc
                    + x_f[:, k0 : k0 + chunk_k]
                    @ w_bf16_unscaled[:, k0 : k0 + chunk_k].T
                )
            split_partials.append(acc)
        else:
            cpw = chunks_per_split // eff_warps
            warp_acc = torch.zeros((m, n), dtype=torch.float32)
            for w_i in range(eff_warps):
                wa = torch.zeros((m, n), dtype=torch.float32)
                for step in range(cpw):
                    c = sp_base + w_i * cpw + step
                    k0 = c * chunk_k
                    covered.update(range(k0, k0 + chunk_k))
                    wa = (
                        wa
                        + x_f[:, k0 : k0 + chunk_k]
                        @ w_bf16_unscaled[:, k0 : k0 + chunk_k].T
                    )
                warp_acc = warp_acc + wa
            split_partials.append(warp_acc)
    assert len(covered) == k, f"K coverage mismatch: {len(covered)} != {k}"
    total = sum(split_partials) * gain
    if output_dtype == "float32":
        return total
    out_bf16 = total.to(torch.bfloat16)
    if rope_head_dim > 0 and cos_sin is not None:
        nope = rope_head_dim - 64
        v = out_bf16.clone().view(m, n // rope_head_dim, rope_head_dim)
        tail = v[..., nope:].float()
        c = cos_sin[:, :32].unsqueeze(1)
        s = cos_sin[:, 32:].unsqueeze(1)
        x0, x1 = tail[..., 0::2], tail[..., 1::2]
        y0 = x0 * c - x1 * s
        y1 = x0 * s + x1 * c
        v[..., nope:] = torch.stack([y0, y1], dim=-1).flatten(-2).to(torch.bfloat16)
        out_bf16 = v.view(m, n)
    return out_bf16


@pytest.mark.parametrize(
    "m,n,k,n_cta,sk,warps,odt,hd",
    [
        (6, 128, 5120, 16, 2, 5, "bfloat16", 0),
        (6, 128, 5120, 16, 4, 5, "bfloat16", 0),
        (6, 256, 5120, 64, 1, 4, "float32", 0),
        (6, 512, 1280, 16, 1, 5, "bfloat16", 512),
        (16, 128, 5120, 32, 2, 5, "bfloat16", 0),
        (24, 256, 5120, 64, 4, 4, "bfloat16", 0),
    ],
)
def test_cpu_interpreter_matches_stock_and_fp32_reference(
    m, n, k, n_cta, sk, warps, odt, hd
):
    gen = torch.Generator(device="cpu").manual_seed(1234 + m + n + sk)
    w_f32 = torch.randn((n, k), generator=gen) * 0.5
    x_bf16 = (torch.randn((m, k), generator=gen) * 0.5).to(torch.bfloat16)
    w_unscaled, gain, *_ = _cpu_quantize_dequant_nvfp4(w_f32)
    cos_sin = None
    if hd > 0:
        ang = torch.randn((m, 32), generator=gen)
        cos_sin = torch.cat([torch.cos(ang), torch.sin(ang)], dim=-1)
    # Candidate SM120 schedule vs stock (sk=1, w=4, n_cta=16) CPU interpreter & exact FP32 reference
    cand = _cpu_model_nvfp4_tc_gemv(
        x_bf16,
        w_unscaled,
        gain,
        split_k=sk,
        warps=warps,
        n_per_cta=n_cta,
        output_dtype=odt,
        rope_head_dim=hd,
        cos_sin=cos_sin,
    )
    stock = _cpu_model_nvfp4_tc_gemv(
        x_bf16,
        w_unscaled,
        gain,
        split_k=1,
        warps=4,
        n_per_cta=16,
        output_dtype=odt,
        rope_head_dim=hd,
        cos_sin=cos_sin,
    )
    ref_fp32 = (x_bf16.double() @ w_unscaled.double().T * gain).float()
    if odt == "float32":
        torch.testing.assert_close(cand, ref_fp32, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(cand, stock, rtol=1e-4, atol=1e-4)
    else:
        torch.testing.assert_close(cand.float(), stock.float(), rtol=1e-2, atol=1e-2)


def test_cpu_sm120_nvfp4_tuning_policy_and_gb10_unchanged():
    # Stock-exact NVFP4 TC-GEMV defaults across SM120 and SM121.
    q_qkv = BlockscaledQuery(
        recipe="nvfp4",
        num_tokens=6,
        in_features=5120,
        padded_in_features=5120,
        out_features=1792,
        activation_mode="a16",
    )
    for dev in (RTX_5090, RTX_6000, GB10):
        cfg = TUNING.default_config(q_qkv, dev)
        assert (cfg.tile_n, cfg.split_k, cfg.mma_warps) == (16, 1, 4)
        TUNING.validate_config(q_qkv, cfg, dev)

    q_gu = BlockscaledQuery(
        recipe="nvfp4",
        num_tokens=6,
        in_features=5120,
        padded_in_features=5120,
        out_features=1152,
        activation_mode="a16",
    )
    for dev in (RTX_5090, RTX_6000, GB10):
        cfg = TUNING.default_config(q_gu, dev)
        assert (cfg.tile_n, cfg.split_k, cfg.mma_warps) == (16, 1, 4)
        TUNING.validate_config(q_gu, cfg, dev)

    q_qkv16 = BlockscaledQuery(
        recipe="nvfp4",
        num_tokens=16,
        in_features=5120,
        padded_in_features=5120,
        out_features=1792,
        activation_mode="a16",
    )
    for dev in (RTX_5090, RTX_6000):
        cfg = TUNING.default_config(q_qkv16, dev)
        assert (cfg.tile_n, cfg.split_k, cfg.mma_warps) == (64, 2, 4)
        TUNING.validate_config(q_qkv16, cfg, dev)

    q_qkv24 = BlockscaledQuery(
        recipe="nvfp4",
        num_tokens=24,
        in_features=5120,
        padded_in_features=5120,
        out_features=1792,
        activation_mode="a16",
    )
    for dev in (RTX_5090, RTX_6000):
        cfg = TUNING.default_config(q_qkv24, dev)
        assert (cfg.tile_n, cfg.split_k, cfg.mma_warps) == (64, 2, 4)
        TUNING.validate_config(q_qkv24, cfg, dev)

    # draft_head BF16 M=6 -> SM120 selects stock N64 sk=1 w=4
    q_lm = BlockscaledQuery(
        recipe="nvfp4",
        num_tokens=6,
        in_features=5120,
        padded_in_features=5120,
        out_features=32320,
        activation_mode="a16",
    )
    cfg_lm = TUNING.default_config(q_lm, RTX_6000)
    assert (
        cfg_lm.mode,
        cfg_lm.a16_backend,
        cfg_lm.tile_n,
        cfg_lm.split_k,
        cfg_lm.mma_warps,
    ) == ("a16", "tc_gemv", 64, 1, 4)
    TUNING.validate_config(q_lm, cfg_lm, RTX_6000)


def _cuda_make_nvfp4(n: int, k: int, dev: torch.device, seed: int = 77):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    w = (torch.randn((n, k), generator=gen) * 0.5).to(device=dev, dtype=torch.bfloat16)
    gs = (6.0 * 448.0) / w.abs().amax().float().clamp_min(1e-8)
    blocks = w.float().view(n, k // 16, 16)
    sf = (blocks.abs().amax(-1) / 6.0 * gs).clamp(max=448.0).to(torch.float8_e4m3fn)
    step = (sf.float() / gs).clamp_min(1e-12)
    scaled = blocks / step.unsqueeze(-1)
    bounds = torch.tensor(_E2M1_BOUNDS, device=dev)
    levels = torch.tensor(_E2M1_LEVELS, device=dev)
    mag = torch.bucketize(scaled.abs(), bounds)
    sign = (scaled < 0).to(torch.uint8) << 3
    nib = (sign | mag.to(torch.uint8)).view(n, k // 2, 2)
    packed = nib[..., 0] | (nib[..., 1] << 4)
    w_deq = (
        torch.where(scaled < 0, -levels[mag], levels[mag]) * step.unsqueeze(-1)
    ).view(n, k)
    gain = torch.tensor([1.0 / gs.item()], device=dev, dtype=torch.float32)
    pw = blockscaled.pack_weight(
        packed,
        swizzle_block_scale(sf),
        recipe="nvfp4",
        global_scale=gain,
        global_scale_kind="multiplier",
    )
    return pw, w_deq


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "m,n,k,odt",
    [
        (6, 1792, 5120, torch.bfloat16),
        (6, 1152, 5120, torch.bfloat16),
        (16, 1792, 5120, torch.bfloat16),
        (24, 1792, 5120, torch.bfloat16),
        (6, 32320, 5120, torch.bfloat16),
        (64, 2048, 5120, torch.bfloat16),
    ],
)
def test_cuda_blockscaled_nvfp4_e2e_parity(m, n, k, odt):
    dev = torch.device("cuda:0")
    pw, w_deq = _cuda_make_nvfp4(n, k, dev, seed=500 + m + n)
    x = torch.randn((m, k), device=dev, dtype=torch.bfloat16) * 0.5
    out = torch.empty((m, n), device=dev, dtype=odt)
    q = blockscaled.query_from_call(x, pw, out=out, activation_mode="a16")
    plan = blockscaled.plan(q)
    sess = PreparationSession(device=dev, compile_workers=0, autotune=False)
    sess.prepare(
        (
            plan.request(
                name="nvfp4_e2e",
                prepare_call=lambda st: PreparedCall(
                    run=lambda: blockscaled.mm(x, pw, out=out, plan=plan)
                ),
            ),
        )
    )
    blockscaled.mm(x, pw, out=out, plan=plan)
    torch.cuda.synchronize()
    ref = x.float() @ w_deq.T
    rel = (out.float() - ref).norm() / ref.norm().clamp_min(1e-8)
    assert rel < (1e-3 if odt == torch.float32 else 4e-3), (m, n, k, odt, rel.item())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "m,n,k,hd,sk,warps,n_cta",
    [
        (6, 8192, 1280, 512, 1, 4, 16),
        (6, 4096, 1280, 128, 1, 4, 16),
        (6, 1024, 5120, 512, 2, 5, 16),
        (16, 1024, 5120, 512, 2, 5, 32),
    ],
)
def test_cuda_nvfp4_fused_rope_parity(m, n, k, hd, sk, warps, n_cta):
    dev = torch.device("cuda:0")
    pw, _ = _cuda_make_nvfp4(n, k, dev, seed=900 + m + n + sk)
    x = torch.randn((m, k), device=dev, dtype=torch.bfloat16) * 0.5
    ang = torch.randn((m, 32), device=dev, dtype=torch.float32)
    cos_sin = torch.cat([torch.cos(ang), torch.sin(ang)], dim=-1).contiguous()
    out_plain = torch.empty((m, n), device=dev, dtype=torch.bfloat16)
    fn_p = compile_nvfp4_tc_gemv(
        0, n, k, pw.padded_in_features, m, sk, warps, n_cta, use_dsmem=(sk > 1)
    )
    fn_p(x, pw.values, pw.scale_mma, pw.global_scale, out_plain, None, None, 0)
    ref_rope = out_plain.clone().view(m, n // hd, hd)
    tail = ref_rope[..., hd - 64 :].float()
    c, s = cos_sin[:, :32].unsqueeze(1), cos_sin[:, 32:].unsqueeze(1)
    x0, x1 = tail[..., 0::2], tail[..., 1::2]
    ref_rope[..., hd - 64 :] = (
        torch.stack([x0 * c - x1 * s, x0 * s + x1 * c], dim=-1)
        .flatten(-2)
        .to(torch.bfloat16)
    )
    ref_rope = ref_rope.view(m, n)

    out_rope = torch.empty((m, n), device=dev, dtype=torch.bfloat16)
    fn_r = compile_nvfp4_tc_gemv_rope(
        0, n, k, pw.padded_in_features, m, sk, warps, n_cta, hd, 64, use_dsmem=(sk > 1)
    )
    fn_r(x, pw.values, pw.scale_mma, pw.global_scale, out_rope, cos_sin, None, None, 0)
    torch.cuda.synchronize()
    ulp = (
        (out_rope.view(torch.int16).int() - ref_rope.view(torch.int16).int())
        .abs()
        .max()
        .item()
    )
    assert ulp <= 1, ulp
