"""Tests for warp-aligned PCIe EP A2A wait-kernel thread sizing, PTX, and parity."""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest
import torch

from b12x.comm.pcie._ep_a2a_cute import (
    EpSlabLayout,
    _EpCombineWaitReduceLaunch,
    _EpDispatchWaitUnpackLaunch,
    _default_combine_wait_threads,
    _default_dispatch_wait_threads,
)


def _compile_sm120a_ptx(launcher, *args, max_regs: int = 128) -> str:
    import cutlass.cute as cute

    with tempfile.TemporaryDirectory(prefix="ep_a2a_wait_ptx_") as tmpdir:
        ptx_dir = Path(tmpdir)
        cute.compile(
            launcher,
            *args,
            options=f"--gpu-arch sm_120a --keep-ptx --dump-dir {ptx_dir}",
        )
        ptx_files = sorted(ptx_dir.glob("*.ptx"))
        assert ptx_files, f"no PTX emitted for {launcher}"
        ptx_text = "\n".join(p.read_text() for p in ptx_files)
        for ptx_file in ptx_files:
            cubin = ptx_file.with_suffix(".cubin")
            proc = subprocess.run(
                ["ptxas", "-arch=sm_120a", "-v", str(ptx_file), "-o", str(cubin)],
                capture_output=True,
                text=True,
                check=True,
            )
            stats = proc.stderr + proc.stdout
            m_stack = re.search(r"(\d+)\s+bytes\s+stack\s+frame", stats)
            m_spill_st = re.search(r"(\d+)\s+bytes\s+spill\s+stores", stats)
            m_spill_ld = re.search(r"(\d+)\s+bytes\s+spill\s+loads", stats)
            m_regs = re.search(r"Used\s+(\d+)\s+registers", stats)
            assert m_regs is not None, f"ptxas did not report registers: {stats}"
            assert (int(m_stack.group(1)) if m_stack else 0) == 0, stats
            assert (int(m_spill_st.group(1)) if m_spill_st else 0) == 0, stats
            assert (int(m_spill_ld.group(1)) if m_spill_ld else 0) == 0, stats
            assert int(m_regs.group(1)) <= max_regs, stats
        return ptx_text


@pytest.mark.parametrize(
    ("hidden_size", "topk", "dispatch_codec", "combine_codec", "exp_dw", "exp_cw"),
    [
        (256, 6, "mxfp8", "bf16", 256, 256),
        (4096, 6, "mxfp8", "bf16", 288, 256),
        (5120, 6, "mxfp8", "bf16", 352, 320),
        (5120, 6, "mxfp8", "mxfp8", 352, 320),
        (5120, 6, "bf16", "bf16", 256, 320),
        (7168, 8, "mxfp8", "bf16", 480, 448),
        (32896, 6, "mxfp8", "mxfp8", 256, 256),
    ],
)
def test_default_wait_thread_selection(
    hidden_size: int,
    topk: int,
    dispatch_codec: str,
    combine_codec: str,
    exp_dw: int,
    exp_cw: int,
):
    lay = EpSlabLayout.build(
        world_size=4,
        max_local_tokens=128,
        hidden_size=hidden_size,
        topk=topk,
        dispatch_codec=dispatch_codec,
        combine_codec=combine_codec,
    )
    assert _default_dispatch_wait_threads(lay) == exp_dw
    assert _default_combine_wait_threads(lay) == exp_cw


@pytest.mark.parametrize("bad_threads", [-32, 0, 16, 100, 257, 1056])
def test_wait_launchers_reject_invalid_threads(bad_threads: int):
    lay = EpSlabLayout.build(
        world_size=4,
        max_local_tokens=64,
        hidden_size=5120,
        topk=6,
    )
    with pytest.raises(ValueError, match="multiple of 32"):
        _EpDispatchWaitUnpackLaunch(layout=lay, my_rank=0, threads=bad_threads)
    with pytest.raises(ValueError, match="multiple of 32"):
        _EpCombineWaitReduceLaunch(layout=lay, my_rank=0, threads=bad_threads)


def test_wait_compile_disk_key_includes_threads(monkeypatch):
    from b12x.comm.pcie import pcie_ep_a2a as mod

    recorded: dict[str, object] = {}
    with mod._EP_A2A_CACHE_LOCK:
        saved = dict(mod._EP_A2A_CACHE)
        mod._EP_A2A_CACHE.clear()
    monkeypatch.setattr(mod, "make_ptr", lambda *a, **kw: 0)
    monkeypatch.setattr(mod, "raise_if_kernel_resolution_frozen", lambda *a, **kw: None)
    monkeypatch.setattr(
        mod,
        "b12x_compile",
        lambda launcher, *a, compile_spec=None, **kw: recorded.__setitem__(
            compile_spec.kernel_id, (launcher._threads, compile_spec)
        ),
    )
    try:
        lay = EpSlabLayout.build(
            world_size=4,
            max_local_tokens=128,
            hidden_size=5120,
            topk=6,
            dispatch_codec="mxfp8",
            combine_codec="mxfp8",
        )
        mod._get_compiled_dispatch_wait(
            layout=lay, my_rank=0, device=torch.device("cpu")
        )
        mod._get_compiled_combine_wait(
            layout=lay, my_rank=0, has_addend=True, device=torch.device("cpu")
        )
        dw_threads, dw_spec = recorded["comm.pcie_ep_dispatch_wait"]
        cw_threads, cw_spec = recorded["comm.pcie_ep_combine_wait"]
        assert dw_threads == 352
        assert cw_threads == 320
        assert dw_spec.version == 7
        assert cw_spec.version == 8
        assert any(f.value == 352 for f in dw_spec.fields)
        assert any(f.value == 320 for f in cw_spec.fields)
    finally:
        with mod._EP_A2A_CACHE_LOCK:
            mod._EP_A2A_CACHE.clear()
            mod._EP_A2A_CACHE.update(saved)


@pytest.mark.skipif(shutil.which("ptxas") is None, reason="ptxas not available")
@pytest.mark.parametrize(
    ("world_size", "hidden_size", "topk"),
    [(2, 5120, 6), (4, 5120, 6), (8, 5120, 6), (4, 7168, 8)],
)
def test_wait_kernels_default_threads_ptx_barrier_free_and_zero_spill(
    world_size: int, hidden_size: int, topk: int
):
    import cuda.bindings.driver as cuda
    import cutlass.cute as cute
    from cutlass.cutlass_dsl import BFloat16, Float32, Int32, Uint8, Uint32

    from b12x._lib.utils.pointers import make_ptr

    p_u8 = make_ptr(Uint8, 0, cute.AddressSpace.gmem, assumed_align=16)
    p_u8_256 = make_ptr(Uint8, 0, cute.AddressSpace.gmem, assumed_align=256)
    p_bf16 = make_ptr(BFloat16, 0, cute.AddressSpace.gmem, assumed_align=16)
    p_i32 = make_ptr(Int32, 0, cute.AddressSpace.gmem, assumed_align=16)
    p_i32_4 = make_ptr(Int32, 0, cute.AddressSpace.gmem, assumed_align=4)
    p_f32 = make_ptr(Float32, 0, cute.AddressSpace.gmem, assumed_align=16)
    p_u32 = make_ptr(Uint32, 0, cute.AddressSpace.gmem, assumed_align=16)
    stream = cuda.CUstream(0)

    for c_codec in ("bf16", "mxfp8"):
        lay = EpSlabLayout.build(
            world_size=world_size,
            max_local_tokens=256,
            hidden_size=hidden_size,
            topk=topk,
            dispatch_codec="mxfp8",
            combine_codec=c_codec,
        )
        dw_threads = _default_dispatch_wait_threads(lay)
        cw_threads = _default_combine_wait_threads(lay)
        if c_codec == "bf16":
            ptx_dw = _compile_sm120a_ptx(
                _EpDispatchWaitUnpackLaunch(layout=lay, my_rank=0, threads=dw_threads),
                p_u8_256,
                p_i32_4,
                p_u8,
                p_u8,
                p_i32,
                p_f32,
                p_i32,
                p_i32,
                p_i32_4,
                p_i32_4,
                p_u32,
                p_u32,
                Int32(world_size * 256),
                Int32(128),
                stream,
            )
            assert "ld.relaxed.sys.global.v4.u32" in ptx_dw
            assert "ld.relaxed.sys.global.u32" in ptx_dw
            assert "ld.global.v4.u32" not in ptx_dw

        ptx_cw = _compile_sm120a_ptx(
            _EpCombineWaitReduceLaunch(
                layout=lay, my_rank=0, has_addend=True, threads=cw_threads
            ),
            p_u8_256,
            p_bf16,
            p_bf16,
            p_bf16,
            p_i32_4,
            p_i32,
            p_u32,
            p_u32,
            Int32(256),
            Int32(world_size * 256),
            Int32(128),
            stream,
        )
        # Only the initial epoch/flag barrier and final arrival barrier remain.
        assert len(re.findall(r"\bbar\.sync\b", ptx_cw)) == 2
        if c_codec == "mxfp8":
            full_mask_shfls = re.findall(
                r"\bshfl\.sync\.idx\.b32\b[^\n]+,\s*31,\s*(?:-1|0xffffffff);", ptx_cw
            )
            assert len(full_mask_shfls) >= world_size


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("world_size", [2, 4, 8])
@pytest.mark.parametrize(
    ("dispatch_codec", "combine_codec", "has_addend"),
    [
        ("mxfp8", "bf16", True),
        ("mxfp8", "mxfp8", True),
        ("mxfp8", "mxfp8", False),
        ("bf16", "bf16", False),
    ],
)
def test_wait_kernels_default_threads_bit_exact_vs_256(
    world_size: int,
    dispatch_codec: str,
    combine_codec: str,
    has_addend: bool,
):
    import cuda.bindings.driver as cuda
    import cutlass.cute as cute
    from cutlass.cutlass_dsl import BFloat16, Float32, Int32, Uint8, Uint32

    from b12x._lib.utils.pointers import make_ptr

    hidden_size = 5120
    topk = 6
    m_cap = 99
    m_live = 73
    max_ep = world_size * m_cap
    lay = EpSlabLayout.build(
        world_size=world_size,
        max_local_tokens=m_cap,
        hidden_size=hidden_size,
        topk=topk,
        dispatch_codec=dispatch_codec,
        combine_codec=combine_codec,
    )
    gen = torch.Generator(device="cuda").manual_seed(42 + world_size)
    slab = torch.randint(
        0, 256, (lay.total_slab_bytes,), dtype=torch.uint8, device="cuda", generator=gen
    )
    b_base = lay.bank_stride_bytes  # gen == 1 -> bank 1
    meta_off = lay.dispatch_values_bytes + lay.dispatch_scales_bytes
    for r in range(world_size):
        r_base = (
            b_base + lay.dispatch_recv_offset + r * m_cap * lay.dispatch_record_bytes
        )
        rec = slab[r_base : r_base + m_cap * lay.dispatch_record_bytes].view(
            m_cap, lay.dispatch_record_bytes
        )
        ids = torch.randint(
            -4, 64, (m_cap, topk), dtype=torch.int16, device="cuda", generator=gen
        )
        ids[0, 0] = -1
        ids[1, topk - 1] = -32768
        wt = torch.randn(
            (m_cap, topk), dtype=torch.float16, device="cuda", generator=gen
        )
        packed = ids.view(torch.uint16).to(torch.int32) | (
            wt.view(torch.uint16).to(torch.int32) << 16
        )
        rec[:, meta_off : meta_off + topk * 4].copy_(
            packed.view(torch.uint8).view(m_cap, topk * 4)
        )
    c_base = b_base + lay.combine_recv_offset
    c_view = slab[c_base : c_base + world_size * m_cap * lay.combine_record_bytes].view(
        world_size * m_cap, lay.combine_record_bytes
    )
    if combine_codec == "bf16":
        cv = torch.randn(
            (world_size * m_cap, hidden_size),
            dtype=torch.bfloat16,
            device="cuda",
            generator=gen,
        )
        cv[::7, ::11] = -0.0
        c_view[:, : lay.combine_values_bytes].copy_(
            cv.view(torch.uint8).view(world_size * m_cap, lay.combine_values_bytes)
        )
    else:
        q = torch.randint(
            0,
            126,
            (world_size * m_cap, hidden_size),
            dtype=torch.uint8,
            device="cuda",
            generator=gen,
        )
        sgn = (
            torch.randint(
                0,
                2,
                (world_size * m_cap, hidden_size),
                dtype=torch.uint8,
                device="cuda",
                generator=gen,
            )
            << 7
        )
        sc = torch.randint(
            120,
            132,
            (world_size * m_cap, hidden_size // 32),
            dtype=torch.uint8,
            device="cuda",
            generator=gen,
        )
        c_view[:, :hidden_size].copy_(q | sgn)
        c_view[:, hidden_size : hidden_size + hidden_size // 32].copy_(sc)

    packed_flag = (1 << 32) | (m_live + 1)
    for off in (lay.dispatch_flags_offset, lay.combine_flags_offset):
        slab[b_base + off : b_base + off + world_size * 8].view(torch.int64).fill_(
            packed_flag
        )

    ep_out = torch.randn(
        (max_ep, hidden_size), dtype=torch.bfloat16, device="cuda", generator=gen
    )
    ep_out[::5, ::9] = -0.0
    addend = torch.randn(
        (m_cap, hidden_size), dtype=torch.bfloat16, device="cuda", generator=gen
    )
    addend[::3, ::13] = -0.0
    local_cnt = torch.tensor([m_live], dtype=torch.int32, device="cuda")
    slots = torch.randint(
        -1,
        m_live + 2,
        (m_cap, world_size),
        dtype=torch.int32,
        device="cuda",
        generator=gen,
    )
    slots[:, 0] = -1
    slots[0, 1] = -1
    slots[1, 1] = m_live

    def _run(dw_threads: int, cw_threads: int) -> dict[str, torch.Tensor]:
        ep_vals = torch.full(
            (max_ep, lay.dispatch_values_bytes), 0xA5, dtype=torch.uint8, device="cuda"
        )
        ep_scales = torch.full(
            (max_ep, hidden_size // 32), 0xA5, dtype=torch.uint8, device="cuda"
        )
        ep_ids = torch.full((max_ep, topk), -999, dtype=torch.int32, device="cuda")
        ep_w = torch.full((max_ep, topk), -999.0, dtype=torch.float32, device="cuda")
        recv_counts = torch.zeros((world_size,), dtype=torch.int32, device="cuda")
        recv_offsets = torch.zeros((world_size,), dtype=torch.int32, device="cuda")
        ep_valid = torch.zeros((1,), dtype=torch.int32, device="cuda")
        ep_overflow = torch.zeros((1,), dtype=torch.int32, device="cuda")
        out = torch.full(
            (m_cap, hidden_size), float("nan"), dtype=torch.bfloat16, device="cuda"
        )
        epoch_state = torch.tensor([1, 1, 1, 1], dtype=torch.uint32, device="cuda")
        arrived = torch.zeros((4 * lay.num_banks,), dtype=torch.uint32, device="cuda")
        stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
        grid = Int32(19)  # Forces multiple 2-row ILP pairs plus a 1-row odd tail.
        dw = cute.compile(
            _EpDispatchWaitUnpackLaunch(layout=lay, my_rank=0, threads=dw_threads),
            make_ptr(Uint8, slab.data_ptr(), cute.AddressSpace.gmem, assumed_align=256),
            make_ptr(
                Int32, local_cnt.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
            ),
            make_ptr(
                Uint8, ep_vals.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
            ),
            make_ptr(
                Uint8, ep_scales.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
            ),
            make_ptr(
                Int32, ep_ids.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
            ),
            make_ptr(
                Float32, ep_w.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
            ),
            make_ptr(
                Int32, recv_counts.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
            ),
            make_ptr(
                Int32, recv_offsets.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
            ),
            make_ptr(
                Int32, ep_valid.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
            ),
            make_ptr(
                Int32, ep_overflow.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
            ),
            make_ptr(
                Uint32, epoch_state.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
            ),
            make_ptr(
                Uint32, arrived.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
            ),
            Int32(max_ep - 11),
            grid,
            stream,
        )
        dw(
            make_ptr(Uint8, slab.data_ptr(), cute.AddressSpace.gmem, assumed_align=256),
            make_ptr(
                Int32, local_cnt.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
            ),
            make_ptr(
                Uint8, ep_vals.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
            ),
            make_ptr(
                Uint8, ep_scales.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
            ),
            make_ptr(
                Int32, ep_ids.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
            ),
            make_ptr(
                Float32, ep_w.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
            ),
            make_ptr(
                Int32, recv_counts.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
            ),
            make_ptr(
                Int32, recv_offsets.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
            ),
            make_ptr(
                Int32, ep_valid.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
            ),
            make_ptr(
                Int32, ep_overflow.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
            ),
            make_ptr(
                Uint32, epoch_state.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
            ),
            make_ptr(
                Uint32, arrived.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
            ),
            Int32(max_ep - 11),
            grid,
            stream,
        )
        cw = cute.compile(
            _EpCombineWaitReduceLaunch(
                layout=lay, my_rank=0, has_addend=has_addend, threads=cw_threads
            ),
            make_ptr(Uint8, slab.data_ptr(), cute.AddressSpace.gmem, assumed_align=256),
            make_ptr(
                BFloat16, ep_out.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
            ),
            make_ptr(
                BFloat16, addend.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
            ),
            make_ptr(
                BFloat16, out.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
            ),
            make_ptr(
                Int32, local_cnt.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
            ),
            make_ptr(Int32, slots.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(
                Uint32, epoch_state.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
            ),
            make_ptr(
                Uint32, arrived.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
            ),
            Int32(m_cap),
            Int32(m_live - 7),
            grid,
            stream,
        )
        cw(
            make_ptr(Uint8, slab.data_ptr(), cute.AddressSpace.gmem, assumed_align=256),
            make_ptr(
                BFloat16, ep_out.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
            ),
            make_ptr(
                BFloat16, addend.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
            ),
            make_ptr(
                BFloat16, out.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
            ),
            make_ptr(
                Int32, local_cnt.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
            ),
            make_ptr(Int32, slots.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(
                Uint32, epoch_state.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
            ),
            make_ptr(
                Uint32, arrived.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
            ),
            Int32(m_cap),
            Int32(m_live - 7),
            grid,
            stream,
        )
        torch.cuda.synchronize()
        return {
            "ep_vals": ep_vals,
            "ep_scales": ep_scales,
            "ep_ids": ep_ids,
            "ep_w_bits": ep_w.view(torch.int32),
            "recv_counts": recv_counts,
            "recv_offsets": recv_offsets,
            "ep_valid": ep_valid,
            "ep_overflow": ep_overflow,
            "out_bits": out.view(torch.uint16),
            "epoch_state": epoch_state.view(torch.int32),
        }

    ref = _run(256, 256)
    got = _run(_default_dispatch_wait_threads(lay), _default_combine_wait_threads(lay))
    for key in ref:
        assert torch.equal(ref[key], got[key]), f"mismatch on {key}"
    # Inactive combine padding rows must be exact +0.0.
    assert (got["out_bits"][m_live:] == 0).all()
