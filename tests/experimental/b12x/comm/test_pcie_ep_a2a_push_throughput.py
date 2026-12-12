"""Tests for warp-aligned PCIe EP A2A push-kernel thread sizing, PTX, and parity."""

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
    _EpCombinePushLaunch,
    _EpDispatchPushLaunch,
    _default_combine_push_threads,
    _default_dispatch_push_threads,
)


def _compile_sm120a_ptx(launcher, *args, max_regs: int = 128) -> str:
    import cutlass.cute as cute

    with tempfile.TemporaryDirectory(prefix="ep_a2a_push_ptx_") as tmpdir:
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
    ("hidden_size", "topk", "dispatch_codec", "combine_codec", "exp_dp", "exp_cp"),
    [
        (256, 6, "mxfp8", "bf16", 256, 256),
        (384, 6, "mxfp8", "mxfp8", 256, 256),
        (4096, 6, "mxfp8", "bf16", 256, 256),
        (5120, 6, "mxfp8", "bf16", 320, 320),
        (5120, 6, "mxfp8", "mxfp8", 320, 320),
        (5120, 6, "bf16", "bf16", 320, 320),
        (7168, 8, "mxfp8", "mxfp8", 448, 448),
        (8192, 6, "mxfp8", "mxfp8", 512, 512),
        (32896, 6, "mxfp8", "mxfp8", 256, 256),
    ],
)
def test_default_push_thread_selection(
    hidden_size: int,
    topk: int,
    dispatch_codec: str,
    combine_codec: str,
    exp_dp: int,
    exp_cp: int,
):
    lay = EpSlabLayout.build(
        world_size=4,
        max_local_tokens=128,
        hidden_size=hidden_size,
        topk=topk,
        dispatch_codec=dispatch_codec,
        combine_codec=combine_codec,
    )
    assert _default_dispatch_push_threads(lay) == exp_dp
    assert _default_combine_push_threads(lay) == exp_cp


@pytest.mark.parametrize("bad_threads", [-32, 0, 16, 100, 257, 1056])
def test_push_launchers_reject_invalid_threads(bad_threads: int):
    lay = EpSlabLayout.build(
        world_size=4,
        max_local_tokens=64,
        hidden_size=5120,
        topk=6,
    )
    with pytest.raises(ValueError, match="multiple of 32"):
        _EpDispatchPushLaunch(layout=lay, my_rank=0, threads=bad_threads)
    with pytest.raises(ValueError, match="multiple of 32"):
        _EpCombinePushLaunch(layout=lay, my_rank=0, threads=bad_threads)


def test_push_compile_disk_key_includes_threads(monkeypatch):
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
        mod._get_compiled_dispatch_push(
            layout=lay, my_rank=0, device=torch.device("cpu")
        )
        mod._get_compiled_combine_push(
            layout=lay, my_rank=0, device=torch.device("cpu")
        )
        dp_threads, dp_spec = recorded["comm.pcie_ep_dispatch_push"]
        cp_threads, cp_spec = recorded["comm.pcie_ep_combine_push"]
        assert dp_threads == 320
        assert cp_threads == 320
        assert dp_spec.version == 6
        assert cp_spec.version == 7
        assert any(f.value == 320 for f in dp_spec.fields)
        assert any(f.value == 320 for f in cp_spec.fields)
    finally:
        with mod._EP_A2A_CACHE_LOCK:
            mod._EP_A2A_CACHE.clear()
            mod._EP_A2A_CACHE.update(saved)


@pytest.mark.skipif(shutil.which("ptxas") is None, reason="ptxas not available")
@pytest.mark.parametrize(
    ("world_size", "hidden_size", "topk"),
    [(2, 5120, 6), (4, 5120, 6), (8, 5120, 6), (4, 7168, 8)],
)
def test_push_kernels_default_threads_ptx_zero_spill_and_double_buffered(
    world_size: int, hidden_size: int, topk: int
):
    import cuda.bindings.driver as cuda
    import cutlass.cute as cute
    from cutlass.cutlass_dsl import BFloat16, Int32, Int64, Uint8, Uint32

    from b12x._lib.utils.pointers import make_ptr

    p_u8 = make_ptr(Uint8, 0, cute.AddressSpace.gmem, assumed_align=16)
    p_bf16 = make_ptr(BFloat16, 0, cute.AddressSpace.gmem, assumed_align=16)
    p_i32 = make_ptr(Int32, 0, cute.AddressSpace.gmem, assumed_align=16)
    p_i32_4 = make_ptr(Int32, 0, cute.AddressSpace.gmem, assumed_align=4)
    p_i64 = make_ptr(Int64, 0, cute.AddressSpace.gmem, assumed_align=16)
    p_u32 = make_ptr(Uint32, 0, cute.AddressSpace.gmem, assumed_align=16)
    stream = cuda.CUstream(0)

    for d_codec, c_codec in (("mxfp8", "mxfp8"), ("mxfp8", "bf16"), ("bf16", "bf16")):
        lay = EpSlabLayout.build(
            world_size=world_size,
            max_local_tokens=256,
            hidden_size=hidden_size,
            topk=topk,
            dispatch_codec=d_codec,
            combine_codec=c_codec,
        )
        dp_threads = _default_dispatch_push_threads(lay)
        cp_threads = _default_combine_push_threads(lay)

        ptx_dp = _compile_sm120a_ptx(
            _EpDispatchPushLaunch(layout=lay, my_rank=0, threads=dp_threads),
            p_bf16,
            p_i32_4,
            p_i32,
            p_i32,
            p_u32,
            p_u8,
            p_u8,
            p_i64,
            p_u32,
            p_u32,
            Int32(256),
            Int32(128),
            stream,
            max_regs=128,
        )
        assert "st.relaxed.sys.global.v4.u32" in ptx_dp
        assert "fence.acq_rel.sys;" in ptx_dp
        # Double-buffered staged MXFP8 dispatch needs only: epoch sync, prologue sync,
        # one per-row quantize->BAR1 sync, and final arrival sync (<= 4 bar.sync total).
        if (
            d_codec == "mxfp8"
            and 2 * (lay.dispatch_values_bytes + lay.dispatch_scales_bytes) <= 24576
        ):
            assert len(re.findall(r"\bbar\.sync\b", ptx_dp)) <= 4

        ptx_cp = _compile_sm120a_ptx(
            _EpCombinePushLaunch(layout=lay, my_rank=0, threads=cp_threads),
            p_bf16,
            p_i32,
            p_i32,
            p_i64,
            p_u32,
            p_u32,
            Int32(world_size * 256),
            Int32(128),
            stream,
            max_regs=128,
        )
        assert "st.relaxed.sys.global.v4.u32" in ptx_cp
        assert "fence.acq_rel.sys;" in ptx_cp
        if c_codec == "mxfp8" and 2 * lay.combine_record_bytes <= 24576:
            # Epoch sync + (world_size - 1) single per-row syncs + final arrival sync.
            assert len(re.findall(r"\bbar\.sync\b", ptx_cp)) <= world_size + 2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("world_size", [2, 4, 8])
@pytest.mark.parametrize(
    ("hidden_size", "dispatch_codec", "combine_codec"),
    [
        (384, "mxfp8", "mxfp8"),
        (4096, "mxfp8", "mxfp8"),
        (5120, "mxfp8", "mxfp8"),
        (5120, "mxfp8", "bf16"),
        (5120, "bf16", "bf16"),
    ],
)
def test_push_kernels_default_threads_bit_exact_vs_256(
    world_size: int,
    hidden_size: int,
    dispatch_codec: str,
    combine_codec: str,
):
    import cuda.bindings.driver as cuda
    import cutlass.cute as cute
    from cutlass.cutlass_dsl import BFloat16, Int32, Int64, Uint8, Uint32

    from b12x._lib.utils.pointers import make_ptr

    topk = 6
    m_cap = 97
    m_live = 73
    my_rank = 1 if world_size > 1 else 0
    max_ep = world_size * m_cap
    lay = EpSlabLayout.build(
        world_size=world_size,
        max_local_tokens=m_cap,
        hidden_size=hidden_size,
        topk=topk,
        dispatch_codec=dispatch_codec,
        combine_codec=combine_codec,
    )
    gen = torch.Generator(device="cuda").manual_seed(
        101 + world_size * 17 + hidden_size
    )
    x = torch.randn(
        (m_cap, hidden_size), dtype=torch.bfloat16, device="cuda", generator=gen
    )
    x[::5, ::7] = -0.0
    x[3, :32] = 0.0
    x[4, :32] = 650.0

    # Deterministic per-peer slot assignment (some rows skipped with -1).
    send_peer_slot = torch.full(
        (m_cap, world_size), -1, dtype=torch.int32, device="cuda"
    )
    send_counts = torch.zeros((world_size,), dtype=torch.int32, device="cuda")
    send_counts[my_rank] = m_live
    for p in range(world_size):
        if p == my_rank:
            continue
        slot_idx = 0
        for t in range(m_live):
            if (t + p) % 3 != 0:
                send_peer_slot[t, p] = slot_idx
                slot_idx += 1
        send_counts[p] = slot_idx
    send_route_meta = torch.randint(
        0,
        2**31 - 1,
        (world_size, m_cap, lay.route_words),
        dtype=torch.int32,
        device="cuda",
        generator=gen,
    ).to(torch.uint32)
    local_cnt = torch.tensor([m_live], dtype=torch.int32, device="cuda")

    # Combine inputs: distinct non-uniform recv_counts per peer.
    recv_counts = torch.zeros((world_size,), dtype=torch.int32, device="cuda")
    recv_offsets = torch.zeros((world_size,), dtype=torch.int32, device="cuda")
    off = 0
    for p in range(world_size):
        cnt = m_live if p == my_rank else max(0, (m_live - 5 - p * 3) % (m_cap - 2))
        recv_counts[p] = cnt
        recv_offsets[p] = off
        off += cnt
    ep_out = torch.randn(
        (max_ep, hidden_size), dtype=torch.bfloat16, device="cuda", generator=gen
    )
    ep_out[::7, ::11] = -0.0
    ep_out[2, :32] = 0.0
    ep_out[5, :32] = -512.0

    def _run(dp_threads: int, cp_threads: int) -> dict[str, torch.Tensor]:
        # Pre-fill all peer slabs and outputs with non-zero sentinel bytes so
        # scale tail padding and untouched slots are verified bit-exact.
        slabs = [
            torch.full((lay.total_slab_bytes,), 0x5A, dtype=torch.uint8, device="cuda")
            for _ in range(world_size)
        ]
        peer_slabs = torch.tensor(
            [s.data_ptr() for s in slabs], dtype=torch.int64, device="cuda"
        )
        ep_vals = torch.full(
            (max_ep, lay.dispatch_values_bytes), 0xA5, dtype=torch.uint8, device="cuda"
        )
        ep_scales = torch.full(
            (max_ep, hidden_size // 32), 0xA5, dtype=torch.uint8, device="cuda"
        )
        epoch_state = torch.tensor([1, 1, 1, 1], dtype=torch.uint32, device="cuda")
        arrived = torch.zeros((4 * lay.num_banks,), dtype=torch.uint32, device="cuda")
        stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
        grid = Int32(
            19
        )  # Forces multi-row loop iterations per CTA (double-buffer toggle).

        dp = cute.compile(
            _EpDispatchPushLaunch(layout=lay, my_rank=my_rank, threads=dp_threads),
            make_ptr(BFloat16, x.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(
                Int32, local_cnt.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
            ),
            make_ptr(
                Int32, send_counts.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
            ),
            make_ptr(
                Int32,
                send_peer_slot.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=16,
            ),
            make_ptr(
                Uint32,
                send_route_meta.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=16,
            ),
            make_ptr(
                Uint8, ep_vals.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
            ),
            make_ptr(
                Uint8, ep_scales.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
            ),
            make_ptr(
                Int64, peer_slabs.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
            ),
            make_ptr(
                Uint32, epoch_state.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
            ),
            make_ptr(
                Uint32, arrived.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
            ),
            Int32(m_cap),
            grid,
            stream,
        )
        dp(
            make_ptr(BFloat16, x.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(
                Int32, local_cnt.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
            ),
            make_ptr(
                Int32, send_counts.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
            ),
            make_ptr(
                Int32,
                send_peer_slot.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=16,
            ),
            make_ptr(
                Uint32,
                send_route_meta.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=16,
            ),
            make_ptr(
                Uint8, ep_vals.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
            ),
            make_ptr(
                Uint8, ep_scales.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
            ),
            make_ptr(
                Int64, peer_slabs.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
            ),
            make_ptr(
                Uint32, epoch_state.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
            ),
            make_ptr(
                Uint32, arrived.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
            ),
            Int32(m_cap),
            grid,
            stream,
        )

        cp = cute.compile(
            _EpCombinePushLaunch(layout=lay, my_rank=my_rank, threads=cp_threads),
            make_ptr(
                BFloat16, ep_out.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
            ),
            make_ptr(
                Int32, recv_counts.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
            ),
            make_ptr(
                Int32, recv_offsets.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
            ),
            make_ptr(
                Int64, peer_slabs.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
            ),
            make_ptr(
                Uint32, epoch_state.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
            ),
            make_ptr(
                Uint32, arrived.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
            ),
            Int32(max_ep),
            grid,
            stream,
        )
        cp(
            make_ptr(
                BFloat16, ep_out.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
            ),
            make_ptr(
                Int32, recv_counts.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
            ),
            make_ptr(
                Int32, recv_offsets.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
            ),
            make_ptr(
                Int64, peer_slabs.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
            ),
            make_ptr(
                Uint32, epoch_state.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
            ),
            make_ptr(
                Uint32, arrived.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
            ),
            Int32(max_ep),
            grid,
            stream,
        )
        torch.cuda.synchronize()
        out = {
            "ep_vals": ep_vals,
            "ep_scales": ep_scales,
            "epoch_state": epoch_state.view(torch.int32),
        }
        for p in range(world_size):
            out[f"slab_{p}"] = slabs[p]
        return out

    ref = _run(256, 256)
    got = _run(_default_dispatch_push_threads(lay), _default_combine_push_threads(lay))
    for key in ref:
        assert torch.equal(ref[key], got[key]), f"mismatch on {key}"
    # Verify scale tail padding bytes (when hidden_size // 32 is not 16B-aligned, e.g. H=384)
    # are zeroed rather than retaining sentinel 0x5A bytes.
    if dispatch_codec == "mxfp8" and lay.dispatch_scales_bytes > hidden_size // 32:
        b_off = (
            lay.bank_stride_bytes
            + lay.dispatch_recv_offset
            + my_rank * m_cap * lay.dispatch_record_bytes
        )
        for p in range(world_size):
            if p == my_rank or int(send_counts[p].item()) == 0:
                continue
            rec0 = got[f"slab_{p}"][b_off : b_off + lay.dispatch_record_bytes]
            pad = rec0[
                hidden_size + hidden_size // 32 : hidden_size
                + lay.dispatch_scales_bytes
            ]
            assert (pad == 0).all(), (
                f"unzeroed dispatch scale padding on peer {p}: {pad}"
            )
    if combine_codec == "mxfp8" and lay.combine_scales_bytes > hidden_size // 32:
        b_off = (
            lay.bank_stride_bytes
            + lay.combine_recv_offset
            + my_rank * m_cap * lay.combine_record_bytes
        )
        for p in range(world_size):
            if p == my_rank or int(recv_counts[p].item()) == 0:
                continue
            rec0 = got[f"slab_{p}"][b_off : b_off + lay.combine_record_bytes]
            pad = rec0[
                hidden_size + hidden_size // 32 : hidden_size + lay.combine_scales_bytes
            ]
            assert (pad == 0).all(), (
                f"unzeroed combine scale padding on peer {p}: {pad}"
            )
