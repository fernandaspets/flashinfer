"""PTX and CUDA-graph regression tests for uniform CTA n_live broadcast and coalesced tail-masking.

Verifies two hardening properties in PCIeEpAllToAll CuTe kernels:
1. Uniform CTA ``n_live`` broadcast: every kernel that reads ``live_local[0]``
   (route_plan, dispatch_push, dispatch_wait, combine_wait) performs a single
   predicated thread load (``tid == 0`` or ``tid == my_rank``) and broadcasts
   the clamped count through shared memory before ``bar.sync``, eliminating any
   possibility of intra-CTA barrier divergence on the main loop.
2. Coalesced 256-thread tail-masking in ``_EpDispatchWaitUnpackLaunch``: every
   tail row ``[ep_valid_tokens .. max_ep_tokens)`` is masked to ``ids=-1`` and
   ``weights=0.0`` across arbitrary ``ep_valid_tokens`` (including 0, odd, and
   exact-full boundary) under CUDA Graph replay with changing live counts.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import cuda.bindings.driver as cuda
import cutlass.cute as cute
import pytest
import torch
from cutlass.cutlass_dsl import BFloat16, Float32, Int32, Int64, Uint8, Uint32

from b12x._lib.utils.pointers import make_ptr
from b12x.comm.pcie._ep_a2a_cute import (
    EpSlabLayout,
    _EpCombineWaitReduceLaunch,
    _EpDispatchPushLaunch,
    _EpDispatchWaitUnpackLaunch,
    _EpRoutePlanLaunch,
)
from b12x.comm.pcie.pcie_ep_a2a import (
    _DEFAULT_PUSH_CTAS,
    _DEFAULT_WAIT_CTAS,
    _get_compiled_combine_push,
    _get_compiled_combine_wait,
    _get_compiled_dispatch_push,
    _get_compiled_dispatch_wait,
    _get_compiled_route_plan,
    _resolve_default_ctas,
)


def _compile_sm120a_ptx(launcher, *args) -> str:
    """Compile offline to sm_120a PTX without requiring ptxas."""
    with tempfile.TemporaryDirectory(prefix="ep_a2a_nlive_ptx_") as tmpdir:
        ptx_dir = Path(tmpdir)
        cute.compile(
            launcher,
            *args,
            options=f"--gpu-arch sm_120a --keep-ptx --dump-dir {ptx_dir}",
        )
        ptx_files = sorted(ptx_dir.glob("*.ptx"))
        assert ptx_files, f"no PTX emitted for {launcher}"
        return "\n".join(p.read_text() for p in ptx_files)


def _assert_ptxas_zero_spills(launcher, *args, max_regs: int = 128) -> None:
    ptxas = shutil.which("ptxas")
    assert ptxas is not None, "ptxas must be available on PATH"
    with tempfile.TemporaryDirectory(prefix="ep_a2a_nlive_ptxas_") as tmpdir:
        ptx_dir = Path(tmpdir)
        cute.compile(
            launcher,
            *args,
            options=f"--gpu-arch sm_120a --keep-ptx --dump-dir {ptx_dir}",
        )
        ptx_files = sorted(ptx_dir.glob("*.ptx"))
        assert ptx_files, f"no PTX emitted for {launcher}"
        for ptx_file in ptx_files:
            cubin = ptx_file.with_suffix(".cubin")
            proc = subprocess.run(
                [ptxas, "-arch=sm_120a", "-v", str(ptx_file), "-o", str(cubin)],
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


def _assert_single_thread_live_local_smem_broadcast(
    ptx_text: str, *, live_param_idx: int, expected_tid: int
) -> None:
    """Assert live_local[0] is loaded once under a single-thread tid guard and stored to SMEM."""
    m = re.search(
        rf"ld\.param\.b64\s+(%rd\d+),\s+\[[^\]]+_param_{live_param_idx}\];", ptx_text
    )
    assert m is not None, f"could not locate param_{live_param_idx} in PTX"
    ptr_reg = m.group(1)

    lines = ptx_text.splitlines()
    uses = [
        i
        for i, line in enumerate(lines)
        if re.search(rf"ld\.global\.[^\[]*\[{re.escape(ptr_reg)}\]", line)
    ]
    assert len(uses) == 1, (
        f"expected exactly 1 global load of live_local ({ptr_reg}), found {len(uses)}"
    )
    load_idx = uses[0]

    # Preceding instructions must guard this load with tid == expected_tid.
    pre_window = "\n".join(lines[max(0, load_idx - 4) : load_idx])
    assert re.search(
        rf"setp\.ne\.b32\s+%p\d+,\s+%r\d+,\s+{expected_tid};", pre_window
    ), f"expected tid == {expected_tid} guard before live_local load:\n{pre_window}"

    # Following instructions must clamp and store into shared memory before bar.sync 0.
    post_window = "\n".join(lines[load_idx : min(len(lines), load_idx + 60)])
    st_match = re.search(r"st\.shared\.b32\s+\[[^\]]+\],", post_window)
    bar_match = re.search(r"bar\.sync\s+0;", post_window)
    assert st_match is not None, (
        f"missing st.shared broadcast after live_local load:\n{post_window}"
    )
    assert bar_match is not None, (
        f"missing bar.sync 0 after live_local broadcast:\n{post_window}"
    )
    assert st_match.start() < bar_match.start(), "st.shared must precede bar.sync 0"


def test_ep_a2a_uniform_nlive_broadcast_ptx():
    """All four live_local-reading EP A2A kernels broadcast clamped n_live via SMEM."""
    p_u8 = make_ptr(Uint8, 0, cute.AddressSpace.gmem, assumed_align=16)
    p_u8_256 = make_ptr(Uint8, 0, cute.AddressSpace.gmem, assumed_align=256)
    p_bf16 = make_ptr(BFloat16, 0, cute.AddressSpace.gmem, assumed_align=16)
    p_i32 = make_ptr(Int32, 0, cute.AddressSpace.gmem, assumed_align=16)
    p_i32_4 = make_ptr(Int32, 0, cute.AddressSpace.gmem, assumed_align=4)
    p_i64 = make_ptr(Int64, 0, cute.AddressSpace.gmem, assumed_align=16)
    p_f32 = make_ptr(Float32, 0, cute.AddressSpace.gmem, assumed_align=16)
    p_u32 = make_ptr(Uint32, 0, cute.AddressSpace.gmem, assumed_align=16)
    stream = cuda.CUstream(0)

    rank = 2
    for d_codec, c_codec in (("mxfp8", "bf16"), ("mxfp8", "mxfp8")):
        lay = EpSlabLayout.build(
            world_size=4,
            max_local_tokens=448,
            hidden_size=5120,
            topk=3,
            dispatch_codec=d_codec,
            combine_codec=c_codec,
        )
        ptx_route = _compile_sm120a_ptx(
            _EpRoutePlanLaunch(
                world_size=4, my_rank=rank, local_experts=8, topk=3, interleaved=True
            ),
            p_i32_4,
            p_f32,
            p_i32_4,
            p_i32,
            p_i32,
            p_i32,
            p_f32,
            p_u32,
            Int32(448),
            stream,
        )
        _assert_single_thread_live_local_smem_broadcast(
            ptx_route, live_param_idx=2, expected_tid=0
        )

        ptx_dp = _compile_sm120a_ptx(
            _EpDispatchPushLaunch(layout=lay, my_rank=rank),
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
            Int32(448),
            Int32(128),
            stream,
        )
        _assert_single_thread_live_local_smem_broadcast(
            ptx_dp, live_param_idx=1, expected_tid=0
        )

        ptx_dw = _compile_sm120a_ptx(
            _EpDispatchWaitUnpackLaunch(layout=lay, my_rank=rank),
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
            Int32(1792),
            Int32(128),
            stream,
        )
        _assert_single_thread_live_local_smem_broadcast(
            ptx_dw, live_param_idx=1, expected_tid=rank
        )
        assert "ld.relaxed.sys.global.v4.u32" in ptx_dw
        assert "ld.global.v4.u32" not in ptx_dw

        ptx_cw = _compile_sm120a_ptx(
            _EpCombineWaitReduceLaunch(layout=lay, my_rank=rank, has_addend=True),
            p_u8_256,
            p_bf16,
            p_bf16,
            p_bf16,
            p_i32_4,
            p_i32,
            p_u32,
            p_u32,
            Int32(448),
            Int32(1792),
            Int32(128),
            stream,
        )
        _assert_single_thread_live_local_smem_broadcast(
            ptx_cw, live_param_idx=4, expected_tid=rank
        )
        assert "ld.relaxed.sys.global.v4.u32" in ptx_cw


@pytest.mark.skipif(shutil.which("ptxas") is None, reason="ptxas not available on PATH")
def test_ep_a2a_uniform_nlive_broadcast_ptxas_zero_spills():
    """Verify all four uniform-nlive EP A2A kernels compile with 0 B spills via ptxas -v."""
    p_u8 = make_ptr(Uint8, 0, cute.AddressSpace.gmem, assumed_align=16)
    p_u8_256 = make_ptr(Uint8, 0, cute.AddressSpace.gmem, assumed_align=256)
    p_bf16 = make_ptr(BFloat16, 0, cute.AddressSpace.gmem, assumed_align=16)
    p_i32 = make_ptr(Int32, 0, cute.AddressSpace.gmem, assumed_align=16)
    p_i32_4 = make_ptr(Int32, 0, cute.AddressSpace.gmem, assumed_align=4)
    p_i64 = make_ptr(Int64, 0, cute.AddressSpace.gmem, assumed_align=16)
    p_f32 = make_ptr(Float32, 0, cute.AddressSpace.gmem, assumed_align=16)
    p_u32 = make_ptr(Uint32, 0, cute.AddressSpace.gmem, assumed_align=16)
    stream = cuda.CUstream(0)

    rank = 2
    for d_codec, c_codec in (("mxfp8", "bf16"), ("mxfp8", "mxfp8")):
        lay = EpSlabLayout.build(
            world_size=4,
            max_local_tokens=448,
            hidden_size=5120,
            topk=3,
            dispatch_codec=d_codec,
            combine_codec=c_codec,
        )
        _assert_ptxas_zero_spills(
            _EpRoutePlanLaunch(
                world_size=4, my_rank=rank, local_experts=8, topk=3, interleaved=True
            ),
            p_i32_4,
            p_f32,
            p_i32_4,
            p_i32,
            p_i32,
            p_i32,
            p_f32,
            p_u32,
            Int32(448),
            stream,
        )
        _assert_ptxas_zero_spills(
            _EpDispatchPushLaunch(layout=lay, my_rank=rank),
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
            Int32(448),
            Int32(128),
            stream,
        )
        _assert_ptxas_zero_spills(
            _EpDispatchWaitUnpackLaunch(layout=lay, my_rank=rank),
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
            Int32(1792),
            Int32(128),
            stream,
        )
        _assert_ptxas_zero_spills(
            _EpCombineWaitReduceLaunch(layout=lay, my_rank=rank, has_addend=True),
            p_u8_256,
            p_bf16,
            p_bf16,
            p_bf16,
            p_i32_4,
            p_i32,
            p_u32,
            p_u32,
            Int32(448),
            Int32(1792),
            Int32(128),
            stream,
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "max_local,max_ep,topk,local_experts,live_seq",
    [
        # Draft hetero shape: topk=3, max_ep=1792, includes 0, odd, unaligned, and max_local
        (
            448,
            1792,
            3,
            8,
            (
                [7, 7, 7, 7],
                [0, 0, 0, 0],
                [1, 0, 13, 4],
                [56, 3, 29, 0],
                [448, 448, 448, 448],
            ),
        ),
        # Target hetero shape: topk=6, max_ep=8192, includes sparse decode, zero, and wider bursts
        (
            2048,
            8192,
            6,
            24,
            (
                [2, 2, 2, 2],
                [0, 0, 0, 0],
                [24, 1, 0, 15],
                [48, 48, 48, 48],
                [7, 0, 3, 19],
            ),
        ),
    ],
)
def test_ep_a2a_coalesced_tail_masking_and_cuda_graph_replay(
    max_local: int,
    max_ep: int,
    topk: int,
    local_experts: int,
    live_seq: tuple[list[int], ...],
):
    """4-rank simulated CUDA Graph replay masks all [ep_valid .. max_ep) rows to -1 / 0.0."""
    if torch.cuda.get_device_capability()[0] < 12:
        pytest.skip("SM120 required")
    device = torch.device("cuda")
    torch.manual_seed(1234 + topk)
    hidden = 5120
    world = 4
    total_experts = world * local_experts
    lay = EpSlabLayout.build(
        world_size=world,
        max_local_tokens=max_local,
        hidden_size=hidden,
        topk=topk,
        dispatch_codec="mxfp8",
        combine_codec="mxfp8",
        num_banks=2,
    )

    slabs = [
        torch.zeros((lay.total_slab_bytes,), dtype=torch.uint8, device=device)
        for _ in range(world)
    ]
    peer_ptrs = torch.tensor(
        [s.data_ptr() for s in slabs], dtype=torch.int64, device=device
    )

    ranks = []
    for r in range(world):
        ranks.append(
            {
                "x": torch.randn(
                    (max_local, hidden), dtype=torch.bfloat16, device=device
                ),
                "ids": torch.randint(
                    0,
                    total_experts,
                    (max_local, topk),
                    dtype=torch.int32,
                    device=device,
                ),
                "ws": torch.full(
                    (max_local, topk), 1.0 / topk, dtype=torch.float32, device=device
                ),
                "live": torch.tensor(
                    [live_seq[0][r]], dtype=torch.int32, device=device
                ),
                "send_counts": torch.zeros((world,), dtype=torch.int32, device=device),
                "send_peer_slot": torch.full(
                    (max_local, world), -1, dtype=torch.int32, device=device
                ),
                "ep_vals": torch.zeros(
                    (max_ep, hidden), dtype=torch.uint8, device=device
                ),
                "ep_sc": torch.zeros(
                    (max_ep, hidden // 32), dtype=torch.uint8, device=device
                ),
                "ep_ids": torch.full(
                    (max_ep, topk), 5, dtype=torch.int32, device=device
                ),
                "ep_ws": torch.full(
                    (max_ep, topk), 0.25, dtype=torch.float32, device=device
                ),
                "rmeta": torch.zeros(
                    (world, max_local, lay.route_words),
                    dtype=torch.uint32,
                    device=device,
                ),
                "recv_counts": torch.zeros((world,), dtype=torch.int32, device=device),
                "recv_offsets": torch.zeros((world,), dtype=torch.int32, device=device),
                "ep_valid": torch.zeros((1,), dtype=torch.int32, device=device),
                "ep_overflow": torch.zeros((1,), dtype=torch.int32, device=device),
                "ep_out": torch.randn(
                    (max_ep, hidden), dtype=torch.bfloat16, device=device
                ),
                "out": torch.zeros(
                    (max_local, hidden), dtype=torch.bfloat16, device=device
                ),
                "epoch": torch.ones((4,), dtype=torch.uint32, device=device),
                "arrived": torch.zeros(
                    (4 * lay.num_banks,), dtype=torch.uint32, device=device
                ),
                "c_route": _get_compiled_route_plan(
                    world_size=world,
                    my_rank=r,
                    local_experts=local_experts,
                    topk=topk,
                    interleaved=True,
                    device=device,
                ),
                "c_dpush": _get_compiled_dispatch_push(
                    layout=lay, my_rank=r, device=device
                ),
                "c_dwait": _get_compiled_dispatch_wait(
                    layout=lay, my_rank=r, device=device
                ),
                "c_cpush": _get_compiled_combine_push(
                    layout=lay, my_rank=r, device=device
                ),
                "c_cwait": _get_compiled_combine_wait(
                    layout=lay, my_rank=r, has_addend=False, device=device
                ),
            }
        )

    push_cap = _resolve_default_ctas(device, None, _DEFAULT_PUSH_CTAS)
    wait_cap = _resolve_default_ctas(device, None, _DEFAULT_WAIT_CTAS)
    push_grid = min(push_cap, max(16, max_local))
    wait_grid = min(wait_cap, max(16, max_ep))
    comb_wait_grid = min(wait_cap, max(16, max_local))

    def run_step(cu_s: cuda.CUstream) -> None:
        for r in range(world):
            st = ranks[r]
            # Poison ep_ids / ep_ws every replay to catch any unmasked tail element.
            st["ep_ids"].fill_(7)
            st["ep_ws"].fill_(0.5)
            st["c_route"](
                make_ptr(
                    Int32, st["ids"].data_ptr(), cute.AddressSpace.gmem, assumed_align=4
                ),
                make_ptr(
                    Float32,
                    st["ws"].data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=4,
                ),
                make_ptr(
                    Int32,
                    st["live"].data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=4,
                ),
                make_ptr(
                    Int32,
                    st["send_counts"].data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    Int32,
                    st["send_peer_slot"].data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    Int32,
                    st["ep_ids"].data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    Float32,
                    st["ep_ws"].data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    Uint32,
                    st["rmeta"].data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                Int32(max_local),
                cu_s,
            )
            st["c_dpush"](
                make_ptr(
                    BFloat16,
                    st["x"].data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    Int32,
                    st["live"].data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=4,
                ),
                make_ptr(
                    Int32,
                    st["send_counts"].data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    Int32,
                    st["send_peer_slot"].data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    Uint32,
                    st["rmeta"].data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    Uint8,
                    st["ep_vals"].data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    Uint8,
                    st["ep_sc"].data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    Int64,
                    peer_ptrs.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    Uint32,
                    st["epoch"].data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    Uint32,
                    st["arrived"].data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                Int32(max_local),
                Int32(push_grid),
                cu_s,
            )
        for r in range(world):
            st = ranks[r]
            st["c_dwait"](
                make_ptr(
                    Uint8,
                    slabs[r].data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=256,
                ),
                make_ptr(
                    Int32,
                    st["send_counts"][r : r + 1].data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=4,
                ),
                make_ptr(
                    Uint8,
                    st["ep_vals"].data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    Uint8,
                    st["ep_sc"].data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    Int32,
                    st["ep_ids"].data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    Float32,
                    st["ep_ws"].data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    Int32,
                    st["recv_counts"].data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    Int32,
                    st["recv_offsets"].data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    Int32,
                    st["ep_valid"].data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=4,
                ),
                make_ptr(
                    Int32,
                    st["ep_overflow"].data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=4,
                ),
                make_ptr(
                    Uint32,
                    st["epoch"].data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    Uint32,
                    st["arrived"].data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                Int32(max_ep),
                Int32(wait_grid),
                cu_s,
            )
            st["c_cpush"](
                make_ptr(
                    BFloat16,
                    st["ep_out"].data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    Int32,
                    st["recv_counts"].data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    Int32,
                    st["recv_offsets"].data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    Int64,
                    peer_ptrs.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    Uint32,
                    st["epoch"].data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    Uint32,
                    st["arrived"].data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                Int32(max_ep),
                Int32(push_grid),
                cu_s,
            )
        for r in range(world):
            st = ranks[r]
            st["c_cwait"](
                make_ptr(
                    Uint8,
                    slabs[r].data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=256,
                ),
                make_ptr(
                    BFloat16,
                    st["ep_out"].data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    BFloat16,
                    st["out"].data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    BFloat16,
                    st["out"].data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    Int32,
                    st["live"].data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=4,
                ),
                make_ptr(
                    Int32,
                    st["send_peer_slot"].data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    Uint32,
                    st["epoch"].data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    Uint32,
                    st["arrived"].data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                Int32(max_local),
                Int32(max_ep),
                Int32(comb_wait_grid),
                cu_s,
            )

    stream = torch.cuda.Stream(device=device)
    cu_s = cuda.CUstream(stream.cuda_stream)
    # Warmup outside capture
    with torch.cuda.stream(stream):
        run_step(cu_s)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        run_step(cu_s)
    torch.cuda.synchronize()

    for lives in live_seq:
        for r in range(world):
            ranks[r]["live"].fill_(lives[r])
        graph.replay()
        torch.cuda.synchronize()

        for r in range(world):
            st = ranks[r]
            rc = st["recv_counts"].cpu().tolist()
            ev = int(st["ep_valid"].item())
            assert rc[r] == lives[r]
            assert ev == sum(rc)
            assert int(st["ep_overflow"].item()) == 0
            assert 0 <= ev <= max_ep
            # Verify every tail row is cleanly masked to (-1, 0.0)
            if ev < max_ep:
                tail_ids = st["ep_ids"][ev:]
                tail_ws = st["ep_ws"][ev:]
                assert torch.all(tail_ids == -1), (
                    f"rank {r} lives={lives} unmasked tail ids at ev={ev}"
                )
                assert torch.all(tail_ws == 0.0), (
                    f"rank {r} lives={lives} unmasked tail weights at ev={ev}"
                )
            # Verify active local rows [0:lives[r]] hold only valid local expert IDs or -1
            if lives[r] > 0:
                loc_ids = st["ep_ids"][: lives[r]]
                expected_loc = torch.where(
                    (st["ids"][: lives[r]] % world) == r,
                    st["ids"][: lives[r]] // world,
                    torch.full_like(st["ids"][: lives[r]], -1),
                )
                assert torch.equal(loc_ids, expected_loc)
                # Verify combine output is finite for active local tokens
                assert torch.isfinite(st["out"][: lives[r]]).all()
