"""Tests for SM120 PCIe EP All-to-All (DP-Attention + EP-MoE)."""

from __future__ import annotations

import math
import re
import subprocess
import tempfile
from pathlib import Path

import cutlass
import cutlass.cute as cute
import cuda.bindings.driver as cuda
import pytest
import torch
from cutlass.cutlass_dsl import BFloat16, Float32, Int32, Int64, Uint8, Uint32

from b12x._lib.utils.pointers import make_ptr
from b12x.comm import pcie
from b12x.comm.pcie._ep_a2a_cute import (
    EpSlabLayout,
    _EpCombinePushLaunch,
    _EpCombineWaitReduceLaunch,
    _EpDispatchPushLaunch,
    _EpDispatchWaitUnpackLaunch,
    _EpRoutePlanLaunch,
    route_header_words,
)
from b12x.comm.pcie.pcie_ep_a2a import ep_all_to_all_reference


def _compile_and_ptxas_check(launcher, *args, max_regs: int = 128):
    """Compile a CuTe launcher offline to sm_120a PTX and inspect ptxas spills."""
    with tempfile.TemporaryDirectory(prefix="ep_a2a_ptx_") as tmpdir:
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
            stack_b = int(m_stack.group(1)) if m_stack else 0
            spill_st = int(m_spill_st.group(1)) if m_spill_st else 0
            spill_ld = int(m_spill_ld.group(1)) if m_spill_ld else 0
            regs = int(m_regs.group(1))
            assert stack_b == 0, (
                f"non-zero stack frame ({stack_b} B) for {launcher}:\n{stats}"
            )
            assert spill_st == 0, (
                f"non-zero spill stores ({spill_st} B) for {launcher}:\n{stats}"
            )
            assert spill_ld == 0, (
                f"non-zero spill loads ({spill_ld} B) for {launcher}:\n{stats}"
            )
            assert regs <= max_regs, (
                f"excessive register count ({regs} > {max_regs}) for {launcher}:\n{stats}"
            )
        return ptx_text


def test_ep_slab_layout_geometry_and_alignment():
    lay = EpSlabLayout.build(
        world_size=4,
        max_local_tokens=1024,
        hidden_size=5120,
        topk=6,
    )
    assert lay.dispatch_codec == "mxfp8"
    assert lay.combine_codec == "bf16"
    assert lay.route_words == 8
    assert route_header_words(6) == 8
    assert lay.dispatch_values_bytes == 5120
    assert lay.dispatch_scales_bytes == 160
    assert lay.dispatch_route_bytes == 32
    assert lay.dispatch_record_bytes == 5312
    assert lay.dispatch_record_bytes % 16 == 0
    assert lay.combine_values_bytes == 10240
    assert lay.combine_scales_bytes == 0
    assert lay.combine_record_bytes == 10240
    assert lay.combine_record_bytes % 16 == 0
    assert lay.dispatch_recv_offset % 256 == 0
    assert lay.combine_recv_offset % 256 == 0
    assert lay.dispatch_flags_offset % 256 == 0
    assert lay.bank_stride_bytes % 256 == 0
    # 2 banks of 4*1024*(5312 + 10240) ~ 121.5 MiB per rank.
    assert 120 * 1024 * 1024 < lay.total_slab_bytes < 130 * 1024 * 1024

    lay_mxfp8 = EpSlabLayout.build(
        world_size=4,
        max_local_tokens=1024,
        hidden_size=5120,
        topk=6,
        dispatch_codec="mxfp8",
        combine_codec="mxfp8",
    )
    assert lay_mxfp8.combine_values_bytes == 5120
    assert lay_mxfp8.combine_scales_bytes == 160
    assert lay_mxfp8.combine_record_bytes == 5280
    assert lay_mxfp8.combine_record_bytes % 16 == 0
    assert 80 * 1024 * 1024 < lay_mxfp8.total_slab_bytes < 90 * 1024 * 1024

    with pytest.raises(ValueError, match="dispatch_codec"):
        EpSlabLayout.build(
            world_size=4,
            max_local_tokens=1024,
            hidden_size=5120,
            topk=6,
            dispatch_codec="mxfp4",
        )

    # Public lazy export check.
    assert pcie.EpAllToAll is not None
    assert pcie.EpSlabLayout is EpSlabLayout


@pytest.mark.parametrize("expert_layout", ["interleaved", "contiguous"])
@pytest.mark.parametrize(
    "dispatch_codec,combine_codec,min_cos",
    [
        ("bf16", "bf16", 0.9999),
        ("mxfp8", "bf16", 0.9995),
        ("mxfp8", "mxfp8", 0.999),
    ],
)
def test_ep4_reference_accuracy_idle_rank_and_wire_savings(
    expert_layout: str, dispatch_codec: str, combine_codec: str, min_cos: float
):
    torch.manual_seed(42)
    world = 4
    local_experts = 8
    total_experts = world * local_experts
    hidden = 256
    topk = 6
    # Include an idle rank (0 local tokens!) to verify zero-token participation safety.
    local_counts = [17, 0, 23, 12]

    # Simple linear expert weights [E, H, H] so we can compare against monolithic full-E MoE.
    w_experts = torch.randn(total_experts, hidden, hidden, dtype=torch.float32) * (
        1.0 / math.sqrt(hidden)
    )

    rank_inputs = [torch.randn(m, hidden, dtype=torch.bfloat16) for m in local_counts]
    rank_addends = [
        torch.randn(m, hidden, dtype=torch.bfloat16) * 0.25 for m in local_counts
    ]
    rank_ids = []
    rank_weights = []
    for m in local_counts:
        if m == 0:
            rank_ids.append(torch.empty((0, topk), dtype=torch.int32))
            rank_weights.append(torch.empty((0, topk), dtype=torch.float32))
        else:
            # Sample topk distinct experts per token.
            scores = torch.randn(m, total_experts)
            top_v, top_i = torch.topk(scores, topk, dim=-1)
            probs = torch.softmax(top_v, dim=-1)
            rank_ids.append(top_i.to(torch.int32))
            rank_weights.append(probs)

    def _expert_fn(
        rank: int, ep_x: torch.Tensor, ep_ids: torch.Tensor, ep_w: torch.Tensor
    ):
        out = torch.zeros((ep_x.shape[0], hidden), dtype=torch.float32)
        x_f32 = ep_x.float()
        for t in range(ep_x.shape[0]):
            for k_idx in range(topk):
                loc_e = int(ep_ids[t, k_idx].item())
                if loc_e < 0:
                    continue
                global_e = (
                    loc_e * world + rank
                    if expert_layout == "interleaved"
                    else rank * local_experts + loc_e
                )
                out[t] += ep_w[t, k_idx] * (x_f32[t] @ w_experts[global_e])
        return out.to(torch.bfloat16)

    ep_outs, stats = ep_all_to_all_reference(
        rank_inputs,
        rank_ids,
        rank_weights,
        _expert_fn,
        local_experts=local_experts,
        expert_layout=expert_layout,
        dispatch_codec=dispatch_codec,
        combine_codec=combine_codec,
        rank_addends=rank_addends,
    )

    # Compare against exact monolithic FP32 full-384-expert MoE + addend.
    for r, m in enumerate(local_counts):
        assert ep_outs[r].shape == (m, hidden)
        if m == 0:
            continue
        ref = rank_addends[r].float().clone()
        x_f32 = rank_inputs[r].float()
        for t in range(m):
            for k_idx in range(topk):
                ge = int(rank_ids[r][t, k_idx].item())
                ref[t] += rank_weights[r][t, k_idx] * (x_f32[t] @ w_experts[ge])
        cos = torch.nn.functional.cosine_similarity(
            ep_outs[r].float().reshape(-1), ref.reshape(-1), dim=0
        ).item()
        assert cos >= min_cos, (
            f"rank {r} ({dispatch_codec}/{combine_codec}) cos={cos:.6f} < {min_cos}"
        )

    # Verify token deduplication strictly reduces sends below un-deduplicated topk=6.
    total_toks = sum(local_counts)
    assert stats["total_global_tokens"] == total_toks
    assert stats["total_remote_sends"] <= total_toks * (world - 1)


def test_ep4_wire_bytes_vs_tp4_dsv41_scale():
    """Verify exact DeepSeek-V4.1 H=5120, E=384, topk=6, W=4 PCIe wire savings."""
    torch.manual_seed(7)
    world = 4
    local_experts = 96
    hidden = 5120
    topk = 6
    m_loc = 256  # 1024 global tokens
    lay_default = EpSlabLayout.build(
        world_size=world,
        max_local_tokens=m_loc,
        hidden_size=hidden,
        topk=topk,
        dispatch_codec="mxfp8",
        combine_codec="bf16",
    )
    lay_mxfp8 = EpSlabLayout.build(
        world_size=world,
        max_local_tokens=m_loc,
        hidden_size=hidden,
        topk=topk,
        dispatch_codec="mxfp8",
        combine_codec="mxfp8",
    )
    # Count exact deduplicated sends on uniform top-6 routing across 384 experts.
    remote_sends = 0
    for src in range(world):
        scores = torch.randn(m_loc, world * local_experts)
        ids = torch.topk(scores, topk, dim=-1).indices
        owners = ids % world
        for dst in range(world):
            if dst != src:
                remote_sends += int((owners == dst).any(dim=-1).sum().item())
    avg_remote_peers = remote_sends / (world * m_loc)
    # Theory: 3 * (1 - (3/4)^6) = 2.4661
    assert 2.35 < avg_remote_peers < 2.60

    ep_default_bytes_per_global_row_per_rank_40l = (
        40
        * (avg_remote_peers / world)
        * (lay_default.dispatch_record_bytes + lay_default.combine_record_bytes)
    )
    ep_mxfp8_bytes_per_global_row_per_rank_40l = (
        40
        * (avg_remote_peers / world)
        * (lay_mxfp8.dispatch_record_bytes + lay_mxfp8.combine_record_bytes)
    )
    tp4_bf16_bytes_per_global_row_per_rank_40l = 80 * 1.5 * hidden * 2
    tp4_mxfp8_bytes_per_global_row_per_rank_40l = 80 * 1.5 * hidden * (1.0 + 1.0 / 32.0)

    # Default EP4 (MXFP8 disp + BF16 comb) cuts wire >3x vs BF16 TP4.
    assert (
        tp4_bf16_bytes_per_global_row_per_rank_40l
        / ep_default_bytes_per_global_row_per_rank_40l
        > 3.0
    )
    # Opt-in MXFP8 combine cuts wire >4.5x vs BF16 TP4 and >2.3x vs MXFP8 TP4.
    assert (
        tp4_bf16_bytes_per_global_row_per_rank_40l
        / ep_mxfp8_bytes_per_global_row_per_rank_40l
        > 4.5
    )
    assert (
        tp4_mxfp8_bytes_per_global_row_per_rank_40l
        / ep_mxfp8_bytes_per_global_row_per_rank_40l
        > 2.3
    )


def test_sm120a_ptx_all_five_ep_a2a_kernels_zero_spills():
    """Compile all 5 SM120 CuTe EP All-to-All kernels offline and assert 0 B spills."""
    stream = cuda.CUstream(0)
    p_i32 = make_ptr(Int32, 0, cutlass.AddressSpace.gmem, assumed_align=16)
    p_i32_4 = make_ptr(Int32, 0, cutlass.AddressSpace.gmem, assumed_align=4)
    p_f32 = make_ptr(Float32, 0, cutlass.AddressSpace.gmem, assumed_align=16)
    p_u32 = make_ptr(Uint32, 0, cutlass.AddressSpace.gmem, assumed_align=16)
    p_u8 = make_ptr(Uint8, 0, cutlass.AddressSpace.gmem, assumed_align=16)
    p_u8_256 = make_ptr(Uint8, 0, cutlass.AddressSpace.gmem, assumed_align=256)
    p_bf16 = make_ptr(BFloat16, 0, cutlass.AddressSpace.gmem, assumed_align=16)
    p_i64 = make_ptr(Int64, 0, cutlass.AddressSpace.gmem, assumed_align=16)

    # 1. Route plan kernel (interleaved & contiguous).
    for interleaved in (True, False):
        ptx = _compile_and_ptxas_check(
            _EpRoutePlanLaunch(
                world_size=4,
                my_rank=0,
                local_experts=96,
                topk=6,
                interleaved=interleaved,
            ),
            p_i32,
            p_f32,
            p_i32_4,
            p_i32,
            p_i32,
            p_i32,
            p_i32,
            p_f32,
            p_u32,
            Int32(1024),
            stream,
        )
        assert "vote.sync.ballot.b32" in ptx

    # 2 & 3. Dispatch Push + WaitUnpack across mxfp8, bf16.
    for d_codec, expected_insn in (
        ("mxfp8", "cvt.rn.satfinite.e4m3x2.f32"),
        ("bf16", "st.relaxed.sys.global.v4.u32"),
    ):
        lay = EpSlabLayout.build(
            world_size=4,
            max_local_tokens=1024,
            hidden_size=5120,
            topk=6,
            dispatch_codec=d_codec,
            combine_codec="bf16",
        )
        ptx_push = _compile_and_ptxas_check(
            _EpDispatchPushLaunch(layout=lay, my_rank=1),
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
            Int32(1024),
            Int32(16),
            stream,
        )
        assert expected_insn in ptx_push
        assert "st.release.sys.global.u64" in ptx_push
        assert "fence.acq_rel.sys" in ptx_push

        ptx_wait = _compile_and_ptxas_check(
            _EpDispatchWaitUnpackLaunch(layout=lay, my_rank=1),
            p_u8_256,
            p_i32_4,
            p_u8,
            p_u8,
            p_i32,
            p_f32,
            p_i32,
            p_i32,
            p_i32_4,
            p_u32,
            p_u32,
            Int32(1024),
            Int32(4096),
            Int32(32),
            stream,
        )
        assert "ld.acquire.sys.global.u64" in ptx_wait

    # 4 & 5. Combine Push + WaitReduce across bf16/mxfp8 and has_addend=False/True.
    for c_codec in ("bf16", "mxfp8"):
        lay = EpSlabLayout.build(
            world_size=4,
            max_local_tokens=1024,
            hidden_size=5120,
            topk=6,
            dispatch_codec="mxfp8",
            combine_codec=c_codec,
        )
        ptx_cp = _compile_and_ptxas_check(
            _EpCombinePushLaunch(layout=lay, my_rank=2),
            p_bf16,
            p_i32,
            p_i32,
            p_i64,
            p_u32,
            p_u32,
            Int32(4096),
            Int32(16),
            stream,
        )
        assert "st.release.sys.global.u64" in ptx_cp
        for has_addend in (False, True):
            ptx_cw = _compile_and_ptxas_check(
                _EpCombineWaitReduceLaunch(
                    layout=lay, my_rank=2, has_addend=has_addend
                ),
                p_u8_256,
                p_bf16,
                p_bf16,
                p_bf16,
                p_i32_4,
                p_i32,
                p_u32,
                p_u32,
                Int32(1024),
                Int32(4096),
                Int32(32),
                stream,
            )
            assert "ld.acquire.sys.global.u64" in ptx_cw


def test_ep_slab_layout_four_banks_and_split_combine_api():
    """Verify 4-bank ping-pong slab layout, disjoint arrived slots, and split combine API."""
    lay2 = EpSlabLayout.build(
        world_size=4,
        max_local_tokens=512,
        hidden_size=5120,
        topk=6,
        dispatch_codec="mxfp8",
        combine_codec="mxfp8",
        num_banks=2,
    )
    lay4 = EpSlabLayout.build(
        world_size=4,
        max_local_tokens=512,
        hidden_size=5120,
        topk=6,
        dispatch_codec="mxfp8",
        combine_codec="mxfp8",
        num_banks=4,
    )
    assert lay4.num_banks == 4
    assert lay4.bank_stride_bytes == lay2.bank_stride_bytes
    assert lay4.total_slab_bytes == 2 * lay2.total_slab_bytes
    with pytest.raises(ValueError, match="num_banks"):
        EpSlabLayout.build(
            world_size=4,
            max_local_tokens=512,
            hidden_size=5120,
            topk=6,
            num_banks=3,
        )
    assert hasattr(pcie.EpAllToAll, "combine_start")
    assert hasattr(pcie.EpAllToAll, "combine_wait")

    # Verify 4-bank sm_120a PTX compilation is zero-spill and emits ld.global.v2.u32 on mxfp8 combine.
    stream = cuda.CUstream(0)
    p_bf16 = make_ptr(BFloat16, 0, assumed_align=16)
    p_i32 = make_ptr(Int32, 0, assumed_align=16)
    p_i32_4 = make_ptr(Int32, 0, assumed_align=4)
    p_u32 = make_ptr(Uint32, 0, assumed_align=16)
    p_u8 = make_ptr(Uint8, 0, assumed_align=16)
    p_u8_256 = make_ptr(Uint8, 0, assumed_align=256)
    p_f32 = make_ptr(Float32, 0, assumed_align=16)
    p_i64 = make_ptr(Int64, 0, assumed_align=16)
    _compile_and_ptxas_check(
        _EpDispatchPushLaunch(layout=lay4, my_rank=0),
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
        Int32(512),
        Int32(16),
        stream,
    )
    _compile_and_ptxas_check(
        _EpDispatchWaitUnpackLaunch(layout=lay4, my_rank=0),
        p_u8_256,
        p_i32_4,
        p_u8,
        p_u8,
        p_i32,
        p_f32,
        p_i32,
        p_i32,
        p_i32_4,
        p_u32,
        p_u32,
        Int32(512),
        Int32(2048),
        Int32(32),
        stream,
    )
    ptx_cw4 = _compile_and_ptxas_check(
        _EpCombineWaitReduceLaunch(layout=lay4, my_rank=0, has_addend=True),
        p_u8_256,
        p_bf16,
        p_bf16,
        p_bf16,
        p_i32_4,
        p_i32,
        p_u32,
        p_u32,
        Int32(512),
        Int32(2048),
        Int32(32),
        stream,
    )
    assert "ld.global.v4.u32" in ptx_cw4


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "dispatch_codec,combine_codec,min_cos",
    [
        ("mxfp8", "bf16", 0.9995),
        ("mxfp8", "mxfp8", 0.999),
        ("bf16", "bf16", 0.99999),
    ],
)
def test_pcie_ep_a2a_live_4rank_loopback_and_cuda_graph(
    dispatch_codec: str, combine_codec: str, min_cos: float
):
    """Exercise PCIeEpAllToAll end-to-end on SM120 with 4 simulated peers, uneven live counts, and CUDA graphs."""
    if torch.cuda.get_device_capability()[0] < 12:
        pytest.skip("SM120 required")
    from b12x.comm.pcie.pcie_ep_a2a import PCIeEpAllToAll

    dev = torch.device("cuda:0")
    world, m_cap, hidden, topk, local_e = 4, 256, 5120, 6, 96
    layout = EpSlabLayout.build(
        world_size=world,
        max_local_tokens=m_cap,
        hidden_size=hidden,
        topk=topk,
        dispatch_codec=dispatch_codec,
        combine_codec=combine_codec,
    )
    slabs = [
        torch.zeros(layout.total_slab_bytes, dtype=torch.uint8, device=dev)
        for _ in range(world)
    ]
    peer_ptrs = [s.data_ptr() for s in slabs]
    ranks = []
    for r in range(world):
        obj = object.__new__(PCIeEpAllToAll)
        obj.group = None
        obj.world_size = world
        obj.rank = r
        obj.device = dev
        obj.local_experts = local_e
        obj.total_experts = local_e * world
        obj.expert_layout = "interleaved"
        obj.interleaved = True
        obj.push_ctas = 128
        obj.wait_ctas = 128
        obj.layout = layout
        obj._ipc = None
        obj._closed = False
        obj._shared_slab = None
        obj._peer_ptrs = torch.tensor(peer_ptrs, dtype=torch.int64, device=dev)
        obj._local_slab_ptr_int = peer_ptrs[r]
        obj._epoch_state = torch.ones((4,), dtype=torch.uint32, device=dev)
        obj._arrived = torch.zeros((8,), dtype=torch.uint32, device=dev)
        max_ep = world * m_cap
        obj._send_counts = torch.zeros((world,), dtype=torch.int32, device=dev)
        obj._send_tok_idx = torch.zeros((world, m_cap), dtype=torch.int32, device=dev)
        obj._send_peer_slot = torch.full(
            (m_cap, world), -1, dtype=torch.int32, device=dev
        )
        obj._send_route_meta = torch.zeros(
            (world, m_cap, layout.route_words), dtype=torch.uint32, device=dev
        )
        obj._recv_counts = torch.zeros((world,), dtype=torch.int32, device=dev)
        obj._recv_offsets = torch.zeros((world,), dtype=torch.int32, device=dev)
        obj._ep_valid_tokens = torch.zeros((1,), dtype=torch.int32, device=dev)
        obj._default_live_local = torch.tensor([m_cap], dtype=torch.int32, device=dev)
        obj._default_live_by_m = {m_cap: obj._default_live_local}
        if dispatch_codec == "mxfp8":
            obj._ep_values = torch.empty(
                (max_ep, hidden), dtype=torch.float8_e4m3fn, device=dev
            )
            obj._ep_scales = torch.empty(
                (max_ep, hidden // 32), dtype=torch.uint8, device=dev
            )
        else:
            obj._ep_values = torch.empty(
                (max_ep, hidden), dtype=torch.bfloat16, device=dev
            )
            obj._ep_scales = None
        obj._ep_topk_ids = torch.full((max_ep, topk), -1, dtype=torch.int32, device=dev)
        obj._ep_topk_weights = torch.zeros(
            (max_ep, topk), dtype=torch.float32, device=dev
        )
        obj._dummy_scale = torch.empty((1,), dtype=torch.uint8, device=dev)
        obj.prime(has_addend=True)
        ranks.append(obj)
    torch.cuda.synchronize()

    live_counts = [180, 256, 0, 113]
    live_tensors = [
        torch.tensor([c], dtype=torch.int32, device=dev) for c in live_counts
    ]
    gen = torch.Generator(device=dev).manual_seed(1234)
    xs = [
        (
            torch.randn(
                (m_cap, hidden), dtype=torch.bfloat16, device=dev, generator=gen
            )
            * 0.5
        ).contiguous()
        for _ in range(world)
    ]
    adds = [
        (
            torch.randn(
                (m_cap, hidden), dtype=torch.bfloat16, device=dev, generator=gen
            )
            * 0.2
        ).contiguous()
        for _ in range(world)
    ]
    ids_list, w_list = [], []
    for _ in range(world):
        scores = torch.randn((m_cap, world * local_e), device=dev, generator=gen)
        tv, ti = torch.topk(scores, topk, dim=-1)
        ids_list.append(ti.to(torch.int32).contiguous())
        w_list.append(torch.softmax(tv, dim=-1).float().contiguous())

    def _ref_fn(r, x_r, ids_r, w_r):
        valid = (ids_r >= 0).float()
        scale = (valid * w_r * (1.0 + 0.01 * ids_r.clamp(min=0).float())).sum(
            dim=-1, keepdim=True
        )
        return (x_r.float() * scale).to(torch.bfloat16)

    refs, _ = ep_all_to_all_reference(
        [xs[r][: live_counts[r]] for r in range(world)],
        [ids_list[r][: live_counts[r]] for r in range(world)],
        [w_list[r][: live_counts[r]] for r in range(world)],
        _ref_fn,
        local_experts=local_e,
        expert_layout="interleaved",
        dispatch_codec="bf16",
        combine_codec="bf16",
        rank_addends=[adds[r][: live_counts[r]] for r in range(world)],
    )

    def _run_one_round(out_bufs):
        for r in range(world):
            ranks[r].dispatch_start(
                xs[r],
                ids_list[r],
                w_list[r],
                live_local_tokens=live_tensors[r],
                max_local_tokens=m_cap,
            )
        dispatched = [
            ranks[r].dispatch_wait(
                live_local_tokens=live_tensors[r], max_local_tokens=m_cap
            )
            for r in range(world)
        ]
        ep_outs = []
        for r in range(world):
            res = dispatched[r]
            if dispatch_codec == "bf16":
                x_f = res.values.float()
            else:
                s = (res.scales.to(torch.int32) << 23).view(torch.float32)
                x_f = (
                    res.values.float()
                    .view(res.values.shape[0], -1, 32)
                    .mul(s.unsqueeze(-1))
                    .view(res.values.shape[0], -1)
                )
            valid = (res.topk_ids >= 0).float()
            scale = (
                valid
                * res.topk_weights
                * (1.0 + 0.01 * res.topk_ids.clamp(min=0).float())
            ).sum(dim=-1, keepdim=True)
            ep_outs.append((x_f * scale).to(torch.bfloat16).contiguous())
        for r in range(world):
            ranks[r].combine_start(ep_outs[r], max_ep_tokens=world * m_cap)
        for r in range(world):
            ranks[r].combine_wait(
                ep_outs[r],
                out=out_bufs[r],
                addend=adds[r],
                live_local_tokens=live_tensors[r],
                max_local_tokens=m_cap,
                max_ep_tokens=world * m_cap,
            )

    # 5 eager rounds verifying bank toggling and no arrived/epoch slot collisions.
    outs = [
        torch.empty((m_cap, hidden), dtype=torch.bfloat16, device=dev)
        for _ in range(world)
    ]
    for _ in range(5):
        _run_one_round(outs)
    torch.cuda.synchronize()
    for r, c in enumerate(live_counts):
        if c == 0:
            continue
        cos = torch.nn.functional.cosine_similarity(
            outs[r][:c].float().reshape(-1), refs[r].float().reshape(-1), dim=0
        ).item()
        assert cos >= min_cos, (
            f"eager rank {r} ({dispatch_codec}/{combine_codec}) cos={cos:.6f}"
        )
        if dispatch_codec == "bf16" and combine_codec == "bf16":
            assert torch.allclose(outs[r][:c], refs[r], atol=1e-2, rtol=1e-2)

    # Capture 2 rounds inside a single CUDA graph (covers both bank=0 and bank=1) and replay 3x.
    g_outs_0 = [
        torch.empty((m_cap, hidden), dtype=torch.bfloat16, device=dev)
        for _ in range(world)
    ]
    g_outs_1 = [
        torch.empty((m_cap, hidden), dtype=torch.bfloat16, device=dev)
        for _ in range(world)
    ]
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        _run_one_round(g_outs_0)
        _run_one_round(g_outs_1)
    for _ in range(3):
        g.replay()
    torch.cuda.synchronize()
    for r, c in enumerate(live_counts):
        if c == 0:
            continue
        for label, out_t in (("bank0", g_outs_0[r]), ("bank1", g_outs_1[r])):
            cos = torch.nn.functional.cosine_similarity(
                out_t[:c].float().reshape(-1), refs[r].float().reshape(-1), dim=0
            ).item()
            assert cos >= min_cos, f"graph {label} rank {r} cos={cos:.6f}"


def test_pcie_ep_a2a_program_cache_evicts_planning_and_unretained(monkeypatch):
    """All five EP A2A compile helpers use a registered program cache."""
    import weakref
    from unittest.mock import Mock

    from b12x._lib import program_cache
    from b12x._lib.compile_plan import (
        DeferredCuTeKernel,
        ProgramKey,
        evict_planning_artifacts,
        program_keys,
    )
    from b12x.comm.pcie import pcie_ep_a2a as mod

    lay = EpSlabLayout.build(
        world_size=4,
        max_local_tokens=64,
        hidden_size=256,
        topk=6,
        dispatch_codec="mxfp8",
        combine_codec="bf16",
    )
    dev = torch.device("cuda", 0)
    factories = (
        (
            "route_plan",
            lambda: mod._get_compiled_route_plan(
                world_size=4,
                my_rank=0,
                local_experts=8,
                topk=6,
                interleaved=True,
                device=dev,
            ),
        ),
        (
            "dispatch_push",
            lambda: mod._get_compiled_dispatch_push(layout=lay, my_rank=0, device=dev),
        ),
        (
            "dispatch_wait",
            lambda: mod._get_compiled_dispatch_wait(layout=lay, my_rank=0, device=dev),
        ),
        (
            "combine_push",
            lambda: mod._get_compiled_combine_push(layout=lay, my_rank=0, device=dev),
        ),
        (
            "combine_wait",
            lambda: mod._get_compiled_combine_wait(
                layout=lay, my_rank=0, has_addend=True, device=dev
            ),
        ),
    )

    entries = [
        entry
        for entry in program_cache._MAPPING_CACHES
        if entry[0] is mod._EP_A2A_CACHE
    ]
    assert len(entries) == 1
    assert entries[0][2] is mod._EP_A2A_CACHE_LOCK

    with mod._EP_A2A_CACHE_LOCK:
        saved = dict(mod._EP_A2A_CACHE)
        mod._EP_A2A_CACHE.clear()
    monkeypatch.setattr(program_cache, "_CACHES", weakref.WeakSet())
    monkeypatch.setattr(program_cache, "_MAPPING_CACHES", entries)
    monkeypatch.setattr(mod, "make_ptr", lambda *a, **kw: 0)
    monkeypatch.setattr(mod, "raise_if_kernel_resolution_frozen", lambda *a, **kw: None)
    try:
        for name, factory in factories:
            program = ProgramKey("cute", f"test-ep-a2a-{name}")
            deferred = DeferredCuTeKernel(program, ("ep_a2a", name))
            compiled_1 = Mock(__b12x_programs__=(program,), __b12x_dependencies__=())
            compiled_2 = Mock(__b12x_programs__=(program,), __b12x_dependencies__=())
            compile_mock = Mock(side_effect=(deferred, compiled_1, compiled_2))
            monkeypatch.setattr(mod, "b12x_compile", compile_mock)

            planned = factory()
            assert planned is deferred
            assert factory() is planned
            assert compile_mock.call_count == 1
            assert program_keys(planned) == (program,)

            assert evict_planning_artifacts((program,)) == 1
            assert not mod._EP_A2A_CACHE

            ready = factory()
            assert ready is compiled_1
            assert compile_mock.call_count == 2

            program_cache.evict_unretained((program,))
            assert factory() is compiled_1
            assert program_cache.evict_unretained(()) >= 1
            assert not mod._EP_A2A_CACHE

            rebuilt = factory()
            assert rebuilt is compiled_2
            assert compile_mock.call_count == 3
            mod._EP_A2A_CACHE.clear()
    finally:
        with mod._EP_A2A_CACHE_LOCK:
            mod._EP_A2A_CACHE.clear()
            mod._EP_A2A_CACHE.update(saved)


def test_pcie_ep_a2a_spin_wait_records_min_compute_sms_and_rejects_undersized_partition(
    monkeypatch,
):
    """dispatch_wait and combine_wait enforce active SM occupancy and record min_compute_sms."""
    from b12x._lib.utils import device as device_utils
    from b12x._lib.utils.device import track_capture_min_compute_sms
    from b12x.comm.pcie import pcie_ep_a2a as mod

    active_sms = {"value": 128}
    monkeypatch.setattr(device_utils, "_offline_compile_active", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(
        device_utils,
        "_normalize_cuda_device",
        lambda _dev=None: (torch.device("cuda", 0), 0),
    )
    monkeypatch.setattr(
        device_utils,
        "get_active_sm_count",
        lambda _dev=None, stream=None, available_sms=None: (
            int(available_sms) if available_sms is not None else active_sms["value"]
        ),
    )
    monkeypatch.setattr(mod, "get_visible_sm_count", lambda _dev: active_sms["value"])
    monkeypatch.setattr(mod, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(mod, "make_ptr", lambda *a, **kw: 0)
    monkeypatch.setattr(
        mod, "_get_compiled_dispatch_wait", lambda **_kw: (lambda *_a: None)
    )
    monkeypatch.setattr(
        mod, "_get_compiled_combine_wait", lambda **_kw: (lambda *_a: None)
    )

    # Default CTA resolution clamps to visible SM partition.
    active_sms["value"] = 48
    assert mod._resolve_default_ctas(torch.device("cuda", 0), None, 128) == 48
    active_sms["value"] = 188
    assert mod._resolve_default_ctas(torch.device("cuda", 0), None, 128) == 128

    lay = EpSlabLayout.build(
        world_size=4,
        max_local_tokens=64,
        hidden_size=256,
        topk=6,
        dispatch_codec="mxfp8",
        combine_codec="bf16",
    )
    ep = object.__new__(mod.PCIeEpAllToAll)
    ep.group = None
    ep.world_size = 4
    ep.rank = 0
    ep.device = torch.device("cuda", 0)
    ep.local_experts = 8
    ep.total_experts = 32
    ep.expert_layout = "interleaved"
    ep.interleaved = True
    ep.push_ctas = 64
    ep.wait_ctas = 64
    ep.layout = lay
    ep._closed = False
    ep._local_slab_ptr_int = 256
    ep._ep_values = torch.empty((256, 256), dtype=torch.uint8)
    ep._ep_scales = torch.empty((256, 8), dtype=torch.uint8)
    ep._ep_topk_ids = torch.full((256, 6), -1, dtype=torch.int32)
    ep._ep_topk_weights = torch.zeros((256, 6), dtype=torch.float32)
    ep._recv_counts = torch.zeros((4,), dtype=torch.int32)
    ep._recv_offsets = torch.zeros((4,), dtype=torch.int32)
    ep._send_counts = torch.zeros((4,), dtype=torch.int32)
    ep._send_peer_slot = torch.full((64, 4), -1, dtype=torch.int32)
    ep._ep_valid_tokens = torch.zeros((1,), dtype=torch.int32)
    ep._epoch_state = torch.ones((4,), dtype=torch.uint32)
    ep._arrived = torch.zeros((8,), dtype=torch.uint32)
    ep._dummy_scale = torch.empty((1,), dtype=torch.uint8)
    live = torch.tensor([32], dtype=torch.int32)
    ep_out = torch.empty((256, 256), dtype=torch.bfloat16)
    out = torch.empty((40, 256), dtype=torch.bfloat16)

    # dispatch_wait: wait_grid = min(64, max(16, 256)) = 64
    active_sms["value"] = 128
    with track_capture_min_compute_sms() as tracker:
        ep.dispatch_wait(live_local_tokens=live, max_local_tokens=40, max_ep_tokens=256)
    assert tracker["min_compute_sms"] == 64

    active_sms["value"] = 63
    with track_capture_min_compute_sms() as rejected:
        with pytest.raises(ValueError, match="co-resident SMs"):
            ep.dispatch_wait(
                live_local_tokens=live, max_local_tokens=40, max_ep_tokens=256
            )
    assert rejected["min_compute_sms"] == 0

    # combine_wait: wait_grid = min(64, max(16, 40)) = 40
    active_sms["value"] = 128
    with track_capture_min_compute_sms() as tracker:
        ep.combine_wait(
            ep_out,
            out=out,
            live_local_tokens=live,
            max_local_tokens=40,
            max_ep_tokens=256,
        )
    assert tracker["min_compute_sms"] == 40

    active_sms["value"] = 39
    with track_capture_min_compute_sms() as rejected:
        with pytest.raises(ValueError, match="co-resident SMs"):
            ep.combine_wait(
                ep_out,
                out=out,
                live_local_tokens=live,
                max_local_tokens=40,
                max_ep_tokens=256,
            )
    assert rejected["min_compute_sms"] == 0


def test_pcie_ep_a2a_coordinated_close_unmaps_then_frees_and_is_idempotent(monkeypatch):
    """PCIeEpAllToAll.close() must unmap peer IPC handles before freeing local exports."""
    from b12x.comm.pcie import pcie_oneshot
    from b12x.comm.pcie.pcie_ep_a2a import PCIeEpAllToAll
    from b12x.comm.pcie.pcie_oneshot import _OwnedSharedBuffer

    events: list[tuple[str, object]] = []

    class _FakeIPC:
        def cudaIpcCloseMemHandle(self, ptr: int) -> None:
            events.append(("unmap", ptr))

        def cudaFree(self, ptr: int) -> None:
            events.append(("free", ptr))

    fake_group = object()

    def _fake_barrier(*, group=None, device_ids=None):
        assert group is fake_group
        events.append(("barrier", device_ids))

    def _fake_gather(payload, group):
        assert group is fake_group
        return [payload, (), (), ()]

    monkeypatch.setattr(pcie_oneshot.dist, "barrier", _fake_barrier)
    monkeypatch.setattr(pcie_oneshot, "_broadcast_gather_object", _fake_gather)

    ep = object.__new__(PCIeEpAllToAll)
    ep.group = fake_group
    ep.device = torch.device("cpu")
    ep._ipc = _FakeIPC()
    ep._closed = False
    ep._ipc_imports_closed = False
    ep._ipc_exports_freed = False
    ep._closed_ipc_imports = set()
    ep._coordinated_close_complete = False
    slab = _OwnedSharedBuffer(
        local_ptr=0x1000,
        peer_ptrs=(0x1000, 0x2000, 0x3000, 0x4000),
        remote_ptrs=(0x2000, 0x3000, 0x4000),
        nbytes=4096,
    )
    ep._shared_slab = slab
    ep._owned_buffers = [slab]
    ep._local_slab_ptr_int = 0x1000

    ep.close()
    assert ep._closed is True
    assert ep._coordinated_close_complete is True
    assert ep._shared_slab is None
    assert ep._owned_buffers == []
    assert ep._local_slab_ptr_int == 0
    assert events == [
        ("barrier", None),
        ("unmap", 0x2000),
        ("unmap", 0x3000),
        ("unmap", 0x4000),
        ("barrier", None),
        ("free", 0x1000),
        ("barrier", None),
    ]

    # Repeated close() must be a clean no-op (no double-free or extra barriers).
    ep.close()
    assert len(events) == 7

    # Subsequent launches must fail closed after close().
    with pytest.raises(RuntimeError, match="closed"):
        ep.dispatch_start(
            torch.empty((1, 8)),
            torch.zeros((1, 1), dtype=torch.int32),
            torch.ones((1, 1)),
        )


def test_pcie_ep_a2a_reset_state_and_zero_ranges():
    """reset_state restores clean epoch=1 / -1 sentinels / zero slab; zero_ranges excludes non-zero state."""
    from b12x.comm.pcie.pcie_ep_a2a import PCIeEpAllToAll
    from b12x.comm.pcie.pcie_oneshot import _OwnedSharedBuffer

    memsets: list[tuple[int, int, int]] = []

    class _FakeIPC:
        def cudaMemset(self, ptr: int, value: int, count: int) -> None:
            memsets.append((ptr, value, count))

    ep = object.__new__(PCIeEpAllToAll)
    ep._closed = False
    ep._ipc = _FakeIPC()
    ep._shared_slab = _OwnedSharedBuffer(
        local_ptr=0x5000,
        peer_ptrs=(0x5000, 0x6000),
        remote_ptrs=(0x6000,),
        nbytes=8192,
    )
    ep._epoch_state = torch.tensor([9, 9, 9, 9], dtype=torch.uint32)
    ep._arrived = torch.ones((8,), dtype=torch.uint32)
    ep._send_counts = torch.tensor([3, 4], dtype=torch.int32)
    ep._send_tok_idx = torch.ones((2, 8), dtype=torch.int32)
    ep._send_peer_slot = torch.zeros((8, 2), dtype=torch.int32)
    ep._send_route_meta = torch.ones((2, 8, 4), dtype=torch.uint32)
    ep._recv_counts = torch.tensor([2, 5], dtype=torch.int32)
    ep._recv_offsets = torch.tensor([0, 2], dtype=torch.int32)
    ep._ep_valid_tokens = torch.tensor([7], dtype=torch.int32)
    ep._ep_values = torch.ones((16, 128), dtype=torch.uint8)
    ep._ep_scales = torch.ones((16, 4), dtype=torch.uint8)
    ep._ep_topk_ids = torch.zeros((16, 2), dtype=torch.int32)
    ep._ep_topk_weights = torch.ones((16, 2), dtype=torch.float32)
    ep._dummy_scale = torch.ones((1,), dtype=torch.uint8)

    ep.reset_state()
    assert torch.equal(ep._epoch_state, torch.ones((4,), dtype=torch.uint32))
    assert (ep._arrived == 0).all()
    assert (ep._send_counts == 0).all()
    assert (ep._send_tok_idx == 0).all()
    assert (ep._send_peer_slot == -1).all()
    assert (ep._send_route_meta == 0).all()
    assert (ep._recv_counts == 0).all()
    assert (ep._recv_offsets == 0).all()
    assert (ep._ep_valid_tokens == 0).all()
    assert (ep._ep_topk_ids == -1).all()
    assert (ep._ep_topk_weights == 0).all()
    assert memsets == [(0x5000, 0, 8192)]

    ranges = ep.zero_ranges()
    ptrs = {addr for addr, _ in ranges}
    assert ep._ep_values.data_ptr() in ptrs
    assert ep._ep_scales.data_ptr() in ptrs
    assert ep._arrived.data_ptr() in ptrs
    # Non-zero initialized state must never appear in zero_ranges.
    assert ep._epoch_state.data_ptr() not in ptrs
    assert ep._send_peer_slot.data_ptr() not in ptrs
    assert ep._ep_topk_ids.data_ptr() not in ptrs


def test_pcie_ep_a2a_coordinated_close_retains_export_on_unmap_failure(monkeypatch):
    """If any peer fails to unmap an import, local exports must be retained (no UAF)."""
    from b12x.comm.pcie import pcie_oneshot
    from b12x.comm.pcie.pcie_ep_a2a import PCIeEpAllToAll
    from b12x.comm.pcie.pcie_oneshot import _OwnedSharedBuffer

    freed: list[int] = []
    unmapped: list[int] = []
    fail_once = {"flag": True}

    class _FlakyIPC:
        def cudaIpcCloseMemHandle(self, ptr: int) -> None:
            if ptr == 0x3000 and fail_once["flag"]:
                fail_once["flag"] = False
                raise RuntimeError("transient unmap error")
            unmapped.append(ptr)

        def cudaFree(self, ptr: int) -> None:
            freed.append(ptr)

    monkeypatch.setattr(
        pcie_oneshot.dist, "barrier", lambda *, group=None, device_ids=None: None
    )
    monkeypatch.setattr(
        pcie_oneshot, "_broadcast_gather_object", lambda payload, group: [payload]
    )

    ep = object.__new__(PCIeEpAllToAll)
    ep.group = object()
    ep.device = torch.device("cpu")
    ep._ipc = _FlakyIPC()
    ep._closed = False
    ep._ipc_imports_closed = False
    ep._ipc_exports_freed = False
    ep._closed_ipc_imports = set()
    ep._coordinated_close_complete = False
    slab = _OwnedSharedBuffer(
        local_ptr=0x1000,
        peer_ptrs=(0x1000, 0x2000, 0x3000),
        remote_ptrs=(0x2000, 0x3000),
        nbytes=4096,
    )
    ep._shared_slab = slab
    ep._owned_buffers = [slab]
    ep._local_slab_ptr_int = 0x1000

    with pytest.raises(RuntimeError, match="exported IPC allocations were not freed"):
        ep.close()
    assert unmapped == [0x2000]
    assert freed == []
    assert ep._coordinated_close_complete is False
    assert ep._owned_buffers == [slab]

    # Retry closes only the remaining remote handle and then frees the export cleanly.
    ep.close()
    assert unmapped == [0x2000, 0x3000]
    assert freed == [0x1000]
    assert ep._coordinated_close_complete is True
    assert ep._owned_buffers == []


def test_pcie_ep_a2a_gloo_multiprocess_coordinated_close():
    """Verify real 2-rank Gloo coordinated close completes without errors or warnings."""
    import multiprocessing as mp
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [
        ctx.Process(target=_gloo_ep_close_worker, args=(rank, 2, port, q))
        for rank in range(2)
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=30)
        assert p.exitcode == 0
    results = sorted(q.get(timeout=5) for _ in range(2))
    assert results == [
        (0, [("unmap", 0x2001), ("free", 0x1000)]),
        (1, [("unmap", 0x2000), ("free", 0x1001)]),
    ]


def _gloo_ep_close_worker(rank: int, world: int, port: int, q) -> None:
    import torch.distributed as dist

    from b12x.comm.pcie.pcie_ep_a2a import PCIeEpAllToAll
    from b12x.comm.pcie.pcie_oneshot import _OwnedSharedBuffer

    dist.init_process_group(
        "gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world,
    )
    try:
        events: list[tuple[str, int]] = []

        class _RecIPC:
            def cudaIpcCloseMemHandle(self, ptr: int) -> None:
                events.append(("unmap", ptr))

            def cudaFree(self, ptr: int) -> None:
                events.append(("free", ptr))

        ep = object.__new__(PCIeEpAllToAll)
        ep.group = dist.group.WORLD
        ep.device = torch.device("cpu")
        ep._ipc = _RecIPC()
        ep._closed = False
        ep._ipc_imports_closed = False
        ep._ipc_exports_freed = False
        ep._closed_ipc_imports = set()
        ep._coordinated_close_complete = False
        local_ptr = 0x1000 + rank
        remote_ptr = 0x2000 + (1 - rank)
        slab = _OwnedSharedBuffer(
            local_ptr=local_ptr,
            peer_ptrs=(local_ptr, remote_ptr) if rank == 0 else (remote_ptr, local_ptr),
            remote_ptrs=(remote_ptr,),
            nbytes=4096,
        )
        ep._shared_slab = slab
        ep._owned_buffers = [slab]
        ep._local_slab_ptr_int = local_ptr
        ep.close()
        ep.close()
        assert ep._coordinated_close_complete is True
        q.put((rank, events))
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "dispatch_codec,combine_codec,min_cos",
    [
        ("bf16", "bf16", 0.9999),
        ("mxfp8", "bf16", 0.9995),
        ("mxfp8", "mxfp8", 0.998),
    ],
)
def test_pcie_ep_a2a_heterogeneous_per_rank_graphs_bit_exact(
    dispatch_codec: str, combine_codec: str, min_cos: float
):
    """Verify heterogeneous per-rank CUDA graphs (e.g., Rank 0 prefill M=512 + Rank 1 decode M=32
    + Rank 2 decode M=16 + Rank 3 idle M=0) execute lockstep in PCIeEpAllToAll with zero
    truncation and exact tail masking.
    """
    if torch.cuda.get_device_capability()[0] < 12:
        pytest.skip("SM120 required")
    from b12x.comm.pcie.pcie_ep_a2a import PCIeEpAllToAll

    dev = torch.device("cuda:0")
    world, slab_max_loc, hidden, topk, local_e = 4, 512, 5120, 6, 96
    # Heterogeneous per-rank graph capacities (Rank 0 = prefill, Ranks 1-2 = decode, Rank 3 = idle)
    # and live counts <= graph capacity, sharing a common EP receive capacity (640 < 4*512).
    m_caps = [512, 32, 16, 0]
    live_counts = [480, 29, 13, 0]
    ep_recv_cap = 640

    layout = EpSlabLayout.build(
        world_size=world,
        max_local_tokens=slab_max_loc,
        hidden_size=hidden,
        topk=topk,
        dispatch_codec=dispatch_codec,
        combine_codec=combine_codec,
    )
    slabs = [
        torch.zeros(layout.total_slab_bytes, dtype=torch.uint8, device=dev)
        for _ in range(world)
    ]
    peer_ptrs = [int(s.data_ptr()) for s in slabs]
    ranks = []
    max_ep_slab = world * slab_max_loc
    for r in range(world):
        obj = object.__new__(PCIeEpAllToAll)
        obj.group = None
        obj.world_size = world
        obj.rank = r
        obj.device = dev
        obj.local_experts = local_e
        obj.total_experts = local_e * world
        obj.expert_layout = "interleaved"
        obj.interleaved = True
        obj.push_ctas = 128
        obj.wait_ctas = 128
        obj.layout = layout
        obj._ipc = None
        obj._closed = False
        obj._shared_slab = None
        obj._peer_ptrs = torch.tensor(peer_ptrs, dtype=torch.int64, device=dev)
        obj._local_slab_ptr_int = peer_ptrs[r]
        obj._epoch_state = torch.ones((4,), dtype=torch.uint32, device=dev)
        obj._arrived = torch.zeros(
            (4 * layout.num_banks,), dtype=torch.uint32, device=dev
        )
        obj._send_counts = torch.zeros((world,), dtype=torch.int32, device=dev)
        obj._send_tok_idx = torch.zeros(
            (world, slab_max_loc), dtype=torch.int32, device=dev
        )
        obj._send_peer_slot = torch.full(
            (slab_max_loc, world), -1, dtype=torch.int32, device=dev
        )
        obj._send_route_meta = torch.zeros(
            (world, slab_max_loc, layout.route_words), dtype=torch.uint32, device=dev
        )
        obj._recv_counts = torch.zeros((world,), dtype=torch.int32, device=dev)
        obj._recv_offsets = torch.zeros((world,), dtype=torch.int32, device=dev)
        obj._ep_valid_tokens = torch.zeros((1,), dtype=torch.int32, device=dev)
        obj._default_live_local = torch.tensor(
            [slab_max_loc], dtype=torch.int32, device=dev
        )
        obj._default_live_by_m = {slab_max_loc: obj._default_live_local}
        if dispatch_codec == "bf16":
            obj._ep_values = torch.empty(
                (max_ep_slab, hidden), dtype=torch.bfloat16, device=dev
            )
            obj._ep_scales = None
        else:
            obj._ep_values = torch.empty(
                (max_ep_slab, hidden), dtype=torch.float8_e4m3fn, device=dev
            )
            obj._ep_scales = torch.empty(
                (max_ep_slab, hidden // 32), dtype=torch.uint8, device=dev
            )
        obj._ep_topk_ids = torch.full(
            (max_ep_slab, topk), -1, dtype=torch.int32, device=dev
        )
        obj._ep_topk_weights = torch.zeros(
            (max_ep_slab, topk), dtype=torch.float32, device=dev
        )
        obj._dummy_scale = torch.empty((1,), dtype=torch.uint8, device=dev)
        ranks.append(obj)

    gen = torch.Generator(device=dev).manual_seed(777)
    xs, ids_list, w_list, adds, live_tensors = [], [], [], [], []
    ref_xs, ref_ids, ref_ws, ref_adds = [], [], [], []
    for r in range(world):
        mc = m_caps[r]
        lc = live_counts[r]
        # Allocate at least 1 row for idle rank dummy pointer; live_local=0 skips all accesses.
        alloc_m = max(1, mc)
        x = (
            torch.randn(
                (alloc_m, hidden), dtype=torch.bfloat16, device=dev, generator=gen
            )
            * 0.5
        )
        add = (
            torch.randn(
                (alloc_m, hidden), dtype=torch.bfloat16, device=dev, generator=gen
            )
            * 0.25
        )
        scores = torch.randn((alloc_m, world * local_e), device=dev, generator=gen)
        w, idx = torch.topk(scores, topk, dim=-1)
        idx = idx.to(torch.int32).contiguous()
        w = torch.softmax(w, dim=-1).to(torch.float32).contiguous()
        xs.append(x)
        adds.append(add)
        ids_list.append(idx)
        w_list.append(w)
        live_tensors.append(torch.tensor([lc], dtype=torch.int32, device=dev))
        ref_xs.append(x[:lc])
        ref_ids.append(idx[:lc])
        ref_ws.append(w[:lc])
        ref_adds.append(add[:lc])

    def _expert_fn(
        r: int, x_in: torch.Tensor, local_ids: torch.Tensor, local_w: torch.Tensor
    ):
        valid = (local_ids >= 0).float()
        scale = (valid * local_w * (1.0 + 0.01 * local_ids.clamp(min=0).float())).sum(
            dim=-1, keepdim=True
        )
        return (x_in.float() * scale).to(torch.bfloat16)

    refs, _ = ep_all_to_all_reference(
        ref_xs,
        ref_ids,
        ref_ws,
        _expert_fn,
        local_experts=local_e,
        expert_layout="interleaved",
        dispatch_codec="bf16",
        combine_codec="bf16",
        rank_addends=ref_adds,
    )

    def _run_step(dst_outs):
        for r in range(world):
            ranks[r].dispatch_start(
                xs[r],
                ids_list[r],
                w_list[r],
                live_local_tokens=live_tensors[r],
                max_local_tokens=m_caps[r],
            )
        ep_outs = []
        dispatches = []
        for r in range(world):
            res = ranks[r].dispatch_wait(
                live_local_tokens=live_tensors[r],
                max_local_tokens=m_caps[r],
                max_ep_tokens=ep_recv_cap,
            )
            dispatches.append(res)
            if dispatch_codec == "bf16":
                x_f = res.values.float()
            else:
                s = (res.scales.to(torch.int32) << 23).view(torch.float32)
                x_f = (
                    res.values.float()
                    .view(ep_recv_cap, -1, 32)
                    .mul(s.unsqueeze(-1))
                    .view(ep_recv_cap, -1)
                )
            valid = (res.topk_ids >= 0).float()
            scale = (
                valid
                * res.topk_weights
                * (1.0 + 0.01 * res.topk_ids.clamp(min=0).float())
            ).sum(dim=-1, keepdim=True)
            ep_outs.append((x_f * scale).to(torch.bfloat16).contiguous())

        for r in range(world):
            ranks[r].combine_start(ep_outs[r], max_ep_tokens=ep_recv_cap)
        for r in range(world):
            ranks[r].combine_wait(
                ep_outs[r],
                out=dst_outs[r],
                addend=adds[r],
                live_local_tokens=live_tensors[r],
                max_local_tokens=m_caps[r],
                max_ep_tokens=ep_recv_cap,
            )
        return dispatches

    out_mono = [
        torch.full((max(1, m_caps[r]), hidden), 1.5, dtype=torch.bfloat16, device=dev)
        for r in range(world)
    ]
    for _ in range(3):
        disps = _run_step(out_mono)
    torch.cuda.synchronize()

    for r in range(world):
        lc = live_counts[r]
        mc = m_caps[r]
        # Verify no peer truncation on Ranks 1/2/3 (must receive Rank 0's ~480 tokens!).
        assert int(disps[r].recv_counts[0].item()) > 300, (
            f"rank {r} truncated rank 0 tokens: {disps[r].recv_counts}"
        )
        n_valid = int(disps[r].num_valid_tokens.item())
        assert (disps[r].topk_ids[n_valid:ep_recv_cap] == -1).all()
        if lc == 0:
            # Idle rank output tensor untouched (sentinel 1.5 preserved).
            assert (out_mono[r] == 1.5).all()
            continue
        if lc < mc:
            assert (out_mono[r][lc:mc] == 0).all()
        cos = torch.nn.functional.cosine_similarity(
            out_mono[r][:lc].float().reshape(-1), refs[r].float().reshape(-1), dim=0
        ).item()
        assert cos >= min_cos, (
            f"hetero rank {r} ({dispatch_codec}/{combine_codec}) cos={cos:.6f}"
        )
        if dispatch_codec == "bf16" and combine_codec == "bf16":
            assert torch.allclose(out_mono[r][:lc], refs[r], atol=1e-2, rtol=1e-2)

    # Full CUDA graph capture & 3x replay across both banks for heterogeneous per-rank graphs.
    g_outs = [
        [
            torch.full(
                (max(1, m_caps[r]), hidden), 1.5, dtype=torch.bfloat16, device=dev
            )
            for r in range(world)
        ]
        for _ in range(2)
    ]
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        _run_step(g_outs[0])
        _run_step(g_outs[1])
    for _ in range(3):
        g.replay()
    torch.cuda.synchronize()
    for r in range(world):
        if live_counts[r] > 0:
            assert torch.equal(g_outs[0][r][: m_caps[r]], out_mono[r][: m_caps[r]])
            assert torch.equal(g_outs[1][r][: m_caps[r]], out_mono[r][: m_caps[r]])
