"""Tests for SM120 PCIe EP All-to-All (DP-Attention + EP-MoE)."""

from __future__ import annotations

import math
import os
import re
import shutil
import time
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
    ep_arrived_words,
    route_header_words,
)
from b12x.comm.pcie.pcie_ep_a2a import ep_all_to_all_reference

from ._ptxas_helpers import (
    compile_and_ptxas_check as _compile_and_ptxas_check,
    is_cuda129_ptxas as _is_cuda129_ptxas,
    ptxas_build_version as _ptxas_build_version,
    ptxas_version as _ptxas_version,
    require_ptxas as _require_ptxas,
    resolve_ptxas as _resolve_ptxas,
)


def _last_scalar_i32_param_reg(
    ptx: str,
    *,
    label: str,
    min_scalar_params: int,
    max_scalar_params: int,
    expected_tail_param_index: int | tuple[int, ...] | None = None,
) -> str:
    """Return the PTX register loaded from the trailing 32-bit scalar `.entry` param.

    Enforces `min_scalar_params <= count <= max_scalar_params` (retaining upper-bound
    regression signal against accidental extra scalar args while allowing a caller to
    express cutlass-dsl pruning tolerance when `min_scalar_params < max_scalar_params`),
    verifies strictly increasing `_param_<n>` indices matching `.entry` positions,
    checks that no later `.entry` parameter is a 32-bit scalar (while tolerating a
    trailing non-scalar parameter such as a lowered `stream`), and optionally pins the
    exact `_param_<n>` index of `max_ep_tokens`.
    """
    entry_m = re.search(r"\.visible\s+\.entry\s+\S+\((.*?)\)", ptx, re.S)
    assert entry_m is not None, f"missing .visible .entry signature in {label}"
    entry_body = entry_m.group(1)
    param_decls = [part.strip() for part in entry_body.split(",") if part.strip()]
    all_params: list[str] = []
    scalar_params: list[str] = []
    scalar_positions: list[int] = []
    for idx, decl in enumerate(param_decls):
        m_any = re.search(r"\.param\b[^\n,]*?\s+([^\s,\[]+)(?:\[\d+\])?$", decl)
        assert m_any is not None, f"unparseable .entry param decl in {label}: {decl!r}"
        name = m_any.group(1)
        all_params.append(name)
        if re.search(r"\.param\s+\.(?:u32|s32|b32)\s+([^\s,\[]+)$", decl) is not None:
            scalar_params.append(name)
            scalar_positions.append(idx)

    assert min_scalar_params <= len(scalar_params) <= max_scalar_params, (
        f"expected {min_scalar_params}..={max_scalar_params} scalar 32-bit .entry params "
        f"in {label}, got {len(scalar_params)}: {scalar_params}"
    )
    assert all_params, f"missing .entry parameters in {label}"
    # Verify strictly increasing `_param_<n>` indices matching `.entry` declaration order.
    param_indices = [
        int(m.group(1))
        for name in scalar_params
        if (m := re.search(r"_param_(\d+)$", name)) is not None
    ]
    assert len(param_indices) == len(scalar_params) and all(
        a < b for a, b in zip(param_indices, param_indices[1:])
    ), f"unexpected scalar param ordering in {label}: {scalar_params}"
    assert param_indices == scalar_positions, (
        f"scalar _param_<n> indices {param_indices} do not match .entry positions "
        f"{scalar_positions} in {label}"
    )
    max_ep_param = scalar_params[-1]
    if expected_tail_param_index is not None:
        allowed_tail = (
            (expected_tail_param_index,)
            if isinstance(expected_tail_param_index, int)
            else tuple(expected_tail_param_index)
        )
        assert param_indices[-1] in allowed_tail, (
            f"expected trailing scalar max_ep_tokens at _param_{expected_tail_param_index} "
            f"in {label}, got {max_ep_param}"
        )
    # Confirm any trailing `.entry` params after `max_ep_tokens` are non-scalar (e.g. stream).
    for trailing_decl in param_decls[scalar_positions[-1] + 1 :]:
        assert re.search(r"\.param\s+\.(?:u32|s32|b32)\b", trailing_decl) is None, (
            f"unexpected 32-bit scalar param after {max_ep_param} in {label}: "
            f"{trailing_decl!r}"
        )
    load_m = re.search(
        rf"ld\.param\.(?:b32|u32|s32)\s+(%r\d+),\s+\[{re.escape(max_ep_param)}\];",
        ptx,
    )
    assert load_m is not None, f"missing max_ep_tokens load ({max_ep_param}) in {label}"
    return load_m.group(1)


def _verify_combine_wait_ep_out_guard(
    ptx: str,
    *,
    max_ep_reg: str,
    ep_out_param_index: int = 1,
    expected_total_params: int | tuple[int, ...] | None = None,
    expected_ep_out_loads: int | None = None,
) -> list[int]:
    """Verify every `ep_out`-derived global load is a guarded `ld.global.v4.u32`.

    Anchors on `ep_out_ptr` (`.entry` param index 1, verifying its pointer/tensor
    descriptor declaration and optional total param count), fails loudly on any
    `ep_out`-tainted global load using unsupported addressing (`[%rdA+%rdB]`) or
    load width (non-`.v4.u32`), and requires every `ep_out` load to be skipped by
    a dominating `t vs max_ep_tokens` branch.
    """
    entry_m = re.search(r"\.visible\s+\.entry\s+\S+\((.*?)\)", ptx, re.S)
    assert entry_m is not None, "missing .visible .entry signature in combine_wait"
    param_decls = [part.strip() for part in entry_m.group(1).split(",") if part.strip()]
    all_params: list[str] = []
    for decl in param_decls:
        m_any = re.search(r"\.param\b[^\n,]*?\s+([^\s,\[]+)(?:\[\d+\])?$", decl)
        assert m_any is not None, (
            f"unparseable .entry param decl in combine_wait: {decl!r}"
        )
        all_params.append(m_any.group(1))
    if expected_total_params is not None:
        allowed_total = (
            (expected_total_params,)
            if isinstance(expected_total_params, int)
            else tuple(expected_total_params)
        )
        assert len(all_params) in allowed_total, (
            f"expected {expected_total_params} .entry params in combine_wait, "
            f"got {len(all_params)}: {all_params}"
        )
    assert len(all_params) > ep_out_param_index, (
        f"expected at least {ep_out_param_index + 1} .entry params for ep_out, "
        f"got {len(all_params)}"
    )
    ep_out_param = all_params[ep_out_param_index]
    ep_out_decl = param_decls[ep_out_param_index]
    assert ep_out_param.endswith(f"_param_{ep_out_param_index}"), (
        f"expected ep_out param at index {ep_out_param_index} to end with "
        f"'_param_{ep_out_param_index}', got {ep_out_param!r}"
    )
    is_ptr_or_tensor_decl = bool(
        re.search(r"\.param\s+\.(?:u64|s64|b64)\s+", ep_out_decl)
        or (
            (
                m_b8 := re.search(
                    r"\.param\s+\.align\s+8\s+\.b8\s+\S+\[(\d+)\]$", ep_out_decl
                )
            )
            is not None
            and int(m_b8.group(1)) >= 8
        )
    )
    assert is_ptr_or_tensor_decl, (
        f"anchored ep_out param ({ep_out_param}) is not a 64-bit pointer/tensor "
        f"descriptor: {ep_out_decl!r}"
    )

    cw_lines = ptx.splitlines()
    ep_param_load_pat = re.compile(
        rf"ld\.param\.(?:b64|u64|s64)\s+(%rd\d+),\s+\[{re.escape(ep_out_param)}(?:\+\d+)?\];"
    )
    rd_dst_pat = re.compile(
        r"^\s*(?:(?:\$L__\S+|[\w.$]+):\s*)?(?:@!?%p\d+\s+)?[a-zA-Z][\w.]*\s+(%rd\d+)\s*,(.*)$"
    )
    any_ld_rd_dst_pat = re.compile(
        r"^\s*(?:(?:\$L__\S+|[\w.$]+):\s*)?(?:@!?%p\d+\s+)?ld\.[^;\[]*\b(\{[^}]+\}|%rd\d+)\s*,"
    )
    global_ld_keyword_pat = re.compile(r"\bld\.global(?:\.\S+)*\b")
    any_global_ld_pat = re.compile(
        r"^\s*(?:(?:\$L__\S+|[\w.$]+):\s*)?(?:@!?%p\d+\s+)?ld\.global(?:\.\S+)*\b([^;\[]*),\s*\[([^\]]+)\][^;]*;"
    )
    ld_v4_pat = re.compile(
        r"ld\.global(?:\.\S+)*\.v4\.u32\s+\{[^}]+\},\s+\[(%rd\d+)(?:\s*[+-]\s*\d+)?\];"
    )

    ep_out_regs: set[str] = set()
    ep_out_load_indices: list[int] = []
    for idx, line in enumerate(cw_lines):
        code = line.split("//", 1)[0]
        if (m := ep_param_load_pat.search(code)) is not None:
            ep_out_regs.add(m.group(1))
            continue
        if global_ld_keyword_pat.search(code) is not None:
            gld_m = any_global_ld_pat.match(code)
            assert gld_m is not None, (
                f"unparseable ld.global instruction at line {idx}: {line.strip()}"
            )
            dst_rds = set(re.findall(r"%rd\d+", gld_m.group(1)))
            addr_rds = set(re.findall(r"%rd\d+", gld_m.group(2)))
            if addr_rds & ep_out_regs:
                ld_m = ld_v4_pat.search(code)
                assert ld_m is not None and ld_m.group(1) in ep_out_regs, (
                    f"unsupported ep_out-derived global load form at line {idx} "
                    f"(expected ld.global*.v4.u32 [%rdN(+/-imm)]): {line.strip()}"
                )
                ep_out_load_indices.append(idx)
            # Memory loads overwrite destination registers with loaded values, not
            # derived `ep_out` base pointers; discard them before continuing.
            ep_out_regs.difference_update(dst_rds)
            continue
        if (ld_dst_m := any_ld_rd_dst_pat.match(code)) is not None:
            # Non-global loads (other than `ep_param_load_pat` handled above) also
            # kill any prior `ep_out` taint in scalar or vector `%rd` destinations.
            ep_out_regs.difference_update(re.findall(r"%rd\d+", ld_dst_m.group(1)))
            continue
        if (def_m := rd_dst_pat.match(code)) is not None:
            dst, rhs = def_m.group(1), def_m.group(2)
            src_rds = set(re.findall(r"%rd\d+", rhs))
            if src_rds & ep_out_regs:
                ep_out_regs.add(dst)
            else:
                ep_out_regs.discard(dst)

    assert ep_out_load_indices, (
        f"expected >=1 ld.global.v4.u32 derived from ep_out param ({ep_out_param}); "
        f"tracked regs={sorted(ep_out_regs)}"
    )
    if expected_ep_out_loads is not None:
        assert len(ep_out_load_indices) == expected_ep_out_loads, (
            f"expected {expected_ep_out_loads} ep_out ld.global.v4.u32 load(s) from "
            f"{ep_out_param}, got {len(ep_out_load_indices)} at lines {ep_out_load_indices}"
        )

    label_lines = {
        m.group(1): idx
        for idx, line in enumerate(cw_lines)
        if (m := re.match(r"^\s*(\$L__\S+):", line)) is not None
    }
    esc_reg = re.escape(max_ep_reg)
    ge_pat = re.compile(
        rf"setp\.(?:ge\.s32\s+(%p\d+),\s+%r\d+,\s+{esc_reg}|le\.s32\s+(%p\d+),\s+{esc_reg},\s+%r\d+);"
    )
    lt_pat = re.compile(
        rf"setp\.(?:lt\.s32\s+(%p\d+),\s+%r\d+,\s+{esc_reg}|gt\.s32\s+(%p\d+),\s+{esc_reg},\s+%r\d+);"
    )
    any_pred_def = re.compile(r"\bsetp\.\S+\s+(%p\d+),")

    for ld_idx in ep_out_load_indices:
        pred_kind: dict[str, str] = {}
        for line in cw_lines[:ld_idx]:
            if (m := ge_pat.search(line)) is not None:
                pred_kind[m.group(1) or m.group(2)] = "ge"
            elif (m := lt_pat.search(line)) is not None:
                pred_kind[m.group(1) or m.group(2)] = "lt"
            elif (m := any_pred_def.search(line)) is not None:
                pred_kind.pop(m.group(1), None)
        assert pred_kind, (
            f"expected operand-oriented t vs max_ep_tokens ({max_ep_reg}) predicate "
            f"before ep_out load at line {ld_idx} in combine_wait"
        )
        guarded = False
        block_start = 0
        for idx in range(ld_idx - 1, -1, -1):
            line = cw_lines[idx]
            if re.match(r"^\s*\$L__\S+:\s*$", line):
                block_start = idx
                break
            bra_m = re.search(r"@(!?)(%p\d+)\s+bra\s+(\$L__\S+);", line)
            if bra_m is None:
                continue
            negated, pred, target = (
                bra_m.group(1) == "!",
                bra_m.group(2),
                bra_m.group(3),
            )
            expected_kind = "lt" if negated else "ge"
            if (
                pred_kind.get(pred) == expected_kind
                and label_lines.get(target, -1) > ld_idx
            ):
                guarded = True
                break
        assert guarded, (
            f"expected structural max_ep_tokens guard branch ({pred_kind=}) "
            f"skipping past ep_out ld.global.v4.u32 (line {ld_idx}):\n"
            + "\n".join(cw_lines[block_start : ld_idx + 1])
        )
    return ep_out_load_indices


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
            p_i32_4,
            p_f32,
            p_i32_4,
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
        assert re.search(r"selp\.u32\s+%r\d+,\s+4,", ptx_push) is not None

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
            p_i32_4,
            p_u32,
            p_u32,
            Int32(4096),
            Int32(32),
            stream,
        )
        assert "ld.acquire.sys.global.u64" in ptx_wait
        assert re.search(r"selp\.u32\s+%r\d+,\s+4,", ptx_wait) is not None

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
    p_bf16 = make_ptr(BFloat16, 0, cutlass.AddressSpace.gmem, assumed_align=16)
    p_i32 = make_ptr(Int32, 0, cutlass.AddressSpace.gmem, assumed_align=16)
    p_i32_4 = make_ptr(Int32, 0, cutlass.AddressSpace.gmem, assumed_align=4)
    p_u32 = make_ptr(Uint32, 0, cutlass.AddressSpace.gmem, assumed_align=16)
    p_u8 = make_ptr(Uint8, 0, cutlass.AddressSpace.gmem, assumed_align=16)
    p_u8_256 = make_ptr(Uint8, 0, cutlass.AddressSpace.gmem, assumed_align=256)
    p_f32 = make_ptr(Float32, 0, cutlass.AddressSpace.gmem, assumed_align=16)
    p_i64 = make_ptr(Int64, 0, cutlass.AddressSpace.gmem, assumed_align=16)
    # Verify all four ranks of 4-bank DispatchPush compile with strict 0 B stack /
    # 0 B spill. CUDA 12.9 ptxas (both Triton's bundled binary and standalone
    # CUDA 12.9 toolkits) exhibits a 1-register (8 B stack / 4 B spill) prologue
    # allocation cliff at 48 regs on my_rank=0 while ranks 1..3 remain 0 B / 0 B;
    # CUDA 13+ stays strictly 0 B / 0 B across all four ranks.
    ptxas_path = _require_ptxas()
    is_cuda_129 = _is_cuda129_ptxas(ptxas_path)
    for my_rank in range(4):
        allow_cuda_129_rank0_cliff = my_rank == 0 and is_cuda_129
        _compile_and_ptxas_check(
            _EpDispatchPushLaunch(layout=lay4, my_rank=my_rank),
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
            max_stack_bytes=8 if allow_cuda_129_rank0_cliff else 0,
            max_spill_bytes=4 if allow_cuda_129_rank0_cliff else 0,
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
        p_i32_4,
        p_u32,
        p_u32,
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
    from b12x.comm.pcie.pcie_ep_a2a import (
        _DEFAULT_PUSH_CTAS,
        _DEFAULT_WAIT_CTAS,
        PCIeEpAllToAll,
        _resolve_default_ctas,
    )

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
    push_ctas = _resolve_default_ctas(dev, None, _DEFAULT_PUSH_CTAS)
    wait_ctas = _resolve_default_ctas(dev, None, _DEFAULT_WAIT_CTAS)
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
        obj.push_ctas = push_ctas
        obj.wait_ctas = wait_ctas
        obj.layout = layout
        obj._ipc = None
        obj._closed = False
        obj._shared_slab = None
        obj._last_dispatch_m_loc = None
        obj._peer_ptrs = torch.tensor(peer_ptrs, dtype=torch.int64, device=dev)
        obj._local_slab_ptr_int = peer_ptrs[r]
        obj._epoch_state = torch.ones((4,), dtype=torch.uint32, device=dev)
        obj._arrived = torch.zeros(
            (ep_arrived_words(layout),), dtype=torch.uint32, device=dev
        )
        max_ep = world * m_cap
        obj._send_counts = torch.zeros((world,), dtype=torch.int32, device=dev)
        obj._send_peer_slot = torch.full(
            (m_cap, world), -1, dtype=torch.int32, device=dev
        )
        obj._send_route_meta = torch.zeros(
            (world, m_cap, layout.route_words), dtype=torch.uint32, device=dev
        )
        obj._recv_counts = torch.zeros((world,), dtype=torch.int32, device=dev)
        obj._recv_offsets = torch.zeros((world,), dtype=torch.int32, device=dev)
        obj._ep_valid_tokens = torch.zeros((1,), dtype=torch.int32, device=dev)
        obj._ep_overflow = torch.zeros((1,), dtype=torch.int32, device=dev)
        obj._default_live_table = torch.arange(m_cap + 1, dtype=torch.int32, device=dev)
        if dispatch_codec == "mxfp8":
            obj._ep_values = torch.zeros(
                (max_ep, hidden), dtype=torch.float8_e4m3fn, device=dev
            )
            obj._ep_scales = torch.zeros(
                (max_ep, hidden // 32), dtype=torch.uint8, device=dev
            )
        else:
            obj._ep_values = torch.zeros(
                (max_ep, hidden), dtype=torch.bfloat16, device=dev
            )
            obj._ep_scales = None
        obj._ep_topk_ids = torch.full((max_ep, topk), -1, dtype=torch.int32, device=dev)
        obj._ep_topk_weights = torch.zeros(
            (max_ep, topk), dtype=torch.float32, device=dev
        )
        obj._dummy_scale = torch.zeros((1,), dtype=torch.uint8, device=dev)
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
    monkeypatch.setattr(mod, "_cuda_device_context", lambda _dev: mod.nullcontext())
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
    ep.device = torch.device("cpu")
    ep.local_experts = 8
    ep.total_experts = 32
    ep.expert_layout = "interleaved"
    ep.interleaved = True
    ep.push_ctas = 64
    ep.wait_ctas = 64
    ep.layout = lay
    ep._closed = False
    ep._last_dispatch_m_loc = None
    ep._local_slab_ptr_int = 256
    ep._ep_values = torch.zeros((256, 256), dtype=torch.uint8)
    ep._ep_scales = torch.zeros((256, 8), dtype=torch.uint8)
    ep._ep_topk_ids = torch.full((256, 6), -1, dtype=torch.int32)
    ep._ep_topk_weights = torch.zeros((256, 6), dtype=torch.float32)
    ep._recv_counts = torch.zeros((4,), dtype=torch.int32)
    ep._recv_offsets = torch.zeros((4,), dtype=torch.int32)
    ep._send_counts = torch.zeros((4,), dtype=torch.int32)
    ep._send_peer_slot = torch.full((64, 4), -1, dtype=torch.int32)
    ep._ep_valid_tokens = torch.zeros((1,), dtype=torch.int32)
    ep._ep_overflow = torch.zeros((1,), dtype=torch.int32)
    ep._default_live_table = torch.arange(65, dtype=torch.int32)
    ep._epoch_state = torch.ones((4,), dtype=torch.uint32)
    ep._arrived = torch.zeros((ep_arrived_words(ep.layout),), dtype=torch.uint32)
    ep._dummy_scale = torch.zeros((1,), dtype=torch.uint8)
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


def test_pcie_ep_a2a_reset_state_and_zero_ranges(monkeypatch):
    """reset_state runs coordinated barriers around memset/reset; zero_ranges excludes non-zero state."""
    from b12x.comm.pcie import pcie_ep_a2a as mod
    from b12x.comm.pcie.pcie_ep_a2a import PCIeEpAllToAll
    from b12x.comm.pcie.pcie_oneshot import _OwnedSharedBuffer

    events: list[tuple[str, object]] = []

    class _FakeIPC:
        def cudaMemset(self, ptr: int, value: int, count: int) -> None:
            events.append(("memset", (ptr, value, count)))

    fake_group = object()
    monkeypatch.setattr(
        mod.dist,
        "barrier",
        lambda *, group=None, device_ids=None: events.append(
            ("barrier", (group is fake_group, device_ids))
        ),
    )

    ep = object.__new__(PCIeEpAllToAll)
    ep.group = fake_group
    ep.world_size = 2
    ep.device = torch.device("cpu")
    ep._closed = False
    ep._ipc = _FakeIPC()
    ep._shared_slab = _OwnedSharedBuffer(
        local_ptr=0x5000,
        peer_ptrs=(0x5000, 0x6000),
        remote_ptrs=(0x6000,),
        nbytes=8192,
    )
    ep._epoch_state = torch.tensor([9, 9, 9, 9], dtype=torch.uint32)
    ep._arrived = torch.ones((12,), dtype=torch.uint32)
    ep._send_counts = torch.tensor([3, 4], dtype=torch.int32)
    ep._send_peer_slot = torch.zeros((8, 2), dtype=torch.int32)
    ep._send_route_meta = torch.ones((2, 8, 4), dtype=torch.uint32)
    ep._recv_counts = torch.tensor([2, 5], dtype=torch.int32)
    ep._recv_offsets = torch.tensor([0, 2], dtype=torch.int32)
    ep._ep_valid_tokens = torch.tensor([7], dtype=torch.int32)
    ep._ep_overflow = torch.tensor([3], dtype=torch.int32)
    ep._default_live_table = torch.arange(9, dtype=torch.int32)
    ep._ep_values = torch.ones((16, 128), dtype=torch.uint8)
    ep._ep_scales = torch.ones((16, 4), dtype=torch.uint8)
    ep._ep_topk_ids = torch.zeros((16, 2), dtype=torch.int32)
    ep._ep_topk_weights = torch.ones((16, 2), dtype=torch.float32)
    ep._dummy_scale = torch.ones((1,), dtype=torch.uint8)
    ep._last_dispatch_m_loc = 4
    ep._dispatch_start_stream_int = 123
    ep._combine_start_stream_int = 456

    ep.reset_state()
    assert torch.equal(ep._epoch_state, torch.ones((4,), dtype=torch.uint32))
    assert (ep._arrived == 0).all()
    assert (ep._send_counts == 0).all()
    assert (ep._send_peer_slot == -1).all()
    assert (ep._send_route_meta == 0).all()
    assert (ep._recv_counts == 0).all()
    assert (ep._recv_offsets == 0).all()
    assert (ep._ep_valid_tokens == 0).all()
    assert (ep._ep_overflow == 0).all()
    assert (ep._ep_topk_ids == -1).all()
    assert (ep._ep_topk_weights == 0).all()
    assert ep._last_dispatch_m_loc is None
    assert ep._dispatch_start_stream_int is None
    assert ep._combine_start_stream_int is None
    assert not hasattr(ep, "_last_dispatch_max_ep")
    assert events == [
        ("barrier", (True, None)),
        ("memset", (0x5000, 0, 8192)),
        ("barrier", (True, None)),
    ]

    ranges = ep.zero_ranges()
    ptrs = {addr for addr, _ in ranges}
    assert ep._ep_values.data_ptr() in ptrs
    assert ep._ep_scales.data_ptr() in ptrs
    assert ep._arrived.data_ptr() in ptrs
    assert ep._ep_overflow.data_ptr() in ptrs
    # Non-zero initialized state must never appear in zero_ranges.
    assert ep._epoch_state.data_ptr() not in ptrs
    assert ep._send_peer_slot.data_ptr() not in ptrs
    assert ep._ep_topk_ids.data_ptr() not in ptrs
    assert ep._default_live_table.data_ptr() not in ptrs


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
    deadline = time.monotonic() + 90.0
    try:
        for p in procs:
            remaining = max(1.0, deadline - time.monotonic())
            p.join(timeout=remaining)
            assert p.exitcode == 0, f"gloo close worker exitcode={p.exitcode}"
        results = sorted(q.get(timeout=10) for _ in range(2))
    finally:
        for p in procs:
            if p.is_alive():
                p.terminate()
                p.join(timeout=5)
    assert results == [
        (0, [("unmap", 0x2001), ("free", 0x1000)]),
        (1, [("unmap", 0x2000), ("free", 0x1001)]),
    ]


def _gloo_ep_close_worker(rank: int, world: int, port: int, q) -> None:
    import socket

    import torch.distributed as dist

    from b12x.comm.pcie.pcie_ep_a2a import PCIeEpAllToAll
    from b12x.comm.pcie.pcie_oneshot import _OwnedSharedBuffer

    os.environ.setdefault("OMP_NUM_THREADS", "1")
    if "GLOO_SOCKET_IFNAME" not in os.environ and any(
        name == "lo" for _, name in socket.if_nameindex()
    ):
        os.environ["GLOO_SOCKET_IFNAME"] = "lo"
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
    from b12x.comm.pcie.pcie_ep_a2a import (
        _DEFAULT_PUSH_CTAS,
        _DEFAULT_WAIT_CTAS,
        PCIeEpAllToAll,
        _resolve_default_ctas,
    )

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
    push_ctas = _resolve_default_ctas(dev, None, _DEFAULT_PUSH_CTAS)
    wait_ctas = _resolve_default_ctas(dev, None, _DEFAULT_WAIT_CTAS)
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
        obj.push_ctas = push_ctas
        obj.wait_ctas = wait_ctas
        obj.layout = layout
        obj._ipc = None
        obj._closed = False
        obj._shared_slab = None
        obj._last_dispatch_m_loc = None
        obj._peer_ptrs = torch.tensor(peer_ptrs, dtype=torch.int64, device=dev)
        obj._local_slab_ptr_int = peer_ptrs[r]
        obj._epoch_state = torch.ones((4,), dtype=torch.uint32, device=dev)
        obj._arrived = torch.zeros(
            (ep_arrived_words(layout),), dtype=torch.uint32, device=dev
        )
        obj._send_counts = torch.zeros((world,), dtype=torch.int32, device=dev)
        obj._send_peer_slot = torch.full(
            (slab_max_loc, world), -1, dtype=torch.int32, device=dev
        )
        obj._send_route_meta = torch.zeros(
            (world, slab_max_loc, layout.route_words), dtype=torch.uint32, device=dev
        )
        obj._recv_counts = torch.zeros((world,), dtype=torch.int32, device=dev)
        obj._recv_offsets = torch.zeros((world,), dtype=torch.int32, device=dev)
        obj._ep_valid_tokens = torch.zeros((1,), dtype=torch.int32, device=dev)
        obj._ep_overflow = torch.zeros((1,), dtype=torch.int32, device=dev)
        obj._default_live_table = torch.arange(
            slab_max_loc + 1, dtype=torch.int32, device=dev
        )
        if dispatch_codec == "bf16":
            obj._ep_values = torch.zeros(
                (max_ep_slab, hidden), dtype=torch.bfloat16, device=dev
            )
            obj._ep_scales = None
        else:
            obj._ep_values = torch.zeros(
                (max_ep_slab, hidden), dtype=torch.float8_e4m3fn, device=dev
            )
            obj._ep_scales = torch.zeros(
                (max_ep_slab, hidden // 32), dtype=torch.uint8, device=dev
            )
        obj._ep_topk_ids = torch.full(
            (max_ep_slab, topk), -1, dtype=torch.int32, device=dev
        )
        obj._ep_topk_weights = torch.zeros(
            (max_ep_slab, topk), dtype=torch.float32, device=dev
        )
        obj._dummy_scale = torch.zeros((1,), dtype=torch.uint8, device=dev)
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
        assert int(disps[r].overflow_tokens.item()) == 0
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


def _make_mock_cpu_ep(
    *,
    world_size: int = 4,
    rank: int = 0,
    max_local_tokens: int = 128,
    hidden_size: int = 256,
    local_experts: int = 8,
    topk: int = 6,
    dispatch_codec: str = "mxfp8",
    combine_codec: str = "bf16",
):
    from b12x.comm.pcie.pcie_ep_a2a import PCIeEpAllToAll

    lay = EpSlabLayout.build(
        world_size=world_size,
        max_local_tokens=max_local_tokens,
        hidden_size=hidden_size,
        topk=topk,
        dispatch_codec=dispatch_codec,
        combine_codec=combine_codec,
    )
    max_ep = world_size * max_local_tokens
    ep = object.__new__(PCIeEpAllToAll)
    ep.group = None
    ep.world_size = world_size
    ep.rank = rank
    ep.device = torch.device("cpu")
    ep.local_experts = local_experts
    ep.total_experts = local_experts * world_size
    ep.expert_layout = "interleaved"
    ep.interleaved = True
    ep.push_ctas = 32
    ep.wait_ctas = 32
    ep.layout = lay
    ep._ipc = None
    ep._closed = False
    ep._shared_slab = None
    ep._last_dispatch_m_loc = None
    ep._peer_ptrs = torch.zeros((world_size,), dtype=torch.int64)
    ep._local_slab_ptr_int = 256
    ep._epoch_state = torch.ones((4,), dtype=torch.uint32)
    ep._arrived = torch.zeros((ep_arrived_words(lay),), dtype=torch.uint32)
    ep._send_counts = torch.zeros((world_size,), dtype=torch.int32)
    ep._send_peer_slot = torch.full(
        (max_local_tokens, world_size), -1, dtype=torch.int32
    )
    ep._send_route_meta = torch.zeros(
        (world_size, max_local_tokens, lay.route_words), dtype=torch.uint32
    )
    ep._recv_counts = torch.zeros((world_size,), dtype=torch.int32)
    ep._recv_offsets = torch.zeros((world_size,), dtype=torch.int32)
    ep._ep_valid_tokens = torch.zeros((1,), dtype=torch.int32)
    ep._ep_overflow = torch.zeros((1,), dtype=torch.int32)
    ep._default_live_table = torch.arange(max_local_tokens + 1, dtype=torch.int32)
    if dispatch_codec == "mxfp8":
        ep._ep_values = torch.zeros((max_ep, hidden_size), dtype=torch.float8_e4m3fn)
        ep._ep_scales = torch.zeros((max_ep, hidden_size // 32), dtype=torch.uint8)
    else:
        ep._ep_values = torch.zeros((max_ep, hidden_size), dtype=torch.bfloat16)
        ep._ep_scales = None
    ep._ep_topk_ids = torch.full((max_ep, topk), -1, dtype=torch.int32)
    ep._ep_topk_weights = torch.zeros((max_ep, topk), dtype=torch.float32)
    ep._dummy_scale = torch.zeros((1,), dtype=torch.uint8)
    return ep


def test_pcie_ep_a2a_split_overlap_default_m_loc_and_hetero_combine_wait(monkeypatch):
    """Split dispatch_start/dispatch_wait and hetero combine_wait preserve active m_loc."""
    from b12x.comm.pcie import pcie_ep_a2a as mod

    captured: dict[str, tuple] = {}
    monkeypatch.setattr(mod, "current_cuda_stream", lambda: cuda.CUstream(0))
    monkeypatch.setattr(mod, "require_min_compute_sms", lambda *a, **kw: None)
    monkeypatch.setattr(mod, "make_ptr", lambda _ty, addr, *_a, **_kw: addr)
    monkeypatch.setattr(
        mod,
        "_get_compiled_route_plan",
        lambda **_kw: (lambda *a: captured.setdefault("route", a)),
    )
    monkeypatch.setattr(
        mod,
        "_get_compiled_dispatch_push",
        lambda **_kw: (lambda *a: captured.setdefault("dpush", a)),
    )
    monkeypatch.setattr(
        mod,
        "_get_compiled_dispatch_wait",
        lambda **_kw: (lambda *a: captured.setdefault("dwait", a)),
    )
    monkeypatch.setattr(
        mod,
        "_get_compiled_combine_push",
        lambda **_kw: (lambda *a: captured.setdefault("cpush", a)),
    )
    monkeypatch.setattr(
        mod,
        "_get_compiled_combine_wait",
        lambda **_kw: (lambda *a: captured.setdefault("cwait", a)),
    )

    ep = _make_mock_cpu_ep(
        world_size=4, rank=1, max_local_tokens=128, hidden_size=256, topk=6
    )
    m_small = 8
    x = torch.zeros((m_small, 256), dtype=torch.bfloat16)
    ids = torch.zeros((m_small, 6), dtype=torch.int32)
    ws = torch.ones((m_small, 6), dtype=torch.float32)

    # 1. Split-overlap dispatch_start -> dispatch_wait omitting max_local_tokens.
    ep.dispatch_start(x, ids, ws)
    assert ep._last_dispatch_m_loc == m_small
    res = ep.dispatch_wait()
    assert res.send_peer_slot.shape == (m_small, 4)
    assert res.values.shape == (4 * m_small, 256)
    assert res.overflow_tokens is ep._ep_overflow
    # dispatch_wait must pass _send_counts[rank:rank+1] as local_count_ptr and max_ep=32.
    assert captured["dwait"][1] == ep._send_counts[1:2].data_ptr()
    assert int(captured["dwait"][12]) == 4 * m_small

    # 2. Heterogeneous combine_wait omitting out, addend, and max_local_tokens must use
    #    recorded m_loc (8) rather than ep_out.shape[0] // world_size (160).
    ep_out_hetero = torch.zeros((160, 256), dtype=torch.bfloat16)
    out = ep.combine_wait(ep_out_hetero)
    assert out.shape == (m_small, 256)
    assert captured["cwait"][4] == ep._send_counts[1:2].data_ptr()
    assert int(captured["cwait"][8]) == m_small
    assert int(captured["cwait"][9]) == 160


def test_pcie_ep_a2a_capture_safety_stream_normalization_and_operand_validation(
    monkeypatch,
):
    """Preallocated live table, capture-safe combine_wait, stream normalization, and operand checks."""
    from b12x.comm.pcie import pcie_ep_a2a as mod

    seen_streams: list[object] = []
    monkeypatch.setattr(mod, "current_cuda_stream", lambda: cuda.CUstream(11))
    monkeypatch.setattr(mod, "require_min_compute_sms", lambda *a, **kw: None)
    monkeypatch.setattr(mod, "make_ptr", lambda _ty, addr, *_a, **_kw: addr)
    monkeypatch.setattr(
        mod,
        "_get_compiled_route_plan",
        lambda **_kw: (lambda *a: seen_streams.append(a[-1])),
    )
    monkeypatch.setattr(
        mod,
        "_get_compiled_dispatch_push",
        lambda **_kw: (lambda *a: seen_streams.append(a[-1])),
    )
    monkeypatch.setattr(
        mod,
        "_get_compiled_dispatch_wait",
        lambda **_kw: (lambda *a: seen_streams.append(a[-1])),
    )
    monkeypatch.setattr(
        mod,
        "_get_compiled_combine_push",
        lambda **_kw: (lambda *a: seen_streams.append(a[-1])),
    )
    monkeypatch.setattr(
        mod,
        "_get_compiled_combine_wait",
        lambda **_kw: (lambda *a: seen_streams.append(a[-1])),
    )

    ep = _make_mock_cpu_ep(
        world_size=4, rank=0, max_local_tokens=64, hidden_size=256, topk=6
    )

    # Preallocated _default_live_table returns zero-alloc views for every m_loc in 0..max_local.
    assert not hasattr(ep, "_default_live_by_m")
    base_ptr = ep._default_live_table.data_ptr()
    for m in (0, 1, 7, 32, 64):
        view = ep._resolve_live_local(m, None)
        assert view.shape == (1,)
        assert view.dtype == torch.int32
        assert int(view.item()) == m
        assert view.data_ptr() == base_ptr + m * 4

    # Stream normalization handles None, CUstream, int, and torch.cuda.Stream-like objects.
    class _FakeTorchStream:
        def __init__(self, handle: int):
            self.cuda_stream = handle

    assert isinstance(mod._resolve_cu_stream(None), cuda.CUstream)
    assert int(mod._resolve_cu_stream(None)) == 11
    assert isinstance(mod._resolve_cu_stream(cuda.CUstream(22)), cuda.CUstream)
    assert int(mod._resolve_cu_stream(cuda.CUstream(22))) == 22
    assert isinstance(mod._resolve_cu_stream(33), cuda.CUstream)
    assert int(mod._resolve_cu_stream(33)) == 33
    assert isinstance(mod._resolve_cu_stream(_FakeTorchStream(44)), cuda.CUstream)
    assert int(mod._resolve_cu_stream(_FakeTorchStream(44))) == 44

    x = torch.zeros((8, 256), dtype=torch.bfloat16)
    ids = torch.zeros((8, 6), dtype=torch.int32)
    ws = torch.ones((8, 6), dtype=torch.float32)
    ep.dispatch_start(x, ids, ws, stream=_FakeTorchStream(55))
    ep.dispatch_wait(stream=66)
    ep_out = torch.zeros((32, 256), dtype=torch.bfloat16)
    ep.combine_start(ep_out, stream=_FakeTorchStream(77))
    ep.combine_wait(ep_out, stream=88)
    assert [int(s) for s in seen_streams] == [55, 55, 66, 77, 88]
    assert all(isinstance(s, cuda.CUstream) for s in seen_streams)

    # Operand validation rejects int64 topk_ids, wrong dtype, wrong shape, non-contiguous.
    with pytest.raises(ValueError, match="topk_ids must have dtype torch.int32"):
        ep.dispatch_start(x, ids.to(torch.int64), ws)
    with pytest.raises(ValueError, match="x must have dtype torch.bfloat16"):
        ep.dispatch_start(x.float(), ids, ws)
    with pytest.raises(ValueError, match="x must be contiguous"):
        ep.dispatch_start(torch.zeros((256, 8), dtype=torch.bfloat16).t(), ids, ws)
    with pytest.raises(ValueError, match="topk_weights must have shape"):
        ep.dispatch_start(x, ids, torch.ones((4, 6), dtype=torch.float32))
    with pytest.raises(
        ValueError, match="live_local_tokens must have dtype torch.int32"
    ):
        ep.dispatch_start(
            x, ids, ws, live_local_tokens=torch.tensor([8], dtype=torch.int64)
        )
    with pytest.raises(ValueError, match="ep_out must have dtype torch.bfloat16"):
        ep.combine_start(ep_out.float())
    with pytest.raises(ValueError, match="out must have shape"):
        ep.combine_wait(
            ep_out, out=torch.zeros((4, 256), dtype=torch.bfloat16), max_local_tokens=8
        )

    # combine_wait must reject out=None during CUDA graph capture.
    monkeypatch.setattr(mod, "_is_current_stream_capturing", lambda _dev: True)
    with pytest.raises(
        RuntimeError, match="CUDA graph capture requires a caller-owned `out`"
    ):
        ep.combine_wait(ep_out, max_local_tokens=8)
    # With caller-owned out, combine_wait succeeds during capture.
    out_buf = torch.zeros((8, 256), dtype=torch.bfloat16)
    assert ep.combine_wait(ep_out, out=out_buf, max_local_tokens=8) is out_buf

    # reset_state must reject CUDA graph capture when on CUDA.
    ep.device = torch.device("cuda", 0)
    with pytest.raises(
        RuntimeError, match="cannot be called during CUDA graph capture"
    ):
        ep.reset_state()


def test_pcie_ep_a2a_init_contract_validation_and_rollback(monkeypatch):
    """__init__ validates local_experts/contract pre-slab and rolls back IPC on post-slab error."""
    from b12x.comm.pcie import pcie_ep_a2a as mod
    from b12x.comm.pcie.pcie_oneshot import _OwnedSharedBuffer

    fake_group = object()
    monkeypatch.setattr(mod.dist, "get_world_size", lambda group=None: 4)
    monkeypatch.setattr(mod.dist, "get_rank", lambda group=None: 0)

    # 1. Invalid local_experts rejected before contract/allocation.
    alloc_called = {"n": 0}
    monkeypatch.setattr(
        mod.PCIeOneshotAllReduce,
        "_allocate_shared_buffer",
        staticmethod(
            lambda *a, **kw: alloc_called.__setitem__("n", alloc_called["n"] + 1)
        ),
    )
    with pytest.raises(ValueError, match="local_experts"):
        mod.PCIeEpAllToAll(
            fake_group,
            torch.device("cuda", 0),
            max_local_tokens=64,
            hidden_size=256,
            local_experts=0,
            topk=6,
            ipc=object(),
        )
    with pytest.raises(ValueError, match="local_experts"):
        mod.PCIeEpAllToAll(
            fake_group,
            torch.device("cuda", 0),
            max_local_tokens=64,
            hidden_size=256,
            local_experts=32769,
            topk=6,
            ipc=object(),
        )
    assert alloc_called["n"] == 0

    # 2. Divergent cross-rank contract rejected before slab allocation.
    contracts_seen: list[object] = []

    def _reject_contract(*, owner, exchange_group, contract):
        contracts_seen.append(contract)
        raise RuntimeError(f"{owner} contract differs across ranks")

    monkeypatch.setattr(mod, "_require_collective_contract", _reject_contract)
    with pytest.raises(RuntimeError, match="contract differs"):
        mod.PCIeEpAllToAll(
            fake_group,
            torch.device("cuda", 0),
            max_local_tokens=64,
            hidden_size=256,
            local_experts=8,
            topk=6,
            ipc=object(),
        )
    assert len(contracts_seen) == 1
    assert alloc_called["n"] == 0

    # 3. Post-slab tensor allocation error triggers _finish_collective_runtime_setup rollback.
    rollback_calls: list[dict[str, object]] = []
    slab = _OwnedSharedBuffer(
        local_ptr=0x7000,
        peer_ptrs=(0x7000, 0x8000, 0x9000, 0xA000),
        remote_ptrs=(0x8000, 0x9000, 0xA000),
        nbytes=4096,
    )
    monkeypatch.setattr(mod, "_require_collective_contract", lambda **_kw: None)
    monkeypatch.setattr(
        mod.PCIeOneshotAllReduce,
        "_allocate_shared_buffer",
        staticmethod(lambda *a, **kw: slab),
    )

    def _boom(self):
        raise MemoryError("simulated post-slab OOM")

    def _capture_finish(**kw):
        rollback_calls.append(kw)
        kw["detach_shared_ownership"]()
        raise RuntimeError("rolled back") from kw["local_error"]

    monkeypatch.setattr(mod.PCIeEpAllToAll, "_init_runtime_tensors", _boom)
    monkeypatch.setattr(mod, "_finish_collective_runtime_setup", _capture_finish)
    with pytest.raises(RuntimeError, match="rolled back"):
        mod.PCIeEpAllToAll(
            fake_group,
            torch.device("cuda", 0),
            max_local_tokens=64,
            hidden_size=256,
            local_experts=8,
            topk=6,
            ipc=object(),
        )
    assert len(rollback_calls) == 1
    assert rollback_calls[0]["shared"] is slab
    assert isinstance(rollback_calls[0]["local_error"], MemoryError)


def test_pcie_ep_a2a_disk_cache_key_ordinal_independent_and_device_guard(monkeypatch):
    """Disk-cache keys exclude physical dev_idx while in-memory cache and device guards track device."""
    from contextlib import contextmanager

    from b12x.comm.pcie import pcie_ep_a2a as mod

    lay = EpSlabLayout.build(
        world_size=4,
        max_local_tokens=64,
        hidden_size=256,
        topk=6,
        dispatch_codec="mxfp8",
        combine_codec="bf16",
    )
    compile_specs: list[object] = []
    guarded_devices: list[torch.device] = []
    pdl_devices: list[torch.device] = []

    @contextmanager
    def _record_guard(dev):
        guarded_devices.append(dev)
        yield

    def _fake_compile(*args, compile_spec=None, **kwargs):
        compile_specs.append(compile_spec)
        return object()

    def _fake_pdl_enabled(dev):
        pdl_devices.append(dev)
        return True

    with mod._EP_A2A_CACHE_LOCK:
        saved = dict(mod._EP_A2A_CACHE)
        mod._EP_A2A_CACHE.clear()
    monkeypatch.setattr(mod, "make_ptr", lambda *a, **kw: 0)
    monkeypatch.setattr(mod, "raise_if_kernel_resolution_frozen", lambda *a, **kw: None)
    monkeypatch.setattr(mod, "_cuda_device_context", _record_guard)
    monkeypatch.setattr(mod, "_ep_a2a_pdl_enabled", _fake_pdl_enabled)
    monkeypatch.setattr(mod, "b12x_compile", _fake_compile)
    try:
        c0 = mod._get_compiled_dispatch_push(
            layout=lay, my_rank=0, device=torch.device("cuda", 0)
        )
        c1 = mod._get_compiled_dispatch_push(
            layout=lay, my_rank=0, device=torch.device("cuda", 1)
        )
        assert c0 is not c1
        assert len(compile_specs) == 2
        # Disk-cache spec keys must be identical across device ordinals 0 and 1.
        assert compile_specs[0] == compile_specs[1]
        assert guarded_devices == [torch.device("cuda", 0), torch.device("cuda", 1)]
        assert pdl_devices == [torch.device("cuda", 0), torch.device("cuda", 1)]
    finally:
        with mod._EP_A2A_CACHE_LOCK:
            mod._EP_A2A_CACHE.clear()
            mod._EP_A2A_CACHE.update(saved)


def test_ep_a2a_large_hidden_scale_loops_and_combine_bounds_ptx():
    """Verify hidden_size > 32768 (non-512 multiple) scale while-loops and combine count guard compile cleanly."""
    stream = cuda.CUstream(0)
    p_bf16 = make_ptr(BFloat16, 0, cutlass.AddressSpace.gmem, assumed_align=16)
    p_i32 = make_ptr(Int32, 0, cutlass.AddressSpace.gmem, assumed_align=16)
    p_i32_4 = make_ptr(Int32, 0, cutlass.AddressSpace.gmem, assumed_align=4)
    p_u32 = make_ptr(Uint32, 0, cutlass.AddressSpace.gmem, assumed_align=16)
    p_u8 = make_ptr(Uint8, 0, cutlass.AddressSpace.gmem, assumed_align=16)
    p_u8_256 = make_ptr(Uint8, 0, cutlass.AddressSpace.gmem, assumed_align=256)
    p_i64 = make_ptr(Int64, 0, cutlass.AddressSpace.gmem, assumed_align=16)

    # hidden_size = 32896 -> groups_k = 1028 (not divisible by 16), sc_words = 257 > 256 threads.
    lay = EpSlabLayout.build(
        world_size=2,
        max_local_tokens=32,
        hidden_size=32896,
        topk=2,
        dispatch_codec="mxfp8",
        combine_codec="mxfp8",
    )
    _compile_and_ptxas_check(
        _EpDispatchPushLaunch(layout=lay, my_rank=0),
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
        Int32(32),
        Int32(16),
        stream,
    )
    _compile_and_ptxas_check(
        _EpCombinePushLaunch(layout=lay, my_rank=0),
        p_bf16,
        p_i32,
        p_i32,
        p_i64,
        p_u32,
        p_u32,
        Int32(64),
        Int32(16),
        stream,
    )
    ptx_cw = _compile_and_ptxas_check(
        _EpCombineWaitReduceLaunch(layout=lay, my_rank=0, has_addend=False),
        p_u8_256,
        p_bf16,
        p_bf16,
        p_bf16,
        p_i32_4,
        p_i32,
        p_u32,
        p_u32,
        Int32(32),
        Int32(64),
        Int32(16),
        stream,
    )
    assert "ld.acquire.sys.global.u64" in ptx_cw
    assert re.search(r"selp\.u32\s+%r\d+,\s+4,", ptx_cw) is not None


def test_ep_a2a_combine_max_ep_tokens_bounds_ptx_and_dispatch_wait_selection(
    monkeypatch,
):
    """Verify combine push/wait PTX enforces max_ep_tokens bounds, layout flags alignment, and dispatch_wait local_count selection."""
    from b12x.comm.pcie import pcie_ep_a2a as mod
    from b12x.comm.pcie._ep_a2a_cute import _FLAG_ALIGN_BYTES, _align_up

    stream = cuda.CUstream(0)
    p_bf16 = make_ptr(BFloat16, 0, cutlass.AddressSpace.gmem, assumed_align=16)
    p_i32 = make_ptr(Int32, 0, cutlass.AddressSpace.gmem, assumed_align=16)
    p_i32_4 = make_ptr(Int32, 0, cutlass.AddressSpace.gmem, assumed_align=4)
    p_u32 = make_ptr(Uint32, 0, cutlass.AddressSpace.gmem, assumed_align=16)
    p_u8_256 = make_ptr(Uint8, 0, cutlass.AddressSpace.gmem, assumed_align=256)
    p_i64 = make_ptr(Int64, 0, cutlass.AddressSpace.gmem, assumed_align=16)

    for world_size in (2, 4, 8):
        lay_w = EpSlabLayout.build(
            world_size=world_size,
            max_local_tokens=32,
            hidden_size=256,
            topk=4,
            dispatch_codec="mxfp8",
            combine_codec="bf16",
        )
        assert lay_w.bank_stride_bytes == lay_w.dispatch_flags_offset + _align_up(
            2 * world_size * 8, _FLAG_ALIGN_BYTES
        )

    for c_codec in ("bf16", "mxfp8"):
        lay = EpSlabLayout.build(
            world_size=4,
            max_local_tokens=128,
            hidden_size=5120,
            topk=6,
            dispatch_codec="mxfp8",
            combine_codec=c_codec,
        )
        # _EpCombinePushLaunch passes max_ep_tokens as its sole 32-bit scalar
        # kernel param and clamps both the push loop and published flags against
        # (max_ep_tokens - r_off).
        ptx_cp = _compile_and_ptxas_check(
            _EpCombinePushLaunch(layout=lay, my_rank=0),
            p_bf16,
            p_i32,
            p_i32,
            p_i64,
            p_u32,
            p_u32,
            Int32(512),
            Int32(32),
            stream,
        )
        cp_reg = re.escape(
            _last_scalar_i32_param_reg(
                ptx_cp,
                label="_EpCombinePushLaunch",
                min_scalar_params=1,
                max_scalar_params=1,
            )
        )
        # 3 remote peers x 1 SMEM-cached clamp of (max_ep_tokens - r_off) shared by push + flag publish.
        sub_uses = re.findall(rf"sub\.s32\s+%r\d+,\s+{cp_reg},\s+%r\d+;", ptx_cp)
        assert len(sub_uses) >= 3, (
            f"expected >=3 max_ep_tokens clamps in combine_push, got {len(sub_uses)}"
        )

        # _EpCombineWaitReduceLaunch passes (max_local_tokens, max_ep_tokens) with
        # max_ep_tokens as the trailing 32-bit scalar param and branches directly on
        # the (t >= max_ep_tokens) predicate to skip past the local ep_out ld.global.v4.u32.
        for has_addend in (False, True):
            ptx_cw = _compile_and_ptxas_check(
                _EpCombineWaitReduceLaunch(
                    layout=lay, my_rank=0, has_addend=has_addend
                ),
                p_u8_256,
                p_bf16,
                p_bf16,
                p_bf16,
                p_i32_4,
                p_i32,
                p_u32,
                p_u32,
                Int32(128),
                Int32(512),
                Int32(32),
                stream,
            )
            # cutlass-dsl >= 4.9 drops the unused addend param when has_addend=False
            # (9 total params, trailing max_ep_tokens at _param_8); 4.8.x retains it
            # (10 total params, trailing max_ep_tokens at _param_9).
            cw_reg = _last_scalar_i32_param_reg(
                ptx_cw,
                label="_EpCombineWaitReduceLaunch",
                min_scalar_params=2,
                max_scalar_params=2,
                expected_tail_param_index=9 if has_addend else (8, 9),
            )
            _verify_combine_wait_ep_out_guard(
                ptx_cw,
                max_ep_reg=cw_reg,
                ep_out_param_index=1,
                expected_total_params=10 if has_addend else (9, 10),
                expected_ep_out_loads=2 if c_codec == "mxfp8" else 1,
            )

    # Verify KernelCompileSpec versions bumped for updated combine kernel signatures.
    recorded_specs: dict[str, object] = {}
    with mod._EP_A2A_CACHE_LOCK:
        saved_cache = dict(mod._EP_A2A_CACHE)
        mod._EP_A2A_CACHE.clear()
    monkeypatch.setattr(mod, "make_ptr", lambda *a, **kw: 0)
    monkeypatch.setattr(mod, "raise_if_kernel_resolution_frozen", lambda *a, **kw: None)
    monkeypatch.setattr(
        mod,
        "b12x_compile",
        lambda *a, compile_spec=None, **kw: recorded_specs.setdefault(
            compile_spec.kernel_id, compile_spec
        ),
    )
    try:
        lay_s = EpSlabLayout.build(
            world_size=4,
            max_local_tokens=32,
            hidden_size=256,
            topk=4,
            dispatch_codec="mxfp8",
            combine_codec="bf16",
        )
        mod._get_compiled_dispatch_wait(
            layout=lay_s, my_rank=0, device=torch.device("cpu")
        )
        mod._get_compiled_combine_push(
            layout=lay_s, my_rank=0, device=torch.device("cpu")
        )
        mod._get_compiled_combine_wait(
            layout=lay_s, my_rank=0, has_addend=False, device=torch.device("cpu")
        )
        assert recorded_specs["comm.pcie_ep_dispatch_wait"].version == 9
        assert recorded_specs["comm.pcie_ep_combine_push"].version == 10
        assert recorded_specs["comm.pcie_ep_combine_wait"].version == 10
    finally:
        with mod._EP_A2A_CACHE_LOCK:
            mod._EP_A2A_CACHE.clear()
            mod._EP_A2A_CACHE.update(saved_cache)

    # Verify CPU dispatch/combine launch arguments for max_ep_tokens < m_loc (8 and 0)
    # and simplified dispatch_wait local_count selection.
    calls: list[tuple[str, tuple]] = []
    monkeypatch.setattr(mod, "current_cuda_stream", lambda: cuda.CUstream(0))
    monkeypatch.setattr(mod, "require_min_compute_sms", lambda *a, **kw: None)
    monkeypatch.setattr(mod, "make_ptr", lambda _ty, addr, *_a, **_kw: addr)
    monkeypatch.setattr(
        mod,
        "_get_compiled_route_plan",
        lambda **_kw: (lambda *a: calls.append(("route", a))),
    )
    monkeypatch.setattr(
        mod,
        "_get_compiled_dispatch_push",
        lambda **_kw: (lambda *a: calls.append(("dpush", a))),
    )
    monkeypatch.setattr(
        mod,
        "_get_compiled_dispatch_wait",
        lambda **_kw: (lambda *a: calls.append(("dwait", a))),
    )
    monkeypatch.setattr(
        mod,
        "_get_compiled_combine_push",
        lambda **_kw: (lambda *a: calls.append(("cpush", a))),
    )
    monkeypatch.setattr(
        mod,
        "_get_compiled_combine_wait",
        lambda **_kw: (lambda *a: calls.append(("cwait", a))),
    )

    ep = _make_mock_cpu_ep(
        world_size=4, rank=0, max_local_tokens=64, hidden_size=256, topk=4
    )
    live_ext = torch.tensor([11], dtype=torch.int32)
    # When _last_dispatch_m_loc is None and live_local_tokens is passed, use live_ext.
    ep.dispatch_wait(live_local_tokens=live_ext, max_local_tokens=16, max_ep_tokens=8)
    assert calls[-1][0] == "dwait"
    assert calls[-1][1][1] == live_ext.data_ptr()
    # Once _last_dispatch_m_loc is recorded, dispatch_wait prefers _send_counts[rank:rank+1].
    ep.dispatch_wait(live_local_tokens=live_ext, max_local_tokens=16, max_ep_tokens=8)
    assert calls[-1][1][1] == ep._send_counts[0:1].data_ptr()

    x = torch.zeros((16, 256), dtype=torch.bfloat16)
    ids = torch.zeros((16, 4), dtype=torch.int32)
    ws = torch.ones((16, 4), dtype=torch.float32)
    for trunc_ep in (8, 0):
        calls.clear()
        res = ep.dispatch(x, ids, ws, max_local_tokens=16, max_ep_tokens=trunc_ep)
        assert res.values.shape == (trunc_ep, 256)
        ep_out = torch.empty((trunc_ep, 256), dtype=torch.bfloat16)
        out = ep.combine(ep_out)
        assert out.shape == (16, 256)
        by_name = dict(calls)
        assert int(by_name["cpush"][6]) == trunc_ep
        assert int(by_name["cwait"][8]) == 16
        assert int(by_name["cwait"][9]) == trunc_ep


def test_ep_a2a_cross_stream_event_sync_and_same_stream_skip(monkeypatch):
    """Cross-stream *_start -> *_wait syncs via preallocated events; same-stream skips waits."""
    from b12x.comm.pcie import pcie_ep_a2a as mod

    trace: list[tuple[str, object]] = []
    monkeypatch.setattr(mod, "require_min_compute_sms", lambda *a, **kw: None)
    monkeypatch.setattr(mod, "make_ptr", lambda _ty, addr, *_a, **_kw: addr)
    monkeypatch.setattr(
        mod,
        "_record_cuda_event",
        lambda ev, st: trace.append(("record", ev, int(st))),
    )
    monkeypatch.setattr(
        mod,
        "_wait_cuda_event",
        lambda st, ev: trace.append(("wait", int(st), ev)),
    )
    monkeypatch.setattr(
        mod,
        "_destroy_cuda_event",
        lambda ev: trace.append(("destroy", ev)),
    )
    monkeypatch.setattr(
        mod,
        "_get_compiled_route_plan",
        lambda **_kw: (lambda *a: trace.append(("route", int(a[-1])))),
    )
    monkeypatch.setattr(
        mod,
        "_get_compiled_dispatch_push",
        lambda **_kw: (lambda *a: trace.append(("dpush", int(a[-1])))),
    )
    monkeypatch.setattr(
        mod,
        "_get_compiled_dispatch_wait",
        lambda **_kw: (lambda *a: trace.append(("dwait", int(a[-1])))),
    )
    monkeypatch.setattr(
        mod,
        "_get_compiled_combine_push",
        lambda **_kw: (lambda *a: trace.append(("cpush", int(a[-1])))),
    )
    monkeypatch.setattr(
        mod,
        "_get_compiled_combine_wait",
        lambda **_kw: (lambda *a: trace.append(("cwait", int(a[-1])))),
    )

    ep = _make_mock_cpu_ep(
        world_size=4, rank=0, max_local_tokens=32, hidden_size=256, topk=4
    )
    ep._dispatch_start_event = "EV_DISP"
    ep._combine_start_event = "EV_COMB"
    ep._dispatch_start_stream_int = None
    ep._combine_start_stream_int = None

    x = torch.zeros((16, 256), dtype=torch.bfloat16)
    ids = torch.zeros((16, 4), dtype=torch.int32)
    ws = torch.ones((16, 4), dtype=torch.float32)
    ep_out = torch.zeros((64, 256), dtype=torch.bfloat16)

    s_aux = cuda.CUstream(0x1110)
    s_main = cuda.CUstream(0x2220)

    # 1. Cross-stream dispatch_start(aux) -> dispatch_wait(main): wait BEFORE dwait.
    trace.clear()
    ep.dispatch_start(x, ids, ws, stream=s_aux)
    ep.dispatch_wait(max_local_tokens=16, max_ep_tokens=64, stream=s_main)
    assert trace == [
        ("route", 0x1110),
        ("dpush", 0x1110),
        ("record", "EV_DISP", 0x1110),
        ("wait", 0x2220, "EV_DISP"),
        ("dwait", 0x2220),
    ]

    # 2. Cross-stream combine_start(aux) -> combine_wait(main): wait BEFORE cwait so the
    #    spin-wait combine kernel cannot starve local combine_start across streams or race on ep_out.
    trace.clear()
    ep.combine_start(ep_out, stream=s_aux)
    ep.combine_wait(ep_out, max_local_tokens=16, stream=s_main)
    assert trace == [
        ("cpush", 0x1110),
        ("record", "EV_COMB", 0x1110),
        ("wait", 0x2220, "EV_COMB"),
        ("cwait", 0x2220),
    ]

    # 3. Same-stream dispatch + combine: zero cuStreamWaitEvent waits.
    trace.clear()
    ep.dispatch(x, ids, ws, max_local_tokens=16, max_ep_tokens=64, stream=s_main)
    ep.combine(ep_out, max_local_tokens=16, stream=s_main)
    assert [t for t in trace if t[0] == "wait"] == []
    assert ("record", "EV_DISP", 0x2220) in trace
    assert ("record", "EV_COMB", 0x2220) in trace

    # 4. Event cleanup on destroy is idempotent and destroys all events even if the first raises.
    trace.clear()
    ep._destroy_sync_events()
    ep._destroy_sync_events()
    assert trace == [("destroy", "EV_DISP"), ("destroy", "EV_COMB")]
    assert ep._dispatch_start_event is None
    assert ep._combine_start_event is None

    ep._dispatch_start_event = "EV_FAIL"
    ep._combine_start_event = "EV_STILL_CLEANED"
    destroyed_on_err: list[object] = []

    def _fail_first_destroy(ev):
        destroyed_on_err.append(ev)
        if ev == "EV_FAIL":
            raise RuntimeError("boom")

    monkeypatch.setattr(mod, "_destroy_cuda_event", _fail_first_destroy)
    with pytest.raises(RuntimeError, match="boom"):
        ep._destroy_sync_events()
    assert destroyed_on_err == ["EV_FAIL", "EV_STILL_CLEANED"]
    assert ep._dispatch_start_event is None
    assert ep._combine_start_event is None

    # 5. Alias init cleans up already-created CUDA sync events if a later event creation fails.
    fake_ipc, _, _, _ = _patch_cpu_ep_runtime_init(monkeypatch, world_size=4, rank=0)
    monkeypatch.setattr(mod.torch.cuda, "is_available", lambda: True)
    fake_group = object()
    owner = mod.PCIeEpAllToAll(
        fake_group,
        torch.device("cuda", 0),
        max_local_tokens=32,
        hidden_size=256,
        local_experts=8,
        topk=4,
        ipc=fake_ipc,
    )
    created_alias_events: list[str] = []
    destroyed_alias_events: list[str] = []

    def _create_second_fails():
        if not created_alias_events:
            created_alias_events.append("ALIAS_EV_0")
            return "ALIAS_EV_0"
        raise RuntimeError("cuEventCreate failed")

    monkeypatch.setattr(mod, "_create_cuda_event", _create_second_fails)
    monkeypatch.setattr(
        mod, "_destroy_cuda_event", lambda ev: destroyed_alias_events.append(ev)
    )
    with pytest.raises(RuntimeError, match="cuEventCreate failed"):
        mod.PCIeEpAllToAll(
            fake_group,
            torch.device("cuda", 0),
            max_local_tokens=16,
            hidden_size=256,
            local_experts=8,
            topk=4,
            alias_from=owner,
        )
    assert destroyed_alias_events == ["ALIAS_EV_0"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_pcie_ep_a2a_cross_stream_cuda_events_and_graph_capture_sm120():
    """Verify real CUDA driver event sync on cross-stream *_start -> *_wait eagerly and in CUDA graphs."""
    if torch.cuda.get_device_capability()[0] < 12:
        pytest.skip("SM120 required")
    from b12x.comm.pcie.pcie_ep_a2a import (
        _DEFAULT_PUSH_CTAS,
        _DEFAULT_WAIT_CTAS,
        PCIeEpAllToAll,
        _create_cuda_event,
        _resolve_default_ctas,
    )

    dev = torch.device("cuda:0")
    world, m_cap, m_loc, hidden, topk, local_e = 4, 32, 16, 256, 2, 4
    layout = EpSlabLayout.build(
        world_size=world,
        max_local_tokens=m_cap,
        hidden_size=hidden,
        topk=topk,
        dispatch_codec="bf16",
        combine_codec="bf16",
    )
    slabs = [
        torch.zeros(layout.total_slab_bytes, dtype=torch.uint8, device=dev)
        for _ in range(world)
    ]
    peer_ptrs = [s.data_ptr() for s in slabs]
    push_ctas = _resolve_default_ctas(dev, None, _DEFAULT_PUSH_CTAS)
    wait_ctas = _resolve_default_ctas(dev, None, _DEFAULT_WAIT_CTAS)
    ranks: list[PCIeEpAllToAll] = []
    try:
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
            obj.push_ctas = push_ctas
            obj.wait_ctas = wait_ctas
            obj.layout = layout
            obj._ipc = None
            obj._closed = False
            obj._shared_slab = None
            obj._last_dispatch_m_loc = None
            obj._dispatch_start_event = _create_cuda_event()
            obj._combine_start_event = _create_cuda_event()
            obj._dispatch_start_stream_int = None
            obj._combine_start_stream_int = None
            obj._peer_ptrs = torch.tensor(peer_ptrs, dtype=torch.int64, device=dev)
            obj._local_slab_ptr_int = peer_ptrs[r]
            obj._epoch_state = torch.ones((4,), dtype=torch.uint32, device=dev)
            obj._arrived = torch.zeros(
                (4 * layout.num_banks,), dtype=torch.uint32, device=dev
            )
            max_ep_cap = world * m_cap
            obj._send_counts = torch.zeros((world,), dtype=torch.int32, device=dev)
            obj._send_peer_slot = torch.full(
                (m_cap, world), -1, dtype=torch.int32, device=dev
            )
            obj._send_route_meta = torch.zeros(
                (world, m_cap, layout.route_words), dtype=torch.uint32, device=dev
            )
            obj._recv_counts = torch.zeros((world,), dtype=torch.int32, device=dev)
            obj._recv_offsets = torch.zeros((world,), dtype=torch.int32, device=dev)
            obj._ep_valid_tokens = torch.zeros((1,), dtype=torch.int32, device=dev)
            obj._ep_overflow = torch.zeros((1,), dtype=torch.int32, device=dev)
            obj._default_live_table = torch.arange(
                m_cap + 1, dtype=torch.int32, device=dev
            )
            obj._ep_values = torch.zeros(
                (max_ep_cap, hidden), dtype=torch.bfloat16, device=dev
            )
            obj._ep_scales = None
            obj._ep_topk_ids = torch.full(
                (max_ep_cap, topk), -1, dtype=torch.int32, device=dev
            )
            obj._ep_topk_weights = torch.zeros(
                (max_ep_cap, topk), dtype=torch.float32, device=dev
            )
            obj._dummy_scale = torch.zeros((1,), dtype=torch.uint8, device=dev)
            obj._compile_all(has_addend=True)
            ranks.append(obj)

        g = torch.Generator().manual_seed(777)
        xs = [
            torch.randn((m_loc, hidden), generator=g, dtype=torch.bfloat16).to(dev)
            for _ in range(world)
        ]
        adds = [
            torch.randn((m_loc, hidden), generator=g, dtype=torch.bfloat16).to(dev)
            for _ in range(world)
        ]
        ids = [
            torch.randint(
                0, local_e * world, (m_loc, topk), generator=g, dtype=torch.int32
            ).to(dev)
            for _ in range(world)
        ]
        ws = [
            torch.softmax(torch.randn((m_loc, topk), generator=g), dim=-1).to(dev)
            for _ in range(world)
        ]

        def _identity_moe(res):
            out = torch.zeros_like(res.values)
            valid = (res.topk_ids >= 0).float()
            scale = (res.topk_weights * valid).sum(dim=-1, keepdim=True)
            out.copy_((res.values.float() * scale).to(torch.bfloat16))
            return out

        def _ref_expert(_r, x_in, t_ids, t_w):
            valid = (t_ids >= 0).float()
            scale = (t_w * valid).sum(dim=-1, keepdim=True)
            return (x_in.float() * scale).to(torch.bfloat16)

        refs, _ = ep_all_to_all_reference(
            [x.cpu() for x in xs],
            [i.cpu() for i in ids],
            [w.cpu() for w in ws],
            _ref_expert,
            local_experts=local_e,
            expert_layout="interleaved",
            dispatch_codec="bf16",
            combine_codec="bf16",
            rank_addends=[a.cpu() for a in adds],
        )

        aux_stream = torch.cuda.Stream(device=dev)
        main_stream = torch.cuda.Stream(device=dev)
        ev_handoff = torch.cuda.Event()

        # 1. Eager cross-stream split overlap across 4 rounds (no manual aux->main event).
        with torch.cuda.stream(main_stream):
            for _ in range(4):
                ev_handoff.record(main_stream)
                aux_stream.wait_event(ev_handoff)
                for r in range(world):
                    ranks[r].dispatch_start(xs[r], ids[r], ws[r], stream=aux_stream)
                res_list = [
                    ranks[r].dispatch_wait(stream=main_stream) for r in range(world)
                ]
                ep_outs = [_identity_moe(res) for res in res_list]
                ev_handoff.record(main_stream)
                aux_stream.wait_event(ev_handoff)
                for r in range(world):
                    ranks[r].combine_start(ep_outs[r], stream=aux_stream)
                outs = [
                    ranks[r].combine_wait(
                        ep_outs[r], addend=adds[r], stream=main_stream
                    )
                    for r in range(world)
                ]
        torch.cuda.synchronize(dev)
        for r in range(world):
            assert torch.allclose(outs[r].cpu(), refs[r], atol=1e-2, rtol=1e-2)

        # 2. CUDA Graph capture & replay using built-in cross-stream event joins (no manual aux->cap event).
        g_outs = [
            torch.empty((m_loc, hidden), dtype=torch.bfloat16, device=dev)
            for _ in range(world)
        ]
        ev_cap_d = torch.cuda.Event()
        ev_cap_c = torch.cuda.Event()

        def _capture_round():
            ev_cap_d.record(main_stream)
            aux_stream.wait_event(ev_cap_d)
            for r in range(world):
                ranks[r].dispatch_start(xs[r], ids[r], ws[r], stream=aux_stream)
            res_list = [
                ranks[r].dispatch_wait(stream=main_stream) for r in range(world)
            ]
            ep_outs = [_identity_moe(res) for res in res_list]
            ev_cap_c.record(main_stream)
            aux_stream.wait_event(ev_cap_c)
            for r in range(world):
                ranks[r].combine_start(ep_outs[r], stream=aux_stream)
            for r in range(world):
                ranks[r].combine_wait(
                    ep_outs[r], out=g_outs[r], addend=adds[r], stream=main_stream
                )

        graph = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(graph, stream=main_stream):
                _capture_round()
            for _ in range(3):
                for buf in g_outs:
                    buf.zero_()
                graph.replay()
            torch.cuda.synchronize(dev)
            for r in range(world):
                assert torch.allclose(g_outs[r].cpu(), refs[r], atol=1e-2, rtol=1e-2)
        finally:
            graph.reset()
    finally:
        for obj in ranks:
            obj._destroy_sync_events()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "dispatch_codec,combine_codec",
    [
        ("mxfp8", "bf16"),
        ("mxfp8", "mxfp8"),
        ("bf16", "bf16"),
    ],
)
def test_pcie_ep_a2a_local_token_truncation_and_combine_push_clamp_sm120(
    dispatch_codec: str, combine_codec: str
):
    """Exercise max_ep_tokens < m_loc (8 and 0) and combine_start max_ep clamping on SM120 without OOB reads."""
    if torch.cuda.get_device_capability()[0] < 12:
        pytest.skip("SM120 required")
    from b12x.comm.pcie.pcie_ep_a2a import (
        _DEFAULT_PUSH_CTAS,
        _DEFAULT_WAIT_CTAS,
        PCIeEpAllToAll,
        _resolve_default_ctas,
    )

    dev = torch.device("cuda:0")
    world, m_cap, m_loc, hidden, topk, local_e = 4, 32, 16, 256, 2, 4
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
    push_ctas = _resolve_default_ctas(dev, None, _DEFAULT_PUSH_CTAS)
    wait_ctas = _resolve_default_ctas(dev, None, _DEFAULT_WAIT_CTAS)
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
        obj.push_ctas = push_ctas
        obj.wait_ctas = wait_ctas
        obj.layout = layout
        obj._ipc = None
        obj._closed = False
        obj._shared_slab = None
        obj._last_dispatch_m_loc = None
        obj._peer_ptrs = torch.tensor(peer_ptrs, dtype=torch.int64, device=dev)
        obj._local_slab_ptr_int = peer_ptrs[r]
        obj._epoch_state = torch.ones((4,), dtype=torch.uint32, device=dev)
        obj._arrived = torch.zeros(
            (ep_arrived_words(layout),), dtype=torch.uint32, device=dev
        )
        max_ep_cap = world * m_cap
        obj._send_counts = torch.zeros((world,), dtype=torch.int32, device=dev)
        obj._send_peer_slot = torch.full(
            (m_cap, world), -1, dtype=torch.int32, device=dev
        )
        obj._send_route_meta = torch.zeros(
            (world, m_cap, layout.route_words), dtype=torch.uint32, device=dev
        )
        obj._recv_counts = torch.zeros((world,), dtype=torch.int32, device=dev)
        obj._recv_offsets = torch.zeros((world,), dtype=torch.int32, device=dev)
        obj._ep_valid_tokens = torch.zeros((1,), dtype=torch.int32, device=dev)
        obj._ep_overflow = torch.zeros((1,), dtype=torch.int32, device=dev)
        obj._default_live_table = torch.arange(m_cap + 1, dtype=torch.int32, device=dev)
        if dispatch_codec == "mxfp8":
            obj._ep_values = torch.zeros(
                (max_ep_cap, hidden), dtype=torch.float8_e4m3fn, device=dev
            )
            obj._ep_scales = torch.zeros(
                (max_ep_cap, hidden // 32), dtype=torch.uint8, device=dev
            )
        else:
            obj._ep_values = torch.zeros(
                (max_ep_cap, hidden), dtype=torch.bfloat16, device=dev
            )
            obj._ep_scales = None
        obj._ep_topk_ids = torch.full(
            (max_ep_cap, topk), -1, dtype=torch.int32, device=dev
        )
        obj._ep_topk_weights = torch.zeros(
            (max_ep_cap, topk), dtype=torch.float32, device=dev
        )
        obj._dummy_scale = torch.zeros((1,), dtype=torch.uint8, device=dev)
        obj.prime(has_addend=True)
        obj.prime(has_addend=False)
        ranks.append(obj)
    torch.cuda.synchronize()

    # Every token on rank r routes to local expert r and remote peer (r + 1) % world.
    xs = [
        torch.ones((m_loc, hidden), dtype=torch.bfloat16, device=dev)
        for _ in range(world)
    ]
    adds = [
        torch.full((m_loc, hidden), 0.25, dtype=torch.bfloat16, device=dev)
        for _ in range(world)
    ]
    ids_list = [
        torch.stack(
            [
                torch.full((m_loc,), r, dtype=torch.int32, device=dev),
                torch.full((m_loc,), (r + 1) % world, dtype=torch.int32, device=dev),
            ],
            dim=-1,
        ).contiguous()
        for r in range(world)
    ]
    w_list = [
        torch.full((m_loc, topk), 0.5, dtype=torch.float32, device=dev)
        for _ in range(world)
    ]

    # Case 1 & 2: Local-token truncation on rank 0 with max_ep_tokens = 8 and 0 (< m_loc = 16),
    # with and without addend, while peers run full max_ep = 64 and return remote partials (1.0).
    for trunc_ep in (8, 0):
        for use_addend in (True, False):
            for r in range(world):
                ranks[r].dispatch_start(
                    xs[r], ids_list[r], w_list[r], max_local_tokens=m_loc
                )
            max_eps = [trunc_ep if r == 0 else world * m_loc for r in range(world)]
            disps = [
                ranks[r].dispatch_wait(max_local_tokens=m_loc, max_ep_tokens=max_eps[r])
                for r in range(world)
            ]
            assert disps[0].values.shape == (trunc_ep, hidden)
            assert int(disps[0].num_valid_tokens.item()) == trunc_ep
            assert int(disps[0].recv_counts[0].item()) == trunc_ep
            assert int(disps[0].overflow_tokens.item()) == (m_loc - trunc_ep) + m_loc

            ep_outs = [
                torch.full((trunc_ep, hidden), 2.0, dtype=torch.bfloat16, device=dev)
                if r == 0
                else torch.full(
                    (max_eps[r], hidden), 1.0, dtype=torch.bfloat16, device=dev
                )
                for r in range(world)
            ]
            for r in range(world):
                ranks[r].combine_start(ep_outs[r], max_ep_tokens=max_eps[r])
            outs = [
                ranks[r].combine_wait(
                    ep_outs[r],
                    addend=adds[r] if use_addend else None,
                    max_local_tokens=m_loc,
                    max_ep_tokens=max_eps[r],
                )
                for r in range(world)
            ]
            torch.cuda.synchronize()
            add_val = 0.25 if use_addend else 0.0
            if trunc_ep > 0:
                assert torch.equal(
                    outs[0][:trunc_ep],
                    torch.full(
                        (trunc_ep, hidden),
                        2.0 + 1.0 + add_val,
                        dtype=torch.bfloat16,
                        device=dev,
                    ),
                )
            assert torch.equal(
                outs[0][trunc_ep:],
                torch.full(
                    (m_loc - trunc_ep, hidden),
                    1.0 + add_val,
                    dtype=torch.bfloat16,
                    device=dev,
                ),
            )
            # Rank 3 routed to rank 0 (which dropped remote tokens -> cnt_r == 0).
            assert torch.equal(
                outs[world - 1],
                torch.full(
                    (m_loc, hidden), 1.0 + add_val, dtype=torch.bfloat16, device=dev
                ),
            )

    # Case 3: _EpCombinePushLaunch clamps ep_out reads and published cnt_r when
    # combine_start receives fewer rows than the prior dispatch_wait.
    ep_four = torch.full((world * m_loc, hidden), 4.0, dtype=torch.bfloat16, device=dev)
    for _ in range(2):
        for r in range(world):
            ranks[r].dispatch_start(
                xs[r], ids_list[r], w_list[r], max_local_tokens=m_loc
            )
        for r in range(world):
            ranks[r].dispatch_wait(max_local_tokens=m_loc, max_ep_tokens=world * m_loc)
        for r in range(world):
            ranks[r].combine_start(ep_four, max_ep_tokens=world * m_loc)
        for r in range(world):
            ranks[r].combine_wait(
                ep_four, max_local_tokens=m_loc, max_ep_tokens=world * m_loc
            )
    torch.cuda.synchronize()

    ep_zero = torch.zeros((world * m_loc, hidden), dtype=torch.bfloat16, device=dev)
    for comb_ep_rank1, expected_slots in ((20, 4), (0, 0)):
        for r in range(world):
            ranks[r].dispatch_start(
                xs[r], ids_list[r], w_list[r], max_local_tokens=m_loc
            )
        disps = [
            ranks[r].dispatch_wait(max_local_tokens=m_loc, max_ep_tokens=world * m_loc)
            for r in range(world)
        ]
        # Rank 1 placed rank 0's 16 remote tokens at rows [16..31].
        assert int(disps[1].recv_offsets[0].item()) == m_loc
        assert int(disps[1].recv_counts[0].item()) == m_loc
        ep_rank1_small = torch.full(
            (comb_ep_rank1, hidden), 1.0, dtype=torch.bfloat16, device=dev
        )
        for r in range(world):
            if r == 1:
                ranks[r].combine_start(ep_rank1_small, max_ep_tokens=comb_ep_rank1)
            else:
                ranks[r].combine_start(ep_zero, max_ep_tokens=world * m_loc)
        outs = []
        for r in range(world):
            if r == 1:
                outs.append(
                    ranks[r].combine_wait(
                        ep_rank1_small,
                        max_local_tokens=m_loc,
                        max_ep_tokens=comb_ep_rank1,
                    )
                )
            else:
                outs.append(
                    ranks[r].combine_wait(
                        ep_zero, max_local_tokens=m_loc, max_ep_tokens=world * m_loc
                    )
                )
        torch.cuda.synchronize()
        if expected_slots > 0:
            assert torch.equal(
                outs[0][:expected_slots],
                torch.ones((expected_slots, hidden), dtype=torch.bfloat16, device=dev),
            )
        # Dropped slots must be 0.0 and never read stale 4.0 from the primed combine slab.
        assert torch.equal(
            outs[0][expected_slots:],
            torch.zeros(
                (m_loc - expected_slots, hidden), dtype=torch.bfloat16, device=dev
            ),
        )


def _gloo_ep_reset_worker(rank: int, world: int, port: int, q) -> None:
    import socket

    import torch.distributed as dist

    from b12x.comm.pcie.pcie_oneshot import _OwnedSharedBuffer

    os.environ.setdefault("OMP_NUM_THREADS", "1")
    if "GLOO_SOCKET_IFNAME" not in os.environ and any(
        name == "lo" for _, name in socket.if_nameindex()
    ):
        os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    dist.init_process_group(
        "gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world,
    )
    try:
        events: list[str] = []

        class _RecIPC:
            def cudaMemset(self, ptr: int, value: int, count: int) -> None:
                events.append(f"memset:{hex(ptr)}:{value}:{count}")

        ep = _make_mock_cpu_ep(
            world_size=world, rank=rank, max_local_tokens=16, hidden_size=128, topk=2
        )
        ep.group = dist.group.WORLD
        ep._ipc = _RecIPC()
        local_ptr = 0x5000 + rank
        remote_ptr = 0x6000 + (1 - rank)
        ep._shared_slab = _OwnedSharedBuffer(
            local_ptr=local_ptr,
            peer_ptrs=(local_ptr, remote_ptr) if rank == 0 else (remote_ptr, local_ptr),
            remote_ptrs=(remote_ptr,),
            nbytes=4096,
        )
        ep._epoch_state.fill_(9)
        ep._ep_overflow.fill_(3)
        ep._last_dispatch_m_loc = 7
        if rank == 0:
            time.sleep(0.05)
        ep.reset_state()
        assert torch.equal(ep._epoch_state, torch.ones((4,), dtype=torch.uint32))
        assert int(ep._ep_overflow.item()) == 0
        assert ep._last_dispatch_m_loc is None
        q.put((rank, events))
    finally:
        dist.destroy_process_group()


def test_pcie_ep_a2a_gloo_multiprocess_coordinated_reset_state():
    """Verify real 2-rank Gloo coordinated reset_state completes cleanly under rank skew."""
    import multiprocessing as mp
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [
        ctx.Process(target=_gloo_ep_reset_worker, args=(rank, 2, port, q))
        for rank in range(2)
    ]
    for p in procs:
        p.start()
    deadline = time.monotonic() + 90.0
    try:
        for p in procs:
            remaining = max(1.0, deadline - time.monotonic())
            p.join(timeout=remaining)
            assert p.exitcode == 0, f"gloo reset worker exitcode={p.exitcode}"
        results = sorted(q.get(timeout=10) for _ in range(2))
    finally:
        for p in procs:
            if p.is_alive():
                p.terminate()
                p.join(timeout=5)
    assert results == [
        (0, ["memset:0x5000:0:4096"]),
        (1, ["memset:0x5001:0:4096"]),
    ]


def _multigpu_ep_a2a_expert_fn(
    _rank: int, x_in: torch.Tensor, local_ids: torch.Tensor, local_w: torch.Tensor
) -> torch.Tensor:
    valid = (local_ids >= 0).float()
    scale = (valid * local_w * (1.0 + 0.01 * local_ids.clamp(min=0).float())).sum(
        dim=-1, keepdim=True
    )
    return (x_in.float() * scale).to(torch.bfloat16)


def _multigpu_ep_a2a_make_inputs(
    *,
    step: int,
    world_size: int,
    m_rows: int,
    hidden: int,
    total_experts: int,
    topk: int,
):
    gen = torch.Generator(device="cpu").manual_seed(20260 + step * 97)
    xs, adds, ids_list, w_list = [], [], [], []
    for _ in range(world_size):
        x = (
            torch.randn((m_rows, hidden), dtype=torch.bfloat16, generator=gen) * 0.5
        ).contiguous()
        add = (
            torch.randn((m_rows, hidden), dtype=torch.bfloat16, generator=gen) * 0.2
        ).contiguous()
        scores = torch.randn((m_rows, total_experts), generator=gen)
        tv, ti = torch.topk(scores, topk, dim=-1)
        ids = ti.to(torch.int32).contiguous()
        ws = torch.softmax(tv, dim=-1).float().contiguous()
        xs.append(x)
        adds.append(add)
        ids_list.append(ids)
        w_list.append(ws)
    return xs, adds, ids_list, w_list


def _gpu_readback_checksum_cpu(seq: int, vals: list[int]) -> int:
    acc = (seq * 1664525 + 1013904223) & 0x7FFFFFFF
    for v in vals:
        acc = (acc * 1664525 + (int(v) & 0xFFFFFFFF) + 1013904223) & 0x7FFFFFFF
    return acc


def _i32_bits_to_f32(bits: int) -> float:
    import struct

    return struct.unpack("<f", struct.pack("<I", int(bits) & 0xFFFFFFFF))[0]


class _SafeGpuReadback:
    """Relaxed-ordering-safe D2H readback for multi-GPU test verdicts.

    On PCIe hosts with relaxed ordering enabled, Copy Engine D2H writes into
    reused pageable bounce buffers (``.cpu()``) or PyTorch's reused 4-byte
    scalar slot (``.item()``, ``.all()``, ``torch.equal``, ``torch.allclose``)
    can reach host RAM after ``cudaStreamSynchronize`` returns, exposing stale
    bytes from an earlier transfer.

    This helper computes verdicts on GPU, frames ``[seq, *vals, checksum]`` as
    contiguous ``int64`` on device, copies into fresh sentinel-filled pinned
    host buffers, and validates the monotonic sequence tag, GPU-computed
    checksum, and a second independent pinned read (retrying briefly if a
    relaxed-ordered DMA write is still draining to host RAM).
    """

    def __init__(self, device: torch.device) -> None:
        self._device = device
        self._seq = 0x5A00_0001

    def _next_seq(self) -> int:
        seq = self._seq
        self._seq = 1 if seq >= 0x7FFF_FFFE else seq + 1
        return seq

    def read_i64(self, gpu_vals: torch.Tensor, *, max_attempts: int = 64) -> list[int]:
        import time

        vals_1d = gpu_vals.reshape(-1).to(dtype=torch.int64, device=self._device)
        n = int(vals_1d.numel())
        seq = self._next_seq()
        sentinel = seq ^ 0x3C3C_3C3C

        acc = torch.full(
            (1,),
            (seq * 1664525 + 1013904223) & 0x7FFFFFFF,
            dtype=torch.int64,
            device=self._device,
        )
        for i in range(n):
            acc = (
                acc * 1664525 + (vals_1d[i : i + 1] & 0xFFFFFFFF) + 1013904223
            ) & 0x7FFFFFFF
        seq_t = torch.tensor([seq], dtype=torch.int64, device=self._device)
        framed = torch.cat([seq_t, vals_1d, acc], dim=0).contiguous()

        use_cuda = self._device.type == "cuda"
        host_a = torch.empty((n + 2,), dtype=torch.int64, pin_memory=use_cuda)
        host_b = torch.empty((n + 2,), dtype=torch.int64, pin_memory=use_cuda)

        last_a: list[int] = []
        last_b: list[int] = []
        for attempt in range(max_attempts):
            host_a.fill_(sentinel)
            host_b.fill_(sentinel)
            if use_cuda:
                torch.cuda.synchronize(self._device)
            host_a.copy_(framed, non_blocking=False)
            if use_cuda:
                torch.cuda.synchronize(self._device)
            host_b.copy_(framed, non_blocking=False)
            if use_cuda:
                torch.cuda.synchronize(self._device)
            la = host_a.tolist()
            lb = host_b.tolist()
            last_a, last_b = la, lb
            if la == lb and la[0] == seq:
                payload = la[1:-1]
                if la[-1] == _gpu_readback_checksum_cpu(seq, payload):
                    return payload
            time.sleep(0.0005 * (attempt + 1))

        raise RuntimeError(
            f"_SafeGpuReadback failed validation after {max_attempts} attempts "
            f"(seq={seq:#x}, host_a={last_a}, host_b={last_b})"
        )

    def read_bool(self, cond: torch.Tensor) -> bool:
        return self.read_i64(cond.to(torch.int64).reshape(1))[0] != 0

    def read_f32_scalar(self, val: torch.Tensor) -> float:
        bits = self.read_i64(val.reshape(1).to(torch.float32).view(torch.int32))[0]
        return _i32_bits_to_f32(bits)


def test_safe_gpu_readback_checksum_and_retry(monkeypatch):
    """Verify _SafeGpuReadback validates framing/checksum and retries transient stale copies."""
    rb = _SafeGpuReadback(torch.device("cpu"))
    vals = torch.tensor([0, 16, -1, 0x3F7F_EB36], dtype=torch.int64)
    assert rb.read_i64(vals) == [0, 16, -1, 0x3F7F_EB36]
    assert rb.read_bool(torch.tensor(True)) is True
    assert rb.read_bool(torch.tensor(False)) is False
    assert (
        abs(rb.read_f32_scalar(torch.tensor(0.99968, dtype=torch.float32)) - 0.99968)
        < 1e-6
    )

    orig_copy = torch.Tensor.copy_
    copy_calls = {"n": 0}

    def _flaky_copy(self_t, src, non_blocking=False):
        copy_calls["n"] += 1
        out = orig_copy(self_t, src, non_blocking=non_blocking)
        if copy_calls["n"] == 1:
            self_t[1] ^= 0x1234
        elif copy_calls["n"] == 3:
            self_t[0] ^= 0xFFFF
        return out

    monkeypatch.setattr(torch.Tensor, "copy_", _flaky_copy)
    assert rb.read_i64(vals, max_attempts=8) == [0, 16, -1, 0x3F7F_EB36]
    assert copy_calls["n"] == 6

    def _always_corrupt(self_t, src, non_blocking=False):
        out = orig_copy(self_t, src, non_blocking=non_blocking)
        self_t[1] ^= 0xDEAD
        return out

    monkeypatch.setattr(torch.Tensor, "copy_", _always_corrupt)
    with pytest.raises(RuntimeError, match="_SafeGpuReadback failed validation"):
        rb.read_i64(vals, max_attempts=2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_safe_gpu_readback_cuda_pinned_sm120():
    """Verify _SafeGpuReadback on real CUDA pinned buffers."""
    dev = torch.device("cuda:0")
    rb = _SafeGpuReadback(dev)
    t_i32 = torch.tensor([0, 16, -1, 128], dtype=torch.int32, device=dev)
    t_u32 = torch.tensor([7, 7, 7, 7], dtype=torch.uint32, device=dev)
    t_f32 = torch.tensor(0.99975, dtype=torch.float32, device=dev)
    assert rb.read_i64(t_i32) == [0, 16, -1, 128]
    assert rb.read_i64(t_u32) == [7, 7, 7, 7]
    assert abs(rb.read_f32_scalar(t_f32) - 0.99975) < 1e-6
    assert rb.read_bool((t_u32 == 7).all()) is True
    assert rb.read_bool((t_u32 == 8).all()) is False
    # Guard Phase-3 tail-mask broadcast when _ep_topk_ids capacity (512) exceeds max_ep_g (128).
    topk_cap = torch.full((512, 6), -1, dtype=torch.int32, device=dev)
    topk_cap[:50] = 3
    topk_cap[200] = 5  # outside [:max_ep_g], must be ignored
    row_idx_g = torch.arange(128, device=dev, dtype=torch.int32)
    n_valid_g = torch.tensor([50], dtype=torch.int32, device=dev)
    tail_mask_g = row_idx_g >= n_valid_g[0]
    bad_tail = ((topk_cap[:128] != -1) & tail_mask_g.unsqueeze(1)).sum()
    assert rb.read_i64(bad_tail) == [0]
    topk_cap[100, 2] = 7
    bad_tail_err = ((topk_cap[:128] != -1) & tail_mask_g.unsqueeze(1)).sum()
    assert rb.read_i64(bad_tail_err) == [1]


def _multigpu_ep_a2a_worker(
    rank: int,
    world_size: int,
    port: int,
    dispatch_codec: str,
    combine_codec: str,
    min_cos: float,
) -> None:
    import time
    from datetime import timedelta
    import torch.distributed as dist

    from b12x.comm.pcie.pcie_ep_a2a import PCIeEpAllToAll

    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group(
        "gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=120),
    )
    ep = None
    worker_ok = False
    rb = _SafeGpuReadback(device)
    try:
        m_cap = 128
        hidden = 5120
        local_e = 32
        topk = 6
        total_e = world_size * local_e
        ep = PCIeEpAllToAll(
            dist.group.WORLD,
            device,
            max_local_tokens=m_cap,
            hidden_size=hidden,
            local_experts=local_e,
            topk=topk,
            dispatch_codec=dispatch_codec,
            combine_codec=combine_codec,
            expert_layout="interleaved",
            num_banks=2,
        )
        ep.prime(has_addend=True)
        ep.prime(has_addend=False)
        dist.barrier()

        def _apply_local_moe(res, max_ep_rows: int) -> torch.Tensor:
            if dispatch_codec == "bf16":
                x_f = res.values.float()
            else:
                s = (res.scales.to(torch.int32) << 23).view(torch.float32)
                x_f = (
                    res.values.float()
                    .view(max_ep_rows, -1, 32)
                    .mul(s.unsqueeze(-1))
                    .view(max_ep_rows, -1)
                )
            valid = (res.topk_ids >= 0).float()
            scale = (
                valid
                * res.topk_weights
                * (1.0 + 0.01 * res.topk_ids.clamp(min=0).float())
            ).sum(dim=-1, keepdim=True)
            return (x_f * scale).to(torch.bfloat16).contiguous()

        # Phase 1: Real multi-GPU BAR1 split-overlap on auxiliary torch.cuda.Stream
        # with omitted max_local_tokens (m_small=16 < m_cap=128) across 5 bank-reusing steps.
        m_small = 16
        aux_stream = torch.cuda.Stream(device=device)
        main_stream = torch.cuda.current_stream(device)
        ev_handoff = torch.cuda.Event()
        for step in range(5):
            xs_cpu, adds_cpu, ids_cpu, ws_cpu = _multigpu_ep_a2a_make_inputs(
                step=step,
                world_size=world_size,
                m_rows=m_small,
                hidden=hidden,
                total_experts=total_e,
                topk=topk,
            )
            refs, _ = ep_all_to_all_reference(
                xs_cpu,
                ids_cpu,
                ws_cpu,
                _multigpu_ep_a2a_expert_fn,
                local_experts=local_e,
                expert_layout="interleaved",
                dispatch_codec="bf16",
                combine_codec="bf16",
                rank_addends=adds_cpu,
            )
            x_r = xs_cpu[rank].to(device)
            add_r = adds_cpu[rank].to(device)
            ids_r = ids_cpu[rank].to(device)
            w_r = ws_cpu[rank].to(device)

            ev_handoff.record(main_stream)
            aux_stream.wait_event(ev_handoff)
            # Rely on PCIeEpAllToAll's built-in cross-stream event sync (no manual aux->main event).
            ep.dispatch_start(x_r, ids_r, w_r, stream=aux_stream)
            res = ep.dispatch_wait()
            assert res.values.shape == (world_size * m_small, hidden)
            assert res.send_peer_slot.shape == (m_small, world_size)
            ep_out = _apply_local_moe(res, world_size * m_small)

            ev_handoff.record(main_stream)
            aux_stream.wait_event(ev_handoff)
            ep.combine_start(ep_out, stream=aux_stream)
            out = ep.combine_wait(ep_out, addend=add_r)
            torch.cuda.synchronize(device)

            def _phase1_diag() -> str:
                out_f = out.float()
                ep_f = ep_out.float()
                ov_d, out_fin, out_nz, ep_fin = rb.read_i64(
                    torch.stack(
                        [
                            res.overflow_tokens.reshape(()).to(torch.int64),
                            torch.isfinite(out_f).all().to(torch.int64),
                            (out_f != 0).sum().to(torch.int64),
                            torch.isfinite(ep_f).all().to(torch.int64),
                        ]
                    )
                )
                return (
                    f"step={step} rank={rank} codecs={dispatch_codec}/{combine_codec} "
                    f"pdl={os.environ.get('B12X_PCIE_EP_A2A_PDL', '<default>')} "
                    f"ov={ov_d} "
                    f"recv_counts={rb.read_i64(res.recv_counts)} "
                    f"recv_offsets={rb.read_i64(res.recv_offsets)} "
                    f"send_counts={rb.read_i64(res.send_counts)} "
                    f"epoch_state={rb.read_i64(ep._epoch_state)} "
                    f"out_finite={bool(out_fin)} "
                    f"out_absmax={rb.read_f32_scalar(out_f.abs().max()):.4g} "
                    f"out_nz={out_nz} "
                    f"ep_out_finite={bool(ep_fin)} "
                    f"ep_out_absmax={rb.read_f32_scalar(ep_f.abs().max()):.4g}"
                )

            assert out.shape == (m_small, hidden)
            ref_r = refs[rank].to(device)
            cos_t = torch.nn.functional.cosine_similarity(
                out.float().reshape(-1), ref_r.float().reshape(-1), dim=0
            )
            allclose_t = (
                torch.isclose(out, ref_r, atol=1e-2, rtol=1e-2).all().to(torch.int64)
                if (dispatch_codec == "bf16" and combine_codec == "bf16")
                else torch.ones((), dtype=torch.int64, device=device)
            )
            ov_v, rc_v, cos_bits, allclose_v = rb.read_i64(
                torch.stack(
                    [
                        res.overflow_tokens.reshape(()).to(torch.int64),
                        res.recv_counts[rank].to(torch.int64),
                        cos_t.to(torch.float32).view(torch.int32).to(torch.int64),
                        allclose_t,
                    ]
                )
            )
            cos = _i32_bits_to_f32(cos_bits)
            assert ov_v == 0, _phase1_diag()
            assert rc_v == m_small, _phase1_diag()
            assert cos >= min_cos, (
                f"multigpu eager step={step} rank={rank} cos={cos:.6f} ({_phase1_diag()})"
            )
            if dispatch_codec == "bf16" and combine_codec == "bf16":
                assert allclose_v != 0, _phase1_diag()

        # Phase 2: Coordinated reset_state() under deliberate rank skew + post-reset gen=1 round.
        if rank == 0:
            time.sleep(0.02)
        ep.reset_state()
        res_post = ep.dispatch(x_r, ids_r, w_r)
        ep_out_post = _apply_local_moe(res_post, world_size * m_small)
        out_post = ep.combine(ep_out_post, addend=add_r)
        torch.cuda.synchronize(device)
        cos_post_t = torch.nn.functional.cosine_similarity(
            out_post.float().reshape(-1), ref_r.float().reshape(-1), dim=0
        )
        ov_post, cos_post_bits = rb.read_i64(
            torch.stack(
                [
                    res_post.overflow_tokens.reshape(()).to(torch.int64),
                    cos_post_t.to(torch.float32).view(torch.int32).to(torch.int64),
                ]
            )
        )
        cos_post = _i32_bits_to_f32(cos_post_bits)
        assert ov_post == 0
        assert cos_post >= min_cos, f"post-reset rank={rank} cos={cos_post:.6f}"

        # Phase 3: Multi-GPU CUDA Graph capture & 4x replay across bank reuse with dynamic live counts
        # (including an idle 0-token rank).
        m_graph = 32
        max_ep_g = world_size * m_graph
        cap_stream = torch.cuda.Stream(device=device)
        x_buf = torch.zeros((m_graph, hidden), dtype=torch.bfloat16, device=device)
        add_buf = torch.zeros((m_graph, hidden), dtype=torch.bfloat16, device=device)
        ids_buf = torch.zeros((m_graph, topk), dtype=torch.int32, device=device)
        w_buf = torch.zeros((m_graph, topk), dtype=torch.float32, device=device)
        live_buf = torch.tensor([m_graph], dtype=torch.int32, device=device)
        g_out_0 = torch.empty((m_graph, hidden), dtype=torch.bfloat16, device=device)
        g_out_1 = torch.empty((m_graph, hidden), dtype=torch.bfloat16, device=device)

        ev_g_handoffs = [torch.cuda.Event(), torch.cuda.Event()]

        def _capture_two_banks():
            for bank_i, dst in enumerate((g_out_0, g_out_1)):
                ev_g_handoffs[bank_i].record(cap_stream)
                aux_stream.wait_event(ev_g_handoffs[bank_i])
                # Built-in cross-stream event sync joins aux_stream back into cap_stream for capture.
                ep.dispatch_start(
                    x_buf,
                    ids_buf,
                    w_buf,
                    live_local_tokens=live_buf,
                    max_local_tokens=m_graph,
                    stream=aux_stream,
                )
                res_g = ep.dispatch_wait(
                    live_local_tokens=live_buf,
                    max_local_tokens=m_graph,
                    max_ep_tokens=max_ep_g,
                    stream=cap_stream,
                )
                ep_out_g = _apply_local_moe(res_g, max_ep_g)
                ep.combine(
                    ep_out_g,
                    out=dst,
                    addend=add_buf,
                    live_local_tokens=live_buf,
                    max_local_tokens=m_graph,
                    max_ep_tokens=max_ep_g,
                    stream=cap_stream,
                )

        # Warmup on cap_stream before capture.
        dist.barrier()
        with torch.cuda.stream(cap_stream):
            _capture_two_banks()
        torch.cuda.synchronize(device)
        dist.barrier()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=cap_stream):
            _capture_two_banks()
        torch.cuda.synchronize(device)

        live_schedules = [
            [24, 16, 8, 32][:world_size],
            [0, 19, 7, 11][:world_size],
            [32, 0, 29, 5][:world_size],
            [13, 21, 0, 17][:world_size],
        ]
        for r_idx, lives in enumerate(live_schedules):
            xs_cpu, adds_cpu, ids_cpu, ws_cpu = _multigpu_ep_a2a_make_inputs(
                step=100 + r_idx,
                world_size=world_size,
                m_rows=m_graph,
                hidden=hidden,
                total_experts=total_e,
                topk=topk,
            )
            refs, _ = ep_all_to_all_reference(
                [xs_cpu[i][: lives[i]] for i in range(world_size)],
                [ids_cpu[i][: lives[i]] for i in range(world_size)],
                [ws_cpu[i][: lives[i]] for i in range(world_size)],
                _multigpu_ep_a2a_expert_fn,
                local_experts=local_e,
                expert_layout="interleaved",
                dispatch_codec="bf16",
                combine_codec="bf16",
                rank_addends=[adds_cpu[i][: lives[i]] for i in range(world_size)],
            )
            x_buf.copy_(xs_cpu[rank])
            add_buf.copy_(adds_cpu[rank])
            ids_buf.copy_(ids_cpu[rank])
            w_buf.copy_(ws_cpu[rank])
            live_buf.fill_(lives[rank])
            dist.barrier()
            graph.replay()
            torch.cuda.synchronize(device)

            row_idx_g = torch.arange(max_ep_g, device=device, dtype=torch.int32)
            tail_mask_g = row_idx_g >= ep._ep_valid_tokens[0]
            bad_tail_t = (
                (ep._ep_topk_ids[:max_ep_g] != -1) & tail_mask_g.unsqueeze(1)
            ).sum()
            c = lives[rank]
            pad0_t = (
                (g_out_0[c:m_graph] == 0).all().to(torch.int64)
                if c < m_graph
                else torch.ones((), dtype=torch.int64, device=device)
            )
            pad1_t = (
                (g_out_1[c:m_graph] == 0).all().to(torch.int64)
                if c < m_graph
                else torch.ones((), dtype=torch.int64, device=device)
            )
            if c > 0:
                ref_r = refs[rank].to(device)
                cos0_t = torch.nn.functional.cosine_similarity(
                    g_out_0[:c].float().reshape(-1), ref_r.float().reshape(-1), dim=0
                )
                cos1_t = torch.nn.functional.cosine_similarity(
                    g_out_1[:c].float().reshape(-1), ref_r.float().reshape(-1), dim=0
                )
            else:
                cos0_t = torch.ones((), dtype=torch.float32, device=device)
                cos1_t = torch.ones((), dtype=torch.float32, device=device)

            ov_g, nv_g, bad_tail_g, pad0_ok, pad1_ok, cos0_bits, cos1_bits = (
                rb.read_i64(
                    torch.stack(
                        [
                            ep._ep_overflow.reshape(()).to(torch.int64),
                            ep._ep_valid_tokens.reshape(()).to(torch.int64),
                            bad_tail_t.to(torch.int64),
                            pad0_t,
                            pad1_t,
                            cos0_t.to(torch.float32).view(torch.int32).to(torch.int64),
                            cos1_t.to(torch.float32).view(torch.int32).to(torch.int64),
                        ]
                    )
                )
            )

            def _phase3_diag() -> str:
                return (
                    f"replay={r_idx} rank={rank} lives={lives} "
                    f"pdl={os.environ.get('B12X_PCIE_EP_A2A_PDL', '<default>')} "
                    f"ov={ov_g} n_valid={nv_g} bad_tail={bad_tail_g} "
                    f"recv_counts={rb.read_i64(ep._recv_counts)} "
                    f"recv_offsets={rb.read_i64(ep._recv_offsets)} "
                    f"epoch_state={rb.read_i64(ep._epoch_state)}"
                )

            assert ov_g == 0, _phase3_diag()
            assert bad_tail_g == 0, _phase3_diag()
            if c < m_graph:
                assert pad0_ok != 0, _phase3_diag()
                assert pad1_ok != 0, _phase3_diag()
            if c > 0:
                for label, cos_bits in (("bank0", cos0_bits), ("bank1", cos1_bits)):
                    cos = _i32_bits_to_f32(cos_bits)
                    assert cos >= min_cos, (
                        f"multigpu graph replay={r_idx} {label} rank={rank} cos={cos:.6f} ({_phase3_diag()})"
                    )

        # Phase 4: Intentional peer truncation must surface overflow_tokens > 0 and never
        # accumulate stale combine payloads from prior bank rounds.
        ids_remote = torch.full(
            (m_small, topk), (rank + 1) % world_size, dtype=torch.int32, device=device
        )
        w_remote = torch.full(
            (m_small, topk), 1.0 / topk, dtype=torch.float32, device=device
        )
        x_ones = torch.ones((m_small, hidden), dtype=torch.bfloat16, device=device)
        ep_out_four = torch.full(
            (world_size * m_small, hidden), 4.0, dtype=torch.bfloat16, device=device
        )
        # Prime both banks' combine_recv slabs with 4.0.
        for _ in range(2):
            ep.dispatch(x_ones, ids_remote, w_remote)
            ep.combine(
                ep_out_four,
                max_local_tokens=m_small,
                max_ep_tokens=world_size * m_small,
            )
        # Truncate all remote peer tokens (max_ep_tokens == m_small == local count).
        res_trunc = ep.dispatch(
            x_ones,
            ids_remote,
            w_remote,
            max_local_tokens=m_small,
            max_ep_tokens=m_small,
        )
        ep_out_zero = torch.zeros(
            (m_small, hidden), dtype=torch.bfloat16, device=device
        )
        out_trunc = ep.combine(
            ep_out_zero, max_local_tokens=m_small, max_ep_tokens=m_small
        )
        torch.cuda.synchronize(device)
        ov_trunc, eq_zero = rb.read_i64(
            torch.stack(
                [
                    res_trunc.overflow_tokens.reshape(()).to(torch.int64),
                    (out_trunc == 0).all().to(torch.int64),
                ]
            )
        )
        assert ov_trunc > 0
        assert eq_zero != 0

        # Phase 4b: Local-token truncation (max_ep_tokens < m_small: 8 and 0) on rank 0
        # while peers run full max_ep and return remote partials (1.0), verifying zero OOB
        # reads on tightly-sized ep_out and preserved remote + addend contributions.
        ids_lt = torch.full((m_small, topk), rank, dtype=torch.int32, device=device)
        ids_lt[:, 1] = (rank + 1) % world_size
        w_lt = torch.zeros((m_small, topk), dtype=torch.float32, device=device)
        w_lt[:, :2] = 0.5
        add_lt = torch.full(
            (m_small, hidden), 0.25, dtype=torch.bfloat16, device=device
        )
        for trunc_ep in (m_small // 2, 0):
            my_max_ep = trunc_ep if rank == 0 else world_size * m_small
            res_lt = ep.dispatch(
                x_ones,
                ids_lt,
                w_lt,
                max_local_tokens=m_small,
                max_ep_tokens=my_max_ep,
            )
            if rank == 0:
                assert res_lt.values.shape == (trunc_ep, hidden)
                lt_nv, lt_rc0, lt_ov = rb.read_i64(
                    torch.stack(
                        [
                            res_lt.num_valid_tokens.reshape(()).to(torch.int64),
                            res_lt.recv_counts[0].to(torch.int64),
                            res_lt.overflow_tokens.reshape(()).to(torch.int64),
                        ]
                    )
                )
                assert lt_nv == trunc_ep
                assert lt_rc0 == trunc_ep
                assert lt_ov == (m_small - trunc_ep) + m_small
                ep_out_lt = torch.full(
                    (trunc_ep, hidden), 2.0, dtype=torch.bfloat16, device=device
                )
            else:
                ep_out_lt = torch.full(
                    (my_max_ep, hidden), 1.0, dtype=torch.bfloat16, device=device
                )
            if trunc_ep == 0:
                # Also exercise omitted max_local_tokens / max_ep_tokens inference.
                out_lt = ep.combine(ep_out_lt, addend=add_lt)
            else:
                out_lt = ep.combine(
                    ep_out_lt,
                    addend=add_lt,
                    max_local_tokens=m_small,
                    max_ep_tokens=my_max_ep,
                )
            torch.cuda.synchronize(device)
            assert out_lt.shape == (m_small, hidden)
            if rank == 0:
                if trunc_ep > 0:
                    assert rb.read_bool((out_lt[:trunc_ep] == 3.25).all())
                assert rb.read_bool((out_lt[trunc_ep:] == 1.25).all())
            elif rank == world_size - 1:
                # Routed to rank 0 which truncated all remote tokens (cnt_r == 0).
                assert rb.read_bool((out_lt == 1.25).all())
            else:
                assert rb.read_bool((out_lt == 2.25).all())
        worker_ok = True
    finally:
        if ep is not None and worker_ok:
            ep.close()
        dist.destroy_process_group()


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < 2,
    reason="Multi-GPU CUDA (>=2 GPUs) required",
)
@pytest.mark.parametrize(
    "dispatch_codec,combine_codec,min_cos",
    [
        ("mxfp8", "bf16", 0.9995),
        ("mxfp8", "mxfp8", 0.999),
        ("bf16", "bf16", 0.9999),
    ],
)
def test_pcie_ep_a2a_multigpu_ipc_bar1_split_overlap_and_cuda_graph(
    dispatch_codec: str, combine_codec: str, min_cos: float
):
    """Real multi-GPU CUDA IPC BAR1 test exercising __init__, split overlap, reset_state, CUDA graphs, truncation/overflow guards, and close.

    Runs 4 ranks on hosts with >=4 GPUs and falls back to 2 ranks on 2-GPU hosts.
    """
    import socket
    import torch.multiprocessing as mp

    if torch.cuda.get_device_capability(0)[0] < 12:
        pytest.skip("SM120 required")
    if not torch.cuda.can_device_access_peer(0, 1):
        pytest.skip("PCIe P2P peer access required")
    world_size = 4 if torch.cuda.device_count() >= 4 else 2
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    mp.spawn(
        _multigpu_ep_a2a_worker,
        args=(world_size, port, dispatch_codec, combine_codec, min_cos),
        nprocs=world_size,
        join=True,
    )


def test_pcie_ep_a2a_pdl_toggle_cache_keys_and_per_peer_arrived_guard(monkeypatch):
    """Verify B12X_PCIE_EP_A2A_PDL toggle, per_peer_release cache separation, and arrived-word guard."""
    import b12x.comm.pcie.pcie_ep_a2a as mod

    lay = EpSlabLayout.build(
        world_size=4,
        max_local_tokens=128,
        hidden_size=5120,
        topk=6,
        dispatch_codec="mxfp8",
        combine_codec="mxfp8",
    )
    assert ep_arrived_words(lay) == (4 + 4) * lay.num_banks

    import b12x._lib.utils.pdl as pdl_mod

    cuda0 = torch.device("cuda", 0)
    monkeypatch.delenv("B12X_PCIE_EP_A2A_PDL", raising=False)
    monkeypatch.delenv("B12X_SM120_CONSUMER_PDL", raising=False)

    # Real sm120_consumer_pdl_enabled gate: CPU and SM90 are always False;
    # SM120 and SM121 default False (opt-in) and obey op-specific > global env precedence.
    monkeypatch.setattr(pdl_mod, "get_sm_version", lambda _dev=None: 120)
    assert mod._ep_a2a_pdl_enabled(torch.device("cpu")) is False
    assert mod._ep_a2a_pdl_enabled(cuda0) is False
    monkeypatch.setenv("B12X_SM120_CONSUMER_PDL", "1")
    assert mod._ep_a2a_pdl_enabled(cuda0) is True
    monkeypatch.setenv("B12X_PCIE_EP_A2A_PDL", "0")
    assert mod._ep_a2a_pdl_enabled(cuda0) is False
    monkeypatch.setenv("B12X_SM120_CONSUMER_PDL", "0")
    monkeypatch.setenv("B12X_PCIE_EP_A2A_PDL", "1")
    assert mod._ep_a2a_pdl_enabled(cuda0) is True
    monkeypatch.delenv("B12X_PCIE_EP_A2A_PDL", raising=False)
    monkeypatch.delenv("B12X_SM120_CONSUMER_PDL", raising=False)

    monkeypatch.setattr(pdl_mod, "get_sm_version", lambda _dev=None: 121)
    assert mod._ep_a2a_pdl_enabled(cuda0) is False
    monkeypatch.setenv("B12X_PCIE_EP_A2A_PDL", "1")
    assert mod._ep_a2a_pdl_enabled(cuda0) is True
    monkeypatch.delenv("B12X_PCIE_EP_A2A_PDL", raising=False)
    monkeypatch.setattr(pdl_mod, "get_sm_version", lambda _dev=None: 90)
    assert mod._ep_a2a_pdl_enabled(cuda0) is False
    monkeypatch.setenv("B12X_PCIE_EP_A2A_PDL", "1")
    assert mod._ep_a2a_pdl_enabled(cuda0) is False
    monkeypatch.setattr(pdl_mod, "get_sm_version", lambda _dev=None: 120)

    # Verify all 5 compile specs bump versions and separate cache keys across use_pdl / per_peer_release.
    recorded: list[tuple[str, object, object]] = []
    with mod._EP_A2A_CACHE_LOCK:
        saved_cache = dict(mod._EP_A2A_CACHE)
        mod._EP_A2A_CACHE.clear()
    monkeypatch.setattr(mod, "_cuda_device_context", lambda _dev: mod.nullcontext())
    monkeypatch.setattr(mod, "make_ptr", lambda *a, **kw: 0)
    monkeypatch.setattr(mod, "raise_if_kernel_resolution_frozen", lambda *a, **kw: None)
    monkeypatch.setattr(
        mod,
        "b12x_compile",
        lambda launcher, *a, compile_spec=None, **kw: (
            recorded.append((compile_spec.kernel_id, compile_spec, launcher))
            or compile_spec
        ),
    )
    try:
        monkeypatch.setenv("B12X_PCIE_EP_A2A_PDL", "1")
        mod._get_compiled_route_plan(
            world_size=4,
            my_rank=0,
            local_experts=32,
            topk=6,
            interleaved=True,
            device=cuda0,
        )
        mod._get_compiled_dispatch_push(layout=lay, my_rank=0, device=cuda0)
        mod._get_compiled_dispatch_wait(layout=lay, my_rank=0, device=cuda0)
        mod._get_compiled_combine_push(
            layout=lay, my_rank=0, device=cuda0, per_peer_release=True
        )
        mod._get_compiled_combine_push(
            layout=lay, my_rank=0, device=cuda0, per_peer_release=False
        )
        mod._get_compiled_combine_wait(
            layout=lay, my_rank=0, has_addend=True, device=cuda0
        )
        monkeypatch.setenv("B12X_PCIE_EP_A2A_PDL", "0")
        mod._get_compiled_combine_push(
            layout=lay, my_rank=0, device=cuda0, per_peer_release=True
        )
        by_id = {kid: spec for kid, spec, _ in recorded}
        assert by_id["comm.pcie_ep_route_plan"].version == 6
        assert by_id["comm.pcie_ep_dispatch_push"].version == 8
        assert by_id["comm.pcie_ep_dispatch_wait"].version == 9
        assert by_id["comm.pcie_ep_combine_push"].version == 10
        assert by_id["comm.pcie_ep_combine_wait"].version == 10
        # Expect 3 distinct combine_push compiles: (pdl=1,ppr=1), (pdl=1,ppr=0), (pdl=0,ppr=1).
        cp_entries = [
            (spec, launcher)
            for kid, spec, launcher in recorded
            if kid == "comm.pcie_ep_combine_push"
        ]
        assert len(cp_entries) == 3
        assert [
            (bool(l._use_pdl), bool(l._per_peer_release)) for _, l in cp_entries
        ] == [(True, True), (True, False), (False, True)]
    finally:
        with mod._EP_A2A_CACHE_LOCK:
            mod._EP_A2A_CACHE.clear()
            mod._EP_A2A_CACHE.update(saved_cache)

    # Verify both prime()/_compile_all() and combine_start() share the same
    # runtime safety guard: per_peer_release=False for legacy 4*num_banks
    # _arrived buffers and True when allocated with ep_arrived_words(layout).
    seen_ppr: list[bool] = []
    monkeypatch.setattr(mod, "current_cuda_stream", lambda: cuda.CUstream(0))
    monkeypatch.setattr(mod, "require_min_compute_sms", lambda *a, **kw: None)
    monkeypatch.setattr(mod, "make_ptr", lambda _ty, addr, *_a, **_kw: addr)
    monkeypatch.setattr(mod, "_get_compiled_route_plan", lambda **_kw: None)
    monkeypatch.setattr(mod, "_get_compiled_dispatch_push", lambda **_kw: None)
    monkeypatch.setattr(mod, "_get_compiled_dispatch_wait", lambda **_kw: None)
    monkeypatch.setattr(mod, "_get_compiled_combine_wait", lambda **_kw: None)
    monkeypatch.setattr(
        mod,
        "_get_compiled_combine_push",
        lambda *, per_peer_release=False, **_kw: (
            seen_ppr.append(bool(per_peer_release)) or (lambda *a: None)
        ),
    )
    ep = _make_mock_cpu_ep(
        world_size=4, rank=0, max_local_tokens=32, hidden_size=256, topk=4
    )
    ep_out = torch.empty((128, 256), dtype=torch.bfloat16)
    ep.prime()
    ep.combine_start(ep_out)
    ep._arrived = torch.zeros((4 * ep.layout.num_banks,), dtype=torch.uint32)
    ep.prime()
    ep.combine_start(ep_out)
    assert seen_ppr == [True, True, False, False]

    # Verify all five CuTe launchers wire `use_pdl=self._use_pdl` in `.launch(...)`.
    import ast
    import inspect
    import textwrap

    for cls in (
        _EpRoutePlanLaunch,
        _EpDispatchPushLaunch,
        _EpDispatchWaitUnpackLaunch,
        _EpCombinePushLaunch,
        _EpCombineWaitReduceLaunch,
    ):
        tree = ast.parse(textwrap.dedent(inspect.getsource(cls.__call__)))
        launch_calls = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "launch"
        ]
        assert len(launch_calls) == 1, f"{cls.__name__} expected 1 .launch() call"
        pdl_kw = [kw for kw in launch_calls[0].keywords if kw.arg == "use_pdl"]
        assert len(pdl_kw) == 1, (
            f"{cls.__name__}.__call__ missing use_pdl=... in .launch()"
        )
        assert (
            isinstance(pdl_kw[0].value, ast.Attribute)
            and isinstance(pdl_kw[0].value.value, ast.Name)
            and pdl_kw[0].value.value.id == "self"
            and pdl_kw[0].value.attr == "_use_pdl"
        )


@pytest.mark.parametrize(
    ("hidden_size", "topk", "combine_codec"),
    [
        (5120, 6, "mxfp8"),
        (5120, 6, "bf16"),
        (7168, 8, "mxfp8"),
    ],
)
def test_pcie_ep_a2a_all_five_kernels_pdl_and_per_peer_combine_ptx_zero_spill_sm120(
    hidden_size: int, topk: int, combine_codec: str
):
    """Offline sm_120a PTX + ptxas check for PDL across all 5 EP A2A kernels and per-peer combine release."""
    lay = EpSlabLayout.build(
        world_size=4,
        max_local_tokens=128,
        hidden_size=hidden_size,
        topk=topk,
        dispatch_codec="mxfp8",
        combine_codec=combine_codec,
    )
    cu = cuda.CUstream(0)
    p_bf16 = make_ptr(BFloat16, 0x10000, cute.AddressSpace.gmem, assumed_align=16)
    p_u8 = make_ptr(Uint8, 0x20000, cute.AddressSpace.gmem, assumed_align=16)
    p_i32 = make_ptr(Int32, 0x30000, cute.AddressSpace.gmem, assumed_align=16)
    p_f32 = make_ptr(Float32, 0x40000, cute.AddressSpace.gmem, assumed_align=16)
    p_u32 = make_ptr(Uint32, 0x50000, cute.AddressSpace.gmem, assumed_align=16)
    p_i64 = make_ptr(Int64, 0x60000, cute.AddressSpace.gmem, assumed_align=16)

    p_u8_256 = make_ptr(Uint8, 0x20000, cute.AddressSpace.gmem, assumed_align=256)
    p_i32_4 = make_ptr(Int32, 0x30000, cute.AddressSpace.gmem, assumed_align=4)

    # 1. RoutePlan (PDL wait + launch_dependents)
    ptx_rp = _compile_and_ptxas_check(
        _EpRoutePlanLaunch(
            world_size=4,
            my_rank=0,
            local_experts=32,
            topk=topk,
            interleaved=True,
            use_pdl=True,
        ),
        p_i32_4,
        p_f32,
        p_i32_4,
        p_i32,
        p_i32,
        p_i32,
        p_f32,
        p_u32,
        Int32(128),
        cu,
    )
    assert "griddepcontrol.wait" in ptx_rp
    assert "griddepcontrol.launch_dependents" in ptx_rp
    assert "st.relaxed.gpu.global.u32" in ptx_rp
    assert ptx_rp.index("griddepcontrol.wait") < ptx_rp.index(
        "st.relaxed.gpu.global.u32"
    )

    # 2. DispatchPush (PDL wait + launch_dependents)
    ptx_dp = _compile_and_ptxas_check(
        _EpDispatchPushLaunch(layout=lay, my_rank=0, threads=320, use_pdl=True),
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
        Int32(128),
        Int32(32),
        cu,
    )
    assert "griddepcontrol.wait" in ptx_dp
    assert "griddepcontrol.launch_dependents" in ptx_dp
    assert ptx_dp.index("griddepcontrol.wait") < ptx_dp.index(
        "ld.relaxed.gpu.global.u32"
    )
    assert ptx_dp.rindex("st.release.sys.global.u64") < ptx_dp.index(
        "griddepcontrol.launch_dependents"
    )
    assert ptx_dp.rindex("st.relaxed.gpu.global.u32") < ptx_dp.index(
        "griddepcontrol.launch_dependents"
    )

    # 3. DispatchWait (PDL wait + launch_dependents)
    ptx_dw = _compile_and_ptxas_check(
        _EpDispatchWaitUnpackLaunch(layout=lay, my_rank=0, threads=352, use_pdl=True),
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
        Int32(512),
        Int32(32),
        cu,
    )
    assert "griddepcontrol.wait" in ptx_dw
    assert "griddepcontrol.launch_dependents" in ptx_dw
    assert ptx_dw.index("griddepcontrol.wait") < ptx_dw.index(
        "ld.relaxed.gpu.global.u32"
    )
    assert ptx_dw.index("griddepcontrol.wait") < ptx_dw.index(
        "ld.acquire.sys.global.u64"
    )
    assert ptx_dw.rindex("st.relaxed.gpu.global.u32") < ptx_dw.index(
        "griddepcontrol.launch_dependents"
    )

    # 4. CombinePush (asymmetric peer ordering + per_peer_release + PDL wait & launch_dependents)
    ptx_cp = _compile_and_ptxas_check(
        _EpCombinePushLaunch(
            layout=lay,
            my_rank=0,
            threads=320,
            use_pdl=True,
            per_peer_release=True,
        ),
        p_bf16,
        p_i32,
        p_i32,
        p_i64,
        p_u32,
        p_u32,
        Int32(512),
        Int32(32),
        cu,
    )
    assert "griddepcontrol.wait" in ptx_cp
    assert "griddepcontrol.launch_dependents" in ptx_cp
    assert "st.release.sys.global.u64" in ptx_cp
    assert "atom.release.gpu.global.inc.u32" in ptx_cp
    assert ptx_cp.index("griddepcontrol.wait") < ptx_cp.index(
        "ld.relaxed.gpu.global.u32"
    )
    assert ptx_cp.rindex("st.release.sys.global.u64") < ptx_cp.index(
        "griddepcontrol.launch_dependents"
    )
    assert ptx_cp.rindex("st.relaxed.gpu.global.u32") < ptx_cp.index(
        "griddepcontrol.launch_dependents"
    )

    # 5. CombineWait (PDL wait + launch_dependents)
    ptx_cw = _compile_and_ptxas_check(
        _EpCombineWaitReduceLaunch(
            layout=lay, my_rank=0, has_addend=True, threads=320, use_pdl=True
        ),
        p_u8_256,
        p_bf16,
        p_bf16,
        p_bf16,
        p_i32_4,
        p_i32,
        p_u32,
        p_u32,
        Int32(128),
        Int32(512),
        Int32(32),
        cu,
    )
    assert "griddepcontrol.wait" in ptx_cw
    assert "griddepcontrol.launch_dependents" in ptx_cw
    assert ptx_cw.index("griddepcontrol.wait") < ptx_cw.index(
        "ld.relaxed.gpu.global.u32"
    )
    assert ptx_cw.index("griddepcontrol.wait") < ptx_cw.index(
        "ld.acquire.sys.global.u64"
    )
    assert ptx_cw.rindex("st.relaxed.gpu.global.u32") < ptx_cw.index(
        "griddepcontrol.launch_dependents"
    )


def _patch_cpu_ep_runtime_init(monkeypatch, *, world_size: int = 4, rank: int = 0):
    """Monkeypatch PCIeEpAllToAll IPC/dist/CUDA hooks for deterministic CPU tests."""
    from b12x.comm.pcie import pcie_ep_a2a as mod
    from b12x.comm.pcie.pcie_oneshot import _OwnedSharedBuffer

    alloc_calls: list[int] = []
    contracts: list[tuple[object, ...]] = []
    ipc_events: list[tuple[str, object]] = []

    class _FakeIPC:
        def cudaMemset(self, ptr: int, value: int, count: int) -> None:
            ipc_events.append(("memset", (ptr, value, count)))

        def cudaIpcCloseMemHandle(self, ptr: int) -> None:
            ipc_events.append(("unmap", ptr))

        def cudaFree(self, ptr: int) -> None:
            ipc_events.append(("free", ptr))

    def _fake_alloc(group, nbytes, *, zero_fill=True, ipc=None):
        idx = len(alloc_calls)
        alloc_calls.append(int(nbytes))
        base = 0x1000_0000 + idx * 0x1000_0000
        peer_ptrs = tuple(base + r * 0x1000 for r in range(world_size))
        remote_ptrs = tuple(p for r, p in enumerate(peer_ptrs) if r != rank)
        return _OwnedSharedBuffer(
            local_ptr=peer_ptrs[rank],
            peer_ptrs=peer_ptrs,
            remote_ptrs=remote_ptrs,
            nbytes=int(nbytes),
        )

    def _fake_contract(*, owner, exchange_group, contract):
        contracts.append(contract)

    def _fake_finish(
        *, owner, exchange_group, ipc, shared, local_error, detach_shared_ownership
    ):
        if local_error is not None:
            detach_shared_ownership()
            raise local_error

    def _fake_finish_unowned(*, owner, exchange_group, local_error, local_cleanup):
        if local_error is not None:
            local_cleanup()
            raise local_error

    orig_tensor = torch.tensor
    orig_zeros = torch.zeros
    orig_ones = torch.ones
    orig_full = torch.full
    orig_arange = torch.arange

    def _cpu_device_kwargs(kwargs):
        out = dict(kwargs)
        if "device" in out:
            out["device"] = torch.device("cpu")
        return out

    monkeypatch.setattr(mod.dist, "get_world_size", lambda group=None: world_size)
    monkeypatch.setattr(mod.dist, "get_rank", lambda group=None: rank)
    monkeypatch.setattr(
        mod.dist, "barrier", lambda *, group=None, device_ids=None: None
    )
    monkeypatch.setattr(mod, "_cuda_device_context", lambda _dev: mod.nullcontext())
    monkeypatch.setattr(mod.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(mod, "_create_cuda_event", lambda: object())
    monkeypatch.setattr(mod, "_record_cuda_event", lambda *a, **kw: None)
    monkeypatch.setattr(mod, "_wait_cuda_event", lambda *a, **kw: None)
    monkeypatch.setattr(mod, "_destroy_cuda_event", lambda *a, **kw: None)
    monkeypatch.setattr(mod, "get_visible_sm_count", lambda _dev: 128)
    monkeypatch.setattr(mod, "_require_collective_contract", _fake_contract)
    monkeypatch.setattr(mod, "_finish_collective_runtime_setup", _fake_finish)
    monkeypatch.setattr(
        mod, "_finish_collective_unowned_runtime_setup", _fake_finish_unowned
    )
    monkeypatch.setattr(
        mod.PCIeOneshotAllReduce,
        "_allocate_shared_buffer",
        staticmethod(_fake_alloc),
    )
    monkeypatch.setattr(
        mod.torch, "tensor", lambda *a, **kw: orig_tensor(*a, **_cpu_device_kwargs(kw))
    )
    monkeypatch.setattr(
        mod.torch, "zeros", lambda *a, **kw: orig_zeros(*a, **_cpu_device_kwargs(kw))
    )
    monkeypatch.setattr(
        mod.torch, "ones", lambda *a, **kw: orig_ones(*a, **_cpu_device_kwargs(kw))
    )
    monkeypatch.setattr(
        mod.torch, "full", lambda *a, **kw: orig_full(*a, **_cpu_device_kwargs(kw))
    )
    monkeypatch.setattr(
        mod.torch, "arange", lambda *a, **kw: orig_arange(*a, **_cpu_device_kwargs(kw))
    )
    return _FakeIPC(), alloc_calls, contracts, ipc_events


def test_pcie_ep_a2a_alias_from_layout_and_scratch_sharing(monkeypatch):
    """Aliased draft EP runtime shares owner IPC slab, bank flag ring, epochs, and local scratch."""
    from b12x.comm.pcie.pcie_ep_a2a import EpSlabLayout, PCIeEpAllToAll

    fake_ipc, alloc_calls, contracts, _ = _patch_cpu_ep_runtime_init(
        monkeypatch, world_size=4, rank=0
    )
    fake_group = object()
    dev = torch.device("cuda", 0)

    # DSV41 C1024 geometry: main (mlt=4096, topk=6, E_local=96), draft (mlt=1024, topk=3, E_local=16).
    main = PCIeEpAllToAll(
        fake_group,
        dev,
        max_local_tokens=4096,
        hidden_size=5120,
        local_experts=96,
        topk=6,
        dispatch_codec="mxfp8",
        combine_codec="mxfp8",
        num_banks=4,
        ipc=fake_ipc,
    )
    draft = PCIeEpAllToAll(
        fake_group,
        dev,
        max_local_tokens=1024,
        hidden_size=5120,
        local_experts=16,
        topk=3,
        dispatch_codec="mxfp8",
        combine_codec="mxfp8",
        num_banks=4,
        alias_from=main,
    )

    # Only main allocates an IPC shared slab; draft owns zero slab bytes.
    assert len(alloc_calls) == 1
    assert main.is_aliased is False
    assert draft.is_aliased is True
    assert main.slab_bytes == main.layout.total_slab_bytes
    assert draft.slab_bytes == 0
    assert draft._shared_slab is main._shared_slab
    assert draft._owned_buffers == []
    assert draft._peer_ptrs is main._peer_ptrs
    assert draft._local_slab_ptr_int == main._local_slab_ptr_int
    assert draft._epoch_state is main._epoch_state
    assert draft._arrived is main._arrived

    # Layout preserves draft token/record geometry inside main's exact bank flag ring.
    own_unaliased = EpSlabLayout.build(
        world_size=4,
        max_local_tokens=1024,
        hidden_size=5120,
        topk=3,
        dispatch_codec="mxfp8",
        combine_codec="mxfp8",
        num_banks=4,
    )
    assert draft.layout != own_unaliased
    assert draft.layout != main.layout
    assert draft.layout.max_local_tokens == 1024
    assert draft.layout.topk == 3
    assert draft.layout.route_words == own_unaliased.route_words
    assert draft.layout.dispatch_record_bytes == own_unaliased.dispatch_record_bytes
    assert draft.layout.combine_record_bytes == own_unaliased.combine_record_bytes
    assert draft.layout.dispatch_recv_offset == main.layout.dispatch_recv_offset == 0
    assert draft.layout.combine_recv_offset == main.layout.combine_recv_offset
    assert draft.layout.dispatch_flags_offset == main.layout.dispatch_flags_offset
    assert draft.layout.combine_flags_offset == main.layout.combine_flags_offset
    assert draft.layout.bank_stride_bytes == main.layout.bank_stride_bytes
    assert draft.layout.total_slab_bytes == main.layout.total_slab_bytes

    # Strict disjointness: draft payloads never overlap combine_recv or bank flags.
    draft_dispatch_end = (
        draft.layout.dispatch_recv_offset
        + draft.world_size
        * draft.layout.max_local_tokens
        * draft.layout.dispatch_record_bytes
    )
    draft_combine_end = (
        draft.layout.combine_recv_offset
        + draft.world_size
        * draft.layout.max_local_tokens
        * draft.layout.combine_record_bytes
    )
    assert draft_dispatch_end <= draft.layout.combine_recv_offset
    assert draft_combine_end <= draft.layout.dispatch_flags_offset
    assert draft.layout.dispatch_flags_offset < draft.layout.combine_flags_offset
    assert (
        draft.layout.combine_flags_offset + draft.world_size * 8
        <= draft.layout.bank_stride_bytes
    )

    # Default alias_scratch=True aliases every compatible local scratch buffer contiguously.
    assert draft._ep_values.shape == (4096, 5120)
    assert draft._ep_values.is_contiguous()
    assert draft._ep_values.data_ptr() == main._ep_values.data_ptr()
    assert draft._ep_scales is not None and main._ep_scales is not None
    assert draft._ep_scales.shape == (4096, 160)
    assert draft._ep_scales.is_contiguous()
    assert draft._ep_scales.data_ptr() == main._ep_scales.data_ptr()
    assert draft._ep_topk_ids.shape == (4096, 3)
    assert draft._ep_topk_ids.is_contiguous()
    assert draft._ep_topk_ids.data_ptr() == main._ep_topk_ids.data_ptr()
    assert draft._ep_topk_weights.shape == (4096, 3)
    assert draft._ep_topk_weights.is_contiguous()
    assert draft._ep_topk_weights.data_ptr() == main._ep_topk_weights.data_ptr()
    assert draft._send_route_meta.shape == (4, 1024, 4)
    assert draft._send_route_meta.is_contiguous()
    assert draft._send_route_meta.data_ptr() == main._send_route_meta.data_ptr()
    assert draft._send_peer_slot.shape == (1024, 4)
    assert draft._send_peer_slot.is_contiguous()
    assert draft._send_peer_slot.data_ptr() == main._send_peer_slot.data_ptr()
    assert draft._send_counts.data_ptr() == main._send_counts.data_ptr()
    assert draft._recv_counts.data_ptr() == main._recv_counts.data_ptr()
    assert draft._recv_offsets.data_ptr() == main._recv_offsets.data_ptr()
    assert draft._ep_valid_tokens.data_ptr() == main._ep_valid_tokens.data_ptr()
    assert draft._ep_overflow.data_ptr() == main._ep_overflow.data_ptr()
    assert draft._default_live_table.shape == (1025,)
    assert draft._default_live_table.data_ptr() == main._default_live_table.data_ptr()
    assert draft._dummy_scale.data_ptr() == main._dummy_scale.data_ptr()

    # Export zero_ranges must not duplicate owner-owned ranges.
    assert len(main.zero_ranges()) == 11
    assert draft.zero_ranges() == ()

    # Collective contract distinguishes aliased vs standalone setup.
    assert "aliased" not in contracts[0]
    assert "aliased" in contracts[1]

    # alias_scratch=False shares IPC slab/epoch/arrived but allocates private scratch.
    draft_private = PCIeEpAllToAll(
        fake_group,
        dev,
        max_local_tokens=512,
        hidden_size=5120,
        local_experts=16,
        topk=3,
        dispatch_codec="mxfp8",
        combine_codec="mxfp8",
        num_banks=4,
        alias_from=main,
        alias_scratch=False,
    )
    assert len(alloc_calls) == 1
    assert draft_private.slab_bytes == 0
    assert draft_private._shared_slab is main._shared_slab
    assert draft_private._epoch_state is main._epoch_state
    assert draft_private._arrived is main._arrived
    assert draft_private._ep_values.data_ptr() != main._ep_values.data_ptr()
    priv_ptrs = {addr for addr, _ in draft_private.zero_ranges()}
    assert draft_private._ep_values.data_ptr() in priv_ptrs
    assert draft_private._arrived.data_ptr() not in priv_ptrs
    assert draft_private._epoch_state.data_ptr() not in priv_ptrs
    assert draft_private._ep_topk_ids.data_ptr() not in priv_ptrs
    assert draft_private._send_peer_slot.data_ptr() not in priv_ptrs

    # Transitive aliasing resolves directly to the root owner.
    nested = PCIeEpAllToAll(
        fake_group,
        dev,
        max_local_tokens=256,
        hidden_size=5120,
        local_experts=8,
        topk=2,
        dispatch_codec="mxfp8",
        combine_codec="mxfp8",
        num_banks=4,
        alias_from=draft,
    )
    assert nested._alias_owner is main
    assert nested._shared_slab is main._shared_slab
    assert nested.slab_bytes == 0
    assert len(alloc_calls) == 1


def test_pcie_ep_a2a_alias_from_validation_rejects_incompatible(monkeypatch):
    """alias_from fails closed on type, closed owner, group/device/banks, or region overflow."""
    from b12x.comm.pcie.pcie_ep_a2a import PCIeEpAllToAll

    fake_ipc, alloc_calls, _, _ = _patch_cpu_ep_runtime_init(
        monkeypatch, world_size=4, rank=0
    )
    group_a = object()
    group_b = object()
    dev0 = torch.device("cuda", 0)
    dev1 = torch.device("cuda", 1)

    main = PCIeEpAllToAll(
        group_a,
        dev0,
        max_local_tokens=128,
        hidden_size=512,
        local_experts=16,
        topk=4,
        dispatch_codec="mxfp8",
        combine_codec="mxfp8",
        num_banks=2,
        ipc=fake_ipc,
    )
    assert len(alloc_calls) == 1

    with pytest.raises(TypeError, match="PCIeEpAllToAll"):
        PCIeEpAllToAll(
            group_a,
            dev0,
            max_local_tokens=64,
            hidden_size=512,
            local_experts=8,
            topk=2,
            dispatch_codec="mxfp8",
            combine_codec="mxfp8",
            num_banks=2,
            alias_from=object(),  # type: ignore[arg-type]
        )

    with pytest.raises(ValueError, match="same ProcessGroup"):
        PCIeEpAllToAll(
            group_b,
            dev0,
            max_local_tokens=64,
            hidden_size=512,
            local_experts=8,
            topk=2,
            dispatch_codec="mxfp8",
            combine_codec="mxfp8",
            num_banks=2,
            alias_from=main,
        )

    with pytest.raises(ValueError, match="device"):
        PCIeEpAllToAll(
            group_a,
            dev1,
            max_local_tokens=64,
            hidden_size=512,
            local_experts=8,
            topk=2,
            dispatch_codec="mxfp8",
            combine_codec="mxfp8",
            num_banks=2,
            alias_from=main,
        )

    with pytest.raises(ValueError, match="num_banks"):
        PCIeEpAllToAll(
            group_a,
            dev0,
            max_local_tokens=64,
            hidden_size=512,
            local_experts=8,
            topk=2,
            dispatch_codec="mxfp8",
            combine_codec="mxfp8",
            num_banks=4,
            alias_from=main,
        )

    with pytest.raises(ValueError, match="dispatch receive region"):
        PCIeEpAllToAll(
            group_a,
            dev0,
            max_local_tokens=256,
            hidden_size=512,
            local_experts=8,
            topk=2,
            dispatch_codec="mxfp8",
            combine_codec="mxfp8",
            num_banks=2,
            alias_from=main,
        )

    with pytest.raises(ValueError, match="combine receive region"):
        PCIeEpAllToAll(
            group_a,
            dev0,
            max_local_tokens=128,
            hidden_size=512,
            local_experts=8,
            topk=2,
            dispatch_codec="mxfp8",
            combine_codec="bf16",
            num_banks=2,
            alias_from=main,
        )

    # Reject closed alias_from.
    main._closed = True
    with pytest.raises(RuntimeError, match="closed"):
        PCIeEpAllToAll(
            group_a,
            dev0,
            max_local_tokens=64,
            hidden_size=512,
            local_experts=8,
            topk=2,
            dispatch_codec="mxfp8",
            combine_codec="mxfp8",
            num_banks=2,
            alias_from=main,
        )
    assert len(alloc_calls) == 1


def test_pcie_ep_a2a_alias_close_and_reset_lifecycle(monkeypatch):
    """Alias close never frees owner IPC handles; owner close fails-closed all aliases."""
    from b12x.comm.pcie import pcie_oneshot
    from b12x.comm.pcie.pcie_ep_a2a import PCIeEpAllToAll

    fake_ipc, _, _, ipc_events = _patch_cpu_ep_runtime_init(
        monkeypatch, world_size=2, rank=0
    )
    monkeypatch.setattr(
        pcie_oneshot.dist, "barrier", lambda *, group=None, device_ids=None: None
    )
    monkeypatch.setattr(
        pcie_oneshot, "_broadcast_gather_object", lambda payload, group: [payload]
    )

    fake_group = object()
    dev = torch.device("cuda", 0)
    main = PCIeEpAllToAll(
        fake_group,
        dev,
        max_local_tokens=64,
        hidden_size=256,
        local_experts=8,
        topk=4,
        dispatch_codec="mxfp8",
        combine_codec="mxfp8",
        num_banks=2,
        ipc=fake_ipc,
    )
    # Construct aliases on CUDA device, then switch to CPU for host-only close/reset.
    alias_first = PCIeEpAllToAll(
        fake_group,
        dev,
        max_local_tokens=32,
        hidden_size=256,
        local_experts=4,
        topk=2,
        dispatch_codec="mxfp8",
        combine_codec="mxfp8",
        num_banks=2,
        alias_from=main,
    )
    alias_second = PCIeEpAllToAll(
        fake_group,
        dev,
        max_local_tokens=16,
        hidden_size=256,
        local_experts=4,
        topk=2,
        dispatch_codec="mxfp8",
        combine_codec="mxfp8",
        num_banks=2,
        alias_from=main,
    )
    main.device = torch.device("cpu")
    alias_first.device = torch.device("cpu")
    alias_second.device = torch.device("cpu")

    # Back-to-back reset_state on main then alias (matching bootstrap.py) is idempotent.
    main._epoch_state.fill_(7)
    main._arrived.fill_(3)
    main._last_dispatch_m_loc = 32
    alias_first._last_dispatch_m_loc = 16
    main.reset_state()
    alias_first.reset_state()
    assert torch.equal(main._epoch_state, torch.ones((4,), dtype=torch.uint32))
    assert (main._arrived == 0).all()
    assert main._last_dispatch_m_loc is None
    assert alias_first._last_dispatch_m_loc is None
    assert len([e for e in ipc_events if e[0] == "memset"]) == 2
    assert all(
        e[1][2] == main._shared_slab.nbytes for e in ipc_events if e[0] == "memset"
    )

    # Closing alias_first must NOT unmap or free main's IPC slab, and must keep
    # alias accounting (is_aliased=True, slab_bytes=0) frozen across close().
    ipc_events.clear()
    alias_first.close()
    assert ipc_events == []
    assert alias_first._is_closed() is True
    assert alias_first.is_aliased is True
    assert alias_first.slab_bytes == 0
    assert (
        sum(r.slab_bytes for r in (main, alias_first, alias_second))
        == main.layout.total_slab_bytes
    )
    assert main._is_closed() is False
    assert main._owned_buffers != []
    with pytest.raises(RuntimeError, match="closed"):
        alias_first.reset_state()
    with pytest.raises(RuntimeError, match="closed"):
        alias_first.dispatch_start(
            torch.empty((1, 256)),
            torch.zeros((1, 2), dtype=torch.int32),
            torch.ones((1, 2)),
        )

    # Closing main unmaps + frees IPC slab once, zeroes live slab_bytes, and fails-closed alias_second.
    main.close()
    assert [e[0] for e in ipc_events] == ["unmap", "free"]
    assert main._is_closed() is True
    assert main.slab_bytes == 0
    assert alias_second._is_closed() is True
    assert alias_second.is_aliased is True
    assert alias_second.slab_bytes == 0
    assert sum(r.slab_bytes for r in (main, alias_first, alias_second)) == 0
    with pytest.raises(RuntimeError, match="closed"):
        alias_second.reset_state()
    with pytest.raises(RuntimeError, match="closed"):
        alias_second.dispatch_wait()
    with pytest.raises(RuntimeError, match="closed"):
        alias_second.combine_start(torch.empty((2, 256)))
    with pytest.raises(RuntimeError, match="closed"):
        alias_second.combine_wait(torch.empty((2, 256)))
    # Closing alias_second afterwards is a clean no-op with zero extra IPC calls.
    ipc_events.clear()
    alias_second.close()
    assert ipc_events == []
    assert alias_second.is_aliased is True
    assert alias_second.slab_bytes == 0


def test_pcie_ep_a2a_alias_concurrent_round_guard_and_scratch_view_lifetime(
    monkeypatch,
):
    """Overlapping rounds across owner/aliases fail closed; serialized handoff succeeds."""
    from b12x.comm.pcie import pcie_ep_a2a as mod
    from b12x.comm.pcie.pcie_ep_a2a import PCIeEpAllToAll

    fake_ipc, _, _, _ = _patch_cpu_ep_runtime_init(monkeypatch, world_size=2, rank=0)
    noop = lambda *a, **kw: None  # noqa: E731
    monkeypatch.setattr(mod, "_get_compiled_route_plan", lambda **kw: noop)
    monkeypatch.setattr(mod, "_get_compiled_dispatch_push", lambda **kw: noop)
    monkeypatch.setattr(mod, "_get_compiled_dispatch_wait", lambda **kw: noop)
    monkeypatch.setattr(mod, "_get_compiled_combine_push", lambda **kw: noop)
    monkeypatch.setattr(mod, "_get_compiled_combine_wait", lambda **kw: noop)
    monkeypatch.setattr(mod, "require_min_compute_sms", noop)
    monkeypatch.setattr(mod, "_resolve_cu_stream", lambda _s: 0)
    monkeypatch.setattr(mod, "_is_current_stream_capturing", lambda _d: False)

    fake_group = object()
    dev = torch.device("cuda", 0)
    main = PCIeEpAllToAll(
        fake_group,
        dev,
        max_local_tokens=32,
        hidden_size=256,
        local_experts=8,
        topk=4,
        dispatch_codec="mxfp8",
        combine_codec="mxfp8",
        num_banks=2,
        ipc=fake_ipc,
    )
    draft_a = PCIeEpAllToAll(
        fake_group,
        dev,
        max_local_tokens=16,
        hidden_size=256,
        local_experts=4,
        topk=2,
        dispatch_codec="mxfp8",
        combine_codec="mxfp8",
        num_banks=2,
        alias_from=main,
        alias_scratch=True,
    )
    draft_b = PCIeEpAllToAll(
        fake_group,
        dev,
        max_local_tokens=16,
        hidden_size=256,
        local_experts=4,
        topk=2,
        dispatch_codec="mxfp8",
        combine_codec="mxfp8",
        num_banks=2,
        alias_from=main,
        alias_scratch=False,
    )
    draft_idle = PCIeEpAllToAll(
        fake_group,
        dev,
        max_local_tokens=16,
        hidden_size=256,
        local_experts=4,
        topk=2,
        dispatch_codec="mxfp8",
        combine_codec="mxfp8",
        num_banks=2,
        alias_from=main,
        alias_scratch=False,
    )
    for rt in (main, draft_a, draft_b, draft_idle):
        rt.device = torch.device("cpu")

    x_main = torch.zeros((8, 256), dtype=torch.bfloat16)
    ids_main = torch.zeros((8, 4), dtype=torch.int32)
    w_main = torch.ones((8, 4), dtype=torch.float32)
    ep_main = torch.zeros((16, 256), dtype=torch.bfloat16)
    out_main = torch.zeros((8, 256), dtype=torch.bfloat16)

    x_draft = torch.zeros((4, 256), dtype=torch.bfloat16)
    ids_draft = torch.zeros((4, 2), dtype=torch.int32)
    w_draft = torch.ones((4, 2), dtype=torch.float32)
    ep_draft = torch.zeros((8, 256), dtype=torch.bfloat16)
    out_draft = torch.zeros((4, 256), dtype=torch.bfloat16)

    # Start main round: aliases must fail closed on every entry point (including
    # reset_state) with holder diagnostics until combine_wait().
    main.dispatch_start(x_main, ids_main, w_main)
    main_disp = main.dispatch_wait()
    main_disp.values.view(torch.uint8).fill_(0x3A)
    main_disp.topk_ids.fill_(11)
    main_holder_tag = f"owner id={id(main):#x}"
    for alias in (draft_a, draft_b):
        with pytest.raises(RuntimeError, match=re.escape(main_holder_tag)):
            alias.dispatch_start(x_draft, ids_draft, w_draft)
        with pytest.raises(RuntimeError, match=re.escape(main_holder_tag)):
            alias.dispatch_wait()
        with pytest.raises(RuntimeError, match=re.escape(main_holder_tag)):
            alias.combine_start(ep_draft)
        with pytest.raises(RuntimeError, match=re.escape(main_holder_tag)):
            alias.combine_wait(ep_draft, out=out_draft)
        with pytest.raises(RuntimeError, match=re.escape(main_holder_tag)):
            alias.reset_state()

    # Closing an idle sibling alias while main holds an active round must NOT clear main's guard.
    draft_idle.close()
    with pytest.raises(RuntimeError, match=re.escape(main_holder_tag)):
        draft_a.dispatch_start(x_draft, ids_draft, w_draft)

    # Same-instance overlapping dispatch_start must fail closed before combine_wait
    # because single-buffered routing scratch would be overwritten in place.
    with pytest.raises(RuntimeError, match="same instance"):
        main.dispatch_start(x_main, ids_main, w_main)
    main.combine_start(ep_main)
    # A second combine_start before combine_wait also fails closed on the same instance.
    with pytest.raises(RuntimeError, match="same instance"):
        main.combine_start(ep_main)
    main.combine_wait(ep_main, out=out_main)

    # After main finishes, draft_a can start; main and sibling draft_b fail closed naming draft_a.
    draft_a.dispatch_start(x_draft, ids_draft, w_draft)
    draft_a_disp = draft_a.dispatch_wait()
    draft_a_holder_tag = f"alias id={id(draft_a):#x}"
    # alias_scratch=True returns views into main's scratch buffers; writing during draft_a's
    # round clobbers any retained main_disp views in place (demonstrating the lifetime contract).
    assert draft_a_disp.values.data_ptr() == main_disp.values.data_ptr()
    assert draft_a_disp.topk_ids.data_ptr() == main_disp.topk_ids.data_ptr()
    draft_a_disp.values.view(torch.uint8).fill_(0x7C)
    draft_a_disp.topk_ids.fill_(29)
    assert int(main_disp.values.view(torch.uint8)[0, 0].item()) == 0x7C
    assert int(main_disp.topk_ids[0, 0].item()) == 29
    with pytest.raises(RuntimeError, match=re.escape(draft_a_holder_tag)):
        main.dispatch_start(x_main, ids_main, w_main)
    with pytest.raises(RuntimeError, match=re.escape(draft_a_holder_tag)):
        main.reset_state()
    with pytest.raises(RuntimeError, match=re.escape(draft_a_holder_tag)):
        draft_b.dispatch_start(x_draft, ids_draft, w_draft)

    # reset_state() on the active holder clears an interrupted round's guard cleanly.
    draft_a.reset_state()

    # Closing an alias mid-round detaches it cleanly without masking unwinding exceptions,
    # while poisoning the shared guard so main and sibling aliases fail closed until
    # collective reset_state() synchronizes and resets _epoch_state / slab state.
    with pytest.raises(ValueError, match="mid-round abort"):
        with draft_a:
            draft_a.dispatch_start(x_draft, ids_draft, w_draft)
            with pytest.raises(RuntimeError, match=re.escape(draft_a_holder_tag)):
                draft_b.dispatch_start(x_draft, ids_draft, w_draft)
            raise ValueError("mid-round abort")
    assert draft_a._is_closed()
    assert main._round_guard.owner is None
    assert main._round_guard.open_rounds == 0
    assert main._round_guard.needs_reset is True
    assert main._round_guard.aborted_holder is not None
    assert draft_a_holder_tag in main._round_guard.aborted_holder

    for blocked_call in (
        lambda: main.dispatch_start(x_main, ids_main, w_main),
        lambda: main.dispatch_wait(),
        lambda: main.combine_start(ep_main),
        lambda: main.combine_wait(ep_main, out=out_main),
        lambda: draft_b.dispatch_start(x_draft, ids_draft, w_draft),
        lambda: draft_b.dispatch_wait(),
        lambda: draft_b.combine_start(ep_draft),
        lambda: draft_b.combine_wait(ep_draft, out=out_draft),
    ):
        with pytest.raises(RuntimeError, match="closed mid-round.*reset_state"):
            blocked_call()

    # Collective reset_state() on the owner (or a live sibling alias) clears the
    # poisoned guard and restores safe interleaved rounds.
    main.reset_state()
    assert main._round_guard.needs_reset is False
    assert main._round_guard.aborted_holder is None

    main_disp.values.view(torch.uint8).fill_(0x55)
    main_disp.topk_ids.fill_(17)
    draft_b.dispatch_start(x_draft, ids_draft, w_draft)
    draft_b_disp = draft_b.dispatch_wait()
    # alias_scratch=False keeps private scratch storage distinct from main (zero clobber).
    assert draft_b_disp.values.data_ptr() != main_disp.values.data_ptr()
    assert draft_b_disp.topk_ids.data_ptr() != main_disp.topk_ids.data_ptr()
    draft_b_disp.values.view(torch.uint8).fill_(0x99)
    draft_b_disp.topk_ids.fill_(41)
    assert int(main_disp.values.view(torch.uint8)[0, 0].item()) == 0x55
    assert int(main_disp.topk_ids[0, 0].item()) == 17
    draft_b.combine_start(ep_draft)
    draft_b.combine_wait(ep_draft, out=out_draft)


def test_pcie_ep_a2a_alias_validation_safe_on_single_gpu_host(monkeypatch):
    """_patch_cpu_ep_runtime_init handles 1-GPU hosts (CUDA_VISIBLE_DEVICES=0) on cuda:1 checks."""
    from b12x.comm.pcie import pcie_ep_a2a as mod
    from b12x.comm.pcie.pcie_ep_a2a import PCIeEpAllToAll

    fake_ipc, _, _, _ = _patch_cpu_ep_runtime_init(monkeypatch, world_size=4, rank=0)
    monkeypatch.setattr(mod.torch.cuda, "is_available", lambda: True)

    def _single_gpu_props(idx):
        if int(idx) != 0:
            raise AssertionError("Invalid device id")
        raise AssertionError("get_visible_sm_count should be patched on CPU tests")

    monkeypatch.setattr(mod.torch.cuda, "get_device_properties", _single_gpu_props)
    group = object()
    main = PCIeEpAllToAll(
        group,
        torch.device("cuda", 0),
        max_local_tokens=64,
        hidden_size=256,
        local_experts=8,
        topk=2,
        dispatch_codec="mxfp8",
        combine_codec="mxfp8",
        num_banks=2,
        ipc=fake_ipc,
    )
    with pytest.raises(ValueError, match="device"):
        PCIeEpAllToAll(
            group,
            torch.device("cuda", 1),
            max_local_tokens=32,
            hidden_size=256,
            local_experts=4,
            topk=2,
            dispatch_codec="mxfp8",
            combine_codec="mxfp8",
            num_banks=2,
            alias_from=main,
        )


def test_pcie_ep_a2a_resolve_ptxas_falls_back_to_triton_and_skips_when_absent(
    monkeypatch, tmp_path
):
    """Shared ptxas helpers locate Triton-bundled ptxas, skip locally, fail closed in CI, and pin 12.9."""
    fake_ptxas = tmp_path / "backends" / "nvidia" / "bin" / "ptxas"
    fake_ptxas.parent.mkdir(parents=True)
    fake_ptxas.write_text(
        "#!/bin/sh\necho 'Cuda compilation tools, release 12.9, V12.9.86'\n"
    )
    fake_ptxas.chmod(0o755)

    other_ptxas = tmp_path / "sys_cuda" / "bin" / "ptxas"
    other_ptxas.parent.mkdir(parents=True)
    other_ptxas.write_text(
        "#!/bin/sh\necho 'Cuda compilation tools, release 12.9, V12.9.86'\n"
    )
    other_ptxas.chmod(0o755)

    monkeypatch.setattr(shutil, "which", lambda _name: None)
    monkeypatch.delenv("CUDA_HOME", raising=False)
    monkeypatch.delenv("CI", raising=False)
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    orig_is_file = Path.is_file

    def _hide_system_cuda(self: Path) -> bool:
        if str(self) == "/usr/local/cuda/bin/ptxas":
            return False
        return orig_is_file(self)

    monkeypatch.setattr(Path, "is_file", _hide_system_cuda)

    class _FakeTriton:
        __file__ = str(tmp_path / "__init__.py")

    import sys

    monkeypatch.setitem(sys.modules, "triton", _FakeTriton)
    assert _resolve_ptxas() == str(fake_ptxas)
    assert _ptxas_version(str(fake_ptxas)) == (12, 9)
    assert _ptxas_build_version(str(fake_ptxas)) == (12, 9, 86)
    assert _is_cuda129_ptxas(str(fake_ptxas)) is True
    # Standalone / system CUDA 12.9.86 binary shares the exact cliff build and
    # must match identically without Triton path coupling.
    assert _is_cuda129_ptxas(str(other_ptxas)) is True
    # Newer 12.9.x builds, other CUDA releases, or unparseable output must fail
    # closed so genuine 8 B rank-0 regressions on newer builds are never masked.
    fake_ptxas.write_text(
        "#!/bin/sh\necho 'Cuda compilation tools, release 12.9, V12.9.99'\n"
    )
    assert _ptxas_version(str(fake_ptxas)) == (12, 9)
    assert _ptxas_build_version(str(fake_ptxas)) == (12, 9, 99)
    assert _is_cuda129_ptxas(str(fake_ptxas)) is False
    fake_ptxas.write_text(
        "#!/bin/sh\necho 'Cuda compilation tools, release 12.8, V12.8.0'\n"
    )
    assert _is_cuda129_ptxas(str(fake_ptxas)) is False
    fake_ptxas.write_text(
        "#!/bin/sh\necho 'Cuda compilation tools, release 13.4, V13.4.59'\n"
    )
    assert _is_cuda129_ptxas(str(fake_ptxas)) is False
    fake_ptxas.write_text("#!/bin/sh\necho 'unparseable'\n")
    assert _ptxas_version(str(fake_ptxas)) is None
    assert _ptxas_build_version(str(fake_ptxas)) is None
    assert _is_cuda129_ptxas(str(fake_ptxas)) is False

    fake_ptxas.write_text(
        "#!/bin/sh\n"
        'if [ "$1" = "--version" ]; then\n'
        "  echo 'Cuda compilation tools, release 13.4, V13.4.59'\n"
        "  exit 0\n"
        "fi\n"
        "echo 'ptxas info    : Used 32 registers' >&2\n"
    )
    fake_ptxas.chmod(0o755)
    from tests.experimental.b12x.comm import _ptxas_helpers as ptxas_helpers

    def _fake_compile(_launcher, *_args, options=""):
        dump_dir = Path(options.split("--dump-dir ")[1].strip())
        (dump_dir / "fake.ptx").write_text(".version 8.0\n")

    monkeypatch.setattr(ptxas_helpers.cute, "compile", _fake_compile)
    with pytest.raises(AssertionError, match="ptxas did not report stack frame bytes"):
        _compile_and_ptxas_check(None)

    fake_ptxas.write_text(
        "#!/bin/sh\n"
        'if [ "$1" = "--version" ]; then\n'
        "  echo 'Cuda compilation tools, release 13.4, V13.4.59'\n"
        "  exit 0\n"
        "fi\n"
        "echo 'ptxas info    : 0 bytes stack frame' >&2\n"
        "echo 'ptxas info    : Used 32 registers' >&2\n"
    )
    fake_ptxas.chmod(0o755)
    with pytest.raises(AssertionError, match="ptxas did not report spill store bytes"):
        _compile_and_ptxas_check(None)

    fake_ptxas.write_text(
        "#!/bin/sh\n"
        'if [ "$1" = "--version" ]; then\n'
        "  echo 'Cuda compilation tools, release 13.4, V13.4.59'\n"
        "  exit 0\n"
        "fi\n"
        "echo 'ptxas info    : 0 bytes stack frame, 0 bytes spill stores' >&2\n"
        "echo 'ptxas info    : Used 32 registers' >&2\n"
    )
    fake_ptxas.chmod(0o755)
    with pytest.raises(AssertionError, match="ptxas did not report spill load bytes"):
        _compile_and_ptxas_check(None)

    fake_ptxas.write_text(
        "#!/bin/sh\n"
        'if [ "$1" = "--version" ]; then\n'
        "  echo 'Cuda compilation tools, release 13.4, V13.4.59'\n"
        "  exit 0\n"
        "fi\n"
        "echo 'ptxas info    : 0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads' >&2\n"
        "echo 'ptxas info    : Used 32 registers' >&2\n"
    )
    fake_ptxas.chmod(0o755)
    assert _compile_and_ptxas_check(None) == ".version 8.0\n"
    with pytest.raises(AssertionError, match="excessive register count"):
        _compile_and_ptxas_check(None, max_regs=16)

    fake_ptxas.unlink()
    assert _resolve_ptxas() is None
    with pytest.raises(pytest.skip.Exception, match="ptxas not available"):
        _compile_and_ptxas_check(None)
    monkeypatch.setenv("CI", "true")
    with pytest.raises(pytest.fail.Exception, match="ptxas not available in CI"):
        _compile_and_ptxas_check(None)
    monkeypatch.delenv("CI")
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    with pytest.raises(pytest.fail.Exception, match="ptxas not available in CI"):
        _require_ptxas()


def test_pcie_ep_a2a_ptx_param_and_ep_out_guard_verifiers():
    """Unit-test scalar-param bounds, trailing non-scalar tolerance, and ep_out taint anchor."""
    # 1. Trailing non-scalar `.param` (e.g. lowered stream) after `max_ep_tokens` is
    #    accepted, while an accidental extra 32-bit scalar param is rejected by max bound.
    ptx_with_trailing_stream = """
.visible .entry k_test(
    .param .align 8 .b8 k_test_param_0[8],
    .param .align 8 .b8 k_test_param_1[16],
    .param .align 8 .b8 k_test_param_2[16],
    .param .u32 k_test_param_3,
    .param .u32 k_test_param_4,
    .param .u64 k_test_param_5
)
{
    ld.param.b64 %rd10, [k_test_param_0];
    ld.param.b64 %rd12, [k_test_param_1];
    ld.param.b64 %rd13, [k_test_param_2];
    ld.param.b32 %r12, [k_test_param_3];
    ld.param.b32 %r13, [k_test_param_4];
    add.s64 %rd20, %rd13, %rd1;
    // Unrelated earlier load from param_2 (e.g. addend / peer record) scheduled first:
    ld.global.v4.u32 {%r1, %r2, %r3, %r4}, [%rd20];
$L__BB0_9:
    setp.ge.s32 %p11, %r82, %r13;
    @%p11 bra $L__BB0_11;
    add.s64 %rd37, %rd36, %rd12;
    add.s64 %rd35, %rd37, %rd10;
    ld.global.v4.u32 {%r84, %r85, %r86, %r87}, [%rd35];
$L__BB0_11:
    ret;
}
"""
    reg = _last_scalar_i32_param_reg(
        ptx_with_trailing_stream,
        label="k_test",
        min_scalar_params=2,
        max_scalar_params=2,
        expected_tail_param_index=4,
    )
    assert reg == "%r13"
    with pytest.raises(AssertionError, match="expected 1\\.\\.=1 scalar 32-bit"):
        _last_scalar_i32_param_reg(
            ptx_with_trailing_stream,
            label="k_test",
            min_scalar_params=1,
            max_scalar_params=1,
        )
    with pytest.raises(AssertionError, match="expected trailing scalar max_ep_tokens"):
        _last_scalar_i32_param_reg(
            ptx_with_trailing_stream,
            label="k_test",
            min_scalar_params=2,
            max_scalar_params=2,
            expected_tail_param_index=3,
        )
    # Earlier unrelated param_2 load must be ignored and actual param_1 ep_out load verified.
    ep_loads = _verify_combine_wait_ep_out_guard(
        ptx_with_trailing_stream,
        max_ep_reg=reg,
        ep_out_param_index=1,
        expected_total_params=6,
        expected_ep_out_loads=1,
    )
    assert len(ep_loads) == 1
    with pytest.raises(AssertionError, match="expected 5 .entry params"):
        _verify_combine_wait_ep_out_guard(
            ptx_with_trailing_stream,
            max_ep_reg=reg,
            ep_out_param_index=1,
            expected_total_params=5,
        )
    with pytest.raises(
        AssertionError, match="expected 2 ep_out ld\\.global\\.v4\\.u32"
    ):
        _verify_combine_wait_ep_out_guard(
            ptx_with_trailing_stream,
            max_ep_reg=reg,
            ep_out_param_index=1,
            expected_ep_out_loads=2,
        )
    with pytest.raises(AssertionError, match="not a 64-bit pointer/tensor descriptor"):
        _verify_combine_wait_ep_out_guard(
            ptx_with_trailing_stream,
            max_ep_reg=reg,
            ep_out_param_index=3,
        )

    # 2. Negated `<` branch (`setp.lt` + `@!%p bra`) guarding ep_out also passes.
    ptx_lt_guard = ptx_with_trailing_stream.replace(
        "setp.ge.s32 %p11, %r82, %r13;\n    @%p11 bra $L__BB0_11;",
        "setp.lt.s32 %p11, %r82, %r13;\n    @!%p11 bra $L__BB0_11;",
    )
    assert (
        len(
            _verify_combine_wait_ep_out_guard(
                ptx_lt_guard, max_ep_reg=reg, ep_out_param_index=1
            )
        )
        == 1
    )

    # 3. Non-vacuity: guarding ONLY an earlier unrelated param_2 load while leaving
    #    the actual param_1 ep_out load unguarded MUST FAIL.
    ptx_wrong_load_guarded = """
.visible .entry k_bad(
    .param .align 8 .b8 k_bad_param_0[8],
    .param .align 8 .b8 k_bad_param_1[16],
    .param .align 8 .b8 k_bad_param_2[16],
    .param .u32 k_bad_param_3,
    .param .u32 k_bad_param_4
)
{
    ld.param.b64 %rd12, [k_bad_param_1];
    ld.param.b64 %rd13, [k_bad_param_2];
    ld.param.b32 %r13, [k_bad_param_4];
$L__BB0_1:
    setp.ge.s32 %p11, %r82, %r13;
    @%p11 bra $L__BB0_2;
    add.s64 %rd20, %rd13, %rd1;
    ld.global.v4.u32 {%r1, %r2, %r3, %r4}, [%rd20];
$L__BB0_2:
    add.s64 %rd35, %rd12, %rd1;
    ld.global.v4.u32 {%r84, %r85, %r86, %r87}, [%rd35];
    ret;
}
"""
    with pytest.raises(AssertionError, match="expected structural max_ep_tokens guard"):
        _verify_combine_wait_ep_out_guard(
            ptx_wrong_load_guarded, max_ep_reg="%r13", ep_out_param_index=1
        )

    # 4. Unsupported ep_out-derived global load forms (`[%rdA+%rdB]` reg+reg addressing
    #    or non-`.v4.u32` widths like `.v4.b32`/`.v2.u32`) must fail loudly instead of
    #    being silently dropped from the taint set.
    ptx_reg_plus_reg = ptx_with_trailing_stream.replace(
        "ld.global.v4.u32 {%r84, %r85, %r86, %r87}, [%rd35];",
        "ld.global.v4.u32 {%r84, %r85, %r86, %r87}, [%rd35];\n"
        "    ld.global.v4.u32 {%r88, %r89, %r90, %r91}, [%rd35+%rd10];",
    )
    with pytest.raises(
        AssertionError, match="unsupported ep_out-derived global load form"
    ):
        _verify_combine_wait_ep_out_guard(
            ptx_reg_plus_reg, max_ep_reg=reg, ep_out_param_index=1
        )
    ptx_wrong_width = ptx_with_trailing_stream.replace(
        "ld.global.v4.u32 {%r84, %r85, %r86, %r87}, [%rd35];",
        "ld.global.v4.b32 {%r84, %r85, %r86, %r87}, [%rd35];",
    )
    with pytest.raises(
        AssertionError, match="unsupported ep_out-derived global load form"
    ):
        _verify_combine_wait_ep_out_guard(
            ptx_wrong_width, max_ep_reg=reg, ep_out_param_index=1
        )

    # 5. Global loads overwriting a formerly ep_out-tainted `%rd` register (scalar or
    #    vector destination) must clear its taint so subsequent indirect loads through
    #    that loaded pointer are not falsely flagged as unguarded ep_out loads.
    ptx_reused_rd_after_ld_global = ptx_with_trailing_stream.replace(
        "$L__BB0_11:\n    ret;",
        "$L__BB0_11:\n"
        "    ld.global.u64 %rd35, [%rd20];\n"
        "    ld.global.v4.u32 {%r88, %r89, %r90, %r91}, [%rd35];\n"
        "    ret;",
    )
    assert (
        len(
            _verify_combine_wait_ep_out_guard(
                ptx_reused_rd_after_ld_global,
                max_ep_reg=reg,
                ep_out_param_index=1,
                expected_ep_out_loads=1,
            )
        )
        == 1
    )
    ptx_reused_vec_rd_after_ld_global = ptx_with_trailing_stream.replace(
        "$L__BB0_11:\n    ret;",
        "$L__BB0_11:\n"
        "    ld.global.v2.u64 {%rd35, %rd37}, [%rd20];\n"
        "    ld.global.v4.u32 {%r88, %r89, %r90, %r91}, [%rd35];\n"
        "    ld.global.v4.u32 {%r92, %r93, %r94, %r95}, [%rd37];\n"
        "    ret;",
    )
    assert (
        len(
            _verify_combine_wait_ep_out_guard(
                ptx_reused_vec_rd_after_ld_global,
                max_ep_reg=reg,
                ep_out_param_index=1,
                expected_ep_out_loads=1,
            )
        )
        == 1
    )

    # 6. ep_out-derived global loads with trailing cache-policy operands or an inline
    #    label prefix must still be caught rather than silently ignored, and `label_lines`
    #    must recognize the inline-labeled jump target so the original guarded load stays
    #    guarded and the failure points at the inline unguarded load's line (24, not 23).
    ptx_cache_hint = ptx_with_trailing_stream.replace(
        "$L__BB0_11:\n    ret;",
        "$L__BB0_11:\n"
        "    ld.global.L2::cache_hint.v4.u32 {%r88, %r89, %r90, %r91}, [%rd35], %rd50;\n"
        "    ret;",
    )
    with pytest.raises(
        AssertionError, match="unsupported ep_out-derived global load form"
    ):
        _verify_combine_wait_ep_out_guard(
            ptx_cache_hint, max_ep_reg=reg, ep_out_param_index=1
        )
    base_loads = _verify_combine_wait_ep_out_guard(
        ptx_with_trailing_stream,
        max_ep_reg=reg,
        ep_out_param_index=1,
        expected_ep_out_loads=1,
    )
    assert len(base_loads) == 1
    guarded_line = base_loads[0]
    unguarded_line = guarded_line + 1
    ptx_inline_label_guarded = ptx_with_trailing_stream.replace(
        "$L__BB0_11:\n    ret;",
        "$L__BB0_11: ret;",
    )
    assert (
        _verify_combine_wait_ep_out_guard(
            ptx_inline_label_guarded,
            max_ep_reg=reg,
            ep_out_param_index=1,
            expected_ep_out_loads=1,
        )
        == base_loads
    )
    ptx_inline_label = ptx_with_trailing_stream.replace(
        "$L__BB0_11:\n    ret;",
        "$L__BB0_11: ld.global.v4.u32 {%r88, %r89, %r90, %r91}, [%rd35];\n    ret;",
    )
    with pytest.raises(
        AssertionError,
        match=rf"expected structural max_ep_tokens guard.*\(line {unguarded_line}\):",
    ) as inline_exc:
        _verify_combine_wait_ep_out_guard(
            ptx_inline_label, max_ep_reg=reg, ep_out_param_index=1
        )
    assert f"(line {guarded_line})" not in str(inline_exc.value)

    # 7. `//` PTX comments mentioning `ld.global` (standalone or trailing an instruction)
    #    must be stripped before fail-closed `global_ld_keyword_pat` parsing.
    ptx_with_ld_global_comments = ptx_with_trailing_stream.replace(
        "$L__BB0_11:\n    ret;",
        "$L__BB0_11:\n"
        "    // ld.global.v4.u32 {%r88, %r89, %r90, %r91}, [%rd35];\n"
        "    ret; // trailing comment mentioning ld.global.b64\n",
    )
    assert (
        _verify_combine_wait_ep_out_guard(
            ptx_with_ld_global_comments,
            max_ep_reg=reg,
            ep_out_param_index=1,
            expected_ep_out_loads=1,
        )
        == base_loads
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_pcie_ep_a2a_alias_or_alloc_tensor_cuda_device_guard():
    """Real CUDA-source check for _alias_or_alloc_tensor matching vs mismatched expected_src_device."""
    from b12x.comm.pcie.pcie_ep_a2a import _alias_or_alloc_tensor

    dev0 = torch.device("cuda", 0)
    src = torch.zeros((64,), dtype=torch.int32, device=dev0)
    same, aliased_same = _alias_or_alloc_tensor(
        src,
        (32,),
        dtype=torch.int32,
        device=dev0,
        expected_src_device=dev0,
    )
    assert aliased_same is True
    assert same.data_ptr() == src.data_ptr()

    diff, aliased_diff = _alias_or_alloc_tensor(
        src,
        (32,),
        dtype=torch.int32,
        device=dev0,
        expected_src_device=torch.device("cuda", 1),
    )
    assert aliased_diff is False
    assert diff.data_ptr() != src.data_ptr()


def test_pcie_ep_a2a_alias_partial_scratch_fallback_and_device_mismatch(monkeypatch):
    """Oversized alias scratch falls back per-buffer to private allocations; device mismatch never aliases."""
    from b12x.comm.pcie.pcie_ep_a2a import PCIeEpAllToAll, _alias_or_alloc_tensor

    # Direct check of _alias_or_alloc_tensor device guard (src.device != expected_src_device).
    src_cpu = torch.zeros((64,), dtype=torch.int32, device="cpu")
    buf, aliased = _alias_or_alloc_tensor(
        src_cpu,
        (32,),
        dtype=torch.int32,
        device=torch.device("cpu"),
        expected_src_device=torch.device("cuda", 0),
    )
    assert aliased is False
    assert buf.data_ptr() != src_cpu.data_ptr()

    # Construct owner (mlt=64, topk=2 -> route_words=4, meta=1024) and alias
    # (mlt=48, topk=8 -> route_words=8, so _send_route_meta needs 4*48*8=1536 > 1024
    # AND _ep_topk_ids needs 192*8=1536 > owner 256*2=512), while IPC slab and _ep_values fit.
    fake_ipc, alloc_calls, _, _ = _patch_cpu_ep_runtime_init(
        monkeypatch, world_size=4, rank=0
    )
    fake_group = object()
    dev = torch.device("cuda", 0)
    owner = PCIeEpAllToAll(
        fake_group,
        dev,
        max_local_tokens=64,
        hidden_size=512,
        local_experts=16,
        topk=2,
        dispatch_codec="mxfp8",
        combine_codec="mxfp8",
        num_banks=2,
        ipc=fake_ipc,
    )
    alias = PCIeEpAllToAll(
        fake_group,
        dev,
        max_local_tokens=48,
        hidden_size=512,
        local_experts=16,
        topk=8,
        dispatch_codec="mxfp8",
        combine_codec="mxfp8",
        num_banks=2,
        alias_from=owner,
        alias_scratch=True,
    )
    assert len(alloc_calls) == 1
    assert alias.is_aliased is True
    assert alias.slab_bytes == 0
    # Compatible buffers still alias owner storage.
    assert alias._ep_values.data_ptr() == owner._ep_values.data_ptr()
    assert alias._send_peer_slot.data_ptr() == owner._send_peer_slot.data_ptr()
    # Larger buffers fall back cleanly to private allocations and register in zero_ranges().
    assert alias._send_route_meta.data_ptr() != owner._send_route_meta.data_ptr()
    assert alias._ep_topk_ids.data_ptr() != owner._ep_topk_ids.data_ptr()
    assert alias._ep_topk_weights.data_ptr() != owner._ep_topk_weights.data_ptr()
    alias_zero_ptrs = {addr for addr, _ in alias.zero_ranges()}
    assert alias._send_route_meta.data_ptr() in alias_zero_ptrs
    assert alias._ep_topk_weights.data_ptr() in alias_zero_ptrs
    assert alias._ep_values.data_ptr() not in alias_zero_ptrs


def test_pcie_ep_a2a_alias_real_collective_contract_rejects_peer_mismatch(monkeypatch):
    """Real _require_collective_contract rejects asymmetric aliased vs standalone peer setups."""
    from b12x.comm.pcie import pcie_ep_a2a as mod
    from b12x.comm.pcie import pcie_oneshot
    from b12x.comm.pcie.pcie_ep_a2a import PCIeEpAllToAll

    fake_ipc, _, _, _ = _patch_cpu_ep_runtime_init(monkeypatch, world_size=2, rank=0)
    # Restore real _require_collective_contract and simulate rank 1 passing standalone contract.
    monkeypatch.setattr(
        mod, "_require_collective_contract", pcie_oneshot._require_collective_contract
    )
    peer_contracts: list[object] = []

    def _fake_broadcast_gather(payload, group):
        if peer_contracts:
            return [payload, peer_contracts[0]]
        return [payload, payload]

    monkeypatch.setattr(
        pcie_oneshot, "_broadcast_gather_object", _fake_broadcast_gather
    )

    fake_group = object()
    dev = torch.device("cuda", 0)
    main = PCIeEpAllToAll(
        fake_group,
        dev,
        max_local_tokens=64,
        hidden_size=256,
        local_experts=8,
        topk=4,
        dispatch_codec="mxfp8",
        combine_codec="mxfp8",
        num_banks=2,
        ipc=fake_ipc,
    )

    # Peer rank 1 has the standalone (unaliased) contract for the exact same draft shape.
    standalone_peer_contract = (
        "pcie_ep_a2a",
        2,
        32,
        256,
        4,
        2,
        "mxfp8",
        "mxfp8",
        "interleaved",
        2,
    )
    peer_contracts.append(standalone_peer_contract)
    with pytest.raises(RuntimeError, match="contract differs across ranks"):
        PCIeEpAllToAll(
            fake_group,
            dev,
            max_local_tokens=32,
            hidden_size=256,
            local_experts=4,
            topk=2,
            dispatch_codec="mxfp8",
            combine_codec="mxfp8",
            num_banks=2,
            alias_from=main,
        )


def test_pcie_ep_a2a_aliased_draft_layout_sm120_ptx_compile(monkeypatch):
    """All 5 SM120 CuTe kernels compile cleanly (0 spills) for the constructor's aliased DSV41 C1024 draft layout."""
    import cuda.bindings.driver as cuda
    import cutlass.cute as cute
    from b12x._lib.utils.pointers import make_ptr
    from b12x.comm.pcie._ep_a2a_cute import (
        EpSlabLayout,
        _EpCombinePushLaunch,
        _EpCombineWaitReduceLaunch,
        _EpDispatchPushLaunch,
        _EpDispatchWaitUnpackLaunch,
        _EpRoutePlanLaunch,
    )
    from b12x.comm.pcie.pcie_ep_a2a import PCIeEpAllToAll
    from cutlass.cutlass_dsl import BFloat16, Float32, Int32, Int64, Uint8, Uint32

    fake_ipc, _, _, _ = _patch_cpu_ep_runtime_init(monkeypatch, world_size=4, rank=0)
    fake_group = object()
    dev = torch.device("cuda", 0)
    main = PCIeEpAllToAll(
        fake_group,
        dev,
        max_local_tokens=4096,
        hidden_size=5120,
        local_experts=96,
        topk=6,
        dispatch_codec="mxfp8",
        combine_codec="mxfp8",
        num_banks=4,
        ipc=fake_ipc,
    )
    draft = PCIeEpAllToAll(
        fake_group,
        dev,
        max_local_tokens=1024,
        hidden_size=5120,
        local_experts=16,
        topk=3,
        dispatch_codec="mxfp8",
        combine_codec="mxfp8",
        num_banks=4,
        alias_from=main,
    )
    main_lay = main.layout
    draft_own = EpSlabLayout.build(
        world_size=4,
        max_local_tokens=1024,
        hidden_size=5120,
        topk=3,
        dispatch_codec="mxfp8",
        combine_codec="mxfp8",
        num_banks=4,
    )
    draft_aliased = draft.layout
    # Cache key isolation: constructor's aliased layout hashes distinctly from both main and standalone draft.
    assert len({main_lay, draft_own, draft_aliased}) == 3

    cu = cuda.CUstream(0)
    p_bf16 = make_ptr(BFloat16, 0x10000, cute.AddressSpace.gmem, assumed_align=16)
    p_u8 = make_ptr(Uint8, 0x20000, cute.AddressSpace.gmem, assumed_align=16)
    p_u8_256 = make_ptr(Uint8, 0x20000, cute.AddressSpace.gmem, assumed_align=256)
    p_i32 = make_ptr(Int32, 0x30000, cute.AddressSpace.gmem, assumed_align=16)
    p_i32_4 = make_ptr(Int32, 0x30000, cute.AddressSpace.gmem, assumed_align=4)
    p_f32 = make_ptr(Float32, 0x40000, cute.AddressSpace.gmem, assumed_align=16)
    p_u32 = make_ptr(Uint32, 0x50000, cute.AddressSpace.gmem, assumed_align=16)
    p_i64 = make_ptr(Int64, 0x60000, cute.AddressSpace.gmem, assumed_align=16)

    ptx_rp = _compile_and_ptxas_check(
        _EpRoutePlanLaunch(
            world_size=4,
            my_rank=0,
            local_experts=16,
            topk=3,
            interleaved=True,
            use_pdl=True,
        ),
        p_i32_4,
        p_f32,
        p_i32_4,
        p_i32,
        p_i32,
        p_i32,
        p_f32,
        p_u32,
        Int32(1024),
        cu,
    )
    assert "griddepcontrol.wait" in ptx_rp

    ptx_dp = _compile_and_ptxas_check(
        _EpDispatchPushLaunch(
            layout=draft_aliased, my_rank=0, threads=320, use_pdl=True
        ),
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
        Int32(32),
        cu,
    )
    assert "griddepcontrol.launch_dependents" in ptx_dp

    ptx_dw = _compile_and_ptxas_check(
        _EpDispatchWaitUnpackLaunch(
            layout=draft_aliased, my_rank=0, threads=352, use_pdl=True
        ),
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
        Int32(4096),
        Int32(32),
        cu,
    )
    assert "griddepcontrol.wait" in ptx_dw

    ptx_cp = _compile_and_ptxas_check(
        _EpCombinePushLaunch(
            layout=draft_aliased,
            my_rank=0,
            threads=320,
            use_pdl=True,
            per_peer_release=True,
        ),
        p_bf16,
        p_i32,
        p_i32,
        p_i64,
        p_u32,
        p_u32,
        Int32(4096),
        Int32(32),
        cu,
    )
    assert "st.release.sys.global.u64" in ptx_cp

    ptx_cw = _compile_and_ptxas_check(
        _EpCombineWaitReduceLaunch(
            layout=draft_aliased, my_rank=0, has_addend=True, threads=320, use_pdl=True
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
        cu,
    )
    assert "griddepcontrol.launch_dependents" in ptx_cw


def _gpu_interleaved_alias_worker(rank: int, world: int, port: int, q) -> None:
    import torch.distributed as dist

    from b12x.comm.pcie.pcie_ep_a2a import PCIeEpAllToAll, ep_all_to_all_reference

    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group(
        "gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world,
    )
    main = None
    draft = None
    worker_ok = False
    rb = _SafeGpuReadback(device)
    try:
        main = PCIeEpAllToAll(
            dist.group.WORLD,
            device,
            max_local_tokens=64,
            hidden_size=512,
            local_experts=16,
            topk=6,
            dispatch_codec="mxfp8",
            combine_codec="mxfp8",
            num_banks=2,
        )
        draft = PCIeEpAllToAll(
            dist.group.WORLD,
            device,
            max_local_tokens=32,
            hidden_size=512,
            local_experts=8,
            topk=3,
            dispatch_codec="mxfp8",
            combine_codec="mxfp8",
            num_banks=2,
            alias_from=main,
        )
        assert draft.slab_bytes == 0
        main.prime(has_addend=True)
        draft.prime(has_addend=True)
        main.reset_state()
        draft.reset_state()

        def _expert_fn(scale_factor: float):
            def _fn(r, ep_x, ep_ids, ep_w):
                valid = (ep_ids >= 0).float() * ep_w
                wsum = valid.sum(dim=-1, keepdim=True).to(ep_x.dtype)
                return (ep_x * wsum * scale_factor).to(torch.bfloat16)

            return _fn

        # Interleave 6 rounds (main -> draft -> main -> draft -> main -> draft)
        # wrapping across both banks multiple times on the shared epoch ring.
        for step in range(6):
            is_draft = (step % 2) == 1
            rt = draft if is_draft else main
            m_loc = 24 if is_draft else 48
            topk = 3 if is_draft else 6
            local_experts = 8 if is_draft else 16
            total_experts = local_experts * world

            gen = torch.Generator(device="cpu").manual_seed(1000 + step)
            xs_cpu = [
                torch.randn((m_loc, 512), generator=gen, dtype=torch.bfloat16) * 0.5
                for _ in range(world)
            ]
            ids_cpu = [
                torch.randint(
                    0, total_experts, (m_loc, topk), generator=gen, dtype=torch.int32
                )
                for _ in range(world)
            ]
            w_cpu = [
                torch.softmax(
                    torch.randn((m_loc, topk), generator=gen, dtype=torch.float32),
                    dim=-1,
                )
                for _ in range(world)
            ]
            add_cpu = [
                torch.randn((m_loc, 512), generator=gen, dtype=torch.bfloat16) * 0.25
                for _ in range(world)
            ]
            scale_factor = 0.75 if is_draft else 1.25
            ref_outs, _ = ep_all_to_all_reference(
                xs_cpu,
                ids_cpu,
                w_cpu,
                _expert_fn(scale_factor),
                local_experts=local_experts,
                dispatch_codec="mxfp8",
                combine_codec="mxfp8",
                rank_addends=add_cpu,
            )

            x = xs_cpu[rank].to(device)
            ids = ids_cpu[rank].to(device)
            w = w_cpu[rank].to(device)
            add = add_cpu[rank].to(device)
            disp = rt.dispatch(x, ids, w)
            # Dequantize dispatched mxfp8 values to run matching local expert fn.
            n_ep = disp.values.shape[0]
            vals_f32 = disp.values.float().reshape(n_ep, 512 // 32, 32)
            assert disp.scales is not None
            sc = torch.pow(2.0, disp.scales.float() - 127.0).unsqueeze(-1)
            sc = torch.where(disp.scales.unsqueeze(-1) > 0, sc, torch.zeros_like(sc))
            ep_x = (vals_f32 * sc).reshape(n_ep, 512).to(torch.bfloat16)
            ep_out = _expert_fn(scale_factor)(
                rank, ep_x, disp.topk_ids, disp.topk_weights
            )
            got = rt.combine(ep_out, addend=add)
            torch.cuda.synchronize(device)
            expected = ref_outs[rank].to(device)
            close_ok, max_diff_bits = rb.read_i64(
                torch.stack(
                    [
                        torch.isclose(
                            got.float(), expected.float(), atol=5e-2, rtol=5e-2
                        )
                        .all()
                        .to(torch.int64),
                        (got.float() - expected.float())
                        .abs()
                        .max()
                        .to(torch.float32)
                        .view(torch.int32)
                        .to(torch.int64),
                    ]
                )
            )
            assert close_ok != 0, (
                f"step={step} rank={rank} max_diff={_i32_bits_to_f32(max_diff_bits)}"
            )

        # Shared monotonic epoch counter must reflect all 6 interleaved rounds (1 + 6 = 7).
        assert rb.read_i64(main._epoch_state) == [7, 7, 7, 7]
        worker_ok = True
        q.put((rank, "ok"))
    finally:
        if draft is not None:
            draft.close()
        if main is not None and worker_ok:
            main.close()
        dist.destroy_process_group()


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < 2,
    reason="requires >= 2 CUDA GPUs",
)
def test_pcie_ep_a2a_alias_from_interleaved_multigpu_roundtrip():
    """Multi-GPU interleaved main/draft rounds sharing one IPC slab match exact reference.

    Runs 4 ranks on hosts with >=4 GPUs and falls back to 2 ranks on 2-GPU hosts.
    """
    import multiprocessing as mp
    import socket

    if torch.cuda.get_device_capability(0)[0] < 12:
        pytest.skip("SM120 required")
    if not torch.cuda.can_device_access_peer(0, 1):
        pytest.skip("PCIe P2P peer access required")

    world_size = 4 if torch.cuda.device_count() >= 4 else 2
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [
        ctx.Process(
            target=_gpu_interleaved_alias_worker, args=(rank, world_size, port, q)
        )
        for rank in range(world_size)
    ]
    try:
        for p in procs:
            p.start()
        for p in procs:
            p.join(timeout=120)
            assert p.exitcode == 0
        results = sorted(q.get(timeout=5) for _ in range(world_size))
        assert results == [(r, "ok") for r in range(world_size)]
    finally:
        for p in procs:
            if p.is_alive():
                p.terminate()
                p.join(timeout=10)


def test_pcie_ep_a2a_alias_init_collective_failure_rollback(monkeypatch):
    """Asymmetric single-rank failure during alias _init_runtime_tensors fails and cleans up all ranks."""
    from b12x.comm.pcie import pcie_ep_a2a as mod
    from b12x.comm.pcie import pcie_oneshot
    from b12x.comm.pcie.pcie_ep_a2a import PCIeEpAllToAll

    fake_ipc, _, _, _ = _patch_cpu_ep_runtime_init(monkeypatch, world_size=2, rank=0)
    group = object()
    dev = torch.device("cuda", 0)
    main = PCIeEpAllToAll(
        group,
        dev,
        max_local_tokens=64,
        hidden_size=256,
        local_experts=8,
        topk=2,
        dispatch_codec="mxfp8",
        combine_codec="mxfp8",
        num_banks=2,
        ipc=fake_ipc,
    )
    assert main in main._round_guard.members

    # Use real _finish_collective_unowned_runtime_setup with simulated 2-rank all_gather_object:
    # Case A: local rank succeeds in _init_runtime_tensors, remote peer rank 1 fails -> local rank
    # must still raise, destroy both created CUDA sync events, detach, and leave main untouched.
    monkeypatch.setattr(
        mod,
        "_finish_collective_unowned_runtime_setup",
        pcie_oneshot._finish_collective_unowned_runtime_setup,
    )
    created_events: list[object] = []
    destroyed_events: list[object] = []

    def _track_create():
        ev = object()
        created_events.append(ev)
        return ev

    monkeypatch.setattr(mod, "_create_cuda_event", _track_create)
    monkeypatch.setattr(mod, "_destroy_cuda_event", destroyed_events.append)

    call_idx = [0]

    def _peer_failed_gather(obj, _group):
        call_idx[0] += 1
        # First call is init status exchange (rank 1 failed); second call is rollback status (both ok).
        if call_idx[0] == 1:
            return [obj, ("RuntimeError: peer rank 1 OOM",)]
        return [obj, ()]

    monkeypatch.setattr(pcie_oneshot, "_broadcast_gather_object", _peer_failed_gather)

    with pytest.raises(RuntimeError, match="peer rank 1 OOM"):
        PCIeEpAllToAll(
            group,
            dev,
            max_local_tokens=32,
            hidden_size=256,
            local_experts=4,
            topk=2,
            dispatch_codec="mxfp8",
            combine_codec="mxfp8",
            num_banks=2,
            alias_from=main,
        )
    assert len(created_events) == 2
    assert set(map(id, destroyed_events)) == set(map(id, created_events))
    assert list(main._round_guard.members) == [main]
    assert not main._is_closed()

    # Case B: local rank fails on creating the 2nd CUDA event -> 1st event must be destroyed
    # during coordinated rollback without leaking.
    created_events.clear()
    destroyed_events.clear()

    def _fail_second_event():
        if len(created_events) == 1:
            raise RuntimeError("cuEventCreate failed on second event")
        ev = object()
        created_events.append(ev)
        return ev

    def _local_failed_gather(obj, _group):
        return [obj, ()]

    monkeypatch.setattr(mod, "_create_cuda_event", _fail_second_event)
    monkeypatch.setattr(pcie_oneshot, "_broadcast_gather_object", _local_failed_gather)

    with pytest.raises(RuntimeError, match="cuEventCreate failed on second event"):
        PCIeEpAllToAll(
            group,
            dev,
            max_local_tokens=32,
            hidden_size=256,
            local_experts=4,
            topk=2,
            dispatch_codec="mxfp8",
            combine_codec="mxfp8",
            num_banks=2,
            alias_from=main,
        )
    assert len(created_events) == 1
    assert destroyed_events == created_events
    assert list(main._round_guard.members) == [main]


def test_pcie_ep_a2a_alias_reset_state_clears_group_memos_and_scratch(monkeypatch):
    """reset_state() on owner or any alias clears memos, owner trailing rows, and private alias scratch."""
    from b12x.comm.pcie.pcie_ep_a2a import PCIeEpAllToAll

    fake_ipc, _, _, _ = _patch_cpu_ep_runtime_init(monkeypatch, world_size=2, rank=0)
    group = object()
    dev = torch.device("cuda", 0)
    main = PCIeEpAllToAll(
        group,
        dev,
        max_local_tokens=32,
        hidden_size=256,
        local_experts=8,
        topk=4,
        dispatch_codec="mxfp8",
        combine_codec="mxfp8",
        num_banks=2,
        ipc=fake_ipc,
    )
    draft_shared = PCIeEpAllToAll(
        group,
        dev,
        max_local_tokens=8,
        hidden_size=256,
        local_experts=4,
        topk=2,
        dispatch_codec="mxfp8",
        combine_codec="mxfp8",
        num_banks=2,
        alias_from=main,
        alias_scratch=True,
    )
    draft_private = PCIeEpAllToAll(
        group,
        dev,
        max_local_tokens=8,
        hidden_size=256,
        local_experts=4,
        topk=2,
        dispatch_codec="mxfp8",
        combine_codec="mxfp8",
        num_banks=2,
        alias_from=main,
        alias_scratch=False,
    )
    for rt in (main, draft_shared, draft_private):
        rt.device = torch.device("cpu")

    # Dirty all memos, owner tail rows, and private alias scratch, then reset via owner.
    for rt, memo in ((main, 24), (draft_shared, 6), (draft_private, 4)):
        rt._last_dispatch_m_loc = memo
        rt._dispatch_start_stream_int = 100 + memo
        rt._combine_start_stream_int = 200 + memo
    main._send_peer_slot.fill_(5)
    main._ep_topk_ids.fill_(9)
    draft_private._send_peer_slot.fill_(7)
    draft_private._ep_topk_ids.fill_(11)
    draft_private._send_counts.fill_(3)

    main.reset_state()
    for rt in (main, draft_shared, draft_private):
        assert rt._last_dispatch_m_loc is None
        assert rt._dispatch_start_stream_int is None
        assert rt._combine_start_stream_int is None
    assert (main._send_peer_slot == -1).all()
    assert (main._ep_topk_ids == -1).all()
    assert (draft_private._send_peer_slot == -1).all()
    assert (draft_private._ep_topk_ids == -1).all()
    assert (draft_private._send_counts == 0).all()

    # Now dirty owner trailing rows [8:32] and sibling draft_private, then reset via draft_shared.
    main._send_peer_slot[12:, :].fill_(4)
    main._ep_topk_ids[20:, :].fill_(6)
    draft_private._last_dispatch_m_loc = 5
    draft_private._ep_topk_ids.fill_(13)
    main._last_dispatch_m_loc = 20

    draft_shared.reset_state()
    assert main._last_dispatch_m_loc is None
    assert draft_private._last_dispatch_m_loc is None
    assert (main._send_peer_slot == -1).all()
    assert (main._ep_topk_ids == -1).all()
    assert (draft_private._ep_topk_ids == -1).all()
