"""CPU structural, SM120a PTX ordering, and GPU PDL race tests for PrequantRoutePlanCute.

Verifies that ``PrequantRoutePlanCute.fused_single_cta_kernel`` never writes global
``task_head`` / ``p2_task_head`` before ``griddepcontrol_wait()`` under SM120 PDL,
preventing cross-kernel clobbering of a preceding PDL-releasing producer and preventing
late primary atomic increments from leaking non-zero heads into Phase 1 / Phase 2.
"""

from __future__ import annotations

import ast
import glob
import inspect
import os
import re
import shutil
import subprocess
import tempfile
import textwrap

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import pytest
import torch
from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream
from cutlass.cutlass_dsl import Int32

from b12x._lib.intrinsics.atomics import atomic_add_global_i32
from b12x._lib.intrinsics.memory import get_ptr_as_int64
from b12x.moe._shared.kernels.prequant_route_cute import PrequantRoutePlanCute


def _is_sm120_cuda() -> bool:
    if not torch.cuda.is_available():
        return False
    major, minor = torch.cuda.get_device_capability(0)
    return major == 12 and minor == 0


def _requires_sm120():
    return pytest.mark.skipif(
        not _is_sm120_cuda(),
        reason="requires an SM120 (RTX 5090 / RTX PRO 6000) CUDA device",
    )


class _DelayProducerPdl:
    """Preceding PDL-releasing primary kernel that overlaps its dependent via
    ``griddepcontrol_launch_dependents()``, burns runtime-parameterized compute,
    and then reads/advances ``task_head`` and ``p2_task_head`` via ``atomicAdd``."""

    @cute.jit
    def __call__(
        self,
        task_head: cute.Tensor,
        p2_task_head: cute.Tensor,
        observed: cute.Tensor,
        spin_iters: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(task_head, p2_task_head, observed, spin_iters).launch(
            grid=(1, 1, 1),
            block=(32, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        task_head: cute.Tensor,
        p2_task_head: cute.Tensor,
        observed: cute.Tensor,
        spin_iters: Int32,
    ):
        tx, _, _ = cute.arch.thread_idx()
        cute.arch.griddepcontrol_launch_dependents()
        if Int32(tx) == Int32(0):
            acc = observed[Int32(2)] + Int32(1)
            i = Int32(0)
            while i < spin_iters:
                acc = acc * Int32(1664525) + Int32(1013904223)
                i += Int32(1)
            observed[Int32(2)] = acc
            old_h1 = atomic_add_global_i32(
                get_ptr_as_int64(task_head, Int32(0)), Int32(1)
            )
            old_h2 = atomic_add_global_i32(
                get_ptr_as_int64(p2_task_head, Int32(0)), Int32(1)
            )
            observed[Int32(0)] = old_h1
            observed[Int32(1)] = old_h2


def _reference_route_plan(
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    num_experts: int,
    tile_m: int,
    num_topk: int,
    store_pair_idx: bool,
    gate_tile_cnt: int,
):
    ids = topk_ids.cpu().tolist()
    ws = topk_weights.cpu().tolist()
    counts = [0] * num_experts
    per_expert: list[list[tuple[int, float]]] = [[] for _ in range(num_experts)]
    for idx, (e, w) in enumerate(zip(ids, ws)):
        if 0 <= e < num_experts:
            counts[e] += 1
            map_val = idx if store_pair_idx else (idx // num_topk)
            per_expert[e].append((map_val, float(w)))

    tile_base = [0] * (num_experts + 1)
    running = 0
    for e in range(num_experts):
        tile_base[e] = running
        running += (counts[e] + tile_m - 1) // tile_m
    tile_base[num_experts] = running

    expected_tiles = {}
    for e in range(num_experts):
        n_tiles = (counts[e] + tile_m - 1) // tile_m
        for ti in range(n_tiles):
            phys_tile = tile_base[e] + ti
            valid = min(tile_m, counts[e] - ti * tile_m)
            expected_tiles[phys_tile] = (e, valid)
    return counts, tile_base, per_expert, expected_tiles


def _check_route_outputs(
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    expert_tile_base: torch.Tensor,
    token_map: torch.Tensor,
    token_weights: torch.Tensor,
    task_expert: torch.Tensor,
    task_valid_rows: torch.Tensor,
    *,
    num_experts: int,
    tile_m: int,
    num_topk: int,
    store_pair_idx: bool,
    gate_tile_cnt: int,
):
    counts, ref_tile_base, per_expert, expected_tiles = _reference_route_plan(
        topk_ids,
        topk_weights,
        num_experts=num_experts,
        tile_m=tile_m,
        num_topk=num_topk,
        store_pair_idx=store_pair_idx,
        gate_tile_cnt=gate_tile_cnt,
    )
    assert expert_tile_base.cpu().tolist() == ref_tile_base

    tm_cpu = token_map.cpu().tolist()
    tw_cpu = token_weights.cpu().tolist()
    te_cpu = task_expert.cpu().tolist()
    tv_cpu = task_valid_rows.cpu().tolist()

    for phys_tile, (e, valid) in expected_tiles.items():
        meta_idx = phys_tile * gate_tile_cnt
        assert te_cpu[meta_idx] == e
        assert tv_cpu[meta_idx] == valid

    for e in range(num_experts):
        if counts[e] == 0:
            continue
        base_row = ref_tile_base[e] * tile_m
        got_pairs = sorted(
            (tm_cpu[base_row + r], round(tw_cpu[base_row + r], 6))
            for r in range(counts[e])
        )
        ref_pairs = sorted((m, round(w, 6)) for m, w in per_expert[e])
        assert got_pairs == ref_pairs


# =============================================================================
# 1. CPU Structural Verification (no GPU required)
# =============================================================================


@pytest.mark.parametrize("method_name", ["init_kernel", "fused_single_cta_kernel"])
def test_task_head_resets_strictly_follow_griddepcontrol_wait_ast(method_name: str):
    """Both kernels that zero global task_head/p2_task_head must do so after griddepcontrol_wait()."""
    method = getattr(PrequantRoutePlanCute, method_name)
    src = textwrap.dedent(inspect.getsource(method))
    tree = ast.parse(src)

    wait_lines: list[int] = []
    head_write_lines: list[tuple[str, int]] = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "griddepcontrol_wait"
        ):
            wait_lines.append(node.lineno)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if (
                    isinstance(target, ast.Subscript)
                    and isinstance(target.value, ast.Name)
                    and target.value.id in {"task_head", "p2_task_head"}
                ):
                    head_write_lines.append((target.value.id, node.lineno))

    assert len(wait_lines) == 1, (
        f"{method_name}: expected 1 griddepcontrol_wait, got {wait_lines}"
    )
    wait_line = wait_lines[0]
    written_names = {name for name, _ in head_write_lines}
    assert written_names == {"task_head", "p2_task_head"}
    for name, lineno in head_write_lines:
        assert lineno > wait_line, (
            f"{method_name}: global write to {name} at relative line {lineno} "
            f"precedes griddepcontrol_wait() at line {wait_line}"
        )


# =============================================================================
# 2. SM120a PTX Ordering & Zero-Spill Audit
# =============================================================================


def test_fused_single_cta_kernel_ptx_orders_head_resets_after_griddepcontrol_wait():
    """Compiled SM120a PTX must emit zero st.global instructions before griddepcontrol.wait."""
    E, M, topk, tile_m, gate_tiles = 32, 168, 3, 64, 18
    live = M * topk
    max_tiles = (live + E * tile_m) // tile_m + E

    fake_i32 = lambda n: make_fake_compact_tensor(
        cutlass.Int32, (n,), stride_order=(0,), assumed_align=4
    )
    fake_f32 = lambda n: make_fake_compact_tensor(
        cutlass.Float32, (n,), stride_order=(0,), assumed_align=4
    )
    fake_bf16_2d = make_fake_compact_tensor(
        cutlass.BFloat16, (1, 8), stride_order=(1, 0), assumed_align=16
    )
    stream = make_fake_stream(use_tvm_ffi_env_stream=False)

    planner = PrequantRoutePlanCute(
        tile_m=tile_m,
        num_topk=topk,
        store_pair_idx=True,
        zero_scatter=False,
        use_pdl=True,
    )

    with tempfile.TemporaryDirectory(prefix="prequant_route_ptx_") as td:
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
            options=f"--gpu-arch=sm_120a --keep-ptx --dump-dir={td}",
        )
        ptx_files = sorted(glob.glob(os.path.join(td, "*.ptx")))
        assert ptx_files, "expected CuTe PTX dump for PrequantRoutePlanCute"
        ptx_path = ptx_files[0]
        ptx = open(ptx_path, encoding="utf-8").read()

        # Extract fused_single_cta_kernel entry body
        m_start = re.search(
            r"\.visible\s+\.entry\s+\S*fused_single_cta_kernel\S*\(", ptx
        )
        assert m_start is not None, "fused_single_cta_kernel entry not found in PTX"
        rest = ptx[m_start.start() :]
        m_next = re.search(r"\n\.visible\s+\.entry\s+", rest[1:])
        body = rest if m_next is None else rest[: m_next.start() + 1]

        lines = body.splitlines()
        wait_idxs = [i for i, ln in enumerate(lines) if "griddepcontrol.wait;" in ln]
        dep_idxs = [
            i for i, ln in enumerate(lines) if "griddepcontrol.launch_dependents;" in ln
        ]
        st_global_idxs = [
            i for i, ln in enumerate(lines) if re.search(r"\bst\.global\b", ln)
        ]
        zero_store_idxs = [
            i
            for i, ln in enumerate(lines)
            if re.search(r"\bst\.global\.b32\s+\[%rd\d+\],\s*0;", ln)
        ]

        assert len(wait_idxs) == 1, f"expected 1 griddepcontrol.wait, got {wait_idxs}"
        assert len(dep_idxs) == 1, (
            f"expected 1 griddepcontrol.launch_dependents, got {dep_idxs}"
        )
        assert len(zero_store_idxs) >= 2, (
            f"expected 2 zero stores for task_head/p2_task_head, got {zero_store_idxs}"
        )
        assert all(idx > wait_idxs[0] for idx in st_global_idxs), (
            f"found st.global before griddepcontrol.wait: "
            f"wait={wait_idxs[0]}, st_global={st_global_idxs}"
        )
        assert all(wait_idxs[0] < idx < dep_idxs[0] for idx in zero_store_idxs), (
            f"zero stores not strictly bracketed by wait..launch_dependents: "
            f"wait={wait_idxs[0]}, zeros={zero_store_idxs}, dep={dep_idxs[0]}"
        )

        ptxas = shutil.which("ptxas")
        if ptxas is not None:
            cubin_out = os.path.join(td, "out.cubin")
            res = subprocess.run(
                [ptxas, "-arch=sm_120a", "-v", ptx_path, "-o", cubin_out],
                capture_output=True,
                text=True,
                check=True,
            )
            combined = res.stdout + "\n" + res.stderr
            assert (
                "0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads"
                in combined
            )


# =============================================================================
# 3. RTX 5090 Back-to-Back PDL Launch & Poison-Head Race Tests (CUDA Graph)
# =============================================================================


@_requires_sm120()
@pytest.mark.parametrize(
    "num_experts,num_tokens,num_topk,tile_m,zero_scatter,mask_tail",
    [
        # B6 draft EP4 (M_ep=168, live_routes=504 <= 2048 -> fused_single_cta_kernel)
        (32, 168, 3, 64, False, True),
        # B8 draft EP4 (M_ep=224, live_routes=672 <= 2048 -> fused_single_cta_kernel)
        (32, 224, 3, 64, False, True),
        # B6 target EP4 (M_ep=192, live_routes=1152 <= 2048 -> fused_single_cta_kernel)
        (96, 192, 6, 64, False, True),
        # B8 target EP4 (M_ep=256, live_routes=1536 <= 2048 -> fused_single_cta_kernel)
        (96, 256, 6, 64, False, False),
        # Multi-stage path (zero_scatter=True -> init_kernel)
        (32, 168, 3, 64, True, True),
        # Multi-stage path (live_routes=2304 > 2048, B12 target EP4 -> init_kernel)
        (96, 384, 6, 64, False, True),
    ],
)
def test_pdl_back_to_back_poison_heads_no_cross_kernel_race(
    num_experts: int,
    num_tokens: int,
    num_topk: int,
    tile_m: int,
    zero_scatter: bool,
    mask_tail: bool,
):
    """Back-to-back PDL launch inside a CUDA graph must neither clobber the primary's
    live reads/atomics on task_head/p2_task_head nor leave non-zero post-route heads."""
    torch.manual_seed(1234 + num_tokens + num_experts)
    dev = torch.device("cuda:0")
    live_routes = num_tokens * num_topk
    gate_tiles = 18
    max_tiles = (live_routes + num_experts * tile_m) // tile_m + num_experts

    topk_ids = torch.randint(
        0, num_experts, (live_routes,), dtype=torch.int32, device=dev
    )
    topk_weights = torch.rand((live_routes,), dtype=torch.float32, device=dev)
    if mask_tail:
        # Simulate EP4 1-live-lane tail masking (ep_topk_ids == -1 for inactive rows)
        active = min(live_routes, 7 * num_topk)
        topk_ids[active:] = -1
        topk_weights[active:] = 0.0

    row_counts = torch.full((num_experts,), 999, dtype=torch.int32, device=dev)
    expert_write_rows = torch.full((num_experts,), 999, dtype=torch.int32, device=dev)
    expert_tile_base = torch.full((num_experts + 1,), -1, dtype=torch.int32, device=dev)
    token_map = torch.full((max_tiles * tile_m,), -1, dtype=torch.int32, device=dev)
    token_weights = torch.full(
        (max_tiles * tile_m,), -1.0, dtype=torch.float32, device=dev
    )
    task_expert = torch.full(
        (max_tiles * gate_tiles,), -1, dtype=torch.int32, device=dev
    )
    task_valid_rows = torch.full(
        (max_tiles * gate_tiles,), -1, dtype=torch.int32, device=dev
    )
    scatter_out = (
        torch.full((num_tokens, 64), 7.5, dtype=torch.bfloat16, device=dev)
        if zero_scatter
        else torch.zeros((1, 8), dtype=torch.bfloat16, device=dev)
    )
    task_head = torch.empty((1,), dtype=torch.int32, device=dev)
    p2_task_head = torch.empty((1,), dtype=torch.int32, device=dev)
    observed = torch.zeros((3,), dtype=torch.int32, device=dev)

    poison1, poison2 = 0x1234567, 0x7654321
    spin_iters = 50000
    dl = lambda t: cute.runtime.from_dlpack(t, assumed_align=4)

    prod = _DelayProducerPdl()
    planner = PrequantRoutePlanCute(
        tile_m=tile_m,
        num_topk=num_topk,
        store_pair_idx=not zero_scatter,
        zero_scatter=zero_scatter,
        use_pdl=True,
    )

    cap_stream = torch.cuda.Stream(device=dev)
    cu_cap = cuda.CUstream(cap_stream.cuda_stream)
    prod_c = cute.compile(
        prod, dl(task_head), dl(p2_task_head), dl(observed), Int32(spin_iters), cu_cap
    )
    plan_c = cute.compile(
        planner,
        dl(topk_ids),
        dl(topk_weights),
        dl(row_counts),
        dl(expert_write_rows),
        dl(expert_tile_base),
        dl(token_map),
        dl(token_weights),
        dl(task_expert),
        dl(task_valid_rows),
        dl(scatter_out),
        dl(task_head),
        dl(p2_task_head),
        Int32(gate_tiles),
        cu_cap,
    )

    # Warmup on capture stream
    with torch.cuda.stream(cap_stream):
        task_head.fill_(poison1)
        p2_task_head.fill_(poison2)
        prod_c(dl(task_head), dl(p2_task_head), dl(observed), Int32(spin_iters), cu_cap)
        plan_c(
            dl(topk_ids),
            dl(topk_weights),
            dl(row_counts),
            dl(expert_write_rows),
            dl(expert_tile_base),
            dl(token_map),
            dl(token_weights),
            dl(task_expert),
            dl(task_valid_rows),
            dl(scatter_out),
            dl(task_head),
            dl(p2_task_head),
            Int32(gate_tiles),
            cu_cap,
        )
    cap_stream.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=cap_stream):
        prod_c(dl(task_head), dl(p2_task_head), dl(observed), Int32(spin_iters), cu_cap)
        plan_c(
            dl(topk_ids),
            dl(topk_weights),
            dl(row_counts),
            dl(expert_write_rows),
            dl(expert_tile_base),
            dl(token_map),
            dl(token_weights),
            dl(task_expert),
            dl(task_valid_rows),
            dl(scatter_out),
            dl(task_head),
            dl(p2_task_head),
            Int32(gate_tiles),
            cu_cap,
        )

    for trial in range(20):
        task_head.fill_(poison1 + trial)
        p2_task_head.fill_(poison2 + trial)
        observed.zero_()
        if zero_scatter:
            scatter_out.fill_(3.25)
        torch.cuda.synchronize()
        graph.replay()
        torch.cuda.synchronize()

        assert int(observed[0].item()) == poison1 + trial, (
            f"trial {trial}: primary saw clobbered task_head={int(observed[0].item())} "
            f"(expected {poison1 + trial})"
        )
        assert int(observed[1].item()) == poison2 + trial, (
            f"trial {trial}: primary saw clobbered p2_task_head={int(observed[1].item())} "
            f"(expected {poison2 + trial})"
        )
        assert int(task_head[0].item()) == 0, (
            f"trial {trial}: post-route task_head={int(task_head[0].item())} (expected 0)"
        )
        assert int(p2_task_head[0].item()) == 0, (
            f"trial {trial}: post-route p2_task_head={int(p2_task_head[0].item())} (expected 0)"
        )
        if zero_scatter:
            assert torch.all(scatter_out == 0)

    _check_route_outputs(
        topk_ids,
        topk_weights,
        expert_tile_base,
        token_map,
        token_weights,
        task_expert,
        task_valid_rows,
        num_experts=num_experts,
        tile_m=tile_m,
        num_topk=num_topk,
        store_pair_idx=not zero_scatter,
        gate_tile_cnt=gate_tiles,
    )
