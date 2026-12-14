"""Lightweight PDL-chained CuTe route planner for prequantized materialized W4A8 MoE.

Replaces the heavyweight 80 KiB-SMEM cooperative monolithic front-end when
``prequantized_input=True`` and ``external_materialized_fc1=True`` (where the
front-end performs zero quantization and zero GEMM), eliminating grid barriers,
host ``.zero_()`` launches, and the 1-token/CTA 1/32-thread-active scatter loop.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.cutlass_dsl import Int32, Int64, Uint32

from b12x._lib.intrinsics.atomics import (
    atomic_add_global_i32,
    atomic_add_shared_i32,
    ld_shared_u32,
    st_shared_u32,
)
from b12x._lib.intrinsics.memory import (
    get_ptr_as_int64,
    shared_ptr_to_u32,
    st_global_v4_u32,
)
from b12x.moe._shared.kernels.routing_ids import local_expert_id

_MAX_ZERO_SCATTER_CTAS = 512
_MAX_ROUTE_CTAS = 256


def is_internal_prequant_fast_route(
    *,
    is_w4a8: bool,
    prequantized_input: bool,
    external_route_plan: bool,
    w4a8_repacked: bool,
    w4a8_n64_repacked: bool,
    materialize_intermediate: bool,
    mma_tiler_mn: tuple[int, int],
    direct_routing: bool,
    w4a8_trellis: bool,
    split_phase_launch: int = 0,
) -> bool:
    """Single source of truth for enabling ``PrequantRoutePlanCute`` on dynamic W4A8."""
    if not (
        is_w4a8
        and prequantized_input
        and not external_route_plan
        and w4a8_repacked
        and materialize_intermediate
        and not direct_routing
        and not w4a8_trellis
        and int(split_phase_launch) == 0
    ):
        return False
    return tuple(mma_tiler_mn) in ((64, 128), (128, 128)) or (
        bool(w4a8_n64_repacked) and tuple(mma_tiler_mn) == (16, 128)
    )


class PrequantRoutePlanCute:
    """Four-stage PDL-chained CuTe route planner for prequantized W4A8 MoE."""

    def __init__(
        self,
        *,
        tile_m: int,
        num_topk: int,
        store_pair_idx: bool,
        zero_scatter: bool,
        use_pdl: bool = False,
        sort_experts_desc: bool = False,
    ):
        if tile_m not in (16, 64, 128):
            raise ValueError(f"unsupported prequant route tile_m={tile_m}")
        self.tile_m = int(tile_m)
        self.tile_m_shift = self.tile_m.bit_length() - 1
        self.tile_m_mask = self.tile_m - 1
        self.num_topk = int(num_topk)
        self.store_pair_idx = bool(store_pair_idx)
        self.zero_scatter = bool(zero_scatter)
        self.use_pdl = bool(use_pdl)
        self.sort_experts_desc = bool(sort_experts_desc)

    @cute.jit
    def __call__(
        self,
        topk_ids: cute.Tensor,
        topk_weights: cute.Tensor,
        row_counts: cute.Tensor,
        expert_write_rows: cute.Tensor,
        expert_tile_base: cute.Tensor,
        token_map: cute.Tensor,
        token_weights: cute.Tensor,
        task_expert: cute.Tensor,
        task_valid_rows: cute.Tensor,
        scatter_output: cute.Tensor,
        task_head: cute.Tensor,
        p2_task_head: cute.Tensor,
        gate_tile_cnt: Int32,
        stream: cuda.CUstream,
        live_tokens: cute.Tensor | None = None,
        has_live_tokens: Int32 = Int32(0),
    ):
        num_experts = Int32(row_counts.shape[0])
        live_routes = Int32(topk_ids.shape[0])
        max_tokens = live_routes // Int32(self.num_topk)
        has_live_arg = cutlass.const_expr(live_tokens is not None)
        live_t = live_tokens if has_live_arg else row_counts
        max_fused_routes = (
            Int32(512) if cutlass.const_expr(self.zero_scatter) else Int32(2048)
        )
        use_fused_single = num_experts <= Int32(512) and live_routes <= max_fused_routes
        if use_fused_single:
            if cutlass.const_expr(self.zero_scatter):
                scatter_rows = Int32(scatter_output.shape[0])
                scatter_cols = Int32(scatter_output.shape[1])
                scatter_elems = scatter_rows * scatter_cols
                vec8 = (scatter_elems + Int32(7)) // Int32(8)
                zero_blocks = cutlass.min(
                    Int32(_MAX_ZERO_SCATTER_CTAS),
                    cutlass.max(Int32(1), (vec8 + Int32(255)) // Int32(256)),
                )
                scatter_flat = cute.make_tensor(
                    scatter_output.iterator, cute.make_layout((scatter_elems,))
                )
                self.zero_scatter_kernel(
                    scatter_flat,
                    live_t,
                    scatter_rows,
                    scatter_cols,
                    has_live_tokens,
                    has_live_arg,
                ).launch(
                    grid=(zero_blocks, 1, 1),
                    block=(256, 1, 1),
                    stream=stream,
                    use_pdl=self.use_pdl,
                )

            self.fused_single_cta_kernel(
                topk_ids,
                topk_weights,
                expert_tile_base,
                token_map,
                token_weights,
                task_expert,
                task_valid_rows,
                task_head,
                p2_task_head,
                live_t,
                live_routes,
                max_tokens,
                num_experts,
                gate_tile_cnt,
                has_live_tokens,
                has_live_arg,
            ).launch(
                grid=(1, 1, 1),
                block=(256, 1, 1),
                stream=stream,
                use_pdl=self.use_pdl,
            )
        else:
            route_blocks = cutlass.min(
                Int32(_MAX_ROUTE_CTAS),
                cutlass.max(Int32(1), (live_routes + Int32(255)) // Int32(256)),
            )

            if cutlass.const_expr(self.zero_scatter):
                scatter_rows = Int32(scatter_output.shape[0])
                scatter_cols = Int32(scatter_output.shape[1])
                scatter_elems = scatter_rows * scatter_cols
                vec8 = (scatter_elems + Int32(7)) // Int32(8)
                zero_blocks = cutlass.min(
                    Int32(_MAX_ZERO_SCATTER_CTAS),
                    cutlass.max(Int32(1), (vec8 + Int32(255)) // Int32(256)),
                )
                scatter_flat = cute.make_tensor(
                    scatter_output.iterator, cute.make_layout((scatter_elems,))
                )
                self.init_and_zero_scatter_kernel(
                    row_counts,
                    expert_write_rows,
                    task_head,
                    p2_task_head,
                    scatter_flat,
                    live_t,
                    num_experts,
                    scatter_rows,
                    scatter_cols,
                    has_live_tokens,
                    has_live_arg,
                ).launch(
                    grid=(zero_blocks, 1, 1),
                    block=(256, 1, 1),
                    stream=stream,
                    use_pdl=self.use_pdl,
                )
            else:
                self.init_kernel(
                    row_counts,
                    expert_write_rows,
                    task_head,
                    p2_task_head,
                    num_experts,
                ).launch(
                    grid=(1, 1, 1),
                    block=(256, 1, 1),
                    stream=stream,
                    use_pdl=self.use_pdl,
                )

            self.hist_kernel(
                topk_ids,
                row_counts,
                live_t,
                live_routes,
                max_tokens,
                num_experts,
                has_live_tokens,
                has_live_arg,
            ).launch(
                grid=(route_blocks, 1, 1),
                block=(256, 1, 1),
                stream=stream,
                use_pdl=self.use_pdl,
            )

            self.prefix_kernel(
                row_counts,
                expert_tile_base,
                num_experts,
            ).launch(
                grid=(1, 1, 1),
                block=(256, 1, 1),
                stream=stream,
                use_pdl=self.use_pdl,
            )

            self.scatter_kernel(
                topk_ids,
                topk_weights,
                row_counts,
                expert_write_rows,
                expert_tile_base,
                token_map,
                token_weights,
                task_expert,
                task_valid_rows,
                live_t,
                live_routes,
                max_tokens,
                num_experts,
                gate_tile_cnt,
                has_live_tokens,
                has_live_arg,
            ).launch(
                grid=(route_blocks, 1, 1),
                block=(256, 1, 1),
                stream=stream,
                use_pdl=self.use_pdl,
            )

    @cute.kernel
    def init_kernel(
        self,
        row_counts: cute.Tensor,
        expert_write_rows: cute.Tensor,
        task_head: cute.Tensor,
        p2_task_head: cute.Tensor,
        num_experts: Int32,
    ):
        tx_u, _, _ = cute.arch.thread_idx()
        tid = Int32(tx_u)
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()
        e = tid
        while e < num_experts:
            row_counts[e] = Int32(0)
            expert_write_rows[e] = Int32(0)
            e += Int32(256)
        if tid == Int32(0):
            task_head[Int32(0)] = Int32(0)
            p2_task_head[Int32(0)] = Int32(0)

    @cute.kernel
    def zero_scatter_kernel(
        self,
        scatter_flat: cute.Tensor,
        live_tokens: cute.Tensor,
        max_rows: Int32,
        row_cols: Int32,
        has_live_tokens: Int32,
        has_live_arg: cutlass.Constexpr[bool],
    ):
        tx_u, _, _ = cute.arch.thread_idx()
        bx_u, _, _ = cute.arch.block_idx()
        gdim_u, _, _ = cute.arch.grid_dim()
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()
        active_rows = max_rows
        if cutlass.const_expr(has_live_arg):
            if has_live_tokens != Int32(0):
                raw_live = live_tokens[Int32(0)].to(Int32)
                active_rows = cutlass.max(Int32(0), cutlass.min(raw_live, max_rows))
        num_elems = active_rows * row_cols
        stride = Int32(gdim_u) * Int32(256) * Int32(8)
        elem = (Int32(bx_u) * Int32(256) + Int32(tx_u)) * Int32(8)
        while elem < num_elems:
            if elem + Int32(8) <= num_elems:
                addr = get_ptr_as_int64(scatter_flat, Int64(elem))
                if (addr & Int64(15)) == Int64(0):
                    st_global_v4_u32(addr, Uint32(0), Uint32(0), Uint32(0), Uint32(0))
                else:
                    for j in cutlass.range_constexpr(8):
                        scatter_flat[elem + Int32(j)] = cutlass.BFloat16(0.0)
            else:
                for j in cutlass.range_constexpr(8):
                    if elem + Int32(j) < num_elems:
                        scatter_flat[elem + Int32(j)] = cutlass.BFloat16(0.0)
            elem += stride

    @cute.kernel
    def init_and_zero_scatter_kernel(
        self,
        row_counts: cute.Tensor,
        expert_write_rows: cute.Tensor,
        task_head: cute.Tensor,
        p2_task_head: cute.Tensor,
        scatter_flat: cute.Tensor,
        live_tokens: cute.Tensor,
        num_experts: Int32,
        max_rows: Int32,
        row_cols: Int32,
        has_live_tokens: Int32,
        has_live_arg: cutlass.Constexpr[bool],
    ):
        tx_u, _, _ = cute.arch.thread_idx()
        bx_u, _, _ = cute.arch.block_idx()
        gdim_u, _, _ = cute.arch.grid_dim()
        tid = Int32(tx_u)
        bx = Int32(bx_u)
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()
        if bx == Int32(0):
            e = tid
            while e < num_experts:
                row_counts[e] = Int32(0)
                expert_write_rows[e] = Int32(0)
                e += Int32(256)
            if tid == Int32(0):
                task_head[Int32(0)] = Int32(0)
                p2_task_head[Int32(0)] = Int32(0)
        active_rows = max_rows
        if cutlass.const_expr(has_live_arg):
            if has_live_tokens != Int32(0):
                raw_live = live_tokens[Int32(0)].to(Int32)
                active_rows = cutlass.max(Int32(0), cutlass.min(raw_live, max_rows))
        num_elems = active_rows * row_cols
        stride = Int32(gdim_u) * Int32(256) * Int32(8)
        elem = (bx * Int32(256) + tid) * Int32(8)
        while elem < num_elems:
            if elem + Int32(8) <= num_elems:
                addr = get_ptr_as_int64(scatter_flat, Int64(elem))
                if (addr & Int64(15)) == Int64(0):
                    st_global_v4_u32(addr, Uint32(0), Uint32(0), Uint32(0), Uint32(0))
                else:
                    for j in cutlass.range_constexpr(8):
                        scatter_flat[elem + Int32(j)] = cutlass.BFloat16(0.0)
            else:
                for j in cutlass.range_constexpr(8):
                    if elem + Int32(j) < num_elems:
                        scatter_flat[elem + Int32(j)] = cutlass.BFloat16(0.0)
            elem += stride

    @cute.kernel
    def hist_kernel(
        self,
        topk_ids: cute.Tensor,
        row_counts: cute.Tensor,
        live_tokens: cute.Tensor,
        live_routes: Int32,
        max_tokens: Int32,
        num_experts: Int32,
        has_live_tokens: Int32,
        has_live_arg: cutlass.Constexpr[bool],
    ):
        tx_u, _, _ = cute.arch.thread_idx()
        bx_u, _, _ = cute.arch.block_idx()
        gdim_u, _, _ = cute.arch.grid_dim()
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()
        active_routes = live_routes
        if cutlass.const_expr(has_live_arg):
            if has_live_tokens != Int32(0):
                raw_live = live_tokens[Int32(0)].to(Int32)
                n_live = cutlass.max(Int32(0), cutlass.min(raw_live, max_tokens))
                active_routes = n_live * Int32(self.num_topk)
        stride = Int32(gdim_u) * Int32(256)
        idx = Int32(bx_u) * Int32(256) + Int32(tx_u)
        while idx < active_routes:
            raw = local_expert_id(topk_ids[idx], num_experts)
            if raw >= Int32(0):
                atomic_add_global_i32(
                    get_ptr_as_int64(row_counts, Int64(raw)), Int32(1)
                )
            idx += stride

    @cute.kernel
    def prefix_kernel(
        self,
        row_counts: cute.Tensor,
        expert_tile_base: cute.Tensor,
        num_experts: Int32,
    ):
        tx_u, _, _ = cute.arch.thread_idx()
        tid = Int32(tx_u)
        warp = tid >> Int32(5)
        lane = tid & Int32(31)

        smem = cutlass.utils.SmemAllocator()

        @cute.struct
        class Storage:
            warp_sums: cute.struct.Align[cute.struct.MemRange[cutlass.Uint32, 16], 16]
            row_counts_smem: cute.struct.Align[
                cute.struct.MemRange[
                    cutlass.Uint32, 512 if self.sort_experts_desc else 4
                ],
                16,
            ]
            active_exp: cute.struct.Align[
                cute.struct.MemRange[
                    cutlass.Uint32, 512 if self.sort_experts_desc else 4
                ],
                16,
            ]
            sorted_tiles: cute.struct.Align[
                cute.struct.MemRange[
                    cutlass.Uint32, 512 if self.sort_experts_desc else 4
                ],
                16,
            ]
            sorted_exp: cute.struct.Align[
                cute.struct.MemRange[
                    cutlass.Uint32, 512 if self.sort_experts_desc else 4
                ],
                16,
            ]
            active_count: cute.struct.Align[cute.struct.MemRange[cutlass.Uint32, 4], 16]

        storage = smem.allocate(Storage)
        ws_base = shared_ptr_to_u32(storage.warp_sums.data_ptr())
        rc_base = shared_ptr_to_u32(storage.row_counts_smem.data_ptr())
        ae_base = shared_ptr_to_u32(storage.active_exp.data_ptr())
        st_base = shared_ptr_to_u32(storage.sorted_tiles.data_ptr())
        se_base = shared_ptr_to_u32(storage.sorted_exp.data_ptr())
        ac_base = shared_ptr_to_u32(storage.active_count.data_ptr())

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()

        use_desc_sort = cutlass.const_expr(self.sort_experts_desc) and (
            num_experts <= Int32(512)
        )
        n_active = Int32(0)
        if use_desc_sort:
            if tid == Int32(0):
                st_shared_u32(ac_base, Uint32(0))
            cute.arch.sync_threads()
            e = tid
            while e < num_experts:
                cnt_load = Int32(row_counts[e])
                st_shared_u32(rc_base + (e << Int32(2)), cnt_load.to(Uint32))
                if cnt_load > Int32(0):
                    slot = atomic_add_shared_i32(ac_base, Int32(1))
                    st_shared_u32(ae_base + (slot << Int32(2)), e.to(Uint32))
                e += Int32(256)
            cute.arch.sync_threads()
            n_active = ld_shared_u32(ac_base).to(Int32)

            i = tid
            while i < n_active:
                e = ld_shared_u32(ae_base + (i << Int32(2))).to(Int32)
                cnt_e = ld_shared_u32(rc_base + (e << Int32(2))).to(Int32)
                tiles_e = (cnt_e + Int32(self.tile_m - 1)) >> Int32(self.tile_m_shift)
                rank = Int32(0)
                j = Int32(0)
                while j < n_active:
                    ej = ld_shared_u32(ae_base + (j << Int32(2))).to(Int32)
                    cnt_j = ld_shared_u32(rc_base + (ej << Int32(2))).to(Int32)
                    if cnt_j > cnt_e or (cnt_j == cnt_e and ej < e):
                        rank += Int32(1)
                    j += Int32(1)
                st_shared_u32(st_base + (rank << Int32(2)), tiles_e.to(Uint32))
                st_shared_u32(se_base + (rank << Int32(2)), e.to(Uint32))
                i += Int32(256)
            cute.arch.sync_threads()

        scan_len = n_active if use_desc_sort else num_experts
        running_base = Int32(0)
        chunk_base = Int32(0)
        while chunk_base < scan_len:
            pos = chunk_base + tid
            tiles = Int32(0)
            if pos < scan_len:
                if use_desc_sort:
                    tiles = ld_shared_u32(st_base + (pos << Int32(2))).to(Int32)
                else:
                    cnt = Int32(row_counts[pos])
                    tiles = (cnt + Int32(self.tile_m - 1)) >> Int32(self.tile_m_shift)
            w_scan = tiles
            for shift in cutlass.range_constexpr(5):
                delta = 1 << shift
                prev = cute.arch.shuffle_sync_up(w_scan, offset=delta)
                if lane >= Int32(delta):
                    w_scan = w_scan + prev
            if lane == Int32(31):
                st_shared_u32(ws_base + (warp << Int32(2)), w_scan.to(Uint32))
            cute.arch.sync_threads()
            if warp == Int32(0):
                wv = Int32(0)
                if lane < Int32(8):
                    wv = ld_shared_u32(ws_base + (lane << Int32(2))).to(Int32)
                wt = wv
                for shift in cutlass.range_constexpr(3):
                    delta = 1 << shift
                    pv = cute.arch.shuffle_sync_up(wt, offset=delta)
                    if lane >= Int32(delta):
                        wt = wt + pv
                if lane < Int32(8):
                    st_shared_u32(ws_base + (lane << Int32(2)), (wt - wv).to(Uint32))
                if lane == Int32(7):
                    st_shared_u32(ws_base + Int32(32), wt.to(Uint32))
            cute.arch.sync_threads()
            warp_off = ld_shared_u32(ws_base + (warp << Int32(2))).to(Int32)
            chunk_tot = ld_shared_u32(ws_base + Int32(32)).to(Int32)
            if pos < scan_len:
                base_val = running_base + warp_off + w_scan - tiles
                if use_desc_sort:
                    orig_e = ld_shared_u32(se_base + (pos << Int32(2))).to(Int32)
                    expert_tile_base[orig_e] = base_val
                else:
                    expert_tile_base[pos] = base_val
            running_base = running_base + chunk_tot
            chunk_base += Int32(256)
            cute.arch.sync_threads()

        if use_desc_sort:
            e = tid
            while e < num_experts:
                if ld_shared_u32(rc_base + (e << Int32(2))).to(Int32) == Int32(0):
                    expert_tile_base[e] = running_base
                e += Int32(256)

        if tid == Int32(0):
            expert_tile_base[num_experts] = running_base

    @cute.kernel
    def scatter_kernel(
        self,
        topk_ids: cute.Tensor,
        topk_weights: cute.Tensor,
        row_counts: cute.Tensor,
        expert_write_rows: cute.Tensor,
        expert_tile_base: cute.Tensor,
        token_map: cute.Tensor,
        token_weights: cute.Tensor,
        task_expert: cute.Tensor,
        task_valid_rows: cute.Tensor,
        live_tokens: cute.Tensor,
        live_routes: Int32,
        max_tokens: Int32,
        num_experts: Int32,
        gate_tile_cnt: Int32,
        has_live_tokens: Int32,
        has_live_arg: cutlass.Constexpr[bool],
    ):
        tx_u, _, _ = cute.arch.thread_idx()
        bx_u, _, _ = cute.arch.block_idx()
        gdim_u, _, _ = cute.arch.grid_dim()
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()
        active_routes = live_routes
        if cutlass.const_expr(has_live_arg):
            if has_live_tokens != Int32(0):
                raw_live = live_tokens[Int32(0)].to(Int32)
                n_live = cutlass.max(Int32(0), cutlass.min(raw_live, max_tokens))
                active_routes = n_live * Int32(self.num_topk)
        stride = Int32(gdim_u) * Int32(256)
        idx = Int32(bx_u) * Int32(256) + Int32(tx_u)
        while idx < active_routes:
            raw = local_expert_id(topk_ids[idx], num_experts)
            if raw >= Int32(0):
                w = topk_weights[idx]
                row = atomic_add_global_i32(
                    get_ptr_as_int64(expert_write_rows, Int64(raw)), Int32(1)
                )
                tile_in_e = row >> Int32(self.tile_m_shift)
                row_in_tile = row & Int32(self.tile_m_mask)
                phys_tile = Int32(expert_tile_base[raw]) + tile_in_e
                phys_row = (phys_tile << Int32(self.tile_m_shift)) + row_in_tile
                map_val = (
                    idx
                    if cutlass.const_expr(self.store_pair_idx)
                    else (idx // Int32(self.num_topk))
                )
                token_map[phys_row] = map_val
                token_weights[phys_row] = w
                if row_in_tile == Int32(0):
                    total_e_rows = Int32(row_counts[raw])
                    valid_rows = cutlass.min(Int32(self.tile_m), total_e_rows - row)
                    meta_idx = phys_tile * gate_tile_cnt
                    task_expert[meta_idx] = raw
                    task_valid_rows[meta_idx] = valid_rows
            idx += stride

    @cute.kernel
    def fused_single_cta_kernel(
        self,
        topk_ids: cute.Tensor,
        topk_weights: cute.Tensor,
        expert_tile_base: cute.Tensor,
        token_map: cute.Tensor,
        token_weights: cute.Tensor,
        task_expert: cute.Tensor,
        task_valid_rows: cute.Tensor,
        task_head: cute.Tensor,
        p2_task_head: cute.Tensor,
        live_tokens: cute.Tensor,
        live_routes: Int32,
        max_tokens: Int32,
        num_experts: Int32,
        gate_tile_cnt: Int32,
        has_live_tokens: Int32,
        has_live_arg: cutlass.Constexpr[bool],
    ):
        """Fused single-CTA SMEM init + hist + prefix + scatter for E<=512, routes<=2048."""
        tx_u, _, _ = cute.arch.thread_idx()
        tid = Int32(tx_u)
        warp = tid >> Int32(5)
        lane = tid & Int32(31)

        smem = cutlass.utils.SmemAllocator()

        @cute.struct
        class Storage:
            row_counts: cute.struct.Align[cute.struct.MemRange[cutlass.Uint32, 512], 16]
            write_rows: cute.struct.Align[cute.struct.MemRange[cutlass.Uint32, 512], 16]
            tile_base: cute.struct.Align[cute.struct.MemRange[cutlass.Uint32, 512], 16]
            active_exp: cute.struct.Align[
                cute.struct.MemRange[
                    cutlass.Uint32, 512 if self.sort_experts_desc else 4
                ],
                16,
            ]
            sorted_tiles: cute.struct.Align[
                cute.struct.MemRange[
                    cutlass.Uint32, 512 if self.sort_experts_desc else 4
                ],
                16,
            ]
            sorted_exp: cute.struct.Align[
                cute.struct.MemRange[
                    cutlass.Uint32, 512 if self.sort_experts_desc else 4
                ],
                16,
            ]
            warp_sums: cute.struct.Align[cute.struct.MemRange[cutlass.Uint32, 16], 16]
            active_routes_smem: cute.struct.Align[
                cute.struct.MemRange[cutlass.Uint32, 4], 16
            ]

        storage = smem.allocate(Storage)
        rc_base = shared_ptr_to_u32(storage.row_counts.data_ptr())
        wr_base = shared_ptr_to_u32(storage.write_rows.data_ptr())
        tb_base = shared_ptr_to_u32(storage.tile_base.data_ptr())
        ae_base = shared_ptr_to_u32(storage.active_exp.data_ptr())
        st_base = shared_ptr_to_u32(storage.sorted_tiles.data_ptr())
        se_base = shared_ptr_to_u32(storage.sorted_exp.data_ptr())
        ws_base = shared_ptr_to_u32(storage.warp_sums.data_ptr())
        ar_base = shared_ptr_to_u32(storage.active_routes_smem.data_ptr())
        ac_base = ar_base + Int32(4)

        # Zero SMEM counters while previous kernel (e.g., quant or router) finishes.
        e = tid
        while e < num_experts:
            st_shared_u32(rc_base + (e << Int32(2)), Uint32(0))
            st_shared_u32(wr_base + (e << Int32(2)), Uint32(0))
            e += Int32(256)

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        if tid == Int32(0):
            task_head[Int32(0)] = Int32(0)
            p2_task_head[Int32(0)] = Int32(0)
            if cutlass.const_expr(has_live_arg):
                ar_val = live_routes
                if has_live_tokens != Int32(0):
                    raw_live = live_tokens[Int32(0)].to(Int32)
                    n_live = cutlass.max(Int32(0), cutlass.min(raw_live, max_tokens))
                    ar_val = n_live * Int32(self.num_topk)
                st_shared_u32(ar_base, ar_val.to(Uint32))
        cute.arch.sync_threads()

        active_routes = (
            ld_shared_u32(ar_base).to(Int32)
            if cutlass.const_expr(has_live_arg)
            else live_routes
        )

        # Phase 1: SMEM histogram of routed experts.
        idx = tid
        while idx < active_routes:
            raw = local_expert_id(topk_ids[idx], num_experts)
            if raw >= Int32(0):
                atomic_add_shared_i32(rc_base + (raw << Int32(2)), Int32(1))
            idx += Int32(256)
        cute.arch.sync_threads()

        # Phase 2: Optional descending-work sort + SMEM warp-level prefix scan of per-expert tile counts.
        use_desc_sort = cutlass.const_expr(self.sort_experts_desc) and (
            num_experts <= Int32(512)
        )
        n_active = Int32(0)
        if use_desc_sort:
            if tid == Int32(0):
                st_shared_u32(ac_base, Uint32(0))
            cute.arch.sync_threads()
            e = tid
            while e < num_experts:
                cnt_e = ld_shared_u32(rc_base + (e << Int32(2))).to(Int32)
                if cnt_e > Int32(0):
                    slot = atomic_add_shared_i32(ac_base, Int32(1))
                    st_shared_u32(ae_base + (slot << Int32(2)), e.to(Uint32))
                e += Int32(256)
            cute.arch.sync_threads()
            n_active = ld_shared_u32(ac_base).to(Int32)

            i = tid
            while i < n_active:
                e = ld_shared_u32(ae_base + (i << Int32(2))).to(Int32)
                cnt_e = ld_shared_u32(rc_base + (e << Int32(2))).to(Int32)
                tiles_e = (cnt_e + Int32(self.tile_m - 1)) >> Int32(self.tile_m_shift)
                rank = Int32(0)
                j = Int32(0)
                while j < n_active:
                    ej = ld_shared_u32(ae_base + (j << Int32(2))).to(Int32)
                    cnt_j = ld_shared_u32(rc_base + (ej << Int32(2))).to(Int32)
                    if cnt_j > cnt_e or (cnt_j == cnt_e and ej < e):
                        rank += Int32(1)
                    j += Int32(1)
                st_shared_u32(st_base + (rank << Int32(2)), tiles_e.to(Uint32))
                st_shared_u32(se_base + (rank << Int32(2)), e.to(Uint32))
                i += Int32(256)
            cute.arch.sync_threads()

        scan_len = n_active if use_desc_sort else num_experts
        running_base = Int32(0)
        chunk_base = Int32(0)
        while chunk_base < scan_len:
            pos = chunk_base + tid
            tiles = Int32(0)
            if pos < scan_len:
                if use_desc_sort:
                    tiles = ld_shared_u32(st_base + (pos << Int32(2))).to(Int32)
                else:
                    cnt = ld_shared_u32(rc_base + (pos << Int32(2))).to(Int32)
                    tiles = (cnt + Int32(self.tile_m - 1)) >> Int32(self.tile_m_shift)
            w_scan = tiles
            for shift in cutlass.range_constexpr(5):
                delta = 1 << shift
                prev = cute.arch.shuffle_sync_up(w_scan, offset=delta)
                if lane >= Int32(delta):
                    w_scan = w_scan + prev
            if lane == Int32(31):
                st_shared_u32(ws_base + (warp << Int32(2)), w_scan.to(Uint32))
            cute.arch.sync_threads()
            if warp == Int32(0):
                wv = Int32(0)
                if lane < Int32(8):
                    wv = ld_shared_u32(ws_base + (lane << Int32(2))).to(Int32)
                wt = wv
                for shift in cutlass.range_constexpr(3):
                    delta = 1 << shift
                    pv = cute.arch.shuffle_sync_up(wt, offset=delta)
                    if lane >= Int32(delta):
                        wt = wt + pv
                if lane < Int32(8):
                    st_shared_u32(ws_base + (lane << Int32(2)), (wt - wv).to(Uint32))
                if lane == Int32(7):
                    st_shared_u32(ws_base + Int32(32), wt.to(Uint32))
            cute.arch.sync_threads()
            warp_off = ld_shared_u32(ws_base + (warp << Int32(2))).to(Int32)
            chunk_tot = ld_shared_u32(ws_base + Int32(32)).to(Int32)
            if pos < scan_len:
                base_val = running_base + warp_off + w_scan - tiles
                if use_desc_sort:
                    orig_e = ld_shared_u32(se_base + (pos << Int32(2))).to(Int32)
                    st_shared_u32(tb_base + (orig_e << Int32(2)), base_val.to(Uint32))
                    expert_tile_base[orig_e] = base_val
                else:
                    st_shared_u32(tb_base + (pos << Int32(2)), base_val.to(Uint32))
                    expert_tile_base[pos] = base_val
            running_base = running_base + chunk_tot
            chunk_base += Int32(256)
            cute.arch.sync_threads()

        if use_desc_sort:
            e = tid
            while e < num_experts:
                if ld_shared_u32(rc_base + (e << Int32(2))).to(Int32) == Int32(0):
                    st_shared_u32(tb_base + (e << Int32(2)), running_base.to(Uint32))
                    expert_tile_base[e] = running_base
                e += Int32(256)
            cute.arch.sync_threads()

        if tid == Int32(0):
            expert_tile_base[num_experts] = running_base

        # Phase 3: Scatter token_map, token_weights, and per-tile metadata using SMEM cursors.
        idx = tid
        while idx < active_routes:
            raw = local_expert_id(topk_ids[idx], num_experts)
            if raw >= Int32(0):
                w = topk_weights[idx]
                row = atomic_add_shared_i32(wr_base + (raw << Int32(2)), Int32(1))
                tile_in_e = row >> Int32(self.tile_m_shift)
                row_in_tile = row & Int32(self.tile_m_mask)
                phys_tile = (
                    ld_shared_u32(tb_base + (raw << Int32(2))).to(Int32) + tile_in_e
                )
                phys_row = (phys_tile << Int32(self.tile_m_shift)) + row_in_tile
                map_val = (
                    idx
                    if cutlass.const_expr(self.store_pair_idx)
                    else (idx // Int32(self.num_topk))
                )
                token_map[phys_row] = map_val
                token_weights[phys_row] = w
                if row_in_tile == Int32(0):
                    total_e_rows = ld_shared_u32(rc_base + (raw << Int32(2))).to(Int32)
                    valid_rows = cutlass.min(Int32(self.tile_m), total_e_rows - row)
                    meta_idx = phys_tile * gate_tile_cnt
                    task_expert[meta_idx] = raw
                    task_valid_rows[meta_idx] = valid_rows
            idx += Int32(256)

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()
