"""Allocation-free logical-to-physical V4.1 indexed-cache mapping."""

from __future__ import annotations

from functools import lru_cache

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Int32, Int64, Uint32
from cutlass.cute.runtime import from_dlpack
from cutlass.cutlass_dsl import dsl_user_op

from b12x._lib.compiler import KernelCompileSpec, launch
from b12x._lib.intrinsics.memory import (
    get_ptr_as_int64,
    ld_global_v4_u32,
    st_global_v4_u32,
)
from b12x._lib.utils.device import current_cuda_stream
from b12x._lib.utils.pdl import sm120_consumer_pdl_enabled, sm120_decode_pdl_default


@dsl_user_op
def _u32_as_i32(val: Uint32, *, loc=None, ip=None) -> Int32:
    return Int32(Uint32(val).ir_value(loc=loc, ip=ip))


@dsl_user_op
def _i32_as_u32(val: Int32, *, loc=None, ip=None) -> Uint32:
    return Uint32(Int32(val).ir_value(loc=loc, ip=ip))


@cute.jit
def _map_one_logical(
    logical: Int64,
    col: Int64,
    row_len: Int64,
    page_table: cute.Tensor,
    table_row_off: Int64,
    table_width64: Int64,
    page_size: Int64,
    num_pages: Int64,
    ps_is_128: cutlass.Boolean,
    ps_is_64: cutlass.Boolean,
) -> Int32:
    physical = Int32(-1)
    if (col < row_len) & (logical >= Int64(0)):
        page = Int64(0)
        off = Int64(0)
        if ps_is_128:
            page = logical >> Int64(7)
            off = logical & Int64(127)
        elif ps_is_64:
            page = logical >> Int64(6)
            off = logical & Int64(63)
        else:
            page = logical // page_size
            off = logical - page * page_size
        if page < table_width64:
            pid = Int64(page_table[table_row_off + page])
            if (pid >= Int64(0)) & (pid < num_pages):
                slot = Int64(0)
                if ps_is_128:
                    slot = (pid << Int64(7)) + off
                elif ps_is_64:
                    slot = (pid << Int64(6)) + off
                else:
                    slot = pid * page_size + off
                if slot <= Int64(2147483647):
                    physical = Int32(slot)
    return physical


class _MapIndexedPagesLauncher:
    def __init__(self, use_pdl: bool = False):
        self.use_pdl = bool(use_pdl)

    @cute.kernel
    def kernel(
        self,
        indices: cute.Tensor,
        lengths: cute.Tensor,
        page_table: cute.Tensor,
        output: cute.Tensor,
        rows: Int32,
        width: Int32,
        table_width: Int32,
        table_stride: Int64,
        page_size: Int64,
        num_pages: Int64,
    ):
        bx, by, _ = cute.arch.block_idx()
        tx, _, _ = cute.arch.thread_idx()
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        row = Int64(bx)
        col0 = Int64(by) * Int64(512) + Int64(tx) * Int64(4)
        width64 = Int64(width)
        if col0 < width64:
            row_len = Int64(lengths[row])
            table_row_off = row * table_stride
            table_width64 = Int64(table_width)
            ps_is_128 = page_size == Int64(128)
            ps_is_64 = page_size == Int64(64)
            base_idx = row * width64 + col0
            src_addr = get_ptr_as_int64(indices, base_idx)
            dst_addr = get_ptr_as_int64(output, base_idx)
            if (col0 + Int64(3) < width64) & (
                ((src_addr | dst_addr) & Int64(15)) == Int64(0)
            ):
                u0, u1, u2, u3 = ld_global_v4_u32(src_addr)
                p0 = _map_one_logical(
                    Int64(_u32_as_i32(u0)),
                    col0,
                    row_len,
                    page_table,
                    table_row_off,
                    table_width64,
                    page_size,
                    num_pages,
                    ps_is_128,
                    ps_is_64,
                )
                p1 = _map_one_logical(
                    Int64(_u32_as_i32(u1)),
                    col0 + Int64(1),
                    row_len,
                    page_table,
                    table_row_off,
                    table_width64,
                    page_size,
                    num_pages,
                    ps_is_128,
                    ps_is_64,
                )
                p2 = _map_one_logical(
                    Int64(_u32_as_i32(u2)),
                    col0 + Int64(2),
                    row_len,
                    page_table,
                    table_row_off,
                    table_width64,
                    page_size,
                    num_pages,
                    ps_is_128,
                    ps_is_64,
                )
                p3 = _map_one_logical(
                    Int64(_u32_as_i32(u3)),
                    col0 + Int64(3),
                    row_len,
                    page_table,
                    table_row_off,
                    table_width64,
                    page_size,
                    num_pages,
                    ps_is_128,
                    ps_is_64,
                )
                st_global_v4_u32(
                    dst_addr,
                    _i32_as_u32(p0),
                    _i32_as_u32(p1),
                    _i32_as_u32(p2),
                    _i32_as_u32(p3),
                )
            else:
                for k in cutlass.range_constexpr(4):
                    col = col0 + Int64(k)
                    if col < width64:
                        linear = base_idx + Int64(k)
                        logical = Int64(indices[linear])
                        output[linear] = _map_one_logical(
                            logical,
                            col,
                            row_len,
                            page_table,
                            table_row_off,
                            table_width64,
                            page_size,
                            num_pages,
                            ps_is_128,
                            ps_is_64,
                        )
        if cutlass.const_expr(self.use_pdl):
            cute.arch.barrier()
            cute.arch.griddepcontrol_launch_dependents()

    @cute.jit
    def __call__(
        self,
        indices: cute.Tensor,
        lengths: cute.Tensor,
        page_table: cute.Tensor,
        output: cute.Tensor,
        rows: Int32,
        width: Int32,
        table_width: Int32,
        table_stride: Int64,
        page_size: Int64,
        num_pages: Int64,
        stream: cuda.CUstream,
    ):
        self.kernel(
            indices,
            lengths,
            page_table,
            output,
            rows,
            width,
            table_width,
            table_stride,
            page_size,
            num_pages,
        ).launch(
            grid=(Int64(rows), (Int64(width) + Int64(511)) // Int64(512), 1),
            block=(128, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )


@lru_cache(maxsize=None)
def _build_map_indexed_pages_launcher(use_pdl: bool) -> _MapIndexedPagesLauncher:
    return _MapIndexedPagesLauncher(use_pdl=use_pdl)


def _map_indexed_pages_args(
    indices: torch.Tensor,
    lengths: torch.Tensor,
    page_table: torch.Tensor,
    storage: torch.Tensor,
    *,
    page_size: int,
    num_pages: int,
) -> tuple[torch.Tensor, tuple[object, ...]]:
    rows, width = map(int, indices.shape)
    if storage.numel() < rows * width:
        raise ValueError("prepared indexed mapping storage is too small")
    output = storage.as_strided((rows, width), (width, 1))
    table_flat = (
        page_table.as_strided((page_table.shape[1],), (1,))
        if page_table.stride(0) == 0
        else page_table.view(-1)
    )

    def tensor_arg(tensor: torch.Tensor):
        if hasattr(tensor, "fake_mode"):
            from cutlass.cute.runtime import make_fake_tensor

            return make_fake_tensor(
                Int32,
                (cute.sym_int(32),),
                (1,),
                assumed_align=4,
            )
        return from_dlpack(tensor, assumed_align=4).mark_layout_dynamic(leading_dim=0)

    tensors = (indices.view(-1), lengths, table_flat, output.view(-1))
    args = tuple(tensor_arg(tensor) for tensor in tensors) + (
        Int32(rows),
        Int32(width),
        Int32(page_table.shape[1]),
        Int64(page_table.stride(0)),
        Int64(page_size),
        Int64(num_pages),
        current_cuda_stream(),
    )
    return output, args


def map_indexed_pages(
    indices: torch.Tensor,
    lengths: torch.Tensor,
    page_table: torch.Tensor,
    storage: torch.Tensor,
    *,
    page_size: int,
    num_pages: int,
    launcher: object | None = None,
) -> torch.Tensor:
    """Map logical indexed slots into prepared storage; invalid entries are -1."""
    output, args = _map_indexed_pages_args(
        indices,
        lengths,
        page_table,
        storage,
        page_size=page_size,
        num_pages=num_pages,
    )
    if output.numel() == 0:
        return output
    use_pdl = sm120_consumer_pdl_enabled(
        indices.device,
        env_var="B12X_MLA_MAP_PAGES_PDL",
        default=sm120_decode_pdl_default(indices.device),
    )
    spec = KernelCompileSpec.from_key(
        "attention.compressed_sparse_mla.map_indexed_pages", 3, (int(use_pdl),)
    )
    if launcher is None:
        launch(
            _build_map_indexed_pages_launcher(use_pdl),
            compile_args=args,
            runtime_args=args,
            compile_spec=spec,
        )
    else:
        from b12x._lib.compiler import run_compiled

        run_compiled(launcher, args)
    return output
