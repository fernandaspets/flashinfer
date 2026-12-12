# SPDX-License-Identifier: Apache-2.0
"""Caller-owned BF16 RMSNorm with Torch-compatible FP32 reduction order.

The numerical schedule follows compute_stats and vectorized_layer_norm_kernel_impl
in PyTorch revision 5c4886908584029761b579af026dcfb627c84070:
https://github.com/pytorch/pytorch/blob/5c4886908584029761b579af026dcfb627c84070/aten/src/ATen/native/cuda/layer_norm_kernel.cu
This implements the contiguous, four-element-aligned BF16 case only.
"""

import math

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Int32, Int64, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op
import torch

from b12x._lib.compiler import KernelCompileSpec, compile as compile_cute, run_compiled
from b12x._lib.intrinsics.math import div_rn_f32
from b12x._lib.intrinsics.memory import ld_global_v2_u32, st_global_v2_u32
from b12x._lib.program_cache import program_cache
from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
from b12x._lib.utils.device import current_cuda_stream
from b12x._lib.utils.pointers import make_ptr


@dsl_user_op
def _unpack_bf16x2_to_f32x2(packed: Uint32, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32()]),
        [Uint32(packed).ir_value(loc=loc, ip=ip)],
        "shl.b32 $0, $2, 16; and.b32 $1, $2, 0xffff0000;",
        "=f,=f,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _pack_f32x2_to_bf16x2(lo: Float32, hi: Float32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Float32(lo).ir_value(loc=loc, ip=ip),
                Float32(hi).ir_value(loc=loc, ip=ip),
            ],
            "cvt.rn.bf16x2.f32 $0, $2, $1;",
            "=r,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


class TorchOrderNorm:
    def __init__(self, width):
        self.width = width

    @cute.jit
    def __call__(
        self,
        source: cute.Pointer,
        weight: cute.Pointer,
        output: cute.Pointer,
        rows: Int32,
        eps: Float32,
        stream: cuda.CUstream,
    ):
        self.kernel(source, weight, output, eps).launch(
            grid=(rows, 1, 1), block=(128, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(
        self,
        source: cute.Pointer,
        weight: cute.Pointer,
        output: cute.Pointer,
        eps: Float32,
    ):
        row, _, _ = cute.arch.block_idx()
        thread, _, _ = cute.arch.thread_idx()
        lane, warp = Int32(thread) % 32, Int32(thread) // 32
        row_bytes = Int64(row) * Int64(self.width * 2)
        src_base = Int64(source.toint()) + row_bytes
        wgt_base = Int64(weight.toint())
        out_base = Int64(output.toint()) + row_bytes
        n_vecs = (self.width // 4 + 127) // 128
        cache_src = n_vecs <= 16
        if cutlass.const_expr(cache_src):
            cached_u0 = cute.make_rmem_tensor((n_vecs,), Uint32)
            cached_u1 = cute.make_rmem_tensor((n_vecs,), Uint32)
        total = Float32(0.0)
        for vector in cutlass.range_constexpr(n_vecs):
            first = (Int32(thread) + vector * 128) * 4
            if first < self.width:
                u0, u1 = ld_global_v2_u32(src_base + Int64(first * 2))
                if cutlass.const_expr(cache_src):
                    cached_u0[vector] = u0
                    cached_u1[vector] = u1
                v0, v1 = _unpack_bf16x2_to_f32x2(u0)
                v2, v3 = _unpack_bf16x2_to_f32x2(u1)
                total = total + v0 * v0
                total = total + v1 * v1
                total = total + v2 * v2
                total = total + v3 * v3
        for stage in cutlass.range_constexpr(5):
            total = total + cute.arch.shuffle_sync_down(total, offset=16 >> stage)
        allocator = cutlass.utils.SmemAllocator()
        partials = allocator.allocate_tensor(
            Float32, cute.make_layout((4,)), byte_alignment=16
        )
        if lane == 0:
            partials[warp] = total
        cute.arch.sync_threads()
        inverse = Float32(0.0)
        if lane == 0:
            # Preserve exact PyTorch 4-warp tree order: (p0 + p2) + (p1 + p3)
            s = (Float32(partials[0]) + Float32(partials[2])) + (
                Float32(partials[1]) + Float32(partials[3])
            )
            inverse = cute.math.rsqrt(
                div_rn_f32(s, Float32(self.width)) + eps, fastmath=True
            )
        inverse = cute.arch.shuffle_sync(inverse, 0)
        for vector in cutlass.range_constexpr(n_vecs):
            first = (Int32(thread) + vector * 128) * 4
            if first < self.width:
                off = Int64(first * 2)
                if cutlass.const_expr(cache_src):
                    su0, su1 = cached_u0[vector], cached_u1[vector]
                else:
                    su0, su1 = ld_global_v2_u32(src_base + off)
                wu0, wu1 = ld_global_v2_u32(wgt_base + off)
                v0, v1 = _unpack_bf16x2_to_f32x2(su0)
                v2, v3 = _unpack_bf16x2_to_f32x2(su1)
                g0, g1 = _unpack_bf16x2_to_f32x2(wu0)
                g2, g3 = _unpack_bf16x2_to_f32x2(wu1)
                o0 = _pack_f32x2_to_bf16x2(g0 * (inverse * v0), g1 * (inverse * v1))
                o1 = _pack_f32x2_to_bf16x2(g2 * (inverse * v2), g3 * (inverse * v3))
                st_global_v2_u32(out_base + off, o0, o1)


@program_cache(scope="preparation")
def _compile(width, device):
    entry = TorchOrderNorm(width)
    raise_if_kernel_resolution_frozen(
        "cute.compile", target=entry, cache_key=(width, device)
    )
    pointers = [
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=8)
        for _ in range(3)
    ]
    with torch.cuda.device(device):
        return compile_cute(
            entry,
            *pointers,
            Int32(1),
            Float32(1e-5),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key("norm.torch_rmsnorm", 3, (width,)),
        )


def _check(source, weight, output, eps):
    if (
        source.ndim != 2
        or not 0 < source.shape[0] < 2**31
        or not 0 < source.shape[1] <= 2**24
        or source.dtype != torch.bfloat16
        or weight.dtype != source.dtype
        or output.dtype != source.dtype
        or source.shape != output.shape
        or weight.shape != source.shape[1:]
        or source.shape[1] % 4
        or any(
            not tensor.is_cuda
            or not tensor.is_contiguous()
            or tensor.data_ptr() % 8
            or tensor.device != source.device
            for tensor in (source, weight, output)
        )
    ):
        raise ValueError(
            "Torch-order RMSNorm requires aligned contiguous CUDA BF16 rows and matching weights/output"
        )
    if not math.isfinite(eps) or eps < 0:
        raise ValueError("RMSNorm epsilon must be finite and nonnegative")
    a, b, w = source.data_ptr(), output.data_ptr(), weight.data_ptr()
    if (
        (a != b and a < b + output.nbytes and b < a + source.nbytes)
        or w < b + output.nbytes
        and b < w + weight.nbytes
    ):
        raise ValueError(
            "RMSNorm output may alias its input exactly, but not partially or overlap weights"
        )


def query_from_call(source, weight, *, out, eps):
    _check(source, weight, out, eps)
    return RMSNormQuery(hidden_size=source.shape[1])


def _run_state(state, source, weight, output, eps):
    _check(source, weight, output, eps)
    if source.shape[1] != state.query.hidden_size:
        raise ValueError("RMSNorm width differs from the prepared reduction")
    pointers = [
        make_ptr(BFloat16, tensor.data_ptr(), cute.AddressSpace.gmem, assumed_align=8)
        for tensor in (source, weight, output)
    ]
    run_compiled(
        state.compiled,
        (*pointers, Int32(source.shape[0]), Float32(eps), current_cuda_stream()),
    )
    return output


@torch.library.custom_op("b12x::torch_rmsnorm", mutates_args=("output",))
def _torch_rmsnorm(
    source: torch.Tensor,
    weight: torch.Tensor,
    output: torch.Tensor,
    eps: float,
    handle: int,
) -> None:
    from b12x.preparation.types import plan_from_handle, require_prepared

    state = require_prepared(
        plan_from_handle(handle), "norm.torch_rmsnorm", source.device
    )
    _run_state(state, source, weight, output, eps)


@_torch_rmsnorm.register_fake
def _fake_torch_rmsnorm(source, weight, output, eps, handle):
    pass


def run(source, weight, *, out, eps, plan):
    """Normalize contiguous BF16 rows; exact in-place output is supported.

    Accumulation and affine multiplication remain FP32 until the final BF16
    store. Epsilon is explicit; Torch's default for this path is FP32 epsilon.
    """
    torch.ops.b12x.torch_rmsnorm(source, weight, out, float(eps), plan.handle)
    return out


from ._torch_rmsnorm_preparation import RMSNormQuery, RMSNormState, TUNING, plan

__all__ = ["RMSNormQuery", "RMSNormState", "TUNING", "query_from_call", "plan", "run"]
