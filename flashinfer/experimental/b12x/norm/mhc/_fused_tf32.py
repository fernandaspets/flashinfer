"""Row-tile mHC projection with full-range BF16 operands.

The row-tile, split-K scheduling follows DeepSeek TileKernels' mHC projection;
SM120 uses compensated mma.sync TF32 with the lagged four-stream contract.
"""

from functools import cache

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
from cutlass import Float32, Int32, Int64, Uint32, const_expr
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass._mlir.dialects import llvm

from b12x._lib.compile_plan import compile_only_launches_enabled
from b12x._lib.compiler import DimKey, KernelCompileSpec, run_compiled, tensor_key
from b12x._lib.intrinsics.atomics import st_shared_u32
from b12x._lib.intrinsics.memory import (
    cp_async4_shared_global,
    cp_async_u32_shared_global,
    get_ptr_as_int64,
    ld_global_u32,
    ld_global_v4_u32,
    shared_ptr_to_u32,
    st_global_u32,
    st_global_v4_u32,
    u32_as_f32,
)
from b12x._lib.intrinsics.mma import tf32_mma_m16n8k8_f32
from b12x._lib.intrinsics.packed import f32_to_raw_bits, f32_to_tf32_bits
from b12x._lib.utils.device import current_cuda_stream
from ._kernels import (
    _MHC_PDL,
    _compile_mhc_entry,
    _contract_four,
    _tf32_residual_bits,
    _warp_allreduce_sum,
    _warp_quad_allreduce_max,
    _warp_quad_allreduce_sum,
    _warp_column4_allreduce_sum,
)


@dsl_user_op
def _pack_bf16_pair(lo: Float32, hi: Float32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [lo.ir_value(loc=loc, ip=ip), hi.ir_value(loc=loc, ip=ip)],
            "cvt.rn.bf16x2.f32 $0, $2, $1;",
            "=r,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _shfl_xor_f32(val: Float32, offset: Int32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(val).ir_value(loc=loc, ip=ip), Int32(offset).ir_value(loc=loc, ip=ip)],
            "shfl.sync.bfly.b32 $0, $1, $2, 0x1f, 0xffffffff;",
            "=f,f,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


class _FusedPartial:
    def __init__(self, hidden, pre_only, tile_m, fuse_norm):
        self.hidden = hidden
        self.pre_only = pre_only
        self.tile_m = tile_m
        self.fuse_norm = fuse_norm
        self.splits = hidden // 32

    @cute.jit
    def __call__(
        self,
        x: cute.Tensor,
        residual: cute.Tensor,
        post: cute.Tensor,
        comb: cute.Tensor,
        fn: cute.Tensor,
        incoming: cute.Tensor,
        out: cute.Tensor,
        y: cute.Tensor,
        partials: cute.Tensor,
        tokens: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            x, residual, post, comb, fn, incoming, out, y, partials, tokens
        ).launch(
            grid=((tokens + self.tile_m - 1) // self.tile_m, self.splits, 1),
            block=(256, 1, 1),
            stream=stream,
            use_pdl=_MHC_PDL,
        )

    @cute.jit
    def load(
        self,
        x: cute.Tensor,
        residual: cute.Tensor,
        post: cute.Tensor,
        comb: cute.Tensor,
        fn: cute.Tensor,
        incoming: cute.Tensor,
        out: cute.Tensor,
        y: cute.Tensor,
        a: cute.Tensor,
        b: cute.Tensor,
        p_smem: cute.Tensor,
        tile: Int32,
        split: Int32,
        tokens: Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        lane, warp = tid % 32, tid // 32
        hbase = split * 32
        bbase = shared_ptr_to_u32(b.iterator)
        # Issue fn cp.async FIRST so the 12 KB weight slice streams in parallel with
        # residual/x/out/y work. Hidden is a multiple of 512 so every 4-float fn slice
        # shares the base pointer's 16-byte alignment.
        fn_aligned = (get_ptr_as_int64(fn, Int64(0)) & Int64(15)) == Int64(0)
        if fn_aligned:
            for i in cutlass.range_constexpr(3):
                linear = i * 1024 + tid * 4
                n, k = linear // 128, linear % 128
                src = (
                    Int64(n) * Int64(4 * self.hidden)
                    + Int64(k // 32) * Int64(self.hidden)
                    + Int64(hbase + k % 32)
                )
                dst = bbase + (n * 132 + k) * 4
                cp_async4_shared_global(dst, get_ptr_as_int64(fn, src))
        else:
            for i in cutlass.range_constexpr(3):
                linear = i * 1024 + tid * 4
                n, k = linear // 128, linear % 128
                src = (
                    Int64(n) * Int64(4 * self.hidden)
                    + Int64(k // 32) * Int64(self.hidden)
                    + Int64(hbase + k % 32)
                )
                dst = bbase + (n * 132 + k) * 4
                address = get_ptr_as_int64(fn, src)
                for part in cutlass.range_constexpr(4):
                    cp_async_u32_shared_global(
                        dst + part * 4, address + Int64(part * 4)
                    )
        cute.arch.cp_async_commit_group()

        # Vectorized bf16x2 (32-bit, 16 lanes/row, 2 rows/warp) halves global/shared
        # memory transactions and warp shuffles while preserving the exact ascending
        # xor-(1,2,4,8,16) warp reduction order (0-ULP bit-exact).
        abase = shared_ptr_to_u32(a.iterator)
        res_base = get_ptr_as_int64(residual, Int64(0))
        x_base = get_ptr_as_int64(x, Int64(0))
        out_base = get_ptr_as_int64(out, Int64(0))
        y_base = get_ptr_as_int64(y, Int64(0))
        subrow = lane // 16  # 0 or 1
        subcol = lane % 16  # 0..15 -> elements 2*subcol, 2*subcol+1
        base_lane = subrow * 16
        hcol = hbase + subcol * 2
        for mi in cutlass.range_constexpr(self.tile_m // 16):
            localrow = mi * 16 + warp * 2 + subrow
            row = tile * self.tile_m + localrow
            warp_row0 = tile * self.tile_m + mi * 16 + warp * 2
            a_row_ptr = abase + localrow * 264 + subcol * 4
            if warp_row0 < tokens:
                w0 = Uint32(0)
                w1 = Uint32(0)
                w2 = Uint32(0)
                w3 = Uint32(0)
                wx = Uint32(0)
                cv = Float32(0)
                pv = Float32(0)
                iv = Float32(0)
                if row < tokens:
                    r_ptr = res_base + (
                        Int64(row) * Int64(4 * self.hidden) + Int64(hcol)
                    ) * Int64(2)
                    w0 = ld_global_u32(r_ptr)
                    w1 = ld_global_u32(r_ptr + Int64(self.hidden * 2))
                    w2 = ld_global_u32(r_ptr + Int64(self.hidden * 4))
                    w3 = ld_global_u32(r_ptr + Int64(self.hidden * 6))
                    if subcol < 4:
                        iv = Float32(incoming[row, subcol])
                    if const_expr(not self.pre_only):
                        wx = ld_global_u32(
                            x_base
                            + (Int64(row) * Int64(self.hidden) + Int64(hcol))
                            * Int64(2)
                        )
                        cv = Float32(comb[row, subcol // 4, subcol % 4])
                        if subcol < 4:
                            pv = Float32(post[row, subcol])
                # Execute warp shuffles outside `if row < tokens:` so all 32 lanes converge
                # even when tokens is odd (e.g. subrow 0 valid, subrow 1 out of bounds).
                pk0 = w0
                pk1 = w1
                pk2 = w2
                pk3 = w3
                if const_expr(not self.pre_only):
                    r0_lo = u32_as_f32(w0 << Uint32(16))
                    r0_hi = u32_as_f32(w0 & Uint32(0xFFFF0000))
                    r1_lo = u32_as_f32(w1 << Uint32(16))
                    r1_hi = u32_as_f32(w1 & Uint32(0xFFFF0000))
                    r2_lo = u32_as_f32(w2 << Uint32(16))
                    r2_hi = u32_as_f32(w2 & Uint32(0xFFFF0000))
                    r3_lo = u32_as_f32(w3 << Uint32(16))
                    r3_hi = u32_as_f32(w3 & Uint32(0xFFFF0000))
                    x_lo = u32_as_f32(wx << Uint32(16))
                    x_hi = u32_as_f32(wx & Uint32(0xFFFF0000))

                    p0 = Float32(cute.arch.shuffle_sync(pv, base_lane + 0))
                    c0 = Float32(cute.arch.shuffle_sync(cv, base_lane + 0))
                    c1 = Float32(cute.arch.shuffle_sync(cv, base_lane + 4))
                    c2 = Float32(cute.arch.shuffle_sync(cv, base_lane + 8))
                    c3 = Float32(cute.arch.shuffle_sync(cv, base_lane + 12))
                    pk0 = _pack_bf16_pair(
                        p0 * x_lo + c0 * r0_lo + c1 * r1_lo + c2 * r2_lo + c3 * r3_lo,
                        p0 * x_hi + c0 * r0_hi + c1 * r1_hi + c2 * r2_hi + c3 * r3_hi,
                    )
                    p1 = Float32(cute.arch.shuffle_sync(pv, base_lane + 1))
                    c0 = Float32(cute.arch.shuffle_sync(cv, base_lane + 1))
                    c1 = Float32(cute.arch.shuffle_sync(cv, base_lane + 5))
                    c2 = Float32(cute.arch.shuffle_sync(cv, base_lane + 9))
                    c3 = Float32(cute.arch.shuffle_sync(cv, base_lane + 13))
                    pk1 = _pack_bf16_pair(
                        p1 * x_lo + c0 * r0_lo + c1 * r1_lo + c2 * r2_lo + c3 * r3_lo,
                        p1 * x_hi + c0 * r0_hi + c1 * r1_hi + c2 * r2_hi + c3 * r3_hi,
                    )
                    p2 = Float32(cute.arch.shuffle_sync(pv, base_lane + 2))
                    c0 = Float32(cute.arch.shuffle_sync(cv, base_lane + 2))
                    c1 = Float32(cute.arch.shuffle_sync(cv, base_lane + 6))
                    c2 = Float32(cute.arch.shuffle_sync(cv, base_lane + 10))
                    c3 = Float32(cute.arch.shuffle_sync(cv, base_lane + 14))
                    pk2 = _pack_bf16_pair(
                        p2 * x_lo + c0 * r0_lo + c1 * r1_lo + c2 * r2_lo + c3 * r3_lo,
                        p2 * x_hi + c0 * r0_hi + c1 * r1_hi + c2 * r2_hi + c3 * r3_hi,
                    )
                    p3 = Float32(cute.arch.shuffle_sync(pv, base_lane + 3))
                    c0 = Float32(cute.arch.shuffle_sync(cv, base_lane + 3))
                    c1 = Float32(cute.arch.shuffle_sync(cv, base_lane + 7))
                    c2 = Float32(cute.arch.shuffle_sync(cv, base_lane + 11))
                    c3 = Float32(cute.arch.shuffle_sync(cv, base_lane + 15))
                    pk3 = _pack_bf16_pair(
                        p3 * x_lo + c0 * r0_lo + c1 * r1_lo + c2 * r2_lo + c3 * r3_lo,
                        p3 * x_hi + c0 * r0_hi + c1 * r1_hi + c2 * r2_hi + c3 * r3_hi,
                    )
                i0 = Float32(cute.arch.shuffle_sync(iv, base_lane + 0))
                i1 = Float32(cute.arch.shuffle_sync(iv, base_lane + 1))
                i2 = Float32(cute.arch.shuffle_sync(iv, base_lane + 2))
                i3 = Float32(cute.arch.shuffle_sync(iv, base_lane + 3))

                sr = Float32(0)
                sy = Float32(0)
                if row < tokens:
                    o_ptr = out_base + (
                        Int64(row) * Int64(4 * self.hidden) + Int64(hcol)
                    ) * Int64(2)
                    st_global_u32(o_ptr, pk0)
                    st_global_u32(o_ptr + Int64(self.hidden * 2), pk1)
                    st_global_u32(o_ptr + Int64(self.hidden * 4), pk2)
                    st_global_u32(o_ptr + Int64(self.hidden * 6), pk3)
                    st_shared_u32(a_row_ptr, pk0)
                    st_shared_u32(a_row_ptr + Uint32(64), pk1)
                    st_shared_u32(a_row_ptr + Uint32(128), pk2)
                    st_shared_u32(a_row_ptr + Uint32(192), pk3)

                    f0_lo = u32_as_f32(pk0 << Uint32(16))
                    f0_hi = u32_as_f32(pk0 & Uint32(0xFFFF0000))
                    f1_lo = u32_as_f32(pk1 << Uint32(16))
                    f1_hi = u32_as_f32(pk1 & Uint32(0xFFFF0000))
                    f2_lo = u32_as_f32(pk2 << Uint32(16))
                    f2_hi = u32_as_f32(pk2 & Uint32(0xFFFF0000))
                    f3_lo = u32_as_f32(pk3 << Uint32(16))
                    f3_hi = u32_as_f32(pk3 & Uint32(0xFFFF0000))

                    y_lo = _contract_four(i0, i1, i2, i3, f0_lo, f1_lo, f2_lo, f3_lo)
                    y_hi = _contract_four(i0, i1, i2, i3, f0_hi, f1_hi, f2_hi, f3_hi)
                    pky = _pack_bf16_pair(y_lo, y_hi)
                    st_global_u32(
                        y_base
                        + (Int64(row) * Int64(self.hidden) + Int64(hcol)) * Int64(2),
                        pky,
                    )
                    sr = (
                        f0_lo * f0_lo + f1_lo * f1_lo + f2_lo * f2_lo + f3_lo * f3_lo
                    ) + (
                        f0_hi * f0_hi + f1_hi * f1_hi + f2_hi * f2_hi + f3_hi * f3_hi
                    )
                    if const_expr(self.fuse_norm):
                        yv_lo = u32_as_f32(pky << Uint32(16))
                        yv_hi = u32_as_f32(pky & Uint32(0xFFFF0000))
                        sy = yv_lo * yv_lo + yv_hi * yv_hi
                else:
                    z = Uint32(0)
                    st_shared_u32(a_row_ptr, z)
                    st_shared_u32(a_row_ptr + Uint32(64), z)
                    st_shared_u32(a_row_ptr + Uint32(128), z)
                    st_shared_u32(a_row_ptr + Uint32(192), z)
                for shift in cutlass.range_constexpr(4):
                    m = 1 << shift
                    sr = sr + _shfl_xor_f32(sr, Int32(m))
                    if const_expr(self.fuse_norm):
                        sy = sy + _shfl_xor_f32(sy, Int32(m))
                if subcol == 0:
                    p_smem[localrow, 0] = sr
                    if const_expr(self.fuse_norm):
                        p_smem[localrow, 25] = sy
            else:
                z = Uint32(0)
                st_shared_u32(a_row_ptr, z)
                st_shared_u32(a_row_ptr + Uint32(64), z)
                st_shared_u32(a_row_ptr + Uint32(128), z)
                st_shared_u32(a_row_ptr + Uint32(192), z)

    @cute.kernel
    def kernel(
        self,
        x: cute.Tensor,
        residual: cute.Tensor,
        post: cute.Tensor,
        comb: cute.Tensor,
        fn: cute.Tensor,
        incoming: cute.Tensor,
        out: cute.Tensor,
        y: cute.Tensor,
        partials: cute.Tensor,
        tokens: Int32,
    ):
        if const_expr(_MHC_PDL):
            cute.arch.griddepcontrol_wait()
        tile, split, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        lane, warp = tid % 32, tid // 32
        smem = utils.SmemAllocator()
        a = smem.allocate_tensor(
            cutlass.BFloat16,
            cute.make_layout((self.tile_m, 128), stride=(132, 1)),
            16,
        )
        b = smem.allocate_tensor(
            Float32, cute.make_layout((24, 128), stride=(132, 1)), 16
        )
        p_smem = smem.allocate_tensor(
            Float32, cute.make_layout((self.tile_m, 26), stride=(29, 1)), 16
        )
        total = cute.make_rmem_tensor(cute.make_layout((4,)), Float32)
        hi = cute.make_rmem_tensor(cute.make_layout((4,)), Float32)
        lo = cute.make_rmem_tensor(cute.make_layout((4,)), Float32)
        total.fill(0.0)
        hi.fill(0.0)
        lo.fill(0.0)
        group, sub = lane // 4, lane % 4
        row0, row1 = (warp // 3) * 16 + group, (warp // 3) * 16 + group + 8
        mix = (warp % 3) * 8 + group
        self.load(
            x,
            residual,
            post,
            comb,
            fn,
            incoming,
            out,
            y,
            a,
            b,
            p_smem,
            tile,
            split,
            tokens,
        )
        cute.arch.cp_async_wait_group(0)
        cute.arch.sync_threads()
        if warp < self.tile_m // 16 * 3:
            for kk in cutlass.range_constexpr(16):
                k0, k1 = kk * 8 + sub, kk * 8 + sub + 4
                a0, a1 = (
                    f32_to_raw_bits(Float32(a[row0, k0])),
                    f32_to_raw_bits(Float32(a[row1, k0])),
                )
                a2, a3 = (
                    f32_to_raw_bits(Float32(a[row0, k1])),
                    f32_to_raw_bits(Float32(a[row1, k1])),
                )
                b0, b1 = (
                    Float32(b[mix, k0]),
                    Float32(b[mix, k1]),
                )
                h0, h1 = f32_to_tf32_bits(b0), f32_to_tf32_bits(b1)
                d0, d1, d2, d3 = tf32_mma_m16n8k8_f32(
                    hi[0], hi[1], hi[2], hi[3], a0, a1, a2, a3, h0, h1
                )
                l0, l1, l2, l3 = tf32_mma_m16n8k8_f32(
                    lo[0],
                    lo[1],
                    lo[2],
                    lo[3],
                    a0,
                    a1,
                    a2,
                    a3,
                    _tf32_residual_bits(b0, h0),
                    _tf32_residual_bits(b1, h1),
                )
                hi[0], hi[1], hi[2], hi[3] = d0, d1, d2, d3
                lo[0], lo[1], lo[2], lo[3] = l0, l1, l2, l3
                if const_expr(kk % 4 == 3):
                    for j in cutlass.range_constexpr(4):
                        total[j] += hi[j] + lo[j]
                        hi[j], lo[j] = Float32(0), Float32(0)
            n0 = (warp % 3) * 8 + sub * 2
            p_smem[row0, n0 + 1] = total[0]
            p_smem[row0, n0 + 2] = total[1]
            p_smem[row1, n0 + 1] = total[2]
            p_smem[row1, n0 + 2] = total[3]
        cute.arch.sync_threads()
        cols = 26 if const_expr(self.fuse_norm) else 25
        if lane < cols:
            for mi in cutlass.range_constexpr(self.tile_m // 8):
                localrow = warp + mi * 8
                row = tile * self.tile_m + localrow
                if row < tokens:
                    partials[row, split, lane] = p_smem[localrow, lane]
        if const_expr(_MHC_PDL):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()


class _FusedFinalize:
    def __init__(self, hidden, rms_eps, hc_eps, norm_eps, sinkhorn_iters, fuse_norm):
        self.hidden, self.rms_eps, self.hc_eps = hidden, rms_eps, hc_eps
        self.norm_eps, self.sinkhorn_iters = norm_eps, sinkhorn_iters
        self.fuse_norm = fuse_norm
        self.splits = hidden // 32
        # Parallelize the K-split reduction across warps (hidden % 512 == 0 => splits % 16 == 0).
        self.num_warps = 16 if (self.splits % 16 == 0) else 8
        self.splits_per_warp = self.splits // self.num_warps

    @cute.jit
    def __call__(
        self,
        partials: cute.Tensor,
        scale: cute.Tensor,
        bias: cute.Tensor,
        norm: cute.Tensor,
        y: cute.Tensor,
        pre: cute.Tensor,
        post: cute.Tensor,
        comb: cute.Tensor,
        tokens: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(partials, scale, bias, norm, y, pre, post, comb).launch(
            grid=(tokens, 1, 1),
            block=(self.num_warps * 32, 1, 1),
            stream=stream,
            use_pdl=_MHC_PDL,
        )

    @cute.kernel
    def kernel(
        self,
        partials: cute.Tensor,
        scale: cute.Tensor,
        bias: cute.Tensor,
        norm: cute.Tensor,
        y: cute.Tensor,
        pre: cute.Tensor,
        post: cute.Tensor,
        comb: cute.Tensor,
    ):
        if const_expr(_MHC_PDL):
            cute.arch.griddepcontrol_wait()
        row, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        lane = tid % 32
        warp = tid // 32

        smem = utils.SmemAllocator()
        warp_partials = smem.allocate_tensor(
            Float32, cute.make_layout((self.num_warps, 32), stride=(33, 1)), 16
        )

        # Phase 1: all warps cooperatively reduce splits in parallel (10 splits/warp for H=5120).
        cols = 26 if const_expr(self.fuse_norm) else 25
        if lane < cols:
            acc = Float32(0)
            split_base = warp * self.splits_per_warp
            for s in cutlass.range_constexpr(self.splits_per_warp):
                acc += Float32(partials[row, split_base + s, lane])
            warp_partials[warp, lane] = acc
        cute.arch.sync_threads()

        # Phase 2: warp 0 finishes Sinkhorn + pre/post/comb while warps 1..15 normalize y (128-bit v4).
        if warp == 0:
            value = Float32(0)
            if lane < 25:
                for w in cutlass.range_constexpr(self.num_warps):
                    value += warp_partials[w, lane]
            square = Float32(cute.arch.shuffle_sync(value, Int32(0)))
            inv = cute.math.rsqrt(
                square / Float32(4 * self.hidden) + Float32(self.rms_eps), fastmath=True
            )
            prevalue = Float32(cute.arch.shuffle_sync(value, lane + 1))
            postvalue = Float32(cute.arch.shuffle_sync(value, lane + 5))
            cvalue = Float32(cute.arch.shuffle_sync(value, lane + 9))
            if lane < 4:
                pre[row, lane] = Float32(1) / (
                    Float32(1)
                    + cute.math.exp(
                        -(prevalue * inv * Float32(scale[0]) + Float32(bias[lane])),
                        fastmath=True,
                    )
                ) + Float32(self.hc_eps)
                post[row, lane] = Float32(2) / (
                    Float32(1)
                    + cute.math.exp(
                        -(
                            postvalue * inv * Float32(scale[1])
                            + Float32(bias[lane + 4])
                        ),
                        fastmath=True,
                    )
                )
            if lane < 16:
                cvalue = cvalue * inv * Float32(scale[2]) + Float32(bias[lane + 8])
            rowmax = _warp_quad_allreduce_max(cvalue)
            cvalue = cute.math.exp(cvalue - rowmax, fastmath=True)
            rowsum = _warp_quad_allreduce_sum(cvalue)
            cvalue = cvalue * cute.arch.rcp_approx(rowsum) + Float32(self.hc_eps)
            colsum = _warp_column4_allreduce_sum(cvalue) + Float32(self.hc_eps)
            cvalue *= cute.arch.rcp_approx(colsum)
            for _ in cutlass.range_constexpr(self.sinkhorn_iters - 1):
                rowsum = _warp_quad_allreduce_sum(cvalue) + Float32(self.hc_eps)
                cvalue *= cute.arch.rcp_approx(rowsum)
                colsum = _warp_column4_allreduce_sum(cvalue) + Float32(self.hc_eps)
                cvalue *= cute.arch.rcp_approx(colsum)
            if lane < 16:
                comb[row, lane // 4, lane % 4] = cvalue
        elif const_expr(self.fuse_norm):
            sq = warp_partials[lane, 25] if lane < self.num_warps else Float32(0)
            square = _warp_allreduce_sum(sq)
            inv = cute.math.rsqrt(
                square / Float32(self.hidden) + Float32(self.norm_eps),
                fastmath=True,
            )
            ntid = tid - 32
            nthreads = (self.num_warps - 1) * 32
            total_packs = self.hidden // 8
            pack_iters = (total_packs + nthreads - 1) // nthreads
            y_row_base = get_ptr_as_int64(y, Int64(0)) + Int64(row) * Int64(
                self.hidden * 2
            )
            norm_base = get_ptr_as_int64(norm, Int64(0))
            norm_aligned = (norm_base & Int64(15)) == Int64(0)
            for chunk in cutlass.range_constexpr(pack_iters):
                pack = chunk * nthreads + ntid
                if pack < total_packs:
                    byte_off = Int64(pack) * Int64(16)
                    yaddr = y_row_base + byte_off
                    yw = ld_global_v4_u32(yaddr)
                    outw = cute.make_rmem_tensor((4,), Uint32)
                    if norm_aligned:
                        if const_expr(norm.element_type == cutlass.BFloat16):
                            ww = ld_global_v4_u32(norm_base + byte_off)
                            for wd in cutlass.range_constexpr(4):
                                v0 = u32_as_f32(yw[wd] << Uint32(16))
                                v1 = u32_as_f32(yw[wd] & Uint32(0xFFFF0000))
                                w0 = u32_as_f32(ww[wd] << Uint32(16))
                                w1 = u32_as_f32(ww[wd] & Uint32(0xFFFF0000))
                                outw[wd] = _pack_bf16_pair(
                                    v0 * inv * w0,
                                    v1 * inv * w1,
                                )
                        else:
                            wlo = ld_global_v4_u32(norm_base + Int64(pack) * Int64(32))
                            whi = ld_global_v4_u32(
                                norm_base + Int64(pack) * Int64(32) + Int64(16)
                            )
                            ws = (
                                u32_as_f32(wlo[0]),
                                u32_as_f32(wlo[1]),
                                u32_as_f32(wlo[2]),
                                u32_as_f32(wlo[3]),
                                u32_as_f32(whi[0]),
                                u32_as_f32(whi[1]),
                                u32_as_f32(whi[2]),
                                u32_as_f32(whi[3]),
                            )
                            for wd in cutlass.range_constexpr(4):
                                v0 = u32_as_f32(yw[wd] << Uint32(16))
                                v1 = u32_as_f32(yw[wd] & Uint32(0xFFFF0000))
                                outw[wd] = _pack_bf16_pair(
                                    v0 * inv * ws[wd * 2],
                                    v1 * inv * ws[wd * 2 + 1],
                                )
                    else:
                        col_base = pack * 8
                        for wd in cutlass.range_constexpr(4):
                            v0 = u32_as_f32(yw[wd] << Uint32(16))
                            v1 = u32_as_f32(yw[wd] & Uint32(0xFFFF0000))
                            w0 = Float32(norm[col_base + wd * 2])
                            w1 = Float32(norm[col_base + wd * 2 + 1])
                            outw[wd] = _pack_bf16_pair(
                                v0 * inv * w0,
                                v1 * inv * w1,
                            )
                    st_global_v4_u32(yaddr, outw[0], outw[1], outw[2], outw[3])
        if const_expr(_MHC_PDL):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()


@cache
def _partial(hidden, pre_only, tile_m, fuse_norm):
    return _FusedPartial(hidden, pre_only, tile_m, fuse_norm)


@cache
def _finalize(hidden, rms_eps, hc_eps, norm_eps, sinkhorn_iters, fuse_norm):
    return _FusedFinalize(hidden, rms_eps, hc_eps, norm_eps, sinkhorn_iters, fuse_norm)


def _compact_tensor(value):
    dtype = cutlass.BFloat16 if value.element_size() == 2 else cutlass.Float32
    if compile_only_launches_enabled() and hasattr(value, "fake_mode"):
        from cutlass.cute.runtime import make_fake_tensor

        return make_fake_tensor(
            dtype,
            (cute.sym_int(32), *value.shape[1:]),
            tuple(value.stride()),
            assumed_align=4,
        )
    from cutlass.cute.runtime import from_dlpack

    tensor = from_dlpack(value.detach(), assumed_align=4)
    tensor = tensor.mark_compact_shape_dynamic(
        mode=0, stride_order=tuple(range(value.ndim))
    )
    tensor.element_type = dtype
    return tensor


def _launch(kernel, family, operands, *, _prepared, constants):
    args = tuple(_compact_tensor(value) for value in operands.values())
    args += (Int32(next(iter(operands.values())).shape[0]), current_cuda_stream())
    if _prepared is not None:
        return run_compiled(_prepared, args)
    key = tuple(
        tensor_key(
            name,
            value,
            dims=(DimKey.dynamic(),) + tuple(DimKey.exact(d) for d in value.shape[1:]),
        )
        for name, value in operands.items()
    ) + tuple(constants)
    return _compile_mhc_entry(
        kernel,
        compile_spec=KernelCompileSpec.from_key(family, 8, key),
        compile_args=args,
        runtime_args=args,
    )


def partial(
    *,
    residual,
    fn,
    partials,
    out,
    pre_mix,
    y,
    pre_only=False,
    tile_m=16,
    fuse_norm=True,
    x=None,
    prev_post=None,
    prev_comb=None,
    fn_bf16=None,
    _prepared=None,
):
    operands = dict(
        x=residual if pre_only else x,
        residual=residual,
        post=pre_mix if pre_only else prev_post,
        comb=pre_mix if pre_only else prev_comb,
        fn=fn,
        incoming=pre_mix,
        out=out,
        y=y,
        partials=partials,
    )
    return _launch(
        _partial(residual.shape[-1], pre_only, tile_m, fuse_norm),
        "norm.mhc.fused_tf32_partial",
        operands,
        _prepared=_prepared,
        constants=(
            ("pre_only", pre_only),
            ("tile_m", tile_m),
            ("fuse_norm", fuse_norm),
        ),
    )


def finalize(
    *,
    residual,
    partials,
    scale,
    bias,
    y,
    post,
    comb,
    norm_weight,
    pre_mix,
    pre_out,
    rms_eps,
    hc_eps,
    norm_eps,
    sinkhorn_iters,
    fuse_norm=True,
    _prepared=None,
):
    operands = dict(
        partials=partials,
        scale=scale,
        bias=bias,
        norm=norm_weight if fuse_norm else bias,
        y=y,
        pre=pre_out,
        post=post,
        comb=comb,
    )
    return _launch(
        _finalize(
            residual.shape[-1], rms_eps, hc_eps, norm_eps, sinkhorn_iters, fuse_norm
        ),
        "norm.mhc.fused_tf32_finalize",
        operands,
        _prepared=_prepared,
        constants=(
            ("rms_eps", rms_eps),
            ("hc_eps", hc_eps),
            ("norm_eps", norm_eps),
            ("sinkhorn_iters", sinkhorn_iters),
            ("fuse_norm", fuse_norm),
        ),
    )
