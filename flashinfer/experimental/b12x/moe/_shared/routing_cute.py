"""Warp-level 0-ULP CuTe DSL router top-k kernel with SM120 PDL support.

Matches ``b12x.moe._shared.routing._route_topk_kernel`` bit-for-bit (0-ULP)
for ``score_func == "sqrtsoftplus"`` while eliminating all CTA-wide shared
memory reductions and ``bar.sync`` barriers (1 warp per token, 0 SMEM).
"""

from __future__ import annotations

from dataclasses import dataclass

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import Float32, Int32, Int64, T, Uint32, Uint64, dsl_user_op
import torch

from b12x._lib.compile_plan import program_keys
from b12x._lib.compiler import (
    KernelCompileSpec,
    compile as b12x_compile,
    run_compiled,
)
from b12x._lib.intrinsics.math import fabs_f32, fmax_f32
from b12x._lib.intrinsics.packed import f32_to_raw_bits
from b12x._lib.utils.pdl import sm120_consumer_pdl_enabled, sm120_decode_pdl_default
from b12x._lib.utils.pointers import make_ptr
from b12x._lib.utils.device import current_cuda_stream


def _flat(ptr: cute.Pointer):
    return cute.make_tensor(ptr, cute.make_layout((Int64(1) << Int64(40),)))


def _cute_dtype(torch_dtype: torch.dtype):
    if torch_dtype == torch.bfloat16:
        return cutlass.BFloat16
    if torch_dtype == torch.float32:
        return cutlass.Float32
    if torch_dtype == torch.float16:
        return cutlass.Float16
    raise TypeError(f"unsupported router logits dtype: {torch_dtype}")


@dsl_user_op
def _triton_exp_f32(x: Float32, *, loc=None, ip=None) -> Float32:
    """Match Triton ``tl.exp(x)`` PTX: ``mul.f32(x, log2(e))`` + ``ex2.approx.f32``."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(x).ir_value(loc=loc, ip=ip)],
            "{\n.reg .f32 t;\nmul.f32 t, $1, 0f3FB8AA3B;\nex2.approx.f32 $0, t;\n}",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _triton_sqrt_f32(x: Float32, *, loc=None, ip=None) -> Float32:
    """Match Triton ``tl.sqrt(x)`` PTX: ``sqrt.approx.ftz.f32``."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(x).ir_value(loc=loc, ip=ip)],
            "sqrt.approx.ftz.f32 $0, $1;",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _triton_div_full_f32(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    """Match Triton ``a / b`` PTX: ``div.full.f32``."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(a).ir_value(loc=loc, ip=ip), Float32(b).ir_value(loc=loc, ip=ip)],
            "div.full.f32 $0, $1, $2;",
            "=f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _add_pos_zero_f32(x: Float32, *, loc=None, ip=None) -> Float32:
    """Canonicalize -0.0 -> +0.0 via ``add.rn.f32 $0, $1, 0.0``."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(x).ir_value(loc=loc, ip=ip)],
            "add.rn.f32 $0, $1, 0f00000000;",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _triton_log1p_nonneg_f32(x: Float32, *, loc=None, ip=None) -> Float32:
    """Exact PTX match for Triton ``libdevice.log1p(x)`` on ``x in [0, 1]``."""
    # For x = exp(-|logit|) in [0, 1], libdevice __nv_log1pf evaluates the exact
    # minimax polynomial emitted in Triton's PTX (ftz FMA sequence).
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(x).ir_value(loc=loc, ip=ip)],
            """{
            .reg .f32 f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, f16, f17, f18, f19, f20, f21, f22;
            .reg .s32 i1, i2, i3, i4, i5;
            .reg .pred p1, p2;
            add.rz.ftz.f32 f1, $1, 0f3F800000;
            mov.b32 i1, f1;
            add.s32 i2, i1, -1061158912;
            and.b32 i3, i2, -8388608;
            mov.b32 i4, $1;
            sub.s32 i4, i4, i3;
            sub.s32 i5, 1082130432, i3;
            mov.b32 f2, i5;
            mov.b32 f3, i4;
            fma.rn.ftz.f32 f4, 0f3E800000, f2, 0fBF800000;
            add.f32 f5, f4, f3;
            cvt.rn.f32.s32 f6, i3;
            mul.f32 f7, f6, 0f34000000;
            fma.rn.ftz.f32 f8, 0fBD39BF78, f5, 0f3DD80012;
            fma.rn.ftz.f32 f9, f8, f5, 0fBE0778E0;
            fma.rn.ftz.f32 f10, f9, f5, 0f3E146475;
            fma.rn.ftz.f32 f11, f10, f5, 0fBE2A68DD;
            fma.rn.ftz.f32 f12, f11, f5, 0f3E4CAF9E;
            fma.rn.ftz.f32 f13, f12, f5, 0fBE800042;
            fma.rn.ftz.f32 f14, f13, f5, 0f3EAAAAE6;
            fma.rn.ftz.f32 f15, f14, f5, 0fBF000000;
            mul.f32 f16, f5, f15;
            fma.rn.ftz.f32 f17, f16, f5, f5;
            fma.rn.ftz.f32 f18, f7, 0f3F317218, f17;
            setp.eq.f32 p1, $1, 0f00000000;
            selp.f32 f19, $1, f18, p1;
            setp.nan.f32 p2, $1, $1;
            selp.f32 $0, 0f7FC00000, f19, p2;
            }""",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


class _RouteTopKCuteKernel:
    """1-warp-per-token CuTe DSL sqrtsoftplus top-k router (0 SMEM, 0 bar.sync, SM120 PDL)."""

    def __init__(
        self,
        *,
        num_experts: int,
        top_k: int,
        renormalize: bool,
        has_correction_bias: bool,
        has_image_bias: bool,
        has_valid_tokens: bool,
        warps_per_cta: int,
        use_pdl: bool,
    ):
        self.num_experts = int(num_experts)
        self.chunks = (self.num_experts + 31) // 32
        self.top_k = int(top_k)
        self.topk_block = 1 << (self.top_k - 1).bit_length()
        self.topk_log2 = self.topk_block.bit_length() - 1
        self.renormalize = bool(renormalize)
        self.has_correction_bias = bool(has_correction_bias)
        self.has_image_bias = bool(has_image_bias)
        self.has_valid_tokens = bool(has_valid_tokens)
        self.warps_per_cta = int(warps_per_cta)
        self.use_pdl = bool(use_pdl)

    @cute.jit
    def __call__(
        self,
        logits_ptr: cute.Pointer,
        topk_logits_ptr: cute.Pointer,
        topk_ids_ptr: cute.Pointer,
        topk_weights_ptr: cute.Pointer,
        correction_bias_ptr: cute.Pointer,
        image_correction_bias_ptr: cute.Pointer,
        image_mask_ptr: cute.Pointer,
        num_valid_tokens_ptr: cute.Pointer,
        logits_row_stride: Int64,
        topk_row_stride: Int64,
        ids_row_stride: Int64,
        weights_row_stride: Int64,
        correction_bias_stride: Int64,
        image_correction_bias_stride: Int64,
        image_mask_stride: Int64,
        routed_scaling_factor: Float32,
        num_tokens: Int32,
        stream: cuda.CUstream,
    ):
        grid_x = (num_tokens + Int32(self.warps_per_cta - 1)) // Int32(
            self.warps_per_cta
        )
        self.kernel(
            _flat(logits_ptr),
            _flat(topk_logits_ptr),
            _flat(topk_ids_ptr),
            _flat(topk_weights_ptr),
            _flat(correction_bias_ptr),
            _flat(image_correction_bias_ptr),
            _flat(image_mask_ptr),
            _flat(num_valid_tokens_ptr),
            logits_row_stride,
            topk_row_stride,
            ids_row_stride,
            weights_row_stride,
            correction_bias_stride,
            image_correction_bias_stride,
            image_mask_stride,
            routed_scaling_factor,
            num_tokens,
        ).launch(
            grid=(grid_x, 1, 1),
            block=(self.warps_per_cta * 32, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        logits: cute.Tensor,
        topk_logits: cute.Tensor,
        topk_ids: cute.Tensor,
        topk_weights: cute.Tensor,
        correction_bias: cute.Tensor,
        image_correction_bias: cute.Tensor,
        image_mask: cute.Tensor,
        num_valid_tokens: cute.Tensor,
        logits_row_stride: Int64,
        topk_row_stride: Int64,
        ids_row_stride: Int64,
        weights_row_stride: Int64,
        correction_bias_stride: Int64,
        image_correction_bias_stride: Int64,
        image_mask_stride: Int64,
        routed_scaling_factor: Float32,
        num_tokens: Int32,
    ):
        tx_u, _, _ = cute.arch.thread_idx()
        bx_u, _, _ = cute.arch.block_idx()
        tx = Int32(tx_u)
        bx = Int32(bx_u)
        warp = tx >> Int32(5)
        lane = tx & Int32(31)
        token = bx * Int32(self.warps_per_cta) + warp

        # Preload static correction biases before griddepcontrol_wait() so bias
        # loads overlap with the upstream router GEMM epilogue.
        cb_arr = cute.make_rmem_tensor((self.chunks,), Float32)
        ib_arr = cute.make_rmem_tensor((self.chunks,), Float32)
        if cutlass.const_expr(self.has_correction_bias):
            for ch in cutlass.range_constexpr(self.chunks):
                cb_e = Int32(ch * 32) + lane
                v = Float32(0.0)
                if cb_e < Int32(self.num_experts):
                    v = Float32(correction_bias[Int64(cb_e) * correction_bias_stride])
                cb_arr[ch] = v
        if cutlass.const_expr(self.has_image_bias):
            for ch in cutlass.range_constexpr(self.chunks):
                ib_e = Int32(ch * 32) + lane
                v = Float32(0.0)
                if ib_e < Int32(self.num_experts):
                    v = Float32(
                        image_correction_bias[
                            Int64(ib_e) * image_correction_bias_stride
                        ]
                    )
                ib_arr[ch] = v

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()

        if token < num_tokens:
            skip_invalid = False
            if cutlass.const_expr(self.has_valid_tokens):
                if token >= Int32(num_valid_tokens[Int64(0)]):
                    skip_invalid = True

            if skip_invalid:
                if lane < Int32(self.top_k):
                    topk_logits[Int64(token) * topk_row_stride + Int64(lane)] = Float32(
                        0.0
                    )
                    topk_ids[Int64(token) * ids_row_stride + Int64(lane)] = Int32(-1)
                    topk_weights[Int64(token) * weights_row_stride + Int64(lane)] = (
                        Float32(0.0)
                    )
            else:
                is_image = False
                if cutlass.const_expr(self.has_image_bias):
                    is_image = Uint32(
                        image_mask[Int64(token) * image_mask_stride]
                    ) != Uint32(0)

                logits_arr = cute.make_rmem_tensor((self.chunks,), Float32)
                scores_arr = cute.make_rmem_tensor((self.chunks,), Float32)
                packed_arr = cute.make_rmem_tensor((self.chunks,), Uint64)
                row_base = Int64(token) * logits_row_stride
                for ch in cutlass.range_constexpr(self.chunks):
                    exp_idx = Int32(ch * 32) + lane
                    if exp_idx < Int32(self.num_experts):
                        lg = Float32(logits[row_base + Int64(exp_idx)])
                        ex = _triton_exp_f32(-fabs_f32(lg))
                        lp = _triton_log1p_nonneg_f32(ex)
                        sc = _triton_sqrt_f32(fmax_f32(lg, Float32(0.0)) + lp)
                        sel = sc
                        if cutlass.const_expr(self.has_correction_bias):
                            sel = sel + cb_arr[ch]
                        if cutlass.const_expr(self.has_image_bias):
                            if is_image:
                                sel = sc + ib_arr[ch]
                        logits_arr[ch] = lg
                        scores_arr[ch] = sc
                        selectable = (lg == lg) and (sel == sel)
                        if selectable:
                            clean = _add_pos_zero_f32(sel)
                            bits = f32_to_raw_bits(clean)
                            key_u32 = (
                                (bits ^ Uint32(0xFFFFFFFF))
                                if (bits & Uint32(0x80000000)) != Uint32(0)
                                else (bits | Uint32(0x80000000))
                            )
                            packed_arr[ch] = (Uint64(key_u32) << Uint64(16)) | Uint64(
                                exp_idx
                            )
                        else:
                            packed_arr[ch] = Uint64(0)
                    else:
                        logits_arr[ch] = Float32(-float("inf"))
                        scores_arr[ch] = Float32(0.0)
                        packed_arr[ch] = Uint64(0)

                my_topk_id = Int32(-1)
                my_topk_logit = Float32(float("nan"))
                my_topk_w = Float32(0.0)
                for slot in cutlass.range_constexpr(self.top_k):
                    best = packed_arr[0]
                    for ch in cutlass.range_constexpr(1, self.chunks):
                        cand = packed_arr[ch]
                        if cand > best:
                            best = cand
                    for shift in cutlass.range_constexpr(5):
                        off = 16 >> shift
                        hi = (best >> Uint64(32)).to(Uint32)
                        lo = (best & Uint64(0xFFFFFFFF)).to(Uint32)
                        o_hi = cute.arch.shuffle_sync_bfly(hi, offset=off)
                        o_lo = cute.arch.shuffle_sync_bfly(lo, offset=off)
                        other = (Uint64(o_hi) << Uint64(32)) | Uint64(o_lo)
                        if other > best:
                            best = other
                    has_best = best != Uint64(0)
                    best_id = (
                        (best & Uint64(0xFFFF)).to(Int32) if has_best else Int32(-1)
                    )
                    owner_lane = (best_id & Int32(31)) if has_best else Int32(0)
                    owner_chunk = (best_id >> Int32(5)) if has_best else Int32(0)
                    my_lg = Float32(0.0)
                    my_sc = Float32(0.0)
                    for ch in cutlass.range_constexpr(self.chunks):
                        if has_best and (Int32(ch) == owner_chunk):
                            my_lg = logits_arr[ch]
                            my_sc = scores_arr[ch]
                            if lane == owner_lane:
                                packed_arr[ch] = Uint64(0)
                    sel_lg = cute.arch.shuffle_sync(my_lg, owner_lane)
                    sel_sc = cute.arch.shuffle_sync(my_sc, owner_lane)
                    if lane == Int32(slot):
                        if has_best:
                            my_topk_id = best_id
                            my_topk_logit = sel_lg
                            my_topk_w = sel_sc
                        else:
                            my_topk_id = Int32(-1)
                            my_topk_logit = Float32(float("nan"))
                            my_topk_w = Float32(0.0)

                if cutlass.const_expr(self.renormalize and self.top_k > 1):
                    sum_w = my_topk_w
                    for step in cutlass.range_constexpr(self.topk_log2):
                        off = self.topk_block >> (step + 1)
                        sum_w = sum_w + cute.arch.shuffle_sync_bfly(sum_w, offset=off)
                    denom = sum_w + Float32(1e-20)
                    my_topk_w = _triton_div_full_f32(my_topk_w, denom)
                my_topk_w = my_topk_w * routed_scaling_factor

                if lane < Int32(self.top_k):
                    topk_logits[Int64(token) * topk_row_stride + Int64(lane)] = (
                        my_topk_logit
                    )
                    topk_ids[Int64(token) * ids_row_stride + Int64(lane)] = my_topk_id
                    topk_weights[Int64(token) * weights_row_stride + Int64(lane)] = (
                        my_topk_w
                    )


@dataclass(frozen=True)
class CuteRouteTopKLauncher:
    """Compiled CuTe route_topk launcher compatible with PreparationSession."""

    compiled: object
    logits_dtype: torch.dtype
    num_experts: int
    top_k: int
    warps_per_cta: int
    use_pdl: bool

    @property
    def __b12x_dependencies__(self):
        return (self.compiled,)

    @property
    def __b12x_programs__(self):
        return program_keys((self.compiled,))

    def launch(
        self,
        router_logits: torch.Tensor,
        topk_logits: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        correction_bias: torch.Tensor | None,
        image_correction_bias: torch.Tensor | None,
        image_mask: torch.Tensor | None,
        num_valid_tokens: torch.Tensor | None,
        routed_scaling_factor: float,
    ) -> None:
        logits_cdtype = _cute_dtype(self.logits_dtype)
        dummy_f32 = topk_logits.data_ptr()
        dummy_u8 = topk_ids.data_ptr()
        dummy_i32 = topk_ids.data_ptr()
        cb_ptr = (
            correction_bias.data_ptr() if correction_bias is not None else dummy_f32
        )
        ib_ptr = (
            image_correction_bias.data_ptr()
            if image_correction_bias is not None
            else dummy_f32
        )
        im_ptr = image_mask.data_ptr() if image_mask is not None else dummy_u8
        vt_ptr = (
            num_valid_tokens.data_ptr() if num_valid_tokens is not None else dummy_i32
        )
        args = (
            make_ptr(
                logits_cdtype,
                router_logits.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=2,
            ),
            make_ptr(
                cutlass.Float32,
                topk_logits.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=4,
            ),
            make_ptr(
                cutlass.Int32,
                topk_ids.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=4,
            ),
            make_ptr(
                cutlass.Float32,
                topk_weights.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=4,
            ),
            make_ptr(cutlass.Float32, cb_ptr, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(cutlass.Float32, ib_ptr, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(cutlass.Uint8, im_ptr, cute.AddressSpace.gmem, assumed_align=1),
            make_ptr(cutlass.Int32, vt_ptr, cute.AddressSpace.gmem, assumed_align=4),
            Int64(router_logits.stride(0)),
            Int64(topk_logits.stride(0)),
            Int64(topk_ids.stride(0)),
            Int64(topk_weights.stride(0)),
            Int64(correction_bias.stride(0) if correction_bias is not None else 0),
            Int64(
                image_correction_bias.stride(0)
                if image_correction_bias is not None
                else 0
            ),
            Int64(image_mask.stride(0) if image_mask is not None else 0),
            Float32(routed_scaling_factor),
            Int32(router_logits.shape[0]),
            current_cuda_stream(),
        )
        run_compiled(self.compiled, args)


def supports_cute_route_topk(
    *,
    score_func: str,
    num_experts: int,
    top_k: int,
    logits_dtype: torch.dtype,
) -> bool:
    return (
        score_func == "sqrtsoftplus"
        and 1 <= int(num_experts) <= 512
        and 1 <= int(top_k) <= 8
        and logits_dtype in (torch.bfloat16, torch.float32, torch.float16)
    )


def compile_cute_route_topk(
    *,
    ordinal: int,
    logits_dtype: torch.dtype,
    num_experts: int,
    top_k: int,
    num_tokens: int,
    renormalize: bool,
    has_correction_bias: bool,
    has_image_bias: bool,
    has_valid_tokens: bool,
) -> CuteRouteTopKLauncher:
    use_pdl = sm120_consumer_pdl_enabled(
        ordinal,
        env_var="B12X_ROUTE_TOPK_PDL",
        default=sm120_decode_pdl_default(ordinal),
    )
    warps_per_cta = 1 if int(num_tokens) <= 64 else 4
    kernel = _RouteTopKCuteKernel(
        num_experts=num_experts,
        top_k=top_k,
        renormalize=renormalize,
        has_correction_bias=has_correction_bias,
        has_image_bias=has_image_bias,
        has_valid_tokens=has_valid_tokens,
        warps_per_cta=warps_per_cta,
        use_pdl=use_pdl,
    )
    logits_cdtype = _cute_dtype(logits_dtype)
    key = (
        str(logits_dtype),
        int(num_experts),
        int(top_k),
        bool(renormalize),
        bool(has_correction_bias),
        bool(has_image_bias),
        bool(has_valid_tokens),
        int(warps_per_cta),
        bool(use_pdl),
    )
    with torch.cuda.device(ordinal):
        compiled = b12x_compile(
            kernel,
            make_ptr(logits_cdtype, 16, cute.AddressSpace.gmem, assumed_align=2),
            make_ptr(cutlass.Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(cutlass.Int32, 16, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(cutlass.Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(cutlass.Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(cutlass.Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(cutlass.Uint8, 16, cute.AddressSpace.gmem, assumed_align=1),
            make_ptr(cutlass.Int32, 16, cute.AddressSpace.gmem, assumed_align=4),
            Int64(num_experts),
            Int64(top_k),
            Int64(top_k),
            Int64(top_k),
            Int64(1),
            Int64(1),
            Int64(1),
            Float32(1.0),
            Int32(max(1, int(num_tokens))),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key("moe.route_topk_cute", 2, key),
        )
    return CuteRouteTopKLauncher(
        compiled=compiled,
        logits_dtype=logits_dtype,
        num_experts=int(num_experts),
        top_k=int(top_k),
        warps_per_cta=warps_per_cta,
        use_pdl=use_pdl,
    )
