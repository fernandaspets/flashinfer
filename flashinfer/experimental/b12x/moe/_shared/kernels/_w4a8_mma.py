# Copyright (c) 2026 by the b12x authors.
# Licensed under the Apache License, Version 2.0.

"""Fused 4-MMA SM120 QMMA helpers dedicated to W4A8 Phase 1 & Phase 2 kernels.

Kept isolated from ``b12x._lib.intrinsics.mma`` so unrelated GEMM/decode kernels
do not see a source-dependency hash change when W4A8 prefill intrinsics evolve.
"""

from typing import Tuple

from cutlass import Float32, Int32, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op


@dsl_user_op
def w4a8_warp_sched_fence(*, loc=None, ip=None) -> None:
    """Emit a PTX-level ``bar.warp.sync 0xffffffff;`` scheduling barrier.

    All 32 warp lanes are already converged at ``ldmatrix.sync.aligned`` /
    ``mma.sync.aligned`` boundaries. This barrier prevents ptxas's latency-hiding
    scheduler from hoisting later M-blocks' ``LDSM`` loads across earlier QMMAs,
    breaking R->R MOV accumulator quad-fragmentation thrash.
    """
    llvm.inline_asm(
        None,
        [],
        "bar.warp.sync 0xffffffff;",
        "",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


def _mxfp8_mma_4x_m16n8k32_f32_e2m1_impl(
    d_vals: Tuple[Float32, ...],
    a0: Uint32,
    a1: Uint32,
    a2: Uint32,
    a3: Uint32,
    b_pairs: Tuple[Tuple[Uint32, Uint32], ...],
    sfa: Uint32,
    sfb_vals: Tuple[Uint32, ...],
    bid_a: int,
    tid_a: int,
    bid_b: int,
    tid_b: int,
    side_effects: bool = True,
    *,
    loc=None,
    ip=None,
) -> Tuple[Float32, ...]:
    """Emit four back-to-back SM120 block-scaled QMMAs sharing (a0..a3, sfa).

    Operand layout inside a single ``llvm.inline_asm`` block:
      - ``$0..$15``:  16 FP32 accumulator outputs (4 groups of 4), tied via
        constraints ``0..15`` to the corresponding input accumulators.
      - ``$16..$19``: shared E4M3 activation fragment ``(a0, a1, a2, a3)``.
      - ``$20..$27``: four E2M1 weight fragment pairs ``(b_i0, b_i1)``.
      - ``$28``:      shared UE8M0 activation scale word ``sfa``.
      - ``$29..$32``: four UE8M0 weight scale words ``sfb0..sfb3``.
    """
    ba = int(bid_a)
    ta = int(tid_a)
    bb = int(bid_b)
    tb = int(tid_b)
    asm = f"""
        mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0
        {{$0, $1, $2, $3}},
        {{$16, $17, $18, $19}},
        {{$20, $21}},
        {{$0, $1, $2, $3}},
        {{$28}}, {{{ba}, {ta}}},
        {{$29}}, {{{bb}, {tb}}};
        mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0
        {{$4, $5, $6, $7}},
        {{$16, $17, $18, $19}},
        {{$22, $23}},
        {{$4, $5, $6, $7}},
        {{$28}}, {{{ba}, {ta}}},
        {{$30}}, {{{bb}, {tb}}};
        mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0
        {{$8, $9, $10, $11}},
        {{$16, $17, $18, $19}},
        {{$24, $25}},
        {{$8, $9, $10, $11}},
        {{$28}}, {{{ba}, {ta}}},
        {{$31}}, {{{bb}, {tb}}};
        mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0
        {{$12, $13, $14, $15}},
        {{$16, $17, $18, $19}},
        {{$26, $27}},
        {{$12, $13, $14, $15}},
        {{$28}}, {{{ba}, {ta}}},
        {{$32}}, {{{bb}, {tb}}};
        """
    constraints = (
        "=f,=f,=f,=f,=f,=f,=f,=f,=f,=f,=f,=f,=f,=f,=f,=f,"
        "r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,"
        "0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15"
    )
    operands = [
        Uint32(v).ir_value(loc=loc, ip=ip)
        for v in (
            a0,
            a1,
            a2,
            a3,
            b_pairs[0][0],
            b_pairs[0][1],
            b_pairs[1][0],
            b_pairs[1][1],
            b_pairs[2][0],
            b_pairs[2][1],
            b_pairs[3][0],
            b_pairs[3][1],
            sfa,
            sfb_vals[0],
            sfb_vals[1],
            sfb_vals[2],
            sfb_vals[3],
        )
    ] + [Float32(v).ir_value(loc=loc, ip=ip) for v in d_vals]
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32()] * 16),
        operands,
        asm,
        constraints,
        has_side_effects=bool(side_effects),
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Float32(llvm.extractvalue(T.f32(), result, [i], loc=loc, ip=ip))
        for i in range(16)
    )


@dsl_user_op
def mxfp8_mma_m16n16k32_gate_up_e2m1(
    g00: Float32,
    g01: Float32,
    g02: Float32,
    g03: Float32,
    u00: Float32,
    u01: Float32,
    u02: Float32,
    u03: Float32,
    g10: Float32,
    g11: Float32,
    g12: Float32,
    g13: Float32,
    u10: Float32,
    u11: Float32,
    u12: Float32,
    u13: Float32,
    a0: Uint32,
    a1: Uint32,
    a2: Uint32,
    a3: Uint32,
    gb00: Uint32,
    gb01: Uint32,
    ub00: Uint32,
    ub01: Uint32,
    gb10: Uint32,
    gb11: Uint32,
    ub10: Uint32,
    ub11: Uint32,
    sfa: Uint32,
    gsfb0: Uint32,
    usfb0: Uint32,
    gsfb1: Uint32,
    usfb1: Uint32,
    bid_a: int = 0,
    tid_a: int = 0,
    bid_b: int = 0,
    tid_b: int = 0,
    side_effects: bool = True,
    *,
    loc=None,
    ip=None,
) -> Tuple[Float32, ...]:
    """Fused 4-MMA SM120 QMMA for gated FC1 (gate[0], up[0], gate[1], up[1])."""
    return _mxfp8_mma_4x_m16n8k32_f32_e2m1_impl(
        (
            g00,
            g01,
            g02,
            g03,
            u00,
            u01,
            u02,
            u03,
            g10,
            g11,
            g12,
            g13,
            u10,
            u11,
            u12,
            u13,
        ),
        a0,
        a1,
        a2,
        a3,
        ((gb00, gb01), (ub00, ub01), (gb10, gb11), (ub10, ub11)),
        sfa,
        (gsfb0, usfb0, gsfb1, usfb1),
        bid_a,
        tid_a,
        bid_b,
        tid_b,
        side_effects=side_effects,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def mxfp8_mma_m16n32k32_e2m1(
    d00: Float32,
    d01: Float32,
    d02: Float32,
    d03: Float32,
    d10: Float32,
    d11: Float32,
    d12: Float32,
    d13: Float32,
    d20: Float32,
    d21: Float32,
    d22: Float32,
    d23: Float32,
    d30: Float32,
    d31: Float32,
    d32: Float32,
    d33: Float32,
    a0: Uint32,
    a1: Uint32,
    a2: Uint32,
    a3: Uint32,
    b00: Uint32,
    b01: Uint32,
    b10: Uint32,
    b11: Uint32,
    b20: Uint32,
    b21: Uint32,
    b30: Uint32,
    b31: Uint32,
    sfa: Uint32,
    sfb0: Uint32,
    sfb1: Uint32,
    sfb2: Uint32,
    sfb3: Uint32,
    bid_a: int = 0,
    tid_a: int = 0,
    bid_b: int = 0,
    tid_b: int = 0,
    side_effects: bool = True,
    *,
    loc=None,
    ip=None,
) -> Tuple[Float32, ...]:
    """Fused 4-MMA SM120 QMMA for FC2 ``m16n32k32`` (nt = 0, 1, 2, 3)."""
    return _mxfp8_mma_4x_m16n8k32_f32_e2m1_impl(
        (
            d00,
            d01,
            d02,
            d03,
            d10,
            d11,
            d12,
            d13,
            d20,
            d21,
            d22,
            d23,
            d30,
            d31,
            d32,
            d33,
        ),
        a0,
        a1,
        a2,
        a3,
        ((b00, b01), (b10, b11), (b20, b21), (b30, b31)),
        sfa,
        (sfb0, sfb1, sfb2, sfb3),
        bid_a,
        tid_a,
        bid_b,
        tid_b,
        side_effects=side_effects,
        loc=loc,
        ip=ip,
    )


def _mxfp8_mma_4x_m16n8k32_with_ldsm_impl(
    d_vals: Tuple[Float32, ...],
    a0: Uint32,
    a1: Uint32,
    a2: Uint32,
    a3: Uint32,
    b_pairs: Tuple[Tuple[Uint32, Uint32], ...],
    sfa: Uint32,
    sfb_vals: Tuple[Uint32, ...],
    next_a_smem: Int32,
    bid_a: int,
    tid_a: int,
    bid_b: int,
    tid_b: int,
    *,
    loc=None,
    ip=None,
) -> Tuple[object, ...]:
    """Emit next-M-block ``ldmatrix.m8n8.x4`` fused inside four back-to-back SM120 QMMAs.

    Operand layout inside a single ``has_side_effects=True`` ``llvm.inline_asm`` block:
      - ``$0..$15``:  16 FP32 accumulator outputs (4 quads), tied via ``0..15``.
      - ``$16..$19``: 4 Uint32 early-clobber outputs ``(na0, na1, na2, na3)`` for
        the next M-block's E4M3 activation fragment loaded via ``ldmatrix``.
      - ``$20..$23``: current E4M3 activation fragment ``(a0, a1, a2, a3)``.
      - ``$24..$31``: four E2M1 weight fragment pairs ``(b_i0, b_i1)``.
      - ``$32``:      shared UE8M0 activation scale word ``sfa``.
      - ``$33..$36``: four UE8M0 weight scale words ``sfb0..sfb3``.
      - ``$37``:      shared-memory byte address ``next_a_smem`` for next M-block.
    """
    ba = int(bid_a)
    ta = int(tid_a)
    bb = int(bid_b)
    tb = int(tid_b)
    asm = f"""
        ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{$16, $17, $18, $19}}, [$37];
        mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0
        {{$0, $1, $2, $3}},
        {{$20, $21, $22, $23}},
        {{$24, $25}},
        {{$0, $1, $2, $3}},
        {{$32}}, {{{ba}, {ta}}},
        {{$33}}, {{{bb}, {tb}}};
        mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0
        {{$4, $5, $6, $7}},
        {{$20, $21, $22, $23}},
        {{$26, $27}},
        {{$4, $5, $6, $7}},
        {{$32}}, {{{ba}, {ta}}},
        {{$34}}, {{{bb}, {tb}}};
        mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0
        {{$8, $9, $10, $11}},
        {{$20, $21, $22, $23}},
        {{$28, $29}},
        {{$8, $9, $10, $11}},
        {{$32}}, {{{ba}, {ta}}},
        {{$35}}, {{{bb}, {tb}}};
        mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0
        {{$12, $13, $14, $15}},
        {{$20, $21, $22, $23}},
        {{$30, $31}},
        {{$12, $13, $14, $15}},
        {{$32}}, {{{ba}, {ta}}},
        {{$36}}, {{{bb}, {tb}}};
        """
    constraints = (
        "=f,=f,=f,=f,=f,=f,=f,=f,=f,=f,=f,=f,=f,=f,=f,=f,"
        "=&r,=&r,=&r,=&r,"
        "r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,"
        "0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15"
    )
    operands = (
        [
            Uint32(v).ir_value(loc=loc, ip=ip)
            for v in (
                a0,
                a1,
                a2,
                a3,
                b_pairs[0][0],
                b_pairs[0][1],
                b_pairs[1][0],
                b_pairs[1][1],
                b_pairs[2][0],
                b_pairs[2][1],
                b_pairs[3][0],
                b_pairs[3][1],
                sfa,
                sfb_vals[0],
                sfb_vals[1],
                sfb_vals[2],
                sfb_vals[3],
            )
        ]
        + [Int32(next_a_smem).ir_value(loc=loc, ip=ip)]
        + [Float32(v).ir_value(loc=loc, ip=ip) for v in d_vals]
    )
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32()] * 16 + [T.i32()] * 4),
        operands,
        asm,
        constraints,
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Float32(llvm.extractvalue(T.f32(), result, [i], loc=loc, ip=ip))
        for i in range(16)
    ) + tuple(
        Uint32(llvm.extractvalue(T.i32(), result, [i], loc=loc, ip=ip))
        for i in range(16, 20)
    )


@dsl_user_op
def mxfp8_mma_m16n32k32_e2m1_with_ldsm(
    d00: Float32,
    d01: Float32,
    d02: Float32,
    d03: Float32,
    d10: Float32,
    d11: Float32,
    d12: Float32,
    d13: Float32,
    d20: Float32,
    d21: Float32,
    d22: Float32,
    d23: Float32,
    d30: Float32,
    d31: Float32,
    d32: Float32,
    d33: Float32,
    a0: Uint32,
    a1: Uint32,
    a2: Uint32,
    a3: Uint32,
    b00: Uint32,
    b01: Uint32,
    b10: Uint32,
    b11: Uint32,
    b20: Uint32,
    b21: Uint32,
    b30: Uint32,
    b31: Uint32,
    sfa: Uint32,
    sfb0: Uint32,
    sfb1: Uint32,
    sfb2: Uint32,
    sfb3: Uint32,
    next_a_smem: Int32,
    bid_a: int = 0,
    tid_a: int = 0,
    bid_b: int = 0,
    tid_b: int = 0,
    *,
    loc=None,
    ip=None,
) -> Tuple[object, ...]:
    """Fused LDSM(blk+1) + 4-MMA SM120 QMMA for FC2 ``m16n32k32``."""
    return _mxfp8_mma_4x_m16n8k32_with_ldsm_impl(
        (
            d00,
            d01,
            d02,
            d03,
            d10,
            d11,
            d12,
            d13,
            d20,
            d21,
            d22,
            d23,
            d30,
            d31,
            d32,
            d33,
        ),
        a0,
        a1,
        a2,
        a3,
        ((b00, b01), (b10, b11), (b20, b21), (b30, b31)),
        sfa,
        (sfb0, sfb1, sfb2, sfb3),
        next_a_smem,
        bid_a,
        tid_a,
        bid_b,
        tid_b,
        loc=loc,
        ip=ip,
    )


__all__ = [
    "mxfp8_mma_m16n16k32_gate_up_e2m1",
    "mxfp8_mma_m16n32k32_e2m1",
    "mxfp8_mma_m16n32k32_e2m1_with_ldsm",
    "w4a8_warp_sched_fence",
]
