"""Supporting activation packing into the dense GEMM block-scaled layout."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen


@triton.jit
def _scale_offset(row, group, GROUPS: tl.constexpr):
    return (
        (row // 128 * triton.cdiv(GROUPS, 4) + group // 4) * 512
        + row % 32 * 16
        + row // 32 % 4 * 4
        + group % 4
    )


@triton.jit(do_not_specialize=["M"], do_not_specialize_on_alignment=["M"])
def _blockscaled_quantize_kernel(
    X,
    Q,
    S,
    AG,
    WG,
    ALPHA,
    M,
    INPUT_K: tl.constexpr,
    K: tl.constexpr,
    FP4: tl.constexpr,
    RECIPROCAL: tl.constexpr,
    GROUP: tl.constexpr,
    CHUNKS: tl.constexpr,
    SWIGLU: tl.constexpr = False,
    PAD_SCALE_ROWS: tl.constexpr = True,
    PDL: tl.constexpr = False,
    SWIGLU_LIMIT: tl.constexpr = None,
    ROUND_SILU: tl.constexpr = True,
):
    row = tl.program_id(0).to(tl.int64)
    group = tl.program_id(1) * CHUNKS + tl.arange(0, CHUNKS)
    k = group[:, None] * GROUP + tl.arange(0, GROUP)[None, :]
    if PDL:
        tl.extra.cuda.gdc_wait()
    if SWIGLU:
        gate = tl.load(X + row * (2 * INPUT_K) + k, (row < M) & (k < INPUT_K), 0).to(
            tl.float32
        )
        up = tl.load(
            X + row * (2 * INPUT_K) + INPUT_K + k, (row < M) & (k < INPUT_K), 0
        ).to(tl.float32)
        if SWIGLU_LIMIT is not None:
            gate = tl.minimum(gate, SWIGLU_LIMIT)
            up = tl.minimum(tl.maximum(up, -SWIGLU_LIMIT), SWIGLU_LIMIT)
        activated = gate * tl.div_rn(1.0, 1.0 + tl.exp(-gate))
        if ROUND_SILU:
            activated = activated.to(tl.bfloat16).to(tl.float32)
        x = (activated * up).to(tl.bfloat16).to(tl.float32)
    else:
        x = tl.load(X + row * INPUT_K + k, (row < M) & (k < INPUT_K), 0).to(tl.float32)
    amax = tl.max(tl.abs(x), 1)
    if FP4:
        if GROUP == 32:
            ratio = tl.where(amax > 0, amax / 6.0, 1.0)
            exponent = tl.minimum(tl.maximum(tl.ceil(tl.log2(ratio)), -127.0), 127.0)
            effective_scale = tl.exp2(exponent)
            sf_byte = (exponent + 127).to(tl.uint8)
        else:
            g = tl.load(AG)
            sf = (amax * (1.0 / 6.0) * g).to(tl.float8e4nv)
            scale = sf.to(tl.float32)
            effective_scale = scale * tl.div_rn(1.0, g)
            sf_byte = sf.to(tl.uint8, bitcast=True)
        inverse = tl.div_rn(1.0, effective_scale)
        inverse = tl.where(effective_scale == 0, 0.0, inverse)
        z = tl.minimum(tl.abs(x * inverse[:, None]), 6.0)
        # Round to nearest, ties to even E2M1 code.
        code = (z > 0.25).to(tl.uint8)
        code += (z >= 0.75).to(tl.uint8)
        code += (z > 1.25).to(tl.uint8)
        code += (z >= 1.75).to(tl.uint8)
        code += (z > 2.5).to(tl.uint8)
        code += (z >= 3.5).to(tl.uint8)
        code += (z > 5.0).to(tl.uint8)
        code |= tl.where((x < 0) & (code != 0), 8, 0).to(tl.uint8)
        pair = tl.reshape(code, (CHUNKS, GROUP // 2, 2))
        lo, hi = tl.split(pair)
        packed = lo | (hi << 4)
        byte = group[:, None] * (GROUP // 2) + tl.arange(0, GROUP // 2)[None, :]
        tl.store(Q + row * (K // 2) + byte, packed, (row < M) & (byte < K // 2))
        if (row == 0) & (tl.program_id(1) == 0):
            if GROUP == 32:
                tl.store(ALPHA, 1.0)
            else:
                weight_scale = tl.load(WG)
                if RECIPROCAL:
                    weight_scale = tl.div_rn(1.0, weight_scale)
                tl.store(ALPHA, tl.div_rn(weight_scale, g))
    else:
        max_bits = amax.to(tl.uint32, bitcast=True)
        biased_exp = (max_bits >> 23) & 0xFF
        mantissa = max_bits & 0x7FFFFF
        scale_exp = biased_exp.to(tl.int32) - 135 + (mantissa > 0x600000).to(tl.int32)
        scale_exp = tl.minimum(tl.maximum(scale_exp, -127), 127)
        scale_exp = tl.where(biased_exp == 0xFF, 127, scale_exp)
        scale_exp = tl.where(amax > 0.0, scale_exp, 0)
        sf_byte = (scale_exp + 127).to(tl.uint8)
        inv_scale_bits = tl.where(
            scale_exp == 127,
            max_bits * 0 + 0x00400000,
            (127 - scale_exp).to(tl.uint32) << 23,
        )
        inv_scale = inv_scale_bits.to(tl.float32, bitcast=True)
        values = (x * inv_scale[:, None]).to(tl.float8e4nv)
        tl.store(Q + row * K + k, values, (row < M) & (k < K))
        if (row == 0) & (tl.program_id(1) == 0):
            tl.store(ALPHA, 1.0)
    tl.store(S + _scale_offset(row, group, K // GROUP), sf_byte, group < K // GROUP)
    if PAD_SCALE_ROWS and row == 0:
        pad = (M // 128).to(tl.int64) * 128 + tl.arange(0, 128)
        tl.store(
            S + _scale_offset(pad[:, None], group[None, :], K // GROUP),
            0 if FP4 and GROUP == 16 else 127,
            (pad[:, None] >= M)
            & (pad[:, None] < ((M + 127) // 128) * 128)
            & (group[None, :] < K // GROUP),
        )
    if PDL:
        tl.extra.cuda.gdc_launch_dependents()


_quantize = _blockscaled_quantize_kernel


_COMPILED: dict[tuple, object] = {}


def launch(kernel, args, constants, grid, *, device, num_warps=4, num_stages=3):
    """Resolve by static geometry, then launch the exact compiled callable."""
    key = (
        kernel.__name__,
        device.index,
        tuple(
            arg.dtype if isinstance(arg, torch.Tensor) else type(arg) for arg in args
        ),
        tuple(constants.items()),
        num_warps,
        num_stages,
    )
    compiled = _COMPILED.get(key)
    all_args = (*args, *constants.values())
    if compiled is None:
        raise_if_kernel_resolution_frozen(
            "triton.compile", target=kernel, cache_key=key
        )
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "blockscaled kernel must be prewarmed before CUDA graph capture"
            )
        compiled = kernel[grid](
            *all_args,
            num_warps=num_warps,
            num_stages=num_stages,
            enable_fp_fusion=False,
        )
        if (
            compiled.metadata.global_scratch_size
            or compiled.metadata.profile_scratch_size
        ):
            raise RuntimeError(
                "blockscaled kernels require zero implicit Triton launch scratch"
            )
        _COMPILED[key] = compiled
    else:
        compiled[grid](*all_args)
