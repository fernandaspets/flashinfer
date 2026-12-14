"""Single-GPU SM120 verification for Wave 31.5 clean-port Norm/mHC & Hyperconnection."""

from __future__ import annotations

import pytest
import torch

from benchmarks.experimental.b12x.common import require_sm120
from b12x.norm import hyperconnection, mhc
from b12x.norm.mhc import _ops as mhc_ops
from b12x.norm.mhc import _split_lagged as split_lagged
from b12x.preparation import PreparationSession, PreparedCall
from b12x.testing.mhc import make_inputs, post_reference, pre_reference
from ._mhc import bind, prepare
from .test_mhc_lagged import _lagged_reference

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="SM120 CUDA GPU required for Wave 31.5 norm/mHC parity tests",
)


def test_mhc_tf32_gram_proj_and_inplace_and_mxfp8_finalize():
    device = require_sm120()
    rows, hidden = 128, 5120
    residual, x, fn, scale, bias = make_inputs(
        tokens=rows, hidden_size=hidden, seed=4242, device=device
    )
    incoming = (
        torch.tensor([0.5, -0.25, 0.75, -0.125], device=device)
        .expand(rows, -1)
        .contiguous()
    )
    norm = torch.linspace(0.7, 1.3, hidden, device=device).bfloat16()
    options = dict(
        pre_mix=incoming,
        norm_weight=norm,
        norm_eps=1e-20,
        rms_eps=1e-20,
        hc_eps=1e-6,
        sinkhorn_iters=20,
    )
    _, prev_post, prev_comb = pre_reference(
        residual, fn, scale, bias, rms_eps=1e-20, hc_eps=1e-6, sinkhorn_iters=20
    )
    assert mhc.mhc_posty_early_pdl_enabled() is True
    assert mhc.mhc_ro_k_steps(hidden) == 2

    # 1. tf32_gram_proj prefill backend for post_pre (out-of-place vs reference).
    from b12x.norm.mhc._tuning import _gram_proj_config
    from b12x.preparation import FrozenMapping

    with PreparationSession(device=device, autotune=False) as session:
        args = (
            x,
            residual,
            prev_post.contiguous(),
            prev_comb.contiguous(),
            fn,
            scale,
            bias,
        )
        caps = mhc.Caps(
            device=device,
            max_tokens=rows,
            hidden_size=hidden,
            dtype=residual.dtype,
        )
        gp_decl = mhc.plan(
            caps,
            invocation=FrozenMapping(
                {
                    "operation": "post_pre",
                    "has_norm_weight": True,
                    "norm_weight_dtype": "bfloat16",
                    "lagged_mix": True,
                    "sinkhorn_iters": 20,
                    "rms_eps": 1e-20,
                    "hc_eps": 1e-6,
                    "norm_eps": 1e-20,
                    "output_mode": "provided",
                }
            ),
            override=_gram_proj_config(32, 1),
        )
        plan_gp = prepare(session, "post_pre", args, options, plan=gp_decl)
        assert mhc.supports_inplace_post_pre(plan_gp.prepared.state) is True
        pre_out = torch.empty_like(incoming)
        binding = bind(plan_gp, pre_out=pre_out)
        actual = mhc.run_post_pre(*args, binding=binding, **options)
        torch.cuda.synchronize(device)

        exp_res = post_reference(x, residual, prev_post, prev_comb)
        exp_post, exp_comb, exp_y, exp_pre = _lagged_reference(
            actual[0], fn, scale, bias, incoming, norm
        )
        torch.testing.assert_close(actual[0], exp_res, rtol=0, atol=8e-3)
        torch.testing.assert_close(actual[1], exp_post, rtol=2e-5, atol=4e-5)
        torch.testing.assert_close(actual[2], exp_comb, rtol=2e-5, atol=4e-5)
        torch.testing.assert_close(actual[3], exp_y, rtol=0, atol=8e-3)
        torch.testing.assert_close(pre_out, exp_pre, rtol=2e-5, atol=4e-5)

        # 2. In-place post_pre_lagged_inplace custom op (mutates residual in-place).
        res_ip = residual.clone()
        pre_ip = torch.empty_like(incoming)
        y_ip = torch.empty_like(binding.y)
        post_ip = torch.empty_like(binding.post_buffer)
        comb_ip = torch.empty_like(binding.comb_buffer)
        partials_ip = torch.empty_like(binding.partials)
        mhc_ops.post_pre_lagged_inplace(
            x,
            res_ip,
            prev_post.contiguous(),
            prev_comb.contiguous(),
            fn,
            scale,
            bias,
            None,
            incoming,
            norm,
            partials_ip,
            y_ip,
            post_ip,
            comb_ip,
            pre_ip,
            plan_gp.handle,
            rows,
            1e-20,
            1e-6,
            20,
            1e-20,
        )
        torch.cuda.synchronize(device)
        torch.testing.assert_close(res_ip, exp_res, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(y_ip[:rows], exp_y, atol=3e-2, rtol=3e-2)
        torch.testing.assert_close(pre_ip, exp_pre, atol=2e-2, rtol=2e-2)

    # 3. Fused tf32_fused finalize with direct MXFP8 output (post_pre_lagged_inplace_mxfp8).
    from b12x.norm.mhc._tuning import _fused_config

    with PreparationSession(device=device, autotune=False) as session:
        args = (
            x,
            residual,
            prev_post.contiguous(),
            prev_comb.contiguous(),
            fn,
            scale,
            bias,
        )
        fused_decl = mhc.plan(
            caps,
            invocation=FrozenMapping(
                {
                    "operation": "post_pre",
                    "has_norm_weight": True,
                    "norm_weight_dtype": "bfloat16",
                    "lagged_mix": True,
                    "sinkhorn_iters": 20,
                    "rms_eps": 1e-20,
                    "hc_eps": 1e-6,
                    "norm_eps": 1e-20,
                    "output_mode": "provided",
                }
            ),
            override=_fused_config(gp_decl.query, 32, 8),
        )
        plan_fused = prepare(session, "post_pre", args, options, plan=fused_decl)
        assert mhc.supports_inplace_post_pre(plan_fused.prepared.state) is True
        assert mhc.supports_fused_finalize_mxfp8(plan_fused.prepared.state) is True
        pre_mx = torch.empty_like(incoming)
        binding_f = bind(plan_fused, pre_out=pre_mx)
        res_mx = residual.clone()
        fp8_vals = torch.empty((rows, hidden), dtype=torch.float8_e4m3fn, device=device)
        scale_mma_bytes = ((rows + 127) // 128) * (((hidden // 32) + 3) // 4) * 512
        fp8_scale_mma = torch.empty(
            (scale_mma_bytes,), dtype=torch.uint8, device=device
        )
        mhc_ops.post_pre_lagged_inplace_mxfp8(
            x,
            res_mx,
            prev_post.contiguous(),
            prev_comb.contiguous(),
            fn,
            scale,
            bias,
            None,
            incoming,
            norm,
            binding_f.partials,
            binding_f.y,
            binding_f.post_buffer,
            binding_f.comb_buffer,
            pre_mx,
            fp8_vals,
            fp8_scale_mma,
            True,
            1e-4,
            plan_fused.handle,
            rows,
            1e-20,
            1e-6,
            20,
            1e-20,
        )
        torch.cuda.synchronize(device)
        torch.testing.assert_close(res_mx, exp_res, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(binding_f.y[:rows], exp_y, atol=3e-2, rtol=3e-2)
        assert torch.isfinite(fp8_vals.float()).all()


def test_mhc_split_lagged_preserves_fused_m18_and_cluster_ar_pdl():
    device = require_sm120()
    # Verify commit 4095e8ff9 features are preserved alongside Wave 31.5 ro_k_steps=2 & posty_early_pdl.
    assert split_lagged.MHC_SPLIT_LAGGED_SUPPORTS_FUSED_M18 is True
    assert split_lagged.CLUSTER_AR_MHC_MAX_TOKENS == 4096
    assert hasattr(split_lagged, "ReadOnlyFnFusedM18")
    assert hasattr(split_lagged, "ClusterMhcAllReducePostYNorm")

    # Compile and verify ClusterMhcPostYNorm with emit_mxfp8_dense=True & early_pdl=True.
    hidden = 5120
    ordinal = device.index or 0
    kernel = split_lagged.compile_cluster_post_y_norm(
        ordinal,
        hidden,
        False,
        1e-20,
        torch.bfloat16,
        emit_mxfp8_dense=True,
        emit_scale_rows=False,
        early_pdl=True,
    )
    assert kernel is not None

    # Verify ReadOnlyFnFusedM18 compiles cleanly at M=16 (with ro_k_steps=2).
    ro_kernel = split_lagged.compile_readonly_fn_sinkhorn(
        ordinal,
        hidden,
        1e-20,
        1e-6,
        20,
        max_tokens=16,
        ro_k_steps=2,
    )
    assert ro_kernel is not None


def test_hyperconnection_engram_mix_blocks4_and_fused_post_engram_and_combine_norm():
    device = require_sm120()
    assert hyperconnection.supports_engram_mix_blocks4() is True
    assert hyperconnection.supports_fused_post_engram_mix_blocks4() is True

    tokens, streams, hidden = 64, 4, 2048
    gen = torch.Generator(device=device).manual_seed(808)
    state = (
        torch.randn((tokens, streams * hidden), generator=gen, device=device) * 0.25
    ).to(torch.bfloat16)
    # 4 projected blocks splitting (streams + 1) * hidden = 5 * 2048 = 10240 -> 4 x 2560.
    total_kv = (streams + 1) * hidden
    block_out = total_kv // 4
    projected_kv = (
        torch.randn((tokens, total_kv), generator=gen, device=device) * 0.25
    ).to(torch.bfloat16)
    b0, b1, b2, b3 = [
        projected_kv[:, i * block_out : (i + 1) * block_out].contiguous()
        for i in range(4)
    ]
    norm_weights = (
        torch.randn((streams * hidden,), generator=gen, device=device) * 0.25 + 1.0
    ).float()
    mask = (torch.arange(tokens, device=device) % 3) != 0

    # 1. Native CuTe engram_mix_blocks4 (with and without token_mask) vs reference.
    ref_unmasked = hyperconnection.reference.engram_mix_blocks4(
        state, b0, b1, b2, b3, norm_weights, streams=streams, eps=1e-6, token_mask=None
    )
    out_unmasked = hyperconnection.engram_mix_blocks4(
        state, b0, b1, b2, b3, norm_weights, eps=1e-6, streams=streams
    )
    torch.cuda.synchronize(device)
    torch.testing.assert_close(out_unmasked, ref_unmasked, atol=2e-2, rtol=2e-2)

    ref_masked = hyperconnection.reference.engram_mix_blocks4(
        state, b0, b1, b2, b3, norm_weights, streams=streams, eps=1e-6, token_mask=mask
    )
    out_masked = torch.empty_like(state)
    hyperconnection.run_engram_mix_blocks4(
        state,
        b0,
        b1,
        b2,
        b3,
        norm_weights,
        eps=1e-6,
        out=out_masked,
        token_mask=mask,
        streams=streams,
    )
    torch.cuda.synchronize(device)
    torch.testing.assert_close(out_masked, ref_masked, atol=2e-2, rtol=2e-2)

    # 2. Prefill-only fused_post_engram_mix_blocks4 (both out-of-place and in-place output is prev_res).
    x = (torch.randn((tokens, hidden), generator=gen, device=device) * 0.25).to(
        torch.bfloat16
    )
    prev_res = state.view(tokens, streams, hidden).contiguous()
    prev_post = torch.softmax(
        torch.randn((tokens, streams), generator=gen, device=device), dim=-1
    ).float()
    prev_comb = torch.softmax(
        torch.randn((tokens, streams, streams), generator=gen, device=device), dim=-1
    ).float()

    post_ref = post_reference(x, prev_res, prev_post, prev_comb)
    fused_ref = hyperconnection.reference.engram_mix_blocks4(
        post_ref.view(tokens, streams * hidden),
        b0,
        b1,
        b2,
        b3,
        norm_weights,
        streams=streams,
        eps=1e-6,
        token_mask=mask,
    ).view(tokens, streams, hidden)

    invoke_fused = hyperconnection.prepare_fused_post_engram_mix_blocks4(
        hidden_size=hidden,
        has_mask=True,
        device=device,
        eps=1e-6,
        streams=streams,
    )
    out_fused = torch.empty_like(prev_res)
    invoke_fused(
        x,
        prev_res,
        prev_post,
        prev_comb,
        b0,
        b1,
        b2,
        b3,
        norm_weights,
        mask,
        out_fused,
    )
    torch.cuda.synchronize(device)
    torch.testing.assert_close(out_fused, fused_ref, atol=3e-2, rtol=3e-2)

    # In-place output is prev_res!
    res_inplace = prev_res.clone()
    hyperconnection.fused_post_engram_mix_blocks4(
        x,
        res_inplace,
        prev_post,
        prev_comb,
        b0,
        b1,
        b2,
        b3,
        norm_weights,
        mask,
        res_inplace,
        eps=1e-6,
        streams=streams,
        hidden_size=hidden,
    )
    torch.cuda.synchronize(device)
    torch.testing.assert_close(res_inplace, fused_ref, atol=3e-2, rtol=3e-2)

    # 3. _Fused4StreamPackedCombineNorm for both H=2048 and preserved #215 H=2560!
    for h_size in (2048, 2560):
        st_cn = (
            torch.randn((tokens, streams * h_size), generator=gen, device=device) * 0.25
        ).to(torch.bfloat16)
        blk_out = (
            torch.randn((tokens, h_size), generator=gen, device=device) * 0.25
        ).to(torch.bfloat16)
        inj = (torch.randn((tokens, streams), generator=gen, device=device) * 0.25).to(
            torch.bfloat16
        )
        nw = (torch.randn((streams * h_size,), generator=gen, device=device) * 0.1).to(
            torch.bfloat16
        )
        plan_cn = hyperconnection.plan(
            hyperconnection.Caps(
                device=device, max_tokens=tokens, streams=streams, hidden_size=h_size
            ),
            invocation={"operation": "combine_norm", "zero_centered": True},
        )
        with PreparationSession(device=device, autotune=False) as session:
            session.prepare(
                (
                    plan_cn.request(
                        name=f"cn-{h_size}",
                        prepare_call=lambda st: PreparedCall(
                            run=lambda: hyperconnection.run_combine_norm(
                                st_cn,
                                blk_out,
                                inj,
                                nw,
                                eps=1e-6,
                                plan=plan_cn,
                                zero_centered=True,
                            )
                        ),
                    ),
                )
            )
            comb, norm_out = hyperconnection.run_combine_norm(
                st_cn,
                blk_out,
                inj,
                nw,
                eps=1e-6,
                plan=plan_cn,
                zero_centered=True,
            )
            torch.cuda.synchronize(device)
            ref_comb, ref_norm = hyperconnection.reference.combine_norm(
                st_cn, blk_out, inj, nw, streams=streams, eps=1e-6
            )
            torch.testing.assert_close(comb, ref_comb, atol=2e-2, rtol=2e-2)
            torch.testing.assert_close(norm_out, ref_norm, atol=2e-2, rtol=2e-2)
