"""Fused tensor-parallel MoE for SM12x.

The canonical API keeps checkpoint encoding, prepared representation, and
activation precision independent:

    import torch
    from b12x.moe import fused_moe

    source = fused_moe.PackedSource(
        format=fused_moe.PackedSourceFormat.MXFP4_E8M0_K32,
        w13_layout=fused_moe.W13Layout.W31,
    )
    activation = fused_moe.ActivationSpec(
        mode=fused_moe.ActivationMode.A8,
        nonlinearity="silu",
        io_dtype=torch.bfloat16,
    )
    geometry = fused_moe.MoEGeometry(
        num_experts=128,
        hidden_size=4096,
        intermediate_size=14336,
    )
    weight_plan = fused_moe.plan_weights(
        source=source,
        activation=activation,
        geometry=geometry,
    )
    experts = fused_moe.prepare_weights(plan=weight_plan, weights=weights)
    declaration = fused_moe.plan_execution(
        experts=experts,
        capacity=fused_moe.ExecutionCapacity(max_tokens=4096, top_k=8),
    )
    request = declaration.request(
        name="layer.moe",
        prepare_calls={count: make_call for count in declaration.token_counts},
    )
    result = session.prepare((request,))
    binding = fused_moe.bind(
        declaration,
        scratch=scratch,
        a=x,
        experts=experts,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
    )
    output = fused_moe.run(binding=binding)

Primary capacity preparation is declarative. Runtime binding requires the
session-prepared ``Plan``; route and FC2 work are materialized as part of
that prepared plan rather than public alternate launch paths.

Tensor-based callers may also use ``plan_weights(quant_modes=...)``,
``prepare_weights`` with tensor arguments, and ``plan(Caps(...))``. These
scratch plans use the validated heuristic configuration without autotuning;
warm their bindings before CUDA graph capture.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..._lib.meta import OpMeta, Provenance, install_lazy_api

META = OpMeta(
    name="fused_moe",
    group="moe",
    api_style="planned",
    entry_points=(
        "Caps",
        "plan",
        "TrellisExtent",
        "TrellisSource",
        "TrellisStaging",
        "ActivationMode",
        "ActivationSpec",
        "Binding",
        "RouteBinding",
        "SparseBinding",
        "RouteTopKInvocation",
        "FC2Invocation",
        "Nvfp4DecodeTcDirectPoolInvocation",
        "Nvfp4PrefillDirectPoolInvocation",
        "ExecutionCapacity",
        "MoEGeometry",
        "MoeDecodeConfig",
        "MoeDecodeQuery",
        "MoeNvfp4DecodeTcDirectPoolQuery",
        "MoeNvfp4PrefillDirectPoolQuery",
        "PackedSource",
        "PackedSourceFormat",
        "PackedWeights",
        "Mxfp4CsfWeights",
        "CsfBlockPlanes",
        "Nvfp4CsfWeights",
        "IQ2XSWeights",
        "BlockQuantWeights",
        "PreparedExperts",
        "PreparedWeightFormat",
        "RoutingSpec",
        "ScaleEncoding",
        "ScaleFactors",
        "TrellisConfig",
        "TrellisWeights",
        "W13Layout",
        "WeightEncoding",
        "WeightPacking",
        "WeightPlan",
        "WeightPlanConstraints",
        "WeightSource",
        "bind",
        "bind_route",
        "bind_sparse",
        "clear_caches",
        "expand_scales",
        "uses_expanded_nvfp4_scales",
        "is_supported",
        "nvfp4_decode_tc_direct_pool_supported",
        "nvfp4_prefill_direct_pool_supported",
        "plan_execution",
        "plan_scale_expansion",
        "plan_route_topk",
        "plan_fc2",
        "plan_nvfp4_decode_tc_direct_pool",
        "plan_nvfp4_prefill_direct_pool",
        "plan_weights",
        "prepare_weights",
        "route_topk",
        "route",
        "run_fc2",
        "run_nvfp4_decode_tc_direct_pool",
        "run_nvfp4_prefill_direct_pool_prepare",
        "run_nvfp4_prefill_direct_pool_wave",
        "run_sparse",
        "run",
        "B12XFP4ExpertWeights",
        "is_w13_normalized",
        "materialize_scale_templates",
        "prepared_moe_a4_prequant_out",
        "prepared_moe_a4_quant_out",
        "prepared_moe_mxfp8_live_out",
        "prepared_moe_mxfp8_out",
        "prepared_moe_out",
        "prepared_moe_prequant_out",
        "prepared_nvfp4_decode_tc_direct_pool",
        "prepared_nvfp4_prefill_direct_pool_prepare",
        "prepared_nvfp4_prefill_direct_pool_wave",
        "prepared_routed_moe_out",
        "release_scale_templates",
        "release_weight_views",
        "scale_buffers",
        "supports_prequant_a4",
        "supports_prequant_mxfp8",
        "supports_route_output",
        "token_outer_clear",
        "token_outer_pack",
        "token_outer_tasks",
        "w4a8_rp_shape",
        "w4a8_sfb_shape",
    ),
    dtypes=("bf16", "fp16"),
    recipes=(
        "nvfp4",
        "w4a8_mx",
        "w4a8_nvfp4",
        "w6a8_mx",
        "w8a8_mx",
        "w4a16",
        "b12x_trellis",
        # TrellisMX is a weight source format (source_format="trellismx") on
        # the w4a8_mx recipe, not another operator; its preparation entry point
        # is ``fused_moe.trellismx.prepare_trellismx_experts``.
        "trellismx",
    ),
    requires=("triton",),
    provenance=Provenance(
        repo="https://github.com/lukealonso/b12x",
        commit="6627d342",
        paths=("b12x/integration/tp_moe.py", "b12x/moe/"),
    ),
    test_path="tests/experimental/b12x/moe/test_fused_moe.py",
    since="0.7.0",
)

if TYPE_CHECKING:  # static analysis only; runtime resolution is lazy
    from .api import (  # noqa: F401
        Caps,
        plan,
        TrellisExtent,
        TrellisSource,
        TrellisStaging,
        ActivationMode,
        ActivationSpec,
        Binding,
        RouteBinding,
        SparseBinding,
        RouteTopKInvocation,
        FC2Invocation,
        Nvfp4DecodeTcDirectPoolInvocation,
        Nvfp4PrefillDirectPoolInvocation,
        ExecutionCapacity,
        MoEGeometry,
        MoeDecodeConfig,
        MoeDecodeQuery,
        MoeNvfp4DecodeTcDirectPoolQuery,
        MoeNvfp4PrefillDirectPoolQuery,
        PackedSource,
        PackedSourceFormat,
        PackedWeights,
        CsfBlockPlanes,
        Nvfp4CsfWeights,
        Mxfp4CsfWeights,
        IQ2XSWeights,
        BlockQuantWeights,
        PreparedExperts,
        PreparedWeightFormat,
        RoutingSpec,
        ScaleEncoding,
        ScaleFactors,
        TrellisConfig,
        TrellisWeights,
        W13Layout,
        WeightEncoding,
        WeightPacking,
        WeightPlan,
        WeightPlanConstraints,
        WeightSource,
        bind,
        bind_route,
        bind_sparse,
        clear_caches,
        expand_scales,
        uses_expanded_nvfp4_scales,
        is_supported,
        nvfp4_decode_tc_direct_pool_supported,
        nvfp4_prefill_direct_pool_supported,
        plan_execution,
        plan_scale_expansion,
        plan_route_topk,
        plan_fc2,
        plan_nvfp4_decode_tc_direct_pool,
        plan_nvfp4_prefill_direct_pool,
        plan_weights,
        prepare_weights,
        route_topk,
        route,
        run_fc2,
        run_nvfp4_decode_tc_direct_pool,
        run_nvfp4_prefill_direct_pool_prepare,
        run_nvfp4_prefill_direct_pool_wave,
        run_sparse,
        run,
        prepared_nvfp4_decode_tc_direct_pool,
        prepared_nvfp4_prefill_direct_pool_prepare,
        prepared_nvfp4_prefill_direct_pool_wave,
    )

install_lazy_api(globals(), META)
