"""Public surface for :mod:`b12x.moe.fused_moe`."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import Any

import torch

from ..._lib.gating import default_is_supported
from ..._lib.scratch import scratch_tensor
from ...preparation.types import FrozenMapping, Plan, _CompositePlan, require_prepared
from . import META
from ._binding_ops import (
    clear_pre_phase2_events,
    materialize_scale_templates,
    pop_pre_phase2_event,
    pre_phase2_event_scope,
    prepared_moe_a4_prequant_out,
    prepared_moe_a4_quant_out,
    prepared_moe_mxfp8_live_out,
    prepared_moe_mxfp8_out,
    prepared_moe_out,
    prepared_moe_prequant_out,
    prepared_nvfp4_decode_tc_direct_pool,
    prepared_nvfp4_prefill_direct_pool_prepare,
    prepared_nvfp4_prefill_direct_pool_wave,
    prepared_routed_moe_out,
    register_pre_phase2_event,
    release_scale_templates,
    release_weight_views,
    resolve_scale_buffers,
    scale_buffers,
    scale_templates,
    supports_prequant_a4,
    supports_prequant_mxfp8,
    unregister_pre_phase2_event,
)
from ._compat import Caps
from ._impl import (
    B12XFP4ExpertWeights,
    TPMoEScratchPlan,
    TPMoEWorkspacePool,
    TPMoEFP4Binding as Binding,
    TPMoERouteBinding as RouteBinding,
    TPMoESparseFP4Binding as SparseBinding,
    _w4a8_rp_shape as w4a8_rp_shape,
    _w4a8_sfb_shape as w4a8_sfb_shape,
    b12x_moe_fp4 as _run,
    build_tp_moe_route_binding,
    build_tp_moe_sparse_fp4_binding,
    clear_tp_moe_caches as clear_caches,
    is_w13_normalized,
    plan_tp_moe_scratch as plan,
)
from ._token_outer import (
    _clear as token_outer_clear,
    _pack as token_outer_pack,
    _tasks as token_outer_tasks,
)
from .config import TrellisConfig
from ._routing_ops import route_topk_out
from .._fused_router_topk import (
    FUSED_ROUTER_TOPK_MAX_ROWS,
    FusedRouterTopKKernel,
    compile_fused_router_topk,
    fused_router_topk_counter_shape,
    fused_router_topk_partials_shape,
    fused_router_topk_split_k,
    supports_fused_router_topk,
)
from ._tuning import (
    MoeDecodeConfig,
    MoeDecodeQuery,
    MoeNvfp4DecodeTcDirectPoolQuery,
    MoeNvfp4PrefillDirectPoolQuery,
)
from ._preparation import (
    FC2Invocation,
    Nvfp4DecodeTcDirectPoolInvocation,
    Nvfp4PrefillDirectPoolInvocation,
    RouteTopKInvocation,
    _plan_uses_split_materialized_dynamic,
    plan_fc2 as _plan_fc2,
    plan_nvfp4_decode_tc_direct_pool,
    plan_nvfp4_prefill_direct_pool,
    plan_route_topk as _plan_route_topk,
)
from .execution import (
    ExecutionCapacity,
    RoutingSpec,
    plan_execution as _plan_execution,
    supports_route_output,
)
from .planning import (
    ActivationMode,
    ActivationSpec,
    MoEGeometry,
    WeightPlan,
    WeightPlanConstraints,
    plan_weights as _plan_weights,
    prepare_weights as _prepare_weights,
)
from .source import (
    PackedSource,
    PackedSourceFormat,
    TrellisExtent,
    TrellisSource,
    W13Layout,
    WeightSource,
)
from .trellis_layout import TrellisStaging
from .weights import (
    PackedWeights,
    CsfBlockPlanes,
    Nvfp4CsfWeights,
    Mxfp4CsfWeights,
    IQ2XSWeights,
    BlockQuantWeights,
    PreparedExperts,
    PreparedWeightFormat,
    ScaleEncoding,
    ScaleFactors,
    TrellisWeights,
    WeightEncoding,
    WeightPacking,
)


# Feature flags for dynamic W4A8/NVFP4 CSF split-phase paths.
# Note: ``skip_w1_csf_decode=True`` is supported on dynamic CSF plans with
# inline CSF, asymmetric Phase-2 CSF, split CSF SFB, or prepared
# ``plane2_programs``; TrellisMX P8 and unprepared non-split CSF bindings
# reject ``skip_w1_csf_decode=True`` with ``ValueError`` at ``bind()``.
MOE_SUPPORTS_ASYM_CSF_PHASE2 = True
MOE_SUPPORTS_SPLIT_SKIP_W1_CSF = True


def plan_weights(**kwargs):
    """Plan typed checkpoint sources or the tensor-based quantization contract."""
    if "quant_modes" in kwargs:
        if "source" in kwargs or "geometry" in kwargs:
            raise TypeError("quant_modes cannot be combined with source or geometry")
        from ._impl import plan_b12x_fp4_moe_weights

        return plan_b12x_fp4_moe_weights(**kwargs)
    return _canonical_plan_weights(**kwargs)


def prepare_weights(**kwargs):
    """Prepare typed sources or tensor arguments using their weight plan."""
    if isinstance(kwargs.get("plan"), WeightPlan):
        return _canonical_prepare_weights(**kwargs)
    from ._impl import prepare_b12x_fp4_moe_weights

    return prepare_b12x_fp4_moe_weights(**kwargs)


def plan_execution(**kwargs):
    """Declare session preparation or size a heuristic tensor-based invocation."""
    if "weight_plan" in kwargs:
        if "experts" in kwargs or "capacity" in kwargs:
            raise TypeError("weight_plan cannot be combined with experts or capacity")
        from ._compat import plan_execution as legacy_plan_execution

        return legacy_plan_execution(**kwargs)
    return _canonical_plan_execution(**kwargs)


def _canonical_plan_weights(
    *,
    source: WeightSource,
    activation: ActivationSpec,
    geometry: MoEGeometry,
    constraints: WeightPlanConstraints | None = None,
) -> WeightPlan:
    """Declare canonical checkpoint representation and preparation only."""
    return _plan_weights(
        source=source,
        activation=activation,
        geometry=geometry,
        constraints=constraints,
    )


def _canonical_prepare_weights(
    *,
    plan: WeightPlan,
    weights: PackedWeights
    | TrellisWeights
    | IQ2XSWeights
    | Mxfp4CsfWeights
    | Nvfp4CsfWeights,
    device: torch.device | str | None = None,
    staging: TrellisStaging | None = None,
    scale_scratch: tuple[torch.Tensor, torch.Tensor] | None = None,
    allocate=None,
) -> PreparedExperts:
    """Prepare the canonical weight representation owned by this layer."""
    return _prepare_weights(
        plan=plan,
        weights=weights,
        device=device,
        staging=staging,
        scale_scratch=scale_scratch,
        allocate=allocate,
    )


def _canonical_plan_execution(
    *,
    experts: PreparedExperts,
    capacity: ExecutionCapacity,
    routing: RoutingSpec | None = None,
    invocation: FrozenMapping = FrozenMapping(),
    override: MoeDecodeConfig | None = None,
    scale_expansion=None,
    activation_mode: ActivationMode | None = None,
    smallm_max_tokens: int | None = None,
):
    """Declare capacity variants; preparation publishes executable states."""
    return _plan_execution(
        experts=experts,
        capacity=capacity,
        routing=routing,
        invocation=invocation,
        override=override,
        scale_expansion=scale_expansion,
        activation_mode=activation_mode,
        smallm_max_tokens=smallm_max_tokens,
    )


def plan_scale_expansion(
    experts, *, routes, ids_dtype=torch.int32, invocation=FrozenMapping()
):
    """Declare native scale expansion; MoE requests depend on this prepared plan."""
    from b12x._lib.quant.csf_blocks_tuning import plan_csf_block_expansion

    decoder = experts._impl.nvfp4_csf
    if decoder is None:
        raise ValueError("Scale expansion requires compressed expert scales")
    return plan_csf_block_expansion(
        decoder.first,
        decoder.second,
        routes=routes,
        ids_dtype=ids_dtype,
        invocation=invocation,
    )


def plan_route_topk(
    invocation: RouteTopKInvocation,
    *,
    invocation_metadata: FrozenMapping = FrozenMapping(),
    override=None,
):
    """Declare a standalone native top-k route operation."""
    return _plan_route_topk(
        invocation, declaration_invocation=invocation_metadata, override=override
    )


def plan_fc2(
    *,
    experts: PreparedExperts,
    invocation: FC2Invocation,
    invocation_metadata: FrozenMapping = FrozenMapping(),
    override=None,
):
    """Declare standalone route-major W4A16 FC2 without a full MoE plan."""
    return _plan_fc2(
        experts,
        invocation,
        declaration_invocation=invocation_metadata,
        override=override,
    )


def bind(plan: Plan, **kwargs: Any) -> Binding:
    """Bind live tensors within a prepared or heuristic scratch capacity."""
    if isinstance(plan, TPMoEScratchPlan):
        return plan.bind(**kwargs)
    state = require_prepared(plan, "moe.decode")
    scratch = scratch_tensor(kwargs["scratch"], plan.scratch_specs(), owner="TP MoE")
    return replace(
        state.bind(**kwargs),
        plan=plan,
        compiler_scratch=scratch,
        compiler_a4_prefill=kwargs.get("a4_prefill"),
    )


def run(
    *,
    binding: Binding,
    pre_phase2_event: torch.cuda.Event | None = None,
):
    """Run a binding through its prepared or heuristic native launch path."""
    plan = binding.plan
    if plan is not None:
        require_prepared(plan, "moe.decode", binding.a.device)
    if (
        plan is not None
        and binding.compiler_scratch is not None
        and binding.output is not None
    ):
        from torch.fx.experimental.proxy_tensor import get_proxy_mode

        if torch.compiler.is_compiling() or get_proxy_mode() is not None:
            if pre_phase2_event is not None:
                raise ValueError(
                    "pre_phase2_event cannot be passed directly during torch.compile "
                    "tracing; register it via register_pre_phase2_event(slot, event) "
                    "and invoke the prepared custom op with pre_phase2_event_slot"
                )
            from ._binding_ops import (
                prepared_moe_mxfp8_live_out,
                prepared_moe_mxfp8_out,
                prepared_moe_out,
                scale_buffers,
            )

            output = (
                binding.output_cast_target
                if binding.output_cast_target is not None
                else binding.output
            )
            skip_zero_scatter = bool(getattr(binding, "skip_zero_scatter", False))
            pre_phase2_stream = int(getattr(binding, "pre_phase2_stream", 0) or 0)
            skip_w1_csf_decode = bool(getattr(binding, "skip_w1_csf_decode", False))
            live_tokens = getattr(binding, "live_tokens", None)
            if live_tokens is not None:
                if getattr(binding, "router_logits", None) is not None:
                    raise ValueError(
                        "live_tokens is not supported with router_logits during torch.compile"
                    )
                if pre_phase2_stream != 0:
                    raise ValueError(
                        "live_tokens is not supported with pre_phase2_stream during torch.compile"
                    )
                if getattr(binding, "a_scales", None) is None:
                    raise ValueError(
                        "live_tokens requires a prequantized MXFP8 binding (a_scales) during torch.compile"
                    )
                prepared_moe_mxfp8_live_out(
                    binding.a,
                    binding.a_scales,
                    binding.topk_weights,
                    binding.topk_ids,
                    output,
                    binding.compiler_scratch,
                    *scale_buffers(binding),
                    plan._handle,
                    binding.input_scales_static,
                    binding.fast_math,
                    binding.activation_amax,
                    binding.layer_idx,
                    binding.route_expert_map,
                    binding.output_expert_map,
                    binding.scales_expanded,
                    binding.compiler_a4_prefill,
                    live_tokens,
                    skip_zero_scatter,
                    skip_w1_csf_decode,
                )
                return output
            if getattr(binding, "router_logits", None) is not None:
                from ._binding_ops import prepared_routed_moe_out

                prepared_routed_moe_out(
                    binding.a,
                    binding.router_logits,
                    binding.selected_logits,
                    binding.topk_weights,
                    binding.topk_ids,
                    output,
                    binding.compiler_scratch,
                    *scale_buffers(binding),
                    plan._handle,
                    binding.correction_bias,
                    binding.image_correction_bias,
                    binding.image_mask,
                    binding.num_valid_tokens,
                    binding.scales_expanded,
                )
                return output
            if getattr(binding, "a_scales", None) is not None:
                prepared_moe_mxfp8_out(
                    binding.a,
                    binding.a_scales,
                    binding.topk_weights,
                    binding.topk_ids,
                    output,
                    binding.compiler_scratch,
                    *scale_buffers(binding),
                    plan._handle,
                    binding.input_scales_static,
                    binding.fast_math,
                    binding.activation_amax,
                    binding.layer_idx,
                    binding.route_expert_map,
                    binding.output_expert_map,
                    binding.scales_expanded,
                    binding.compiler_a4_prefill,
                    skip_zero_scatter,
                    pre_phase2_stream,
                    0,
                    skip_w1_csf_decode,
                )
                return output
            prepared_moe_out(
                binding.a,
                binding.topk_weights,
                binding.topk_ids,
                output,
                binding.compiler_scratch,
                *scale_buffers(binding),
                plan._handle,
                binding.input_scales_static,
                binding.fast_math,
                binding.activation_amax,
                binding.layer_idx,
                binding.route_expert_map,
                binding.output_expert_map,
                binding.scales_expanded,
                binding.compiler_a4_prefill,
                skip_zero_scatter,
                pre_phase2_stream,
                0,
                skip_w1_csf_decode,
            )
            return output
    from ._token_outer import TokenOuterBinding

    if isinstance(binding, TokenOuterBinding):
        return binding.run(pre_phase2_event=pre_phase2_event)
    route_state = getattr(binding, "route_state", None)
    if route_state is not None:
        route_state.run(
            binding.router_logits,
            binding.selected_logits,
            binding.topk_ids,
            binding.topk_weights,
            correction_bias=binding.correction_bias,
            image_correction_bias=binding.image_correction_bias,
            image_mask=binding.image_mask,
            num_valid_tokens=binding.num_valid_tokens,
        )
    return _run(binding=binding, pre_phase2_event=pre_phase2_event)


def expand_scales(experts: PreparedExperts) -> bool:
    """Expand every expert's NVFP4-CSF scales into its scratch on the experts' device stream.

    A later ``bind(..., scales_expanded=True)`` for these experts skips the
    per-call expansion. Callers that share one scratch across layers may run
    this for the next layer on a side stream while other work proceeds; they
    order it after the previous user of the scratch and before the bound call.
    Micro-kernel calls still expand scales to reset their synchronization state.
    Returns False, doing nothing, for experts without NVFP4-CSF scales.
    """
    impl = experts._impl
    decoder = getattr(impl, "nvfp4_csf", None)
    if decoder is None:
        return False
    with torch.cuda.device(experts.device):
        decoder.decode_all(impl.w1_blockscale, impl.w2_blockscale)
    return True


def expand_w1_scales(
    experts: PreparedExperts,
    plan: Plan | None = None,
) -> bool:
    """Expand every expert's FC1 (w13) NVFP4-CSF scales into ``w1_blockscale`` only.

    Intended for asymmetric Phase-2 CSF execution (``csf_inline_phase2=True``),
    where Phase 2 decodes compact CSF inline and never touches ``w2_blockscale``
    or overwrites ``w1_blockscale``. A subsequent
    ``bind(..., skip_w1_csf_decode=True)`` reuses ``w1_blockscale`` directly.
    Pass ``plan`` to reuse split-plane programs attached to a prepared MoE plan
    (e.g., when CSF expansion uses a non-default tuned config).
    Returns False, doing nothing, for experts without NVFP4-CSF scales.
    """
    impl = experts._impl
    decoder = getattr(impl, "nvfp4_csf", None)
    if plan is not None:
        state = require_prepared(plan, "moe.decode", experts.device)
        variants = getattr(state, "variants", None)
        candidates = (
            tuple(variants.values()) if isinstance(variants, Mapping) else (state,)
        )
        for candidate in candidates:
            exec_impl = getattr(candidate, "execution_experts", None)
            cand_decoder = (
                getattr(exec_impl, "nvfp4_csf", None) if exec_impl is not None else None
            )
            if (
                cand_decoder is not None
                and getattr(cand_decoder, "plane1_programs", None) is not None
            ):
                decoder = cand_decoder
                break
    if decoder is None:
        return False
    with torch.cuda.device(experts.device):
        decoder.decode_all(impl.w1_blockscale, impl.w2_blockscale, plane_select=1)
    return True


def uses_asym_csf_phase2(
    plan: Plan,
    *,
    num_tokens: int,
    a4_prefill: bool | None = None,
    route_ids_dtype: torch.dtype = torch.int32,
    has_route_map: bool = False,
    collect_activation_amax: bool = False,
    scales_expanded: bool = False,
) -> bool:
    """Whether a prepared invocation runs Phase 2 with inline CSF while Phase 1 uses external ``w1_blockscale``.

    When True, Phase 2 never overwrites ``w1_blockscale``, so Half B of a dense
    TBO split may safely pass ``skip_w1_csf_decode=True`` to reuse Half A's
    expanded ``w1_blockscale`` without re-running ``nvfp4_csf_Pair(w13)``.
    """
    if getattr(plan, "_prepared", None) is None:
        raise RuntimeError("scale-consumer queries require a prepared MoE plan")
    state = require_prepared(plan, "moe.decode")
    if hasattr(state, "for_tokens"):
        state = state.for_tokens(
            num_tokens,
            a4_prefill=a4_prefill,
            route_ids_dtype=route_ids_dtype,
            has_route_map=has_route_map,
            collect_activation_amax=collect_activation_amax,
            scales_expanded=scales_expanded,
        )
    return state.uses_asym_csf_phase2(
        num_tokens=num_tokens,
        a4_prefill=a4_prefill,
        route_ids_dtype=route_ids_dtype,
        has_route_map=has_route_map,
        collect_activation_amax=collect_activation_amax,
        scales_expanded=scales_expanded,
    )


def plan_uses_split_materialized_dynamic(
    plan: Plan | TPMoEScratchPlan | Any,
    caps: Any | None = None,
    *,
    num_tokens: int | None = None,
    a4_prefill: bool | None = None,
    route_ids_dtype: torch.dtype = torch.int32,
    has_route_map: bool = False,
    collect_activation_amax: bool = False,
    scales_expanded: bool = False,
) -> bool:
    """Whether a prepared MoE plan uses split-materialized dynamic Phase 1 / Phase 2 kernels.

    Accepts a prepared :class:`Plan` (matching :func:`uses_asym_csf_phase2` and
    :func:`uses_expanded_nvfp4_scales`), a :class:`TPMoEScratchPlan`, or a
    ``(launch_plan, caps)`` pair.
    """
    if caps is not None:
        return bool(_plan_uses_split_materialized_dynamic(plan, caps))
    if isinstance(plan, TPMoEScratchPlan):
        return bool(_plan_uses_split_materialized_dynamic(plan.launch_plan, plan.caps))
    if isinstance(plan, (Plan, _CompositePlan)):
        if getattr(plan, "_prepared", None) is None:
            raise RuntimeError(
                "split-materialized dynamic queries require a prepared MoE plan"
            )
        state = require_prepared(plan, "moe.decode")
        if hasattr(state, "for_tokens"):
            if num_tokens is None:
                raise ValueError(
                    "num_tokens is required when querying a multi-capacity MoE plan"
                )
            state = state.for_tokens(
                num_tokens,
                a4_prefill=a4_prefill,
                route_ids_dtype=route_ids_dtype,
                has_route_map=has_route_map,
                collect_activation_amax=collect_activation_amax,
                scales_expanded=scales_expanded,
            )
        return bool(
            state.uses_split_materialized_dynamic(
                num_tokens=num_tokens,
                a4_prefill=a4_prefill,
                route_ids_dtype=route_ids_dtype,
                has_route_map=has_route_map,
                collect_activation_amax=collect_activation_amax,
                scales_expanded=scales_expanded,
            )
        )
    raise TypeError(
        "plan_uses_split_materialized_dynamic expects a prepared Plan, "
        f"TPMoEScratchPlan, or (launch_plan, caps); got {type(plan).__name__}"
    )


def uses_expanded_nvfp4_scales(
    plan: Plan,
    *,
    num_tokens: int,
    a4_prefill: bool | None = None,
    route_ids_dtype: torch.dtype = torch.int32,
    has_route_map: bool = False,
    collect_activation_amax: bool = False,
    scales_expanded: bool = False,
) -> bool:
    """Whether a prepared invocation consumes the shared NVFP4-CSF expansion.

    This metadata-only query uses the same variant, precision, scratch-fit,
    and scale-consumer selection as binding. It does not prepare a plan or
    launch GPU work. A caller may skip scale prefetch when it returns False.
    Route mappings and activation calibration must describe the later bind.
    ``scales_expanded=True`` queries a call whose scale expansion is already
    ordered before execution, or a prospective call for which the caller will
    arrange that ordering. Inline plans return False regardless of this flag;
    their kernels reconstruct scales from the resident compact blocks.
    """
    if getattr(plan, "_prepared", None) is None:
        raise RuntimeError("scale-consumer queries require a prepared MoE plan")
    state = require_prepared(plan, "moe.decode")
    if hasattr(state, "for_tokens"):
        state = state.for_tokens(
            num_tokens,
            a4_prefill=a4_prefill,
            route_ids_dtype=route_ids_dtype,
            has_route_map=has_route_map,
            collect_activation_amax=collect_activation_amax,
            scales_expanded=scales_expanded,
        )
    return state.uses_expanded_nvfp4_scales(
        num_tokens=num_tokens,
        a4_prefill=a4_prefill,
        route_ids_dtype=route_ids_dtype,
        has_route_map=has_route_map,
        collect_activation_amax=collect_activation_amax,
        scales_expanded=scales_expanded,
    )


def _state_for(plan: Plan, hidden_states: torch.Tensor):
    root = require_prepared(plan, "moe.decode", hidden_states.device)
    if hasattr(root, "for_tokens"):
        # The same variant rule as the dense prepared bind.
        return root.for_tokens(hidden_states.shape[0])
    return root


def route_topk(
    plan: Plan,
    router_logits: torch.Tensor,
    topk_logits: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    **kwargs: Any,
) -> None:
    """Run caller-owned top-k buffers through their retained route launcher."""
    state = require_prepared(plan, "moe.route_topk", router_logits.device)
    for name in ("renormalize", "score_func", "routed_scaling_factor"):
        expected = getattr(state.query, name)
        if kwargs.pop(name, expected) != expected:
            raise ValueError(f"{name} differs from the prepared route invocation")
    correction_bias = kwargs.pop("correction_bias", None)
    image_correction_bias = kwargs.pop("image_correction_bias", None)
    image_mask = kwargs.pop("image_mask", None)
    num_valid_tokens = kwargs.pop("num_valid_tokens", None)
    if kwargs:
        raise TypeError(f"unexpected route_topk arguments: {', '.join(kwargs)}")
    route_topk_out(
        router_logits,
        topk_logits,
        topk_ids,
        topk_weights,
        plan.handle,
        correction_bias,
        image_correction_bias,
        image_mask,
        num_valid_tokens,
    )


def bind_route(
    plan: Plan, *, hidden_states: torch.Tensor, **kwargs: Any
) -> RouteBinding:
    """Bind native routing to an exact prepared MoE plan."""
    _state_for(plan, hidden_states)
    scratch = kwargs.pop("scratch")
    return replace(
        build_tp_moe_route_binding(
            scratch=scratch,
            hidden_states=hidden_states,
            **kwargs,
        ),
        plan=plan,
    )


def route(plan: Plan, *, binding: RouteBinding) -> object:
    """Run a route binding through the selected prepared route launcher."""
    if binding.plan is not plan:
        raise ValueError("route binding belongs to another prepared plan")
    return _state_for(plan, binding.hidden_states).route(binding)


def bind_sparse(
    plan: Plan, *, hidden_states: torch.Tensor, **kwargs: Any
) -> SparseBinding:
    """Bind sparse MoE math to an exact prepared native plan."""
    state = _state_for(plan, hidden_states)
    caps = getattr(state.scratch, "caps", None)
    if caps is None or not hasattr(state, "run_sparse"):
        raise NotImplementedError(
            "sparse MoE binding is not supported for this prepared MoE plan"
        )
    scratch = kwargs.pop("scratch")
    if not isinstance(scratch, TPMoEWorkspacePool):
        raise TypeError(
            "bind_sparse requires a TPMoEWorkspacePool scratch; prepared run_sparse "
            "caches its scratch buffers on the pool"
        )
    lowered = caps.quant_mode
    requested = kwargs.get("quant_mode")
    if requested is not None and str(requested).lower() != lowered:
        raise ValueError("quant_mode differs from the prepared plan")
    kwargs["quant_mode"] = lowered
    return replace(
        build_tp_moe_sparse_fp4_binding(
            scratch=scratch,
            hidden_states=hidden_states,
            experts=state.experts._impl,
            **kwargs,
        ),
        plan=plan,
    )


def run_sparse(plan: Plan, *, binding: SparseBinding):
    """Run sparse MoE through its prepared route and expert launchers."""
    if binding.plan is not plan:
        raise ValueError("sparse binding belongs to another prepared plan")
    return _state_for(plan, binding.hidden_states).run_sparse(binding)


def nvfp4_decode_tc_direct_pool_supported(
    *,
    k: int,
    inter: int,
    m: int,
    top_k: int,
    activation: str = "silu",
    w13_layout: str = "w13",
    **kwargs,
) -> bool:
    """Return whether NVFP4 decode TC direct-pool supports the given geometry."""
    from b12x.moe._shared.kernels.nvfp4_decode_tc import nvfp4_decode_tc_supported

    return bool(
        nvfp4_decode_tc_supported(
            k=k,
            inter=inter,
            m=m,
            top_k=top_k,
            activation=activation,
            w13_layout=w13_layout,
            **kwargs,
        )
    )


def nvfp4_prefill_direct_pool_supported(
    *,
    k: int,
    inter: int,
    m: int,
    top_k: int,
    source_tile_m: int = 64,
    activation: str = "silu",
    w13_layout: str = "w13",
    **kwargs,
) -> bool:
    """Return whether NVFP4 prefill direct-pool supports the given geometry."""
    from b12x.moe._shared.kernels.nvfp4_prefill_direct_pool import (
        nvfp4_prefill_direct_pool_supported as _supported,
    )

    return bool(
        _supported(
            k=k,
            inter=inter,
            m=m,
            top_k=top_k,
            source_tile_m=source_tile_m,
            activation=activation,
            w13_layout=w13_layout,
            **kwargs,
        )
    )


def run_nvfp4_decode_tc_direct_pool(
    plan: Plan,
    *,
    a: torch.Tensor,
    local_ids: torch.Tensor,
    local_weights: torch.Tensor,
    device_pool: torch.Tensor,
    active_count: torch.Tensor,
    active_expert_ids: torch.Tensor,
    gather_src_slots: torch.Tensor,
    a1_gscale: torch.Tensor,
    w1_alphas: torch.Tensor,
    a2_gscale: torch.Tensor,
    w2_alphas: torch.Tensor,
    scratch: torch.Tensor,
    output: torch.Tensor,
    slab_bytes: int,
    off_w1: int,
    off_w2: int,
    off_w1s: int,
    off_w2s: int,
    w1s_csf: torch.Tensor | None = None,
    w2s_csf: torch.Tensor | None = None,
    csf_scales_validated: bool = False,
) -> torch.Tensor:
    """Run NVFP4 decode TC direct-pool MoE through its prepared Plan without lazy compilation."""
    state = require_prepared(plan, "moe.nvfp4_decode_tc_direct_pool", a.device)
    return state.run(
        a=a,
        local_ids=local_ids,
        local_weights=local_weights,
        device_pool=device_pool,
        active_count=active_count,
        active_expert_ids=active_expert_ids,
        gather_src_slots=gather_src_slots,
        a1_gscale=a1_gscale,
        w1_alphas=w1_alphas,
        a2_gscale=a2_gscale,
        w2_alphas=w2_alphas,
        scratch=scratch,
        output=output,
        slab_bytes=slab_bytes,
        off_w1=off_w1,
        off_w2=off_w2,
        off_w1s=off_w1s,
        off_w2s=off_w2s,
        w1s_csf=w1s_csf,
        w2s_csf=w2s_csf,
        csf_scales_validated=csf_scales_validated,
    )


def run_nvfp4_prefill_direct_pool_prepare(
    plan: Plan,
    *,
    a: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    a1_gscale: torch.Tensor,
    scratch: torch.Tensor,
    expert_tile_base: torch.Tensor,
    output: torch.Tensor,
    num_valid_tokens: torch.Tensor | None = None,
) -> None:
    """Prepare NVFP4 prefill direct-pool tiles through a prepared Plan."""
    state = require_prepared(plan, "moe.nvfp4_prefill_direct_pool", a.device)
    state.run_prepare(
        a=a,
        topk_ids=topk_ids,
        topk_weights=topk_weights,
        a1_gscale=a1_gscale,
        scratch=scratch,
        expert_tile_base=expert_tile_base,
        output=output,
        num_valid_tokens=num_valid_tokens,
    )


def run_nvfp4_prefill_direct_pool_wave(
    plan: Plan,
    *,
    device_pool: torch.Tensor,
    expert_tile_base: torch.Tensor,
    slot_map: torch.Tensor,
    active_flag: torch.Tensor,
    w1_alphas: torch.Tensor,
    a2_gscale: torch.Tensor,
    w2_alphas: torch.Tensor,
    scratch: torch.Tensor,
    output: torch.Tensor,
    slab_bytes: int,
    off_w1: int,
    off_w2: int,
    off_w1s: int,
    off_w2s: int,
    w1s_csf: torch.Tensor | None = None,
    w2s_csf: torch.Tensor | None = None,
    csf_scales_validated: bool = False,
) -> None:
    """Execute one NVFP4 prefill direct-pool wave through a prepared Plan."""
    state = require_prepared(plan, "moe.nvfp4_prefill_direct_pool", output.device)
    state.run_wave(
        device_pool=device_pool,
        expert_tile_base=expert_tile_base,
        slot_map=slot_map,
        active_flag=active_flag,
        w1_alphas=w1_alphas,
        a2_gscale=a2_gscale,
        w2_alphas=w2_alphas,
        scratch=scratch,
        output=output,
        slab_bytes=slab_bytes,
        off_w1=off_w1,
        off_w2=off_w2,
        off_w1s=off_w1s,
        off_w2s=off_w2s,
        w1s_csf=w1s_csf,
        w2s_csf=w2s_csf,
        csf_scales_validated=csf_scales_validated,
    )


def run_fc2(
    plan: Plan,
    intermediate: torch.Tensor,
    route_expert_ids: torch.Tensor,
    route_weights: torch.Tensor,
    *,
    output: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run standalone FC2 through its retained prepared native launcher."""
    state = require_prepared(plan, "moe.fc2_w4a16", intermediate.device)
    return state.run(intermediate, route_expert_ids, route_weights, output=output)


def is_supported(device=None) -> bool:
    """Return whether the active device satisfies the fused-MoE requirements."""
    return default_is_supported(device, requires=META.requires)


__all__ = [
    "clear_caches",
    "Caps",
    "plan",
    "TrellisExtent",
    "TrellisSource",
    "TrellisStaging",
    "ActivationMode",
    "ActivationSpec",
    "Binding",
    "RouteBinding",
    "RouteTopKInvocation",
    "FC2Invocation",
    "Nvfp4DecodeTcDirectPoolInvocation",
    "Nvfp4PrefillDirectPoolInvocation",
    "SparseBinding",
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
    "MOE_SUPPORTS_ASYM_CSF_PHASE2",
    "MOE_SUPPORTS_SPLIT_SKIP_W1_CSF",
    "expand_scales",
    "expand_w1_scales",
    "uses_asym_csf_phase2",
    "uses_expanded_nvfp4_scales",
    "register_pre_phase2_event",
    "pop_pre_phase2_event",
    "unregister_pre_phase2_event",
    "clear_pre_phase2_events",
    "pre_phase2_event_scope",
    "is_supported",
    "nvfp4_decode_tc_direct_pool_supported",
    "nvfp4_prefill_direct_pool_supported",
    "plan_execution",
    "plan_scale_expansion",
    "plan_route_topk",
    "plan_fc2",
    "plan_nvfp4_decode_tc_direct_pool",
    "plan_nvfp4_prefill_direct_pool",
    "plan_uses_split_materialized_dynamic",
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
    "resolve_scale_buffers",
    "scale_buffers",
    "scale_templates",
    "supports_prequant_a4",
    "supports_prequant_mxfp8",
    "supports_route_output",
    "token_outer_clear",
    "token_outer_pack",
    "token_outer_tasks",
    "w4a8_rp_shape",
    "w4a8_sfb_shape",
    "FUSED_ROUTER_TOPK_MAX_ROWS",
    "FusedRouterTopKKernel",
    "compile_fused_router_topk",
    "fused_router_topk_counter_shape",
    "fused_router_topk_partials_shape",
    "fused_router_topk_split_k",
    "supports_fused_router_topk",
]
