from __future__ import annotations

import triton
import triton.language as tl
import triton.language.extra.cuda.libdevice as libdevice
import torch

from b12x._lib.intrinsics.arch import get_sm_version


@triton.jit
def _route_topk_values(
    logits_ptr,
    correction_bias_ptr,
    image_correction_bias_ptr,
    image_mask_ptr,
    pid,
    logits_row_stride,
    correction_bias_stride,
    image_correction_bias_stride,
    image_mask_stride,
    routed_scaling_factor,
    num_experts,
    BLOCK_E: tl.constexpr,
    TOP_K: tl.constexpr,
    TOPK_BLOCK: tl.constexpr,
    RENORMALIZE: tl.constexpr,
    SCORE_FUNC: tl.constexpr,
    HAS_CORRECTION_BIAS: tl.constexpr,
    HAS_IMAGE_BIAS: tl.constexpr,
):
    expert_offsets = tl.arange(0, BLOCK_E)
    expert_offsets_i32 = expert_offsets.to(tl.int32)
    topk_offsets = tl.arange(0, TOPK_BLOCK)
    topk_mask = topk_offsets < TOP_K
    neg_inf = float("-inf")
    row_ptr = logits_ptr + pid * logits_row_stride
    logits = tl.load(
        row_ptr + expert_offsets, mask=expert_offsets < num_experts, other=neg_inf
    )
    logits = logits.to(tl.float32)
    if SCORE_FUNC == "sqrtsoftplus":
        scores = tl.sqrt(
            tl.maximum(logits, 0.0) + libdevice.log1p(tl.exp(-tl.abs(logits)))
        )
    elif SCORE_FUNC == "sigmoid":
        scores = tl.sigmoid(logits)
    elif HAS_CORRECTION_BIAS or HAS_IMAGE_BIAS:
        exp_logits = tl.exp(logits - tl.max(logits, axis=0))
        scores = exp_logits / tl.sum(exp_logits, axis=0)
    else:
        scores = logits
    selection_scores = scores
    if HAS_CORRECTION_BIAS:
        selection_scores += tl.load(
            correction_bias_ptr + expert_offsets * correction_bias_stride,
            mask=expert_offsets < num_experts,
            other=0.0,
        ).to(tl.float32)
    if HAS_IMAGE_BIAS:
        is_image = tl.load(image_mask_ptr + pid * image_mask_stride)
        image_bias = tl.load(
            image_correction_bias_ptr + expert_offsets * image_correction_bias_stride,
            mask=expert_offsets < num_experts,
            other=0.0,
        ).to(tl.float32)
        selection_scores = tl.where(is_image, scores + image_bias, selection_scores)
    eligible = expert_offsets < num_experts
    remaining = tl.where(eligible, selection_scores, neg_inf)

    # Exclude NaN scores so they cannot outrank finite/+inf values in bit-packed
    # uint64 order. Every non-NaN float32 (including -inf) maps to key_u32 >= 0x007fffff,
    # so a non-selectable or already-picked lane uniquely packs as 0.
    selectable = eligible & (remaining == remaining)
    clean = remaining + 0.0
    bits = clean.to(tl.uint32, bitcast=True)
    key_u32 = tl.where((bits & 0x80000000) != 0, ~bits, bits | 0x80000000)
    packed = tl.where(
        selectable,
        (key_u32.to(tl.uint64) << 16) | expert_offsets.to(tl.uint64),
        tl.full((BLOCK_E,), 0, dtype=tl.uint64),
    )

    if TOP_K >= 8:
        sorted_packed = tl.sort(packed, descending=True)
        top_packed = tl.gather(sorted_packed, topk_offsets, axis=0)
        has_best = topk_mask & (top_packed != 0)
        topk_ids = tl.where(has_best, (top_packed & 0xFFFF).to(tl.int32), -1)
    else:
        topk_ids = tl.full((TOPK_BLOCK,), -1, dtype=tl.int32)
        for slot in range(TOP_K):
            best_packed = tl.max(packed, axis=0)
            has_best = best_packed != 0
            best_ids = tl.where(has_best, (best_packed & 0xFFFF).to(tl.int32), -1)
            topk_ids = tl.where(topk_offsets == slot, best_ids, topk_ids)
            packed = tl.where(has_best & (expert_offsets_i32 == best_ids), 0, packed)

    # A slot is unfilled (ID -1) when every remaining selection score is NaN.
    # Gather at a clamped index so the lookup stays in bounds; the slot then
    # reports a NaN logit and a zero weight.
    unfilled = topk_ids < 0
    safe_ids = tl.maximum(topk_ids, 0)
    topk_logits = tl.where(unfilled, float("nan"), tl.gather(logits, safe_ids, axis=0))
    if SCORE_FUNC == "sqrtsoftplus" or SCORE_FUNC == "sigmoid":
        topk_weights = tl.where(
            topk_mask & ~unfilled, tl.gather(scores, safe_ids, axis=0), 0.0
        )
        if RENORMALIZE and (TOP_K > 1 or SCORE_FUNC == "sigmoid"):
            topk_weights /= tl.sum(topk_weights, axis=0) + 1e-20
    elif RENORMALIZE:
        # Unfilled slots carry a NaN logit; leave them out of the softmax so
        # they cannot poison the filled slots' weights.
        filled = topk_mask & ~unfilled
        masked_logits = tl.where(filled, topk_logits, neg_inf)
        shifted = masked_logits - tl.max(masked_logits, axis=0)
        exp_logits = tl.where(filled, tl.exp(shifted), 0.0)
        topk_weights = exp_logits / tl.sum(exp_logits, axis=0)
    else:
        topk_weights = topk_logits
    topk_weights = tl.where(unfilled, 0.0, topk_weights)
    topk_weights *= routed_scaling_factor

    return topk_logits, topk_ids, topk_weights


@triton.jit(do_not_specialize=["num_experts"])
def _route_topk_kernel(
    logits_ptr,
    topk_logits_ptr,
    topk_ids_ptr,
    topk_weights_ptr,
    correction_bias_ptr,
    image_correction_bias_ptr,
    image_mask_ptr,
    logits_row_stride,
    topk_row_stride,
    ids_row_stride,
    weights_row_stride,
    correction_bias_stride,
    image_correction_bias_stride,
    image_mask_stride,
    routed_scaling_factor,
    num_experts,
    num_valid_tokens_ptr,
    BLOCK_E: tl.constexpr,
    TOP_K: tl.constexpr,
    TOPK_BLOCK: tl.constexpr,
    RENORMALIZE: tl.constexpr,
    SCORE_FUNC: tl.constexpr,
    HAS_CORRECTION_BIAS: tl.constexpr,
    HAS_IMAGE_BIAS: tl.constexpr,
    HAS_VALID_TOKENS: tl.constexpr,
    USE_PDL: tl.constexpr = False,
):
    pid = tl.program_id(0).to(tl.int64)
    topk_offsets = tl.arange(0, TOPK_BLOCK)
    topk_mask = topk_offsets < TOP_K

    if HAS_VALID_TOKENS:
        if pid >= tl.load(num_valid_tokens_ptr):
            tl.store(
                topk_logits_ptr + pid * topk_row_stride + topk_offsets, 0.0, topk_mask
            )
            tl.store(topk_ids_ptr + pid * ids_row_stride + topk_offsets, -1, topk_mask)
            tl.store(
                topk_weights_ptr + pid * weights_row_stride + topk_offsets,
                0.0,
                topk_mask,
            )
            if USE_PDL:
                tl.extra.cuda.gdc_launch_dependents()
            return

    topk_logits, topk_ids, topk_weights = _route_topk_values(
        logits_ptr,
        correction_bias_ptr,
        image_correction_bias_ptr,
        image_mask_ptr,
        pid,
        logits_row_stride,
        correction_bias_stride,
        image_correction_bias_stride,
        image_mask_stride,
        routed_scaling_factor,
        num_experts,
        BLOCK_E,
        TOP_K,
        TOPK_BLOCK,
        RENORMALIZE,
        SCORE_FUNC,
        HAS_CORRECTION_BIAS,
        HAS_IMAGE_BIAS,
    )

    out_base = pid * topk_row_stride + topk_offsets
    tl.store(topk_logits_ptr + out_base, topk_logits, mask=topk_mask)
    tl.store(
        topk_ids_ptr + pid * ids_row_stride + topk_offsets, topk_ids, mask=topk_mask
    )
    tl.store(
        topk_weights_ptr + pid * weights_row_stride + topk_offsets,
        topk_weights,
        mask=topk_mask,
    )
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit(do_not_specialize=["num_experts"])
def _route_topk_ep_local_kernel(
    logits_ptr,
    topk_logits_ptr,
    topk_ids_ptr,
    topk_weights_ptr,
    correction_bias_ptr,
    image_correction_bias_ptr,
    image_mask_ptr,
    logits_row_stride,
    topk_row_stride,
    ids_row_stride,
    weights_row_stride,
    correction_bias_stride,
    image_correction_bias_stride,
    image_mask_stride,
    routed_scaling_factor,
    num_experts,
    num_valid_tokens_ptr,
    ep_rank_ptr,
    BLOCK_E: tl.constexpr,
    TOP_K: tl.constexpr,
    TOPK_BLOCK: tl.constexpr,
    RENORMALIZE: tl.constexpr,
    SCORE_FUNC: tl.constexpr,
    HAS_CORRECTION_BIAS: tl.constexpr,
    HAS_IMAGE_BIAS: tl.constexpr,
    HAS_VALID_TOKENS: tl.constexpr,
    EP_WORLD_SIZE: tl.constexpr,
    EP_CONTIGUOUS: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    topk_offsets = tl.arange(0, TOPK_BLOCK)
    topk_mask = topk_offsets < TOP_K

    if HAS_VALID_TOKENS:
        if pid >= tl.load(num_valid_tokens_ptr):
            tl.store(
                topk_logits_ptr + pid * topk_row_stride + topk_offsets, 0.0, topk_mask
            )
            tl.store(topk_ids_ptr + pid * ids_row_stride + topk_offsets, -1, topk_mask)
            tl.store(
                topk_weights_ptr + pid * weights_row_stride + topk_offsets,
                0.0,
                topk_mask,
            )
            if USE_PDL:
                tl.extra.cuda.gdc_launch_dependents()
            return

    topk_logits, topk_ids, topk_weights = _route_topk_values(
        logits_ptr,
        correction_bias_ptr,
        image_correction_bias_ptr,
        image_mask_ptr,
        pid,
        logits_row_stride,
        correction_bias_stride,
        image_correction_bias_stride,
        image_mask_stride,
        routed_scaling_factor,
        num_experts,
        BLOCK_E,
        TOP_K,
        TOPK_BLOCK,
        RENORMALIZE,
        SCORE_FUNC,
        HAS_CORRECTION_BIAS,
        HAS_IMAGE_BIAS,
    )

    ep_rank = tl.load(ep_rank_ptr).to(tl.int32)
    valid_rank = (ep_rank >= 0) & (ep_rank < EP_WORLD_SIZE)
    if EP_CONTIGUOUS:
        per_rank = (num_experts // EP_WORLD_SIZE).to(tl.int32)
        lo = ep_rank * per_rank
        hi = lo + per_rank
        owned = valid_rank & (topk_ids >= lo) & (topk_ids < hi)
        local_ids = topk_ids - lo
    else:
        owned = valid_rank & (topk_ids >= 0) & ((topk_ids % EP_WORLD_SIZE) == ep_rank)
        local_ids = topk_ids // EP_WORLD_SIZE
    filtered_ids = tl.where(owned, local_ids, -1).to(tl.int32)
    filtered_weights = tl.where(owned, topk_weights, 0.0)

    out_base = pid * topk_row_stride + topk_offsets
    tl.store(topk_logits_ptr + out_base, topk_logits, mask=topk_mask)
    tl.store(
        topk_ids_ptr + pid * ids_row_stride + topk_offsets, filtered_ids, mask=topk_mask
    )
    tl.store(
        topk_weights_ptr + pid * weights_row_stride + topk_offsets,
        filtered_weights,
        mask=topk_mask,
    )
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


def route_topk(
    router_logits: torch.Tensor,
    topk_logits: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    renormalize: bool,
    score_func: str = "softmax",
    correction_bias: torch.Tensor | None = None,
    image_correction_bias: torch.Tensor | None = None,
    image_mask: torch.Tensor | None = None,
    num_valid_tokens: torch.Tensor | None = None,
    routed_scaling_factor: float = 1.0,
    ep_world_size: int = 1,
    ep_layout: str = "interleaved",
    ep_rank: torch.Tensor | None = None,
    _launcher=None,
) -> None:
    """Select experts into caller-owned buffers, breaking ties by larger expert ID.

    Correction tensors steer selection but do not alter selected logits. The
    Selected softmax, sigmoid, or sqrt-softplus weights receive the scale last.
    Rows at or beyond the device-side valid-token count receive ID -1 and zero
    logits and weights without reading their input logits. A slot with no
    selectable expert, because every remaining selection score is NaN, receives
    ID -1, a NaN logit and zero weight.

    When ``ep_world_size > 1`` (must be a positive integer dividing
    ``num_experts``), global expert IDs are mapped in-kernel to rank-local IDs
    according to ``ep_layout``: ``"interleaved"`` assigns global IDs satisfying
    ``id % ep_world_size == ep_rank`` to ``id // ep_world_size``, and
    ``"contiguous"`` assigns ``[ep_rank * per_rank, (ep_rank + 1) * per_rank)``
    to ``id - ep_rank * per_rank``. (``ep_layout`` selects expert ownership
    partitioning and is distinct from ``flashinfer.moe_ep.EpLayout``.)
    ``ep_rank`` must be a single-element ``int32`` tensor on the logits device
    when ``ep_world_size > 1`` and ``None`` when ``ep_world_size == 1``.
    Non-local slots are masked to ID ``-1`` and weight ``0.0`` while
    ``topk_logits`` stays unfiltered. An out-of-range ``ep_rank`` value masks
    every route slot to ID ``-1`` and weight ``0.0`` without host sync.
    """
    if router_logits.ndim != 2:
        raise ValueError(
            f"expected router_logits with rank 2, got shape {tuple(router_logits.shape)}"
        )
    if topk_logits.ndim != 2 or topk_ids.ndim != 2 or topk_weights.ndim != 2:
        raise ValueError("top-k outputs must all have rank 2")
    if topk_logits.shape != topk_ids.shape or topk_logits.shape != topk_weights.shape:
        raise ValueError(
            "top-k outputs must share a shape, got "
            f"{tuple(topk_logits.shape)}, {tuple(topk_ids.shape)}, {tuple(topk_weights.shape)}"
        )
    if router_logits.shape[0] != topk_logits.shape[0]:
        raise ValueError(
            f"router_logits batch mismatch: expected {router_logits.shape[0]}, got {topk_logits.shape[0]}"
        )
    if topk_ids.dtype != torch.int32:
        raise ValueError(f"expected topk_ids dtype int32, got {topk_ids.dtype}")
    if topk_logits.dtype != torch.float32:
        raise ValueError(f"expected topk_logits dtype float32, got {topk_logits.dtype}")
    if topk_weights.dtype != torch.float32:
        raise ValueError(
            f"expected topk_weights dtype float32, got {topk_weights.dtype}"
        )
    if not router_logits.is_cuda:
        raise ValueError("route_topk requires CUDA tensors")
    if num_valid_tokens is not None and (
        num_valid_tokens.shape != (1,)
        or num_valid_tokens.dtype != torch.int32
        or num_valid_tokens.device != router_logits.device
    ):
        raise ValueError("num_valid_tokens must be int32 [1] on the logits device")
    for tensor in (topk_logits, topk_ids, topk_weights):
        if tensor.device != router_logits.device:
            raise ValueError("top-k outputs must be on the router_logits device")
    _validate_score_options(
        router_logits,
        score_func=score_func,
        correction_bias=correction_bias,
        image_correction_bias=image_correction_bias,
        image_mask=image_mask,
    )
    if router_logits.shape[1] > 1024:
        raise ValueError(
            f"route_topk currently supports up to 1024 experts, got {router_logits.shape[1]}"
        )
    if router_logits.stride(-1) != 1:
        raise ValueError("router_logits must be contiguous in the expert dimension")
    if (
        topk_logits.stride(-1) != 1
        or topk_ids.stride(-1) != 1
        or topk_weights.stride(-1) != 1
    ):
        raise ValueError("top-k outputs must be contiguous in the top-k dimension")
    num_tokens, num_experts = router_logits.shape
    top_k = topk_logits.shape[1]
    if top_k <= 0:
        raise ValueError("top_k must be positive")
    if top_k > num_experts:
        raise ValueError(f"top_k={top_k} exceeds num_experts={num_experts}")
    if (
        isinstance(ep_world_size, bool)
        or not isinstance(ep_world_size, int)
        or ep_world_size < 1
        or num_experts % ep_world_size != 0
    ):
        raise ValueError(
            f"ep_world_size ({ep_world_size}) must be a positive integer dividing num_experts ({num_experts})"
        )
    if ep_layout not in ("interleaved", "contiguous"):
        raise ValueError(
            f"ep_layout must be 'interleaved' or 'contiguous', got {ep_layout!r}"
        )
    if ep_world_size > 1:
        if (
            ep_rank is None
            or ep_rank.shape != (1,)
            or ep_rank.dtype != torch.int32
            or ep_rank.device != router_logits.device
        ):
            raise ValueError(
                "ep_rank must be int32 [1] on the logits device when ep_world_size > 1"
            )
    elif ep_rank is not None:
        raise ValueError("ep_rank must be None when ep_world_size == 1")
    if num_tokens == 0:
        return
    block_e = triton.next_power_of_2(num_experts)
    topk_block = triton.next_power_of_2(top_k)
    args = (
        router_logits,
        topk_logits,
        topk_ids,
        topk_weights,
        correction_bias,
        image_correction_bias,
        image_mask,
        router_logits.stride(0),
        topk_logits.stride(0),
        topk_ids.stride(0),
        topk_weights.stride(0),
        correction_bias.stride(0) if correction_bias is not None else 0,
        image_correction_bias.stride(0) if image_correction_bias is not None else 0,
        image_mask.stride(0) if image_mask is not None else 0,
        float(routed_scaling_factor),
        num_experts,
        num_valid_tokens,
    )
    use_pdl = get_sm_version(router_logits.device) >= 120
    if _launcher is not None:
        from .routing_cute import CuteRouteTopKLauncher

        if isinstance(_launcher, CuteRouteTopKLauncher):
            _launcher.launch(
                router_logits,
                topk_logits,
                topk_ids,
                topk_weights,
                correction_bias,
                image_correction_bias,
                image_mask,
                num_valid_tokens,
                float(routed_scaling_factor),
            )
            return
        # Compiled Triton launchers take the full positional source signature.
        if ep_world_size > 1:
            _launcher[(num_tokens, 1, 1)](
                *args,
                ep_rank,
                block_e,
                top_k,
                topk_block,
                renormalize,
                score_func,
                correction_bias is not None,
                image_correction_bias is not None and image_mask is not None,
                num_valid_tokens is not None,
                ep_world_size,
                ep_layout == "contiguous",
                use_pdl,
            )
            return
        _launcher[(num_tokens, 1, 1)](
            *args,
            block_e,
            top_k,
            topk_block,
            renormalize,
            score_func,
            correction_bias is not None,
            image_correction_bias is not None and image_mask is not None,
            num_valid_tokens is not None,
            use_pdl,
        )
        return
    if ep_world_size > 1:
        _route_topk_ep_local_kernel[(num_tokens,)](
            *args,
            ep_rank,
            BLOCK_E=block_e,
            TOP_K=top_k,
            TOPK_BLOCK=topk_block,
            RENORMALIZE=renormalize,
            SCORE_FUNC=score_func,
            HAS_CORRECTION_BIAS=correction_bias is not None,
            HAS_IMAGE_BIAS=image_correction_bias is not None and image_mask is not None,
            HAS_VALID_TOKENS=num_valid_tokens is not None,
            EP_WORLD_SIZE=ep_world_size,
            EP_CONTIGUOUS=(ep_layout == "contiguous"),
            USE_PDL=use_pdl,
            num_warps=4 if block_e <= 512 else 8,
        )
        return
    _route_topk_kernel[(num_tokens,)](
        *args,
        BLOCK_E=block_e,
        TOP_K=top_k,
        TOPK_BLOCK=topk_block,
        RENORMALIZE=renormalize,
        SCORE_FUNC=score_func,
        HAS_CORRECTION_BIAS=correction_bias is not None,
        HAS_IMAGE_BIAS=image_correction_bias is not None and image_mask is not None,
        HAS_VALID_TOKENS=num_valid_tokens is not None,
        USE_PDL=use_pdl,
        num_warps=4 if block_e <= 512 else 8,
    )


def _validate_score_options(
    router_logits: torch.Tensor,
    *,
    score_func: str,
    correction_bias: torch.Tensor | None,
    image_correction_bias: torch.Tensor | None,
    image_mask: torch.Tensor | None,
) -> None:
    if score_func not in ("softmax", "sqrtsoftplus", "sigmoid"):
        raise ValueError(f"unsupported router score_func: {score_func!r}")
    for name, bias in (
        ("correction_bias", correction_bias),
        ("image_correction_bias", image_correction_bias),
    ):
        if bias is not None:
            if bias.ndim != 1 or bias.shape[0] != router_logits.shape[1]:
                raise ValueError(f"{name} must have shape (num_experts,)")
            if bias.dtype != torch.float32 or bias.device != router_logits.device:
                raise ValueError(f"{name} must be FP32 on the router_logits device")
    if image_mask is not None:
        if image_mask.ndim != 1 or image_mask.shape[0] != router_logits.shape[0]:
            raise ValueError("image_mask must have shape (num_tokens,)")
        if image_mask.dtype != torch.bool or image_mask.device != router_logits.device:
            raise ValueError("image_mask must be bool on the router_logits device")
