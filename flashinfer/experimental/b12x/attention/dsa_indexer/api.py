"""Prepared public surface for native paged DSA indexing."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import torch

from ..._lib.gating import default_is_supported
from ..._lib.utils.device import validate_reserve_sms
from ...preparation import FrozenMapping, Plan, require_prepared
from . import META
from ._glm_pool_kernels import _write_pool as write_glm_pool
from ._impl import clear_indexer_caches as clear_caches
from ._preparation import invocation_from_descriptors, invocation_from_tensors, plan
from .paged import PAGED_INDEX_PAGE_SIZE
from .mxfp4 import MXFP4_INDEX_PAGE_BYTES, index_mxfp4_page_bytes
from ._mxfp4_preparation import MXFP4PreparedState
from .msa import MSACaps, plan_msa, run_msa

INDEX_HEAD_DIM = 128


@dataclass(frozen=True, kw_only=True)
class Caps:
    """Capacity semantics for one immutable prepared paged DSA plan."""

    device: torch.device | str
    num_q_heads: int
    max_q_rows: int
    max_page_table_width: int
    topk: int
    mode: Literal["decode", "prefill"] = "decode"
    max_batch: int | None = None
    output_index_space: Literal["logical", "physical"] = "logical"
    route: str = "auto"
    page_size: int = PAGED_INDEX_PAGE_SIZE
    supertile_k: int = 0
    prefill_block_k: int = 256
    reserve_paged_logits: bool = False
    paged_logits_k_rows: int = 0
    score_mode: str = "dsa"
    num_idx_heads: int = 1
    cache_format: Literal["fp8", "mxfp4"] = "fp8"
    max_candidates: int = 0
    candidate_topk_blocks: int = 0
    reserve_sms: int = 0
    persistent_merge_state: bool = False

    def __post_init__(self):
        device = torch.device(self.device)
        if device.type == "cuda" and device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        object.__setattr__(self, "device", device)
        for name in (
            "num_q_heads",
            "max_q_rows",
            "max_page_table_width",
            "topk",
            "page_size",
            "num_idx_heads",
        ):
            value = int(getattr(self, name))
            if value <= 0:
                raise ValueError(f"{name} must be positive, got {value}")
            object.__setattr__(self, name, value)
        if self.mode not in ("decode", "prefill"):
            raise ValueError("mode must be decode or prefill")
        if self.output_index_space not in ("logical", "physical"):
            raise ValueError("output_index_space must be logical or physical")
        if self.route not in (
            "auto",
            "paged_fused",
            "paged_tiled",
            "packed_contiguous",
        ):
            raise ValueError("unsupported DSA route")
        object.__setattr__(
            self,
            "max_batch",
            self.max_q_rows if self.max_batch is None else max(int(self.max_batch), 1),
        )
        if self.cache_format not in ("fp8", "mxfp4"):
            raise ValueError("cache_format must be fp8 or mxfp4")
        object.__setattr__(self, "max_candidates", int(self.max_candidates))
        object.__setattr__(
            self, "candidate_topk_blocks", int(self.candidate_topk_blocks)
        )
        object.__setattr__(
            self, "persistent_merge_state", bool(self.persistent_merge_state)
        )
        validate_reserve_sms(self.reserve_sms)
        if self.cache_format == "fp8":
            if self.page_size != PAGED_INDEX_PAGE_SIZE:
                raise ValueError(
                    f"FP8 indexer requires page_size={PAGED_INDEX_PAGE_SIZE}"
                )
            if self.max_candidates or self.candidate_topk_blocks:
                raise ValueError("FP8 indexer does not support MXFP4 candidate routes")
            if self.persistent_merge_state:
                raise ValueError("FP8 indexer does not support persistent_merge_state")
            return
        if self.route not in ("auto", "paged_fused"):
            raise ValueError("MXFP4 route must be auto or paged_fused")
        index_mxfp4_page_bytes(self.page_size)
        if self.output_index_space != "logical" or self.topk != 512:
            raise ValueError("MXFP4 requires logical topk=512 output")
        if self.num_q_heads > 64 or 64 % self.num_q_heads:
            raise ValueError("MXFP4 index heads must divide 64")
        if not 0 <= self.max_candidates <= 16384:
            raise ValueError("MXFP4 max_candidates must be in [0, 16384]")
        if self.candidate_topk_blocks not in (0, 2048):
            raise ValueError("MXFP4 candidate_topk_blocks must be zero or 2048")
        if self.max_candidates and self.candidate_topk_blocks:
            raise ValueError("MXFP4 source and reindex candidates are exclusive")


@dataclass(frozen=True, kw_only=True)
class Binding:
    plan: Plan
    runtime: object
    q_fp8: torch.Tensor | None
    query_weights: torch.Tensor
    index_k_cache: torch.Tensor
    output_indices: torch.Tensor
    output_scores: torch.Tensor | None = None
    q_mxfp4: torch.Tensor | None = None
    q_scales: torch.Tensor | None = None


def bind(
    plan: Plan,
    *,
    scratch: torch.Tensor | Mapping[str, torch.Tensor] | Sequence[torch.Tensor],
    q_fp8: torch.Tensor | None = None,
    q_mxfp4: torch.Tensor | None = None,
    q_scales: torch.Tensor | None = None,
    query_weights: torch.Tensor,
    index_k_cache: torch.Tensor,
    page_table: torch.Tensor,
    cache_lengths: torch.Tensor,
    active_width: torch.Tensor | None = None,
    output_indices: torch.Tensor,
    output_scores: torch.Tensor | None = None,
    candidate_indices: torch.Tensor | None = None,
    candidate_lengths: torch.Tensor | None = None,
    candidate_output: torch.Tensor | None = None,
    candidate_output_lengths: torch.Tensor | None = None,
    score_width: int | None = None,
    request_ids: torch.Tensor | None = None,
    query_start_loc: torch.Tensor | None = None,
    persistent_merge_state: torch.Tensor | None = None,
) -> Binding:
    """Bind real tensors to a prepared FP8 or MXFP4 plan.

    FP8 selection uses the page-table extent when ``active_width`` is omitted.
    A supplied device scalar bounds scoring and must cover every row's visible
    cache length. MXFP4 selection requires the device scalar.

    For FP8 plans, ``index_k_cache`` may vary its page count (``shape[0]``)
    across repeated ``bind()`` calls (for example, when a pool
    grows), but its page width (``shape[1]``), dtype, non-overlapping 16-byte-aligned
    page strides (``stride(0) >= shape[1]``, ``stride(0) % 16 == 0``,
    ``stride(1) == 1`` matching the prepared declaration verbatim), and
    16-byte ``data_ptr`` alignment (at least the declared alignment) are hard
    runtime requirements. Changing ``stride(0)`` or lowering ``data_ptr``
    alignment requires preparing a new plan rather than rebinding in place.

    Only MXFP4 accepts request grouping metadata. Supply at most one of
    ``request_ids`` (a request row per query) and ``query_start_loc`` (query
    offsets delimiting each request).

    When the plan was prepared with ``Caps(..., persistent_merge_state=True)``
    (or ``persistent_merge_state`` in invocation metadata) and
    ``merge_state_numel(plan, device=...) > 0``, callers must pass a
    contiguous, 16-byte-aligned ``int32`` CUDA tensor of at least
    ``merge_state_numel`` elements that has been **zero-initialized once before
    first use**. The self-resetting kernel restores its state words to zero
    before returning so repeated launches and CUDA-graph replays stay clean
    without an external reset kernel.
    """
    if not isinstance(plan, Plan):
        raise TypeError("bind requires a session-prepared Plan")
    device_tensor = q_mxfp4 if q_mxfp4 is not None else q_fp8
    if device_tensor is None:
        raise ValueError("bind requires q_fp8 or q_mxfp4")
    state = require_prepared(plan, "attention.dsa_indexer", device_tensor.device)
    if isinstance(state, MXFP4PreparedState):
        if active_width is None:
            raise ValueError("MXFP4 selection requires active_width")
        if q_fp8 is not None or q_mxfp4 is None or q_scales is None:
            raise ValueError("MXFP4 prepared plan requires q_mxfp4 and q_scales only")
        runtime_binding = state.bind(
            scratch=scratch,
            q_mxfp4=q_mxfp4,
            q_scales=q_scales,
            query_weights=query_weights,
            index_k_cache=index_k_cache,
            page_table=page_table,
            cache_lengths=cache_lengths,
            active_width=active_width,
            output_indices=output_indices,
            output_scores=output_scores,
            candidate_indices=candidate_indices,
            candidate_lengths=candidate_lengths,
            candidate_output=candidate_output,
            candidate_output_lengths=candidate_output_lengths,
            score_width=score_width,
            request_ids=request_ids,
            query_start_loc=query_start_loc,
            persistent_merge_state=persistent_merge_state,
        )
        return Binding(
            plan=plan,
            runtime=runtime_binding,
            q_fp8=None,
            q_mxfp4=q_mxfp4,
            q_scales=q_scales,
            query_weights=query_weights,
            index_k_cache=index_k_cache,
            output_indices=output_indices,
            output_scores=output_scores,
        )
    if q_mxfp4 is not None or q_scales is not None:
        raise ValueError("FP8 prepared plan requires q_fp8 only")
    if request_ids is not None or query_start_loc is not None:
        raise ValueError("request grouping metadata requires an MXFP4 prepared plan")
    if persistent_merge_state is not None:
        raise ValueError("persistent_merge_state requires an MXFP4 prepared plan")
    if (active_width is None) != (plan.query.operands["active_width"] is None):
        raise ValueError("active_width presence must match the prepared declaration")
    caps = state.layout.caps
    if (
        q_fp8 is None
        or q_fp8.ndim != 3
        or tuple(q_fp8.shape[1:]) != (caps.num_q_heads, INDEX_HEAD_DIM)
        or q_fp8.dtype != torch.float8_e4m3fn
        or not q_fp8.is_contiguous()
    ):
        raise ValueError(
            "q_fp8 must be contiguous (rows, heads, 128) torch.float8_e4m3fn"
        )
    if int(q_fp8.shape[0]) > caps.max_q_rows or q_fp8.device != caps.device:
        raise ValueError("q_fp8 exceeds prepared DSA capacity or device")
    declared_cache = plan.query.operands["index_k_cache"]
    expected_page_bytes = int(declared_cache["shape"][1])
    expected_dtype = getattr(torch, declared_cache["dtype"])
    expected_strides = tuple(int(v) for v in declared_cache["strides"])
    expected_align = int(declared_cache["alignment"])
    if (
        index_k_cache.ndim != 2
        or int(index_k_cache.shape[1]) != expected_page_bytes
        or index_k_cache.dtype != expected_dtype
        or index_k_cache.device != caps.device
    ):
        raise ValueError(
            f"index_k_cache must be {declared_cache['dtype']} "
            f"(pages, {expected_page_bytes}) on {caps.device}"
        )
    if (
        int(index_k_cache.stride(1)) != 1
        or int(index_k_cache.stride(0)) < expected_page_bytes
        or int(index_k_cache.stride(0)) % 16 != 0
    ):
        raise ValueError(
            "index_k_cache must have contiguous non-overlapping pages "
            f"(stride(0) >= {expected_page_bytes}, stride(0) % 16 == 0, stride(1) == 1), "
            f"got stride {tuple(index_k_cache.stride())}"
        )
    if tuple(int(v) for v in index_k_cache.stride()) != expected_strides:
        raise ValueError(
            f"index_k_cache strides {tuple(index_k_cache.stride())} do not match "
            f"prepared FP8 DSA plan strides {expected_strides}"
        )
    req_align = max(16, int(expected_align))
    if index_k_cache.data_ptr() % req_align:
        raise ValueError(
            f"index_k_cache data_ptr must satisfy required 16-byte/prepared alignment {req_align}"
        )
    runtime = state.bind(
        scratch=scratch,
        real_page_table=page_table,
        cache_seqlens_int32=cache_lengths,
        active_width=active_width,
        expected_num_q_heads=caps.num_q_heads,
        shared_page_table=caps.shared_page_table,
        output_physical_slots=caps.output_physical_slots,
    )
    return Binding(
        plan=plan,
        runtime=runtime,
        q_fp8=q_fp8,
        query_weights=query_weights,
        index_k_cache=index_k_cache,
        output_indices=output_indices,
        output_scores=output_scores,
    )


def _mxfp4_state(plan: Plan, device: torch.device) -> MXFP4PreparedState:
    if not isinstance(plan, Plan):
        raise TypeError("MXFP4 quantization requires a session-prepared Plan")
    state = require_prepared(plan, "attention.dsa_indexer", device)
    if not isinstance(state, MXFP4PreparedState):
        raise ValueError("MXFP4 quantization requires an MXFP4 prepared plan")
    return state


def quantize_q_mxfp4(
    plan: Plan,
    query: torch.Tensor,
    *,
    q_mxfp4: torch.Tensor,
    q_scales: torch.Tensor,
    angles: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize Q with the callable retained by an MXFP4 prepared plan.

    When ``angles`` (shape ``(tokens, 64)`` float32, packed ``[cos(:32), sin(:32)]``)
    is supplied, fuses tail-64 interleaved Q-RoPE (rounded to BF16) into the CuTe quantizer.
    """
    return _mxfp4_state(plan, query.device).quantize_query(
        query, q_mxfp4=q_mxfp4, q_scales=q_scales, angles=angles
    )


def quantize_write_index_k_mxfp4(
    plan: Plan,
    keys: torch.Tensor,
    *,
    index_k_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
) -> torch.Tensor:
    """Write K through the prepared MXFP4 paged-writer callable."""
    return _mxfp4_state(plan, keys.device).write_index_keys(
        keys, index_k_cache=index_k_cache, slot_mapping=slot_mapping
    )


def scratch_specs(plan: Plan, *, device: torch.device):
    """Return scratch requirements for an already prepared DSA plan."""
    if not isinstance(plan, Plan):
        raise TypeError("scratch_specs requires a session-prepared Plan")
    state = require_prepared(plan, "attention.dsa_indexer", device)
    return state.layout.scratch_specs()


def merge_state_numel(plan: Plan, *, device: torch.device) -> int:
    """Return int32 element count for caller-owned ``persistent_merge_state``, or 0 if unused.

    When non-zero and the plan was prepared with ``Caps(..., persistent_merge_state=True)``,
    allocate ``torch.zeros((numel,), dtype=torch.int32, device=device)`` (16-byte aligned,
    zero-initialized once before first use) and pass it as ``persistent_merge_state`` to
    :func:`bind`. MultiQuery plans do not use cooperative merge state and return ``0``.
    """
    if not isinstance(plan, Plan):
        raise TypeError("merge_state_numel requires a session-prepared Plan")
    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is None:
        dev = torch.device("cuda", torch.cuda.current_device())
    state = require_prepared(plan, "attention.dsa_indexer", dev)
    if isinstance(state, MXFP4PreparedState):
        return state.merge_state_numel
    return 0


def run(binding: Binding) -> torch.Tensor:
    if not isinstance(binding, Binding):
        raise TypeError("binding must be dsa_indexer.Binding")
    state = require_prepared(
        binding.plan,
        "attention.dsa_indexer",
        (binding.q_mxfp4 if binding.q_mxfp4 is not None else binding.q_fp8).device,
    )
    if isinstance(state, MXFP4PreparedState):
        return state.run(binding.runtime)
    from ._ops import select

    runtime = binding.runtime
    select(
        binding.q_fp8,
        binding.query_weights,
        binding.index_k_cache,
        runtime.real_page_table,
        runtime.cache_seqlens_int32,
        runtime.active_width,
        runtime.schedule_metadata,
        runtime.scratch.shared_scratch,
        binding.output_indices,
        binding.output_scores,
        binding.plan.handle,
    )
    return binding.output_indices


def is_supported(device=None) -> bool:
    return default_is_supported(device, requires=META.requires)


__all__ = [
    "MSACaps",
    "plan_msa",
    "run_msa",
    "Caps",
    "Plan",
    "Binding",
    "plan",
    "bind",
    "run",
    "scratch_specs",
    "merge_state_numel",
    "invocation_from_descriptors",
    "invocation_from_tensors",
    "quantize_q_mxfp4",
    "quantize_write_index_k_mxfp4",
    "index_mxfp4_page_bytes",
    "MXFP4_INDEX_PAGE_BYTES",
    "INDEX_HEAD_DIM",
    "PAGED_INDEX_PAGE_SIZE",
    "write_glm_pool",
    "is_supported",
    "clear_caches",
]
