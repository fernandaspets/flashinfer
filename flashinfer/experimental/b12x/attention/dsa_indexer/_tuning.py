"""Preparation tuning contract for native DSA indexer execution."""

from __future__ import annotations

import os
from dataclasses import dataclass, field, replace

from b12x._lib.utils.device import validate_active_sm_count, validate_reserve_sms
from b12x.preparation import DeviceIdentity, FrozenMapping
from b12x.preparation._efficiency import (
    capture_autotune_effort,
)
from b12x.preparation.tuning import (
    Knob,
    ParameterBinding,
    ParameterSpace,
    TuningContract,
)

from ._mxfp4_tuning import (
    FusedMXFP4Config,
    configuration_values,
    default_fused_config,
    device_compute_capability,
    effective_device_sms,
    is_sm121_device,
    resolve_mxfp4_serial_merge,
    small_output_config,
)

FUSED_MERGE_AUTO = "auto"
FUSED_MERGE_COOPERATIVE = "cooperative"
FUSED_MERGE_SERIAL = "serial"
FUSED_MERGE_CHOICES = (FUSED_MERGE_AUTO, FUSED_MERGE_COOPERATIVE, FUSED_MERGE_SERIAL)
_BACKEND = "native"


@dataclass(frozen=True, kw_only=True)
class DsaIndexerQuery:
    source_layout: str
    mode: str
    dtype: str
    kv_dtype: str
    num_q_heads: int
    num_idx_heads: int
    max_q_rows: int
    max_k_rows: int
    top_k: int
    page_size: int
    score_mode: str
    shared_page_table: bool
    max_page_table_width: int
    route: str
    output_physical_slots: bool
    supertile_k: int
    prefill_block_k: int
    reserve_paged_logits: bool
    paged_logits_k_rows: int
    operands: FrozenMapping
    cache_format: str = "fp8"
    max_candidates: int = 0
    candidate_topk_blocks: int = 0
    reserve_sms: int = 0
    active_sm_count: int = 0
    autotune_effort: str = field(default_factory=capture_autotune_effort)


@dataclass(frozen=True, kw_only=True)
class DsaIndexerConfig:
    backend: str
    fused_merge: str = FUSED_MERGE_AUTO
    mxfp4: FusedMXFP4Config | None = None

    @classmethod
    def from_config(cls, payload: FrozenMapping) -> "DsaIndexerConfig":
        if set(payload) != {"backend", "fused_merge", "mxfp4"}:
            raise ValueError(
                "DSA indexer config requires backend, fused_merge and mxfp4"
            )
        fused = payload["mxfp4"]
        return cls(
            backend=payload["backend"],
            fused_merge=payload["fused_merge"],
            mxfp4=None if fused is None else FusedMXFP4Config.from_config(fused),
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "backend": self.backend,
            "fused_merge": self.fused_merge,
            "mxfp4": None if self.mxfp4 is None else self.mxfp4.to_dict(),
        }


def _encode_query(query: DsaIndexerQuery) -> dict[str, object]:
    if not isinstance(query, DsaIndexerQuery):
        raise TypeError("query must be DsaIndexerQuery")
    return {name: getattr(query, name) for name in DsaIndexerQuery.__dataclass_fields__}


def _encode_config(config: DsaIndexerConfig) -> dict[str, object]:
    if not isinstance(config, DsaIndexerConfig):
        raise TypeError("config must be DsaIndexerConfig")
    return config.to_dict()


def _validate_query(query: DsaIndexerQuery, _device: DeviceIdentity | None) -> None:
    if not isinstance(query, DsaIndexerQuery):
        raise TypeError("query must be DsaIndexerQuery")
    validate_reserve_sms(query.reserve_sms, name="DSA reserve_sms")
    validate_active_sm_count(query.active_sm_count, name="DSA active_sm_count")
    if _device is not None:
        if query.active_sm_count > int(_device.sm_count):
            raise ValueError("DSA active_sm_count exceeds device SM count")
        effective_device_sms(query, _device)
    elif query.active_sm_count > 0:
        effective_device_sms(query, None)
    if query.source_layout not in ("paged", "contiguous"):
        raise ValueError("unsupported DSA source layout")
    if query.mode not in ("decode", "prefill"):
        raise ValueError("unsupported DSA mode")
    if query.route not in ("auto", "paged_fused", "paged_tiled", "packed_contiguous"):
        raise ValueError("unsupported DSA route")
    if query.page_size <= 0 or query.max_q_rows <= 0 or query.top_k <= 0:
        raise ValueError("DSA capacities must be positive")
    if not isinstance(query.operands, FrozenMapping):
        raise TypeError("DSA declarations require immutable operand metadata")
    if query.cache_format not in ("fp8", "mxfp4"):
        raise ValueError("unsupported DSA cache format")
    if query.cache_format == "mxfp4":
        if query.route not in ("auto", "paged_fused"):
            raise ValueError("MXFP4 route must be auto or paged_fused")
        if (
            query.top_k != 512
            or query.page_size % 8
            or not 0 < query.max_k_rows < 2**31
        ):
            raise ValueError(
                "MXFP4 requires logical top-k=512 and a positive page size"
            )
        if query.num_q_heads <= 0 or query.num_q_heads > 64 or 64 % query.num_q_heads:
            raise ValueError("MXFP4 index heads must divide 64")
        if (
            not 0 <= query.max_candidates <= 16384
            or query.candidate_topk_blocks not in (0, 2048)
        ):
            raise ValueError("unsupported MXFP4 candidate capacity")
        if query.max_candidates and query.candidate_topk_blocks:
            raise ValueError("MXFP4 source and reindex candidates are exclusive")


def _requires_multiquery_dense(query: DsaIndexerQuery) -> bool:
    """Return True when a dense MXFP4 query requires the multi-query path.

    Explicit ``request_ids`` / ``query_start_loc`` mappings or compact
    request-indexed page tables (``1 < pt_rows != max_q_rows``) cannot run on
    the single-query ``DSAFusedIndexerKernel``; tuning and validation must stay
    within the canonical ``default_fused_config(..., ctas_per_row=...)`` space
    that dispatches to ``MultiQueryFusedMXFP4``.
    """
    if (
        query.cache_format != "mxfp4"
        or query.candidate_topk_blocks
        or query.max_candidates
    ):
        return False
    if query.max_q_rows < 2 or query.max_page_table_width * query.page_size <= 512:
        return False
    if (
        query.operands.get("request_ids") is not None
        or query.operands.get("query_start_loc") is not None
    ):
        return True
    pt = query.operands.get("page_table")
    if pt is not None:
        pt_rows = int(pt["shape"][0])
        pt_strides = pt.get("strides")
        if (
            pt_rows != 1
            and (pt_strides is None or int(pt_strides[0]) != 0)
            and pt_rows != query.max_q_rows
        ):
            return True
    return False


def _validate_config(query, config: DsaIndexerConfig, _device) -> None:
    if not isinstance(config, DsaIndexerConfig):
        raise TypeError("config must be DsaIndexerConfig")
    if config.backend != _BACKEND:
        raise ValueError(
            f"unsupported attention.dsa_indexer backend {config.backend!r}"
        )
    if config.fused_merge not in FUSED_MERGE_CHOICES:
        raise ValueError(f"unsupported fused_merge {config.fused_merge!r}")

    if query.cache_format == "mxfp4":
        if not isinstance(config.mxfp4, FusedMXFP4Config):
            raise ValueError("MXFP4 requires a fused configuration")
        fused = config.mxfp4
        eff_sms = effective_device_sms(query, _device)
        serial = resolve_mxfp4_serial_merge(query, config, eff_sms)
        if query.candidate_topk_blocks and (
            config.fused_merge != FUSED_MERGE_AUTO
            or fused
            != FusedMXFP4Config(
                ctas_per_row=fused.ctas_per_row,
                mxfp4_mq_q_tile=fused.mxfp4_mq_q_tile,
            )
        ):
            raise ValueError("hierarchical MXFP4 supports only CTA configuration")
        if _requires_multiquery_dense(query) and (
            config.fused_merge != FUSED_MERGE_AUTO
            or replace(fused, mxfp4_mq_q_tile=0)
            != default_fused_config(query, _device, ctas_per_row=fused.ctas_per_row)
        ):
            raise ValueError(
                "explicit request-mapped dense MXFP4 supports only canonical multi-query CTA configurations"
            )
        width = query.max_candidates or query.max_page_table_width * query.page_size
        if fused.mxfp4_mq_q_tile != 0:
            min_q_tile_rows = (
                18 * eff_sms + 1
                if is_sm121_device(_device) and fused.mxfp4_mq_q_tile in (8, 9, 10, 11)
                else 3072
            )
            if (
                config.fused_merge != FUSED_MERGE_AUTO
                or query.max_q_rows < min_q_tile_rows
                or query.num_q_heads > 32
                or query.max_candidates
                or width <= 512
                or replace(fused, mxfp4_mq_q_tile=0)
                != default_fused_config(query, _device, ctas_per_row=fused.ctas_per_row)
            ):
                raise ValueError(
                    "mxfp4_mq_q_tile override (8..14) requires wide prefill "
                    f"(max_q_rows >= {min_q_tile_rows}, num_q_heads <= 32, canonical multiquery config)"
                )
        if fused.mxfp4_small_output and (
            config.fused_merge != FUSED_MERGE_AUTO
            or fused
            != small_output_config(
                width,
                aligned_q=fused.mxfp4_aligned_q,
                ordered_output=fused.ordered_output,
            )
        ):
            raise ValueError(
                "small-output MXFP4 requires canonical fixed geometry and neutral streaming options"
            )
        if fused.grid_layout == "row_major" and (
            query.max_q_rows > 65535 or fused.ctas_per_row > 2**31 - 1
        ):
            raise ValueError("row-major MXFP4 grid exceeds CUDA dimension limits")
        if fused.grid_layout == "slice_major" and (
            fused.ctas_per_row > 65535 or query.max_q_rows > 2**31 - 1
        ):
            raise ValueError("slice-major MXFP4 grid exceeds CUDA dimension limits")
        if (
            fused.grid_layout == "flat"
            and query.max_q_rows * fused.ctas_per_row > 2**31 - 1
        ):
            raise ValueError("flat MXFP4 grid exceeds CUDA dimension limits")
        if fused.mxfp4_merge_bits == 16 and (serial or fused.ctas_per_row == 1):
            raise ValueError("16-bit MXFP4 merge requires a cooperative multi-CTA grid")
        if fused.mxfp4_merge_bits == 8 and (
            fused.mxfp4_histogram_count_bits != 16 or fused.mxfp4_histogram_bitmap
        ):
            raise ValueError(
                "cooperative histogram policies require 16-bit MXFP4 merge"
            )
        if fused.mxfp4_serial_state_words == 2 and not serial:
            raise ValueError("compact MXFP4 state requires a statically serial grid")
        if fused.mxfp4_aligned_q and any(
            query.operands.get(name) is None or query.operands[name]["alignment"] < 4
            for name in ("q_mxfp4", "q_scales")
        ):
            raise ValueError(
                "aligned MXFP4 loads require declared four-byte Q and scale alignment"
            )
        if fused.vector_output_pairs and (
            query.max_k_rows > 65536
            or any(
                query.operands.get(name) is None
                or query.operands[name]["alignment"] < 8
                for name in ("output_indices", "output_scores")
            )
        ):
            raise ValueError(
                "paired output stores require eight-byte outputs and bounded positions"
            )
        if fused.mxfp4_partition_count != 1 and query.num_q_heads != 32:
            raise ValueError("private MXFP4 partitions require 32 query heads")
        if fused.mxfp4_small_output and (width > 512 or fused.ctas_per_row != 1):
            raise ValueError(
                "small MXFP4 output requires one CTA and capacity at most512"
            )
        if fused.ctas_per_row > max(1, (width + 511) // 512):
            raise ValueError("MXFP4 CTA count exceeds score tiles")
        if not query.candidate_topk_blocks:
            from ._mxfp4_preparation import _kernel

            _kernel(query, config, _device, sms=eff_sms)
    elif config.mxfp4 is not None:
        raise ValueError("MXFP4 fused configuration requires the MXFP4 cache recipe")


def _default(query, device) -> DsaIndexerConfig:
    return DsaIndexerConfig(
        backend=_BACKEND,
        mxfp4=default_fused_config(query, device)
        if query.cache_format == "mxfp4"
        else None,
    )


def _tuning_ctas(query: DsaIndexerQuery, device: DeviceIdentity | None) -> int:
    from .fused_indexer import resolve_fused_indexer_path
    from .kernel import _num_q_head_tiles

    if query.source_layout != "paged" or query.route in (
        "paged_tiled",
        "packed_contiguous",
    ):
        return 0
    if query.shared_page_table or query.mode == "prefill":
        if query.route == "paged_fused":
            raise ValueError("fused paged DSA is decode-only")
        return 0
    if device is None:
        raise ValueError("paged DSA tuning requires a device identity")
    supported = (
        os.getenv("B12X_FUSED_INDEXER", "1") != "0"
        and resolve_fused_indexer_path(
            topk=query.top_k,
            num_rows=query.max_q_rows,
            width=query.max_page_table_width * query.page_size,
            num_heads=query.num_q_heads,
            compute_capability=device.compute_capability,
        )
        and _num_q_head_tiles(query.num_q_heads) in (1, 2, 4)
    )
    if not supported:
        if query.route == "paged_fused":
            raise ValueError("fused paged DSA is unavailable for this query")
        return 0
    eff_sms = effective_device_sms(query, device)
    return max(1, min(query.max_page_table_width, eff_sms // max(1, query.max_q_rows)))


def _equivalence(query, device, config):
    if query.cache_format == "mxfp4":
        eff_sms = effective_device_sms(query, device)
        serial = (
            config.fused_merge == "serial"
            or query.max_q_rows * config.mxfp4.ctas_per_row
            > eff_sms * config.mxfp4.mxfp4_coop_residency
        )
        if query.candidate_topk_blocks:
            return {
                "hierarchical_ctas": config.mxfp4.ctas_per_row,
                "mxfp4_mq_q_tile": config.mxfp4.mxfp4_mq_q_tile,
            }
        return FrozenMapping(
            {
                "merge": "serial" if serial else "cooperative",
                "mxfp4": config.mxfp4.to_dict(),
            }
        )
    from .fused_indexer import resolve_fused_merge_threshold

    return resolve_fused_merge_threshold(
        config.fused_merge,
        ctas_per_group=_tuning_ctas(query, device),
        num_heads=query.num_q_heads,
        topk=query.top_k,
    )


_MAX_PREFILL_PARTIAL_SCRATCH_BYTES = 128 * 1024 * 1024


def _partial_bytes_per_cta(query) -> int:
    from ._mxfp4_preparation import (
        _MAX_MQ_HIER_BLOCKS,
        _MAX_MQ_HIER_BLOCK_ELEMENTS,
        _explicit_request_page_table,
        _single_row_page_table,
    )

    rows = query.max_q_rows
    if query.candidate_topk_blocks:
        width = query.max_page_table_width * query.page_size
        max_blocks = max(1, (width + 7) // 8)
        if (
            max_blocks <= _MAX_MQ_HIER_BLOCKS
            and rows * max_blocks <= _MAX_MQ_HIER_BLOCK_ELEMENTS
            and rows >= 2
            and not (
                rows < 16
                and _single_row_page_table(query)
                and not _explicit_request_page_table(query)
            )
        ):
            return rows * (512 * 6 + 4)
        return rows * (2560 * 8 + 8)
    return rows * 512 * 8


def _parameters(query, device):
    choices = (None,)
    if query.cache_format == "mxfp4":
        from ._mxfp4_tuning import default_ctas, multiquery_ctas, multiquery_q_tile

        eff_sms = effective_device_sms(query, device)
        width = query.max_candidates or query.max_page_table_width * query.page_size
        tiles = max(1, (width + 511) // 512)
        def_c = default_ctas(query.max_q_rows, width, eff_sms)
        requires_mq_dense = _requires_multiquery_dense(query)
        cta_values = configuration_values(query, device, sms=eff_sms)
        if requires_mq_dense:
            from ._mxfp4_preparation import (
                _query_multiquery_num_groups,
                _query_num_requests,
                _query_request_aligned,
            )

            num_req = _query_num_requests(query)
            req_aligned = _query_request_aligned(query)
            mq_qt = multiquery_q_tile(
                query.max_q_rows,
                query.num_q_heads,
                width=width,
                sms=eff_sms,
                num_requests=num_req,
                request_aligned=req_aligned,
                compute_capability=device_compute_capability(device),
            )
            mq_cap = multiquery_ctas(
                query.max_q_rows,
                width,
                eff_sms,
                mq_qt,
                num_groups=_query_multiquery_num_groups(query, mq_qt),
            )
            max_c = (
                1
                if mq_cap == 1
                else (max(mq_cap, 4) if query.max_q_rows >= 512 else mq_cap)
            )
            cta_values = tuple(c for c in cta_values if c == def_c or c <= max_c)
        elif query.max_q_rows >= 512 and not query.max_candidates:
            mq_qt = multiquery_q_tile(
                query.max_q_rows,
                query.num_q_heads,
                width=width,
                hierarchical=bool(query.candidate_topk_blocks),
                sms=eff_sms,
                compute_capability=device_compute_capability(device),
            )
            mq_cap = multiquery_ctas(
                query.max_q_rows,
                width,
                eff_sms,
                mq_qt,
                hierarchical=bool(query.candidate_topk_blocks),
            )
            if mq_cap == 1:
                cta_values = tuple(sorted({1, def_c}))
            else:
                prefill_splits = tuple(c for c in (1, 2, 4, 8) if c <= tiles)
                cta_values = tuple(
                    sorted({def_c, *prefill_splits, *(c for c in cta_values if c <= 8)})
                )
        max_scratch_ctas = max(
            1, _MAX_PREFILL_PARTIAL_SCRATCH_BYTES // _partial_bytes_per_cta(query)
        )
        cta_values = tuple(
            c for c in cta_values if c in (1, def_c) or c <= max_scratch_ctas
        )
        configs = []
        for ctas in cta_values:
            base = default_fused_config(query, device, ctas_per_row=ctas, sms=eff_sms)
            if query.candidate_topk_blocks or requires_mq_dense:
                configs.append(FrozenMapping(base.to_dict()))
                continue
            for schedule in ("contiguous", "cyclic") if ctas > 1 else ("contiguous",):
                grids = (
                    ("flat", "row_major", "slice_major")
                    if query.max_q_rows <= 65535
                    and ctas <= 65535
                    and query.max_q_rows * ctas <= 2**31 - 1
                    else (base.grid_layout,)
                )
                for grid in grids:
                    configs.append(
                        FrozenMapping(
                            replace(
                                base, tile_schedule=schedule, grid_layout=grid
                            ).to_dict()
                        )
                    )
        if not query.candidate_topk_blocks and not requires_mq_dense:
            base = default_fused_config(query, device, ctas_per_row=def_c, sms=eff_sms)
            variants = [
                replace(base, mxfp4_warp_weights=not base.mxfp4_warp_weights),
                replace(base, mxfp4_query_offset_mode=1),
                replace(base, mxfp4_query_offset_mode=2),
                replace(base, ordered_output=False, vector_output_pairs=False),
            ]
            if query.max_candidates:
                variants.append(replace(base, mxfp4_unsigned_candidate_pages=True))
            if base.ctas_per_row > 1:
                variants.append(replace(base, state_reset_pdl=False))
                if query.max_q_rows * base.ctas_per_row <= eff_sms:
                    variants.append(
                        replace(
                            base, mxfp4_merge_bits=16, mxfp4_histogram_count_bits=32
                        )
                    )
                    if base.ctas_per_row * 512 <= 8192:
                        variants.extend(
                            (
                                replace(base, mxfp4_merge_bits=16),
                                replace(
                                    base,
                                    mxfp4_merge_bits=16,
                                    mxfp4_histogram_bitmap=True,
                                ),
                            )
                        )
            if base.mxfp4_serial_state_words == 2:
                variants.append(replace(base, mxfp4_serial_state_words=8968))
            if base.mxfp4_aligned_q:
                variants.append(replace(base, mxfp4_aligned_q=False))
            if query.max_k_rows <= 65536 and all(
                query.operands.get(name) is not None
                and query.operands[name]["alignment"] >= 8
                for name in ("output_indices", "output_scores")
            ):
                variants.append(replace(base, vector_output_pairs=True))
            if query.num_q_heads == 32:
                for partitions in (2, 4):
                    for batch in (1, 2):
                        for cutoff in (
                            ("local",)
                            if partitions == 2
                            else ("local", "shared", "shared_compact")
                        ):
                            variants.append(
                                replace(
                                    base,
                                    tile_schedule="contiguous",
                                    mxfp4_partition_count=partitions,
                                    mxfp4_score_batch_tiles=batch,
                                    mxfp4_cutoff_strategy=cutoff,
                                )
                            )
            if (
                base.ctas_per_row == 1
                and (query.max_candidates or query.max_k_rows) <= 512
            ):
                variants.append(
                    small_output_config(
                        query.max_candidates or query.max_k_rows,
                        aligned_q=base.mxfp4_aligned_q,
                    )
                )
            for passes in (1, 2, 4):
                variants.append(
                    replace(base, mxfp4_threads=512, mxfp4_score_passes=passes)
                )
                variants.append(
                    replace(
                        base,
                        mxfp4_threads=512,
                        mxfp4_score_passes=passes,
                        mxfp4_compact_shared=True,
                    )
                )
            for ctas in cta_values:
                if eff_sms < query.max_q_rows * ctas <= eff_sms * 2:
                    variants.append(
                        replace(
                            default_fused_config(
                                query, device, ctas_per_row=ctas, sms=eff_sms
                            ),
                            mxfp4_threads=512,
                            mxfp4_compact_shared=True,
                            mxfp4_coop_residency=2,
                            mxfp4_score_passes=2,
                            mxfp4_serial_state_words=8968,
                        )
                    )
            if is_sm121_device(device):
                sm121_default = default_fused_config(query, device, sms=eff_sms)
                if sm121_default != base:
                    variants.append(sm121_default)
            configs.extend(FrozenMapping(config.to_dict()) for config in variants)
        if (
            is_sm121_device(device)
            and query.num_q_heads <= 32
            and not query.max_candidates
            and width > 512
            and query.max_q_rows > 18 * eff_sms
        ):
            from ._mxfp4_preparation import (
                _multiquery_hierarchical_spec,
                _query_num_requests,
                _query_request_aligned,
            )

            base = default_fused_config(query, device, sms=eff_sms)
            if query.candidate_topk_blocks:
                hier_spec = _multiquery_hierarchical_spec(
                    query,
                    DsaIndexerConfig(
                        backend=_BACKEND, fused_merge=FUSED_MERGE_AUTO, mxfp4=base
                    ),
                    device,
                    sms=eff_sms,
                )
                default_qt = None if hier_spec is None else hier_spec[0]
            else:
                default_qt = multiquery_q_tile(
                    query.max_q_rows,
                    query.num_q_heads,
                    width=width,
                    hierarchical=False,
                    sms=eff_sms,
                    num_requests=_query_num_requests(query),
                    request_aligned=_query_request_aligned(query),
                    compute_capability=device_compute_capability(device),
                )
            if default_qt is not None:
                for q_tile in (8, 9, 10, 11):
                    if q_tile != default_qt:
                        configs.append(
                            FrozenMapping(
                                replace(base, mxfp4_mq_q_tile=q_tile).to_dict()
                            )
                        )
        choices = tuple(dict.fromkeys(configs))

    def proven_variants(p):
        # Sixteen-bit merges, two-way partitions, batched score tiles, compact
        # shared cutoffs, four score passes and unordered output never came
        # within 2% of a winner; the audit still races them.
        fused = p["mxfp4"]
        return fused is None or (
            fused["mxfp4_merge_bits"] == 8
            and fused["mxfp4_partition_count"] != 2
            and fused["mxfp4_score_batch_tiles"] == 1
            and fused["mxfp4_cutoff_strategy"] != "shared_compact"
            and fused["mxfp4_score_passes"] != 4
            and fused["ordered_output"]
        )

    return ParameterSpace.create(
        TUNING.knobs,
        values={
            "backend": (_BACKEND,),
            "fused_merge": (FUSED_MERGE_AUTO,),
            "mxfp4": choices,
        },
        efficiency_predicates=(proven_variants,),
        autotune_effort=query.autotune_effort,
    )


TUNING = TuningContract(
    component_id="attention.dsa_indexer",
    query_schema_version=25,
    config_schema_version=25,
    query_fields=frozenset(DsaIndexerQuery.__dataclass_fields__),
    config_fields=frozenset(DsaIndexerConfig.__dataclass_fields__),
    encode_query=_encode_query,
    encode_config=_encode_config,
    decode_config=DsaIndexerConfig.from_config,
    validate_query=_validate_query,
    validate_config=_validate_config,
    default_config=_default,
    knobs=(
        Knob(name="backend", values=(_BACKEND,), binding=ParameterBinding.COMPILE),
        Knob(name="fused_merge", values=None, binding=ParameterBinding.COMPILE),
        Knob(name="mxfp4", values=None, binding=ParameterBinding.COMPILE),
    ),
    candidate_contract_version=18,
    equivalence_key=_equivalence,
    parameters=_parameters,
    materialize=lambda query, device, choice: DsaIndexerConfig.from_config(choice),
)

__all__ = [
    "DsaIndexerConfig",
    "DsaIndexerQuery",
    "TUNING",
    "FUSED_MERGE_AUTO",
    "FUSED_MERGE_CHOICES",
    "FUSED_MERGE_COOPERATIVE",
    "FUSED_MERGE_SERIAL",
]
