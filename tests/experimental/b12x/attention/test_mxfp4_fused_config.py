"""Typed constructor choices and their explicit compilation facts."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from b12x.attention.dsa_indexer._mxfp4_tuning import FusedMXFP4Config, default_ctas
from b12x.attention.dsa_indexer.fused_indexer import DSAFusedIndexerKernel
from b12x.preparation import FrozenMapping


@pytest.mark.parametrize("keyword", ["request_ids", "query_start_loc"])
@pytest.mark.parametrize("cache_format", ["fp8", "mxfp4"])
def test_public_bind_request_metadata(keyword, cache_format, monkeypatch):
    from b12x.attention.dsa_indexer import api

    tensor = torch.zeros(1, dtype=torch.int32)
    metadata = torch.tensor([0, 1], dtype=torch.int32)
    plan = Mock(spec=api.Plan)
    state = Mock(spec=api.MXFP4PreparedState) if cache_format == "mxfp4" else Mock()
    monkeypatch.setattr(api, "require_prepared", Mock(return_value=state))

    args = dict(
        scratch=tensor,
        query_weights=tensor,
        index_k_cache=tensor,
        page_table=tensor,
        cache_lengths=tensor,
        active_width=tensor,
        output_indices=tensor,
    )
    if cache_format == "fp8":
        with pytest.raises(ValueError, match="request grouping metadata requires"):
            api.bind(plan, q_fp8=tensor, **args, **{keyword: metadata})
        state.bind.assert_not_called()
    else:
        binding = api.bind(
            plan, q_mxfp4=tensor, q_scales=tensor, **args, **{keyword: metadata}
        )
        assert state.bind.call_args.kwargs[keyword] is metadata
        assert binding.runtime is state.bind.return_value


def test_config_codec_preserves_each_concrete_choice():
    config = FusedMXFP4Config(
        ctas_per_row=8,
        tile_schedule="cyclic",
        grid_layout="slice_major",
        state_reset_pdl=True,
        mxfp4_warp_weights=True,
        mxfp4_aligned_q=True,
        mxfp4_query_offset_mode=2,
        mxfp4_unsigned_candidate_pages=True,
        mxfp4_merge_bits=16,
        mxfp4_histogram_count_bits=32,
        mxfp4_threads=512,
        mxfp4_score_passes=4,
        mxfp4_coop_residency=2,
        mxfp4_compact_shared=True,
    )
    assert FusedMXFP4Config.from_config(FrozenMapping(config.to_dict())) == config
    with pytest.raises(ValueError, match="fields"):
        FusedMXFP4Config.from_config({**config.to_dict(), "unknown": True})


@pytest.mark.parametrize(
    "field,value",
    (
        ("ctas_per_row", False),
        ("grid_layout", "unknown"),
        ("tile_schedule", "unknown"),
        ("ordered_output", 1),
        ("mxfp4_query_offset_mode", True),
        ("mxfp4_merge_bits", 12),
    ),
)
def test_invalid_constructor_choices_are_rejected(field, value):
    with pytest.raises((TypeError, ValueError)):
        FusedMXFP4Config(**{**dict(ctas_per_row=1), field: value})


def test_constructor_facts_include_resolved_geometry_and_load_policy():
    base = FusedMXFP4Config(ctas_per_row=2)
    values = []
    for config in (
        base,
        replace(base, mxfp4_warp_weights=True),
        replace(base, grid_layout="slice_major"),
        replace(
            base, mxfp4_threads=512, mxfp4_score_passes=4, mxfp4_compact_shared=True
        ),
        replace(
            base,
            mxfp4_partition_count=4,
            mxfp4_score_batch_tiles=2,
            mxfp4_cutoff_strategy="shared_compact",
        ),
    ):
        kernel = DSAFusedIndexerKernel(
            num_heads_static=32,
            topk=512,
            num_sms=188,
            max_seq_capacity=32768,
            mxfp4=True,
            page_size=128,
            score_width=32768,
            **config.constructor_options(),
        )
        facts = dict(kernel.constructor_config)
        for name, value in config.constructor_options().items():
            assert facts[name] == value
        values.append(kernel.constructor_config)
    assert len(set(values)) == 5


def test_wave_backup_preserves_four_and_eight_tile_partitions():
    assert default_ctas(64, 32768, 188) == 8
    assert default_ctas(128, 32768, 188) == 16
    assert default_ctas(128, 16384, 188) == 4


@pytest.mark.parametrize("pt_rows,uses_multiquery", [(1, False), (2, True), (8, False)])
def test_speculative_decode_multiquery_requires_compact_request_rows(
    pt_rows, uses_multiquery
):
    from b12x.attention.dsa_indexer._mxfp4_preparation import _multiquery_dense_spec
    from b12x.attention.dsa_indexer._tuning import TUNING

    device = SimpleNamespace(sm_count=188)
    query = SimpleNamespace(
        max_q_rows=8,
        max_page_table_width=512,
        page_size=128,
        num_q_heads=64,
        cache_format="mxfp4",
        candidate_topk_blocks=0,
        max_candidates=0,
        operands=FrozenMapping({"page_table": {"shape": (pt_rows, 512)}}),
    )
    config = TUNING.default_config(query, device)
    spec = _multiquery_dense_spec(query, config, SimpleNamespace(identity=device))
    assert (spec is not None) is uses_multiquery


def test_multiquery_q_tile_requires_shared_pages_32_heads_and_wave_neutrality():
    from b12x.attention.dsa_indexer._mxfp4_preparation import (
        _multiquery_dense_spec,
        _multiquery_hierarchical_spec,
    )
    from b12x.attention.dsa_indexer._tuning import TUNING

    dev170 = SimpleNamespace(sm_count=170)
    dev48 = SimpleNamespace(sm_count=48)

    def make_query(rows, heads, pt_rows, width=57344, hier=False):
        return SimpleNamespace(
            max_q_rows=rows,
            max_page_table_width=width // 64,
            page_size=64,
            num_q_heads=heads,
            cache_format="mxfp4",
            candidate_topk_blocks=2048 if hier else 0,
            max_candidates=0,
            operands=FrozenMapping({"page_table": {"shape": (pt_rows, width // 64)}}),
        )

    # H=32 with shared pages uses q_tile=8, ctas=1 only when wave-neutral (1024, 2048).
    for rows, expected in [
        (1024, (8, 1)),
        (1536, (4, 3)),
        (2048, (8, 1)),
        (4096, (4, 1)),
    ]:
        q = make_query(rows, heads=32, pt_rows=2)
        cfg = TUNING.default_config(q, dev170)
        assert (
            _multiquery_dense_spec(q, cfg, SimpleNamespace(identity=dev170)) == expected
        )
        qh = make_query(rows, heads=32, pt_rows=2, hier=True)
        cfgh = TUNING.default_config(qh, dev170)
        assert (
            _multiquery_hierarchical_spec(qh, cfgh, SimpleNamespace(identity=dev170))[
                :2
            ]
            == expected
        )

    # Broadcast page_table (pt_rows=1) also shares pages at H=32, M=2048.
    q_bcast = make_query(2048, heads=32, pt_rows=1)
    assert _multiquery_dense_spec(
        q_bcast,
        TUNING.default_config(q_bcast, dev170),
        SimpleNamespace(identity=dev170),
    ) == (8, 1)

    # H=64, per-row page tables, thinly shared tables (pt_rows*8 > rows), and <64-SM devices
    # stay on q_tile=4.
    q_h64 = make_query(2048, heads=64, pt_rows=2)
    assert _multiquery_dense_spec(
        q_h64, TUNING.default_config(q_h64, dev170), SimpleNamespace(identity=dev170)
    ) == (4, 2)
    q_per_row = make_query(2048, heads=32, pt_rows=2048)
    assert _multiquery_dense_spec(
        q_per_row,
        TUNING.default_config(q_per_row, dev170),
        SimpleNamespace(identity=dev170),
    ) == (4, 2)
    q_thin = make_query(1024, heads=32, pt_rows=512)
    assert _multiquery_dense_spec(
        q_thin, TUNING.default_config(q_thin, dev170), SimpleNamespace(identity=dev170)
    ) == (4, 3)
    q_sm121 = make_query(1024, heads=32, pt_rows=2)
    assert _multiquery_dense_spec(
        q_sm121, TUNING.default_config(q_sm121, dev48), SimpleNamespace(identity=dev48)
    ) == (4, 1)


def test_multiquery_ctas_depth_rounding_and_wave_splitting():
    from b12x.attention.dsa_indexer._mxfp4_tuning import multiquery_ctas

    # Small-batch depth rounding avoids merge regressions when depth stays flat (32K/48K)
    # and uses minimal CTAs for reduced depth (56K/96K/128K).
    assert multiquery_ctas(16, 32768, 170, 4) == 32
    assert multiquery_ctas(16, 49152, 170, 4) == 32
    assert multiquery_ctas(16, 57344, 170, 4) == 38
    assert multiquery_ctas(16, 98304, 170, 4) == 39
    assert multiquery_ctas(16, 131072, 170, 4) == 37
    assert multiquery_ctas(8, 32768, 170, 4) == 32
    assert multiquery_ctas(8, 57344, 170, 4) == 56
    assert multiquery_ctas(8, 131072, 170, 4) == 64

    # Wave-quantization splitting only triggers when wave work drops enough to beat merge cost.
    assert multiquery_ctas(384, 57344, 170, 4) == 3
    assert multiquery_ctas(512, 57344, 170, 4) == 1
    assert multiquery_ctas(768, 57344, 170, 4) == 3
    assert multiquery_ctas(1024, 32768, 170, 4) == 1
    assert multiquery_ctas(1024, 57344, 170, 4) == 3
    assert multiquery_ctas(2048, 8192, 170, 4) == 1
    assert multiquery_ctas(2048, 32768, 170, 4) == 2
    assert multiquery_ctas(2048, 57344, 170, 4) == 2
    assert multiquery_ctas(2048, 131072, 170, 4) == 3
    assert multiquery_ctas(4096, 57344, 170, 4) == 1
    # q_tile=8 never splits when wave == 1.
    assert multiquery_ctas(2048, 57344, 170, 8) == 1


def test_dense_multiquery_search_retains_four_ctas_at_512_rows():
    from b12x.attention.dsa_indexer._tuning import TUNING

    device = SimpleNamespace(sm_count=188)
    query = SimpleNamespace(
        max_q_rows=512,
        max_page_table_width=128,
        page_size=128,
        num_q_heads=32,
        cache_format="mxfp4",
        candidate_topk_blocks=0,
        max_candidates=0,
        operands=FrozenMapping({"page_table": {"shape": (4, 128)}}),
        autotune_effort="default",
    )
    space = TUNING.parameters(query, device)
    fused = next(knob for knob in space.knobs if knob.name == "mxfp4")
    assert {choice["ctas_per_row"] for choice in fused.values} == {1, 4}


def test_hierarchical_multiquery_ctas_respects_wave_cap_on_small_sm_devices():
    from b12x.attention.dsa_indexer._mxfp4_tuning import multiquery_ctas

    # On a 48-SM device (e.g. GB10/SM121), 4 query groups have wave=12;
    # hierarchical CTA splitting must stay bounded by wave rather than 32/48.
    assert multiquery_ctas(8, 131072, 48, 2, hierarchical=True) == 12
    assert multiquery_ctas(8, 65536, 48, 2, hierarchical=True) == 12
    assert multiquery_ctas(2, 131072, 48, 2, hierarchical=True) == 48
    assert multiquery_ctas(2, 65536, 48, 2, hierarchical=True) == 32
    # On 188-SM devices, depth rounding minimizes CTA partitions for the same depth.
    assert multiquery_ctas(8, 131072, 188, 2, hierarchical=True) == 43
    assert multiquery_ctas(2, 131072, 188, 2, hierarchical=True) == 86


def test_pinned_cta_backup_resolves_state_for_the_same_geometry():
    from types import SimpleNamespace
    from b12x.attention.dsa_indexer._mxfp4_tuning import default_fused_config

    query = SimpleNamespace(
        max_candidates=0,
        max_page_table_width=256,
        page_size=128,
        max_q_rows=64,
        operands=FrozenMapping(),
    )
    device = SimpleNamespace(sm_count=188)
    serial = default_fused_config(query, device, ctas_per_row=8)
    resident = default_fused_config(query, device, ctas_per_row=2)
    assert serial.mxfp4_serial_state_words == 2
    assert resident.mxfp4_serial_state_words == 8968
    assert not resident.mxfp4_aligned_q


def test_large_row_capacity_uses_an_eligible_grid_dimension():
    from types import SimpleNamespace
    from b12x.attention.dsa_indexer._mxfp4_tuning import default_fused_config
    from b12x.attention.dsa_indexer._tuning import DsaIndexerConfig, _validate_config

    query = SimpleNamespace(
        num_q_heads=32,
        cache_format="mxfp4",
        max_candidates=0,
        max_page_table_width=256,
        page_size=128,
        max_q_rows=65536,
        max_k_rows=32768,
        candidate_topk_blocks=0,
        operands=FrozenMapping(),
    )
    device = SimpleNamespace(sm_count=188)
    fused = default_fused_config(query, device)
    assert fused.grid_layout == "slice_major"
    _validate_config(query, DsaIndexerConfig(backend="native", mxfp4=fused), device)
    with pytest.raises(ValueError, match="dimension"):
        _validate_config(
            query,
            DsaIndexerConfig(
                backend="native", mxfp4=replace(fused, grid_layout="row_major")
            ),
            device,
        )


def test_inactive_cooperative_histogram_pins_are_rejected():
    from types import SimpleNamespace
    from b12x.attention.dsa_indexer._tuning import DsaIndexerConfig, _validate_config

    query = SimpleNamespace(
        num_q_heads=32,
        cache_format="mxfp4",
        max_candidates=0,
        max_page_table_width=256,
        page_size=128,
        max_q_rows=4,
        max_k_rows=32768,
        candidate_topk_blocks=0,
        operands=FrozenMapping(),
    )
    device = SimpleNamespace(sm_count=188)
    for fused in (
        FusedMXFP4Config(ctas_per_row=1, mxfp4_merge_bits=16),
        FusedMXFP4Config(ctas_per_row=2, mxfp4_histogram_count_bits=32),
    ):
        with pytest.raises(ValueError, match="requires|require"):
            _validate_config(
                query, DsaIndexerConfig(backend="native", mxfp4=fused), device
            )


@pytest.mark.parametrize("invocation_page_size", (64, 128))
def test_mxfp4_page_geometry_matches_the_binding_capacity(invocation_page_size):
    from b12x.attention import dsa_indexer

    caps = dsa_indexer.Caps(
        device="cpu",
        num_q_heads=32,
        max_q_rows=1,
        max_page_table_width=4,
        topk=512,
        page_size=64,
        cache_format="mxfp4",
    )
    invocation = FrozenMapping({"page_size": invocation_page_size})
    if invocation_page_size != caps.page_size:
        with pytest.raises(ValueError, match="page_size must match Caps.page_size"):
            dsa_indexer.plan(caps, invocation=invocation)
    else:
        assert (
            dsa_indexer.plan(caps, invocation=invocation).query.page_size
            == caps.page_size
        )


@pytest.mark.parametrize("width", (256, 512))
def test_small_output_candidates_record_only_executed_options(width):
    from b12x.attention import dsa_indexer
    from b12x.attention.dsa_indexer._mxfp4_tuning import small_output_config
    from b12x.attention.dsa_indexer._tuning import TUNING
    from b12x.preparation import DeviceIdentity

    query = dsa_indexer.plan(
        dsa_indexer.Caps(
            device="cpu",
            num_q_heads=32,
            max_q_rows=4,
            max_page_table_width=width // 64,
            topk=512,
            page_size=64,
            cache_format="mxfp4",
        )
    ).query
    device = DeviceIdentity("nvidia", (12, 0), 188, "Blackwell")
    small = [
        config
        for _, config in TUNING.eligible_plan(query, device).candidates
        if config.mxfp4.mxfp4_small_output
    ]
    assert len(small) == 1
    assert small[0].mxfp4 == small_output_config(width)
    assert small[0].mxfp4.mxfp4_threads == (512 if width == 512 else 1024)
    for name, value in (
        ("mxfp4_threads", 1024 if width == 512 else 512),
        ("grid_layout", "row_major"),
        ("vector_output_pairs", True),
        ("mxfp4_warp_weights", True),
        ("mxfp4_query_offset_mode", 1),
        ("mxfp4_unsigned_candidate_pages", True),
        ("state_reset_pdl", True),
        ("mxfp4_score_passes", 2),
        ("mxfp4_compact_shared", True),
    ):
        invalid = replace(small[0], mxfp4=replace(small[0].mxfp4, **{name: value}))
        with pytest.raises(ValueError, match="canonical fixed geometry"):
            TUNING.configure(query, device=device, override=invalid)
    sorted_composition = replace(
        small[0], mxfp4=replace(small[0].mxfp4, ordered_output=False)
    )
    assert (
        TUNING.configure(query, device=device, override=sorted_composition).pinned
        == sorted_composition
    )


@pytest.mark.parametrize(
    "route", ("auto", "paged_fused", "paged_tiled", "packed_contiguous")
)
def test_mxfp4_plan_rejects_split_routes_and_preserves_fp8_routes(route):
    from b12x.attention import dsa_indexer
    from b12x.attention.dsa_indexer._tuning import _validate_query

    capacities = dict(
        device="cpu",
        num_q_heads=32,
        max_q_rows=1,
        max_page_table_width=4,
        topk=512,
        page_size=64,
    )
    caps = dsa_indexer.Caps(**capacities, cache_format="mxfp4")
    query = dsa_indexer.plan(caps).query
    if route in ("auto", "paged_fused"):
        declared = dsa_indexer.plan(
            dsa_indexer.Caps(**capacities, cache_format="mxfp4", route=route)
        )
        assert declared.query.route == route
        invoked = dsa_indexer.plan(caps, invocation=FrozenMapping({"route": route}))
        assert invoked.query.route == route
        _validate_query(replace(query, route=route), None)
    else:
        with pytest.raises(ValueError, match="MXFP4 route"):
            dsa_indexer.Caps(**capacities, cache_format="mxfp4", route=route)
        with pytest.raises(ValueError, match="MXFP4 route"):
            dsa_indexer.plan(caps, invocation=FrozenMapping({"route": route}))
        with pytest.raises(ValueError, match="MXFP4 route"):
            _validate_query(replace(query, route=route), None)
    assert (
        dsa_indexer.Caps(**capacities, cache_format="fp8", route=route).route == route
    )
    _validate_query(replace(query, cache_format="fp8", route=route), None)


@pytest.mark.parametrize("hierarchical", [False, True])
@pytest.mark.parametrize(
    "pt_shape,pt_strides,uses_multiquery",
    [
        ((1, 512), (512, 1), False),
        ((1, 512), None, False),
        ((8, 512), (0, 1), False),
        ((2, 512), (0, 1), False),
        ((2, 512), (512, 1), True),
    ],
)
def test_one_row_and_broadcast_page_tables_stay_on_fused_decode_path(
    hierarchical, pt_shape, pt_strides, uses_multiquery
):
    from b12x.attention.dsa_indexer._mxfp4_preparation import (
        _multiquery_dense_spec,
        _multiquery_hierarchical_spec,
    )
    from b12x.attention.dsa_indexer._tuning import TUNING

    device = SimpleNamespace(sm_count=188)
    pt_desc = {"shape": pt_shape}
    if pt_strides is not None:
        pt_desc["strides"] = pt_strides
    query = SimpleNamespace(
        max_q_rows=8,
        max_page_table_width=512,
        page_size=128,
        num_q_heads=64,
        cache_format="mxfp4",
        candidate_topk_blocks=2048 if hierarchical else 0,
        max_candidates=0,
        operands=FrozenMapping({"page_table": pt_desc}),
    )
    config = TUNING.default_config(query, device)
    spec = (
        _multiquery_hierarchical_spec(query, config, SimpleNamespace(identity=device))
        if hierarchical
        else _multiquery_dense_spec(query, config, SimpleNamespace(identity=device))
    )
    assert (spec is not None) is uses_multiquery


def test_prefill_one_row_page_table_retains_multiquery_for_large_rows():
    from b12x.attention.dsa_indexer._mxfp4_preparation import (
        _multiquery_dense_spec,
        _multiquery_hierarchical_spec,
    )
    from b12x.attention.dsa_indexer._tuning import TUNING

    for sm_count, expected_q_tile in ((170, 8), (188, 4)):
        device = SimpleNamespace(sm_count=sm_count)
        for pt_desc in (
            {"shape": (1, 512), "strides": (512, 1)},
            {"shape": (2048, 512), "strides": (0, 1)},
        ):
            for hierarchical, expected in (
                (False, (expected_q_tile, 1)),
                (True, (expected_q_tile, 1, 8192)),
            ):
                query = SimpleNamespace(
                    max_q_rows=2048,
                    max_page_table_width=512,
                    page_size=128,
                    num_q_heads=32,
                    cache_format="mxfp4",
                    candidate_topk_blocks=2048 if hierarchical else 0,
                    max_candidates=0,
                    operands=FrozenMapping({"page_table": pt_desc}),
                )
                config = TUNING.default_config(query, device)
                spec = (
                    _multiquery_hierarchical_spec(
                        query, config, SimpleNamespace(identity=device)
                    )
                    if hierarchical
                    else _multiquery_dense_spec(
                        query, config, SimpleNamespace(identity=device)
                    )
                )
                assert spec == expected


@pytest.mark.parametrize("width_k", [256, 1024])
@pytest.mark.parametrize("hierarchical", [False, True])
@pytest.mark.parametrize("pt_rows", [1, 2048])
@pytest.mark.parametrize("effort", ["default", "audit"])
def test_m2048_prefill_tuning_bounds_scratch_at_256k_and_1m_context(
    width_k, hierarchical, pt_rows, effort
):
    from b12x.attention import dsa_indexer
    from b12x.attention.dsa_indexer._mxfp4_preparation import workspace_layout
    from b12x.attention.dsa_indexer._tuning import TUNING
    from b12x.preparation import DeviceIdentity

    pages = (width_k * 1024) // 128
    caps = dsa_indexer.Caps(
        device="cpu",
        num_q_heads=32,
        max_q_rows=2048,
        max_page_table_width=pages,
        topk=512,
        mode="prefill",
        page_size=128,
        cache_format="mxfp4",
        candidate_topk_blocks=2048 if hierarchical else 0,
    )
    inv = dsa_indexer.invocation_from_descriptors(
        caps,
        operands={
            "page_table": {
                "shape": (pt_rows, pages),
                "strides": (pages, 1),
                "dtype": "int32",
                "alignment": 16,
            }
        },
    )
    query = replace(
        dsa_indexer.plan(caps, invocation=inv).query, autotune_effort=effort
    )
    device = DeviceIdentity("nvidia", (12, 0), 188, "Blackwell")
    candidates = [
        config for _, config in TUNING.eligible_plan(query, device).candidates
    ]
    ctas_set = {config.mxfp4.ctas_per_row for config in candidates}
    if hierarchical and width_k == 1024:
        assert ctas_set == {1, 2}
    else:
        assert ctas_set == {1, 2, 4, 8}

    max_scratch = max(
        workspace_layout(caps, query, config, SimpleNamespace(identity=device)).nbytes
        for config in candidates
    )
    if not hierarchical:
        # Dense M=2048 at ctas=8: 4 MiB outputs + 64 MiB pack + align <= 70 MiB.
        assert max_scratch <= 70 * 1024 * 1024
    elif width_k == 256:
        # MultiQueryHierarchical M=2048 at 256K: 132 MiB fixed + 48 MiB partial <= 185 MiB.
        assert max_scratch <= 185 * 1024 * 1024
    else:
        # HierarchicalFused M=2048 at 1M: 36 MiB fixed + 80 MiB partial (ctas=2) <= 120 MiB.
        assert max_scratch <= 120 * 1024 * 1024


def test_multiquery_prefilter_and_merge_split_policy(monkeypatch):
    from b12x.attention.dsa_indexer.hierarchical_fused import (
        MultiQueryHierarchicalMXFP4,
    )
    from b12x.attention.dsa_indexer.mxfp4 import (
        MultiQueryFusedMXFP4,
        dsa_hier_prefilter_enabled,
        dsa_mq_merge_split_enabled,
        multiquery_merge_splits,
        multiquery_scratch_shapes,
    )

    monkeypatch.delenv("B12X_DSA_HIER_PREFILTER", raising=False)
    monkeypatch.delenv("B12X_DSA_MQ_MERGE_SPLIT", raising=False)
    assert dsa_hier_prefilter_enabled() is True
    assert dsa_mq_merge_split_enabled() is True

    assert multiquery_merge_splits(47, 16, 188) == 4
    assert multiquery_merge_splits(48, 16, 188) == 2
    assert multiquery_merge_splits(64, 16, 188) == 2
    assert multiquery_merge_splits(64, 15, 188) == 1
    assert multiquery_merge_splits(65, 16, 188) == 1
    assert multiquery_merge_splits(8, 3, 188) == 1

    shapes_s1 = multiquery_scratch_shapes(32, 16, merge_splits=1)
    assert shapes_s1["partial_indices"][1] == (32, 16, 512)
    assert shapes_s1["partial_counts"][1] == (32, 16)

    shapes_s4 = multiquery_scratch_shapes(32, 16, merge_splits=4)
    assert shapes_s4["partial_indices"][1] == (32, 20, 512)
    assert shapes_s4["partial_counts"][1] == (32, 21)

    mq_dense = MultiQueryFusedMXFP4(64, 64, ctas=16, q_tile=8, merge_splits=4)
    assert mq_dense.prefilter is True
    assert mq_dense.merge_splits_active == 4
    assert mq_dense.partial_stride == 20
    assert mq_dense.count_stride == 21

    mq_hier = MultiQueryHierarchicalMXFP4(64, 64, ctas=16, q_tile=8)
    assert mq_hier.prefilter is True

    monkeypatch.setenv("B12X_DSA_HIER_PREFILTER", "0")
    monkeypatch.setenv("B12X_DSA_MQ_MERGE_SPLIT", "0")
    assert dsa_hier_prefilter_enabled() is False
    assert dsa_mq_merge_split_enabled() is False
    assert multiquery_merge_splits(47, 16, 188) == 1
    assert MultiQueryFusedMXFP4(64, 64, ctas=16, q_tile=8).prefilter is False
    assert MultiQueryHierarchicalMXFP4(64, 64, ctas=16, q_tile=8).prefilter is False

    with pytest.raises(ValueError, match="merge_splits"):
        multiquery_scratch_shapes(32, 16, merge_splits=3)

    with pytest.raises(TypeError):
        multiquery_merge_splits(32, 16)  # sms is required, no SM120 default

    monkeypatch.setenv("B12X_DSA_HIER_PREFILTER", "maybe")
    with pytest.raises(ValueError, match="B12X_DSA_HIER_PREFILTER"):
        dsa_hier_prefilter_enabled()
    monkeypatch.delenv("B12X_DSA_HIER_PREFILTER", raising=False)

    monkeypatch.setenv("B12X_DSA_MQ_MERGE_SPLIT", "invalid")
    with pytest.raises(ValueError, match="B12X_DSA_MQ_MERGE_SPLIT"):
        dsa_mq_merge_split_enabled()


def test_compile_indexer_context_key_and_merge_splits_mismatch_guard(monkeypatch):
    from types import SimpleNamespace

    from b12x._lib.utils.pdl import sm120_decode_pdl_default
    from b12x.attention.dsa_indexer import _mxfp4_preparation as mxfp4_prep
    from b12x.attention.dsa_indexer import _preparation as dsa_prep
    from b12x.preparation import FrozenMapping

    monkeypatch.delenv("B12X_DSA_HIER_PREFILTER", raising=False)
    monkeypatch.delenv("B12X_DSA_MQ_MERGE_SPLIT", raising=False)
    monkeypatch.delenv("B12X_DSA_INDEXER_PDL", raising=False)
    monkeypatch.delenv("B12X_DSA_SORT_PDL", raising=False)
    monkeypatch.delenv("B12X_DSA_QUANT_PDL", raising=False)
    monkeypatch.delenv("B12X_SM120_CONSUMER_PDL", raising=False)

    default_pdl = sm120_decode_pdl_default(torch.device("cuda", 0))
    mxfp4_payload = (("cache_format", "mxfp4"),)
    fp8_payload = (("cache_format", "fp8"),)
    assert dsa_prep._compile_indexer_context_key(fp8_payload, (), 0) == ()
    assert dsa_prep._compile_indexer_context_key(mxfp4_payload, (), 0) == (
        True,
        True,
        default_pdl,
        default_pdl,
        default_pdl,
    )

    monkeypatch.setenv("B12X_DSA_MQ_MERGE_SPLIT", "0")
    assert dsa_prep._compile_indexer_context_key(mxfp4_payload, (), 0) == (
        True,
        False,
        default_pdl,
        default_pdl,
        default_pdl,
    )
    monkeypatch.setenv("B12X_DSA_HIER_PREFILTER", "0")
    assert dsa_prep._compile_indexer_context_key(mxfp4_payload, (), 0) == (
        False,
        False,
        default_pdl,
        default_pdl,
        default_pdl,
    )
    with monkeypatch.context() as mp:
        mp.setattr("b12x._lib.utils.pdl.get_sm_version", lambda _dev: 120)
        mp.setenv("B12X_DSA_QUANT_PDL", "0")
        assert dsa_prep._compile_indexer_context_key(mxfp4_payload, (), 0) == (
            False,
            False,
            True,
            True,
            False,
        )
        mp.setenv("B12X_DSA_QUANT_PDL", "1")
        assert dsa_prep._compile_indexer_context_key(mxfp4_payload, (), 0) == (
            False,
            False,
            True,
            True,
            True,
        )

    # Verify MXFP4PreparedState rejects stale merge_splits facts rather than sizing
    # a smaller scratch buffer than the compiled kernel expects.
    caps = SimpleNamespace(
        device=torch.device("cpu"),
        max_q_rows=32,
        candidate_topk_blocks=0,
    )
    query = SimpleNamespace(max_q_rows=32, reserve_sms=0, active_sm_count=188)
    device = SimpleNamespace(identity=SimpleNamespace(sm_count=188))
    stale_programs = SimpleNamespace(
        facts=FrozenMapping(
            {
                "effective_sms": 188,
                "multiquery_dense": (8, 16),
                "multiquery_hierarchical": None,
                "multiquery_merge_splits": 4,
            }
        )
    )
    monkeypatch.setenv("B12X_DSA_MQ_MERGE_SPLIT", "0")
    with pytest.raises(ValueError, match="merge_splits"):
        mxfp4_prep.MXFP4PreparedState(caps, query, None, device, stale_programs)
