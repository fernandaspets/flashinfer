"""Host-only contract tests for SM121 WO projection decode and prefill tuning."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from b12x.gemm.wo_projection._tuning import (
    TUNING,
    WoProjectionConfig,
    WoProjectionQuery,
)
from b12x.preparation import DeviceIdentity, FrozenMapping


GB10 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")
SM120_PRO = DeviceIdentity("nvidia", (12, 0), 188, "NVIDIA RTX PRO 6000 Blackwell")
SM120_5080 = DeviceIdentity("nvidia", (12, 0), 84, "NVIDIA GeForce RTX 5080")
SM120_LOW_SM = DeviceIdentity("nvidia", (12, 0), 48, "SM120 Green Context 48SM")
SM103 = DeviceIdentity("nvidia", (10, 3), 148, "Synthetic SM103")
SM89 = DeviceIdentity("nvidia", (8, 9), 128, "Synthetic SM89")


def _query(
    *,
    groups: int,
    group_width: int,
    rank: int,
    hidden: int,
    max_tokens: int,
    operation: str = "plain",
    dynamic_tokens: bool = False,
    dtype: str = "bfloat16",
    codegen: FrozenMapping = FrozenMapping(),
    autotune_effort: str = "default",
) -> WoProjectionQuery:
    inv_kw = (
        dict(
            heads_per_group=group_width // 512,
            nope_dim=448,
            rope_dim=64,
            cos_sin_dtype="float32",
        )
        if operation == "inv_rope"
        else {}
    )
    return WoProjectionQuery(
        dtype=dtype,
        max_tokens=max_tokens,
        dynamic_tokens=dynamic_tokens,
        groups=groups,
        group_width=group_width,
        rank=rank,
        hidden=hidden,
        operation=operation,
        codegen=codegen,
        autotune_effort=autotune_effort,
        **inv_kw,
    )


def test_candidate_contract_version():
    assert TUNING.candidate_contract_version == 17


@pytest.mark.parametrize(
    (
        "groups",
        "group_width",
        "rank",
        "hidden",
        "max_tokens",
        "expected_wa",
        "expected_wb",
    ),
    [
        (8, 4096, 1024, 4096, 1, 8, 8),
        (8, 4096, 1024, 5120, 8, 8, 8),
        (4, 4096, 1024, 4096, 9, 8, 4),
        (4, 4096, 1024, 5120, 16, 8, 4),
        (2, 4096, 1024, 5120, 24, 8, 4),
        (2, 4096, 1024, 4096, 25, 4, 4),
        (4, 4096, 1024, 4096, 32, 4, 4),
        (1, 4096, 1024, 4096, 32, 8, 4),
        (2, 2048, 512, 2048, 1, 8, 8),
        (1, 2048, 1024, 2048, 16, 8, 4),
    ],
)
def test_sm121_plain_decode_admits_a16_tc_gemv_default_and_keeps_mxfp8_reachable(
    groups, group_width, rank, hidden, max_tokens, expected_wa, expected_wb
):
    q = _query(
        groups=groups,
        group_width=group_width,
        rank=rank,
        hidden=hidden,
        max_tokens=max_tokens,
        operation="plain",
    )
    expected = WoProjectionConfig(
        backend="a16_tc_gemv",
        decode_tile_n=16,
        wo_a_split_k=1,
        wo_a_warps=expected_wa,
        wo_b_warps=expected_wb,
    )
    cfg = TUNING.default_config(q, GB10)
    assert cfg == expected
    TUNING.validate_config(q, cfg, GB10)

    off_set = {c for _, c in TUNING.choices(replace(q, autotune_effort="off"), GB10)}
    def_set = {c for _, c in TUNING.choices(q, GB10)}
    aud_set = {c for _, c in TUNING.choices(replace(q, autotune_effort="audit"), GB10)}
    assert off_set == {expected}
    assert expected in def_set
    assert any(c.backend == "mxfp8" for c in def_set)
    assert def_set <= aud_set


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(groups=2, group_width=1024, rank=512, hidden=2048, max_tokens=16),
        dict(groups=2, group_width=2048, rank=512, hidden=1024, max_tokens=16),
        dict(groups=1, group_width=2048, rank=512, hidden=2560, max_tokens=16),
        dict(groups=2, group_width=512, rank=256, hidden=512, max_tokens=16),
        dict(
            groups=4,
            group_width=4096,
            rank=1024,
            hidden=4096,
            max_tokens=16,
            dynamic_tokens=True,
        ),
        dict(
            groups=2,
            group_width=4096,
            rank=1024,
            hidden=5120,
            max_tokens=1,
            codegen=FrozenMapping({"wo_b_fused_tile": "16x64"}),
        ),
        dict(groups=4, group_width=4096, rank=1024, hidden=4096, max_tokens=33),
        dict(
            groups=4,
            group_width=4096,
            rank=1024,
            hidden=4096,
            max_tokens=8,
            dtype="float16",
        ),
        dict(
            groups=4,
            group_width=4096,
            rank=1024,
            hidden=4096,
            max_tokens=8,
            operation="prequantized",
        ),
    ],
)
def test_sm121_plain_decode_boundaries_retain_mxfp8_default(kwargs):
    q = _query(**kwargs)
    cfg = TUNING.default_config(q, GB10)
    assert cfg.backend == "mxfp8"
    TUNING.validate_config(q, cfg, GB10)
    off_set = {c for _, c in TUNING.choices(replace(q, autotune_effort="off"), GB10)}
    def_set = {c for _, c in TUNING.choices(q, GB10)}
    assert off_set == {cfg}
    assert cfg in def_set
    assert all(c.backend != "a16_tc_gemv" for c in def_set)
    if q.codegen.get("wo_b_fused_tile", ""):
        audit_set = {
            c for _, c in TUNING.choices(replace(q, autotune_effort="audit"), GB10)
        }
        assert all(c.backend != "a16_tc_gemv" for c in audit_set)
        with pytest.raises(ValueError, match="wo_b_fused_tile"):
            TUNING.validate_config(
                q,
                WoProjectionConfig(
                    backend="a16_tc_gemv",
                    decode_tile_n=16,
                    wo_a_split_k=1,
                    wo_a_warps=8,
                    wo_b_warps=8,
                ),
                GB10,
            )


@pytest.mark.parametrize(
    ("operation", "groups", "hidden", "max_tokens"),
    [
        ("prequantized", 8, 5120, 3072),
        ("prequantized", 8, 5120, 4096),
        ("prequantized", 4, 5120, 3072),
        ("prequantized", 4, 5120, 4096),
        ("prequantized", 8, 4096, 3072),
        ("prequantized", 8, 4096, 4096),
        ("prequantized", 4, 4096, 3072),
        ("prequantized", 4, 4096, 4096),
        ("prequantized", 4, 7168, 4096),
        ("prequantized", 4, 3712, 3072),
        ("prequantized", 4, 3712, 4096),
        ("plain", 4, 5120, 3072),
        ("plain", 8, 4096, 4096),
        ("inv_rope", 4, 5120, 3072),
        ("inv_rope", 8, 4096, 4096),
    ],
)
def test_sm121_prefill_128x256_default_and_reachability(
    operation, groups, hidden, max_tokens
):
    q = _query(
        groups=groups,
        group_width=4096,
        rank=1024,
        hidden=hidden,
        max_tokens=max_tokens,
        operation=operation,
    )
    expected = WoProjectionConfig(
        wo_a_mma_tiler_mn=(128, 256),
        wo_b_mma_tiler_mn=(128, 256),
        wo_a_tile_k=64,
        wo_b_tile_k=64,
        wo_a_swap_ab=False,
        wo_b_swap_ab=False,
        wo_a_evict_first=False,
        wo_b_evict_first=False,
        wo_a_large_m_unroll=True,
        wo_b_large_m_unroll=True,
        wo_a_preserve_raster=True,
        wo_b_preserve_raster=True,
        wo_a_prefill_variant="v15_241_dp",
        wo_b_prefill_variant="v15_241_dp",
        programmatic_serialization=False,
    )
    cfg = TUNING.default_config(q, GB10)
    assert cfg == expected
    TUNING.validate_config(q, cfg, GB10)

    space = TUNING.parameter_space(q, GB10)
    space.validate(TUNING.config_payload(expected))
    if (groups, hidden, max_tokens) in (
        (4, 5120, 3072),
        (8, 4096, 4096),
    ) and operation == "prequantized":
        off_set = {
            c for _, c in TUNING.choices(replace(q, autotune_effort="off"), GB10)
        }
        assert off_set == {expected}
        def_set = {c for _, c in TUNING.choices(q, GB10)}
        assert expected in def_set
        assert any(
            c.wo_a_mma_tiler_mn == (128, 128)
            and c.wo_b_mma_tiler_mn == (128, 128)
            and c.wo_a_tile_k == 64
            and c.wo_b_tile_k == 64
            for c in def_set
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(groups=8, group_width=4096, rank=1024, hidden=5120, max_tokens=2048),
        dict(groups=4, group_width=4096, rank=1024, hidden=4096, max_tokens=2048),
        dict(groups=2, group_width=4096, rank=1024, hidden=5120, max_tokens=4096),
        dict(groups=2, group_width=4096, rank=1024, hidden=3712, max_tokens=4096),
        dict(groups=4, group_width=2048, rank=1024, hidden=5120, max_tokens=4096),
        dict(groups=8, group_width=4096, rank=512, hidden=5120, max_tokens=4096),
        dict(groups=4, group_width=4096, rank=1024, hidden=3704, max_tokens=4096),
        dict(groups=4, group_width=4096, rank=1024, hidden=3716, max_tokens=4096),
        dict(groups=8, group_width=4096, rank=1040, hidden=5120, max_tokens=4096),
        dict(
            groups=4,
            group_width=4096,
            rank=1024,
            hidden=5120,
            max_tokens=4096,
            dynamic_tokens=True,
        ),
    ],
)
def test_sm121_prefill_128x256_boundaries_stay_on_128x128(kwargs):
    q = _query(operation="prequantized", **kwargs)
    cfg = TUNING.default_config(q, GB10)
    assert cfg.wo_a_mma_tiler_mn == (128, 128)
    assert cfg.wo_b_mma_tiler_mn == (128, 128)
    assert cfg.wo_a_tile_k == 64
    assert cfg.wo_b_tile_k == 64
    assert cfg.wo_a_prefill_variant is None
    assert cfg.wo_b_prefill_variant is None
    TUNING.validate_config(q, cfg, GB10)
    TUNING.parameter_space(q, GB10).validate(TUNING.config_payload(cfg))
    if kwargs.get("max_tokens") == 2048 or kwargs.get("dynamic_tokens"):
        assert {
            c for _, c in TUNING.choices(replace(q, autotune_effort="off"), GB10)
        } == {cfg}


def test_sm121_prefill_128x256_default_vs_audit_effort_gating():
    for m_low in (512, 1024):
        q = _query(
            groups=4,
            group_width=4096,
            rank=1024,
            hidden=5120,
            max_tokens=m_low,
            operation="prequantized",
        )
        def_set = {c for _, c in TUNING.choices(q, GB10)}
        assert not any(
            c.wo_a_mma_tiler_mn == (128, 256) or c.wo_b_mma_tiler_mn == (128, 256)
            for c in def_set
        )
        cand_256 = WoProjectionConfig(
            wo_a_mma_tiler_mn=(128, 256),
            wo_b_mma_tiler_mn=(128, 256),
            wo_a_tile_k=64,
            wo_b_tile_k=64,
            wo_a_large_m_unroll=True,
            wo_b_large_m_unroll=True,
            wo_a_preserve_raster=True,
            wo_b_preserve_raster=True,
            wo_a_prefill_variant="v15_241_dp",
            wo_b_prefill_variant="v15_241_dp",
        )
        TUNING.validate_config(q, cand_256, GB10)
        audit_space = TUNING.parameter_space(replace(q, autotune_effort="audit"), GB10)
        audit_space.validate(TUNING.config_payload(cand_256))

    q_2048 = _query(
        groups=4,
        group_width=4096,
        rank=1024,
        hidden=5120,
        max_tokens=2048,
        operation="prequantized",
    )
    def_2048 = {c for _, c in TUNING.choices(q_2048, GB10)}
    assert any(
        c.wo_a_mma_tiler_mn == (128, 256) and c.wo_b_mma_tiler_mn == (128, 256)
        for c in def_2048
    )


def test_sm121_defensive_missing_or_zero_sm_count():
    for bad_dev in (
        SimpleNamespace(compute_capability=(12, 1)),
        SimpleNamespace(compute_capability=(12, 1), sm_count=None),
        SimpleNamespace(compute_capability=(12, 1), sm_count=0),
    ):
        q_pf = _query(
            groups=4,
            group_width=4096,
            rank=1024,
            hidden=5120,
            max_tokens=4096,
            operation="prequantized",
        )
        assert TUNING.default_config(q_pf, bad_dev) == WoProjectionConfig()
        assert {c for _, c in TUNING.choices(q_pf, bad_dev)} == {WoProjectionConfig()}

        q_dec = _query(
            groups=4,
            group_width=4096,
            rank=1024,
            hidden=4096,
            max_tokens=8,
            operation="plain",
        )
        cfg = TUNING.default_config(q_dec, bad_dev)
        assert cfg.backend == "a16_tc_gemv"
        TUNING.validate_config(q_dec, cfg, bad_dev)


def test_non_sm121_devices_unchanged():
    q_plain = _query(
        groups=4,
        group_width=4096,
        rank=1024,
        hidden=4096,
        max_tokens=8,
        operation="plain",
    )
    for dev in (SM120_PRO, SM120_5080, SM120_LOW_SM, SM103, SM89, None):
        assert TUNING.default_config(q_plain, dev) == WoProjectionConfig()
        assert all(c.backend == "mxfp8" for _, c in TUNING.choices(q_plain, dev))

    q_pf = _query(
        groups=8,
        group_width=4096,
        rank=1024,
        hidden=5120,
        max_tokens=4096,
        operation="prequantized",
    )
    for dev in (SM120_PRO, SM120_5080):
        cfg = TUNING.default_config(q_pf, dev)
        assert cfg.wo_a_prefill_variant is None
        assert cfg.wo_b_prefill_variant is None
    # Low-SM SM120 (green-context 48 SMs) must NOT unblock (128, 256).
    cfg_low120 = TUNING.default_config(q_pf, SM120_LOW_SM)
    assert cfg_low120.wo_a_mma_tiler_mn != (128, 256)
    assert cfg_low120.wo_b_mma_tiler_mn != (128, 256)
    assert not any(
        c.wo_a_mma_tiler_mn == (128, 256) or c.wo_b_mma_tiler_mn == (128, 256)
        for _, c in TUNING.choices(q_pf, SM120_LOW_SM)
    )
    for dev in (SM103, SM89, None):
        assert TUNING.default_config(q_pf, dev) == WoProjectionConfig()
        assert {c for _, c in TUNING.choices(q_pf, dev)} == {WoProjectionConfig()}
