"""CPU policy tests for SM120 DP4 wo_projection MXFP8 preference."""

from __future__ import annotations

from dataclasses import replace

import pytest

from b12x.gemm.wo_projection._tuning import TUNING, WoProjectionQuery
from b12x.preparation import DeviceIdentity


def _query(*, groups: int, max_tokens: int) -> WoProjectionQuery:
    return WoProjectionQuery(
        dtype="bfloat16",
        max_tokens=max_tokens,
        dynamic_tokens=False,
        groups=groups,
        group_width=4096,
        rank=1024,
        hidden=5120,
        operation="inv_rope",
        heads_per_group=8,
        nope_dim=448,
        rope_dim=64,
        cos_sin_dtype="float32",
        autotune_effort="default",
    )


@pytest.mark.parametrize(
    "groups,max_tokens,expect",
    [
        (2, 8, "a16_tc_gemv"),
        (2, 32, "a16_tc_gemv"),
        (4, 8, "a16_tc_gemv"),
        (4, 16, "mxfp8"),
        (8, 1, "mxfp8"),
        (8, 32, "mxfp8"),
    ],
)
def test_sm120_high_sm_wo_projection_backend_preference(groups, max_tokens, expect):
    rtx = DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000 Blackwell")
    q = _query(groups=groups, max_tokens=max_tokens)
    default = TUNING.default_config(q, rtx)
    choices = {c for _, c in TUNING.choices(q, rtx)}
    assert default.backend == expect
    assert default in choices
    assert {c.backend for c in choices} == {expect}


def test_sm121_low_sm_wo_projection_keeps_a16_preference():
    gb10 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")
    q = _query(groups=8, max_tokens=16)
    default = TUNING.default_config(q, gb10)
    assert default.backend == "a16_tc_gemv"
    assert default in {c for _, c in TUNING.choices(q, gb10)}
    audit_backends = {
        c.backend for _, c in TUNING.choices(replace(q, autotune_effort="audit"), gb10)
    }
    assert "mxfp8" in audit_backends
