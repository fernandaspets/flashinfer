# Copyright (c) 2026 FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Contract tests for SM120 128x256x64 WO-B prefill variant selection and scratch."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from b12x.gemm.wo_projection._preparation import _WOScratchWithStreamK
from b12x.gemm.wo_projection._tuning import (
    TUNING,
    WoProjectionConfig,
    WoProjectionQuery,
)


def _device(sm_count: int = 188, cc: tuple[int, int] = (12, 0)):
    return SimpleNamespace(
        compute_capability=cc,
        sm_count=sm_count,
        shared_memory_per_sm=101_376,
    )


def _dp4_query(**overrides) -> WoProjectionQuery:
    fields = dict(
        dtype="bfloat16",
        max_tokens=640,
        dynamic_tokens=False,
        groups=8,
        group_width=512,
        rank=1024,
        hidden=5120,
        operation="prequantized",
    )
    fields.update(overrides)
    return WoProjectionQuery(**fields)


@pytest.mark.parametrize("max_tokens", (512, 640, 768, 1024, 2048))
def test_wo_b_prefill_128x256_candidates_exposed_on_dp4_high_sm(max_tokens: int):
    dev = _device(188)
    q = _dp4_query(max_tokens=max_tokens)
    cfg = TUNING.configure(q, device=dev)
    assert cfg.default == WoProjectionConfig()
    plan = TUNING.eligible_plan(q, dev)
    variants = {c.wo_b_prefill_variant for _, c in plan.candidates}
    assert {None, "v15_421_dp", "v15_241_dp"}.issubset(variants)
    assert "v15_241_sk" in variants


def test_wo_b_prefill_128x256_excludes_streamk_for_dynamic_tokens():
    dev = _device(188)
    q = _dp4_query(max_tokens=640, dynamic_tokens=True)
    plan = TUNING.eligible_plan(q, dev)
    variants = {c.wo_b_prefill_variant for _, c in plan.candidates}
    assert variants == {None, "v15_421_dp", "v15_241_dp"}
    with pytest.raises(ValueError, match="wo_b_prefill_variant"):
        TUNING.validate_config(
            q, WoProjectionConfig(wo_b_prefill_variant="v15_241_sk"), dev
        )


@pytest.mark.parametrize(
    "dev,overrides",
    [
        (_device(48), {}),
        (_device(48, (12, 1)), {}),
        (_device(188), {"max_tokens": 363}),
        (_device(188), {"sfb_k_replicated": True}),
        (_device(188), {"wo_b_tiled": True, "groups": 4, "hidden": 4096}),
    ],
)
def test_wo_b_prefill_128x256_rejected_when_ineligible(dev, overrides):
    q = _dp4_query(**overrides)
    plan = TUNING.eligible_plan(q, dev)
    assert {c.wo_b_prefill_variant for _, c in plan.candidates} == {None}
    with pytest.raises(ValueError, match="wo_b_prefill_variant"):
        TUNING.validate_config(
            q, WoProjectionConfig(wo_b_prefill_variant="v15_421_dp"), dev
        )


def test_wo_b_prefill_128x256_rejected_with_a16_and_decode_tile():
    dev = _device(188)
    q_small = _dp4_query(
        max_tokens=8,
        operation="inv_rope",
        heads_per_group=8,
        nope_dim=448,
        rope_dim=64,
        cos_sin_dtype="float32",
    )
    with pytest.raises(ValueError, match="invalid WO A16"):
        TUNING.validate_config(
            q_small,
            WoProjectionConfig(
                backend="a16_tc_gemv",
                decode_tile_n=16,
                wo_b_prefill_variant="v15_421_dp",
            ),
            dev,
        )
    with pytest.raises(ValueError, match="decode_tile_n"):
        TUNING.validate_config(
            q_small,
            WoProjectionConfig(decode_tile_n=64, wo_b_prefill_variant="v15_421_dp"),
            dev,
        )


def test_wo_scratch_with_streamk_slices_nonzero_arena_offset():
    from b12x.gemm._shared.wo_mxfp8 import (
        WOProjectionScratchCaps,
        _materialize_wo_projection_scratch,
    )

    caps = WOProjectionScratchCaps(
        max_tokens=16,
        groups=2,
        group_width=128,
        rank=64,
        hidden=256,
        dtype=torch.bfloat16,
        device=torch.device("cpu"),
    )
    base = _materialize_wo_projection_scratch(caps, config=WoProjectionConfig())
    wrapped = _WOScratchWithStreamK(base, sk_nbytes=4096)
    spec = wrapped.scratch_specs()[0]
    assert spec.nbytes == wrapped.base_aligned + 4096
    assert wrapped.base_aligned % 256 == 0
    prefix = 512
    arena = torch.zeros(prefix + spec.nbytes + 256, dtype=torch.uint8)
    sub = arena[prefix : prefix + spec.nbytes]
    ws = wrapped.streamk_workspace(sub)
    assert ws is not None and ws.dtype == torch.float32 and ws.numel() == 1024
    assert ws.data_ptr() == sub.data_ptr() + wrapped.base_aligned
    fake_x_q = torch.empty(0, dtype=torch.float8_e4m3fn)
    fake_x_q.set_(
        arena.untyped_storage(),
        prefix + int(base.layout.x_q_values_offset_bytes),
        (16, 128),
        (128, 1),
    )
    binding = SimpleNamespace(x_q=SimpleNamespace(values=fake_x_q))
    ws_b = wrapped.streamk_workspace_from_binding(binding)
    assert ws_b is not None and ws_b.data_ptr() == ws.data_ptr()
    assert ws_b.numel() == ws.numel()
