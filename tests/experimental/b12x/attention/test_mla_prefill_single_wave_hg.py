"""CPU tests for DSV4.1 BF16 single-wave mg_n_hg=1 head partitioning."""

from __future__ import annotations

import pytest
import torch

import b12x._lib.utils.device as device_mod
import b12x.attention._shared.mla.prefill as prefill_mod
import b12x.attention._shared.mla.prefill_mg as prefill_mg_mod
from b12x.attention._shared.mla.traits import (
    ComputeMode,
    ModelType,
    ScaleFormat,
    make_unified_traits,
)


@pytest.mark.parametrize(
    "num_tokens,planned_q_rows,heads,sm_count,expected_hg",
    [
        (16, None, 64, 188, 1),
        (47, None, 64, 188, 1),
        (48, None, 64, 188, 2),
        # Shorter live replay stays anchored to planned_q_rows.
        (8, 64, 64, 188, 2),
        (64, 32, 64, 188, 1),
        # TP4 16H already uses a single 16-head group.
        (16, 16, 16, 188, 1),
        (128, 128, 16, 188, 1),
    ],
)
def test_dsv41_bf16_single_wave_mg_n_hg_selection(
    monkeypatch, num_tokens, planned_q_rows, heads, sm_count, expected_hg
):
    recorded: list[int] = []
    monkeypatch.setattr(device_mod, "get_num_sm", lambda _device: sm_count)
    monkeypatch.setattr(
        prefill_mg_mod,
        "run_unified_prefill_mg",
        lambda **kwargs: recorded.append(kwargs["mg_n_hg"]),
    )
    traits = make_unified_traits(
        ModelType.DSV41, ComputeMode.BF16, ScaleFormat.NVFP4_E4M3, fp8_rope=False
    )
    q = torch.empty((num_tokens, heads, 512), dtype=torch.bfloat16, device="meta")
    kv = torch.empty((1024,), dtype=torch.uint8, device="meta")
    idx = torch.empty((num_tokens, 128), dtype=torch.int32, device="meta")
    lengths = torch.empty((num_tokens,), dtype=torch.int32, device="meta")
    out = torch.empty((num_tokens, heads, 512), dtype=torch.bfloat16, device="meta")
    lse = torch.empty((num_tokens, heads), dtype=torch.float32, device="meta")
    prefill_mod.run_unified_prefill(
        q=q,
        kv_cache=kv,
        topk_indices=idx,
        sm_scale=1.0,
        page_block_size=128,
        topk_length=lengths,
        output=out,
        lse_out=lse,
        traits_override=traits,
        mg_enabled=True,
        planned_q_rows=planned_q_rows,
    )
    assert recorded == [expected_hg]
