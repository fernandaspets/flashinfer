"""CPU tests for DSV4.1 BF16 single-wave mg_n_hg=1 head partitioning & prepared safety."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

import b12x.attention._shared.mla.compressed_api as compressed_api_mod
import b12x.attention._shared.mla.prefill as prefill_mod
import b12x.attention._shared.mla.prefill_mg as prefill_mg_mod
from b12x.attention._shared.mla.traits import (
    ComputeMode,
    ModelType,
    ScaleFormat,
    make_unified_traits,
)


def _run_meta_dispatch(
    monkeypatch,
    *,
    num_tokens: int,
    planned_q_rows: int | None,
    heads: int,
    sm_count: int,
    explicit_sm_count: int | None = None,
    swa32_pipe: bool = False,
    fp8_internal: bool = False,
    mxfp8_wo_out: object | None = None,
    mxfp8_heads_per_group: int | None = None,
    prepared: object | None = None,
) -> list[tuple[int, int, int]]:
    recorded: list[tuple[int, int, int]] = []
    monkeypatch.setattr(
        prefill_mod,
        "get_active_sm_count",
        lambda _device, *, available_sms=None, **_kw: (
            int(available_sms) if available_sms is not None else sm_count
        ),
    )

    def _fake_mg(**kwargs):
        active_heads = kwargs.get("active_heads", int(kwargs["q"].shape[1]))
        head_offset = kwargs.get("head_offset", 0)
        recorded.append((int(kwargs["mg_n_hg"]), int(active_heads), int(head_offset)))
        return None

    monkeypatch.setattr(prefill_mg_mod, "run_unified_prefill_mg", _fake_mg)
    traits = make_unified_traits(
        ModelType.DSV41, ComputeMode.BF16, ScaleFormat.NVFP4_E4M3, fp8_rope=False
    )
    if fp8_internal:
        traits = replace(traits, fp8_internal=True)
    q = torch.empty((num_tokens, heads, 512), dtype=torch.bfloat16, device="meta")
    kv = torch.empty((1024,), dtype=torch.uint8, device="meta")
    idx = torch.empty((num_tokens, 128), dtype=torch.int32, device="meta")
    lengths = torch.empty((num_tokens,), dtype=torch.int32, device="meta")
    out = (
        None
        if mxfp8_wo_out is not None
        else torch.empty((num_tokens, heads, 512), dtype=torch.bfloat16, device="meta")
    )
    lse = torch.empty((num_tokens, heads), dtype=torch.float32, device="meta")
    extra_kw = {}
    if mxfp8_wo_out is not None:
        extra_kw["positions"] = torch.empty(
            (num_tokens,), dtype=torch.int64, device="meta"
        )
        extra_kw["cos_sin_cache"] = torch.empty(
            (64, 64), dtype=torch.float32, device="meta"
        )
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
        sm_count=explicit_sm_count,
        swa32_pipe=swa32_pipe,
        mxfp8_wo_out=mxfp8_wo_out,
        mxfp8_heads_per_group=mxfp8_heads_per_group,
        prepared=prepared,
        **extra_kw,
    )
    return recorded


@pytest.mark.parametrize(
    "num_tokens,planned_q_rows,heads,sm_count,expected_partitions",
    [
        # 64H (DP4): single-wave boundary at 47 * 4 = 188 <= 188 vs 48 * 4 = 192 > 188.
        (16, None, 64, 188, [(1, 64, 0)]),
        (47, None, 64, 188, [(1, 64, 0)]),
        (48, None, 64, 188, [(2, 64, 0)]),
        # 32H (TP2): single-wave boundary at 94 * 2 = 188 vs 95 * 2 = 190.
        (94, None, 32, 188, [(1, 32, 0)]),
        (95, None, 32, 188, [(2, 32, 0)]),
        # 48H: 2 partitions ((2, 32, 0), (1, 16, 32)) collapse to 1 ((1, 48, 0)) inside single wave.
        (62, None, 48, 188, [(1, 48, 0)]),
        (63, None, 48, 188, [(2, 32, 0), (1, 16, 32)]),
        # Non-16-divisible head counts (24H, 40H) stay on default paired + 8H-tail partitions.
        (8, None, 24, 188, [(1, 16, 0), (1, 8, 16)]),
        (8, None, 40, 188, [(2, 32, 0), (1, 8, 32)]),
        # Shorter live replay stays anchored to planned_q_rows; planned_q_rows=0 stays on default MG2.
        (8, 64, 64, 188, [(2, 64, 0)]),
        (64, 32, 64, 188, [(1, 64, 0)]),
        (8, 0, 64, 188, [(2, 64, 0)]),
    ],
)
def test_dsv41_bf16_single_wave_mg_n_hg_selection(
    monkeypatch, num_tokens, planned_q_rows, heads, sm_count, expected_partitions
):
    recorded = _run_meta_dispatch(
        monkeypatch,
        num_tokens=num_tokens,
        planned_q_rows=planned_q_rows,
        heads=heads,
        sm_count=sm_count,
    )
    assert recorded == expected_partitions


def test_dsv41_single_wave_swa32_pipe_mxfp8_fp8_and_sm_count(monkeypatch):
    # swa32_pipe=True requires mg_n_hg=2; single-wave override must not disable it.
    assert _run_meta_dispatch(
        monkeypatch,
        num_tokens=16,
        planned_q_rows=16,
        heads=32,
        sm_count=48,
        swa32_pipe=True,
    ) == [(2, 32, 0)]
    assert _run_meta_dispatch(
        monkeypatch,
        num_tokens=4,
        planned_q_rows=4,
        heads=128,
        sm_count=48,
        swa32_pipe=True,
    ) == [(2, 128, 0)]

    # traits.fp8_internal=True always selects mg_n_hg=1 even past single-wave capacity.
    assert _run_meta_dispatch(
        monkeypatch,
        num_tokens=128,
        planned_q_rows=128,
        heads=64,
        sm_count=188,
        fp8_internal=True,
    ) == [(1, 64, 0)]

    # Fused MXFP8 WO allows single-wave mg_n_hg=1 independently of mxfp8_heads_per_group.
    fake_wo = SimpleNamespace()
    for hpg in (None, 8, 32):
        assert _run_meta_dispatch(
            monkeypatch,
            num_tokens=16,
            planned_q_rows=16,
            heads=64,
            sm_count=188,
            mxfp8_wo_out=fake_wo,
            mxfp8_heads_per_group=hpg,
        ) == [(1, 64, 0)]

    # Explicit sm_count (green-context / compile-time SM budget) overrides device SM count.
    assert _run_meta_dispatch(
        monkeypatch,
        num_tokens=32,
        planned_q_rows=32,
        heads=64,
        sm_count=188,
        explicit_sm_count=96,
    ) == [(2, 64, 0)]
    assert _run_meta_dispatch(
        monkeypatch,
        num_tokens=16,
        planned_q_rows=16,
        heads=64,
        sm_count=188,
        explicit_sm_count=64,
    ) == [(1, 64, 0)]


def test_dsv41_prepared_partition_mismatch_and_missing_max_total_q_fail_closed(
    monkeypatch,
):
    # Count mismatch: 2 prepared launchers (heads=48 MG2) vs 1 resolved single-wave partition.
    p2_a = SimpleNamespace(_b12x_prefill_mg_partition=(2, 32, 0))
    p2_b = SimpleNamespace(_b12x_prefill_mg_partition=(1, 16, 32))
    with pytest.raises(ValueError, match="partition count"):
        _run_meta_dispatch(
            monkeypatch,
            num_tokens=16,
            planned_q_rows=16,
            heads=48,
            sm_count=188,
            prepared=(p2_a, p2_b),
        )

    # Signature mismatch: same count (1) but compiled for mg_n_hg=2 vs resolved mg_n_hg=1.
    p_mg2 = SimpleNamespace(_b12x_prefill_mg_partition=(2, 64, 0))
    with pytest.raises(ValueError, match="signature"):
        _run_meta_dispatch(
            monkeypatch,
            num_tokens=16,
            planned_q_rows=16,
            heads=64,
            sm_count=188,
            prepared=(p_mg2,),
        )

    # Matching tagged prepared partition succeeds cleanly.
    p_mg1 = SimpleNamespace(_b12x_prefill_mg_partition=(1, 64, 0))
    assert _run_meta_dispatch(
        monkeypatch,
        num_tokens=16,
        planned_q_rows=16,
        heads=64,
        sm_count=188,
        prepared=(p_mg1,),
    ) == [(1, 64, 0)]

    # Untagged prepared partition on DSV4.1 must fail closed (cannot silently bypass signature check).
    p_untagged = SimpleNamespace()
    with pytest.raises(ValueError, match="signature"):
        _run_meta_dispatch(
            monkeypatch,
            num_tokens=16,
            planned_q_rows=16,
            heads=64,
            sm_count=188,
            prepared=(p_untagged,),
        )

    # resolve_active_sm_count safely handles None, missing identity, missing ordinal, and green contexts.
    assert prefill_mod.resolve_active_sm_count(None) is None
    monkeypatch.setattr(prefill_mod.torch.cuda, "is_available", lambda: False)
    assert prefill_mod.resolve_active_sm_count(SimpleNamespace(ordinal=0)) is None
    assert (
        prefill_mod.resolve_active_sm_count(
            SimpleNamespace(identity=SimpleNamespace(sm_count=188), ordinal=None)
        )
        == 188
    )
    for bad_sm in (0, -1, False, True):
        assert (
            prefill_mod.resolve_active_sm_count(
                SimpleNamespace(identity=SimpleNamespace(sm_count=bad_sm), ordinal=None)
            )
            is None
        )
    monkeypatch.setattr(prefill_mod.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(prefill_mod, "get_active_sm_count", lambda _dev: 96)
    assert prefill_mod.resolve_active_sm_count(SimpleNamespace(ordinal=0)) == 96
    assert (
        prefill_mod.resolve_active_sm_count(
            SimpleNamespace(identity=SimpleNamespace(sm_count=188), ordinal=0)
        )
        == 96
    )
    # Non-positive / bool stub sm_count falls back to active green-context SM count instead of returning 0.
    for bad_sm in (0, -4, False, True):
        assert (
            prefill_mod.resolve_active_sm_count(
                SimpleNamespace(identity=SimpleNamespace(sm_count=bad_sm), ordinal=0)
            )
            == 96
        )
    monkeypatch.setattr(prefill_mod, "get_active_sm_count", lambda _dev: 0)
    assert (
        prefill_mod.resolve_active_sm_count(
            SimpleNamespace(identity=SimpleNamespace(sm_count=0), ordinal=0)
        )
        is None
    )

    # compressed_api fails closed when prepared is supplied without workspace.max_total_q.
    ws_no_max = SimpleNamespace(
        execution_config=SimpleNamespace(v41_compute_mode="bf16", swa32_pipe=False),
        cache_format="deepseek_v41",
        max_swa_width=128,
        max_indexed_width=0,
        final_lse=torch.empty((16, 64), dtype=torch.float32, device="meta"),
    )
    with pytest.raises(ValueError, match="max_total_q"):
        compressed_api_mod._run_sm120_compressed_prefill(
            q3=torch.empty((16, 64, 512), dtype=torch.bfloat16, device="meta"),
            swa_k_cache=torch.empty((1024,), dtype=torch.uint8, device="meta"),
            swa_indices=torch.empty((16, 128), dtype=torch.int32, device="meta"),
            swa_topk_lengths=torch.empty((16,), dtype=torch.int32, device="meta"),
            workspace=ws_no_max,
            sm_scale=1.0,
            swa_page_size=128,
            indexed_k_cache=None,
            indexed_indices=None,
            indexed_topk_lengths=None,
            indexed_page_size=None,
            attn_sink=None,
            return_lse=False,
            lse_scale="base2",
            out=torch.empty((16, 64, 512), dtype=torch.bfloat16, device="meta"),
            prepared=(p_mg1,),
        )
