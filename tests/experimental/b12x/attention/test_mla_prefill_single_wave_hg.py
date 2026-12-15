"""CPU tests for DSV4.1 BF16 single-wave mg_n_hg=1 head partitioning & prepared safety."""

from __future__ import annotations

from dataclasses import FrozenInstanceError, replace
import multiprocessing
import os
import pathlib
import pickle
from types import SimpleNamespace

import pytest
import torch

from b12x._lib.compile_plan import ProgramKey, compile_only_launches
import b12x.attention._shared.mla.compressed_api as compressed_api_mod
import b12x.attention._shared.mla.prefill as prefill_mod
import b12x.attention._shared.mla.prefill_mg as prefill_mg_mod
from b12x.attention._shared.mla.prefill_mg import PrefillMgLaunch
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


def test_compile_only_frozen_prefill_mg_launch_tagging_pickle_and_replay(monkeypatch):
    """compile_only_launches tags frozen PrefillMgLaunch via dataclasses.replace, stays pickle-safe, and replays."""
    monkeypatch.setattr(
        torch.cuda, "current_stream", lambda *a, **k: SimpleNamespace(cuda_stream=0)
    )
    monkeypatch.setattr(prefill_mg_mod, "_to_cute", lambda t, *a, **k: t)
    monkeypatch.setattr(
        prefill_mg_mod, "sm120_consumer_pdl_enabled", lambda *a, **k: False
    )
    monkeypatch.setattr(
        prefill_mod,
        "get_active_sm_count",
        lambda _device, *, available_sms=None, **_kw: (
            int(available_sms) if available_sms is not None else 188
        ),
    )

    compiled_specs: list[str] = []

    def _fake_b12x_launch(_entry, *, compile_spec, compile_args, runtime_args):
        del compile_args, runtime_args
        tag = f"compiled:{compile_spec.hash_key[:12]}"
        compiled_specs.append(tag)
        return tag

    replayed: list[object] = []

    def _fake_run_compiled(prog, args):
        del args
        replayed.append(prog)
        return ("replayed", prog)

    monkeypatch.setattr(prefill_mg_mod, "b12x_launch", _fake_b12x_launch)
    monkeypatch.setattr(prefill_mg_mod, "run_compiled", _fake_run_compiled)

    traits = make_unified_traits(
        ModelType.DSV41, ComputeMode.BF16, ScaleFormat.NVFP4_E4M3, fp8_rope=False
    )

    def _meta_inputs(num_tokens: int, heads: int):
        return dict(
            q=torch.empty(
                (num_tokens, heads, 512), dtype=torch.bfloat16, device="meta"
            ),
            kv_cache=torch.empty((4, 256, 528), dtype=torch.uint8, device="meta"),
            topk_indices=torch.empty(
                (num_tokens, 128), dtype=torch.int32, device="meta"
            ),
            sm_scale=1.0,
            page_block_size=256,
            topk_length=torch.empty((num_tokens,), dtype=torch.int32, device="meta"),
            output=torch.empty(
                (num_tokens, heads, 512), dtype=torch.bfloat16, device="meta"
            ),
            lse_out=torch.empty(
                (num_tokens, heads), dtype=torch.float32, device="meta"
            ),
            traits_override=traits,
            mg_enabled=True,
            planned_q_rows=num_tokens,
        )

    # Single-wave 64H (mg_n_hg=1) and multi-partition 48H (mg_n_hg=2 + mg_n_hg=1 tail).
    for num_tokens, heads, expected_sigs in (
        (16, 64, ((1, 64, 0),)),
        (64, 48, ((2, 32, 0), (1, 16, 32))),
    ):
        inputs = _meta_inputs(num_tokens, heads)
        with compile_only_launches():
            launches = prefill_mod.run_unified_prefill(**inputs)
        assert isinstance(launches, tuple) and len(launches) == len(expected_sigs)
        for launch, expected_sig in zip(launches, expected_sigs, strict=True):
            assert isinstance(launch, PrefillMgLaunch)
            assert launch._b12x_prefill_mg_partition == expected_sig
            with pytest.raises(FrozenInstanceError):
                launch._b12x_prefill_mg_partition = None  # type: ignore[misc]

        # Pickle round-trip preserves frozen PrefillMgLaunch and partition signature across workers.
        unpickled = pickle.loads(pickle.dumps(launches))
        assert unpickled == launches
        assert (
            tuple(item._b12x_prefill_mg_partition for item in unpickled)
            == expected_sigs
        )

        # Replaying with the tagged (unpickled) PrefillMgLaunch tuple succeeds cleanly.
        replayed.clear()
        out, lse = prefill_mod.run_unified_prefill(**inputs, prepared=unpickled)
        assert out is inputs["output"] and lse is inputs["lse_out"]
        assert replayed == [item.program for item in unpickled]

    # Untagged or mismatched frozen PrefillMgLaunch still fails closed on DSV4.1.
    single_inputs = _meta_inputs(16, 64)
    untagged = PrefillMgLaunch(program="compiled:stub")
    assert untagged._b12x_prefill_mg_partition is None
    with pytest.raises(ValueError, match="signature"):
        prefill_mod.run_unified_prefill(**single_inputs, prepared=(untagged,))

    wrong_sig = replace(untagged, _b12x_prefill_mg_partition=(2, 64, 0))
    with pytest.raises(ValueError, match="signature"):
        prefill_mod.run_unified_prefill(**single_inputs, prepared=(wrong_sig,))

    # ProgramKey carriers attached to PrefillMgLaunch survive replace() untouched.
    fake_prog = SimpleNamespace(__b12x_programs__=(ProgramKey("cute", "a" * 64, "mg"),))
    tagged = replace(
        PrefillMgLaunch(program=fake_prog), _b12x_prefill_mg_partition=(1, 64, 0)
    )
    assert tagged.__b12x_programs__ == fake_prog.__b12x_programs__
    assert tagged.__b12x_dependencies__ == (fake_prog,)


def _offline_prefill_mg_discovery_worker(connection) -> None:
    """Run real compile_pool program discovery for MG prefill plans in an offline worker."""
    try:
        from b12x._lib import compile_pool
        from b12x._lib.compile_plan import plan_compilations
        from b12x._lib.compile_pool import describe_compilation
        from b12x.attention import compressed_sparse_mla, sparse_mla
        from b12x.attention._shared.mla.prefill_mg import PrefillMgLaunch
        from b12x.preparation import DetectedDevice, DeviceIdentity, FrozenMapping

        activity = multiprocessing.get_context("spawn").Array("q", (0, 0))
        compile_pool._initialize_worker(
            0,
            (12, 0),
            "48d28d14-08f3-f3d1-cb99-20c3fa5eca41",
            "NVIDIA GeForce RTX 5090",
            170,
            101376,
            101376,
            activity,
        )
        device = DetectedDevice(
            0, DeviceIdentity("nvidia", (12, 0), 170, "NVIDIA GeForce RTX 5090")
        )
        results: dict[
            str, tuple[tuple[tuple[int, int, int] | None, ...], tuple[str, ...]]
        ] = {}
        for label, rows, heads in (
            ("dsv41_single_wave_16x64", 16, 64),
            ("dsv41_multi_wave_64x64", 64, 64),
            ("dsv41_multi_part_64x48", 64, 48),
        ):
            q = torch.empty((rows, heads, 512), dtype=torch.bfloat16, device="meta")
            swa = torch.empty((4, 256, 528), dtype=torch.uint8, device="meta")
            plan = compressed_sparse_mla.plan(
                compressed_sparse_mla.Caps(
                    device=torch.device("cuda", 0),
                    num_q_heads=heads,
                    max_q_rows=rows,
                    max_width=128,
                    swa_width=128,
                    indexed_width=0,
                    max_page_table_width=1,
                    swa_page_size=256,
                    indexed_page_size=64,
                    cache_format="deepseek_v41",
                    compute_mode="bf16",
                    mode="extend",
                ),
                invocation=compressed_sparse_mla.invocation_from_tensors(
                    q=q,
                    swa_k_cache=swa,
                    return_lse=True,
                    lse_scale="base2",
                ),
            )
            cfg = plan.contract.default_config(plan.query, device.identity)
            (job,) = plan._compile_jobs(cfg, device)
            roundtripped = pickle.loads(pickle.dumps(job))
            compilation_plan = describe_compilation(roundtripped)
            with plan_compilations():
                programs = roundtripped.invoke()
            assert isinstance(programs.launch, tuple)
            assert all(isinstance(item, PrefillMgLaunch) for item in programs.launch)
            sigs = tuple(item._b12x_prefill_mg_partition for item in programs.launch)
            keys = tuple(program.key for program in compilation_plan.programs)
            results[label] = (sigs, keys)

        # Also cover sparse_mla prefill program discovery on multi-partition heads.
        sparse_plan = sparse_mla.plan(
            sparse_mla.Caps(
                device=torch.device("cuda", 0),
                num_q_heads=48,
                max_q_rows=16,
                max_width=128,
                softmax_scale=1.0,
                dtype=torch.bfloat16,
                kv_dtype=torch.uint8,
                head_dim=512,
                v_head_dim=512,
                model_type=int(ModelType.DSV4),
                scale_format=int(ScaleFormat.UE8M0_BYTE),
                cache_record_bytes=584,
                mode="extend",
                page_size=64,
            ),
            invocation=FrozenMapping({"prefill_mg_enabled": True}),
        )
        sparse_cfg = sparse_plan.contract.default_config(
            sparse_plan.query, device.identity
        )
        (sparse_job,) = sparse_plan._compile_jobs(sparse_cfg, device)
        sparse_rt = pickle.loads(pickle.dumps(sparse_job))
        sparse_cplan = describe_compilation(sparse_rt)
        with plan_compilations():
            sparse_launches = sparse_rt.invoke()
        assert isinstance(sparse_launches, tuple)
        assert all(isinstance(item, PrefillMgLaunch) for item in sparse_launches)
        results["sparse_mla_dsv4_16x48"] = (
            tuple(item._b12x_prefill_mg_partition for item in sparse_launches),
            tuple(program.key for program in sparse_cplan.programs),
        )
        assert not torch.cuda.is_initialized()
        connection.send(("ok", results))
    except Exception as error:
        connection.send(("error", f"{type(error).__name__}: {error}"))
    finally:
        connection.close()


def test_compile_pool_offline_program_discovery_tags_prefill_mg_launch(
    tmp_path: pathlib.Path,
) -> None:
    """Offline compile_pool program discovery succeeds on frozen PrefillMgLaunch without CUDA init."""
    pytest.importorskip("cutlass")
    pytest.importorskip("triton")
    context = multiprocessing.get_context("spawn")
    parent, child = context.Pipe(duplex=False)
    environment = {
        "CUDA_VISIBLE_DEVICES": "",
        "B12X_COMPILE_CACHE_DIR": str(tmp_path / "compile"),
        "TRITON_CACHE_DIR": str(tmp_path / "triton"),
    }
    previous = {name: os.environ.get(name) for name in environment}
    os.environ.update(environment)
    try:
        process = context.Process(
            target=_offline_prefill_mg_discovery_worker, args=(child,)
        )
        process.start()
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
    child.close()
    try:
        status, payload = parent.recv()
    finally:
        process.join(timeout=600)
    assert status == "ok", f"offline MG prefill discovery failed: {payload}"

    sigs_sw, keys_sw = payload["dsv41_single_wave_16x64"]
    sigs_mw, keys_mw = payload["dsv41_multi_wave_64x64"]
    sigs_mp, keys_mp = payload["dsv41_multi_part_64x48"]
    sigs_sp, keys_sp = payload["sparse_mla_dsv4_16x48"]

    assert sigs_sw == ((1, 64, 0),)
    assert sigs_mw == ((2, 64, 0),)
    assert sigs_mp == ((2, 32, 0), (1, 16, 32))
    assert sigs_sp == ((2, 32, 0), (1, 16, 32))
    assert len(keys_sw) == 1 and len(keys_mw) == 1 and keys_sw != keys_mw
    assert len(keys_mp) == 2 and len(keys_sp) == 2
