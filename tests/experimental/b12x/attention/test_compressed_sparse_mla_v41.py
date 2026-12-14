"""Prepared heterogeneous attention numerical and graph boundaries."""

from dataclasses import asdict, replace

import pytest
import torch

from b12x.attention import compressed_sparse_mla
from b12x.attention.compressed_sparse_mla._tuning import TUNING
from b12x.attention._shared.mla.compressed_api import _validate_compressed_cache_layout
from b12x.attention._shared.mla.compressed_reference import (
    compressed_sparse_mla_reference,
    pack_compressed_sparse_mla_kv_cache_reference,
)
from b12x.preparation import PreparationSession, PreparedCall
from tests.experimental.b12x.conftest import require_b12x as require_sm120

_SM_SCALE = 512**-0.5


@pytest.fixture
def mla_session():
    require_sm120()
    device = torch.device("cuda", torch.cuda.current_device())
    with PreparationSession(
        device=device, autotune=False, compile_workers=2
    ) as session:
        yield session


def _prepare_binding(session, plan, bind_args, run_args, output):
    def prepare(state):
        (spec,) = state.scratch_specs()
        scratch = torch.empty(spec.shape, dtype=spec.dtype, device=output.device)
        trial_output = torch.empty_like(output)
        binding = state.bind_for_preparation(scratch=scratch, **bind_args)
        return PreparedCall(
            run=lambda: state.run(binding, **run_args, out=trial_output),
            output=trial_output,
            owners=(scratch, binding),
        )

    def benchmark(state):
        def copy(value):
            if not isinstance(value, torch.Tensor):
                return value
            if value.ndim > 1 and value.stride(0) == 0:
                return value[0].clone().unsqueeze(0).expand_as(value)
            return value.clone(memory_format=torch.preserve_format)

        seeds = {name: copy(value) for name, value in (bind_args | run_args).items()}
        operands = {name: copy(value) for name, value in seeds.items()}
        (spec,) = state.scratch_specs()
        scratch = torch.empty(spec.shape, dtype=spec.dtype, device=output.device)
        trial_output = torch.empty_like(output)
        binding = state.bind_for_preparation(
            scratch=scratch, **{name: operands[name] for name in bind_args}
        )

        def produce():
            for name, value in operands.items():
                if isinstance(value, torch.Tensor):
                    if value.ndim > 1 and value.stride(0) == 0:
                        value[0].copy_(seeds[name][0])
                    else:
                        value.copy_(seeds[name])

        return PreparedCall(
            run=lambda: state.run(
                binding, **{name: operands[name] for name in run_args}, out=trial_output
            ),
            produce=produce,
            output=trial_output,
            owners=(scratch, binding, operands, seeds),
        )

    session.prepare(
        (
            plan.request(
                name="compressed-attention",
                prepare_call=prepare,
                benchmark_call=benchmark,
            ),
        )
    )
    (spec,) = plan.scratch_specs()
    scratch = torch.empty(spec.shape, dtype=spec.dtype, device=output.device)
    return compressed_sparse_mla.bind(plan, scratch=scratch, **bind_args), scratch


@pytest.mark.parametrize(
    "heads,mode,large_pool,fp8",
    [
        (heads, mode, False, False)
        for heads in (8, 16, 24, 32, 64)
        for mode in ("decode", "extend")
    ]
    + [(8, mode, True, False) for mode in ("decode", "extend")]
    + [(heads, "decode", False, True) for heads in (1, 2, 4, 8, 12, 16, 20, 24, 32, 64)]
    + [(heads, "extend", False, True) for heads in (8, 16, 24, 32, 64)]
    + [(8, mode, True, True) for mode in ("decode", "extend")]
    + [
        (heads, mode, True, "default")
        for heads in (16, 24)
        for mode in ("decode", "extend")
    ],
)
@torch.inference_mode()
def test_v41_heterogeneous_attention_replay_and_live_rows(
    heads: int,
    mode: str,
    large_pool: bool,
    fp8: bool | str,
    monkeypatch,
    mla_session,
    arithmetic="auto",
    rows=19,
) -> None:
    from b12x.attention._shared.mla.compressed_reference import (
        pack_deepseek_v41_cache_reference,
    )

    device = require_sm120()
    width, page_size = 128, 64
    gen = torch.Generator(device=device).manual_seed(4100 + heads)
    group_scales = torch.linspace(0.03, 0.7, 32, device=device).repeat_interleave(16)
    swa_kv = (
        torch.randn((width, 512), device=device, generator=gen) * group_scales
    ).bfloat16()
    indexed_kv = (
        torch.randn((width, 512), device=device, generator=gen)
        * group_scales.flip(0)
        * 3
    ).bfloat16()
    swa_packed = pack_deepseek_v41_cache_reference(
        swa_kv, page_size=page_size, cache_kind="swa"
    )
    indexed_packed = pack_deepseek_v41_cache_reference(
        indexed_kv, page_size=page_size, cache_kind="indexed"
    )
    swa_cache = torch.empty((3, swa_packed.shape[1]), device=device, dtype=torch.uint8)
    swa_cache[0].fill_(127)  # FP8 NaNs in the inactive fallback page.
    swa_cache[1:].copy_(swa_packed)
    indexed_pid = (2**31 // int(indexed_packed.stride(0)) + 1) if large_pool else 1
    required_bytes = (indexed_pid + 2) * indexed_packed.shape[1]
    if (
        large_pool
        and torch.cuda.mem_get_info(device)[0] < required_bytes + 512 * 1024**2
    ):
        pytest.skip("insufficient free memory for mapped physical offsets beyond 2 GiB")
    indexed_cache = torch.empty(
        (indexed_pid + 2, indexed_packed.shape[1]), device=device, dtype=torch.uint8
    )
    indexed_cache[0].fill_(127)
    indexed_cache[indexed_pid:].copy_(indexed_packed)
    q = (torch.randn((rows, heads, 512), device=device, generator=gen) * 0.2).bfloat16()
    # Tail-only heads make an accidental V4 448+64 layout visibly wrong.
    q[:, 0, :448].zero_()
    q[:, 0, 448:].mul_(8)
    logical = torch.arange(width, device=device, dtype=torch.int32).repeat(rows, 1)
    swa_indices = logical + page_size
    logical[:, 100:].fill_(-1)
    lengths = torch.full((rows,), width, device=device, dtype=torch.int32)
    lengths[0] = 0
    lengths[1] = 65
    indexed_lengths = lengths.clone()
    table = torch.tensor(
        [indexed_pid, indexed_pid + 1], device=device, dtype=torch.int32
    ).expand(rows, -1)
    caps = compressed_sparse_mla.Caps(
        device=q.device,
        num_q_heads=heads,
        max_q_rows=rows,
        max_width=2 * width,
        swa_width=width,
        indexed_width=width,
        max_page_table_width=2,
        swa_page_size=page_size,
        indexed_page_size=page_size,
        cache_format="deepseek_v41",
        mode=mode,
        max_chunks_per_row=4,
        use_cuda_graph=True,
        compute_mode=arithmetic,
    )
    output = torch.empty_like(q)
    invocation = compressed_sparse_mla.invocation_from_tensors(
        q=q,
        swa_k_cache=swa_cache,
        indexed_k_cache=indexed_cache,
        out=output,
        return_lse=True,
        lse_scale="natural",
    )
    plan = compressed_sparse_mla.plan(caps, invocation=invocation)
    if fp8 != "default" and arithmetic == "auto":
        execution = replace(
            TUNING.configure(plan.query, device=mla_session.device.identity).default,
            v41_compute_mode="fp8" if fp8 else "bf16",
            v41_heads_per_block=8 if fp8 and mode == "decode" and heads % 16 else 16,
        )
        plan = compressed_sparse_mla.plan(
            caps, invocation=invocation, override=execution
        )
    bind_args = dict(
        q=q,
        swa_indices=swa_indices,
        swa_lengths=lengths,
        indexed_indices=logical,
        indexed_lengths=indexed_lengths,
        indexed_page_table=table,
    )
    run_args = dict(
        swa_k_cache=swa_cache,
        indexed_k_cache=indexed_cache,
        sm_scale=_SM_SCALE,
        return_lse=True,
        lse_scale="natural",
    )
    binding, storage = _prepare_binding(mla_session, plan, bind_args, run_args, output)
    cache_snapshot = None
    if arithmetic == "bf16":
        assert plan.override is None
        assert plan.query.compute_mode == "bf16"
        assert plan.selection.config.v41_compute_mode == "bf16"
        assert plan.selection.source != "override"
        cache_snapshot = (swa_cache.clone(), indexed_cache.clone())
        print(
            {
                "operation": mode,
                "rows": rows,
                "heads": heads,
                "selection": plan.selection.source,
                "config": asdict(plan.selection.config),
            }
        )
    if heads == 16 and mode == "decode" and not large_pool and fp8 is True:
        offset_storage = torch.empty(q.numel() + 1, dtype=q.dtype, device=device)
        offset_q = offset_storage[1:].view_as(q)
        with pytest.raises(ValueError, match="Q alignment"):
            compressed_sparse_mla.bind(
                plan, scratch=storage, **dict(bind_args, q=offset_q)
            )

    def run(active_binding, active_output):
        return compressed_sparse_mla.run(
            binding=active_binding,
            swa_k_cache=swa_cache,
            swa_page_size=page_size,
            indexed_k_cache=indexed_cache,
            indexed_page_size=page_size,
            sm_scale=_SM_SCALE,
            return_lse=True,
            lse_scale="natural",
            out=active_output,
        )

    use_fp8 = plan.selection.config.v41_compute_mode == "fp8"

    def check(actual, lse, live):
        physical = (
            table[:live]
            .long()
            .gather(1, logical[:live].long().clamp_min(0) // page_size)
        )
        physical = (physical * page_size + logical[:live].long() % page_size).int()
        physical.masked_fill_(logical[:live] < 0, -1)
        expected, expected_lse = compressed_sparse_mla_reference(
            q[:live],
            swa_cache,
            swa_indices[:live],
            lengths[:live],
            extra_k_cache=indexed_cache,
            extra_indices=physical,
            extra_topk_lengths=indexed_lengths[:live],
            swa_page_size=page_size,
            extra_page_size=page_size,
            sm_scale=_SM_SCALE,
            return_lse=True,
            cache_format="deepseek_v41",
        )
        if use_fp8 and live:
            from b12x.testing.reference.v41_fp8 import (
                canonical_fp8_rows,
                split64_fp8_attention,
            )

            swa_data, swa_scales = canonical_fp8_rows(swa_packed, "swa")
            main_data, main_scales = canonical_fp8_rows(indexed_packed, "indexed")
            swa_local = swa_indices[:live].long() - page_size
            main_local = physical.long() - indexed_pid * page_size
            columns = torch.arange(width, device=device)[None]
            swa_valid = (columns < lengths[:live, None]) & (swa_local >= 0)
            main_valid = (columns < indexed_lengths[:live, None]) & (physical >= 0)
            key_data = torch.cat(
                (swa_data[swa_local.clamp_min(0)], main_data[main_local.clamp_min(0)]),
                dim=1,
            )
            key_scales = torch.cat(
                (
                    swa_scales[swa_local.clamp_min(0)],
                    main_scales[main_local.clamp_min(0)],
                ),
                dim=1,
            )
            expected, expected_lse = split64_fp8_attention(
                q[:live],
                key_data,
                key_scales,
                torch.cat((swa_valid, main_valid), dim=1),
                _SM_SCALE,
                qk_fp8=mode == "decode" and not plan.selection.config.single_pass,
                round_split_outputs=(
                    mode == "decode" and not plan.selection.config.single_pass
                ),
            )
        tolerance = 0.008 if use_fp8 else 0.035
        torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance)
        torch.testing.assert_close(
            lse,
            expected_lse,
            atol=0.005 if use_fp8 else 0.025,
            rtol=0.005 if use_fp8 else 0.01,
        )
        if live:
            assert torch.equal(actual[0], torch.zeros_like(actual[0]))
            assert torch.isneginf(lse[0]).all()

    warm_output, warm_lse = run(binding, output)
    check(warm_output, warm_lse, rows)
    # Runtime environment mutations must not change an already-selected plan.
    if arithmetic == "auto":
        monkeypatch.setenv("B12X_MLA_SM120_DSV41_NATIVE", "0" if use_fp8 else "h8")

    mla_session.freeze()
    graph = torch.cuda.CUDAGraph()
    try:
        for live in (3, 1, 0):
            live_binding = compressed_sparse_mla.bind(
                plan,
                scratch=storage,
                q=q[:live],
                swa_indices=swa_indices[:live],
                swa_lengths=lengths[:live],
                indexed_indices=logical[:live],
                indexed_lengths=indexed_lengths[:live],
                indexed_page_table=table[:live],
            )
            actual, lse = run(live_binding, output[:live])
            check(actual, lse, live)
        with torch.cuda.graph(graph):
            replay_binding = compressed_sparse_mla.bind(
                plan,
                scratch=storage,
                q=q,
                swa_indices=swa_indices,
                swa_lengths=lengths,
                indexed_indices=logical,
                indexed_lengths=indexed_lengths,
                indexed_page_table=table,
            )
            actual, lse = run(replay_binding, output)
        pointers = (
            output.data_ptr(),
            binding.scratch.final_lse.data_ptr(),
            binding.scratch.mapped_indices.data_ptr(),
        )
        # Mutate both page mapping and live source lengths after capture.
        table[0].copy_(table[0].flip(0))
        lengths[1:].fill_(3)
        indexed_lengths[1:].fill_(7)
        # Prepared decode and merge specialize these values. Rebinding a
        # shared scratch range must neither read nor initialize carrier words.
        binding.scratch.kv_chunk_size_ptr.fill_(-374)
        binding.scratch.num_chunks_ptr.fill_(937)
        output.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize(device)
        check(actual, lse, rows)
        assert binding.scratch.kv_chunk_size_ptr.item() == -374
        assert binding.scratch.num_chunks_ptr.item() == 937
        assert pointers == (
            output.data_ptr(),
            binding.scratch.final_lse.data_ptr(),
            binding.scratch.mapped_indices.data_ptr(),
        )
        if cache_snapshot is not None:
            assert swa_cache.dtype == indexed_cache.dtype == torch.uint8
            assert torch.equal(swa_cache, cache_snapshot[0])
            assert torch.equal(indexed_cache, cache_snapshot[1])
    finally:
        graph.reset()


@pytest.mark.parametrize(
    "mode,rows", [("decode", 24), ("decode", 32), ("decode", 40), ("extend", 128)]
)
def test_v41_bf16_constraint_preserves_packed_cache_and_replay(mode, rows, monkeypatch):
    device = require_sm120()
    with PreparationSession(device=device, autotune=True, compile_workers=2) as session:
        test_v41_heterogeneous_attention_replay_and_live_rows(
            heads=16,
            mode=mode,
            large_pool=False,
            fp8=False,
            monkeypatch=monkeypatch,
            mla_session=session,
            arithmetic="bf16",
            rows=rows,
        )


@pytest.mark.parametrize("cache_format", ["deepseek_v4", "deepseek_v41"])
@torch.inference_mode()
def test_prepared_compressed_swa_only_matches_bound_recipe(
    cache_format: str, mla_session
) -> None:
    from b12x.attention._shared.mla.compressed_reference import (
        pack_deepseek_v41_cache_reference,
    )

    device = require_sm120()
    page_size, heads = 64, 8
    q = torch.full((2, heads, 512), 0.125, device=device, dtype=torch.bfloat16)
    kv = torch.linspace(-0.5, 0.75, 64 * 512, device=device).reshape(64, 512).bfloat16()
    cache = (
        pack_deepseek_v41_cache_reference(kv, page_size=page_size, cache_kind="swa")
        if cache_format == "deepseek_v41"
        else pack_compressed_sparse_mla_kv_cache_reference(
            kv[:, :448], kv[:, 448:], page_size=page_size
        )
    )
    indices = torch.arange(64, device=device, dtype=torch.int32).repeat(2, 1)
    lengths = torch.tensor([64, 0], device=device, dtype=torch.int32)
    expected = compressed_sparse_mla_reference(
        q,
        cache,
        indices,
        lengths,
        swa_page_size=page_size,
        cache_format=cache_format,
        sm_scale=_SM_SCALE,
    )
    output = torch.empty_like(q)
    plan = compressed_sparse_mla.plan(
        compressed_sparse_mla.Caps(
            device=q.device,
            num_q_heads=heads,
            max_q_rows=2,
            max_width=64,
            swa_width=64,
            indexed_width=0,
            cache_format=cache_format,
        ),
        invocation=compressed_sparse_mla.invocation_from_tensors(
            q=q, swa_k_cache=cache, out=output
        ),
    )
    binding, storage = _prepare_binding(
        mla_session,
        plan,
        dict(q=q, swa_indices=indices, swa_lengths=lengths),
        dict(swa_k_cache=cache, sm_scale=_SM_SCALE),
        output,
    )
    mla_session.freeze()
    bound_result = compressed_sparse_mla.run(
        binding=binding,
        swa_k_cache=cache,
        swa_page_size=page_size,
        sm_scale=_SM_SCALE,
        out=output,
    )
    torch.testing.assert_close(bound_result, expected, atol=0.035, rtol=0.035)
    with pytest.raises(ValueError, match="cache_format differs"):
        compressed_sparse_mla.run(
            binding=binding,
            swa_k_cache=cache,
            swa_page_size=page_size,
            cache_format="deepseek_v4"
            if cache_format == "deepseek_v41"
            else "deepseek_v41",
            sm_scale=_SM_SCALE,
        )


@pytest.mark.parametrize("cache_kind,record_bytes", [("swa", 528), ("indexed", 288)])
def test_v41_cache_width_is_source_specific(cache_kind, record_bytes) -> None:
    page_size = 3
    cache = torch.empty((2, page_size * record_bytes), dtype=torch.uint8)
    _validate_compressed_cache_layout(
        cache,
        page_size=page_size,
        name="cache",
        cache_format="deepseek_v41",
        cache_kind=cache_kind,
    )
    with pytest.raises(ValueError, match="page byte width"):
        _validate_compressed_cache_layout(
            cache,
            page_size=page_size,
            name="cache",
            cache_format="deepseek_v41",
            cache_kind="indexed" if cache_kind == "swa" else "swa",
        )


@pytest.mark.parametrize("width", [128, 2048])
@pytest.mark.parametrize("page_size", [64, 128])
@pytest.mark.parametrize("row_shared", [False, True])
@torch.inference_mode()
def test_v41_mapped_decode_replay_rejects_invalid_slots(
    page_size, row_shared, width, mla_session
):
    from b12x.attention._shared.mla.compressed_reference import (
        pack_deepseek_v41_cache_reference,
    )

    device = require_sm120()
    rows, heads = 3, 16
    generator = torch.Generator(device=device).manual_seed(4100)
    q = (
        torch.randn((rows, heads, 512), device=device, generator=generator) * 0.2
    ).bfloat16()
    values = (
        torch.randn((3 * page_size, 512), device=device, generator=generator) * 0.2
    ).bfloat16()
    indexed = pack_deepseek_v41_cache_reference(
        values, page_size=page_size, cache_kind="indexed"
    )
    swa = pack_deepseek_v41_cache_reference(values[:64], page_size=64, cache_kind="swa")
    indexed_snapshot, swa_snapshot = indexed.clone(), swa.clone()
    swa_indices = torch.full((rows, 64), -1, device=device, dtype=torch.int32)
    swa_lengths = torch.zeros((rows,), device=device, dtype=torch.int32)
    pattern = torch.tensor(
        [
            0,
            page_size - 1,
            page_size,
            2 * page_size - 1,
            2 * page_size,
            2147483647,
            -1,
            -2147483648,
        ],
        device=device,
        dtype=torch.int32,
    )
    indices = pattern.repeat(rows, width // pattern.numel())
    lengths = torch.tensor([width, 7, 0], device=device, dtype=torch.int32)
    table = torch.tensor([[1, 2]], device=device, dtype=torch.int32)
    table = table.expand(rows, -1) if row_shared else table.repeat(rows, 1)
    output = torch.empty_like(q)
    plan = compressed_sparse_mla.plan(
        compressed_sparse_mla.Caps(
            device=q.device,
            num_q_heads=heads,
            max_q_rows=rows,
            max_width=64 + width,
            swa_width=64,
            indexed_width=width,
            max_page_table_width=2,
            swa_page_size=64,
            indexed_page_size=page_size,
            cache_format="deepseek_v41",
            compute_mode="bf16",
            mode="decode",
        ),
        invocation=compressed_sparse_mla.invocation_from_tensors(
            q=q, swa_k_cache=swa, indexed_k_cache=indexed, out=output
        ),
    )
    bind_args = dict(
        q=q,
        swa_indices=swa_indices,
        swa_lengths=swa_lengths,
        indexed_indices=indices,
        indexed_lengths=lengths,
        indexed_page_table=table,
    )
    run_args = dict(
        swa_k_cache=swa,
        swa_page_size=64,
        indexed_k_cache=indexed,
        indexed_page_size=page_size,
        sm_scale=_SM_SCALE,
    )
    binding, storage = _prepare_binding(mla_session, plan, bind_args, run_args, output)
    mla_session.freeze()

    def expected_slots(physical):
        # The reference consumes valid prefixes; compact masked holes in source order.
        compact = torch.full_like(physical, -1)
        counts = torch.empty_like(lengths)
        for row in range(rows):
            limit = max(0, min(width, int(lengths[row].item())))
            slots = physical[row, :limit]
            slots = slots[slots >= 0]
            count = int(slots.numel())
            compact[row, :count].copy_(slots)
            counts[row] = count
        return compressed_sparse_mla_reference(
            q,
            swa,
            swa_indices,
            swa_lengths,
            extra_k_cache=indexed,
            extra_indices=compact,
            extra_topk_lengths=counts,
            swa_page_size=64,
            extra_page_size=page_size,
            cache_format="deepseek_v41",
            sm_scale=_SM_SCALE,
        )

    def expected():
        logical = indices.long()
        page = logical // page_size
        pid = table.long().gather(1, page.clamp(0, 1))
        valid = (
            (logical >= 0)
            & (page < table.shape[1])
            & (pid >= 0)
            & (pid < indexed.shape[0])
        )
        physical = torch.where(valid, pid * page_size + logical % page_size, -1).int()
        return expected_slots(physical)

    def run(bound):
        return compressed_sparse_mla.run(binding=bound, out=output, **run_args)

    run(binding)
    torch.testing.assert_close(output, expected(), atol=0.035, rtol=0.035)
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph):
            run(binding)
        for (first, second), live_lengths in zip(
            [(-1, indexed.shape[0]), (2, 2147483647), (1, 0)],
            [(width, 7, 0), (65, 0, width - 1), (width, width // 2 + 3, 0)],
            strict=True,
        ):
            table[0].copy_(
                torch.tensor([first, second], device=device, dtype=torch.int32)
            )
            if not row_shared:
                table[1:].copy_(table[0])
            lengths.copy_(torch.tensor(live_lengths, device=device, dtype=torch.int32))
            output.fill_(float("nan"))
            allocated = torch.cuda.memory_stats()["allocation.all.allocated"]
            graph.replay()
            torch.cuda.synchronize(device)
            assert torch.cuda.memory_stats()["allocation.all.allocated"] == allocated
            torch.testing.assert_close(output, expected(), atol=0.035, rtol=0.035)
    finally:
        graph.reset()
    empty_binding = compressed_sparse_mla.bind(
        plan, scratch=storage, **(bind_args | {"indexed_page_table": table[:, :0]})
    )
    run(empty_binding)
    assert output.eq(0).all()

    indices.copy_(
        (
            torch.arange(width, device=device, dtype=torch.int32)
            % (indexed.shape[0] * page_size)
        ).expand(rows, -1)
    )
    indices[:, 3::8].fill_(-1)
    physical_binding = compressed_sparse_mla.bind(
        plan, scratch=storage, **(bind_args | {"indexed_page_table": None})
    )

    def physical_expected():
        return expected_slots(indices)

    run(physical_binding)
    assert output.ne(0).any(), "physical slots must contribute indexed values"
    torch.testing.assert_close(output, physical_expected(), atol=0.035, rtol=0.035)
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph):
            run(physical_binding)
        indices.copy_(indices.flip(1))
        output.fill_(float("nan"))
        allocated = torch.cuda.memory_stats()["allocation.all.allocated"]
        graph.replay()
        torch.cuda.synchronize(device)
        assert torch.cuda.memory_stats()["allocation.all.allocated"] == allocated
        torch.testing.assert_close(output, physical_expected(), atol=0.035, rtol=0.035)
    finally:
        graph.reset()
    assert torch.equal(indexed, indexed_snapshot)
    assert torch.equal(swa, swa_snapshot)


@pytest.mark.parametrize("swa_width", [64, 128])
@pytest.mark.parametrize("indexed_width", [0, 512])
@torch.inference_mode()
def test_v41_bf16_extend_mg2_matches_mg1_and_reference_across_boundaries(
    swa_width, indexed_width, mla_session
):
    from b12x._lib.utils.device import get_active_sm_count
    from b12x.attention._shared.mla.compressed_reference import (
        pack_deepseek_v41_cache_reference,
    )

    device = require_sm120()
    rows, heads = 9, 64
    mg2_planned_rows = max(rows, 1 + get_active_sm_count(device) // (heads // 16))
    generator = torch.Generator(device=device).manual_seed(
        4109 + swa_width + indexed_width
    )
    q = (
        torch.randn((rows, heads, 512), device=device, generator=generator) * 0.2
    ).bfloat16()
    sink = torch.linspace(-0.4, 0.3, heads, device=device, dtype=torch.float32)

    swa_vals = (
        torch.randn((256, 512), device=device, generator=generator) * 0.25
    ).bfloat16()
    swa = pack_deepseek_v41_cache_reference(swa_vals, page_size=256, cache_kind="swa")
    swa_indices = (
        torch.arange(swa_width, device=device, dtype=torch.int32)
        .unsqueeze(0)
        .repeat(rows, 1)
    )
    swa_indices[2, 5::13] = -1
    swa_lengths = torch.tensor(
        [min(x, swa_width) for x in (0, 1, 63, 64, 65, 127, 128, swa_width, 0)],
        device=device,
        dtype=torch.int32,
    )

    indexed = None
    indexed_indices = None
    indexed_lengths = None
    if indexed_width > 0:
        idx_vals = (
            torch.randn((12 * 64, 512), device=device, generator=generator) * 0.25
        ).bfloat16()
        indexed = pack_deepseek_v41_cache_reference(
            idx_vals, page_size=64, cache_kind="indexed"
        )
        indexed_indices = (
            (
                (torch.arange(indexed_width, device=device, dtype=torch.int32) * 3)
                % (12 * 64)
            )
            .unsqueeze(0)
            .repeat(rows, 1)
        )
        indexed_indices[4, 7::17] = -1
        indexed_lengths = torch.tensor(
            [512, 65, 129, 64, 63, 1, 0, 257, 0],
            device=device,
            dtype=torch.int32,
        )

    out_64 = torch.empty_like(q)
    plan_64 = compressed_sparse_mla.plan(
        compressed_sparse_mla.Caps(
            device=device,
            num_q_heads=heads,
            max_q_rows=mg2_planned_rows,
            max_width=swa_width + indexed_width,
            swa_width=swa_width,
            indexed_width=indexed_width,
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
            indexed_k_cache=indexed,
            attn_sink=sink,
            out=out_64,
            return_lse=True,
            lse_scale="base2",
        ),
    )
    bind_64 = dict(
        q=q,
        swa_indices=swa_indices,
        swa_lengths=swa_lengths,
    )
    run_64 = dict(
        swa_k_cache=swa,
        swa_page_size=256,
        attn_sink=sink,
        sm_scale=_SM_SCALE,
        return_lse=True,
        lse_scale="base2",
    )
    if indexed is not None:
        bind_64.update(indexed_indices=indexed_indices, indexed_lengths=indexed_lengths)
        run_64.update(indexed_k_cache=indexed, indexed_page_size=64)

    binding_64, _ = _prepare_binding(mla_session, plan_64, bind_64, run_64, out_64)
    assert plan_64._prepared.state.launch[0]._b12x_prefill_mg_partition == (2, 64, 0)

    # Also prepare a 16-head (mg_n_hg=1) plan to check bit-exact equivalence across all 4 head shards.
    q_16_init = q[:, :16].contiguous()
    out_16 = torch.empty_like(q_16_init)
    plan_16 = compressed_sparse_mla.plan(
        compressed_sparse_mla.Caps(
            device=device,
            num_q_heads=16,
            max_q_rows=rows,
            max_width=swa_width + indexed_width,
            swa_width=swa_width,
            indexed_width=indexed_width,
            max_page_table_width=1,
            swa_page_size=256,
            indexed_page_size=64,
            cache_format="deepseek_v41",
            compute_mode="bf16",
            mode="extend",
        ),
        invocation=compressed_sparse_mla.invocation_from_tensors(
            q=q_16_init,
            swa_k_cache=swa,
            indexed_k_cache=indexed,
            attn_sink=sink[:16].contiguous(),
            out=out_16,
            return_lse=True,
            lse_scale="base2",
        ),
    )
    bind_16 = dict(bind_64, q=q_16_init)
    run_16 = dict(run_64, attn_sink=sink[:16].contiguous())
    _, scratch_16 = _prepare_binding(mla_session, plan_16, bind_16, run_16, out_16)
    mla_session.freeze()

    _, lse_64 = compressed_sparse_mla.run(binding=binding_64, out=out_64, **run_64)

    for g in range(4):
        q_slice = q[:, g * 16 : (g + 1) * 16].contiguous()
        sink_slice = sink[g * 16 : (g + 1) * 16].contiguous()
        b_16 = compressed_sparse_mla.bind(
            plan_16, scratch=scratch_16, **(bind_16 | {"q": q_slice})
        )
        _, lse_16 = compressed_sparse_mla.run(
            binding=b_16, out=out_16, **(run_16 | {"attn_sink": sink_slice})
        )
        assert torch.equal(
            out_64[:, g * 16 : (g + 1) * 16].view(torch.uint16),
            out_16.view(torch.uint16),
        )
        assert torch.equal(
            lse_64[:, g * 16 : (g + 1) * 16].view(torch.uint32),
            lse_16.view(torch.uint32),
        )

    def _compact_valid_prefix(idx_2d: torch.Tensor, lens: torch.Tensor):
        comp_idx = torch.full_like(idx_2d, -1)
        comp_len = torch.zeros_like(lens)
        for r in range(idx_2d.shape[0]):
            lim = min(int(lens[r].item()), idx_2d.shape[1])
            valid_r = idx_2d[r, :lim]
            valid_r = valid_r[valid_r >= 0]
            comp_len[r] = int(valid_r.numel())
            if valid_r.numel() > 0:
                comp_idx[r, : valid_r.numel()] = valid_r
        return comp_idx, comp_len

    ref_swa_idx, ref_swa_len = _compact_valid_prefix(swa_indices, swa_lengths)
    if indexed is not None:
        ref_idx_idx, ref_idx_len = _compact_valid_prefix(
            indexed_indices, indexed_lengths
        )
    else:
        ref_idx_idx, ref_idx_len = None, None

    ref_out, ref_lse = compressed_sparse_mla_reference(
        q,
        swa,
        ref_swa_idx,
        ref_swa_len,
        extra_k_cache=indexed,
        extra_indices=ref_idx_idx,
        extra_topk_lengths=ref_idx_len,
        swa_page_size=256,
        extra_page_size=64,
        cache_format="deepseek_v41",
        attn_sink=sink,
        sm_scale=_SM_SCALE,
        return_lse=True,
    )
    torch.testing.assert_close(out_64, ref_out, atol=3e-3, rtol=3e-3)
    torch.testing.assert_close(
        lse_64, ref_lse * 1.4426950408889634, atol=1e-4, rtol=1e-4
    )


@pytest.mark.parametrize("indexed_width", [0, 512])
@torch.inference_mode()
def test_v41_bf16_extend_causal_tile_skip_edge_lengths_and_graph_replay(
    indexed_width: int, mla_session
) -> None:
    """Verify streaming Q/O, fused S4/S5 barriers, and exact causal/short-row
    tile skipping across all edge lengths, mixed 0/512 rows, and zero-alloc
    CUDA-graph replay."""
    from b12x.attention._shared.mla.compressed_reference import (
        pack_deepseek_v41_cache_reference,
    )

    device = require_sm120()
    heads = 64
    swa_width = 128
    # Cover every tile boundary: 0, 1, 17, 63, 64, 65, 127, 128, 255, 512,
    # including swa=0 + indexed>0, swa>0 + indexed=0, and all-empty rows.
    edge_pairs = [
        (0, 0),
        (0, 1),
        (0, 64),
        (0, 512),
        (1, 0),
        (17, 1),
        (63, 17),
        (64, 63),
        (65, 64),
        (127, 65),
        (128, 128),
        (128, 255),
        (128, 512),
        (64, 512),
        (1, 512),
        (0, 255),
    ]
    rows = len(edge_pairs)
    gen = torch.Generator(device=device).manual_seed(4201 + indexed_width)
    q = (
        torch.randn((rows, heads, 512), device=device, generator=gen) * 0.25
    ).bfloat16()
    sink = torch.linspace(-0.5, 0.4, heads, device=device, dtype=torch.float32)

    swa_vals = (torch.randn((256, 512), device=device, generator=gen) * 0.25).bfloat16()
    swa = pack_deepseek_v41_cache_reference(swa_vals, page_size=256, cache_kind="swa")
    swa_indices = (
        torch.arange(swa_width, device=device, dtype=torch.int32)
        .unsqueeze(0)
        .repeat(rows, 1)
    )
    swa_indices[5, 3::11] = -1
    swa_lengths = torch.tensor(
        [p[0] for p in edge_pairs], device=device, dtype=torch.int32
    )

    indexed = None
    indexed_indices = None
    indexed_lengths = None
    if indexed_width > 0:
        idx_vals = (
            torch.randn((16 * 64, 512), device=device, generator=gen) * 0.25
        ).bfloat16()
        indexed = pack_deepseek_v41_cache_reference(
            idx_vals, page_size=64, cache_kind="indexed"
        )
        indexed_indices = (
            (
                (torch.arange(indexed_width, device=device, dtype=torch.int32) * 5 + 7)
                % (16 * 64)
            )
            .unsqueeze(0)
            .repeat(rows, 1)
        )
        indexed_indices[9, 11::19] = -1
        indexed_lengths = torch.tensor(
            [p[1] for p in edge_pairs], device=device, dtype=torch.int32
        )

    out = torch.empty_like(q)
    plan = compressed_sparse_mla.plan(
        compressed_sparse_mla.Caps(
            device=device,
            num_q_heads=heads,
            max_q_rows=rows,
            max_width=swa_width + indexed_width,
            swa_width=swa_width,
            indexed_width=indexed_width,
            max_page_table_width=1,
            swa_page_size=256,
            indexed_page_size=64,
            cache_format="deepseek_v41",
            compute_mode="bf16",
            mode="extend",
            use_cuda_graph=True,
        ),
        invocation=compressed_sparse_mla.invocation_from_tensors(
            q=q,
            swa_k_cache=swa,
            indexed_k_cache=indexed,
            attn_sink=sink,
            out=out,
            return_lse=True,
            lse_scale="base2",
        ),
    )
    bind_args = dict(q=q, swa_indices=swa_indices, swa_lengths=swa_lengths)
    run_args = dict(
        swa_k_cache=swa,
        swa_page_size=256,
        attn_sink=sink,
        sm_scale=_SM_SCALE,
        return_lse=True,
        lse_scale="base2",
    )
    if indexed is not None:
        bind_args.update(
            indexed_indices=indexed_indices, indexed_lengths=indexed_lengths
        )
        run_args.update(indexed_k_cache=indexed, indexed_page_size=64)

    binding, _ = _prepare_binding(mla_session, plan, bind_args, run_args, out)
    mla_session.freeze()

    def _compact(idx_2d: torch.Tensor, lens: torch.Tensor):
        comp_idx = torch.full_like(idx_2d, -1)
        comp_len = torch.zeros_like(lens)
        for r in range(idx_2d.shape[0]):
            lim = min(int(lens[r].item()), idx_2d.shape[1])
            valid_r = idx_2d[r, :lim]
            valid_r = valid_r[valid_r >= 0]
            comp_len[r] = int(valid_r.numel())
            if valid_r.numel() > 0:
                comp_idx[r, : valid_r.numel()] = valid_r
        return comp_idx, comp_len

    def _check(actual_out: torch.Tensor, actual_lse: torch.Tensor) -> None:
        ref_swa_i, ref_swa_l = _compact(swa_indices, swa_lengths)
        if indexed is not None:
            ref_idx_i, ref_idx_l = _compact(indexed_indices, indexed_lengths)
        else:
            ref_idx_i, ref_idx_l = None, None
        ref_out, ref_lse = compressed_sparse_mla_reference(
            q,
            swa,
            ref_swa_i,
            ref_swa_l,
            extra_k_cache=indexed,
            extra_indices=ref_idx_i,
            extra_topk_lengths=ref_idx_l,
            swa_page_size=256,
            extra_page_size=64,
            cache_format="deepseek_v41",
            attn_sink=sink,
            sm_scale=_SM_SCALE,
            return_lse=True,
        )
        torch.testing.assert_close(actual_out, ref_out, atol=3e-3, rtol=3e-3)
        torch.testing.assert_close(
            actual_lse, ref_lse * 1.4426950408889634, atol=1e-4, rtol=1e-4
        )
        # Empty rows must be exact zero output and sink_log2 LSE.
        empty_mask = (swa_lengths == 0) & (
            (indexed_lengths == 0) if indexed_lengths is not None else True
        )
        if empty_mask.any():
            assert torch.equal(
                actual_out[empty_mask], torch.zeros_like(actual_out[empty_mask])
            )

    _, lse = compressed_sparse_mla.run(binding=binding, out=out, **run_args)
    torch.cuda.synchronize(device)
    _check(out, lse)

    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph):
            _, g_lse = compressed_sparse_mla.run(binding=binding, out=out, **run_args)
        # Mutate live lengths across extremes (all-empty, flipped, causal ramp)
        # and assert zero allocations + numerical parity on every replay.
        mutations = [
            (
                torch.zeros_like(swa_lengths),
                torch.zeros_like(indexed_lengths) if indexed is not None else None,
            ),
            (
                swa_lengths.flip(0).clone(),
                indexed_lengths.flip(0).clone() if indexed is not None else None,
            ),
            (
                torch.arange(1, rows + 1, device=device, dtype=torch.int32).clamp(
                    max=swa_width
                ),
                (torch.arange(rows, device=device, dtype=torch.int32) * 33).clamp(
                    max=indexed_width
                )
                if indexed is not None
                else None,
            ),
        ]
        for new_swa_l, new_idx_l in mutations:
            swa_lengths.copy_(new_swa_l)
            if indexed is not None and new_idx_l is not None:
                indexed_lengths.copy_(new_idx_l)
            out.fill_(float("nan"))
            allocated = torch.cuda.memory_stats()["allocation.all.allocated"]
            graph.replay()
            torch.cuda.synchronize(device)
            assert torch.cuda.memory_stats()["allocation.all.allocated"] == allocated
            _check(out, g_lse)
    finally:
        graph.reset()


@pytest.mark.parametrize("q_rows,kv_len", [(1, 64), (512, 8192), (2048, 131072)])
@torch.inference_mode()
def test_v41_bf16_extend_large_context_and_chunk0_ramp_parity(
    q_rows: int, kv_len: int, mla_session
) -> None:
    """Exercise production Q/KV scales (q=1..2048, kv_len=64..131072) with
    causal Chunk-0 ramps and verify exact parity on sampled rows."""
    from b12x.attention._shared.mla.compressed_reference import (
        pack_deepseek_v41_cache_reference,
    )

    device = require_sm120()
    heads = 64
    swa_width = 128
    indexed_width = 512
    gen = torch.Generator(device=device).manual_seed(4300 + q_rows)
    q = (
        torch.randn((q_rows, heads, 512), device=device, generator=gen) * 0.2
    ).bfloat16()
    swa_page_size = min(128 + q_rows, 4096)
    swa_vals = (
        torch.randn((swa_page_size, 512), device=device, generator=gen) * 0.25
    ).bfloat16()
    swa = pack_deepseek_v41_cache_reference(
        swa_vals, page_size=swa_page_size, cache_kind="swa"
    )
    comp_tokens = max(indexed_width, ((kv_len // 2) + 63) // 64 * 64)
    idx_vals = (
        torch.randn((comp_tokens, 512), device=device, generator=gen) * 0.25
    ).bfloat16()
    indexed = pack_deepseek_v41_cache_reference(
        idx_vals, page_size=64, cache_kind="indexed"
    )
    pos = torch.arange(q_rows, device=device, dtype=torch.int32)
    swa_indices = (
        torch.arange(swa_width, device=device, dtype=torch.int32)
        .unsqueeze(0)
        .repeat(q_rows, 1)
    )
    swa_lengths = (pos + 1).clamp(max=swa_width)
    indexed_indices = (
        (
            (pos.unsqueeze(1) * 37 + 1) * 19
            + torch.arange(indexed_width, device=device, dtype=torch.int32).unsqueeze(0)
            * 13
        )
        % comp_tokens
    ).to(torch.int32)
    indexed_lengths = ((pos + 1) // 2).clamp(max=indexed_width)

    out = torch.empty_like(q)
    plan = compressed_sparse_mla.plan(
        compressed_sparse_mla.Caps(
            device=device,
            num_q_heads=heads,
            max_q_rows=q_rows,
            max_width=swa_width + indexed_width,
            swa_width=swa_width,
            indexed_width=indexed_width,
            max_page_table_width=1,
            swa_page_size=swa_page_size,
            indexed_page_size=64,
            cache_format="deepseek_v41",
            compute_mode="bf16",
            mode="extend",
        ),
        invocation=compressed_sparse_mla.invocation_from_tensors(
            q=q,
            swa_k_cache=swa,
            indexed_k_cache=indexed,
            out=out,
            return_lse=True,
            lse_scale="base2",
        ),
    )
    bind_args = dict(
        q=q,
        swa_indices=swa_indices,
        swa_lengths=swa_lengths,
        indexed_indices=indexed_indices,
        indexed_lengths=indexed_lengths,
    )
    run_args = dict(
        swa_k_cache=swa,
        swa_page_size=swa_page_size,
        indexed_k_cache=indexed,
        indexed_page_size=64,
        sm_scale=_SM_SCALE,
        return_lse=True,
        lse_scale="base2",
    )
    binding, _ = _prepare_binding(mla_session, plan, bind_args, run_args, out)
    mla_session.freeze()

    _, lse = compressed_sparse_mla.run(binding=binding, out=out, **run_args)
    torch.cuda.synchronize(device)

    sample_rows = sorted(
        {0, min(63, q_rows - 1), min(128, q_rows - 1), min(511, q_rows - 1), q_rows - 1}
    )
    sample_idx = torch.tensor(sample_rows, device=device, dtype=torch.long)
    ref_out, ref_lse = compressed_sparse_mla_reference(
        q[sample_idx],
        swa,
        swa_indices[sample_idx],
        swa_lengths[sample_idx],
        extra_k_cache=indexed,
        extra_indices=indexed_indices[sample_idx],
        extra_topk_lengths=indexed_lengths[sample_idx],
        swa_page_size=swa_page_size,
        extra_page_size=64,
        cache_format="deepseek_v41",
        sm_scale=_SM_SCALE,
        return_lse=True,
    )
    torch.testing.assert_close(out[sample_idx], ref_out, atol=3e-3, rtol=3e-3)
    torch.testing.assert_close(
        lse[sample_idx], ref_lse * 1.4426950408889634, atol=1e-4, rtol=1e-4
    )


@pytest.mark.parametrize("swa_width,indexed_width", [(128, 0), (128, 512), (64, 512)])
@pytest.mark.parametrize("with_sink", [False, True])
@pytest.mark.parametrize("lse_scale", ["base2", "natural"])
@torch.inference_mode()
def test_v41_bf16_decode_single_split_direct_output_matches_reference_and_multisplit(
    swa_width: int,
    indexed_width: int,
    with_sink: bool,
    lse_scale: str,
    mla_session,
) -> None:
    """Single-split DSV4.1 BF16 decode bypasses merge and matches reference/multi-split."""
    from b12x.attention._shared.mla.compressed_reference import (
        pack_deepseek_v41_cache_reference,
    )

    device = require_sm120()
    rows, heads = 9, 16
    gen = torch.Generator(device=device).manual_seed(
        4200 + swa_width + indexed_width + int(with_sink)
    )
    q = (torch.randn((rows, heads, 512), device=device, generator=gen) * 0.2).bfloat16()
    sink = (
        torch.linspace(-0.4, 0.3, heads, device=device, dtype=torch.float32)
        if with_sink
        else None
    )

    swa_vals = (torch.randn((128, 512), device=device, generator=gen) * 0.25).bfloat16()
    swa = pack_deepseek_v41_cache_reference(swa_vals, page_size=64, cache_kind="swa")
    swa_indices = (
        torch.arange(swa_width, device=device, dtype=torch.int32)
        .unsqueeze(0)
        .repeat(rows, 1)
    )
    swa_indices[2, 5::13] = -1
    swa_lengths = torch.tensor(
        [min(x, swa_width) for x in (0, 1, 63, 64, 65, 127, 128, swa_width, 0)],
        device=device,
        dtype=torch.int32,
    )

    indexed = None
    indexed_indices = None
    indexed_lengths = None
    if indexed_width > 0:
        idx_vals = (
            torch.randn((10 * 64, 512), device=device, generator=gen) * 0.25
        ).bfloat16()
        indexed = pack_deepseek_v41_cache_reference(
            idx_vals, page_size=64, cache_kind="indexed"
        )
        indexed_indices = (
            (
                (torch.arange(indexed_width, device=device, dtype=torch.int32) * 3)
                % (10 * 64)
            )
            .unsqueeze(0)
            .repeat(rows, 1)
        )
        indexed_indices[4, 7::17] = -1
        indexed_lengths = torch.tensor(
            [0, 512, 65, 129, 64, 63, 1, 257, 0],
            device=device,
            dtype=torch.int32,
        )

    out_direct = torch.full_like(q, float("nan"))
    caps = compressed_sparse_mla.Caps(
        device=device,
        num_q_heads=heads,
        max_q_rows=rows,
        max_width=swa_width + indexed_width,
        swa_width=swa_width,
        indexed_width=indexed_width,
        max_page_table_width=1,
        swa_page_size=64,
        indexed_page_size=64,
        cache_format="deepseek_v41",
        compute_mode="bf16",
        mode="decode",
    )
    invocation = compressed_sparse_mla.invocation_from_tensors(
        q=q,
        swa_k_cache=swa,
        indexed_k_cache=indexed,
        attn_sink=sink,
        out=out_direct,
        return_lse=True,
        lse_scale=lse_scale,
    )
    base_plan = compressed_sparse_mla.plan(caps, invocation=invocation)
    default_cfg = TUNING.configure(
        base_plan.query, device=mla_session.device.identity
    ).default
    direct_cfg = replace(
        default_cfg,
        max_chunks_per_row=1,
        split_chunk_size=1024,
        v41_compute_mode="bf16",
        v41_heads_per_block=16,
    )
    direct_plan = compressed_sparse_mla.plan(
        caps, invocation=invocation, override=direct_cfg
    )

    bind_args = dict(q=q, swa_indices=swa_indices, swa_lengths=swa_lengths)
    run_args = dict(
        swa_k_cache=swa,
        swa_page_size=64,
        attn_sink=sink,
        sm_scale=_SM_SCALE,
        return_lse=True,
        lse_scale=lse_scale,
    )
    if indexed is not None:
        bind_args.update(
            indexed_indices=indexed_indices, indexed_lengths=indexed_lengths
        )
        run_args.update(indexed_k_cache=indexed, indexed_page_size=64)

    binding_direct, _ = _prepare_binding(
        mla_session, direct_plan, bind_args, run_args, out_direct
    )
    mla_session.freeze()
    _, lse_direct = compressed_sparse_mla.run(
        binding=binding_direct, out=out_direct, **run_args
    )

    def _compact_valid_prefix(idx_2d: torch.Tensor, lens: torch.Tensor):
        comp_idx = torch.full_like(idx_2d, -1)
        comp_len = torch.zeros_like(lens)
        for r in range(idx_2d.shape[0]):
            lim = min(int(lens[r].item()), idx_2d.shape[1])
            valid_r = idx_2d[r, :lim]
            valid_r = valid_r[valid_r >= 0]
            comp_len[r] = int(valid_r.numel())
            if valid_r.numel() > 0:
                comp_idx[r, : valid_r.numel()] = valid_r
        return comp_idx, comp_len

    ref_swa_idx, ref_swa_len = _compact_valid_prefix(swa_indices, swa_lengths)
    if indexed is not None:
        ref_idx_idx, ref_idx_len = _compact_valid_prefix(
            indexed_indices, indexed_lengths
        )
    else:
        ref_idx_idx, ref_idx_len = None, None

    ref_out, ref_lse = compressed_sparse_mla_reference(
        q,
        swa,
        ref_swa_idx,
        ref_swa_len,
        extra_k_cache=indexed,
        extra_indices=ref_idx_idx,
        extra_topk_lengths=ref_idx_len,
        swa_page_size=64,
        extra_page_size=64,
        cache_format="deepseek_v41",
        attn_sink=sink,
        sm_scale=_SM_SCALE,
        return_lse=True,
    )
    expected_lse = ref_lse * 1.4426950408889634 if lse_scale == "base2" else ref_lse
    torch.testing.assert_close(out_direct, ref_out, atol=3e-3, rtol=3e-3)
    torch.testing.assert_close(lse_direct, expected_lse, atol=1e-3, rtol=1e-3)
    assert torch.equal(out_direct[0], torch.zeros_like(out_direct[0]))
    assert torch.equal(out_direct[8], torch.zeros_like(out_direct[8]))
    if not with_sink:
        assert torch.isneginf(lse_direct[0]).all()
        assert torch.isneginf(lse_direct[8]).all()


def test_v41_bf16_mg2_3buf_smem_and_schedule_invariants() -> None:
    """CPU-only verification of DSV4.1 BF16 MG2 3-buffer SMEM layout and mbarrier phases."""
    from b12x.attention._shared.mla.smem import SM120_SMEM_CARVEOUT_BYTES
    from b12x.attention._shared.mla.smem_mg import (
        get_prefill_mg_shared_storage_cls,
        make_smem_layout_mg,
    )
    from b12x.attention._shared.mla.traits import (
        ComputeMode,
        ModelType,
        ScaleFormat,
        make_unified_traits,
    )

    traits = make_unified_traits(
        ModelType.DSV41, ComputeMode.BF16, ScaleFormat.NVFP4_E4M3
    )
    l1 = make_smem_layout_mg(traits, mg_n_hg=1)
    assert l1.kv_bufs == 2
    assert l1.kv_smem_stride == 544
    # DSV4.1 BF16 reserves 10 mbarriers (80 B): SWA/indexed full + empty pipelines.
    assert l1.mbar_bytes == 80
    assert l1.total_bytes < SM120_SMEM_CARVEOUT_BYTES
    assert get_prefill_mg_shared_storage_cls(traits, mg_n_hg=1).size_in_bytes() == (
        l1.total_bytes
    )

    l2 = make_smem_layout_mg(traits, mg_n_hg=2)
    assert l2.heads_per_cta == 32
    assert l2.kv_bufs == 3
    assert l2.kv_smem_stride == 304
    assert l2.kv_fp8_buf_bytes == 64 * 304
    # SWA occupies slots 0..1 while slot 2 prefetches indexed tile 0 concurrently.
    assert l2.kv_fp8_buf_bytes * (l2.kv_bufs - 1) >= 64 * 544
    assert l2.mbar_bytes == 80
    assert l2.mbar_bytes % 16 == 0
    assert l2.total_bytes < SM120_SMEM_CARVEOUT_BYTES
    assert get_prefill_mg_shared_storage_cls(traits, mg_n_hg=2).size_in_bytes() == (
        l2.total_bytes
    )

    swa_range = (0, 64 * 544)
    slot_bytes = l2.kv_fp8_buf_bytes

    def slot_range(slot: int) -> tuple[int, int]:
        return (slot * slot_bytes, (slot + 1) * slot_bytes)

    def overlaps(a: tuple[int, int], b: tuple[int, int]) -> bool:
        return a[0] < b[1] and b[0] < a[1]

    for active_main in range(11):
        for num_extra in range(11):
            loop_tiles = active_main + num_extra
            idx_buf_off = 2 if active_main > 0 else 0

            io_ops: list[tuple] = []
            if loop_tiles > 0:
                if active_main == 0:
                    io_ops.append(("write", slot_range(0), 0, ("extra", 0)))
                else:
                    io_ops.append(("write", swa_range, 0, ("swa", 0)))
            for lc_io_swa in range(active_main):
                if lc_io_swa == active_main - 1 and num_extra > 0:
                    io_ops.append(("write", slot_range(2), 2, ("extra", 0)))
                io_ops.append(("bar1",))
                next_lc = lc_io_swa + 1
                if next_lc < active_main:
                    io_ops.append(("write", swa_range, next_lc & 1, ("swa", next_lc)))
            for pre_cis in range(2):
                cis_p = pre_cis + 1
                if cis_p < num_extra:
                    buf_p = (cis_p + idx_buf_off) % 3
                    io_ops.append(("write", slot_range(buf_p), buf_p, ("extra", cis_p)))
            for lc_io_idx in range(num_extra):
                io_ops.append(("bar1",))
                next_cis = lc_io_idx + 3
                if next_cis < num_extra:
                    buf = (next_cis + idx_buf_off) % 3
                    io_ops.append(("write", slot_range(buf), buf, ("extra", next_cis)))

            math_ops: list[tuple] = []
            if loop_tiles > 0:
                math_ops.append(("wait", 0, 0))
            p0_base = (active_main + 1) >> 1
            p1_base = active_main >> 1
            for ci_swa in range(active_main):
                next_swa = ci_swa + 1
                if next_swa < active_main:
                    next_slot, next_phase = next_swa & 1, (next_swa >> 1) & 1
                else:
                    next_slot, next_phase = 2, 0
                math_ops.append(("read", swa_range, ("swa", ci_swa)))
                math_ops.append(("bar1",))
                if ci_swa + 1 < loop_tiles:
                    math_ops.append(("wait", next_slot, next_phase))
            for cis_idx in range(num_extra):
                ci_idx = active_main + cis_idx
                buf_idx = (cis_idx + idx_buf_off) % 3
                next_cis = cis_idx + 1
                next_slot = (next_cis + idx_buf_off) % 3
                cycle = next_cis // 3
                base_p = 0
                if active_main > 0:
                    if next_slot == 0:
                        base_p = p0_base
                    elif next_slot == 1:
                        base_p = p1_base
                next_phase = (base_p + cycle) & 1
                math_ops.append(("read", slot_range(buf_idx), ("extra", cis_idx)))
                math_ops.append(("bar1",))
                if ci_idx + 1 < loop_tiles:
                    math_ops.append(("wait", next_slot, next_phase))

            io_epochs: list[list[tuple]] = [[]]
            for op in io_ops:
                if op[0] == "bar1":
                    io_epochs.append([])
                else:
                    io_epochs[-1].append(op)
            math_epochs: list[list[tuple]] = [[]]
            for op in math_ops:
                if op[0] == "bar1":
                    math_epochs.append([])
                else:
                    math_epochs[-1].append(op)
            assert len(io_epochs) == len(math_epochs)

            mbar_count = [0, 0, 0]
            mbar_pending = [0, 0, 0]
            mbar_payload: list[tuple | None] = [None, None, None]
            mbar_range: list[tuple[int, int] | None] = [None, None, None]
            for io_w, m_ops in zip(io_epochs, math_epochs, strict=True):
                for _, wrange, mslot, payload in io_w:
                    assert mbar_pending[mslot] == 0
                    for s in range(3):
                        if mbar_pending[s] > 0:
                            assert mbar_range[s] is not None
                            assert not overlaps(wrange, mbar_range[s])
                    mbar_count[mslot] += 1
                    mbar_pending[mslot] += 1
                    mbar_payload[mslot] = payload
                    mbar_range[mslot] = wrange
                waits = [op for op in m_ops if op[0] == "wait"]
                reads = [op for op in m_ops if op[0] == "read"]
                consumed_slot = None
                if waits:
                    _, wslot, wphase = waits[0]
                    assert mbar_pending[wslot] == 1
                    assert ((mbar_count[wslot] - 1) & 1) == wphase
                    consumed_slot = wslot
                if reads:
                    _, rrange, expected_payload = reads[0]
                    assert consumed_slot is not None
                    assert mbar_payload[consumed_slot] == expected_payload
                    assert mbar_range[consumed_slot] == rrange
                if consumed_slot is not None:
                    mbar_pending[consumed_slot] -= 1
            assert mbar_pending == [0, 0, 0]


@torch.inference_mode()
def test_v41_bf16_extend_3buf_wraparound_and_partial_validity(mla_session) -> None:
    """Exercise DSV4.1 BF16 MG2 (32 heads/CTA) 3-buf KV wraparound and XV branches."""
    from b12x._lib.utils.device import get_active_sm_count
    from b12x.attention._shared.mla.compressed_reference import (
        pack_deepseek_v41_cache_reference,
    )

    device = require_sm120()
    heads, page_size = 32, 64
    mg2_planned_rows = max(14, 1 + get_active_sm_count(device) // (heads // 16))
    swa_width, indexed_width = 256, 384
    # Cover M=0..4 x E=0..6, partial tails, empty row, and all-invalid middle tiles.
    row_specs = [
        (0, 0),
        (0, 17),
        (0, 64),
        (0, 131),
        (0, 260),
        (0, 384),
        (19, 0),
        (64, 1),
        (65, 200),
        (128, 325),
        (193, 384),
        (256, 0),
        (256, 129),
        (256, 384),
    ]
    rows = len(row_specs)
    gen = torch.Generator(device=device).manual_seed(4160)
    group_scales = torch.linspace(0.05, 0.65, 32, device=device).repeat_interleave(16)
    swa_kv = (
        torch.randn((swa_width, 512), device=device, generator=gen) * group_scales
    ).bfloat16()
    indexed_kv = (
        torch.randn((indexed_width, 512), device=device, generator=gen)
        * group_scales.flip(0)
        * 2.5
    ).bfloat16()
    swa_packed = pack_deepseek_v41_cache_reference(
        swa_kv, page_size=page_size, cache_kind="swa"
    )
    indexed_packed = pack_deepseek_v41_cache_reference(
        indexed_kv, page_size=page_size, cache_kind="indexed"
    )
    swa_cache = torch.empty(
        (swa_packed.shape[0] + 1, swa_packed.shape[1]),
        device=device,
        dtype=torch.uint8,
    )
    swa_cache[0].fill_(127)
    swa_cache[1:].copy_(swa_packed)
    indexed_cache = torch.empty(
        (indexed_packed.shape[0] + 1, indexed_packed.shape[1]),
        device=device,
        dtype=torch.uint8,
    )
    indexed_cache[0].fill_(127)
    indexed_cache[1:].copy_(indexed_packed)

    q = (torch.randn((rows, heads, 512), device=device, generator=gen) * 0.2).bfloat16()
    swa_indices = (
        torch.arange(swa_width, device=device, dtype=torch.int32).repeat(rows, 1)
        + page_size
    )
    indexed_indices = (
        torch.arange(indexed_width, device=device, dtype=torch.int32).repeat(rows, 1)
        + page_size
    )
    # Inject partial-validity (-1) holes and one all-invalid middle tile so
    # s6_xv_dsv41_source_mg2 exercises all_valid, mixed, and none_valid paths.
    swa_indices[8, 10:15] = -1
    indexed_indices[9, 64:128] = -1
    indexed_indices[10, 130:140] = -1
    swa_lengths = torch.tensor(
        [m for m, _ in row_specs], device=device, dtype=torch.int32
    )
    indexed_lengths = torch.tensor(
        [e for _, e in row_specs], device=device, dtype=torch.int32
    )

    caps = compressed_sparse_mla.Caps(
        device=device,
        num_q_heads=heads,
        max_q_rows=mg2_planned_rows,
        max_width=swa_width + indexed_width,
        swa_width=swa_width,
        indexed_width=indexed_width,
        swa_page_size=page_size,
        indexed_page_size=page_size,
        cache_format="deepseek_v41",
        compute_mode="bf16",
        mode="extend",
        max_chunks_per_row=1,
    )
    output = torch.full_like(q, float("nan"))
    invocation = compressed_sparse_mla.invocation_from_tensors(
        q=q,
        swa_k_cache=swa_cache,
        indexed_k_cache=indexed_cache,
        out=output,
        return_lse=True,
        lse_scale="natural",
    )
    # Pin swa32_pipe=False so this test specifically exercises the 3-buf 64-row
    # MG2 KV wraparound path against 16-head MG1 for bit-exact parity.
    plan = compressed_sparse_mla.plan(
        caps,
        invocation=invocation,
        override=compressed_sparse_mla.SparseMlaConfig(
            max_chunks_per_row=1,
            split_chunk_size=1,
            single_pass=True,
            v41_compute_mode="bf16",
            v41_heads_per_block=16,
            swa32_pipe=False,
        ),
    )
    bind_args = dict(
        q=q,
        swa_indices=swa_indices,
        swa_lengths=swa_lengths,
        indexed_indices=indexed_indices,
        indexed_lengths=indexed_lengths,
    )
    run_args = dict(
        swa_k_cache=swa_cache,
        swa_page_size=page_size,
        indexed_k_cache=indexed_cache,
        indexed_page_size=page_size,
        sm_scale=_SM_SCALE,
        return_lse=True,
        lse_scale="natural",
    )
    binding, _ = _prepare_binding(mla_session, plan, bind_args, run_args, output)
    assert plan._prepared.state.launch[0]._b12x_prefill_mg_partition == (2, 32, 0)

    # Also prepare a 16-head (mg_n_hg=1, 2-buf) plan to check bit-exact parity.
    q_16_init = q[:, :16].contiguous()
    out_16 = torch.empty_like(q_16_init)
    plan_16 = compressed_sparse_mla.plan(
        compressed_sparse_mla.Caps(
            device=device,
            num_q_heads=16,
            max_q_rows=rows,
            max_width=swa_width + indexed_width,
            swa_width=swa_width,
            indexed_width=indexed_width,
            swa_page_size=page_size,
            indexed_page_size=page_size,
            cache_format="deepseek_v41",
            compute_mode="bf16",
            mode="extend",
            max_chunks_per_row=1,
        ),
        invocation=compressed_sparse_mla.invocation_from_tensors(
            q=q_16_init,
            swa_k_cache=swa_cache,
            indexed_k_cache=indexed_cache,
            out=out_16,
            return_lse=True,
            lse_scale="natural",
        ),
    )
    bind_16 = dict(bind_args, q=q_16_init)
    _, scratch_16 = _prepare_binding(mla_session, plan_16, bind_16, run_args, out_16)
    mla_session.freeze()

    actual, actual_lse = compressed_sparse_mla.run(
        binding=binding, out=output, **run_args
    )
    for g in range(2):
        q_slice = q[:, g * 16 : (g + 1) * 16].contiguous()
        b_16 = compressed_sparse_mla.bind(
            plan_16, scratch=scratch_16, **(bind_16 | {"q": q_slice})
        )
        out_16.fill_(float("nan"))
        _, lse_16 = compressed_sparse_mla.run(binding=b_16, out=out_16, **run_args)
        assert torch.equal(
            actual[:, g * 16 : (g + 1) * 16].view(torch.uint16),
            out_16.view(torch.uint16),
        )
        assert torch.equal(
            actual_lse[:, g * 16 : (g + 1) * 16].view(torch.uint32),
            lse_16.view(torch.uint32),
        )
    torch.cuda.synchronize(device)

    def _compact_valid_prefix(
        idx_2d: torch.Tensor, lens: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        comp_idx = torch.full_like(idx_2d, -1)
        comp_len = torch.zeros_like(lens)
        for r in range(idx_2d.shape[0]):
            lim = min(int(lens[r].item()), idx_2d.shape[1])
            valid_r = idx_2d[r, :lim]
            valid_r = valid_r[valid_r >= 0]
            comp_len[r] = int(valid_r.numel())
            if valid_r.numel() > 0:
                comp_idx[r, : valid_r.numel()] = valid_r
        return comp_idx, comp_len

    ref_swa_idx, ref_swa_len = _compact_valid_prefix(swa_indices, swa_lengths)
    ref_idx_idx, ref_idx_len = _compact_valid_prefix(indexed_indices, indexed_lengths)

    expected, expected_lse = compressed_sparse_mla_reference(
        q,
        swa_cache,
        ref_swa_idx,
        ref_swa_len,
        extra_k_cache=indexed_cache,
        extra_indices=ref_idx_idx,
        extra_topk_lengths=ref_idx_len,
        swa_page_size=page_size,
        extra_page_size=page_size,
        sm_scale=_SM_SCALE,
        return_lse=True,
        cache_format="deepseek_v41",
    )
    torch.testing.assert_close(actual, expected, atol=0.035, rtol=0.035)
    torch.testing.assert_close(actual_lse, expected_lse, atol=0.025, rtol=0.01)
    assert torch.equal(actual[0], torch.zeros_like(actual[0]))
    assert torch.isneginf(actual_lse[0]).all()


@pytest.mark.parametrize(
    ("heads", "groups", "hpg", "swa_w", "idx_w", "pos_dtype", "cs_dtype"),
    [
        (64, 8, 8, 97, 211, torch.int64, torch.float32),
        (64, 8, 8, 128, 0, torch.int32, torch.bfloat16),
        (64, 1, 64, 64, 128, torch.int64, torch.float32),
        (24, 3, 8, 64, 128, torch.int64, torch.float32),
    ],
)
def test_dsv41_bf16_prefill_fused_mxfp8_wo_bit_exact(
    heads: int,
    groups: int,
    hpg: int,
    swa_w: int,
    idx_w: int,
    pos_dtype: torch.dtype,
    cs_dtype: torch.dtype,
) -> None:
    """Fused inv-RoPE MXFP8 WO epilogue matches unfused MLA + quant bit-for-bit."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from b12x.attention._shared.mla.compressed_reference import (
        pack_deepseek_v41_cache_reference,
    )
    from b12x.attention._shared.mla.prefill import run_unified_prefill
    from b12x.attention._shared.mla.traits import (
        ComputeMode,
        ModelType,
        ScaleFormat,
        make_unified_traits,
    )
    from b12x.gemm._shared.wo_mxfp8 import (
        empty_mxfp8_rows_for_dense_gemm,
        quantize_wo_a_input_inv_rope_mxfp8,
    )

    device = torch.device("cuda")
    rows = 130
    page_size = 64
    gen = torch.Generator(device=device).manual_seed(4190 + heads + idx_w)
    traits = make_unified_traits(
        ModelType.DSV41, ComputeMode.BF16, ScaleFormat.NVFP4_E4M3, fp8_rope=False
    )

    n_swa = max(((swa_w + page_size - 1) // page_size) * page_size, 128)
    swa_kv = (torch.randn((n_swa, 512), device=device, generator=gen) * 0.25).bfloat16()
    swa_cache = pack_deepseek_v41_cache_reference(
        swa_kv, page_size=page_size, cache_kind="swa"
    )
    swa_indices = (
        torch.arange(swa_w, device=device, dtype=torch.int32)
        .unsqueeze(0)
        .expand(rows, -1)
        .contiguous()
    )
    swa_lengths = torch.full((rows,), swa_w, device=device, dtype=torch.int32)
    swa_lengths[0] = 0
    swa_lengths[1] = min(17, swa_w)

    extra_kwargs = {}
    if idx_w > 0:
        n_idx = max(((idx_w + page_size - 1) // page_size) * page_size, 128)
        idx_kv = (
            torch.randn((n_idx, 512), device=device, generator=gen) * 0.25
        ).bfloat16()
        idx_cache = pack_deepseek_v41_cache_reference(
            idx_kv, page_size=page_size, cache_kind="indexed"
        )
        idx_indices = (
            torch.arange(idx_w, device=device, dtype=torch.int32)
            .unsqueeze(0)
            .expand(rows, -1)
            .contiguous()
        )
        idx_lengths = torch.full((rows,), idx_w, device=device, dtype=torch.int32)
        idx_lengths[0] = 0
        idx_lengths[1] = min(37, idx_w)
        extra_kwargs = dict(
            extra_kv_cache=idx_cache,
            extra_indices=idx_indices,
            extra_topk_length=idx_lengths,
            extra_page_block_size=page_size,
        )

    q = (
        torch.randn((rows, heads, 512), device=device, generator=gen) * 0.25
    ).bfloat16()
    sink = (
        torch.randn((heads,), device=device, dtype=torch.float32, generator=gen) * 0.1
    )
    positions = torch.arange(rows, device=device, dtype=pos_dtype)
    cos_sin = torch.randn(
        (rows + 16, 64), device=device, dtype=torch.float32, generator=gen
    ).to(cs_dtype)

    out_ref = torch.empty_like(q)
    lse_ref = torch.empty((rows, heads), dtype=torch.float32, device=device)
    run_unified_prefill(
        q=q,
        kv_cache=swa_cache,
        topk_indices=swa_indices,
        sm_scale=_SM_SCALE,
        page_block_size=page_size,
        topk_length=swa_lengths,
        attn_sink=sink,
        output=out_ref,
        lse_out=lse_ref,
        traits_override=traits,
        mg_enabled=True,
        **extra_kwargs,
    )
    gw = hpg * 512
    xq_ref = empty_mxfp8_rows_for_dense_gemm(rows, gw, num_groups=groups, device=device)
    quantize_wo_a_input_inv_rope_mxfp8(
        out_ref,
        positions,
        cos_sin,
        groups=groups,
        heads_per_group=hpg,
        nope_dim=448,
        rope_dim=64,
        out=xq_ref,
    )

    xq_fused = empty_mxfp8_rows_for_dense_gemm(
        rows, gw, num_groups=groups, device=device
    )
    lse_fused = torch.empty((rows, heads), dtype=torch.float32, device=device)
    ret_out, ret_lse = run_unified_prefill(
        q=q,
        kv_cache=swa_cache,
        topk_indices=swa_indices,
        sm_scale=_SM_SCALE,
        page_block_size=page_size,
        topk_length=swa_lengths,
        attn_sink=sink,
        lse_out=lse_fused,
        traits_override=traits,
        mg_enabled=True,
        mxfp8_wo_out=xq_fused,
        positions=positions,
        cos_sin_cache=cos_sin,
        mxfp8_heads_per_group=hpg,
        **extra_kwargs,
    )
    torch.cuda.synchronize(device)

    assert ret_out is xq_fused
    assert ret_lse is lse_fused
    assert not torch.isnan(lse_fused).any()
    assert torch.equal(
        xq_fused.values.view(torch.uint8), xq_ref.values.view(torch.uint8)
    )
    assert torch.equal(
        xq_fused.scale_rows.view(torch.uint8), xq_ref.scale_rows.view(torch.uint8)
    )
    assert torch.equal(
        xq_fused.scale_mma.view(torch.uint8), xq_ref.scale_mma.view(torch.uint8)
    )
    assert torch.equal(lse_fused.view(torch.uint32), lse_ref.view(torch.uint32))


@pytest.mark.parametrize("cs_dtype", [torch.float32, torch.bfloat16])
def test_dsv41_bf16_prefill_fused_mxfp8_wo_column_sliced_cos_sin(
    cs_dtype: torch.dtype,
) -> None:
    """Column-sliced cos_sin_cache with storage_offset > 0 works bit-for-bit."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from b12x.attention._shared.mla.compressed_reference import (
        pack_deepseek_v41_cache_reference,
    )
    from b12x.attention._shared.mla.prefill import run_unified_prefill
    from b12x.attention._shared.mla.traits import (
        ComputeMode,
        ModelType,
        ScaleFormat,
        make_unified_traits,
    )
    from b12x.gemm._shared.wo_mxfp8 import (
        empty_mxfp8_rows_for_dense_gemm,
        quantize_wo_a_input_inv_rope_mxfp8,
    )

    device = torch.device("cuda")
    rows, heads, groups, hpg, page_size = 64, 64, 8, 8, 64
    gen = torch.Generator(device=device).manual_seed(4211)
    traits = make_unified_traits(
        ModelType.DSV41, ComputeMode.BF16, ScaleFormat.NVFP4_E4M3, fp8_rope=False
    )
    swa_kv = (torch.randn((128, 512), device=device, generator=gen) * 0.25).bfloat16()
    swa_cache = pack_deepseek_v41_cache_reference(
        swa_kv, page_size=page_size, cache_kind="swa"
    )
    swa_indices = (
        torch.arange(64, device=device, dtype=torch.int32)
        .unsqueeze(0)
        .expand(rows, -1)
        .contiguous()
    )
    swa_lengths = torch.full((rows,), 64, device=device, dtype=torch.int32)
    q = (
        torch.randn((rows, heads, 512), device=device, generator=gen) * 0.25
    ).bfloat16()
    sink = torch.zeros((heads,), device=device, dtype=torch.float32)
    positions = torch.arange(rows, device=device, dtype=torch.int64)
    # Column-sliced table with storage_offset=64 and stride=(128, 1).
    full_table = torch.randn(
        (rows, 128), device=device, dtype=torch.float32, generator=gen
    ).to(cs_dtype)
    cos_sin_slice = full_table[:, 64:128]
    assert cos_sin_slice.storage_offset() == 64
    assert cos_sin_slice.stride() == (128, 1)

    out_ref = torch.empty_like(q)
    lse_ref = torch.empty((rows, heads), dtype=torch.float32, device=device)
    run_unified_prefill(
        q=q,
        kv_cache=swa_cache,
        topk_indices=swa_indices,
        sm_scale=_SM_SCALE,
        page_block_size=page_size,
        topk_length=swa_lengths,
        attn_sink=sink,
        output=out_ref,
        lse_out=lse_ref,
        traits_override=traits,
        mg_enabled=True,
    )
    gw = hpg * 512
    xq_ref = empty_mxfp8_rows_for_dense_gemm(rows, gw, num_groups=groups, device=device)
    quantize_wo_a_input_inv_rope_mxfp8(
        out_ref,
        positions,
        cos_sin_slice.contiguous(),
        groups=groups,
        heads_per_group=hpg,
        nope_dim=448,
        rope_dim=64,
        out=xq_ref,
    )

    xq_fused = empty_mxfp8_rows_for_dense_gemm(
        rows, gw, num_groups=groups, device=device
    )
    lse_fused = torch.empty((rows, heads), dtype=torch.float32, device=device)
    run_unified_prefill(
        q=q,
        kv_cache=swa_cache,
        topk_indices=swa_indices,
        sm_scale=_SM_SCALE,
        page_block_size=page_size,
        topk_length=swa_lengths,
        attn_sink=sink,
        lse_out=lse_fused,
        traits_override=traits,
        mg_enabled=True,
        mxfp8_wo_out=xq_fused,
        positions=positions,
        cos_sin_cache=cos_sin_slice,
        mxfp8_heads_per_group=hpg,
    )
    torch.cuda.synchronize(device)
    assert torch.equal(
        xq_fused.values.view(torch.uint8), xq_ref.values.view(torch.uint8)
    )
    assert torch.equal(
        xq_fused.scale_rows.view(torch.uint8), xq_ref.scale_rows.view(torch.uint8)
    )
    assert torch.equal(
        xq_fused.scale_mma.view(torch.uint8), xq_ref.scale_mma.view(torch.uint8)
    )
    assert torch.equal(lse_fused.view(torch.uint32), lse_ref.view(torch.uint32))


def test_dsv41_bf16_prefill_fused_mxfp8_wo_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Validate device, dtype, alignment, rank, model-type, output exclusivity, and spec keys."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    import json
    from types import SimpleNamespace

    from b12x.attention._shared.mla import prefill_mg
    from b12x.attention._shared.mla.compressed_reference import (
        pack_deepseek_v41_cache_reference,
    )
    from b12x.attention._shared.mla.prefill import run_unified_prefill
    from b12x.attention._shared.mla.traits import (
        ComputeMode,
        ModelType,
        ScaleFormat,
        make_unified_traits,
    )
    from b12x.gemm._shared.wo_mxfp8 import empty_mxfp8_rows_for_dense_gemm

    device = torch.device("cuda")
    rows, heads, groups, hpg, page_size = 16, 64, 8, 8, 64
    gw = hpg * 512
    traits = make_unified_traits(
        ModelType.DSV41, ComputeMode.BF16, ScaleFormat.NVFP4_E4M3, fp8_rope=False
    )
    swa_kv = torch.zeros((64, 512), device=device, dtype=torch.bfloat16)
    swa_cache = pack_deepseek_v41_cache_reference(
        swa_kv, page_size=page_size, cache_kind="swa"
    )
    swa_indices = torch.zeros((rows, 64), device=device, dtype=torch.int32)
    swa_lengths = torch.full((rows,), 64, device=device, dtype=torch.int32)
    q = torch.zeros((rows, heads, 512), device=device, dtype=torch.bfloat16)
    positions = torch.arange(rows, device=device, dtype=torch.int64)
    cos_sin = torch.zeros((rows, 64), device=device, dtype=torch.float32)
    xq = empty_mxfp8_rows_for_dense_gemm(rows, gw, num_groups=groups, device=device)

    base_kwargs = dict(
        q=q,
        kv_cache=swa_cache,
        topk_indices=swa_indices,
        sm_scale=_SM_SCALE,
        page_block_size=page_size,
        topk_length=swa_lengths,
        traits_override=traits,
        mg_enabled=True,
        mxfp8_wo_out=xq,
        positions=positions,
        cos_sin_cache=cos_sin,
        mxfp8_heads_per_group=hpg,
    )

    # 1. Passing both output and mxfp8_wo_out is rejected.
    with pytest.raises(ValueError, match="mutually exclusive"):
        run_unified_prefill(output=torch.empty_like(q), **base_kwargs)

    # 2. CPU positions / cos_sin_cache / mxfp8_wo_out buffers are rejected.
    with pytest.raises(ValueError, match="q.device"):
        run_unified_prefill(**{**base_kwargs, "positions": positions.cpu()})
    with pytest.raises(ValueError, match="q.device"):
        run_unified_prefill(**{**base_kwargs, "cos_sin_cache": cos_sin.cpu()})
    bad_dev_xq = SimpleNamespace(
        values=xq.values.cpu(), scale_rows=xq.scale_rows, scale_mma=xq.scale_mma
    )
    with pytest.raises(ValueError, match="q.device"):
        run_unified_prefill(**{**base_kwargs, "mxfp8_wo_out": bad_dev_xq})

    # 3. Wrong dtypes and non-6D scale_mma are rejected.
    bad_val_dtype = SimpleNamespace(
        values=xq.values.view(torch.uint8),
        scale_rows=xq.scale_rows,
        scale_mma=xq.scale_mma,
    )
    with pytest.raises(ValueError, match="float8_e4m3fn"):
        run_unified_prefill(**{**base_kwargs, "mxfp8_wo_out": bad_val_dtype})
    bad_sr_dtype = SimpleNamespace(
        values=xq.values,
        scale_rows=torch.empty(xq.scale_rows.shape, dtype=torch.int16, device=device),
        scale_mma=xq.scale_mma,
    )
    with pytest.raises(ValueError, match="scale_rows"):
        run_unified_prefill(**{**base_kwargs, "mxfp8_wo_out": bad_sr_dtype})
    bad_sm_ndim = SimpleNamespace(
        values=xq.values,
        scale_rows=xq.scale_rows,
        scale_mma=xq.scale_mma.reshape(-1),
    )
    with pytest.raises(ValueError, match="6D"):
        run_unified_prefill(**{**base_kwargs, "mxfp8_wo_out": bad_sm_ndim})

    # 4. Misaligned (<4B) mxfp8_wo_out base pointers are rejected.
    raw_u8 = torch.empty(xq.values.numel() + 16, dtype=torch.uint8, device=device)
    misaligned_vals = (
        raw_u8[1 : 1 + xq.values.numel()]
        .view(torch.float8_e4m3fn)
        .as_strided(xq.values.shape, xq.values.stride())
    )
    bad_align = SimpleNamespace(
        values=misaligned_vals, scale_rows=xq.scale_rows, scale_mma=xq.scale_mma
    )
    with pytest.raises(ValueError, match="4-byte aligned"):
        run_unified_prefill(**{**base_kwargs, "mxfp8_wo_out": bad_align})

    # 5. Empty or stride(0)<64 cos_sin_cache rejected.
    with pytest.raises(ValueError, match="rows>0"):
        run_unified_prefill(
            **{
                **base_kwargs,
                "cos_sin_cache": torch.empty(
                    (0, 64), dtype=torch.float32, device=device
                ),
            }
        )
    with pytest.raises(ValueError, match="stride\\(0\\)>=64"):
        run_unified_prefill(
            **{
                **base_kwargs,
                "cos_sin_cache": cos_sin[:1].expand(rows, 64),
            }
        )

    # 6. Pure-NoPE GLM models reject fused inv-RoPE MXFP8 output.
    glm_indices = torch.zeros((rows, 512), device=device, dtype=torch.int32)
    glm_lengths = torch.full((rows,), 512, device=device, dtype=torch.int32)
    glm_next_traits = make_unified_traits(
        ModelType.GLM_NEXT, ComputeMode.FP8, ScaleFormat.ARBITRARY_FP32, fp8_rope=False
    )
    glm_next_kv = torch.zeros((512, 528), device=device, dtype=torch.uint8)
    with pytest.raises(ValueError, match="DSV4 or ModelType.DSV41"):
        run_unified_prefill(
            **{
                **base_kwargs,
                "kv_cache": glm_next_kv,
                "topk_indices": glm_indices,
                "topk_length": glm_lengths,
                "traits_override": glm_next_traits,
            }
        )
    glm_nsa_traits = make_unified_traits(
        ModelType.GLM_NSA, ComputeMode.FP8, ScaleFormat.ARBITRARY_FP32, fp8_rope=False
    )
    glm_nsa_q = torch.zeros((rows, heads, 576), device=device, dtype=torch.bfloat16)
    glm_nsa_kv = torch.zeros((512, 656), device=device, dtype=torch.uint8)
    with pytest.raises(ValueError, match="DSV4 or ModelType.DSV41"):
        run_unified_prefill(
            **{
                **base_kwargs,
                "q": glm_nsa_q,
                "kv_cache": glm_nsa_kv,
                "topk_indices": glm_indices,
                "topk_length": glm_lengths,
                "traits_override": glm_nsa_traits,
            }
        )

    # 7. Fused compile_spec does not include a dead "output" tensor field.
    captured_specs = []
    monkeypatch.setattr(
        prefill_mg,
        "b12x_launch",
        lambda _entry, *, compile_spec, compile_args, runtime_args: (
            captured_specs.append(compile_spec)
        ),
    )
    run_unified_prefill(**base_kwargs)
    assert len(captured_specs) >= 1
    spec_doc = json.loads(captured_specs[0].json_key)
    fact_names = (
        {entry[0] for entry in spec_doc["facts"]}
        if isinstance(spec_doc.get("facts"), list)
        else set(spec_doc.get("facts", {}).keys())
    )
    assert "output" not in fact_names
    assert "fuse_mxfp8_wo" in fact_names


@pytest.mark.parametrize(
    ("compute_mode", "v41_override", "heads", "groups", "hpg", "m_rows", "has_indexed"),
    [
        ("bf16", None, 64, 8, 8, 128, True),
        ("auto", None, 64, 8, 8, 128, True),
        ("auto", "fp8", 64, 8, 8, 128, True),
        ("bf16", None, 16, 2, 8, 64, True),
        ("bf16", None, 24, 3, 8, 129, False),
    ],
)
def test_compressed_sparse_mla_prepared_fused_mxfp8_wo_e2e_parity_and_graph(
    compute_mode: str,
    v41_override: str | None,
    heads: int,
    groups: int,
    hpg: int,
    m_rows: int,
    has_indexed: bool,
) -> None:
    """Prepared compressed_sparse_mla(fused_mxfp8_wo=True) + wo.run_prequantized_out achieves 0-ULP parity."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if torch.cuda.get_device_capability() < (12, 0):
        pytest.skip("SM120+ required")

    from b12x.attention import compressed_sparse_mla as mla
    from b12x.attention._shared.mla.compressed_reference import (
        pack_deepseek_v41_cache_reference,
    )
    from b12x.gemm import wo_projection as wo
    from b12x.gemm._shared.wo_mxfp8 import quantize_wo_projection_weights_mxfp8_torch
    from b12x.preparation import PreparedCall, PreparationSession

    device = torch.device("cuda")
    group_width = hpg * 512
    rank = 128
    hidden = 256
    swa_page_size = 128
    idx_page_size = 64
    swa_w = 128
    idx_w = 128 if has_indexed else 0

    gen = torch.Generator(device=device).manual_seed(9101 + m_rows + heads)
    swa_kv = (
        torch.randn((swa_page_size, 512), device=device, generator=gen) * 0.25
    ).bfloat16()
    swa_cache = pack_deepseek_v41_cache_reference(
        swa_kv, page_size=swa_page_size, cache_kind="swa"
    )
    swa_indices = (
        torch.arange(swa_w, device=device, dtype=torch.int32)
        .unsqueeze(0)
        .expand(m_rows, -1)
        .contiguous()
    )
    swa_lengths = torch.full((m_rows,), swa_w, device=device, dtype=torch.int32)

    if has_indexed:
        idx_kv = (
            torch.randn((idx_page_size * 2, 512), device=device, generator=gen) * 0.25
        ).bfloat16()
        idx_cache = pack_deepseek_v41_cache_reference(
            idx_kv, page_size=idx_page_size, cache_kind="indexed"
        )
        idx_indices = (
            torch.arange(idx_w, device=device, dtype=torch.int32)
            .unsqueeze(0)
            .expand(m_rows, -1)
            .contiguous()
        )
        idx_lengths = torch.full((m_rows,), idx_w, device=device, dtype=torch.int32)
        page_table = (
            torch.arange(2, device=device, dtype=torch.int32)
            .unsqueeze(0)
            .expand(m_rows, -1)
            .contiguous()
        )
    else:
        idx_cache = idx_indices = idx_lengths = page_table = None

    q = (
        torch.randn((m_rows, heads, 512), device=device, generator=gen) * 0.25
    ).bfloat16()
    sink = (
        torch.randn((heads,), device=device, dtype=torch.float32, generator=gen) * 0.1
    )
    positions = torch.arange(32, 32 + m_rows, device=device, dtype=torch.int64)
    angles = torch.randn((m_rows + 128, 32), device=device, generator=gen)
    cos_sin = torch.cat((angles.cos(), angles.sin()), dim=-1).float().contiguous()

    wo_a = (
        torch.randn(
            (groups, rank, group_width),
            device=device,
            dtype=torch.bfloat16,
            generator=gen,
        )
        / group_width**0.5
    )
    wo_b = (
        torch.randn(
            (hidden, groups * rank), device=device, dtype=torch.bfloat16, generator=gen
        )
        / (groups * rank) ** 0.5
    )
    weights = quantize_wo_projection_weights_mxfp8_torch(wo_a, wo_b)

    bf16_attended = torch.empty(
        (m_rows, heads, 512), dtype=torch.bfloat16, device=device
    )
    val_shape, sr_shape, sm_shape = wo.input_storage_shapes(m_rows, groups, group_width)
    mxfp8_bases = (
        torch.empty(val_shape, dtype=torch.float8_e4m3fn, device=device),
        torch.empty(sr_shape, dtype=torch.uint8, device=device),
        torch.empty(sm_shape, dtype=torch.uint8, device=device),
    )
    mxfp8_rows = wo.input_rows_from_bases(*mxfp8_bases, groups=groups)

    mla_base_caps = dict(
        device=device,
        num_q_heads=heads,
        max_q_rows=m_rows,
        max_width=swa_w + idx_w,
        swa_width=swa_w,
        indexed_width=idx_w,
        max_page_table_width=2 if has_indexed else 1,
        swa_page_size=swa_page_size,
        indexed_page_size=idx_page_size,
        cache_format="deepseek_v41",
        mode="extend",
        compute_mode=compute_mode,
    )

    mla_override = (
        mla.SparseMlaConfig(
            max_chunks_per_row=1,
            split_chunk_size=1,
            single_pass=True,
            v41_compute_mode=v41_override,
        )
        if v41_override is not None
        else None
    )
    mla_ref_plan = mla.plan(
        mla.Caps(**mla_base_caps, fused_mxfp8_wo=False),
        invocation=mla.invocation_from_tensors(
            q=q,
            swa_k_cache=swa_cache,
            indexed_k_cache=idx_cache,
            attn_sink=sink,
            out=bf16_attended,
        ),
        override=mla_override,
    )
    mla_fused_plan = mla.plan(
        mla.Caps(**mla_base_caps, fused_mxfp8_wo=True),
        invocation=mla.invocation_from_tensors(
            q=q,
            swa_k_cache=swa_cache,
            indexed_k_cache=idx_cache,
            attn_sink=sink,
            mxfp8_wo_out=mxfp8_rows,
            positions=positions,
            cos_sin_cache=cos_sin,
            mxfp8_heads_per_group=hpg,
        ),
        override=mla_override,
    )

    wo_caps = wo.Caps(
        device=device,
        max_tokens=m_rows,
        groups=groups,
        group_width=group_width,
        rank=rank,
        hidden=hidden,
    )
    wo_ref_plan = wo.plan(
        wo_caps,
        invocation={
            "operation": "inv_rope",
            "heads_per_group": hpg,
            "nope_dim": 448,
            "rope_dim": 64,
            "positions_dtype": "int64",
            "cos_sin_dtype": "float32",
        },
    )
    wo_preq_plan = wo.plan(wo_caps, invocation={"operation": "prequantized"})

    def prep_mla_ref(state):
        (spec,) = state.scratch_specs()
        scr = torch.empty(spec.shape, dtype=spec.dtype, device=device)
        b = state.bind_for_preparation(
            scratch=scr,
            q=q,
            swa_indices=swa_indices,
            swa_lengths=swa_lengths,
            indexed_indices=idx_indices,
            indexed_lengths=idx_lengths,
            indexed_page_table=page_table,
        )
        return PreparedCall(
            run=lambda: state.run(
                b,
                swa_k_cache=swa_cache,
                indexed_k_cache=idx_cache,
                attn_sink=sink,
                sm_scale=_SM_SCALE,
                out=bf16_attended,
            )
        )

    def prep_mla_fused(state):
        (spec,) = state.scratch_specs()
        scr = torch.empty(spec.shape, dtype=spec.dtype, device=device)
        b = state.bind_for_preparation(
            scratch=scr,
            q=q,
            swa_indices=swa_indices,
            swa_lengths=swa_lengths,
            indexed_indices=idx_indices,
            indexed_lengths=idx_lengths,
            indexed_page_table=page_table,
        )
        return PreparedCall(
            run=lambda: state.run(
                b,
                swa_k_cache=swa_cache,
                indexed_k_cache=idx_cache,
                attn_sink=sink,
                sm_scale=_SM_SCALE,
                mxfp8_wo_out=mxfp8_rows,
                positions=positions,
                cos_sin_cache=cos_sin,
                mxfp8_heads_per_group=hpg,
            )
        )

    def prep_wo_ref(state):
        (spec,) = state.scratch_specs()
        scr = torch.empty(spec.shape, dtype=spec.dtype, device=device)
        b = state.bind_inv_rope(
            scratch=scr,
            o=bf16_attended,
            positions=positions,
            cos_sin_cache=cos_sin,
            weights=weights,
            heads_per_group=hpg,
            nope_dim=448,
            rope_dim=64,
        )
        return PreparedCall(run=lambda: state.run_inv_rope(b))

    def prep_wo_preq(state):
        (spec,) = state.scratch_specs()
        scr = torch.empty(spec.shape, dtype=spec.dtype, device=device)
        out = torch.empty((m_rows, hidden), dtype=torch.bfloat16, device=device)
        return PreparedCall(
            run=lambda: state.run_prequantized(
                x_q=mxfp8_rows, weights=weights, scratch=scr, out=out
            )
        )

    with PreparationSession(
        device=device, autotune=False, compile_workers=2
    ) as session:
        session.prepare(
            (
                mla_ref_plan.request(name="mla_ref", prepare_call=prep_mla_ref),
                mla_fused_plan.request(name="mla_fused", prepare_call=prep_mla_fused),
                wo_ref_plan.request(name="wo_ref", prepare_call=prep_wo_ref),
                wo_preq_plan.request(name="wo_preq", prepare_call=prep_wo_preq),
            )
        )
        if v41_override is not None:
            assert mla_ref_plan.selection.config.v41_compute_mode == v41_override
            assert mla_fused_plan.selection.config.v41_compute_mode == v41_override
        elif compute_mode == "auto" and torch.cuda.get_device_capability(device) in (
            (12, 0),
            (12, 1),
        ):
            assert mla_ref_plan.selection.config.v41_compute_mode == "bf16"
            assert mla_fused_plan.selection.config.v41_compute_mode == "bf16"
        (mla_ref_spec,) = mla_ref_plan.scratch_specs()
        (mla_fused_spec,) = mla_fused_plan.scratch_specs()
        (wo_ref_spec,) = wo_ref_plan.scratch_specs()
        (wo_preq_spec,) = wo_preq_plan.scratch_specs()

        # Fused MLA (and provided-output single-pass MLA) omits tmp_output/tmp_lse
        # relative to internal-output scratch; prequantized WO omits x_q.
        from b12x.attention.compressed_sparse_mla._scratch import (
            plan_compressed_sparse_mla_scratch,
        )

        (internal_scratch_spec,) = plan_compressed_sparse_mla_scratch(
            mla.Caps(**mla_base_caps, fused_mxfp8_wo=False, output_mode="internal")
        ).scratch_specs()
        assert (
            internal_scratch_spec.nbytes - mla_fused_spec.nbytes
            >= m_rows * heads * 512 * 2
        )
        assert mla_ref_spec.nbytes >= mla_fused_spec.nbytes
        assert wo_ref_spec.nbytes - wo_preq_spec.nbytes >= m_rows * heads * 512

        mla_ref_scr = torch.empty(
            mla_ref_spec.shape, dtype=mla_ref_spec.dtype, device=device
        )
        mla_fused_scr = torch.empty(
            mla_fused_spec.shape, dtype=mla_fused_spec.dtype, device=device
        )
        wo_ref_scr = torch.empty(
            wo_ref_spec.shape, dtype=wo_ref_spec.dtype, device=device
        )
        wo_preq_scr = torch.empty(
            wo_preq_spec.shape, dtype=wo_preq_spec.dtype, device=device
        )
        out_ref = torch.empty((m_rows, hidden), dtype=torch.bfloat16, device=device)
        out_fused = torch.empty((m_rows, hidden), dtype=torch.bfloat16, device=device)

        ref_binding = mla.bind(
            mla_ref_plan,
            scratch=mla_ref_scr,
            q=q,
            swa_indices=swa_indices,
            swa_lengths=swa_lengths,
            indexed_indices=idx_indices,
            indexed_lengths=idx_lengths,
            indexed_page_table=page_table,
        )
        mla.run(
            binding=ref_binding,
            swa_k_cache=swa_cache,
            indexed_k_cache=idx_cache,
            attn_sink=sink,
            sm_scale=_SM_SCALE,
            out=bf16_attended,
        )
        wo.run_inv_rope_out(
            bf16_attended,
            positions,
            cos_sin,
            weights,
            out=out_ref,
            scratch=wo_ref_scr,
            plan=wo_ref_plan,
        )

        # Poison fused scratch + MXFP8 output bases (including padding rows) to verify no stale reads.
        mla_fused_scr.fill_(255)
        wo_preq_scr.fill_(255)
        mxfp8_bases[0].view(torch.uint8).fill_(255)
        mxfp8_bases[1].fill_(255)
        mxfp8_bases[2].fill_(255)

        def run_fused():
            fused_binding = mla.bind(
                mla_fused_plan,
                scratch=mla_fused_scr,
                q=q,
                swa_indices=swa_indices,
                swa_lengths=swa_lengths,
                indexed_indices=idx_indices,
                indexed_lengths=idx_lengths,
                indexed_page_table=page_table,
            )
            mla.run(
                binding=fused_binding,
                swa_k_cache=swa_cache,
                indexed_k_cache=idx_cache,
                attn_sink=sink,
                sm_scale=_SM_SCALE,
                mxfp8_wo_out=mxfp8_rows,
                positions=positions,
                cos_sin_cache=cos_sin,
                mxfp8_heads_per_group=hpg,
            )
            wo.run_prequantized_out(
                mxfp8_bases,
                weights,
                out=out_fused,
                scratch=wo_preq_scr,
                plan=wo_preq_plan,
            )

        run_fused()
        torch.cuda.synchronize(device)
        assert torch.isfinite(out_fused).all()
        assert torch.equal(out_fused, out_ref)

        # Verify CUDA graph capture + replay with zero extra allocations.
        graph = torch.cuda.CUDAGraph()
        try:
            out_fused.fill_(float("nan"))
            mla_fused_scr.fill_(255)
            wo_preq_scr.fill_(255)
            allocated = torch.cuda.memory_allocated(device)
            with torch.cuda.graph(graph):
                run_fused()
            graph.replay()
            torch.cuda.synchronize(device)
            assert torch.cuda.memory_allocated(device) == allocated
            assert torch.equal(out_fused, out_ref)
        finally:
            graph.reset()

        # Verify live_rows < max_q_rows replay with cos_sin.shape[0] > max_q_rows.
        if m_rows == 128 and compute_mode == "bf16":
            live_rows = 64
            live_val_shape, live_sr_shape, live_sm_shape = wo.input_storage_shapes(
                live_rows, groups, group_width
            )
            live_bases = (
                torch.empty(live_val_shape, dtype=torch.float8_e4m3fn, device=device),
                torch.empty(live_sr_shape, dtype=torch.uint8, device=device),
                torch.empty(live_sm_shape, dtype=torch.uint8, device=device),
            )
            live_bases[0].view(torch.uint8).fill_(255)
            live_bases[1].fill_(255)
            live_bases[2].fill_(255)
            live_rows_view = wo.input_rows_from_bases(*live_bases, groups=groups)
            live_binding = mla.bind(
                mla_fused_plan,
                scratch=mla_fused_scr,
                q=q[:live_rows],
                swa_indices=swa_indices[:live_rows],
                swa_lengths=swa_lengths[:live_rows],
                indexed_indices=idx_indices[:live_rows] if has_indexed else None,
                indexed_lengths=idx_lengths[:live_rows] if has_indexed else None,
                indexed_page_table=page_table[:live_rows] if has_indexed else None,
            )
            mla.run(
                binding=live_binding,
                swa_k_cache=swa_cache,
                indexed_k_cache=idx_cache,
                attn_sink=sink,
                sm_scale=_SM_SCALE,
                mxfp8_wo_out=live_rows_view,
                positions=positions[:live_rows],
                cos_sin_cache=cos_sin,
                mxfp8_heads_per_group=hpg,
            )
            torch.cuda.synchronize(device)
            assert torch.equal(
                live_rows_view.values.view(torch.uint8),
                mxfp8_rows.values[:live_rows].view(torch.uint8),
            )
            assert torch.equal(
                live_rows_view.scale_rows.view(torch.uint8),
                mxfp8_rows.scale_rows[:, :live_rows, :].view(torch.uint8),
            )


def test_compressed_sparse_mla_fused_mxfp8_wo_validation(monkeypatch):
    from b12x.attention import compressed_sparse_mla as mla
    from b12x.attention.compressed_sparse_mla import _tuning as mla_tuning
    from b12x.gemm import wo_projection as wo

    # Caps validation guards.
    with pytest.raises(ValueError, match="single-pass prefill"):
        mla.Caps(
            device=torch.device("cpu"),
            num_q_heads=16,
            max_q_rows=64,
            max_width=128,
            swa_width=128,
            indexed_width=0,
            mode="decode",
            fused_mxfp8_wo=True,
        )
    with pytest.raises(ValueError, match="v_head_dim"):
        mla.Caps(
            device=torch.device("cpu"),
            num_q_heads=16,
            max_q_rows=64,
            max_width=128,
            swa_width=128,
            indexed_width=0,
            v_head_dim=256,
            mode="extend",
            fused_mxfp8_wo=True,
        )
    with pytest.raises(ValueError, match="divisible by 8"):
        mla.Caps(
            device=torch.device("cpu"),
            num_q_heads=12,
            max_q_rows=64,
            max_width=128,
            swa_width=128,
            indexed_width=0,
            mode="extend",
            fused_mxfp8_wo=True,
        )

    q_desc = {
        "shape": (64, 16, 512),
        "stride": (16 * 512, 512, 1),
        "alignment": 16,
        "dtype": "bfloat16",
    }
    swa_desc = {
        "shape": (2, 128 * 528),
        "stride": (128 * 528, 1),
        "alignment": 16,
        "dtype": "uint8",
    }

    # invocation_from_descriptors guards.
    with pytest.raises(ValueError, match="output_mode='mxfp8_wo' requires"):
        mla.invocation_from_descriptors(
            q=q_desc, swa_cache=swa_desc, output_mode="mxfp8_wo"
        )
    with pytest.raises(ValueError, match="require output_mode='mxfp8_wo'"):
        mla.invocation_from_descriptors(
            q=q_desc,
            swa_cache=swa_desc,
            output_mode="provided",
            mxfp8_heads_per_group=8,
        )
    with pytest.raises(ValueError, match="positions_dtype"):
        mla.invocation_from_descriptors(
            q=q_desc,
            swa_cache=swa_desc,
            output_mode="mxfp8_wo",
            mxfp8_heads_per_group=8,
            positions_dtype="float32",
            cos_sin_dtype="float32",
            cos_sin_stride=64,
        )
    with pytest.raises(ValueError, match="cos_sin_dtype"):
        mla.invocation_from_descriptors(
            q=q_desc,
            swa_cache=swa_desc,
            output_mode="mxfp8_wo",
            mxfp8_heads_per_group=8,
            positions_dtype="int32",
            cos_sin_dtype="float16",
            cos_sin_stride=64,
        )
    with pytest.raises(ValueError, match="cos_sin_stride"):
        mla.invocation_from_descriptors(
            q=q_desc,
            swa_cache=swa_desc,
            output_mode="mxfp8_wo",
            mxfp8_heads_per_group=8,
            positions_dtype="int32",
            cos_sin_dtype="float32",
            cos_sin_stride=32,
        )

    # invocation_from_tensors guards (CPU tensors suffice for metadata capture).
    q_cpu = torch.empty((64, 16, 512), dtype=torch.bfloat16)
    swa_cpu = torch.empty((2, 128 * 528), dtype=torch.uint8)
    out_cpu = torch.empty_like(q_cpu)
    pos_cpu = torch.zeros((64,), dtype=torch.int32)
    cs_cpu = torch.zeros((128, 64), dtype=torch.float32)
    val_shape, srows_shape, smma_shape = wo.input_storage_shapes(64, 2, 4096)
    rows_cpu = wo.input_rows_from_bases(
        torch.empty(val_shape, dtype=torch.float8_e4m3fn),
        torch.empty(srows_shape, dtype=torch.uint8),
        torch.empty(smma_shape, dtype=torch.uint8),
        groups=2,
    )

    with pytest.raises(ValueError, match="mutually exclusive"):
        mla.invocation_from_tensors(
            q=q_cpu,
            swa_k_cache=swa_cpu,
            out=out_cpu,
            mxfp8_wo_out=rows_cpu,
            positions=pos_cpu,
            cos_sin_cache=cs_cpu,
        )
    with pytest.raises(ValueError, match="requires positions and cos_sin_cache"):
        mla.invocation_from_tensors(
            q=q_cpu,
            swa_k_cache=swa_cpu,
            mxfp8_wo_out=rows_cpu,
        )
    with pytest.raises(ValueError, match="does not match"):
        mla.invocation_from_tensors(
            q=q_cpu,
            swa_k_cache=swa_cpu,
            mxfp8_wo_out=rows_cpu,
            positions=pos_cpu,
            cos_sin_cache=cs_cpu,
            mxfp8_heads_per_group=4,
        )
    with pytest.raises(ValueError, match="unit inner stride"):
        mla.invocation_from_tensors(
            q=q_cpu,
            swa_k_cache=swa_cpu,
            mxfp8_wo_out=rows_cpu,
            positions=pos_cpu,
            cos_sin_cache=cs_cpu.t(),
        )
    with pytest.raises(ValueError, match="width >= 64"):
        mla.invocation_from_tensors(
            q=q_cpu,
            swa_k_cache=swa_cpu,
            mxfp8_wo_out=rows_cpu,
            positions=pos_cpu,
            cos_sin_cache=torch.zeros((128, 32), dtype=torch.float32),
        )
    with pytest.raises(ValueError, match="require mxfp8_wo_out"):
        mla.invocation_from_tensors(
            q=q_cpu,
            swa_k_cache=swa_cpu,
            out=out_cpu,
            positions=pos_cpu,
        )

    # Tuning schema stability: non-fused stays on v25; fused selects v27.
    fused_inv = mla.invocation_from_tensors(
        q=q_cpu,
        swa_k_cache=swa_cpu,
        mxfp8_wo_out=rows_cpu,
        positions=pos_cpu,
        cos_sin_cache=cs_cpu,
    )
    ref_inv = mla.invocation_from_tensors(q=q_cpu, swa_k_cache=swa_cpu, out=out_cpu)
    fused_caps = mla.Caps(
        device=torch.device("cpu"),
        num_q_heads=16,
        max_q_rows=64,
        max_width=128,
        swa_width=128,
        indexed_width=0,
        swa_page_size=128,
        cache_format="deepseek_v41",
        compute_mode="bf16",
        mode="extend",
        fused_mxfp8_wo=True,
    )
    ref_caps = mla.Caps(
        device=torch.device("cpu"),
        num_q_heads=16,
        max_q_rows=64,
        max_width=128,
        swa_width=128,
        indexed_width=0,
        swa_page_size=128,
        cache_format="deepseek_v41",
        compute_mode="bf16",
        mode="extend",
        fused_mxfp8_wo=False,
    )
    from b12x.attention.compressed_sparse_mla._preparation import _query

    with pytest.raises(ValueError, match="invocation_from_descriptors metadata"):
        _query(fused_caps, ref_inv)
    with pytest.raises(ValueError, match="invocation_from_descriptors metadata"):
        _query(ref_caps, fused_inv)

    auto_caps = mla.Caps(
        device=torch.device("cpu"),
        num_q_heads=16,
        max_q_rows=64,
        max_width=128,
        swa_width=128,
        indexed_width=0,
        swa_page_size=128,
        cache_format="deepseek_v41",
        compute_mode="auto",
        mode="extend",
        fused_mxfp8_wo=False,
    )
    assert (
        mla_tuning.contract_for_query(_query(auto_caps, ref_inv)).query_schema_version
        == 29
    )
    assert (
        mla_tuning.contract_for_query(_query(ref_caps, ref_inv)).query_schema_version
        == 30
    )
    assert (
        mla_tuning.contract_for_query(
            _query(fused_caps, fused_inv)
        ).query_schema_version
        == 31
    )

    # rows == 0 with fused scratch (output_buffer=None) raises structured RuntimeError when out=None.
    from b12x.attention._shared.mla import compressed_api
    from b12x.attention.compressed_sparse_mla._scratch import (
        plan_compressed_sparse_mla_scratch,
    )

    monkeypatch.setattr(compressed_api, "_use_sm120_sparse_mla", lambda **_: True)
    fused_scratch_plan = plan_compressed_sparse_mla_scratch(fused_caps)
    (fused_spec,) = fused_scratch_plan.scratch_specs()
    fused_scr = torch.empty(fused_spec.shape, dtype=fused_spec.dtype)
    empty_binding = fused_scratch_plan.bind(
        scratch=fused_scr,
        q=torch.empty((0, 16, 512), dtype=torch.bfloat16),
        swa_indices=torch.empty((0, 128), dtype=torch.int32),
        swa_lengths=torch.empty((0,), dtype=torch.int32),
    )
    assert empty_binding.scratch.output_buffer is None
    with pytest.raises(RuntimeError, match="workspace is missing MLA output buffer"):
        compressed_api.compressed_sparse_mla_decode_forward(
            binding=empty_binding,
            swa_k_cache=swa_cpu,
            sm_scale=1.0,
            swa_page_size=128,
            cache_format="deepseek_v41",
        )
    assert (
        compressed_api.compressed_sparse_mla_decode_forward(
            binding=empty_binding,
            swa_k_cache=swa_cpu,
            sm_scale=1.0,
            swa_page_size=128,
            cache_format="deepseek_v41",
            mxfp8_wo_out=rows_cpu,
        )
        is rows_cpu
    )
