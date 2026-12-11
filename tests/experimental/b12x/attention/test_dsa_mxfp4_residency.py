"""Verification suite for SM120 DSA MXFP4 cooperative residency fix.

Regression context:
- Staging MXFP4 Q + Q-scales into SharedStorage.q_bytes (int(padded_q_heads) * 68 B),
  while _get_shared_storage_cls() still passed preserve_histogram=True for all cooperative
  compact MXFP4 kernels (reserving 16 KiB across k_page + k_page_perm for a dead FP8
  wide-histogram zeroing loop).
- Total SharedStorage for compact=True grew from 50,176 B (2x = 100,352 <= 101,376 B)
  to 52,224 B (H=32) / 54,272 B (H=64), dropping cuOccupancyMaxActiveBlocksPerMultiprocessor
  from 2 to 1 on SM120 (RTX PRO 6000 & RTX 5090) and rejecting all mxfp4_coop_residency=2
  candidates on Layer 2 (dense) and Layer 24 (candidates).

Fix:
1. fused_indexer.py:
   - Only reserve k_page (8 KiB, never k_page_perm) under compact=True when 16-bit bitmap
     cleanup actually uses k_page_base_addr (mxfp4_merge_bits == 16 and mxfp4_histogram_bitmap).
   - Guard the 16 KiB wide_hist_addr SMEM zeroing loop and cp_async_wait_group(0) in 8-bit
     cooperative merge with `not self.mxfp4` (MXFP4 uses 8-bit _coop_narrow_round on hist0).
   - Compact SharedStorage drops to 34,560 B (H=32) / 36,736 B (H=64) for 8-bit merge and
     44,032 B (H=32) / 46,080 B (H=64) for 16-bit bitmap merge -> 2 blocks/SM with 9-32 KiB
     headroom on SM120.
2. mxfp4.py:
   - Unify dense (candidates=False) addressing in _score_tile_fused onto the 1-key-per-lane
     quad shuffle path already used by candidates=True, eliminating the 24 B local-memory
     spill on H=32 compact 512-thread kernels (and 8 B spill on 1024-thread dense kernels).
3. _mxfp4_preparation.py & mxfp4.py:
   - Bump attention.indexer.fused_indexer compile-spec version 12 -> 13 (zero tuning-contract
     schema/version bump).
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import pytest
import torch

from b12x._lib.compiler import KernelCompileSpec, compile as b12x_compile
from b12x._lib.runtime_control import kernel_resolution_guard
from b12x._lib.utils.device import current_cuda_stream
from b12x.attention import dsa_indexer as api
from b12x.attention.dsa_indexer import fused_indexer as fused
from b12x.attention.dsa_indexer import mxfp4
from b12x.attention.dsa_indexer._mxfp4_tuning import FusedMXFP4Config
from b12x.attention.dsa_indexer._tuning import (
    DsaIndexerConfig,
    TUNING as DSA_TUNING,
)
from b12x.attention.dsa_indexer.kernel import _to_kernel_tensor
from b12x.preparation import (
    CandidateResourceIneligibleError,
    PreparationSession,
    PreparedCall,
)
from b12x.preparation._measurement import capture_benchmark_call

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="DSA MXFP4 residency verification requires SM120",
)


def _make_mxfp4_case(
    *,
    rows: int,
    width: int,
    max_candidates: int = 0,
    shared_pt: bool = True,
    page_size: int = 64,
    heads: int = 32,
    seed: int = 42,
    device: torch.device | None = None,
):
    device = device or torch.device("cuda", 0)
    g = torch.Generator(device="cpu").manual_seed(seed)
    num_pages = width // page_size
    q_mxfp4 = torch.randint(
        0, 256, (rows, heads, 64), dtype=torch.uint8, generator=g
    ).to(device)
    q_scales = torch.randint(
        120, 134, (rows, heads, 4), dtype=torch.uint8, generator=g
    ).to(device)
    query_weights = (torch.randn((rows, heads), generator=g) * 0.25 + 0.5).to(
        dtype=torch.bfloat16, device=device
    )
    index_k_cache = torch.randint(
        0, 256, (num_pages, page_size * 68), dtype=torch.uint8, generator=g
    )
    # Keep K UE8M0 block scales (last page_size*4 bytes per page) finite and realistic.
    index_k_cache[:, page_size * 64 :] = torch.randint(
        120, 134, (num_pages, page_size * 4), dtype=torch.uint8, generator=g
    )
    index_k_cache = index_k_cache.to(device)
    if shared_pt:
        page_table = (
            torch.randperm(num_pages, generator=g, dtype=torch.int32)
            .unsqueeze(0)
            .to(device)
        )
    else:
        page_table = torch.stack(
            [
                torch.randperm(num_pages, generator=g, dtype=torch.int32)
                for _ in range(rows)
            ]
        ).to(device)
    cache_lengths = torch.full((rows,), width, dtype=torch.int32, device=device)
    score_w = max_candidates if max_candidates else width
    active_width = torch.tensor([score_w], dtype=torch.int32, device=device)
    output_indices = torch.empty((rows, 512), dtype=torch.int32, device=device)
    output_scores = torch.empty((rows, 512), dtype=torch.float32, device=device)
    args = dict(
        q_mxfp4=q_mxfp4,
        q_scales=q_scales,
        query_weights=query_weights,
        index_k_cache=index_k_cache,
        page_table=page_table,
        cache_lengths=cache_lengths,
        active_width=active_width,
        output_indices=output_indices,
        output_scores=output_scores,
    )
    if max_candidates:
        args["candidate_indices"] = torch.stack(
            [
                torch.randperm(width, generator=g, dtype=torch.int32)[:max_candidates]
                for _ in range(rows)
            ]
        ).to(device)
        args["candidate_lengths"] = torch.full(
            (rows,), max_candidates, dtype=torch.int32, device=device
        )
    return args


def _compile_fused_kernel(
    *,
    heads: int,
    candidates: bool,
    merge_bits: int,
    bitmap: bool,
    compact: bool,
    threads: int,
    passes: int,
    coop_res: int,
    ctas: int,
    rows: int = 4,
    width: int = 16384,
    page_size: int = 64,
    num_sms: int | None = None,
):
    device = torch.device("cuda", 0)
    live_sms = torch.cuda.get_device_properties(device).multi_processor_count
    sms = live_sms if num_sms is None else num_sms
    kernel = fused.DSAFusedIndexerKernel(
        num_heads_static=heads,
        topk=512,
        ctas_per_group=ctas,
        num_sms=sms,
        merge_threshold=0,
        max_seq_capacity=width,
        k_quant_page_stride=page_size * 68,
        mxfp4=True,
        candidates=candidates,
        page_size=page_size,
        score_width=width,
        ordered_output=True,
        output_position_capacity=width,
        state_reset_pdl=True,
        vector_output_pairs=False,
        mxfp4_threads=threads,
        mxfp4_score_passes=passes,
        mxfp4_coop_residency=coop_res,
        mxfp4_compact_shared=compact,
        mxfp4_merge_bits=merge_bits,
        mxfp4_histogram_bitmap=bitmap,
    )
    pack_elements, state_elements = kernel.merge_scratch_elements(rows)
    q = torch.zeros((rows, heads, 64), dtype=torch.uint8, device=device)
    w = torch.zeros((rows, heads), dtype=torch.bfloat16, device=device)
    kc = torch.zeros(
        (width // page_size, page_size * 68), dtype=torch.uint8, device=device
    )
    qs = torch.zeros((rows, heads, 4), dtype=torch.uint8, device=device)
    pt = torch.zeros((rows, width // page_size), dtype=torch.int32, device=device)
    cl = torch.full((rows,), width, dtype=torch.int32, device=device)
    aw = torch.full((1,), width, dtype=torch.int32, device=device)
    oi = torch.empty((rows, 512), dtype=torch.int32, device=device)
    os_ = torch.empty((rows, 512), dtype=torch.float32, device=device)
    pv = torch.empty((pack_elements,), dtype=torch.float32, device=device)
    pi = torch.empty((pack_elements,), dtype=torch.int32, device=device)
    st = torch.zeros((state_elements,), dtype=torch.int32, device=device)
    ci = torch.zeros((rows, width), dtype=torch.int32, device=device)
    clen = torch.full((rows,), width, dtype=torch.int32, device=device)
    tensors = (q, w, kc, qs, pt, cl, cl, cl, oi, os_, pv, pi, st)
    dtypes = (
        cutlass.Uint8,
        cutlass.BFloat16,
        cutlass.Uint8,
        cutlass.Uint8,
        cutlass.Int32,
        cutlass.Int32,
        cutlass.Int32,
        cutlass.Int32,
        cutlass.Int32,
        cutlass.Float32,
        cutlass.Float32,
        cutlass.Int32,
        cutlass.Int32,
    )
    args = tuple(
        _to_kernel_tensor(
            t,
            d,
            assumed_align=16
            if any(t is x for x in (pv, pi, st))
            else 4
            if d in (cutlass.Int32, cutlass.Float32)
            else 1,
        )
        for t, d in zip(tensors, dtypes, strict=True)
    )
    operands = (
        _to_kernel_tensor(qs, cutlass.Uint8, assumed_align=1),
        _to_kernel_tensor(aw, cutlass.Int32, assumed_align=4),
        _to_kernel_tensor(ci if candidates else oi, cutlass.Int32, assumed_align=4),
        _to_kernel_tensor(clen if candidates else cl, cutlass.Int32, assumed_align=4),
        cutlass.Int32(width),
    )
    launcher = b12x_compile(
        kernel,
        *args,
        current_cuda_stream(),
        operands,
        compile_spec=KernelCompileSpec.from_key(
            "attention.indexer.residency_test",
            1,
            (
                heads,
                candidates,
                merge_bits,
                bitmap,
                compact,
                threads,
                passes,
                coop_res,
                ctas,
                sms,
            ),
        ),
    )
    return kernel, launcher


@pytest.mark.parametrize("heads", [8, 16, 32, 64])
@pytest.mark.parametrize("candidates", [False, True])
@pytest.mark.parametrize(
    "merge_bits,bitmap,max_smem",
    [(8, False, 37000), (16, False, 37000), (16, True, 46500)],
)
@pytest.mark.parametrize("passes", [1, 2, 4])
def test_dsa_mxfp4_compact_shared_storage_fits_two_blocks_per_sm(
    heads, candidates, merge_bits, bitmap, max_smem, passes
):
    ctas = 16 if merge_bits == 16 else 32
    kernel = fused.DSAFusedIndexerKernel(
        num_heads_static=heads,
        topk=512,
        ctas_per_group=ctas,
        num_sms=188,
        merge_threshold=0,
        max_seq_capacity=16384,
        k_quant_page_stride=64 * 68,
        mxfp4=True,
        candidates=candidates,
        page_size=64,
        score_width=16384,
        ordered_output=True,
        output_position_capacity=16384,
        state_reset_pdl=True,
        mxfp4_threads=512,
        mxfp4_score_passes=passes,
        mxfp4_coop_residency=2,
        mxfp4_compact_shared=True,
        mxfp4_merge_bits=merge_bits,
        mxfp4_histogram_bitmap=bitmap,
    )
    smem_bytes = kernel._get_shared_storage_cls().__sizeof__()
    assert smem_bytes <= max_smem
    assert 2 * smem_bytes <= 101376

    non_compact = fused.DSAFusedIndexerKernel(
        num_heads_static=heads,
        topk=512,
        ctas_per_group=ctas,
        num_sms=188,
        merge_threshold=0,
        max_seq_capacity=16384,
        k_quant_page_stride=64 * 68,
        mxfp4=True,
        candidates=candidates,
        page_size=64,
        score_width=16384,
        ordered_output=True,
        output_position_capacity=16384,
        state_reset_pdl=True,
        mxfp4_threads=512,
        mxfp4_score_passes=passes,
        mxfp4_coop_residency=2,
        mxfp4_compact_shared=False,
        mxfp4_merge_bits=merge_bits,
        mxfp4_histogram_bitmap=bitmap,
    )
    assert 2 * non_compact._get_shared_storage_cls().__sizeof__() > 101376


@pytest.mark.parametrize(
    "heads,candidates,merge_bits,bitmap,ctas,pro6000_rows,expect_zero_lmem",
    [
        (
            32,
            False,
            8,
            False,
            32,
            8,
            True,
        ),  # Layer 2 dense spec M=8 (256 CTAs on 188 SMs)
        (
            32,
            True,
            8,
            False,
            32,
            8,
            True,
        ),  # Layer 24 cand spec M=8 (256 CTAs on 188 SMs)
        (
            32,
            False,
            8,
            False,
            6,
            61,
            True,
        ),  # Layer 2 dense C16 M=61 (366 CTAs on 188 SMs)
        (
            32,
            True,
            8,
            False,
            6,
            61,
            True,
        ),  # Layer 24 cand C16 M=61 (366 CTAs on 188 SMs)
        (
            32,
            False,
            8,
            False,
            2,
            128,
            True,
        ),  # Layer 2 dense prefill M=128 (256 CTAs on 188 SMs)
        (
            32,
            True,
            8,
            False,
            2,
            128,
            True,
        ),  # Layer 24 cand prefill M=128 (256 CTAs on 188 SMs)
        (64, False, 8, False, 32, 8, False),  # H=64 compact 2-resident
        (64, True, 8, False, 32, 8, True),  # H=64 cand compact 2-resident
        (32, False, 16, True, 16, 16, True),  # 16-bit bitmap merge compact 2-resident
    ],
)
def test_dsa_mxfp4_compiled_residency_and_zero_spills_sm120(
    heads, candidates, merge_bits, bitmap, ctas, pro6000_rows, expect_zero_lmem
):
    kernel, launcher = _compile_fused_kernel(
        heads=heads,
        candidates=candidates,
        merge_bits=merge_bits,
        bitmap=bitmap,
        compact=True,
        threads=512,
        passes=2,
        coop_res=2,
        ctas=ctas,
        rows=pro6000_rows,
        num_sms=188,
    )
    # Validate compiled kernel occupancy for PRO 6000 (188 SMs) residency check.
    capacity = fused._check_mxfp4_cooperative_residency(
        kernel, launcher, num_rows=pro6000_rows, num_sms=188
    )
    assert capacity >= 2

    exe = launcher._executable
    lib = cuda.CUlibrary(int(exe.library))
    ss_bytes = kernel._get_shared_storage_cls().__sizeof__()
    for name in exe.kernel_info:
        status, kobj = cuda.cuLibraryGetKernel(lib, name.encode())
        assert status == cuda.CUresult.CUDA_SUCCESS
        status, fn = cuda.cuKernelGetFunction(kobj)
        assert status == cuda.CUresult.CUDA_SUCCESS
        status, resident = cuda.cuOccupancyMaxActiveBlocksPerMultiprocessor(
            fn, 512, ss_bytes
        )
        assert status == cuda.CUresult.CUDA_SUCCESS
        assert resident >= 2
        if expect_zero_lmem:
            status, lmem = cuda.cuFuncGetAttribute(
                cuda.CUfunction_attribute.CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, fn
            )
            assert status == cuda.CUresult.CUDA_SUCCESS
            assert lmem == 0


def _run_pinned_config(caps, args, config: DsaIndexerConfig):
    device = caps.device
    plan = api.plan(caps, override=config)
    with PreparationSession(
        device=device, autotune=False, compile_workers=2
    ) as session:

        def prepare(state):
            (spec,) = state.layout.scratch_specs()
            scratch = torch.empty(spec.shape, dtype=spec.dtype, device=device)
            scratch.fill_(0xA5)
            binding = state.bind(**{**args, "scratch": scratch})
            return PreparedCall(
                run=lambda: state.run(binding), owners=(binding, scratch)
            )

        req = plan.request(name="pinned-residency", prepare_call=prepare)
        res = session.prepare((req,))
        assert res.rejected_candidates == 0
        session.freeze()

        (spec,) = api.scratch_specs(plan, device=device)
        scratch = torch.empty(spec.shape, dtype=spec.dtype, device=device)
        scratch.fill_(0xA5)
        args_run = {
            **args,
            "output_indices": torch.full_like(args["output_indices"], -17),
            "output_scores": torch.full_like(args["output_scores"], float("nan")),
            "scratch": scratch,
        }
        binding = api.bind(plan, **args_run)
        graph = torch.cuda.CUDAGraph()
        with kernel_resolution_guard():
            with torch.cuda.graph(graph):
                api.run(binding)
            for _ in range(2):
                graph.replay()
            torch.cuda.synchronize()
        if "merge_state" in binding.runtime.runtime.scratch:
            assert not bool(
                binding.runtime.runtime.scratch["merge_state"].count_nonzero()
            )
        out_i = args_run["output_indices"].clone()
        out_s = args_run["output_scores"].clone()
        graph.reset()
        return out_i, out_s


@pytest.mark.parametrize(
    "rows,width,max_cand,shared_pt,res2_ctas,res1_ctas",
    [
        (6, 16384, 0, True, 32, 16),  # Layer 2 dense b1w8p6
        (8, 16384, 0, True, 32, 16),  # Layer 2 dense b1w8p8
        (64, 16384, 0, True, 5, 2),  # Layer 2 dense C16 / prefill M=64
        (6, 32768, 16384, True, 32, 16),  # Layer 24 cand b1w8p6
        (8, 32768, 16384, True, 32, 16),  # Layer 24 cand b1w8p8
        (61, 32768, 16384, False, 5, 8),  # Layer 24 cand b16w8p61
        (128, 32768, 16384, True, 2, 1),  # Layer 24 cand prefill M=128
    ],
)
def test_dsa_mxfp4_residency2_bit_exact_layer2_and_layer24(
    rows, width, max_cand, shared_pt, res2_ctas, res1_ctas
):
    device = torch.device("cuda", 0)
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    assert sms < rows * res2_ctas <= 2 * sms

    args = _make_mxfp4_case(
        rows=rows,
        width=width,
        max_candidates=max_cand,
        shared_pt=shared_pt,
        device=device,
    )
    caps = api.Caps(
        device=device,
        num_q_heads=32,
        max_q_rows=rows,
        max_page_table_width=width // 64,
        topk=512,
        page_size=64,
        cache_format="mxfp4",
        max_candidates=max_cand,
    )
    cfg_res2 = DsaIndexerConfig(
        backend="native",
        fused_merge="cooperative",
        mxfp4=FusedMXFP4Config(
            ctas_per_row=res2_ctas,
            tile_schedule="contiguous",
            grid_layout="row_major",
            ordered_output=True,
            state_reset_pdl=True,
            mxfp4_aligned_q=False,
            mxfp4_threads=512,
            mxfp4_score_passes=2,
            mxfp4_coop_residency=2,
            mxfp4_compact_shared=True,
            mxfp4_serial_state_words=8968,
        ),
    )
    serial_res1 = rows * res1_ctas > sms
    cfg_res1 = DsaIndexerConfig(
        backend="native",
        fused_merge="auto",
        mxfp4=FusedMXFP4Config(
            ctas_per_row=res1_ctas,
            tile_schedule="cyclic"
            if (not serial_res1 and res1_ctas > 1)
            else "contiguous",
            grid_layout="row_major",
            ordered_output=True,
            state_reset_pdl=res1_ctas > 1,
            mxfp4_aligned_q=False,
            mxfp4_threads=1024,
            mxfp4_score_passes=1,
            mxfp4_coop_residency=1,
            mxfp4_compact_shared=False,
            mxfp4_serial_state_words=2 if serial_res1 else 8968,
        ),
    )
    idx_res2, scr_res2 = _run_pinned_config(caps, args, cfg_res2)
    idx_res1, scr_res1 = _run_pinned_config(caps, args, cfg_res1)
    # Scores multiset must be 0-ULP bit-identical; indices strictly above the 512th
    # tie cutoff must be bit-identical (and sorted ascending by position).
    assert torch.equal(scr_res2.sort(dim=-1).values, scr_res1.sort(dim=-1).values), (
        "selected score multiset differs (not 0-ULP bit-exact)"
    )
    for r in range(rows):
        # Output is ordered by ascending logical position for valid entries.
        i2, s2 = idx_res2[r], scr_res2[r]
        i1, s1 = idx_res1[r], scr_res1[r]
        v2 = i2 >= 0
        v1 = i1 >= 0
        assert torch.equal(v2, v1)
        assert bool((i2[v2][1:] > i2[v2][:-1]).all())
        kth = s1.min()
        strict2 = s2 > kth
        strict1 = s1 > kth
        assert torch.equal(i2[strict2], i1[strict1]), f"row {r} strict winners differ"
        assert torch.equal(s2[strict2], s1[strict1]), (
            f"row {r} strict winner scores differ"
        )


@pytest.mark.parametrize(
    "name,rows,width,max_cand,shared_pt",
    [
        ("L2_dense_16k_M8", 8, 16384, 0, True),
        ("L24_cand_16k_M8", 8, 32768, 16384, True),
        ("L24_cand_16k_M61", 61, 32768, 16384, False),
    ],
)
def test_dsa_mxfp4_preparation_autotune_zero_rejections(
    tmp_path, name, rows, width, max_cand, shared_pt
):
    device = torch.device("cuda", 0)
    args = _make_mxfp4_case(
        rows=rows,
        width=width,
        max_candidates=max_cand,
        shared_pt=shared_pt,
        device=device,
    )
    q_src = args["q_mxfp4"].clone()
    caps = api.Caps(
        device=device,
        num_q_heads=32,
        max_q_rows=rows,
        max_page_table_width=width // 64,
        topk=512,
        page_size=64,
        cache_format="mxfp4",
        max_candidates=max_cand,
    )
    plan = api.plan(caps)
    seen_res2 = []

    def prepare(state):
        (spec,) = state.layout.scratch_specs()
        scratch = torch.empty(spec.shape, dtype=spec.dtype, device=device)
        binding = state.bind(**{**args, "scratch": scratch})
        cfg = state.config.to_dict()["mxfp4"]
        if cfg["mxfp4_coop_residency"] == 2:
            seen_res2.append(cfg["ctas_per_row"])
        return PreparedCall(
            run=lambda: state.run(binding),
            produce=lambda: args["q_mxfp4"].copy_(q_src),
            owners=(binding, scratch, q_src),
        )

    with PreparationSession(
        device=device,
        autotune=True,
        cache_policy="warm",
        cache_dir=tmp_path / name,
        compile_workers=4,
        rounds=1,
        samples=1,
    ) as session:
        req = plan.request(
            name=name,
            prepare_call=prepare,
            benchmark_call=lambda state: capture_benchmark_call(prepare(state)),
        )
        result = session.prepare((req,))
        assert result.rejected_candidates == 0
        assert len(seen_res2) >= 1
        assert plan.selection.source == "tuned"


def test_dsa_indexer_tuning_contract_versions_unchanged():
    assert DSA_TUNING.query_schema_version == 25
    assert DSA_TUNING.config_schema_version == 24
    assert DSA_TUNING.candidate_contract_version == 10
