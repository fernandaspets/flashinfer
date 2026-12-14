"""Interleaved KV slab contract and SM120 0-ULP parity tests.

Covers the DeepSeek-V4.1-Flash 8-plane ``[num_pages, 113_920]`` (445 * 256 B,
zero-padding) interleaved indexed/MXFP4-index KV slab plus 2-plane interleaved
SWA slabs:
  - CPU fail-closed contract checks for MLA cache layout, prefill/decode block
    stride validation, empty non-contiguous base views, and FP8 DSA stride
    validation.
  - SM120 GPU 0-ULP parity vs contiguous pools across cache writers, all five
    MXFP4 DSA routes (including CUDAGraph and dynamic pool growth), compressed
    sparse MLA decode/extend/fused-MXFP8-WO (including CUDAGraph), and FP8 DSA.
"""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from b12x.attention import compressed_sparse_mla, dsa_indexer
from b12x.attention.compressed_sparse_mla._tuning import TUNING as MLA_TUNING
from b12x.attention._shared.mla import (
    kernel as decode_kernel,
    prefill as prefill_dispatch,
    prefill_mg,
)
from b12x.attention._shared.mla.compressed_api import _validate_compressed_cache_layout
from b12x.attention._shared.mla.compressed_reference import (
    DEEPSEEK_V41_INDEXED_RECORD_BYTES,
    DEEPSEEK_V41_SWA_RECORD_BYTES,
    deepseek_v41_record_nbytes,
)
from b12x.attention._shared.mla.kv_cache import page_nbytes
from b12x.attention._shared.mla.traits import (
    ComputeMode,
    ModelType,
    ScaleFormat,
    make_unified_traits,
)
from b12x.attention.dsa_indexer import (
    _impl as dsa_impl,
    _mxfp4_preparation as dsa_mxfp4_prep,
    api as dsa_api,
    kernel as dsa_kernel,
    paged as dsa_paged,
)
from b12x.attention.dsa_indexer.reference import pack_index_k_cache_reference
from b12x.gemm._shared.wo_mxfp8 import empty_mxfp8_rows_for_dense_gemm
from b12x.preparation import PreparationSession, PreparedCall
from tests.experimental.b12x.conftest import require_b12x

_SM_SCALE = 512**-0.5

# Exact DeepSeek-V4.1-Flash 8-plane interleaved indexed/index slab geometry:
#   L2/L8/L14 indexed (ps=64, 18432 B) + L2/L8/L14 MXFP4 index (ps=64, 4352 B)
#   L20 indexed (ps=128, 36864 B) + L20 MXFP4 index (ps=128, 8704 B)
# Total: 3 * (18432 + 4352) + (36864 + 8704) = 113_920 B = 445 * 256 B.
_DSV41_PLANES: tuple[tuple[str, int, int], ...] = (
    ("l2_indexed", 0, 18_432),
    ("l2_index", 18_432, 4_352),
    ("l8_indexed", 22_784, 18_432),
    ("l8_index", 41_216, 4_352),
    ("l14_indexed", 45_568, 18_432),
    ("l14_index", 64_000, 4_352),
    ("l20_indexed", 68_352, 36_864),
    ("l20_index", 105_216, 8_704),
)
_DSV41_SLAB_BYTES = 113_920
_DSV41_SWA_PAGE_BYTES = 128 * 528  # 67_584 B = 264 * 256 B
_DSV41_SWA_SLAB_BYTES = 2 * _DSV41_SWA_PAGE_BYTES  # 135_168 B
_FP8_INDEX_PAGE_BYTES = 64 * (128 + 4)  # 8_448 B


def _require_device() -> torch.device:
    require_b12x()
    return torch.device("cuda", torch.cuda.current_device())


def _noop_prepare_call(_state) -> PreparedCall:
    return PreparedCall(run=lambda: None)


def _slice_dsv41_slab(slab: torch.Tensor) -> dict[str, torch.Tensor]:
    return {
        name: slab[:, offset : offset + width] for name, offset, width in _DSV41_PLANES
    }


def _assert_mxfp4_topk_parity(
    actual_idx: torch.Tensor,
    actual_scores: torch.Tensor,
    ref_idx: torch.Tensor,
    ref_scores: torch.Tensor,
) -> None:
    """Compare MXFP4 top-k outputs allowing CTA tie-breaking at the 512th cutoff."""
    assert actual_idx.shape == ref_idx.shape
    assert actual_scores.shape == ref_scores.shape
    act_sorted, _ = torch.sort(actual_scores, dim=-1, descending=True)
    ref_sorted, _ = torch.sort(ref_scores, dim=-1, descending=True)
    assert torch.equal(act_sorted, ref_sorted)
    for row in range(actual_idx.shape[0]):
        cutoff = float(ref_sorted[row, -1].item())
        act_strict = {
            int(i)
            for i, s in zip(actual_idx[row].tolist(), actual_scores[row].tolist())
            if i >= 0 and s > cutoff
        }
        ref_strict = {
            int(i)
            for i, s in zip(ref_idx[row].tolist(), ref_scores[row].tolist())
            if i >= 0 and s > cutoff
        }
        assert act_strict == ref_strict


def test_cache_base_tensor_empty_and_interleaved_views() -> None:
    """Both decode and prefill_mg _cache_base_tensor preserve offsets and handle empty views."""
    slab = torch.empty((4, _DSV41_SLAB_BYTES), dtype=torch.uint8)
    planes = _slice_dsv41_slab(slab)

    for helper in (decode_kernel._cache_base_tensor, prefill_mg._cache_base_tensor):
        for _name, offset, width in _DSV41_PLANES:
            view = slab[:, offset : offset + width]
            base = helper(view)
            assert base.ndim == 1
            assert base.stride() == (1,)
            assert base.data_ptr() == view.data_ptr()
            assert base.numel() == (4 - 1) * _DSV41_SLAB_BYTES + width

        empty_pages = slab[:0, 68_352 : 68_352 + 36_864]
        assert empty_pages.shape == (0, 36_864)
        assert empty_pages.stride() == (_DSV41_SLAB_BYTES, 1)
        empty_base = helper(empty_pages)
        assert empty_base.shape == (0,)
        assert empty_base.stride() == (1,)
        assert empty_base.data_ptr() == empty_pages.data_ptr()

        empty_cols = torch.as_strided(
            slab, size=(4, 0), stride=(_DSV41_SLAB_BYTES, 1), storage_offset=18_432
        )
        assert empty_cols.shape == (4, 0)
        assert empty_cols.stride() == (_DSV41_SLAB_BYTES, 1)
        empty_cols_base = helper(empty_cols)
        assert empty_cols_base.shape == (0,)
        assert empty_cols_base.stride() == (1,)
        assert empty_cols_base.data_ptr() == empty_cols.data_ptr()

    assert len(planes) == 8


def test_mla_cache_block_stride_rejects_overlapping_dsv41_planes() -> None:
    """Decode, prefill dispatch, and prefill_mg reject overlapping DSV4.1 strides."""
    slab = torch.empty((4, _DSV41_SLAB_BYTES), dtype=torch.uint8)
    swa_slab = torch.empty((4, _DSV41_SWA_SLAB_BYTES), dtype=torch.uint8)

    cases = (
        (
            "swa",
            "swa",
            128,
            528,
            _DSV41_SWA_PAGE_BYTES,
            swa_slab[:, _DSV41_SWA_PAGE_BYTES:],
            _DSV41_SWA_SLAB_BYTES,
        ),
        (
            "l2_indexed",
            "indexed",
            64,
            288,
            18_432,
            slab[:, 0:18_432],
            _DSV41_SLAB_BYTES,
        ),
        (
            "l20_indexed",
            "indexed",
            128,
            288,
            36_864,
            slab[:, 68_352 : 68_352 + 36_864],
            _DSV41_SLAB_BYTES,
        ),
    )

    from b12x.attention._shared.mla.kv_cache import cache_block_stride_bytes

    helpers = (
        lambda cache, ps, rec, kind: cache_block_stride_bytes(
            cache,
            page_size=ps,
            model_type=int(ModelType.DSV41),
            record_bytes=rec,
            cache_kind=kind,
        ),
        lambda cache, ps, rec, kind: decode_kernel._cache_block_stride_bytes(
            cache,
            page_size=ps,
            model_type=int(ModelType.DSV41),
            record_bytes=rec,
            cache_kind=kind,
        ),
        lambda cache, ps, rec, kind: prefill_dispatch._cache_block_stride_bytes(
            cache,
            page_size=ps,
            model_type=ModelType.DSV41,
            record_bytes=rec,
            cache_kind=kind,
        ),
        lambda cache, ps, rec, kind: prefill_mg._cache_block_stride_bytes(
            cache,
            page_size=ps,
            is_glm=False,
            model_type=int(ModelType.DSV41),
            record_bytes=rec,
            cache_kind=kind,
        ),
    )

    for (
        _label,
        cache_kind,
        page_size,
        record_bytes,
        payload,
        interleaved,
        expected_stride,
    ) in cases:
        assert payload == page_nbytes(
            page_size, cache_format="deepseek_v41", cache_kind=cache_kind
        )
        contig = torch.empty((4, payload), dtype=torch.uint8)
        overlapping = torch.as_strided(
            torch.empty(payload + 4096, dtype=torch.uint8),
            size=(4, payload),
            stride=(1024, 1),
        )
        just_under = torch.as_strided(
            torch.empty(4 * payload, dtype=torch.uint8),
            size=(4, payload),
            stride=(payload - 16, 1),
        )
        for resolve in helpers:
            for rec in (record_bytes, None):
                assert resolve(contig, page_size, rec, cache_kind) == payload
                assert (
                    resolve(interleaved, page_size, rec, cache_kind) == expected_stride
                )
                with pytest.raises(ValueError, match="smaller than page payload"):
                    resolve(overlapping, page_size, rec, cache_kind)
                with pytest.raises(ValueError, match="smaller than page payload"):
                    resolve(just_under, page_size, rec, cache_kind)

    # Record-layout constants must stay exact single sources of truth matching traits
    # and the SM120 bitmask-union verifier kernel.
    from b12x.attention._shared.mla import bitmask_verify

    dsv41_traits = make_unified_traits(
        ModelType.DSV41, ComputeMode.BF16, ScaleFormat.NVFP4_E4M3
    )
    assert (
        DEEPSEEK_V41_SWA_RECORD_BYTES
        == dsv41_traits.kv_gmem_stride
        == bitmask_verify._SWA_RECORD_BYTES
        == bitmask_verify._SWA_SMEM_STRIDE
        == 528
    )
    assert DEEPSEEK_V41_INDEXED_RECORD_BYTES == bitmask_verify._IDX_RECORD_BYTES == 288
    assert bitmask_verify._IDX_SMEM_STRIDE == 304
    assert (
        bitmask_verify._aligned_smem_stride(288, avoid_4way_bank_conflict=True) == 304
    )
    assert (
        bitmask_verify._aligned_smem_stride(304, avoid_4way_bank_conflict=True) == 304
    )
    assert (
        bitmask_verify._aligned_smem_stride(320, avoid_4way_bank_conflict=True) == 336
    )
    assert bitmask_verify._aligned_smem_stride(528) == 528
    assert deepseek_v41_record_nbytes("swa") == DEEPSEEK_V41_SWA_RECORD_BYTES
    assert deepseek_v41_record_nbytes("indexed") == DEEPSEEK_V41_INDEXED_RECORD_BYTES

    # Omitting both model_type and is_glm must fail closed on both the shared
    # helper and prefill_mg._cache_block_stride_bytes instead of silently
    # defaulting to the non-GLM stride family.
    for missing_model_call in (
        lambda: cache_block_stride_bytes(
            torch.empty((4, 18_432), dtype=torch.uint8), page_size=64
        ),
        lambda: prefill_mg._cache_block_stride_bytes(
            torch.empty((4, 18_432), dtype=torch.uint8), page_size=64
        ),
    ):
        with pytest.raises(ValueError, match="requires model_type or is_glm"):
            missing_model_call()

    # Passing only model_type=ModelType.GLM_NEXT to prefill_mg must resolve the
    # GLM stride family (656 B/tok) rather than falling into the non-GLM 584 B/tok branch.
    glm_page_bytes = 64 * prefill_mg._GLM_IO_STRIDE
    assert glm_page_bytes == 64 * 656
    glm_contig = torch.empty((4, glm_page_bytes), dtype=torch.uint8)
    assert (
        prefill_mg._cache_block_stride_bytes(
            glm_contig, page_size=64, model_type=int(ModelType.GLM_NEXT)
        )
        == glm_page_bytes
    )
    glm_noncontig = torch.empty((4, glm_page_bytes), dtype=torch.uint8)[:, : 64 * 584]
    assert not glm_noncontig.is_contiguous()
    assert (
        prefill_mg._cache_block_stride_bytes(
            glm_noncontig, page_size=64, model_type=int(ModelType.GLM_NEXT)
        )
        == glm_page_bytes
    )
    # Physical stride below the GLM payload (yet above the non-GLM 64*584 payload)
    # must fail closed instead of silently falling into the non-GLM branch.
    glm_too_narrow_stride = torch.empty((4, 64 * 600), dtype=torch.uint8)[:, : 64 * 584]
    with pytest.raises(ValueError, match="smaller than page payload"):
        prefill_mg._cache_block_stride_bytes(
            glm_too_narrow_stride, page_size=64, model_type=int(ModelType.GLM_NEXT)
        )

    # Omitting cache_kind on DSV4.1 (when record_bytes is None) or supplying the wrong
    # cache_kind on an interleaved view whose stride exceeds both payloads must fail closed.
    indexed_interleaved = slab[:, 0:18_432]
    for resolve in helpers:
        with pytest.raises(ValueError, match="explicit cache_kind"):
            resolve(indexed_interleaved, 64, None, None)
        with pytest.raises(ValueError, match="cache page width"):
            resolve(indexed_interleaved, 64, None, "swa")
        with pytest.raises(ValueError, match="cache page width"):
            resolve(swa_slab[:, _DSV41_SWA_PAGE_BYTES:], 128, None, "indexed")


def test_validate_compressed_cache_layout_rejects_overlapping_stride() -> None:
    """_validate_compressed_cache_layout accepts interleaved slabs and rejects overlaps."""
    slab = torch.empty((4, _DSV41_SLAB_BYTES), dtype=torch.uint8)
    swa_slab = torch.empty((4, _DSV41_SWA_SLAB_BYTES), dtype=torch.uint8)

    _validate_compressed_cache_layout(
        swa_slab[:, _DSV41_SWA_PAGE_BYTES:],
        page_size=128,
        name="swa_k_cache",
        cache_format="deepseek_v41",
        cache_kind="swa",
    )
    _validate_compressed_cache_layout(
        slab[:, 68_352 : 68_352 + 36_864],
        page_size=128,
        name="indexed_k_cache",
        cache_format="deepseek_v41",
        cache_kind="indexed",
    )
    _validate_compressed_cache_layout(
        slab[:0, 68_352 : 68_352 + 36_864],
        page_size=128,
        name="indexed_k_cache",
        cache_format="deepseek_v41",
        cache_kind="indexed",
        allow_empty=True,
    )

    overlapping_v41 = torch.as_strided(
        torch.empty(40_960, dtype=torch.uint8),
        size=(4, 36_864),
        stride=(1024, 1),
    )
    with pytest.raises(ValueError, match="page stride 1024 must be at least"):
        _validate_compressed_cache_layout(
            overlapping_v41,
            page_size=128,
            name="indexed_k_cache",
            cache_format="deepseek_v41",
            cache_kind="indexed",
        )

    v4_width = page_nbytes(64, cache_format="deepseek_v4", cache_kind="swa")
    overlapping_v4 = torch.as_strided(
        torch.empty(v4_width + 4096, dtype=torch.uint8),
        size=(4, v4_width),
        stride=(1024, 1),
    )
    with pytest.raises(ValueError, match="page stride 1024 must be at least"):
        _validate_compressed_cache_layout(
            overlapping_v4,
            page_size=64,
            name="swa_k_cache",
            cache_format="deepseek_v4",
            cache_kind="swa",
        )


def test_fp8_dsa_cache_layout_rejects_overlapping_and_mismatched_stride(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FP8 DSA runtime views, support gate, gather, and bind() fail closed on bad strides."""
    raw_slab = torch.empty(4 * _DSV41_SLAB_BYTES + 16, dtype=torch.uint8)
    align_off = (-raw_slab.data_ptr()) % 16
    slab = raw_slab[align_off : align_off + 4 * _DSV41_SLAB_BYTES].view(
        4, _DSV41_SLAB_BYTES
    )
    assert slab.data_ptr() % 16 == 0
    interleaved = slab[:, 0:_FP8_INDEX_PAGE_BYTES]
    assert interleaved.data_ptr() % 16 == 0
    overlapping = torch.as_strided(
        torch.empty(_FP8_INDEX_PAGE_BYTES + 4096, dtype=torch.uint8),
        size=(4, _FP8_INDEX_PAGE_BYTES),
        stride=(1024, 1),
    )

    q_view, s_view = dsa_kernel._split_index_k_cache_runtime_views(interleaved)
    assert q_view.stride(0) == _DSV41_SLAB_BYTES
    assert s_view.stride(0) == _DSV41_SLAB_BYTES // 4

    with pytest.raises(ValueError, match="page stride must be at least"):
        dsa_kernel._split_index_k_cache_runtime_views(overlapping)
    with pytest.raises(ValueError, match="rank 2"):
        dsa_kernel._split_index_k_cache_runtime_views(
            torch.empty((4, 64, 132), dtype=torch.uint8)
        )

    # Consistent ValueError surface across paged_decode_logits and kernel entry points
    # (while the boolean predicate supports_paged_logits_kernel stays False).
    q_dummy = torch.empty((1, 4, 128), dtype=torch.float8_e4m3fn)
    w_dummy = torch.empty((1, 4), dtype=torch.float32)
    pt_dummy = torch.zeros((1, 4), dtype=torch.int32)
    sl_dummy = torch.full((1,), 64, dtype=torch.int32)
    assert not dsa_kernel.supports_paged_logits_kernel(
        q_fp8=q_dummy,
        weights=w_dummy,
        index_k_cache=overlapping,
        real_page_table=pt_dummy,
        seqlens_per_query=sl_dummy,
        page_size=64,
    )
    meta_dummy = dsa_impl.IndexerPagedDecodeMetadata(
        real_page_table=pt_dummy,
        cache_seqlens_int32=sl_dummy,
        paged_mqa_schedule_metadata=None,
    )
    with pytest.raises(ValueError, match="page stride must be at least"):
        dsa_impl.paged_decode_logits(
            q_fp8=q_dummy,
            weights=w_dummy,
            index_k_cache=overlapping,
            metadata=meta_dummy,
            page_size=64,
        )
    # Empty query rows or zero width_tokens must still validate index_k_cache before early return.
    meta_zero_rows = dsa_impl.IndexerPagedDecodeMetadata(
        real_page_table=torch.zeros((0, 4), dtype=torch.int32),
        cache_seqlens_int32=torch.zeros((0,), dtype=torch.int32),
        paged_mqa_schedule_metadata=None,
    )
    with pytest.raises(ValueError, match="page stride must be at least"):
        dsa_impl.paged_decode_logits(
            q_fp8=q_dummy,
            weights=w_dummy,
            index_k_cache=overlapping,
            metadata=meta_zero_rows,
            page_size=64,
        )
    meta_zero_width = dsa_impl.IndexerPagedDecodeMetadata(
        real_page_table=torch.zeros((1, 0), dtype=torch.int32),
        cache_seqlens_int32=torch.zeros((1,), dtype=torch.int32),
        paged_mqa_schedule_metadata=None,
    )
    with pytest.raises(ValueError, match="page stride must be at least"):
        dsa_impl.paged_decode_logits(
            q_fp8=q_dummy,
            weights=w_dummy,
            index_k_cache=overlapping,
            metadata=meta_zero_width,
            page_size=64,
        )
    with pytest.raises(ValueError, match="page stride must be at least"):
        dsa_kernel.run_paged_logits_kernel(
            q_fp8=q_dummy,
            weights=w_dummy,
            index_k_cache=overlapping,
            real_page_table=pt_dummy,
            seqlens_per_query=sl_dummy,
            page_size=64,
        )
    with pytest.raises(ValueError, match="page stride must be at least"):
        dsa_kernel.run_paged_tiled_logits_kernel(
            q_fp8=q_dummy,
            weights=w_dummy,
            index_k_cache=overlapping,
            real_page_table=pt_dummy,
            seqlens_per_query=sl_dummy,
            tile_logits=torch.empty((16, 512), dtype=torch.float32),
            tile_block_q=16,
            tile_block_k=512,
            page_size=64,
        )

    # _prepare_shared_paged_supertile validates before touching scratch or launching Triton.
    with pytest.raises(ValueError, match="non-overlapping pages"):
        dsa_paged._prepare_shared_paged_supertile(
            index_k_cache=overlapping,
            real_page_table=torch.zeros((1, 4), dtype=torch.int32),
            seqlens_per_query=torch.full((1,), 64, dtype=torch.int32),
            max_seqlen=None,
            scratch=None,
            q_rows=1,
            page_table_width=4,
            page_begin=0,
            supertile_tokens=256,
        )

    # FP8 dsa_indexer.bind() rejects mismatched strides, overlaps, and alignment drops.
    caps = dsa_indexer.Caps(
        device="cpu",
        num_q_heads=4,
        max_q_rows=2,
        max_page_table_width=4,
        topk=2,
    )
    inputs = dict(
        q_fp8=torch.empty((2, 4, 128), dtype=torch.float8_e4m3fn),
        query_weights=torch.empty((2, 4), dtype=torch.bfloat16),
        index_k_cache=interleaved,
        page_table=torch.zeros((2, 4), dtype=torch.int32),
        cache_lengths=torch.full((2,), 64, dtype=torch.int32),
        active_width=torch.full((1,), 256, dtype=torch.int32),
        output_indices=torch.empty((2, 2), dtype=torch.int32),
        output_scores=torch.empty((2, 2), dtype=torch.float32),
    )
    plan = dsa_indexer.plan(
        caps, invocation=dsa_indexer.invocation_from_tensors(caps, **inputs)
    )
    dummy_caps = SimpleNamespace(
        num_q_heads=4,
        max_q_rows=2,
        device=torch.device("cpu"),
        shared_page_table=False,
        output_physical_slots=False,
    )
    dummy_state = SimpleNamespace(
        layout=SimpleNamespace(caps=dummy_caps),
        bind=lambda **kw: kw,
    )
    monkeypatch.setattr(dsa_api, "require_prepared", lambda *_a, **_kw: dummy_state)

    scratch = torch.empty(1, dtype=torch.uint8)
    # Matching interleaved layout with a grown physical pool (4 -> 16 pages) succeeds.
    raw_grown = torch.empty(16 * _DSV41_SLAB_BYTES + 16, dtype=torch.uint8)
    grown_off = (-raw_grown.data_ptr()) % 16
    grown_slab = raw_grown[grown_off : grown_off + 16 * _DSV41_SLAB_BYTES].view(
        16, _DSV41_SLAB_BYTES
    )
    grown_interleaved = grown_slab[:, 0:_FP8_INDEX_PAGE_BYTES]
    assert grown_interleaved.data_ptr() % 16 == 0
    bound = dsa_indexer.bind(
        plan, scratch=scratch, **{**inputs, "index_k_cache": grown_interleaved}
    )
    assert bound.index_k_cache is grown_interleaved

    # Mismatched contiguous stride fails closed instead of silently reading OOB.
    contig_cache = torch.empty((16, _FP8_INDEX_PAGE_BYTES), dtype=torch.uint8)
    with pytest.raises(ValueError, match="do not match prepared FP8 DSA plan strides"):
        dsa_indexer.bind(
            plan, scratch=scratch, **{**inputs, "index_k_cache": contig_cache}
        )

    # Overlapping stride fails closed.
    with pytest.raises(ValueError, match="contiguous non-overlapping pages"):
        dsa_indexer.bind(
            plan, scratch=scratch, **{**inputs, "index_k_cache": overlapping}
        )

    # Misaligned offset when plan declared 16-byte alignment fails closed unconditionally.
    unaligned_raw = torch.empty(4 * _DSV41_SLAB_BYTES + 32, dtype=torch.uint8)
    unaligned_base = (-unaligned_raw.data_ptr()) % 16
    unaligned_view = torch.as_strided(
        unaligned_raw,
        size=(4, _FP8_INDEX_PAGE_BYTES),
        stride=(_DSV41_SLAB_BYTES, 1),
        storage_offset=unaligned_base + 1,
    )
    assert unaligned_view.data_ptr() % 16 == 1
    with pytest.raises(ValueError, match="prepared alignment"):
        dsa_indexer.bind(
            plan, scratch=scratch, **{**inputs, "index_k_cache": unaligned_view}
        )


@torch.no_grad()
def test_dsv41_interleaved_slab_writers_bit_exact_and_no_clobber() -> None:
    """All 8 DSV4.1 indexed/index planes + SWA interleaved writers are 0-ULP and isolated."""
    device = _require_device()
    torch.manual_seed(17)
    num_pages = 8
    canary = 0xA5

    slab = torch.full(
        (num_pages, _DSV41_SLAB_BYTES), canary, dtype=torch.uint8, device=device
    )
    planes = _slice_dsv41_slab(slab)

    # Prepare one MXFP4 writer plan per page size (64 for L2/L8/L14, 128 for L20).
    with PreparationSession(
        device=device, autotune=False, compile_workers=1
    ) as session:
        writer_plans: dict[int, object] = {}
        mla_writer_plans: dict[tuple[int, str], object] = {}
        reqs = []
        for ps in (64, 128):
            caps = dsa_indexer.Caps(
                device=device,
                num_q_heads=32,
                max_q_rows=2,
                max_page_table_width=2,
                topk=512,
                page_size=ps,
                cache_format="mxfp4",
            )
            p = dsa_indexer.plan(caps)
            writer_plans[ps] = p
            reqs.append(
                p.request(name=f"mxfp4_writer_ps{ps}", prepare_call=_noop_prepare_call)
            )
        for ps, kind, max_rows in (
            (64, "indexed", 3 * 64),
            (128, "indexed", 3 * 128),
            (128, "swa", 256),
        ):
            wp = compressed_sparse_mla.plan_cache_writer(
                compressed_sparse_mla.CacheWriterQuery(
                    max_rows=max_rows,
                    page_size=ps,
                    cache_kind=kind,
                    cache_format="deepseek_v41",
                ),
                device=device,
            )
            mla_writer_plans[(ps, kind)] = wp
            reqs.append(
                wp.request(
                    name=f"mla_writer_{kind}_ps{ps}", prepare_call=_noop_prepare_call
                )
            )
        session.prepare(tuple(reqs))

        # Populate selected pages on each plane and compare against contiguous reference.
        refs: dict[str, torch.Tensor] = {}
        for layer, ps in (("l2", 64), ("l8", 64), ("l14", 64), ("l20", 128)):
            n_tok = 3 * ps
            kv = torch.randn((n_tok, 512), dtype=torch.bfloat16, device=device)
            idx_k = torch.randn((n_tok, 128), dtype=torch.bfloat16, device=device)
            # Scatter across non-adjacent pages to catch any stride corruption.
            page_ids = torch.tensor([1, 4, 6], dtype=torch.int64, device=device)
            slots = (
                page_ids.unsqueeze(1) * ps
                + torch.arange(ps, dtype=torch.int64, device=device).unsqueeze(0)
            ).reshape(-1)

            idx_plane_name = f"{layer}_indexed"
            key_plane_name = f"{layer}_index"
            ref_indexed = torch.full(
                (num_pages, ps * 288), canary, dtype=torch.uint8, device=device
            )
            ref_index = torch.full(
                (num_pages, ps * 68), canary, dtype=torch.uint8, device=device
            )

            compressed_sparse_mla.write_cache(
                kv,
                planes[idx_plane_name],
                slots,
                plan=mla_writer_plans[(ps, "indexed")],
            )
            compressed_sparse_mla.write_cache(
                kv,
                ref_indexed,
                slots,
                plan=mla_writer_plans[(ps, "indexed")],
            )
            dsa_indexer.quantize_write_index_k_mxfp4(
                writer_plans[ps],
                idx_k,
                index_k_cache=planes[key_plane_name],
                slot_mapping=slots,
            )
            dsa_indexer.quantize_write_index_k_mxfp4(
                writer_plans[ps],
                idx_k,
                index_k_cache=ref_index,
                slot_mapping=slots,
            )
            refs[idx_plane_name] = ref_indexed
            refs[key_plane_name] = ref_index

        # Interleaved 2-plane SWA slab writer parity and isolation.
        swa_slab = torch.full(
            (num_pages, _DSV41_SWA_SLAB_BYTES), canary, dtype=torch.uint8, device=device
        )
        swa_plane0 = swa_slab[:, :_DSV41_SWA_PAGE_BYTES]
        swa_plane1 = swa_slab[:, _DSV41_SWA_PAGE_BYTES:]
        swa_ref = torch.full(
            (num_pages, _DSV41_SWA_PAGE_BYTES), canary, dtype=torch.uint8, device=device
        )
        swa_kv = torch.randn((256, 512), dtype=torch.bfloat16, device=device)
        swa_slots = torch.cat(
            [
                torch.arange(128, dtype=torch.int64, device=device) + 2 * 128,
                torch.arange(128, dtype=torch.int64, device=device) + 5 * 128,
            ]
        )
        compressed_sparse_mla.write_cache(
            swa_kv,
            swa_plane1,
            swa_slots,
            plan=mla_writer_plans[(128, "swa")],
        )
        compressed_sparse_mla.write_cache(
            swa_kv,
            swa_ref,
            swa_slots,
            plan=mla_writer_plans[(128, "swa")],
        )
        torch.cuda.synchronize(device)

        for name, ref in refs.items():
            assert torch.equal(planes[name], ref), f"mismatch on plane {name}"
        assert torch.equal(swa_plane1, swa_ref)
        assert bool((swa_plane0 == canary).all())


def _expected_mxfp4_route_programs(route_name: str, state) -> tuple[str, ...]:
    """Derive the exact compiled program sequence from MXFP4 plan facts.

    Avoids hardcoding multi-CTA 2-tuples that break on GPUs whose SM budget
    legitimately selects ``ctas == 1`` while still pinning the exact kernel
    family and split-merge companion invariant for every route.
    """
    facts = state.programs.facts
    hierarchical = bool(facts["hierarchical"])
    if route_name in ("fused_dense", "fused_candidates"):
        assert not hierarchical, f"{route_name}: unexpected hierarchical plan"
        assert state.multiquery_dense is None, (
            f"{route_name}: unexpected multiquery plan"
        )
        ctas_per_group = int(facts["constructor"]["ctas_per_group"])
        assert (state.programs.reset is not None) is (ctas_per_group > 1), (
            f"{route_name}: reset program presence disagrees with "
            f"ctas_per_group={ctas_per_group}"
        )
        if ctas_per_group > 1:
            return (
                "attention.indexer.mxfp4_state_reset",
                "attention.indexer.fused_indexer",
            )
        return ("attention.indexer.fused_indexer",)
    if route_name == "multiquery_dense":
        assert not hierarchical, f"{route_name}: unexpected hierarchical plan"
        assert state.multiquery_dense is not None, (
            f"{route_name}: missing multiquery_dense"
        )
        _, ctas = state.multiquery_dense
        assert (state.programs.merge is not None) is (ctas > 1), (
            f"{route_name}: merge program presence disagrees with ctas={ctas}"
        )
        if ctas > 1:
            return (
                "attention.indexer.mxfp4_multiquery_local",
                "attention.indexer.mxfp4_multiquery_merge",
            )
        return ("attention.indexer.mxfp4_multiquery_local",)
    if route_name == "hierarchical_single":
        assert hierarchical, f"{route_name}: expected hierarchical plan"
        assert state.multiquery_hierarchical is None, (
            f"{route_name}: unexpected multiquery_hierarchical plan"
        )
        ctas_per_row = int(state.config.mxfp4.ctas_per_row)
        assert (state.programs.merge is not None) is (ctas_per_row > 1), (
            f"{route_name}: merge program presence disagrees with "
            f"ctas_per_row={ctas_per_row}"
        )
        if ctas_per_row > 1:
            return (
                "attention.indexer.mxfp4_hierarchical_local",
                "attention.indexer.mxfp4_hierarchical_merge",
            )
        return ("attention.indexer.mxfp4_hierarchical_local",)
    if route_name == "multiquery_hierarchical":
        assert hierarchical, f"{route_name}: expected hierarchical plan"
        assert state.multiquery_hierarchical is not None, (
            f"{route_name}: missing multiquery_hierarchical"
        )
        assert state.programs.merge is not None, (
            f"{route_name}: missing merge_expand program"
        )
        return (
            "attention.indexer.mxfp4_mq_hier_local",
            "attention.indexer.mxfp4_mq_hier_merge_expand",
        )
    raise AssertionError(f"unknown MXFP4 route {route_name!r}")


def _assert_mxfp4_route_cta_selection(
    route_name: str, state, *, rows: int, width: int
) -> None:
    """Assert the selected CTA count matches the SM-budget planner on this GPU.

    Prevents a selector regression that silently drops to single-CTA on a
    multi-SM GPU (losing ``mxfp4_state_reset`` and merge passes) from passing
    undetected under plan-derived program expectations.
    """
    from b12x.attention.dsa_indexer._mxfp4_tuning import (
        default_ctas,
        multiquery_ctas,
        multiquery_q_tile,
    )

    facts = state.programs.facts
    eff_sms = int(facts["effective_sms"])
    if route_name in ("fused_dense", "fused_candidates"):
        expected_ctas = default_ctas(rows, width, eff_sms)
        actual_ctas = int(facts["constructor"]["ctas_per_group"])
        assert actual_ctas == expected_ctas, (
            f"{route_name}: ctas_per_group={actual_ctas} != expected {expected_ctas} "
            f"(rows={rows}, width={width}, eff_sms={eff_sms})"
        )
        if eff_sms >= 2 * rows and width > 512:
            assert actual_ctas > 1, (
                f"{route_name}: expected multi-CTA plan on eff_sms={eff_sms}, got {actual_ctas}"
            )
    elif route_name == "multiquery_dense":
        expected_q_tile = multiquery_q_tile(rows, 32, width=width, sms=eff_sms)
        expected_ctas = multiquery_ctas(rows, width, eff_sms, expected_q_tile)
        assert state.multiquery_dense == (expected_q_tile, expected_ctas), (
            f"{route_name}: multiquery_dense={state.multiquery_dense} != "
            f"{(expected_q_tile, expected_ctas)} (eff_sms={eff_sms})"
        )
        groups = (rows + expected_q_tile - 1) // expected_q_tile
        if eff_sms >= 2 * groups and width > 512:
            assert expected_ctas > 1, (
                f"{route_name}: expected multi-CTA plan on eff_sms={eff_sms}, got {expected_ctas}"
            )
    elif route_name == "hierarchical_single":
        expected_ctas = default_ctas(rows, width, eff_sms)
        actual_ctas = int(state.config.mxfp4.ctas_per_row)
        assert actual_ctas == expected_ctas, (
            f"{route_name}: ctas_per_row={actual_ctas} != expected {expected_ctas} "
            f"(rows={rows}, width={width}, eff_sms={eff_sms})"
        )
        if eff_sms >= 2 * rows and width > 512:
            assert actual_ctas > 1, (
                f"{route_name}: expected multi-CTA plan on eff_sms={eff_sms}, got {actual_ctas}"
            )
    elif route_name == "multiquery_hierarchical":
        expected_q_tile = multiquery_q_tile(
            rows,
            32,
            width=width,
            hierarchical=True,
            sms=eff_sms,
        )
        expected_ctas = multiquery_ctas(
            rows, width, eff_sms, expected_q_tile, hierarchical=True
        )
        assert state.multiquery_hierarchical[:2] == (expected_q_tile, expected_ctas), (
            f"{route_name}: multiquery_hierarchical={state.multiquery_hierarchical} != "
            f"{(expected_q_tile, expected_ctas, '*')} (eff_sms={eff_sms})"
        )
    else:
        raise AssertionError(f"unknown MXFP4 route {route_name!r}")


def test_expected_mxfp4_route_programs_tracks_single_and_multi_cta_plans(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Real MXFP4PreparedState.__init__ + run dispatch agree with route expectations."""
    from contextlib import nullcontext

    from b12x.attention.dsa_indexer import fused_indexer as dsa_fused_indexer
    from b12x.attention.dsa_indexer._mxfp4_tuning import FusedMXFP4Config
    from b12x.preparation import FrozenMapping

    eff_sms = 128

    def _prog(name: str):
        return SimpleNamespace(__b12x_programs__=(SimpleNamespace(name=name),))

    def _build_state(
        *,
        hierarchical: bool = False,
        ctas_per_group: int = 1,
        ctas_per_row: int = 1,
        mq_dense: tuple[int, int] | None = None,
        mq_hier: tuple[int, int, int] | None = None,
        fused_name: str | None = None,
        reset_name: str | None = None,
        local_name: str | None = None,
        merge_name: str | None = None,
        facts_override: dict | None = None,
    ):
        caps = dsa_indexer.Caps(
            device=torch.device("cuda", 0),
            num_q_heads=32,
            max_q_rows=16 if (mq_dense or mq_hier) else 4,
            max_page_table_width=24,
            topk=512,
            page_size=128 if hierarchical else 64,
            cache_format="mxfp4",
            candidate_topk_blocks=2048 if hierarchical else 0,
        )
        config = SimpleNamespace(
            mxfp4=FusedMXFP4Config(ctas_per_row=ctas_per_row),
            ordered_output=False,
        )
        facts = {
            "effective_sms": eff_sms,
            "hierarchical": hierarchical,
            "multiquery_dense": mq_dense,
            "multiquery_hierarchical": mq_hier,
            "constructor": FrozenMapping(
                {
                    "num_heads_static": caps.num_q_heads,
                    "topk": caps.topk,
                    "ctas_per_group": ctas_per_group,
                    "num_sms": eff_sms,
                    "mxfp4": True,
                    "page_size": caps.page_size,
                }
            ),
        }
        if facts_override:
            facts.update(facts_override)
        programs = dsa_mxfp4_prep.FusedMXFP4Programs(
            fused=_prog(fused_name) if fused_name else None,
            reset=_prog(reset_name) if reset_name else None,
            local=_prog(local_name) if local_name else None,
            merge=_prog(merge_name) if merge_name else None,
            sort=None,
            quantize=None,
            write=None,
            facts=FrozenMapping(facts),
        )
        loaded: list[object] = []
        residency_checked: list[tuple[int, int]] = []
        with monkeypatch.context() as mp:
            mp.setattr(dsa_mxfp4_prep, "effective_device_sms", lambda _q, _d: eff_sms)
            mp.setattr(torch.cuda, "device", lambda _dev: nullcontext())
            mp.setattr(
                dsa_mxfp4_prep, "load_programs", lambda progs: loaded.append(progs)
            )
            mp.setattr(
                dsa_fused_indexer,
                "_check_mxfp4_cooperative_residency",
                lambda _k, _l, *, num_rows, num_sms: residency_checked.append(
                    (num_rows, num_sms)
                ),
            )
            state = dsa_mxfp4_prep.MXFP4PreparedState(
                caps, caps, config, caps.device, programs
            )
        assert loaded == [programs]
        assert state.layout is not None
        if not caps.candidate_topk_blocks and mq_dense is None:
            assert residency_checked == [(caps.max_q_rows, eff_sms)]
        return state

    # Verify real MXFP4PreparedState.__init__ rejects SM-budget and merge-split drift.
    with pytest.raises(ValueError, match="effective SM budget"):
        _build_state(
            ctas_per_group=1,
            ctas_per_row=1,
            fused_name="attention.indexer.fused_indexer",
            facts_override={"effective_sms": eff_sms - 16},
        )
    with pytest.raises(ValueError, match="MultiQuery merge_splits"):
        _build_state(
            mq_dense=(4, 2),
            local_name="attention.indexer.mxfp4_multiquery_local",
            merge_name="attention.indexer.mxfp4_multiquery_merge",
            facts_override={"multiquery_merge_splits": 999},
        )

    def _observe_real_run(state) -> tuple[str, ...]:
        dispatched: list[str] = []

        def _spy(compiled, _args):
            for prog in getattr(compiled, "__b12x_programs__", ()):
                dispatched.append(prog.name)

        binding = dsa_mxfp4_prep.FusedMXFP4Binding(
            state=state,
            runtime=None,
            rows=state.caps.max_q_rows,
            args=(None,) * 15,
            merge_args=(),
            sort_tensors=None,
            output_indices=None,
            owners=(),
        )
        with monkeypatch.context() as mp:
            mp.setattr(torch.cuda, "device", lambda _dev: nullcontext())
            mp.setattr(dsa_mxfp4_prep, "current_cuda_stream", lambda: None)
            mp.setattr(dsa_mxfp4_prep, "run_compiled", _spy)
            state.run(binding)
        return tuple(dispatched)

    cases = (
        (
            "fused_dense",
            _build_state(
                ctas_per_group=1,
                ctas_per_row=1,
                fused_name="attention.indexer.fused_indexer",
            ),
            ("attention.indexer.fused_indexer",),
        ),
        (
            "fused_dense",
            _build_state(
                ctas_per_group=4,
                ctas_per_row=4,
                reset_name="attention.indexer.mxfp4_state_reset",
                fused_name="attention.indexer.fused_indexer",
            ),
            (
                "attention.indexer.mxfp4_state_reset",
                "attention.indexer.fused_indexer",
            ),
        ),
        (
            "fused_candidates",
            _build_state(
                ctas_per_group=1,
                ctas_per_row=1,
                fused_name="attention.indexer.fused_indexer",
            ),
            ("attention.indexer.fused_indexer",),
        ),
        (
            "fused_candidates",
            _build_state(
                ctas_per_group=4,
                ctas_per_row=4,
                reset_name="attention.indexer.mxfp4_state_reset",
                fused_name="attention.indexer.fused_indexer",
            ),
            (
                "attention.indexer.mxfp4_state_reset",
                "attention.indexer.fused_indexer",
            ),
        ),
        (
            "multiquery_dense",
            _build_state(
                mq_dense=(4, 1),
                local_name="attention.indexer.mxfp4_multiquery_local",
            ),
            ("attention.indexer.mxfp4_multiquery_local",),
        ),
        (
            "multiquery_dense",
            _build_state(
                mq_dense=(4, 2),
                local_name="attention.indexer.mxfp4_multiquery_local",
                merge_name="attention.indexer.mxfp4_multiquery_merge",
            ),
            (
                "attention.indexer.mxfp4_multiquery_local",
                "attention.indexer.mxfp4_multiquery_merge",
            ),
        ),
        (
            "hierarchical_single",
            _build_state(
                hierarchical=True,
                ctas_per_row=1,
                local_name="attention.indexer.mxfp4_hierarchical_local",
            ),
            ("attention.indexer.mxfp4_hierarchical_local",),
        ),
        (
            "hierarchical_single",
            _build_state(
                hierarchical=True,
                ctas_per_row=4,
                local_name="attention.indexer.mxfp4_hierarchical_local",
                merge_name="attention.indexer.mxfp4_hierarchical_merge",
            ),
            (
                "attention.indexer.mxfp4_hierarchical_local",
                "attention.indexer.mxfp4_hierarchical_merge",
            ),
        ),
        (
            "multiquery_hierarchical",
            _build_state(
                hierarchical=True,
                mq_hier=(4, 1, 1),
                local_name="attention.indexer.mxfp4_mq_hier_local",
                merge_name="attention.indexer.mxfp4_mq_hier_merge_expand",
            ),
            (
                "attention.indexer.mxfp4_mq_hier_local",
                "attention.indexer.mxfp4_mq_hier_merge_expand",
            ),
        ),
    )

    for route, state, expected in cases:
        assert _expected_mxfp4_route_programs(route, state) == expected
        assert _observe_real_run(state) == expected

    with pytest.raises(AssertionError, match="disagrees with ctas=2"):
        _expected_mxfp4_route_programs(
            "multiquery_dense",
            _build_state(
                mq_dense=(4, 2),
                local_name="attention.indexer.mxfp4_multiquery_local",
            ),
        )
    with pytest.raises(AssertionError, match="disagrees with ctas_per_group=4"):
        _expected_mxfp4_route_programs(
            "fused_dense",
            _build_state(
                ctas_per_group=4,
                ctas_per_row=4,
                fused_name="attention.indexer.fused_indexer",
            ),
        )
    with pytest.raises(AssertionError, match="disagrees with ctas_per_row=4"):
        _expected_mxfp4_route_programs(
            "hierarchical_single",
            _build_state(
                hierarchical=True,
                ctas_per_row=4,
                local_name="attention.indexer.mxfp4_hierarchical_local",
            ),
        )


def test_mxfp4_cta_planner_selects_multi_cta_under_high_sm_budget() -> None:
    """CPU CI-visible check for default_ctas / multiquery_ctas multi-CTA scaling and shared_pages."""
    from b12x.attention.dsa_indexer._mxfp4_tuning import (
        default_ctas,
        multiquery_ctas,
        multiquery_q_tile,
    )

    # High-SM (SM120 RTX 5090 / RTX PRO 6000) shapes with width > 512 must split across CTAs.
    for sms in (128, 170, 188):
        for rows in (1, 4):
            ctas = default_ctas(rows, 1536, sms)
            assert ctas > 1, (
                f"expected multi-CTA default_ctas for rows={rows}, sms={sms}, got {ctas}"
            )
        # Narrow width <= 512 or saturated SM budget keeps single-CTA execution.
        assert default_ctas(4, 256, sms) == 1
        assert default_ctas(sms, 1536, sms) == 1

        # Multi-query dense and hierarchical plans scale across SMs for wide caches.
        q_tile = multiquery_q_tile(16, 32, width=1536, sms=sms)
        mq_ctas = multiquery_ctas(16, 1536, sms, q_tile)
        groups = (16 + q_tile - 1) // q_tile
        if sms >= 2 * groups:
            assert mq_ctas > 1, (
                f"expected multi-CTA multiquery_ctas (sms={sms}, "
                f"q_tile={q_tile}), got {mq_ctas}"
            )
        assert multiquery_ctas(16, 256, sms, q_tile) == 1

        h_q_tile = multiquery_q_tile(
            16,
            32,
            width=2048,
            hierarchical=True,
            sms=sms,
        )
        h_ctas = multiquery_ctas(16, 2048, sms, h_q_tile, hierarchical=True)
        assert h_q_tile >= 1 and h_ctas >= 1
        assert multiquery_ctas(16, 256, sms, h_q_tile, hierarchical=True) == 1


@torch.no_grad()
def test_dsv41_interleaved_slab_mxfp4_dsa_all_routes_cudagraph(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """All 5 MXFP4 DSA routes match contiguous pools 0-ULP on [32, 113_920] inside CUDAGraph."""
    device = _require_device()
    torch.manual_seed(29)
    num_pages = 32
    slab = torch.zeros((num_pages, _DSV41_SLAB_BYTES), dtype=torch.uint8, device=device)
    planes = _slice_dsv41_slab(slab)

    # Routes covering every MXFP4 execution family:
    #   1) DSAFusedIndexerKernel dense (L8, ps=64, rows=4)
    #   2) DSAFusedIndexerKernel candidates (L8, ps=64, rows=4, max_candidates=2048)
    #   3) MultiQueryFusedMXFP4 dense (L8, ps=64, rows=16)
    #   4) HierarchicalFusedMXFP4 (L20, ps=128, rows=1, candidate_topk_blocks=2048)
    #   5) MultiQueryHierarchicalMXFP4 (L20, ps=128, rows=16, candidate_topk_blocks=2048)
    route_specs = (
        ("fused_dense", "l8_index", 64, 4, 24, 0, 0, False),
        ("fused_candidates", "l8_index", 64, 4, 24, 2048, 0, True),
        ("multiquery_dense", "l8_index", 64, 16, 24, 0, 0, False),
        ("hierarchical_single", "l20_index", 128, 1, 20, 0, 2048, False),
        ("multiquery_hierarchical", "l20_index", 128, 16, 20, 0, 2048, False),
    )

    with PreparationSession(
        device=device, autotune=False, compile_workers=2
    ) as session:
        plans = []
        for (
            name,
            _plane,
            ps,
            rows,
            pt_w,
            max_cand,
            cand_blocks,
            _expected_cand,
        ) in route_specs:
            caps = dsa_indexer.Caps(
                device=device,
                num_q_heads=32,
                max_q_rows=rows,
                max_page_table_width=pt_w,
                topk=512,
                page_size=ps,
                cache_format="mxfp4",
                max_candidates=max_cand,
                candidate_topk_blocks=cand_blocks,
            )
            plans.append((name, dsa_indexer.plan(caps)))
        session.prepare(
            tuple(
                p.request(name=f"slab_{n}", prepare_call=_noop_prepare_call)
                for n, p in plans
            )
        )

        # Populate L8 (ps=64) and L20 (ps=128) index planes and contiguous copies.
        contig_pools: dict[str, torch.Tensor] = {}
        for plane_name, ps, plan_idx in (("l8_index", 64, 0), ("l20_index", 128, 3)):
            n_tok = num_pages * ps
            keys = torch.randn((n_tok, 128), dtype=torch.bfloat16, device=device)
            slots = torch.arange(n_tok, dtype=torch.int64, device=device)
            contig = torch.zeros((num_pages, ps * 68), dtype=torch.uint8, device=device)
            dsa_indexer.quantize_write_index_k_mxfp4(
                plans[plan_idx][1],
                keys,
                index_k_cache=planes[plane_name],
                slot_mapping=slots,
            )
            dsa_indexer.quantize_write_index_k_mxfp4(
                plans[plan_idx][1], keys, index_k_cache=contig, slot_mapping=slots
            )
            contig_pools[plane_name] = contig

        seen_route_signatures: set[tuple[tuple[str, ...], bool, bool, bool]] = set()
        real_run_compiled = dsa_mxfp4_prep.run_compiled

        for (
            name,
            plane_name,
            ps,
            rows,
            pt_w,
            max_cand,
            cand_blocks,
            expected_cand,
        ), (_, plan) in zip(route_specs, plans, strict=True):
            q_bf16 = torch.randn((rows, 32, 128), dtype=torch.bfloat16, device=device)
            q_mxfp4 = torch.empty((rows, 32, 64), dtype=torch.uint8, device=device)
            q_scales = torch.empty((rows, 32, 4), dtype=torch.uint8, device=device)
            dsa_indexer.quantize_q_mxfp4(
                plan, q_bf16, q_mxfp4=q_mxfp4, q_scales=q_scales
            )
            weights = torch.randn((rows, 32), dtype=torch.bfloat16, device=device)
            # Non-monotonic page table spanning high & low pages of the 32-page slab.
            perm = torch.randperm(num_pages, dtype=torch.int32, device=device)[:pt_w]
            page_table = perm.unsqueeze(0).expand(rows, -1).contiguous()
            width = pt_w * ps
            cache_lengths = torch.full(
                (rows,), width - 17, dtype=torch.int32, device=device
            )
            active_width = torch.tensor([width], dtype=torch.int32, device=device)

            extra: dict[str, torch.Tensor | None] = {}
            if max_cand:
                extra["candidate_indices"] = (
                    torch.arange(max_cand, dtype=torch.int32, device=device)
                    .unsqueeze(0)
                    .expand(rows, -1)
                    .contiguous()
                )
                extra["candidate_lengths"] = torch.full(
                    (rows,), min(max_cand, width - 17), dtype=torch.int32, device=device
                )
            if cand_blocks:
                extra["candidate_output"] = torch.empty(
                    (rows, cand_blocks * 8), dtype=torch.int32, device=device
                )
                extra["candidate_output_lengths"] = torch.empty(
                    (rows,), dtype=torch.int32, device=device
                )

            (spec,) = dsa_indexer.scratch_specs(plan, device=device)
            scratch_slab = torch.empty(spec.shape, dtype=spec.dtype, device=device)
            scratch_ref = torch.empty(spec.shape, dtype=spec.dtype, device=device)
            out_idx_slab = torch.empty((rows, 512), dtype=torch.int32, device=device)
            out_scr_slab = torch.empty((rows, 512), dtype=torch.float32, device=device)
            out_idx_ref = torch.empty_like(out_idx_slab)
            out_scr_ref = torch.empty_like(out_scr_slab)

            extra_ref = {
                k: v.clone() if isinstance(v, torch.Tensor) else v
                for k, v in extra.items()
            }

            binding_slab = dsa_indexer.bind(
                plan,
                scratch=scratch_slab,
                q_mxfp4=q_mxfp4,
                q_scales=q_scales,
                query_weights=weights,
                index_k_cache=planes[plane_name],
                page_table=page_table,
                cache_lengths=cache_lengths,
                active_width=active_width,
                output_indices=out_idx_slab,
                output_scores=out_scr_slab,
                **extra,
            )
            binding_ref = dsa_indexer.bind(
                plan,
                scratch=scratch_ref,
                q_mxfp4=q_mxfp4,
                q_scales=q_scales,
                query_weights=weights,
                index_k_cache=contig_pools[plane_name],
                page_table=page_table,
                cache_lengths=cache_lengths,
                active_width=active_width,
                output_indices=out_idx_ref,
                output_scores=out_scr_ref,
                **extra_ref,
            )

            # Observe the concrete compiled kernel family executed on the eager warmup
            # call so future selector changes cannot silently collapse the 5 routes.
            state = binding_slab.runtime.state
            dispatched: list[str] = []

            def _spy_run_compiled(
                compiled, args, _real=real_run_compiled, _log=dispatched
            ):
                programs = getattr(compiled, "__b12x_programs__", ())
                for prog in programs:
                    _log.append(prog.name)
                return _real(compiled, args)

            with monkeypatch.context() as mp:
                mp.setattr(dsa_mxfp4_prep, "run_compiled", _spy_run_compiled)
                dsa_indexer.run(binding_slab)
            _assert_mxfp4_route_cta_selection(
                name,
                state,
                rows=rows,
                width=max_cand or width,
            )
            expected_progs = _expected_mxfp4_route_programs(name, state)
            observed_progs = tuple(dispatched)
            assert observed_progs == expected_progs, (
                f"{name}: expected {expected_progs!r} to execute, observed {observed_progs!r}"
            )
            has_cand = bool(state.programs.facts["constructor"]["candidates"])
            assert has_cand is expected_cand, (
                f"{name}: expected candidates={expected_cand}, got {has_cand}"
            )
            sig = (
                observed_progs,
                has_cand,
                state.multiquery_dense is not None,
                state.multiquery_hierarchical is not None,
            )
            seen_route_signatures.add(sig)

            # Capture and replay interleaved slab execution inside CUDAGraph.
            torch.cuda.synchronize(device)
            out_idx_slab.fill_(-1)
            out_scr_slab.zero_()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                dsa_indexer.run(binding_slab)
            graph.replay()
            dsa_indexer.run(binding_ref)
            torch.cuda.synchronize(device)

            if cand_blocks:
                assert torch.equal(
                    extra["candidate_output_lengths"],
                    extra_ref["candidate_output_lengths"],
                ), f"{name}: candidate_output_lengths mismatch"
            _assert_mxfp4_topk_parity(
                out_idx_slab, out_scr_slab, out_idx_ref, out_scr_ref
            )

        assert len(seen_route_signatures) == len(route_specs)


@torch.no_grad()
def test_dsv41_interleaved_slab_compressed_mla_decode_extend_and_fused_wo() -> None:
    """DSV4.1 compressed MLA decode, extend, and fused MXFP8 WO match contiguous 0-ULP on slabs."""
    device = _require_device()
    torch.manual_seed(41)

    small_pages = 4
    large_pages = 32
    swa_slab = torch.zeros(
        (large_pages, _DSV41_SWA_SLAB_BYTES), dtype=torch.uint8, device=device
    )
    idx_slab = torch.zeros(
        (large_pages, _DSV41_SLAB_BYTES), dtype=torch.uint8, device=device
    )
    swa_interleaved = swa_slab[:, _DSV41_SWA_PAGE_BYTES:]
    l20_interleaved = idx_slab[:, 68_352 : 68_352 + 36_864]
    swa_contig = torch.zeros(
        (large_pages, _DSV41_SWA_PAGE_BYTES), dtype=torch.uint8, device=device
    )
    l20_contig = torch.zeros((large_pages, 36_864), dtype=torch.uint8, device=device)

    n_tok = large_pages * 128
    swa_kv = torch.randn((n_tok, 512), dtype=torch.bfloat16, device=device)
    l20_kv = torch.randn((n_tok, 512), dtype=torch.bfloat16, device=device)
    slots = torch.arange(n_tok, dtype=torch.int64, device=device)

    # Prepare on a small 4-page slab, then bind and execute on the grown 32-page slab.
    swa_small = swa_interleaved[:small_pages]
    l20_small = l20_interleaved[:small_pages]
    heads = 32
    rows = 4
    swa_w = 512
    idx_w = 512

    q = torch.randn((rows, heads, 512), dtype=torch.bfloat16, device=device)
    # Spread indices across pages 0..31 to verify stride multiplication on grown pool.
    swa_indices = (
        torch.randint(0, large_pages, (rows, swa_w), dtype=torch.int32, device=device)
        * 128
        + torch.randint(0, 128, (rows, swa_w), dtype=torch.int32, device=device)
    ).contiguous()
    swa_lengths = torch.full((rows,), swa_w - 7, dtype=torch.int32, device=device)
    idx_page_table = (
        torch.randperm(large_pages, dtype=torch.int32, device=device)[:8]
        .unsqueeze(0)
        .expand(rows, -1)
        .contiguous()
    )
    idx_logical = (
        torch.randint(0, 8 * 128, (rows, idx_w), dtype=torch.int32, device=device)
    ).contiguous()
    idx_lengths = torch.full((rows,), idx_w - 13, dtype=torch.int32, device=device)

    with PreparationSession(
        device=device, autotune=False, compile_workers=2
    ) as session:
        swa_wp = compressed_sparse_mla.plan_cache_writer(
            compressed_sparse_mla.CacheWriterQuery(
                max_rows=n_tok,
                page_size=128,
                cache_kind="swa",
                cache_format="deepseek_v41",
            ),
            device=device,
        )
        idx_wp = compressed_sparse_mla.plan_cache_writer(
            compressed_sparse_mla.CacheWriterQuery(
                max_rows=n_tok,
                page_size=128,
                cache_kind="indexed",
                cache_format="deepseek_v41",
            ),
            device=device,
        )
        session.prepare(
            (
                swa_wp.request(name="mla_swa_wp", prepare_call=_noop_prepare_call),
                idx_wp.request(name="mla_idx_wp", prepare_call=_noop_prepare_call),
            )
        )
        compressed_sparse_mla.write_cache(swa_kv, swa_interleaved, slots, plan=swa_wp)
        compressed_sparse_mla.write_cache(swa_kv, swa_contig, slots, plan=swa_wp)
        compressed_sparse_mla.write_cache(l20_kv, l20_interleaved, slots, plan=idx_wp)
        compressed_sparse_mla.write_cache(l20_kv, l20_contig, slots, plan=idx_wp)

        for mode in ("decode", "extend"):
            for compute_mode in ("fp8", "bf16"):
                caps = compressed_sparse_mla.Caps(
                    device=device,
                    num_q_heads=heads,
                    max_q_rows=rows,
                    max_width=swa_w + idx_w,
                    swa_width=swa_w,
                    indexed_width=idx_w,
                    swa_page_size=128,
                    indexed_page_size=128,
                    cache_format="deepseek_v41",
                    mode=mode,
                    max_chunks_per_row=4,
                    use_cuda_graph=True,
                    compute_mode="auto" if compute_mode == "fp8" else "bf16",
                )
                out_slab = torch.empty_like(q)
                out_ref = torch.empty_like(q)
                invocation = compressed_sparse_mla.invocation_from_tensors(
                    q=q,
                    swa_k_cache=swa_small,
                    indexed_k_cache=l20_small,
                    out=out_slab,
                    return_lse=True,
                    lse_scale="natural",
                )
                plan = compressed_sparse_mla.plan(caps, invocation=invocation)
                if compute_mode == "fp8":
                    execution = replace(
                        MLA_TUNING.configure(
                            plan.query, device=session.device.identity
                        ).default,
                        v41_compute_mode="fp8",
                        v41_heads_per_block=16,
                    )
                    plan = compressed_sparse_mla.plan(
                        caps, invocation=invocation, override=execution
                    )
                session.prepare(
                    (
                        plan.request(
                            name=f"mla_{mode}_{compute_mode}",
                            prepare_call=_noop_prepare_call,
                        ),
                    )
                )

                (spec,) = plan.scratch_specs()
                scratch = torch.empty(spec.shape, dtype=spec.dtype, device=device)
                binding = compressed_sparse_mla.bind(
                    plan,
                    scratch=scratch,
                    q=q,
                    swa_indices=swa_indices,
                    swa_lengths=swa_lengths,
                    indexed_indices=idx_logical,
                    indexed_lengths=idx_lengths,
                    indexed_page_table=idx_page_table,
                )

                # Replay interleaved slab path inside CUDAGraph.
                _, lse_slab = compressed_sparse_mla.run(
                    binding=binding,
                    swa_k_cache=swa_interleaved,
                    indexed_k_cache=l20_interleaved,
                    sm_scale=_SM_SCALE,
                    out=out_slab,
                    return_lse=True,
                    lse_scale="natural",
                )
                torch.cuda.synchronize(device)
                out_slab.zero_()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    _, lse_slab = compressed_sparse_mla.run(
                        binding=binding,
                        swa_k_cache=swa_interleaved,
                        indexed_k_cache=l20_interleaved,
                        sm_scale=_SM_SCALE,
                        out=out_slab,
                        return_lse=True,
                        lse_scale="natural",
                    )
                graph.replay()
                lse_slab_copy = lse_slab.clone()

                _, lse_ref = compressed_sparse_mla.run(
                    binding=binding,
                    swa_k_cache=swa_contig,
                    indexed_k_cache=l20_contig,
                    sm_scale=_SM_SCALE,
                    out=out_ref,
                    return_lse=True,
                    lse_scale="natural",
                )
                torch.cuda.synchronize(device)

                assert torch.equal(out_slab, out_ref), (
                    f"{mode}/{compute_mode} out mismatch"
                )
                assert torch.equal(lse_slab_copy, lse_ref), (
                    f"{mode}/{compute_mode} lse mismatch"
                )

                # Overlapping indexed_k_cache stride must fail closed in both decode & extend.
                bad_indexed = torch.as_strided(
                    l20_contig.reshape(-1),
                    size=(large_pages, 36_864),
                    stride=(1024, 1),
                )
                with pytest.raises(
                    ValueError, match="page stride|smaller than page payload"
                ):
                    compressed_sparse_mla.run(
                        binding=binding,
                        swa_k_cache=swa_interleaved,
                        indexed_k_cache=bad_indexed,
                        sm_scale=_SM_SCALE,
                        out=out_slab,
                        return_lse=True,
                        lse_scale="natural",
                    )

    # Fused MLA -> MXFP8 WO epilogue on interleaved SWA + L20 slab inside CUDAGraph.
    traits = replace(
        make_unified_traits(
            ModelType.DSV41,
            ComputeMode.BF16,
            ScaleFormat.NVFP4_E4M3,
            fp8_rope=False,
        ),
        fp8_internal=False,
    )
    hpg = 16
    groups = heads // hpg
    gw = hpg * 512
    positions = torch.arange(rows, dtype=torch.int64, device=device)
    cos_sin = torch.randn((rows, 64), dtype=torch.float32, device=device)
    idx_phys = (
        idx_page_table.gather(1, (idx_logical // 128).to(torch.int64)) * 128
        + (idx_logical % 128)
    ).to(torch.int32)

    xq_slab = empty_mxfp8_rows_for_dense_gemm(
        rows, gw, num_groups=groups, device=device
    )
    xq_ref = empty_mxfp8_rows_for_dense_gemm(rows, gw, num_groups=groups, device=device)
    lse_slab = torch.empty((rows, heads), dtype=torch.float32, device=device)
    lse_ref = torch.empty((rows, heads), dtype=torch.float32, device=device)

    prefill_dispatch.run_unified_prefill(
        q=q,
        kv_cache=swa_interleaved,
        topk_indices=swa_indices,
        sm_scale=_SM_SCALE,
        page_block_size=128,
        topk_length=swa_lengths,
        lse_out=lse_slab,
        extra_kv_cache=l20_interleaved,
        extra_indices=idx_phys,
        extra_topk_length=idx_lengths,
        extra_page_block_size=128,
        traits_override=traits,
        mg_enabled=True,
        mxfp8_wo_out=xq_slab,
        positions=positions,
        cos_sin_cache=cos_sin,
        mxfp8_heads_per_group=hpg,
    )
    torch.cuda.synchronize(device)
    xq_slab.values.zero_()
    lse_slab.zero_()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        prefill_dispatch.run_unified_prefill(
            q=q,
            kv_cache=swa_interleaved,
            topk_indices=swa_indices,
            sm_scale=_SM_SCALE,
            page_block_size=128,
            topk_length=swa_lengths,
            lse_out=lse_slab,
            extra_kv_cache=l20_interleaved,
            extra_indices=idx_phys,
            extra_topk_length=idx_lengths,
            extra_page_block_size=128,
            traits_override=traits,
            mg_enabled=True,
            mxfp8_wo_out=xq_slab,
            positions=positions,
            cos_sin_cache=cos_sin,
            mxfp8_heads_per_group=hpg,
        )
    graph.replay()

    prefill_dispatch.run_unified_prefill(
        q=q,
        kv_cache=swa_contig,
        topk_indices=swa_indices,
        sm_scale=_SM_SCALE,
        page_block_size=128,
        topk_length=swa_lengths,
        lse_out=lse_ref,
        extra_kv_cache=l20_contig,
        extra_indices=idx_phys,
        extra_topk_length=idx_lengths,
        extra_page_block_size=128,
        traits_override=traits,
        mg_enabled=True,
        mxfp8_wo_out=xq_ref,
        positions=positions,
        cos_sin_cache=cos_sin,
        mxfp8_heads_per_group=hpg,
    )
    torch.cuda.synchronize(device)

    assert torch.equal(
        xq_slab.values.view(torch.uint8), xq_ref.values.view(torch.uint8)
    )
    assert torch.equal(
        xq_slab.scale_rows.view(torch.uint8), xq_ref.scale_rows.view(torch.uint8)
    )
    assert torch.equal(
        xq_slab.scale_mma.view(torch.uint8), xq_ref.scale_mma.view(torch.uint8)
    )
    assert torch.equal(lse_slab.view(torch.uint32), lse_ref.view(torch.uint32))

    # Direct prefill_mg call with overlapping DSV4.1 extra_kv_cache must fail closed.
    bad_extra = torch.as_strided(
        l20_contig.reshape(-1), size=(large_pages, 36_864), stride=(1024, 1)
    )
    with pytest.raises(ValueError, match="smaller than page payload"):
        prefill_dispatch.run_unified_prefill(
            q=q,
            kv_cache=swa_interleaved,
            topk_indices=swa_indices,
            sm_scale=_SM_SCALE,
            page_block_size=128,
            topk_length=swa_lengths,
            lse_out=lse_slab,
            extra_kv_cache=bad_extra,
            extra_indices=idx_phys,
            extra_topk_length=idx_lengths,
            extra_page_block_size=128,
            traits_override=traits,
            mg_enabled=True,
            mxfp8_wo_out=xq_slab,
            positions=positions,
            cos_sin_cache=cos_sin,
            mxfp8_heads_per_group=hpg,
        )


@torch.no_grad()
def test_fp8_dsa_interleaved_slab_parity_and_mismatched_stride_rejected() -> None:
    """Prepared FP8 DSA matches contiguous 0-ULP on interleaved slabs and rejects wrong strides."""
    device = _require_device()
    torch.manual_seed(53)
    rows, heads, pages, topk = 4, 32, 16, 512

    q_fp8 = torch.randn((rows, heads, 128), device=device).to(torch.float8_e4m3fn)
    weights = torch.randn((rows, heads), dtype=torch.float32, device=device)
    cache_contig = pack_index_k_cache_reference(
        torch.randn((pages * 64, 128), device=device)
    )
    slab = torch.zeros((pages, _DSV41_SLAB_BYTES), dtype=torch.uint8, device=device)
    cache_slab = slab[:, 256 : 256 + _FP8_INDEX_PAGE_BYTES]
    cache_slab.copy_(cache_contig)

    page_table = (
        torch.randperm(pages, dtype=torch.int32, device=device)
        .unsqueeze(0)
        .expand(rows, -1)
        .contiguous()
    )
    lengths = torch.full((rows,), pages * 64 - 11, dtype=torch.int32, device=device)
    active_width = torch.tensor([pages * 64], dtype=torch.int32, device=device)
    out_idx_slab = torch.empty((rows, topk), dtype=torch.int32, device=device)
    out_scr_slab = torch.empty((rows, topk), dtype=torch.float32, device=device)
    out_idx_ref = torch.empty_like(out_idx_slab)
    out_scr_ref = torch.empty_like(out_scr_slab)

    caps = dsa_indexer.Caps(
        device=device,
        num_q_heads=heads,
        max_q_rows=rows,
        max_page_table_width=pages,
        topk=topk,
        mode="decode",
    )
    # Prepare on a 4-page interleaved view, then bind on the 16-page interleaved view.
    base_inputs = dict(
        q_fp8=q_fp8,
        query_weights=weights,
        page_table=page_table,
        cache_lengths=lengths,
        active_width=active_width,
        output_indices=out_idx_slab,
        output_scores=out_scr_slab,
    )
    plan_slab = dsa_indexer.plan(
        caps,
        invocation=dsa_indexer.invocation_from_tensors(
            caps, **base_inputs, index_k_cache=cache_slab[:4]
        ),
    )
    plan_ref = dsa_indexer.plan(
        caps,
        invocation=dsa_indexer.invocation_from_tensors(
            caps,
            **{
                **base_inputs,
                "output_indices": out_idx_ref,
                "output_scores": out_scr_ref,
            },
            index_k_cache=cache_contig[:4],
        ),
    )

    with PreparationSession(
        device=device, autotune=False, compile_workers=2
    ) as session:

        def _prep_call(plan_obj, cache_tensor, out_i, out_s):
            def _prepare(state):
                (spec,) = state.layout.scratch_specs()
                scratch = torch.empty(spec.shape, dtype=spec.dtype, device=device)
                runtime = state.bind(
                    scratch=scratch,
                    real_page_table=page_table,
                    cache_seqlens_int32=lengths,
                    active_width=active_width,
                    expected_num_q_heads=heads,
                    shared_page_table=False,
                    output_physical_slots=False,
                )
                return PreparedCall(
                    run=lambda: state.run(
                        runtime,
                        q_fp8=q_fp8,
                        query_weights=weights,
                        index_k_cache=cache_tensor,
                        output_indices=out_i,
                        output_scores=out_s,
                    ),
                    owners=(scratch, runtime),
                )

            return _prepare

        session.prepare(
            (
                plan_slab.request(
                    name="fp8_slab",
                    prepare_call=_prep_call(
                        plan_slab, cache_slab, out_idx_slab, out_scr_slab
                    ),
                ),
                plan_ref.request(
                    name="fp8_ref",
                    prepare_call=_prep_call(
                        plan_ref, cache_contig, out_idx_ref, out_scr_ref
                    ),
                ),
            )
        )

        (spec_s,) = dsa_indexer.scratch_specs(plan_slab, device=device)
        scratch_s = torch.empty(spec_s.shape, dtype=spec_s.dtype, device=device)
        (spec_r,) = dsa_indexer.scratch_specs(plan_ref, device=device)
        scratch_r = torch.empty(spec_r.shape, dtype=spec_r.dtype, device=device)

        # Binding a mismatched contiguous stride into the interleaved plan must fail closed.
        with pytest.raises(
            ValueError, match="do not match prepared FP8 DSA plan strides"
        ):
            dsa_indexer.bind(
                plan_slab, scratch=scratch_s, **base_inputs, index_k_cache=cache_contig
            )

        bind_slab = dsa_indexer.bind(
            plan_slab, scratch=scratch_s, **base_inputs, index_k_cache=cache_slab
        )
        bind_ref = dsa_indexer.bind(
            plan_ref,
            scratch=scratch_r,
            **{
                **base_inputs,
                "output_indices": out_idx_ref,
                "output_scores": out_scr_ref,
            },
            index_k_cache=cache_contig,
        )

        dsa_indexer.run(bind_slab)
        dsa_indexer.run(bind_ref)
        torch.cuda.synchronize(device)

        slab_sorted, _ = torch.sort(out_scr_slab, dim=-1, descending=True)
        ref_sorted, _ = torch.sort(out_scr_ref, dim=-1, descending=True)
        assert torch.equal(slab_sorted, ref_sorted)


def test_traits_module_excludes_compressed_reference_from_source_closure() -> None:
    """traits.py stays pure-Python and has no torch or compressed_reference imports."""
    import ast
    from pathlib import Path

    import b12x

    traits_path = (
        Path(b12x.__file__).resolve().parent
        / "attention"
        / "_shared"
        / "mla"
        / "traits.py"
    )
    tree = ast.parse(traits_path.read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module)
    assert not any("compressed_reference" in mod for mod in imported)
    assert not any(mod == "torch" or mod.startswith("torch.") for mod in imported)

    # Every MLA kernel module and cache_layout.py must exclude compressed_reference.py
    # from SourceDependencies.closure() and must not import kv_cache.py directly.
    from b12x._lib.source_dependencies import SourceDependencies

    b12x_root = Path(b12x.__file__).resolve().parent
    mla_root = b12x_root / "attention" / "_shared" / "mla"
    for mod_name in (
        "cache_layout",
        "bitmask_verify",
        "kernel",
        "prefill",
        "prefill_mg",
        "h24_decode",
        "h24_prefill",
    ):
        mod_path = mla_root / f"{mod_name}.py"
        mod_tree = ast.parse(mod_path.read_text(encoding="utf-8"))
        direct_imports = set()
        for node in ast.walk(mod_tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    direct_imports.add(alias.name)
            elif isinstance(node, ast.ImportFrom) and node.module:
                direct_imports.add(node.module)
        assert not any("kv_cache" in m for m in direct_imports), (
            f"{mod_name}.py directly imports kv_cache: {direct_imports}"
        )
        assert not any("compressed_reference" in m for m in direct_imports), (
            f"{mod_name}.py directly imports compressed_reference: {direct_imports}"
        )
        closure_paths = {
            p.name
            for _, p in SourceDependencies(b12x_root).closure(
                f"b12x.attention._shared.mla.{mod_name}",
                mod_path,
            )
        }
        assert "compressed_reference.py" not in closure_paths, (
            f"{mod_name}.py closure unexpectedly pulls in compressed_reference.py"
        )


def test_cache_block_stride_bytes_16b_alignment_and_kwarg_consistency() -> None:
    """cache_block_stride_bytes enforces 16B stride/base alignment, FakeTensor safety, and kwarg checks."""
    from b12x.attention._shared.mla.cache_layout import cache_block_stride_bytes
    from b12x.attention._shared.mla.traits import ModelType

    # 8-byte-aligned strided pitch (stride0 % 16 == 8) fails closed for DSV4.1 and DSV4.
    raw_swa = torch.zeros((4, 128 * 528 + 8), dtype=torch.uint8)
    bad_pitch_swa = raw_swa[:, : 128 * 528]
    with pytest.raises(ValueError, match="16-byte aligned"):
        cache_block_stride_bytes(
            bad_pitch_swa,
            page_size=128,
            model_type=int(ModelType.DSV41),
            cache_kind="swa",
        )

    # 8-byte-aligned base storage_offset fails closed on both real and meta tensors.
    raw_off = torch.zeros((4, 128 * 528 + 32), dtype=torch.uint8)
    bad_off = raw_off[:, 8 : 8 + 128 * 528]
    with pytest.raises(ValueError, match="16-byte aligned"):
        cache_block_stride_bytes(
            bad_off,
            page_size=128,
            model_type=int(ModelType.DSV41),
            cache_kind="swa",
        )

    meta_slab = torch.empty((4, 128 * 528 + 32), dtype=torch.uint8, device="meta")
    assert (
        cache_block_stride_bytes(
            meta_slab[:, 16 : 16 + 128 * 528],
            page_size=128,
            model_type=int(ModelType.DSV41),
            cache_kind="swa",
        )
        == 128 * 528 + 32
    )
    with pytest.raises(ValueError, match="16-byte aligned"):
        cache_block_stride_bytes(
            meta_slab[:, 8 : 8 + 128 * 528],
            page_size=128,
            model_type=int(ModelType.DSV41),
            cache_kind="swa",
        )

    # Conflicting is_glm/model_type and record_bytes/cache_kind kwargs fail closed.
    ok_swa = torch.zeros((2, 128 * 528), dtype=torch.uint8)
    with pytest.raises(ValueError, match="conflicting is_glm"):
        cache_block_stride_bytes(
            ok_swa,
            page_size=128,
            model_type=int(ModelType.DSV41),
            is_glm=True,
            cache_kind="swa",
        )
    with pytest.raises(ValueError, match="conflicting record_bytes"):
        cache_block_stride_bytes(
            ok_swa,
            page_size=128,
            model_type=int(ModelType.DSV41),
            record_bytes=288,
            cache_kind="swa",
        )


def test_fp8_dsa_plan_rejects_sub16b_alignment_on_packed_contiguous() -> None:
    """dsa_indexer.plan() rejects sub-16B alignment and non-16B stride up front matching bind()."""
    from b12x.attention import dsa_indexer

    caps = dsa_indexer.Caps(
        device=torch.device("cpu"),
        mode="prefill",
        num_q_heads=32,
        max_q_rows=16,
        max_page_table_width=4,
        topk=32,
        page_size=64,
        cache_format="fp8",
        route="packed_contiguous",
    )
    q_fp8 = torch.zeros((16, 32, 128), dtype=torch.float8_e4m3fn)
    weights = torch.zeros((16, 32), dtype=torch.float32)
    page_table = torch.zeros((1, 4), dtype=torch.int32)
    cache_lengths = torch.full((16,), 64, dtype=torch.int32)
    out_indices = torch.zeros((16, 32), dtype=torch.int32)
    out_scores = torch.zeros((16, 32), dtype=torch.float32)

    # Sub-16B alignment (offset=8 -> alignment=8) fails at plan() time.
    raw_align = torch.zeros((4, _FP8_INDEX_PAGE_BYTES + 32), dtype=torch.uint8)
    bad_align = raw_align[:, 8 : 8 + _FP8_INDEX_PAGE_BYTES]
    inv_bad_align = dsa_indexer.invocation_from_tensors(
        caps,
        q_fp8=q_fp8,
        query_weights=weights,
        index_k_cache=bad_align,
        page_table=page_table,
        cache_lengths=cache_lengths,
        output_indices=out_indices,
        output_scores=out_scores,
    )
    with pytest.raises(ValueError, match="16-byte alignment"):
        dsa_indexer.plan(caps, invocation=inv_bad_align)

    # Non-16B stride(0) fails at plan() time.
    raw_stride = torch.zeros((4, _FP8_INDEX_PAGE_BYTES + 8), dtype=torch.uint8)
    bad_stride = raw_stride[:, :_FP8_INDEX_PAGE_BYTES]
    inv_bad_stride = dsa_indexer.invocation_from_tensors(
        caps,
        q_fp8=q_fp8,
        query_weights=weights,
        index_k_cache=bad_stride,
        page_table=page_table,
        cache_lengths=cache_lengths,
        output_indices=out_indices,
        output_scores=out_scores,
    )
    with pytest.raises(ValueError, match="16-byte-aligned"):
        dsa_indexer.plan(caps, invocation=inv_bad_stride)


def test_fp8_dsa_16byte_alignment_contracts() -> None:
    """FP8 DSA stride and base alignment helpers reject unaligned stride(0) and data_ptr/storage_offset."""
    # stride(0) % 4 != 0 (8449) and stride(0) % 16 != 0 (8456) must fail closed.
    raw_odd = torch.zeros((4, _FP8_INDEX_PAGE_BYTES + 1), dtype=torch.uint8)
    bad_stride_1 = raw_odd[:, :_FP8_INDEX_PAGE_BYTES]
    with pytest.raises(ValueError, match="16-byte aligned"):
        dsa_kernel._validate_index_k_cache_non_overlapping(bad_stride_1)

    raw_8b = torch.zeros((4, _FP8_INDEX_PAGE_BYTES + 8), dtype=torch.uint8)
    bad_stride_8 = raw_8b[:, :_FP8_INDEX_PAGE_BYTES]
    with pytest.raises(ValueError, match="16-byte aligned"):
        dsa_kernel._validate_index_k_cache_non_overlapping(bad_stride_8)

    # Misaligned base storage_offset (offset=4) on 16B-aligned stride must fail closed.
    raw_base = torch.zeros((4, _FP8_INDEX_PAGE_BYTES + 32), dtype=torch.uint8)
    bad_base = raw_base[:, 4 : 4 + _FP8_INDEX_PAGE_BYTES]
    assert bad_base.stride(0) % 16 == 0
    with pytest.raises(ValueError, match="16-byte aligned"):
        dsa_kernel._validate_index_k_cache_non_overlapping(bad_base)

    # Meta tensor alignment checks storage_offset * element_size % 16.
    meta_slab = torch.empty(
        (4, _FP8_INDEX_PAGE_BYTES + 32), dtype=torch.uint8, device="meta"
    )
    assert dsa_kernel._is_index_k_cache_16b_aligned(
        meta_slab[:, 16 : 16 + _FP8_INDEX_PAGE_BYTES]
    )
    assert not dsa_kernel._is_index_k_cache_16b_aligned(
        meta_slab[:, 4 : 4 + _FP8_INDEX_PAGE_BYTES]
    )


def test_bitmask_union_verify_mla_interleaved_slab_sm120_parity() -> None:
    """bitmask_union_verify_mla preserves strided interleaved SWA + indexed slabs at 0-ULP parity."""
    from b12x.attention._shared.mla.bitmask_union import bitmask_union_merge
    from b12x.attention._shared.mla.bitmask_verify import bitmask_union_verify_mla
    from b12x.attention._shared.mla.compressed_reference import (
        pack_deepseek_v41_cache_reference,
    )

    device = _require_device()
    gen = torch.Generator(device=device).manual_seed(49101)

    b, w, h = 2, 4, 32
    rows = b * w
    swa_ps = 128
    idx_ps = 64
    n_swa_pages = 4
    n_idx_pages = 8

    # Build poisoned 2-plane SWA slab (use plane 1 at non-zero offset) and 8-plane indexed slab
    # (use l8_indexed at non-zero byte offset 22_784), plus packed reference pools.
    swa_kv = (
        torch.randn(
            (n_swa_pages * swa_ps, 512),
            dtype=torch.bfloat16,
            device=device,
            generator=gen,
        )
        * 0.25
    )
    swa_packed = pack_deepseek_v41_cache_reference(
        swa_kv, page_size=swa_ps, cache_kind="swa"
    )
    swa_slab = torch.full(
        (n_swa_pages, _DSV41_SWA_SLAB_BYTES), 0x7F, dtype=torch.uint8, device=device
    )
    swa_interleaved = swa_slab[:, _DSV41_SWA_PAGE_BYTES : 2 * _DSV41_SWA_PAGE_BYTES]
    swa_interleaved.copy_(swa_packed)

    idx_kv = (
        torch.randn(
            (n_idx_pages * idx_ps, 512),
            dtype=torch.bfloat16,
            device=device,
            generator=gen,
        )
        * 0.25
    )
    idx_packed = pack_deepseek_v41_cache_reference(
        idx_kv, page_size=idx_ps, cache_kind="indexed"
    )
    idx_slab = torch.full(
        (n_idx_pages, _DSV41_SLAB_BYTES), 0x7F, dtype=torch.uint8, device=device
    )
    idx_interleaved = _slice_dsv41_slab(idx_slab)["l8_indexed"]
    idx_interleaved.copy_(idx_packed)

    q = (
        torch.randn((rows, h, 512), dtype=torch.bfloat16, device=device, generator=gen)
        * 0.25
    )
    swa_sel = torch.randint(
        0,
        n_swa_pages * swa_ps,
        (b, w, 128),
        dtype=torch.int32,
        device=device,
        generator=gen,
    )
    idx_sel = torch.randint(
        0,
        n_idx_pages * idx_ps,
        (b, w, 256),
        dtype=torch.int32,
        device=device,
        generator=gen,
    )
    swa_u_keys, swa_u_mask, swa_u_len = bitmask_union_merge(swa_sel)
    idx_u_keys, idx_u_mask, idx_u_len = bitmask_union_merge(idx_sel)

    out_slab, lse_slab = bitmask_union_verify_mla(
        q,
        swa_interleaved,
        verify_width=w,
        sm_scale=_SM_SCALE,
        swa_unique_keys=swa_u_keys,
        swa_mask_bits=swa_u_mask,
        swa_union_len=swa_u_len,
        swa_contiguous=False,
        swa_page_size=swa_ps,
        indexed_k_cache=idx_interleaved,
        indexed_unique_keys=idx_u_keys,
        indexed_mask_bits=idx_u_mask,
        indexed_union_len=idx_u_len,
        indexed_page_size=idx_ps,
        return_lse=True,
        lse_scale="natural",
    )
    out_ref, lse_ref = bitmask_union_verify_mla(
        q,
        swa_packed,
        verify_width=w,
        sm_scale=_SM_SCALE,
        swa_unique_keys=swa_u_keys,
        swa_mask_bits=swa_u_mask,
        swa_union_len=swa_u_len,
        swa_contiguous=False,
        swa_page_size=swa_ps,
        indexed_k_cache=idx_packed,
        indexed_unique_keys=idx_u_keys,
        indexed_mask_bits=idx_u_mask,
        indexed_union_len=idx_u_len,
        indexed_page_size=idx_ps,
        return_lse=True,
        lse_scale="natural",
    )
    torch.cuda.synchronize(device)
    assert torch.isfinite(out_slab).all()
    assert torch.equal(out_slab, out_ref)
    assert torch.equal(lse_slab, lse_ref)

    # Also verify swa_contiguous=True with a non-contiguous strided per-request SWA slab.
    n_swa_contig = 128 + w
    contig_row_bytes = n_swa_contig * DEEPSEEK_V41_SWA_RECORD_BYTES
    contig_slab_stride = contig_row_bytes + 4096
    swa_contig_kv = (
        torch.randn(
            (b * n_swa_contig, 512),
            dtype=torch.bfloat16,
            device=device,
            generator=gen,
        )
        * 0.25
    )
    swa_contig_packed = pack_deepseek_v41_cache_reference(
        swa_contig_kv, page_size=n_swa_contig, cache_kind="swa"
    )
    swa_contig_slab = torch.full(
        (b, contig_slab_stride), 0x7F, dtype=torch.uint8, device=device
    )
    swa_contig_strided = swa_contig_slab[:, 2048 : 2048 + contig_row_bytes]
    swa_contig_strided.copy_(swa_contig_packed)
    swa_hist = torch.full((b,), 128, dtype=torch.int32, device=device)

    out_c_slab, lse_c_slab = bitmask_union_verify_mla(
        q,
        swa_contig_strided,
        verify_width=w,
        sm_scale=_SM_SCALE,
        swa_history_lens=swa_hist,
        swa_contiguous=True,
        indexed_k_cache=idx_interleaved,
        indexed_unique_keys=idx_u_keys,
        indexed_mask_bits=idx_u_mask,
        indexed_union_len=idx_u_len,
        indexed_page_size=idx_ps,
        return_lse=True,
        lse_scale="natural",
    )
    out_c_ref, lse_c_ref = bitmask_union_verify_mla(
        q,
        swa_contig_packed,
        verify_width=w,
        sm_scale=_SM_SCALE,
        swa_history_lens=swa_hist,
        swa_contiguous=True,
        indexed_k_cache=idx_packed,
        indexed_unique_keys=idx_u_keys,
        indexed_mask_bits=idx_u_mask,
        indexed_union_len=idx_u_len,
        indexed_page_size=idx_ps,
        return_lse=True,
        lse_scale="natural",
    )
    torch.cuda.synchronize(device)
    assert torch.isfinite(out_c_slab).all()
    assert torch.equal(out_c_slab, out_c_ref)
    assert torch.equal(lse_c_slab, lse_c_ref)

    # Misaligned indexed slab (offset=4) must fail closed before kernel launch.
    bad_idx = idx_slab[:, 4 : 4 + idx_ps * DEEPSEEK_V41_INDEXED_RECORD_BYTES]
    with pytest.raises(ValueError, match="16-byte aligned"):
        bitmask_union_verify_mla(
            q,
            swa_packed,
            verify_width=w,
            sm_scale=_SM_SCALE,
            swa_unique_keys=swa_u_keys,
            swa_mask_bits=swa_u_mask,
            swa_union_len=swa_u_len,
            swa_contiguous=False,
            swa_page_size=swa_ps,
            indexed_k_cache=bad_idx,
            indexed_unique_keys=idx_u_keys,
            indexed_mask_bits=idx_u_mask,
            indexed_union_len=idx_u_len,
            indexed_page_size=idx_ps,
            return_lse=True,
        )
