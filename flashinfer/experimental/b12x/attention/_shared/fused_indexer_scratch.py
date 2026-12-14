"""Pure-arithmetic scratch-sizing helpers for the fused DSA indexer.

Kept separate from ``b12x.attention.dsa_indexer.fused_indexer`` so shared
attention workspace allocation does not pull the DSA indexer kernel tree into
unrelated ``SourceDependencies`` closures (such as ``compressed_sparse_mla``).
"""

from __future__ import annotations

# Measured small-row limits. C4 uses top-k 512 with either 64 heads
# (DeepSeek V4) or 32 heads (GLM-5.3-Flash), while GLM-5.2 uses 32 heads and
# top-k 2048.
FUSED_MAX_ROWS = 6
_C4_B12X_FUSED_MAX_ROWS = 16
_GLM32_FUSED_MAX_ROWS = 16

# Cooperative merge state layout (kept in lock-step with fused_indexer.py,
# which cross-checks _FUSED_RADIX == tiled_topk._RADIX and
# _FUSED_WIDE_RADIX == 4 * tiled_topk._THREADS_PER_CTA at import time).
_FUSED_RADIX = 256
_FUSED_WIDE_RADIX = 4096
_FUSED_COARSE0 = 0
_FUSED_FINE0 = _FUSED_COARSE0 + _FUSED_RADIX
_FUSED_COARSE1 = _FUSED_FINE0 + _FUSED_WIDE_RADIX
_FUSED_FINE1 = _FUSED_COARSE1 + _FUSED_RADIX
_FUSED_COARSE2 = _FUSED_FINE1 + _FUSED_WIDE_RADIX
_FUSED_STATE_ARRIVAL = _FUSED_COARSE2 + _FUSED_RADIX
_COOP_STATE_WORDS = _FUSED_STATE_ARRIVAL + 8
assert _COOP_STATE_WORDS % 4 == 0


def fused_indexer_scratch_max_rows(
    *,
    topk: int,
    num_heads: int,
    compute_capability: tuple[int, int] | None = None,
) -> int:
    """Return the fixed row capacity needed by fused decode scratch."""

    if (
        int(topk) == 512
        and int(num_heads) in {32, 64}
        and compute_capability in {(12, 0), (12, 1)}
    ):
        return _C4_B12X_FUSED_MAX_ROWS
    if int(topk) == 2048 and int(num_heads) == 32:
        return _GLM32_FUSED_MAX_ROWS
    return FUSED_MAX_ROWS


def fused_indexer_scratch_capacity(
    max_rows: int, topk: int, num_sms: int
) -> tuple[int, int]:
    """Frugal FIXED capacity for the fused cross-CTA merge scratch -- for a workspace to
    allocate ONCE and reuse, never grow.

    The merge packs each cooperating CTA's local top-k (already trimmed to `topk`) into a
    per-group slab slot. With ctas_per_group = num_sms // rows, the total packed
    candidates = rows * ctas_per_group * topk <= num_sms * topk for ANY rows in
    [1, num_sms]. So the pack slab is bounded by num_sms * topk -- INDEPENDENT of batch
    size AND sequence length (the candidate count is capped by per-CTA top-k trimming,
    not seq_len). This is the whole point: unlike a per-seq gather buffer, the fused merge
    scratch never scales with context/max_model_len, so the frugal constant cap is exact.

    Returns (pack_elems, state_words): pack_values and pack_indices each need pack_elems
    (f32 / i32); merge_state needs state_words int32.
    """
    pack_elems = max(1, int(num_sms)) * int(topk)
    state_words = max(1, int(max_rows)) * _COOP_STATE_WORDS
    return pack_elems, state_words
