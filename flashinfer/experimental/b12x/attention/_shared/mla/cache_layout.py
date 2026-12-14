"""Lightweight leaf helpers for SM120 MLA KV cache base views and stride validation.

Kept separate from ``kv_cache.py`` (which defines CuTe-DSL cache writers and
imports compiler/intrinsics modules) so MLA kernel ``SourceDependencies.closure()``
fingerprints stay narrow and do not depend on cache writers or reference helpers.
"""

from __future__ import annotations

import math

import torch

from .traits import (
    COMPRESSED_SPARSE_MLA_BYTES_PER_TOKEN,
    DEFAULT_GLM_RECORD_BYTES,
    ModelType,
    deepseek_v41_record_nbytes,
    is_glm_model_type,
    mla_page_nbytes,
)


def is_fake_or_meta_tensor(tensor: torch.Tensor) -> bool:
    """Return True for FakeTensor or meta tensors without importing FakeTensor."""
    return hasattr(tensor, "fake_mode") or bool(getattr(tensor, "is_meta", False))


def validate_cache_16b_alignment(
    tensor: torch.Tensor,
    *,
    stride0: int,
    name: str,
) -> None:
    """Enforce unit inner stride, 16-byte outer stride, and 16-byte base alignment."""
    if tensor.ndim >= 1 and int(tensor.stride(-1)) != 1:
        raise ValueError(
            f"{name} must have contiguous inner byte stride, got stride={tuple(tensor.stride())}"
        )
    if tensor.ndim == 3 and int(tensor.stride(1)) != int(tensor.shape[2]):
        raise ValueError(
            f"{name} 3D records must be inner-contiguous "
            f"(stride(1) == {int(tensor.shape[2])}), got stride={tuple(tensor.stride())}"
        )
    if (tensor.ndim < 1 or int(tensor.shape[0]) > 0) and int(stride0) % 16 != 0:
        raise ValueError(
            f"{name} page/batch stride ({int(stride0)} B) must be 16-byte aligned for TMA loads"
        )
    if is_fake_or_meta_tensor(tensor):
        if (int(tensor.storage_offset()) * int(tensor.element_size())) % 16 != 0:
            raise ValueError(
                f"{name} storage_offset must be 16-byte aligned for TMA loads"
            )
    elif int(tensor.data_ptr()) % 16 != 0:
        raise ValueError(f"{name} data_ptr must be 16-byte aligned for TMA loads")


def cache_base_tensor(cache: torch.Tensor) -> torch.Tensor:
    """Return a 1-D zero-copy byte base view preserving non-zero storage_offset.

    Contiguous caches use ``reshape(-1)``. Non-contiguous strided views (such as
    interleaved multi-plane KV slabs) must NOT be reshaped (which would allocate
    a packed copy and invalidate the explicit ``stride(0)`` byte stride); instead
    we expose a 1-D ``as_strided`` span anchored at the original ``storage_offset``.
    """
    if not all(cache.shape):
        return torch.as_strided(cache, size=(0,), stride=(1,))
    if cache.is_contiguous():
        return cache.reshape(-1)
    if cache.ndim < 2:
        return cache
    span = 1
    for size, stride in zip(cache.shape, cache.stride(), strict=True):
        span += (int(size) - 1) * int(stride)
    return torch.as_strided(cache, size=(span,), stride=(1,))


def cache_block_stride_bytes(
    cache: torch.Tensor,
    *,
    page_size: int,
    model_type: int | None = None,
    is_glm: bool | None = None,
    record_bytes: int | None = None,
    cache_kind: str | None = None,
    stride_error_prefix: str = "SM120 sparse MLA cache block stride",
) -> int:
    """Resolve and validate the physical per-page byte stride for SM120 MLA caches.

    Shared across decode (``kernel.py``), single-wave prefill (``prefill.py``),
    multi-group prefill (``prefill_mg.py``), H24 decode/prefill, and
    ``bitmask_verify.py`` so DSV4.1 ``cache_kind`` validation, logical page-width
    checking, physical stride bounds, and 16-byte TMA alignment stay in sync
    across all entry points.
    """
    if model_type is None and is_glm is None:
        raise ValueError("cache_block_stride_bytes requires model_type or is_glm")
    if (
        model_type is not None
        and is_glm is not None
        and bool(is_glm) != is_glm_model_type(model_type)
    ):
        raise ValueError(
            f"conflicting is_glm={is_glm} and model_type={model_type} in cache_block_stride_bytes"
        )

    is_dsv41 = model_type == ModelType.DSV41
    use_glm = bool(is_glm) if is_glm is not None else is_glm_model_type(model_type)
    if is_dsv41:
        if record_bytes is not None:
            if cache_kind is not None and int(
                record_bytes
            ) != deepseek_v41_record_nbytes(cache_kind):
                raise ValueError(
                    f"conflicting record_bytes={record_bytes} and cache_kind={cache_kind!r} "
                    f"(expected {deepseek_v41_record_nbytes(cache_kind)})"
                )
            expected = int(page_size) * int(record_bytes)
        else:
            if cache_kind is None:
                raise ValueError(
                    "DSV41 cache block stride requires explicit cache_kind "
                    "('swa' or 'indexed') when record_bytes is omitted"
                )
            expected = mla_page_nbytes(
                int(page_size),
                cache_format="deepseek_v41",
                cache_kind=cache_kind,
            )
        if cache.ndim >= 2:
            page_width_bytes = math.prod(int(dim) for dim in cache.shape[1:]) * int(
                cache.element_size()
            )
            if page_width_bytes != expected:
                raise ValueError(
                    f"SM120 DSV41 {cache_kind or 'custom'} cache page width "
                    f"{page_width_bytes} does not match expected page payload "
                    f"{expected}"
                )
    elif use_glm:
        rec = (
            int(record_bytes) if record_bytes is not None else DEFAULT_GLM_RECORD_BYTES
        )
        expected = int(page_size) * rec
    else:
        expected = int(page_size) * COMPRESSED_SPARSE_MLA_BYTES_PER_TOKEN

    if cache.ndim >= 1 and int(cache.stride(-1)) != 1:
        raise ValueError(
            f"{stride_error_prefix} requires contiguous inner byte stride, "
            f"got stride={tuple(cache.stride())}"
        )

    if use_glm and not is_dsv41 and cache.is_contiguous():
        stride = expected
    elif cache.ndim >= 2:
        stride = int(cache.stride(0)) * int(cache.element_size())
        if int(cache.shape[0]) > 0 and stride < expected:
            raise ValueError(
                f"{stride_error_prefix} {stride} is smaller than "
                f"page payload {expected}"
            )
    else:
        stride = expected

    if cache.ndim >= 2 and int(cache.shape[0]) > 0 and stride % 16 != 0:
        raise ValueError(
            f"{stride_error_prefix} {stride} must be 16-byte aligned for TMA loads"
        )
    if is_fake_or_meta_tensor(cache):
        if (int(cache.storage_offset()) * int(cache.element_size())) % 16 != 0:
            raise ValueError(
                f"{stride_error_prefix} storage_offset must be 16-byte aligned for TMA loads"
            )
    elif int(cache.data_ptr()) % 16 != 0:
        raise ValueError(
            f"{stride_error_prefix} base data_ptr must be 16-byte aligned for TMA loads"
        )
    return stride
