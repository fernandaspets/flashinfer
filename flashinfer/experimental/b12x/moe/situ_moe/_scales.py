# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Load-time CSF and MXFP8 scale validation and 16-row slab partitioning.

Kept free of CUTLASS/Triton top-level imports so ``b12x.moe.situ_moe.api`` and
``is_supported()`` can load on CPU-only or CUTLASS-free installations.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

_CSF_MAX_FLAT_ELEMENTS = 1 << 24
_E8M0_NAN_BYTE = 0xFF
_VALIDATED_TOKEN = object()


def _validate_packed_aligned(name: str, tensor: torch.Tensor, align: int) -> None:
    if not tensor.is_contiguous():
        raise ValueError(
            f"{name} must be contiguous (packed rows), got shape={tuple(tensor.shape)}, stride={tensor.stride()}"
        )
    if tensor.numel() and (tensor.data_ptr() % align) != 0:
        raise ValueError(
            f"{name} data pointer {hex(tensor.data_ptr())} is not {align}-byte aligned"
        )


def _validate_csf_geometry(num_experts: int, rows: int, cols: int, *, name: str) -> int:
    if num_experts <= 0 or rows <= 0 or cols <= 0:
        raise ValueError(
            f"{name}: num_experts, rows, and cols must be positive, got ({num_experts}, {rows}, {cols})"
        )
    if rows % 16 != 0:
        raise ValueError(f"{name}: CSF rows must be a multiple of 16, got {rows}")
    if cols % 2 != 0:
        raise ValueError(
            f"{name}: CSF cols must be even (2 nibbles per packed byte), got {cols}"
        )
    if rows * cols > _CSF_MAX_FLAT_ELEMENTS:
        raise ValueError(
            f"{name}: CSF 24-bit flat position limit exceeded ({rows} * {cols} > {_CSF_MAX_FLAT_ELEMENTS})"
        )
    return rows // 16


def _validate_csf_slab_ranges(
    exc: torch.Tensor,
    slab_offsets: torch.Tensor,
    num_experts: int,
    rows: int,
    cols: int,
    *,
    name: str,
) -> None:
    """Verify monotonic slab offsets spanning [0, len(exc)] and in-slab record positions."""
    slabs = _validate_csf_geometry(num_experts, rows, cols, name=name)
    total_slabs = num_experts * slabs
    if not isinstance(exc, torch.Tensor) or exc.ndim != 1 or exc.dtype != torch.uint32:
        raise ValueError(f"{name}_exc must be a 1D uint32 tensor")
    if (
        not isinstance(slab_offsets, torch.Tensor)
        or slab_offsets.ndim != 1
        or slab_offsets.dtype != torch.int32
    ):
        raise ValueError(f"{name}_slab_offsets must be a 1D int32 tensor")
    if slab_offsets.device != exc.device:
        raise ValueError(
            f"{name}_exc ({exc.device}) and {name}_slab_offsets ({slab_offsets.device}) must share a device"
        )
    if slab_offsets.numel() != total_slabs + 1:
        raise ValueError(
            f"{name}_slab_offsets length mismatch: expected {total_slabs + 1}, got {slab_offsets.numel()}"
        )
    _validate_packed_aligned(f"{name}_exc", exc, 4)
    _validate_packed_aligned(f"{name}_slab_offsets", slab_offsets, 4)
    if exc.device.type == "cuda" and torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            f"{name}: CSF scales must be prepared before CUDA graph capture"
        )

    num_exc = int(exc.numel())
    offs_i64 = slab_offsets.to(torch.int64)
    diffs = offs_i64[1:] - offs_i64[:-1]
    bad_offs = (offs_i64[0] != 0) | (offs_i64[-1] != num_exc) | (diffs < 0).any()
    if bool(bad_offs.item()):
        raise ValueError(
            f"{name}_slab_offsets must be monotonic and span [0, {num_exc}]"
        )
    if num_exc > 0:
        slab_ids = torch.repeat_interleave(
            torch.arange(total_slabs, dtype=torch.int64, device=exc.device), diffs
        )
        slab_in_expert = slab_ids % slabs
        flats = exc.to(torch.int64) & 0xFFFFFF
        slab_span = 16 * cols
        lo = slab_in_expert * slab_span
        hi = lo + slab_span
        bad_records = ((flats < lo) | (flats >= hi)).any()
        if bool(bad_records.item()):
            raise ValueError(
                f"{name}_exc contains exception record(s) outside their assigned 16-row slab"
            )


def partition_csf_slab_offsets(
    exceptions: torch.Tensor,
    starts: torch.Tensor,
    num_experts: int,
    rows: int,
    cols: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Validate and partition expert-major CSF exceptions into per-16-row-slab ranges.

    Executed once at weight-load time on GPU (or CPU). Returns
    ``(slab_exceptions, slab_offsets)`` where ``slab_offsets`` has shape
    ``[E * (rows // 16) + 1]`` (int32), spans ``[0, num_exc]`` monotonically,
    and ``slab_exceptions`` stores the validated ``uint32`` exception records
    sorted by ``(expert, slab)``. Callers working with raw CSF components outside
    ``CsfSource`` pass the returned pair into ``PreparedCsfScales(...)`` before
    calling ``bind()``; callers with a ``CsfSource`` should prefer
    ``prepare_csf_scales()``.
    """
    slabs = _validate_csf_geometry(
        int(num_experts), int(rows), int(cols), name="partition_csf_slab_offsets"
    )
    num_experts = int(num_experts)
    rows = int(rows)
    cols = int(cols)
    if (
        not isinstance(exceptions, torch.Tensor)
        or exceptions.ndim != 1
        or exceptions.dtype != torch.uint32
    ):
        raise ValueError("CSF exceptions must be a 1D uint32 tensor")
    if (
        not isinstance(starts, torch.Tensor)
        or starts.ndim != 1
        or starts.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError("CSF starts must be a 1D int32 or int64 tensor")
    if starts.device != exceptions.device:
        raise ValueError(
            f"CSF exceptions ({exceptions.device}) and starts ({starts.device}) must share a device"
        )
    if starts.numel() != num_experts + 1:
        raise ValueError(
            f"CSF starts must have length {num_experts + 1}, got {starts.numel()}"
        )
    if exceptions.device.type == "cuda" and torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            "partition_csf_slab_offsets must be called before CUDA graph capture"
        )

    total_slabs = num_experts * slabs
    device = exceptions.device
    num_exc = int(exceptions.numel())
    if num_exc >= (1 << 31):
        raise ValueError(
            f"CSF exception count {num_exc} exceeds int32 slab offset limit"
        )

    starts_i64 = starts.contiguous().to(torch.int64)
    counts_per_expert = starts_i64[1:] - starts_i64[:-1]
    bad_starts = (
        (starts_i64[0] != 0)
        | (starts_i64[-1] != num_exc)
        | (counts_per_expert < 0).any()
    )
    if bool(bad_starts.item()):
        raise ValueError(f"CSF starts must be monotonic and span [0, {num_exc}]")

    if num_exc == 0:
        return (
            torch.empty((0,), dtype=torch.uint32, device=device),
            torch.zeros((total_slabs + 1,), dtype=torch.int32, device=device),
        )

    exc_u32 = exceptions.contiguous()
    flats = exc_u32.to(torch.int64) & 0xFFFFFF
    max_flat = rows * cols
    if bool((flats >= max_flat).any().item()):
        raise ValueError(
            f"CSF exception flat position exceeds expert scale geometry ({rows} * {cols} = {max_flat})"
        )

    expert_ids = torch.repeat_interleave(
        torch.arange(num_experts, dtype=torch.int64, device=device), counts_per_expert
    )
    slab_in_expert = flats // (16 * cols)
    global_slab = expert_ids * slabs + slab_in_expert
    order = torch.argsort(global_slab, stable=True)
    # PyTorch CPU lacks an index_select kernel for torch.uint32; reinterpret raw 32-bit patterns.
    sorted_exc = (
        exc_u32.view(torch.int32).index_select(0, order).view(torch.uint32).contiguous()
    )
    sorted_slab = global_slab.index_select(0, order)
    slab_counts = torch.bincount(sorted_slab, minlength=total_slabs).to(torch.int32)
    slab_offsets = torch.zeros((total_slabs + 1,), dtype=torch.int32, device=device)
    slab_offsets[1:] = torch.cumsum(slab_counts, dim=0, dtype=torch.int32)
    return sorted_exc, slab_offsets


@dataclass(frozen=True)
class PreparedCsfScales:
    """Validated 16-row-slab NVFP4 CSF scale bundle prepared once at weight-load time.

    Accepts any geometry with ``rows % 16 == 0`` (matching the 16-row kernel
    slabs); ``prepare_csf_scales(CsfSource)`` additionally enforces
    ``rows % 32 == 0`` via ``CsfSource.validate()``.
    """

    fixed: torch.Tensor
    exceptions: torch.Tensor
    slab_offsets: torch.Tensor
    num_experts: int
    rows: int
    cols: int
    _token: object = None

    def __post_init__(self) -> None:
        if self._token is _VALIDATED_TOKEN:
            return
        slabs = _validate_csf_geometry(
            self.num_experts, self.rows, self.cols, name="PreparedCsfScales"
        )
        expected_fixed = (self.num_experts, slabs, 16 * (1 + self.cols // 2))
        if (
            not isinstance(self.fixed, torch.Tensor)
            or self.fixed.dtype != torch.uint8
            or tuple(self.fixed.shape) != expected_fixed
        ):
            raise ValueError(
                f"PreparedCsfScales.fixed must be uint8 with shape {expected_fixed}, "
                f"got {getattr(self.fixed, 'dtype', type(self.fixed))} {getattr(self.fixed, 'shape', None)}"
            )
        _validate_packed_aligned("PreparedCsfScales.fixed", self.fixed, 16)
        if not isinstance(self.exceptions, torch.Tensor) or not isinstance(
            self.slab_offsets, torch.Tensor
        ):
            raise TypeError(
                "PreparedCsfScales.exceptions and slab_offsets must be torch.Tensor"
            )
        if (
            self.exceptions.device != self.fixed.device
            or self.slab_offsets.device != self.fixed.device
        ):
            raise ValueError(
                "PreparedCsfScales tensors must all reside on the same device"
            )
        _validate_csf_slab_ranges(
            self.exceptions,
            self.slab_offsets,
            self.num_experts,
            self.rows,
            self.cols,
            name="PreparedCsfScales",
        )
        object.__setattr__(self, "_token", _VALIDATED_TOKEN)

    @property
    def device(self) -> torch.device:
        return self.fixed.device


def prepare_csf_scales(source) -> PreparedCsfScales:
    """Validate a ``CsfSource`` and partition its exceptions into 16-row slabs once at load time."""
    from b12x.loader._csf_source import CsfSource

    if not isinstance(source, CsfSource):
        raise TypeError(
            f"prepare_csf_scales expects a CsfSource, got {type(source).__name__}"
        )
    source.validate()
    if source.encoding != "csf" or source.quantization != "nvfp4":
        raise ValueError(
            "situ_moe inline CSF requires CsfSource with encoding='csf' and quantization='nvfp4', "
            f"got encoding={source.encoding!r}, quantization={source.quantization!r}"
        )
    if (
        source.join != 1
        or source.row_range is not None
        or source.column_range is not None
        or source.padded_rows is not None
        or source.padded_columns is not None
    ):
        raise ValueError(
            "situ_moe inline CSF requires unjoined, unpadded full-range CsfSource planes"
        )
    fixed, exceptions = source.components
    _validate_packed_aligned("csf.fixed", fixed, 16)
    sorted_exc, slab_offsets = partition_csf_slab_offsets(
        exceptions,
        source.starts,
        source.num_experts,
        source.source_rows,
        source.source_columns,
    )
    return PreparedCsfScales(
        fixed=fixed,
        exceptions=sorted_exc,
        slab_offsets=slab_offsets,
        num_experts=source.num_experts,
        rows=source.source_rows,
        cols=source.source_columns,
        _token=_VALIDATED_TOKEN,
    )


def _validate_e8m0_grid(
    grid: torch.Tensor,
    *,
    name: str,
    num_experts: int,
    rows: int,
    k: int,
    sf_block: int = 32,
) -> torch.Tensor:
    """Reuse b12x's canonical UE8M0 finite-grid validator (with CUTLASS-free fallback)."""
    if not isinstance(grid, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if grid.device.type == "cuda" and torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            f"{name}: MXFP8 scales must be prepared before CUDA graph capture"
        )
    try:
        from b12x._lib.intrinsics.reference import validate_e8m0_scale_grid
    except ImportError:
        validate_e8m0_scale_grid = None
    if validate_e8m0_scale_grid is None:
        allowed_dtypes = (torch.uint8,)
        if hasattr(torch, "float8_e8m0fnu"):
            allowed_dtypes = (torch.uint8, torch.float8_e8m0fnu)
        if not isinstance(grid, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor")
        if grid.dtype not in allowed_dtypes:
            raise TypeError(
                f"{name} must hold UE8M0 bytes (uint8/float8_e8m0fnu), got {grid.dtype}"
            )
        if k % sf_block:
            raise ValueError(
                f"{name}: k={k} must be a multiple of the {sf_block}-element UE8M0 block scale"
            )
        expected = (int(num_experts), int(rows), int(k) // sf_block)
        if grid.dim() != 3 or tuple(grid.shape) != expected:
            raise ValueError(
                f"{name} must be an unswizzled per-K/{sf_block} grid with shape "
                f"{expected}, got {tuple(grid.shape)}"
            )
        bytes_ = grid.view(torch.uint8)
        if not bytes_.is_contiguous():
            raise ValueError(f"{name} must be contiguous")
        invalid = int((bytes_ == _E8M0_NAN_BYTE).sum().item())
        if invalid:
            raise ValueError(
                f"{name} holds {invalid} UE8M0 NaN scale byte(s) (0xFF); MX block "
                "scales must be finite (0x00..0xFE) and are never clamped"
            )
        return bytes_
    return validate_e8m0_scale_grid(
        grid,
        name=name,
        num_experts=num_experts,
        rows=rows,
        k=k,
        sf_block=sf_block,
    )


@dataclass(frozen=True)
class PreparedMxfp8Scale:
    """Validated finite UE8M0 MXFP8 block-scale grid prepared once at weight-load time."""

    scales: torch.Tensor
    num_experts: int
    rows: int
    k: int
    _token: object = None

    def __post_init__(self) -> None:
        if self._token is _VALIDATED_TOKEN:
            return
        validated = _validate_e8m0_grid(
            self.scales,
            name="PreparedMxfp8Scale",
            num_experts=self.num_experts,
            rows=self.rows,
            k=self.k,
            sf_block=32,
        )
        _validate_packed_aligned("PreparedMxfp8Scale", validated, 8)
        object.__setattr__(self, "scales", validated)
        object.__setattr__(self, "_token", _VALIDATED_TOKEN)

    @property
    def device(self) -> torch.device:
        return self.scales.device


def prepare_mxfp8_scale(
    grid: torch.Tensor,
    *,
    num_experts: int,
    rows: int,
    k: int,
    name: str = "mxfp8_scale",
) -> PreparedMxfp8Scale:
    """Validate one MXFP8 UE8M0 scale grid once at load time (rejecting 0xFF NaN bytes)."""
    validated = _validate_e8m0_grid(
        grid,
        name=name,
        num_experts=int(num_experts),
        rows=int(rows),
        k=int(k),
        sf_block=32,
    )
    _validate_packed_aligned(name, validated, 8)
    return PreparedMxfp8Scale(
        scales=validated,
        num_experts=int(num_experts),
        rows=int(rows),
        k=int(k),
        _token=_VALIDATED_TOKEN,
    )


__all__ = [
    "PreparedCsfScales",
    "PreparedMxfp8Scale",
    "partition_csf_slab_offsets",
    "prepare_csf_scales",
    "prepare_mxfp8_scale",
]
