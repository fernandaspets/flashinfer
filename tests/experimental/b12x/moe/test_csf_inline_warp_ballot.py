# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Contracts for warp-cooperative compact 1-bit inline CSF exception patching."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from b12x._lib.quant.csf_inline import _validate_warp_band

_KERNELS_DIR = (
    Path(__file__).resolve().parents[4]
    / "flashinfer"
    / "experimental"
    / "b12x"
    / "moe"
    / "_shared"
    / "kernels"
)


@pytest.mark.parametrize(
    ("warp_row_lo", "warp_rows"),
    [
        (0, None),
        (None, 16),
        (0, 0),
        (0, -16),
        (0, 12),
        (0, True),
        (0, 16.0),
    ],
)
def test_validate_warp_band_rejects_invalid_args(warp_row_lo, warp_rows):
    with pytest.raises(ValueError):
        _validate_warp_band(warp_row_lo is not None, warp_rows)


@pytest.mark.parametrize(
    ("warp_row_lo", "warp_rows"),
    [(None, None), (0, 16), (32, 32), (64, 16)],
)
def test_validate_warp_band_accepts_valid_args(warp_row_lo, warp_rows):
    _validate_warp_band(warp_row_lo is not None, warp_rows)


@pytest.mark.parametrize(
    ("filename", "expected_pair", "expected_words"),
    [
        ("w4a8_phase1.py", 2, 6),
        ("_w4a8_phase1_m64.py", 1, 4),
        ("w4a8_phase2.py", 0, 3),
        ("_w4a8_phase2_m64.py", 0, 2),
    ],
)
def test_w4a8_phase_kernels_pass_warp_band_to_inline_csf(
    filename: str, expected_pair: int, expected_words: int
):
    tree = ast.parse((_KERNELS_DIR / filename).read_text())
    pair_calls = 0
    word_calls = 0
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        if node.func.attr not in {
            "decode_compact_1bit_pair_words",
            "decode_compact_1bit_words",
        }:
            continue
        kw = {k.arg: k.value for k in node.keywords if k.arg is not None}
        assert "warp_row_lo" in kw, f"{filename}:{node.lineno} missing warp_row_lo"
        assert "warp_rows" in kw, f"{filename}:{node.lineno} missing warp_rows"
        assert isinstance(kw["warp_rows"], ast.Constant)
        if node.func.attr == "decode_compact_1bit_pair_words":
            assert kw["warp_rows"].value == 16
            pair_calls += 1
        else:
            assert kw["warp_rows"].value == 32
            word_calls += 1
    assert pair_calls == expected_pair
    assert word_calls == expected_words
