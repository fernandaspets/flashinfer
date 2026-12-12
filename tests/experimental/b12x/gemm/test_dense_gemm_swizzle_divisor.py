"""CPU tests for MXFP8 high-SM large_m_unroll policy and swizzle divisor selection."""

from __future__ import annotations

import ast
from pathlib import Path

import cutlass
import pytest

from b12x._lib.dense_gemm.config import _dense_gemm_policy_for


@pytest.mark.parametrize(
    "sm_count,expected_m,k,expect_unroll",
    [
        (188, 512, 1280, True),
        (170, 1024, 5120, True),
        (188, 256, 1280, False),
        (188, 512, 1024, True),
        (188, 512, 512, False),
    ],
)
def test_high_sm_mxfp8_bk64_large_m_unroll(sm_count, expected_m, k, expect_unroll):
    policy = _dense_gemm_policy_for(
        ab_dtype=cutlass.Float8E4M3FN,
        c_dtype=cutlass.BFloat16,
        mma_tiler_mn=(128, 128),
        cluster_shape_mn=(1, 1),
        tile_k=64,
        m=expected_m,
        expected_m=expected_m,
        n=5120,
        k=k,
        l=1,
        sm_count=sm_count,
        generalize_mxfp8_split_k=True,
    )
    assert policy.large_m_unroll is expect_unroll


def test_mxfp8_swizzle_divisor_branch_present_and_bounded():
    src = Path("flashinfer/experimental/b12x/_lib/dense_gemm/kernel.py").read_text(
        encoding="utf-8"
    )
    tree = ast.parse(src)
    # Locate the `if mxfp8 and swizzle_size > 1:` adjustment block and validate its mapping.
    target_block = None
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.If)
            and "swizzle_size > 1" in ast.unparse(node.test)
            and "mxfp8" in ast.unparse(node.test)
        ):
            target_block = node
            break
    assert target_block is not None
    code = compile(ast.Module(body=[target_block], type_ignores=[]), "<test>", "exec")
    for initial in (2, 4, 8, 16):
        for num_ctas_n in (1, 2, 3, 4, 6, 8, 9, 12, 14, 16, 24, 32):
            ns = {
                "mxfp8": True,
                "swizzle_size": initial,
                "num_ctas_mnl": (1, num_ctas_n, 1),
            }
            exec(code, ns)
            got = ns["swizzle_size"]
            expected = max(
                d for d in (1, 2, 4, 8, 16) if d <= initial and num_ctas_n % d == 0
            )
            assert got == expected
