# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:

# 1. Redistributions of source code must retain the above copyright notice, this
# list of conditions and the following disclaimer.

# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.

# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.

# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

"""Dense GEMM split-K reduction kernels."""

import triton.language as tl
import torch
import triton


@triton.jit(do_not_specialize=["total"], do_not_specialize_on_alignment=["total"])
def _reduce_split_k2_bf16_kernel(
    partials, out, total, BLOCK: tl.constexpr, PDL: tl.constexpr = False
) -> None:
    pid = tl.program_id(0).to(tl.int64)
    pid_l = tl.program_id(1).to(tl.int64)
    total = total.to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    in_base = pid_l * (2 * total) + offs
    out_base = pid_l * total + offs
    if PDL:
        tl.extra.cuda.gdc_launch_dependents()
        tl.extra.cuda.gdc_wait()
    accum = tl.load(partials + in_base, mask=mask).to(tl.float32)
    accum += tl.load(partials + in_base + total, mask=mask).to(tl.float32)
    tl.store(out + out_base, accum, mask=mask)


@triton.jit(do_not_specialize=["total"], do_not_specialize_on_alignment=["total"])
def _reduce_split_k4_bf16_kernel(
    partials, out, total, BLOCK: tl.constexpr, PDL: tl.constexpr = False
) -> None:
    pid = tl.program_id(0).to(tl.int64)
    pid_l = tl.program_id(1).to(tl.int64)
    total = total.to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    in_base = pid_l * (4 * total) + offs
    out_base = pid_l * total + offs
    if PDL:
        tl.extra.cuda.gdc_launch_dependents()
        tl.extra.cuda.gdc_wait()
    accum = tl.load(partials + in_base, mask=mask).to(tl.float32)
    accum += tl.load(partials + in_base + total, mask=mask).to(tl.float32)
    accum += tl.load(partials + in_base + 2 * total, mask=mask).to(tl.float32)
    accum += tl.load(partials + in_base + 3 * total, mask=mask).to(tl.float32)
    tl.store(out + out_base, accum, mask=mask)


@triton.jit(do_not_specialize=["total"], do_not_specialize_on_alignment=["total"])
def _reduce_split_k8_bf16_kernel(
    partials, out, total, BLOCK: tl.constexpr, PDL: tl.constexpr = False
) -> None:
    pid = tl.program_id(0).to(tl.int64)
    pid_l = tl.program_id(1).to(tl.int64)
    total = total.to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    in_base = pid_l * (8 * total) + offs
    out_base = pid_l * total + offs
    if PDL:
        tl.extra.cuda.gdc_launch_dependents()
        tl.extra.cuda.gdc_wait()
    s0 = tl.load(partials + in_base, mask=mask).to(tl.float32)
    s1 = tl.load(partials + in_base + total, mask=mask).to(tl.float32)
    s2 = tl.load(partials + in_base + 2 * total, mask=mask).to(tl.float32)
    s3 = tl.load(partials + in_base + 3 * total, mask=mask).to(tl.float32)
    s4 = tl.load(partials + in_base + 4 * total, mask=mask).to(tl.float32)
    s5 = tl.load(partials + in_base + 5 * total, mask=mask).to(tl.float32)
    s6 = tl.load(partials + in_base + 6 * total, mask=mask).to(tl.float32)
    s7 = tl.load(partials + in_base + 7 * total, mask=mask).to(tl.float32)
    accum = ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7))
    tl.store(out + out_base, accum, mask=mask)


@triton.jit(do_not_specialize=["total"], do_not_specialize_on_alignment=["total"])
def _reduce_split_k5_bf16_kernel(
    partials, out, total, BLOCK: tl.constexpr, PDL: tl.constexpr = False
) -> None:
    pid = tl.program_id(0).to(tl.int64)
    total = total.to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    if PDL:
        tl.extra.cuda.gdc_launch_dependents()
        tl.extra.cuda.gdc_wait()
    accum = tl.load(partials + offs, mask=mask).to(tl.float32)
    accum += tl.load(partials + total + offs, mask=mask).to(tl.float32)
    accum += tl.load(partials + 2 * total + offs, mask=mask).to(tl.float32)
    accum += tl.load(partials + 3 * total + offs, mask=mask).to(tl.float32)
    accum += tl.load(partials + 4 * total + offs, mask=mask).to(tl.float32)
    tl.store(out + offs, accum, mask=mask)


def _reduce_split_k2_bf16(
    partials: torch.Tensor, out: torch.Tensor, *, m: int, n: int, l: int = 1
) -> None:
    """Fused 2-way split-K FP32-partials reduction (exact); faster than torch.add.

    Falls back to torch.add when the scratch/output layout is not the expected
    [m, n, 2*l] / [m, n, l] contiguous-row form.
    """
    total = int(m) * int(n)
    batch = int(l)
    if (
        partials.shape == (m, n, 2 * batch)
        and partials.stride() == (n, 1, total)
        and out.shape == (m, n, batch)
        and out.stride()[0] == n
        and out.stride()[1] == 1
        and (batch == 1 or out.stride()[2] == total)
    ):
        block = 1024
        grid = (triton.cdiv(total, block), batch)
        _reduce_split_k2_bf16_kernel[grid](partials, out, total, BLOCK=block)
    else:
        for b in range(batch):
            base = b * 2
            torch.add(partials[:, :, base], partials[:, :, base + 1], out=out[:, :, b])


def _reduce_split_k4_bf16(
    partials: torch.Tensor, out: torch.Tensor, *, m: int, n: int, l: int = 1
) -> None:
    """Sum four FP32 K partials before a single BF16 output conversion."""
    total = int(m) * int(n)
    batch = int(l)
    if (
        partials.shape == (m, n, 4 * batch)
        and partials.stride() == (n, 1, total)
        and out.shape == (m, n, batch)
        and out.stride()[0] == n
        and out.stride()[1] == 1
        and (batch == 1 or out.stride()[2] == total)
    ):
        block = 1024
        grid = (triton.cdiv(total, block), batch)
        _reduce_split_k4_bf16_kernel[grid](partials, out, total, BLOCK=block)
    else:
        for b in range(batch):
            base = b * 4
            accum = partials[:, :, base].float().clone()
            for index in range(1, 4):
                accum.add_(partials[:, :, base + index].float())
            out[:, :, b].copy_(accum)


def _reduce_split_k5_bf16(
    partials: torch.Tensor, out: torch.Tensor, *, m: int, n: int, l: int = 1
) -> None:
    """Sum five FP32 K partials before a single BF16 output conversion."""
    total = int(m) * int(n)
    batch = int(l)
    if (
        batch == 1
        and partials.shape == (m, n, 5)
        and partials.stride() == (n, 1, total)
        and out.shape == (m, n, 1)
        and out.stride()[0] == n
        and out.stride()[1] == 1
    ):
        block = 1024
        grid = (triton.cdiv(total, block),)
        _reduce_split_k5_bf16_kernel[grid](partials, out, total, BLOCK=block)
    else:
        for b in range(batch):
            base = b * 5
            accum = partials[:, :, base].float().clone()
            for index in range(1, 5):
                accum.add_(partials[:, :, base + index].float())
            out[:, :, b].copy_(accum)


def _reduce_split_k8_bf16(
    partials: torch.Tensor, out: torch.Tensor, *, m: int, n: int, l: int = 1
) -> None:
    """Sum eight FP32 K partials before a single BF16 output conversion."""
    total = int(m) * int(n)
    batch = int(l)
    if (
        partials.shape == (m, n, 8 * batch)
        and partials.stride() == (n, 1, total)
        and out.shape == (m, n, batch)
        and out.stride()[0] == n
        and out.stride()[1] == 1
        and (batch == 1 or out.stride()[2] == total)
    ):
        block = 1024
        grid = (triton.cdiv(total, block), batch)
        _reduce_split_k8_bf16_kernel[grid](partials, out, total, BLOCK=block)
    else:
        for b in range(batch):
            base = b * 8
            s01 = partials[:, :, base].float() + partials[:, :, base + 1].float()
            s23 = partials[:, :, base + 2].float() + partials[:, :, base + 3].float()
            s45 = partials[:, :, base + 4].float() + partials[:, :, base + 5].float()
            s67 = partials[:, :, base + 6].float() + partials[:, :, base + 7].float()
            out[:, :, b].copy_((s01 + s23) + (s45 + s67))
