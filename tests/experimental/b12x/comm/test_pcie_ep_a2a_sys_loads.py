"""PTX coherence tests for system-scope PCIe BAR1 slab loads in PCIeEpAllToAll.

Remote peers push dispatch and combine records directly into each receiver's
local IPC slab over PCIe BAR1 using ``st.relaxed.sys.global`` followed by
``fence.acq_rel.sys`` + ``st.release.sys.global.u64``. Because BAR1 writes do
not invalidate SM L1 caches on the receiving GPU, the unpack/reduce kernels must
read remote slab payload, scales, and route metadata with ``ld.relaxed.sys.global``
(bypassing stale L1 lines across bank reuse / CUDA graph replays) rather than
plain weak L1-cached ``ld.global`` loads.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass.cute as cute
from cutlass.cutlass_dsl import BFloat16, Float32, Int32, Uint8, Uint32

from b12x._lib.utils.pointers import make_ptr
from b12x.comm.pcie._ep_a2a_cute import (
    EpSlabLayout,
    _EpCombineWaitReduceLaunch,
    _EpDispatchWaitUnpackLaunch,
)

from ._ptxas_helpers import compile_and_ptxas_check


def _compile_sm120a_ptx(launcher, *args, max_regs: int = 128) -> str:
    return compile_and_ptxas_check(
        launcher,
        *args,
        max_regs=max_regs,
        tmpdir_prefix="ep_a2a_sys_ptx_",
    )


def test_ep_a2a_remote_slab_loads_use_sys_scope_zero_spills():
    """Dispatch wait and combine wait emit ld.relaxed.sys.global for all remote BAR1 reads."""
    p_u8 = make_ptr(Uint8, 0, cute.AddressSpace.gmem, assumed_align=16)
    p_u8_256 = make_ptr(Uint8, 0, cute.AddressSpace.gmem, assumed_align=256)
    p_bf16 = make_ptr(BFloat16, 0, cute.AddressSpace.gmem, assumed_align=16)
    p_i32 = make_ptr(Int32, 0, cute.AddressSpace.gmem, assumed_align=16)
    p_i32_4 = make_ptr(Int32, 0, cute.AddressSpace.gmem, assumed_align=4)
    p_f32 = make_ptr(Float32, 0, cute.AddressSpace.gmem, assumed_align=16)
    p_u32 = make_ptr(Uint32, 0, cute.AddressSpace.gmem, assumed_align=16)
    stream = cuda.CUstream(0)

    # Test both 16B-aligned scale rows (H=5120 -> 160B) and u32-fallback scale rows (H=256 -> 8B).
    for hidden_size in (5120, 256):
        for d_codec, c_codec in (
            ("mxfp8", "bf16"),
            ("mxfp8", "mxfp8"),
            ("bf16", "bf16"),
        ):
            lay = EpSlabLayout.build(
                world_size=4,
                max_local_tokens=112,
                hidden_size=hidden_size,
                topk=3,
                dispatch_codec=d_codec,
                combine_codec=c_codec,
            )
            ptx_dw = _compile_sm120a_ptx(
                _EpDispatchWaitUnpackLaunch(layout=lay, my_rank=0),
                p_u8_256,
                p_i32_4,
                p_u8,
                p_u8,
                p_i32,
                p_f32,
                p_i32,
                p_i32,
                p_i32_4,
                p_i32_4,
                p_u32,
                p_u32,
                Int32(448),
                Int32(32),
                stream,
            )
            assert "ld.acquire.sys.global.u64" in ptx_dw
            assert "ld.relaxed.sys.global.v4.u32" in ptx_dw
            assert "ld.relaxed.sys.global.u32" in ptx_dw
            # Dispatch wait reads ONLY remote slab payload/scales/rmeta via inline asm:
            # no weak ld.global.v4.u32 or weak inline ld.global.u32 should remain.
            assert "ld.global.v4.u32" not in ptx_dw

            ptx_cw = _compile_sm120a_ptx(
                _EpCombineWaitReduceLaunch(layout=lay, my_rank=0, has_addend=True),
                p_u8_256,
                p_bf16,
                p_bf16,
                p_bf16,
                p_i32_4,
                p_i32,
                p_u32,
                p_u32,
                Int32(112),
                Int32(448),
                Int32(32),
                stream,
            )
            assert "ld.acquire.sys.global.u64" in ptx_cw
            assert "ld.relaxed.sys.global.v4.u32" in ptx_cw
            if c_codec == "mxfp8" and (hidden_size // 32) % 16 != 0:
                assert "ld.relaxed.sys.global.u32" in ptx_cw
            # Local ep_out / addend reads stay on fast L1-cached ld.global.v4.u32.
            assert "ld.global.v4.u32" in ptx_cw
