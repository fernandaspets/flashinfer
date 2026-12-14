"""Pipeline-stage readers for the resident compact CSF scale payload."""

import cutlass
import cutlass.cute as cute
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import Int32, Int64, T, Uint32, Uint64, dsl_user_op

from b12x._lib.intrinsics.packed import byte_perm
from b12x._lib.intrinsics.memory import (
    cp_async4_shared_global,
    cp_async4_shared_global_l2hint,
    cp_async_bulk_g2s_mbar,
    cp_async_bulk_g2s_mbar_l2hint,
    cp_async_u32_shared_global,
    cp_async_u32_shared_global_l2hint,
    create_l2_evict_first_policy,
    ld_shared_u16_zx,
    ld_shared_v2_u32,
    ld_shared_v4_u32,
    st_shared_u8,
    st_shared_v4_u32,
    ld_global_nc_u32,
    ld_global_u32,
)
from b12x._lib.intrinsics.atomics import ld_shared_u32, st_shared_u32
from b12x._lib.quant.csf_blocks import CompactBlockStoragePlane


COMPACT_1BIT_SLOT_BYTES = 256
# Applies to the 256 B stage_compact_1bit* slot (512 B stage_compressed stays at 32).
COMPACT_1BIT_MAX_STAGED_EXCEPTIONS = 56
_COMPACT_1BIT_POS_OFFSET = 64
_COMPACT_1BIT_VAL_OFFSET = 180
_COMPACT_1BIT_POS_LANES = 29
_COMPACT_1BIT_VAL_LANES = 15
assert _COMPACT_1BIT_VAL_OFFSET + _COMPACT_1BIT_VAL_LANES * 4 <= COMPACT_1BIT_SLOT_BYTES


@dsl_user_op
def _bfe_u32_4bit(val: Uint32, pos: Uint32, *, loc=None, ip=None) -> Uint32:
    """Extract 4-bit nibble via single-instruction PTX bfe.u32."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Uint32(val).ir_value(loc=loc, ip=ip),
                Uint32(pos).ir_value(loc=loc, ip=ip),
            ],
            "bfe.u32 $0, $1, $2, 4;",
            "=r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


def _validate_warp_band(has_warp_row_lo: bool, warp_rows) -> None:
    """Validate paired warp-uniform contiguous row-band descriptor arguments."""
    if bool(has_warp_row_lo) != (warp_rows is not None):
        raise ValueError("warp_row_lo and warp_rows must be provided together")
    if warp_rows is not None and (
        isinstance(warp_rows, bool)
        or not isinstance(warp_rows, int)
        or warp_rows <= 0
        or (warp_rows & (warp_rows - 1)) != 0
    ):
        raise ValueError(
            f"warp_rows must be a positive power of two, got {warp_rows!r}"
        )


@dsl_user_op
def _ctz_u32(mask: Uint32, *, loc=None, ip=None) -> Int32:
    """Return index (0..31) of the lowest set bit in a nonzero uint32 mask."""
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Uint32(mask).ir_value(loc=loc, ip=ip)],
            """
            {
                .reg .s32 neg_m;
                .reg .u32 lsb;
                neg.s32 neg_m, $1;
                and.b32 lsb, neg_m, $1;
                bfind.u32 $0, lsb;
            }
            """,
            "=r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def _decode_compact_1bit_pos(
    pos: Int32,
    nc: Int32,
    *,
    nc_always_4: cutlass.Constexpr,
    nc_always_even: cutlass.Constexpr,
):
    """Split a staged compact 1-bit exception index into (row, col)."""
    if cutlass.const_expr(nc_always_4):
        return pos >> Int32(2), pos & Int32(3)
    if cutlass.const_expr(nc_always_even):
        return (
            _selp_i32_eq(nc, Int32(4), pos >> Int32(2), pos >> Int32(1)),
            _selp_i32_eq(nc, Int32(4), pos & Int32(3), pos & Int32(1)),
        )
    erow = Int32(0)
    ecol = Int32(0)
    if nc == Int32(4):
        erow = pos >> Int32(2)
        ecol = pos & Int32(3)
    elif nc == Int32(2):
        erow = pos >> Int32(1)
        ecol = pos & Int32(1)
    elif nc > Int32(0):
        erow = pos // nc
        ecol = pos % nc
    return erow, ecol


@cute.jit
def _apply_packed_compact_1bit_exception(
    packed: Uint32,
    r0: Int32,
    dst_words,
    *,
    nc: Int32,
    nc_always_4: cutlass.Constexpr,
    nc_always_even: cutlass.Constexpr,
    row_stride: cutlass.Constexpr,
    n_fragments: cutlass.Constexpr,
):
    """Patch register-held scale words from a packed (pos | (val << 16)) record."""
    pos = (packed & Uint32(0xFFFF)).to(Int32)
    val = packed >> Uint32(16)
    erow, ecol = _decode_compact_1bit_pos(
        pos, nc, nc_always_4=nc_always_4, nc_always_even=nc_always_even
    )
    diff = erow - r0
    sh = (ecol << Int32(3)).to(Uint32)
    clear_mask = ~(Uint32(0xFF) << sh)
    ins = val << sh
    for nt in cutlass.range_constexpr(n_fragments):
        dst_words[nt] = _selp_patch_word_eq(
            dst_words[nt],
            diff,
            Int32(nt * row_stride),
            clear_mask,
            ins,
        )


@dsl_user_op
def _selp_patch_word_eq(
    old_word: Uint32,
    diff: Int32,
    target_diff: Int32,
    clear_mask: Uint32,
    ins: Uint32,
    *,
    loc=None,
    ip=None,
) -> Uint32:
    """Branchless predicated byte-patch: (old & clear_mask) | ins if diff == target_diff else old."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Uint32(old_word).ir_value(loc=loc, ip=ip),
                Int32(diff).ir_value(loc=loc, ip=ip),
                Int32(target_diff).ir_value(loc=loc, ip=ip),
                Uint32(clear_mask).ir_value(loc=loc, ip=ip),
                Uint32(ins).ir_value(loc=loc, ip=ip),
            ],
            """
            {
                .reg .pred p;
                .reg .b32 patched;
                setp.eq.s32 p, $2, $3;
                and.b32 patched, $1, $4;
                or.b32 patched, patched, $5;
                selp.b32 $0, patched, $1, p;
            }
            """,
            "=r,r,r,r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _selp_i32_eq(
    cond_lhs: Int32,
    cond_rhs: Int32,
    val_true: Int32,
    val_false: Int32,
    *,
    loc=None,
    ip=None,
) -> Int32:
    """Branchless select: val_true if cond_lhs == cond_rhs else val_false."""
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [
                Int32(cond_lhs).ir_value(loc=loc, ip=ip),
                Int32(cond_rhs).ir_value(loc=loc, ip=ip),
                Int32(val_true).ir_value(loc=loc, ip=ip),
                Int32(val_false).ir_value(loc=loc, ip=ip),
            ],
            "{ .reg .pred p; setp.eq.s32 p, $1, $2; selp.s32 $0, $3, $4, p; }",
            "=r,r,r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _selp_lt_u32_i32(
    lhs: Uint32,
    rhs: Uint32,
    val_true: Int32,
    val_false: Int32,
    *,
    loc=None,
    ip=None,
) -> Int32:
    """Branchless select: val_true if lhs < rhs (unsigned) else val_false."""
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [
                Uint32(lhs).ir_value(loc=loc, ip=ip),
                Uint32(rhs).ir_value(loc=loc, ip=ip),
                Int32(val_true).ir_value(loc=loc, ip=ip),
                Int32(val_false).ir_value(loc=loc, ip=ip),
            ],
            "{ .reg .pred p; setp.lt.u32 p, $1, $2; selp.s32 $0, $3, $4, p; }",
            "=r,r,r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _pred_st_shared_u8_lt_u32(
    lhs: Uint32,
    rhs: Uint32,
    addr: Int32,
    val: Uint32,
    *,
    loc=None,
    ip=None,
) -> None:
    """Branchless predicated byte store to shared memory when lhs < rhs (unsigned)."""
    llvm.inline_asm(
        None,
        [
            Uint32(lhs).ir_value(loc=loc, ip=ip),
            Uint32(rhs).ir_value(loc=loc, ip=ip),
            Int32(addr).ir_value(loc=loc, ip=ip),
            Uint32(val).ir_value(loc=loc, ip=ip),
        ],
        """
        {
            .reg .pred p;
            setp.lt.u32 p, $0, $1;
            @p st.shared.u8 [$2], $3;
        }
        """,
        "r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


class CsfInlineReader:
    def __init__(self, geometry, *, coherent: bool = False, branchless: bool = True):
        if len(geometry) != 11 or geometry[3] != 9:
            raise ValueError(
                "Inline CSF requires native codes and compact group records"
            )
        plane_geometry = (*geometry[:8], 1, *geometry[9:])
        self.plane = CompactBlockStoragePlane(plane_geometry)
        self.expert_bytes = self.plane.rows * self.plane.columns
        self.coherent = bool(coherent)
        self.branchless = bool(branchless)
        self._fast_1bit_d3 = (
            self.plane.destination == 3
            and self.plane.storage.bits == 1
            and self.plane.storage.rows % 128 == 0
            and self.plane.columns % 4 == 0
        )

    @cute.jit
    def _ld_u32(self, addr: Int64) -> Uint32:
        if cutlass.const_expr(self.coherent):
            return ld_global_u32(addr)
        return ld_global_nc_u32(addr)

    @cute.jit
    def stage_native(self, storage, offset, target, lane):
        assert self.plane.destination == 2
        if lane < Int32(32):
            expert = (offset // Int64(self.expert_bytes)).to(Int32)
            local = (offset % Int64(self.expert_bytes)).to(Int32)
            tile, half = local // Int32(1024), local % Int32(1024) // Int32(512)
            columns = Int32(self.plane.storage.column_groups)
            row_group = tile // columns * Int32(2) + half
            group = row_group * columns + tile % columns
            self.stage_compressed(storage, expert, group, target, lane)

    @cute.jit
    def expand_slots(
        self,
        storage,
        address,
        tid,
        threads: cutlass.Constexpr,
        slots: cutlass.Constexpr,
    ):
        warp, lane = tid // Int32(32), tid % Int32(32)
        for chunk in cutlass.range_constexpr(
            (slots + threads // 32 - 1) // (threads // 32)
        ):
            slot = warp + Int32(chunk * (threads // 32))
            if slot < Int32(slots):
                target = cute.make_ptr(
                    cutlass.Uint8,
                    address + slot * Int32(512),
                    cute.AddressSpace.smem,
                    assumed_align=16,
                )
                group = ld_shared_u32(target.toint().to(Int32) + Int32(500)).to(Int32)
                self.expand_compressed(storage, group, target, lane)
                self.pad_rows(group, target, lane)

    @cute.jit
    def prefetch_column_bounds(self, storage, expert, row_group):
        """Keep one row group's exception bounds in warp-distributed registers."""
        storage = cute.recast_ptr(storage, dtype=cutlass.Uint8)
        groups = self.plane.storage.column_groups
        bounds = cute.make_rmem_tensor(
            cute.make_layout(((groups + 31) // 32, 2)), Uint32
        )
        bounds.fill(Uint32(0))
        lane = Int32(cute.arch.lane_idx())
        for chunk in cutlass.range_constexpr((groups + 31) // 32):
            column = lane + Int32(chunk * 32)
            if column < Int32(groups):
                group = row_group * Int32(groups) + column
                first, end = self.plane.group_record_bounds(
                    storage, expert, group, coherent=self.coherent
                )
                bounds[chunk, 0] = first
                bounds[chunk, 1] = end
        return bounds

    @cute.jit
    def prefetch_row_bases(self, storage, expert, row_group, lane):
        """Keep four adjacent row bases per producer lane across a K sweep."""
        storage = cute.recast_ptr(storage, dtype=cutlass.Uint8)
        row = row_group * Int32(128) + lane * Int32(4)
        word = Uint32(0)
        if lane < Int32(32) and row < Int32(self.plane.storage.rows):
            offset = Int64(self.plane.storage.bases) + (
                expert * Int32(self.plane.storage.rows) + row
            ).to(Int64)
            word = self._ld_u32((storage + offset).toint().to(Int64))
        return word

    @property
    def compact_1bit_bounds_bytes(self) -> int:
        """Aligned SMEM bytes to cache one row group's (first, end) bounds + 8B value_offset."""
        return ((self.plane.storage.column_groups * 8 + 8 + 15) // 16) * 16

    @property
    def compact_1bit_vo_offset(self) -> int:
        """8-byte aligned offset of cached value_offset inside bounds_smem."""
        return self.plane.storage.column_groups * 8

    @cute.jit
    def prefetch_column_bounds_smem(
        self,
        storage,
        source_expert,
        row_group,
        dst_smem,
        tid,
        *,
        num_threads: cutlass.Constexpr = 32,
        sync_warp_after: cutlass.Constexpr = False,
    ):
        """Cache one row group's (first, end) bounds and value_offset in SMEM.

        Supports 32-thread (1-warp) or 64-thread (2-warp) cooperative prefetch.
        All chunk global loads are issued into registers before SMEM stores so
        multi-chunk geometries (e.g. K=5120, 40 column groups) overlap in flight.
        The CTA sync_threads before the first decode publishes all writes.
        """
        storage = cute.recast_ptr(storage, dtype=cutlass.Uint8)
        groups = self.plane.storage.column_groups
        n_chunks = (groups + num_threads - 1) // num_threads
        if tid < Int32(num_threads):
            firsts = cute.make_rmem_tensor((n_chunks,), Uint32)
            ends = cute.make_rmem_tensor((n_chunks,), Uint32)
            for chunk in cutlass.range_constexpr(n_chunks):
                col = tid + Int32(chunk * num_threads)
                if col < Int32(groups):
                    group = row_group * Int32(groups) + col
                    f, e = self.plane.group_record_bounds(
                        storage, source_expert, group, coherent=self.coherent
                    )
                    firsts[chunk] = f
                    ends[chunk] = e
            vo_u64 = Uint64(0)
            if tid == Int32(31):
                vo_u64 = self.plane.group_value_offset(
                    storage, coherent=self.coherent
                ).to(Uint64)
            for chunk in cutlass.range_constexpr(n_chunks):
                col = tid + Int32(chunk * num_threads)
                if col < Int32(groups):
                    st_shared_u32(dst_smem + (col << Int32(3)), firsts[chunk])
                    st_shared_u32(dst_smem + (col << Int32(3)) + Int32(4), ends[chunk])
            if tid == Int32(31):
                st_shared_u32(
                    dst_smem + Int32(self.compact_1bit_vo_offset),
                    (vo_u64 & Uint64(0xFFFFFFFF)).to(Uint32),
                )
                st_shared_u32(
                    dst_smem + Int32(self.compact_1bit_vo_offset + 4),
                    (vo_u64 >> Uint64(32)).to(Uint32),
                )
            if cutlass.const_expr(sync_warp_after):
                cute.arch.sync_warp()

    @cute.jit
    def load_lane_bases_packed(
        self,
        storage,
        source_expert,
        row_group,
        r0,
        *,
        row_stride: cutlass.Constexpr,
        n_fragments: cutlass.Constexpr,
    ):
        """Load this lane's invariant row base bytes into one packed Uint32."""
        storage = cute.recast_ptr(storage, dtype=cutlass.Uint8)
        row_base = row_group * Int32(128)
        nr = cutlass.min(Int32(128), Int32(self.plane.storage.rows) - row_base)
        expert_base = Int64(self.plane.storage.bases) + (
            source_expert * Int32(self.plane.storage.rows) + row_base
        ).to(Int64)
        packed = Uint32(0)
        for nt in cutlass.range_constexpr(n_fragments):
            r = r0 + Int32(nt * row_stride)
            if r < nr:
                aligned = (r >> Int32(2)) << Int32(2)
                w = self._ld_u32(
                    (storage + expert_base + aligned.to(Int64)).toint().to(Int64)
                )
                b = (w >> ((r & Int32(3)) << Int32(3)).to(Uint32)) & Uint32(255)
                packed = packed | (b << Uint32(nt * 8))
        return packed

    @cute.jit
    def load_lane_pair_bases_packed(
        self,
        storage,
        gate_expert,
        up_expert,
        row_group,
        r0,
        *,
        row_stride: cutlass.Constexpr,
    ):
        """Pack 2 gate + 2 up row bases for one lane into a single Uint32.

        Preconditions:
        - Convergent full-warp entry (all 32 lanes participate in ``shuffle_sync``).
        - Lane 0 holds the warp's minimum 4-byte-aligned row offset ``warp_base = r0``,
          and every lane's ``r0`` and ``r0 + row_stride`` fall inside
          ``[warp_base, warp_base + 2 * row_stride)``.
        - ``row_stride > 0``, ``(2 * row_stride) % 4 == 0``, and
          ``(2 * row_stride) // 4 <= 16`` (so gate + up words fit in 32 lanes).
        """
        assert (
            row_stride > 0 and (2 * row_stride) % 4 == 0 and (2 * row_stride) // 4 <= 16
        ), f"unsupported row_stride={row_stride} for warp-coalesced pair base load"
        storage = cute.recast_ptr(storage, dtype=cutlass.Uint8)
        row_base = row_group * Int32(128)
        nr = cutlass.min(Int32(128), Int32(self.plane.storage.rows) - row_base)
        gate_base = Int64(self.plane.storage.bases) + (
            gate_expert * Int32(self.plane.storage.rows) + row_base
        ).to(Int64)
        up_base = Int64(self.plane.storage.bases) + (
            up_expert * Int32(self.plane.storage.rows) + row_base
        ).to(Int64)
        lane = Int32(cute.arch.lane_idx())
        warp_base = cute.arch.shuffle_sync(r0, Int32(0))
        span_words = (2 * row_stride) // 4
        w_loaded = Uint32(0)
        if lane < Int32(2 * span_words):
            is_up = lane >= Int32(span_words)
            w_idx = lane - Int32(span_words) if is_up else lane
            off = warp_base + (w_idx << Int32(2))
            base_off = up_base if is_up else gate_base
            if cutlass.const_expr(self.plane.storage.rows % 128 == 0):
                w_loaded = self._ld_u32(
                    (storage + base_off + off.to(Int64)).toint().to(Int64)
                )
            elif off < nr:
                w_loaded = self._ld_u32(
                    (storage + base_off + off.to(Int64)).toint().to(Int64)
                )
        packed = Uint32(0)
        for nt in cutlass.range_constexpr(2):
            r = r0 + Int32(nt * row_stride)
            word_idx = (r - warp_base) >> Int32(2)
            gw = cute.arch.shuffle_sync(w_loaded, word_idx)
            uw = cute.arch.shuffle_sync(w_loaded, word_idx + Int32(span_words))
            sh = ((r & Int32(3)) << Int32(3)).to(Uint32)
            gb = (gw >> sh) & Uint32(255)
            ub = (uw >> sh) & Uint32(255)
            if cutlass.const_expr(self.plane.storage.rows % 128 == 0):
                packed = packed | (gb << Uint32(nt * 8)) | (ub << Uint32((nt + 2) * 8))
            elif r < nr:
                packed = packed | (gb << Uint32(nt * 8)) | (ub << Uint32((nt + 2) * 8))
        return packed

    @property
    def can_tma_compact_1bit_codes(self) -> bool:
        """True when 1-bit code slices are guaranteed 16B-aligned and 16B-multiple sized."""
        return (
            self.plane.destination in (2, 3)
            and self.plane.storage.bits == 1
            and self.plane.storage.rows % 128 == 0
            and self.plane.columns % 4 == 0
            and self.plane.storage.columns % 4 == 0
            and self.plane.storage.codes % 16 == 0
            and self.plane.storage.code_bytes % 16 == 0
        )

    @cute.jit
    def compact_1bit_codes_base(self, storage, source_expert, row_group) -> Int64:
        """Compute task-invariant 64-bit global base address for one (source_expert, row_group) code table."""
        storage_u8 = cute.recast_ptr(storage, dtype=cutlass.Uint8)
        offset = (
            Int64(self.plane.storage.codes)
            + source_expert.to(Int64) * Int64(self.plane.storage.code_bytes)
            + row_group.to(Int64) * Int64(128 * self.plane.columns // 8)
        )
        return (storage_u8 + offset).toint().to(Int64)

    @cute.jit
    def stage_compact_1bit_codes_tma(
        self,
        storage,
        expert,
        target_addr,
        coordinates,
        mbar_u32,
        *,
        half_idx=None,
        l2_policy=None,
        codes_base=None,
    ):
        """Issue tid==0 1D TMA bulk copy for 16B-aligned 1-bit CSF codes under existing mbarrier."""
        assert self.can_tma_compact_1bit_codes
        section, row_group, column_group = coordinates
        if cutlass.const_expr(codes_base is not None):
            codes_ptr = codes_base + (column_group.to(Int64) << Int64(6))
        else:
            storage_u8 = cute.recast_ptr(storage, dtype=cutlass.Uint8)
            source_expert = expert * Int32(self.plane.sections) + section
            codes = (
                Int64(self.plane.storage.codes)
                + source_expert.to(Int64) * Int64(self.plane.storage.code_bytes)
                + row_group.to(Int64) * Int64(128 * self.plane.columns // 8)
                + (column_group.to(Int64) << Int64(6))
            )
            codes_ptr = (storage_u8 + codes).toint().to(Int64)
        if cutlass.const_expr(half_idx is not None):
            src = codes_ptr + (half_idx << Int32(5)).to(Int64)
            nbytes = Int32(32)
        else:
            src = codes_ptr
            nbytes = Int32(64)
        if cutlass.const_expr(l2_policy is not None):
            cp_async_bulk_g2s_mbar_l2hint(target_addr, src, nbytes, mbar_u32, l2_policy)
        else:
            cp_async_bulk_g2s_mbar(target_addr, src, nbytes, mbar_u32)

    @cute.jit
    def stage_compact_1bit_codes(
        self,
        storage,
        expert,
        target_addr,
        lane,
        coordinates,
        *,
        half_idx=None,
        l2_policy=None,
        codes_base=None,
    ):
        """Issue 1-bit code cp.async copies immediately with zero bounds dependency."""
        assert (
            self.plane.destination in (2, 3)
            and self.plane.storage.bits == 1
            and (self.plane.destination == 3 or self.plane.storage.columns % 4 == 0)
        )
        section, row_group, column_group = coordinates
        if cutlass.const_expr(self.plane.storage.rows % 128 == 0):
            nr = Int32(128)
        else:
            nr = cutlass.min(
                Int32(128), Int32(self.plane.storage.rows) - row_group * Int32(128)
            )
        if cutlass.const_expr(self.plane.columns % 4 == 0):
            nc = Int32(4)
        else:
            nc = cutlass.min(
                Int32(4), Int32(self.plane.columns) - column_group * Int32(4)
            )
        if cutlass.const_expr(codes_base is not None):
            if cutlass.const_expr(self.plane.storage.rows % 128 == 0):
                col_off = column_group.to(Int64) << Int64(6)
            else:
                col_off = (column_group * nr).to(Int64) >> Int64(1)
            codes_ptr = codes_base + col_off
        else:
            storage = cute.recast_ptr(storage, dtype=cutlass.Uint8)
            source_expert = expert * Int32(self.plane.sections) + section
            codes = (
                Int64(self.plane.storage.codes)
                + source_expert.to(Int64) * Int64(self.plane.storage.code_bytes)
                + row_group.to(Int64) * Int64(128 * self.plane.columns // 8)
                + ((column_group * nr).to(Int64) >> Int64(1))
            )
            codes_ptr = (storage + codes).toint().to(Int64)
        if cutlass.const_expr(half_idx is not None):
            if lane < Int32(2):
                src = (
                    codes_ptr
                    + (half_idx << Int32(5)).to(Int64)
                    + (lane << Int32(4)).to(Int64)
                )
                dst = target_addr + (lane << Int32(4))
                if cutlass.const_expr(l2_policy is not None):
                    cp_async4_shared_global_l2hint(dst, src, l2_policy)
                else:
                    cp_async4_shared_global(dst, src)
        else:
            code_bytes = (nr * nc) >> Int32(3)
            if cutlass.const_expr(
                self.plane.storage.rows % 64 == 0 and self.plane.columns % 2 == 0
            ):
                if lane < Int32(4) and (lane << Int32(4)) < code_bytes:
                    src = codes_ptr + (lane << Int32(4)).to(Int64)
                    dst = target_addr + (lane << Int32(4))
                    if cutlass.const_expr(l2_policy is not None):
                        cp_async4_shared_global_l2hint(dst, src, l2_policy)
                    else:
                        cp_async4_shared_global(dst, src)
            else:
                if lane < Int32(16) and (lane << Int32(2)) < code_bytes:
                    src = codes_ptr + (lane << Int32(2)).to(Int64)
                    dst = target_addr + (lane << Int32(2))
                    if cutlass.const_expr(l2_policy is not None):
                        cp_async_u32_shared_global_l2hint(dst, src, l2_policy)
                    else:
                        cp_async_u32_shared_global(dst, src)

    @cute.jit
    def stage_compact_1bit_exceptions(
        self,
        storage,
        target_addr,
        lane,
        column_group,
        *,
        bounds_smem,
        l2_policy=None,
        first_end=None,
    ):
        """Zero-STS staging of sparse exception positions and values when first < end."""
        assert (
            self.plane.destination in (2, 3)
            and self.plane.storage.bits == 1
            and (self.plane.destination == 3 or self.plane.storage.columns % 4 == 0)
        )
        storage = cute.recast_ptr(storage, dtype=cutlass.Uint8)
        if cutlass.const_expr(first_end is not None):
            first, end = first_end
        else:
            first, end = ld_shared_v2_u32(bounds_smem + (column_group << Int32(3)))
        if first < end:
            vo_lo, vo_hi = ld_shared_v2_u32(
                bounds_smem + Int32(self.compact_1bit_vo_offset)
            )
            vo = ((vo_hi.to(Uint64) << Uint64(32)) | vo_lo.to(Uint64)).to(Int64)
            value_start = vo + first.to(Int64)
            count = cutlass.min(end - first, Uint32(COMPACT_1BIT_MAX_STAGED_EXCEPTIONS))
            if lane < Int32(_COMPACT_1BIT_POS_LANES) and (
                lane.to(Uint32) << Uint32(1)
            ) < count + (first & Uint32(1)):
                src_p = (
                    storage
                    + Int64(self.plane.storage.source_records)
                    + ((first & ~Uint32(1)).to(Int64) << Int64(1))
                    + (lane.to(Int64) << Int64(2))
                ).toint()
                dst_p = (
                    target_addr + Int32(_COMPACT_1BIT_POS_OFFSET) + (lane << Int32(2))
                )
                if cutlass.const_expr(l2_policy is not None):
                    cp_async_u32_shared_global_l2hint(dst_p, src_p, l2_policy)
                else:
                    cp_async_u32_shared_global(dst_p, src_p)
            if lane < Int32(_COMPACT_1BIT_VAL_LANES) and (
                lane.to(Uint32) << Uint32(2)
            ) < count + (value_start & Int64(3)):
                src_v = (
                    storage + (value_start & ~Int64(3)) + (lane.to(Int64) << Int64(2))
                ).toint()
                dst_v = (
                    target_addr + Int32(_COMPACT_1BIT_VAL_OFFSET) + (lane << Int32(2))
                )
                if cutlass.const_expr(l2_policy is not None):
                    cp_async_u32_shared_global_l2hint(dst_v, src_v, l2_policy)
                else:
                    cp_async_u32_shared_global(dst_v, src_v)

    @cute.jit
    def stage_compact_1bit(
        self,
        storage,
        expert,
        target_addr,
        lane,
        coordinates,
        *,
        bounds_smem,
        half_idx=None,
        l2_policy=None,
        codes_base=None,
    ):
        """Zero-STS staging of 1-bit codes and sparse exceptions into a 256-byte slot.

        Layout (16-byte aligned, <= 240 B used inside 256 B aligned slot):
          [0..63]    1-bit codes (32 B when half_idx is set, else nr*nc/8 <= 64 B)
          [64..179]  up to 56 exception positions (29 x u32, only staged if first < end)
          [180..239] up to 56 exception values (15 x u32, only staged if first < end)
        """
        # Issue bounds LDS before code staging so its latency overlaps code address
        # arithmetic and LDGSTS before the exception branch tests first < end.
        first, end = ld_shared_v2_u32(bounds_smem + (coordinates[2] << Int32(3)))
        self.stage_compact_1bit_codes(
            storage,
            expert,
            target_addr,
            lane,
            coordinates,
            half_idx=half_idx,
            l2_policy=l2_policy,
            codes_base=codes_base,
        )
        self.stage_compact_1bit_exceptions(
            storage,
            target_addr,
            lane,
            coordinates[2],
            bounds_smem=bounds_smem,
            l2_policy=l2_policy,
            first_end=(first, end),
        )

    @cute.jit
    def _patch_compact_1bit_exceptions(
        self,
        storage,
        slot,
        vo_bounds_smem,
        first,
        end,
        r0,
        dst_words,
        *,
        nc,
        nc_always_4: cutlass.Constexpr,
        nc_always_even: cutlass.Constexpr,
        row_stride: cutlass.Constexpr,
        n_fragments: cutlass.Constexpr,
        branchless: cutlass.Constexpr = None,
        preloaded_vo_lo=None,
        compact_patch: cutlass.Constexpr = False,
        warp_row_lo=None,
        warp_rows: cutlass.Constexpr = None,
    ):
        """Patch register-held scale words with staged (<=56) and overflow (>56) exceptions.

        When ``compact_patch=True`` it intentionally takes precedence over ``warp_rows``
        to keep ``icache_v2`` / ``p2_compact_patch`` I-cache footprints small. When
        ``warp_rows`` is set (and ``not compact_patch``), ``warp_row_lo`` must be a
        warp-uniform multiple of ``warp_rows``.
        """
        _validate_warp_band(warp_row_lo is not None, warp_rows)
        use_branchless = (
            self.branchless
            if cutlass.const_expr(branchless is None)
            else bool(branchless)
        )
        if cutlass.const_expr(compact_patch):
            # Unified single-loop staged (idx < COMPACT_1BIT_MAX_STAGED_EXCEPTIONS) + overflow
            # patcher halves inline instruction bloat inside the hot K128 body.
            if first < end:
                vo_lo = (
                    preloaded_vo_lo
                    if cutlass.const_expr(preloaded_vo_lo is not None)
                    else ld_shared_u32(
                        vo_bounds_smem + Int32(self.compact_1bit_vo_offset)
                    )
                )
                total_count = (end - first).to(Int32)
                pos_align = (first & Uint32(1)).to(Int32)
                val_align = ((vo_lo + first) & Uint32(3)).to(Int32)
                match_mask = (n_fragments - 1) * row_stride
                vo_hi = Uint32(0)
                if total_count > Int32(COMPACT_1BIT_MAX_STAGED_EXCEPTIONS):
                    vo_hi = ld_shared_u32(
                        vo_bounds_smem + Int32(self.compact_1bit_vo_offset + 4)
                    )
                vo = ((vo_hi.to(Uint64) << Uint64(32)) | vo_lo.to(Uint64)).to(Int64)
                for idx in cutlass.range(total_count, unroll=1):
                    pos = Int32(0)
                    val_ovf = Uint32(0)
                    if idx < Int32(COMPACT_1BIT_MAX_STAGED_EXCEPTIONS):
                        pos = ld_shared_u16_zx(
                            slot
                            + Int32(_COMPACT_1BIT_POS_OFFSET)
                            + ((pos_align + idx) << Int32(1))
                        ).to(Int32)
                    else:
                        entry = first + idx.to(Uint32)
                        pos_g, val_u8 = self.plane.load_group_record(
                            storage, entry, vo, coherent=self.coherent
                        )
                        pos = pos_g
                        val_ovf = val_u8.to(Uint32)
                    if cutlass.const_expr(nc_always_4):
                        erow = pos >> Int32(2)
                        ecol = pos & Int32(3)
                    elif cutlass.const_expr(nc_always_even):
                        erow = _selp_i32_eq(
                            nc, Int32(4), pos >> Int32(2), pos >> Int32(1)
                        )
                        ecol = _selp_i32_eq(
                            nc, Int32(4), pos & Int32(3), pos & Int32(1)
                        )
                    else:
                        erow = Int32(0)
                        ecol = Int32(0)
                        if nc == Int32(4):
                            erow = pos >> Int32(2)
                            ecol = pos & Int32(3)
                        elif nc == Int32(2):
                            erow = pos >> Int32(1)
                            ecol = pos & Int32(1)
                        elif nc > Int32(0):
                            erow = pos // nc
                            ecol = pos % nc
                    diff = erow - r0
                    if (diff & ~Int32(match_mask)) == Int32(0):
                        val = val_ovf
                        if idx < Int32(COMPACT_1BIT_MAX_STAGED_EXCEPTIONS):
                            v = val_align + idx
                            val = (
                                ld_shared_u32(
                                    slot
                                    + Int32(_COMPACT_1BIT_VAL_OFFSET)
                                    + ((v >> Int32(2)) << Int32(2))
                                )
                                >> ((v & Int32(3)) << Int32(3)).to(Uint32)
                            ) & Uint32(255)
                        sh = (ecol << Int32(3)).to(Uint32)
                        clear_mask = ~(Uint32(0xFF) << sh)
                        ins = val << sh
                        if cutlass.const_expr(n_fragments == 1):
                            dst_words[0] = (dst_words[0] & clear_mask) | ins
                        elif cutlass.const_expr(use_branchless):
                            for nt in cutlass.range_constexpr(n_fragments):
                                dst_words[nt] = _selp_patch_word_eq(
                                    dst_words[nt],
                                    diff,
                                    Int32(nt * row_stride),
                                    clear_mask,
                                    ins,
                                )
                        else:
                            for nt in cutlass.range_constexpr(n_fragments):
                                if diff == Int32(nt * row_stride):
                                    dst_words[nt] = (dst_words[nt] & clear_mask) | ins
        elif cutlass.const_expr(warp_rows is not None):
            if first < end:
                lane = Int32(cute.arch.lane_idx())
                staged_count = cutlass.min(
                    end - first, Uint32(COMPACT_1BIT_MAX_STAGED_EXCEPTIONS)
                ).to(Int32)
                pos_align = (first & Uint32(1)).to(Int32)
                band_mask = ~Int32(warp_rows - 1)
                chunk_base = Int32(0)
                while chunk_base < staged_count:
                    idx = chunk_base + lane
                    my_pos = Int32(0)
                    my_hit = Int32(0)
                    if idx < staged_count and (
                        cutlass.const_expr(nc_always_4 or nc_always_even)
                        or nc > Int32(0)
                    ):
                        my_pos = ld_shared_u16_zx(
                            slot
                            + Int32(_COMPACT_1BIT_POS_OFFSET)
                            + ((pos_align + idx) << Int32(1))
                        ).to(Int32)
                        my_erow, _ = _decode_compact_1bit_pos(
                            my_pos,
                            nc,
                            nc_always_4=nc_always_4,
                            nc_always_even=nc_always_even,
                        )
                        if ((my_erow ^ warp_row_lo) & band_mask) == Int32(0):
                            my_hit = Int32(1)
                    hit_mask = cute.arch.vote_ballot_sync(my_hit != Int32(0)).to(Uint32)
                    if hit_mask != Uint32(0):
                        my_packed = Uint32(0)
                        if my_hit != Int32(0):
                            vo_lo_w = (
                                preloaded_vo_lo
                                if cutlass.const_expr(preloaded_vo_lo is not None)
                                else ld_shared_u32(
                                    vo_bounds_smem + Int32(self.compact_1bit_vo_offset)
                                )
                            )
                            v = ((vo_lo_w + first) & Uint32(3)).to(Int32) + idx
                            my_val = (
                                ld_shared_u32(
                                    slot
                                    + Int32(_COMPACT_1BIT_VAL_OFFSET)
                                    + ((v >> Int32(2)) << Int32(2))
                                )
                                >> ((v & Int32(3)) << Int32(3)).to(Uint32)
                            ) & Uint32(255)
                            my_packed = my_pos.to(Uint32) | (my_val << Uint32(16))
                        while hit_mask != Uint32(0):
                            src_lane = _ctz_u32(hit_mask)
                            hit_mask = hit_mask & (hit_mask - Uint32(1))
                            packed = cute.arch.shuffle_sync(my_packed, src_lane)
                            _apply_packed_compact_1bit_exception(
                                packed,
                                r0,
                                dst_words,
                                nc=nc,
                                nc_always_4=nc_always_4,
                                nc_always_even=nc_always_even,
                                row_stride=row_stride,
                                n_fragments=n_fragments,
                            )
                    chunk_base = chunk_base + Int32(32)
                if first + Uint32(COMPACT_1BIT_MAX_STAGED_EXCEPTIONS) < end:
                    vo_lo_ov, vo_hi_ov = ld_shared_v2_u32(
                        vo_bounds_smem + Int32(self.compact_1bit_vo_offset)
                    )
                    vo = ((vo_hi_ov.to(Uint64) << Uint64(32)) | vo_lo_ov.to(Uint64)).to(
                        Int64
                    )
                    overflow = (
                        end - first - Uint32(COMPACT_1BIT_MAX_STAGED_EXCEPTIONS)
                    ).to(Int32)
                    match_mask = (n_fragments - 1) * row_stride
                    for tail in cutlass.range(overflow, unroll=1):
                        entry = (
                            first
                            + Uint32(COMPACT_1BIT_MAX_STAGED_EXCEPTIONS)
                            + tail.to(Uint32)
                        )
                        pos, val_u8 = self.plane.load_group_record(
                            storage, entry, vo, coherent=self.coherent
                        )
                        erow, ecol = _decode_compact_1bit_pos(
                            pos,
                            nc,
                            nc_always_4=nc_always_4,
                            nc_always_even=nc_always_even,
                        )
                        diff = erow - r0
                        if (diff & ~Int32(match_mask)) == Int32(0):
                            sh = (ecol << Int32(3)).to(Uint32)
                            clear_mask = ~(Uint32(0xFF) << sh)
                            ins = val_u8.to(Uint32) << sh
                            for nt in cutlass.range_constexpr(n_fragments):
                                dst_words[nt] = _selp_patch_word_eq(
                                    dst_words[nt],
                                    diff,
                                    Int32(nt * row_stride),
                                    clear_mask,
                                    ins,
                                )
        elif cutlass.const_expr(use_branchless):
            if first < end:
                vo_lo = (
                    preloaded_vo_lo
                    if cutlass.const_expr(preloaded_vo_lo is not None)
                    else ld_shared_u32(
                        vo_bounds_smem + Int32(self.compact_1bit_vo_offset)
                    )
                )
                staged_count = cutlass.min(
                    end - first, Uint32(COMPACT_1BIT_MAX_STAGED_EXCEPTIONS)
                ).to(Int32)
                pos_align = (first & Uint32(1)).to(Int32)
                val_align = ((vo_lo + first) & Uint32(3)).to(Int32)
                match_mask = (n_fragments - 1) * row_stride
                for idx in cutlass.range(staged_count, unroll=1):
                    pos = ld_shared_u16_zx(
                        slot
                        + Int32(_COMPACT_1BIT_POS_OFFSET)
                        + ((pos_align + idx) << Int32(1))
                    ).to(Int32)
                    if cutlass.const_expr(nc_always_4):
                        erow = pos >> Int32(2)
                        ecol = pos & Int32(3)
                    elif cutlass.const_expr(nc_always_even):
                        erow = _selp_i32_eq(
                            nc, Int32(4), pos >> Int32(2), pos >> Int32(1)
                        )
                        ecol = _selp_i32_eq(
                            nc, Int32(4), pos & Int32(3), pos & Int32(1)
                        )
                    else:
                        erow = Int32(0)
                        ecol = Int32(0)
                        if nc == Int32(4):
                            erow = pos >> Int32(2)
                            ecol = pos & Int32(3)
                        elif nc == Int32(2):
                            erow = pos >> Int32(1)
                            ecol = pos & Int32(1)
                        elif nc > Int32(0):
                            erow = pos // nc
                            ecol = pos % nc
                    diff = erow - r0
                    if (diff & ~Int32(match_mask)) == Int32(0):
                        v = val_align + idx
                        val = (
                            ld_shared_u32(
                                slot
                                + Int32(_COMPACT_1BIT_VAL_OFFSET)
                                + ((v >> Int32(2)) << Int32(2))
                            )
                            >> ((v & Int32(3)) << Int32(3)).to(Uint32)
                        ) & Uint32(255)
                        sh = (ecol << Int32(3)).to(Uint32)
                        clear_mask = ~(Uint32(0xFF) << sh)
                        ins = val << sh
                        if cutlass.const_expr(n_fragments == 1):
                            dst_words[0] = (dst_words[0] & clear_mask) | ins
                        else:
                            for nt in cutlass.range_constexpr(n_fragments):
                                dst_words[nt] = _selp_patch_word_eq(
                                    dst_words[nt],
                                    diff,
                                    Int32(nt * row_stride),
                                    clear_mask,
                                    ins,
                                )
                if first + Uint32(COMPACT_1BIT_MAX_STAGED_EXCEPTIONS) < end:
                    vo_hi2 = ld_shared_u32(
                        vo_bounds_smem + Int32(self.compact_1bit_vo_offset + 4)
                    )
                    vo = ((vo_hi2.to(Uint64) << Uint64(32)) | vo_lo.to(Uint64)).to(
                        Int64
                    )
                    overflow = (
                        end - first - Uint32(COMPACT_1BIT_MAX_STAGED_EXCEPTIONS)
                    ).to(Int32)
                    for tail in cutlass.range(overflow, unroll=1):
                        entry = (
                            first
                            + Uint32(COMPACT_1BIT_MAX_STAGED_EXCEPTIONS)
                            + tail.to(Uint32)
                        )
                        pos, val_u8 = self.plane.load_group_record(
                            storage, entry, vo, coherent=self.coherent
                        )
                        if cutlass.const_expr(nc_always_4):
                            erow = pos >> Int32(2)
                            ecol = pos & Int32(3)
                        elif cutlass.const_expr(nc_always_even):
                            erow = _selp_i32_eq(
                                nc, Int32(4), pos >> Int32(2), pos >> Int32(1)
                            )
                            ecol = _selp_i32_eq(
                                nc, Int32(4), pos & Int32(3), pos & Int32(1)
                            )
                        else:
                            erow = Int32(0)
                            ecol = Int32(0)
                            if nc == Int32(4):
                                erow = pos >> Int32(2)
                                ecol = pos & Int32(3)
                            elif nc == Int32(2):
                                erow = pos >> Int32(1)
                                ecol = pos & Int32(1)
                            elif nc > Int32(0):
                                erow = pos // nc
                                ecol = pos % nc
                        diff = erow - r0
                        if (diff & ~Int32(match_mask)) == Int32(0):
                            sh = (ecol << Int32(3)).to(Uint32)
                            clear_mask = ~(Uint32(0xFF) << sh)
                            ins = val_u8.to(Uint32) << sh
                            if cutlass.const_expr(n_fragments == 1):
                                dst_words[0] = (dst_words[0] & clear_mask) | ins
                            else:
                                for nt in cutlass.range_constexpr(n_fragments):
                                    dst_words[nt] = _selp_patch_word_eq(
                                        dst_words[nt],
                                        diff,
                                        Int32(nt * row_stride),
                                        clear_mask,
                                        ins,
                                    )
        else:
            staged_count = cutlass.min(
                end - first, Uint32(COMPACT_1BIT_MAX_STAGED_EXCEPTIONS)
            ).to(Int32)
            pos_align = (first & Uint32(1)).to(Int32)
            match_mask = (n_fragments - 1) * row_stride
            for idx in cutlass.range(staged_count, unroll=1):
                pos = ld_shared_u16_zx(
                    slot
                    + Int32(_COMPACT_1BIT_POS_OFFSET)
                    + ((pos_align + idx) << Int32(1))
                ).to(Int32)
                if cutlass.const_expr(nc_always_4):
                    erow = pos >> Int32(2)
                    ecol = pos & Int32(3)
                elif cutlass.const_expr(nc_always_even):
                    erow = pos >> Int32(1)
                    ecol = pos & Int32(1)
                    if nc == Int32(4):
                        erow = pos >> Int32(2)
                        ecol = pos & Int32(3)
                else:
                    erow = Int32(0)
                    ecol = Int32(0)
                    if nc == Int32(4):
                        erow = pos >> Int32(2)
                        ecol = pos & Int32(3)
                    elif nc == Int32(2):
                        erow = pos >> Int32(1)
                        ecol = pos & Int32(1)
                    elif nc > Int32(0):
                        erow = pos // nc
                        ecol = pos % nc
                diff = erow - r0
                if (diff & ~Int32(match_mask)) == Int32(0):
                    vo_lo = ld_shared_u32(
                        vo_bounds_smem + Int32(self.compact_1bit_vo_offset)
                    )
                    v = ((vo_lo + first) & Uint32(3)).to(Int32) + idx
                    val = (
                        ld_shared_u32(
                            slot
                            + Int32(_COMPACT_1BIT_VAL_OFFSET)
                            + ((v >> Int32(2)) << Int32(2))
                        )
                        >> ((v & Int32(3)) << Int32(3)).to(Uint32)
                    ) & Uint32(255)
                    sh = (ecol << Int32(3)).to(Uint32)
                    clear_mask = ~(Uint32(0xFF) << sh)
                    ins = val << sh
                    for nt in cutlass.range_constexpr(n_fragments):
                        if diff == Int32(nt * row_stride):
                            dst_words[nt] = (dst_words[nt] & clear_mask) | ins
            if first + Uint32(COMPACT_1BIT_MAX_STAGED_EXCEPTIONS) < end:
                vo_lo2, vo_hi2 = ld_shared_v2_u32(
                    vo_bounds_smem + Int32(self.compact_1bit_vo_offset)
                )
                vo = ((vo_hi2.to(Uint64) << Uint64(32)) | vo_lo2.to(Uint64)).to(Int64)
                overflow = (
                    end - first - Uint32(COMPACT_1BIT_MAX_STAGED_EXCEPTIONS)
                ).to(Int32)
                for tail in cutlass.range(overflow, unroll=1):
                    entry = (
                        first
                        + Uint32(COMPACT_1BIT_MAX_STAGED_EXCEPTIONS)
                        + tail.to(Uint32)
                    )
                    pos, val_u8 = self.plane.load_group_record(
                        storage, entry, vo, coherent=self.coherent
                    )
                    if cutlass.const_expr(nc_always_4):
                        erow = pos >> Int32(2)
                        ecol = pos & Int32(3)
                    elif cutlass.const_expr(nc_always_even):
                        erow = pos >> Int32(1)
                        ecol = pos & Int32(1)
                        if nc == Int32(4):
                            erow = pos >> Int32(2)
                            ecol = pos & Int32(3)
                    else:
                        erow = Int32(0)
                        ecol = Int32(0)
                        if nc == Int32(4):
                            erow = pos >> Int32(2)
                            ecol = pos & Int32(3)
                        elif nc == Int32(2):
                            erow = pos >> Int32(1)
                            ecol = pos & Int32(1)
                        elif nc > Int32(0):
                            erow = pos // nc
                            ecol = pos % nc
                    diff = erow - r0
                    if (diff & ~Int32(match_mask)) == Int32(0):
                        sh = (ecol << Int32(3)).to(Uint32)
                        clear_mask = ~(Uint32(0xFF) << sh)
                        ins = val_u8.to(Uint32) << sh
                        for nt in cutlass.range_constexpr(n_fragments):
                            if diff == Int32(nt * row_stride):
                                dst_words[nt] = (dst_words[nt] & clear_mask) | ins

    @cute.jit
    def decode_compact_1bit_words(
        self,
        storage,
        slot,
        bounds_smem,
        column_group,
        bases_packed,
        r0,
        dst_words,
        *,
        row_stride: cutlass.Constexpr,
        n_fragments: cutlass.Constexpr,
        half_offset=None,
        nr=None,
        base_byte_offset: cutlass.Constexpr = 0,
        aligned_v4_codes: cutlass.Constexpr = False,
        aligned_v2_codes: cutlass.Constexpr = False,
        hoist_bounds: cutlass.Constexpr = True,
        branchless: cutlass.Constexpr = None,
        compact_patch: cutlass.Constexpr = False,
        warp_row_lo=None,
        warp_rows: cutlass.Constexpr = None,
    ):
        """Reconstruct a lane's scale words directly in registers without SMEM scratch or sync.

        ``compact_patch=True`` takes precedence over ``warp_rows``; when the warp-ballot
        path is active (``warp_rows is not None and not compact_patch``), ``warp_row_lo``
        must be a warp-uniform multiple of ``warp_rows`` in full group-row coordinates
        (i.e. including ``half_offset``).
        """
        assert (
            self.plane.destination in (2, 3)
            and self.plane.storage.bits == 1
            and (self.plane.destination == 3 or self.plane.storage.columns % 4 == 0)
        )
        assert (
            n_fragments in (1, 2, 4)
            and row_stride > 0
            and (row_stride & (row_stride - 1)) == 0
        )
        _validate_warp_band(warp_row_lo is not None, warp_rows)
        storage = cute.recast_ptr(storage, dtype=cutlass.Uint8)
        local_r0 = (
            r0 - half_offset if cutlass.const_expr(half_offset is not None) else r0
        )
        nc_always_4 = self.plane.columns % 4 == 0
        nc_always_even = self.plane.columns % 2 == 0
        nc = (
            Int32(4)
            if cutlass.const_expr(nc_always_4)
            else cutlass.min(
                Int32(4), Int32(self.plane.columns) - column_group * Int32(4)
            )
        )

        # Issue bounds LDS before code LDS when register headroom permits so both
        # overlap in flight; register-tight kernels set hoist_bounds=False.
        first, end = Uint32(0), Uint32(0)
        if cutlass.const_expr(hoist_bounds):
            first, end = ld_shared_v2_u32(bounds_smem + (column_group << Int32(3)))
        if cutlass.const_expr(nc_always_4):
            nibble_shift = ((local_r0 & Int32(7)) << Int32(2)).to(Uint32)
            base_word_idx = local_r0 >> Int32(3)
            if cutlass.const_expr(
                aligned_v4_codes and n_fragments == 4 and row_stride == 8
            ):
                c0, c1, c2, c3 = ld_shared_v4_u32(slot + (base_word_idx << Int32(2)))
                code_arr = (c0, c1, c2, c3)
                for nt in cutlass.range_constexpr(4):
                    nib = _bfe_u32_4bit(code_arr[nt], nibble_shift)
                    off = (nib * Uint32(0x00204081)) & Uint32(0x01010101)
                    b_sel = (base_byte_offset + nt) * 0x1111
                    w = byte_perm(bases_packed, Uint32(0), Int32(b_sel)) + off
                    if cutlass.const_expr(nr is not None):
                        if r0 + Int32(nt * row_stride) >= nr:
                            w = Uint32(0)
                    dst_words[nt] = w
            elif cutlass.const_expr(
                aligned_v2_codes and n_fragments == 2 and row_stride == 8
            ):
                c0, c1 = ld_shared_v2_u32(slot + (base_word_idx << Int32(2)))
                code_arr = (c0, c1)
                for nt in cutlass.range_constexpr(2):
                    nib = _bfe_u32_4bit(code_arr[nt], nibble_shift)
                    off = (nib * Uint32(0x00204081)) & Uint32(0x01010101)
                    b_sel = (base_byte_offset + nt) * 0x1111
                    w = byte_perm(bases_packed, Uint32(0), Int32(b_sel)) + off
                    if cutlass.const_expr(nr is not None):
                        if r0 + Int32(nt * row_stride) >= nr:
                            w = Uint32(0)
                    dst_words[nt] = w
            else:
                for nt in cutlass.range_constexpr(n_fragments):
                    cword = ld_shared_u32(
                        slot
                        + ((base_word_idx + Int32(nt * (row_stride // 8))) << Int32(2))
                    )
                    nib = _bfe_u32_4bit(cword, nibble_shift)
                    off = (nib * Uint32(0x00204081)) & Uint32(0x01010101)
                    b_sel = (base_byte_offset + nt) * 0x1111
                    w = byte_perm(bases_packed, Uint32(0), Int32(b_sel)) + off
                    if cutlass.const_expr(nr is not None):
                        if r0 + Int32(nt * row_stride) >= nr:
                            w = Uint32(0)
                    dst_words[nt] = w
        else:
            if nc == Int32(4):
                nibble_shift = ((local_r0 & Int32(7)) << Int32(2)).to(Uint32)
                base_word_idx = local_r0 >> Int32(3)
                if cutlass.const_expr(
                    aligned_v4_codes and n_fragments == 4 and row_stride == 8
                ):
                    c0, c1, c2, c3 = ld_shared_v4_u32(
                        slot + (base_word_idx << Int32(2))
                    )
                    code_arr = (c0, c1, c2, c3)
                    for nt in cutlass.range_constexpr(4):
                        nib = _bfe_u32_4bit(code_arr[nt], nibble_shift)
                        off = (nib * Uint32(0x00204081)) & Uint32(0x01010101)
                        b_sel = (base_byte_offset + nt) * 0x1111
                        w = byte_perm(bases_packed, Uint32(0), Int32(b_sel)) + off
                        if cutlass.const_expr(nr is not None):
                            if r0 + Int32(nt * row_stride) >= nr:
                                w = Uint32(0)
                        dst_words[nt] = w
                else:
                    for nt in cutlass.range_constexpr(n_fragments):
                        cword = ld_shared_u32(
                            slot
                            + (
                                (base_word_idx + Int32(nt * (row_stride // 8)))
                                << Int32(2)
                            )
                        )
                        nib = _bfe_u32_4bit(cword, nibble_shift)
                        off = (nib * Uint32(0x00204081)) & Uint32(0x01010101)
                        b_sel = (base_byte_offset + nt) * 0x1111
                        w = byte_perm(bases_packed, Uint32(0), Int32(b_sel)) + off
                        if cutlass.const_expr(nr is not None):
                            if r0 + Int32(nt * row_stride) >= nr:
                                w = Uint32(0)
                        dst_words[nt] = w
            elif nc == Int32(2):
                if cutlass.const_expr(
                    aligned_v4_codes and n_fragments == 4 and row_stride == 8
                ):
                    lo, hi = ld_shared_v2_u32(
                        slot + ((local_r0 >> Int32(4)) << Int32(2))
                    )
                    q_shift = ((local_r0 & Int32(7)) << Int32(1)).to(Uint32)
                    c_arr = (
                        (lo >> q_shift) & Uint32(3),
                        (lo >> (q_shift + Uint32(16))) & Uint32(3),
                        (hi >> q_shift) & Uint32(3),
                        (hi >> (q_shift + Uint32(16))) & Uint32(3),
                    )
                    for nt in cutlass.range_constexpr(4):
                        off = (c_arr[nt] * Uint32(0x00204081)) & Uint32(0x01010101)
                        b_sel = 0x4400 + (base_byte_offset + nt) * 0x0011
                        w = byte_perm(bases_packed, Uint32(0), Int32(b_sel)) + off
                        if cutlass.const_expr(nr is not None):
                            if r0 + Int32(nt * row_stride) >= nr:
                                w = Uint32(0)
                        dst_words[nt] = w
                else:
                    for nt in cutlass.range_constexpr(n_fragments):
                        lr = local_r0 + Int32(nt * row_stride)
                        cword = ld_shared_u32(slot + ((lr >> Int32(4)) << Int32(2)))
                        c2 = (
                            cword >> ((lr & Int32(15)) << Int32(1)).to(Uint32)
                        ) & Uint32(3)
                        off = (c2 * Uint32(0x00204081)) & Uint32(0x01010101)
                        b_sel = 0x4400 + (base_byte_offset + nt) * 0x0011
                        w = byte_perm(bases_packed, Uint32(0), Int32(b_sel)) + off
                        if cutlass.const_expr(nr is not None):
                            if r0 + Int32(nt * row_stride) >= nr:
                                w = Uint32(0)
                        dst_words[nt] = w
            elif cutlass.const_expr(nc_always_even):
                for nt in cutlass.range_constexpr(n_fragments):
                    dst_words[nt] = Uint32(0)
            else:
                for nt in cutlass.range_constexpr(n_fragments):
                    w = Uint32(0)
                    if nc > Int32(0):
                        lr = local_r0 + Int32(nt * row_stride)
                        field = lr * nc
                        shift = field & Int32(31)
                        codes = ld_shared_u32(
                            slot + ((field >> Int32(5)) << Int32(2))
                        ) >> shift.to(Uint32)
                        if shift + nc > Int32(32):
                            codes = codes | (
                                ld_shared_u32(
                                    slot + ((field >> Int32(5)) << Int32(2)) + Int32(4)
                                )
                                << (Int32(32) - shift).to(Uint32)
                            )
                        codes = codes & ((Uint32(1) << nc.to(Uint32)) - Uint32(1))
                        off = (codes * Uint32(0x00204081)) & Uint32(0x01010101)
                        b_byte = (
                            bases_packed >> Uint32((base_byte_offset + nt) * 8)
                        ) & Uint32(255)
                        w = (
                            b_byte
                            * (
                                Uint32(0x01010101)
                                >> ((Int32(4) - nc) * Int32(8)).to(Uint32)
                            )
                            + off
                        )
                        if cutlass.const_expr(nr is not None):
                            if r0 + Int32(nt * row_stride) >= nr:
                                w = Uint32(0)
                    dst_words[nt] = w

        if cutlass.const_expr(not hoist_bounds):
            first, end = ld_shared_v2_u32(bounds_smem + (column_group << Int32(3)))
        if first < end:
            self._patch_compact_1bit_exceptions(
                storage,
                slot,
                bounds_smem,
                first,
                end,
                r0,
                dst_words,
                nc=nc,
                nc_always_4=nc_always_4,
                nc_always_even=nc_always_even,
                row_stride=row_stride,
                n_fragments=n_fragments,
                branchless=branchless,
                compact_patch=compact_patch,
                warp_row_lo=warp_row_lo,
                warp_rows=warp_rows,
            )

    @cute.jit
    def decode_compact_1bit_pair_words(
        self,
        storage,
        gate_slot,
        up_slot,
        gate_bounds_smem,
        column_group,
        pair_bases_packed,
        local_r0,
        half_offset,
        gate_words,
        up_words,
        *,
        branchless: cutlass.Constexpr = None,
        compact_patch: cutlass.Constexpr = False,
        warp_row_lo=None,
        warp_rows: cutlass.Constexpr = None,
    ):
        """Interleaved 1-bit decode for N64 Phase1 gate+up pair (2 rows each, stride 8).

        ``compact_patch=True`` takes precedence over ``warp_rows``; when the warp-ballot
        path is active (``warp_rows is not None and not compact_patch``), ``warp_row_lo``
        must be a warp-uniform multiple of ``warp_rows`` in full group-row coordinates
        (i.e. including ``half_offset``).
        """
        assert (
            self.plane.destination in (2, 3)
            and self.plane.storage.bits == 1
            and self.plane.columns % 4 == 0
            and self.plane.storage.columns % 4 == 0
        )
        _validate_warp_band(warp_row_lo is not None, warp_rows)
        storage = cute.recast_ptr(storage, dtype=cutlass.Uint8)
        up_bounds_smem = gate_bounds_smem + Int32(self.compact_1bit_bounds_bytes)
        nibble_shift = ((local_r0 & Int32(7)) << Int32(2)).to(Uint32)
        code_byte_off = (local_r0 >> Int32(3)) << Int32(2)

        # Issue all 4 LDS.64 loads back-to-back to maximize LSU ILP.
        gc0, gc1 = ld_shared_v2_u32(gate_slot + code_byte_off)
        uc0, uc1 = ld_shared_v2_u32(up_slot + code_byte_off)
        gf, ge = ld_shared_v2_u32(gate_bounds_smem + (column_group << Int32(3)))
        uf, ue = ld_shared_v2_u32(up_bounds_smem + (column_group << Int32(3)))

        gn0 = _bfe_u32_4bit(gc0, nibble_shift)
        gn1 = _bfe_u32_4bit(gc1, nibble_shift)
        un0 = _bfe_u32_4bit(uc0, nibble_shift)
        un1 = _bfe_u32_4bit(uc1, nibble_shift)

        gate_words[0] = byte_perm(pair_bases_packed, Uint32(0), Int32(0x0000)) + (
            (gn0 * Uint32(0x00204081)) & Uint32(0x01010101)
        )
        gate_words[1] = byte_perm(pair_bases_packed, Uint32(0), Int32(0x1111)) + (
            (gn1 * Uint32(0x00204081)) & Uint32(0x01010101)
        )
        up_words[0] = byte_perm(pair_bases_packed, Uint32(0), Int32(0x2222)) + (
            (un0 * Uint32(0x00204081)) & Uint32(0x01010101)
        )
        up_words[1] = byte_perm(pair_bases_packed, Uint32(0), Int32(0x3333)) + (
            (un1 * Uint32(0x00204081)) & Uint32(0x01010101)
        )

        # Cold non-unrolled staged exception patcher; direct gf/uf branches avoid loop overhead.
        use_branchless = (
            self.branchless
            if cutlass.const_expr(branchless is None)
            else bool(branchless)
        )
        if ((ge - gf) | (ue - uf)) != Uint32(0):
            r0 = half_offset + local_r0
            if cutlass.const_expr(warp_rows is not None and not compact_patch):
                g_count = ge - gf
                u_count = ue - uf
                if g_count <= Uint32(16) and u_count <= Uint32(16):
                    lane = Int32(cute.arch.lane_idx())
                    is_up = lane >= Int32(16)
                    sub_lane = lane & Int32(15)
                    sec_first = uf if is_up else gf
                    sec_count = (u_count if is_up else g_count).to(Int32)
                    sec_slot = up_slot if is_up else gate_slot
                    my_pos = Int32(0)
                    my_hit = Int32(0)
                    if sub_lane < sec_count:
                        pos_align = (sec_first & Uint32(1)).to(Int32)
                        my_pos = ld_shared_u16_zx(
                            sec_slot
                            + Int32(_COMPACT_1BIT_POS_OFFSET)
                            + ((pos_align + sub_lane) << Int32(1))
                        ).to(Int32)
                        if (
                            ((my_pos >> Int32(2)) ^ warp_row_lo) & ~Int32(warp_rows - 1)
                        ) == Int32(0):
                            my_hit = Int32(1)
                    hit_mask = cute.arch.vote_ballot_sync(my_hit != Int32(0)).to(Uint32)
                    if hit_mask != Uint32(0):
                        my_packed = Uint32(0)
                        if my_hit != Int32(0):
                            vo_lo_p = ld_shared_u32(
                                gate_bounds_smem + Int32(self.compact_1bit_vo_offset)
                            )
                            v = ((vo_lo_p + sec_first) & Uint32(3)).to(Int32) + sub_lane
                            my_val = (
                                ld_shared_u32(
                                    sec_slot
                                    + Int32(_COMPACT_1BIT_VAL_OFFSET)
                                    + ((v >> Int32(2)) << Int32(2))
                                )
                                >> ((v & Int32(3)) << Int32(3)).to(Uint32)
                            ) & Uint32(255)
                            my_packed = my_pos.to(Uint32) | (my_val << Uint32(16))
                        g_mask = hit_mask & Uint32(0xFFFF)
                        while g_mask != Uint32(0):
                            src = _ctz_u32(g_mask)
                            g_mask = g_mask & (g_mask - Uint32(1))
                            packed = cute.arch.shuffle_sync(my_packed, src)
                            _apply_packed_compact_1bit_exception(
                                packed,
                                r0,
                                gate_words,
                                nc=Int32(4),
                                nc_always_4=True,
                                nc_always_even=True,
                                row_stride=8,
                                n_fragments=2,
                            )
                        u_mask = hit_mask >> Uint32(16)
                        while u_mask != Uint32(0):
                            src = _ctz_u32(u_mask) + Int32(16)
                            u_mask = u_mask & (u_mask - Uint32(1))
                            packed = cute.arch.shuffle_sync(my_packed, src)
                            _apply_packed_compact_1bit_exception(
                                packed,
                                r0,
                                up_words,
                                nc=Int32(4),
                                nc_always_4=True,
                                nc_always_even=True,
                                row_stride=8,
                                n_fragments=2,
                            )
                else:
                    if gf < ge:
                        self._patch_compact_1bit_exceptions(
                            storage,
                            gate_slot,
                            gate_bounds_smem,
                            gf,
                            ge,
                            r0,
                            gate_words,
                            nc=Int32(4),
                            nc_always_4=True,
                            nc_always_even=True,
                            row_stride=8,
                            n_fragments=2,
                            branchless=use_branchless,
                            warp_row_lo=warp_row_lo,
                            warp_rows=warp_rows,
                        )
                    if uf < ue:
                        self._patch_compact_1bit_exceptions(
                            storage,
                            up_slot,
                            gate_bounds_smem,
                            uf,
                            ue,
                            r0,
                            up_words,
                            nc=Int32(4),
                            nc_always_4=True,
                            nc_always_even=True,
                            row_stride=8,
                            n_fragments=2,
                            branchless=use_branchless,
                            warp_row_lo=warp_row_lo,
                            warp_rows=warp_rows,
                        )
            else:
                shared_vo_lo = None
                if cutlass.const_expr(use_branchless):
                    shared_vo_lo = ld_shared_u32(
                        gate_bounds_smem + Int32(self.compact_1bit_vo_offset)
                    )
                if cutlass.const_expr(compact_patch):
                    # Fold gate+up exception patching into a single non-unrolled
                    # 2-iteration loop so P1_CSF emits 1 compact patcher per
                    # compute_m rung instead of 2 duplicated copies.
                    cur_words = cute.make_rmem_tensor((2,), Uint32)
                    for p in cutlass.range(2, unroll=1):
                        is_gate = p == Int32(0)
                        cur_slot = gate_slot if is_gate else up_slot
                        cur_f = gf if is_gate else uf
                        cur_e = ge if is_gate else ue
                        if cur_f < cur_e:
                            cur_words[0] = gate_words[0] if is_gate else up_words[0]
                            cur_words[1] = gate_words[1] if is_gate else up_words[1]
                            self._patch_compact_1bit_exceptions(
                                storage,
                                cur_slot,
                                gate_bounds_smem,
                                cur_f,
                                cur_e,
                                r0,
                                cur_words,
                                nc=Int32(4),
                                nc_always_4=True,
                                nc_always_even=True,
                                row_stride=8,
                                n_fragments=2,
                                branchless=use_branchless,
                                preloaded_vo_lo=shared_vo_lo,
                                compact_patch=True,
                            )
                            if is_gate:
                                gate_words[0] = cur_words[0]
                                gate_words[1] = cur_words[1]
                            else:
                                up_words[0] = cur_words[0]
                                up_words[1] = cur_words[1]
                else:
                    if gf < ge:
                        self._patch_compact_1bit_exceptions(
                            storage,
                            gate_slot,
                            gate_bounds_smem,
                            gf,
                            ge,
                            r0,
                            gate_words,
                            nc=Int32(4),
                            nc_always_4=True,
                            nc_always_even=True,
                            row_stride=8,
                            n_fragments=2,
                            branchless=use_branchless,
                            preloaded_vo_lo=shared_vo_lo,
                        )
                    if uf < ue:
                        self._patch_compact_1bit_exceptions(
                            storage,
                            up_slot,
                            gate_bounds_smem,
                            uf,
                            ue,
                            r0,
                            up_words,
                            nc=Int32(4),
                            nc_always_4=True,
                            nc_always_even=True,
                            row_stride=8,
                            n_fragments=2,
                            branchless=use_branchless,
                            preloaded_vo_lo=shared_vo_lo,
                        )

    @cute.jit
    def expand_warp_rows(self, storage, slot, rows, warp, lane, value_offset=None):
        """Rebuild one warp's 32 rows of a staged row-major slot into ``rows``.

        Each lane reconstructs one row's scale word from the staged codes and bases;
        the warp then applies the slot's exception records that fall in its rows. Only
        the reconstructing warp reads its rows, so a warp barrier publishes them and the
        staged slot is left unchanged.
        """
        assert (
            self.plane.destination in (2, 3)
            and self.plane.storage.bits == 1
            and (self.plane.destination == 3 or self.plane.storage.columns % 4 == 0)
        )
        storage = cute.recast_ptr(storage, dtype=cutlass.Uint8)
        group = ld_shared_u32(slot + Int32(500)).to(Int32)
        source_group = group % Int32(self.plane.storage.groups)
        nr = cutlass.min(
            Int32(128),
            Int32(self.plane.storage.rows)
            - source_group // Int32(self.plane.storage.column_groups) * Int32(128),
        )
        if cutlass.const_expr(self.plane.columns % 4 == 0):
            nc = Int32(4)
        else:
            nc = cutlass.min(
                Int32(4),
                Int32(self.plane.columns)
                - source_group % Int32(self.plane.storage.column_groups) * Int32(4),
            )
        row = warp * Int32(32) + lane
        word = Uint32(0)
        if row < nr:
            base = (
                ld_shared_u32(slot + Int32(256) + ((row >> Int32(2)) << Int32(2)))
                >> ((row & Int32(3)) << Int32(3)).to(Uint32)
            ) & Uint32(255)
            if nc == Int32(4):
                codes = (
                    ld_shared_u32(slot + ((row >> Int32(3)) << Int32(2)))
                    >> ((row & Int32(7)) << Int32(2)).to(Uint32)
                ) & Uint32(15)
                codes = (codes * Uint32(0x00204081)) & Uint32(0x01010101)
                word = base * Uint32(0x01010101) + codes
            else:
                field = row * nc
                shift = field & Int32(31)
                codes = ld_shared_u32(slot + ((field >> Int32(5)) << Int32(2))) >> (
                    shift.to(Uint32)
                )
                if shift + nc > Int32(32):
                    codes |= ld_shared_u32(
                        slot + ((field >> Int32(5)) << Int32(2)) + Int32(4)
                    ) << (Int32(32) - shift).to(Uint32)
                codes &= (Uint32(1) << nc.to(Uint32)) - Uint32(1)
                codes = (codes * Uint32(0x00204081)) & Uint32(0x01010101)
                word = (
                    base
                    * (Uint32(0x01010101) >> ((Int32(4) - nc) * Int32(8)).to(Uint32))
                    + codes
                )
        st_shared_u32(rows + (row << Int32(2)), word)
        cute.arch.sync_warp()
        first = ld_shared_u32(slot + Int32(384))
        end = ld_shared_u32(slot + Int32(388))
        if first + lane.to(Uint32) < end:
            p = (first & Uint32(1)).to(Int32) + lane
            position = (
                (
                    ld_shared_u32(slot + Int32(392) + ((p >> Int32(1)) << Int32(2)))
                    >> ((p & Int32(1)) << Int32(4)).to(Uint32)
                )
                & Uint32(65535)
            ).to(Int32)
            v = ld_shared_u32(slot + Int32(496)).to(Int32) + lane
            value = (
                ld_shared_u32(slot + Int32(460) + ((v >> Int32(2)) << Int32(2)))
                >> ((v & Int32(3)) << Int32(3)).to(Uint32)
            ) & Uint32(255)
            erow = position >> Int32(2)
            ecol = position & Int32(3)
            if nc != Int32(4):
                erow = position // nc
                ecol = position % nc
            if (erow >> Int32(5)) == warp:
                st_shared_u8(
                    rows + (erow << Int32(2)) + ecol,
                    value.to(cutlass.Uint8),
                )
        if first + Uint32(32) < end:
            vo = (
                value_offset
                if cutlass.const_expr(value_offset is not None)
                else self.plane.group_value_offset(storage, coherent=self.coherent)
            )
            entry = first + Uint32(32) + lane.to(Uint32)
            while entry < end:
                position, value = self.plane.load_group_record(
                    storage, entry, vo, coherent=self.coherent
                )
                erow = position >> Int32(2)
                ecol = position & Int32(3)
                if nc != Int32(4):
                    erow = position // nc
                    ecol = position % nc
                if (erow >> Int32(5)) == warp:
                    st_shared_u8(rows + (erow << Int32(2)) + ecol, value)
                entry += Uint32(32)
        cute.arch.sync_warp()

    @cute.jit
    def expand_warp_half_pair(
        self,
        storage,
        gate_slot,
        up_slot,
        dst_warp_rows,
        half_idx,
        warp,
        lane,
        value_offset=None,
    ):
        """Rebuild one warp's 16 gate + 16 up rows for N64 without CTA sync.

        Lanes 0..15 reconstruct 16 gate rows into ``dst_warp_rows[0:64]`` and
        lanes 16..31 reconstruct 16 up rows into ``dst_warp_rows[64:128]``.
        Requires 1-bit row-major destination=3 CSF with columns divisible by 4.
        """
        assert (
            self.plane.destination in (2, 3)
            and self.plane.storage.bits == 1
            and self.plane.columns % 4 == 0
            and self.plane.storage.columns % 4 == 0
        )
        storage = cute.recast_ptr(storage, dtype=cutlass.Uint8)
        proj = lane >> Int32(4)
        r_local = lane & Int32(15)
        row_start = (half_idx << Int32(6)) + (warp << Int32(4))
        row = row_start + r_local
        slot = gate_slot
        if proj != Int32(0):
            slot = up_slot
        codes = (
            ld_shared_u32(slot + ((row >> Int32(3)) << Int32(2)))
            >> ((row & Int32(7)) << Int32(2)).to(Uint32)
        ) & Uint32(15)
        codes = (codes * Uint32(0x00204081)) & Uint32(0x01010101)
        base = (
            ld_shared_u32(slot + Int32(256) + ((row >> Int32(2)) << Int32(2)))
            >> ((row & Int32(3)) << Int32(3)).to(Uint32)
        ) & Uint32(255)
        word = base * Uint32(0x01010101) + codes
        st_shared_u32(dst_warp_rows + (lane << Int32(2)), word)
        cute.arch.sync_warp()
        for p in cutlass.range_constexpr(2):
            pslot = gate_slot if cutlass.const_expr(p == 0) else up_slot
            pdst = dst_warp_rows + Int32(p * 64)
            first = ld_shared_u32(pslot + Int32(384))
            end = ld_shared_u32(pslot + Int32(388))
            if first + lane.to(Uint32) < end:
                idx_p = (first & Uint32(1)).to(Int32) + lane
                position = (
                    (
                        ld_shared_u32(
                            pslot + Int32(392) + ((idx_p >> Int32(1)) << Int32(2))
                        )
                        >> ((idx_p & Int32(1)) << Int32(4)).to(Uint32)
                    )
                    & Uint32(65535)
                ).to(Int32)
                v = ld_shared_u32(pslot + Int32(496)).to(Int32) + lane
                value = (
                    ld_shared_u32(pslot + Int32(460) + ((v >> Int32(2)) << Int32(2)))
                    >> ((v & Int32(3)) << Int32(3)).to(Uint32)
                ) & Uint32(255)
                erow = position >> Int32(2)
                ecol = position & Int32(3)
                local_r = erow - row_start
                if local_r >= Int32(0) and local_r < Int32(16):
                    st_shared_u8(
                        pdst + (local_r << Int32(2)) + ecol,
                        value.to(cutlass.Uint8),
                    )
            if first + Uint32(32) < end:
                vo = (
                    value_offset
                    if cutlass.const_expr(value_offset is not None)
                    else self.plane.group_value_offset(storage, coherent=self.coherent)
                )
                entry = first + Uint32(32) + lane.to(Uint32)
                while entry < end:
                    position, value = self.plane.load_group_record(
                        storage, entry, vo, coherent=self.coherent
                    )
                    erow = position >> Int32(2)
                    ecol = position & Int32(3)
                    local_r = erow - row_start
                    if local_r >= Int32(0) and local_r < Int32(16):
                        st_shared_u8(pdst + (local_r << Int32(2)) + ecol, value)
                    entry += Uint32(32)
        cute.arch.sync_warp()

    @cute.jit
    def stage_compressed(
        self,
        storage,
        expert,
        group,
        target,
        lane,
        bounds=None,
        value_offset=None,
        base_word=None,
        coordinates=None,
        l2_policy=None,
    ):
        """Stage codes, bases and the first 32 exceptions in a 512-byte slot.

        Callers publish the asynchronous copies before reconstructing the slot.
        Dense exception tails remain in the resident payload. Optional coordinates
        contain the section, row group and column group matching ``group``.

        When ``bounds is None``, lane 0 loads ``group_record_bounds`` and broadcasts
        via ``shuffle_sync``; callers must enter with a full 32-lane convergent warp
        and warp-uniform ``group``/``valid``.
        """
        storage = cute.recast_ptr(storage, dtype=cutlass.Uint8)
        fast_1bit_d3 = self._fast_1bit_d3
        if cutlass.const_expr(coordinates is not None):
            section, row_group, column_group = coordinates
            source_expert = expert * Int32(self.plane.sections) + section
            source_group = (
                row_group * Int32(self.plane.storage.column_groups) + column_group
            )
        else:
            source_expert = expert * Int32(self.plane.sections) + group // Int32(
                self.plane.storage.groups
            )
            source_group = group % Int32(self.plane.storage.groups)
            row_group = source_group // Int32(self.plane.storage.column_groups)
            column_group = source_group % Int32(self.plane.storage.column_groups)
        if cutlass.const_expr(fast_1bit_d3):
            nr = Int32(128)
            nc = Int32(4)
        else:
            nr = cutlass.min(
                Int32(128), Int32(self.plane.storage.rows) - row_group * Int32(128)
            )
            nc = cutlass.min(
                Int32(4), Int32(self.plane.columns) - column_group * Int32(4)
            )
        valid = group < Int32(self.plane.storage.groups * self.plane.sections)
        first, end = Uint32(0), Uint32(0)
        if valid:
            if cutlass.const_expr(bounds is not None):
                first, end = bounds
            else:
                if lane == Int32(0):
                    first, end = self.plane.group_record_bounds(
                        storage, source_expert, source_group, coherent=self.coherent
                    )
                first = Uint32(cute.arch.shuffle_sync(first, 0))
                end = Uint32(cute.arch.shuffle_sync(end, 0))
        address = target.toint().to(Int32)
        if cutlass.const_expr(value_offset is None):
            value_offset = self.plane.group_value_offset(
                storage, coherent=self.coherent
            )
        value_start = value_offset + first.to(Int64)
        if lane == Int32(0):
            st_shared_u32(address + Int32(384), first)
            st_shared_u32(address + Int32(388), end)
            st_shared_u32(address + Int32(496), (value_start & Int64(3)).to(Uint32))
            st_shared_u32(address + Int32(500), group.to(Uint32))
        if cutlass.const_expr(fast_1bit_d3):
            codes = (
                Int64(self.plane.storage.codes)
                + source_expert.to(Int64) * Int64(self.plane.storage.code_bytes)
                + row_group.to(Int64) * Int64(16 * self.plane.columns)
                + column_group.to(Int64) * Int64(64)
            )
        else:
            codes = (
                Int64(self.plane.storage.codes)
                + source_expert.to(Int64) * Int64(self.plane.storage.code_bytes)
                + row_group.to(Int64)
                * Int64(128 * self.plane.columns * self.plane.storage.bits // 8)
                + (column_group * nr).to(Int64)
                * Int64(self.plane.storage.bits)
                // Int64(2)
            )
        bases = Int64(self.plane.storage.bases) + (
            source_expert * Int32(self.plane.storage.rows) + row_group * Int32(128)
        ).to(Int64)
        if cutlass.const_expr(l2_policy is None):
            l2_policy = create_l2_evict_first_policy()
        if cutlass.const_expr(fast_1bit_d3):
            if lane < Int32(4):
                if valid:
                    src_c = (storage + codes + (lane << Int32(4)).to(Int64)).toint()
                    dst_c = address + (lane << Int32(4))
                    cp_async4_shared_global_l2hint(dst_c, src_c, l2_policy)
                else:
                    st_shared_v4_u32(
                        address + (lane << Int32(4)),
                        Uint32(0),
                        Uint32(0),
                        Uint32(0),
                        Uint32(0),
                    )
        else:
            if lane < Int32(16):
                if valid and lane * Int32(16) < nr * nc * Int32(
                    self.plane.storage.bits
                ) // Int32(8):
                    src_c = (storage + codes + lane.to(Int64) * Int64(16)).toint()
                    dst_c = address + lane * Int32(16)
                    cp_async4_shared_global_l2hint(dst_c, src_c, l2_policy)
                else:
                    st_shared_v4_u32(
                        address + lane * Int32(16),
                        Uint32(0),
                        Uint32(0),
                        Uint32(0),
                        Uint32(0),
                    )
        if cutlass.const_expr(base_word is not None):
            if lane < Int32(32):
                word = Uint32(0)
                if valid:
                    word = base_word
                st_shared_u32(address + Int32(256) + (lane << Int32(2)), word)
        else:
            if lane < Int32(8):
                if cutlass.const_expr(fast_1bit_d3):
                    if valid:
                        src_b = (storage + bases + (lane << Int32(4)).to(Int64)).toint()
                        dst_b = address + Int32(256) + (lane << Int32(4))
                        cp_async4_shared_global_l2hint(dst_b, src_b, l2_policy)
                    else:
                        st_shared_v4_u32(
                            address + Int32(256) + (lane << Int32(4)),
                            Uint32(0),
                            Uint32(0),
                            Uint32(0),
                            Uint32(0),
                        )
                elif valid and lane * Int32(16) < nr:
                    src_b = (storage + bases + lane.to(Int64) * Int64(16)).toint()
                    dst_b = address + Int32(256) + lane * Int32(16)
                    cp_async4_shared_global_l2hint(dst_b, src_b, l2_policy)
                else:
                    st_shared_v4_u32(
                        address + Int32(256) + lane * Int32(16),
                        Uint32(0),
                        Uint32(0),
                        Uint32(0),
                        Uint32(0),
                    )
        if first < end:
            count = cutlass.min(end - first, Uint32(32))
            if lane < Int32(17) and (lane.to(Uint32) << Uint32(1)) < count + (
                first & Uint32(1)
            ):
                src_p = (
                    storage
                    + Int64(self.plane.storage.source_records)
                    + ((first & ~Uint32(1)).to(Int64) << Int64(1))
                    + (lane.to(Int64) << Int64(2))
                ).toint()
                dst_p = address + Int32(392) + (lane << Int32(2))
                cp_async_u32_shared_global_l2hint(dst_p, src_p, l2_policy)
            if lane < Int32(9) and (lane.to(Uint32) << Uint32(2)) < count + (
                value_start & Int64(3)
            ):
                src_v = (
                    storage + (value_start & ~Int64(3)) + (lane.to(Int64) << Int64(2))
                ).toint()
                dst_v = address + Int32(460) + (lane << Int32(2))
                cp_async_u32_shared_global_l2hint(dst_v, src_v, l2_policy)

    @cute.jit
    def expand_compressed(
        self, storage, group, target, lane, value_offset=None, base_word=None
    ):
        """Reconstruct a ready compact slot and synchronize the decoding warp."""
        storage = cute.recast_ptr(storage, dtype=cutlass.Uint8)
        address = target.toint().to(Int32)
        if cutlass.const_expr(self._fast_1bit_d3):
            first = ld_shared_u32(address + Int32(384))
            end = ld_shared_u32(address + Int32(388))
            position, replacement = Int32(0), Uint32(0)
            has_exc = first < end
            lane_entry = first + lane.to(Uint32)
            if has_exc:
                if cutlass.const_expr(self.branchless):
                    p = (first & Uint32(1)).to(Int32) + lane
                    raw_pos = (
                        (
                            ld_shared_u32(
                                address + Int32(392) + ((p >> Int32(1)) << Int32(2))
                            )
                            >> ((p & Int32(1)) << Int32(4)).to(Uint32)
                        )
                        & Uint32(65535)
                    ).to(Int32)
                    v = (ld_shared_u32(address + Int32(496)) & Uint32(3)).to(
                        Int32
                    ) + lane
                    raw_rep = (
                        ld_shared_u32(
                            address + Int32(460) + ((v >> Int32(2)) << Int32(2))
                        )
                        >> ((v & Int32(3)) << Int32(3)).to(Uint32)
                    ) & Uint32(255)
                    position = _selp_lt_u32_i32(lane_entry, end, raw_pos, Int32(0))
                    replacement = _selp_lt_u32_i32(
                        lane_entry, end, raw_rep.to(Int32), Int32(0)
                    ).to(Uint32)
                elif lane_entry < end:
                    p = (first & Uint32(1)).to(Int32) + lane
                    position = (
                        (
                            ld_shared_u32(
                                address + Int32(392) + ((p >> Int32(1)) << Int32(2))
                            )
                            >> ((p & Int32(1)) << Int32(4)).to(Uint32)
                        )
                        & Uint32(65535)
                    ).to(Int32)
                    v = ld_shared_u32(address + Int32(496)).to(Int32) + lane
                    replacement = (
                        ld_shared_u32(
                            address + Int32(460) + ((v >> Int32(2)) << Int32(2))
                        )
                        >> ((v & Int32(3)) << Int32(3)).to(Uint32)
                    ) & Uint32(255)
            code_u16 = ld_shared_u32(address + ((lane >> Int32(1)) << Int32(2))) >> (
                (lane & Int32(1)) << Int32(4)
            ).to(Uint32)
            bw = (
                base_word
                if cutlass.const_expr(base_word is not None)
                else ld_shared_u32(address + Int32(256) + (lane << Int32(2)))
            )
            v0 = byte_perm(bw, bw, Int32(0x0000)) + (
                ((code_u16 & Uint32(15)) * Uint32(0x00204081)) & Uint32(0x01010101)
            )
            v1 = byte_perm(bw, bw, Int32(0x1111)) + (
                (((code_u16 >> Uint32(4)) & Uint32(15)) * Uint32(0x00204081))
                & Uint32(0x01010101)
            )
            v2 = byte_perm(bw, bw, Int32(0x2222)) + (
                (((code_u16 >> Uint32(8)) & Uint32(15)) * Uint32(0x00204081))
                & Uint32(0x01010101)
            )
            v3 = byte_perm(bw, bw, Int32(0x3333)) + (
                (((code_u16 >> Uint32(12)) & Uint32(15)) * Uint32(0x00204081))
                & Uint32(0x01010101)
            )
            cute.arch.sync_warp()
            st_shared_v4_u32(address + (lane << Int32(4)), v0, v1, v2, v3)
            if has_exc:
                cute.arch.sync_warp()
                if cutlass.const_expr(self.branchless):
                    _pred_st_shared_u8_lt_u32(
                        lane_entry, end, address + position, replacement
                    )
                elif lane_entry < end:
                    st_shared_u8(
                        address + position,
                        replacement.to(cutlass.Uint8),
                    )
                if first + Uint32(32) < end:
                    vo = (
                        value_offset
                        if cutlass.const_expr(value_offset is not None)
                        else self.plane.group_value_offset(
                            storage, coherent=self.coherent
                        )
                    )
                    entry = first + Uint32(32) + lane.to(Uint32)
                    while entry < end:
                        epos, eval_u8 = self.plane.load_group_record(
                            storage, entry, vo, coherent=self.coherent
                        )
                        st_shared_u8(address + epos, eval_u8)
                        entry += Uint32(32)
            cute.arch.sync_warp()
            return
        first = ld_shared_u32(address + Int32(384))
        end = ld_shared_u32(address + Int32(388))
        position, replacement = Int32(0), Uint32(0)
        if first + lane.to(Uint32) < end:
            p = (first & Uint32(1)).to(Int32) + lane
            position = (
                (
                    ld_shared_u32(address + Int32(392) + p // Int32(2) * Int32(4))
                    >> ((p % Int32(2)) * Int32(16)).to(Uint32)
                )
                & Uint32(65535)
            ).to(Int32)
            v = ld_shared_u32(address + Int32(496)).to(Int32) + lane
            replacement = (
                ld_shared_u32(address + Int32(460) + v // Int32(4) * Int32(4))
                >> ((v % Int32(4)) * Int32(8)).to(Uint32)
            ) & Uint32(255)
        source_group = group % Int32(self.plane.storage.groups)
        nr = cutlass.min(
            Int32(128),
            Int32(self.plane.storage.rows)
            - source_group // Int32(self.plane.storage.column_groups) * Int32(128),
        )
        nc = cutlass.min(
            Int32(4),
            Int32(self.plane.columns)
            - source_group % Int32(self.plane.storage.column_groups) * Int32(4),
        )
        values = cute.make_rmem_tensor(cute.make_layout(4), cutlass.Uint32)
        values.fill(Uint32(0))
        for quarter in cutlass.range_constexpr(4):
            index = lane * Int32(16) + Int32(quarter * 4)
            code_index = index
            if cutlass.const_expr(self.plane.destination == 0):
                code_index = (lane * (nr // Int32(32)) + Int32(quarter)) * nc
                valid = Int32(quarter) < nr // Int32(32)
            else:
                valid = index < nr * nc
            if valid:
                field = code_index * Int32(self.plane.storage.bits)
                packed = ld_shared_u32(address + field // Int32(32) * Int32(4)) >> (
                    field % Int32(32)
                ).to(Uint32)
                if cutlass.const_expr(self.plane.storage.bits == 4):
                    offsets = byte_perm(
                        packed, packed >> Uint32(4), Int32(0x5140)
                    ) & Uint32(0x0F0F0F0F)
                else:
                    offsets = ((packed & Uint32(15)) * Uint32(0x00204081)) & Uint32(
                        0x01010101
                    )
                base = Uint32(0)
                if cutlass.const_expr(self.plane.destination == 1):
                    base = ld_shared_u32(address + Int32(256) + index % nr)
                else:
                    row = code_index // nc
                    row_base_word = ld_shared_u32(
                        address + Int32(256) + row // Int32(4) * Int32(4)
                    )
                    if cutlass.const_expr(self.plane.destination == 0):
                        base = byte_perm(
                            row_base_word,
                            row_base_word,
                            (row % Int32(4)) * Int32(0x1111),
                        )
                        if nc == Int32(2):
                            offsets &= Uint32(0x00000F0F)
                    elif nc == Int32(4):
                        base = byte_perm(
                            row_base_word,
                            row_base_word,
                            (row % Int32(4)) * Int32(0x1111),
                        )
                    else:
                        pair = row_base_word >> ((row % Int32(4)) * Int32(8)).to(Uint32)
                        base = (
                            (pair & Uint32(255))
                            | ((pair & Uint32(0xFF00)) << Uint32(8))
                        ) * Uint32(0x101)
                values[quarter] = base + offsets
        cute.arch.sync_warp()
        st_shared_v4_u32(
            address + lane * Int32(16), values[0], values[1], values[2], values[3]
        )
        cute.arch.sync_warp()
        if first + lane.to(Uint32) < end:
            self.plane.write_group_record(
                source_group, target, position, replacement.to(cutlass.Uint8)
            )
        if first + Uint32(32) < end:
            self.plane.patch_group_records(
                storage,
                source_group,
                lane,
                target,
                first + Uint32(32),
                end,
            )
        cute.arch.sync_warp()

    @cute.jit
    def pad_rows(self, group, target, lane):
        if cutlass.const_expr(
            self.plane.destination == 3 and self.plane.columns % 4 != 0
        ):
            column = group % Int32(self.plane.storage.column_groups)
            nc = cutlass.min(Int32(4), Int32(self.plane.columns) - column * Int32(4))
            if nc == Int32(2):
                address = target.toint().to(Int32)
                low = ld_shared_u32(address + lane * Int32(8))
                high = ld_shared_u32(address + lane * Int32(8) + Int32(4))
                cute.arch.sync_warp()
                st_shared_v4_u32(
                    address + lane * Int32(16),
                    low & Uint32(65535),
                    low >> Uint32(16),
                    high & Uint32(65535),
                    high >> Uint32(16),
                )
                cute.arch.sync_warp()


class Nvfp4CsfStageReader(CsfInlineReader):
    def __init__(self, rows, columns, experts):
        super().__init__((rows, columns, 4, 9, rows, columns, experts, 8, 1, 0, 1))

    @cute.jit
    def prefetch_bounds(
        self, storage, experts, expert, outer, *, columns: cutlass.Constexpr
    ):
        storage = cute.recast_ptr(storage, dtype=cutlass.Uint8)
        extent = (
            (self.plane.columns + 7) // 8 if columns else (self.plane.rows + 127) // 128
        )
        bounds = cute.make_rmem_tensor(
            cute.make_layout(((extent + 31) // 32, 4)), cutlass.Uint32
        )
        bounds.fill(Uint32(0))
        lane = Int32(cute.arch.lane_idx())
        for chunk in cutlass.range_constexpr((extent + 31) // 32):
            tile = lane + Int32(chunk * 32)
            row = outer if cutlass.const_expr(columns) else tile
            column = tile if cutlass.const_expr(columns) else outer
            for half in cutlass.range_constexpr(2):
                group = (
                    row * Int32(self.plane.storage.column_groups)
                    + column * Int32(2)
                    + Int32(half)
                )
                if tile < Int32(extent) and column * Int32(2) + Int32(half) < Int32(
                    self.plane.storage.column_groups
                ):
                    first, end = self.plane.group_record_bounds(
                        storage, expert, group, coherent=self.coherent
                    )
                    bounds[chunk, half * 2] = first
                    bounds[chunk, half * 2 + 1] = end
        return bounds

    @cute.jit
    def stage(
        self,
        storage,
        experts,
        expert,
        row_tile,
        k_tile,
        shared,
        stage,
        barrier,
        bounds=None,
        bound_index: Int32 = 0,
    ):
        """Publish both scale groups through the operand transaction barrier."""
        target = cute.recast_ptr(shared, dtype=cutlass.Uint8) + stage * Int32(1024)
        lane = Int32(cute.arch.lane_idx())
        for half in cutlass.range_constexpr(2):
            group = (
                row_tile * Int32(self.plane.storage.column_groups)
                + k_tile * Int32(2)
                + Int32(half)
            )
            if k_tile * Int32(2) + Int32(half) >= Int32(
                self.plane.storage.column_groups
            ):
                group = Int32(self.plane.storage.groups)
            slot = target + Int32(half * 512)
            cached = None
            if cutlass.const_expr(bounds is not None):
                first, end = Uint32(0), Uint32(0)
                for chunk in cutlass.range_constexpr(cute.size(bounds, mode=[0])):
                    selected_first = cute.arch.shuffle_sync(
                        bounds[chunk, half * 2], bound_index % Int32(32)
                    )
                    selected_end = cute.arch.shuffle_sync(
                        bounds[chunk, half * 2 + 1], bound_index % Int32(32)
                    )
                    if bound_index // Int32(32) == Int32(chunk):
                        first, end = selected_first, selected_end
                cached = (first, end)
            self.stage_compressed(storage, expert, group, slot, lane, cached)
        cute.arch.cp_async_mbarrier_arrive_noinc(barrier)
        cute.arch.mbarrier_arrive(barrier)

    @cute.jit
    def expand_shared(
        self, storage, shared, stage, threads: cutlass.Constexpr, barrier
    ):
        thread, _, _ = cute.arch.thread_idx()
        lane = Int32(thread) % Int32(32)
        warp = Int32(thread) // Int32(32)
        for chunk in cutlass.range_constexpr(
            (2 + threads // 32 - 1) // (threads // 32)
        ):
            group_slot = warp + Int32(chunk * (threads // 32))
            if group_slot < Int32(2):
                target = (
                    cute.recast_ptr(shared, dtype=cutlass.Uint8)
                    + stage * Int32(1024)
                    + group_slot * Int32(512)
                )
                group = ld_shared_u32(target.toint().to(Int32) + Int32(500)).to(Int32)
                self.expand_compressed(storage, group, target, lane)
        barrier.arrive_and_wait()
