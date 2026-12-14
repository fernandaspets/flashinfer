"""Name-independent digests of compiled CuTe objects.

A CuTe program key digests the kernel's transitive source closure, the
compiler modules and the toolchain, so unrelated source edits move every key
even when the generated GPU code is identical. A published object
(``<cache>/<key[:2]>/<key>.o``, written by ``dump_to_object``) is a host ELF
relocatable whose data holds the kernel cubin, itself an ELF with
``e_machine == EM_CUDA``. Symbol and section names in both embed the cache-key
prefix ``b12x_cute_<key>``, so the digest covers both the host ELF launch
sections (``.text*``, non-cubin ``.rodata*``/``.data*``/``.sdata*``/``.bss*``/
``.sbss*``/init-fini arrays with ``b12x_cute_<key>`` scrubbed and embedded cubin
ranges replaced by their normalized cubin digest, plus host relocations against
those sections with scrubbed symbol names) and each embedded cubin: ELF header
``e_flags``, in section order each executable ``.text.*`` section's flags,
alignment, register count and bytes; the ``.nv.info*`` attribute records; the
sizes of ``.nv.shared.*``, ``.nv.local.*`` and ``.nv.constant0.*`` (static
shared memory, local memory and parameter space); and the bank prefix and
contents of other constant banks and ``.nv.global.init``. Relocation sections
that apply to code are included by content (offsets, types and symbol indices,
no names).

An object without a parseable embedded cubin has no digest; callers then fall
back to exact program keys.
"""

from __future__ import annotations

import hashlib
import struct
from pathlib import Path

ARTIFACT_DIGEST_VERSION = 2
EM_CUDA = 190
_ELF_MAGIC = b"\x7fELF"
_SHT_SYMTAB = 2
_SHT_RELA = 4
_SHT_NOBITS = 8
_SHT_REL = 9
_STT_SECTION = 3
_KEY_PLACEHOLDER = b"b12x_cute_<key>"
_KEY_PLACEHOLDER_STR = "b12x_cute_<key>"
_HOST_EXEC_PREFIXES = (
    ".text",
    ".rodata",
    ".data",
    ".sdata",
    ".bss",
    ".sbss",
    ".init_array",
    ".fini_array",
    ".ctors",
    ".dtors",
    ".nv_fatbin",
    "__nv_relfatbin",
)


class _ElfError(ValueError):
    pass


def _key_prefix(cache_key):
    if not cache_key:
        return None
    return f"b12x_cute_{cache_key}".encode()


def _scrub_bytes(value, prefix):
    return value if prefix is None else value.replace(prefix, _KEY_PLACEHOLDER)


def _scrub_name(name, prefix):
    if prefix is None:
        return name
    return name.replace(prefix.decode("utf-8", "replace"), _KEY_PLACEHOLDER_STR)


def _is_host_exec_section(name):
    return any(
        name == prefix or name.startswith(prefix + ".")
        for prefix in _HOST_EXEC_PREFIXES
    )


def _cstr(table, offset):
    if offset >= len(table):
        return b""
    end = table.find(b"\0", offset)
    return table[offset : end if end >= 0 else None]


def _header(data, offset):
    if data[offset : offset + 4] != _ELF_MAGIC or len(data) < offset + 64:
        raise _ElfError("not an ELF header")
    if data[offset + 4] != 2 or data[offset + 5] != 1:
        raise _ElfError("only little-endian ELF64 is supported")
    (machine,) = struct.unpack_from("<H", data, offset + 18)
    (shoff,) = struct.unpack_from("<Q", data, offset + 40)
    (e_flags,) = struct.unpack_from("<I", data, offset + 48)
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", data, offset + 58)
    if shoff < 64 or shentsize != 64 or shnum == 0 or shstrndx >= shnum:
        raise _ElfError("unsupported section header table")
    return machine, e_flags, shoff, shnum, shstrndx


def _sections(data, offset=0):
    """``(name, type, flags, link, info, align, entsize, sh_offset, size, bytes)``."""
    machine, e_flags, shoff, shnum, shstrndx = _header(data, offset)
    table = offset + shoff
    if table + shnum * 64 > len(data):
        raise _ElfError("truncated section header table")
    raw = [
        struct.unpack_from("<IIQQQQIIQQ", data, table + index * 64)
        for index in range(shnum)
    ]

    def body(header):
        start, size = offset + header[4], header[5]
        if header[1] == _SHT_NOBITS:
            return b""
        if start + size > len(data):
            raise _ElfError("truncated section")
        return bytes(data[start : start + size])

    strings = body(raw[shstrndx])
    result = []
    for header in raw:
        name = _cstr(strings, header[0]).decode("utf-8", "replace")
        result.append(
            (
                name,
                header[1],
                header[2],
                header[6],
                header[7],
                header[8],
                header[9],
                header[4],
                header[5],
                body(header),
            )
        )
    return machine, e_flags, result


def _extent(data, offset):
    """Byte length of the ELF image starting at ``offset``."""
    _, _, shoff, shnum, _ = _header(data, offset)
    end = shoff + shnum * 64
    table = offset + shoff
    for index in range(shnum):
        header = struct.unpack_from("<IIQQQQIIQQ", data, table + index * 64)
        if header[1] != _SHT_NOBITS:
            end = max(end, header[4] + header[5])
    return max(end, 1)


def _cubin_digest(data, offset, prefix=None):
    machine, e_flags, sections = _sections(data, offset)
    if machine != EM_CUDA:
        raise _ElfError("not a cubin")
    names = [section[0] for section in sections]
    digest = hashlib.sha256()
    digest.update(repr(("header", machine, e_flags)).encode())
    code = 0
    for name, kind, flags, _, info, align, _, _, size, body in sections:
        if name.startswith(".text."):
            code += 1
            # High byte of sh_info holds the register count; the low bits
            # index the kernel symbol and follow symbol (name) ordering.
            fields = ("text", kind, flags, info >> 24, align, size)
        elif name.startswith(".nv.info"):
            fields = ("info", kind, size)
        elif name.startswith((".nv.shared.", ".nv.local.", ".nv.constant0.")):
            fields = (_scrub_name(name, prefix), kind, align, size)
            body = b""
        elif name.startswith((".nv.constant", ".nv.global.init")):
            bank = (
                "global.init"
                if name.startswith(".nv.global.init")
                else name.split(".", 3)[2]
            )
            fields = ("data", bank, kind, align, size)
        elif kind in (_SHT_REL, _SHT_RELA):
            if info >= len(names):
                raise _ElfError("cubin relocation target out of range")
            if not names[info].startswith(".text."):
                continue
            fields = ("reloc", kind, size)
        else:
            continue
        digest.update(repr(fields).encode())
        digest.update(body)
    if not code:
        raise _ElfError("cubin without code")
    return digest.hexdigest()


def _symbol_key(sections, symtab_index, sym_index, prefix):
    if symtab_index == 0:
        return ("index", sym_index)
    if symtab_index >= len(sections):
        raise _ElfError("invalid relocation symbol table")
    symtab = sections[symtab_index]
    if symtab[1] != _SHT_SYMTAB:
        raise _ElfError("relocation link is not a symbol table")
    entsize = symtab[6] or 24
    if entsize < 24:
        raise _ElfError("invalid symbol table entry size")
    body = symtab[9]
    pos = sym_index * entsize
    if pos + 24 > len(body):
        raise _ElfError("relocation symbol index out of range")
    st_name, st_info, st_other, st_shndx, st_value, st_size = struct.unpack_from(
        "<IBBHQQ", body, pos
    )
    strtab = b""
    if symtab[3]:
        if symtab[3] >= len(sections):
            raise _ElfError("invalid symbol string table")
        strtab = sections[symtab[3]][9]
    if (st_info & 0xF) == _STT_SECTION and st_name == 0 and st_shndx < len(sections):
        label = _scrub_name(sections[st_shndx][0], prefix)
    else:
        label = _scrub_bytes(_cstr(strtab, st_name), prefix).decode("utf-8", "replace")
    return ("sym", label, st_info, st_other, st_value, st_size)


def _relocation_entries(sections, section, prefix):
    kind, link, entsize, body = section[1], section[3], section[6], section[9]
    is_rela = kind == _SHT_RELA
    min_size = 24 if is_rela else 16
    step = entsize or min_size
    if step < min_size or len(body) % step != 0:
        raise _ElfError("malformed relocation section")
    entries = []
    for pos in range(0, len(body), step):
        if is_rela:
            r_offset, r_info, r_addend = struct.unpack_from("<QQq", body, pos)
        else:
            r_offset, r_info = struct.unpack_from("<QQ", body, pos)
            r_addend = 0
        entries.append(
            (
                r_offset,
                r_info & 0xFFFFFFFF,
                r_addend,
                _symbol_key(sections, link, r_info >> 32, prefix),
            )
        )
    return tuple(entries)


def _normalize_host_body(sh_offset, body, cubins, prefix):
    sec_end = sh_offset + len(body)
    parts = []
    cursor = 0
    for c_start, c_end, c_hash in cubins:
        if c_end <= sh_offset or c_start >= sec_end:
            continue
        if c_start < sh_offset or c_end > sec_end:
            raise _ElfError("embedded cubin crosses host section boundary")
        parts.append(_scrub_bytes(body[cursor : c_start - sh_offset], prefix))
        parts.append(f"<cubin:{c_hash}>".encode("ascii"))
        cursor = c_end - sh_offset
    parts.append(_scrub_bytes(body[cursor:], prefix))
    return b"".join(parts)


def _host_digest(raw, cubins, prefix):
    machine, e_flags, sections = _sections(raw, 0)
    if machine == EM_CUDA:
        raise _ElfError("expected host relocatable object")
    included_targets = {
        index: _scrub_name(section[0], prefix)
        for index, section in enumerate(sections)
        if _is_host_exec_section(section[0])
    }
    digest = hashlib.sha256()
    digest.update(repr(("host", machine, e_flags)).encode())
    for index, section in enumerate(sections):
        _, kind, flags, _, info, align, _, sh_offset, size, body = section
        if index in included_targets:
            norm_name = included_targets[index]
            if kind == _SHT_NOBITS:
                fields = ("host_nobits", norm_name, kind, flags, align, size)
                digest.update(repr(fields).encode())
            else:
                norm_body = _normalize_host_body(sh_offset, body, cubins, prefix)
                fields = (
                    "host_section",
                    norm_name,
                    kind,
                    flags,
                    align,
                    len(norm_body),
                )
                digest.update(repr(fields).encode())
                digest.update(norm_body)
        elif kind in (_SHT_REL, _SHT_RELA):
            if info >= len(sections):
                raise _ElfError("host relocation target out of range")
            if info not in included_targets:
                continue
            entries = _relocation_entries(sections, section, prefix)
            fields = ("host_reloc", included_targets[info], kind, entries)
            digest.update(repr(fields).encode())
    return digest.hexdigest()


def artifact_digest(data, cache_key=None):
    """Digest normalized host launch sections and embedded cubins; ``None`` if invalid."""
    raw = bytes(data)
    cubins = []
    prefix = _key_prefix(cache_key)
    # Offset 0 is the host relocatable object itself.
    position = raw.find(_ELF_MAGIC, 1)
    while position >= 0:
        try:
            cubin_hash = _cubin_digest(raw, position, prefix)
            extent = _extent(raw, position)
            cubins.append((position, position + extent, cubin_hash))
            position = raw.find(_ELF_MAGIC, position + extent)
        except (_ElfError, struct.error):
            position = raw.find(_ELF_MAGIC, position + 1)
    if not cubins:
        return None
    try:
        host = _host_digest(raw, cubins, prefix)
    except (_ElfError, struct.error):
        return None
    cubin_hashes = tuple(entry[2] for entry in cubins)
    return hashlib.sha256(
        repr((ARTIFACT_DIGEST_VERSION, host, cubin_hashes)).encode()
    ).hexdigest()


def object_path(cache_dir, key):
    """The published object path of a CuTe program key under a compile cache."""
    return Path(cache_dir) / key[:2] / f"{key}.o"


def file_digest(path, cache_key=None):
    """Digest of a published object file; ``None`` when absent or unparseable."""
    path = Path(path)
    try:
        data = path.read_bytes()
    except OSError:
        return None
    return artifact_digest(
        data, cache_key=path.stem if cache_key is None else cache_key
    )
