"""Name-independent digests of compiled CuTe objects.

A CuTe program key digests the kernel's transitive source closure, the
compiler modules and the toolchain, so unrelated source edits move every key
even when the generated GPU code is identical. A published object
(``<cache>/<key[:2]>/<key>.o``, written by ``dump_to_object``) is a host ELF
relocatable whose data holds the kernel cubin, itself an ELF with
``e_machine == EM_CUDA``. Symbol and section names in both embed the cache-key
prefix ``b12x_cute_<key>``, so the digest covers only what decides execution:
per cubin, in section order, each executable ``.text.*`` section's flags,
alignment, register count and bytes; the ``.nv.info*`` attribute records; the
sizes of ``.nv.shared.*``, ``.nv.local.*`` and ``.nv.constant0.*`` (static
shared memory, local memory and parameter space); and the contents of other
constant banks and ``.nv.global.init``. Relocation sections that apply to
code are included by content (offsets, types and symbol indices, no names).

An object without a parseable embedded cubin has no digest; callers then fall
back to exact program keys.
"""

from __future__ import annotations

import hashlib
import struct
from pathlib import Path

ARTIFACT_DIGEST_VERSION = 1
EM_CUDA = 190
_ELF_MAGIC = b"\x7fELF"
_SHT_NOBITS = 8
_SHT_REL = 9
_SHT_RELA = 4


class _ElfError(ValueError):
    pass


def _header(data, offset):
    if data[offset : offset + 4] != _ELF_MAGIC or len(data) < offset + 64:
        raise _ElfError("not an ELF header")
    if data[offset + 4] != 2 or data[offset + 5] != 1:
        raise _ElfError("only little-endian ELF64 is supported")
    (machine,) = struct.unpack_from("<H", data, offset + 18)
    (shoff,) = struct.unpack_from("<Q", data, offset + 40)
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", data, offset + 58)
    if shentsize != 64 or shnum == 0 or shstrndx >= shnum:
        raise _ElfError("unsupported section header table")
    return machine, shoff, shnum, shstrndx


def _sections(data, offset=0):
    """``(name, type, flags, info, align, size, bytes)`` for each section."""
    machine, shoff, shnum, shstrndx = _header(data, offset)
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
        name_end = strings.find(b"\0", header[0])
        name = strings[header[0] : name_end if name_end >= 0 else None].decode(
            "utf-8", "replace"
        )
        result.append(
            (name, header[1], header[2], header[7], header[8], header[5], body(header))
        )
    return machine, result


def _extent(data, offset):
    """Byte length of the ELF image starting at ``offset``."""
    _, shoff, shnum, _ = _header(data, offset)
    end = shoff + shnum * 64
    table = offset + shoff
    for index in range(shnum):
        header = struct.unpack_from("<IIQQQQIIQQ", data, table + index * 64)
        if header[1] != _SHT_NOBITS:
            end = max(end, header[4] + header[5])
    return end


def _cubin_digest(data, offset):
    machine, sections = _sections(data, offset)
    if machine != EM_CUDA:
        raise _ElfError("not a cubin")
    names = [section[0] for section in sections]
    digest = hashlib.sha256()
    code = 0
    for name, kind, flags, info, align, size, body in sections:
        if name.startswith(".text."):
            code += 1
            # High byte of sh_info holds the register count; the low bits
            # index the kernel symbol and follow symbol (name) ordering.
            fields = ("text", kind, flags, info >> 24, align, size)
        elif name.startswith(".nv.info"):
            fields = ("info", kind, size)
        elif name.startswith((".nv.shared.", ".nv.local.", ".nv.constant0.")):
            fields = (name.split(".", 3)[2], kind, align, size)
            body = b""
        elif name.startswith((".nv.constant", ".nv.global.init")):
            fields = ("data", kind, align, size)
        elif kind in (_SHT_REL, _SHT_RELA) and names[info].startswith(".text."):
            fields = ("reloc", kind, size)
        else:
            continue
        digest.update(repr(fields).encode())
        digest.update(body)
    if not code:
        raise _ElfError("cubin without code")
    return digest.hexdigest()


def artifact_digest(data):
    """Digest of every cubin embedded in a host object; ``None`` if none parse."""
    raw = bytes(data)
    cubins = []
    # Offset 0 is the host object itself.
    position = raw.find(_ELF_MAGIC, 1)
    while position >= 0:
        try:
            cubins.append(_cubin_digest(raw, position))
            position = raw.find(_ELF_MAGIC, position + _extent(raw, position))
        except (_ElfError, struct.error):
            position = raw.find(_ELF_MAGIC, position + 1)
    if not cubins:
        return None
    return hashlib.sha256(
        repr((ARTIFACT_DIGEST_VERSION, tuple(cubins))).encode()
    ).hexdigest()


def object_path(cache_dir, key):
    """The published object path of a CuTe program key under a compile cache."""
    return Path(cache_dir) / key[:2] / f"{key}.o"


def file_digest(path):
    """Digest of a published object file; ``None`` when absent or unparseable."""
    try:
        data = Path(path).read_bytes()
    except OSError:
        return None
    return artifact_digest(data)
