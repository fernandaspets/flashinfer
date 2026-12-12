"""Shared offline SM120 PTX / ptxas verification helpers for PCIe EP A2A tests."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import cutlass.cute as cute
import pytest

_TRITON_CUDA_129_VERSION = (12, 9)


def _is_ci_env() -> bool:
    """Return True when running inside a CI environment where ptxas must not silently skip."""
    for key in ("CI", "GITHUB_ACTIONS"):
        val = os.environ.get(key, "").strip().lower()
        if val and val not in {"0", "false", "no"}:
            return True
    return False


def triton_bundled_ptxas() -> Path | None:
    """Return the path to Triton's bundled ptxas binary if Triton is importable."""
    try:
        import triton
    except Exception:
        return None
    triton_file = getattr(triton, "__file__", None)
    if not triton_file:
        return None
    return Path(triton_file).resolve().parent / "backends" / "nvidia" / "bin" / "ptxas"


def resolve_ptxas() -> str | None:
    """Locate ptxas from PATH, CUDA_HOME / /usr/local/cuda, or Triton's bundled toolchain."""
    found = shutil.which("ptxas")
    if found:
        return found
    candidates: list[Path] = []
    cuda_home = os.environ.get("CUDA_HOME")
    if cuda_home:
        candidates.append(Path(cuda_home) / "bin" / "ptxas")
    candidates.append(Path("/usr/local/cuda/bin/ptxas"))
    bundled = triton_bundled_ptxas()
    if bundled is not None:
        candidates.append(bundled)
    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            return str(cand)
    return None


def require_ptxas() -> str:
    """Return a usable ptxas path; fail closed in CI and skip only on local hosts without ptxas."""
    ptxas = resolve_ptxas()
    if ptxas is None:
        if _is_ci_env():
            pytest.fail(
                "ptxas not available in CI environment "
                "(checked PATH, CUDA_HOME, /usr/local/cuda/bin/ptxas, and triton)"
            )
        pytest.skip("ptxas not available")
    return ptxas


def ptxas_version(ptxas: str) -> tuple[int, int] | None:
    """Return the `(major, minor)` CUDA release reported by `ptxas --version`, or None."""
    try:
        proc = subprocess.run(
            [ptxas, "--version"],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return None
    m = re.search(r"release\s+(\d+)\.(\d+)", proc.stdout + proc.stderr)
    return (int(m.group(1)), int(m.group(2))) if m is not None else None


def is_triton_cuda129_ptxas(ptxas: str) -> bool:
    """Return True only when `ptxas` is Triton's bundled CUDA 12.9 binary.

    Fails closed (`False`) for non-Triton CUDA 12.x toolkits, CUDA 13+, or
    unparseable version strings so any compiler-specific spill tolerance stays
    pinned to the exact known Triton 12.9 CPU-runner toolchain.
    """
    bundled = triton_bundled_ptxas()
    if bundled is None:
        return False
    try:
        same_binary = Path(ptxas).resolve() == bundled.resolve()
    except OSError:
        return False
    if not same_binary:
        return False
    return ptxas_version(ptxas) == _TRITON_CUDA_129_VERSION


def compile_and_ptxas_check(
    launcher,
    *args,
    max_regs: int = 128,
    max_stack_bytes: int = 0,
    max_spill_bytes: int = 0,
    tmpdir_prefix: str = "ep_a2a_ptx_",
) -> str:
    """Compile a CuTe launcher offline to sm_120a PTX and inspect ptxas register/spill stats."""
    ptxas = require_ptxas()
    ver = ptxas_version(ptxas)
    ver_str = f"{ver[0]}.{ver[1]}" if ver is not None else "unknown"
    ptxas_info = f"ptxas={ptxas} (CUDA {ver_str})"
    with tempfile.TemporaryDirectory(prefix=tmpdir_prefix) as tmpdir:
        ptx_dir = Path(tmpdir)
        cute.compile(
            launcher,
            *args,
            options=f"--gpu-arch sm_120a --keep-ptx --dump-dir {ptx_dir}",
        )
        ptx_files = sorted(ptx_dir.glob("*.ptx"))
        assert ptx_files, f"no PTX emitted for {launcher} ({ptxas_info})"
        ptx_text = "\n".join(p.read_text() for p in ptx_files)
        for ptx_file in ptx_files:
            cubin = ptx_file.with_suffix(".cubin")
            proc = subprocess.run(
                [ptxas, "-arch=sm_120a", "-v", str(ptx_file), "-o", str(cubin)],
                capture_output=True,
                text=True,
                check=True,
            )
            stats = proc.stderr + proc.stdout
            m_stack = re.search(r"(\d+)\s+bytes\s+stack\s+frame", stats)
            m_spill_st = re.search(r"(\d+)\s+bytes\s+spill\s+stores", stats)
            m_spill_ld = re.search(r"(\d+)\s+bytes\s+spill\s+loads", stats)
            m_regs = re.search(r"Used\s+(\d+)\s+registers", stats)
            assert m_regs is not None, (
                f"ptxas did not report registers ({ptxas_info}):\n{stats}"
            )
            stack_b = int(m_stack.group(1)) if m_stack else 0
            spill_st = int(m_spill_st.group(1)) if m_spill_st else 0
            spill_ld = int(m_spill_ld.group(1)) if m_spill_ld else 0
            regs = int(m_regs.group(1))
            assert stack_b <= max_stack_bytes, (
                f"excessive stack frame ({stack_b} B > {max_stack_bytes} B) "
                f"for {launcher} [{ptxas_info}]:\n{stats}"
            )
            assert spill_st <= max_spill_bytes, (
                f"excessive spill stores ({spill_st} B > {max_spill_bytes} B) "
                f"for {launcher} [{ptxas_info}]:\n{stats}"
            )
            assert spill_ld <= max_spill_bytes, (
                f"excessive spill loads ({spill_ld} B > {max_spill_bytes} B) "
                f"for {launcher} [{ptxas_info}]:\n{stats}"
            )
            assert regs <= max_regs, (
                f"excessive register count ({regs} > {max_regs}) "
                f"for {launcher} [{ptxas_info}]:\n{stats}"
            )
        return ptx_text
