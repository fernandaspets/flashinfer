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

_CUDA_129_CLIFF_BUILDS = frozenset({(12, 9, 86)})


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


def ptxas_build_version(ptxas: str) -> tuple[int, int, int] | None:
    """Return the exact `(major, minor, patch)` build from `ptxas --version` (`V12.9.86`), or None."""
    try:
        proc = subprocess.run(
            [ptxas, "--version"],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return None
    m = re.search(r"\bV(\d+)\.(\d+)\.(\d+)\b", proc.stdout + proc.stderr)
    return (
        (int(m.group(1)), int(m.group(2)), int(m.group(3))) if m is not None else None
    )


def is_cuda129_ptxas(ptxas: str) -> bool:
    """Return True only for exact CUDA 12.9 `ptxas` builds known to hit the rank-0 spill cliff.

    The 1-register (8 B stack / 4 B spill) prologue allocation cliff on
    4-bank `my_rank=0` `_EpDispatchPushLaunch` is specific to CUDA 12.9
    `V12.9.86` (seen on both Triton's bundled 12.9 binary and standalone
    CUDA 12.9.86 toolkits). Keying on the exact `V12.9.NN` build string
    preserves full regression signal on newer 12.9.x builds, CUDA 12.8,
    CUDA 13+, or unparseable version output (all fail closed to `False`).
    """
    return ptxas_build_version(ptxas) in _CUDA_129_CLIFF_BUILDS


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
            assert m_stack is not None, (
                f"ptxas did not report stack frame bytes ({ptxas_info}):\n{stats}"
            )
            assert m_spill_st is not None, (
                f"ptxas did not report spill store bytes ({ptxas_info}):\n{stats}"
            )
            assert m_spill_ld is not None, (
                f"ptxas did not report spill load bytes ({ptxas_info}):\n{stats}"
            )
            stack_b = int(m_stack.group(1))
            spill_st = int(m_spill_st.group(1))
            spill_ld = int(m_spill_ld.group(1))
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
