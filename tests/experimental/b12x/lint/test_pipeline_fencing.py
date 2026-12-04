"""Static AST lint: forbid bare cutlass.pipeline.Pipeline{Tma,}Async in b12x.

On SM120/SM121, upstream ``cutlass.pipeline.PipelineTmaAsync.consumer_release()``
and ``PipelineAsync.consumer_release()`` omit ``cute.arch.fence_view_async_shared()``,
allowing ``ptxas`` to hoist ``SYNCS.ARRIVE`` ahead of in-flight ``LDSM``/``LDS``
scoreboards.

All b12x kernels must route TMA and async SMEM pipelines through the fenced
wrappers in ``b12x._lib.pipeline``.  This stdlib-only AST check forbids:
  - importing ``PipelineTmaAsync`` or ``PipelineAsync`` from ``cutlass.pipeline``
    (or any ``cutlass.pipeline.*`` submodule) anywhere outside
    ``flashinfer/experimental/b12x/_lib/pipeline.py``, and
  - referencing ``PipelineTmaAsync`` or ``PipelineAsync`` on any module alias
    imported from ``cutlass`` / ``cutlass.pipeline`` (including static
    ``PipelineAsync.consumer_release(...)`` calls), and
  - releasing hand-rolled empty mbarriers in ``UnifiedDecodeKernel`` without
    an unconditional ``async.shared`` CTA fence before ``barrier(barrier_id=3)``.
"""

from __future__ import annotations

import ast
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
EXP = REPO / "flashinfer/experimental/b12x"
WRAPPER_REL = Path("flashinfer/experimental/b12x/_lib/pipeline.py")
MLA_DECODE_REL = Path("flashinfer/experimental/b12x/attention/_shared/mla/kernel.py")

FORBIDDEN_PIPELINE_CLASSES = frozenset({"PipelineTmaAsync", "PipelineAsync"})


def _dotted_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        prefix = _dotted_name(node.value)
        return f"{prefix}.{node.attr}" if prefix is not None else None
    return None


def scan_source_for_bare_cutlass_pipelines(
    source: str, filename: str = "<string>"
) -> list[str]:
    """Return lint violation strings for bare cutlass.pipeline.Pipeline{Tma,}Async uses."""
    tree = ast.parse(source, filename=filename)
    violations: list[str] = []

    # Track aliases that bind `cutlass` or `cutlass.pipeline` (including submodules).
    # We collect across the module (including function-local imports) conservatively:
    # if a name is ever bound to `cutlass.pipeline` in the file, referencing
    # `<name>.Pipeline{Tma,}Async` is flagged unless that scope rebinds `<name>`
    # to `b12x._lib.pipeline`.
    cutlass_roots: set[str] = set()
    cutlass_pipeline_aliases: set[str] = set()
    direct_forbidden_aliases: dict[str, int] = {}

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                bound = alias.asname or alias.name.split(".")[0]
                if alias.name == "cutlass":
                    cutlass_roots.add(bound)
                elif alias.name == "cutlass.pipeline" or alias.name.startswith(
                    "cutlass.pipeline."
                ):
                    if alias.asname:
                        cutlass_pipeline_aliases.add(alias.asname)
                    else:
                        cutlass_roots.add("cutlass")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod == "cutlass":
                for alias in node.names:
                    if alias.name == "pipeline":
                        cutlass_pipeline_aliases.add(alias.asname or alias.name)
            elif mod == "cutlass.pipeline" or mod.startswith("cutlass.pipeline."):
                for alias in node.names:
                    if alias.name == "*":
                        violations.append(
                            f"{filename}:{node.lineno}: star import from {mod!r} is forbidden; "
                            "use b12x._lib.pipeline"
                        )
                    elif alias.name in FORBIDDEN_PIPELINE_CLASSES:
                        bound = alias.asname or alias.name
                        direct_forbidden_aliases[bound] = node.lineno
                        violations.append(
                            f"{filename}:{node.lineno}: bare import of {mod}.{alias.name} is "
                            "forbidden; import from b12x._lib.pipeline instead"
                        )

    for node in ast.walk(tree):
        if not isinstance(node, ast.Attribute):
            continue
        if node.attr not in FORBIDDEN_PIPELINE_CLASSES:
            continue
        dotted = _dotted_name(node.value)
        if dotted is None:
            continue
        parts = dotted.split(".")
        if parts[0] in cutlass_pipeline_aliases and len(parts) == 1:
            violations.append(
                f"{filename}:{node.lineno}: bare {dotted}.{node.attr} is forbidden; "
                "use b12x._lib.pipeline"
            )
        elif len(parts) >= 2 and parts[0] in cutlass_roots and parts[1] == "pipeline":
            violations.append(
                f"{filename}:{node.lineno}: bare {dotted}.{node.attr} is forbidden; "
                "use b12x._lib.pipeline"
            )

    return violations


def test_no_bare_cutlass_tma_or_async_pipelines_in_b12x() -> None:
    violations: list[str] = []
    for path in sorted(EXP.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        rel = path.relative_to(REPO)
        if rel == WRAPPER_REL:
            continue
        violations.extend(
            scan_source_for_bare_cutlass_pipelines(path.read_text(), filename=str(rel))
        )
    assert not violations, (
        "Bare cutlass.pipeline.Pipeline{Tma,}Async references are forbidden in "
        "flashinfer/experimental/b12x (missing fence_view_async_shared on SM12x). "
        "Use b12x._lib.pipeline instead:\n  " + "\n  ".join(violations)
    )


def test_unified_pipeline_wrapper_fences_before_arrive() -> None:
    wrapper_path = REPO / WRAPPER_REL
    tree = ast.parse(wrapper_path.read_text(), filename=str(WRAPPER_REL))
    classes = {
        node.name: node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name in FORBIDDEN_PIPELINE_CLASSES
    }
    assert set(classes) == FORBIDDEN_PIPELINE_CLASSES

    for cls_name, cls_node in classes.items():
        methods = {n.name: n for n in cls_node.body if isinstance(n, ast.FunctionDef)}
        assert "consumer_release" in methods, (
            f"{cls_name} must override consumer_release()"
        )
        fn = methods["consumer_release"]
        fence_stmt_idx: int | None = None
        arrive_stmt_idx: int | None = None
        for idx, stmt in enumerate(fn.body):
            for sub in ast.walk(stmt):
                if isinstance(sub, ast.Call):
                    callee = _dotted_name(sub.func)
                    if callee == "cute.arch.fence_view_async_shared":
                        # Must be top-level unconditional statement (not inside if/if_generate).
                        if (
                            isinstance(stmt, ast.Expr)
                            and stmt.value is sub
                            and fence_stmt_idx is None
                        ):
                            fence_stmt_idx = idx
                    elif callee == "self.sync_object_empty.arrive":
                        if arrive_stmt_idx is None:
                            arrive_stmt_idx = idx
        assert fence_stmt_idx is not None, (
            f"{cls_name}.consumer_release() must unconditionally call "
            "cute.arch.fence_view_async_shared()"
        )
        assert arrive_stmt_idx is not None, (
            f"{cls_name}.consumer_release() must call self.sync_object_empty.arrive(...)"
        )
        assert fence_stmt_idx < arrive_stmt_idx, (
            f"{cls_name}.consumer_release() must emit fence_view_async_shared() "
            "before sync_object_empty.arrive(...)"
        )


def test_scanner_catches_bare_and_allows_fenced_patterns() -> None:
    bad_samples = [
        "import cutlass.pipeline as pipeline\np = pipeline.PipelineTmaAsync.create()\n",
        "import cutlass.pipeline as p\np.PipelineAsync.consumer_release(pipe, st)\n",
        "import cutlass\np = cutlass.pipeline.PipelineTmaAsync.create()\n",
        "from cutlass.pipeline import PipelineTmaAsync\n",
        "from cutlass.pipeline import PipelineAsync as PA\n",
        "from cutlass import pipeline as cp\ncp.PipelineAsync.create()\n",
        "from cutlass.pipeline import *\n",
    ]
    for sample in bad_samples:
        assert scan_source_for_bare_cutlass_pipelines(sample), (
            f"Expected violation for:\n{sample}"
        )

    good_samples = [
        "from b12x._lib import pipeline\np = pipeline.PipelineTmaAsync.create()\n",
        "from b12x._lib import pipeline\npipeline.PipelineAsync.consumer_release(pipe, st)\n",
        "import cutlass.pipeline as pipeline\ns = pipeline.PipelineTmaStore.create()\n",
        "import cutlass\ng = cutlass.pipeline.CooperativeGroup(cutlass.pipeline.Agent.Thread)\n",
    ]
    for sample in good_samples:
        assert not scan_source_for_bare_cutlass_pipelines(sample), (
            f"Unexpected violation for:\n{sample}"
        )


def _is_async_shared_cta_fence_call(node: ast.AST) -> bool:
    if not isinstance(node, ast.Call):
        return False
    callee = _dotted_name(node.func)
    if callee == "cute.arch.fence_view_async_shared":
        return True
    if callee != "cute.arch.fence_proxy":
        return False
    proxy = (
        node.args[0]
        if node.args
        else next((kw.value for kw in node.keywords if kw.arg == "proxy"), None)
    )
    space = (
        node.args[1]
        if len(node.args) >= 2
        else next((kw.value for kw in node.keywords if kw.arg == "space"), None)
    )
    return (
        isinstance(proxy, ast.Constant)
        and proxy.value == "async.shared"
        and isinstance(space, ast.Constant)
        and space.value == "cta"
    )


def _is_math_barrier3_call(node: ast.AST) -> bool:
    if not isinstance(node, ast.Call):
        return False
    if _dotted_name(node.func) != "cute.arch.barrier":
        return False
    barrier_id = (
        node.args[0]
        if node.args
        else next((kw.value for kw in node.keywords if kw.arg == "barrier_id"), None)
    )
    return (
        isinstance(barrier_id, ast.Constant)
        and type(barrier_id.value) is int
        and barrier_id.value == 3
    )


def _is_empty_mbarrier_arrive_call(node: ast.AST) -> bool:
    if not isinstance(node, ast.Call):
        return False
    if _dotted_name(node.func) != "cute.arch.mbarrier_arrive":
        return False
    if not node.args:
        return False
    arg0 = node.args[0]
    return isinstance(arg0, ast.BinOp) and any(
        isinstance(sub, ast.Name) and sub.id == "n_buf" for sub in ast.walk(arg0)
    )


def _direct_empty_mbarrier_arrives_in_stmts(stmts: list[ast.stmt]) -> list[ast.Call]:
    return [
        stmt.value
        for stmt in stmts
        if isinstance(stmt, ast.Expr) and _is_empty_mbarrier_arrive_call(stmt.value)
    ]


def _has_call_or_control_flow(stmt: ast.stmt) -> bool:
    return any(
        isinstance(
            sub, (ast.Call, ast.If, ast.For, ast.AsyncFor, ast.While, ast.With, ast.Try)
        )
        for sub in ast.walk(stmt)
    )


def scan_unified_decode_empty_mbarrier_fencing(
    source: str, filename: str = "<string>"
) -> tuple[int, list[str]]:
    """Verify every hand-rolled empty-mbarrier release in UnifiedDecodeKernel.

    Each empty-slot ``cute.arch.mbarrier_arrive(mbar_base + n_buf + ...)``
    release must be preceded in its enclosing convergent block by an
    unconditional ``cute.arch.fence_view_async_shared()`` (or
    ``cute.arch.fence_proxy("async.shared", space="cta")``) strictly before
    the unconditional ``cute.arch.barrier(barrier_id=3, ...)`` that synchronizes
    all math warps ahead of thread 0's arrival.
    """
    tree = ast.parse(source, filename=filename)
    cls_node = next(
        (
            node
            for node in tree.body
            if isinstance(node, ast.ClassDef) and node.name == "UnifiedDecodeKernel"
        ),
        None,
    )
    if cls_node is None:
        return 0, [f"{filename}: UnifiedDecodeKernel class not found"]

    release_count = 0
    violations: list[str] = []

    def _validate_release(
        stmts: list[ast.stmt], release_idx: int, arrives: list[ast.Call]
    ) -> None:
        nonlocal release_count
        release_count += len(arrives)
        line = arrives[0].lineno

        barrier_idx: int | None = None
        for i in range(release_idx - 1, -1, -1):
            candidate = stmts[i]
            if isinstance(candidate, ast.Expr) and _is_math_barrier3_call(
                candidate.value
            ):
                barrier_idx = i
                break
        if barrier_idx is None:
            violations.append(
                f"{filename}:{line}: empty-mbarrier release lacks preceding "
                "unconditional cute.arch.barrier(barrier_id=3, ...) in enclosing block"
            )
            return

        if any(
            _has_call_or_control_flow(s) for s in stmts[barrier_idx + 1 : release_idx]
        ):
            violations.append(
                f"{filename}:{line}: unexpected call or control flow between "
                "barrier(barrier_id=3) and empty-mbarrier release"
            )
            return

        fence_idx: int | None = None
        for i in range(barrier_idx - 1, -1, -1):
            candidate = stmts[i]
            if isinstance(candidate, ast.Expr) and _is_async_shared_cta_fence_call(
                candidate.value
            ):
                fence_idx = i
                break
        if fence_idx is None:
            violations.append(
                f"{filename}:{line}: empty-mbarrier release lacks unconditional "
                "async.shared CTA fence before barrier(barrier_id=3)"
            )
            return

        if any(
            _has_call_or_control_flow(s) for s in stmts[fence_idx + 1 : barrier_idx]
        ):
            violations.append(
                f"{filename}:{line}: unexpected call or control flow between "
                "async.shared CTA fence and barrier(barrier_id=3)"
            )

    def _walk_stmts(stmts: list[ast.stmt]) -> None:
        for idx, stmt in enumerate(stmts):
            if isinstance(stmt, ast.Expr) and _is_empty_mbarrier_arrive_call(
                stmt.value
            ):
                _validate_release(stmts, idx, [stmt.value])
                continue

            if isinstance(stmt, ast.If):
                branch_arrives = _direct_empty_mbarrier_arrives_in_stmts(
                    stmt.body
                ) + _direct_empty_mbarrier_arrives_in_stmts(stmt.orelse)
                has_tid_guard = any(
                    isinstance(sub, ast.Name) and sub.id == "tid"
                    for sub in ast.walk(stmt.test)
                )
                has_inner_barrier = any(
                    isinstance(s, ast.Expr) and _is_math_barrier3_call(s.value)
                    for s in (*stmt.body, *stmt.orelse)
                )
                if branch_arrives and (has_tid_guard or not has_inner_barrier):
                    for branch in (stmt.body, stmt.orelse):
                        for b_idx, b_stmt in enumerate(branch):
                            if isinstance(
                                b_stmt, ast.Expr
                            ) and _is_empty_mbarrier_arrive_call(b_stmt.value):
                                if any(
                                    _has_call_or_control_flow(prev)
                                    for prev in branch[:b_idx]
                                ):
                                    violations.append(
                                        f"{filename}:{b_stmt.value.lineno}: unexpected "
                                        "call or control flow inside release guard "
                                        "before empty-mbarrier arrive"
                                    )
                    _validate_release(stmts, idx, branch_arrives)
                    continue

            for attr in ("body", "orelse", "finalbody"):
                child_stmts = getattr(stmt, attr, None)
                if isinstance(child_stmts, list):
                    _walk_stmts(child_stmts)
            if isinstance(stmt, ast.Try):
                for handler in stmt.handlers:
                    _walk_stmts(handler.body)

    _walk_stmts(cls_node.body)
    return release_count, violations


def test_unified_decode_kernel_fences_empty_mbarrier_releases() -> None:
    kernel_path = REPO / MLA_DECODE_REL
    release_count, violations = scan_unified_decode_empty_mbarrier_fencing(
        kernel_path.read_text(encoding="utf-8"), filename=str(MLA_DECODE_REL)
    )
    assert release_count >= 2, (
        f"Expected at least 2 empty-mbarrier release sites in UnifiedDecodeKernel, "
        f"found {release_count}"
    )
    assert not violations, (
        "Unfenced or misordered empty-mbarrier release(s) in UnifiedDecodeKernel:\n  "
        + "\n  ".join(violations)
    )


def test_unified_decode_empty_mbarrier_scanner_catches_regressions() -> None:
    def _wrap(body: str) -> str:
        indented = "\n".join(f"            {line}" for line in body.splitlines())
        return (
            "class UnifiedDecodeKernel:\n"
            "    def _kernel_body(self):\n"
            "        for lc in range(active_chunks):\n"
            f"{indented}\n"
        )

    good_samples = [
        _wrap(
            "cute.arch.fence_view_async_shared()\n"
            "cute.arch.barrier(barrier_id=3, number_of_threads=self.math_threads)\n"
            "if tid == Int32(0):\n"
            "    cute.arch.mbarrier_arrive(mbar_base + n_buf + buf)"
        ),
        _wrap(
            'cute.arch.fence_proxy("async.shared", space="cta")\n'
            "cute.arch.barrier(barrier_id=3, number_of_threads=self.math_threads)\n"
            "if tid == Int32(0):\n"
            "    cute.arch.mbarrier_arrive(mbar_base + n_buf + cons_idx)"
        ),
    ]
    for sample in good_samples:
        count, violations = scan_unified_decode_empty_mbarrier_fencing(sample)
        assert count == 1 and not violations, (
            f"Unexpected violation for valid sample:\n{sample}\n{violations}"
        )

    bad_samples = [
        # Missing fence entirely.
        _wrap(
            "cute.arch.barrier(barrier_id=3, number_of_threads=self.math_threads)\n"
            "if tid == Int32(0):\n"
            "    cute.arch.mbarrier_arrive(mbar_base + n_buf + buf)"
        ),
        # Fence placed after barrier(3): math warps 1..N-1 are not ordered before tid 0's arrive.
        _wrap(
            "cute.arch.barrier(barrier_id=3, number_of_threads=self.math_threads)\n"
            "cute.arch.fence_view_async_shared()\n"
            "if tid == Int32(0):\n"
            "    cute.arch.mbarrier_arrive(mbar_base + n_buf + buf)"
        ),
        # Single-thread fence inside `if tid == Int32(0):`.
        _wrap(
            "cute.arch.barrier(barrier_id=3, number_of_threads=self.math_threads)\n"
            "if tid == Int32(0):\n"
            "    cute.arch.fence_view_async_shared()\n"
            "    cute.arch.mbarrier_arrive(mbar_base + n_buf + buf)"
        ),
        # Wrong proxy / scope.
        _wrap(
            'cute.arch.fence_proxy("async.global")\n'
            "cute.arch.barrier(barrier_id=3, number_of_threads=self.math_threads)\n"
            "if tid == Int32(0):\n"
            "    cute.arch.mbarrier_arrive(mbar_base + n_buf + buf)"
        ),
        # SMEM read / call inserted between fence and barrier(3).
        _wrap(
            "cute.arch.fence_view_async_shared()\n"
            "x = ld_shared(ptr)\n"
            "cute.arch.barrier(barrier_id=3, number_of_threads=self.math_threads)\n"
            "if tid == Int32(0):\n"
            "    cute.arch.mbarrier_arrive(mbar_base + n_buf + buf)"
        ),
        # Unfenced call inside `if tid == Int32(0):` right before arrive.
        _wrap(
            "cute.arch.fence_view_async_shared()\n"
            "cute.arch.barrier(barrier_id=3, number_of_threads=self.math_threads)\n"
            "if tid == Int32(0):\n"
            "    x = ld_shared(ptr)\n"
            "    cute.arch.mbarrier_arrive(mbar_base + n_buf + buf)"
        ),
    ]
    for sample in bad_samples:
        count, violations = scan_unified_decode_empty_mbarrier_fencing(sample)
        assert count == 1 and violations, (
            f"Expected violation for broken sample:\n{sample}"
        )

    # Full-barrier speculative-first-chunk supply (`mbar_base`, no `n_buf`) is ignored.
    full_barrier_only = _wrap(
        "if tid == Int32(self.math_threads):\n    cute.arch.mbarrier_arrive(mbar_base)"
    )
    count, violations = scan_unified_decode_empty_mbarrier_fencing(full_barrier_only)
    assert count == 0 and not violations
