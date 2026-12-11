"""Static AST lint: enforce SM12x async.shared proxy fencing and mbarrier init fences in b12x.

On SM120/SM121, upstream ``cutlass.pipeline.PipelineTmaAsync.consumer_release()``
and ``PipelineAsync.consumer_release()`` omit ``cute.arch.fence_view_async_shared()``,
allowing ``ptxas`` to hoist ``SYNCS.ARRIVE`` ahead of in-flight ``LDSM``/``LDS``
scoreboards.

This stdlib-only AST check enforces across all of ``flashinfer/experimental/b12x``:
  - No bare ``cutlass.pipeline.Pipeline{Tma,}Async`` imports or references outside
    ``flashinfer/experimental/b12x/_lib/pipeline.py``.
  - Every ``cute.arch.mbarrier_init(...)`` block is followed by
    ``cute.arch.mbarrier_init_fence()`` before its synchronizing CTA barrier or
    first mbarrier operation.
  - Every warp-elected empty-mbarrier release (``with cute.arch.elect_one():``
    wrapping ``cute.arch.mbarrier_arrive(...)``) is preceded by both an
    unconditional ``async.shared`` CTA proxy fence and ``cute.arch.sync_warp()``.
  - Every hand-rolled empty-mbarrier release (in ``UnifiedDecodeKernel``,
    ``dense_mla``, ``delta_prefill``, ``paged_decode``, ``relative_decode``,
    ``relative_prefill``, and any future kernel) emits an unconditional
    ``async.shared`` CTA fence strictly before its synchronizing warp/CTA
    barrier and release arrival.
  - Every hand-rolled TMA consumer loop (pairing TMA / ``cp_async_bulk`` /
    ``mbarrier_wait`` with cross-proxy release barriers rather than
    ``b12x._lib.pipeline.PipelineTmaAsync``) emits an ``async.shared`` CTA
    proxy fence immediately before a consumer release barrier inside the loop.
  - Every producer-warp ``fence_acq_rel_cta()`` ordering multi-lane SMEM stores
    ahead of a lane-guarded single-leader ``mbarrier_arrive`` /
    ``mbarrier_arrive_and_expect_tx`` emits ``cute.arch.sync_warp()`` strictly
    between the CTA fence and the leader arrival.
  - Every lane-guarded ``mbarrier_expect_tx`` /
    ``mbarrier_arrive_and_expect_tx`` followed by multi-lane
    ``cp_async_bulk_g2s_mbar*`` outside that lane guard emits
    ``cute.arch.sync_warp()`` strictly between ``expect_tx`` and the bulk copy.
  - Every producer-warp multi-lane SMEM write or
    ``fence_proxy("async.shared", space="cta")`` ahead of a lane-guarded
    ``cp_async_bulk_g2s_mbar*`` or ``cute.copy(..., tma_bar_ptr=...)`` doorbell
    emits ``fence_proxy("async.shared", space="cta")`` followed by
    ``cute.arch.sync_warp()`` (or a CTA barrier) before the doorbell.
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


def scan_unified_pipeline_wrapper(source: str, filename: str = "<string>") -> list[str]:
    """Verify b12x._lib.pipeline consumer_release() fencing and warp sync order."""
    tree = ast.parse(source, filename=filename)
    classes = {
        node.name: node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name in FORBIDDEN_PIPELINE_CLASSES
    }
    violations: list[str] = []
    missing_classes = sorted(FORBIDDEN_PIPELINE_CLASSES - set(classes))
    if missing_classes:
        violations.append(
            f"{filename}: missing pipeline wrapper class(es): {', '.join(missing_classes)}"
        )
        return violations

    for cls_name, cls_node in classes.items():
        methods = {n.name: n for n in cls_node.body if isinstance(n, ast.FunctionDef)}
        if "consumer_release" not in methods:
            violations.append(
                f"{filename}: {cls_name} must override consumer_release()"
            )
            continue
        fn = methods["consumer_release"]
        fence_stmt_idx: int | None = None
        sync_warp_stmt_idx: int | None = None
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
                    elif callee == "cute.arch.sync_warp":
                        # Must be top-level unconditional statement across the full warp.
                        if (
                            isinstance(stmt, ast.Expr)
                            and stmt.value is sub
                            and sync_warp_stmt_idx is None
                        ):
                            sync_warp_stmt_idx = idx
                    elif callee == "self.sync_object_empty.arrive":
                        if arrive_stmt_idx is None:
                            arrive_stmt_idx = idx
        if fence_stmt_idx is None:
            violations.append(
                f"{filename}: {cls_name}.consumer_release() must unconditionally call "
                "cute.arch.fence_view_async_shared()"
            )
        if arrive_stmt_idx is None:
            violations.append(
                f"{filename}: {cls_name}.consumer_release() must call "
                "self.sync_object_empty.arrive(...)"
            )
        if (
            fence_stmt_idx is not None
            and arrive_stmt_idx is not None
            and not (fence_stmt_idx < arrive_stmt_idx)
        ):
            violations.append(
                f"{filename}: {cls_name}.consumer_release() must emit "
                "fence_view_async_shared() before sync_object_empty.arrive(...)"
            )
        if cls_name == "PipelineTmaAsync":
            if sync_warp_stmt_idx is None:
                violations.append(
                    f"{filename}: {cls_name}.consumer_release() must unconditionally "
                    "call cute.arch.sync_warp() before signaling-thread arrive"
                )
            elif (
                fence_stmt_idx is not None
                and arrive_stmt_idx is not None
                and not (fence_stmt_idx < sync_warp_stmt_idx < arrive_stmt_idx)
            ):
                violations.append(
                    f"{filename}: {cls_name}.consumer_release() must emit "
                    "cute.arch.sync_warp() strictly between "
                    "fence_view_async_shared() and sync_object_empty.arrive(...)"
                )
    return violations


def test_unified_pipeline_wrapper_fences_before_arrive() -> None:
    wrapper_path = REPO / WRAPPER_REL
    violations = scan_unified_pipeline_wrapper(
        wrapper_path.read_text(), filename=str(WRAPPER_REL)
    )
    assert not violations, "\n  ".join(violations)


def test_unified_pipeline_wrapper_scanner_rejects_missing_or_misordered_sync_warp() -> (
    None
):
    pipeline_async_ok = """
class PipelineAsync:
    def consumer_release(self, state, *, loc=None, ip=None):
        cute.arch.fence_view_async_shared(loc=loc, ip=ip)
        self.sync_object_empty.arrive(state.index, self.consumer_mask, loc=loc, ip=ip)
"""
    missing_sync_warp = (
        pipeline_async_ok
        + """
class PipelineTmaAsync:
    def consumer_release(self, state, *, loc=None, ip=None):
        cute.arch.fence_view_async_shared(loc=loc, ip=ip)
        if_generate(self.is_signaling_thread, lambda: self.sync_object_empty.arrive(state.index, self.consumer_mask))
"""
    )
    assert scan_unified_pipeline_wrapper(missing_sync_warp)

    misordered_sync_warp = (
        pipeline_async_ok
        + """
class PipelineTmaAsync:
    def consumer_release(self, state, *, loc=None, ip=None):
        cute.arch.sync_warp(loc=loc, ip=ip)
        cute.arch.fence_view_async_shared(loc=loc, ip=ip)
        if_generate(self.is_signaling_thread, lambda: self.sync_object_empty.arrive(state.index, self.consumer_mask))
"""
    )
    assert scan_unified_pipeline_wrapper(misordered_sync_warp)

    conditional_sync_warp = (
        pipeline_async_ok
        + """
class PipelineTmaAsync:
    def consumer_release(self, state, *, loc=None, ip=None):
        cute.arch.fence_view_async_shared(loc=loc, ip=ip)
        if_generate(self.is_signaling_thread, lambda: (cute.arch.sync_warp(), self.sync_object_empty.arrive(state.index, self.consumer_mask)))
"""
    )
    assert scan_unified_pipeline_wrapper(conditional_sync_warp)

    good = (
        pipeline_async_ok
        + """
class PipelineTmaAsync:
    def consumer_release(self, state, *, loc=None, ip=None):
        cute.arch.fence_view_async_shared(loc=loc, ip=ip)
        cute.arch.sync_warp(loc=loc, ip=ip)
        if_generate(self.is_signaling_thread, lambda: self.sync_object_empty.arrive(state.index, self.consumer_mask))
"""
    )
    assert not scan_unified_pipeline_wrapper(good)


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


def _has_call_or_control_flow(stmt: ast.stmt) -> bool:
    return any(
        isinstance(
            sub, (ast.Call, ast.If, ast.For, ast.AsyncFor, ast.While, ast.With, ast.Try)
        )
        for sub in ast.walk(stmt)
    )


def _is_tid_guard(test: ast.AST) -> bool:
    return any(isinstance(sub, ast.Name) and sub.id == "tid" for sub in ast.walk(test))


def _is_thread_or_lane_guard(test: ast.AST) -> bool:
    names = {sub.id for sub in ast.walk(test) if isinstance(sub, ast.Name)}
    return bool(names & {"tid", "lane", "local_tid", "tidx", "tx", "thread"})


def _scan_empty_mbarrier_releases(
    root_stmts: list[ast.stmt],
    *,
    filename: str,
    arrive_pred,
    sync_pred,
    allow_elect_one: bool,
    thread_guard_pred,
    sync_desc: str,
) -> tuple[int, list[str]]:
    """Shared reverse-scan verifier for hand-rolled empty-mbarrier releases.

    Validates that every empty-slot ``mbarrier_arrive`` statement (bare, inside
    ``with cute.arch.elect_one():``, or inside a thread/lane guard ``if``) has:
      1. no intervening calls or control flow before the arrive inside its guard,
      2. a preceding unconditional sync barrier matching ``sync_pred`` in the
         enclosing convergent block with no intervening calls or control flow,
      3. a preceding unconditional async.shared CTA fence strictly before that
         sync barrier with no intervening calls or control flow.
    """
    release_count = 0
    violations: list[str] = []

    def _direct_arrives(stmts: list[ast.stmt]) -> list[ast.Call]:
        return [
            stmt.value
            for stmt in stmts
            if isinstance(stmt, ast.Expr) and arrive_pred(stmt.value)
        ]

    def _validate_release(
        stmts: list[ast.stmt], release_idx: int, arrives: list[ast.Call]
    ) -> None:
        nonlocal release_count
        release_count += len(arrives)
        line = arrives[0].lineno

        sync_idx: int | None = None
        for i in range(release_idx - 1, -1, -1):
            candidate = stmts[i]
            if isinstance(candidate, ast.Expr) and sync_pred(candidate.value):
                sync_idx = i
                break
            if _has_call_or_control_flow(candidate):
                break
        if sync_idx is None:
            # Distinguish "no sync at all" vs "intervening call/control flow".
            earlier_sync = next(
                (
                    i
                    for i in range(release_idx - 1, -1, -1)
                    if isinstance(stmts[i], ast.Expr) and sync_pred(stmts[i].value)
                ),
                None,
            )
            if earlier_sync is not None:
                violations.append(
                    f"{filename}:{line}: unexpected call or control flow between "
                    f"{sync_desc} and empty-mbarrier release"
                )
            else:
                violations.append(
                    f"{filename}:{line}: empty-mbarrier release lacks preceding "
                    f"unconditional {sync_desc} in enclosing block"
                )
            return

        fence_idx: int | None = None
        for i in range(sync_idx - 1, -1, -1):
            candidate = stmts[i]
            if isinstance(candidate, ast.Expr) and _is_async_shared_cta_fence_call(
                candidate.value
            ):
                fence_idx = i
                break
            if _has_call_or_control_flow(candidate):
                break
        if fence_idx is None:
            earlier_fence = next(
                (
                    i
                    for i in range(sync_idx - 1, -1, -1)
                    if isinstance(stmts[i], ast.Expr)
                    and _is_async_shared_cta_fence_call(stmts[i].value)
                ),
                None,
            )
            if earlier_fence is not None:
                violations.append(
                    f"{filename}:{line}: unexpected call or control flow between "
                    f"async.shared CTA fence and {sync_desc}"
                )
            else:
                violations.append(
                    f"{filename}:{line}: empty-mbarrier release lacks unconditional "
                    f"async.shared CTA fence before {sync_desc}"
                )

    def _check_branch_prefix(branch: list[ast.stmt]) -> None:
        for b_idx, b_stmt in enumerate(branch):
            if isinstance(b_stmt, ast.Expr) and arrive_pred(b_stmt.value):
                if any(_has_call_or_control_flow(prev) for prev in branch[:b_idx]):
                    violations.append(
                        f"{filename}:{b_stmt.value.lineno}: unexpected call or "
                        "control flow inside release guard before empty-mbarrier arrive"
                    )

    def _walk_stmts(stmts: list[ast.stmt]) -> None:
        for idx, stmt in enumerate(stmts):
            if isinstance(stmt, ast.Expr) and arrive_pred(stmt.value):
                _validate_release(stmts, idx, [stmt.value])
                continue

            if allow_elect_one and _is_elect_one_with(stmt):
                arrives = _direct_arrives(stmt.body)
                if arrives:
                    _check_branch_prefix(stmt.body)
                    _validate_release(stmts, idx, arrives)
                    continue

            if isinstance(stmt, ast.If):
                branch_arrives = _direct_arrives(stmt.body) + _direct_arrives(
                    stmt.orelse
                )
                has_inner_sync = any(
                    isinstance(s, ast.Expr) and sync_pred(s.value)
                    for s in (*stmt.body, *stmt.orelse)
                )
                if branch_arrives and (
                    thread_guard_pred(stmt.test) or not has_inner_sync
                ):
                    for branch in (stmt.body, stmt.orelse):
                        _check_branch_prefix(branch)
                    _validate_release(stmts, idx, branch_arrives)
                    continue

            for attr in ("body", "orelse", "finalbody"):
                child_stmts = getattr(stmt, attr, None)
                if isinstance(child_stmts, list):
                    _walk_stmts(child_stmts)
            if isinstance(stmt, ast.Try):
                for handler in stmt.handlers:
                    _walk_stmts(handler.body)

    _walk_stmts(root_stmts)
    return release_count, violations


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

    return _scan_empty_mbarrier_releases(
        cls_node.body,
        filename=filename,
        arrive_pred=_is_empty_mbarrier_arrive_call,
        sync_pred=_is_math_barrier3_call,
        allow_elect_one=False,
        thread_guard_pred=_is_tid_guard,
        sync_desc="barrier(barrier_id=3)",
    )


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


def _is_mbarrier_init_call(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Call)
        and _dotted_name(node.func) == "cute.arch.mbarrier_init"
    )


def _is_mbarrier_init_fence_call(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Call)
        and _dotted_name(node.func) == "cute.arch.mbarrier_init_fence"
    )


def _is_cta_barrier_call(node: ast.AST) -> bool:
    if not isinstance(node, ast.Call):
        return False
    return _dotted_name(node.func) in {
        "cute.arch.sync_threads",
        "cute.arch.barrier",
    }


def _is_mbarrier_use_call(node: ast.AST) -> bool:
    if not isinstance(node, ast.Call):
        return False
    return _dotted_name(node.func) in {
        "cute.arch.mbarrier_wait",
        "cute.arch.mbarrier_arrive",
        "cute.arch.mbarrier_arrive_and_expect_tx",
        "cute.arch.mbarrier_expect_tx",
    }


def _is_sync_warp_call(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Call) and _dotted_name(node.func) == "cute.arch.sync_warp"
    )


def _is_elect_one_with(node: ast.AST) -> bool:
    if not isinstance(node, ast.With):
        return False
    return any(
        isinstance(item.context_expr, ast.Call)
        and _dotted_name(item.context_expr.func) == "cute.arch.elect_one"
        for item in node.items
    )


def _is_plain_mbarrier_arrive_call(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Call)
        and _dotted_name(node.func) == "cute.arch.mbarrier_arrive"
    )


def _expr_references_empty_mbarrier(arg: ast.AST) -> bool:
    names = {sub.id for sub in ast.walk(arg) if isinstance(sub, ast.Name)}
    attrs = {sub.attr for sub in ast.walk(arg) if isinstance(sub, ast.Attribute)}
    tokens = names | attrs
    return bool(tokens & {"empty", "empty_bar", "n_buf", "kv_stages"})


def _is_any_empty_mbarrier_arrive_call(node: ast.AST) -> bool:
    if not _is_plain_mbarrier_arrive_call(node) or not node.args:
        return False
    return _expr_references_empty_mbarrier(node.args[0])


def _is_empty_mbarrier_wait_call(node: ast.AST) -> bool:
    if not isinstance(node, ast.Call):
        return False
    if _dotted_name(node.func) != "cute.arch.mbarrier_wait" or not node.args:
        return False
    return _expr_references_empty_mbarrier(node.args[0])


def _is_full_mbarrier_wait_call(node: ast.AST) -> bool:
    if not isinstance(node, ast.Call):
        return False
    if _dotted_name(node.func) != "cute.arch.mbarrier_wait" or not node.args:
        return False
    return not _expr_references_empty_mbarrier(node.args[0])


def _stmt_contains(stmt: ast.stmt, predicate) -> bool:
    return any(predicate(sub) for sub in ast.walk(stmt))


def _is_direct_call_stmt(stmt: ast.stmt, predicate) -> bool:
    return isinstance(stmt, ast.Expr) and predicate(stmt.value)


def scan_source_for_mbarrier_init_fencing(
    source: str, filename: str = "<string>"
) -> tuple[int, list[str]]:
    """Verify every ``cute.arch.mbarrier_init`` is followed by ``mbarrier_init_fence()``.

    For each ``mbarrier_init`` call, walk outward through enclosing statement lists
    within the same function and verify that an unconditional
    ``cute.arch.mbarrier_init_fence()`` appears before any CTA barrier
    (``sync_threads`` / ``barrier``) or any mbarrier wait/arrive/expect_tx call.
    """
    tree = ast.parse(source, filename=filename)
    init_count = 0
    violations: list[str] = []

    def _walk(
        stmts: list[ast.stmt],
        enclosing_lists: list[tuple[list[ast.stmt], int]],
    ) -> None:
        nonlocal init_count
        for idx, stmt in enumerate(stmts):
            if _is_direct_call_stmt(stmt, _is_mbarrier_init_call):
                init_count += 1
                fenced = False
                blocked_reason: str | None = None
                chain = [(stmts, idx), *reversed(enclosing_lists)]
                for block, pos in chain:
                    for after in block[pos + 1 :]:
                        if _is_direct_call_stmt(after, _is_mbarrier_init_fence_call):
                            fenced = True
                            break
                        if _stmt_contains(after, _is_mbarrier_init_call):
                            continue
                        if _stmt_contains(after, _is_cta_barrier_call):
                            blocked_reason = "CTA barrier reached before cute.arch.mbarrier_init_fence()"
                            break
                        if _stmt_contains(after, _is_mbarrier_use_call):
                            blocked_reason = "mbarrier use reached before cute.arch.mbarrier_init_fence()"
                            break
                    if fenced or blocked_reason is not None:
                        break
                if not fenced:
                    reason = blocked_reason or "missing cute.arch.mbarrier_init_fence()"
                    violations.append(
                        f"{filename}:{stmt.lineno}: mbarrier_init lacks fence ({reason})"
                    )
                continue

            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                _walk(stmt.body, [])
                continue

            next_chain = [*enclosing_lists, (stmts, idx)]
            for attr in ("body", "orelse", "finalbody"):
                child = getattr(stmt, attr, None)
                if isinstance(child, list):
                    _walk(child, next_chain)
            if isinstance(stmt, ast.Try):
                for handler in stmt.handlers:
                    _walk(handler.body, next_chain)

    _walk(tree.body, [])
    return init_count, violations


def scan_source_for_elect_one_mbarrier_arrive(
    source: str, filename: str = "<string>"
) -> tuple[int, list[str]]:
    """Verify every ``with cute.arch.elect_one(): mbarrier_arrive(...)`` has fence + sync_warp."""
    tree = ast.parse(source, filename=filename)
    site_count = 0
    violations: list[str] = []

    def _walk(stmts: list[ast.stmt]) -> None:
        nonlocal site_count
        for idx, stmt in enumerate(stmts):
            if _is_elect_one_with(stmt) and any(
                _is_direct_call_stmt(b, _is_plain_mbarrier_arrive_call)
                for b in stmt.body
            ):
                site_count += 1
                sync_idx: int | None = None
                for i in range(idx - 1, -1, -1):
                    if _is_direct_call_stmt(stmts[i], _is_sync_warp_call):
                        sync_idx = i
                        break
                    if _has_call_or_control_flow(stmts[i]):
                        break
                if sync_idx is None:
                    violations.append(
                        f"{filename}:{stmt.lineno}: elect_one() mbarrier_arrive lacks "
                        "immediately preceding cute.arch.sync_warp()"
                    )
                else:
                    fence_idx: int | None = None
                    for i in range(sync_idx - 1, -1, -1):
                        if _is_direct_call_stmt(
                            stmts[i], _is_async_shared_cta_fence_call
                        ):
                            fence_idx = i
                            break
                        if _has_call_or_control_flow(stmts[i]):
                            break
                    if fence_idx is None:
                        violations.append(
                            f"{filename}:{stmt.lineno}: elect_one() mbarrier_arrive lacks "
                            "unconditional async.shared CTA fence before cute.arch.sync_warp()"
                        )

            for attr in ("body", "orelse", "finalbody"):
                child = getattr(stmt, attr, None)
                if isinstance(child, list):
                    _walk(child)
            if isinstance(stmt, ast.Try):
                for handler in stmt.handlers:
                    _walk(handler.body)

    _walk(tree.body)
    return site_count, violations


def _is_warp_guard(test: ast.AST) -> bool:
    names = {sub.id for sub in ast.walk(test) if isinstance(sub, ast.Name)}
    return bool(
        names & {"warp", "warp_id", "warp_idx", "warp_q_idx", "warp_linear_idx"}
    )


def _is_sync_for_empty_arrive(node: ast.AST) -> bool:
    return _is_cta_barrier_call(node) or _is_sync_warp_call(node)


def scan_source_for_empty_mbarrier_releases(
    source: str, filename: str = "<string>"
) -> tuple[int, list[str]]:
    """Verify every hand-rolled empty-mbarrier release across b12x is fenced before sync."""
    tree = ast.parse(source, filename=filename)
    return _scan_empty_mbarrier_releases(
        tree.body,
        filename=filename,
        arrive_pred=_is_any_empty_mbarrier_arrive_call,
        sync_pred=_is_sync_for_empty_arrive,
        allow_elect_one=True,
        thread_guard_pred=_is_thread_or_lane_guard,
        sync_desc="sync_warp()/barrier()/sync_threads()",
    )


def _expr_symbols(expr: ast.AST) -> set[str]:
    symbols: set[str] = set()
    for sub in ast.walk(expr):
        if isinstance(sub, ast.Name):
            symbols.add(sub.id)
        elif isinstance(sub, ast.Attribute):
            symbols.add(sub.attr)
    return symbols


def _is_tma_fill_call(node: ast.AST) -> bool:
    if not isinstance(node, ast.Call):
        return False
    callee = _dotted_name(node.func) or ""
    leaf = callee.rsplit(".", 1)[-1]
    return (
        leaf
        in {
            "cp_async_bulk_g2s_mbar",
            "cp_async_bulk_g2s_mbar_l2hint",
            "_issue_tma_copy",
            "io_issue_gather_glm_mg",
            "io_issue_gather_dsv4_nope",
            "issue_dense_page_gather",
        }
        or "_cp_async_bulk" in leaf
        or "tma_copy" in leaf
    )


def _collect_tma_guard_symbols(stmts: list[ast.stmt]) -> set[str]:
    """Collect symbols referenced in const_expr guards around TMA loads or waits."""
    symbols: set[str] = set()

    def _walk(nodes: list[ast.stmt]) -> None:
        for stmt in nodes:
            if isinstance(stmt, ast.If) and isinstance(stmt.test, ast.Call):
                callee = _dotted_name(stmt.test.func)
                if callee in {"const_expr", "cutlass.const_expr"}:
                    if any(
                        _stmt_contains(child, _is_tma_fill_call)
                        or _stmt_contains(child, _is_full_mbarrier_wait_call)
                        for child in (*stmt.body, *stmt.orelse)
                    ):
                        symbols.update(_expr_symbols(stmt.test))
            for attr in ("body", "orelse", "finalbody"):
                child = getattr(stmt, attr, None)
                if isinstance(child, list):
                    _walk(child)
            if isinstance(stmt, ast.Try):
                for handler in stmt.handlers:
                    _walk(handler.body)

    _walk(stmts)
    return symbols


def _is_valid_tma_const_expr_guard(
    test: ast.AST, allowed_guard_symbols: set[str] | None
) -> bool:
    """Accept `const_expr(...)` guards matching a TMA flag or enclosing TMA-issue symbol.

    Uses symbol-name heuristics rather than full boolean dataflow analysis, while
    rejecting direct negations of a TMA flag (e.g. `const_expr(not self.use_tma_b)`).
    """
    if not isinstance(test, ast.Call):
        return False
    callee = _dotted_name(test.func)
    if callee not in {"const_expr", "cutlass.const_expr"} or not test.args:
        return False
    cond = test.args[0]
    if isinstance(cond, ast.Constant):
        return bool(cond.value)
    syms = _expr_symbols(cond) - {"self", "const_expr", "cutlass"}
    if not syms:
        return False
    is_negated = isinstance(cond, ast.UnaryOp) and isinstance(cond.op, ast.Not)
    has_tma_sym = any("tma" in s.lower() for s in syms)
    if is_negated and has_tma_sym:
        return False
    if has_tma_sym:
        return True
    if allowed_guard_symbols is not None and (syms & allowed_guard_symbols):
        return True
    return False


def _eval_strict_const_expr_bool(
    expr: ast.AST, const_bools: dict[str, bool]
) -> bool | None:
    """Strictly evaluate a boolean AST expression over statically known bool bindings."""
    if isinstance(expr, ast.Constant) and isinstance(expr.value, bool):
        return expr.value
    if isinstance(expr, ast.Name):
        return const_bools.get(expr.id)
    if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, ast.Not):
        inner = _eval_strict_const_expr_bool(expr.operand, const_bools)
        return None if inner is None else (not inner)
    if isinstance(expr, ast.BoolOp):
        vals = [_eval_strict_const_expr_bool(v, const_bools) for v in expr.values]
        if isinstance(expr.op, ast.And):
            if any(v is False for v in vals):
                return False
            return True if all(v is True for v in vals) else None
        if isinstance(expr.op, ast.Or):
            if any(v is True for v in vals):
                return True
            return False if all(v is False for v in vals) else None
    return None


def _bind_helper_const_bools(
    callee_fn: ast.FunctionDef, call: ast.Call
) -> dict[str, bool]:
    """Bind literal bool parameter defaults and call-site arguments for a helper call."""
    const_bools: dict[str, bool] = {}
    pos_args = callee_fn.args.args
    pos_defaults = callee_fn.args.defaults
    default_offset = len(pos_args) - len(pos_defaults)
    for idx, default in enumerate(pos_defaults):
        if isinstance(default, ast.Constant) and isinstance(default.value, bool):
            const_bools[pos_args[default_offset + idx].arg] = default.value
    for arg, default in zip(callee_fn.args.kwonlyargs, callee_fn.args.kw_defaults):
        if isinstance(default, ast.Constant) and isinstance(default.value, bool):
            const_bools[arg.arg] = default.value
    for idx, arg_val in enumerate(call.args):
        if idx < len(pos_args):
            name = pos_args[idx].arg
            if isinstance(arg_val, ast.Constant) and isinstance(arg_val.value, bool):
                const_bools[name] = arg_val.value
            else:
                const_bools.pop(name, None)
    for kw in call.keywords:
        if kw.arg is None:
            continue
        if isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, bool):
            const_bools[kw.arg] = kw.value.value
        else:
            const_bools.pop(kw.arg, None)
    return const_bools


def _is_range_constexpr_for(stmt: ast.stmt) -> str | None:
    if (
        isinstance(stmt, ast.For)
        and isinstance(stmt.target, ast.Name)
        and isinstance(stmt.iter, ast.Call)
        and _dotted_name(stmt.iter.func)
        in {"range_constexpr", "cutlass.range_constexpr"}
    ):
        return stmt.target.id
    return None


def _stmt_is_unconditional_or_const_expr_fence(
    stmt: ast.stmt,
    *,
    allowed_guard_symbols: set[str] | None = None,
    const_bools: dict[str, bool] | None = None,
) -> bool:
    if _is_direct_call_stmt(stmt, _is_async_shared_cta_fence_call):
        return True
    if isinstance(stmt, ast.If):
        if const_bools is not None:
            if (
                isinstance(stmt.test, ast.Call)
                and _dotted_name(stmt.test.func) in {"const_expr", "cutlass.const_expr"}
                and stmt.test.args
                and _eval_strict_const_expr_bool(stmt.test.args[0], const_bools) is True
            ):
                return any(
                    _is_direct_call_stmt(b, _is_async_shared_cta_fence_call)
                    for b in stmt.body
                )
            return False
        if _is_valid_tma_const_expr_guard(stmt.test, allowed_guard_symbols):
            return any(
                _is_direct_call_stmt(b, _is_async_shared_cta_fence_call)
                for b in stmt.body
            )
    return False


def _is_consumer_release_barrier_stmt(
    stmt: ast.stmt, *, const_bools: dict[str, bool] | None = None
) -> bool:
    if _is_direct_call_stmt(stmt, _is_cta_barrier_call):
        return True
    if _is_direct_call_stmt(stmt, _is_sync_warp_call):
        return True
    if _is_direct_call_stmt(stmt, _is_plain_mbarrier_arrive_call):
        return True
    if isinstance(stmt, ast.If) and isinstance(stmt.test, ast.Call):
        callee = _dotted_name(stmt.test.func)
        if callee in {"const_expr", "cutlass.const_expr"}:
            if const_bools is not None:
                if (
                    not stmt.test.args
                    or _eval_strict_const_expr_bool(stmt.test.args[0], const_bools)
                    is not True
                ):
                    return False
            return any(
                _is_direct_call_stmt(b, _is_cta_barrier_call)
                or _is_direct_call_stmt(b, _is_plain_mbarrier_arrive_call)
                for b in stmt.body
            )
    return False


def _stmt_has_fenced_consumer_release(
    stmt: ast.stmt,
    following: list[ast.stmt],
    *,
    allowed_guard_symbols: set[str] | None,
    const_bools: dict[str, bool] | None = None,
) -> bool:
    if not _stmt_is_unconditional_or_const_expr_fence(
        stmt, allowed_guard_symbols=allowed_guard_symbols, const_bools=const_bools
    ):
        return False
    # A fence immediately followed by a release barrier or a compile-time-guarded
    # release barrier (e.g. w4a8_phase2 no_tail_barrier or forward_paged
    # num_stages == 1), or enclosing both the fence and barrier in the same
    # const_expr block, is a valid consumer-side fence.
    if isinstance(stmt, ast.If):
        for idx, b in enumerate(stmt.body):
            if _is_direct_call_stmt(b, _is_async_shared_cta_fence_call):
                for inner_nxt in stmt.body[idx + 1 :]:
                    if _is_consumer_release_barrier_stmt(
                        inner_nxt, const_bools=const_bools
                    ):
                        return True
                    if _has_call_or_control_flow(inner_nxt):
                        break
    for nxt in following:
        if _is_consumer_release_barrier_stmt(nxt, const_bools=const_bools):
            return True
        if isinstance(nxt, ast.If):
            if const_bools is not None:
                break
            if _stmt_contains(nxt, _is_cta_barrier_call) or _stmt_contains(
                nxt,
                lambda n: isinstance(n, ast.Call)
                and _dotted_name(n.func)
                in {
                    "self._arrive_w4a8_stage_done",
                    "cute.arch.mbarrier_arrive",
                    "cute.arch.sync_warp",
                },
            ):
                return True
            break
        if _has_call_or_control_flow(nxt):
            break
    return False


def _stmt_direct_helper_call(stmt: ast.stmt) -> ast.Call | None:
    if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
        return stmt.value
    if isinstance(stmt, ast.Assign) and isinstance(stmt.value, ast.Call):
        return stmt.value
    return None


def _loop_has_fenced_consumer_release(
    stmts: list[ast.stmt],
    *,
    allowed_guard_symbols: set[str] | None = None,
    module_funcs: dict[str, ast.FunctionDef] | None = None,
    const_bools: dict[str, bool] | None = None,
    constexpr_loop_vars: set[str] | None = None,
) -> bool:
    """Return True if a consumer-side async.shared CTA fence precedes a release barrier."""
    loop_vars = constexpr_loop_vars or set()
    for idx, stmt in enumerate(stmts):
        if _stmt_has_fenced_consumer_release(
            stmt,
            stmts[idx + 1 :],
            allowed_guard_symbols=allowed_guard_symbols,
            const_bools=const_bools,
        ):
            return True
        if module_funcs is not None:
            call = _stmt_direct_helper_call(stmt)
            if call is not None and isinstance(call.func, ast.Name):
                callee_fn = module_funcs.get(call.func.id)
                if callee_fn is not None:
                    bound_bools = _bind_helper_const_bools(callee_fn, call)
                    if _loop_has_fenced_consumer_release(
                        callee_fn.body,
                        allowed_guard_symbols=None,
                        module_funcs=None,
                        const_bools=bound_bools,
                        constexpr_loop_vars=set(),
                    ):
                        return True
        # Do not credit a fence placed inside a producer-only warp, single-thread/lane,
        # or elect_one guard after wait.
        if isinstance(stmt, ast.If) and (
            _is_warp_guard(stmt.test) or _is_thread_or_lane_guard(stmt.test)
        ):
            continue
        if _is_elect_one_with(stmt):
            continue
        if const_bools is not None and isinstance(stmt, ast.If):
            if (
                isinstance(stmt.test, ast.Call)
                and _dotted_name(stmt.test.func) in {"const_expr", "cutlass.const_expr"}
                and stmt.test.args
            ):
                cond = stmt.test.args[0]
                eval_val = _eval_strict_const_expr_bool(cond, const_bools)
                if eval_val is True:
                    branches = (stmt.body,)
                elif eval_val is False:
                    branches = (stmt.orelse,)
                elif _expr_symbols(cond) & loop_vars:
                    branches = (stmt.body, stmt.orelse)
                else:
                    branches = ()
                for branch in branches:
                    if branch and _loop_has_fenced_consumer_release(
                        branch,
                        allowed_guard_symbols=allowed_guard_symbols,
                        module_funcs=module_funcs,
                        const_bools=const_bools,
                        constexpr_loop_vars=loop_vars,
                    ):
                        return True
            continue
        next_loop_vars = loop_vars
        loop_var = _is_range_constexpr_for(stmt)
        if loop_var is not None:
            next_loop_vars = loop_vars | {loop_var}
        for attr in ("body", "orelse", "finalbody"):
            child = getattr(stmt, attr, None)
            if isinstance(child, list) and _loop_has_fenced_consumer_release(
                child,
                allowed_guard_symbols=allowed_guard_symbols,
                module_funcs=module_funcs,
                const_bools=const_bools,
                constexpr_loop_vars=next_loop_vars,
            ):
                return True
        if isinstance(stmt, ast.Try):
            for handler in stmt.handlers:
                if _loop_has_fenced_consumer_release(
                    handler.body,
                    allowed_guard_symbols=allowed_guard_symbols,
                    module_funcs=module_funcs,
                    const_bools=const_bools,
                    constexpr_loop_vars=next_loop_vars,
                ):
                    return True
    return False


def _find_unfenced_tma_refill_barriers(
    stmts: list[ast.stmt],
    *,
    filename: str,
    allowed_guard_symbols: set[str] | None,
) -> list[str]:
    """Check every CTA barrier immediately preceding an in-loop TMA refill."""
    violations: list[str] = []

    def _walk(
        nodes: list[ast.stmt],
        *,
        seen_wait_in_scope: bool,
        seen_consume_in_scope: bool,
    ) -> tuple[bool, bool]:
        seen_wait = seen_wait_in_scope
        seen_consume = seen_consume_in_scope
        for idx, stmt in enumerate(nodes):
            # When a CTA barrier (or const_expr-guarded CTA barrier) follows
            # post-wait SMEM consumption and is directly followed by an in-loop
            # TMA refill (e.g., forward_paged K-expand, V-expand, or single-stage
            # tail refill), require an immediately preceding async.shared CTA
            # fence rather than stopping after the first fenced release.
            if (
                seen_wait
                and seen_consume
                and idx + 1 < len(nodes)
                and _stmt_contains(nodes[idx + 1], _is_tma_fill_call)
            ):
                is_direct_barrier = _is_direct_call_stmt(stmt, _is_cta_barrier_call)
                is_const_barrier = (
                    isinstance(stmt, ast.If)
                    and isinstance(stmt.test, ast.Call)
                    and _dotted_name(stmt.test.func)
                    in {"const_expr", "cutlass.const_expr"}
                    and any(
                        _is_direct_call_stmt(b, _is_cta_barrier_call)
                        or (
                            isinstance(b, ast.If)
                            and _is_consumer_release_barrier_stmt(b)
                        )
                        for b in stmt.body
                    )
                )
                if is_direct_barrier:
                    fenced = idx > 0 and _stmt_is_unconditional_or_const_expr_fence(
                        nodes[idx - 1], allowed_guard_symbols=allowed_guard_symbols
                    )
                    if not fenced:
                        violations.append(
                            f"{filename}:{stmt.lineno}: CTA barrier before in-loop TMA "
                            "refill lacks immediately preceding async.shared CTA fence"
                        )
                elif is_const_barrier:
                    fenced_inside = _stmt_has_fenced_consumer_release(
                        stmt,
                        [],
                        allowed_guard_symbols=allowed_guard_symbols,
                    )
                    fenced_before = (
                        idx > 0
                        and _stmt_is_unconditional_or_const_expr_fence(
                            nodes[idx - 1],
                            allowed_guard_symbols=allowed_guard_symbols,
                        )
                    )
                    if not (fenced_inside or fenced_before):
                        violations.append(
                            f"{filename}:{stmt.lineno}: guarded CTA barrier before "
                            "in-loop TMA refill lacks preceding async.shared CTA fence"
                        )

            prev_wait = seen_wait
            prev_consume = seen_consume
            stmt_has_wait = _stmt_contains(stmt, _is_full_mbarrier_wait_call)
            if stmt_has_wait:
                seen_wait = True
            elif seen_wait and not (
                _is_direct_call_stmt(stmt, _is_cta_barrier_call)
                or _stmt_is_unconditional_or_const_expr_fence(
                    stmt, allowed_guard_symbols=allowed_guard_symbols
                )
            ):
                # Any non-wait, non-barrier, non-fence call (e.g. expand/MMA)
                # after mbarrier_wait may issue generic SMEM loads that must be
                # fenced before a subsequent barrier + TMA refill.
                if _stmt_contains(
                    stmt,
                    lambda n: isinstance(n, ast.Call)
                    and not _is_cta_barrier_call(n)
                    and not _is_async_shared_cta_fence_call(n)
                    and not _is_tma_fill_call(n)
                    and (_dotted_name(n.func) or "")
                    not in {
                        "const_expr",
                        "cutlass.const_expr",
                        "cute.arch.cp_async_wait_group",
                        "cute.arch.mbarrier_wait",
                        "Int32",
                        "Float32",
                        "cutlass.select_",
                        "shared_ptr_to_u32",
                    },
                ):
                    seen_consume = True

            if isinstance(stmt, (ast.For, ast.While)):
                # Nested loops are scanned independently by _walk_loops.
                continue
            for attr in ("body", "orelse", "finalbody"):
                child = getattr(stmt, attr, None)
                if isinstance(child, list):
                    child_wait, child_consume = _walk(
                        child,
                        seen_wait_in_scope=prev_wait,
                        seen_consume_in_scope=prev_consume,
                    )
                    seen_wait = seen_wait or child_wait
                    seen_consume = seen_consume or child_consume
            if isinstance(stmt, ast.Try):
                for handler in stmt.handlers:
                    child_wait, child_consume = _walk(
                        handler.body,
                        seen_wait_in_scope=prev_wait,
                        seen_consume_in_scope=prev_consume,
                    )
                    seen_wait = seen_wait or child_wait
                    seen_consume = seen_consume or child_consume
        return seen_wait, seen_consume

    _walk(stmts, seen_wait_in_scope=False, seen_consume_in_scope=False)
    return violations


def _uses_pipeline_consumer_release(node: ast.AST) -> bool:
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call):
            callee = _dotted_name(sub.func)
            if callee is not None and callee.endswith(".consumer_release"):
                return True
    return False


def _is_hand_rolled_tma_file(tree: ast.AST) -> bool:
    tma_names = {
        "cp_async_bulk_g2s_mbar",
        "cp_async_bulk_g2s_mbar_l2hint",
        "CopyBulkTensorTileG2SOp",
        "make_tiled_tma_atom",
        "tma_get_copy_fn",
        "tma_partition",
        "io_issue_gather_glm_mg",
        "io_issue_gather_dsv4_nope",
        "issue_dense_page_gather",
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in tma_names:
            return True
        if isinstance(node, ast.Attribute) and node.attr in tma_names:
            return True
        if isinstance(node, ast.Call):
            callee = _dotted_name(node.func) or ""
            if "_cp_async_bulk" in callee or "tma_copy" in callee:
                return True
    return False


def scan_source_for_hand_rolled_tma_loops(
    source: str, filename: str = "<string>"
) -> tuple[int, list[str]]:
    """Verify every hand-rolled TMA consumer loop fences async.shared before release.

    A hand-rolled TMA consumer loop is either:
      - a ``for`` or ``while`` loop inside a file that uses TMA / ``cp_async_bulk``
        directly (not solely via ``PipelineTmaAsync.consumer_release()``) and
        contains a full-barrier ``cute.arch.mbarrier_wait(...)``, or
      - a chunk-step helper function in such a file that both releases via
        ``cute.arch.barrier(barrier_id=1, ...)`` and waits via a full-barrier
        ``cute.arch.mbarrier_wait(...)`` (such as ``_prefill_mg_chunk_body``).
    """
    tree = ast.parse(source, filename=filename)
    if not _is_hand_rolled_tma_file(tree):
        return 0, []

    checked_loops = 0
    violations: list[str] = []
    module_funcs = {
        node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)
    }

    def _has_direct_full_wait(stmts: list[ast.stmt]) -> bool:
        for stmt in stmts:
            if isinstance(stmt, (ast.For, ast.While)):
                continue
            if isinstance(stmt, ast.Expr) and _is_full_mbarrier_wait_call(stmt.value):
                return True
            for attr in ("body", "orelse", "finalbody"):
                child = getattr(stmt, attr, None)
                if isinstance(child, list) and _has_direct_full_wait(child):
                    return True
            if isinstance(stmt, ast.Try):
                for handler in stmt.handlers:
                    if _has_direct_full_wait(handler.body):
                        return True
        return False

    def _check_body(
        stmts: list[ast.stmt],
        line: int,
        kind: str,
        *,
        allowed_guard_symbols: set[str],
    ) -> None:
        nonlocal checked_loops
        checked_loops += 1
        refill_errs = _find_unfenced_tma_refill_barriers(
            stmts,
            filename=filename,
            allowed_guard_symbols=allowed_guard_symbols,
        )
        violations.extend(refill_errs)
        if _loop_has_fenced_consumer_release(
            stmts,
            allowed_guard_symbols=allowed_guard_symbols,
            module_funcs=module_funcs,
        ):
            return
        # Allow producer-side DMA staging loops that emit
        # fence_proxy("async.shared", space="cta") after mbarrier_wait
        # (the consumer release lives in the peer MMA warp loop).
        has_dma_publish_fence = any(
            _is_async_shared_cta_fence_call(sub) for s in stmts for sub in ast.walk(s)
        )
        is_producer_branch = False
        if has_dma_publish_fence:
            for s in stmts:
                for sub in ast.walk(s):
                    if isinstance(sub, ast.Call):
                        cname = _dotted_name(sub.func) or ""
                        if cname in {
                            "_st_shared_release_i32",
                            "self._arrive_w4a8_stage_ready",
                        }:
                            is_producer_branch = True
                            break
                if is_producer_branch:
                    break
        if not is_producer_branch:
            violations.append(
                f"{filename}:{line}: {kind} waits on mbarrier without a consumer-side "
                "async.shared CTA fence before its release barrier"
            )

    def _has_stage_release_or_refill(stmts: list[ast.stmt]) -> bool:
        for stmt in stmts:
            for sub in ast.walk(stmt):
                if (
                    _is_tma_fill_call(sub)
                    or _is_cta_barrier_call(sub)
                    or _is_sync_warp_call(sub)
                    or _is_plain_mbarrier_arrive_call(sub)
                    or (
                        isinstance(sub, ast.Call)
                        and _dotted_name(sub.func) == "self._arrive_w4a8_stage_done"
                    )
                ):
                    return True
        return False

    def _visit_fn(fn_node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        found_loop_in_fn = False
        fn_guard_symbols = _collect_tma_guard_symbols(fn_node.body)

        def _walk_loops(stmts: list[ast.stmt], *, inside_tma_loop: bool) -> None:
            nonlocal found_loop_in_fn
            for stmt in stmts:
                is_tma_stage_loop = False
                if isinstance(stmt, (ast.For, ast.While)):
                    has_direct_wait = _has_direct_full_wait(stmt.body)
                    has_any_wait = any(
                        _is_full_mbarrier_wait_call(sub) for sub in ast.walk(stmt)
                    )
                    # A nested sub-tile unroll loop (e.g. `for blk in range_constexpr(...)`
                    # waiting on full_V at blk == 0 with no refill/release of its own)
                    # belongs to its enclosing TMA stage loop; any standalone or
                    # nested loop that owns its own refill/release is checked directly.
                    owns_stage = (not inside_tma_loop and has_any_wait) or (
                        has_direct_wait and _has_stage_release_or_refill(stmt.body)
                    )
                    if owns_stage and not _uses_pipeline_consumer_release(stmt):
                        is_tma_stage_loop = True
                        found_loop_in_fn = True
                        _check_body(
                            stmt.body,
                            stmt.lineno,
                            "hand-rolled TMA consumer loop",
                            allowed_guard_symbols=fn_guard_symbols,
                        )
                next_inside = inside_tma_loop or is_tma_stage_loop
                for attr in ("body", "orelse", "finalbody"):
                    child = getattr(stmt, attr, None)
                    if isinstance(child, list):
                        _walk_loops(child, inside_tma_loop=next_inside)
                if isinstance(stmt, ast.Try):
                    for handler in stmt.handlers:
                        _walk_loops(handler.body, inside_tma_loop=next_inside)

        _walk_loops(fn_node.body, inside_tma_loop=False)
        is_kernel = any(
            isinstance(d, ast.Attribute) and d.attr == "kernel"
            for d in fn_node.decorator_list
        )
        if not found_loop_in_fn and not is_kernel:
            first_barrier_idx = next(
                (
                    i
                    for i, s in enumerate(fn_node.body)
                    if _is_direct_call_stmt(s, _is_cta_barrier_call)
                ),
                None,
            )
            has_wait_after_barrier = first_barrier_idx is not None and any(
                _is_full_mbarrier_wait_call(sub)
                for s in fn_node.body[first_barrier_idx + 1 :]
                for sub in ast.walk(s)
            )
            if has_wait_after_barrier and not _uses_pipeline_consumer_release(fn_node):
                _check_body(
                    fn_node.body,
                    fn_node.lineno,
                    f"hand-rolled TMA chunk helper {fn_node.name}",
                    allowed_guard_symbols=fn_guard_symbols,
                )

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            _visit_fn(node)

    return checked_loops, violations


def scan_source_for_w4a8_tma_consumer_fencing(
    source: str, filename: str = "<string>"
) -> tuple[int, list[str]]:
    """Verify W4A8 TMA consumer stage releases in dynamic MoE emit async.shared fence."""
    tree = ast.parse(source, filename=filename)
    if "w4a8_b_tma" not in source:
        return 0, []
    sites = 0
    violations: list[str] = []

    def _is_w4a8_done_call(node: ast.AST) -> bool:
        return (
            isinstance(node, ast.Call)
            and _dotted_name(node.func) == "self._arrive_w4a8_stage_done"
        )

    def _walk(stmts: list[ast.stmt]) -> None:
        nonlocal sites
        for idx, stmt in enumerate(stmts):
            if isinstance(stmt, ast.If) and any(
                _is_direct_call_stmt(b, _is_w4a8_done_call)
                for b in (*stmt.body, *stmt.orelse)
            ):
                sites += 1
                prev = stmts[idx - 1] if idx > 0 else None
                if prev is None or not _stmt_is_unconditional_or_const_expr_fence(prev):
                    violations.append(
                        f"{filename}:{stmt.lineno}: w4a8 stage consumer release lacks "
                        "preceding async.shared CTA fence"
                    )
                continue
            for attr in ("body", "orelse", "finalbody"):
                child = getattr(stmt, attr, None)
                if isinstance(child, list):
                    _walk(child)
            if isinstance(stmt, ast.Try):
                for handler in stmt.handlers:
                    _walk(handler.body)

    _walk(tree.body)
    return sites, violations


def test_all_b12x_mbarrier_inits_have_init_fence() -> None:
    total = 0
    violations: list[str] = []
    for path in sorted(EXP.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        rel = path.relative_to(REPO)
        count, errs = scan_source_for_mbarrier_init_fencing(
            path.read_text(encoding="utf-8"), filename=str(rel)
        )
        total += count
        violations.extend(errs)
    assert total >= 20, f"Expected >=20 mbarrier_init sites in b12x, found {total}"
    assert not violations, (
        "mbarrier_init site(s) missing cute.arch.mbarrier_init_fence():\n  "
        + "\n  ".join(violations)
    )


def test_all_b12x_elect_one_mbarrier_arrives_sync_warp_and_fence() -> None:
    total = 0
    violations: list[str] = []
    for path in sorted(EXP.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        rel = path.relative_to(REPO)
        count, errs = scan_source_for_elect_one_mbarrier_arrive(
            path.read_text(encoding="utf-8"), filename=str(rel)
        )
        total += count
        violations.extend(errs)
    assert total >= 4, (
        f"Expected >=4 elect_one() mbarrier_arrive sites in b12x, found {total}"
    )
    assert not violations, (
        "elect_one() mbarrier_arrive site(s) missing fence_view_async_shared() "
        "and/or sync_warp():\n  " + "\n  ".join(violations)
    )


def test_all_b12x_empty_mbarrier_releases_are_fenced() -> None:
    total = 0
    violations: list[str] = []
    for path in sorted(EXP.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        rel = path.relative_to(REPO)
        count, errs = scan_source_for_empty_mbarrier_releases(
            path.read_text(encoding="utf-8"), filename=str(rel)
        )
        total += count
        violations.extend(errs)
    assert total >= 8, (
        f"Expected >=8 hand-rolled empty-mbarrier release sites in b12x, found {total}"
    )
    assert not violations, (
        "Unfenced hand-rolled empty-mbarrier release(s) in b12x:\n  "
        + "\n  ".join(violations)
    )


def test_all_b12x_hand_rolled_tma_loops_are_fenced() -> None:
    total_loops = 0
    total_w4a8 = 0
    violations: list[str] = []
    for path in sorted(EXP.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        rel = path.relative_to(REPO)
        if rel == WRAPPER_REL:
            continue
        src = path.read_text(encoding="utf-8")
        loops, errs = scan_source_for_hand_rolled_tma_loops(src, filename=str(rel))
        total_loops += loops
        violations.extend(errs)
        w4a8_sites, w4a8_errs = scan_source_for_w4a8_tma_consumer_fencing(
            src, filename=str(rel)
        )
        total_w4a8 += w4a8_sites
        violations.extend(w4a8_errs)
    assert total_loops >= 15, (
        f"Expected >=15 hand-rolled TMA consumer loops across b12x, found {total_loops}"
    )
    assert total_w4a8 >= 2, (
        f"Expected >=2 W4A8 TMA consumer release sites in dynamic MoE, found {total_w4a8}"
    )
    assert not violations, (
        "Unfenced hand-rolled TMA consumer loop(s) in b12x:\n  "
        + "\n  ".join(violations)
    )


def test_generalized_tma_scanners_catch_regressions() -> None:
    # 1. mbarrier_init_fence scanner.
    good_init = (
        "def k():\n"
        "    if tid == 0:\n"
        "        cute.arch.mbarrier_init(mbar, 1)\n"
        "    cute.arch.mbarrier_init_fence()\n"
        "    cute.arch.sync_threads()\n"
    )
    cnt, errs = scan_source_for_mbarrier_init_fencing(good_init)
    assert cnt == 1 and not errs

    bad_inits = [
        # Missing mbarrier_init_fence before sync_threads.
        (
            "def k():\n"
            "    if tid == 0:\n"
            "        cute.arch.mbarrier_init(mbar, 1)\n"
            "    cute.arch.sync_threads()\n"
        ),
        # Fence placed after sync_threads.
        (
            "def k():\n"
            "    if tid == 0:\n"
            "        cute.arch.mbarrier_init(mbar, 1)\n"
            "    cute.arch.sync_threads()\n"
            "    cute.arch.mbarrier_init_fence()\n"
        ),
    ]
    for sample in bad_inits:
        cnt, errs = scan_source_for_mbarrier_init_fencing(sample)
        assert cnt == 1 and errs, f"Expected violation for:\n{sample}"

    # 2. elect_one() mbarrier_arrive scanner.
    good_elect = (
        "def k():\n"
        "    cute.arch.fence_view_async_shared()\n"
        "    cute.arch.sync_warp()\n"
        "    with cute.arch.elect_one():\n"
        "        cute.arch.mbarrier_arrive(empty + buf)\n"
    )
    cnt, errs = scan_source_for_elect_one_mbarrier_arrive(good_elect)
    assert cnt == 1 and not errs

    bad_elects = [
        # Missing both fence and sync_warp.
        (
            "def k():\n"
            "    with cute.arch.elect_one():\n"
            "        cute.arch.mbarrier_arrive(empty + buf)\n"
        ),
        # Missing sync_warp between fence and elect_one.
        (
            "def k():\n"
            "    cute.arch.fence_view_async_shared()\n"
            "    with cute.arch.elect_one():\n"
            "        cute.arch.mbarrier_arrive(empty + buf)\n"
        ),
        # Missing fence before sync_warp.
        (
            "def k():\n"
            "    cute.arch.sync_warp()\n"
            "    with cute.arch.elect_one():\n"
            "        cute.arch.mbarrier_arrive(empty + buf)\n"
        ),
    ]
    for sample in bad_elects:
        cnt, errs = scan_source_for_elect_one_mbarrier_arrive(sample)
        assert cnt == 1 and errs, f"Expected violation for:\n{sample}"

    # 3. Hand-rolled TMA loop scanner (including misplaced producer-warp fence).
    good_loop = (
        "def k():\n"
        "    for i in range(n):\n"
        "        cp_async_bulk_g2s_mbar(dst, src, sz, mbar)\n"
        "        cute.arch.mbarrier_wait(mbar, phase=0)\n"
        "        consume()\n"
        "        cute.arch.fence_view_async_shared()\n"
        "        cute.arch.sync_threads()\n"
    )
    cnt, errs = scan_source_for_hand_rolled_tma_loops(good_loop)
    assert cnt == 1 and not errs

    good_helper_loop = (
        "def _release_helper(empty_mbar_ptr, *, arrive_empty=False):\n"
        "    if cutlass.const_expr(arrive_empty):\n"
        "        cute.arch.fence_view_async_shared()\n"
        "        cute.arch.mbarrier_arrive(empty_mbar_ptr)\n"
        "\n"
        "def k():\n"
        "    for i in range(n):\n"
        "        cp_async_bulk_g2s_mbar(dst, src, sz, mbar)\n"
        "        _release_helper(empty_mbar_ptr, arrive_empty=True)\n"
        "        cute.arch.mbarrier_wait(mbar, phase=0)\n"
    )
    cnt, errs = scan_source_for_hand_rolled_tma_loops(good_helper_loop)
    assert cnt == 1 and not errs

    bad_loops = [
        # Cross-proxy sync_threads without async.shared fence.
        (
            "def k():\n"
            "    for i in range(n):\n"
            "        cp_async_bulk_g2s_mbar(dst, src, sz, mbar)\n"
            "        cute.arch.mbarrier_wait(mbar, phase=0)\n"
            "        consume()\n"
            "        cute.arch.sync_threads()\n"
        ),
        # Misplaced fence inside producer-only warp guard after empty wait.
        (
            "def k():\n"
            "    for i in range(n):\n"
            "        tma_partition(a)\n"
            "        cute.arch.mbarrier_wait(full_K + buf, phase=0)\n"
            "        consume()\n"
            "        with cute.arch.elect_one():\n"
            "            cute.arch.mbarrier_arrive(empty + buf)\n"
            "        if warp == Int32(0):\n"
            "            cute.arch.mbarrier_wait(empty + buf, phase=0)\n"
            "            cute.arch.fence_view_async_shared()\n"
        ),
        # Multi-release loop: second TMA refill barrier missing fence must be caught
        # even when the first release is fenced (e.g. forward_paged K/V expand).
        (
            "def k():\n"
            "    while tile_base < chunk_end:\n"
            "        cute.arch.mbarrier_wait(mbar_ptr_K, phase=0)\n"
            "        expand_k()\n"
            "        cute.arch.fence_view_async_shared()\n"
            "        cute.arch.sync_threads()\n"
            "        if warp == 0:\n"
            "            self._issue_tma_copy(load_K)\n"
            "        cute.arch.mbarrier_wait(mbar_ptr_V, phase=0)\n"
            "        expand_v()\n"
            "        cute.arch.sync_threads()\n"
            "        if warp == 0:\n"
            "            self._issue_tma_copy(load_V)\n"
        ),
        # Nested TMA consumer loop inside an outer TMA loop: inner unfenced loop must be caught.
        (
            "def k():\n"
            "    for outer in range(m):\n"
            "        cp_async_bulk_g2s_mbar(dst, src, sz, mbar0)\n"
            "        cute.arch.mbarrier_wait(mbar0, phase=0)\n"
            "        for inner in range(n):\n"
            "            cp_async_bulk_g2s_mbar(dst2, src2, sz, mbar1)\n"
            "            cute.arch.mbarrier_wait(mbar1, phase=0)\n"
            "            consume_inner()\n"
            "            cute.arch.sync_threads()\n"
            "        cute.arch.fence_view_async_shared()\n"
            "        cute.arch.sync_threads()\n"
        ),
        # Bogus const_expr(False) fence guard must not satisfy TMA consumer fencing.
        (
            "def k():\n"
            "    for i in range(n):\n"
            "        cp_async_bulk_g2s_mbar(dst, src, sz, mbar)\n"
            "        cute.arch.mbarrier_wait(mbar, phase=0)\n"
            "        consume()\n"
            "        if const_expr(False):\n"
            "            cute.arch.fence_view_async_shared()\n"
            "        cute.arch.sync_threads()\n"
        ),
        # Negated TMA flag guard must not satisfy TMA consumer fencing.
        (
            "def k():\n"
            "    for i in range(n):\n"
            "        if cutlass.const_expr(self.use_tma_b):\n"
            "            cp_async_bulk_g2s_mbar(dst, src, sz, mbar)\n"
            "        cute.arch.mbarrier_wait(mbar, phase=0)\n"
            "        consume()\n"
            "        if cutlass.const_expr(not self.use_tma_b):\n"
            "            cute.arch.fence_view_async_shared()\n"
            "        cute.arch.sync_threads()\n"
        ),
        # Helper called with arrive_empty=False must not satisfy TMA consumer fencing.
        (
            "def _release_helper(empty_mbar_ptr, *, arrive_empty=False):\n"
            "    if cutlass.const_expr(arrive_empty):\n"
            "        cute.arch.fence_view_async_shared()\n"
            "        cute.arch.mbarrier_arrive(empty_mbar_ptr)\n"
            "\n"
            "def k():\n"
            "    for i in range(n):\n"
            "        cp_async_bulk_g2s_mbar(dst, src, sz, mbar)\n"
            "        _release_helper(empty_mbar_ptr, arrive_empty=False)\n"
            "        cute.arch.mbarrier_wait(mbar, phase=0)\n"
        ),
        # Helper omitting async.shared fence before mbarrier_arrive must fail.
        (
            "def _release_helper(empty_mbar_ptr, *, arrive_empty=False):\n"
            "    if cutlass.const_expr(arrive_empty):\n"
            "        cute.arch.mbarrier_arrive(empty_mbar_ptr)\n"
            "\n"
            "def k():\n"
            "    for i in range(n):\n"
            "        cp_async_bulk_g2s_mbar(dst, src, sz, mbar)\n"
            "        _release_helper(empty_mbar_ptr, arrive_empty=True)\n"
            "        cute.arch.mbarrier_wait(mbar, phase=0)\n"
        ),
        # Single-lane fenced mbarrier_arrive must not satisfy convergent consumer fencing.
        (
            "def k():\n"
            "    for i in range(n):\n"
            "        cp_async_bulk_g2s_mbar(dst, src, sz, mbar)\n"
            "        cute.arch.mbarrier_wait(mbar, phase=0)\n"
            "        if lane == 0:\n"
            "            cute.arch.fence_view_async_shared()\n"
            "            cute.arch.mbarrier_arrive(mbar_base + Int32(5))\n"
        ),
        # Dead else branch in helper when const_expr condition is True must fail.
        (
            "def _release_helper(empty_mbar_ptr, *, prefetch=False, arrive_empty=False):\n"
            "    for k16 in cutlass.range_constexpr(4):\n"
            "        if cutlass.const_expr(k16 + 1 < 4):\n"
            "            pass\n"
            "        elif cutlass.const_expr(prefetch):\n"
            "            pass\n"
            "        elif cutlass.const_expr(arrive_empty):\n"
            "            cute.arch.fence_view_async_shared()\n"
            "            cute.arch.mbarrier_arrive(empty_mbar_ptr)\n"
            "\n"
            "def k():\n"
            "    for i in range(n):\n"
            "        cp_async_bulk_g2s_mbar(dst, src, sz, mbar)\n"
            "        _release_helper(empty_mbar_ptr, prefetch=True, arrive_empty=True)\n"
            "        cute.arch.mbarrier_wait(mbar, phase=0)\n"
        ),
        # Negated helper kwarg must not satisfy consumer fencing.
        (
            "def _release_helper(empty_mbar_ptr, *, arrive_empty=False):\n"
            "    if cutlass.const_expr(not arrive_empty):\n"
            "        cute.arch.fence_view_async_shared()\n"
            "        cute.arch.mbarrier_arrive(empty_mbar_ptr)\n"
            "\n"
            "def k():\n"
            "    for i in range(n):\n"
            "        cp_async_bulk_g2s_mbar(dst, src, sz, mbar)\n"
            "        _release_helper(empty_mbar_ptr, arrive_empty=True)\n"
            "        cute.arch.mbarrier_wait(mbar, phase=0)\n"
        ),
        # Compound and with false kwarg must not satisfy consumer fencing.
        (
            "def _release_helper(empty_mbar_ptr, *, arrive_empty=False, other=False):\n"
            "    if cutlass.const_expr(arrive_empty and other):\n"
            "        cute.arch.fence_view_async_shared()\n"
            "        cute.arch.mbarrier_arrive(empty_mbar_ptr)\n"
            "\n"
            "def k():\n"
            "    for i in range(n):\n"
            "        cp_async_bulk_g2s_mbar(dst, src, sz, mbar)\n"
            "        _release_helper(empty_mbar_ptr, arrive_empty=True, other=False)\n"
            "        cute.arch.mbarrier_wait(mbar, phase=0)\n"
        ),
        # False use_tma kwarg in helper must not pass via tma substring heuristic.
        (
            "def _release_helper(empty_mbar_ptr, *, use_tma=False):\n"
            "    if cutlass.const_expr(use_tma):\n"
            "        cute.arch.fence_view_async_shared()\n"
            "        cute.arch.mbarrier_arrive(empty_mbar_ptr)\n"
            "\n"
            "def k():\n"
            "    for i in range(n):\n"
            "        cp_async_bulk_g2s_mbar(dst, src, sz, mbar)\n"
            "        _release_helper(empty_mbar_ptr, use_tma=False)\n"
            "        cute.arch.mbarrier_wait(mbar, phase=0)\n"
        ),
    ]
    for sample in bad_loops:
        cnt, errs = scan_source_for_hand_rolled_tma_loops(sample)
        assert cnt >= 1 and errs, f"Expected violation for:\n{sample}"

    # 4. Generalized empty-mbarrier release scanner catches calls inside release guard.
    bad_empty_release = (
        "def k():\n"
        "    cute.arch.fence_view_async_shared()\n"
        "    cute.arch.sync_threads()\n"
        "    if tid == Int32(0):\n"
        "        x = ld_shared(ptr)\n"
        "        cute.arch.mbarrier_arrive(empty_bar + stage)\n"
    )
    cnt, errs = scan_source_for_empty_mbarrier_releases(bad_empty_release)
    assert cnt == 1 and errs, "Expected violation for call inside empty-mbarrier guard"


def _is_fence_acq_rel_cta_call(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Call)
        and _dotted_name(node.func) == "cute.arch.fence_acq_rel_cta"
    )


def _is_mbarrier_expect_tx_call(node: ast.AST) -> bool:
    return isinstance(node, ast.Call) and _dotted_name(node.func) in {
        "cute.arch.mbarrier_expect_tx",
        "cute.arch.mbarrier_arrive_and_expect_tx",
    }


def _is_full_mbarrier_arrive_or_expect_call(node: ast.AST) -> bool:
    if not isinstance(node, ast.Call):
        return False
    callee = _dotted_name(node.func)
    if callee == "cute.arch.mbarrier_arrive_and_expect_tx":
        return True
    if callee == "cute.arch.mbarrier_arrive" and node.args:
        return not _expr_references_empty_mbarrier(node.args[0])
    return False


_LANE_OR_THREAD_IDS = frozenset(
    {"lane", "io_lane", "lane_id", "lane_idx", "tid", "tidx", "thread"}
)
_INT_CAST_NAMES = frozenset({"Int32", "Uint32", "Int64", "Uint64", "int"})
_BOOL_CAST_NAMES = frozenset({"Boolean", "bool"})
_WARP_WIDTH_NAMES = frozenset({"num_threads_per_warp", "warp_size", "WARP_SIZE"})


def _unwrap_int_cast(node: ast.AST) -> ast.AST:
    while (
        isinstance(node, ast.Call)
        and len(node.args) == 1
        and not node.keywords
        and (_dotted_name(node.func) or "").rsplit(".", 1)[-1] in _INT_CAST_NAMES
    ):
        node = node.args[0]
    return node


def _is_int_constant(node: ast.AST, expected: int) -> bool:
    inner = _unwrap_int_cast(node)
    return (
        isinstance(inner, ast.Constant)
        and type(inner.value) is int
        and inner.value == expected
    )


def _is_warp_width_expr(node: ast.AST) -> bool:
    inner = _unwrap_int_cast(node)
    if _is_int_constant(inner, 32):
        return True
    dotted = _dotted_name(inner) or ""
    return dotted.rsplit(".", 1)[-1] in _WARP_WIDTH_NAMES


def _contains_lane_or_thread_id(node: ast.AST) -> bool:
    return any(
        isinstance(sub, ast.Name) and sub.id in _LANE_OR_THREAD_IDS
        for sub in ast.walk(node)
    )


def _is_single_lane_expr(node: ast.AST) -> bool:
    expr = _unwrap_int_cast(node)
    if isinstance(expr, ast.Name):
        return expr.id in _LANE_OR_THREAD_IDS
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Mod):
        lhs = _unwrap_int_cast(expr.left)
        return (
            isinstance(lhs, ast.Name)
            and lhs.id in _LANE_OR_THREAD_IDS
            and _is_warp_width_expr(expr.right)
        )
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.BitAnd):
        lhs = _unwrap_int_cast(expr.left)
        rhs = _unwrap_int_cast(expr.right)
        return (
            isinstance(lhs, ast.Name)
            and lhs.id in _LANE_OR_THREAD_IDS
            and _is_int_constant(rhs, 31)
        ) or (
            isinstance(rhs, ast.Name)
            and rhs.id in _LANE_OR_THREAD_IDS
            and _is_int_constant(lhs, 31)
        )
    return False


def _is_lane_leader_guard(test: ast.AST) -> bool:
    """Return True for single-lane / warp-leader predicates (e.g. io_lane == 0 or (io_lane & 31) == 0)."""
    if (
        isinstance(test, ast.Call)
        and len(test.args) == 1
        and not test.keywords
        and (_dotted_name(test.func) or "").rsplit(".", 1)[-1] in _BOOL_CAST_NAMES
    ):
        return _is_lane_leader_guard(test.args[0])
    if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.And):
        return any(_is_lane_leader_guard(v) for v in test.values)
    if isinstance(test, ast.BinOp) and isinstance(test.op, ast.BitAnd):
        return _is_lane_leader_guard(test.left) or _is_lane_leader_guard(test.right)
    if not isinstance(test, ast.Compare) or len(test.ops) != 1:
        return False
    if not isinstance(test.ops[0], ast.Eq):
        return False
    lhs = test.left
    rhs = test.comparators[0]
    return (_is_single_lane_expr(lhs) and not _contains_lane_or_thread_id(rhs)) or (
        _is_single_lane_expr(rhs) and not _contains_lane_or_thread_id(lhs)
    )


def _is_bulk_g2s_mbar_call(node: ast.AST, helper_names: set[str]) -> bool:
    if not isinstance(node, ast.Call):
        return False
    callee = _dotted_name(node.func) or ""
    leaf = callee.rsplit(".", 1)[-1]
    return (
        leaf in {"cp_async_bulk_g2s_mbar", "cp_async_bulk_g2s_mbar_l2hint"}
        or leaf in helper_names
    )


def _collect_local_bulk_helpers(
    fn_node: ast.FunctionDef | ast.AsyncFunctionDef,
) -> set[str]:
    """Collect nested helper function names inside ``fn_node`` that issue cp_async_bulk_g2s_mbar*."""
    helpers: set[str] = set()
    for node in ast.walk(fn_node):
        if node is fn_node:
            continue
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and any(
            isinstance(sub, ast.Call)
            and (_dotted_name(sub.func) or "").rsplit(".", 1)[-1]
            in {"cp_async_bulk_g2s_mbar", "cp_async_bulk_g2s_mbar_l2hint"}
            for sub in ast.walk(node)
        ):
            helpers.add(node.name)
    return helpers


def scan_source_for_producer_warp_sync(
    source: str, filename: str = "<string>"
) -> tuple[int, int, list[str]]:
    """Enforce producer-warp ``cute.arch.sync_warp()`` on SM12x ITS paths.

    Checks two producer-warp invariants within every function body:
      1. After a convergent ``cute.arch.fence_acq_rel_cta()``, any subsequent
         lane-leader-only ``mbarrier_arrive`` / ``mbarrier_arrive_and_expect_tx``
         (an ``if`` testing a lane/thread leader with no ``else`` arrival by
         non-leader lanes) must be preceded by ``cute.arch.sync_warp()`` after
         the fence.
      2. After a lane-leader-guarded ``mbarrier_expect_tx`` /
         ``mbarrier_arrive_and_expect_tx``, any subsequent multi-lane
         ``cp_async_bulk_g2s_mbar*`` (or nested helper calling it) outside that
         leader guard must be separated from the ``expect_tx`` block by
         ``cute.arch.sync_warp()`` (or a CTA barrier).
    """
    tree = ast.parse(source, filename=filename)
    fence_sites = 0
    expect_sites = 0
    violations: list[str] = []

    def _is_leader_only_full_arrive_if(stmt: ast.stmt) -> bool:
        if not isinstance(stmt, ast.If):
            return False
        if not _is_lane_leader_guard(stmt.test):
            return False
        has_body_arrive = any(
            _is_full_mbarrier_arrive_or_expect_call(sub)
            for s in stmt.body
            for sub in ast.walk(s)
        )
        has_else_arrive = any(
            _is_full_mbarrier_arrive_or_expect_call(sub)
            for s in stmt.orelse
            for sub in ast.walk(s)
        )
        return has_body_arrive and not has_else_arrive

    def _check_fn(fn_node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        bulk_helpers = _collect_local_bulk_helpers(fn_node)

        def _walk_stmts(
            stmts: list[ast.stmt],
            *,
            fenced_unsynced_line: int | None,
            expect_unsynced_line: int | None,
        ) -> tuple[int | None, int | None]:
            nonlocal fence_sites, expect_sites
            fenced_line = fenced_unsynced_line
            expect_line = expect_unsynced_line
            for stmt in stmts:
                if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue

                if _is_direct_call_stmt(stmt, _is_fence_acq_rel_cta_call):
                    fenced_line = stmt.lineno
                    continue

                if _is_direct_call_stmt(
                    stmt, _is_sync_warp_call
                ) or _is_direct_call_stmt(stmt, _is_cta_barrier_call):
                    fenced_line = None
                    expect_line = None
                    continue

                # Rule 2 check: multi-lane bulk copy after unsynced lane-guarded expect_tx.
                if expect_line is not None and _stmt_contains(
                    stmt, lambda n: _is_bulk_g2s_mbar_call(n, bulk_helpers)
                ):
                    expect_sites += 1
                    violations.append(
                        f"{filename}:{stmt.lineno}: multi-lane cp_async_bulk_g2s_mbar "
                        f"after lane-guarded expect_tx (line {expect_line}) lacks "
                        "intervening cute.arch.sync_warp()"
                    )
                    expect_line = None

                # Rule 1 check: leader-only full-mbarrier arrive after unsynced CTA fence.
                if _is_leader_only_full_arrive_if(stmt):
                    if fenced_line is not None:
                        fence_sites += 1
                        violations.append(
                            f"{filename}:{stmt.lineno}: lane-leader mbarrier_arrive "
                            f"after fence_acq_rel_cta() (line {fenced_line}) lacks "
                            "intervening cute.arch.sync_warp()"
                        )
                    else:
                        fence_sites += 1
                    # Does this leader-only if also perform expect_tx?
                    if any(
                        _is_mbarrier_expect_tx_call(sub)
                        for s in stmt.body
                        for sub in ast.walk(s)
                    ):
                        # If the bulk copy is inside the SAME single-lane guard, no
                        # multi-lane race exists; otherwise mark expect_tx pending.
                        if not any(
                            _is_bulk_g2s_mbar_call(sub, bulk_helpers)
                            for s in stmt.body
                            for sub in ast.walk(s)
                        ):
                            expect_line = stmt.lineno
                            expect_sites += 1
                    continue

                if isinstance(stmt, ast.If) and _is_lane_leader_guard(stmt.test):
                    # Both branches arrive (e.g. lane 0 arrive_and_expect_tx, else arrive).
                    if any(
                        _is_mbarrier_expect_tx_call(sub)
                        for s in stmt.body
                        for sub in ast.walk(s)
                    ) and not any(
                        _is_bulk_g2s_mbar_call(sub, bulk_helpers)
                        for s in stmt.body
                        for sub in ast.walk(s)
                    ):
                        expect_line = stmt.lineno
                        expect_sites += 1
                    continue

                if isinstance(stmt, ast.If):
                    # Recurse into branches carrying current unsynced state.
                    body_f, body_e = _walk_stmts(
                        stmt.body,
                        fenced_unsynced_line=fenced_line,
                        expect_unsynced_line=expect_line,
                    )
                    else_f, else_e = _walk_stmts(
                        stmt.orelse,
                        fenced_unsynced_line=fenced_line,
                        expect_unsynced_line=expect_line,
                    )
                    # A branch ending in Return does not fall through.
                    body_falls = not (
                        stmt.body and isinstance(stmt.body[-1], ast.Return)
                    )
                    else_falls = not (
                        stmt.orelse and isinstance(stmt.orelse[-1], ast.Return)
                    )
                    next_f: int | None = None
                    next_e: int | None = None
                    if body_falls and body_f is not None:
                        next_f = body_f
                    if else_falls and else_f is not None:
                        next_f = next_f or else_f
                    if (
                        not stmt.orelse
                        and fenced_line is not None
                        and body_f is not None
                    ):
                        next_f = body_f
                    if body_falls and body_e is not None:
                        next_e = body_e
                    if else_falls and else_e is not None:
                        next_e = next_e or else_e
                    if (
                        not stmt.orelse
                        and expect_line is not None
                        and body_e is not None
                    ):
                        next_e = body_e
                    fenced_line = next_f
                    expect_line = next_e
                    continue

                if isinstance(stmt, (ast.For, ast.While)):
                    _walk_stmts(
                        stmt.body,
                        fenced_unsynced_line=fenced_line,
                        expect_unsynced_line=expect_line,
                    )
                    continue

                for attr in ("body", "orelse", "finalbody"):
                    child = getattr(stmt, attr, None)
                    if isinstance(child, list):
                        _walk_stmts(
                            child,
                            fenced_unsynced_line=fenced_line,
                            expect_unsynced_line=expect_line,
                        )
                if isinstance(stmt, ast.Try):
                    for handler in stmt.handlers:
                        _walk_stmts(
                            handler.body,
                            fenced_unsynced_line=fenced_line,
                            expect_unsynced_line=expect_line,
                        )
            return fenced_line, expect_line

        _walk_stmts(
            fn_node.body,
            fenced_unsynced_line=None,
            expect_unsynced_line=None,
        )

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            _check_fn(node)

    return fence_sites, expect_sites, violations


def test_all_b12x_producer_warps_sync_around_mbarrier_arrive_and_expect_tx() -> None:
    total_fence = 0
    total_expect = 0
    violations: list[str] = []
    for path in sorted(EXP.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        rel = path.relative_to(REPO)
        f_cnt, e_cnt, errs = scan_source_for_producer_warp_sync(
            path.read_text(encoding="utf-8"), filename=str(rel)
        )
        total_fence += f_cnt
        total_expect += e_cnt
        violations.extend(errs)
    assert total_fence >= 6, (
        f"Expected >=6 producer-warp leader-arrive sites in b12x, found {total_fence}"
    )
    assert total_expect >= 8, (
        f"Expected >=8 producer-warp expect_tx sites in b12x, found {total_expect}"
    )
    assert not violations, (
        "Producer-warp ITS sync_warp() violation(s) in b12x:\n  "
        + "\n  ".join(violations)
    )


def test_producer_warp_sync_scanner_catches_regressions() -> None:
    good_samples = [
        # Fence -> sync_warp -> leader arrive_and_expect_tx -> sync_warp -> multi-lane bulk.
        (
            "def producer():\n"
            "    st_shared_u32(dst, val)\n"
            "    cute.arch.fence_acq_rel_cta()\n"
            "    cute.arch.sync_warp()\n"
            "    if io_lane == Int32(0):\n"
            "        cute.arch.mbarrier_arrive_and_expect_tx(full_mbar, tx)\n"
            "    cute.arch.sync_warp()\n"
            "    cp_async_bulk_g2s_mbar(dst, src, sz, full_mbar_u32)\n"
        ),
        # Single-lane expect_tx + single-lane bulk copy inside same lane-0 guard.
        (
            "def producer():\n"
            "    if lane == Int32(0):\n"
            "        cute.arch.mbarrier_arrive_and_expect_tx(full_mbar, tx)\n"
            "        cp_async_bulk_g2s_mbar(dst, src, sz, full_mbar_u32)\n"
        ),
        # All-lanes arrive after fence + sync_warp, then post-expect_tx sync_warp before bulk.
        (
            "def producer():\n"
            "    st_shared_u8(dst, val)\n"
            "    cute.arch.fence_acq_rel_cta()\n"
            "    cute.arch.sync_warp()\n"
            "    if lane == Int32(0):\n"
            "        cute.arch.mbarrier_arrive_and_expect_tx(full_mbar, tx)\n"
            "    else:\n"
            "        cute.arch.mbarrier_arrive(full_mbar)\n"
            "    cute.arch.sync_warp()\n"
            "    if act:\n"
            "        cp_async_bulk_g2s_mbar(dst, src, sz, full_mbar_u32)\n"
        ),
    ]
    for sample in good_samples:
        _, _, errs = scan_source_for_producer_warp_sync(sample)
        assert not errs, f"Unexpected producer-warp violation for:\n{sample}\n{errs}"

    bad_samples = [
        # Missing sync_warp between fence_acq_rel_cta and leader-only mbarrier_arrive.
        (
            "def producer():\n"
            "    st_shared_u32(dst, val)\n"
            "    cute.arch.fence_acq_rel_cta()\n"
            "    if io_lane == Int32(0):\n"
            "        cute.arch.mbarrier_arrive(full_mbar)\n"
        ),
        # Missing sync_warp between fence_acq_rel_cta and warp-leader arrive_and_expect_tx.
        (
            "def producer():\n"
            "    st_shared_u32(dst, val)\n"
            "    cute.arch.fence_acq_rel_cta()\n"
            "    if (io_lane & Int32(31)) == Int32(0):\n"
            "        cute.arch.mbarrier_arrive_and_expect_tx(full_mbar, tx)\n"
            "    cute.arch.sync_warp()\n"
            "    cp_async_bulk_g2s_mbar(dst, src, sz, full_mbar_u32)\n"
        ),
        # Missing sync_warp between lane-0 expect_tx and multi-lane cp_async_bulk_g2s_mbar.
        (
            "def producer():\n"
            "    if io_lane == Int32(0):\n"
            "        cute.arch.mbarrier_expect_tx(full_mbar, tx)\n"
            "    cp_async_bulk_g2s_mbar_l2hint(dst, src, sz, full_mbar_u32, pol)\n"
        ),
        # Missing sync_warp between lane-0 arrive_and_expect_tx (with else arrive) and bulk copy.
        (
            "def producer():\n"
            "    cute.arch.fence_acq_rel_cta()\n"
            "    cute.arch.sync_warp()\n"
            "    if lane == Int32(0):\n"
            "        cute.arch.mbarrier_arrive_and_expect_tx(full_mbar, tx)\n"
            "    else:\n"
            "        cute.arch.mbarrier_arrive(full_mbar)\n"
            "    if act:\n"
            "        cp_async_bulk_g2s_mbar(dst, src, sz, full_mbar_u32)\n"
        ),
        # Missing sync_warp before nested helper issuing cp_async_bulk_g2s_mbar_l2hint.
        (
            "def producer():\n"
            "    def _issue_payload():\n"
            "        cp_async_bulk_g2s_mbar_l2hint(dst, src, sz, full_mbar_u32, pol)\n"
            "    if io_lane == Int32(0):\n"
            "        cute.arch.mbarrier_expect_tx(full_mbar, tx)\n"
            "    _issue_payload()\n"
        ),
        # Missing sync_warp before nested helper defined inside a const_expr branch.
        (
            "def producer():\n"
            "    if cutlass.const_expr(use_bulk):\n"
            "        def _issue_payload():\n"
            "            cp_async_bulk_g2s_mbar_l2hint(dst, src, sz, full_mbar_u32, pol)\n"
            "        if io_lane == Int32(0):\n"
            "            cute.arch.mbarrier_expect_tx(full_mbar, tx)\n"
            "        _issue_payload()\n"
        ),
        # Missing sync_warp in conditionally fenced SMEM-store path (io_mg dsv41_fp8 pattern).
        (
            "def producer():\n"
            "    if cutlass.const_expr(dsv41):\n"
            "        st_shared_u32(dst, tag)\n"
            "        cute.arch.fence_acq_rel_cta()\n"
            "    if io_lane == Int32(0):\n"
            "        cute.arch.mbarrier_arrive_and_expect_tx(full_mbar, tx)\n"
            "    cute.arch.sync_warp()\n"
            "    cp_async_bulk_g2s_mbar(dst, src, sz, full_mbar_u32)\n"
        ),
        # Multi-lane sub-warp guard (lane % 4 == 0) must still be walked, not skipped as leader-only.
        (
            "def producer():\n"
            "    if lane % Int32(4) == Int32(0):\n"
            "        st_shared_u32(dst, val)\n"
            "        cute.arch.fence_acq_rel_cta()\n"
            "    if lane == Int32(0):\n"
            "        cute.arch.mbarrier_arrive(full_mbar)\n"
        ),
        # Warp-selection guard (tid // 32 == 0) must still be walked, not skipped as leader-only.
        (
            "def producer():\n"
            "    if tid // Int32(32) == Int32(0):\n"
            "        st_shared_u32(dst, val)\n"
            "        cute.arch.fence_acq_rel_cta()\n"
            "        if lane == Int32(0):\n"
            "            cute.arch.mbarrier_arrive(full_mbar)\n"
        ),
        # Bitwise & compound lane-leader guard after fence_acq_rel_cta without sync_warp.
        (
            "def producer():\n"
            "    st_shared_u32(dst, val)\n"
            "    cute.arch.fence_acq_rel_cta()\n"
            "    if (io_lane == Int32(0)) & valid:\n"
            "        cute.arch.mbarrier_arrive(full_mbar)\n"
        ),
    ]
    for sample in bad_samples:
        _, _, errs = scan_source_for_producer_warp_sync(sample)
        assert errs, f"Expected producer-warp violation for:\n{sample}"


def _is_cpasync_const_expr_guard(test: ast.AST) -> bool:
    if not isinstance(test, ast.Call):
        return False
    if (
        _dotted_name(test.func) not in {"const_expr", "cutlass.const_expr"}
        or not test.args
    ):
        return False
    cond = test.args[0]
    return (
        isinstance(cond, ast.Compare)
        and len(cond.ops) == 1
        and isinstance(cond.ops[0], ast.Eq)
        and len(cond.comparators) == 1
        and isinstance(cond.comparators[0], ast.Constant)
        and cond.comparators[0].value == "cpasync"
    )


def _is_exact_fence_proxy_async_shared_cta(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Call)
        and _dotted_name(node.func) == "cute.arch.fence_proxy"
        and _is_async_shared_cta_fence_call(node)
    )


def _is_tma_copy_with_bar_call(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Call)
        and _dotted_name(node.func) == "cute.copy"
        and any(kw.arg == "tma_bar_ptr" for kw in node.keywords)
    )


def _is_named_barrier_sync_call(node: ast.AST) -> bool:
    if not isinstance(node, ast.Call):
        return False
    dotted = _dotted_name(node.func) or ""
    return dotted.endswith((".arrive_and_wait", ".wait_unaligned"))


def _is_producer_acquire_call(node: ast.AST) -> bool:
    if not isinstance(node, ast.Call):
        return False
    dotted = _dotted_name(node.func) or ""
    return dotted.endswith(".producer_acquire")


def _is_pipeline_stage_loop(stmt: ast.For | ast.While, bulk_helpers: set[str]) -> bool:
    for sub in ast.walk(stmt):
        if isinstance(sub, ast.Call) and (
            _is_producer_acquire_call(sub)
            or _is_tma_copy_with_bar_call(sub)
            or _is_bulk_g2s_mbar_call(sub, bulk_helpers)
            or _is_mbarrier_use_call(sub)
            or (_dotted_name(sub.func) or "") == "cute.arch.cp_async_wait_group"
        ):
            return True
    return False


def _collect_smem_tensor_names(fn_node: ast.AST) -> set[str]:
    names = {"sA", "sB", "sSFA", "sSFB", "sC", "shared_a", "shared_b"}
    changed = True
    while changed:
        changed = False
        for node in ast.walk(fn_node):
            if (
                isinstance(node, ast.Assign)
                and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
            ):
                tgt = node.targets[0].id
                if tgt in names:
                    continue
                val = node.value
                if isinstance(val, ast.Call):
                    callee = _dotted_name(val.func) or ""
                    if (
                        callee.startswith("storage.") and callee.endswith(".get_tensor")
                    ) or callee.endswith(".allocate_tensor"):
                        names.add(tgt)
                        changed = True
                    elif callee == "cute.make_tensor":
                        used = {
                            sub.id for sub in ast.walk(val) if isinstance(sub, ast.Name)
                        }
                        if used & names:
                            names.add(tgt)
                            changed = True
    return names


def _find_generic_smem_write_line(stmt: ast.stmt, smem_names: set[str]) -> int | None:
    for sub in ast.walk(stmt):
        if isinstance(sub, ast.Call):
            leaf = (_dotted_name(sub.func) or "").rsplit(".", 1)[-1]
            if leaf.startswith("st_shared"):
                return sub.lineno
        elif isinstance(sub, ast.Assign):
            for target in sub.targets:
                if isinstance(target, ast.Subscript):
                    base = target.value
                    while isinstance(base, ast.Subscript):
                        base = base.value
                    if isinstance(base, ast.Name) and base.id in smem_names:
                        return sub.lineno
    return None


def scan_source_for_proxy_fenced_bulk_doorbells(
    source: str, filename: str = "<string>"
) -> tuple[int, int, list[str]]:
    """Enforce ``fence_proxy("async.shared", space="cta")`` + ``sync_warp()`` before TMA doorbells.

    Under SM120/SM121 Independent Thread Scheduling, when a producer warp writes
    shared memory across multiple lanes (``st_shared_*`` or SMEM tensor stores)
    and relies on a lane-guarded ``cp_async_bulk_g2s_mbar*`` or
    ``cute.copy(..., tma_bar_ptr=...)`` transfer to complete the pipeline
    mbarrier:
      1. Every generic SMEM write must be ordered by an unconditional
         ``cute.arch.fence_proxy("async.shared", space="cta")`` (or
         ``cute.arch.fence_view_async_shared()``) before a pure async-proxy
         doorbell, or by a CTA/proxy fence when the leader guard also emits
         ``mbarrier_arrive*``.
      2. Every ``cute.arch.fence_proxy("async.shared", space="cta")`` (and any
         post-write ``fence_view_async_shared()`` or ``fence_acq_rel_cta()``)
         must be separated from a subsequent lane-guarded
         ``cp_async_bulk_g2s_mbar*`` or ``cute.copy(..., tma_bar_ptr=...)``
         doorbell by ``cute.arch.sync_warp()`` (or a CTA barrier).
    """
    tree = ast.parse(source, filename=filename)
    bulk_doorbell_sites = 0
    tma_copy_sites = 0
    violations: list[str] = []

    def _check_fn(fn_node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        bulk_helpers = _collect_local_bulk_helpers(fn_node)
        smem_names = _collect_smem_tensor_names(fn_node)

        def _walk(
            stmts: list[ast.stmt],
            *,
            smem_unproxied: frozenset[int],
            smem_unfenced: frozenset[int],
            proxy_unsynced: frozenset[int],
            cta_fenced: frozenset[int],
        ) -> tuple[frozenset[int], frozenset[int], frozenset[int], frozenset[int]]:
            nonlocal bulk_doorbell_sites, tma_copy_sites
            su = smem_unproxied
            sf = smem_unfenced
            pu = proxy_unsynced
            cf = cta_fenced

            def _check_doorbell(
                line: int, kind: str, *, has_arrive: bool, is_tma_copy: bool
            ) -> None:
                nonlocal bulk_doorbell_sites, tma_copy_sites
                if is_tma_copy:
                    tma_copy_sites += 1
                else:
                    bulk_doorbell_sites += 1
                if has_arrive:
                    for wline in sorted(sf):
                        violations.append(
                            f"{filename}:{line}: {kind} after multi-lane SMEM write "
                            f"(line {wline}) lacks fence + cute.arch.sync_warp()"
                        )
                else:
                    for wline in sorted(su):
                        violations.append(
                            f"{filename}:{line}: {kind} after multi-lane SMEM write "
                            f'(line {wline}) lacks fence_proxy("async.shared", '
                            'space="cta") + cute.arch.sync_warp()'
                        )
                for pline in sorted(pu):
                    violations.append(
                        f"{filename}:{line}: {kind} after "
                        f'fence_proxy("async.shared", space="cta") (line {pline}) '
                        "lacks intervening cute.arch.sync_warp()"
                    )
                for cline in sorted(cf):
                    violations.append(
                        f"{filename}:{line}: {kind} after fence_acq_rel_cta() "
                        f"(line {cline}) lacks intervening cute.arch.sync_warp()"
                    )

            for stmt in stmts:
                if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue

                if _is_direct_call_stmt(stmt, _is_producer_acquire_call):
                    su = sf = pu = cf = frozenset()
                    continue

                if _is_direct_call_stmt(stmt, _is_fence_acq_rel_cta_call):
                    cf = frozenset({stmt.lineno})
                    sf = frozenset()
                    continue

                if _is_direct_call_stmt(stmt, _is_exact_fence_proxy_async_shared_cta):
                    pu = frozenset({stmt.lineno})
                    su = sf = frozenset()
                    continue

                if _is_direct_call_stmt(stmt, _is_async_shared_cta_fence_call):
                    if su or sf:
                        pu = frozenset({stmt.lineno})
                        su = sf = frozenset()
                    continue

                if _is_direct_call_stmt(stmt, _is_sync_warp_call):
                    pu = cf = frozenset()
                    continue

                if _is_direct_call_stmt(
                    stmt, _is_cta_barrier_call
                ) or _is_direct_call_stmt(stmt, _is_named_barrier_sync_call):
                    su = sf = pu = cf = frozenset()
                    continue

                if isinstance(stmt, ast.If) and _is_lane_leader_guard(stmt.test):
                    has_bulk = any(
                        _is_bulk_g2s_mbar_call(sub, bulk_helpers)
                        for s in stmt.body
                        for sub in ast.walk(s)
                    )
                    has_tma_copy = any(
                        _is_tma_copy_with_bar_call(sub)
                        for s in stmt.body
                        for sub in ast.walk(s)
                    )
                    if has_bulk or has_tma_copy:
                        has_arrive = any(
                            _is_full_mbarrier_arrive_or_expect_call(sub)
                            for s in stmt.body
                            for sub in ast.walk(s)
                        )
                        if has_bulk:
                            _check_doorbell(
                                stmt.lineno,
                                "lane-guarded cp_async_bulk_g2s_mbar*",
                                has_arrive=has_arrive,
                                is_tma_copy=False,
                            )
                        if has_tma_copy:
                            _check_doorbell(
                                stmt.lineno,
                                "lane-guarded cute.copy(..., tma_bar_ptr=...)",
                                has_arrive=has_arrive,
                                is_tma_copy=True,
                            )
                    if stmt.orelse:
                        e_su, e_sf, e_pu, e_cf = _walk(
                            stmt.orelse,
                            smem_unproxied=su,
                            smem_unfenced=sf,
                            proxy_unsynced=pu,
                            cta_fenced=cf,
                        )
                        b_falls = not (
                            stmt.body and isinstance(stmt.body[-1], ast.Return)
                        )
                        e_falls = not isinstance(stmt.orelse[-1], ast.Return)
                        su = (su if b_falls else frozenset()) | (
                            e_su if e_falls else frozenset()
                        )
                        sf = (sf if b_falls else frozenset()) | (
                            e_sf if e_falls else frozenset()
                        )
                        pu = (pu if b_falls else frozenset()) | (
                            e_pu if e_falls else frozenset()
                        )
                        cf = (cf if b_falls else frozenset()) | (
                            e_cf if e_falls else frozenset()
                        )
                    continue

                if _is_elect_one_with(stmt):
                    has_bulk = any(
                        _is_bulk_g2s_mbar_call(sub, bulk_helpers)
                        for s in stmt.body
                        for sub in ast.walk(s)
                    )
                    has_tma_copy = any(
                        _is_tma_copy_with_bar_call(sub)
                        for s in stmt.body
                        for sub in ast.walk(s)
                    )
                    if has_bulk or has_tma_copy:
                        has_arrive = any(
                            _is_full_mbarrier_arrive_or_expect_call(sub)
                            for s in stmt.body
                            for sub in ast.walk(s)
                        )
                        if has_bulk:
                            _check_doorbell(
                                stmt.lineno,
                                "elect_one() cp_async_bulk_g2s_mbar*",
                                has_arrive=has_arrive,
                                is_tma_copy=False,
                            )
                        if has_tma_copy:
                            _check_doorbell(
                                stmt.lineno,
                                "elect_one() cute.copy(..., tma_bar_ptr=...)",
                                has_arrive=has_arrive,
                                is_tma_copy=True,
                            )
                    continue

                if _is_direct_call_stmt(stmt, _is_tma_copy_with_bar_call):
                    _check_doorbell(
                        stmt.lineno,
                        "cute.copy(..., tma_bar_ptr=...)",
                        has_arrive=False,
                        is_tma_copy=True,
                    )
                    continue

                if isinstance(stmt, ast.If):
                    if _is_cpasync_const_expr_guard(stmt.test):
                        # Validate the cpasync branch internally without leaking
                        # non-TMA cpasync state into mutually exclusive TMA blocks.
                        _walk(
                            stmt.body,
                            smem_unproxied=su,
                            smem_unfenced=sf,
                            proxy_unsynced=pu,
                            cta_fenced=cf,
                        )
                        if stmt.orelse:
                            su, sf, pu, cf = _walk(
                                stmt.orelse,
                                smem_unproxied=su,
                                smem_unfenced=sf,
                                proxy_unsynced=pu,
                                cta_fenced=cf,
                            )
                        continue
                    b_su, b_sf, b_pu, b_cf = _walk(
                        stmt.body,
                        smem_unproxied=su,
                        smem_unfenced=sf,
                        proxy_unsynced=pu,
                        cta_fenced=cf,
                    )
                    e_su, e_sf, e_pu, e_cf = _walk(
                        stmt.orelse,
                        smem_unproxied=su,
                        smem_unfenced=sf,
                        proxy_unsynced=pu,
                        cta_fenced=cf,
                    )
                    b_falls = not (stmt.body and isinstance(stmt.body[-1], ast.Return))
                    e_falls = not (
                        stmt.orelse and isinstance(stmt.orelse[-1], ast.Return)
                    )

                    def _merge(
                        orig: frozenset[int],
                        bv: frozenset[int],
                        ev: frozenset[int],
                    ) -> frozenset[int]:
                        res: set[int] = set()
                        if b_falls:
                            res.update(bv)
                        if e_falls:
                            res.update(ev)
                        if not stmt.orelse:
                            res.update(orig)
                        return frozenset(res)

                    su = _merge(su, b_su, e_su)
                    sf = _merge(sf, b_sf, e_sf)
                    pu = _merge(pu, b_pu, e_pu)
                    cf = _merge(cf, b_cf, e_cf)
                    continue

                if isinstance(stmt, (ast.For, ast.While)):
                    if _is_pipeline_stage_loop(stmt, bulk_helpers):
                        _walk(
                            stmt.body,
                            smem_unproxied=su,
                            smem_unfenced=sf,
                            proxy_unsynced=pu,
                            cta_fenced=cf,
                        )
                        su = sf = pu = cf = frozenset()
                    else:
                        b_su, b_sf, b_pu, b_cf = _walk(
                            stmt.body,
                            smem_unproxied=su,
                            smem_unfenced=sf,
                            proxy_unsynced=pu,
                            cta_fenced=cf,
                        )
                        su = su | b_su
                        sf = sf | b_sf
                        pu = pu | b_pu
                        cf = cf | b_cf
                    continue

                wline = _find_generic_smem_write_line(stmt, smem_names)
                if wline is not None:
                    su = frozenset({wline})
                    sf = frozenset({wline})
                    continue

                for attr in ("body", "orelse", "finalbody"):
                    child = getattr(stmt, attr, None)
                    if isinstance(child, list):
                        _walk(
                            child,
                            smem_unproxied=su,
                            smem_unfenced=sf,
                            proxy_unsynced=pu,
                            cta_fenced=cf,
                        )
                if isinstance(stmt, ast.Try):
                    for handler in stmt.handlers:
                        _walk(
                            handler.body,
                            smem_unproxied=su,
                            smem_unfenced=sf,
                            proxy_unsynced=pu,
                            cta_fenced=cf,
                        )
            return su, sf, pu, cf

        _walk(
            fn_node.body,
            smem_unproxied=frozenset(),
            smem_unfenced=frozenset(),
            proxy_unsynced=frozenset(),
            cta_fenced=frozenset(),
        )

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            _check_fn(node)

    return bulk_doorbell_sites, tma_copy_sites, violations


def test_all_b12x_producer_warps_fence_and_sync_before_bulk_doorbells() -> None:
    total_bulk = 0
    total_tma = 0
    violations: list[str] = []
    for path in sorted(EXP.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        rel = path.relative_to(REPO)
        b_cnt, t_cnt, errs = scan_source_for_proxy_fenced_bulk_doorbells(
            path.read_text(encoding="utf-8"), filename=str(rel)
        )
        total_bulk += b_cnt
        total_tma += t_cnt
        violations.extend(errs)
    assert total_bulk >= 8, (
        "Expected >=8 lane-guarded cp_async_bulk_g2s_mbar* doorbell sites in b12x, "
        f"found {total_bulk}"
    )
    assert total_tma >= 15, (
        "Expected >=15 TMA cute.copy(..., tma_bar_ptr=...) sites in b12x, "
        f"found {total_tma}"
    )
    assert not violations, (
        "Producer-warp fence_proxy/sync_warp violation(s) ahead of bulk/TMA "
        "doorbell(s) in b12x:\n  " + "\n  ".join(violations)
    )


def test_proxy_fenced_bulk_doorbell_scanner_catches_regressions() -> None:
    good_samples = [
        # Multi-lane SMEM write -> fence_proxy("async.shared", space="cta") -> sync_warp -> lane-0 bulk.
        (
            "def producer():\n"
            "    sA[(0, lane, stage)] = val\n"
            '    cute.arch.fence_proxy("async.shared", space="cta")\n'
            "    cute.arch.sync_warp()\n"
            "    if lane == Int32(0):\n"
            "        cp_async_bulk_g2s_mbar_l2hint(dst, src, Int32(16), mbar_u32, pol)\n"
        ),
        # Multi-lane st_shared_u16 -> fence_proxy -> sync_warp -> cute.copy(..., tma_bar_ptr=...).
        (
            "def producer():\n"
            "    st_shared_u16(dst, pair)\n"
            '    cute.arch.fence_proxy("async.shared", space="cta")\n'
            "    cute.arch.sync_warp()\n"
            "    cute.copy(tma_atom_b, src, dst, tma_bar_ptr=mbar)\n"
        ),
        # Conditional const_expr branch properly fenced and warp-synced before lane-0 bulk.
        (
            "def producer():\n"
            "    if cutlass.const_expr(use_m1):\n"
            "        for i in cutlass.range_constexpr(4):\n"
            "            sA[(0, lane + i * 32, stg)] = gA[(0, lane + i * 32)]\n"
            '        cute.arch.fence_proxy("async.shared", space="cta")\n'
            "        cute.arch.sync_warp()\n"
            "    if cutlass.const_expr(direct_sfb):\n"
            "        if lane == Int32(0):\n"
            "            cp_async_bulk_g2s_mbar(dst, src, Int32(16), mbar_u32)\n"
        ),
        # Leader-guarded mbarrier_arrive_and_expect_tx + bulk after fence_acq_rel_cta + sync_warp.
        (
            "def producer():\n"
            "    st_shared_u8(m_dst + lane, m4)\n"
            "    cute.arch.fence_acq_rel_cta()\n"
            "    cute.arch.sync_warp()\n"
            "    if lane == Int32(0):\n"
            "        cute.arch.mbarrier_arrive_and_expect_tx(full_mbar, tx)\n"
            "        cp_async_bulk_g2s_mbar(dst, src, tx, full_mbar_u32)\n"
        ),
        # Post-acquire fence_view_async_shared() with no preceding SMEM writes.
        (
            "def producer():\n"
            "    mainloop_pipeline.producer_acquire(state)\n"
            "    cute.arch.fence_view_async_shared()\n"
            "    if lane == Int32(0):\n"
            "        cp_async_bulk_g2s_mbar(dst, src, Int32(128), mbar_u32)\n"
        ),
        # Properly fenced + warp-synced cute.copy(..., tma_bar_ptr=...) inside lane-0 / elect_one.
        (
            "def producer():\n"
            "    sA[(0, lane, stage)] = val\n"
            '    cute.arch.fence_proxy("async.shared", space="cta")\n'
            "    cute.arch.sync_warp()\n"
            "    if lane == Int32(0):\n"
            "        cute.copy(tma_atom_b, gB, sB, tma_bar_ptr=mbar)\n"
        ),
        (
            "def producer():\n"
            "    sA[(0, lane, stage)] = val\n"
            '    cute.arch.fence_proxy("async.shared", space="cta")\n'
            "    cute.arch.sync_warp()\n"
            "    with cute.arch.elect_one():\n"
            "        cute.copy(tma_atom_b, gB, sB, tma_bar_ptr=mbar)\n"
        ),
    ]
    for sample in good_samples:
        _, _, errs = scan_source_for_proxy_fenced_bulk_doorbells(sample)
        assert not errs, f"Unexpected bulk-doorbell violation for:\n{sample}\n{errs}"

    # Guarded TMA copy sites must also be counted in tma_copy_sites.
    for sample in good_samples[-2:]:
        _, t_cnt, errs = scan_source_for_proxy_fenced_bulk_doorbells(sample)
        assert t_cnt == 1 and not errs, (
            f"Expected 1 guarded TMA copy site and 0 violations for:\n{sample}\n"
            f"got t_cnt={t_cnt}, errs={errs}"
        )

    bad_samples = [
        # Missing sync_warp between fence_proxy("async.shared", space="cta") and lane-0 bulk.
        (
            "def producer():\n"
            "    sA[(0, lane, stage)] = val\n"
            '    cute.arch.fence_proxy("async.shared", space="cta")\n'
            "    if lane == Int32(0):\n"
            "        cp_async_bulk_g2s_mbar_l2hint(dst, src, Int32(16), mbar_u32, pol)\n"
        ),
        # Missing sync_warp between fence_proxy and tidx % 32 == 0 bulk copy.
        (
            "def producer():\n"
            "    st_shared_u16(dst, pair)\n"
            '    cute.arch.fence_proxy("async.shared", space="cta")\n'
            "    if Int32(tidx % self.num_threads_per_warp) == 0:\n"
            "        cp_async_bulk_g2s_mbar(dst, src, Int32(512), mbar_u32)\n"
        ),
        # Missing BOTH fence_proxy and sync_warp after multi-lane sA write (use_m1_non_tma_a bug).
        (
            "def producer():\n"
            "    if cutlass.const_expr(use_m1_non_tma_a):\n"
            "        for a_iter in cutlass.range_constexpr(4):\n"
            "            sA[(0, lane + a_iter * 32, stg)] = directA[(0, k, 0)]\n"
            "    if cutlass.const_expr(direct_sfb):\n"
            "        if lane == Int32(0):\n"
            "            cp_async_bulk_g2s_mbar(dst, src, Int32(16), mbar_u32)\n"
        ),
        # sync_warp without fence_proxy after multi-lane SMEM write before pure bulk doorbell.
        (
            "def producer():\n"
            "    sA[(0, lane, stage)] = val\n"
            "    cute.arch.sync_warp()\n"
            "    if lane == Int32(0):\n"
            "        cp_async_bulk_g2s_mbar(dst, src, Int32(16), mbar_u32)\n"
        ),
        # Misordered: sync_warp placed BEFORE fence_proxy("async.shared", space="cta").
        (
            "def producer():\n"
            "    sSFA[(0, lane, stage)] = val\n"
            "    cute.arch.sync_warp()\n"
            '    cute.arch.fence_proxy("async.shared", space="cta")\n'
            "    if lane == Int32(0):\n"
            "        cp_async_bulk_g2s_mbar(dst, src, Int32(16), mbar_u32)\n"
        ),
        # Missing sync_warp between fence_proxy and cute.copy(..., tma_bar_ptr=...).
        (
            "def producer():\n"
            "    st_shared_u8(dst, code)\n"
            '    cute.arch.fence_proxy("async.shared", space="cta")\n'
            "    cute.copy(tma_atom_b, gB, sB, tma_bar_ptr=mbar)\n"
        ),
        # Missing sync_warp before lane-guarded cute.copy(..., tma_bar_ptr=...).
        (
            "def producer():\n"
            "    sA[(0, lane, stage)] = val\n"
            '    cute.arch.fence_proxy("async.shared", space="cta")\n'
            "    if lane == Int32(0):\n"
            "        cute.copy(tma_atom_b, gB, sB, tma_bar_ptr=mbar)\n"
        ),
        # Missing sync_warp before elect_one() cute.copy(..., tma_bar_ptr=...).
        (
            "def producer():\n"
            "    sA[(0, lane, stage)] = val\n"
            '    cute.arch.fence_proxy("async.shared", space="cta")\n'
            "    with cute.arch.elect_one():\n"
            "        cute.copy(tma_atom_b, gB, sB, tma_bar_ptr=mbar)\n"
        ),
        # Missing sync_warp before elect_one() cp_async_bulk_g2s_mbar.
        (
            "def producer():\n"
            "    sA[(0, lane, stage)] = val\n"
            '    cute.arch.fence_proxy("async.shared", space="cta")\n'
            "    with cute.arch.elect_one():\n"
            "        cp_async_bulk_g2s_mbar(dst, src, Int32(16), mbar_u32)\n"
        ),
        # Missing sync_warp after fence_proxy when lane-0 guard has extra condition.
        (
            "def producer():\n"
            "    sA[(0, lane, stage)] = val\n"
            '    cute.arch.fence_proxy("async.shared", space="cta")\n'
            "    if lane == Int32(0) and valid:\n"
            "        cp_async_bulk_g2s_mbar(dst, src, Int32(16), mbar_u32)\n"
        ),
        # Missing sync_warp before bitwise & compound lane-0 guard.
        (
            "def producer():\n"
            "    sA[(0, lane, stage)] = val\n"
            '    cute.arch.fence_proxy("async.shared", space="cta")\n'
            "    if (lane == Int32(0)) & valid:\n"
            "        cp_async_bulk_g2s_mbar(dst, src, Int32(16), mbar_u32)\n"
        ),
        # Unfenced multi-lane SMEM store inside else arm of a lane-leader if.
        (
            "def producer():\n"
            "    if lane == Int32(0):\n"
            "        pass\n"
            "    else:\n"
            "        sA[(0, lane, stage)] = val\n"
            "    if lane == Int32(0):\n"
            "        cp_async_bulk_g2s_mbar(dst, src, Int32(16), mbar_u32)\n"
        ),
        # Unsynced fence_proxy before doorbell in elif arm of a lane-leader if.
        (
            "def producer():\n"
            "    sA[(0, lane, stage)] = val\n"
            '    cute.arch.fence_proxy("async.shared", space="cta")\n'
            "    if lane == Int32(0):\n"
            "        pass\n"
            "    elif lane == Int32(1):\n"
            "        cp_async_bulk_g2s_mbar(dst, src, Int32(16), mbar_u32)\n"
        ),
        # Unfenced multi-lane SMEM store inside sub-warp modulo guard (lane % 4 == 0).
        (
            "def producer():\n"
            "    if lane % Int32(4) == Int32(0):\n"
            "        sSFA[(0, lane, stage)] = scale\n"
            "    if lane == Int32(0):\n"
            "        cp_async_bulk_g2s_mbar(dst, src, Int32(16), mbar_u32)\n"
        ),
        # Unfenced multi-lane SMEM store inside compound sub-warp modulo guard.
        (
            "def producer():\n"
            "    if lane % Int32(4) == Int32(0) and column < width:\n"
            "        sSFA[(0, lane, stage)] = scale\n"
            "    if lane == Int32(0):\n"
            "        cp_async_bulk_g2s_mbar(dst, src, Int32(16), mbar_u32)\n"
        ),
        # Unfenced multi-lane SMEM store inside sub-warp bitmask guard (lane & 3 == 0).
        (
            "def producer():\n"
            "    if (lane & Int32(3)) == Int32(0):\n"
            "        sSFA[(0, lane, stage)] = scale\n"
            "    if lane == Int32(0):\n"
            "        cp_async_bulk_g2s_mbar(dst, src, Int32(16), mbar_u32)\n"
        ),
        # Unfenced multi-lane SMEM store inside warp-selection floor-div guard (tid // 32 == 0).
        (
            "def producer():\n"
            "    if tid // Int32(32) == Int32(0):\n"
            "        sA[(0, lane, stage)] = val\n"
            "    if lane == Int32(0):\n"
            "        cp_async_bulk_g2s_mbar(dst, src, Int32(16), mbar_u32)\n"
        ),
        # Unfenced multi-lane SMEM store inside warp-selection shift guard ((tid >> 5) == 0).
        (
            "def producer():\n"
            "    if (tid >> Int32(5)) == Int32(0):\n"
            "        sA[(0, lane, stage)] = val\n"
            "    if lane == Int32(0):\n"
            "        cp_async_bulk_g2s_mbar(dst, src, Int32(16), mbar_u32)\n"
        ),
    ]
    for sample in bad_samples:
        _, _, errs = scan_source_for_proxy_fenced_bulk_doorbells(sample)
        assert errs, f"Expected bulk-doorbell violation for:\n{sample}"
