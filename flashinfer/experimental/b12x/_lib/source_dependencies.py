"""Process-local, file-granular source dependencies for compiled CuTe programs."""

from __future__ import annotations

import ast
import hashlib
import inspect
from functools import lru_cache
from importlib.util import resolve_name
from pathlib import Path
import sys


def canonical_module(name: str) -> str:
    prefix = "flashinfer.experimental.b12x"
    return (
        "b12x" + name[len(prefix) :]
        if name == prefix or name.startswith(prefix + ".")
        else name
    )


def callable_source(target):
    if inspect.ismethod(target):
        target = target.__func__
    elif not inspect.isfunction(target) and not inspect.isclass(target):
        target = type(target).__call__
    target = inspect.unwrap(target)
    path = inspect.getsourcefile(target)
    if path is None or not Path(path).is_file():
        mod_obj = sys.modules.get(getattr(target, "__module__", ""))
        mod_file = getattr(mod_obj, "__file__", None) if mod_obj is not None else None
        if isinstance(mod_file, str) and Path(mod_file).is_file():
            path = mod_file
    if path is None or not Path(path).is_file():
        raise ValueError(f"CuTe cache requires Python source for {target!r}")
    return canonical_module(target.__module__), Path(path).resolve()


def callable_sources(target, root: Path):
    """Include local wrappers, inherited methods and callable defaults/closures."""
    return source_dependencies(root).callable_sources(target)


def _discover_callable_sources(target, root: Path):
    pending = [target]
    seen = set()
    roots = set()
    while pending:
        value = pending.pop()
        if id(value) in seen:
            continue
        seen.add(id(value))
        if inspect.ismethod(value):
            owner = (
                value.__self__
                if inspect.isclass(value.__self__)
                else type(value.__self__)
            )
            pending.extend((value.__func__, owner))
            continue
        if not inspect.isfunction(value) and not inspect.isclass(value):
            if callable(value):
                pending.append(type(value))
            continue
        module = canonical_module(value.__module__)
        if module != "b12x" and not module.startswith("b12x."):
            wrapped = getattr(value, "__wrapped__", None)
            if wrapped is not None:
                pending.append(wrapped)
            continue
        path = inspect.getsourcefile(value)
        if path is None:
            raise ValueError(f"CuTe cache requires Python source for {value!r}")
        path = Path(path).resolve()
        if path.is_relative_to(root):
            relative = path.relative_to(root).with_suffix("")
            parts = relative.parts
            if parts[-1] == "__init__":
                parts = parts[:-1]
            module = "b12x" + ("." + ".".join(parts) if parts else "")
            roots.add((module, path))
        if inspect.isclass(value):
            pending.extend(value.__bases__)
            pending.extend(
                member.__func__
                if isinstance(member, (staticmethod, classmethod))
                else member
                for member in vars(value).values()
                if inspect.isfunction(member)
                or isinstance(member, (staticmethod, classmethod))
            )
        else:
            wrapped = getattr(value, "__wrapped__", None)
            if wrapped is not None:
                pending.append(wrapped)
            pending.extend(value.__defaults__ or ())
            pending.extend((value.__kwdefaults__ or {}).values())
            for cell in value.__closure__ or ():
                try:
                    pending.append(cell.cell_contents)
                except ValueError:
                    pass
    return tuple(sorted(roots)) if roots else (callable_source(target),)


def _is_type_checking_guard(test: ast.AST) -> bool:
    return (isinstance(test, ast.Name) and test.id == "TYPE_CHECKING") or (
        isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"
    )


def _bind_target_names(target: ast.AST, names: set[str]) -> None:
    if isinstance(target, ast.Name):
        names.add(target.id)
    elif isinstance(target, (ast.Tuple, ast.List)):
        for elt in target.elts:
            _bind_target_names(elt, names)
    elif isinstance(target, ast.Starred):
        _bind_target_names(target.value, names)


def _collect_defined_names(statements: list[ast.stmt]) -> frozenset[str]:
    names: set[str] = set()
    pending = list(statements)
    while pending:
        stmt = pending.pop()
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(stmt.name)
        elif isinstance(stmt, ast.Assign):
            for target in stmt.targets:
                _bind_target_names(target, names)
        elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
            _bind_target_names(stmt.target, names)
        elif isinstance(stmt, ast.Import):
            for alias in stmt.names:
                names.add(alias.asname or alias.name.split(".", 1)[0])
        elif isinstance(stmt, ast.ImportFrom):
            for alias in stmt.names:
                if alias.name != "*":
                    names.add(alias.asname or alias.name)
        elif isinstance(stmt, ast.If):
            pending.extend(
                stmt.orelse
                if _is_type_checking_guard(stmt.test)
                else (*stmt.body, *stmt.orelse)
            )
        elif isinstance(stmt, (ast.With, ast.AsyncWith)):
            pending.extend(stmt.body)
        elif isinstance(stmt, ast.Try) or (
            hasattr(ast, "TryStar") and isinstance(stmt, ast.TryStar)
        ):
            pending.extend(stmt.body)
            for handler in stmt.handlers:
                pending.extend(handler.body)
            pending.extend(stmt.orelse)
            pending.extend(stmt.finalbody)
    return frozenset(names)


def _literal_string_tuple(node: ast.AST) -> tuple[str, ...] | None:
    try:
        value = ast.literal_eval(node)
    except (ValueError, SyntaxError):
        return None
    if isinstance(value, (tuple, list)) and all(
        isinstance(item, str) for item in value
    ):
        return tuple(value)
    return None


def _literal_lazy_mapping(node: ast.AST) -> dict[str, tuple[str, str]] | None:
    try:
        value = ast.literal_eval(node)
    except (ValueError, SyntaxError):
        return None
    if not isinstance(value, dict) or not value:
        return None
    mapping: dict[str, tuple[str, str]] = {}
    for key, target in value.items():
        if not isinstance(key, str):
            return None
        if isinstance(target, str):
            mapping[key] = (target, key)
        elif (
            isinstance(target, tuple)
            and len(target) == 2
            and isinstance(target[0], str)
            and isinstance(target[1], str)
        ):
            mapping[key] = target
        else:
            return None
    return mapping


def _call_name(func: ast.AST) -> str | None:
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return None


def _op_meta_entry_points(node: ast.AST) -> tuple[str, ...] | None:
    if not isinstance(node, ast.Call) or _call_name(node.func) != "OpMeta":
        return None
    for kw in node.keywords:
        if kw.arg == "entry_points":
            return _literal_string_tuple(kw.value)
    return None


def _extract_static_lazy_exports(
    tree: ast.Module, imports: "_Imports"
) -> tuple[
    frozenset[str], dict[str, tuple[str, str]], tuple[tuple[str, str | None], ...]
]:
    """Extract PEP 562 / ``install_lazy_api`` export targets without importing."""
    defined_names = _collect_defined_names(tree.body)
    meta_entries: dict[str, tuple[str, ...]] = {}
    dict_literals: dict[str, dict[str, tuple[str, str]]] = {}
    for stmt in tree.body:
        target_names: list[str] = []
        value: ast.AST | None = None
        if isinstance(stmt, ast.Assign):
            target_names = [t.id for t in stmt.targets if isinstance(t, ast.Name)]
            value = stmt.value
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            target_names = [stmt.target.id]
            value = stmt.value
        if not target_names or value is None:
            continue
        entries = _op_meta_entry_points(value)
        if entries is not None:
            for target_name in target_names:
                meta_entries[target_name] = entries
            continue
        mapping = _literal_lazy_mapping(value)
        if mapping is not None:
            for target_name in target_names:
                dict_literals[target_name] = mapping

    lazy_exports: dict[str, tuple[str, str]] = {}
    for stmt in tree.body:
        if (
            isinstance(stmt, ast.Expr)
            and isinstance(stmt.value, ast.Call)
            and _call_name(stmt.value.func) == "install_lazy_api"
        ):
            call = stmt.value
            meta_arg = call.args[1] if len(call.args) >= 2 else None
            if meta_arg is None:
                for kw in call.keywords:
                    if kw.arg == "meta":
                        meta_arg = kw.value
                        break
            entries = None
            if isinstance(meta_arg, ast.Name):
                entries = meta_entries.get(meta_arg.id)
            elif meta_arg is not None:
                entries = _op_meta_entry_points(meta_arg)
            for entry in entries or ():
                lazy_exports[entry] = (".api", entry)
        elif isinstance(stmt, ast.FunctionDef) and stmt.name == "__getattr__":
            for child in ast.walk(stmt):
                if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Load):
                    mapping = dict_literals.get(child.id)
                    if mapping is not None:
                        lazy_exports.update(mapping)

    lazy_fallback: list[tuple[str, str | None]] = []
    for call, is_lazy in imports.dynamic:
        if (
            not is_lazy
            or not call.args
            or not isinstance(call.args[0], ast.Constant)
            or not isinstance(call.args[0].value, str)
        ):
            continue
        raw_target = call.args[0].value
        if not raw_target.startswith("."):
            lazy_fallback.append((raw_target, None))
            continue
        pkg_arg = call.args[1] if len(call.args) >= 2 else None
        if pkg_arg is None:
            for kw in call.keywords:
                if kw.arg == "package":
                    pkg_arg = kw.value
                    break
        if isinstance(pkg_arg, ast.Constant) and isinstance(pkg_arg.value, str):
            lazy_fallback.append((raw_target, pkg_arg.value))
        elif isinstance(pkg_arg, ast.Name) and pkg_arg.id in {
            "__name__",
            "__package__",
        }:
            lazy_fallback.append((raw_target, None))
    return defined_names, lazy_exports, tuple(dict.fromkeys(lazy_fallback))


class _Imports(ast.NodeVisitor):
    def __init__(self):
        self.imports = []
        self._calls = []
        self._dynamic_names = {"__import__", "import_module"}
        self._lazy_export = False
        self._scope_depth = 0

    @property
    def dynamic(self):
        return [
            (node, lazy)
            for node, lazy in self._calls
            if (isinstance(node.func, ast.Name) and node.func.id in self._dynamic_names)
            or (
                isinstance(node.func, ast.Attribute)
                and node.func.attr in {"import_module", "__import__"}
            )
        ]

    def visit_ClassDef(self, node):
        self._scope_depth += 1
        try:
            self.generic_visit(node)
        finally:
            self._scope_depth -= 1

    def visit_FunctionDef(self, node):
        enclosing = self._lazy_export
        self._lazy_export = self._scope_depth == 0 and node.name == "__getattr__"
        self._scope_depth += 1
        try:
            self.generic_visit(node)
        finally:
            self._scope_depth -= 1
            self._lazy_export = enclosing

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_If(self, node):
        for item in (
            node.orelse
            if _is_type_checking_guard(node.test)
            else (*node.body, *node.orelse)
        ):
            self.visit(item)

    def visit_Import(self, node):
        self.imports.append(node)

    def visit_ImportFrom(self, node):
        self.imports.append(node)
        if node.module in {"importlib", "builtins"}:
            self._dynamic_names.update(
                alias.asname or alias.name
                for alias in node.names
                if alias.name in {"import_module", "__import__"}
            )

    def visit_Call(self, node):
        self._calls.append((node, self._lazy_export))
        self.generic_visit(node)


class SourceDependencies:
    """Hash local import closures without importing modules or executing code.

    Package initializers contribute their source and selected re-exports, not
    their entire lazy API registry. Computed imports in implementation modules
    declare their possible local targets in ``__b12x_source_dependencies__``.
    Source and callable structure are immutable for the lifetime of this object.
    """

    def __init__(self, root: Path):
        self.root = root.resolve()
        self._files = {}
        self._ast_file_digests = {}
        self._closures = {}
        self._digests = {}
        self._ast_digests = {}
        self._callables = {}

    def callable_sources(self, target):
        if inspect.ismethod(target):
            owner = (
                target.__self__
                if inspect.isclass(target.__self__)
                else type(target.__self__)
            )
            key = (target.__func__, owner)
        elif inspect.isfunction(target) or inspect.isclass(target):
            key = (target,)
        else:
            # Instance state specializes compilation, not the source dependency set.
            key = (None, type(target))
        if key not in self._callables:
            self._callables[key] = _discover_callable_sources(target, self.root)
        return self._callables[key]

    def module_path(self, module: str) -> Path | None:
        module = canonical_module(module)
        if module == "b12x":
            api = self.root / "_api.py"
            return api if api.is_file() else self.root / "__init__.py"
        if not module.startswith("b12x."):
            return None
        path = self.root.joinpath(*module.split(".")[1:])
        if path.with_suffix(".py").is_file():
            return path.with_suffix(".py")
        if (path / "__init__.py").is_file():
            return path / "__init__.py"
        return None

    def _read(self, path):
        if path not in self._files:
            data = path.read_bytes()
            tree = ast.parse(data, filename=str(path))
            imports = _Imports()
            imports.visit(tree)
            declared = None
            for node in tree.body:
                if isinstance(node, ast.Assign) and any(
                    isinstance(t, ast.Name) and t.id == "__b12x_source_dependencies__"
                    for t in node.targets
                ):
                    declared = ast.literal_eval(node.value)
                    if not isinstance(declared, (tuple, list)) or not all(
                        isinstance(v, str) for v in declared
                    ):
                        raise ValueError(
                            f"{path}: source dependencies must be literal module names"
                        )
            defined_names, lazy_exports, lazy_fallback = _extract_static_lazy_exports(
                tree, imports
            )
            self._files[path] = (
                hashlib.sha256(data).digest(),
                imports,
                declared,
                defined_names,
                lazy_exports,
                lazy_fallback,
            )
        return self._files[path]

    @staticmethod
    def _resolve_module(target: str, package: str) -> str | None:
        if not target.startswith("."):
            return canonical_module(target)
        try:
            return canonical_module(resolve_name(target, package))
        except (ImportError, ValueError):
            return None

    def _add_lazy_exports(self, module: str, symbol: str | None, add) -> None:
        pending = [(canonical_module(module), symbol)]
        seen = set()
        while pending:
            current, attr = pending.pop()
            if (current, attr) in seen:
                continue
            seen.add((current, attr))
            if current != "b12x" and not current.startswith("b12x."):
                continue
            source = self.module_path(current)
            if source is None:
                continue
            _, _, _, defined_names, lazy_exports, lazy_fallback = self._read(source)
            package = (
                current
                if source.name == "__init__.py" or current == "b12x"
                else current.rpartition(".")[0]
            )
            if attr is None:
                targets = list(lazy_exports.values())
                fallbacks = lazy_fallback
            elif attr in defined_names or self.module_path(f"{current}.{attr}"):
                continue
            elif attr in lazy_exports:
                targets = [lazy_exports[attr]]
                fallbacks = ()
            else:
                targets = []
                fallbacks = lazy_fallback
            for raw_target, target_attr in targets:
                resolved = self._resolve_module(raw_target, package)
                if resolved:
                    add(resolved, required=False)
                    pending.append((resolved, target_attr))
            for raw_target, explicit_package in fallbacks:
                resolved = self._resolve_module(raw_target, explicit_package or package)
                if resolved:
                    add(resolved, required=False)
                    pending.append((resolved, attr))

    def closure(self, module: str, path: Path) -> tuple[tuple[str, Path], ...]:
        module = canonical_module(module)
        key = (module, path)
        if key in self._closures:
            return self._closures[key]
        pending = [(module, path)]
        found = {}
        visited = set()

        def add(name, *, required=True):
            name = canonical_module(name)
            if name != "b12x" and not name.startswith("b12x."):
                return
            source = self.module_path(name)
            if source is None:
                if required:
                    raise ValueError(f"Cannot resolve CuTe source dependency {name!r}")
                return
            pending.append((name, source))

        while pending:
            name, source = pending.pop()
            if name in visited:
                continue
            visited.add(name)
            found[name] = source
            _, imports, declared, _, _, _ = self._read(source)
            package = (
                name
                if source.name == "__init__.py" or name == "b12x"
                else name.rpartition(".")[0]
            )
            # Import infrastructure participates without expanding lazy registries.
            for i in range(1, len(name.split("."))):
                parent = ".".join(name.split(".")[:i])
                parent_path = self.module_path(parent)
                if parent_path is not None:
                    pending.append((parent, parent_path))
            for node in imports.imports:
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        add(alias.name)
                    continue
                base = "." * node.level + (node.module or "")
                base = canonical_module(
                    resolve_name(base, package) if node.level else base
                )
                add(base)
                for alias in node.names:
                    if alias.name == "*":
                        self._add_lazy_exports(base, None, add)
                        continue
                    add(base + "." + alias.name, required=False)
                    self._add_lazy_exports(base, alias.name, add)
            for dependency in declared or ():
                add(
                    resolve_name(dependency, package)
                    if dependency.startswith(".")
                    else dependency
                )
            for node, lazy_export in imports.dynamic:
                if lazy_export and (source.name == "__init__.py" or name == "b12x"):
                    continue
                if (
                    node.args
                    and isinstance(node.args[0], ast.Constant)
                    and isinstance(node.args[0].value, str)
                ):
                    dependency = node.args[0].value
                    if dependency.startswith("."):
                        if len(node.args) < 2 or not isinstance(
                            node.args[1], ast.Constant
                        ):
                            if declared is None:
                                raise ValueError(
                                    f"{source}:{node.lineno}: declare __b12x_source_dependencies__ for relative dynamic imports"
                                )
                            continue
                        dependency = resolve_name(dependency, node.args[1].value)
                    add(dependency)
                elif declared is None:
                    raise ValueError(
                        f"{source}:{node.lineno}: declare __b12x_source_dependencies__ for computed imports"
                    )
        result = tuple(sorted(found.items()))
        self._closures[key] = result
        return result

    def _ast_digest(self, path: Path) -> bytes:
        if path not in self._ast_file_digests:
            tree = ast.parse(path.read_bytes(), filename=str(path))
            self._ast_file_digests[path] = hashlib.sha256(
                ast.dump(tree, include_attributes=False).encode()
            ).digest()
        return self._ast_file_digests[path]

    def fingerprint(self, roots: tuple[tuple[str, Path], ...]) -> str:
        if roots not in self._digests:
            sources = dict(item for root in roots for item in self.closure(*root))
            digest = hashlib.sha256()
            for name, path in sorted(sources.items()):
                digest.update(name.encode())
                digest.update(b"\0")
                digest.update(self._read(path)[0])
            self._digests[roots] = digest.hexdigest()
        return self._digests[roots]

    def ast_fingerprint(self, roots: tuple[tuple[str, Path], ...]) -> str:
        if roots not in self._ast_digests:
            sources = dict(item for root in roots for item in self.closure(*root))
            digest = hashlib.sha256()
            for name, path in sorted(sources.items()):
                digest.update(name.encode())
                digest.update(b"\0")
                digest.update(self._ast_digest(path))
            self._ast_digests[roots] = digest.hexdigest()
        return self._ast_digests[roots]


@lru_cache(maxsize=1)
def source_dependencies(root: Path) -> SourceDependencies:
    return SourceDependencies(root)
