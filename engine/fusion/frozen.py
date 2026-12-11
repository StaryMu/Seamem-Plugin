"""Load only manifest-bound expert modules from immutable Git objects.

The cache belongs to fusion. Neither expert worktree is a runtime dependency.
Every module is verified immediately before its source bytes are executed.
"""
from __future__ import annotations

import hashlib
import builtins
import importlib
import importlib.abc
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from types import ModuleType


class FrozenDependencyError(ValueError):
    pass


class _FrozenFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def __init__(self, rows, package_names, shared_package):
        self.rows = rows
        self.package_names = package_names
        self.shared_package = shared_package

    def find_spec(self, fullname, path=None, target=None):
        if fullname in self.package_names or fullname in self.rows:
            return importlib.util.spec_from_loader(fullname, self,
                                                  is_package=fullname in self.package_names)
        if any(fullname.startswith(name + ".") for name in self.package_names):
            raise FrozenDependencyError("module outside frozen dependency closure: " + fullname)
        return None

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        if module.__name__ not in self.rows:  # FC uses an empty, isolated namespace.
            return
        path, expected = self.rows[module.__name__]
        content = path.read_bytes()
        if hashlib.sha256(content).hexdigest() != expected:
            raise FrozenDependencyError("cached source bytes changed: " + str(path))
        module.__file__ = str(path)
        module.__frozen_source_sha256__ = expected
        def dependency_import(name, globals=None, locals=None, fromlist=(), level=0):
            if level == 0 and (name == "shared_foundation" or name.startswith("shared_foundation.")):
                name = self.shared_package + name[len("shared_foundation"):]
            return builtins.__import__(name, globals, locals, fromlist, level)
        # Resolve the core's absolute shared imports within this admitted
        # dependency package. Source bytes and Python algorithms are unchanged.
        module.__dict__["__builtins__"] = {**vars(builtins), "__import__": dependency_import}
        exec(compile(content, str(path), "exec"), module.__dict__)


class FrozenKernels:
    def __init__(self, repository: Path, manifest: Path, cache: Path,
                 *, expected_manifest_sha256: str):
        self.repository = Path(repository).resolve()
        self.manifest_path = Path(manifest).resolve()
        manifest_bytes = self.manifest_path.read_bytes()
        self.manifest_sha256 = hashlib.sha256(manifest_bytes).hexdigest()
        if self.manifest_sha256 != expected_manifest_sha256:
            raise FrozenDependencyError("dependency manifest differs from component contract")
        spec = json.loads(manifest_bytes)
        if (spec.get("component") != "seamem-kernels" or spec.get("lineage") != "SeaMem"
                or spec.get("core_edits_allowed") is not False
                or spec.get("mutable_sibling_runtime_import_allowed") is not False):
            raise FrozenDependencyError("invalid dependency admission")
        self.cache = Path(cache).resolve() / self.manifest_sha256
        self.cache.mkdir(parents=True, exist_ok=True)
        self.packages = {"AR": "_fusion_ar_" + self.manifest_sha256[:12],
                         "FC": "_fusion_fc_" + self.manifest_sha256[:12],
                         "shared_foundation": "_fusion_shared_" + self.manifest_sha256[:12]}
        prefixes = {"AR": "benchmark/seamem/experts/ar_expert_001/",
                    "FC": "benchmark/seamem/experts/fc_expert_001/",
                    "shared_foundation": "benchmark/seamem/shared_foundation/"}
        rows = {}
        expected_paths = set()
        groups = spec.get("sources", [])
        if {group["component"] for group in groups} != set(prefixes) or len(groups) != 3:
            raise FrozenDependencyError("incomplete or duplicate component dependency")
        for group in groups:
            component = group["component"]
            for row in group["files"]:
                path = row["path"]
                prefix = prefixes[component]
                if not path.startswith(prefix) or ".." in path.split("/") or not path.endswith(".py"):
                    raise FrozenDependencyError("dependency path outside component")
                if self._git("rev-parse", group["commit"] + ":" + path).decode().strip() != row["git_blob"]:
                    raise FrozenDependencyError("dependency blob does not match frozen commit")
                content = self._git("cat-file", "blob", row["git_blob"])
                if hashlib.sha256(content).hexdigest() != row["sha256"]:
                    raise FrozenDependencyError("dependency source hash mismatch")
                relative = Path(component) / path[len(prefix):]
                destination = self.cache / relative
                if destination.is_symlink() or destination.parent.is_symlink():
                    raise FrozenDependencyError("dependency cache cannot contain symlinks")
                destination.parent.mkdir(parents=True, exist_ok=True)
                if destination.exists():
                    if destination.read_bytes() != content:
                        raise FrozenDependencyError("existing dependency cache was modified")
                else:
                    destination.write_bytes(content)
                expected_paths.add(destination)
                name = path[len(prefix):-3].replace("/", ".")
                fullname = self.packages[component] + ("" if name == "__init__" else "." + name)
                if fullname in rows:
                    raise FrozenDependencyError("duplicate module")
                rows[fullname] = destination, row["sha256"]
        if set(self.cache.rglob("*.py")) != expected_paths:
            raise FrozenDependencyError("unregistered modules in dependency cache")
        self.rows = rows
        self.finder = _FrozenFinder(rows, set(self.packages.values()), self.packages["shared_foundation"])
        for name, (_, expected) in rows.items():
            existing = sys.modules.get(name)
            if existing is not None and getattr(existing, "__frozen_source_sha256__", None) != expected:
                raise FrozenDependencyError("different dependency already loaded: " + name)
        sys.meta_path.insert(0, self.finder)

    def _git(self, *args) -> bytes:
        return subprocess.check_output(["git", "-C", str(self.repository), *args],
                                       stderr=subprocess.PIPE)

    def _load(self, component: str, name: str) -> ModuleType:
        fullname = self.packages[component] + "." + name
        if fullname not in self.rows:
            raise FrozenDependencyError("unregistered kernel entry point")
        # Transitive modules are verified by the finder when executed. Recheck
        # this entry point without rescanning the entire source package per read.
        path, expected = self.rows[fullname]
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise FrozenDependencyError("dependency cache changed after admission")
        return importlib.import_module(fullname)

    def ar(self, name: str) -> ModuleType:
        return self._load("AR", name)

    def fc(self, name: str) -> ModuleType:
        return self._load("FC", name)

    def shared(self, name: str) -> ModuleType:
        return self._load("shared_foundation", name)

    def close(self) -> None:
        if self.finder in sys.meta_path:
            sys.meta_path.remove(self.finder)
