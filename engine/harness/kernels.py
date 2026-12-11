"""Load the bundled AR/FC/shared kernels as isolated packages, verifying file hashes."""
import hashlib
import importlib
import json
import sys
from fusion.frozen import FrozenKernels, FrozenDependencyError, _FrozenFinder
from .paths import VENDOR


class BundledKernels(FrozenKernels):
    def __init__(self):
        self.cache = VENDOR / 'kernels'
        self.manifest_path = self.cache / 'manifest.json'
        content = self.manifest_path.read_bytes()
        self.manifest_sha256 = hashlib.sha256(content).hexdigest()
        spec = json.loads(content)
        self.packages = {'AR': '_fusion_ar_' + self.manifest_sha256[:12],
                         'FC': '_fusion_fc_' + self.manifest_sha256[:12],
                         'shared_foundation': '_fusion_shared_' + self.manifest_sha256[:12]}
        rows = {}
        for group in spec['sources']:
            component = group['component']
            for row in group['files']:
                path = self.cache / component / row['path']
                if not path.resolve().is_relative_to(self.cache.resolve()) or path.is_symlink():
                    raise FrozenDependencyError('kernel path escaped bundle')
                if hashlib.sha256(path.read_bytes()).hexdigest() != row['sha256']:
                    raise FrozenDependencyError('bundled kernel changed: ' + row['path'])
                name = row['path'][:-3].replace('/', '.')
                fullname = self.packages[component] + ('' if name == '__init__' else '.' + name)
                rows[fullname] = path, row['sha256']
        self.rows = rows
        self.finder = _FrozenFinder(rows, set(self.packages.values()), self.packages['shared_foundation'])
        for name, (_, expected) in rows.items():
            module = sys.modules.get(name)
            if module is not None and getattr(module, '__frozen_source_sha256__', None) != expected:
                raise FrozenDependencyError('different kernel already loaded')
        sys.meta_path.insert(0, self.finder)


def preload(kernels):
    """Import every kernel module once so worker threads share them."""
    for fullname in sorted(kernels.rows):
        importlib.import_module(fullname)
