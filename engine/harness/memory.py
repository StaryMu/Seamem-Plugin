"""Assemble one explicitly selected query profile over the unchanged ingest stage."""
from dataclasses import asdict
from pathlib import Path
from threading import RLock
import importlib.util
import sys
from .paths import PROFILES

LOCK = RLock()
ARMS = {'owner_off': 'O0F1', 'family_off': 'O1F0', 'both_off': 'O0F0'}


def module(name, path):
    if name in sys.modules:
        old = sys.modules[name]
        if Path(old.__file__).resolve() != path.resolve():
            raise RuntimeError('Different profile requires a separate process')
        return old
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    sys.modules[name] = value
    try:
        spec.loader.exec_module(value)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return value


def bind(adapter, profile='baseline', arm='full', receipt=None):
    if profile not in ('baseline', 'retained_delivery') or arm not in ('full', *ARMS):
        raise ValueError('Unknown profile or ablation')
    if profile != 'baseline' and arm != 'full':
        raise ValueError('Existing calibrated ablations are bound to baseline, not delivery repairs')
    with LOCK:
        package = adapter.stage('runtime').__package__
        folder = PROFILES/profile
        native = module(package+'.semantic_runtime_022', folder/'runtime_022.py')
        for name in ('semantic_retrieval', 'semantic_protocol', 'semantic_family'):
            module(package+'.'+name, folder/(name+'.py'))
        driver_path = (PROFILES/'ablations'/ARMS[arm]/'semantic_driver.py'
                       if arm != 'full' else folder/'semantic_driver.py')
        driver = module(package+'.semantic_driver', driver_path)
        old = adapter.memory
        old.__class__ = type('SemanticHybridMemory', (driver.SemanticMemoryMixin, native.FusionMemory), {})
        old.config = native.FusionConfig(**asdict(old.config))
        old._semantic_native = native
        old._semantic_receipt = receipt or (lambda row: None)
        old._semantic_binding_source = str(folder)
        return adapter


def restore(frozen, provider_backend, spec, cid, descriptor, *, profile='baseline', arm='full', receipt=None):
    from fusion.adapters import _BackendBridge
    from gepa_token_bridge import GepaMemory
    from delta.quality_repair import restore_declared_policy
    adapter = GepaMemory(frozen, _BackendBridge(provider_backend), spec, cid)
    restore_declared_policy(adapter, descriptor)
    return bind(adapter, profile, arm, receipt)
