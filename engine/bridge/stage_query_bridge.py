"""Historical stage and accounting contracts, relocated into this distribution."""
from dataclasses import asdict
from pathlib import Path
import hashlib
import importlib
import importlib.util
import json
import sys
from harness.paths import VENDOR


def load_stage(root=None, arm='reference'):
    if arm != 'reference':
        raise ValueError('This benchmark restores the frozen reference construction stage')
    manifest = json.loads((VENDOR/'query_stage_manifest.json').read_text(encoding='utf-8'))[arm]
    source = VENDOR/'query_stage'
    for name, expected in manifest['files'].items():
        if hashlib.sha256((source/name).read_bytes()).hexdigest() != expected:
            raise RuntimeError('construction-stage code changed: '+name)
    package = '_query_stage_' + arm + '_' + manifest['manifest_sha256'][:12]
    if package not in sys.modules:
        spec = importlib.util.spec_from_file_location(package, source/'__init__.py',
                                                      submodule_search_locations=[str(source)])
        module = importlib.util.module_from_spec(spec)
        sys.modules[package] = module
        spec.loader.exec_module(module)
    return lambda name: importlib.import_module(package+'.'+name)


class AccountingBridge:
    residual_accounting_supported = True

    def __init__(self, backend, stage):
        self.backend, self.stage = backend, stage

    def supports(self, name):
        return self.backend.supports(name)

    def complete(self, request):
        from fusion.semantic import SemanticRequest, SearchBudgetExhausted
        from fusion.residual import residual_scope
        new_request = SemanticRequest(**asdict(request))
        try:
            try:
                controller = self.stage('residual').current_residual()
            except ModuleNotFoundError as error:
                if not error.name.endswith('.residual'):
                    raise
                controller = None
            with residual_scope(controller):
                return self.backend.complete(new_request)
        except SearchBudgetExhausted as error:
            raise self.stage('semantic').SearchBudgetExhausted(str(error)) from error
