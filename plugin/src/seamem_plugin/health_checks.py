"""Small read-only checks shared by ``doctor`` and the lifecycle module."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

_ENGINE_FILES = ('bridge/stage_query_bridge.py', 'structure/structure_owners.py',
                 'harness/kernels.py', 'fusion/adapters.py')


def check(ok: bool, required: bool = False, detail: str = '', **extra: Any) -> dict[str, Any]:
    return {'ok': bool(ok), 'required': required, 'detail': detail, **extra}


def manifest_check(path: Path, key: str) -> dict[str, Any]:
    try:
        raw = json.loads(path.read_text(encoding='utf-8'))
    except FileNotFoundError:
        return check(False, True, f'missing: {path}')
    except (OSError, ValueError) as error:
        return check(False, True, f'parse error: {error}')
    if not isinstance(raw, dict) or key not in raw:
        return check(False, True, f'missing {key!r} in {path.name}')
    return check(True, True, f'parsed {path.name}')


def find_engine(plugin_root: Path) -> Path | None:
    override = os.environ.get('SEAMEM_ENGINE_ROOT')
    base = Path(override).expanduser() if override else Path(plugin_root).resolve().parent
    for candidate in (base / 'engine', base):
        if all((candidate / name).is_file() for name in _ENGINE_FILES):
            return candidate.resolve()
    return None
