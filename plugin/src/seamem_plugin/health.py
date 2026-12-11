"""Read-only install health report for ``seamem-plugin doctor``."""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path
import re

logger = logging.getLogger(__name__)

_TOKEN_BLOB = re.compile(r'[0-9a-f]{40,64}')


def doctor(plugin_root: Path, project: str | None = None,
           harness: str | None = None) -> dict[str, object]:
    """Read-only health report; ``ok`` is false only when a required check fails."""
    from . import config, lifecycle

    root = Path(plugin_root).expanduser().resolve()
    checks: dict[str, dict[str, object]] = {
        'manifest:plugin.json': lifecycle.manifest_check(root / '.claude-plugin' / 'plugin.json', 'name'),
        'manifest:hooks.json': lifecycle.manifest_check(root / 'hooks' / 'hooks.json', 'hooks'),
        'manifest:.mcp.json': lifecycle.manifest_check(root / '.mcp.json', 'mcpServers'),
    }
    python = root / '.venv' / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
    checks['venv'] = lifecycle.check(python.is_file(), False, f'{python} exists' if python.is_file() else f'absent: {python}')
    cache = Path(os.environ.get('TIKTOKEN_CACHE_DIR') or os.environ.get('SEAMEM_TIKTOKEN_CACHE')
                 or root / '.cache' / 'tiktoken').expanduser()
    blobs = []
    if cache.is_dir():
        for row in cache.iterdir():
            try:
                if row.is_file() and _TOKEN_BLOB.fullmatch(row.name) and row.stat().st_size:
                    blobs.append(row.name)
            except OSError:
                continue
    checks['tokenizer'] = lifecycle.check(bool(blobs), False, f'{len(blobs)} blob(s) in {cache}',
                                          cache=str(cache), count=len(blobs))
    home = lifecycle.state_home()
    if not home.exists():
        checks['state'] = lifecycle.check(True, False, f'absent (created on first use): {home}', exists=False)
    elif not home.is_dir():
        checks['state'] = lifecycle.check(False, True, f'not a directory: {home}', exists=True)
    else:
        checks['state'] = lifecycle.check(os.access(home, os.R_OK | os.X_OK), True, f'readable: {home}', exists=True)
    projects = home / 'projects'
    count = sum(1 for _ in projects.rglob('manifest.json')) if projects.is_dir() else 0
    checks['shards'] = lifecycle.check(True, False, f'{count} shard(s)', count=count)
    profile = os.environ.get('SEAMEM_HOOK_PROFILE', 'standard')
    disabled = [row.strip() for row in os.environ.get('SEAMEM_DISABLED_HOOKS', '').split(',') if row.strip()]
    checks['hook_profile'] = lifecycle.check(profile in ('off', 'minimal', 'standard', 'full'), False,
                                             f'profile={profile} disabled={",".join(disabled) or "-"}',
                                             profile=profile, disabled=disabled)
    current = Path(project or os.environ.get('SEAMEM_PROJECT') or os.getcwd()).expanduser().resolve()
    config_file = Path(config.state_dir_for(current)) / 'config.json'
    enabled, project_profile = False, profile
    if config_file.is_file():
        try:
            raw = json.loads(config_file.read_text(encoding='utf-8'))
            enabled = bool(raw.get('enabled', False))
            mapping = {'project_root': str(current), 'state_dir': str(config.state_dir_for(current)), **raw}
            project_profile = config.profile_for(config.from_mapping(mapping))
            detail = f'enabled={enabled} profile={project_profile}'
            checks['project'] = lifecycle.check(True, False, detail, project=str(current),
                                       config=str(config_file), enabled=enabled, profile=project_profile)
        except (OSError, ValueError, TypeError) as error:
            checks['project'] = lifecycle.check(False, False, f'cannot read {config_file}: {error}',
                                       project=str(current), config=str(config_file))
    else:
        checks['project'] = lifecycle.check(True, False, f'not initialised: {config_file}', project=str(current),
                                            config=str(config_file), enabled=enabled, profile=project_profile)
    auto_enabled = config.auto_enable_new_projects()
    checks['auto_enable'] = lifecycle.check(
        True, False, f'new-project default={"on" if auto_enabled else "off"}',
        enabled=auto_enabled, settings=str(config.settings_path()))
    installed = Path.home() / '.claude' / 'plugins' / 'installed_plugins.json'
    if not installed.exists():
        checks['coinstalled'] = lifecycle.check(True, False, 'no installed_plugins.json', plugins=[], claude_mem=False)
    else:
        try:
            raw = json.loads(installed.read_text(encoding='utf-8'))
            names = raw.get('plugins', {}) if isinstance(raw, dict) else {}
            found = sorted(name for name in (names if isinstance(names, dict) else {})
                           if any(memory in name for memory in ('claude-mem', 'ecc')))
            claude_mem = config.claude_mem_enabled(current)
            checks['coinstalled'] = lifecycle.check(True, False, f'{len(found)} memory plugin(s)',
                                           plugins=found, claude_mem=claude_mem, path=str(installed))
        except (OSError, ValueError) as error:
            checks['coinstalled'] = lifecycle.check(False, False, f'cannot read {installed}: {error}',
                                           plugins=[], claude_mem=False, path=str(installed))
    engine = lifecycle.find_engine(root)
    checks['engine'] = (lifecycle.check(True, False, f'engine found: {engine}', root=str(engine)) if engine
                        else lifecycle.check(False, False, 'engine not found; set SEAMEM_ENGINE_ROOT', root=None))
    try:
        ledger = lifecycle.load()
        summary = {'path': str(lifecycle.state_path()), 'items': len(ledger.items),
                   'harnesses': sorted({item.harness for item in ledger.items})}
        checks['install_state'] = lifecycle.check(True, False, f'{len(ledger.items)} recorded item(s)', **summary)
    except lifecycle.StateError as error:
        checks['install_state'] = lifecycle.check(False, True, str(error))
    requested = lifecycle.normalize(harness) if harness else None
    report: dict[str, object] = {'plugin_root': str(root), 'state_home': str(home),
                                 'checks': checks}
    if requested:
        report['harness'] = requested
        if requested == 'dsh':
            from .dsh_install import dsh_config_path
            config_path = dsh_config_path()
            checks['dsh_config'] = lifecycle.check(
                config_path.is_file(), False, f'{config_path}', path=str(config_path))
            report['harness_config'] = str(config_path)
    required_ok = all(row['ok'] for row in checks.values() if row['required'])
    return {'ok': required_ok, **report}

