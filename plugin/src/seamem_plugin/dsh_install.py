"""DeepSeek Harness (DSH) installer: one managed MCP entry in a YAML list.

DSH reads MCP clients from ``<DSH_HOME>/profiles/desktop/cordis.patch.yml``.
The entry is appended as a YAML list item between two comment markers so
``uninstall dsh`` can remove exactly that item and keep every other entry. The
resulting file is parsed with ``yaml.safe_load``; a failed validation restores
the timestamped backup and raises.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from typing import Any

try:  # DSH install validates its YAML patch file with PyYAML.
    import yaml
except ImportError:  # pragma: no cover - named in the import error below
    yaml = None

from . import platform_commands
from .lifecycle import InstallPlan, absolute, replace_block

DSH_START = '# >>> seamem mcp (managed) >>>'
DSH_END = '# <<< seamem mcp (managed) <<<'
DSH_ENTRY_ID = 'mcp-seamem'
DSH_ENTRY_NAME = '@deepseek-ai/dsh-mcp-client'
SANDBOX_NAME = 'seamem-dsh.patch.yml'


def dsh_home() -> Path:
    """``$DSH_HOME`` when set, else ``~/.dsh``."""
    override = (os.environ.get('DSH_HOME') or '').strip()
    return Path(override).expanduser() if override else Path.home() / '.dsh'


def dsh_config_path() -> Path:
    """The DSH MCP client patch file managed by ``install dsh``."""
    return dsh_home() / 'profiles' / 'desktop' / 'cordis.patch.yml'


def _require_yaml() -> Any:
    if yaml is None:
        raise ImportError('install dsh needs PyYAML: pip install PyYAML')
    return yaml


def dsh_payload(root: Path, project: str) -> dict[str, Any]:
    """The MCP client entry as a plain mapping."""
    run_path = str(platform_commands.launcher_path(root))
    project_text = str(project)
    return {
        'id': DSH_ENTRY_ID,
        'name': DSH_ENTRY_NAME,
        'config': {
            'serverName': 'seamem',
            'transport': 'stdio',
            'command': run_path,
            'args': ['mcp'],
            'cwd': project_text,
            'env': {'SEAMEM_PROJECT': project_text, 'SEAMEM_HARNESS': 'dsh'},
            'failOnStartupError': False,
        },
    }


def dsh_block(root: Path, project: str) -> str:
    """One YAML list item wrapped in the managed-block comments."""
    entry = dsh_payload(root, project)
    config = entry['config']
    env = config['env']
    lines = [
        DSH_START,
        f'- id: {entry["id"]}',
        f"  name: '{entry['name']}'",
        '  config:',
        f'    serverName: {config["serverName"]}',
        f'    transport: {config["transport"]}',
        f'    command: {json.dumps(config["command"], ensure_ascii=False)}',
        '    args: [mcp]',
        f'    cwd: {json.dumps(config["cwd"], ensure_ascii=False)}',
        '    env:',
        f'      SEAMEM_PROJECT: {json.dumps(env["SEAMEM_PROJECT"], ensure_ascii=False)}',
        f'      SEAMEM_HARNESS: {env["SEAMEM_HARNESS"]}',
        f'    failOnStartupError: {str(config["failOnStartupError"]).lower()}',
        DSH_END,
    ]
    return '\n'.join(lines) + '\n'


DSH_PLUGIN_START = '# >>> seamem dsh plugin (managed) >>>'
DSH_PLUGIN_END = '# <<< seamem dsh plugin (managed) <<<'
DSH_PLUGIN_ENTRY_ID = 'seamem-dsh-memory'


def dsh_plugin_block(root: Path, project: str) -> str:
    """One id-targeted config patch for the Cordis plugin installed as a bundle."""
    lines = [
        DSH_PLUGIN_START,
        f'- id: {DSH_PLUGIN_ENTRY_ID}',
        '  config:',
        f'    command: {json.dumps(str(platform_commands.launcher_path(root)), ensure_ascii=False)}',
        f'    project: {json.dumps(str(project), ensure_ascii=False)}',
        '    timeoutMs: 2000',
        '    maxChars: 6000',
        DSH_PLUGIN_END,
    ]
    return '\n'.join(lines) + '\n'


def _append_or_replace(original: str, block: str, start: str, end: str) -> tuple[str, str, str | None]:
    """Append a managed block, replacing an empty top-level ``[]`` if present."""
    if start in original and end in original:
        return replace_block(original, block, start, end), 'replace-block', None
    empty = re.search(r'(?m)^[ \t]*\[[ \t]*\][ \t]*$', original)
    if empty:
        updated = original[:empty.start()] + block.rstrip('\n') + '\n' + original[empty.end():].lstrip('\n')
        return updated, 'create', None
    separator = '' if not original or original.endswith('\n') else '\n'
    return original + separator + block, 'append-block' if original else 'create', separator or None


def _apply_plugin_block(plan: InstallPlan, path: Path, root: Path, project: str) -> str:
    """Add the id-targeted config for the Cordis plugin bundle."""
    module = _require_yaml()
    target = Path(absolute(path))
    existed = target.exists()
    original = target.read_text(encoding='utf-8') if existed else ''
    parsed: Any = None
    if original.strip():
        try:
            parsed = module.safe_load(original)
        except module.YAMLError as error:
            raise ValueError(f'{target} is not valid YAML: {error}') from error
        if parsed is not None and not isinstance(parsed, list):
            raise ValueError(f'{target} must contain a YAML list of patch entries')
    if isinstance(parsed, list) and any(
            isinstance(item, dict) and item.get('id') == DSH_PLUGIN_ENTRY_ID for item in parsed):
        plan.action(target, 'dsh-plugin-config', 'unchanged', applied=True)
        plan.record(target, 'dsh-plugin-config', applied=True, mode='block',
                    marker={'start': DSH_PLUGIN_START, 'end': DSH_PLUGIN_END}, created=False)
        return f'unchanged {target} (id {DSH_PLUGIN_ENTRY_ID} already present)'
    block = dsh_plugin_block(root, project)
    updated, action, separator = _append_or_replace(original, block, DSH_PLUGIN_START, DSH_PLUGIN_END)
    backup = plan.backup(target, original, 'dsh-plugin-config') if existed else None
    plan.action(target, 'dsh-plugin-config', action, applied=True, backup=backup)
    plan.record(target, 'dsh-plugin-config', applied=True, mode='block',
                marker={'start': DSH_PLUGIN_START, 'end': DSH_PLUGIN_END}, backup=backup,
                created=not existed, separator=separator)
    suffix = f' (backup: {backup})' if backup else ''
    if plan.dry_run:
        return f'{action} {target}{suffix}'
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(updated, encoding='utf-8')
    try:
        result = module.safe_load(updated)
    except module.YAMLError as error:
        _restore_file(target, original, existed)
        raise ValueError(f'{target} failed YAML validation: {error}') from error
    if not isinstance(result, list):
        _restore_file(target, original, existed)
        raise ValueError(f'{target} failed YAML validation: expected a list')
    return f'{action} {target}{suffix}'


def sandbox_text(root: Path, project: str, merge_path: Path) -> str:
    header = ('# SeaMem MCP client entry for DeepSeek Harness.\n'
              f'# Merge this list item into {merge_path}, then restart DSH.\n')
    return header + dsh_block(root, project)


def _restore_file(path: Path, original: str, existed: bool) -> None:
    if existed:
        path.write_text(original, encoding='utf-8')
    else:
        path.unlink(missing_ok=True)


def _apply(plan: InstallPlan, path: Path, root: Path, project: str) -> str:
    """Append the managed MCP entry to DSH's YAML list, or leave it alone."""
    module = _require_yaml()
    target = Path(absolute(path))
    existed = target.exists()
    original = target.read_text(encoding='utf-8') if existed else ''
    parsed: Any = None
    if original.strip():
        try:
            parsed = module.safe_load(original)
        except module.YAMLError as error:
            raise ValueError(f'{target} is not valid YAML: {error}') from error
        if parsed is not None and not isinstance(parsed, list):
            raise ValueError(f'{target} must contain a YAML list of patch entries')
    if isinstance(parsed, list) and any(
            isinstance(item, dict) and item.get('id') == DSH_ENTRY_ID for item in parsed):
        plan.action(target, 'live-config', 'unchanged', applied=True)
        plan.record(target, 'live-config', applied=True, mode='block',
                    marker={'start': DSH_START, 'end': DSH_END}, created=False)
        return f'unchanged {target} (id {DSH_ENTRY_ID} already present)'
    block = dsh_block(root, project)
    if DSH_START in original and DSH_END in original:
        updated = replace_block(original, block, DSH_START, DSH_END)
        action = 'replace-block'
        separator = None
    else:
        updated, action, separator = _append_or_replace(original, block, DSH_START, DSH_END)
    backup = plan.backup(target, original, 'live-config') if existed else None
    plan.action(target, 'live-config', action, applied=True, backup=backup)
    plan.record(target, 'live-config', applied=True, mode='block',
                marker={'start': DSH_START, 'end': DSH_END}, backup=backup,
                created=not existed, separator=separator or None)
    suffix = f' (backup: {backup})' if backup else ''
    if plan.dry_run:
        return f'{action} {target}{suffix}'
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(updated, encoding='utf-8')
    try:
        result = module.safe_load(updated)
    except module.YAMLError as error:
        _restore_file(target, original, existed)
        raise ValueError(f'{target} failed YAML validation: {error}') from error
    if not isinstance(result, list):
        _restore_file(target, original, existed)
        raise ValueError(f'{target} failed YAML validation: expected a list')
    return f'{action} {target}{suffix}'


DSH_PLUGIN_NAME = '@seamem/dsh-plugin'


def find_dsh_binary() -> str | None:
    """The DSH CLI, including the macOS app bundle path when it is not on PATH."""
    override = (os.environ.get('DSH_BIN') or '').strip()
    if override:
        return override
    found = shutil.which('dsh')
    if found:
        return found
    candidates = [
        Path('/Applications/DeepSeek Harness.app/Contents/Resources/runtime/cli/bin/dsh'),
        Path.home() / '.local' / 'bin' / 'dsh',
        Path('/usr/local/bin/dsh'),
    ]
    return str(next((path for path in candidates if path.is_file()), '')) or None


def _run_dsh(args: list[str]) -> tuple[bool, str]:
    try:
        done = subprocess.run(args, capture_output=True, text=True, timeout=180, check=False)
    except (OSError, subprocess.SubprocessError) as error:
        return False, str(error)
    detail = ' '.join((done.stdout or done.stderr or '').split())
    return done.returncode == 0, detail


def install_dsh_plugin(root: Path, plan: InstallPlan, live: bool) -> str:
    """Install this checkout's Cordis plugin into the desktop DSH profile."""
    package = root / 'dsh-plugin'
    if not package.is_dir():
        return 'plugin: package missing from checkout'
    if not live:
        return f'plugin: sandbox only; install with: dsh plugin --profile desktop add {package}'
    profile = dsh_home() / 'profiles' / 'desktop'
    if not profile.is_dir():
        return 'plugin: no desktop profile; skipped'
    binary = find_dsh_binary()
    command = [binary or 'dsh', 'plugin', '--profile', 'desktop', 'add', str(package)]
    if plan.dry_run:
        return 'plugin: dry-run; ' + ' '.join(command)
    if not binary:
        return f'plugin: dsh CLI not found; install @seamem/dsh-plugin via Plugins UI ({package})'
    ok, detail = _run_dsh(command)
    if not ok:
        return f'plugin: install failed ({detail[:160]})'
    return f'plugin: {DSH_PLUGIN_NAME} installed into {profile}'


def uninstall_dsh_plugin(*, dry_run: bool = False) -> dict[str, Any]:
    """Remove the Cordis plugin from the desktop profile, if present."""
    profile = dsh_home() / 'profiles' / 'desktop'
    manifest = profile / 'package.json'
    try:
        data = json.loads(manifest.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return {'action': 'absent', 'detail': 'desktop profile package.json not found'}
    dependencies = data.get('dependencies') if isinstance(data, dict) else None
    if not isinstance(dependencies, dict) or DSH_PLUGIN_NAME not in dependencies:
        return {'action': 'absent', 'detail': f'{DSH_PLUGIN_NAME} not installed'}
    binary = find_dsh_binary()
    command = [binary or 'dsh', 'plugin', '--profile', 'desktop', 'remove', DSH_PLUGIN_NAME]
    if dry_run:
        return {'action': 'dry-run', 'command': command}
    if not binary:
        return {'action': 'left-untouched', 'detail': 'dsh CLI not found'}
    ok, detail = _run_dsh(command)
    return {'action': 'removed' if ok else 'failed', 'command': command, 'detail': detail}


def install_dsh(root: Path, target: Path, project: str, plan: InstallPlan,
                live: bool) -> str:
    """Write the sandbox patch and, when ``live``, merge it into DSH's config."""
    merge_path = dsh_config_path()
    sandbox = target / SANDBOX_NAME
    plan.write_text(sandbox, sandbox_text(root, project, merge_path), 'dsh-patch',
                    applied=True)
    changed = f'wrote {sandbox}'
    if not live:
        return f'{changed}; merge into {merge_path}'
    plugin = install_dsh_plugin(root, plan, live)
    config = _apply(plan, merge_path, root, project)
    installed = 'installed' in plugin or 'already' in plugin
    if installed:
        config += '; ' + _apply_plugin_block(plan, merge_path, root, project)
    return f'{changed}; {config}; {plugin}'
