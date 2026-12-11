"""Background ingest service: launchd, systemd, or Windows Task Scheduler.

The service runs exactly the command a user would run by hand
(``seamem-run watch --harness codex``).  Only ``install codex --watch
--apply`` writes and loads it; every live path is recorded in
``install-state.json`` so ``uninstall codex`` can stop and remove it.

macOS uses a LaunchAgent, Linux a systemd user unit, and Windows a per-user
Task Scheduler task created with ``schtasks``.  The Windows task runs the
``bin\\seamem-run.cmd`` launcher at logon; no WSL, Docker or admin rights are
needed.  Unsupported platforms return an explicit result and write nothing.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
from pathlib import Path
import platform
import plistlib
import subprocess
import time
from typing import Any, Sequence

from . import lifecycle, platform_commands
from .config import Config, ensure_private_dir, project_id, state_dir_for

logger = logging.getLogger(__name__)

LABEL_PREFIX = 'com.seamem.watch'
UNIT_PREFIX = 'seamem-watch'
TASK_PREFIX = 'seamem-watch'
WINDOWS_LAUNCHER = platform_commands.WINDOWS_LAUNCHER
DEFAULT_INTERVAL = 5
ROLE = 'watch-service'
SUPPORTED = ('darwin', 'linux', 'windows')
UNSUPPORTED_DETAIL = ('watch service supports macOS, Linux and Windows; this platform is not '
                      'supported; no files were written')
_PLATFORM_ENV = 'SEAMEM_SERVICE_PLATFORM'


def _system() -> str:
    """Platform name; ``SEAMEM_SERVICE_PLATFORM`` lets tests pin it."""
    override = (os.environ.get(_PLATFORM_ENV) or '').strip().lower()
    return override or platform.system().lower()


def _project_root(config: Config) -> Path:
    return Path(config.project_root).expanduser().resolve()


def _digest(config: Config, harness: str = 'codex') -> str:
    """Project id; non-Codex harnesses mix the harness name into the seed.

    Codex keeps the original id so existing LaunchAgents and units are stable;
    DSH gets a different hash so the two watchers can coexist.
    """
    root = str(_project_root(config))
    if harness == 'codex':
        return project_id(root)
    return hashlib.sha256(f'{harness}:{root}'.encode('utf-8')).hexdigest()[:16]


def _label(config: Config, harness: str = 'codex') -> str:
    return f'{LABEL_PREFIX}.{_digest(config, harness)}'


def _unit(config: Config, harness: str = 'codex') -> str:
    return f'{UNIT_PREFIX}-{_digest(config, harness)}.service'


def task_name(config: Config, harness: str = 'codex') -> str:
    """Stable per-user Task Scheduler task name for this project and harness."""
    return f'{TASK_PREFIX}-{_digest(config, harness)}'


def service_path(config: Config, harness: str = 'codex', *, system: str | None = None) -> Path:
    """The live service definition path (Windows returns the task name)."""
    system = system or _system()
    if system == 'darwin':
        return Path.home() / 'Library' / 'LaunchAgents' / f'{_label(config, harness)}.plist'
    if system == 'windows':
        return Path(task_name(config, harness))
    return Path.home() / '.config' / 'systemd' / 'user' / _unit(config, harness)


def _launcher_path(root: Path, system: str) -> Path:
    """Canonical launcher for ``system``; simulated Windows forces the .cmd name.

    ``platform_commands`` keys off ``os.name``; tests pin ``_system`` instead,
    so a POSIX host must still resolve the batch launcher when asked for
    Windows.
    """
    path = platform_commands.launcher_path(root)
    if system == 'windows' and path.name != platform_commands.WINDOWS_LAUNCHER:
        return path.with_name(platform_commands.WINDOWS_LAUNCHER)
    return path


def watch_command(plugin_root: str | Path, project_root: str | Path,
                  harness: str = 'codex', interval: float = DEFAULT_INTERVAL, *,
                  system: str | None = None) -> list[str]:
    """Program arguments: the launcher/entry point, ``watch`` and its flags.

    Windows runs ``bin\\seamem-run.cmd`` because Task Scheduler cannot execute a
    shebang script.  macOS and Linux keep the direct venv-python command, so
    existing LaunchAgents and systemd units stay byte-for-byte compatible.
    """
    root = Path(plugin_root).expanduser().resolve()
    count = float(interval)
    step = str(int(count)) if count.is_integer() else str(count)
    project = str(Path(project_root).expanduser().resolve())
    platform = system or _system()
    if platform == 'windows':
        return [str(_launcher_path(root, platform)), 'watch', '--harness', harness,
                '--interval', step, '--project', project]
    return [str(platform_commands.venv_python(root)),
            str(platform_commands.plugin_path(root)),
            'watch', '--harness', harness, '--interval', step, '--project', project]


def _logs(config: Config, harness: str = 'codex') -> tuple[Path, Path]:
    base = Path(config.state_dir) / 'logs'
    return base / f'{harness}-watch.out.log', base / f'{harness}-watch.err.log'


def _environment() -> dict[str, str]:
    """Only PATH-independent settings launchd cannot infer on its own."""
    return {key: os.environ[key] for key in ('CODEX_HOME', 'DSH_HOME', 'SEAMEM_HOME')
            if (os.environ.get(key) or '').strip()}


def _plist(config: Config, root: Path, harness: str) -> bytes:
    out, err = _logs(config, harness)
    payload: dict[str, Any] = {
        'Label': _label(config, harness),
        'ProgramArguments': watch_command(root, config.project_root, harness),
        'RunAtLoad': True,
        'KeepAlive': True,
        'WorkingDirectory': str(root),
        'StandardOutPath': str(out),
        'StandardErrorPath': str(err),
    }
    environment = _environment()
    if environment:
        payload['EnvironmentVariables'] = environment
    return plistlib.dumps(payload)


def _quote(value: str) -> str:
    return '"' + str(value).replace('\\', '\\\\').replace('"', '\\"') + '"'


def _systemd(config: Config, root: Path, harness: str) -> str:
    out, err = _logs(config, harness)
    command = ' '.join(_quote(part) for part in watch_command(root, config.project_root, harness))
    return '\n'.join([
        '[Unit]',
        f'Description=SeaMem {harness} ingest watcher',
        'After=network.target',
        '',
        '[Service]',
        'Type=simple',
        f'ExecStart={command}',
        f'WorkingDirectory={_quote(str(root))}',
        'Restart=always',
        'RestartSec=5',
        f'StandardOutput=append:{out}',
        f'StandardError=append:{err}',
        '',
        '[Install]',
        'WantedBy=default.target',
    ]) + '\n'


def _commands(kind: str, path: Path, *, load: bool) -> list[list[str]]:
    if kind == 'launchd':
        verb = 'bootstrap' if load else 'bootout'
        return [['launchctl', verb, f'gui/{os.getuid()}', str(path)]]
    if load:
        return [['systemctl', '--user', 'daemon-reload'],
                ['systemctl', '--user', 'enable', '--now', path.name]]
    return [['systemctl', '--user', 'disable', '--now', path.name],
            ['systemctl', '--user', 'daemon-reload']]


def _run(command: Sequence[str]) -> tuple[bool, str]:
    """Run one service command; never raise, never print to the parent's stdio."""
    try:
        done = subprocess.run(list(command), capture_output=True, text=True,
                              timeout=60, check=False)
    except (OSError, subprocess.SubprocessError) as error:
        return False, str(error)
    detail = ' '.join((done.stdout or done.stderr or '').split())
    return done.returncode == 0, detail


def _write(path: Path, content: bytes | str) -> None:
    ensure_private_dir(path.parent)
    if isinstance(content, bytes):
        path.write_bytes(content)
    else:
        path.write_text(content, encoding='utf-8')
    os.chmod(path, 0o600)


def _sandbox_path(config: Config, harness: str, dest: str | Path | None, system: str) -> Path:
    base = (Path(dest).expanduser() if dest
            else lifecycle.state_home() / 'sandbox' / f'{harness}-watch')
    if system == 'darwin':
        name = f'{_label(config, harness)}.plist'
    elif system == 'windows':
        name = f'{task_name(config, harness)}.cmd'
    else:
        name = _unit(config, harness)
    return base / name


def _version(root: Path) -> str:
    try:
        raw = json.loads((root / '.claude-plugin' / 'plugin.json').read_text(encoding='utf-8'))
        return str(raw.get('version', '0.0.0'))
    except (OSError, ValueError):
        return '0.0.0'


def _windows_command_line(parts: Sequence[str]) -> str:
    """One Windows command line using CRT quoting (spaces, quotes, Unicode)."""
    return subprocess.list2cmdline([str(part) for part in parts])


def _schtasks_commands(name: str, task_line: str = '', *, load: bool) -> list[list[str]]:
    """``schtasks`` argv lists for creating/starting or stopping/deleting a task."""
    if load:
        return [
            ['schtasks', '/End', '/TN', name],
            ['schtasks', '/Create', '/TN', name, '/TR', task_line,
             '/SC', 'ONLOGON', '/RL', 'LIMITED', '/F'],
            ['schtasks', '/Run', '/TN', name],
        ]
    return [['schtasks', '/End', '/TN', name],
            ['schtasks', '/Delete', '/TN', name, '/F']]


def _task_is_ours(name: str, detail: str) -> bool:
    """Refuse to delete a task whose queried definition is clearly foreign.

    ``schtasks /Query /XML`` returns a task definition; recognisable XML
    without the SeaMem marker is left alone.  Opaque output (including mocked
    results) trusts the digest-derived task name, which only SeaMem creates.
    """
    text = (detail or '').lower()
    if not text or 'seamem' in text or name.lower() in text:
        return True
    return '<task' not in text


def _remove_task(name: str, *, dry_run: bool) -> dict[str, Any]:
    """Stop and delete one SeaMem Task Scheduler task; never raise."""
    commands = _schtasks_commands(name, load=False)
    if dry_run:
        return {'path': name, 'action': 'remove-task', 'commands': commands, 'removed': False}
    exists, queried = _run(['schtasks', '/Query', '/TN', name, '/XML'])
    if not exists:
        return {'path': name, 'action': 'absent', 'commands': [], 'removed': False,
                'detail': 'task not found'}
    if not _task_is_ours(name, queried):
        return {'path': name, 'action': 'left-untouched', 'commands': [], 'removed': False,
                'detail': 'existing task is not a SeaMem task'}
    _run(commands[0])  # a stopped task returns non-zero; absence is fine here
    removed, detail = _run(commands[1])
    if not removed:
        return {'path': name, 'action': 'remove-failed', 'commands': commands,
                'removed': False, 'detail': detail or 'schtasks delete failed'}
    return {'path': name, 'action': 'removed-service', 'commands': commands,
            'removed': True, 'detail': detail}


def _windows_sandbox(root: Path, config: Config, harness: str, name: str) -> str:
    """A runnable ``.cmd`` plan for the per-user task, written in sandbox mode."""
    command = watch_command(root, config.project_root, harness, system='windows')
    create = _schtasks_commands(name, _windows_command_line(command), load=True)
    rows = ['@echo off',
            'chcp 65001 >nul',
            f'rem SeaMem {harness} watch-service sandbox for {config.project_root}',
            'rem Run this script to create and start the per-user logon task.',
            *(_windows_command_line(row) for row in create)]
    # Plain newlines: Path.write_text translates them to CRLF on Windows.
    return '\n'.join(rows) + '\n'


def _install_windows(config: Config, root: Path, harness: str, *, live: bool,
                     dry_run: bool, dest: str | Path | None,
                     base: dict[str, Any]) -> dict[str, Any]:
    """Create (or plan) the per-user logon task that runs the watcher."""
    name = task_name(config, harness)
    command = watch_command(root, config.project_root, harness, system='windows')
    loads = _schtasks_commands(name, _windows_command_line(command), load=True)
    target = name if live else str(_sandbox_path(config, harness, dest, 'windows'))
    plan = [{'path': target, 'role': ROLE, 'action': 'create',
             'applied': bool(live and not dry_run)}]
    common = {**base, 'name': name, 'label': name, 'unit': name,
              'command': command, 'actions': plan}
    if dry_run:
        return {**common, 'applied': False, 'live': live, 'path': target,
                'commands': loads if live else [], 'detail': 'dry run; nothing was written'}
    if not live:
        _write(Path(target), _windows_sandbox(root, config, harness, name))
        logger.info('wrote watch service sandbox %s', target)
        return {**common, 'applied': False, 'live': False, 'path': target,
                'commands': [], 'loaded': False,
                'detail': f'sandbox service written to {target}; rerun with --apply to create the task'}
    if not platform_commands.venv_python(root).is_file():
        return {**common, 'applied': False, 'live': True, 'path': None,
                'commands': loads, 'loaded': False,
                'detail': f'plugin venv missing: run '
                           f'{platform_commands.quote(platform_commands.plugin_path(root))} '
                           f'bootstrap first'}
    _run(loads[0])  # stop a running copy so a reinstall upgrades cleanly
    created, create_detail = _run(loads[1])
    if not created:
        return {**common, 'applied': False, 'live': True, 'path': None,
                'commands': loads, 'loaded': False,
                'detail': f'{" ".join(loads[1])} failed: {create_detail or "no output"}'}
    started, run_detail = _run(loads[2])
    running = (run_detail or '').lower()
    loaded = bool(started) or 'already running' in running or 'currently running' in running
    item = lifecycle.Item(harness=harness, role=ROLE, path=name, applied=True,
                          version=_version(root), timestamp=lifecycle.now(),
                          mode='service', marker={'kind': 'schtasks', 'label': name})
    lifecycle.record([item], plugin_version=_version(root))
    logger.info('installed watch task %s (loaded=%s)', name, loaded)
    detail = run_detail if loaded and run_detail else 'loaded'
    if not loaded:
        detail = f'created task {name}; start failed: {run_detail or "no output"}'
    return {**common, 'applied': True, 'live': True, 'path': name,
            'commands': loads, 'loaded': loaded, 'detail': detail}


def install_service(config: Config | str | Path, plugin_root: str | Path, *,
                    harness: str = 'codex', apply: bool = True, dry_run: bool = False,
                    dest: str | Path | None = None) -> dict[str, Any]:
    """Write (and with ``apply``, load) the background ingest service.

    ``apply=False`` is sandbox mode: the definition lands under ``dest`` only.
    ``dry_run=True`` returns the plan and writes nothing.
    """
    cfg = _coerce(config, harness)
    root = Path(plugin_root).expanduser().resolve()
    system = _system()
    base = {'platform': system, 'harness': harness, 'dry_run': bool(dry_run),
            'supported': system in SUPPORTED}
    if system not in SUPPORTED:
        logger.warning('watch service unsupported on %s', system)
        return {**base, 'applied': False, 'live': False, 'path': None,
                'detail': UNSUPPORTED_DETAIL, 'commands': [], 'actions': []}
    if system == 'windows':
        return _install_windows(cfg, root, harness, live=bool(apply), dry_run=bool(dry_run),
                                dest=dest, base=base)
    live = bool(apply)
    if live and not dry_run and not platform_commands.venv_python(root).is_file():
        return {**base, 'applied': False, 'live': True, 'path': None,
                'detail': f'plugin venv missing: run '
                           f'{platform_commands.quote(platform_commands.plugin_path(root))} '
                           f'bootstrap first'}
    kind = 'launchd' if system == 'darwin' else 'systemd'
    target = (service_path(cfg, harness, system=system) if live
              else _sandbox_path(cfg, harness, dest, system))
    content = _plist(cfg, root, harness) if kind == 'launchd' else _systemd(cfg, root, harness)
    command = watch_command(root, cfg.project_root, harness)
    action = 'overwrite' if target.exists() else 'create'
    plan = [{'path': str(target), 'role': ROLE, 'action': action,
             'applied': bool(live and not dry_run)}]
    loads = _commands(kind, target, load=True) if live else []
    if dry_run:
        return {**base, 'applied': False, 'live': live, 'path': str(target),
                'label': _label(cfg, harness), 'unit': _unit(cfg, harness),
                'command': command, 'commands': loads, 'actions': plan,
                'detail': 'dry run; nothing was written'}
    if not live:
        _write(target, content)
        logger.info('wrote watch service sandbox %s', target)
        return {**base, 'applied': False, 'live': False, 'path': str(target),
                'label': _label(cfg, harness), 'unit': _unit(cfg, harness),
                'command': command, 'commands': [], 'actions': plan, 'loaded': False,
                'detail': f'sandbox service written to {target}; rerun with --apply to load it'}
    ensure_private_dir(Path(cfg.state_dir) / 'logs')
    _write(target, content)
    if kind == 'launchd':
        # Reinstalling over a loaded LaunchAgent makes ``bootstrap`` fail with
        # EIO; unload by label first (absent is fine) so upgrades are idempotent.
        _run(['launchctl', 'bootout', f'gui/{os.getuid()}/{_label(cfg, harness)}'])
    loaded, detail = _load_with_retry(loads, kind)
    item = lifecycle.Item(harness=harness, role=ROLE, path=lifecycle.absolute(target),
                          applied=True, version=_version(root), timestamp=lifecycle.now(),
                          mode='service',
                          marker={'kind': kind, 'label': _label(cfg, harness)})
    lifecycle.record([item], plugin_version=_version(root))
    logger.info('installed watch service %s (loaded=%s)', target, loaded)
    return {**base, 'applied': True, 'live': True, 'path': str(target),
            'label': _label(cfg, harness), 'unit': _unit(cfg, harness),
            'command': command,
            'commands': loads, 'actions': plan, 'loaded': loaded,
            'detail': detail or ('loaded' if loaded else 'written but not loaded')}


def summary_line(result: dict[str, Any]) -> str:
    """One summary line for a harness watch service."""
    harness = result.get('harness', 'codex')
    if not result.get('supported', True):
        return ('auto-ingest: watch service unsupported here; run '
                f'seamem-plugin watch --harness {harness}')
    if not result.get('path'):
        return f'auto-ingest: watch service not installed: {result.get("detail", "unknown error")}'
    path = result['path']
    if result.get('dry_run'):
        return f'auto-ingest: dry-run; watch service plan for {path}'
    if result.get('applied') and result.get('loaded'):
        return f'auto-ingest: watch service loaded: {path}'
    if result.get('applied'):
        return f'auto-ingest: watch service written: {path}; load failed: {result.get("detail", "")}'
    return f'auto-ingest: watch service prepared: {path}; rerun with --apply to load it'


def install_for_project(project_root: str | Path, plugin_root: str | Path, *,
                        apply: bool, dry_run: bool, dest: str | Path | None = None,
                        harness: str = 'codex') -> dict[str, Any]:
    """Convenience wrapper used by the one-command installer."""
    project = Path(project_root).expanduser().resolve()
    cfg = Config(project_root=str(project), state_dir=str(state_dir_for(project)), harness=harness)
    return install_service(cfg, plugin_root, harness=harness, apply=apply, dry_run=dry_run, dest=dest)


def _load_or_unload(commands: Sequence[Sequence[str]], *, dry_run: bool) -> tuple[bool, str]:
    if dry_run:
        return False, 'dry run'
    for command in commands:
        ok, detail = _run(command)
        if not ok:
            return False, f'{" ".join(command)} failed: {detail or "no output"}'
    return True, 'loaded'


def _load_with_retry(commands: Sequence[Sequence[str]], kind: str) -> tuple[bool, str]:
    """Load the service, retrying launchd's transient EIO right after bootout."""
    loaded, detail = _load_or_unload(commands, dry_run=False)
    if loaded or kind != 'launchd':
        return loaded, detail
    for delay in (0.25, 0.5, 1.0):
        if 'input/output error' not in detail.lower():
            break
        time.sleep(delay)
        loaded, detail = _load_or_unload(commands, dry_run=False)
        if loaded:
            break
    return loaded, detail


def _is_ours(path: Path, label: str) -> bool:
    try:
        content = path.read_bytes()
    except OSError:
        return False
    return label.encode('utf-8') in content or b'seamem' in content.lower()


def _remove_target(path: Path, kind: str, label: str, *, dry_run: bool) -> dict[str, Any]:
    if kind == 'schtasks':
        return _remove_task(str(label or path), dry_run=dry_run)
    commands = _commands(kind, path, load=False)
    if not path.exists() and not path.is_symlink():
        return {'path': str(path), 'action': 'absent', 'commands': [], 'removed': False}
    if not _is_ours(path, label):
        return {'path': str(path), 'action': 'left-untouched', 'commands': [], 'removed': False}
    if not dry_run:
        _load_or_unload(commands, dry_run=False)
        path.unlink()
        logger.info('removed watch service %s', path)
    return {'path': str(path), 'action': 'removed-service', 'commands': commands,
            'removed': not dry_run}


def _coerce(config: Config | str | Path, harness: str) -> Config:
    if isinstance(config, Config):
        return config
    from . import config as config_module
    return config_module.load(str(config), harness)


def uninstall_service(config: Config | str | Path, plugin_root: str | Path | None = None, *,
                      harness: str = 'codex', dry_run: bool = False) -> dict[str, Any]:
    """Stop and remove this project's watch service, and drop its ledger item."""
    cfg = _coerce(config, harness)
    system = _system()
    if system not in SUPPORTED:
        return {'platform': system, 'supported': False, 'applied': False,
                'dry_run': bool(dry_run), 'path': None, 'detail': UNSUPPORTED_DETAIL}
    if system == 'windows':
        name = task_name(cfg, harness)
        result = _remove_task(name, dry_run=dry_run)
        if not dry_run:
            _drop_items(Path(name))
        return {'platform': system, 'supported': True, 'harness': harness,
                'dry_run': bool(dry_run), 'applied': bool(result['removed']),
                **result, 'name': name}
    kind = 'launchd' if system == 'darwin' else 'systemd'
    path = service_path(cfg, harness, system=system)
    result = _remove_target(path, kind, _label(cfg, harness), dry_run=dry_run)
    if not dry_run:
        _drop_items(path)
    return {'platform': system, 'supported': True, 'harness': harness,
            'dry_run': bool(dry_run), 'applied': bool(result['removed']), **result}


def uninstall_recorded(harness: str = 'all', *, dry_run: bool = False) -> dict[str, Any]:
    """Remove every service item in ``install-state.json`` (CLI uninstall path)."""
    target = lifecycle.normalize(harness)
    ledger = lifecycle.load()
    items = [item for item in ledger.items
             if item.mode == 'service' and (target is None or item.harness == target)]
    actions = []
    for item in items:
        kind = (item.marker or {}).get('kind') or (
            'launchd' if str(item.path).endswith('.plist')
            else 'schtasks' if str(item.path).startswith(f'{TASK_PREFIX}-')
            else 'systemd')
        label = (item.marker or {}).get('label') or Path(item.path).stem
        actions.append(_remove_target(Path(item.path), kind, label, dry_run=dry_run))
    if items and not dry_run:
        ledger.items = [item for item in ledger.items if item not in items]
        ledger.updated_at = lifecycle.now()
        lifecycle.save(ledger)
    return {'target': target or 'all', 'dry_run': bool(dry_run), 'actions': actions,
            'removed': [row['path'] for row in actions if row['action'] == 'removed-service']}


def _drop_items(path: Path) -> None:
    ledger = lifecycle.load()
    keep = [item for item in ledger.items if not (item.mode == 'service' and item.path == str(path))]
    if len(keep) == len(ledger.items):
        return
    ledger.items = keep
    ledger.updated_at = lifecycle.now()
    lifecycle.save(ledger)
