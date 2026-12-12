"""Per-project configuration, state locations and hook policy.

State lives under ``~/.seamem`` so a plugin upgrade never touches it. The
SeaMem engine's ``transport.within`` keeps its own ledger inside the engine
bundle; this package never writes there.

Hooks resolve configuration with :func:`find`, which never creates a directory
or file; explicit CLI commands use :func:`load`, which creates the state tree.
This is what keeps the plugin inert until a project opts in.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields, replace
import hashlib
import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Any, Mapping

APP_DIR_NAME = '.seamem'
STATE_MARKER = '.seamem-state'
SETTINGS_FILE = 'settings.json'
_HARNESS_DIRS = ('.claude', '.codex', '.deepseek', '.codewhale')
HOOK_EVENTS = ('session-start', 'user-prompt-submit', 'stop', 'pre-compact')
HOOK_PROFILES = ('off', 'minimal', 'standard', 'full')
MODES = ('paper', 'fast', 'off')
PROFILE_EVENTS: dict[str, frozenset[str]] = {
    'off': frozenset(),
    'minimal': frozenset({'stop', 'user-prompt-submit'}),
    'standard': frozenset({'stop', 'pre-compact', 'session-start'}),
    'full': frozenset(HOOK_EVENTS),
}
COEXISTING_PLUGIN = 'claude-mem@thedotmack'
logger = logging.getLogger(__name__)
_EVENT_KEYS = {
    'sessionstart': 'session-start',
    'userpromptsubmit': 'user-prompt-submit',
    'stop': 'stop',
    'precompact': 'pre-compact',
}


def _home() -> Path:
    override = os.environ.get('SEAMEM_HOME')
    return Path(override).expanduser() if override else Path.home() / APP_DIR_NAME


def _project(root: str | Path | None = None) -> Path:
    """Resolve the project root from an argument, ``SEAMEM_PROJECT`` or cwd."""
    candidate = root or os.environ.get('SEAMEM_PROJECT') or os.getcwd()
    return Path(candidate).expanduser().resolve()


def project_id(root: str | Path) -> str:
    """Stable, path-independent id for a project root."""
    resolved = str(Path(root).expanduser().resolve())
    return hashlib.sha256(resolved.encode('utf-8')).hexdigest()[:16]


@dataclass(frozen=True)
class Config:
    project_root: str
    state_dir: str
    harness: str = 'claude-code'
    budget_prompt: int = 6000
    budget_session: int = 2000
    max_items: int = 8
    max_scan: int = 20000
    min_prompt_chars: int = 6
    retention_days: int = 0
    redact: bool = True
    ingest_on_stop: bool = True
    enabled: bool = False
    hook_profile: str = 'minimal'
    mode: str = 'fast'

    @property
    def db_path(self) -> Path:
        return Path(self.state_dir) / 'index.sqlite'

    @property
    def remember_path(self) -> Path:
        return Path(self.state_dir) / 'remember.jsonl'

    @property
    def log_dir(self) -> Path:
        return Path(self.state_dir) / 'logs'

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


def state_dir_for(root: str | Path) -> Path:
    return _home() / 'projects' / project_id(root)


def first_table_index(text: str) -> int:
    """Offset of the first TOML table header line, or ``-1``."""
    match = re.search(r'(?m)^[ \t]*\[', text)
    return match.start() if match else -1


def insert_toplevel_block(text: str, block: str) -> tuple[str, str]:
    """Insert ``block`` before the first table so its keys stay top-level."""
    index = first_table_index(text)
    if index < 0:
        separator = '' if not text or text.endswith('\n') else '\n'
        return text + separator + block, separator
    head, tail = text[:index], text[index:]
    separator = '' if not head or head.endswith('\n') else '\n'
    return head + separator + block + tail, separator


def strip_block(text: str, start: str, end: str) -> str:
    """Remove one managed block, restoring a single appended separator."""
    index = text.find(start)
    stop = text.find(end, index) if index >= 0 else -1
    if index < 0 or stop < 0:
        return text
    stop += len(end)
    if text[stop:stop + 1] == '\n':
        stop += 1
    head = text[:index]
    if head.endswith('\n\n'):
        head = head[:-1]
    return head + text[stop:]


def safe_purge_target(path: str | Path) -> Path:
    """Validate a state home before ``--purge-state`` removes it."""
    raw = Path(os.path.abspath(Path(path).expanduser()))
    resolved = Path(os.path.realpath(raw))
    home = Path(os.path.abspath(Path.home()))
    homes = (home, Path(os.path.realpath(home)))
    if any(item == Path(item.anchor) or item in homes for item in (raw, resolved)):
        raise ValueError(f'refusing to purge {raw}')
    for name in _HARNESS_DIRS:
        root = Path(os.path.abspath(home / name))
        roots = (root, Path(os.path.realpath(root)))
        if any(item == r or r in item.parents for item in (raw, resolved) for r in roots):
            raise ValueError(f'refusing to purge harness config directory {root}')
    marked = (raw / STATE_MARKER).is_file() or (resolved / STATE_MARKER).is_file()
    if raw.name != APP_DIR_NAME and not marked:
        raise ValueError(f'refusing to purge {raw}: not a SeaMem state home (no {STATE_MARKER})')
    return raw


def ensure_private_dir(path: str | Path) -> Path:
    """Create ``path`` and any missing parents with ``0700`` permissions."""
    target = Path(path)
    missing: list[Path] = []
    probe = target
    while not probe.exists() and probe != probe.parent:
        missing.append(probe)
        probe = probe.parent
    target.mkdir(parents=True, exist_ok=True)
    for directory in [target, *missing]:
        try:
            os.chmod(directory, 0o700)
        except OSError:
            pass
    return target


def settings_path() -> Path:
    """Global settings file (``$SEAMEM_HOME/settings.json``)."""
    return _home() / SETTINGS_FILE


def read_settings() -> dict[str, Any]:
    """Read global settings; a missing or invalid file is an empty mapping."""
    try:
        raw = json.loads(settings_path().read_text(encoding='utf-8'))
    except (OSError, ValueError, TypeError):
        return {}
    return raw if isinstance(raw, Mapping) else {}


def default_mode() -> str:
    """Global default retrieval mode for new projects."""
    value = read_settings().get('default_mode', 'fast')
    return value if value in MODES else 'fast'


def auto_enable_new_projects() -> bool:
    """Whether a first hook/MCP touch opts a new project in automatically."""
    return read_settings().get('auto_enable_new_projects') is True


def set_auto_enable(enabled: bool) -> dict[str, Any]:
    """Persist the global auto-enable switch and return the new settings."""
    directory = settings_path().parent
    ensure_private_dir(directory)
    values = read_settings()
    values['auto_enable_new_projects'] = bool(enabled)
    write_atomic(settings_path(), json.dumps(values, indent=2, ensure_ascii=False) + '\n')
    return values


def legacy_project_roots() -> list[str]:
    """Project roots captured at install time as ``old`` projects."""
    values = read_settings().get('legacy_projects')
    if not isinstance(values, list):
        return []
    return [value for value in values if isinstance(value, str) and value.strip()]


def project_is_legacy(root: str | Path) -> bool:
    """Whether this project existed when the global defaults were captured.

    If a session cwd was a subdirectory, the project root also counts as old.
    """
    try:
        target = Path(root).expanduser().resolve()
    except OSError:
        return False
    for value in legacy_project_roots():
        try:
            base = Path(value).expanduser().resolve()
        except OSError:
            continue
        # A recorded cwd may be a subdirectory of the project root. Only treat
        # the target as old when it is that ancestor (or equal), not when the
        # baseline is a broad parent such as the user's home directory.
        if target == base or target in base.parents:
            return True
    return False


def ensure_global_defaults(legacy_roots: list[str] | None = None) -> None:
    """Create or upgrade global settings without overriding an explicit off.

    A fresh install gets ``auto_enable_new_projects=true`` and, when provided,
    the install-time legacy roots. An existing file keeps its switch; if it has
    no baseline yet, the supplied roots are added once.
    """
    path = settings_path()
    values = read_settings()
    if not path.exists():
        values = {'auto_enable_new_projects': True}
    if legacy_roots is not None and 'legacy_projects' not in values:
        values['legacy_projects'] = sorted({str(Path(root).expanduser().resolve())
                                            for root in legacy_roots if str(root).strip()})
    if not path.exists() or values != read_settings():
        ensure_private_dir(path.parent)
        write_atomic(path, json.dumps(values, indent=2, ensure_ascii=False) + '\n')


def find_or_enable(root: str | Path | None = None,
                   harness: str | None = None) -> Config | None:
    """Return a project config, creating an enabled one when the switch is on.

    The switch only applies to new projects: a root in the install-time
    ``legacy_projects`` baseline stays untouched until explicitly enabled.
    Hooks and MCP read paths use this instead of :func:`find`; with no switch
    they stay inert and create nothing. With it on, a new project is opted in
    at the default ``minimal`` profile, exactly like a fresh ``install``.
    """
    existing = find(root)
    if existing is not None:
        return existing
    if not auto_enable_new_projects() or project_is_legacy(_project(root)):
        return None
    loaded = load(root, harness or os.environ.get('SEAMEM_HARNESS') or 'claude-code')
    if loaded.enabled:
        return loaded
    mode = default_mode()
    return update(loaded, enabled=mode != 'off', mode=mode)


def find(root: str | Path | None = None) -> Config | None:
    """Read a project's config without creating any directory or file.

    Returns ``None`` when the project has never been set up (or when the file
    is unreadable), which is the signal for hooks to stay inert.
    """
    project = _project(root)
    directory = state_dir_for(project)
    try:
        raw = json.loads((directory / 'config.json').read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None
    if not isinstance(raw, Mapping):
        return None
    try:
        return _from_raw(raw, directory, project)
    except (TypeError, ValueError):
        return None


def load(root: str | Path | None = None, harness: str | None = None) -> Config:
    """Load a project's config, creating it on first use.

    A corrupt or non-object file is moved aside and replaced with a fresh
    default instead of failing: install must never die after live writes just
    because ``config.json`` was damaged.
    """
    project = _project(root)
    directory = state_dir_for(project)
    ensure_private_dir(directory)
    path = directory / 'config.json'
    if path.exists():
        config = _read_stored(path, directory, project, harness)
    else:
        config = Config(project_root=str(project), state_dir=str(directory),
                        harness=harness or 'claude-code')
        write_atomic(path, json.dumps(config.to_json(), indent=2, ensure_ascii=False) + '\n')
    ensure_private_dir(directory / 'logs')
    return config


def _read_stored(path: Path, directory: Path, project: Path,
                 harness: str | None) -> Config:
    """Read one stored config, quarantining a damaged file and starting fresh."""
    try:
        raw = json.loads(path.read_text(encoding='utf-8'))
        if not isinstance(raw, Mapping):
            raise ValueError(f'expected a JSON object, got {type(raw).__name__}')
        return _from_raw(raw, directory, project, harness)
    except (AttributeError, TypeError, ValueError) as error:
        logger.warning('config %s is unreadable (%s); moving it aside and recreating',
                       path, error)
        _quarantine(path)
        config = Config(project_root=str(project), state_dir=str(directory),
                        harness=harness or 'claude-code')
        write_atomic(path, json.dumps(config.to_json(), indent=2, ensure_ascii=False) + '\n')
        return config


def _quarantine(path: Path) -> Path:
    """Move a corrupt config aside; a second failure in the same second gets a suffix."""
    stamp = time.strftime('%Y%m%dT%H%M%S', time.gmtime())
    target = path.with_name(f'{path.name}.corrupt-{stamp}')
    counter = 1
    while target.exists():
        target = path.with_name(f'{path.name}.corrupt-{stamp}-{counter}')
        counter += 1
    try:
        os.replace(path, target)
    except OSError:
        pass
    return target


def _from_raw(raw: Mapping[str, Any], directory: Path, project: Path,
              harness: str | None = None) -> Config:
    """Build a Config from stored JSON, ignoring keys this version lacks."""
    known = {field.name for field in fields(Config)}
    values = {key: value for key, value in raw.items() if key in known}
    values.setdefault('project_root', str(project))
    values.setdefault('state_dir', str(directory))
    config = Config(**values)
    if config.mode not in MODES:
        config = replace(config, mode='fast')
    if config.mode == 'off':
        config = replace(config, enabled=False)
    if harness and harness != config.harness:
        config = replace(config, harness=harness)
    return config


def json_indent(text: str) -> int:
    """Leading-space width of a formatted JSON document (2 when unknown)."""
    return next((len(line) - len(line.lstrip(' ')) for line in text.splitlines()
                 if line.startswith(' ') and line.strip()), 2)


def rebuild_json(data: Mapping[str, Any], original: str, backup: str | None, key: str,
                previous: Any, had_previous: bool) -> str:
    """Undo one managed JSON key, preferring the byte-exact backup text."""
    restored = dict(data)
    if had_previous:
        restored[key] = previous
    else:
        restored.pop(key, None)
    if backup is not None:
        try:
            if json.loads(backup) == restored:
                return backup
        except ValueError:
            pass
    return json.dumps(restored, indent=json_indent(original), ensure_ascii=False) + '\n'


def write_atomic(path: str | Path, text: str) -> None:
    """Write a file so a crash never leaves a half-written artifact."""
    target = Path(path)
    ensure_private_dir(target.parent)
    temporary = target.with_suffix(target.suffix + '.tmp')
    with temporary.open('w', encoding='utf-8') as stream:
        stream.write(text)
        stream.flush()
        os.fsync(stream.fileno())
    os.chmod(temporary, 0o600)
    os.replace(temporary, target)


def update(config: Config, **values: Any) -> Config:
    """Return a new config with the given overrides, persisting it.

    ``mode='off'`` is a hard invariant: it always persists ``enabled=False``,
    even when the caller asked for ``enabled=True``.
    """
    if 'mode' in values and values['mode'] not in MODES:
        raise ValueError(f'unknown mode {values["mode"]!r}; choose paper, fast or off')
    if values.get('mode', config.mode) == 'off':
        values['enabled'] = False
    updated = replace(config, **values)
    write_atomic(Path(config.state_dir) / 'config.json',
                 json.dumps(updated.to_json(), indent=2, ensure_ascii=False) + '\n')
    return updated


def from_mapping(raw: Mapping[str, Any]) -> Config:
    return Config(**dict(raw))


# --- hook policy -----------------------------------------------------------

def profile_for(config: Config) -> str:
    """Effective hook profile: ``SEAMEM_HOOK_PROFILE`` first, config second."""
    for candidate in (os.environ.get('SEAMEM_HOOK_PROFILE'), config.hook_profile):
        value = (candidate or '').strip().lower()
        if value in PROFILE_EVENTS:
            return value
    return 'standard'


def disabled_hooks() -> frozenset[str]:
    """Event names listed in ``SEAMEM_DISABLED_HOOKS`` (comma separated)."""
    raw = os.environ.get('SEAMEM_DISABLED_HOOKS', '')
    names = {_event_name(part) for part in raw.split(',')}
    return frozenset(name for name in names if name)


def _event_name(value: str) -> str:
    """Accept ``session-start``, ``SessionStart`` or ``session_start``."""
    key = ''.join(character for character in value.lower() if character.isalnum())
    return _EVENT_KEYS.get(key, '')


def events_for(config: Config) -> frozenset[str]:
    """Events allowed by the effective profile after the disable list."""
    return PROFILE_EVENTS[profile_for(config)] - disabled_hooks()


def claude_mem_enabled(root: str | Path | None = None) -> bool:
    """True when ``claude-mem@thedotmack`` is installed for the user/project."""
    path = Path.home() / '.claude' / 'plugins' / 'installed_plugins.json'
    try:
        raw = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return False
    plugins = raw.get('plugins') if isinstance(raw, Mapping) else None
    entries = plugins.get(COEXISTING_PLUGIN) if isinstance(plugins, Mapping) else None
    if isinstance(entries, Mapping):
        entries = [entries]
    if not isinstance(entries, list):
        return False
    return any(_entry_applies(entry, root) for entry in entries)


def _entry_applies(entry: Any, root: str | Path | None) -> bool:
    """A user-scope entry applies everywhere; a project-scope one to its tree."""
    if not isinstance(entry, Mapping) or entry.get('enabled') is False:
        return False
    if str(entry.get('scope') or 'user') != 'project':
        return True
    recorded = entry.get('projectPath')
    if not isinstance(recorded, str) or not recorded.strip() or root is None:
        return True
    try:
        base = Path(recorded).expanduser().resolve()
        target = Path(root).expanduser().resolve()
    except OSError:
        return True
    return target == base or base in target.parents
