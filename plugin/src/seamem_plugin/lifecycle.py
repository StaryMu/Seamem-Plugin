"""Install ledger, managed-item planning and uninstall for the SeaMem plugin.

``install-state.json`` (under ``$SEAMEM_HOME`` or ``~/.seamem``) is the only
source of truth for what the installer owns; uninstall keeps every backup.
"""
from __future__ import annotations

from dataclasses import dataclass, field, fields as dataclass_fields
import json
import logging
import os
from pathlib import Path
import shutil
import time
from typing import Any, Iterable

from . import config
from .health_checks import check, find_engine, manifest_check  # noqa: F401  (re-exported)

logger = logging.getLogger(__name__)

STATE_FILE = 'install-state.json'
STATE_MARKER = config.STATE_MARKER
SCHEMA = 1
HARNESSES = ('claude-code', 'codex', 'deepseek', 'dsh')
ALIASES = {'claude': 'claude-code', 'claude-code': 'claude-code', 'codex': 'codex',
           'deepseek': 'deepseek', 'dsh': 'dsh'}
ABSENT = object()


def state_home() -> Path:
    override = os.environ.get('SEAMEM_HOME')
    return Path(override).expanduser().absolute() if override else Path.home() / '.seamem'


def state_path() -> Path:
    return state_home() / STATE_FILE


def now() -> str:
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())


def absolute(path: str | Path) -> str:
    return str(Path(os.path.abspath(Path(path).expanduser())))


def normalize(harness: str | None) -> str | None:
    if harness is None:
        return None
    key = str(harness).strip().lower().replace('_', '-')
    if key in ('all', '*'):
        return None
    if key not in ALIASES:
        raise ValueError(f'unknown harness {harness!r}; choose one of: {", ".join(HARNESSES)}, all')
    return ALIASES[key]


@dataclass
class Item:
    harness: str
    role: str
    path: str
    applied: bool = False
    backup: str | None = None
    version: str = ''
    timestamp: str = ''
    marker: dict[str, str] | None = None
    mode: str = 'file'  # file | block | key | symlink | dir
    key: str | None = None
    previous: Any = None
    had_previous: bool = False
    value: Any = None
    separator: str | None = None
    created: bool = True

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> 'Item':
        names = {row.name for row in dataclass_fields(cls)}
        return cls(**{name: value for name, value in raw.items() if name in names})

    def to_dict(self) -> dict[str, Any]:
        return {row.name: getattr(self, row.name) for row in dataclass_fields(self)}


@dataclass
class Ledger:
    """The persisted install state: schema marker plus managed items."""

    items: list[Item] = field(default_factory=list)
    version: str = ''
    updated_at: str = ''

    def upsert(self, item: Item) -> None:
        """Merge ``item`` into the ledger.

        Managed blocks are keyed by ``(harness, path, marker start)`` so two
        blocks in one shared file (for example DSH's MCP entry and Cordis
        plugin config) stay independently uninstallable.
        """
        for index, old in enumerate(self.items):
            if old.harness != item.harness or old.path != item.path:
                continue
            if old.mode == 'block' and item.mode == 'block':
                if (old.marker or {}).get('start') != (item.marker or {}).get('start'):
                    continue
            self.items[index] = _merge(old, item)
            return
        self.items.append(item)

    def select(self, harness: str | None) -> list[Item]:
        return [item for item in self.items if harness is None or item.harness == harness]


def _merge(old: Item, new: Item) -> Item:
    repeat = (old.mode == 'key' and new.mode == 'key' and old.key == new.key
              and new.had_previous and new.previous == old.value)
    return Item(harness=new.harness, role=new.role, path=new.path,
                applied=old.applied or new.applied,
                backup=old.backup if repeat else new.backup or old.backup,
                version=new.version, timestamp=new.timestamp, marker=new.marker or old.marker,
                mode='file' if old.mode == 'file' and new.mode == 'block' else new.mode,
                key=new.key or old.key,
                previous=old.previous if repeat else new.previous if new.had_previous else old.previous,
                had_previous=old.had_previous if repeat else new.had_previous or old.had_previous,
                value=new.value if new.value is not None else old.value,
                separator=new.separator if new.separator is not None else old.separator,
                created=old.created or new.created)


class StateError(RuntimeError):
    """``install-state.json`` exists but cannot be trusted."""



def load(path: Path | None = None) -> Ledger:
    """Read the ledger; a missing file is empty, a corrupt one raises."""
    target = path or state_path()
    if not target.exists():
        return Ledger()
    try:
        raw = json.loads(target.read_text(encoding='utf-8'))
    except (OSError, ValueError) as error:
        raise StateError(f'{target} is not valid JSON: {error}') from error
    if not isinstance(raw, dict) or not isinstance(raw.get('items', []), list):
        raise StateError(f'{target} has an unexpected shape')
    if raw.get('schema') != SCHEMA:
        raise StateError(f'{target} uses schema {raw.get("schema")!r}; this build expects {SCHEMA}')
    rows = [Item.from_dict(row) for row in raw.get('items', []) if isinstance(row, dict)]
    return Ledger(items=rows, version=str(raw.get('plugin_version', '')), updated_at=str(raw.get('updated_at', '')))


def save(ledger: Ledger, path: Path | None = None) -> Path:
    target = path or state_path()
    config.ensure_private_dir(target.parent)
    marker = target.parent / STATE_MARKER
    marker.touch(exist_ok=True)
    os.chmod(marker, 0o600)
    payload = {'schema': SCHEMA, 'updated_at': ledger.updated_at or now(),
               'plugin_version': ledger.version, 'items': [item.to_dict() for item in ledger.items]}
    temporary = target.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    os.chmod(temporary, 0o600)
    os.replace(temporary, target)
    return target


def record(items: Iterable[Item], *, plugin_version: str, path: Path | None = None) -> Ledger:
    ledger = load(path)
    for item in items:
        ledger.upsert(item)
    ledger.version, ledger.updated_at = plugin_version, now()
    save(ledger, path)
    return ledger


def backup_path(path: Path) -> Path:
    stamp = time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())
    candidate, counter = path.with_name(f'{path.name}.{stamp}.bak'), 1
    while candidate.exists():
        candidate = path.with_name(f'{path.name}.{stamp}.{counter}.bak')
        counter += 1
    return candidate


def replace_block(original: str, block: str, start: str, end: str) -> str:
    head, _, rest = original.partition(start)
    _, _, tail = rest.partition(end)
    return head + block + (tail[1:] if tail.startswith('\n') else tail)


class InstallPlan:
    """Record one install run: plan actions always, perform writes unless dry-run."""

    def __init__(self, harness: str, version: str, dry_run: bool) -> None:
        self.harness, self.version, self.dry_run = harness, version, bool(dry_run)
        self.actions: list[dict[str, Any]] = []
        self.items: list[Item] = []

    def action(self, path: str | Path, role: str, action: str, *,
               applied: bool = False, backup: str | Path | None = None) -> None:
        row: dict[str, Any] = {'path': absolute(path), 'role': role, 'action': action,
                               'applied': bool(applied)}
        if backup is not None:
            row['backup'] = absolute(backup)
        self.actions.append(row)

    def record(self, path: str | Path, role: str, *, applied: bool = False, mode: str = 'file',
               marker: dict[str, str] | None = None, backup: str | Path | None = None,
               created: bool = True, separator: str | None = None, key: str | None = None,
               previous: Any = ABSENT, had_previous: bool | None = None,
               value: Any = None) -> Item:
        present = (previous is not ABSENT) if had_previous is None else bool(had_previous)
        item = Item(harness=self.harness, role=role, path=absolute(path), applied=applied,
                    backup=absolute(backup) if backup else None, version=self.version,
                    timestamp=now(), marker=marker, mode=mode, key=key,
                    previous=None if previous is ABSENT else previous, had_previous=present,
                    value=value, separator=separator, created=created)
        self.items.append(item)
        return item

    def backup(self, path: Path, text: str, role: str) -> Path:
        target = backup_path(path)
        self.action(target, f'{role}-backup', 'backup', applied=True)
        if not self.dry_run:
            config.ensure_private_dir(target.parent)
            target.write_text(text, encoding='utf-8')
            os.chmod(target, 0o600)
        return target

    def write_text(self, path: str | Path, text: str, role: str, *, action: str | None = None,
                   applied: bool = False, **record: Any) -> Path:
        target = Path(absolute(path))
        self.action(target, role, action or ('overwrite' if target.exists() else 'create'), applied=applied)
        self.record(target, role, applied=applied, **record)
        if not self.dry_run:
            config.ensure_private_dir(target.parent)
            target.write_text(text, encoding='utf-8')
        logger.info('%s %s', 'planned' if self.dry_run else 'wrote', target)
        return target

    def write_block(self, path: str | Path, block: str, start: str, end: str,
                    trailer: str, role: str, *, applied: bool = False) -> Path:
        """Create, update, or safely sidecar a managed block in a shared file."""
        target, block = Path(absolute(path)), block.rstrip('\n') + '\n'
        marker = {'start': start, 'end': end}
        if not target.exists():
            return self.write_text(target, block + trailer, role, action='create', applied=applied)
        original = target.read_text(encoding='utf-8')
        if start in original and end in original:
            updated = replace_block(original, block, start, end)
            if updated == original:
                self.action(target, role, 'unchanged', applied=applied)
                self.record(target, role, applied=applied, mode='block', marker=marker, created=False)
                return target
            backup = self.backup(target, original, role)
            return self.write_text(target, updated, role, action='replace-block', applied=applied,
                                   mode='block', marker=marker, backup=backup, created=False)
        if start in original or end in original:
            self.action(target, role, 'skip-incomplete-marker')
            return target
        self.action(target, role, 'left-untouched')
        return self.write_text(target.with_name(f'{target.stem}.seamem{target.suffix}'), block,
                               f'{role}-sidecar', action='create-sidecar')


def _remove_block(item: Item, dry_run: bool) -> tuple[str, str | None]:
    path = Path(item.path)
    if not path.is_file():
        return 'absent', None
    start, end = (item.marker or {}).get('start', ''), (item.marker or {}).get('end', '')
    original = path.read_text(encoding='utf-8')
    index = original.find(start) if start else -1
    stop = original.find(end, index) if index >= 0 and end else -1
    if index < 0 or stop < 0:
        return 'marker-missing', None
    stop += len(end)
    if original[stop:stop + 1] == '\n':
        stop += 1
    head = original[:index]
    if item.separator and head.endswith(item.separator):
        head = head[:-len(item.separator)]
    rest = head + original[stop:]
    backup = None
    if not dry_run:
        backup = backup_path(path)
        config.ensure_private_dir(backup.parent)
        backup.write_text(original, encoding='utf-8')
        os.chmod(backup, 0o600)
    kept_backup = str(backup) if backup else None
    if not rest.strip() and item.created:
        if not dry_run:
            path.unlink()
        return 'removed-file', kept_backup
    if not dry_run:
        path.write_text(rest, encoding='utf-8')
    return 'removed-block', kept_backup


def _backup_text(item: Item) -> str | None:
    try:
        return Path(item.backup).read_text(encoding='utf-8') if item.backup else None
    except OSError:
        return None


def _remove_key(item: Item, dry_run: bool) -> str:
    path = Path(item.path)
    if not path.is_file():
        return 'absent'
    try:
        original = path.read_text(encoding='utf-8')
        data = json.loads(original)
    except (OSError, ValueError):
        return 'unreadable'
    if not isinstance(data, dict) or not item.key:
        return 'unreadable'
    if item.key not in data:
        return 'key-missing'
    if item.value is not None and data[item.key] != item.value:
        return 'key-changed'
    if not dry_run:
        path.write_text(config.rebuild_json(data, original, _backup_text(item), item.key,
                                            item.previous, item.had_previous), encoding='utf-8')
    return 'restored-key' if item.had_previous else 'removed-key'


def _remove(item: Item, dry_run: bool) -> dict[str, Any]:
    path = Path(item.path)
    uninstall_backup = None
    if item.mode == 'key':
        action = _remove_key(item, dry_run)
    elif item.mode == 'block':
        action, uninstall_backup = _remove_block(item, dry_run)
    elif item.mode == 'symlink':
        action = ('absent' if not path.exists() and not path.is_symlink()
                  else 'left-untouched' if not path.is_symlink() else 'removed-symlink')
        if action == 'removed-symlink' and not dry_run:
            path.unlink()
    elif item.mode == 'dir' or (path.exists() and path.is_dir() and not path.is_symlink()):
        action = 'absent' if not path.exists() else 'removed-dir'
        if action == 'removed-dir' and not dry_run:
            shutil.rmtree(path)
    elif path.exists() or path.is_symlink():
        action = 'removed-file'
        if not dry_run:
            path.unlink()
    else:
        action = 'absent'
    row: dict[str, Any] = {'harness': item.harness, 'role': item.role, 'path': item.path, 'action': action}
    if item.backup:
        row['backup'] = item.backup
    if uninstall_backup:
        row['uninstall_backup'] = uninstall_backup
    return row


def uninstall(harness: str | None = None, *, dry_run: bool = False,
              purge_state: bool = False, path: Path | None = None) -> dict[str, Any]:
    """Remove only recorded items (optionally one harness) and report backups."""
    target = normalize(harness)
    purge_home = config.safe_purge_target(state_home()) if purge_state else None
    ledger = load(path)
    selected = ledger.select(target)
    actions = [_remove(item, dry_run) for item in selected]
    backups = sorted({item.backup for item in selected if item.backup}
                     | {row.get('uninstall_backup') for row in actions
                        if row.get('uninstall_backup')})
    cleaned = ('removed-file', 'removed-block', 'removed-key', 'restored-key',
               'removed-symlink', 'removed-dir')
    removed = [row['path'] for row in actions if row['action'] in cleaned]
    notes = [f'backup left in place: {backup}' for backup in backups]
    notes.extend(f'{row["path"]}: {row["action"]}' for row in actions if row['action'] in ('marker-missing', 'key-changed', 'left-untouched'))
    remaining = [item for item in ledger.items if item not in selected]
    purged = False
    if purge_home is not None:
        home = purge_home
        if dry_run:
            actions.append({'harness': target or 'all', 'role': 'state-home',
                            'path': str(home), 'action': 'remove-tree'})
        elif home.is_symlink():
            home.unlink()
            purged = True
        else:
            shutil.rmtree(home, ignore_errors=True)
            purged = True
    elif not dry_run and (selected or (path or state_path()).exists()):
        ledger.items = remaining
        ledger.updated_at = now()
        save(ledger, path)
    logger.info('uninstalled %s: %d removed, %d backup(s) retained', target or 'all', len(removed), len(backups))
    return {'target': target or 'all', 'dry_run': dry_run, 'purged': purged,
            'state_file': str(path or state_path()), 'actions': actions, 'removed': removed,
            'backups': backups, 'notes': notes,
            'remaining': [{'harness': item.harness, 'path': item.path} for item in remaining]}


def plugin_version(root: Path) -> str:
    """Version from ``.claude-plugin/plugin.json``; never raises."""
    try:
        raw = json.loads((root / '.claude-plugin' / 'plugin.json').read_text(encoding='utf-8'))
        return str(raw.get('version', '0.0.0'))
    except (OSError, ValueError):
        return '0.0.0'
