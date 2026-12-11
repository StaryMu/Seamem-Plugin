"""Pure helpers for the DeepSeek-harness direction.

The official DeepSeek coding harness is not installed on this machine;
``~/.deepseek`` and ``~/.codewhale`` are residue and this module never reads or
writes them.  The adapter therefore rides harness-agnostic surfaces: the
OpenAI-compatible proxy in :mod:`seamem_plugin.proxy` plus the message helpers
below.

Everything here is pure: no network, no file writes, standard library only.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import copy
import hashlib
import logging
import os
from pathlib import Path
import shlex
import time
from typing import Any

from . import platform_commands
from . import format as renderer
from .model import RecallPacket, Record
from .redact import redact

logger = logging.getLogger(__name__)

HARNESS = 'deepseek'
SESSION_PREFIX = 'deepseek-proxy:'
MAX_TURN_CHARS = 20_000
DEFAULT_UPSTREAM = 'https://api.deepseek.com/v1/chat/completions'
PROXY_HOST = '127.0.0.1'
PROXY_PORT = 8765
PROXY_BASE_URL = f'http://{PROXY_HOST}:{PROXY_PORT}/v1'
FORBIDDEN_NAMES = ('.deepseek', '.codewhale')
ROLES = ('user', 'assistant')


# --- message injection -------------------------------------------------------

def message_text(message: Mapping[str, Any]) -> str:
    """Plain text of one chat message, ignoring non-text parts."""
    content = message.get('content')
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        pieces: list[str] = []
        for part in content:
            if isinstance(part, str):
                pieces.append(part)
            elif isinstance(part, Mapping) and part.get('type') == 'text':
                text = part.get('text')
                if isinstance(text, str):
                    pieces.append(text)
        return '\n'.join(pieces)
    return ''


def last_user_text(messages: Sequence[Any]) -> str:
    """Text of the newest ``role: user`` message, or ``''`` when absent."""
    for message in reversed(messages or ()):
        if isinstance(message, Mapping) and message.get('role') == 'user':
            return message_text(message)
    return ''


def _cap_block(block: str, budget_chars: int) -> str:
    """Trim a rendered memory block to ``budget_chars`` without losing the close tag."""
    block = block.strip('\n')
    if not block or budget_chars <= 0:
        return ''
    if len(block) <= budget_chars:
        return block
    close = '\n' + renderer.WRAPPER_CLOSE
    if not block.endswith(renderer.WRAPPER_CLOSE):
        return block[:budget_chars]
    room = budget_chars - len(close)
    if room <= len(renderer.WRAPPER_OPEN):
        return ''
    head = block[:room]
    if '\n' in head:
        head = head.rsplit('\n', 1)[0]
    candidate = f'{head}{close}'
    return candidate if len(candidate) <= budget_chars and head else block[:budget_chars]


def _render_block(packet: RecallPacket | str | None, budget_chars: int) -> str:
    """Render a packet (or accept an already rendered block) and cap it."""
    if packet is None:
        return ''
    if isinstance(packet, str):
        block = packet
    else:
        if getattr(packet, 'empty', False):
            return ''
        block = renderer.render(packet)
    return _cap_block(block, budget_chars)


def _last_user_index(messages: Sequence[Any]) -> int | None:
    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]
        if isinstance(message, Mapping) and message.get('role') == 'user':
            return index
    return None


def inject(messages: Sequence[Any], packet: RecallPacket | str | None, *,
           budget_chars: int = 6000) -> list[dict[str, Any]]:
    """Return a deep copy of ``messages`` with one memory block injected.

    The block is appended to the text content of the last user message.  Both
    a string ``content`` and a list of ``{"type": "text", ...}`` parts are
    supported; list content gains one trailing text part.  The input list is
    never mutated.  With an empty/None packet the copy is returned untouched.
    """
    if not isinstance(messages, (list, tuple)):
        raise TypeError('messages must be a sequence of message mappings')
    result: list[dict[str, Any]] = copy.deepcopy(list(messages))
    block = _render_block(packet, budget_chars)
    if not block:
        return result
    index = _last_user_index(result)
    if index is None:
        result.append({'role': 'user', 'content': block})
        return result
    message = result[index]
    if not isinstance(message, dict):
        return result
    content = message.get('content')
    if isinstance(content, str):
        separator = '\n\n' if content.strip() else ''
        message['content'] = f'{content}{separator}{block}'
    elif isinstance(content, list):
        content.append({'type': 'text', 'text': block})
    elif content is None:
        message['content'] = block
    else:
        logger.warning('inject: unsupported content type %s; message left unchanged',
                       type(content).__name__)
    return result


# --- turn collection ---------------------------------------------------------

def _utc_now() -> str:
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())


def _record(session_id: str, seq: int, kind: str, raw_text: str, ts: str) -> Record | None:
    """Redacted, truncated record; ``None`` when nothing would remain."""
    text, changed = redact(raw_text)
    text = text[:MAX_TURN_CHARS]
    if not text.strip():
        return None
    digest = hashlib.sha256(f'{kind}\x00{text}'.encode('utf-8')).hexdigest()[:16]
    return Record(harness=HARNESS, session_id=session_id, entry_id=f'{kind}-{digest}',
                  seq=seq, kind=kind, speaker=kind, ts=ts, cwd='', text=text,
                  files=(), redacted=changed)


def _first_user_text(messages: Sequence[Any]) -> str:
    for message in messages:
        if isinstance(message, Mapping) and message.get('role') == 'user':
            text = message_text(message)
            if text:
                return text
    return ''


def collect_turn(request_body: Mapping[str, Any] | None,
                 response_body: Mapping[str, Any] | None) -> list[Record]:
    """Turn one (request, response) pair into redacted records for ingest.

    The synthetic session id is ``deepseek-proxy:<sha256(first user message)[:12]>``
    so every turn of one conversation lands under the same session.  Empty
    text is skipped; each record is capped at :data:`MAX_TURN_CHARS`.
    """
    request = request_body if isinstance(request_body, Mapping) else {}
    response = response_body if isinstance(response_body, Mapping) else {}
    messages = request.get('messages')
    if not isinstance(messages, list):
        messages = []
    first_user = _first_user_text(messages)
    if not first_user:
        return []
    session_id = SESSION_PREFIX + hashlib.sha256(first_user.encode('utf-8')).hexdigest()[:12]
    ts = _utc_now()
    records: list[Record] = []
    seq = 0
    for message in messages:
        if not isinstance(message, Mapping) or message.get('role') not in ROLES:
            continue
        record = _record(session_id, seq, str(message.get('role')), message_text(message), ts)
        if record is not None:
            records.append(record)
            seq += 1
    choices = response.get('choices')
    for choice in choices if isinstance(choices, list) else ():
        if not isinstance(choice, Mapping):
            continue
        message = choice.get('message')
        if not isinstance(message, Mapping):
            continue
        role = message.get('role') if message.get('role') in ROLES else 'assistant'
        record = _record(session_id, seq, str(role), message_text(message), ts)
        if record is not None:
            records.append(record)
            seq += 1
    return records


# --- install plan ------------------------------------------------------------

def _state_home() -> Path:
    override = os.environ.get('SEAMEM_HOME')
    return Path(override).expanduser() if override else Path.home() / '.seamem'


def _forbidden_root(path: Path) -> Path | None:
    """Return the residue root containing ``path``, when there is one."""
    resolved = Path(os.path.abspath(path.expanduser()))
    for name in FORBIDDEN_NAMES:
        forbidden = Path(os.path.abspath(Path.home() / name))
        if resolved == forbidden or forbidden in resolved.parents:
            return forbidden
    return None


def install_plan(plugin_root: str | Path, *, config_path: str | Path | None = None,
                 upstream: str | None = None) -> dict[str, Any]:
    """Describe a DeepSeek install without performing any write.

    The plan names the sandbox JSON, the exact ``base_url`` a harness should
    set, the proxy command, and -- only when ``config_path`` is given -- the
    single key an apply step would write.  ``~/.deepseek`` and ``~/.codewhale``
    are rejected outright and never touched.
    """
    root = Path(plugin_root).expanduser().absolute()
    target_upstream = str(upstream or DEFAULT_UPSTREAM)
    run_path = platform_commands.launcher_path(root)
    command = [str(run_path), 'proxy', '--upstream', target_upstream,
               '--port', str(PROXY_PORT)]
    sandbox_path = _state_home() / 'sandbox' / HARNESS / 'deepseek.json'
    payload = {
        'harness': HARNESS,
        'generated_by': 'seamem-plugin install deepseek',
        'base_url': PROXY_BASE_URL,
        'upstream': target_upstream,
        'proxy': {'host': PROXY_HOST, 'port': PROXY_PORT, 'command': command},
    }
    notes = [
        'The harness base_url points at the local proxy; the proxy forwards to '
        'upstream (a full chat-completions endpoint).',
        'Sandbox JSON and instructions only; rerun with --apply --config PATH '
        'to write the single base_url key.',
        'No ~/.deepseek or ~/.codewhale file is read or written by this adapter.',
    ]
    if not run_path.is_file():
        notes.append(f'warning: {run_path} is missing from the plugin root')
    plan: dict[str, Any] = {
        'harness': HARNESS,
        'dry_run': True,
        'writes_performed': False,
        'plugin_root': str(root),
        'upstream': target_upstream,
        'base_url': PROXY_BASE_URL,
        'proxy_command': command,
        'proxy_command_shell': shlex.join(command),
        'sandbox': {'path': str(sandbox_path), 'payload': payload},
        'planned_writes': [{'path': str(sandbox_path), 'role': 'sandbox-json'}],
        'config_write': None,
        'notes': notes,
    }
    if config_path is not None:
        path = Path(config_path).expanduser()
        forbidden = _forbidden_root(path)
        if forbidden is not None:
            raise ValueError(f'refusing to plan writes inside {forbidden}: {path}')
        write = {
            'path': str(path),
            'format': 'toml' if path.suffix.lower() == '.toml' else 'json',
            'key': 'base_url',
            'value': PROXY_BASE_URL,
            'backup': True,
        }
        plan['config_write'] = write
        plan['planned_writes'].append({'path': str(path), 'role': 'config-key'})
    return plan
