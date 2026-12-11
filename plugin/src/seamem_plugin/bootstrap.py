"""Create the optional engine virtualenv.

This is the one setup step allowed to touch the network. Hooks and the MCP
server never call it; they only check whether ``plugin_root/.venv`` exists.
"""
from __future__ import annotations

import logging
import os
from pathlib import Path
import shutil
import subprocess
from typing import Sequence

logger = logging.getLogger(__name__)

REQUIRED_MODULES = ('tiktoken', 'numpy', 'sklearn')
VERIFY_CODE = 'import tiktoken, numpy, sklearn'
TOKENIZER_CODE = "import tiktoken; tiktoken.get_encoding('o200k_base')"
_DEFAULT_TIMEOUT = 1800.0


def venv_dir(plugin_root: str | Path) -> Path:
    """The engine virtualenv directory inside a plugin checkout."""
    return Path(plugin_root).expanduser() / '.venv'


def venv_python(plugin_root: str | Path) -> Path:
    """The interpreter path inside that virtualenv (Windows-aware)."""
    base = venv_dir(plugin_root)
    if os.name == 'nt':
        return base / 'Scripts' / 'python.exe'
    return base / 'bin' / 'python'


def _run(command: Sequence[str], *, cwd: Path, timeout: float = _DEFAULT_TIMEOUT) -> tuple[int, str, str]:
    """Run a command and return ``(exit_code, stdout, stderr)`` without raising."""
    try:
        completed = subprocess.run(list(command), cwd=str(cwd), capture_output=True,
                                   text=True, timeout=timeout, check=False)
    except (OSError, subprocess.SubprocessError) as exc:
        return 127, '', str(exc)
    return completed.returncode, completed.stdout, completed.stderr


def _tail(text: str, limit: int = 600) -> str:
    """Collapse whitespace and keep the tail of a diagnostic string."""
    collapsed = ' '.join(text.split())
    return collapsed[-limit:] if len(collapsed) > limit else collapsed


def verify_interpreter(interpreter: str | Path, *, timeout: float = 120.0) -> tuple[bool, str]:
    """Check that a Python interpreter imports the engine's required modules.

    Args:
        interpreter: Path to a Python executable.
        timeout: Seconds allowed for the import probe.

    Returns:
        ``(ok, detail)``; ``detail`` carries the import error tail on failure.
    """
    code, _, err = _run([str(interpreter), '-c', VERIFY_CODE], cwd=Path.cwd(), timeout=timeout)
    if code == 0:
        return True, 'imports ok: ' + ', '.join(REQUIRED_MODULES)
    return False, f'import check failed (exit {code}): {_tail(err) or "no output"}'


def seed_tokenizer(plugin_root: str | Path, interpreter: str | Path,
                   *, timeout: float = 300.0) -> tuple[bool, str]:
    """Download (or load) the o200k tokenizer into the plugin-local cache.

    Builds run with this cache and never touch the network; this is the one
    explicit step allowed to fetch it. Re-running is a cache hit.
    """
    cache = Path(plugin_root).expanduser() / '.cache' / 'tiktoken'
    try:
        cache.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        return False, f'tokenizer cache not writable: {exc}'
    environment = {**os.environ, 'TIKTOKEN_CACHE_DIR': str(cache)}
    try:
        completed = subprocess.run([str(interpreter), '-c', TOKENIZER_CODE], env=environment,
                                   cwd=str(Path(plugin_root)), capture_output=True, text=True,
                                   timeout=timeout, check=False)
    except (OSError, subprocess.SubprocessError) as exc:
        return False, f'tokenizer seed failed: {exc}'
    if completed.returncode != 0:
        return False, f'tokenizer seed failed (exit {completed.returncode}): {_tail(completed.stderr)}'
    return True, f'tokenizer cached at {cache}'


def bootstrap(plugin_root: str | Path, *, python: str = 'uv') -> dict:
    """Create ``plugin_root/.venv`` (Python 3.12) and install requirements.txt.

    Args:
        plugin_root: Plugin checkout containing ``requirements.txt``.
        python: Runner used to create the venv and install packages (default ``uv``).

    Returns:
        ``{"python": <interpreter path>, "ok": bool, "detail": str}``. The
        function never raises for ordinary setup failures; ``ok`` is ``False``
        and ``detail`` explains what to fix.
    """
    root = Path(plugin_root).expanduser()
    interpreter = venv_python(root)
    result = {'python': str(interpreter), 'ok': False, 'detail': ''}
    if not root.is_dir():
        result['detail'] = f'plugin root not found: {root}'
        return result
    requirements = root / 'requirements.txt'
    if not requirements.is_file():
        result['detail'] = f'missing {requirements}'
        return result
    runner = shutil.which(python)
    if runner is None:
        result['detail'] = (f'{python!r} was not found on PATH; install uv from '
                            'https://docs.astral.sh/uv/ and rerun `seamem-plugin bootstrap`')
        return result
    steps: list[str] = []
    if interpreter.is_file():
        steps.append('existing venv reused')
    else:
        code, _, err = _run([runner, 'venv', '--python', '3.12', str(venv_dir(root))], cwd=root)
        if code != 0:
            result['detail'] = f'uv venv failed (exit {code}): {_tail(err)}'
            return result
        if not interpreter.is_file():
            result['detail'] = f'uv venv reported success but {interpreter} is missing'
            return result
        steps.append('venv created with Python 3.12')
    code, _, err = _run([runner, 'pip', 'install', '--python', str(interpreter),
                         '-r', str(requirements)], cwd=root)
    if code != 0:
        result['detail'] = f'uv pip install failed (exit {code}): {_tail(err)}'
        return result
    steps.append('requirements installed')
    ok, detail = verify_interpreter(interpreter)
    steps.append(detail)
    tokenizer_ok, tokenizer_detail = seed_tokenizer(root, interpreter)
    steps.append(tokenizer_detail)
    result['tokenizer'] = tokenizer_ok
    result['ok'] = ok and tokenizer_ok
    result['detail'] = '; '.join(steps)
    return result
