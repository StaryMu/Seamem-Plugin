"""Create the plugin-owned engine virtualenv.

This is the one setup step allowed to touch the network. Hooks and the MCP
server never call it; they only check whether ``plugin_root/.venv`` exists.

``uv`` is used when available, but Python 3.12+ with ``python -m venv`` is a
full fallback: either way every engine dependency lives inside the checkout,
so nothing is imported from the user's global Python.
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
PYTHON_VERSION = '3.12'
MIN_PYTHON = (3, 12)
PYTHON_CANDIDATES = ('python3.13', 'python3.12', 'python3', 'python')
UV_INSTALL_COMMAND = 'curl -LsSf https://astral.sh/uv/install.sh | sh'
_DEFAULT_TIMEOUT = 1800.0


def uv_missing_detail(runner: str = 'uv') -> str:
    """One actionable line for a machine without ``uv`` (never downloads)."""
    name = 'uv' if runner == 'uv' else repr(runner)
    return (f'uv is required but {name} is not on PATH; '
            f'install it with: {UV_INSTALL_COMMAND}')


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


def _python_version(executable: str) -> tuple[int, int] | None:
    """Return ``(major, minor)`` for an interpreter, or ``None``."""
    code, out, _ = _run([executable, '-c',
                         'import sys; print(f"{sys.version_info[0]}.{sys.version_info[1]}")'],
                        cwd=Path.cwd(), timeout=30)
    if code != 0:
        return None
    try:
        major, minor = out.strip().split('.', 1)
        return int(major), int(minor)
    except (TypeError, ValueError):
        return None


def find_python() -> str | None:
    """Locate a Python 3.12+ interpreter without requiring uv.

    ``SEAMEM_PYTHON`` wins when set; otherwise the usual versioned names are
    tried before the generic ``python3``/``python``. A too-old interpreter is
    skipped instead of being used for the plugin venv.
    """
    override = (os.environ.get('SEAMEM_PYTHON') or '').strip()
    candidates = (override,) if override else PYTHON_CANDIDATES
    for candidate in candidates:
        found = shutil.which(candidate) if not os.path.sep in candidate else candidate
        if not found or not Path(found).is_file():
            continue
        version = _python_version(found)
        if version is not None and version >= MIN_PYTHON:
            return found
    return None


def python_missing_detail() -> str:
    """One actionable line when neither uv nor Python 3.12+ is available."""
    return ('Python 3.12+ is required but no suitable interpreter was found on PATH '
            f'(checked {", ".join(PYTHON_CANDIDATES)}); install Python 3.12+ '
            f'or install uv with: {UV_INSTALL_COMMAND}')


def _ensure_python(runner: str, root: Path, steps: list[str]) -> None:
    """Ask uv for its managed Python 3.12; best effort before venv creation."""
    code, _, err = _run([runner, 'python', 'install', PYTHON_VERSION], cwd=root)
    if code == 0:
        steps.append(f'uv-managed Python {PYTHON_VERSION} ready')
        return
    logger.warning('uv python install %s failed (exit %s): %s',
                   PYTHON_VERSION, code, _tail(err))
    steps.append(f'uv python install {PYTHON_VERSION} skipped; venv reuses a local 3.12 when present')


def bootstrap(plugin_root: str | Path, *, python: str = 'auto', paper: bool = False) -> dict:
    """Create ``plugin_root/.venv`` and install requirements.txt.

    ``uv`` is preferred when present but is not required: with ``python='auto'``
    (the default) the function falls back to ``python3 -m venv`` and the venv's
    own pip. An existing venv is reused either way, so runtime installs do not
    need uv. The venv is plugin-owned: engine imports and the tokenizer probe
    use only its interpreter, never the global Python environment.

    Args:
        plugin_root: Plugin checkout containing ``requirements.txt``.
        python: ``'auto'``, ``'uv'``, or an explicit Python interpreter/name.
        paper: also install ``requirements-paper.txt`` for the paper query path.

    Returns:
        ``{"python": <interpreter path>, "ok": bool, "detail": str}``. The
        function never raises for ordinary setup failures; ``ok`` is ``False``
        and ``detail`` explains what to fix in one actionable line.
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

    uv = shutil.which('uv') if python in ('auto', 'uv') else None
    use_uv = uv is not None
    explicit = None
    if python not in ('auto', 'uv'):
        explicit = shutil.which(python) or (python if Path(python).is_file() else None)
        if explicit is None:
            result['detail'] = python_missing_detail()
            logger.error('%s', result['detail'])
            return result
    steps: list[str] = []

    if interpreter.is_file():
        steps.append('existing venv reused')
    else:
        if use_uv:
            _ensure_python(uv, root, steps)
            code, _, err = _run([uv, 'venv', '--python', PYTHON_VERSION, str(venv_dir(root))],
                                cwd=root)
            if code != 0:
                result['detail'] = f'uv venv failed (exit {code}): {_tail(err)}'
                return result
            steps.append(f'venv created with uv/Python {PYTHON_VERSION}')
        else:
            runner = explicit or find_python()
            if not runner:
                result['detail'] = python_missing_detail()
                logger.error('%s', result['detail'])
                return result
            version = _python_version(runner)
            if version is not None and version < MIN_PYTHON:
                result['detail'] = (f'Python {version[0]}.{version[1]} at {runner} is too old; '
                                    'SeaMem needs Python 3.12+')
                return result
            code, _, err = _run([runner, '-m', 'venv', str(venv_dir(root))], cwd=root)
            if code != 0:
                result['detail'] = f'python -m venv failed (exit {code}): {_tail(err)}'
                return result
            steps.append(f'venv created with {runner}')
        if not interpreter.is_file():
            result['detail'] = f'venv creation reported success but {interpreter} is missing'
            return result

    if use_uv:
        code, _, err = _run([uv, 'pip', 'install', '--python', str(interpreter),
                             '-r', str(requirements)], cwd=root)
        install_label = 'uv pip install'
    else:
        code, _, err = _run([str(interpreter), '-m', 'pip', 'install',
                             '-r', str(requirements)], cwd=root)
        install_label = 'pip install'
    if code != 0:
        result['detail'] = f'{install_label} failed (exit {code}): {_tail(err)}'
        return result
    steps.append('base requirements installed')
    result['paper'] = False
    if paper:
        paper_requirements = root / 'requirements-paper.txt'
        if not paper_requirements.is_file():
            result['detail'] = f'missing {paper_requirements}'
            return result
        if use_uv:
            code, _, err = _run([uv, 'pip', 'install', '--python', str(interpreter),
                                 '-r', str(paper_requirements)], cwd=root)
            label = 'uv pip install (paper)'
        else:
            code, _, err = _run([str(interpreter), '-m', 'pip', 'install',
                                 '-r', str(paper_requirements)], cwd=root)
            label = 'pip install (paper)'
        if code != 0:
            result['detail'] = f'{label} failed (exit {code}): {_tail(err)}'
            return result
        steps.append('paper requirements installed')
        result['paper'] = True
    ok, detail = verify_interpreter(interpreter)
    steps.append(detail)
    tokenizer_ok, tokenizer_detail = seed_tokenizer(root, interpreter)
    steps.append(tokenizer_detail)
    result['tokenizer'] = tokenizer_ok
    result['ok'] = ok and tokenizer_ok
    result['detail'] = '; '.join(steps)
    return result
