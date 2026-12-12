"""Create the plugin-owned engine virtualenv.

This is the one setup step allowed to touch the network. Hooks and the MCP
server never call it; they only check whether ``plugin_root/.venv`` exists.

``uv`` is used when available, but Python 3.12+ with ``python -m venv`` is a
full fallback: either way every engine dependency lives inside the checkout,
so nothing is imported from the user's global Python.

Repeat installs are expected to be fast and offline when nothing changed:

* an existing venv whose interpreter already imports the base requirements is
  reused without running pip at all;
* a populated plugin-local ``.cache/tiktoken`` skips the tokenizer download;
* paper extras are only installed when one of them is not importable.

Every external phase is bounded (``SEAMEM_BOOTSTRAP_TIMEOUT`` overrides the
per-phase seconds) so a slow or blocked network cannot hang the installer. A
tokenizer failure is a warning, never a failed install: the fast path does not
need the tokenizer, and deep/paper recall reports the missing cache itself.
"""
from __future__ import annotations

import logging
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from typing import Sequence

logger = logging.getLogger(__name__)

REQUIRED_MODULES = ('tiktoken', 'numpy', 'sklearn')
VERIFY_CODE = 'import tiktoken, numpy, sklearn'
PAPER_MODULES = ('openai', 'httpx', 'pandas', 'nltk', 'rouge_score',
                 'dateutil', 'editdistance', 'datasets', 'dotenv', 'tqdm')
PAPER_VERIFY_CODE = ('import openai, httpx, pandas, nltk, rouge_score, '
                     'dateutil, editdistance, datasets, dotenv, tqdm')
TOKENIZER_CODE = "import tiktoken; tiktoken.get_encoding('o200k_base')"
PYTHON_VERSION = '3.12'
MIN_PYTHON = (3, 12)
PYTHON_CANDIDATES = ('python3.13', 'python3.12', 'python3', 'python')
UV_INSTALL_COMMAND = 'curl -LsSf https://astral.sh/uv/install.sh | sh'

# Per-phase ceilings. The old single 1800s default let a blocked index or
# tokenizer download hang the whole install; these are generous but bounded.
VENV_TIMEOUT = 300.0
PIP_TIMEOUT = 600.0
TOKENIZER_TIMEOUT = 60.0
UV_TIMEOUT = 300.0
VERIFY_TIMEOUT = 120.0
_DEFAULT_TIMEOUT = PIP_TIMEOUT
TIMEOUT_ENV = 'SEAMEM_BOOTSTRAP_TIMEOUT'

# tiktoken stores one blob per encoding under a 40 (sha1) or 64 (sha256) hex
# name; match the same shape install.py and health.py count.
_TOKEN_BLOB = re.compile(r'[0-9a-f]{40,64}')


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


def tokenizer_cache(plugin_root: str | Path) -> Path:
    """The plugin-local tiktoken cache directory."""
    return Path(plugin_root).expanduser() / '.cache' / 'tiktoken'


def has_tokenizer_cache(plugin_root: str | Path) -> bool:
    """True when a non-empty tiktoken blob is already cached locally.

    A hit means the tokenizer probe can be skipped entirely: the build only
    reads this cache and never downloads at query time.
    """
    cache = tokenizer_cache(plugin_root)
    try:
        return any(row.is_file() and _TOKEN_BLOB.fullmatch(row.name) and row.stat().st_size
                   for row in cache.iterdir())
    except OSError:
        return False


def _progress(message: str) -> None:
    """One progress line per phase; stderr keeps the return dict machine-readable."""
    print(f'seamem bootstrap: {message}', file=sys.stderr, flush=True)


def _phase_timeout(default: float) -> float:
    """Per-phase timeout, overridable with ``SEAMEM_BOOTSTRAP_TIMEOUT`` seconds."""
    raw = (os.environ.get(TIMEOUT_ENV) or '').strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        logger.warning('%s must be an integer number of seconds, got %r; using %.0fs',
                       TIMEOUT_ENV, raw, default)
        return default
    if not math.isfinite(value) or value <= 0:
        logger.warning('%s must be a positive integer, got %r; using %.0fs',
                       TIMEOUT_ENV, raw, default)
        return default
    return value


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


def verify_interpreter(interpreter: str | Path, *, timeout: float = VERIFY_TIMEOUT) -> tuple[bool, str]:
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


def paper_extras_importable(interpreter: str | Path, *, timeout: float = VERIFY_TIMEOUT) -> tuple[bool, str]:
    """Check that every optional paper-mode module imports in ``interpreter``."""
    code, _, err = _run([str(interpreter), '-c', PAPER_VERIFY_CODE], cwd=Path.cwd(), timeout=timeout)
    if code == 0:
        return True, 'paper extras importable: ' + ', '.join(PAPER_MODULES)
    return False, f'paper import check failed (exit {code}): {_tail(err) or "no output"}'


def seed_tokenizer(plugin_root: str | Path, interpreter: str | Path,
                   *, timeout: float = TOKENIZER_TIMEOUT) -> tuple[bool, str]:
    """Download (or load) the o200k tokenizer into the plugin-local cache.

    Builds run with this cache and never touch the network; this is the one
    explicit step allowed to fetch it. Re-running is a cache hit.
    """
    cache = tokenizer_cache(plugin_root)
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
    code, _, err = _run([runner, 'python', 'install', PYTHON_VERSION], cwd=root,
                        timeout=_phase_timeout(UV_TIMEOUT))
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

    Fast path: when the venv interpreter already imports the base requirements
    no pip command runs. The tokenizer seed is skipped when the plugin-local
    cache already has a blob, and paper extras are skipped when all of them
    import. Each network phase is bounded; a failed tokenizer seed is reported
    as a warning in ``detail`` but does not make ``ok`` false.

    Args:
        plugin_root: Plugin checkout containing ``requirements.txt``.
        python: ``'auto'``, ``'uv'``, or an explicit Python interpreter/name.
        paper: also install ``requirements-paper.txt`` for the paper query path.

    Returns:
        ``{"python": <interpreter path>, "ok": bool, "detail": str}`` plus
        ``paper``/``tokenizer`` on the paths that reach those stages. The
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
    reuse = False
    verified: tuple[bool, str] | None = None

    if interpreter.is_file():
        steps.append('existing venv reused')
        _progress(f'reusing existing venv at {venv_dir(root)}')
        ok, detail = verify_interpreter(interpreter)
        verified = (ok, detail)
        if ok:
            steps.append(detail)
            _progress('base imports ok; skipping pip install')
            reuse = True
        else:
            steps.append('existing venv needs requirements: ' + detail)
            _progress('existing venv is missing requirements; running pip install')
    else:
        if use_uv:
            _ensure_python(uv, root, steps)
            code, _, err = _run([uv, 'venv', '--python', PYTHON_VERSION, str(venv_dir(root))],
                                cwd=root, timeout=_phase_timeout(VENV_TIMEOUT))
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
            _progress(f'creating venv with {runner}')
            code, _, err = _run([runner, '-m', 'venv', str(venv_dir(root))], cwd=root,
                                timeout=_phase_timeout(VENV_TIMEOUT))
            if code != 0:
                result['detail'] = f'python -m venv failed (exit {code}): {_tail(err)}'
                return result
            steps.append(f'venv created with {runner}')
        if not interpreter.is_file():
            result['detail'] = f'venv creation reported success but {interpreter} is missing'
            return result

    if not reuse:
        _progress(f'installing base requirements from {requirements.name}')
        if use_uv:
            code, _, err = _run([uv, 'pip', 'install', '--python', str(interpreter),
                                 '-r', str(requirements)], cwd=root,
                                timeout=_phase_timeout(PIP_TIMEOUT))
            install_label = 'uv pip install'
        else:
            code, _, err = _run([str(interpreter), '-m', 'pip', 'install',
                                 '-r', str(requirements)], cwd=root,
                                timeout=_phase_timeout(PIP_TIMEOUT))
            install_label = 'pip install'
        if code != 0:
            result['detail'] = f'{install_label} failed (exit {code}): {_tail(err)}'
            return result
        steps.append('base requirements installed')
        _progress('base requirements installed')

    result['paper'] = False
    if paper:
        paper_requirements = root / 'requirements-paper.txt'
        if not paper_requirements.is_file():
            result['detail'] = f'missing {paper_requirements}'
            return result
        paper_ok = reuse and paper_extras_importable(interpreter)[0]
        if paper_ok:
            steps.append('paper extras already importable')
            _progress('paper extras already importable; skipping paper pip install')
            result['paper'] = True
        else:
            _progress(f'installing paper requirements from {paper_requirements.name}')
            if use_uv:
                code, _, err = _run([uv, 'pip', 'install', '--python', str(interpreter),
                                     '-r', str(paper_requirements)], cwd=root,
                                    timeout=_phase_timeout(PIP_TIMEOUT))
                label = 'uv pip install (paper)'
            else:
                code, _, err = _run([str(interpreter), '-m', 'pip', 'install',
                                     '-r', str(paper_requirements)], cwd=root,
                                    timeout=_phase_timeout(PIP_TIMEOUT))
                label = 'pip install (paper)'
            if code != 0:
                result['detail'] = f'{label} failed (exit {code}): {_tail(err)}'
                return result
            steps.append('paper requirements installed')
            result['paper'] = True

    # The fast path already proved the imports and recorded the detail; do not
    # pay for a second probe or repeat the line.
    if verified is not None and verified[0]:
        ok, detail = verified
    else:
        ok, detail = verify_interpreter(interpreter)
        steps.append(detail)
    if has_tokenizer_cache(root):
        tokenizer_ok, tokenizer_detail = True, f'tokenizer cache hit at {tokenizer_cache(root)}'
        _progress('tokenizer cache hit; skipping seed')
    elif ok:
        seed_timeout = _phase_timeout(TOKENIZER_TIMEOUT)
        _progress(f'seeding the o200k tokenizer cache (timeout {seed_timeout:.0f}s)')
        tokenizer_ok, tokenizer_detail = seed_tokenizer(root, interpreter, timeout=seed_timeout)
    else:
        tokenizer_ok, tokenizer_detail = False, 'tokenizer seed skipped: base imports failed'
    steps.append(tokenizer_detail)
    result['tokenizer'] = tokenizer_ok
    # The fast path does not need tiktoken; never fail an otherwise good
    # install because a blocked network could not seed the cache.
    result['ok'] = ok
    if ok and not tokenizer_ok:
        steps[-1] = f'warning: {tokenizer_detail}'
        _progress(f'warning: {tokenizer_detail}')
    result['detail'] = '; '.join(steps)
    _progress(f"done: {'ok' if result['ok'] else 'failed'}")
    return result
