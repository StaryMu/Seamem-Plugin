"""Platform-aware launcher paths for generated live configs.

The POSIX checkout keeps ``bin/seamem-run`` and ``bin/seamem-plugin`` byte for
byte.  Native Windows installs point every generated command at the batch
launchers next to them, so Codex, DSH and the printed next steps run without a
POSIX shell or WSL.

Other modules that generate command paths (``dsh_install``, ``service``,
``deepseek``) should call :func:`launcher_path` / :func:`plugin_path` /
:func:`venv_python` instead of joining ``'bin' / 'seamem-run'`` by hand.
"""
from __future__ import annotations

import os
from pathlib import Path

WINDOWS_LAUNCHER = 'seamem-run.cmd'
WINDOWS_PLUGIN = 'seamem-plugin.cmd'
POSIX_LAUNCHER = 'seamem-run'
POSIX_PLUGIN = 'seamem-plugin'


def is_windows() -> bool:
    """True when commands are generated for native Windows."""
    return os.name == 'nt'


def launcher_name() -> str:
    """File name of the run launcher for this platform."""
    return WINDOWS_LAUNCHER if is_windows() else POSIX_LAUNCHER


def plugin_name() -> str:
    """File name of the plugin entry point for this platform."""
    return WINDOWS_PLUGIN if is_windows() else POSIX_PLUGIN


def launcher_path(root: str | Path) -> Path:
    """``<plugin>/bin/seamem-run`` (``.cmd`` on Windows): the live command."""
    return Path(root) / 'bin' / launcher_name()


def plugin_path(root: str | Path) -> Path:
    """``<plugin>/bin/seamem-plugin`` (``.cmd`` on Windows): the CLI entry."""
    return Path(root) / 'bin' / plugin_name()


def venv_python(root: str | Path) -> Path:
    """The plugin-owned interpreter path (``Scripts`` on Windows)."""
    base = Path(root) / '.venv'
    if is_windows():
        return base / 'Scripts' / 'python.exe'
    return base / 'bin' / 'python'


def install_script(root: str | Path) -> Path:
    """The one-command installer shipped in the checkout."""
    return Path(root) / ('install.ps1' if is_windows() else 'install.sh')


def quote(command: str | Path) -> str:
    """Quote a path for a generated summary or command line.

    POSIX output is unchanged (no quotes).  Windows paths are always quoted so
    spaces, ``&`` and parentheses in a profile path cannot split the command.
    """
    text = str(command)
    return f'"{text}"' if is_windows() else text


def launcher_command(root: str | Path, *args: str) -> str:
    """A pasteable command line that starts the launcher with ``args``."""
    return ' '.join([quote(launcher_path(root)), *(str(arg) for arg in args)])
