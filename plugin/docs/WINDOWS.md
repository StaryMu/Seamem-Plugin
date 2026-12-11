# Windows support

SeaMem ships native Windows entry points next to the POSIX ones. Python 3.12+
is the only required runtime; uv remains optional. No WSL is required for the
installer or the launcher.

## Install and uninstall

```powershell
# Per-process execution policy bypass (nothing is changed permanently).
powershell -ExecutionPolicy Bypass -File .\plugin\install.ps1 codex
powershell -ExecutionPolicy Bypass -File .\plugin\install.ps1 codex --watch --apply

# Or allow scripts for the current PowerShell session first:
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\plugin\install.ps1 deepseek --config .\deepseek.json

# Remote install (fetches into $HOME\.seamem\src, then runs install.ps1):
powershell -ExecutionPolicy Bypass -File .\get.ps1 codex

# Uninstall (keeps backups unless -PurgeState is given):
.\plugin\bin\seamem-run.cmd uninstall codex
.\plugin\uninstall.ps1 codex -DryRun
.\plugin\uninstall.ps1 all
```

`install.ps1` accepts `claude-code`, `codex`, `deepseek` or `dsh` and forwards
every remaining argument. It prefers an existing
`<plugin>\.venv\Scripts\python.exe`, then `py -3.12` (or `py -3`), then a
3.12+ `python`, and exports `SEAMEM_PYTHON` so the venv bootstrap reuses that
interpreter. Set `SEAMEM_INSTALL_UV=1` to try the official uv installer first;
if that attempt fails the Python 3.12+ path still runs.

## Launcher resolution

`bin\seamem-run.cmd` resolves, in order:

1. `<plugin>\.venv\Scripts\python.exe`
2. `py -3.12`
3. `py -3` (version-checked to be 3.12+)
4. `python` (version-checked to be 3.12+)

It forwards every argument to `bin\seamem-plugin`, so `install`, `uninstall`,
`hook`, `mcp`, `build`, `ingest`, `recall` and `proxy` all behave like the
POSIX launcher. Exit codes are preserved. `build` and `deep` are refused only
when the plugin venv is missing, matching the POSIX launcher. The same
`plugin-root` delegation and `SEAMEM_NO_DELEGATE` opt-out are supported.

`bin\seamem-plugin.cmd` delegates to `bin\seamem-run.cmd` and exists for
Windows users who expect the CLI name used on POSIX.

## Generated configs are Windows-aware

`seamem_plugin.platform_commands` selects `.cmd` paths on Windows and the
original POSIX paths everywhere else. `install.py` uses it for every live
command it writes:

| Generated artifact | Windows command |
| --- | --- |
| Codex `config.toml` managed block | `<plugin>\bin\seamem-run.cmd` |
| Codex `SEAMEM-AGENTS-SNIPPET.md` | `<plugin>\bin\seamem-run.cmd` / `seamem-plugin.cmd` |
| deepseek fallback payload and run hint | `<plugin>\bin\seamem-run.cmd` |
| install summary `undo:` / `auto-ingest:` | `<plugin>\bin\seamem-run.cmd` |

Other generators (`dsh_install.py`, `service.py`, `deepseek.py`) must call the
same helpers (`launcher_path`, `plugin_path`, `venv_python`) instead of
joining `bin` / `seamem-run` by hand. POSIX output is unchanged.

## Static templates stay POSIX by design

These checked-in templates are not rewritten by the installer:

| Template | Command form |
| --- | --- |
| `plugin/.mcp.json` | `${CLAUDE_PLUGIN_ROOT}/bin/seamem-run` |
| `plugin/hooks/hooks.json` | `${CLAUDE_PLUGIN_ROOT}/bin/seamem-run` |
| `plugin/hooks/codex-hooks.json` | `${PLUGIN_ROOT}/bin/seamem-run` |
| `plugin/.mcp.codex.json` | `sh -c .../bin/seamem-run mcp` |

Keeping them POSIX avoids breaking macOS/Linux and the manifest assertions in
`.github/workflows/plugin-ci.yml`. They are the main Windows manual-smoke risk
described below.

## Harness execution behavior on Windows

Checked against the harness documentation and issue reports in December 2026;
re-verify on the target host before calling Windows support complete.

- **Claude Code hooks** (`hooks/hooks.json`) use shell form because they have
  no `args`. On Windows that runs in Git Bash when Git Bash is installed, or in
  PowerShell when it is not. The static command points at the extensionless
  POSIX `bin/seamem-run`, so Git Bash is effectively required for hooks; the
  PowerShell fallback cannot be assumed to resolve or run that script.
- **Claude Code MCP** (`.mcp.json`) spawns stdio servers directly. Native
  Windows needs a real executable, or a `cmd /c` wrapper for `.cmd` shims.
  The static command is a POSIX shell script, so native Windows without a
  POSIX shell is expected to fail. Manual smoke required.
- **Codex MCP** (`config.toml`) also spawns MCP servers without a shell and
  does not perform PATH/PATHEXT resolution. The generated block uses the
  `.cmd` path required by the Windows support contract; some Codex builds may
  still need a `cmd /c <path>\seamem-run.cmd mcp` form. Manual smoke required.
- **Codex plugin hooks** (`hooks/codex-hooks.json`) use POSIX environment
  assignment (`SEAMEM_HARNESS=codex ...`), and `.mcp.codex.json` explicitly
  runs `sh -c`. Git Bash is required on Windows; without it both are expected
  to fail. Manual smoke required.
- **DSH** command entries become `.cmd` paths once `dsh_install.py` uses
  `platform_commands.launcher_path`; whether DSH spawns `.cmd` directly or
  needs a shell is still a target-host smoke item.

## Manual smoke checklist

1. `.\plugin\bin\seamem-run.cmd --help` and `.\plugin\bin\seamem-run.cmd hook session-start`
2. `.\plugin\bin\seamem-run.cmd mcp` and complete one MCP `initialize` exchange
3. `powershell -ExecutionPolicy Bypass -File .\plugin\install.ps1 codex --dry-run`
4. Live install, restart the harness, confirm the MCP server starts and a hook fires
5. `.\plugin\uninstall.ps1 codex -DryRun`, then a real uninstall, then confirm backups and state
6. Repeat 3-5 for `dsh`; repeat the MCP check for Codex and Claude Code

## Line endings

`.gitattributes` keeps `*.cmd`, `*.bat` and `*.ps1` at CRLF (cmd.exe needs it
for labels and blocks) and keeps `*.sh` plus the extensionless
`plugin/bin/seamem-run` / `seamem-plugin` at LF.

## References

- Claude Code hooks (shell field, Windows Git Bash/PowerShell):
  <https://code.claude.com/docs/en/hooks>
- Claude Code MCP:
  <https://code.claude.com/docs/en/mcp>
- Codex Windows MCP `cmd /c` report:
  <https://github.com/openai/codex/issues/2555>
- POSIX hook scripts on Windows:
  <https://github.com/warpdotdev/warp/issues/13465>
