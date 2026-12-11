[English](windows.md) | [简体中文](windows.zh-CN.md)

# SeaMem on native Windows

SeaMem v2 installs and uninstalls natively on Windows with PowerShell. The
POSIX launchers are no longer required, and WSL is optional.

**Verification status.** CI (`.github/workflows/ci.yml`, `windows` job) installs
`plugin/requirements.txt`, runs `compileall`, the Windows-safe unit subset and a
lightweight native smoke (launcher presence, PowerShell parse, venv/Task
Scheduler layout) on `windows-latest` with Python 3.12. It is not a runtime
validation: a manual end-to-end Windows smoke (real harness install, hook/MCP
loading, hook trust, Scheduled Task watcher, uninstall) has not been recorded
yet. POSIX-only suites (install, lifecycle, service, package smoke) remain on
the Ubuntu/macOS jobs.

**Beta limit: hook/MCP templates.** The static Claude Code hook and MCP
templates still name the POSIX launcher (`.../bin/seamem-run`); native Windows
relies on `.cmd`/shell resolution for those entries. CI deliberately does not
assert those template paths on Windows. Treat hook/MCP loading and the first
native-Windows install as beta/manual-smoke items, and keep the backup paths
the installer prints.

## Requirements

- Windows 10 or 11 (64-bit). CI runs on `windows-latest`.
- PowerShell 5.1 or newer (PowerShell 7 works too).
- Python 3.12 or newer on `PATH`, 64-bit. Check with `python --version` or
  `py -3.12 --version`. `uv` is optional: when it is available the installer may
  use it; otherwise it creates `plugin\.venv` with the venv's own pip.
- `git` on `PATH` for the remote one-command installer.
- No administrator rights, no Windows service account and no WSL are required.
  The watcher is a per-user Scheduled Task.

## One-command install

Run the command from the project SeaMem should remember.

### Without a checkout (recommended)

PowerShell fetches the repository into `%USERPROFILE%\.seamem\src`, then runs
the checkout installer. The harness is the first argument; later arguments are
forwarded to the installer.

```powershell
# Claude Code
& ([scriptblock]::Create((irm https://raw.githubusercontent.com/StaryMu/Seamem-Plugin/main/plugin/get.ps1))) claude-code

# Codex, with the per-user Scheduled Task watcher
& ([scriptblock]::Create((irm https://raw.githubusercontent.com/StaryMu/Seamem-Plugin/main/plugin/get.ps1))) codex --watch --apply

# DSH, with the watcher for a named workspace
& ([scriptblock]::Create((irm https://raw.githubusercontent.com/StaryMu/Seamem-Plugin/main/plugin/get.ps1))) dsh --watch --apply --project <dsh-workspace>
```

### From a checkout

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\plugin\install.ps1 claude-code
powershell -NoProfile -ExecutionPolicy Bypass -File .\plugin\install.ps1 codex --watch --apply
powershell -NoProfile -ExecutionPolicy Bypass -File .\plugin\install.ps1 dsh --watch --apply --project <dsh-workspace>
```

When your execution policy already permits local scripts,
`.\plugin\install.ps1 codex --watch --apply` is equivalent.

Each command provisions the plugin venv (engine dependencies and the o200k
tokenizer), writes the live integration with a timestamped backup, enables the
current project, and prints the changed paths and restart hints. There is no
separate bootstrap, enable or apply step.

## What gets written

| Harness | Windows path / change |
|---|---|
| `claude-code` | recorded, reversible skill entry at `%USERPROFILE%\.claude\skills\seamem`; project enabled |
| `codex` | managed `[mcp_servers.seamem]` block in `%USERPROFILE%\.codex\config.toml` after a timestamped backup; `seamem@seamem` Codex plugin; project enabled |
| `dsh` | managed MCP + Cordis plugin entries in `%USERPROFILE%\.dsh\profiles\desktop\cordis.patch.yml` after a timestamped backup; `@seamem/dsh-plugin`; project enabled |
| SeaMem state | `%USERPROFILE%\.seamem` (override with `SEAMEM_HOME`) |
| remote checkout | `%USERPROFILE%\.seamem\src` (override with `SEAMEM_SRC`) |

The installer never adds a global command to `PATH`. The Windows entry point is
`plugin\bin\seamem-run.cmd`; it accepts the same subcommands as
`plugin/bin/seamem-plugin` (`doctor`, `enable`, `backfill`, `watch`,
`uninstall`, and so on).

## Watcher: per-user Task Scheduler

`--watch --apply` registers one Scheduled Task per project under the current
user. The task starts at logon, runs `plugin\bin\seamem-run.cmd watch --harness
codex` (or `--harness dsh`), polls the harness session store, ingests new
records and builds shards. It needs no administrator rights, no service account
and no WSL. `--watch` without `--apply` writes only the sandbox copy of the
service definition. The installer prints the exact task name
(`seamem-watch-<project-id>`).

## After install: ask the user

Ask the three onboarding questions, in the user's language, with these
recommended defaults:

1. **New projects default on?** Recommended: **Yes**.
2. **Enable existing projects?** Recommended: **No**.
3. **Backfill history for selected old projects?** Recommended: **No**.

Then give the harness-specific restart or trust step:

- **Claude Code:** run `/reload-plugins`, or restart Claude Code.
- **Codex:** run `/hooks` once, trust the SeaMem entry, then restart Codex.
  Without that trust the MCP tools and watcher still work; hook-time ingest and
  pointer injection stay off.
- **DSH:** restart the desktop app so it loads the Cordis plugin and the MCP
  server.

## Verify

```powershell
& "$env:USERPROFILE\.seamem\src\plugin\bin\seamem-run.cmd" doctor --harness codex
```

Use the checkout path instead of `%USERPROFILE%\.seamem\src` when you installed
from a checkout.

## Uninstall

Native Windows uninstall uses the same ledger as macOS and Linux: SeaMem
removes only the paths it recorded, deletes the per-user Scheduled Task for that
harness, and keeps timestamped backups.

```powershell
# remote install: the checkout lives in %USERPROFILE%\.seamem\src
& "$env:USERPROFILE\.seamem\src\plugin\bin\seamem-run.cmd" uninstall codex
& "$env:USERPROFILE\.seamem\src\plugin\bin\seamem-run.cmd" uninstall dsh
& "$env:USERPROFILE\.seamem\src\plugin\bin\seamem-run.cmd" uninstall claude-code

# checkout install
.\plugin\bin\seamem-run.cmd uninstall codex
```

`plugin\uninstall.ps1 <harness>` is a thin wrapper around the same command; it
adds `-DryRun` and `-PurgeState`.

| Command | Removes | Keeps |
|---|---|---|
| `seamem-run.cmd uninstall codex` | managed Codex MCP block, `seamem@seamem` plugin/marketplace entry, Codex Scheduled Task | timestamped config backups, `%USERPROFILE%\.seamem` |
| `seamem-run.cmd uninstall dsh` | managed DSH MCP and Cordis entries, `@seamem/dsh-plugin`, DSH Scheduled Task | timestamped patch backups, `%USERPROFILE%\.seamem` |
| `seamem-run.cmd uninstall claude-code` | recorded Claude Code skill entry | `%USERPROFILE%\.seamem` |

`--dry-run` prints the exact uninstall plan without changing anything.
`--purge-state` is the separate guarded opt-in that removes the state home; do
not use it unless the user also wants the stored memory deleted.

## Troubleshooting

### "cannot be loaded because running scripts is disabled on this system"

Windows PowerShell blocks `.ps1` files under the default execution policy. Use
a per-process bypass for the installer:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\plugin\install.ps1 codex --watch --apply
```

Alternatively, allow local scripts for the current user only:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

Do not change the machine-wide policy just for SeaMem. The remote
`& ([scriptblock]::Create((irm ...)))` form is not a `.ps1` file, so the script
execution policy does not block it.

### Python not found or wrong version

The installer requires Python 3.12 or newer.

```powershell
python --version
py -3.12 --version
```

If both fail, install 64-bit Python 3.12+ from
<https://www.python.org/downloads/windows/>, tick "Add python.exe to PATH", then
open a new terminal. If `python` opens the Microsoft Store instead, use
`py -3.12` or install the python.org build. `uv` is optional: when present the
installer may use it, otherwise it falls back to `python -m venv`.

### The installer cannot create the venv

Check that `%USERPROFILE%\.seamem` and the checkout are writable by the current
user. Corporate policy that blocks `python -m venv` usually shows the failing
command in the installer output; fix that policy rather than running the
installer elevated.

## WSL alternative

WSL remains supported. Inside WSL, use the POSIX path exactly as on Linux:

```bash
curl -fsSL https://raw.githubusercontent.com/StaryMu/Seamem-Plugin/main/plugin/get.sh | sh -s -- codex --watch --apply
```

Native Windows is the default path in v2; WSL is no longer required.

## See also

- [Repository README](../README.md)
- [Plugin README](../plugin/README.md)
- [START-HERE](START-HERE.md)
