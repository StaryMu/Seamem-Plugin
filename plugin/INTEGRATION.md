# Lossless integration contract (v0.2 design)

Status: v1.0 contract, implemented in `plugin/` (module interfaces in `SPEC.md`).
Claude Code, Codex and DSH sections follow local evidence; the legacy `deepseek`
adapter remains direction-based and proxy-first. Deep recall
(CLI `seamem-plugin deep`, MCP `seamem_recall_deep`) is implemented and opt-in: it
needs an OpenAI-compatible endpoint (`SEAMEM_DEEP_BASE_URL`, `SEAMEM_DEEP_API_KEY`,
`SEAMEM_DEEP_MODEL`) and has been tested with a fake Chat Completions backend only;
no live endpoint has been run.

Evidence:
- Local plugin archaeology: `ecc`, `claude-mem`, `superpowers`, `claude-hud` (this machine).
- Local asset inventory: existing hooks, MCP names, state dirs, user-maintained files.
- Public prior art: claude-mem, mem0/OpenMemory, basic-memory, mcp-memory-service, Letta,
  byterover/brv, Anthropic official plugins (URLs in the survey; rules summarized below).

## Prior-art rules we adopt

- MCP tools are the default surface; hooks are the accelerator, active per profile, and
  enabled for the current project by the one-command installer.
- SessionStart digest stays small (<= 2k chars); no large observation dumps every turn.
- Local-first, no account, no key, no telemetry; cloud/proxy strictly opt-in.
- Never write `CLAUDE.md` / `AGENTS.md` / `MEMORY.md`; never put hooks in user settings
  without marker + backup + removal (we avoid settings entirely).
- Uninstall and `doctor` are features, not documentation.
- Fail open: short timeouts, silent no-op, exit 0.
- The proxy is a separately advertised mode with an explicit bypass header; it is never
  the default install path.
- Pin versions; no auto-update of reviewed hook code.

## 0. Principles

1. **One-command install.** `seamem-plugin install <harness>` does the whole job:
   plugin venv + engine deps + tokenizer, live integration (shared config files
   backed up first), project enable, and printed changed/restart/undo hints. No hand-editing
   `~/.claude/settings.json`, no `enabledPlugins` surgery, no global env writes.
2. **Convention directories, minimal manifest.** Hooks live in `hooks/hooks.json` and
   MCP in `.mcp.json`; the manifest declares neither (`ecc/.claude-plugin/PLUGIN_SCHEMA_NOTES.md`
   documents that declaring `hooks` causes a duplicate-load warning on v2.1+).
3. **Inert outside the installed project.** Hooks read the project's state config
   without creating it; no config or `enabled=false` means `{}`. The install command
   enables the project it runs in; other projects stay inert until installed or
   explicitly enabled.
4. **MCP is the default surface, hooks are opt-in.** Pull tools cannot pollute a prompt;
   push hooks can.
5. **Every external write is reversible.** Managed block + timestamped backup +
   recorded in `install-state.json`; `uninstall` removes only recorded paths.
6. **Never write** `CLAUDE.md`, `AGENTS.md`, `AGENTS.zh-CN.md`, `MEMORY.md`,
   `settings.json`, `settings.local.json`, `~/.claude/.mcp.json`, `~/.claude.json`,
   `~/.deepseek/instructions.md`, or any file with installer provenance. The one
   allowed path under `~/.claude` is the recorded, reversible
   `~/.claude/skills/seamem` symlink written by `install claude-code`.
7. **Namespaced.** MCP server `seamem`; tools `seamem_*`; hook ids `seamem:*`; env
   `SEAMEM_*`; state `~/.seamem` (override `SEAMEM_HOME`).
8. **Fail-open.** Hooks always exit 0 and emit one JSON object; any failure is `{}`.
9. **Defer to incumbents.** If `claude-mem` is enabled for the project, `standard`
   loses its injection surfaces: Stop ingest and the PreCompact anchor still run,
   but there is no SessionStart card and no per-prompt injection. Only
   `SEAMEM_HOOK_PROFILE=full` restores both.

## 1. Claude Code

Surface:

| Surface | Default after `install claude-code` |
|---|---|
| MCP `seamem_*` tools | available |
| `SessionStart` card | off by default (profile ≥ standard) |
| `UserPromptSubmit` | pointer only at `minimal` on memory-intent or lexical-cue prompts; evidence only at `full` |
| `Stop` ingest | on when profile ≥ minimal |
| `PreCompact` anchor | off by default (profile ≥ standard) |

Profiles: `SEAMEM_HOOK_PROFILE=off|minimal|standard|full` (default `minimal`: Stop ingest plus a short pointer on memory-intent or lexical-cue prompts; no evidence is injected and retrieval is pull-based through the MCP tools). `standard` subscribes SessionStart, Stop and PreCompact but not UserPromptSubmit; `full` adds per-prompt evidence recall.
`SEAMEM_DISABLED_HOOKS=session-start,stop` disables individual events. The install
command enables the project it runs in; other projects stay inert.

Rules:
- Remove `"hooks"` and `"mcpServers"` keys from `plugin.json`; rely on convention
  discovery. Keep `skills`.
- `install claude-code` provisions the venv, creates a recorded, reversible
  `~/.claude/skills/seamem` symlink, enables the current project, and prints restart
  and uninstall hints. Settings files are never touched. `claude --plugin-dir` and
  the marketplace remain manual alternatives for users who manage loading themselves.
- Hook groups carry `id` (`seamem:session-start` etc.) and explicit timeouts.
- One context format only: `hookSpecificOutput.additionalContext`.
- Detect `claude-mem@thedotmack` in the project's enabled plugins; if present, log
  "coexisting with claude-mem; injection stays off unless profile=full".

## 2. Codex

Surface:

| Surface | Default after `install codex` | `--no-apply` |
|---|---|---|
| MCP server in `~/.codex/config.toml` | managed block + backup + project enabled | sandbox copy only |
| Codex plugin | `seamem@seamem` installed from the local marketplace; `.codex-plugin` hooks + MCP | plugin files ship in the checkout; no plugin install |
| Hook trust | `/hooks` once; not automatic | n/a |
| `AGENTS.md` | never | never (only `--print-agents-snippet` to stdout) |
| Transcript ingest | Stop hook when trusted; watcher always | same watcher; explicit `ingest`/`build` still available |
| Background ingest | `--watch --apply`: launchd/systemd service runs the watcher | `--watch` sandbox copy only; no login item |

Rules:
- Managed block delimited by `# >>> seamem ... >>>` / `# <<< ... <<<`; update replaces
  only the block; uninstall removes it and keeps the backup.
- Existing local precedent: `# CHA-IDA-MCP:BEGIN/END` in the user's config.
- `SEAMEM_PROJECT` recorded in the block when `--project` is given.
- `--dry-run`, `--no-apply` and `--print-agents-snippet` are optional inspection
  tools, not required install steps.
- Automatic ingest is `seamem-plugin watch --harness codex`: it polls
  `<CODEX_HOME>/sessions`, continues from stored offsets, and spawns the same
  detached `build --session` used by the Claude Code Stop hook. It writes only
  the project store, never `~/.codex/config.toml` or `AGENTS.md`.
- `install codex --watch --apply` installs that watcher as a launchd LaunchAgent
  (macOS) or systemd user unit (Linux); `uninstall codex` stops and removes it.
  Windows is not supported and the service writes nothing there.

## 3. DeepSeek Harness (DSH)

DSH is supported end to end. Sessions live at
`<DSH_HOME>/sessions/**/session.v4.jsonl.zstd` (`DSH_HOME` defaults to
`~/.dsh`). The archive is zstd-compressed multi-frame JSONL; the parser reads it
incrementally by decompressed line offset (compressed byte offsets are not
usable). `install dsh` and the watcher require the `zstandard` and `PyYAML`
dependencies from `requirements.txt`.

| Surface | Role | Default after `install dsh` |
|---|---|---|
| MCP client entry | tool surface: the existing `seamem` MCP server | managed YAML list item in `~/.dsh/profiles/desktop/cordis.patch.yml` after a backup; project enabled |
| Cordis plugin | in-process `agent/pre-step` recall | `@seamem/dsh-plugin` installed into the desktop profile; id-targeted config block |
| Watch service | transcript ingest + shard build | `install dsh --watch --apply` loads a launchd/systemd service running `seamem-plugin watch --harness dsh` |
| Sandbox patch | review/merge aid | `~/.seamem/sandbox/dsh/seamem-dsh.patch.yml`; `--no-apply` writes only this |

One command from the DSH workspace:

```bash
seamem-plugin install dsh --watch --apply --project <dsh-workspace>
```

The managed entry is wrapped in `# >>> seamem mcp (managed) >>>` /
`# <<< seamem mcp (managed) <<<`. If `id: mcp-seamem` already exists, the
installer leaves it alone instead of duplicating it. The resulting YAML is
validated with `yaml.safe_load`; a failed validation restores the timestamped
backup and raises. A second marked block targets `id: seamem-dsh-memory` and
supplies the plugin's `command`/`project` config after the bundle patch inserts
it. `uninstall dsh` removes the package, both marked blocks, the sandbox patch
and the watch service.

MCP is a separate protocol from DSH's model provider, so no Anthropic Messages
or OpenAI-compatible proxy rewrite is involved. DSH reaches its model through
its own provider configuration.

Rules:

- `install dsh` writes only the two managed entries, the sandbox patch, the
  installed plugin package and the optional service; nothing else under
  `~/.dsh` is edited.
- The watcher groups records by the DSH session id and spawns one detached
  `build --session <id> --project <root> --harness dsh` per session that gained
  records. `--max-builds` (default 2) caps concurrent build subprocesses.
- Tests use a synthetic zstd session in a temporary `DSH_HOME`, mock
  `launchctl`/`systemctl`, and assert no write escapes the temp tree.
- The separate `deepseek` harness name remains for the legacy
  OpenAI-compatible `base_url` proxy. It is unrelated to DSH.

## 4. Lifecycle

- `install-state.json` under `~/.seamem/` records every managed path, harness, version,
  applied flag, marker and backup; `uninstall` removes only those and keeps backups.
- `doctor` checks: manifests, venv, tokenizer cache, state, shards, hook profile,
  co-installed memory plugins, project opt-in, engine availability and the install
  ledger; it exits non-zero only on required-check breakage.
- `install <harness>` is the one-command setup; `uninstall <harness>` is the
  one-command undo; `doctor` is the one-command check. `--dry-run` and `--no-apply`
  are optional inspection/opt-out tools and print the exact paths they would touch.

## 5. What we will never do

- Edit `settings.json` / `settings.local.json` or any `enabledPlugins` entry.
- Edit `CLAUDE.md`, `AGENTS.md`, `MEMORY.md`, `instructions.md`.
- Set global env vars (the `CLAUDE_CODE_DISABLE_AUTO_MEMORY` precedent is the
  counter-example, not the model).
- Rewrite another plugin's managed block or hook entries.
- Install into a project without the user running `install` (or `enable`) there.
