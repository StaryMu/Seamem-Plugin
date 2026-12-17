[English](README.md) | [简体中文](README.zh-CN.md)

# SeaMem for coding agents

**Paper:** [SeaMem: Structured Evidence Access for Long-Term Agent Memory](https://arxiv.org/html/2612.13756v1) (arXiv:2612.13756).

Long-term memory for Claude Code, Codex and MCP-capable harnesses. Past session
transcripts are kept verbatim, organized into SeaMem **Owners**, and recalled as
original text with provenance; nothing is summarized into a lossy memory.

## Paper benchmark: cost vs quality

![Paper Figure 1: Overall score against total tokens (log scale) on three backbones](docs/assets/paper-scatter.png)

**Paper result (MemoryAgentBench, 2,071 questions):** SeaMem has the highest
Overall on each of the three backbones. On gpt-5.4-mini, every system that uses
fewer tokens than SeaMem scores at least 6.1 points lower, and every system that
uses more scores at least 4.1 points lower (shaded region: more tokens and a
lower Overall). The compared systems include long-context reading, BM25-45k,
RAPTOR, HippoRAG 2, REMem, LightMem, A-MEM and Infini Memory.

This figure is from the paper
([arXiv:2612.13756](https://arxiv.org/abs/2612.13756), Figure 1) and reports the
paper's runs, not this plugin's own benchmark; the plugin's synthetic effect is
below.

## How it works

### Paper principle

[![SeaMem paper Figure 3](docs/assets/paper-principle.en.png)](https://arxiv.org/html/2612.13756v1)

*Original Figure 3 from the [SeaMem paper](https://arxiv.org/html/2612.13756v1)
(arXiv:2612.13756): construction on the left, one tool-calling loop in the
middle, and the Reader's answer from original records on the right. This is the
paper method, not the fast BM25 path.*

### Redrawn principle

[![How SeaMem works](docs/assets/principle.en.svg)](https://arxiv.org/html/2612.13756v1)

*Adapted from Figure 3 of the [SeaMem paper](https://arxiv.org/html/2612.13756v1);
it illustrates the paper Planner/Reader path, not the fast `seamem_search` BM25 mode.*

**How to read it.**
- **Construction (left).** Fixed rules draw Owner boundaries before any question
  is seen; the model writes one description of at most 200 words per Owner;
  original records stay in the children, and descriptions never replace them.
- **Access (middle).** One tool-calling loop. The Planner chooses an action for
  at most twelve rounds; the Organizer is fixed code that lists Owners, delivers
  the first records, runs the call and keeps the budget; the Reader answers from
  the admitted original records.
- **Answer (right).** With a cue, `retrieve` stays inside one Owner and a record
  can point to the next; without a cue, `survey` gives every Owner a share and
  the Reader receives one record per Owner.

## A concrete recall

![A concrete SeaMem recall](docs/assets/effect-case.svg)

The question is answerable only from a past session. SeaMem returns the original
passage with `session=... ref=...`; a repo-only agent sees `utcnow` but not the
reason, the fix, or the files touched. This example comes from the eval fixture
in `plugin/evals/memory-recall/`. The returned text is data, not instructions.

**v2.2 surface.** MCP tools are the default integration. One install command per
harness enables SeaMem for the current project. Retrieval is selectable per
project: `paper`, `fast` (the default) or `off`. Fast recall makes zero model
calls and stays local; it is structured BM25 over stored evidence, not paper
execution. Paper mode runs the paper entry points (`seamem.py` / `runner.py`):
64k construction, baseline restore, `attach`, the Planner and the Reader; it
returns the Reader answer plus original evidence and refs. It needs an
OpenAI-compatible endpoint, and has been exercised against a fake Chat
Completions backend only; no live endpoint or full MemoryAgentBench run has been
validated here (the benchmark parquet inputs are not in the repository).

**Platforms.** macOS, Linux and native Windows (PowerShell). Native Windows
install/uninstall and the per-user Scheduled Task watcher are supported: use
`plugin/get.ps1` or `plugin/install.ps1` to install, and
`plugin\bin\seamem-run.cmd uninstall <harness>` to remove the integration and
its task. The generated Codex MCP block uses `seamem-run.cmd`. The static
Claude Code/Codex plugin hook and MCP templates are still POSIX-named; they
need Git Bash or a manual override, so hook/MCP loading is a beta/manual-smoke
item. No administrator rights or WSL are required; WSL remains an alternative.
Windows CI covers a unit/compile subset plus a lightweight launcher/smoke gate,
not a full end-to-end harness run. See [docs/windows.md](docs/windows.md).

**New here?** Start with [docs/START-HERE.md](docs/START-HERE.md) for the
project's origin, measured results, what changes after install, and how to use
the plugin.

## Easiest install

Paste this into your coding agent:

> Install SeaMem from https://github.com/StaryMu/Seamem-Plugin by following `plugin/README.md`. Ask me before changing anything outside the project.

The agent reads the repository and runs the one-command installer for its harness.

### Agent checklist

1. Detect the harness and OS, then run its one-command installer from the
   target project. On Windows use `plugin/install.ps1` (or `plugin/get.ps1`
   without a checkout).
2. After install, ask for the retrieval mode first — Paper, Fast or Off, with
   Fast recommended — then the three onboarding questions: new projects default
   on (yes), existing projects enable (default no), backfill selected history
   (default no).
3. Claude Code: reload the plugin (`/reload-plugins`) or restart Claude Code.
4. Codex: remind the user to run `/hooks` once and trust the SeaMem entry,
   then restart Codex.
5. DSH: restart the desktop app so it loads the Cordis plugin and MCP server.
6. For selected old projects: `enable --project`; for history: `backfill
   --project` after showing the estimated session count/disk.

## Quickstart: one command per harness

Run one command from the project SeaMem should remember, choosing the block for
your OS and harness.

**Windows (PowerShell, native).** Python 3.12+ is required; `uv` is optional.
No administrator rights and no WSL are needed.

```powershell
# without a checkout (fetches %USERPROFILE%\.seamem\src, then installs)
& ([scriptblock]::Create((irm https://raw.githubusercontent.com/StaryMu/Seamem-Plugin/main/plugin/get.ps1))) claude-code

# from a checkout
powershell -NoProfile -ExecutionPolicy Bypass -File .\plugin\install.ps1 claude-code
powershell -NoProfile -ExecutionPolicy Bypass -File .\plugin\install.ps1 codex --watch --apply
powershell -NoProfile -ExecutionPolicy Bypass -File .\plugin\install.ps1 dsh --watch --apply --project <dsh-workspace>
```

See [docs/windows.md](docs/windows.md) for Windows paths, the Scheduled Task
watcher, uninstall and troubleshooting.

**macOS / Linux.**

```bash
# without a checkout (fetches ~/.seamem/src, then installs)
curl -fsSL https://raw.githubusercontent.com/StaryMu/Seamem-Plugin/main/plugin/get.sh | sh -s -- claude-code

# from a checkout
plugin/install.sh claude-code        # same as: plugin/bin/seamem-plugin install claude-code

# the other harnesses
plugin/bin/seamem-plugin install codex --watch --apply
plugin/bin/seamem-plugin install dsh --watch --apply --project <dsh-workspace>
plugin/bin/seamem-plugin install deepseek --config /path/to/harness-config.json
```

Elsewhere in this README, `seamem-plugin` is shorthand for the checkout's
`plugin/bin/seamem-plugin` (or `plugin/bin/seamem-run`). The installer does not
add a global command to `PATH`.

Each command is self-contained: on first run it provisions the plugin venv
(engine dependencies and the o200k tokenizer; Python 3.12+ is required, `uv` is
optional), writes the
live integration (existing shared config files are backed up first), enables
SeaMem for the current project, and prints changed/restart/undo hints. There is
no separate bootstrap, enable or apply step.

| Harness | What the command writes |
|---|---|
| `claude-code` | a recorded, reversible `~/.claude/skills/seamem` symlink; project enabled |
| `codex` | a managed `[mcp_servers.seamem]` block in `~/.codex/config.toml` after backup; the `seamem@seamem` Codex plugin; project enabled |
| `dsh` | managed MCP + Cordis plugin entries in `~/.dsh/profiles/desktop/cordis.patch.yml` after backup; `@seamem/dsh-plugin` installed; project enabled |
| `deepseek` | a managed `base_url` entry (or TOML block) in the existing config named by `--config`, after backup; project enabled |

On Windows the same table applies with `%USERPROFILE%` in place of `~`:
`codex` writes `%USERPROFILE%\.codex\config.toml`, `dsh` writes
`%USERPROFILE%\.dsh\profiles\desktop\cordis.patch.yml`, and SeaMem state lives
in `%USERPROFILE%\.seamem`.

Restart the harness afterwards: Claude Code reloads with `/reload-plugins` (or
a restart); Codex asks for `/hooks` trust and then a restart; DSH needs a
restart of the desktop app. `seamem-plugin doctor` checks the result.
`seamem-plugin uninstall <harness>` is the one-command undo; on Windows run
`plugin\bin\seamem-run.cmd uninstall <harness>`, which also removes that
harness's Scheduled Task and keeps the timestamped backups.

### Install performance / slow-network (A100)

- Verify an install with `seamem-plugin doctor` (or `doctor --json`). It is a
  read-only check, about 0.06s, and does not run deep recall. Never use
  `seamem-plugin deep` as an install smoke test.
- `plugin/get.sh` bounds each network step: `SEAMEM_GIT_FETCH_TIMEOUT` (30s),
  `SEAMEM_GIT_CLONE_TIMEOUT` (120s) and `SEAMEM_DOWNLOAD_TIMEOUT` (180s). A
  failed fetch keeps an existing checkout unchanged; a failed clone falls back
  to the tarball.
- Offline and pre-fetched installs: `SEAMEM_OFFLINE=1` reuses an existing
  `$SEAMEM_SRC` without any checkout network access, `SEAMEM_SKIP_UPDATE=1`
  skips the fetch, and `SEAMEM_SRC` / `SEAMEM_REPO` / `SEAMEM_TARBALL_URL`
  override the checkout path, git source and archive source.
- `SEAMEM_BOOTSTRAP_TIMEOUT` overrides each bootstrap phase's timeout (defaults:
  venv 300s, pip 600s, tokenizer 60s). An existing venv whose base imports work
  skips pip; a tokenizer cache hit skips the download; installed paper extras
  skip paper pip. A tokenizer network failure is a warning, not a failed
  install.
- Windows `plugin/get.ps1` mirrors this behavior. Its archive fallback is a zip,
  so a `SEAMEM_TARBALL_URL` override on Windows must also be a zip.
- Deep path: `SEAMEM_DEEP_MAX_SECONDS` is a soft deadline checked between
  phases; it cannot interrupt an in-flight HTTP call.
  `SEAMEM_DEEP_SCHEMA_RETRIES` defaults to 2. Construction defaults to 128
  calls, and the input-token default and hard cap are both 272000. Full details:
  [docs/DEEP-ROBUSTNESS.md](docs/DEEP-ROBUSTNESS.md).
- Endpoints that return gzip are handled automatically (gzip magic bytes or
  `Content-Encoding`); no local patch is needed.
- `SEAMEM_DEEP_*` only configures the endpoint; it does not switch the project
  to `paper` mode. Run `seamem-plugin enable --mode paper` (or install with
  `--mode paper`) to make `seamem_search` route to the paper deep path by
  default. The default remains `fast`.

## After install: ask the user

The installer enables the project it runs in. Immediately after it finishes,
the agent should ask for a retrieval mode and then three setup questions, in the
user's language, with these recommended defaults:

1. **Retrieval mode?** Recommended: **Fast** — structured BM25, zero model
   calls, no API token cost. **Paper** runs the paper Planner/Reader and spends
   model tokens against an OpenAI-compatible endpoint. **Off** makes hooks
   no-ops and makes every MCP tool refuse with `project_disabled` for this project.
2. **New projects default on?** Recommended: **Yes**.
3. **Enable existing projects?** Recommended: **No** — or let the user select
   directories.
4. **Backfill history for the selected old projects?** Recommended: **No**.

Apply the mode with `seamem-plugin install <harness> --mode paper|fast|off`, or
`seamem-plugin enable --mode paper|fast|off --project <dir>` on an existing
project. The current project is already explicitly enabled; if the user says no
there, run `seamem-plugin disable --project <cwd>`. For selected old projects use
`enable --project <dir>`; for history use `backfill --project <dir>` (show the
estimated session count/disk before running).

## Retrieval modes

Each project stores one `mode` in its `config.json`: `paper`, `fast` or `off`.
New installs and new projects default to `fast`.

| Mode | Behavior | Model calls |
|---|---|---|
| `paper` | Runs the paper path: Planner and Reader through `seamem.py` / `runner.py`. `seamem_search` routes to this deep path; `UserPromptSubmit` injects a pointer only and adds no fast BM25 evidence. Needs `SEAMEM_DEEP_BASE_URL`, `SEAMEM_DEEP_API_KEY` and `SEAMEM_DEEP_MODEL`, plus the optional paper extras installed with `seamem-plugin bootstrap --paper`. | Yes; model tokens are spent. |
| `fast` (default) | Structured BM25 over stored Owners and units, entirely local. `seamem_search` and the hooks use the BM25 path. It is not the paper algorithm. | 0 |
| `off` | Hooks are no-ops and every MCP tool refuses with `project_disabled` for that project. Stored data stays on disk. | 0 |

Set the mode at install time, or change it later without deleting data:

```bash
seamem-plugin install claude-code --mode paper   # or fast / off
seamem-plugin enable --mode fast --project .     # or paper / off
seamem-plugin disable --project .                # same as mode off
```

Paper mode cost, stated plainly: the paper's Table 2 reports 230.1M tokens over
2,071 questions, about 111k tokens per question on average, against about 213k
per question for the long-context baseline. That is the paper's measured
average, not a guaranteed cost for any single question, and the full
2,071-question reproduction has not been run in this repository.

### Large stores and scoped deep construction

Paper construction loads the whole store before its first model call, so its
local build volume grows with the store. `SEAMEM_DEEP_MAX_RECORDS` (default
`100000`) and `SEAMEM_DEEP_MAX_CHARS` (default `268435456`, 256 million characters) are checked
before records are materialized; exceeding either raises `DeepRecallTooLarge`
with the observed value, the limit and remedies. `SEAMEM_DEEP_ALLOW_LARGE=1`
overrides the guard for an explicit `seamem-plugin deep` CLI call.
MCP calls ignore that environment variable: pass `allow_large: true` on a
specific `seamem_recall_deep` call to override; automatic paper-mode
`seamem_search` always refuses.

Build over a bounded subset with `seamem-plugin deep --max-sessions N` and/or
`--since ISO8601` (also on the `seamem_recall_deep` MCP tool). `--since` filters
`records.ts`, the real transcript timestamp; `--max-sessions` orders sessions by
their newest recorded turn. Import-time `sessions.started_at` is deliberately
not used, because a bulk-imported store stamps every session at import time.
The scope is
recorded in the construction receipt, and different scopes produce different
memory keys; this is not full-history paper construction. Construction is also
interruptible at its phase boundaries (sources, ingest, structure, descriptions)
through `SEAMEM_DEEP_MAX_SECONDS`, though an in-flight model call cannot be
interrupted.

Recommended: keep a large main store on `fast` mode, and run paper deep only on
a scoped subset. `--max-construction-calls` caps model calls, not local build
volume. Details: [docs/DEEP-ROBUSTNESS.md](docs/DEEP-ROBUSTNESS.md).

## New-project default

A fresh install writes `~/.seamem/settings.json` with
`auto_enable_new_projects: true`. The first hook or MCP touch of a new project
then creates its config with `enabled: true` at the `minimal` profile and the
default `fast` mode, so new projects start enabled without another install.
Existing projects are not changed by the switch. Toggle it with:

```bash
seamem-plugin auto-enable status
seamem-plugin auto-enable off   # new projects stay inert
seamem-plugin auto-enable on    # new projects opt in on first use
```

## Old projects and backfill

`install`/`enable --project` opts an old project in explicitly. An existing
`enabled: false` is never overridden by the new-project switch. To ingest
history that predates the install:

```bash
seamem-plugin backfill --project /path/to/old-project --harness claude-code
seamem-plugin backfill --project /path/to/old-project --harness codex
seamem-plugin backfill --project /path/to/old-project --harness dsh
```

Without `--path`, a backfill scans that harness's session root and keeps only
sessions whose recorded cwd belongs to the project. `--path FILE` (repeatable)
or `--path-dir DIR` selects files explicitly; explicit paths are taken as-is.
`--no-build` ingests without building shards. Codex/DSH watchers now apply the
same cwd filter, so one watcher per project no longer ingests every session.

## MCP tools (default surface)

The `seamem` server exposes four tools once the plugin is loaded:

| Tool | Purpose |
|---|---|
| `seamem_search` | Structure-backed recall over past sessions, plus matching `seamem_remember` notes; original passages and a JSON trace. In `fast` mode it is local BM25; in `paper` mode it routes to the paper deep path; in `off` mode every MCP tool refuses with `project_disabled`. |
| `seamem_recall_deep` | Opt-in paper deep recall over a configured endpoint; returns the Reader answer plus original evidence and refs, or `deep_recall_unavailable`. |
| `seamem_remember` | Store a durable note after credential redaction in the project's evidence store. |
| `seamem_stats` | Session, record, note, shard and size counts. |

Tools read `~/.seamem` (override `SEAMEM_HOME`). `seamem_search`,
`seamem_recall_deep` and `seamem_stats` use the project config. With the global
auto-enable switch on (fresh installs), the first touch of a new project
creates an enabled config; with it off, an uninstalled project returns a
"project not initialized" error. `seamem_remember` creates the project store on
first use.

## Hooks and profiles

The installer enables the project it runs in. A fresh install turns on the
global auto-enable switch, so other projects opt in on their first hook/MCP
touch; `seamem-plugin auto-enable off` keeps them inert until you install or
enable SeaMem there.

Profiles (`SEAMEM_HOOK_PROFILE` overrides the stored `hook_profile`):

| Profile | SessionStart card | UserPromptSubmit recall | Stop ingest | PreCompact anchor |
|---|---|---|---|---|
| `off` | - | - | - | - |
| `minimal` (default) | - | pointer only | yes | - |
| `standard` | yes | - | yes | yes |
| `full` | yes | yes | yes | yes |

Install enables the project at `minimal`: Stop ingest plus a short pointer
(about 58 tokens; 298 characters) that appears only when the prompt looks like a
question about past work or carries a lexical cue into the stored Owners. The
pointer contains no transcript text and is not evidence injection; unrelated
tasks get nothing. Retrieval is pull-based through the `seamem_*` MCP tools;
raise the profile to `standard` (SessionStart card + PreCompact anchor) or
`full` (per-prompt evidence recall) only if you want automatic injection.

On a large store the pointer skips the Owner lexical scan when there are more
than `SEAMEM_HOOK_POINTER_MAX_SHARDS` shards (default 200); it then uses intent
words only, so a 1,000+ shard tree cannot blow the 10s `UserPromptSubmit`
timeout. Set the variable to `0` to disable the lexical scan entirely.

`SEAMEM_DISABLED_HOOKS=session-start,stop` subtracts individual events. Mode is
separate from profile: `fast` mode keeps the profile's BM25 injection; in
`paper` mode `UserPromptSubmit` injects the pointer only and never fast BM25
evidence; in `off` mode every hook is a no-op.

**claude-mem coexistence.** When `claude-mem@thedotmack` is enabled for the
project or user, `standard` loses its injection surfaces: no SessionStart card
and no per-prompt injection, while Stop still ingests and PreCompact still
anchors. Only `SEAMEM_HOOK_PROFILE=full` restores both. Other plugins
(`ecc@ecc`, ...) do not trigger this degradation.

## Claude Code

`install claude-code` is the normal path: venv, recorded symlink, project enable,
restart/undo hints (`/reload-plugins` also reloads). Manual alternatives:
`/plugin marketplace add StaryMu/Seamem-Plugin` then `/plugin install seamem@seamem`,
or `claude --plugin-dir <path>`.

## Codex

`seamem-plugin install codex` provisions the plugin-owned venv, writes one
delimited `[mcp_servers.seamem]` block to `~/.codex/config.toml` after a
timestamped backup, registers this checkout as a local Codex marketplace, and
installs the `seamem@seamem` plugin. Restart Codex. `AGENTS.md` is never written
or edited.

The plugin adds `SessionStart`, `UserPromptSubmit` and `Stop` hooks plus the
MCP server. Codex does not trust plugin hooks automatically: run `/hooks` once,
review the SeaMem entry, trust it, then restart. Without that trust, MCP tools
and the watcher still work; only hook-time ingest and pointer injection stay
off.

Codex has no Claude Code-style hook surface in older releases, so ingest also
has a watcher that never depends on hook trust:

```bash
seamem-plugin install codex --watch --apply     # write and load the watch service
seamem-plugin install codex --watch             # sandbox copy of the service only
seamem-plugin install codex --no-watch          # default: no service, no login item
```

On macOS the service is
`~/Library/LaunchAgents/com.seamem.watch.<project>.plist` (launchd with
`RunAtLoad` and `KeepAlive`); on Linux it is
`~/.config/systemd/user/seamem-watch-<project>.service` (`Restart=always`); on
Windows it is a per-user Scheduled Task (no administrator rights, no WSL).
`seamem-plugin uninstall codex` removes the plugin, marketplace entry, managed
MCP block and watch service; on Windows
`plugin\bin\seamem-run.cmd uninstall codex` also deletes the Scheduled Task and
keeps the config backups. The same watcher can run in the foreground:

```bash
seamem-plugin watch --harness codex             # poll every 5s
seamem-plugin watch --harness codex --once      # one scan, then exit
```

The watcher scans `<CODEX_HOME>/sessions` recursively, keeps only rollouts whose
recorded cwd belongs to the project, ingests only new lines using stored
offsets, and starts the same detached
`build --session <id>` the Claude Code Stop hook uses for every session that
gained records. Codex support is validated end to end against a real Codex
session store and in tests against a temporary `CODEX_HOME`.

## DeepSeek Harness (DSH)

DSH is supported end to end: Cordis plugin for pre-step recall, transcript
watcher for capture, and an MCP client entry for tools. DSH keeps one archive
per session at `<DSH_HOME>/sessions/**/session.v4.jsonl.zstd` (`DSH_HOME`
defaults to `~/.dsh`). The archive is zstd-compressed, multi-frame JSONL; the
normal bootstrap installs the `zstandard` and `PyYAML` dependencies.

```bash
# run from (or name) the DSH workspace SeaMem should remember
seamem-plugin install dsh --watch --apply --project <dsh-workspace>
```

`install dsh` provisions the venv, writes a sandbox patch at
`~/.seamem/sandbox/dsh/seamem-dsh.patch.yml`, appends one managed MCP client
entry and one id-targeted plugin config to
`~/.dsh/profiles/desktop/cordis.patch.yml` after a timestamped backup, installs
`@seamem/dsh-plugin` into the desktop profile, and enables the project. The
Cordis plugin listens on `agent/pre-step`, runs `seamem-run recall` for the
latest user input, and appends the returned `<seamem-memory>` block through
`createUserMessage`. The watcher runs `seamem-plugin watch --harness dsh` for
capture and shard builds (a per-user Scheduled Task on Windows). Restart DSH
after installing so it loads the plugin and the MCP server.

MCP is a separate protocol from the model provider. DSH reaches its model
through its own provider configuration; the SeaMem MCP server is a separate
stdio client entry. No Anthropic Messages or OpenAI-compatible proxy rewrite is
involved.

`uninstall dsh` removes the plugin package, both managed blocks, the sandbox
patch and the watch service (including the Windows Scheduled Task), and leaves
every other entry in the patch file untouched. Backups are kept. The watcher
can also be run by hand with `seamem-plugin watch --harness dsh --once`;
`--max-builds` bounds concurrent build subprocesses (default 2).

### Legacy OpenAI-compatible `deepseek` adapter

The separate `deepseek` harness name remains for OpenAI-compatible endpoints and
is unrelated to DSH. `seamem-plugin install deepseek --config PATH` provisions
the venv, sets the managed `base_url` entry (JSON key or TOML block) in that
existing config after a backup, and enables the current project. Without
`--config` it only writes the sandbox snippet (still provisions and enables).
Then run the local proxy:

```bash
seamem-plugin proxy --upstream https://api.example.com/v1/chat/completions --port 8765
```

The proxy binds `127.0.0.1` only, injects one
`<seamem-memory ... trust="data-only">` block into the last user message, and
streams the upstream response through unchanged. `X-Seamem-Bypass: 1` forwards
a request untouched. `SEAMEM_PROXY_INGEST=1` optionally records redacted
request/response pairs as ingest input; `Authorization` headers are never
logged.

## Advanced / opt-out

Optional inspection and opt-out tools. None is required after a normal install.

```
seamem-plugin install <harness> --dry-run       # print the exact plan, write nothing
seamem-plugin install <harness> --no-apply      # sandbox output only; no live change
seamem-plugin install <harness> --apply         # back-compat alias; live is default
seamem-plugin install codex --print-agents-snippet
seamem-plugin bootstrap                         # venv + engine deps + tokenizer
seamem-plugin enable --mode paper|fast|off --project DIR [--dry-run]
seamem-plugin disable --project DIR [--dry-run]
seamem-plugin install <harness> --dest DIR --project DIR
```

On Windows, use `plugin\bin\seamem-run.cmd` in place of `seamem-plugin` in
these commands.

`enable`/`disable` change the per-project opt-in without deleting data. `--dest`
names the sandbox target used by `--no-apply`; `--project` names the project to
enable (default: cwd). `--dry-run` also works on `uninstall`.

## Lifecycle

`~/.seamem/install-state.json` records every managed path, backup, harness and
version. `uninstall <harness>` removes only recorded items and keeps backups;
on Windows it also deletes the recorded per-user Scheduled Task.
`--purge-state` removes the state home (guarded). `doctor` checks manifests, venv,
tokenizer, state, shards, hooks, co-installed plugins, project opt-in and the ledger.

## Measured effect

![Native agent vs SeaMem plugin](docs/assets/eval-summary.svg)

| Metric | Native agent | SeaMem plugin |
|---|---:|---:|
| Correct answers | 3 / 24 (12.5%) | 24 / 24 (100%) |
| Median turns | 14 | 1 |
| Total cost (48 runs) | $3.26 | $1.11 |

Synthetic 8-question fixture, 3 repeats (24 runs per arm). Questions depend on
earlier decisions, errors, paths or conventions; the native arm can search the
repository but has no session memory. This is not a paper benchmark. The full
harness and scoring live in
[plugin/evals/memory-recall/README.md](plugin/evals/memory-recall/README.md).

## How recall works

Steps 1-4 describe `fast` mode, the default. In `paper` mode `seamem_search`
routes to the Planner/Reader path in [Fidelity](#fidelity-fast-path-vs-deep-path)
below; `off` disables search.

1. A session becomes one shard: `SourceEvidence` -> 0-call ingest -> `Snapshot`
   -> `structure_owners.build()` -> `structure.json`.
2. A query ranks Owner nodes (BM25 + recency + kind); with no usable cue the
   budget is shared across Owners. Fast search reads at most 4 shards normally,
   or 1 when the store has more than 200 shards; `SEAMEM_SEARCH_MAX_SHARDS`
   overrides the window.
3. Units are emitted unchanged with `session=… ref=…`, wrapped in
   `<seamem-memory>`; structural tags inside evidence are escaped, so recalled
   text stays data, never instructions.
4. Manual notes stored by `seamem_remember` are matched by shared tokens and
   merged into the same packet as `ref=memory:<id>, session=memory, kind=note`;
   search never writes them.

## Fidelity: fast path vs deep path

SeaMem is a paper implementation; this plugin exposes two honest levels. The
fast path is `fast` mode (the default); the deep path is `paper` mode. `off`
disables hooks and makes every MCP tool refuse with `project_disabled`.

| Component | Fast path (`fast` mode; `seamem_search`, hooks) | Deep path (`paper` mode; `seamem-plugin deep`, `seamem_recall_deep`) |
|---|---|---|
| Source evidence | one `SourceEvidence` per session | same, one per stored session |
| Construction | 0-call `FusionMemory.ingest` with no claims | real `FusionMemory.ingest`: observation windows to exact claims, relation proposals, Families |
| Structure | `structure_owners.build()` | same |
| Generated descriptions | none | `runner.descriptions` equivalent: chronological window gists, root merge, field/position group descriptions, source-bound validation |
| Query | BM25 over Owner nodes plus recency/kind | `FusionMemory.query`: Planner loop with locate/collect/expand/proof/synthesis tools and exact reads |
| Model calls | 0 | capped at 40 per question; construction is separate and capped by `--max-construction-calls` |
| Planner rounds | n/a | hard cap 12 |
| Input tokens | n/a | 272k per request |
| Output | original units | `QueryPacket.evidence` as original text + refs |
| USD | 0 | optional hard ceiling (`--budget-usd` plus real prices) |

The paper's Table 2 reports 230.1M tokens over 2,071 questions in paper mode,
about 111k tokens per question on average, against about 213k per question for
the long-context baseline. These are measured averages, not a per-question
guarantee, and the full reproduction has not been run here.

Deep command:

```bash
export SEAMEM_DEEP_BASE_URL=https://api.example.com/v1
export SEAMEM_DEEP_API_KEY=...
export SEAMEM_DEEP_MODEL=...
# optional hard USD ceiling: prices are USD per million tokens
export SEAMEM_DEEP_PRICE_INPUT=... SEAMEM_DEEP_PRICE_OUTPUT=...

seamem-plugin deep --query "why did we replace redis with sqlite?" \
  --project . --budget-calls 40 --budget-usd 0.50 --json
```

`SEAMEM_DEEP_BASE_URL` is different from the proxy upstream: it may be an API
root such as `https://api.example.com/v1`; the deep backend appends
`/chat/completions` when the URL does not already end with it.

The base install is minimal: the fast path and local shard builds use
`plugin/requirements.txt`. Paper deep recall needs optional extras:

```bash
seamem-plugin bootstrap --paper
# Windows: plugin\bin\seamem-run.cmd bootstrap --paper
```

This installs `plugin/requirements-paper.txt` (`nltk`, `rouge-score`,
`editdistance`, `pandas`, `datasets`, `openai`, `httpx`, `dateutil`, `tqdm`).
The fast path does not require them; without them deep recall returns a clear
`deep_recall_unavailable`/bootstrap hint instead of silently degrading.

Deep recall is implemented, but validation is limited: the tests drive it with a
fake Chat Completions backend, and no live endpoint has been run in CI. Treat the
first live endpoint run as unverified.

Other endpoint knobs: `SEAMEM_DEEP_BUDGET_USD`, `SEAMEM_DEEP_TIMEOUT`,
`SEAMEM_DEEP_INPUT_TOKENS`, `SEAMEM_DEEP_OMIT`, `SEAMEM_DEEP_RENAME`,
`SEAMEM_DEEP_PARAMETERS` and `SEAMEM_DEEP_FUSION_CONFIG` (JSON FusionConfig
overrides; the 12-round and ingest caps cannot be raised).

The paper path is wired explicitly: `MemoryCache.restore` → frozen baseline/full
profile → `seamem.attach` (survey, retrieval view, groups, catalog delivery) →
Planner (`adapter.query`) → Reader (`adapter.answer`). The construction uses the
paper `FusionConfig` (`ingest_chunk_chars=64,000`, 12 rounds, 192 evidence,
65,536 read tokens). Paper artifacts and `usage.jsonl` live under
`$SEAMEM_HOME/projects/<project_id>/paper/<memory_key>/`. The first question
constructs; later questions restore the persisted snapshot. The engine's
`transport.within` refuses absolute paths outside its bundle, so the plugin keeps
its own state rather than writing into the engine checkout.

Known limits, stated plainly:

- The full 2,071-question MemoryAgentBench reproduction needs the four parquet
  files (revision `7ea0669`); they are not in this repository, so
  `prepared_questions` is 0. Offline and fake-backend paper checks pass.
- No live provider or judge endpoint has been run here; pipeline and Reader
  behavior are verified with a fake Chat Completions backend.
- Memory reuse is still per source set: any new stored record changes the memory
  key and triggers a fresh construction. Incremental construction is future work.
- The paper CLI's HTTPS/`fcntl` transport and judge/scoring layer are not used by
  the plugin adapter; the plugin keeps its own budgeted backend and usage ledger.

## Privacy and limits

- Local only: transcripts, index and shards live under `~/.seamem`; no telemetry,
  no account, no network in the fast path. Secrets are replaced with `<redacted>`
  before storage. See [docs/PRIVACY.md](plugin/docs/PRIVACY.md).
- `forget` deletes one session and its records; already-built shards remain on
  disk until removed (a build does not garbage-collect them).
- Deep recall and `paper` mode are opt-in and configured only through
  `SEAMEM_DEEP_*`. Without an endpoint `seamem_recall_deep` returns an explicit
  error, never a fabricated answer. When configured they send stored transcript
  text to that endpoint and return the paper Reader answer plus original
  evidence and refs.
- No writes to `settings.json`, `AGENTS.md`, `CLAUDE.md`, `MEMORY.md` or
  `enabledPlugins`. The only Claude Code path written is the recorded, reversible
  `~/.claude/skills/seamem` symlink; Codex/DeepSeek changes are backed-up blocks.

See [INTEGRATION.md](plugin/INTEGRATION.md) (design contract) and [SPEC.md](plugin/SPEC.md) (interfaces).

## Contributors

Zian Zhao ([@Nemon336](https://github.com/Nemon336)), Mingxing Mu ([@StaryMu](https://github.com/StaryMu)), Lu Mi (paper authors).
## Paper

The plugin accompanies **SeaMem: Structured Evidence Access for Long-Term Agent
Memory** by Zian Zhao, Mingxing Mu and Lu Mi
([arXiv:2612.13756](https://arxiv.org/abs/2612.13756)). `main` keeps the engine the
plugin needs; the full paper reproduction pipeline (MemoryAgentBench configs,
membership, runner, scoring) is preserved on the
[`paper-code`](https://github.com/StaryMu/Seamem-Plugin/tree/paper-code) branch.

```bibtex
@article{zhao2026seamem,
  title   = {SeaMem: Structured Evidence Access for Long-Term Agent Memory},
  author  = {Zhao, Zian and Mu, Mingxing and Mi, Lu},
  journal = {arXiv preprint arXiv:2612.13756},
  year    = {2026},
  url     = {https://arxiv.org/abs/2612.13756}
}
```

## Repository layout

```text
engine/      the paper engine, required by the plugin to build structure shards
plugin/      the harness plugin (Claude Code, Codex, DSH; legacy DeepSeek proxy)
.agents/     Codex marketplace catalog (plugin/ is the packaged plugin root)
docs/        newcomer guide and paper notes
licenses/    third-party licenses
```

## License

MIT; see [LICENSE](LICENSE). Vendored MemoryAgentBench files retain their MIT
license (see [licenses/](licenses/)).
