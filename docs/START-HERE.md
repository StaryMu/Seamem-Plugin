[English](START-HERE.md) | [简体中文](START-HERE.zh-CN.md)

# Start here

This repository has two layers. `engine/` is the paper's engine, kept here because the plugin builds on it. The full paper reproduction pipeline (MemoryAgentBench configs, membership, runner, scoring) is preserved on the `paper-code` branch. `plugin/` is a separate harness integration for Claude Code, Codex and other MCP-capable agents. It is new here, it is not part of the paper's contribution, and the paper does not evaluate it. If you want to use memory in a coding agent, go to section 4. For the idea and the evidence, read sections 1 to 3.

## 1. Where the innovation comes from

### The problem

Coding agents start each session from zero. Curated memory files (`CLAUDE.md`, `AGENTS.md`, `MEMORY.md`) hold rules a human decided to keep; they do not hold what was tried, why a decision was made, or which file changed. That history sits in session transcripts, but the next session cannot search it, and grep over the repository cannot recover a conversation that was never written into the repository. Summarizing old sessions is lossy: a summary can drop the exact error string, the rejected alternative, or the source line that made a decision correct.

### What the SeaMem paper does

The paper keeps history verbatim and makes access to it structured.

- Evidence stays as source text; it is not rewritten into a summary.
- Evidence is organized into **Owners**, progressively disclosed local read scopes. **Families** connect related evidence across Owner scopes so an activated group can be read together.
- Construction, query-time access and answering are separate roles. A **Planner** follows cues across Owners; a **structured read** gives every Owner a share of the budget when the question carries no usable cue.
- The Reader always receives original source text. Generated descriptions are used only for routing, never as the answer.

The paper is **SeaMem: Structured Evidence Access for Long-Term Agent Memory** by Zian Zhao, Mingxing Mu and Lu Mi: [arXiv:2612.13756](https://arxiv.org/abs/2612.13756), also an ACL Rolling Review (ARR) submission. See [PAPERS.md](PAPERS.md) for citation details.

### What this repository adds

The paper code builds and queries memory on MemoryAgentBench. It does not install itself into a harness or decide when a harness should see memory. The new layer is `plugin/`:

- a plugin shell for Claude Code (hooks, MCP server, `recall` skill, one-command installer) and thin adapters for Claude Code, Codex, DeepSeek and DeepSeek Harness (DSH), each writing only a recorded, reversible integration;
- four MCP tools as the default surface: `seamem_search`, `seamem_recall_deep`, `seamem_remember`, `seamem_stats`;
- opt-in hooks with profiles (`off`, `minimal`, `standard`, `full`), a per-project opt-in, and inert behavior in every project not installed;
- three selectable retrieval modes per project: `paper` (the paper Planner/Reader path), `fast` (the default; local structured BM25) and `off` (hooks are no-ops; every MCP tool refuses with `project_disabled`);
- a 0-model-call fast path: transcript ingest, 0-call `FusionMemory.ingest` with no claims, `structure_owners.build()`, then BM25 over Owner nodes with recency and kind weights;
- an opt-in deep path that runs the engine's real construction and Planner with hard caps (40 calls per question, 12 Planner rounds, 272k input tokens) and an optional USD ceiling;
- an eval fixture and scorer in `plugin/evals/memory-recall/`.

### Upstream versus new

| Area | Paper code, upstream | New in this repository |
|---|---|---|
| SeaMem engine | `engine/` | unchanged, kept on `main` for the plugin |
| Paper reproduction pipeline | `paper-code` branch (`configs/`, `data/membership.json`, root `tests/`, `runner.py`, `scoring.py`, `prepare_mab.py`) | not on `main` |
| Harness integration | none | `plugin/src/seamem_plugin/`, hooks, MCP, installer, CLI |
| Integration eval | none | `plugin/evals/memory-recall/` |
| New docs | none | `docs/START-HERE.md`, `docs/PAPERS.md` |
| Third-party code | `engine/vendor/mab*` (MIT, see `licenses/`) | not ours |

Two limits follow. `fast` mode is not the paper's full pipeline: it skips generated descriptions, Families and the Planner. `paper` mode does run the real construction and Planner, and returns the Reader answer plus original evidence and refs, but it has been tested against a fake Chat Completions backend only. No live endpoint has been validated here, and the full MemoryAgentBench reproduction has not been run.

## 2. How good are the results

Only measured numbers are below. None is a leaderboard result, and none should be quoted without the method and caveats.

### Engineering checks

The plugin suite in this checkout ran 376 tests with 11 skipped, `OK`, on 2026-12-12. The skips are explicit opt-in or environment-condition skips, not silent passes.

- `plugin/tests/test_package_smoke.py` starts the real launcher, `plugin/bin/seamem-run mcp`, and checks the MCP handshake, the four tool names and the JSON manifests.
- `plugin/tests/test_integration.py` drives transcript ingest, shard build and structured recall, then asserts that the original sentence is returned and that thinking text is not. The render tests assert the `session=... ref=...` header.
- Installer tests run in a temporary `HOME` and `SEAMEM_HOME` with the network bootstrap mocked. They assert that every planned path stays inside the temp tree, that uninstall removes only recorded items, and that the Codex config and the DSH YAML patch return to their original bytes. DSH watch and install tests use a synthetic zstd session in a temporary `DSH_HOME`. The real network bootstrap is not exercised.
- CI installs the pinned engine dependencies and fails if the engine integration test skips.

### The memory fixture

`plugin/evals/memory-recall/` has three synthetic coding sessions and eight questions. The project source does not contain the answers; only the transcripts do. The sessions cover a cache decision (redis to sqlite), an 8-hour timezone bug and a rejected asyncio rewrite. A question is content-correct only when all expected terms appear and the answer does not refuse to recall.

The clean 3-repeat run used 8 questions, 2 arms and 3 repeats, 48 runs in total. Both arms were restricted to Read, Grep and Glob; Bash attempts were blocked. The run used Claude Code 2.1.289 with `--model opus --effort max` against one local OpenAI-compatible gateway. The CLI reports `claude-opus-5-5`, but the relay served `deepseek-flash`; these are not Claude-model numbers.

| Measure | Native Claude Code | Plugin, `full` |
|---|---|---|
| Content-correct answers | 3 / 24 (1 / 8 per repeat) | 24 / 24 (8 / 8 per repeat) |
| Refusals | 21 / 24 | 0 / 24 |
| Answers with a strict source citation | 0 / 24 | 4 / 24 |
| Median turns per question | 14 | 1 |
| Mean output tokens per question | 5,600 | 1,298 |
| Evidence injected per prompt | 0 | 1,847 characters |
| Total cost of the run | $3.26 | $1.11 |

The only native success in every repeat was q3, the code-answerable control. The native arm refused q1, q2, q4, q5, q6, q7 and q8 in all three repeats. The plugin answered all of them, but strict citation is lower than content accuracy: answers often paraphrase the evidence instead of repeating the ref.

An earlier single run measured native 2/8, `full` 8/8 in 29 turns, and the default `minimal` profile 8/8 in about 63 turns with 0 evidence injection, because the agent called `seamem_search` on demand. Treat those as pilot data; the 3-repeat table is more stable, and repeat-to-repeat variance is real.

### Negative control: pelican

A pelican-SVG prompt has no dependence on past sessions, so memory cannot improve it. Both arms drew an SVG. With the relevance gate, the hook injected 0 characters; the pre-gate copy injected 1,847 characters of unrelated history. Output-token counts are dominated by SVG length and are not a reliable measure of injection cost. The useful signal is the injected-character count: unrelated tasks get nothing. This measures generation, not memory.

### Caveats

- One model and one harness version. Do not compare across models.
- The fixture is synthetic, short and authored with the questions in hand.
- q3 is a code-answerable control, not a memory question.
- q4 can be guessed from prior knowledge; q5's expected filenames exist in the workspace; q8's expected answer is a loose "4" substring. The refusal gate and a manual audit of all 48 answers were used to reject false positives.
- q5 may have been answerable by reading the fixture files in some exploratory runs, although the native arm refused it in the clean run.
- The clean run disabled Bash for both arms; earlier exploratory runs let the native arm use Bash.
- The `minimal` and `full` single-run figures are pilot data, not repeated runs.
- No significance test was run and the sample is small.

## 3. What changes after installing the plugin

Install enables the current project at the `minimal` profile and turns on the global auto-enable switch, so a new project opts in on its first hook/MCP touch. `seamem-plugin auto-enable off` keeps new projects inert until they are installed or enabled explicitly.

### Retrieval modes

v2.2 adds three selectable modes, stored per project as `mode` in `config.json`.
New installs and new projects default to `fast`.

| Mode | What runs | Model calls |
|---|---|---|
| `paper` | The paper Planner/Reader path (`seamem.py` / `runner.py`). `seamem_search` routes there; `UserPromptSubmit` injects a pointer only. Needs `SEAMEM_DEEP_*` and `bootstrap --paper`. | Yes |
| `fast` (default) | Structured BM25 over stored Owners and units, local; this is what the profile table below describes. | 0 |
| `off` | Hooks are no-ops and every MCP tool refuses with `project_disabled` for that project. | 0 |

```bash
seamem-plugin install claude-code --mode paper   # or fast / off
seamem-plugin enable --mode fast --project .     # or paper / off
seamem-plugin disable --project .                # same as mode off
```

In the paper's Table 2, paper mode used 230.1M tokens over 2,071 questions (about
111k per question on average); the long-context baseline used about 213k per
question. These are measured averages, not a per-question guarantee.

| Profile | SessionStart card | Per-prompt | Stop ingest | PreCompact anchor |
|---|---|---|---|---|
| `off` | no | no | no | no |
| `minimal` (default) | no | pointer only | yes | no |
| `standard` | yes | no | yes | yes |
| `full` | yes | evidence | yes | yes |

At `minimal`, the Stop hook ingests the session and a short pointer (about 58 tokens, 298 characters) appears only when the prompt looks like a question about past work or carries a lexical cue into the stored Owners. The pointer contains no transcript text and is not evidence injection. The agent pulls evidence with `seamem_search` when it decides the question needs history. Unrelated tasks get nothing.

At `full`, the SessionStart card and per-prompt evidence are injected. Expect fewer turns and more input tokens than `minimal`. The relevance gate still suppresses injection when the prompt has neither a cue nor memory intent.

Concrete before and after:

- q1, "why did we replace redis with sqlite": native refused with "no record, I won't invent one"; the plugin answered with the three reasons.
- q6, "why not asyncio": in the earlier single run native exhausted 11 turns; with the sharpened pointer the default `minimal` profile answered in 5 turns after calling `seamem_search`; with `full` evidence injection the same question was answered in 1 turn in the clean run.

Reversibility is part of the design. `seamem-plugin uninstall <harness>` removes only ledger-recorded items and keeps backups. Tests assert the Codex config and the DSH YAML patch return to their original bytes, the Claude Code skill symlink is removed, and `AGENTS.md` is never written. There are no writes to `settings.json`, `CLAUDE.md`, `MEMORY.md` or `enabledPlugins`.

The plugin is not a summarizer. It returns original text with `session=... ref=...` provenance, and it returns nothing when the memory is irrelevant. It does not invent a memory; `paper` mode returns the Reader answer plus original evidence and refs, built only from admitted records.

## 4. How do I use it

### Requirements

- Python 3.12+ on `PATH`, plus `git` for the remote one-liner. `uv` is optional: when present the installer uses `uv python install 3.12` and `uv venv`; otherwise it creates `plugin/.venv` with `python3 -m venv` and installs through that venv's pip. Either way every dependency lives inside `plugin/.venv`; no global Python packages are used. `SEAMEM_INSTALL_UV=1` tries uv first.
- macOS, Linux or native Windows (PowerShell). On Windows use `plugin/get.ps1`
  or `plugin/install.ps1`; the launchers are `plugin\bin\seamem-run.cmd` and the
  watch service is a per-user Scheduled Task. No administrator rights and no
  WSL are required; WSL remains an alternative. CI runs a Windows-safe unit
  subset and `compileall` on `windows-latest`; a manual Windows smoke test
  (including hook/MCP loading from the POSIX-named templates) is pending. See
  [windows.md](windows.md).
- `paper` mode and deep recall have optional extras: run `seamem-plugin bootstrap --paper` to install `plugin/requirements-paper.txt`; `fast` mode does not need them.
- The first run downloads the engine dependencies and the `o200k` tokenizer. The fast path is local after that. Deep recall and the proxy are opt-in and need an OpenAI-compatible endpoint.

### One command per harness

Run the command from the project SeaMem should remember. The published repository is `StaryMu/Seamem-Plugin`; forks should replace it in the manifests and `plugin/get.sh` / `plugin/get.ps1`.

**Windows (PowerShell, native).** Python 3.12+ is required; `uv` is optional.

```powershell
# without a checkout: fetch into %USERPROFILE%\.seamem\src, then install
& ([scriptblock]::Create((irm https://raw.githubusercontent.com/StaryMu/Seamem-Plugin/main/plugin/get.ps1))) claude-code

# from a checkout
powershell -NoProfile -ExecutionPolicy Bypass -File .\plugin\install.ps1 claude-code
powershell -NoProfile -ExecutionPolicy Bypass -File .\plugin\install.ps1 codex --watch --apply
powershell -NoProfile -ExecutionPolicy Bypass -File .\plugin\install.ps1 dsh --watch --apply --project <dsh-workspace>
```

**macOS / Linux.**

```bash
# without a checkout: fetch into ~/.seamem/src, then install
curl -fsSL https://raw.githubusercontent.com/StaryMu/Seamem-Plugin/main/plugin/get.sh | sh -s -- claude-code

# from a checkout
plugin/install.sh claude-code        # or: plugin/bin/seamem-plugin install claude-code
plugin/bin/seamem-plugin install codex
plugin/bin/seamem-plugin install codex --watch --apply   # full-auto Codex ingest
plugin/bin/seamem-plugin install deepseek --config /path/to/harness-config.json
plugin/bin/seamem-plugin install dsh --watch --apply --project <dsh-workspace>
```

`seamem-plugin` below is shorthand for `plugin/bin/seamem-plugin` in a checkout. The installer does not add a global command to `PATH`.

| Harness | What the command writes |
|---|---|
| `claude-code` | a recorded, reversible `~/.claude/skills/seamem` symlink; project enabled |
| `codex` | a managed `[mcp_servers.seamem]` block in `~/.codex/config.toml` after a backup; the `seamem@seamem` Codex plugin; project enabled. Add `--watch --apply` for a launchd/systemd (or per-user Scheduled Task on Windows) ingest service |
| `deepseek` | a managed `base_url` entry (or TOML block) in the config named by `--config`, after a backup; project enabled |
| `dsh` | managed MCP and Cordis plugin entries in `~/.dsh/profiles/desktop/cordis.patch.yml` after a backup; `@seamem/dsh-plugin` installed; project enabled. Add `--watch --apply` for a launchd/systemd (or per-user Scheduled Task on Windows) ingest service |

Restart the harness afterwards: Claude Code uses `/reload-plugins` (or a restart); Codex asks for `/hooks` trust and a restart; DSH restarts the desktop app. Codex 0.131+ has plugin hooks: `install codex` also installs the `seamem@seamem` plugin, whose `SessionStart`, `UserPromptSubmit` and `Stop` hooks provide pointer injection and stop-time ingest. Codex does not trust plugin hooks automatically; run `/hooks` once and trust SeaMem. The watcher remains the no-trust, older-Codex path: `install codex --watch --apply` writes and loads a `com.seamem.watch.<project>.plist` LaunchAgent on macOS, a `seamem-watch-<project>.service` systemd user unit on Linux, or a per-user Scheduled Task on Windows. It runs `seamem-plugin watch --harness codex`, which polls `~/.codex/sessions`, ingests new records and builds shards automatically. `install codex --watch` writes only a sandbox copy; plain `install codex` installs no service. `uninstall codex` removes the plugin, marketplace entry, managed MCP block and service; on Windows `plugin\bin\seamem-run.cmd uninstall codex` also deletes the Scheduled Task and keeps the config backups.

`install dsh --watch --apply --project <dsh-workspace>` installs `@seamem/dsh-plugin` into the desktop profile and writes managed MCP and Cordis plugin entries. The plugin listens on `agent/pre-step`, runs `seamem-run recall` and appends the `<seamem-memory>` block through `createUserMessage`; the watcher (same service shape as Codex, harness-specific hash; a per-user Scheduled Task on Windows) polls `<DSH_HOME>/sessions/**/session.v4.jsonl.zstd` for capture. `--max-builds` caps concurrent builds (default 2). MCP is a separate protocol from DSH's model provider, so no proxy rewrite is needed. Restart DSH after install.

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
  [docs/DEEP-ROBUSTNESS.md](DEEP-ROBUSTNESS.md).
- Endpoints that return gzip are handled automatically (gzip magic bytes or
  `Content-Encoding`); no local patch is needed.
- `SEAMEM_DEEP_*` only configures the endpoint; it does not switch the project
  to `paper` mode. Run `seamem-plugin enable --mode paper` (or install with
  `--mode paper`) to make `seamem_search` route to the paper deep path by
  default. The default remains `fast`.

### Tools and lifecycle

| Tool | Purpose |
|---|---|
| `seamem_search` | Structure-backed recall; original passages plus a JSON trace. In `fast` mode it is local BM25 with 0 model calls; in `paper` mode it routes to the paper deep path; in `off` mode every MCP tool refuses with `project_disabled`. |
| `seamem_recall_deep` | Opt-in Planner deep recall over a configured endpoint; returns evidence and refs, or `deep_recall_unavailable`. |
| `seamem_remember` | Store a durable note after credential redaction in the project's evidence store. |
| `seamem_stats` | Session, record, note, shard and size counts. |

`seamem-plugin doctor [--harness dsh]` checks the install and reports the DSH patch path. `seamem-plugin uninstall <harness>` is the one-command undo and also stops and removes that harness's watch service (including its Windows Scheduled Task) while keeping backups. On Windows run `plugin\bin\seamem-run.cmd uninstall <harness>`. `seamem-plugin install <harness> --dry-run` prints the exact plan and writes nothing.

Deep recall and `paper` mode are configured only through `SEAMEM_DEEP_BASE_URL`, `SEAMEM_DEEP_API_KEY` and `SEAMEM_DEEP_MODEL`, with optional budget flags (`--budget-calls`, `--budget-usd`). They have been tested with a fake backend only. Without an endpoint `seamem_recall_deep` returns an explicit error, never a fabricated answer.

### Privacy

Transcripts, the index and shards live under `~/.seamem` (override with `SEAMEM_HOME`). Secrets are replaced with `<redacted>` before storage. There is no telemetry, no account, and no network in the fast path. Deep recall and the proxy send stored transcript text to the endpoint you configure, and only while you run them. See [plugin/docs/PRIVACY.md](../plugin/docs/PRIVACY.md).

### Five-minute tour

- `plugin/` is what ships: `src/seamem_plugin/` (hooks, MCP, recall, installer), `hooks/hooks.json`, `.mcp.json`, `bin/`, `install.sh`, `get.sh` and `tests/`.
- `engine/` is the paper engine. The MemoryAgentBench construction and query scripts live on the `paper-code` branch.
- `plugin/evals/memory-recall/` is the fixture, the A/B runner and the scorer.
- `docs/` contains this page and [PAPERS.md](PAPERS.md).

Read next: [plugin/README.md](../plugin/README.md) for the full surface, [plugin/INTEGRATION.md](../plugin/INTEGRATION.md) for the design contract, and [plugin/evals/memory-recall/README.md](../plugin/evals/memory-recall/README.md) for the fixture and its limits.
