# seamem plugin v0.2 — module contracts

Hard rules for every contributor agent:

1. This is **SeaMem**, not a generic transcript RAG. Every recall path reads
   `structure.json` produced by `engine/structure/structure_owners.build()` over
   a real `Snapshot`. BM25 is only the Owner-ranking function; it never replaces
   the structure layer.
2. **One-command install, reversible writes.** `seamem-plugin install <harness>`
   provisions the plugin venv, writes the live integration (existing shared
   config files are backed up first), enables the current project and prints
   changed/restart/undo hints. The only Claude Code path it writes is the recorded, reversible
   `~/.claude/skills/seamem` symlink. Codex/DeepSeek write one managed block in
   their named config after a backup. **Never write** `AGENTS.md`, `CLAUDE.md`,
   `MEMORY.md`, `settings.json`, `settings.local.json`, `~/.claude/.mcp.json`,
   `~/.claude.json`, `~/.deepseek/instructions.md` or any `enabledPlugins` entry.
   Hooks never write a harness directory at all. `--no-apply` keeps every change
   in `~/.seamem/sandbox/<harness>`.
3. Stdlib only, except the engine import inside `engine_bridge` (heavy,
   subprocess only). `recall`/`owners`/`format`/`hooks`/`mcp` must import without
   numpy/sklearn.
4. Python 3.12, type hints, frozen dataclasses, files < 400 lines, docstrings,
   `logging` (never print to stdout in `mcp`/`hooks`; stdout is protocol).
5. Only touch the files assigned to you.

## State layout (`~/.seamem` or `$SEAMEM_HOME`)

```
install-state.json                          # lifecycle.Ledger: managed paths/backups
sandbox/<harness>/                          # only for `install --no-apply`
projects/<project_id>/config.json           # config.Config
projects/<project_id>/index.sqlite          # store.Store (transcripts, notes)
projects/<project_id>/shards/<harness>/<session_id>/<epoch>/{manifest,snapshot,structure}.json
projects/<project_id>/state.json            # hook dedupe / anchors
projects/<project_id>/remember.jsonl        # manual notes
projects/<project_id>/logs/hooks.log        # hook diagnostics
projects/<project_id>/paper/<memory_key>/    # opt-in deep recall state + usage.jsonl
```

`epoch = sha256(raw_text)[:16]`. One shard = one session snapshot.
`project_id = sha256(resolved project root)[:16]`.

`Config` fields: `project_root`, `state_dir`, `harness`, `budget_prompt=6000`,
`budget_session=2000`, `max_items=8`, `max_scan=20000`, `min_prompt_chars=6`,
`retention_days`, `redact`, `ingest_on_stop`, `enabled=False`,
`hook_profile='minimal'`, `mode='fast'` (`paper`, `fast` or `off`).

## Module contracts

### config.py  (hooks and CLI share this)

```python
APP_DIR_NAME = '.seamem'
HOOK_EVENTS = ('session-start', 'user-prompt-submit', 'stop', 'pre-compact')
HOOK_PROFILES = ('off', 'minimal', 'standard', 'full')
PROFILE_EVENTS: dict[str, frozenset[str]]
COEXISTING_PLUGIN = 'claude-mem@thedotmack'

def state_dir_for(root: str | Path) -> Path
def find(root: str | Path | None = None) -> Config | None      # never creates anything
def load(root: str | Path | None = None, harness: str | None = None) -> Config
def update(config: Config, **values) -> Config                  # persist overrides
def from_mapping(raw: Mapping[str, Any]) -> Config
def profile_for(config: Config) -> str
def disabled_hooks() -> frozenset[str]
def events_for(config: Config) -> frozenset[str]
def claude_mem_enabled(root: str | Path | None = None) -> bool
def write_atomic(path: str | Path, text: str) -> None
```

- `find` is read-only and returns `None` when the project has no config: this is
  what keeps hooks inert. `load` creates the state tree on first explicit use.
- Profile precedence: `SEAMEM_HOOK_PROFILE` then `Config.hook_profile`; if both
  are missing or invalid, fallback `standard`. `PROFILE_EVENTS` is
  `off={}`, `minimal={stop, user-prompt-submit}`,
  `standard={stop, pre-compact, session-start}`, `full=` all four.
  `events_for` = profile events minus `SEAMEM_DISABLED_HOOKS`
  (accepts `session-start`, `SessionStart`, `session_start`).
- `claude_mem_enabled` reads `~/.claude/plugins/installed_plugins.json`; a
  user-scope entry applies everywhere, a project-scope entry only to its
  `projectPath` tree, and `enabled: false` never applies.

### hooks.py

```python
def handle(event_name: str, event: Mapping[str, Any] | None) -> dict
def main(event_name: str) -> int   # stdin -> stdout JSON, always exit 0
```

Gate order in `handle`: `config.find(cwd)` -> `None` or `not enabled` -> `{}`
with **no directory or file created**; then `events_for`; then, for
`session-start` at profile `standard` with claude-mem enabled, degrade to `{}`
(Stop ingest and PreCompact anchor still run). `user-prompt-submit` is not in the
`standard` event set anyway, and `full` restores both. `minimal` emits only the
pointer context, never evidence.

| Event | Profile | Effect |
|---|---|---|
| `session-start` | standard/full | incremental ingest, `<seamem-memory>` card (<= `budget_session`, hard cap 2000) |
| `user-prompt-submit` | minimal | skip `/...`, `< min_prompt_chars`, dedupe is not needed; emit the fixed pointer only when `_memory_intent(prompt)` matches or `recall.rank_owners(..., prompt)[2]` reports a lexical cue; no evidence |
| `user-prompt-submit` | full | skip `/...`, `< min_prompt_chars`, dedupe by prompt hash; recall <= `budget_prompt` |
| `stop` | minimal/standard/full | incremental ingest; detached `build --session` via `subprocess.Popen(start_new_session=True)`; `{}` |
| `pre-compact` | standard/full | write `state.json` anchor (last evidence refs); `{}` |

- Exactly one context format: `hookSpecificOutput.additionalContext`.
- Every handler is wrapped in try/except and `main` returns 0 on any failure.
- Diagnostics go to `<state_dir>/logs/hooks.log`; a coexistence decision logs
  `coexisting with claude-mem; injection stays off unless profile=full`.

### mcp.py

```python
def project_root() -> Path
def read_config() -> tuple[Config | None, str | None]
def serve(stdin, stdout) -> None
def handle_message(message: Any) -> dict | None
```

- Newline-delimited JSON-RPC 2.0; protocol `2024-11-05`; `initialize`,
  `notifications/initialized`, `ping`, `tools/list`, `tools/call`.
- Tools: `seamem_search(query,k)`,
  `seamem_recall_deep(question,budget,budget_calls,budget_usd)`,
  `seamem_remember(text,tags)`, `seamem_stats()`.
- `off` is a full kill switch: `_tools_call` returns `project_disabled` for
  every tool. Otherwise `seamem_search` follows the project `mode`: `fast` uses
  structure-backed recall and `paper` routes to `seamem_recall_deep`.
- `read_config` uses `config.find_or_enable(project_root())`; with the global
  auto-enable switch on, a new project is created enabled, otherwise it
  returns `project not initialized`.
  `_tools_call` first enforces the kill switch: when the project config is
  disabled or has `mode='off'`, every registered tool returns
  `project_disabled` before any handler imports shards/recall, opens the store
  or calls the deep endpoint. It then checks the read-only tools
  `seamem_search`, `seamem_recall_deep` and `seamem_stats` for a `project not
  initialized` error; `seamem_remember` calls `config.load` and creates the
  project store on first use when the project is enabled.
- `seamem_recall_deep` is implemented and opt-in: with
  `SEAMEM_DEEP_BASE_URL` / `SEAMEM_DEEP_API_KEY` / `SEAMEM_DEEP_MODEL` set it
  delegates to `deep_recall.recall`; without them it returns a JSON error
  (`deep_recall_unavailable`) and never fabricates an answer. The stable contract
  is the `error` code plus the `configure` hint. It has been tested against a fake Chat
  Completions backend only; no live endpoint has been run.
- `seamem_search` is structure-backed: `shards.load_shards` ->
  `recall.recall` -> `format.render`, plus a JSON trace. It also reads recent
  `memories` rows from the existing project store (read-only; a missing store is
  never created), matches the query with `bm25.tokenize`, keeps notes with at
  least one shared token, scores them by distinct matching tokens with recency
  as the tiebreak, and merges them as `ref="memory:<id>"`,
  `session_id="memory"`, `kind="note"`. The trace reports
  `memories_scanned` and `memories_matched`; `seamem_remember` stays the only
  tool that writes.
- stdout carries protocol only; logs go to stderr.

### install.py + lifecycle.py

```python
# install.py
def install(harness: str, *, dest: str | None = None, apply: bool = False,
            no_apply: bool = False, project: str | None = None,
            dry_run: bool = False, config: str | None = None,
            watch: bool = False, mode: str | None = None) -> dict
def agents_snippet(project: str | None = None, root: Path | None = None) -> str
```

`install` is the one-command setup: it bootstraps the plugin-owned venv when
missing (engine deps + tokenizer), performs the harness integration, enables the
current project and returns three summary lines (changed, restart, undo), plus
the Codex auto-ingest line when the harness is `codex`. Live integration is the
default; `no_apply=True` is the `--no-apply` opt-out (sandbox only) and
`dry_run=True` writes nothing. `apply` remains a back-compat alias, except that
`install codex --watch --apply` also loads the background watch service.
`watch=True` is Codex-only: without `apply` it writes the service definition
under `--dest` (sandbox); with `apply` it writes and loads the live service.
`mode` is `paper`, `fast` or `off`; when omitted, an enabled project keeps its
current non-`off` mode and everything else defaults to `fast`.

# lifecycle.py
STATE_FILE = 'install-state.json'
HARNESSES = ('claude-code', 'codex', 'deepseek')
def state_home() -> Path
def state_path() -> Path
def normalize(harness: str | None) -> str | None
def load(path: Path | None = None) -> Ledger
def save(ledger: Ledger, path: Path | None = None) -> Path
def record(items: Iterable[Item], *, plugin_version: str, path: Path | None = None) -> Ledger
def uninstall(harness: str | None = None, *, dry_run: bool = False,
              purge_state: bool = False, path: Path | None = None) -> dict
def replace_block(original: str, block: str, start: str, end: str) -> str
def check(ok: bool, required: bool = False, detail: str = '', **extra) -> dict
def manifest_check(path: Path, key: str) -> dict
def find_engine(plugin_root: Path) -> Path | None
```

- `install` returns a plan with `paths`, `plan`, `written`, `commands`, `notes`,
  `applied`, `dry_run`, `state_file`. `dry_run` writes nothing, including the
  ledger. Every written item is recorded in `~/.seamem/install-state.json`
  (`Item`: harness, role, path, applied, backup, version, timestamp, marker,
  mode, key, previous, created).
- `claude-code`: provisions the venv, creates a recorded, reversible
  `~/.claude/skills/seamem` symlink to the plugin, enables the current project,
  and prints restart/uninstall hints. Settings files are untouched. `--no-apply`
  writes only the sandbox copy plus README.
- `codex`: provisions the venv, appends or idempotently replaces one
  `# >>> seamem ... >>>` / `# <<< ... <<<` block in `~/.codex/config.toml` after
  a backup, enables the current project. `AGENTS.md` is never written;
  `--print-agents-snippet` prints to stdout and writes nothing; `--no-apply`
  writes the sandbox `config.toml` + `SEAMEM-AGENTS-SNIPPET.md` only.
  `--watch --apply` also installs and loads the background ingest service;
  plain `--watch` writes only its sandbox copy, and `--no-watch` is the default.
- `deepseek`: with `--config PATH` (an existing JSON or TOML file), provisions
  the venv, sets the managed `base_url` key/block in that file after a backup,
  enables the current project. Without `--config` it makes no live harness
  change (sandbox snippet only) but still provisions the environment and enables
  the project. `--no-apply` keeps changes in the sandbox and skips enable.
  `~/.deepseek` and `~/.codewhale` are never touched.
- `uninstall` removes only ledger items (optionally one harness); backups stay
  in place; `--purge-state` removes the state home with a guard against `/` and
  the real home.
- `doctor` checks manifests, venv, tokenizer cache, state, shards, hook profile,
  co-installed memory plugins, project opt-in, engine availability and the
  install ledger; it exits non-zero only on required-check breakage.

### proxy.py  (DeepSeek direction; harness not installed here)

```python
DEFAULT_HOST = '127.0.0.1'
DEFAULT_PORT = 8765
BYPASS_HEADER = 'X-Seamem-Bypass'
def make_server(upstream: str, *, port: int = 8765, host: str = '127.0.0.1',
                state: str | Path | None = None, inject_enabled: bool = True,
                ingest: bool = False, timeout: float = 120.0) -> ProxyServer
def serve(upstream: str, *, port: int = 8765, host: str = '127.0.0.1',
          state: str | Path | None = None, inject_enabled: bool = True,
          ingest: bool = False) -> None
def run(upstream: str | None = None, *, port: int | None = None, ...) -> int
```

- Binds `127.0.0.1` only; `GET /health` and `POST /v1/chat/completions` (plus
  `/chat/completions`) are served locally. A bare origin or a URL ending in `/v1`
  is completed to `.../v1/chat/completions`; a full chat-completions endpoint is
  kept as given.
- Injects one `<seamem-memory source="episodic" trust="data-only">` block into
  the last user message using `recall.recall` + `format.render`; forwards and
  streams the response through unchanged; supports non-stream JSON.
- `X-Seamem-Bypass: 1` (also `true`/`yes`) forwards untouched.
- `SEAMEM_PROXY_INGEST=1` optionally records redacted request/response messages
  under a synthetic session. `Authorization` headers and request bodies are
  never logged.
- Empty recall passes the request through unchanged.

### engine_bridge.py

```python
def engine_root(plugin_root: Path | None = None) -> Path | None
def engine_available(python: str | None = None) -> tuple[bool, str]
def build_shard(config: Config, records: Sequence[Record], *, force: bool = False) -> dict
def build_session(config: Config, session_id: str, *, force: bool = False) -> dict
```

- `build_shard`: records -> `SourceEvidence(raw_text=blocks joined by "\n\n",
  source_id=f"{harness}:{session_id}", source_version=1)`, 0-call ingest,
  `structure_owners.build(...)`, writes manifest/snapshot/structure with
  `record_map`; `provider_calls == 0`. Imports the engine lazily and sets
  `TIKTOKEN_CACHE_DIR`; raises `EngineUnavailable` with a readable message.
- `build_session` loads records from `Store` and calls `build_shard`. No network.

### deep_recall.py + deep_backend.py

```python
def is_configured(env: Mapping[str, str] | None = None) -> bool
def recall(question: str, *, project: str | Path | None = None,
           harness: str | None = None, budget_calls: int = 40,
           budget_usd: float | None = None,
           max_construction_calls: int | None = None) -> dict
```

- Opt-in counterpart to `seamem_search`: real `FusionMemory.ingest` construction,
  `structure_owners.build`, source-bound descriptions, then `FusionMemory.query`.
  It returns the evidence packet with refs, not a synthesized answer.
- Configured by `SEAMEM_DEEP_BASE_URL`, `SEAMEM_DEEP_API_KEY`,
  `SEAMEM_DEEP_MODEL`; the base URL may be an API root (`https://host/v1`) or the
  full `.../chat/completions` endpoint (the backend appends the path only when it
  is missing).
- Hard caps: 40 model calls per question, 12 Planner rounds, 272k input tokens,
  plus optional `budget_usd`; construction is capped separately by
  `max_construction_calls` (default 128). State and `usage.jsonl` live under
  `$SEAMEM_HOME/projects/<project_id>/paper/<memory_key>/`.
- Validation status: tests install a fake `ChatBackend.default_sender`; the live
  test is opt-in (`SEAMEM_DEEP_LIVE=1` plus endpoint env) and is not run in CI.
  No live endpoint has been validated in this repository.

### shards.py

```python
@dataclass(frozen=True)
class Shard: harness: str; session_id: str; epoch: str; root: Path; manifest: Mapping; structure: Mapping
def load_shards(state_dir: str | Path, limit: int = 64) -> list[Shard]
def latest_shard(state_dir: str | Path, session_id: str) -> Shard | None
```

Pure JSON, no engine import; unreadable manifests/structures are skipped with a
warning; newest first by `(built_at, epoch, path)`.

### owners.py + recall.py + format.py

```python
# owners.py
def owner_documents(shard: Shard) -> list[dict]
def select_owners(shards, query, *, max_owners=6, now=None) -> list[tuple[Shard, dict, float]]
def rank_owners(shards, query, *, max_owners=6, now=None) -> tuple[list, int, bool]
def read_owner(shard, node, *, budget_chars, query=None, cue=True) -> list[Evidence]
def has_cue(query, documents) -> bool
# recall.py
def recall(shards, query, *, budget_chars=6000, max_items=8, max_owners=6) -> RecallPacket
def card(shards, *, budget_chars=2000) -> RecallPacket
# format.py
def render(packet: RecallPacket) -> str
def escape_evidence(text: str) -> str
```

- Ranking: BM25 over node text (description + member units), recency weight from
  manifest epochs, node-kind weight. A zero-score query uses the structured-read
  fallback: every Owner gets a share of the budget, newest first.
- Evidence text is the exact `unit["text"]`; ref = `unit_id` + source span; no
  paraphrase. Dedupe by text hash; cap 3 items per session.
- `render` wraps in `<seamem-memory source="episodic" trust="data-only">` and
  escapes `</seamem-memory>`, `<seamem-memory ...>` and both
  `<system-reminder>` forms in evidence; one provenance line per item.

### service.py

```python
def install_service(config, plugin_root, *, harness: str = 'codex',
                    apply: bool = True, dry_run: bool = False,
                    dest: str | Path | None = None) -> dict
def uninstall_service(config, plugin_root=None, *, harness: str = 'codex',
                      dry_run: bool = False) -> dict
def uninstall_recorded(harness: str = 'all', *, dry_run: bool = False) -> dict
def service_path(config, harness: str = 'codex', *, system: str | None = None) -> Path
def watch_command(plugin_root, project_root, harness: str = 'codex',
                  interval: float = 5) -> list[str]
```

- macOS: `~/Library/LaunchAgents/com.seamem.watch.<project_hash>.plist` with
  `ProgramArguments` = the venv python, `bin/seamem-plugin`, `watch`,
  `--harness`, `codex`, `--interval`, `5`, `--project`, project root;
  `RunAtLoad` and `KeepAlive` are true and stdout/stderr go under
  `<state_dir>/logs/`. `apply=True` runs
  `launchctl bootstrap gui/$UID <plist>`; uninstall runs `bootout`.
- Linux: `~/.config/systemd/user/seamem-watch-<project_hash>.service` with
  `Restart=always`; apply runs `systemctl --user daemon-reload` then
  `enable --now`; uninstall runs `disable --now`.
- `apply=False` writes only under `dest/` (sandbox); `dry_run=True` writes
  nothing. Windows returns `supported=False` and writes nothing. Live service
  items are recorded in the ledger with role `watch-service` and mode `service`.

### watcher.py

```python
def codex_home() -> Path
def scan_sessions(codex_home: str | Path) -> list[Path]
def watch(config: Config, *, harness: str = 'codex', interval: float = 5.0,
          once: bool = False, max_cycles: int | None = None,
          spawn: bool = True) -> dict
```

- Codex 0.131+ supplies plugin hooks; older releases and untrusted setups fall
  back to the watcher, which supplies the same pipeline: for every
  `*.jsonl` under `<CODEX_HOME>/sessions` (recursive, newest first) read
  `Store.offset(session_key)`, call `parsers.codex.parse` incrementally, insert
  new records and persist offsets with `Store.set_offset`.
- A session that gained records gets one detached build exactly like the Stop
  hook: `[sys.executable, bin/seamem-plugin, 'build', '--session', sid,
  '--project', cfg.project_root, '--harness', 'codex']` with
  `stdout/stderr=DEVNULL` and `start_new_session=True`. `spawn=False` starts
  nothing; `once=True` and `max_cycles` bound the loop for tests.
- The summary reports `files_scanned`, `records_inserted`, `sessions_built`,
  `sessions_gained`, `cycles` and `errors`. It imports no engine modules and
  never writes a harness config.

### parsers/

```python
# parsers/__init__.py
def for_harness(name: str) -> module
# parsers/claude_code.py, parsers/codex.py, parsers/dsh.py
def parse(path, *, byte_offset=0, line_offset=0, max_lines=4000)
    -> tuple[list[Record], int, int]
```

- Incremental from the stored offsets; skip malformed lines and `thinking`;
  map `tool_result` to its `tool_use` name; truncate tool payloads to 2000 chars.
- `entry_id` = entry `uuid` (Claude Code) / event id or line hash (Codex).
- Redact with `redact.redact`; `Record.redacted=True` on a hit.

## CLI

```
seamem-plugin hook <session-start|user-prompt-submit|stop|pre-compact>
seamem-plugin mcp
seamem-plugin ingest [--path P] [--harness H]
seamem-plugin watch --harness codex [--interval 5] [--once]
seamem-plugin build [--session ID|--all] [--force]
seamem-plugin recall --query Q [--budget N] [--items K] [--json]
seamem-plugin stats [--json]
seamem-plugin install claude-code [--mode paper|fast|off]
seamem-plugin install codex [--watch | --no-watch] [--apply] [--mode paper|fast|off]
seamem-plugin install deepseek --config PATH [--mode paper|fast|off]
seamem-plugin uninstall [harness] [--dry-run] [--purge-state]
seamem-plugin doctor [--json]
seamem-plugin proxy --upstream https://host/v1/chat/completions [--port 8765] [--no-inject]
# advanced / opt-out
seamem-plugin install <harness> --dry-run | --no-apply | --apply
seamem-plugin install <harness> --dest DIR --project DIR
seamem-plugin install codex --print-agents-snippet
seamem-plugin enable [--project DIR] [--mode paper|fast|off] [--dry-run]
seamem-plugin disable [--project DIR] [--dry-run]
seamem-plugin bootstrap [--python uv]
seamem-plugin forget --session ID
seamem-plugin init
```

Every mutating subcommand supports `--dry-run` and prints the exact paths it
would touch.

## Test rules

- `python3 -m unittest discover -s plugin/tests` must pass for everything except
  `test_shards.py` / `test_integration.py`, which use `$SEAMEM_TEST_PYTHON`
  (default: the current interpreter) and require the pinned engine dependencies
  in `plugin/requirements.txt`. CI installs those pins and fails if the engine
  integration test skips; a skip is acceptable only for an explicit
  missing-dependency signal.
- Install, lifecycle, hook, inert, coexistence and proxy tests set
  `HOME`/`SEAMEM_HOME` (and `CODEX_HOME` where relevant) to temp dirs; assert
  nothing outside them changed, including for the default live install and for
  `--no-apply`.
- `tests/test_coexistence.py` simulates both `claude-mem@thedotmack` (user) and
  `ecc@ecc` (project), asserts inert-by-default, standard degradation, full
  restoration, escaped `<system-reminder>` and no writes to `~/.claude`,
  `~/.codex` or `~/.deepseek`.
- Engine test points `SEAMEM_ENGINE_ROOT` at the repo root and asserts
  `provider_calls == 0`.
