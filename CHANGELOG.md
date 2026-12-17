# Changelog

## 2.2.10 — 2026-12-17

- Credit Zian Zhao under his GitHub account (@Nemon336) once, instead of
  listing Nemon336 as a separate contributor; AUTHORS keeps the three paper
  authors.
- Correct the paper venue in CITATION.cff, docs/PAPERS.md and START-HERE to
  ACL Rolling Review (ARR); ICLR 2027 was a historical directory name.

## 2.2.9 — 2026-12-14

- Scope deep construction by real transcript time: `--since` filters
  `records.ts` and `--max-sessions` orders by each session's newest record.
  Bulk-imported stores stamp every session with the import time, which made the
  old `sessions.started_at` filter select the whole store.

## 2.2.8 — 2026-12-14

- Make `seamem_stats` count shard manifests instead of loading every shard
  structure (1.0s on a 1,991-shard store).
- Bound fast search/recall to a shard window: 4 on a normal store, 1 when the
  store has more than 200 shards; `SEAMEM_SEARCH_MAX_SHARDS` overrides it.

## 2.2.7 — 2026-12-14

- Make MCP deep recall ignore a process-wide `SEAMEM_DEEP_ALLOW_LARGE`.
  `seamem_recall_deep` now requires an explicit per-call `allow_large: true`
  to bypass the build guard; the CLI keeps the environment override.

## 2.2.6 — 2026-12-14

- Clarify the automatic paper-mode search guard message: it no longer suggests
  `SEAMEM_DEEP_ALLOW_LARGE=1`, which that path deliberately ignores. The
  override is only for an explicit `seamem-plugin deep` / `seamem_recall_deep`.

## 2.2.5 — 2026-12-14

- Automatic paper-mode `seamem_search` no longer honors
  `SEAMEM_DEEP_ALLOW_LARGE`. The override remains available to an explicit
  `seamem-plugin deep` / `seamem_recall_deep` call, so a routine search cannot
  start a full-store build and block the serial MCP server.

## 2.2.4 — 2026-12-13

- Fix `UserPromptSubmit` timeouts on very large shard trees: the pointer now
  counts manifests cheaply and skips the Owner lexical scan above
  `SEAMEM_HOOK_POINTER_MAX_SHARDS` (default 200), using memory-intent words only.

## 2.2.3 — 2026-12-12

- Guard paper construction before records are materialized:
  `SEAMEM_DEEP_MAX_RECORDS` (default 100000) and `SEAMEM_DEEP_MAX_CHARS`
  (default 268435456, 256 MiB) raise `DeepRecallTooLarge` with the observed
  count or size, the limit and remedies; `SEAMEM_DEEP_ALLOW_LARGE=1` overrides
  the guard and warns.
- Add scoped construction: `seamem-plugin deep --max-sessions N` and
  `--since ISO8601`, also exposed by the `seamem_recall_deep` MCP tool. The
  scope is recorded in the construction receipt; different scopes produce
  different memory keys. This is bounded-subset construction, not full-history
  paper construction.
- Make construction interruptible at phase boundaries (sources / ingest /
  structure / descriptions) through `SEAMEM_DEEP_MAX_SECONDS`, and publish
  construction artifacts atomically so an interrupted build is never restored
  as complete.
- Document the size guard, scoped construction and interruption behavior in
  `docs/DEEP-ROBUSTNESS.md` and the four READMEs.

## 2.2.2 — 2026-12-12

- Docs-only: move the paper cost-vs-quality figure section to the top of both
  READMEs so it is the first thing after the one-line intro.

## 2.2.1 — 2026-12-12

- Docs-only: add the paper's MemoryAgentBench cost-vs-quality figure
  (Overall score against total tokens, log scale, three backbones) to both
  READMEs, linked from the plugin README Evals section.

## 2.2.0 — 2026-12-12

- Add three selectable per-project retrieval modes: `paper`, `fast` (default)
  and `off`, stored as `mode` in the project `config.json`.
- Add `--mode paper|fast|off` to `install` and `enable`; `disable` sets the
  project to `off`.
- In `paper` mode, route `seamem_search` to the paper Planner/Reader path and
  keep hooks pointer-only, with no fast BM25 evidence; `fast` mode keeps BM25
  search and injection; `off` makes hooks no-ops and makes every MCP tool
  refuse with `project_disabled`.
- Keep the base install minimal; paper extras stay optional behind
  `seamem-plugin bootstrap --paper`.
- Document the paper's measured cost: 230.1M tokens over 2,071 questions
  (about 111k per question on average), not a per-question guarantee.
- Bound installer network steps with git fetch/clone/download timeouts and a
  tarball fallback; add `SEAMEM_OFFLINE`, `SEAMEM_SKIP_UPDATE`, `SEAMEM_SRC`,
  `SEAMEM_REPO` and `SEAMEM_TARBALL_URL` controls.
- Bound bootstrap phases with `SEAMEM_BOOTSTRAP_TIMEOUT` and skip redundant
  work for an existing venv, a cached tokenizer and installed paper extras; a
  tokenizer network failure is now a warning.
- Handle gzip OpenAI-compatible responses in the deep path, add bounded spine
  schema retries (`SEAMEM_DEEP_SCHEMA_RETRIES`) and a soft
  `SEAMEM_DEEP_MAX_SECONDS` deadline.
- Recommend `seamem-plugin doctor` as the install smoke test;
  `seamem-plugin deep` is not an install check.
