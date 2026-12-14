# Deep-path robustness

The deep path (`seamem-plugin deep`) is **opt-in**. It needs a configured
OpenAI-compatible endpoint and an existing store, it spends real provider
calls, and it is not an install smoke test. The fast path and `doctor` checks
remain the install verification surface.

## Store-size guard

Paper construction materializes every stored record before the first model
call, so its local build volume grows with the whole store, not with the number
of model calls. Two limits are checked before records are materialized:

- `SEAMEM_DEEP_MAX_RECORDS` (default `100000`): maximum stored record count.
- `SEAMEM_DEEP_MAX_CHARS` (default `268435456`, 256 million characters): maximum total source
  characters across the selected records.

Exceeding either limit raises `DeepRecallTooLarge` before any model call runs.
The error reports the observed record count and character total, the limit that
was crossed, and the remedies: scope the run (`--max-sessions`, `--since`),
ingest less history, or, deliberately, set `SEAMEM_DEEP_ALLOW_LARGE=1`. That
override disables the guard for an explicit `seamem-plugin deep` CLI run and
logs a warning; it does not change `--max-construction-calls`. MCP calls ignore
the environment variable: pass `allow_large: true` on one
`seamem_recall_deep` call instead. Automatic paper-mode `seamem_search` always
refuses, so a routine agent search cannot start a full-store build.

`--max-construction-calls` caps model calls only. It does not bound the local
descriptor and source volume; this guard does.

Field report (a measured report from one deployment, not a CI benchmark): on a
store with 539,918 records, full-store paper construction wrote about 537MB of
descriptor and about 74MB of sources before the first model call. Fast mode is
unaffected, because it never runs paper construction.

## Scoped construction

Full paper construction reads the entire project store. To build over a
bounded subset instead, scope the deep run:

```bash
seamem-plugin deep --query "why did we replace redis with sqlite?" \
  --project . --max-sessions 500 --since 2026-01-01T00:00:00Z
```

- `--max-sessions N` limits construction to at most `N` stored sessions.
- `--since ISO8601` keeps only sessions at or after the given timestamp.
- The `seamem_recall_deep` MCP tool accepts the same scope (`max_sessions`,
  `since`).

Scoped construction is **not** full-history paper construction: the memory is
built from, and answers over, only the selected subset. The applied scope is
recorded in the construction receipt, and different scopes produce different
memory keys, so each scope stores its own paper artifacts under
`$SEAMEM_HOME/projects/<project_id>/paper/<memory_key>/`.

Scoping is the recommended remedy for a large main store: keep the main store
on `fast` mode and run paper deep only on a smaller, scoped subset. `--since`
filters `records.ts` (the real transcript timestamp); `--max-sessions` orders by
each session's newest record. `sessions.started_at` is import time for a
bulk-imported store and is deliberately not used.

## gzip provider responses

Some local OpenAI-compatible gateways ignore `Accept-Encoding` and always
return gzip. Deep requests now send `Accept-Encoding: identity`, and the HTTP
sender decompresses a reply when either condition holds:

- the raw body starts with the gzip magic bytes `1f 8b`;
- the `Content-Encoding` response header contains `gzip`.

Decompression happens before JSON parsing. Truncated bodies (gzip `EOFError`,
`http.client.IncompleteRead`) are treated as transient and follow the existing
retry/backoff path; HTTP status handling is unchanged.

## Spine schema retries

The paper binder for description windows requires a JSON object with exactly
two keys, `gist` and `entities`. If the model returns markdown fences, prose,
extra keys, an empty gist, or malformed entity values, the transport retries
the same request with one added user message that states the exact required
shape. Fenced JSON is stripped before parsing; a valid object is returned to
the paper binder as canonical JSON text.

- Env var: `SEAMEM_DEEP_SCHEMA_RETRIES`
- Default: `2` retries after the first attempt (3 provider calls maximum)
- Range: clamped to `0..5`
- Scope: only `descriptions/<context_id>/<window_id>` calls. Merge
  (`/merge/`) and field (`/field/`) stages are never schema-retried and keep
  their binders; they only get fence stripping.
- Counting: retries are real provider calls. `PaperCalls.schema_retries`
  counts them and the construction record reports
  `descriptions.schema_retries`.

When every attempt fails, the raw assistant text and the logical stage are
written to:

```
<state>/paper/<memory_key>/invalid/<safe-stage-name>.json
```

The artifact contains `stage`, `reason`, and `raw_response` only; no prompts,
messages, or API keys are written. Construction then raises
`PaperConstructionError` with the stage, the last validation reason, and the
artifact path. Deep construction fails closed rather than producing a memory
from an unvalidated response.

## Soft deadline and phase boundaries

`SEAMEM_DEEP_MAX_SECONDS` sets an opt-in wall-clock budget. It is a soft
deadline: checks run at phase boundaries, and a request that is already in
flight is never interrupted.

Construction checks the budget between its local phases: sources, ingest,
structure and descriptions. Crossing it there stops the build before the next
phase starts and raises `DeepRecallError` naming the phase. A single monolithic
local step still cannot be interrupted while it runs, and an in-flight model
call always finishes.

Outside construction, checks remain at records load, paper-module load,
construction end and Planner/Reader end. The question phase keeps its broader
boundary: if Planner/Reader crosses the budget, all remaining Planner/Reader
calls (up to the 40-call question cap) still run before the failure is
reported. This is not a per-request timeout; `SEAMEM_DEEP_TIMEOUT` bounds one
HTTP request.

## Interrupted builds

Construction artifacts are published atomically, and the completion receipt
(`COMPLETE.json`) is written last, after every artifact hash is recorded. A
build that stops at a phase boundary leaves no restorable memory, so the next
run rebuilds that memory key instead of restoring a partial one.

## Construction limits

- `--max-construction-calls` (CLI): construction call ceiling, default `128`.
  It applies to ingest plus description calls, including schema retries.
- `SEAMEM_DEEP_INPUT_TOKENS`: per-request input token ceiling, default and
  hard cap `272000`, matching the paper configuration. The effective limit is
  the minimum of this value and the paper profile's `input_limit`.

These limits are unchanged from the paper configuration; deep recall does not
raise or bypass them. They bound model calls only. The local build volume is
bounded separately by `SEAMEM_DEEP_MAX_RECORDS` and `SEAMEM_DEEP_MAX_CHARS`.
