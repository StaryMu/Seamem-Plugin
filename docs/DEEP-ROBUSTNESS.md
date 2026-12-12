# Deep-path robustness

The deep path (`seamem-plugin deep`) is **opt-in**. It needs a configured
OpenAI-compatible endpoint and an existing store, it spends real provider
calls, and it is not an install smoke test. The fast path and `doctor` checks
remain the install verification surface.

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

## Soft deadline

`SEAMEM_DEEP_MAX_SECONDS` sets an opt-in wall-clock budget. It is a soft
deadline: checks run only between phases (after records load, after paper
modules load, after construction, and after Planner/Reader), and in-flight
requests are never interrupted. If construction crosses the budget, all of its
remaining calls (up to `--max-construction-calls`, default `128`) still run
before the next check fails; if the question phase crosses it, all remaining
Planner/Reader calls (up to the 40-call question cap) still run. The failure is
reported as `DeepRecallError` naming the phase. This is not a per-request
timeout; `SEAMEM_DEEP_TIMEOUT` bounds one HTTP request.

## Construction limits

- `--max-construction-calls` (CLI): construction call ceiling, default `128`.
  It applies to ingest plus description calls, including schema retries.
- `SEAMEM_DEEP_INPUT_TOKENS`: per-request input token ceiling, default and
  hard cap `272000`, matching the paper configuration. The effective limit is
  the minimum of this value and the paper profile's `input_limit`.

These limits are unchanged from the paper configuration; deep recall does not
raise or bypass them.
