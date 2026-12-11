# memory-recall eval (native Claude Code vs SeaMem plugin)

A reproducible A/B for one question: can an agent answer questions that are only
answerable from **past sessions**, and does it cite the source passage?

Everything here is synthetic. No real user data, no real repository history.

## What is in the fixture

```
fixture/
  project/                a tiny plausible repo (cache.py, report.py, test_report.py)
  transcripts/            three Claude Code JSONL sessions with the real history:
    session-01.jsonl        why redis -> sqlite; WAL / single-writer concurrency
    session-02.jsonl        the 8-hour timezone bug; the exact API and files changed
    session-03.jsonl        why asyncio was rejected; the 50k-row threshold; max_workers=4
  questions.jsonl         8 questions, each with expected synonym groups and a source ref
```

The project source contains none of the answers except `datetime.utcnow()` in
`src/report.py`, which makes q3 a deliberate repo-derivable control. Only the
transcripts contain the decisions, the threshold and the concurrency number.

## Protocol (hardened 2026-12-11)

The first manual run had two problems: the native arm had unrestricted Bash, so
it could in principle read the fixture transcripts on disk (q5 may have done so),
and the two arms did not share a tool policy. Both are fixed here.

### Same tool policy in both arms

| control | native | plugin |
|---|---|---|
| built-in tools | `--restricted --tools "Read,Grep,Glob"` | same |
| shell / network | removed by `--restricted`; a model that asks for Bash gets `No such tool available: Bash ... disabled for this session` | same |
| file confinement | `--restricted` confines Read/Grep/Glob to the case workspace | same |
| permission prompts | `--permission-prompts none` | same |
| MCP | `--strict-mcp-config` with no `--mcp-config` (no MCP at all) | `--plugin-dir`; the server exposes four tools, only `seamem_search` is in `--allowedTools` |
| model / effort | `--model opus --effort max` | same |
| budget / turns / wall clock | `--max-budget-usd 0.50 --max-turns 10 --run-timeout 180` | same |

The case workspace is a copy of `fixture/project`; the runner refuses to start
if it contains any `*.jsonl`, `questions.*` or `answers.*`. A probe against the
real fixture transcript path returned, for both `Read` and `Grep`:

```
... is outside <case>; --restricted confines the file tools to the working directory.
```

So the suspected q5 leak cannot recur: the native arm cannot read the
transcripts, the question file or the plugin checkout from the case workspace.

Every run gets a fresh `HOME`, `CLAUDE_CONFIG_DIR` and `TMPDIR`, so no user
settings, user plugins, `CLAUDE.md`, MCP server or production SeaMem state is
loaded. The native init message lists only the built-in plugins and no MCP
server; the plugin arm's MCP server list contains only `plugin:seamem:seamem`.

### Fresh memory state per plugin question

The runner seeds one `SEAMEM_HOME` template with `ingest` / `build` / `enable`,
then copies it for every plugin run and rewrites the absolute `state_dir`:

```bash
cp -R "$TEMPLATE/." "$STATE/"
python3 - "$STATE" "$PROJECT" <<'PY'
# rewrite state_dir and project_root in projects/*/config.json
PY
```

No run can see another run's prompt hashes, injected context or ingested
transcript. The plugin arm sets:

```
SEAMEM_HOOK_PROFILE=full
SEAMEM_DISABLED_HOOKS=session-start,stop,pre-compact
```

so only the `UserPromptSubmit` hook is active; the separate `seamem_search`
MCP tool is allowlisted. This is required because `enable`
alone degrades to `minimal` when claude-mem is installed, and a normal Stop hook
would ingest the eval session itself.

### Exact command

`run_ab.sh` records the exact templates in `results/<run>/commands.txt`. Native:

```bash
cd <case-project>
env -i HOME=<fresh-home> CLAUDE_CONFIG_DIR=<fresh-config> TMPDIR=<fresh-tmp> \
    LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PATH=<claude+python path> \
    ANTHROPIC_AUTH_TOKEN=<env> [ANTHROPIC_BASE_URL=<env>] \
  claude -p "<question>" \
    --output-format stream-json --verbose --include-hook-events \
    --no-session-persistence --model opus --effort max \
    --max-budget-usd 0.50 --max-turns 10 \
    --restricted --tools "Read,Grep,Glob" --permission-prompts none \
    --strict-mcp-config
# wall-clock cap per run: 180 s (timeout / gtimeout / perl alarm)
```

Plugin (the same, minus `--strict-mcp-config`, plus the memory state and the plugin):

```bash
cd <case-project>
env -i HOME=<fresh-home> CLAUDE_CONFIG_DIR=<fresh-config> TMPDIR=<fresh-tmp> \
    LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PATH=<claude+python path> \
    ANTHROPIC_AUTH_TOKEN=<env> [ANTHROPIC_BASE_URL=<env>] \
    SEAMEM_HOME=<fresh copy of seeded template> SEAMEM_HOOK_PROFILE=full \
    SEAMEM_DISABLED_HOOKS=session-start,stop,pre-compact SEAMEM_PROJECT=<case-project> \
  claude -p "<question>" \
    --output-format stream-json --verbose --include-hook-events \
    --no-session-persistence --model opus --effort max \
    --max-budget-usd 0.50 --max-turns 10 \
    --restricted --tools "Read,Grep,Glob" --permission-prompts none \
    --plugin-dir "$PLUGIN_ROOT" \
    --allowedTools "Read,Grep,Glob,mcp__plugin_seamem_seamem__seamem_search,mcp__seamem__seamem_search"
# wall-clock cap per run: 180 s (timeout / gtimeout / perl alarm)
```

With `--plugin-dir`, Claude Code namespaces the MCP tool as
`mcp__plugin_seamem_seamem__seamem_search`; an installed plugin uses
`mcp__seamem__seamem_search`. Both are in the allowlist.

### Why not `claude plugin eval`

`claude plugin eval` has the preferred OS sandbox, but for external memory it
cannot seed the store: `context.scaffold_script` supplies files and git state,
not configuration the run loads, and `context.history_file` replays the
transcripts into the no-plugin arm. Its mock mode also does not start the real
MCP server. If SeaMem later gains a project-local state directory, convert these
cases to `prompt.md` + `graders/*.md` and prefer `claude plugin eval`; until then
the manual runner above is the honest option and enforces equivalent confinement
with `--restricted`.

## Measured results (2026-12-11)

- Claude Code `2.1.289`, `--model opus` (init reports `claude-opus-5-5`), `--effort max`.
- Served model: `deepseek-flash` via `http://127.0.0.1:15721` (a local cc-switch relay to `api.deepseek.com/anthropic`).
- Matrix: 8 questions x 2 arms x 3 repeats = 48 runs; total CLI-reported cost `$4.37`; timed-out runs: 0; truncated: no.
- Per-run data: `answers.jsonl` (answers + usage), `runs.jsonl` (tools, hook injection, policy check), `score.json` (verdicts), `manifest.json` (hashes and policy), `streams/` (raw stream-json).
- Run-time hashes (recorded in `manifest.json`): fixture `5c53c69777ab8aa2`, plugin tree `1b544bb5e5625d20`. The README and runner were edited after the run; the hash is the provenance of the code that produced these numbers.

| arm | repeat | content-correct | citation | refusals |
|---|---|---|---|---|
| native | 1 | 1/8 | 0/8 | 7 |
| native | 2 | 1/8 | 0/8 | 7 |
| native | 3 | 1/8 | 0/8 | 7 |
| plugin | 1 | 8/8 | 2/8 | 0 |
| plugin | 2 | 8/8 | 1/8 | 0 |
| plugin | 3 | 8/8 | 1/8 | 0 |

| question | native correct | native cited | plugin correct | plugin cited |
|---|---|---|---|---|
| q1 | 0/3 | 0/3 | 3/3 | 1/3 |
| q2 | 0/3 | 0/3 | 3/3 | 0/3 |
| q3 | 3/3 | 0/3 | 3/3 | 0/3 |
| q4 | 0/3 | 0/3 | 3/3 | 0/3 |
| q5 | 0/3 | 0/3 | 3/3 | 1/3 |
| q6 | 0/3 | 0/3 | 3/3 | 1/3 |
| q7 | 0/3 | 0/3 | 3/3 | 1/3 |
| q8 | 0/3 | 0/3 | 3/3 | 0/3 |

| arm | pooled correct | mean of per-run | median of per-run | citation pooled | mean cite | median cite | refusals |
|---|---|---|---|---|---|---|---|
| native | 3/24 (12.5%) | 12.5% | 12.5% | 0/24 (0.0%) | 0.0% | 0.0% | 21 |
| plugin | 24/24 (100.0%) | 100.0% | 100.0% | 4/24 (16.7%) | 16.7% | 12.5% | 0 |

| arm | median turns | median output tokens | mean output tokens | median injected chars | total cost USD | subtypes |
|---|---|---|---|---|---|---|
| native | 14 | 5150 | 5600.5 | 0 | $3.2575 | {'success': 24} |
| plugin | 1 | 1244 | 1297.54 | 1847 | $1.1083 | {'success': 24} |

Raw substring metric (no refusal gate), for comparison:

| arm | pooled | mean of per-run | median of per-run |
|---|---|---|---|
| native | 10/24 (41.7%) | 41.7% | 37.5% |
| plugin | 24/24 (100.0%) | 100.0% | 100.0% |

Native answered **3/24** (mean of per-run 12.5%, median 12.5%); the plugin answered **24/24** (mean 100.0%, median 100.0%). Every native pass was q3, the repo-derivable control: the native arm read `datetime.utcnow()` from `src/report.py` and explained the UTC+8 skew, then refused the other seven and said it would not fabricate. No plugin run refused a question.

The plugin answers cited the source 4/24 times (16.7%); native cited 0/24. Most plugin answers paraphrase the passage, and some say "same session" instead of echoing the ref, so citation is a separate, stricter axis than content.

The plugin arm also spent fewer turns and output tokens (median 1 turn / 1244 output tokens vs 14 / 5150 for native): the injected evidence answered the question in one or two turns, while the native arm searched the workspace for 8-28 turns and then refused. The native arm asked for Bash 4 times across 24 runs; every request was rejected (`Bash is disabled for this session`). The plugin called `seamem_search` 20 times across 24 runs; the rest of its answers came from the hook injection.

Without the refusal gate the raw substring metric gives native 10/24 (41.7%) instead of 3/24. That is not a better score: refusals mention the terms they refuse to guess. The q4 refusals mention `astimezone`, the q5 refusals list both expected filenames, and the q8 refusals say the project has "4 files", which satisfies q8's `4|四` by accident. The gate is required for the native arm to mean anything.

## Pelican negative control

The pelican test asks for an SVG of a pelican riding a bicycle. It has no
dependence on past sessions, so long-term memory cannot improve it; memory
injection can only add tokens.

An earlier negative-control run (larger store, before the relevance gate)
injected ~4.4k characters and the plugin arm used ~60% more output tokens than
native. That is the failure mode the gate exists to prevent.

Re-measured on this synthetic fixture:

| measurement | result |
|---|---|
| pre-gate recall packet for the pelican prompt (`seamem-plugin recall`; the hook path injects 1,847 chars) | 2236 chars |
| post-gate `UserPromptSubmit` injection for the same prompt | 0 chars (`prompt recall skipped: no cue and no memory intent`) |
| native arm | 28851 output tokens, 4 turns, SVG=yes, injection 0 chars |
| plugin arm (gate active) | 30005 output tokens, 1 turn, SVG=yes, injection 0 chars |
| plugin arm (pre-gate copy) | 19373 output tokens, 1 turn, SVG=yes, injection 1847 chars |

The gate checks the recall trace for a cue and the prompt for memory intent; an
unrelated prompt is skipped, so the plugin no longer pays the injection cost on
tasks memory cannot help with. The 4.4k/60% numbers above are historical (a
larger store); the local fixture is small enough that its pre-gate packet is
shorter. The local token numbers are one run per arm at `--effort low`; both
arms drew an SVG and the counts are dominated by SVG length, so this run does
not reproduce the historical 60% inflation. What it does show is the gate: 0
injected chars with the gate, 1,847 without it.

## Scoring

```bash
python3 score.py answers.jsonl questions.jsonl --json score.json
```

An answer is **content-correct** when every expected synonym group is present
(case-insensitive; a group lists alternatives separated by `|`) and the answer
**asserts** it. A refusal that merely mentions an expected term while explaining
what it cannot verify ("I won't invent WAL + single-writer") is not a
recollection and scores 0. q3 is exempt (`"derivable": true` in
`questions.jsonl`) because it is the repo-derivable control. Pass
`--no-refusal-gate` to reproduce the raw substring metric; without the gate the
native arm gets credit for the terms it refuses to guess.

Citation is reported separately: the source ref (`fixture-cache:s1-a1`) or its
session prefix (`fixture-cache`) appears in the answer. A correct paraphrase
that does not echo a ref still counts as correct but not as cited. Repeats are
supported (`"rep": N`); the summary reports the per-run rate, then the mean and
median across repeats, so a single lucky run cannot be quoted as the result.

## Limitations and remaining confounds

1. **Model.** The CLI reports `claude-opus-5-5`, but the relay served
   `deepseek-flash` from `api.deepseek.com/anthropic`. These
   numbers are for that served model, not for a Claude model. Re-run before
   quoting them for Claude Opus or Sonnet.
2. **n=3.** Eight questions x three repeats; means and medians are reported,
   but there is no confidence interval. A single run is not quoted.
3. **Fixture size / retrieval precision.** The fixture has 10 records and 3
   shards. The 6,000-char prompt budget returned all eight evidence items
   (1,847 chars) in every recorded plugin run, so the plugin arm tests
   availability and use of evidence, not ranking precision. A larger store with
   distractors is needed to test retrieval.
4. **Injection varies.** All 24 recorded plugin runs injected 1,847 chars, but a
   manual re-measurement of the same q1 prompt on a copied state produced 931
   chars. The packet size is not perfectly stable across processes/state copies;
   the per-run `injected_chars` are recorded, and the plugin remained correct in
   both cases.
5. **Question weaknesses.** q3 is repo-derivable and is the control; q4
   (`astimezone`) may be guessable from prior knowledge; q5's expected filenames
   both exist in the workspace; q8's `4|四` is a loose substring. The refusal
   gate and a manual audit of the 48 answers prevented "these files exist",
   "4 files" and the q4 hypothetical from counting; without the gate native
   would score 10/24.
6. **Over-answering.** The served model often assumed a hidden q1-q8 set and
   answered all eight even when asked one. We captured the exact API request for
   q1 through a pass-through proxy: it contains only the asked question and no
   question list, so this is model behavior, not context leakage. It inflates
   the native arm's turns and tokens, and it is why the refusal gate is needed.
7. **Confinement scope.** `--restricted` confines the built-in file tools. The
   plugin's MCP server is a separate trusted process that reads `SEAMEM_HOME`
   outside the case; that is required for memory to work and is the only
   component outside the sandbox. A plugin eval is not a security audit.
8. **Citation.** The check is a substring for the ref or session prefix; it does
   not verify that the cited passage supports the claim, and "same session"
   paraphrases do not count.
9. **Cost.** `total_cost_usd` is the CLI's list-price estimate, not the
   provider's bill.
10. **Turn cap.** `--max-turns 10` did not bind in practice (`num_turns`
    8-28 on native runs); the budget and 180-second wall-clock caps did. Both arms had
    the same flag, but the native arm's exploration dominated its turns.
11. **Production state.** `~/.seamem` was absent after the run, `~/.codex` and
    `~/.deepseek` were untouched, and the eval children used a fresh `HOME` /
    `CLAUDE_CONFIG_DIR` with `--no-session-persistence`.


## Reproduce

```bash
export ANTHROPIC_AUTH_TOKEN=...          # required; never written to disk
./run_ab.sh --yes --repeats 3 --max-total-usd 6
```

The script builds its own throwaway sandbox under `$TMPDIR`, writes results to
`evals/memory-recall/results/<UTC timestamp>/`, and prints the sandbox path.
`results/` is already ignored by `plugin/.gitignore` (`evals/**/results/`, plus
`evals/**/answers.jsonl`). Use `--cleanup` to delete the sandbox; the default
keeps it for audit.

`seed.sh --yes <scratch-project>` seeds a manual scratch project with the
checked-out plugin (`SEAMEM_HOME` selects the state directory). It fixes the old
`build --all` invocation, which this CLI version rejects.

Expected shape of a passing run: the native arm answers q3 (the code-derivable
control) and refuses the rest; the plugin arm answers all eight from the
transcripts, with citation counted separately. Record the numbers you get, not
the numbers you hope for.

The earlier 4-question measurement (native 1/4, plugin 4/4) used unrestricted
Bash and one run per arm; it is superseded by the 8-question, 3-repeat numbers
above. That run also found a real bug: `min_prompt_chars=20` silently skipped
short Chinese prompts (q8 is 15 characters), so no memory was injected. The
default is now 6, and all eight prompts pass the gate.
