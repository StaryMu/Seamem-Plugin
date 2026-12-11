> Paper reproduction branch. The harness plugin lives on `main`.

# SeaMem: Structured Evidence Access for Long-Term Agent Memory

This repository contains the code for SeaMem, a memory system for long-horizon LLM agents, and the
pipeline used to evaluate it on [MemoryAgentBench](https://huggingface.co/datasets/ai-hyz/MemoryAgentBench) (MAB).

SeaMem keeps the history intact and organizes it into scopes (**Owners**). Reads inside an Owner
deliver a few precise original records; a **Planner** follows cues across Owners; a **structured read**
gives every Owner a share of the reading budget when the question carries no usable cue. The Reader
always receives original source text; generated descriptions are used only for routing.

## Layout

```text
seamem.py          command line: verify, build, query
prepare_mab.py     rebuild the MAB inputs from the official parquet files
runner.py          memory construction and question answering over the engine
transport.py       OpenAI-compatible Chat Completions client: retries, rate limits, accounting, resume
scoring.py         MAB scoring (official scorer functions + LLM judge requests)
configs/           one file per backbone (model, limits, prices)
data/membership.json   the 2,071 MAB questions used in the paper (coordinates and hashes only)
engine/
  fusion/          parallel component implementation: evidence contracts, Owners, Families,
                   controller, Reader; the CLI uses its request/wire views and backend bridge
  delta/           Planner extensions (periodic planning, residual topology, state ingest);
                   only quality_repair is on the default restore path
  harness/         profile binding, kernel loading
  structure/       source-structure overlay, survey, retrieval view, catalog delivery
  bridge/          restore a built memory into the query stage
  frozen/          functions executed by name (request wire format, scorer glue, description protocol)
  vendor/          bundled kernels, MAB scorer files (MIT, see licenses/), and the
                   hash-pinned reference query stage
tests/             offline tests (no provider calls)
```

## Where the code runs

`seamem.py build` executes the hash-pinned reference stage in `engine/vendor/query_stage`; every
file is checked against `engine/vendor/query_stage_manifest.json` before import. `seamem.py query`
restores those snapshots and swaps in the baseline profile runtime
(`engine/harness/profiles/baseline/runtime_022.py`), which swaps in its own runtime class and four
semantic modules and resolves its other imports to the vendored stage.

`engine/fusion/runtime.py` is a parallel implementation of the same contracts. The CLI imports
`engine/fusion` for the request and wire views (`request_views`, `wire_reference_view`), the
provider bridge (`adapters._BackendBridge`), `semantic`, `residual` and `frozen`, but never
instantiates its `FusionMemory`; read the vendored stage and the baseline runtime for the
executing path. Most `engine/delta` extensions are likewise not wired into `seamem.py`; only
`delta.quality_repair.restore_declared_policy` runs, during snapshot restore.

## Install

Python 3.12. The pinned versions in `requirements.txt` are the ones used for the paper runs.

```bash
python3.12 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python -B seamem.py verify
python -B tests/test_transport.py
python -B tests/test_offline.py
```

The first run downloads the `o200k_base` tokenizer into `token-cache/`.

## Data

Download the four MemoryAgentBench parquet files (revision `7ea0669`) from Hugging Face, then:

```bash
python -B prepare_mab.py --parquet /path/to/MemoryAgentBench
```

This writes `data/cases/` (one file per question) and `data/memories/<id>/` (source text, structure
windows) for the 2,071 questions and 124 histories in `data/membership.json`, and checks every
question against the SHA-256 recorded there. No benchmark text is stored in this repository.

## Run

Set the provider endpoint and keys (any OpenAI-compatible Chat Completions endpoint):

```bash
export SEAMEM_BASE_URL=...  SEAMEM_API_KEY=...              # backbone (construction, Planner, Reader)
export SEAMEM_JUDGE_BASE_URL=...  SEAMEM_JUDGE_API_KEY=...  # judge (gpt-5.4) for LongMemEval and summarization
```

Copy a config, fill in your prices and rate limits, then build the memories once and answer the questions:

```bash
cp configs/gpt-5.4-mini.json configs/local.json
python -B seamem.py build --config configs/local.json --memory work/memory --execute
python -B seamem.py query --config configs/local.json --memory work/memory --run work/run-1 --pilot --execute
python -B seamem.py query --config configs/local.json --memory work/memory --run work/run-1 --execute
```

Without `--execute` each command prints a zero-call plan. `--pilot` answers five questions per task
(70 in total); the full run reuses them and refuses to start unless a complete 70-question
`PILOT.json` already exists in the same run directory. Re-running the same command resumes:
completed calls are reused by request hash and never paid twice. Results are written to
`work/run-1/RESULTS.json`.

## Reproducibility notes

* The paper reports three runs on gpt-5.4-mini (reasoning effort medium) and one run each on
  gpt-5-mini and deepseek-flash; the judge is gpt-5.4. LLM outputs vary between runs.
* Owner construction clusters TF-IDF vectors with scikit-learn k-means. Its floating-point results can
  differ across operating systems and thread settings, which moves some Owner boundaries and therefore
  changes some requests. Use the pinned versions in `requirements.txt` and set `OMP_NUM_THREADS=1`
  (multi-threaded k-means can give different Owners from one run to the next) to stay as close as
  possible to the paper runs.
* Each question is capped at 40 model calls and 12 Planner rounds; the input limit is 272,000 tokens.
* `seamem.py verify` reports installed versions that differ from `requirements.txt`; it does not
  fail on differences.
* This distribution is a source snapshot, not a git checkout, so there is no commit history in
  `public/` to diff against.

## Baselines

The reproduced systems were run from their official code at these versions (settings in the paper's appendix):

| System | Code | Version |
|---|---|---|
| RAPTOR | MemoryAgentBench adapter | `455306d` |
| HippoRAG 2 | MemoryAgentBench adapter (reference repo OSU-NLP-Group/HippoRAG `e37fba2`) | `455306d` |
| REMem | intuit-ai-research/REMem | `d87840b` |
| LightMem | zjunlp/LightMem | `8449d57` |
| A-MEM | agiresearch/A-mem | `ceffb86` |
| Infini Memory | infinigence/Infini-Memory | `v0.3.6-rc1` (`3375293`) |

## License

Code in this repository is released under the MIT License (see `LICENSE`). Files under
`engine/vendor/mab*` come from MemoryAgentBench (MIT); see `licenses/`.

## Citation

The paper is **SeaMem: Structured Evidence Access for Long-Term Agent Memory** by
Zian Zhao, Mingxing Mu and Lu Mi: [arXiv:2612.13756](https://arxiv.org/abs/2612.13756).
It is also an ICLR 2027 submission under review.

```bibtex
@article{zhao2026seamem,
  title   = {SeaMem: Structured Evidence Access for Long-Term Agent Memory},
  author  = {Zhao, Zian and Mu, Mingxing and Mi, Lu},
  journal = {arXiv preprint arXiv:2612.13756},
  year    = {2026},
  url     = {https://arxiv.org/abs/2612.13756}
}
```

---

## Harness plugin

**New here?** Start with [docs/START-HERE.md](docs/START-HERE.md): the project's
origin, measured results, what changes after install, and how to use it.

`plugin/` is the sidecar: past session transcripts are built into SeaMem
structure shards and recalled as original text with provenance. Current install
and usage docs are in [plugin/README.md](plugin/README.md); [README.plugin.md](README.plugin.md)
is the original design document, kept as history.

One command per harness, run from the project SeaMem should remember:

```
# without a checkout: fetch into ~/.seamem/src, then install
curl -fsSL https://raw.githubusercontent.com/StaryMu/Seamem-Plugin/main/plugin/get.sh | sh -s -- claude-code

# from a checkout
plugin/install.sh claude-code        # or: plugin/bin/seamem-plugin install claude-code
plugin/bin/seamem-plugin install codex
plugin/bin/seamem-plugin install deepseek --config PATH
```

`seamem-plugin` below is shorthand for `plugin/bin/seamem-plugin` in a checkout;
the installer does not add a global command to `PATH`.

Each command provisions the plugin venv on first run (engine dependencies and
tokenizer; `uv` must be on PATH), writes the live integration (existing shared
config files are backed up first), enables SeaMem for the current project, and
prints changed/restart/undo hints. There is no separate bootstrap, enable or
apply step.

MCP tools (`seamem_search`, `seamem_recall_deep`, `seamem_remember`,
`seamem_stats`) are the default surface. Hooks run per project and per profile
(`off|minimal|standard|full`; default `minimal` = Stop ingest plus a short
~58-token pointer on memory-intent or lexical-cue prompts, with no evidence
injected). `standard` adds the SessionStart card and PreCompact anchor; `full`
adds per-prompt evidence recall. When `claude-mem@thedotmack` is enabled,
`standard` loses its injection surfaces (Stop ingest and the PreCompact anchor
still run) and only `full` restores injection.

Opt-out and inspection tools (`--dry-run`, `--no-apply`,
`--print-agents-snippet`, `bootstrap`, `enable`/`disable`, `--dest`) are optional,
not required steps. Codex writes only a managed block in `~/.codex/config.toml`
after a backup; `AGENTS.md` is never touched. The DeepSeek proxy is a runtime
service: `seamem-plugin proxy --upstream https://api.example.com/v1/chat/completions --port 8765`.
A bare origin or a URL ending in `/v1` is normalized to
`.../v1/chat/completions`; a full chat-completions URL is kept as given.

`seamem-plugin doctor` checks the install; `seamem-plugin uninstall <harness>` is
the one-command undo. Managed paths and backups are recorded in
`~/.seamem/install-state.json`. Deep recall is implemented and opt-in
(`seamem-plugin deep`, MCP `seamem_recall_deep`, configured with `SEAMEM_DEEP_*`);
without an endpoint it returns `deep_recall_unavailable`. It has been validated
with a fake Chat Completions backend only; a live endpoint has not been run.
There is no telemetry.

See [plugin/README.md](plugin/README.md) for tools, profiles, privacy notes and limits.

Note: on case-insensitive filesystems (`readme.md` == `README.md`), so the plugin design
document uses `README.plugin.md` instead of a second lowercase readme.
