# Privacy

SeaMem is local-first. This file states what is stored, what leaves the machine
and how to delete it.

## What is stored

- `~/.seamem/` (override `SEAMEM_HOME`): project config, the SQLite transcript
  index, `remember.jsonl` notes, structure shards, hook dedupe/anchors, hook logs
  and `install-state.json`.
- Nothing is stored inside a project unless you pass an explicit `--dest` to an
  install command.
- Secrets found in transcripts (API keys, bearer tokens, private keys, `.env`
  assignments) are replaced with `<redacted>` before storage.

## What leaves the machine

- Nothing in `fast` mode: recall, MCP tools and hooks make zero model calls and
  no network requests. `paper` mode is opt-in and sends stored transcript text
  to the OpenAI-compatible endpoint configured through `SEAMEM_DEEP_*`. `off`
  mode makes no calls.
- The local proxy is opt-in and only runs while you start it. It forwards to the
  upstream URL you pass; `Authorization` headers and request bodies are never
  logged. `SEAMEM_PROXY_INGEST=1` additionally stores redacted request/response
  pairs locally.
- No telemetry, no account, no usage reporting.

## What is never written

Hooks never write `~/.claude`, `~/.codex` or `~/.deepseek`. The one-command
installer writes the live integration, backing up existing shared config files
first: the recorded, reversible `~/.claude/skills/seamem` symlink, a managed block in
`~/.codex/config.toml`, or the managed entry in the DeepSeek config named by
`--config`. `install --no-apply` keeps everything under
`~/.seamem/sandbox/<harness>`. `AGENTS.md`, `CLAUDE.md`, `MEMORY.md`,
`settings.json` and `enabledPlugins` are never edited.

## Deletion

- `seamem-plugin forget --session ID` deletes one session and its records.
  Already-built shards are not garbage-collected; delete the matching
  `~/.seamem/projects/<id>/shards/...` directory or purge state.
- `seamem-plugin uninstall [harness]` removes only ledger-recorded paths and
  keeps backups.
- `seamem-plugin uninstall --purge-state` removes the whole state home (guarded
  against `/` and the real home directory).
