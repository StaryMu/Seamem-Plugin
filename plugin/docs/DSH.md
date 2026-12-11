# DeepSeek Harness (DSH) adapter

DSH is supported end to end: a transcript parser, an incremental watcher, an
MCP bundle and a Cordis plugin for `agent/pre-step` recall. DSH keeps one
session per archive at
`<DSH_HOME>/sessions/**/session.v4.jsonl.zstd` (`DSH_HOME` defaults to
`~/.dsh`). The parser reads these archives as memory evidence; it never writes
under `~/.dsh`. Only the installer edits one managed MCP entry there.

## Install

Run from the DSH workspace SeaMem should remember, or name it explicitly:

```bash
seamem-plugin install dsh --watch --apply --project <dsh-workspace>
```

What the command does:

1. provisions the plugin venv and dependencies (`zstandard`, `PyYAML`);
2. writes a sandbox patch at
   `~/.seamem/sandbox/dsh/seamem-dsh.patch.yml`;
3. installs `@seamem/dsh-plugin` into the desktop profile with
   `dsh plugin --profile desktop add <checkout>/dsh-plugin`;
4. appends two entries to `~/.dsh/profiles/desktop/cordis.patch.yml`, after a
   timestamped backup: the MCP client entry wrapped in
   `# >>> seamem mcp (managed) >>>` / `# <<< seamem mcp (managed) <<<`, and an
   id-targeted `seamem-dsh-memory` config block wrapped in
   `# >>> seamem dsh plugin (managed) >>>`. A missing file or an empty `[]` list
   is handled; an existing `id: mcp-seamem` entry is left alone;
5. validates the resulting YAML with `yaml.safe_load`; on failure it restores
   the backup and raises;
6. enables the project and, with `--watch --apply`, loads a launchd LaunchAgent
   or systemd user unit that runs `seamem-plugin watch --harness dsh`.

The Cordis plugin listens on `agent/pre-step`, runs `seamem-run recall` for the
latest user input and appends the returned `<seamem-memory>` block through
`createUserMessage`. The watcher remains the capture path. Restart DSH
afterwards so it loads the plugin and the MCP server. `install dsh --no-apply`
writes only the sandbox patch. `uninstall dsh` removes the plugin package, both
marked blocks, the sandbox patch and the watch service; every other entry stays
untouched.

## MCP, not the Anthropic Messages API

DSH uses MCP for tools, and MCP is a separate protocol from the model provider.
The SeaMem MCP server is a stdio client entry in DSH's config; it is unrelated
to whichever Anthropic Messages or OpenAI-compatible provider DSH uses. No
proxy rewrite or `base_url` change is needed for DSH. The separate `deepseek`
harness name remains only for legacy OpenAI-compatible proxy installs.

## Format and dependency

The archive is zstd-compressed, multi-frame JSONL. Decompression uses the
`zstandard` Python package. The import is lazy: importing
`seamem_plugin.parsers.dsh` succeeds without it, and `parse()` raises an
`ImportError` naming the missing package only when a DSH archive is actually
ingested. A frame that is still being appended is tolerated: the complete
decompressed prefix is parsed and the partial trailing line is left for the
next run.

## Incremental offsets

Compressed byte offsets do not identify line boundaries, so `parse()` always
returns `byte_offset = 0`. Progress is tracked with the second offset, the
number of newline-terminated **decompressed** lines consumed:

```python
records, _byte_offset, line_offset = dsh.parse(
    path, line_offset=line_offset, max_lines=4000)
```

The watcher persists `line_offset`, calls the parser with `byte_offset=0`, and
returns `new_line_offset`. Only newline-terminated lines are consumed, so an
in-flight append can be neither half-parsed nor parsed twice. A missing file or
an offset past the end returns no records and never moves the offset backwards.

The watcher scans `session.v4.jsonl.zstd` under `<DSH_HOME>/sessions`, groups
records by the DSH session id, and spawns one detached
`build --session <id> --project <root> --harness dsh` per session that gained
records. `--max-builds` (default 2) caps concurrent build subprocesses so a
first scan over many sessions does not thrash the machine.

## Event mapping

| DSH event | Record |
|---|---|
| `session` | none; supplies `session_id` (`id`, fallback: path stem), `cwd`, `createdAt` |
| `user/message` | `kind=user`, `speaker=user`, one record per `type=text` block in `data.content` |
| `assistant/message` text block | `kind=assistant`, `speaker=assistant` |
| `assistant/message` `tool-call` block | `kind=tool`, `speaker=<name>`, `text=<arguments>` |
| `tool/result` text block | `kind=tool`, `speaker=<name of matching call id>` (fallback `tool`) |
| anything else | skipped |

Skipped event types include `step/start`, `turn/start`, `turn/end`, `job/*`,
`permission/*`, `delivery-accepted`, `system/message` and the other
bookkeeping events.

Per record:

- `entry_id` is `dsh-<event seq>-<block index>`; both parts are stable across
  re-parses and across incremental windows.
- `seq` is the DSH event sequence number. Records produced from one multi-block
  message share it and are distinguished by the block index.
- `ts` is ISO-8601 UTC with millisecond precision, converted from the event
  `time` (epoch ms); `createdAt` is the fallback for events without `time`.
- `cwd` comes from the `session` event.
- `reasoning` blocks are never stored.
- Text is quoted exactly as written, with only edge whitespace trimmed.
- Tool arguments and tool-result text are truncated to 2000 characters.
- `seamem_plugin.redact.redact` runs on every record and sets `redacted`.
