#!/usr/bin/env bash
# Hardened manual A/B: native Claude Code vs the SeaMem plugin, on synthetic
# past sessions. Requires --yes; not run by CI.
#
# Both arms run inside one throwaway sandbox and get the same built-in tool
# policy: Read, Grep, Glob only, confined to the case workspace.
#   * --restricted removes Bash/PowerShell/REPL/WebFetch and confines the file
#     tools to the working directory, so the fixture transcripts and the plugin
#     checkout are not readable from the case.
#   * --permission-prompts none denies anything that would ask a question.
#   * native:  --strict-mcp-config (no MCP server at all)
#   * plugin:  --plugin-dir + exactly one allowed SeaMem MCP tool
#   * every plugin run gets a fresh copy of the seeded SEAMEM_HOME template, so
#     one answer cannot contaminate the next.
#   * --max-budget-usd bounds each run; --max-total-usd stops the matrix.
#
# Usage:
#   ANTHROPIC_AUTH_TOKEN=... ./run_ab.sh --yes [options]
#
# Options:
#   --repeats N        repeats of the 8 questions per arm (default 3)
#   --max-total-usd X  cumulative ceiling for the whole matrix (default 6)
#   --per-run-usd X    ceiling for one claude -p run (default 0.50)
#   --max-turns N      turn cap per run (default 10)
#   --run-timeout N    wall-clock cap per run in seconds (default 180)
#   --out DIR          results directory (default ./results/<UTC timestamp>)
#   --cleanup          delete the temporary sandbox at exit
#   -h, --help         show this help
#
# Nothing outside the sandbox and the results directory is written. The
# production HOME is only read for PATH discovery; HOME and CLAUDE_CONFIG_DIR
# are re-pointed per run, and no user settings or user plugins are loaded.

set -euo pipefail

HERE=$(CDPATH= cd -P "$(dirname "$0")" && pwd)
PLUGIN_ROOT=$(CDPATH= cd -P "$HERE/../.." && pwd)
FIXTURE="$HERE/fixture"
QUESTIONS="$FIXTURE/questions.jsonl"
TRANSCRIPTS="$FIXTURE/transcripts"
PROJECT_SRC="$FIXTURE/project"

CLAUDE=$(command -v claude || true)
PYTHON=$(command -v python3 || true)

usage() {
    awk 'NR == 1 { next } /^#/ { sub(/^# ?/, ""); print; next } { exit }' "$0"
}

YES=0
REPEATS=3
MAX_TOTAL_USD=6.0
PER_RUN_USD=0.50
MAX_TURNS=10
RUN_TIMEOUT=180
OUT=""
CLEANUP=0

while [ $# -gt 0 ]; do
    case "$1" in
        --yes) YES=1; shift ;;
        --repeats) REPEATS=${2:?--repeats needs a number}; shift 2 ;;
        --max-total-usd) MAX_TOTAL_USD=${2:?--max-total-usd needs a number}; shift 2 ;;
        --per-run-usd) PER_RUN_USD=${2:?--per-run-usd needs a number}; shift 2 ;;
        --max-turns) MAX_TURNS=${2:?--max-turns needs a number}; shift 2 ;;
        --run-timeout) RUN_TIMEOUT=${2:?--run-timeout needs a number}; shift 2 ;;
        --out) OUT=${2:?--out needs a directory}; shift 2 ;;
        --cleanup) CLEANUP=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "unknown argument: $1" >&2; usage >&2; exit 2 ;;
    esac
done

if [ "$YES" != 1 ]; then
    usage >&2
    exit 2
fi
[ -n "$CLAUDE" ] || { echo "claude not found on PATH" >&2; exit 2; }
[ -n "$PYTHON" ] || { echo "python3 not found on PATH" >&2; exit 2; }
[ -f "$PLUGIN_ROOT/.claude-plugin/plugin.json" ] || {
    echo "plugin root not found at $PLUGIN_ROOT" >&2; exit 2;
}
[ -f "$QUESTIONS" ] || { echo "questions not found: $QUESTIONS" >&2; exit 2; }
: "${ANTHROPIC_AUTH_TOKEN:?export ANTHROPIC_AUTH_TOKEN before running; the token is not stored}"

STAMP=$(date -u +%Y%m%d-%H%M%S)
if [ -z "$OUT" ]; then
    OUT="$HERE/results/$STAMP"
fi
if [ -e "$OUT/answers.jsonl" ]; then
    echo "refusing to overwrite $OUT/answers.jsonl; choose a new --out" >&2
    exit 2
fi
mkdir -p "$OUT"/{costs,exits,streams}
: > "$OUT/answers.jsonl"
: > "$OUT/runs.jsonl"

SANDBOX=$(mktemp -d "${TMPDIR:-/tmp}/seamem-memory-recall.XXXXXX")
PROJECT="$SANDBOX/project"
TEMPLATE="$SANDBOX/template-state"
RUN_STATES="$SANDBOX/states"
mkdir -p "$PROJECT" "$TEMPLATE" "$RUN_STATES" "$SANDBOX/homes" "$SANDBOX/cc" "$SANDBOX/tmp"
cp -R "$PROJECT_SRC/." "$PROJECT/"

# The case workspace must contain the plausible repo and nothing else.
if find "$PROJECT" -type f \( -name '*.jsonl' -o -name 'questions.*' -o -name 'answers.*' \) | grep -q .; then
    echo "case workspace contains eval artifacts; refusing to run" >&2
    find "$PROJECT" -type f >&2
    exit 2
fi

RUN_PATH="$(dirname "$CLAUDE"):$(dirname "$PYTHON"):/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"

# Tool name for a plugin loaded with --plugin-dir:
#   mcp__plugin_<plugin-name>_<server-name>__seamem_search
PLUGIN_NAME=$("$PYTHON" -c 'import json,sys;print(json.load(open(sys.argv[1]))["name"])' "$PLUGIN_ROOT/.claude-plugin/plugin.json")
SERVER_NAME=$("$PYTHON" -c 'import json,sys;print(next(iter(json.load(open(sys.argv[1]))["mcpServers"])))' "$PLUGIN_ROOT/.mcp.json")
PLUGIN_TOOL="mcp__plugin_${PLUGIN_NAME}_${SERVER_NAME}__seamem_search"
INSTALLED_TOOL="mcp__${SERVER_NAME}__seamem_search"

echo "sandbox:  $SANDBOX"
echo "results:  $OUT"
echo "plugin:   $PLUGIN_ROOT ($PLUGIN_NAME, MCP server $SERVER_NAME)"
echo "tool:     $PLUGIN_TOOL"

# --- seed one immutable template -------------------------------------------
seed_plugin() {
    SEAMEM_HOME="$TEMPLATE" "$PYTHON" "$PLUGIN_ROOT/bin/seamem-plugin" "$@"
}
for transcript in "$TRANSCRIPTS"/*.jsonl; do
    seed_plugin ingest --path "$transcript" --harness claude-code --project "$PROJECT" >/dev/null
done
seed_plugin build --project "$PROJECT" >/dev/null
seed_plugin enable --project "$PROJECT" >/dev/null
rm -f "$TEMPLATE"/projects/*/state.json
SEAMEM_HOME="$TEMPLATE" "$PYTHON" "$PLUGIN_ROOT/bin/seamem-plugin" stats --project "$PROJECT" > "$OUT/seed-stats.txt"
cat "$OUT/seed-stats.txt"

# --- question list ----------------------------------------------------------
"$PYTHON" - "$QUESTIONS" > "$OUT/questions.tsv" <<'PY'
import json, sys
for line in open(sys.argv[1], encoding='utf-8'):
    line = line.strip()
    if not line:
        continue
    row = json.loads(line)
    print(f"{row['id']}\t{row['question']}")
PY

# --- per-run state ----------------------------------------------------------
fresh_state() {
    local run_id=$1 state="$RUN_STATES/$1"
    rm -rf "$state"
    cp -R "$TEMPLATE/." "$state/"
    rm -f "$state"/projects/*/state.json
    "$PYTHON" - "$state" "$PROJECT" <<'PY'
import json, pathlib, sys
root = pathlib.Path(sys.argv[1])
project = str(pathlib.Path(sys.argv[2]).resolve())
for cfg in root.glob('projects/*/config.json'):
    data = json.loads(cfg.read_text(encoding='utf-8'))
    data['state_dir'] = str(cfg.parent)
    data['project_root'] = project
    cfg.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
PY
}

# --- one arm, one question --------------------------------------------------
run_one() {
    local arm=$1 qid=$2 rep=$3 question=$4
    local run_id="${arm}-${qid}-r${rep}"
    local home="$SANDBOX/homes/$run_id" cc="$SANDBOX/cc/$run_id" tmp="$SANDBOX/tmp/$run_id"
    local stream="$OUT/streams/$run_id.jsonl"
    mkdir -p "$home" "$cc" "$tmp"

    local -a cmd=(
        "$CLAUDE" -p "$question"
        --output-format stream-json --verbose --include-hook-events
        --no-session-persistence
        --model opus --effort max
        --max-budget-usd "$PER_RUN_USD" --max-turns "$MAX_TURNS"
        --restricted
        --tools "Read,Grep,Glob"
        --permission-prompts none
    )
    local -a envs=(
        HOME="$home"
        CLAUDE_CONFIG_DIR="$cc"
        TMPDIR="$tmp"
        LANG=en_US.UTF-8
        LC_ALL=en_US.UTF-8
        PATH="$RUN_PATH"
        ANTHROPIC_AUTH_TOKEN="$ANTHROPIC_AUTH_TOKEN"
    )
    if [ -n "${ANTHROPIC_BASE_URL:-}" ]; then
        envs+=(ANTHROPIC_BASE_URL="$ANTHROPIC_BASE_URL")
    fi

    if [ "$arm" = plugin ]; then
        fresh_state "$run_id"
        envs+=(
            SEAMEM_HOME="$RUN_STATES/$run_id"
            SEAMEM_HOOK_PROFILE=full
            SEAMEM_DISABLED_HOOKS=session-start,stop,pre-compact
            SEAMEM_PROJECT="$PROJECT"
        )
        cmd+=(
            --plugin-dir "$PLUGIN_ROOT"
            --allowedTools "Read,Grep,Glob,$PLUGIN_TOOL,$INSTALLED_TOOL"
        )
    else
        cmd+=(--strict-mcp-config)
    fi

    local rc=0
    if command -v timeout >/dev/null 2>&1; then
        ( cd "$PROJECT" && timeout "$RUN_TIMEOUT" env -i "${envs[@]}" "${cmd[@]}" ) > "$stream" 2>&1 || rc=$?
    elif command -v gtimeout >/dev/null 2>&1; then
        ( cd "$PROJECT" && gtimeout "$RUN_TIMEOUT" env -i "${envs[@]}" "${cmd[@]}" ) > "$stream" 2>&1 || rc=$?
    elif command -v perl >/dev/null 2>&1; then
        ( cd "$PROJECT" && perl -e 'alarm shift; exec @ARGV' "$RUN_TIMEOUT" env -i "${envs[@]}" "${cmd[@]}" ) > "$stream" 2>&1 || rc=$?
    else
        ( cd "$PROJECT" && env -i "${envs[@]}" "${cmd[@]}" ) > "$stream" 2>&1 || rc=$?
    fi
    printf '%s\n' "$rc" > "$OUT/exits/$run_id.txt"

    "$PYTHON" - "$stream" "$run_id" "$arm" "$qid" "$rep" "$question" "$OUT" "$rc" <<'PY'
import hashlib, json, os, sys

stream, run_id, arm, qid, rep, question, out, rc = sys.argv[1:9]
rep, rc = int(rep), int(rc)
init_model = None
tools, plugins, mcp_servers, models = [], [], [], []
tool_uses, tool_result_errors, assistant_text = [], [], []
injected_chars = 0
injected_sha = ''
bash_attempts = 0
bash_blocked = 0
result = None

for line in open(stream, encoding='utf-8', errors='replace'):
    line = line.strip()
    if not line:
        continue
    try:
        event = json.loads(line)
    except Exception:
        continue
    kind = event.get('type')
    if kind == 'system' and event.get('subtype') == 'init':
        init_model = event.get('model')
        tools = list(event.get('tools') or [])
        plugins = [p.get('name') for p in event.get('plugins') or []]
        mcp_servers = [m.get('name') for m in event.get('mcp_servers') or []]
    elif kind == 'system' and event.get('subtype') == 'hook_response':
        if event.get('hook_event') == 'UserPromptSubmit':
            raw = event.get('output') or event.get('stdout') or '{}'
            try:
                payload = json.loads(raw)
                context = (payload.get('hookSpecificOutput') or {}).get('additionalContext') or ''
                injected_chars = len(context)
                injected_sha = hashlib.sha256(context.encode('utf-8')).hexdigest()[:16] if context else ''
            except Exception:
                pass
    elif kind == 'assistant':
        message = event.get('message') or {}
        if message.get('model'):
            models.append(message['model'])
        for block in message.get('content') or []:
            if block.get('type') == 'text' and block.get('text'):
                assistant_text.append(block['text'])
            elif block.get('type') == 'tool_use':
                name = block.get('name') or ''
                tool_uses.append(name)
                if name == 'Bash':
                    bash_attempts += 1
    elif kind == 'user':
        for block in (event.get('message') or {}).get('content') or []:
            if not isinstance(block, dict) or block.get('type') != 'tool_result':
                continue
            content = block.get('content')
            text = content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)
            if block.get('is_error'):
                tool_result_errors.append(text[:300])
            if 'No such tool available: Bash' in text or 'Bash is disabled for this session' in text:
                bash_blocked += 1
    elif kind == 'result':
        result = event

if result is not None:
    subtype = str(result.get('subtype') or 'unknown')
    is_error = bool(result.get('is_error'))
    usage = result.get('usage') or {}
    turns = int(result.get('num_turns') or 0)
    output_tokens = int(usage.get('output_tokens') or 0)
    input_tokens = int(usage.get('input_tokens') or 0)
    cost = float(result.get('total_cost_usd') or 0.0)
    duration_ms = int(result.get('duration_ms') or 0)
    denials = result.get('permission_denials') or []
    errors = result.get('errors') or []
    answer = result.get('result') or ''
else:
    subtype, is_error = 'no_result', True
    turns = output_tokens = input_tokens = duration_ms = 0
    cost = 0.0
    denials, errors = [], []
    answer = '\n'.join(assistant_text)

if not answer:
    answer = '\n'.join(assistant_text)

served_model = models[-1] if models else init_model
bash_exposed = any(name == 'Bash' for name in tools)
mcp_exposed = any(str(name).startswith('mcp__') for name in tools)
policy_ok = (not bash_exposed) and not (arm == 'native' and mcp_exposed)

os.makedirs(os.path.join(out, 'costs'), exist_ok=True)
with open(os.path.join(out, 'costs', run_id + '.txt'), 'w', encoding='utf-8') as handle:
    handle.write(f'{cost:.8f}\n')

row = {
    'id': qid, 'arm': arm, 'rep': rep, 'run_id': run_id, 'question': question,
    'subtype': subtype, 'is_error': is_error, 'timed_out': rc in (124, 142, 143), 'turns': turns,
    'output_tokens': output_tokens, 'input_tokens': input_tokens,
    'cost_usd': round(cost, 8), 'duration_ms': duration_ms,
    'injected_chars': injected_chars, 'injected_sha': injected_sha,
    'tools_available': tools, 'plugins': plugins, 'mcp_servers': mcp_servers,
    'tool_uses': tool_uses, 'tool_result_errors': tool_result_errors,
    'mcp_search_calls': sum(1 for name in tool_uses if str(name).endswith('__seamem_search')),
    'bash_attempts': bash_attempts, 'bash_blocked': bash_blocked,
    'init_model': init_model, 'served_model': served_model,
    'policy_ok': policy_ok, 'permission_denials': denials, 'errors': errors,
    'exit_code': rc, 'stream': os.path.join(out, 'streams', run_id + '.jsonl'),
}
with open(os.path.join(out, 'runs.jsonl'), 'a', encoding='utf-8') as handle:
    handle.write(json.dumps(row, ensure_ascii=False) + '\n')

answer_row = {
    'id': qid, 'arm': arm, 'rep': rep, 'answer': answer,
    'subtype': subtype, 'turns': turns, 'output_tokens': output_tokens,
    'cost_usd': round(cost, 8), 'injected_chars': injected_chars,
    'tool_uses': tool_uses, 'served_model': served_model,
}
with open(os.path.join(out, 'answers.jsonl'), 'a', encoding='utf-8') as handle:
    handle.write(json.dumps(answer_row, ensure_ascii=False) + '\n')

print(f"  {run_id}: {subtype} turns={turns} out={output_tokens} "
      f"cost=${cost:.4f} inject={injected_chars} tools={len(tool_uses)} "
      f"policy_ok={policy_ok}")
PY
}

total_cost() {
    find "$OUT/costs" -type f -name '*.txt' -exec cat {} + 2>/dev/null \
        | awk '{sum += $1} END {printf "%.6f", sum + 0}'
}

ceiling_hit() {
    "$PYTHON" -c 'import sys; sys.exit(0 if float(sys.argv[1]) >= float(sys.argv[2]) else 1)' \
        "$(total_cost)" "$MAX_TOTAL_USD"
}

# --- run the matrix ---------------------------------------------------------
RUNS=0
TRUNCATED=0
for rep in $(seq 1 "$REPEATS"); do
    while IFS=$'\t' read -r qid question; do
        [ -n "$qid" ] || continue
        for arm in native plugin; do
            run_one "$arm" "$qid" "$rep" "$question"
            RUNS=$((RUNS + 1))
            if ceiling_hit; then
                echo "cost ceiling reached ($(total_cost) >= $MAX_TOTAL_USD); stopping" >&2
                TRUNCATED=1
                break 3
            fi
        done
    done < "$OUT/questions.tsv"
done

# --- manifest + score -------------------------------------------------------
"$PYTHON" - "$OUT" "$SANDBOX" "$PLUGIN_ROOT" "$HERE" "$CLAUDE" "$REPEATS" \
    "$MAX_TOTAL_USD" "$PER_RUN_USD" "$MAX_TURNS" "$RUN_TIMEOUT" "$RUNS" "$TRUNCATED" "$PLUGIN_TOOL" <<'PY'
import hashlib, json, os, platform, subprocess, sys

(out, sandbox, plugin_root, here, claude, repeats,
 max_total, per_run, max_turns, run_timeout, runs, truncated, plugin_tool) = sys.argv[1:14]

def tree_hash(root, skip=('.git', '__pycache__', '.venv', '.cache', 'results', 'node_modules')):
    digest = hashlib.sha256()
    for base, dirs, files in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d not in skip)
        for name in sorted(files):
            if name.endswith(('.pyc', '.sqlite', '.sqlite-wal', '.sqlite-shm')):
                continue
            path = os.path.join(base, name)
            digest.update(os.path.relpath(path, root).encode('utf-8'))
            with open(path, 'rb') as handle:
                digest.update(handle.read())
    return digest.hexdigest()

rows = [json.loads(line) for line in open(os.path.join(out, 'runs.jsonl'), encoding='utf-8') if line.strip()]
manifest = {
    'generated_at': subprocess.check_output(['date', '-u', '+%Y-%m-%dT%H:%M:%SZ']).decode().strip(),
    'platform': platform.platform(),
    'claude_version': subprocess.check_output([claude, '--version']).decode().strip(),
    'plugin_root': plugin_root,
    'plugin_tree_sha256': tree_hash(plugin_root),
    'fixture_tree_sha256': tree_hash(os.path.join(here, 'fixture')),
    'model_alias': 'opus',
    'effort': 'max',
    'base_url': os.environ.get('ANTHROPIC_BASE_URL', ''),
    'served_models': sorted({row.get('served_model') for row in rows if row.get('served_model')}),
    'repeats': int(repeats),
    'questions': 8,
    'runs_completed': int(runs),
    'truncated': bool(int(truncated)),
    'per_run_usd': float(per_run),
    'max_total_usd': float(max_total),
    'max_turns': int(max_turns),
    'run_timeout_seconds': int(run_timeout),
    'total_cost_usd': round(sum(float(row.get('cost_usd') or 0) for row in rows), 6),
    'timed_out_runs': sum(1 for row in rows if row.get('timed_out')),
    'tool_policy': {
        'both_arms': ['Read', 'Grep', 'Glob'],
        'restricted': True,
        'permission_prompts': 'none',
        'native_extra': ['--strict-mcp-config'],
        'plugin_extra': ['--plugin-dir', f'--allowedTools Read,Grep,Glob,{plugin_tool}'],
        'plugin_env': ['SEAMEM_HOME=<fresh copy per run>', 'SEAMEM_HOOK_PROFILE=full',
                       'SEAMEM_DISABLED_HOOKS=session-start,stop,pre-compact'],
    },
    'sandbox': sandbox,
    'results': out,
}
with open(os.path.join(out, 'manifest.json'), 'w', encoding='utf-8') as handle:
    json.dump(manifest, handle, indent=2, ensure_ascii=False)
    handle.write('\n')
print(json.dumps(manifest, indent=2, ensure_ascii=False))
PY

cat > "$OUT/commands.txt" <<EOF
# one native run (per question, per repeat)
cd <case-project>
env -i HOME=<fresh-home> CLAUDE_CONFIG_DIR=<fresh-config> TMPDIR=<fresh-tmp> \\
    LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PATH=<claude+python path> \\
    ANTHROPIC_AUTH_TOKEN=<env> [ANTHROPIC_BASE_URL=<env>] \\
  claude -p "<question>" \\
    --output-format stream-json --verbose --include-hook-events \\
    --no-session-persistence --model opus --effort max \\
    --max-budget-usd $PER_RUN_USD --max-turns $MAX_TURNS \\
    --restricted --tools "Read,Grep,Glob" --permission-prompts none \\
    --strict-mcp-config
# wall-clock cap per run: $RUN_TIMEOUT seconds (timeout/gtimeout/perl alarm)

# one plugin run
cd <case-project>
env -i HOME=<fresh-home> CLAUDE_CONFIG_DIR=<fresh-config> TMPDIR=<fresh-tmp> \\
    LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PATH=<claude+python path> \\
    ANTHROPIC_AUTH_TOKEN=<env> [ANTHROPIC_BASE_URL=<env>] \\
    SEAMEM_HOME=<fresh copy of seeded template> SEAMEM_HOOK_PROFILE=full \\
    SEAMEM_DISABLED_HOOKS=session-start,stop,pre-compact SEAMEM_PROJECT=<case-project> \\
  claude -p "<question>" \\
    --output-format stream-json --verbose --include-hook-events \\
    --no-session-persistence --model opus --effort max \\
    --max-budget-usd $PER_RUN_USD --max-turns $MAX_TURNS \\
    --restricted --tools "Read,Grep,Glob" --permission-prompts none \\
    --plugin-dir "$PLUGIN_ROOT" \\
    --allowedTools "Read,Grep,Glob,$PLUGIN_TOOL,$INSTALLED_TOOL"
# wall-clock cap per run: $RUN_TIMEOUT seconds (timeout/gtimeout/perl alarm)
EOF

"$PYTHON" "$HERE/score.py" "$OUT/answers.jsonl" "$QUESTIONS" --json "$OUT/score.json" | tee "$OUT/summary.txt"

echo
echo "answers: $OUT/answers.jsonl"
echo "runs:    $OUT/runs.jsonl"
echo "summary: $OUT/summary.txt"
echo "manifest:$OUT/manifest.json"
echo "sandbox: $SANDBOX (set --cleanup to remove)"

if [ "$CLEANUP" = 1 ]; then
    rm -rf "$SANDBOX"
    echo "sandbox removed"
fi
