#!/bin/sh
# Seed the fixture history into a scratch project. Requires --yes.
#
# State goes to $SEAMEM_HOME (default ~/.seamem); point it at a throwaway
# directory for evals:
#   SEAMEM_HOME=/tmp/seamem-eval-state ./seed.sh --yes /tmp/seamem-eval-project
#
# Uses the checked-out plugin if present, so the code under test is what gets
# seeded; falls back to seamem-plugin on PATH.
set -eu
if [ "${1:-}" != "--yes" ]; then
    echo "usage: $0 --yes /path/to/scratch-project" >&2
    exit 2
fi
TARGET=${2:?scratch project path required}
HERE=$(CDPATH= cd -P "$(dirname "$0")" && pwd)
BIN="$HERE/../../bin/seamem-plugin"
if [ -f "$BIN" ]; then
    run_plugin() { python3 "$BIN" "$@"; }
else
    run_plugin() { seamem-plugin "$@"; }
fi
for transcript in "$HERE"/fixture/transcripts/*.jsonl; do
    run_plugin ingest --path "$transcript" --harness claude-code --project "$TARGET"
done
run_plugin build --project "$TARGET"
run_plugin enable --project "$TARGET"
echo "seeded: $TARGET"
echo "state:  ${SEAMEM_HOME:-$HOME/.seamem}"
