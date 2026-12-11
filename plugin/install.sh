#!/bin/sh
# SeaMem one-command installer.
# Usage: ./install.sh [claude-code|codex|deepseek] [install flags]
# The command provisions the engine venv/tokenizer, writes the live integration
# with a backup, enables the current project, and prints restart + undo hints.
set -eu

ROOT=$(CDPATH= cd -P "$(dirname "$0")" && pwd)
HARNESS=${1:-claude-code}

case "$HARNESS" in
    claude-code|codex|deepseek) ;;
    *) echo "usage: $0 [claude-code|codex|deepseek] [install flags]" >&2; exit 2 ;;
esac

exec "$ROOT/bin/seamem-run" install "$@"
