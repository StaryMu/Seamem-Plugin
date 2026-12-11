#!/bin/sh
# SeaMem one-command installer.
# Usage: ./install.sh [claude-code|codex|deepseek] [install flags]
# The command provisions the plugin-owned .venv/tokenizer, writes the live
# integration with a backup, enables the current project, and prints restart +
# undo hints. Set SEAMEM_INSTALL_UV=1 to install uv automatically when missing.
set -eu

ROOT=$(CDPATH= cd -P "$(dirname "$0")" && pwd)
HARNESS=${1:-claude-code}

case "$HARNESS" in
    claude-code|codex|deepseek) ;;
    *) echo "usage: $0 [claude-code|codex|deepseek] [install flags]" >&2; exit 2 ;;
esac

UV_HINT='uv is required: install it with: curl -LsSf https://astral.sh/uv/install.sh | sh'
if [ ! -x "$ROOT/.venv/bin/python" ] && ! command -v uv >/dev/null 2>&1; then
    if [ "${SEAMEM_INSTALL_UV:-0}" = "1" ]; then
        command -v curl >/dev/null 2>&1 || { echo "$UV_HINT" >&2; exit 1; }
        echo "installing uv from https://astral.sh/uv/"
        curl -LsSf https://astral.sh/uv/install.sh | sh
        PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
        export PATH
        command -v uv >/dev/null 2>&1 || { echo "$UV_HINT" >&2; exit 1; }
    else
        echo "$UV_HINT" >&2
        exit 1
    fi
fi

exec "$ROOT/bin/seamem-run" install "$@"
