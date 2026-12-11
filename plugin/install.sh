#!/bin/sh
# SeaMem one-command installer.
# Usage: ./install.sh [claude-code|codex|deepseek|dsh] [install flags]
# The command provisions the plugin-owned .venv/tokenizer, writes the live
# integration with a backup, enables the current project, and prints restart +
# undo hints. uv is optional: without it the installer uses Python 3.12+ and
# the venv's own pip. Set SEAMEM_INSTALL_UV=1 to try installing uv first.
set -eu

ROOT=$(CDPATH= cd -P "$(dirname "$0")" && pwd)
HARNESS=${1:-claude-code}

case "$HARNESS" in
    claude-code|codex|deepseek|dsh) ;;
    *) echo "usage: $0 [claude-code|codex|deepseek|dsh] [install flags]" >&2; exit 2 ;;
esac

# uv is optional. When asked, try it first but fall through to Python 3.12+.
if [ "${SEAMEM_INSTALL_UV:-0}" = "1" ] && [ ! -x "$ROOT/.venv/bin/python" ] \
        && ! command -v uv >/dev/null 2>&1 && command -v curl >/dev/null 2>&1; then
    echo "installing uv from https://astral.sh/uv/ (optional)"
    curl -LsSf https://astral.sh/uv/install.sh | sh || true
    PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
    export PATH
fi

exec "$ROOT/bin/seamem-run" install "$@"
