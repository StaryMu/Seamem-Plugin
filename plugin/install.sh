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
# curl is always bounded with --max-time. The piped installer is additionally
# wrapped in timeout/gtimeout when one exists; on a stock macOS without either
# the installer script itself can still block, so uv stays purely optional.
if [ "${SEAMEM_INSTALL_UV:-0}" = "1" ] && [ ! -x "$ROOT/.venv/bin/python" ] \
        && ! command -v uv >/dev/null 2>&1 && command -v curl >/dev/null 2>&1; then
    echo "installing uv from https://astral.sh/uv/ (optional; curl is bounded)"
    UV_TIMEOUT=${SEAMEM_UV_DOWNLOAD_TIMEOUT:-120}
    case $UV_TIMEOUT in
        ''|*[!0-9]*) UV_TIMEOUT=120 ;;
        *) [ "$UV_TIMEOUT" -gt 0 ] 2>/dev/null || UV_TIMEOUT=120 ;;
    esac
    UV_LIMIT=''
    if command -v timeout >/dev/null 2>&1; then
        UV_LIMIT=timeout
    elif command -v gtimeout >/dev/null 2>&1; then
        UV_LIMIT=gtimeout
    fi
    if [ -n "$UV_LIMIT" ]; then
        curl -LsSf --max-time "$UV_TIMEOUT" https://astral.sh/uv/install.sh \
            | "$UV_LIMIT" "$((UV_TIMEOUT + 30))" sh || true
    else
        curl -LsSf --max-time "$UV_TIMEOUT" https://astral.sh/uv/install.sh | sh || true
    fi
    PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
    export PATH
fi

exec "$ROOT/bin/seamem-run" install "$@"
