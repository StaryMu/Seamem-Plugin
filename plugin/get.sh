#!/bin/sh
# SeaMem remote one-command installer.
# Usage: curl -fsSL https://raw.githubusercontent.com/StaryMu/Seamem-Plugin/main/plugin/get.sh | sh -s -- [harness] [install flags]
# Examples: ... | sh -s -- claude-code
#           ... | sh -s -- codex --watch --apply
#           ... | sh -s -- deepseek --config /path/to/config.json
# Fetches the repository into ~/.seamem/src (override SEAMEM_SRC/SEAMEM_REPO),
# then runs the checkout installer with every argument forwarded.
# uv is optional; without it the installer uses Python 3.12+ and venv pip.
# Set SEAMEM_INSTALL_UV=1 to try installing uv first.
set -eu

HARNESS=${1:-claude-code}
case "$HARNESS" in
    claude-code|codex|deepseek|dsh) ;;
    *) echo "usage: $0 [claude-code|codex|deepseek|dsh] [install flags]" >&2; exit 2 ;;
esac

command -v git >/dev/null 2>&1 || { echo "error: git is required" >&2; exit 1; }

SRC=${SEAMEM_SRC:-$HOME/.seamem/src}
# uv is optional. When asked, try it first but fall through to Python 3.12+.
if [ "${SEAMEM_INSTALL_UV:-0}" = "1" ] && [ ! -x "$SRC/plugin/.venv/bin/python" ] \
        && ! command -v uv >/dev/null 2>&1 && command -v curl >/dev/null 2>&1; then
    echo "installing uv from https://astral.sh/uv/ (optional)"
    curl -LsSf https://astral.sh/uv/install.sh | sh || true
    PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
    export PATH
fi

REPO_URL=${SEAMEM_REPO:-https://github.com/StaryMu/Seamem-Plugin.git}

if [ -d "$SRC/.git" ]; then
    echo "updating $SRC"
    git -C "$SRC" fetch --depth 1 origin
    git -C "$SRC" reset --hard FETCH_HEAD
else
    echo "fetching $REPO_URL -> $SRC"
    mkdir -p "$(dirname "$SRC")"
    git clone --depth 1 "$REPO_URL" "$SRC"
fi

exec "$SRC/plugin/install.sh" "$@"
