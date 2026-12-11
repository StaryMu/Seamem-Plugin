#!/bin/sh
# SeaMem remote one-command installer.
# Usage: curl -fsSL https://raw.githubusercontent.com/StaryMu/Seamem-Plugin/main/plugin/get.sh | sh -s -- [harness] [install flags]
# Examples: ... | sh -s -- claude-code
#           ... | sh -s -- codex
#           ... | sh -s -- deepseek --config /path/to/config.json
# Fetches the repository into ~/.seamem/src (override SEAMEM_SRC/SEAMEM_REPO),
# then runs the checkout installer with every argument forwarded.
set -eu

HARNESS=${1:-claude-code}
case "$HARNESS" in
    claude-code|codex|deepseek) ;;
    *) echo "usage: $0 [claude-code|codex|deepseek] [install flags]" >&2; exit 2 ;;
esac

command -v git >/dev/null 2>&1 || { echo "error: git is required" >&2; exit 1; }
command -v uv  >/dev/null 2>&1 || { echo "error: uv is required (https://docs.astral.sh/uv/)" >&2; exit 1; }

REPO_URL=${SEAMEM_REPO:-https://github.com/StaryMu/Seamem-Plugin.git}
SRC=${SEAMEM_SRC:-$HOME/.seamem/src}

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
