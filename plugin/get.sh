#!/bin/sh
# SeaMem remote one-command installer.
# Usage: curl -fsSL https://raw.githubusercontent.com/StaryMu/Seamem-Plugin/main/plugin/get.sh | sh -s -- [harness] [install flags]
# Examples: ... | sh -s -- claude-code
#           ... | sh -s -- codex --watch --apply
#           ... | sh -s -- deepseek --config /path/to/config.json
# Fetches the repository into ~/.seamem/src (override SEAMEM_SRC/SEAMEM_REPO),
# then runs the checkout installer with every argument forwarded.
#
# Slow or filtered networks must not hang the installer:
#   * git fetch/clone are bounded; a failed fetch keeps the existing checkout
#     untouched (never reset) and only warns;
#   * a successful fetch advances only a clean checkout, so local edits survive;
#   * a failed clone falls back to a bounded codeload tarball download that is
#     extracted in a temp directory and moved into place only when complete;
#   * SEAMEM_OFFLINE=1 never touches the network and requires a checkout;
#   * SEAMEM_SKIP_UPDATE=1 keeps an existing checkout as-is.
# Progress lines carry UTC timestamps so a supervising agent can see the phase.
#
# Environment:
#   SEAMEM_SRC                 checkout path (default ~/.seamem/src)
#   SEAMEM_REPO                git URL (default GitHub StaryMu/Seamem-Plugin)
#   SEAMEM_TARBALL_URL         archive override (default codeload main tarball)
#   SEAMEM_OFFLINE=1           no network at all; reuse an existing checkout
#   SEAMEM_SKIP_UPDATE=1       do not fetch an existing checkout
#   SEAMEM_GIT_FETCH_TIMEOUT   seconds for git fetch (default 30)
#   SEAMEM_GIT_CLONE_TIMEOUT   seconds for git clone (default 120)
#   SEAMEM_DOWNLOAD_TIMEOUT    seconds for the tarball download (default 180)
#   SEAMEM_UV_DOWNLOAD_TIMEOUT seconds for the optional uv download (default 120)
#   SEAMEM_INSTALL_UV=1        try the optional uv installer first (bounded)
# uv is optional; without it the installer uses Python 3.12+ and venv pip.
set -eu

HARNESS=${1:-claude-code}
case "$HARNESS" in
    claude-code|codex|deepseek|dsh) ;;
    *) echo "usage: $0 [claude-code|codex|deepseek|dsh] [install flags]" >&2; exit 2 ;;
esac

SRC=${SEAMEM_SRC:-$HOME/.seamem/src}
REPO_URL=${SEAMEM_REPO:-https://github.com/StaryMu/Seamem-Plugin.git}
TARBALL_URL=${SEAMEM_TARBALL_URL:-https://codeload.github.com/StaryMu/Seamem-Plugin/tar.gz/refs/heads/main}
TARBALL_API_URL='https://api.github.com/repos/StaryMu/Seamem-Plugin/tarball/main'

log() {
    printf '[%s] get: %s\n' "$(date -u '+%H:%M:%SZ' 2>/dev/null || echo '--:--:--')" "$*" >&2
}

warn() {
    log "warning: $*"
}

positive_int() { # $1=value $2=default
    case ${1:-} in
        ''|*[!0-9]*) printf '%s\n' "$2" ;;
        *) if [ "$1" -gt 0 ] 2>/dev/null; then printf '%s\n' "$1"; else printf '%s\n' "$2"; fi ;;
    esac
}

flag_on() { # $1=value
    case ${1:-} in
        1|true|TRUE|yes|YES|on|ON) return 0 ;;
        *) return 1 ;;
    esac
}

have() { command -v "$1" >/dev/null 2>&1; }

# Bounded network phases: a China/slow link used to retry git for minutes.
FETCH_TIMEOUT=$(positive_int "${SEAMEM_GIT_FETCH_TIMEOUT:-}" 30)
CLONE_TIMEOUT=$(positive_int "${SEAMEM_GIT_CLONE_TIMEOUT:-}" 120)
DOWNLOAD_TIMEOUT=$(positive_int "${SEAMEM_DOWNLOAD_TIMEOUT:-}" 180)
UV_TIMEOUT=$(positive_int "${SEAMEM_UV_DOWNLOAD_TIMEOUT:-}" 120)

# Run a command with a hard ceiling. POSIX sh has no timeout builtin, so use
# the system tool when present and otherwise a small watchdog subshell (which
# can only stop the direct child, not any grandchildren it spawned).
run_with_timeout() {
    limit=$1
    shift
    if have timeout; then
        if timeout "$limit" "$@"; then return 0; else return $?; fi
    fi
    if have gtimeout; then
        if gtimeout "$limit" "$@"; then return 0; else return $?; fi
    fi
    "$@" &
    child=$!
    ( sleep "$limit"; kill -TERM "$child" 2>/dev/null || true; sleep 2; kill -KILL "$child" 2>/dev/null || true ) &
    watchdog=$!
    status=0
    wait "$child" || status=$?
    kill "$watchdog" 2>/dev/null || true
    wait "$watchdog" 2>/dev/null || true
    return "$status"
}

checkout_usable() {
    [ -f "$SRC/plugin/install.sh" ]
}

# A previous run may have left an empty directory or an unrelated path. Never
# delete unknown data: move it aside and tell the operator.
prepare_destination() {
    if [ -e "$SRC" ]; then
        if [ -z "$(ls -A "$SRC" 2>/dev/null || true)" ]; then
            rmdir "$SRC" 2>/dev/null || true
        else
            backup="$SRC.bak.$(date -u '+%Y%m%d%H%M%S' 2>/dev/null || echo $$)"
            warn "$SRC exists but is not a SeaMem checkout; moving it to $backup"
            if ! mv "$SRC" "$backup"; then
                echo "error: cannot move $SRC aside; set SEAMEM_SRC to a writable path" >&2
                exit 1
            fi
        fi
    fi
    mkdir -p "$(dirname "$SRC")"
}

tarball_urls() {
    if [ -n "${SEAMEM_TARBALL_URL:-}" ]; then
        printf '%s\n' "$SEAMEM_TARBALL_URL"
    else
        printf '%s\n' "$TARBALL_URL"
        printf '%s\n' "$TARBALL_API_URL"
    fi
}

download_from_tarball() {
    if ! have curl; then
        echo "error: fetching SeaMem needs git or curl; install one and retry" >&2
        return 1
    fi
    tmp=$(mktemp -d "${TMPDIR:-/tmp}/seamem-get.XXXXXX") || {
        echo "error: cannot create a temporary directory for the download" >&2
        return 1
    }
    archive="$tmp/source.tar.gz"
    extracted=''
    urls_file="$tmp/urls.txt"
    tarball_urls > "$urls_file"
    while IFS= read -r url; do
        [ -n "$url" ] || continue
        log "downloading $url (timeout ${DOWNLOAD_TIMEOUT}s)"
        if ! curl -fL --connect-timeout 15 --max-time "$DOWNLOAD_TIMEOUT" \
                --retry 2 --retry-delay 2 --retry-max-time "$DOWNLOAD_TIMEOUT" \
                -o "$archive" "$url"; then
            warn "download failed or timed out for $url"
            continue
        fi
        if ! tar -tzf "$archive" >/dev/null 2>&1; then
            warn "$url did not return a readable tar.gz archive"
            continue
        fi
        if tar -tzf "$archive" 2>/dev/null | grep -Eq '(^/|(^|/)\.\.(/|$))'; then
            warn "$url contains absolute or parent-traversal paths; refusing to extract"
            continue
        fi
        rm -rf "$tmp/extract"
        mkdir -p "$tmp/extract"
        if ! tar -xzf "$archive" -C "$tmp/extract"; then
            warn "could not extract the archive from $url"
            continue
        fi
        extracted=$(find "$tmp/extract" -mindepth 1 -maxdepth 1 -type d 2>/dev/null | head -n 1)
        if [ -n "$extracted" ] && [ -f "$extracted/plugin/install.sh" ]; then
            break
        fi
        warn "$url has no plugin/install.sh in its top-level directory"
        extracted=''
    done < "$urls_file"
    if [ -z "$extracted" ]; then
        rm -rf "$tmp"
        echo "error: could not download a usable SeaMem checkout; set SEAMEM_TARBALL_URL or clone manually" >&2
        return 1
    fi
    prepare_destination
    if ! mv "$extracted" "$SRC"; then
        rm -rf "$tmp"
        echo "error: cannot move the downloaded checkout into $SRC" >&2
        return 1
    fi
    rm -rf "$tmp"
    log "tarball checkout extracted into $SRC"
    return 0
}

fetch_checkout() {
    mkdir -p "$(dirname "$SRC")"
    if have git; then
        # Clone beside the destination so a failed or timed-out clone cannot
        # disturb anything already at $SRC.
        temp_clone="$SRC.clone.$$"
        rm -rf "$temp_clone"
        log "cloning $REPO_URL -> $SRC (timeout ${CLONE_TIMEOUT}s)"
        if run_with_timeout "$CLONE_TIMEOUT" git clone --depth 1 "$REPO_URL" "$temp_clone"; then
            prepare_destination
            if mv "$temp_clone" "$SRC"; then
                log "clone complete"
                return 0
            fi
            rm -rf "$temp_clone"
            echo "error: cannot move the cloned checkout into $SRC" >&2
            return 1
        fi
        warn "git clone failed or timed out after ${CLONE_TIMEOUT}s; trying the tarball fallback"
        rm -rf "$temp_clone"
    else
        warn "git is not installed; using the tarball fallback"
    fi
    download_from_tarball
}

# Optional uv bootstrap. It must never hang: curl is bounded and the piped
# installer is wrapped in timeout when the system provides one.
if flag_on "${SEAMEM_INSTALL_UV:-0}" && [ ! -x "$SRC/plugin/.venv/bin/python" ] \
        && ! have uv && have curl; then
    log "installing uv from https://astral.sh/uv/ (optional, timeout ${UV_TIMEOUT}s)"
    if have timeout; then
        curl -LsSf --max-time "$UV_TIMEOUT" https://astral.sh/uv/install.sh \
            | timeout "$((UV_TIMEOUT + 30))" sh || true
    elif have gtimeout; then
        curl -LsSf --max-time "$UV_TIMEOUT" https://astral.sh/uv/install.sh \
            | gtimeout "$((UV_TIMEOUT + 30))" sh || true
    else
        curl -LsSf --max-time "$UV_TIMEOUT" https://astral.sh/uv/install.sh | sh || true
    fi
    PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
    export PATH
fi

if [ -d "$SRC/.git" ]; then
    if ! checkout_usable; then
        echo "error: $SRC has a .git directory but is not a SeaMem checkout (missing plugin/install.sh); set SEAMEM_SRC to a SeaMem checkout or move that repository aside" >&2
        exit 1
    fi
    if flag_on "${SEAMEM_OFFLINE:-0}"; then
        log "offline: reusing the existing checkout at $SRC without fetching"
    elif flag_on "${SEAMEM_SKIP_UPDATE:-0}"; then
        log "skip-update: reusing the existing checkout at $SRC without fetching"
    else
        log "updating the existing checkout at $SRC (fetch timeout ${FETCH_TIMEOUT}s)"
        if run_with_timeout "$FETCH_TIMEOUT" git -C "$SRC" fetch --depth 1 origin; then
            # A shallow clone's FETCH_HEAD looks unrelated to the current
            # commit, so fast-forward merges are unreliable. Advance a clean
            # installer checkout instead, and leave a dirty one alone: the
            # fetch succeeded, so nothing is lost either way.
            dirty=$(git -C "$SRC" status --porcelain --untracked-files=no 2>/dev/null) || dirty=dirty
            if [ -z "$dirty" ] && git -C "$SRC" reset --hard FETCH_HEAD >/dev/null 2>&1; then
                log "checkout updated to FETCH_HEAD"
            elif [ -n "$dirty" ]; then
                warn "checkout has local changes; not resetting it (set SEAMEM_SKIP_UPDATE=1 to skip the fetch)"
            else
                warn "fetch succeeded but the checkout could not be updated; keeping it unchanged"
            fi
        else
            warn "git fetch failed or timed out after ${FETCH_TIMEOUT}s; continuing with the existing checkout unchanged"
        fi
    fi
elif checkout_usable; then
    warn "$SRC has no git metadata (tarball install); using it unchanged"
elif flag_on "${SEAMEM_OFFLINE:-0}"; then
    echo "error: SEAMEM_OFFLINE=1 but no SeaMem checkout exists at $SRC" >&2
    exit 1
else
    fetch_checkout
fi

if ! [ -f "$SRC/plugin/install.sh" ]; then
    echo "error: installer not found at $SRC/plugin/install.sh; remove $SRC and retry" >&2
    exit 1
fi
[ -x "$SRC/plugin/install.sh" ] || chmod +x "$SRC/plugin/install.sh" 2>/dev/null || true

log "running $SRC/plugin/install.sh $*"
exec "$SRC/plugin/install.sh" "$@"
