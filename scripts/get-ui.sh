#!/usr/bin/env bash
# Build the chat UI (ui/, our fork of llama.cpp's) into OUT (default: ui in the data directory).
# `zig build -Dui=on` and `just ui` use build/ui, which zig embeds into zn.
set -euo pipefail

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
ui="$repo/ui"
destination=${1:-}
if [[ -z "$destination" ]]; then
    # same choice as config.dataDirName: creating ~/.zinc would hide an existing ~/.q4z
    data_dir="$HOME/.zinc"
    if [[ ! -e "$data_dir" && -e "$HOME/.q4z" ]]; then data_dir="$HOME/.q4z"; fi
    destination="$data_dir/ui"
fi

# up to date: the sources (tracked or new, not ignored) hash as at the last build
sources() {
    git -C "$repo" ls-files -z --cached --others --exclude-standard -- ui 2>/dev/null |
        (cd "$repo" && xargs -0 sha1sum 2>/dev/null) | sha1sum | cut -d' ' -f1
}
stamp=$(sources)
if [[ -f "$destination/.stamp" && "$(cat "$destination/.stamp")" == "$stamp" && -f "$destination/index.html" ]]; then
    printf 'chat UI up to date in %s\n' "$destination"
    exit 0
fi
if ! command -v node >/dev/null || ! command -v npm >/dev/null; then
    echo "get-ui: the chat UI needs Node.js 24+ and npm (not found); zn will serve its built-in page" >&2
    exit 1
fi
if (( $(node -p 'process.versions.node.split(".")[0]') < 24 )); then
    echo "get-ui: the chat UI needs Node.js 24+ (found $(node --version))" >&2
    exit 1
fi

staging=
trap 'if [[ -n "$staging" ]]; then rm -rf -- "$staging"; fi' EXIT

for package in lib/ui lib/voice lib/harness lib/huggingface lib/demo apps/chat; do
    # npm ci again only when the lock file changed
    if [[ ! -f "$ui/$package/node_modules/.package-lock.json" || \
        "$ui/$package/package-lock.json" -nt "$ui/$package/node_modules/.package-lock.json" ]]; then
        (cd "$ui/$package" && npm ci --no-audit --no-fund)
    fi
done
(cd "$ui/apps/chat" && VITE_PUBLIC_AGENTIC=false npm run build)

parent=$(dirname -- "$destination")
mkdir -p "$parent"
staging=$(mktemp -d "$parent/.ui.XXXXXXXX")
cp -R "$ui/apps/chat/dist/." "$staging/"
mkdir -p "$staging/licenses"
cp "$ui/LICENSE" "$staging/licenses/llama-ui.txt"
printf '%s' "$stamp" > "$staging/.stamp"

# Keep the old copy if the final move fails. A running server holds the old
# directory open, so restart zn serve after an update.
if [[ -e "$destination" || -L "$destination" ]]; then
    backup=$(mktemp -d "$parent/.ui-backup.XXXXXXXX")
    mv -- "$destination" "$backup/ui"
    if ! mv -- "$staging" "$destination"; then
        mv -- "$backup/ui" "$destination"
        rmdir -- "$backup"
        exit 1
    fi
    rm -rf -- "$backup"
else
    mv -- "$staging" "$destination"
fi
staging=
printf 'Installed the chat UI in %s\n' "$destination"
