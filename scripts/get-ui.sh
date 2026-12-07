#!/usr/bin/env bash
# Build llama.cpp's chat UI at a pinned commit into OUT (default: ui in the data directory).
# `zig build -Dui=on` and `just ui` use build/ui, which zig embeds into zn.
set -euo pipefail

commit=9b2d8001a3c9a1451e5de7cc480833801b8f4b82
source_url=https://github.com/ggml-org/llama.cpp.git
destination=${1:-}
if [[ -z "$destination" ]]; then
    # same choice as config.dataDirName: creating ~/.zinc would hide an existing ~/.q4z
    data_dir="$HOME/.zinc"
    if [[ ! -e "$data_dir" && -e "$HOME/.q4z" ]]; then data_dir="$HOME/.q4z"; fi
    destination="$data_dir/ui"
fi

if [[ -f "$destination/.commit" && "$(cat "$destination/.commit")" == "$commit" && -f "$destination/index.html" ]]; then
    printf 'llama.cpp chat UI up to date in %s\n' "$destination"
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

work=$(mktemp -d)
staging=
trap 'rm -rf -- "$work"; if [[ -n "$staging" ]]; then rm -rf -- "$staging"; fi' EXIT

git init --quiet "$work/repo"
git -C "$work/repo" remote add origin "$source_url"
git -C "$work/repo" sparse-checkout set --no-cone '/ui/'
git -C "$work/repo" fetch --depth=1 --filter=blob:none origin "$commit"
git -C "$work/repo" checkout --quiet --detach "$commit"
[[ "$(git -C "$work/repo" rev-parse HEAD)" == "$commit" ]] || { echo "get-ui: checkout is not $commit" >&2; exit 1; }

ui="$work/repo/ui"
for package in lib/ui lib/voice lib/harness lib/huggingface apps/chat; do
    (cd "$ui/$package" && npm ci)
done
(cd "$ui/apps/chat" && VITE_PUBLIC_AGENTIC=false npm run build)

parent=$(dirname -- "$destination")
mkdir -p "$parent"
staging=$(mktemp -d "$parent/.ui.XXXXXXXX")
cp -R "$ui/apps/chat/dist/." "$staging/"
mkdir -p "$staging/licenses"
git -C "$work/repo" show "$commit:LICENSE" > "$staging/licenses/llama-ui.txt"
printf '%s' "$commit" > "$staging/.commit"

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
printf 'Installed llama.cpp chat UI in %s\n' "$destination"
