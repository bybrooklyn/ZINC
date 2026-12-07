#!/usr/bin/env bash
set -euo pipefail

commit=9b2d8001a3c9a1451e5de7cc480833801b8f4b82
source_url=https://github.com/ggml-org/llama.cpp.git
work=$(mktemp -d)
staging=
trap 'rm -rf -- "$work"; if [[ -n "$staging" ]]; then rm -rf -- "$staging"; fi' EXIT

git init --quiet "$work/repo"
git -C "$work/repo" remote add origin "$source_url"
git -C "$work/repo" sparse-checkout set --no-cone '/ui/'
git -C "$work/repo" fetch --depth=1 --filter=blob:none origin "$commit"
git -C "$work/repo" checkout --quiet --detach "$commit"

ui="$work/repo/ui"
for package in lib/ui lib/voice lib/harness lib/huggingface apps/chat; do
    (cd "$ui/$package" && npm ci)
done
(cd "$ui/apps/chat" && VITE_PUBLIC_AGENTIC=false npm run build)

# same choice as config.dataDirName: creating ~/.zinc would hide an existing ~/.q4z
data_dir="$HOME/.zinc"
if [[ ! -e "$data_dir" && -e "$HOME/.q4z" ]]; then data_dir="$HOME/.q4z"; fi
mkdir -p "$data_dir"
staging=$(mktemp -d "$data_dir/.ui.XXXXXXXX")
cp -R "$ui/apps/chat/dist/." "$staging/"
git -C "$work/repo" show "$commit:LICENSE" > "$staging/LICENSE.txt"

# Keep the old install available if the final move fails. A running server
# holds the old directory open, so restart zinc serve after an update.
destination="$data_dir/ui"
if [[ -e "$destination" || -L "$destination" ]]; then
    backup=$(mktemp -d "$data_dir/.ui-backup.XXXXXXXX")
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
