#!/usr/bin/env bash
set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
flashmla=third_party/flashmla_hygon

# --checkout explicitly opts in despite update=none. Never discard local edits.
fetch_pinned() {
    local parent=$1 path=$2 expected actual
    local dir="$parent/$path"
    expected=$(git -C "$parent" rev-parse "HEAD:$path")
    if [[ -e "$dir/.git" ]] && [[ -n "$(git -C "$dir" status --porcelain --ignore-submodules=all)" ]]; then
        echo "Uncommitted changes in $dir. Use a clean checkout." >&2
        exit 1
    fi
    git -C "$parent" submodule update --init --checkout --depth 1 -- "$path"
    actual=$(git -C "$dir" rev-parse HEAD)
    if [[ "$actual" != "$expected" ]]; then
        echo "$path: expected $expected, found $actual" >&2
        exit 1
    fi
    echo "$path: $actual"
}

fetch_pinned "$root" "$flashmla"
fetch_pinned "$root/$flashmla" csrc/hytlass
