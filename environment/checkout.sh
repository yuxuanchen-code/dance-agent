#!/usr/bin/env bash
# Fetch third-party sources under repos/. Existing checkouts are left untouched.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p repos
while read -r name remote commit patch target expected; do
    dest="repos/$name"
    if [[ -e "$dest" || -L "$dest" ]]; then
        printf 'Keeping existing %s for verification.\n' "$dest"
        continue
    fi
    printf 'Fetching %s at %s\n' "$name" "$commit"
    git clone --no-checkout "$remote" "$dest" </dev/null
    git -C "$dest" -c core.autocrlf=false checkout --detach "$commit"
    if [[ "$patch" != "-" ]]; then
        git -C "$dest" apply --check "$PWD/environment/patches/$patch"
        git -C "$dest" apply "$PWD/environment/patches/$patch"
    fi
done < environment/revisions.tsv
python environment/check.py --sources-only
