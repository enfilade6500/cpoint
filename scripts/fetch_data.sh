#!/usr/bin/env bash
# Clone the score sources listed in data/sources.tsv into a data directory
# OUTSIDE this repo, and record the exact commit of each in data/sources.lock.
#
# Usage: scripts/fetch_data.sh DATA_DIR [TIERS]
#   DATA_DIR  where the raw sources go (one sub-directory per source)
#   TIERS     which tiers to fetch, e.g. "A", "AB" (default), "ABC"
#
# Nothing in the downloaded repos is executed; they are treated as data only.
set -u

if [ $# -lt 1 ]; then
  echo "usage: $0 DATA_DIR [TIERS]" >&2
  exit 2
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SOURCES="$REPO_ROOT/data/sources.tsv"
LOCK="$REPO_ROOT/data/sources.lock"
DATA_DIR="$(mkdir -p "$1" && cd "$1" && pwd)"
TIERS="${2:-AB}"

cd "$DATA_DIR" || exit 1
ok=0; skipped=0; failed=0

while IFS=$'\t' read -r name tier url note; do
  case "$name" in ''|\#*) continue ;; esac
  case "$TIERS" in *"$tier"*) ;; *) continue ;; esac

  dest="$DATA_DIR/$name"
  if [ -d "$dest/.git" ]; then
    skipped=$((skipped + 1))
  else
    # git tries an address as a local path first; refuse if a colon-named entry exists here
    if [ -n "$(find . -maxdepth 1 -name '*:*')" ]; then
      echo "refusing to clone: an entry with ':' in its name exists in $DATA_DIR" >&2
      exit 1
    fi
    if timeout 300 git clone --quiet --depth 1 "$url" "$dest" 2>/dev/null; then
      ok=$((ok + 1))
    else
      echo "FAILED  $name  $url" >&2
      failed=$((failed + 1))
      rm -rf "$dest"
      continue
    fi
  fi
  sha="$(git -C "$dest" rev-parse HEAD)"
  printf '%s\t%s\t%s\t%s\n' "$name" "$tier" "$url" "$sha"
done < "$SOURCES" > "$LOCK.tmp"

# keep lock entries for tiers not fetched in this run
if [ -f "$LOCK" ]; then
  while IFS=$'\t' read -r name tier url sha; do
    grep -q "^$name	" "$LOCK.tmp" || printf '%s\t%s\t%s\t%s\n' "$name" "$tier" "$url" "$sha"
  done < "$LOCK" >> "$LOCK.tmp"
fi
sort -t$'\t' -k2,2 -k1,1 "$LOCK.tmp" > "$LOCK" && rm -f "$LOCK.tmp"

echo "cloned: $ok  already present: $skipped  failed: $failed" >&2
[ "$failed" -eq 0 ]
