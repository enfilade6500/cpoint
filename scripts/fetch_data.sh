#!/usr/bin/env bash
# Clone the score sources listed in data/sources.tsv into a data directory
# OUTSIDE this repo, each at the commit pinned in data/sources.lock.
#
# Usage: scripts/fetch_data.sh DATA_DIR [TIERS] [--update]
#   DATA_DIR  where the raw sources go (one sub-directory per source)
#   TIERS     which tiers to fetch, e.g. "A", "AB" (default), "ABC"
#   --update  take each source's current upstream head instead of the pinned
#             commit, and record the new commits in data/sources.lock
#
# A source that has no entry in the lock yet is fetched at its upstream head
# and added to the lock. Otherwise the lock is never changed without --update.
#
# Nothing in the downloaded repos is executed; they are treated as data only.
set -u

if [ $# -lt 1 ]; then
  echo "usage: $0 DATA_DIR [TIERS] [--update]" >&2
  exit 2
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SOURCES="$REPO_ROOT/data/sources.tsv"
LOCK="$REPO_ROOT/data/sources.lock"
DATA_DIR="$(mkdir -p "$1" && cd "$1" && pwd)"
TIERS="AB"
UPDATE=0
shift
for arg in "$@"; do
  case "$arg" in
    --update) UPDATE=1 ;;
    *) TIERS="$arg" ;;
  esac
done

locked_sha() {
  [ -f "$LOCK" ] && awk -F'\t' -v n="$1" '$1 == n { print $4 }' "$LOCK"
}

cd "$DATA_DIR" || exit 1
cloned=0; present=0; failed=0; moved=0
NEW="$(mktemp)"

while IFS=$'\t' read -r name tier url note; do
  case "$name" in ''|\#*) continue ;; esac
  case "$TIERS" in *"$tier"*) ;; *) continue ;; esac

  dest="$DATA_DIR/$name"
  if [ -d "$dest/.git" ]; then
    present=$((present + 1))
  else
    # git tries an address as a local path first; refuse if a colon-named entry exists here
    if [ -n "$(find . -maxdepth 1 -name '*:*')" ]; then
      echo "refusing to clone: an entry with ':' in its name exists in $DATA_DIR" >&2
      rm -f "$NEW"
      exit 1
    fi
    if timeout 300 git clone --quiet --depth 1 "$url" "$dest" 2>/dev/null; then
      cloned=$((cloned + 1))
    else
      echo "FAILED  $name  $url" >&2
      failed=$((failed + 1))
      rm -rf "$dest"
      continue
    fi
  fi

  want="$(locked_sha "$name")"
  have="$(git -C "$dest" rev-parse HEAD)"
  if [ "$UPDATE" -eq 1 ]; then
    if timeout 300 git -C "$dest" fetch --quiet --depth 1 origin HEAD 2>/dev/null \
       && git -C "$dest" checkout --quiet --detach FETCH_HEAD 2>/dev/null; then
      :
    else
      echo "FAILED to update  $name" >&2
      failed=$((failed + 1))
    fi
  elif [ -n "$want" ] && [ "$have" != "$want" ]; then
    if timeout 300 git -C "$dest" fetch --quiet --depth 1 origin "$want" 2>/dev/null \
       && git -C "$dest" checkout --quiet --detach "$want" 2>/dev/null; then
      moved=$((moved + 1))
    else
      echo "FAILED to check out pinned commit $want of $name (it is at $have)" >&2
      failed=$((failed + 1))
    fi
  fi
  printf '%s\t%s\t%s\t%s\n' "$name" "$tier" "$url" "$(git -C "$dest" rev-parse HEAD)" >> "$NEW"
done < "$SOURCES"

# Lock entries of sources not touched in this run are kept as they are.
if [ -f "$LOCK" ]; then
  while IFS=$'\t' read -r name tier url sha; do
    grep -q "^$name	" "$NEW" || printf '%s\t%s\t%s\t%s\n' "$name" "$tier" "$url" "$sha" >> "$NEW"
  done < "$LOCK"
fi
sort -t$'\t' -k2,2 -k1,1 "$NEW" > "$NEW.sorted"
if [ "$failed" -eq 0 ] && ! cmp -s "$NEW.sorted" "$LOCK"; then
  cp "$NEW.sorted" "$LOCK"
  echo "data/sources.lock updated" >&2
fi
rm -f "$NEW" "$NEW.sorted"

echo "cloned: $cloned  already present: $present  moved to pinned commit: $moved  failed: $failed" >&2
[ "$failed" -eq 0 ]
