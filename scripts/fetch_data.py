#!/usr/bin/env python3
"""Clone the score sources listed in data/sources.tsv, each at the commit pinned in data/sources.lock.

Usage: python scripts/fetch_data.py DATA_DIR [TIERS] [--sources NAME ...] [--update]

  DATA_DIR  where the raw sources go (one sub-directory per source)
  TIERS     which tiers to fetch, e.g. "A", "AB" (default), "ABC"
  --sources fetch exactly these sources of data/sources.tsv, whatever their tier
  --update  take each source's current upstream head instead of the pinned
            commit, and record the new commits in data/sources.lock

A source that has no entry in the lock yet is fetched at its upstream head and
added to the lock. Otherwise the lock is never changed without --update.

Works the same on Linux, macOS and Windows; it needs only git on the PATH.
Nothing in the downloaded repositories is executed; they are data only.
"""
import argparse
import os
import shutil
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))

from cpoint.util import safe_console  # noqa: E402

SOURCES = os.path.join(REPO, "data", "sources.tsv")
LOCK = os.path.join(REPO, "data", "sources.lock")


def git(*args, timeout=600):
    try:
        return subprocess.run(["git", *args], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                              encoding="utf-8", errors="replace", timeout=timeout)
    except subprocess.TimeoutExpired:
        return subprocess.CompletedProcess(args, 124, "", "timed out")


def head(dest):
    r = git("-C", dest, "rev-parse", "HEAD")
    return r.stdout.strip() if r.returncode == 0 else ""


def read_rows(path, width):
    rows = []
    if not os.path.exists(path):
        return rows
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.rstrip("\r\n")
            if line and not line.startswith("#"):
                parts = line.split("\t")
                if len(parts) >= width:
                    rows.append(parts[:width])
    return rows


def move_to(dest, commit):
    """Check out `commit` (a hash, or "HEAD" for the upstream head) in a shallow clone."""
    if git("-C", dest, "fetch", "--quiet", "--depth", "1", "origin", commit).returncode != 0:
        return False
    target = "FETCH_HEAD" if commit == "HEAD" else commit
    return git("-C", dest, "checkout", "--quiet", "--detach", target).returncode == 0


def main():
    safe_console()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data_dir")
    ap.add_argument("tiers", nargs="?", default="AB")
    ap.add_argument("--sources", nargs="+", metavar="NAME")
    ap.add_argument("--update", action="store_true")
    args = ap.parse_args()

    if shutil.which("git") is None:
        sys.exit("git was not found on the PATH; install Git or open a prompt in which `git --version` works")
    data_dir = os.path.abspath(args.data_dir)
    os.makedirs(data_dir, exist_ok=True)

    locked = {name: (tier, url, sha) for name, tier, url, sha in read_rows(LOCK, 4)}
    fetched = {}
    cloned = present = moved = failed = 0
    rows = read_rows(SOURCES, 3)
    if args.sources:
        unknown = sorted(set(args.sources) - {name for name, _tier, _url in rows})
        if unknown:
            sys.exit(f"--sources: not in data/sources.tsv: {', '.join(unknown)}")
    for name, tier, url in rows:
        if (name not in args.sources) if args.sources else (tier not in args.tiers):
            continue
        dest = os.path.join(data_dir, name)
        if os.path.isdir(os.path.join(dest, ".git")):
            present += 1
        else:
            # git tries an address as a local path first; refuse if a colon-named entry exists here
            if any(":" in entry for entry in os.listdir(data_dir)):
                sys.exit(f"refusing to clone: an entry with ':' in its name exists in {data_dir}")
            r = git("clone", "--quiet", "--depth", "1", url, dest)
            if r.returncode != 0:
                reason = (r.stderr.strip().splitlines() or ["unknown error"])[-1]
                print(f"FAILED  {name}  {url}  ({reason})", file=sys.stderr)
                failed += 1
                shutil.rmtree(dest, ignore_errors=True)
                continue
            cloned += 1

        want = locked.get(name, ("", "", ""))[2]
        have = head(dest)
        if args.update:
            if not move_to(dest, "HEAD"):
                print(f"FAILED to update  {name}", file=sys.stderr)
                failed += 1
        elif want and have != want:
            if move_to(dest, want):
                moved += 1
            else:
                print(f"FAILED to check out pinned commit {want} of {name} (it is at {have})", file=sys.stderr)
                failed += 1
        fetched[name] = (tier, url, head(dest))

    merged = dict(locked)
    merged.update(fetched)
    if failed == 0 and merged != locked:
        with open(LOCK, "w", encoding="utf-8", newline="\n") as fh:
            for name in sorted(merged, key=lambda n: (merged[n][0], n)):
                tier, url, sha = merged[name]
                fh.write(f"{name}\t{tier}\t{url}\t{sha}\n")
        print("data/sources.lock updated", file=sys.stderr)

    print(f"cloned: {cloned}  already present: {present}  moved to pinned commit: {moved}  failed: {failed}",
          file=sys.stderr)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
