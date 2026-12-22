#!/usr/bin/env python3
"""Inventory the raw score sources: per-file facts and a per-source summary.

Usage: python3 -I scripts/inventory.py DATA_DIR [--tsv OUT.tsv]

Reads only. Nothing under DATA_DIR is imported or executed.

For Humdrum **kern files it tracks spines through splits and joins and reports
how many voices (kern spines) a piece has, whether any voice ever splits or
carries chords (i.e. is not strictly one melodic line), note onsets, bars,
meters, tuplets and the finest note value. For DCML corpora it counts the note
tables and MuseScore files.
"""
import argparse
import collections
import csv
import os
import re
import sys

POW2 = {"0", "00", "000", "1", "2", "4", "8", "16", "32", "64", "128", "256"}
RECIP = re.compile(r"(\d+)(?:%(\d+))?")
PITCH = re.compile(r"[a-gA-G]")
METER = re.compile(r"^\*M(\d+/\d+)$")
MANIPULATORS = {"*^", "*v", "*-", "*+", "*x"}


def scan_kern(path):
    info = {
        "composer": "", "title": "", "kern_spines": 0, "max_kern_subspines": 0,
        "notes": 0, "bars": 0, "meters": [], "split": 0, "chord_tokens": 0,
        "tuplets": 0, "finest": 0, "error": "",
    }
    types = []
    meters = []
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            for raw in fh:
                line = raw.rstrip("\r\n")
                if not line:
                    continue
                if line.startswith("!!"):
                    if line.startswith("!!!COM:") and not info["composer"]:
                        info["composer"] = line[7:].strip()
                    elif line.startswith("!!!OTL") and not info["title"]:
                        info["title"] = line.split(":", 1)[-1].strip()
                    continue
                toks = line.split("\t")
                if line.startswith("**"):
                    types = toks[:]
                    if not info["kern_spines"]:
                        info["kern_spines"] = sum(t == "**kern" for t in types)
                    continue
                if line.startswith("!"):
                    continue
                if line.startswith("*"):
                    if any(t in MANIPULATORS for t in toks):
                        new, i, n = [], 0, len(toks)
                        while i < n:
                            t = toks[i]
                            ty = types[i] if i < len(types) else "?"
                            if t == "*^":
                                new += [ty, ty]
                                if ty == "**kern":
                                    info["split"] = 1
                                i += 1
                            elif t == "*v":
                                j = i
                                while j < n and toks[j] == "*v":
                                    j += 1
                                new.append(ty)
                                i = j
                            elif t == "*-":
                                i += 1
                            elif t == "*+":
                                new += [ty, "?"]
                                i += 1
                            elif t == "*x" and i + 1 < n and toks[i + 1] == "*x":
                                nxt = types[i + 1] if i + 1 < len(types) else "?"
                                new += [nxt, ty]
                                i += 2
                            else:
                                new.append(ty)
                                i += 1
                        types = new
                    else:
                        for t, ty in zip(toks, types):
                            if ty == "**kern":
                                m = METER.match(t)
                                if m and m.group(1) not in meters:
                                    meters.append(m.group(1))
                    continue
                if line.startswith("="):
                    if not toks[0].startswith("=="):
                        info["bars"] += 1
                    continue
                nk = sum(ty == "**kern" for ty in types)
                if nk > info["max_kern_subspines"]:
                    info["max_kern_subspines"] = nk
                for t, ty in zip(toks, types):
                    if ty != "**kern" or t == ".":
                        continue
                    sounding = 0
                    for s in t.split(" "):
                        if "q" in s or "Q" in s:
                            continue
                        m = RECIP.search(s)
                        if m:
                            if m.group(2) or m.group(1) not in POW2:
                                info["tuplets"] = 1
                            elif int(m.group(1)) > info["finest"]:
                                info["finest"] = int(m.group(1))
                        if "r" in s or not PITCH.search(s):
                            continue
                        sounding += 1
                        if "_" in s or "]" in s:
                            continue
                        info["notes"] += 1
                    if sounding > 1:
                        info["chord_tokens"] += 1
    except OSError as exc:
        info["error"] = str(exc)
    info["meters"] = meters
    return info


def count_rows(path):
    try:
        with open(path, "rb") as fh:
            return max(sum(1 for _ in fh) - 1, 0)
    except OSError:
        return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data_dir")
    ap.add_argument("--tsv", help="write per-file rows here")
    args = ap.parse_args()

    rows = []
    summary = collections.OrderedDict()
    for source in sorted(os.listdir(args.data_dir)):
        root = os.path.join(args.data_dir, source)
        if not os.path.isdir(root):
            continue
        s = summary.setdefault(source, {
            "kern": [], "exts": collections.Counter(), "dcml_note_tables": 0,
            "dcml_note_rows": 0, "mscx": 0,
        })
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if d != ".git"]
            for fn in sorted(filenames):
                path = os.path.join(dirpath, fn)
                if os.path.islink(path):
                    continue
                ext = os.path.splitext(fn)[1].lower()
                s["exts"][ext] += 1
                rel = os.path.relpath(path, root)
                if ext == ".krn":
                    info = scan_kern(path)
                    info["source"], info["path"] = source, rel
                    s["kern"].append(info)
                    rows.append(info)
                elif ext == ".tsv" and os.path.basename(dirpath) == "notes":
                    s["dcml_note_tables"] += 1
                    s["dcml_note_rows"] += count_rows(path)
                elif ext == ".mscx":
                    s["mscx"] += 1

    if args.tsv:
        cols = ["source", "path", "composer", "title", "kern_spines", "max_kern_subspines",
                "notes", "bars", "meters", "split", "chord_tokens", "tuplets", "finest", "error"]
        with open(args.tsv, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh, delimiter="\t")
            w.writerow(cols)
            for r in rows:
                w.writerow([",".join(r[c]) if c == "meters" else r[c] for c in cols])

    for source, s in summary.items():
        k = s["kern"]
        print(f"== {source}")
        if k:
            voices = collections.Counter(r["kern_spines"] for r in k)
            meters = collections.Counter(m for r in k for m in r["meters"][:1])
            strict = sum(1 for r in k if not r["split"] and not r["chord_tokens"])
            print(f"   kern files {len(k)} | notes {sum(r['notes'] for r in k):,} | bars {sum(r['bars'] for r in k):,}")
            print("   voices per file: " + ", ".join(f"{v}v x{c}" for v, c in sorted(voices.items())))
            print(f"   strictly one line per voice: {strict}/{len(k)} | with splits {sum(r['split'] for r in k)}"
                  f" | with chords {sum(1 for r in k if r['chord_tokens'])}"
                  f" | with tuplets {sum(r['tuplets'] for r in k)}"
                  f" | finer than 16ths {sum(1 for r in k if r['finest'] > 16)}")
            print("   opening meters: " + ", ".join(f"{m} x{c}" for m, c in meters.most_common(6)))
            errs = [r for r in k if r["error"] or not r["notes"]]
            if errs:
                print(f"   EMPTY/ERROR files: {len(errs)} e.g. {errs[0]['path']}")
        if s["dcml_note_tables"] or s["mscx"]:
            print(f"   DCML note tables {s['dcml_note_tables']} ({s['dcml_note_rows']:,} note rows) | mscx {s['mscx']}")
        if not k and not s["dcml_note_tables"]:
            print("   no kern or DCML note tables; extensions: " + ", ".join(f"{e or '(none)'} x{c}" for e, c in s["exts"].most_common(8)))
    total = sum(len(s["kern"]) for s in summary.values())
    print(f"TOTAL kern files {total} | notes {sum(r['notes'] for r in rows):,}")


if __name__ == "__main__":
    sys.exit(main())
