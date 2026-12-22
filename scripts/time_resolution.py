#!/usr/bin/env python3
"""How fine a time grid does each collection need?

Usage: python3 -I scripts/time_resolution.py DATA_DIR [SOURCE ...]

For every **kern file it computes the exact onset (as a fraction of a quarter
note) of every note and rest in every voice, then reports per collection:
  * how many pieces fit a fixed grid of 4, 8, 16 steps per quarter (16ths,
    32nds, 64ths) and the triplet-capable grids 12, 24, 48;
  * what share of quarter-note beats needs each resolution;
  * what share of onsets falls off the sixteenth grid.

Reads only. Nothing under DATA_DIR is imported or executed.
"""
import collections
import os
import re
import sys
from fractions import Fraction
from math import gcd

RECIP = re.compile(r"(\d+)(?:%(\d+))?(\.*)")
MANIPULATORS = {"*^", "*v", "*-", "*+", "*x"}
GRIDS = (4, 8, 16, 12, 24, 48)


def lcm(a, b):
    return a * b // gcd(a, b)


def duration(token):
    """Duration in quarter notes of one kern token, or None if it has none."""
    m = RECIP.search(token)
    if not m:
        return None
    num, den, dots = m.group(1), m.group(2), len(m.group(3))
    if den:
        dur = Fraction(4 * int(den), int(num))
    elif int(num) == 0:
        dur = Fraction(4 * 2 ** len(num))        # 0 breve, 00 long, 000 maxima
    else:
        dur = Fraction(4, int(num))
    return dur * (2 - Fraction(1, 2 ** dots))


def onsets(path):
    """Yield the exact onset of every non-grace note and rest in the file."""
    types, nxt = [], []
    with open(path, encoding="utf-8", errors="replace") as fh:
        for raw in fh:
            line = raw.rstrip("\r\n")
            if not line or line.startswith("!"):
                continue
            toks = line.split("\t")
            if line.startswith("**"):
                types = toks[:]
                nxt = [Fraction(0) if t == "**kern" else None for t in types]
                continue
            if line.startswith("*"):
                if any(t in MANIPULATORS for t in toks):
                    nt, nn, i, n = [], [], 0, len(toks)
                    while i < n and i < len(types):
                        t = toks[i]
                        if t == "*^":
                            nt += [types[i], types[i]]
                            nn += [nxt[i], nxt[i]]
                            i += 1
                        elif t == "*v":
                            j = i
                            while j < n and toks[j] == "*v":
                                j += 1
                            times = [x for x in nxt[i:j] if x is not None]
                            nt.append(types[i])
                            nn.append(max(times) if times else None)
                            i = j
                        elif t == "*-":
                            i += 1
                        elif t == "*+":
                            nt += [types[i], "?"]
                            nn += [nxt[i], None]
                            i += 1
                        elif t == "*x" and i + 1 < n and toks[i + 1] == "*x":
                            nt += [types[i + 1], types[i]]
                            nn += [nxt[i + 1], nxt[i]]
                            i += 2
                        else:
                            nt.append(types[i])
                            nn.append(nxt[i])
                            i += 1
                    types, nxt = nt, nn
                continue
            if line.startswith("="):
                continue
            live = [x for x in nxt if x is not None]
            if not live:
                continue
            now = min(live)
            for i, t in enumerate(toks[: len(types)]):
                if types[i] != "**kern" or t == ".":
                    continue
                first = t.split(" ")[0]
                if "q" in first or "Q" in first:
                    continue
                dur = duration(first)
                if dur is None:
                    continue
                yield now
                nxt[i] = now + dur


def label(source, rel):
    name = os.path.basename(rel)
    if source == "bach-wtc":
        return "bach-wtc fugues" if re.match(r"wtc\df", name) else "bach-wtc preludes"
    if source == "bach-inventions":
        return "bach sinfonias (3v)" if name.startswith("sinfo") else "bach inventions (2v)"
    return source


def beat_class(need):
    if 4 % need == 0:
        return "<=16th"
    if 8 % need == 0:
        return "32nd"
    if 16 % need == 0:
        return "64th"
    if need % 3 == 0 and 48 % need == 0:
        return "triplet"
    return "other"


def main():
    data_dir, only = sys.argv[1], set(sys.argv[2:])
    stats = collections.OrderedDict()
    for source in sorted(os.listdir(data_dir)):
        root = os.path.join(data_dir, source)
        if not os.path.isdir(root) or (only and source not in only):
            continue
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if d != ".git"]
            for fn in sorted(filenames):
                path = os.path.join(dirpath, fn)
                if not fn.endswith(".krn") or os.path.islink(path):
                    continue
                s = stats.setdefault(label(source, os.path.relpath(path, root)), {
                    "pieces": 0, "fits": collections.Counter(), "beats": collections.Counter(),
                    "onsets": 0, "off16": 0,
                })
                per_beat, piece_need, n, off = {}, 1, 0, 0
                for t in onsets(path):
                    n += 1
                    d = t.denominator
                    if 4 % d:
                        off += 1
                    b = t.numerator // d
                    per_beat[b] = lcm(per_beat.get(b, 1), d)
                    piece_need = lcm(piece_need, d)
                if not n:
                    continue
                s["pieces"] += 1
                s["onsets"] += n
                s["off16"] += off
                for g in GRIDS:
                    if g % piece_need == 0:
                        s["fits"][g] += 1
                for need in per_beat.values():
                    s["beats"][beat_class(need)] += 1

    head = f"{'collection':26} {'pieces':>6} | fits grid: " + " ".join(f"{g:>4}" for g in GRIDS)
    print(head + " | beats needing: <=16th   32nd   64th triplet  other | onsets off 16th grid")
    for name, s in stats.items():
        beats = sum(s["beats"].values())
        share = lambda k: 100.0 * s["beats"][k] / beats
        print(f"{name:26} {s['pieces']:>6} |            " + " ".join(f"{s['fits'][g]:>4}" for g in GRIDS)
              + f" |                {share('<=16th'):5.1f}% {share('32nd'):5.1f}% {share('64th'):5.1f}% {share('triplet'):6.1f}% {share('other'):5.1f}%"
              + f" | {100.0 * s['off16'] / s['onsets']:5.2f}%")


if __name__ == "__main__":
    sys.exit(main())
