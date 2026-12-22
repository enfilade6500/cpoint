#!/usr/bin/env python3
"""Pooled rule and style rates per corpus source.

    python -I scripts/rule_rates.py PARSED_DIR [--sources NAME ...] [--out TSV]
                                               [--match REGEX] [--all] [--list RULE ...]

Loads every ``*.json.gz`` score under ``PARSED_DIR/<source>/`` (as written by
``scripts/parse_corpus.py``), profiles each with ``cpoint.rules.profile`` and
prints one table: a row per rate, a column per source, each cell the pooled
rate followed by ``numerator/denominator`` (counts summed over the source's
pieces, then divided). Definitions: docs/rules.md.

--out TSV    also write one row per piece with every profile key
--match RE   only files whose path below the source directory matches this regular
             expression (re.search), e.g. --match 'wtc[12]f' for the fugues of bach-wtc
--all        also print the per-interval, per-note-value and per-voice rates
--list RULE  also print every finding of these rules (piece, bar, time, voices, detail)

The parsed files are read as data only.
"""
from __future__ import annotations

import argparse
import glob
import os
import re
import sys
import time
from fractions import Fraction

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from cpoint.util import replace_file, safe_console  # noqa: E402,F401

safe_console()

from cpoint import rules  # noqa: E402
from cpoint.score import Score  # noqa: E402


def _num(x: float) -> str:
    if x != x:
        return "-"
    if x == int(x) and abs(x) < 1e15:
        return str(int(x))
    return "%.6g" % x


def _cell(total: dict, num: str, den: str) -> str:
    n, d = total.get(num, 0.0), total.get(den, 0.0)
    if not d:
        return "- (%s/0)" % _num(n)
    return "%.4g (%s/%s)" % (n / d, _num(n), _num(d))


def _table(rows: list) -> str:
    widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    out = []
    for r in rows:
        out.append("  ".join(c.ljust(w) if i == 0 else c.rjust(w) for i, (c, w) in enumerate(zip(r, widths))))
    return "\n".join(out)


def _suffix_order(suffix: str):
    """Sort key for the variable part of a family key: numbers and intervals in numeric order."""
    try:
        return (0, Fraction(suffix), suffix)
    except (ValueError, ZeroDivisionError):
        pass
    m = re.match(r"(up|down)_(gt)?(\d+)$", suffix)
    if m:
        n = int(m.group(3)) + (1 if m.group(2) else 0)
        return (0, Fraction(n if m.group(1) == "up" else -n), suffix)
    if suffix == "same":
        return (0, Fraction(0), suffix)
    return (1, Fraction(0), suffix)


def _family_specs(totals: dict) -> list:
    """(rate name, numerator key, denominator key) for the data-dependent key families."""
    keys = set()
    for total in totals.values():
        keys.update(total)
    specs = []
    for prefix, den, pattern in rules.FAMILY_RATES:
        for key in sorted((k for k in keys if k.startswith(prefix)), key=lambda k: _suffix_order(k[len(prefix):])):
            suffix = key[len(prefix):]
            specs.append((pattern.format(suffix), key, den + suffix if den.endswith("_") else den))
    return specs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("parsed_dir", metavar="PARSED_DIR")
    ap.add_argument("--sources", nargs="+", metavar="NAME", help="source directories to read (default: all)")
    ap.add_argument("--out", metavar="TSV", help="write per-piece profiles to this file")
    ap.add_argument("--match", metavar="REGEX", help="only files whose path below the source matches")
    ap.add_argument("--all", action="store_true", help="also print histogram and per-voice rates")
    ap.add_argument("--list", nargs="+", metavar="RULE", default=[], help="print every finding of these rules")
    args = ap.parse_args(argv)

    unknown = [r for r in args.list if r not in rules.RULES]
    if unknown:
        ap.error("unknown rule(s) %s; known: %s" % (", ".join(unknown), ", ".join(rules.RULES)))
    if not os.path.isdir(args.parsed_dir):
        ap.error("%s is not a directory" % args.parsed_dir)
    try:
        match = re.compile(args.match) if args.match else None
    except re.error as exc:
        ap.error("bad --match expression: %s" % exc)
    sources = args.sources or sorted(
        d for d in os.listdir(args.parsed_dir) if os.path.isdir(os.path.join(args.parsed_dir, d)))

    per_piece = []                    # (source, piece_id, profile)
    totals = {}                       # source -> pooled counts
    listed = []                       # (source, piece_id, bar number, finding)
    failed = 0
    for source in sources:
        root = os.path.join(args.parsed_dir, source)
        paths = sorted(glob.glob(os.path.join(root, "**", "*.json.gz"), recursive=True))
        if match is not None:
            paths = [p for p in paths if match.search(os.path.relpath(p, root))]
        if not paths:
            print("warning: no matching *.json.gz under %s" % root, file=sys.stderr)
        t0 = time.perf_counter()
        profiles = []
        for path in paths:
            try:
                score = Score.load(path)
                findings, prof = rules.analyze(score)
            except Exception as exc:          # one bad file must not stop the run
                failed += 1
                print("error: %s: %s: %s" % (path, type(exc).__name__, exc), file=sys.stderr)
                continue
            profiles.append(prof)
            per_piece.append((source, score.piece_id, prof))
            for f in findings:
                if f.rule in args.list:
                    bar = score.bars[score.bar_index_at(f.time)] if score.bars else None
                    listed.append((source, score.piece_id, bar.number if bar else None, f))
        totals[source] = rules.pool(profiles)
        print("%s: %d pieces, %.1f s" % (source, len(profiles), time.perf_counter() - t0), file=sys.stderr)

    rows = [["rate"] + sources]
    for label, key in (("pieces", "pieces"), ("voice parts", "voices"), ("notes", "notes"),
                       ("notes not analysed (extras)", "extra_notes"), ("quarters", "duration_quarters")):
        rows.append([label] + [_num(totals[s].get(key, 0.0)) for s in sources])
    for name, (num, den) in rules.RATES.items():
        rows.append([name] + [_cell(totals[s], num, den) for s in sources])
    if args.all:
        for name, num, den in _family_specs(totals):
            rows.append([name] + [_cell(totals[s], num, den) for s in sources])
    print(_table(rows))

    if listed:
        print()
        for source, piece, bar, f in listed:
            print("\t".join([f.rule, source, piece, "bar %s" % bar, "t=%s" % f.time,
                             "voices %s" % ",".join(map(str, f.voices)), f.detail]))

    if args.out:
        keys = list(rules.PROFILE_KEYS)
        seen = set(keys)
        extra = sorted({k for _, _, p in per_piece for k in p if k not in seen})
        keys += extra
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write("\t".join(["source", "piece_id"] + keys) + "\n")
            for source, piece, prof in per_piece:
                fh.write("\t".join([source, piece] + [_num(prof.get(k, 0.0)) for k in keys]) + "\n")
        print("wrote %d pieces, %d columns to %s" % (len(per_piece), len(keys) + 2, args.out), file=sys.stderr)
    if failed:
        print("%d file(s) could not be analysed" % failed, file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
