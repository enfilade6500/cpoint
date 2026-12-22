#!/usr/bin/env python3
"""Tokenize a parsed corpus and check that every piece survives the round trip.

    python scripts/roundtrip_corpus.py PARSED_DIR [--sources NAME ...] [--list] [--limit N]

Reads every ``*.json.gz`` score under ``PARSED_DIR/<source>/`` (as written by
``scripts/parse_corpus.py`` with ``Score.save``) and reports per source:

* how many pieces ``cpoint.tokens.encode`` accepts, and the pieces it refuses
  counted by ``Untokenizable`` reason code;
* for how many accepted pieces ``decode(encode(score))`` gives back exactly the
  same notes ``(onset, duration, pitch)`` per voice and the same bars ``(onset,
  length, meter, offset)`` (design 4.6);
* sequence lengths: tokens per piece, tokens per bar, columns per bar;
* the share of tokens by type.

Exit status 1 if any piece fails to load, fails inside the tokenizer for any
reason other than ``Untokenizable``, or does not round-trip exactly; else 0.
"""
import argparse
import collections
import glob
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from cpoint.util import replace_file, safe_console  # noqa: E402,F401

safe_console()

import numpy as np  # noqa: E402

from cpoint import tokens as T  # noqa: E402
from cpoint.score import Score  # noqa: E402

# token types of the share table: (label, kinds)
TYPE_GROUPS = (
    ("P", ("P",)), ("HOLD", ("HOLD",)), ("REST", ("REST",)), ("SUB", ("SUB",)), ("BEAT", ("BEAT",)),
    ("BAR", ("BAR",)), ("TS", ("TSN", "TSD")), ("FROM/TO", ("FROM", "TO")), ("head", ("BOS", "CONT", "NV", "EOS")),
)


def music(score):
    """What guarantee 4.6 compares."""
    notes = [[(n.onset, n.duration, n.pitch) for n in v.notes] for v in score.voices]
    bars = [(b.onset, b.length, tuple(b.meter) if b.meter else None, b.offset) for b in score.bars]
    return notes, bars


def first_difference(a, b):
    """One line that says where two scores differ, for the failure list."""
    (notes_a, bars_a), (notes_b, bars_b) = music(a), music(b)
    if len(notes_a) != len(notes_b):
        return f"{len(notes_a)} voices became {len(notes_b)}"
    if len(bars_a) != len(bars_b):
        return f"{len(bars_a)} bars became {len(bars_b)}"
    for i, (x, y) in enumerate(zip(bars_a, bars_b)):
        if x != y:
            return f"bar {i}: {x} became {y}"
    for v, (xs, ys) in enumerate(zip(notes_a, notes_b)):
        for i, (x, y) in enumerate(zip(xs, ys)):
            if x != y:
                return f"voice {v} note {i}: {x} became {y}"
        if len(xs) != len(ys):
            return f"voice {v}: {len(xs)} notes became {len(ys)}"
    return "no difference found"


class Tally:
    """Counts and length statistics of one source (or of all of them)."""

    def __init__(self, name):
        self.name = name
        self.pieces = 0
        self.tokenizable = 0
        self.exact = 0
        self.errors = 0               # pieces that could not be loaded or that crashed encode
        self.reasons = collections.Counter()
        self.failures = []            # (piece, what went wrong): the errors and the inexact round trips
        self.refused = []             # (piece, Untokenizable reason)
        self.piece_tokens = []        # tokens per piece
        self.bar_tokens = []          # arrays: tokens per bar
        self.bar_columns = []         # arrays: columns per bar
        self.kinds = np.zeros(len(T.KINDS), dtype=np.int64)

    def add_piece(self, path, piece):
        self.pieces += 1
        try:
            score = Score.load(path)
        except Exception as exc:                      # a broken file must not stop the run
            self.errors += 1
            self.failures.append((piece, f"load failed: {type(exc).__name__}: {exc}"))
            return
        try:
            ids = T.encode(score)
        except T.Untokenizable as exc:
            self.reasons[exc.code] += 1
            self.refused.append((piece, str(exc)))
            return
        except Exception as exc:
            self.errors += 1
            self.failures.append((piece, f"encode failed: {type(exc).__name__}: {exc}"))
            return
        self.tokenizable += 1
        try:
            back = T.decode(ids)
            if music(back) == music(score):
                self.exact += 1
            else:
                self.failures.append((piece, "round trip differs: " + first_difference(score, back)))
        except Exception as exc:
            self.failures.append((piece, f"decode failed: {type(exc).__name__}: {exc}"))
        a = np.asarray(ids, dtype=np.int64)
        self.piece_tokens.append(a.shape[0])
        self.kinds += np.bincount(T.KIND_OF[a], minlength=len(T.KINDS))
        starts = np.flatnonzero(a == T.BAR)
        if starts.size:
            body_end = a.shape[0] - 1 if a[-1] == T.EOS else a.shape[0]
            self.bar_tokens.append(np.diff(np.append(starts, body_end)))
            # a column is a SUB that does not belong to a FROM or a TO
            bar_of = np.cumsum(a == T.BAR) - 1
            count = lambda mask: np.bincount(bar_of[mask], minlength=starts.size)  # noqa: E731
            is_sub = (a >= T.SUB_BASE) & (a < T.PITCH_BASE)
            self.bar_columns.append(count(is_sub) - count(a == T.FROM) - count(a == T.TO))

    def merge(self, other):
        self.pieces += other.pieces
        self.tokenizable += other.tokenizable
        self.exact += other.exact
        self.errors += other.errors
        self.reasons.update(other.reasons)
        self.failures += [(f"{other.name}/{p}", why) for p, why in other.failures]
        self.refused += [(f"{other.name}/{p}", why) for p, why in other.refused]
        self.piece_tokens += other.piece_tokens
        self.bar_tokens += other.bar_tokens
        self.bar_columns += other.bar_columns
        self.kinds += other.kinds


def stats(values, with_mean):
    """median, 90th percentile, max (and mean first if asked) as display strings."""
    if len(values) == 0:
        return ["-"] * (4 if with_mean else 3)
    a = np.asarray(values, dtype=np.float64)
    short = lambda x: ("%.1f" % x).rstrip("0").rstrip(".")  # noqa: E731
    out = ["%.1f" % a.mean()] if with_mean else []
    return out + [short(np.median(a)), short(np.percentile(a, 90)), "%d" % a.max()]


def table(title, header, rows):
    widths = [max(len(str(r[i])) for r in [header] + rows) for i in range(len(header))]
    lines = ["", title]
    for r in [header] + rows:
        cells = [str(c).ljust(w) if i == 0 else str(c).rjust(w) for i, (c, w) in enumerate(zip(r, widths))]
        lines.append("  ".join(cells).rstrip())
    return "\n".join(lines)


def report(tallies, list_pieces):
    codes = [c for c in T.REASON_CODES if any(t.reasons[c] for t in tallies)]
    codes += sorted({c for t in tallies for c in t.reasons} - set(codes))
    rows = []
    for t in tallies:
        share = "%.1f" % (100.0 * t.tokenizable / t.pieces) if t.pieces else "-"
        rows.append([t.name, t.pieces, t.tokenizable, share, t.exact, t.tokenizable - t.exact, t.errors]
                    + [t.reasons[c] or "." for c in codes])
    out = [table("Pieces: tokenizable, round trip exact or not (of the tokenizable ones), files that failed "
                 "to load or crashed encode, and the untokenizable pieces by reason",
                 ["source", "pieces", "tokenizable", "%", "rt_exact", "rt_not_exact", "errors"] + codes, rows)]

    rows = []
    for t in tallies:
        bar_tokens = np.concatenate(t.bar_tokens) if t.bar_tokens else []
        bar_columns = np.concatenate(t.bar_columns) if t.bar_columns else []
        rows.append([t.name, sum(t.piece_tokens), len(bar_tokens)] + stats(t.piece_tokens, False)
                    + stats(bar_tokens, True) + stats(bar_columns, True))
    out.append(table(
        "Length of the tokenizable pieces: tokens per piece (median, 90th percentile, max), "
        "tokens per bar and columns per bar (mean, median, 90th percentile, max)",
        ["source", "tokens", "bars", "piece_med", "piece_p90", "piece_max",
         "bar_mean", "bar_med", "bar_p90", "bar_max", "col_mean", "col_med", "col_p90", "col_max"], rows))

    rows = []
    for t in tallies:
        total = int(t.kinds.sum())
        cells = []
        for _, kinds in TYPE_GROUPS:
            n = int(sum(t.kinds[T.KINDS.index(k)] for k in kinds))
            cells.append("%.1f" % (100.0 * n / total) if total else "-")
        rows.append([t.name] + cells)
    out.append(table("Share of tokens by type, in percent (head = BOS, NV, EOS)",
                     ["source"] + [label for label, _ in TYPE_GROUPS], rows))

    everything = tallies[-1]
    if everything.failures:
        out.append("\nErrors and round trips that are not exact (%d):" % len(everything.failures))
        out += [f"  {piece}: {why}" for piece, why in everything.failures]
    if list_pieces and everything.refused:
        out.append("\nUntokenizable pieces (%d):" % len(everything.refused))
        out += [f"  {piece}: {why}" for piece, why in everything.refused]
    return "\n".join(out)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("parsed_dir", help="directory with one sub-directory of *.json.gz scores per source")
    parser.add_argument("--sources", nargs="+", metavar="NAME", help="only these sources (default: all)")
    parser.add_argument("--list", action="store_true", help="also list every untokenizable piece with its reason")
    parser.add_argument("--limit", type=int, metavar="N", help="at most N pieces per source, for a quick look")
    args = parser.parse_args(argv)

    if not os.path.isdir(args.parsed_dir):
        parser.error(f"{args.parsed_dir} is not a directory")
    found = sorted(d for d in os.listdir(args.parsed_dir) if os.path.isdir(os.path.join(args.parsed_dir, d)))
    if args.sources:
        missing = [s for s in args.sources if s not in found]
        if missing:
            parser.error("no such source under %s: %s (found: %s)"
                         % (args.parsed_dir, ", ".join(missing), ", ".join(found) or "none"))
        found = [s for s in found if s in args.sources]

    tallies = []
    for source in found:
        root = os.path.join(args.parsed_dir, source)
        paths = sorted(glob.glob(os.path.join(glob.escape(root), "**", "*.json.gz"), recursive=True))
        if args.limit is not None:
            paths = paths[:args.limit]
        tally = Tally(source)
        for path in paths:
            tally.add_piece(path, os.path.relpath(path, root)[:-len(".json.gz")])
        tallies.append(tally)
    total = Tally("TOTAL")
    for tally in tallies:
        total.merge(tally)
    tallies.append(total)

    print(f"{args.parsed_dir}: {total.pieces} pieces in {len(found)} sources")
    print(report(tallies, args.list))
    return 1 if total.failures else 0


if __name__ == "__main__":
    sys.exit(main())
