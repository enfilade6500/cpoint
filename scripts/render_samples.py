#!/usr/bin/env python3
"""Turn a file of samples into MIDI files, scores, token dumps and a summary table.

    python -I scripts/render_samples.py SAMPLES.jsonl --out DIR [--program N] [--tempo BPM]

``SAMPLES.jsonl`` is what ``python -m cpoint.sample`` writes: one JSON object
per line with the token ``ids`` and, optionally, ``index``, ``seed``, ``ended``
and ``prefix``. For the k-th line (from 0) this writes into ``DIR``:

    sample_00k.mid       the decoded score as a MIDI file (``cpoint.midi.write_midi``)
    sample_00k.json.gz   the decoded ``Score``
    sample_00k.txt       the tokens, one bar per line (``cpoint.tokens.describe``)

and one ``summary.tsv`` with a row per sample, which is also printed in a
compact form:

    sample, index, seed    file stem, and the sample's own index and seed
    tokens, ended          number of ids, and how sampling stopped ("eos", "max_new", "max_len",
                           "error"; if the line does not say: "eos" or "open")
    voices, bars, notes, duration_quarters    of the decoded score
    prefix_bars            bars begun by the prefix the sample was continued from (0 for a bare BOS,
                           empty if the line records no prefix); the last of them may have been extended
    parallel_fifths, parallel_octaves           counts (``cpoint.rules.profile``)
    dissonant_notes_per_note                    dissonant notes / notes
    diss_other_share                            dissonant notes that fit no ornament pattern / dissonant notes
    melodic_steps_share                         melodic steps / melodic intervals
    voice_crossing_time_share                   time a voice pair is crossed / time both of the pair sound
    error                  why the sample could not be decoded or written; the other columns are then
                           empty as far as they are unknown

A rate whose denominator is 0 is ``nan`` in the file and ``-`` on screen; the
file has ten significant digits, the screen fewer.
``decode`` ignores a tail that stops in the middle of a column or bar end, so a
sample that ran into ``max_new`` is rendered up to its last complete point. A
sample that cannot be decoded gets a row with the reason, and no MIDI file or
score. ``--program`` is the General MIDI program, counted from zero (80 square
lead, the default; 19 church organ; 6 harpsichord; 0 piano); ``--tempo`` is in
quarters per minute (default 72). The samples file is read as data only.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from typing import Any, Dict, List, Optional, Sequence

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from cpoint.util import replace_file, safe_console  # noqa: E402,F401

safe_console()

from cpoint import midi, rules, tokens  # noqa: E402

COLUMNS = ("sample", "index", "seed", "tokens", "ended", "voices", "bars", "prefix_bars", "notes",
           "duration_quarters", "parallel_fifths", "parallel_octaves", "dissonant_notes_per_note",
           "diss_other_share", "melodic_steps_share", "voice_crossing_time_share", "error")
SHORT = {"sample": "sample", "index": "idx", "seed": "seed", "tokens": "tok", "ended": "ended", "voices": "v",
         "bars": "bars", "prefix_bars": "pre", "notes": "notes", "duration_quarters": "qtrs",
         "parallel_fifths": "p5", "parallel_octaves": "p8", "dissonant_notes_per_note": "diss/n",
         "diss_other_share": "other", "melodic_steps_share": "steps", "voice_crossing_time_share": "cross",
         "error": "error"}
RATE_COLUMNS = ("dissonant_notes_per_note", "diss_other_share", "melodic_steps_share", "voice_crossing_time_share")


def _num(x: Any, digits: int = 10) -> str:
    """Whole numbers as integers, other numbers with ``digits`` significant digits; nan stays nan."""
    if isinstance(x, float):
        if math.isnan(x):
            return "nan"
        if x == int(x) and abs(x) < 1e15:
            return str(int(x))
        return "%.*g" % (digits, x)
    return str(x)


def _token_ids(record: Any) -> List[int]:
    if not isinstance(record, dict) or "ids" not in record:
        raise ValueError("the line has no \"ids\"")
    ids = record["ids"]
    if not isinstance(ids, list) or not all(isinstance(t, int) and not isinstance(t, bool) for t in ids):
        raise ValueError("\"ids\" is not a list of integers")
    return ids


def _prefix_bars(record: Dict[str, Any], ids: List[int]) -> Optional[int]:
    prefix = record.get("prefix")
    if not isinstance(prefix, list) or ids[:len(prefix)] != prefix:
        return None
    return sum(1 for t in prefix if t == tokens.BAR)


def render_one(line: str, number: int, out_dir: str, program: int, tempo: float) -> Dict[str, Any]:
    """Write the files of one sample and return its row of the summary (column name -> value)."""
    stem = "sample_%03d" % number
    row: Dict[str, Any] = {name: "" for name in COLUMNS}
    row["sample"] = stem
    row["index"] = number
    try:
        record = json.loads(line)
        ids = _token_ids(record)
    except ValueError as exc:                      # includes json.JSONDecodeError
        row["error"] = "not a sample: %s" % exc
        return row
    row["index"] = record.get("index", number)
    row["seed"] = record.get("seed", "")
    row["tokens"] = len(ids)
    row["ended"] = record.get("ended") or ("eos" if ids and ids[-1] == tokens.EOS else "open")
    bars_from_prefix = _prefix_bars(record, ids)
    row["prefix_bars"] = "" if bars_from_prefix is None else bars_from_prefix
    with open(os.path.join(out_dir, stem + ".txt"), "w", encoding="utf-8") as fh:
        fh.write(tokens.describe(ids) + "\n")

    try:
        score = tokens.decode(ids, piece_id=stem)
    except (ValueError, IndexError) as exc:
        row["error"] = "cannot decode: %s" % exc
        return row
    row["voices"] = score.n_voices
    row["bars"] = len(score.bars)
    row["notes"] = sum(len(v.notes) for v in score.voices)
    row["duration_quarters"] = float(score.duration)
    try:
        score.save(os.path.join(out_dir, stem + ".json.gz"))
        midi.write_midi(score, os.path.join(out_dir, stem + ".mid"), tempo_bpm=tempo, program=program)
        profile = rules.profile(score)
        rates = rules.rates(profile)
    except Exception as exc:                        # one bad sample must not stop the run
        row["error"] = "%s: %s" % (type(exc).__name__, exc)
        return row
    row["parallel_fifths"] = float(profile["parallel_fifths"])
    row["parallel_octaves"] = float(profile["parallel_octaves"])
    for name in RATE_COLUMNS:
        row[name] = float(rates[name])
    return row


def _screen(row: Dict[str, Any], name: str) -> str:
    value = row[name]
    if value == "":
        return ""
    if name in RATE_COLUMNS:
        return "-" if math.isnan(value) else "%.3f" % value
    if name == "error":
        return str(value) if len(str(value)) <= 70 else str(value)[:67] + "..."
    return _num(value, 6)


def format_table(rows: Sequence[Dict[str, Any]]) -> str:
    """The summary as aligned text with short column heads."""
    table = [[SHORT[name] for name in COLUMNS]] + [[_screen(row, name) for name in COLUMNS] for row in rows]
    widths = [max(len(line[i]) for line in table) for i in range(len(COLUMNS))]
    left = {COLUMNS.index("sample"), COLUMNS.index("ended"), COLUMNS.index("error")}
    out = []
    for line in table:
        cells = [c.ljust(w) if i in left else c.rjust(w) for i, (c, w) in enumerate(zip(line, widths))]
        out.append("  ".join(cells).rstrip())
    return "\n".join(out)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Render samples to MIDI, scores, token dumps and a summary table.")
    ap.add_argument("samples", help="a .jsonl file written by python -m cpoint.sample")
    ap.add_argument("--out", required=True, help="directory for the output files (created if missing)")
    ap.add_argument("--program", type=int, default=midi.SQUARE_LEAD,
                    help="General MIDI program from 0: 80 square lead (default), 19 church organ, 6 harpsichord, "
                         "0 piano")
    ap.add_argument("--tempo", type=float, default=72.0, help="quarters per minute (default 72)")
    args = ap.parse_args(argv)
    if not 0 <= args.program <= 127:
        ap.error("--program must be in 0..127")
    if not 4 <= args.tempo <= 1000:
        ap.error("--tempo must be between 4 and 1000 quarters per minute")

    try:
        with open(args.samples, "r", encoding="utf-8") as fh:
            lines = [line for line in fh if line.strip()]
    except OSError as exc:
        print(f"error: cannot read {args.samples}: {exc}", file=sys.stderr)
        return 1
    os.makedirs(args.out, exist_ok=True)
    rows = [render_one(line, number, args.out, args.program, args.tempo) for number, line in enumerate(lines)]

    summary = os.path.join(args.out, "summary.tsv")
    with open(summary, "w", encoding="utf-8") as fh:
        fh.write("\t".join(COLUMNS) + "\n")
        for row in rows:
            cells = [_num(row[name]).replace("\t", " ").replace("\n", " ") for name in COLUMNS]
            fh.write("\t".join(cells) + "\n")
    print(format_table(rows))
    failed = sum(1 for row in rows if row["error"])
    print(f"{len(rows) - failed} of {len(rows)} samples rendered to {args.out}; summary in {summary}"
          + (f"; {failed} with an error, see the last column" if failed else ""), file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
