#!/usr/bin/env python3
"""Compare sampling settings for one checkpoint: sample, render, and tabulate against Bach.

Usage:
  python scripts/sweep_sampling.py --ckpt RUN/ckpt_best.pt --dataset DATASET --parsed PARSED --out DIR
         [--settings 1.0:0.95 0.9:0.95 0.8:0.9 0.7:0.9 1.0:0.95:np 0.8:0.9:np]
         [--n 16] [--min-bars 8] [--max-bars 24] [--seed 0] [--device auto] [--no-render] [--reuse]

A setting is TEMPERATURE:TOP_P, with ":np" appended to forbid parallel fifths
and octaves while sampling (cpoint.masks.no_parallels). Every setting uses the
same seeds, so the differences come from the setting alone.

For each setting DIR receives NAME.jsonl (the samples, in the format of
cpoint.sample) and, unless --no-render, a folder NAME with MIDI files. The
table goes to the screen, to DIR/sweep.tsv and to DIR/sweep.md. Its columns:

  ended       samples that ended by themselves (the rest hit --max-bars)
  bars        median length in bars
  parallels   parallel fifths, octaves and unisons per piece
  chords      share of time the voices form a chord (cpoint.harmony), then on the beat only
  diss time   share of voice-pair time that is dissonant
  unexpl.     share of dissonances that fit no pattern (passing, neighbour, suspension ...)
  by leap     share of dissonances left by leap
  lone moves  share of the instants with a new note at which only one voice moves (cpoint.texture)
  in bass     share of those lone moves made by the lowest voice
  top 8ths    share of the top voice's notes that last an eighth or less
  repeats     share of the inner voices' melodic intervals that are repeated notes
  drones      pieces in which an upper voice spends more than half of the piece on one pitch
  copied      samples that share a longer all-voices run with a training piece than any held-out piece does
  openings    distinct soprano openings among the samples (variety)

The first two rows are the real chorales, training and held-out: the target.
The columns from "parallels" to "by leap" say how often notes are wrong; the
five after them say how plain the texture is. Lower temperature trades the
first kind of fault for the second, so read both.

With --reuse, sample files that are already in DIR are measured again instead
of being sampled again: the way to get a new table after an update of this
script, in seconds and without a GPU.
"""
import argparse
import csv
import json
import os
import statistics
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))

from cpoint import rules  # noqa: E402
from cpoint import tokens as T  # noqa: E402
from cpoint.evalmetrics import MemorizationIndex  # noqa: E402
from cpoint.harmony import chord_profile, chord_rates  # noqa: E402
from cpoint.score import Score  # noqa: E402
from cpoint.texture import texture_profile, texture_rates  # noqa: E402
from cpoint.util import safe_console  # noqa: E402

DEFAULT_SETTINGS = ["1.0:0.95", "0.9:0.95", "0.8:0.9", "0.7:0.9", "1.0:0.95:np", "0.8:0.9:np"]
COLUMNS = ["setting", "pieces", "ended", "bars", "parallels", "chords", "chords on beat", "diss time", "unexpl.",
           "by leap", "lone moves", "in bass", "top 8ths", "repeats", "drones", "copied", "openings"]


def parse_setting(text):
    parts = text.split(":")
    if len(parts) not in (2, 3) or (len(parts) == 3 and parts[2] != "np"):
        raise argparse.ArgumentTypeError(f"{text!r} is not TEMPERATURE:TOP_P or TEMPERATURE:TOP_P:np")
    try:
        temperature, top_p = float(parts[0]), float(parts[1])
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r}: temperature and top-p must be numbers")
    name = f"t{parts[0]}_p{parts[1]}" + ("_np" if len(parts) == 3 else "")
    return {"name": name, "temperature": temperature, "top_p": top_p, "no_parallels": len(parts) == 3}


def opening(score, n=12):
    notes = score.voices[0].notes[: n + 1]
    return tuple((b.pitch - a.pitch, b.onset - a.onset) for a, b in zip(notes, notes[1:]))


def measure(scores, index=None, held_out_max=None, ended=None):
    """One table row (without the name) for a group of scores."""
    n = len(scores)
    if n == 0:
        return ["0"] + ["-"] * (len(COLUMNS) - 2)
    profiles = [rules.profile(s) for s in scores]
    pooled, rate = rules.pool(profiles), rules.rates(profiles)
    chords = chord_rates([chord_profile(s) for s in scores])
    textures = [texture_profile(s) for s in scores]
    texture = texture_rates(textures)
    parallels = (pooled["parallel_fifths"] + pooled["parallel_octaves"] + pooled["parallel_unisons"]) / n
    if index is None:
        copied = "-"
    else:
        copied = str(sum(index.polyphonic(s).length > held_out_max for s in scores))

    def pct(x):
        return "-" if x != x else f"{100 * x:.1f}%"

    return [str(n), "-" if ended is None else f"{ended}/{n}", f"{statistics.median(len(s.bars) for s in scores):g}",
            f"{parallels:.2f}", pct(chords["chord_share"]), pct(chords["chord_share_on_beat"]),
            pct(rate["dissonant_pair_time_share"]), pct(rate["diss_other_share"]),
            pct(rate["dissonances_left_by_leap_share"]), pct(texture["lone_move_share"]),
            pct(texture["lone_moves_in_bass"]), pct(texture["top_short_share"]), pct(texture["inner_repeat_share"]),
            f"{sum(t['static_pieces'] for t in textures)}/{n}", copied,
            f"{len({opening(s) for s in scores})}/{n}"]


def main():
    safe_console()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--dataset", required=True, help="dataset directory (for the list of training and held-out pieces)")
    ap.add_argument("--parsed", required=True, help="directory of parsed scores")
    ap.add_argument("--out", required=True)
    ap.add_argument("--settings", nargs="+", type=parse_setting, default=None)
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--min-bars", type=int, default=8)
    ap.add_argument("--max-bars", type=int, default=24)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--no-render", action="store_true")
    ap.add_argument("--reuse", action="store_true", help="keep sample files that already exist instead of sampling again")
    args = ap.parse_args()
    settings = args.settings or [parse_setting(s) for s in DEFAULT_SETTINGS]
    os.makedirs(args.out, exist_ok=True)

    # the real pieces: target values and the copying threshold
    groups = {"train": [], "held": []}
    with open(os.path.join(args.dataset, "pieces.tsv"), encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            if row["split"]:
                path = os.path.join(args.parsed, row["piece_id"] + ".json.gz")
                groups["train" if row["split"] == "train" else "held"].append(Score.load(path))
    index = MemorizationIndex(groups["train"])
    held_out_max = max((index.polyphonic(s).length for s in groups["held"]), default=0)
    table = [["Bach, training"] + measure(groups["train"]), ["Bach, held-out"] + measure(groups["held"])]
    print(f"{len(groups['train'])} training and {len(groups['held'])} held-out pieces; "
          f"longest all-voices run a held-out piece shares with a training piece: {held_out_max} slices", flush=True)

    from cpoint import sample  # needs torch; imported after the cheap checks
    for st in settings:
        path = os.path.join(args.out, st["name"] + ".jsonl")
        if not (args.reuse and os.path.exists(path)):
            argv = ["--ckpt", args.ckpt, "--out", path, "--n", str(args.n), "--seed", str(args.seed),
                    "--temperature", str(st["temperature"]), "--top-p", str(st["top_p"]),
                    "--min-bars", str(args.min_bars), "--max-bars", str(args.max_bars), "--device", args.device]
            if st["no_parallels"]:
                argv.append("--no-parallels")
            print(f"-- {st['name']}", flush=True)
            code = sample.main(argv)
            if code:
                return code
        if not args.no_render:
            subprocess.run([sys.executable, os.path.join(REPO, "scripts", "render_samples.py"), path,
                            "--out", os.path.join(args.out, st["name"])], stdout=subprocess.DEVNULL, check=False)
        scores, ended = [], 0
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                rec = json.loads(line)
                try:
                    scores.append(T.decode(rec["ids"]))
                except (ValueError, KeyError):
                    continue
                ended += rec.get("ended") == "eos" and sum(1 for t in rec["ids"] if t == T.BAR) < args.max_bars
        table.append([st["name"]] + measure(scores, index, held_out_max, ended))

    widths = [max(len(COLUMNS[i]), max(len(r[i]) for r in table)) for i in range(len(COLUMNS))]
    lines = ["  ".join(c.ljust(w) if i == 0 else c.rjust(w) for i, (c, w) in enumerate(zip(row, widths)))
             for row in [COLUMNS] + table]
    print("\n" + "\n".join(lines))
    with open(os.path.join(args.out, "sweep.tsv"), "w", encoding="utf-8", newline="\n") as fh:
        for row in [COLUMNS] + table:
            fh.write("\t".join(row) + "\n")
    with open(os.path.join(args.out, "sweep.md"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write("| " + " | ".join(COLUMNS) + " |\n| " + " | ".join("---" for _ in COLUMNS) + " |\n")
        for row in table:
            fh.write("| " + " | ".join(row) + " |\n")
    print(f"\nwrote {os.path.join(args.out, 'sweep.md')}; samples and MIDI are in {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
