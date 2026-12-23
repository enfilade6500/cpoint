#!/usr/bin/env python3
"""Blind listening test: real held-out pieces and model samples that differ in nothing but the music.

  python scripts/blind_test.py make --ckpt CKPT --dataset DATASET --parsed PARSED --out DIR [--n 12]
  python scripts/blind_test.py make --samples [NAME=]FILE.jsonl ... --dataset DATASET --parsed PARSED --out DIR
  python scripts/blind_test.py score DIR

`make` writes numbered MIDI clips in shuffled order, half of them real pieces
of the dataset's validation and test splits (music the model never saw), half
of them model samples, with an answer sheet to fill in and a hidden key.
`score` compares the filled-in sheet with the key.

  DIR/clip_01.mid ...   the clips
  DIR/answers.txt       one line per clip: Bach or model, and a rating from 1 to 5
  DIR/key/              which clip is what (do not open before scoring), and the samples used
  DIR/result.md         written by `score`

What is made equal, so that only the music can give a clip away:

* Every clip, real or sampled, is decoded from tokens. A real piece therefore
  loses what the model cannot write (fermatas, ornaments, titles, voice
  names), and all clips are rendered by the same code with the same
  instrument, tempo and loudness.
* Only samples that ended by themselves are used: a sample cut off by
  --max-bars or by the model's context stops in mid-phrase.
* Lengths are matched: for every chosen sample, the real piece nearest to it
  in length (among those not yet taken) is used.
* Real pieces are transposed by a random amount within the range the training
  data was transposed by, because that is the spread of keys the model learned
  to write in. --no-transpose keeps the original keys.
* File names are numbers and the files hold no names.

With --ckpt the samples are drawn fresh, with a random seed, so the listener
has not heard them before. With --samples an existing file is used (several
files make several groups of model clips); do that only for samples nobody has
listened to yet.

`score` reports

* how many clips were identified correctly, and how often guessing alone would
  do as well or better (exact binomial tail);
* the mean rating of the real pieces and of each group of samples, and how
  often a difference that large arises when the labels are shuffled
  (permutation test, two-sided).

Twelve clips a side take about a quarter of an hour. With 24 clips, 17 or more
correct is what guessing achieves less than 5% of the time; fewer clips can
show only very large differences.
"""
import argparse
import contextlib
import csv
import io
import itertools
import json
import math
import os
import random
import re
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))

from cpoint.util import safe_console  # noqa: E402

safe_console()

from cpoint import midi  # noqa: E402
from cpoint import tokens as T  # noqa: E402
from cpoint.score import Score  # noqa: E402

HELD_OUT = ("val", "test")
P_LO, P_HI = 21, 108
EXACT_LIMIT = 200_000          # label shuffles enumerated exactly up to this many, sampled beyond
DRAWS = 20_000


# ---------------------------------------------------------------------------------------------- make

def natural_end(rec, ids):
    """True if the sample stopped by itself: an end token, and not the one --max-bars forces."""
    if rec.get("ended") != "eos":
        return False
    cap = rec.get("max_bars")
    return cap is None or sum(1 for t in ids if t == T.BAR) < cap


def read_samples(path):
    """(usable records, number of records): a usable record decodes and ended by itself."""
    good, total = [], 0
    with open(path, encoding="utf-8") as fh:
        for number, line in enumerate(fh):
            if not line.strip():
                continue
            total += 1
            try:
                rec = json.loads(line)
                ids = [int(t) for t in rec["ids"]]
                score = T.decode(ids)
            except (ValueError, KeyError, TypeError):
                continue
            if natural_end(rec, ids):
                good.append({"ids": ids, "score": score, "source": f"{os.path.basename(path)}#{rec.get('index', number)}",
                             "seed": rec.get("seed", "")})
    return good, total


def draw_fresh(args, key_dir, rng, want):
    """Sample from the checkpoint until `want` samples ended by themselves; returns the usable records."""
    from cpoint import sample          # needs torch
    path = os.path.join(key_dir, "samples.jsonl")
    good, lines, base = [], [], rng.randrange(100_000, 2_000_000_000)
    for attempt in range(5):
        need = want - len(good)
        if need <= 0:
            break
        part = os.path.join(key_dir, f"samples_part{attempt}.jsonl")
        count = math.ceil(need * 1.5) + 2
        argv = ["--ckpt", args.ckpt, "--out", part, "--n", str(count),
                "--seed", str(base + 10_000 * attempt), "--temperature", str(args.temperature),
                "--top-p", str(args.top_p), "--min-bars", str(args.min_bars), "--max-bars", str(args.max_bars),
                "--device", args.device]
        if args.no_parallels:
            argv.append("--no-parallels")
        print(f"drawing {count} samples from the model ...", flush=True)
        log = io.StringIO()                  # the sampler's per-sample lines say nothing the listener should read
        with contextlib.redirect_stdout(log):
            code = sample.main(argv)
        if code:
            print(log.getvalue(), end="")
            sys.exit(code)
        with open(part, encoding="utf-8") as fh:
            lines += [line for line in fh if line.strip()]
        try:
            os.remove(part)
        except OSError:              # a scanner may hold the file for a moment on Windows; it is in the key folder anyway
            pass
        with open(path, "w", encoding="utf-8") as fh:
            fh.writelines(lines)
        good, _ = read_samples(path)
    return good


def held_out_pieces(dataset, parsed):
    """Piece ids of the validation and test splits, and the transposition range of the training data."""
    try:
        with open(os.path.join(dataset, "pieces.tsv"), encoding="utf-8", newline="") as fh:
            ids = [r["piece_id"] for r in csv.DictReader(fh, delimiter="\t") if r.get("split") in HELD_OUT]
        with open(os.path.join(dataset, "meta.json"), encoding="utf-8") as fh:
            lo, hi = json.load(fh).get("build", {}).get("transpose", [0, 0])
    except (OSError, ValueError, KeyError) as exc:
        sys.exit(f"--dataset {dataset}: not a dataset directory ({exc})")
    if not ids:
        sys.exit(f"--dataset {dataset}: no validation or test pieces")
    missing = [p for p in ids if not os.path.isfile(os.path.join(parsed, *p.split("/")) + ".json.gz")]
    if missing:
        sys.exit(f"--parsed {parsed}: no parsed score for {missing[0]} (and {len(missing) - 1} more)")
    return sorted(ids), (int(lo), int(hi))


def as_the_model_would_write(score, shift):
    """The piece moved by `shift` semitones and passed through the tokens, or None if it does not fit them."""
    pitches = [n.pitch + shift for v in score.voices for n in v.notes]
    if pitches and not (P_LO <= min(pitches) and max(pitches) <= P_HI):
        return None
    try:
        return T.decode(T.encode(score.transpose(shift)))
    except (T.Untokenizable, ValueError):
        return None


def make(args):
    rng = random.Random(args.seed if args.seed is not None else int.from_bytes(os.urandom(8), "big"))
    key_dir = os.path.join(args.out, "key")
    if os.path.exists(os.path.join(key_dir, "key.tsv")) and not args.force:
        sys.exit(f"{args.out} already holds a test; score it, choose another --out, or pass --force to replace it")
    real_ids, (lo, hi) = held_out_pieces(args.dataset, args.parsed)

    # everything that can be checked is checked before anything is written
    groups = []
    if args.ckpt:
        if not os.path.isfile(args.ckpt):
            sys.exit(f"--ckpt: {args.ckpt} does not exist")
        if not 1 <= args.min_bars < args.max_bars:
            sys.exit("--min-bars must be at least 1 and less than --max-bars")
        names = ["model"]
    else:
        for item in args.samples:
            name, sep, path = item.partition("=")
            if not sep or os.path.exists(item):
                name, path = "model", item
            if name in ("bach", "") or name in [g[0] for g in groups]:
                sys.exit(f"--samples {item}: give every file its own name (NAME=FILE), other than 'bach'")
            if not os.path.isfile(path):
                sys.exit(f"--samples: {path} does not exist")
            good, total = read_samples(path)
            print(f"{path}: {total} samples, {len(good)} ended by themselves")
            if len(good) < args.n:
                sys.exit(f"{name}: only {len(good)} samples ended by themselves, {args.n} are needed; "
                         "lower --n or sample more")
            groups.append((name, good))
        names = [g[0] for g in groups]
    if len(real_ids) < args.n * len(names):
        sys.exit(f"the dataset has {len(real_ids)} held-out pieces, {args.n * len(names)} are needed; lower --n")

    os.makedirs(key_dir, exist_ok=True)
    for name in os.listdir(args.out):
        if re.fullmatch(r"clip_\d+\.mid", name) or name in ("answers.txt", "result.md"):
            os.remove(os.path.join(args.out, name))
    for name in os.listdir(key_dir):
        if name in ("key.tsv", "settings.json", "samples.jsonl") or re.fullmatch(r"samples_part\d+\.jsonl", name):
            os.remove(os.path.join(key_dir, name))
    if args.ckpt:
        good = draw_fresh(args, key_dir, rng, args.n)
        if len(good) < args.n:
            sys.exit(f"only {len(good)} of the samples drawn ended by themselves, {args.n} are needed; "
                     "lower --n or raise --max-bars")
        groups.append(("model", good))

    # model clips: n per group, drawn at random from the samples that ended by themselves
    clips = []
    for name, good in groups:
        for rec in rng.sample(good, args.n):
            clips.append({"truth": "model", "group": name, "score": rec["score"], "source": rec["source"],
                          "seed": rec["seed"], "shift": ""})

    # real clips: one per model clip, the nearest in length not yet taken, transposed like the training data
    candidates = [(pid, Score.load(os.path.join(args.parsed, *pid.split("/")) + ".json.gz")) for pid in real_ids]
    rng.shuffle(candidates)
    real = []
    for clip in rng.sample(clips, len(clips)):
        want = clip["score"].duration
        candidates.sort(key=lambda c: abs(c[1].duration - want))          # stable: ties stay in shuffled order
        while candidates:
            pid, score = candidates.pop(0)
            shifts = [0] if args.no_transpose else rng.sample(range(lo, hi + 1), hi - lo + 1)
            written = ((x, as_the_model_would_write(score, x)) for x in shifts)
            shift, plain = next(((x, p) for x, p in written if p is not None), (0, None))
            if plain is not None:
                real.append({"truth": "bach", "group": "bach", "score": plain, "source": pid, "seed": "",
                             "shift": shift})
                break
        else:
            sys.exit("ran out of held-out pieces that can be written in tokens; lower --n")
    clips += real
    rng.shuffle(clips)

    width = max(2, len(str(len(clips))))
    seconds = 0.0
    with open(os.path.join(key_dir, "key.tsv"), "w", encoding="utf-8") as fh:
        fh.write("clip\ttruth\tgroup\tsource\tseed\ttransposed\tbars\tquarters\n")
        for number, clip in enumerate(clips, 1):
            score = clip["score"]
            midi.write_midi(score, os.path.join(args.out, f"clip_{number:0{width}d}.mid"),
                            tempo_bpm=args.tempo, program=args.program)
            seconds += float(score.duration) * 60.0 / args.tempo
            fh.write(f"{number}\t{clip['truth']}\t{clip['group']}\t{clip['source']}\t{clip['seed']}\t"
                     f"{clip['shift']}\t{len(score.bars)}\t{float(score.duration):g}\n")
    with open(os.path.join(args.out, "answers.txt"), "w", encoding="utf-8") as fh:
        fh.write("# One line per clip: its number, then b (Bach) or m (model), then a rating from 1 (bad) to 5 (good).\n"
                 "# Example:   3  b  4\n"
                 "# Leave a line as it is to skip that clip.\n")
        for number in range(1, len(clips) + 1):
            fh.write(f"{number}\n")
    settings = {k: v for k, v in vars(args).items() if k != "func"}
    with open(os.path.join(key_dir, "settings.json"), "w", encoding="utf-8") as fh:
        json.dump(settings, fh, indent=1)

    n_model = len(clips) - len(real)
    print(f"wrote {len(clips)} clips to {args.out}: {len(real)} real pieces and {n_model} model samples, shuffled; "
          f"about {seconds / 60:.0f} minutes of music")
    print(f"  1. Listen to clip_{1:0{width}d}.mid ... clip_{len(clips):0{width}d}.mid, in any order, as often as you like.")
    print(f"  2. Fill in {os.path.join(args.out, 'answers.txt')}: for each clip b or m, and a rating from 1 to 5.")
    print(f"  3. Leave {key_dir} closed until then.")
    print(f"  4. python scripts/blind_test.py score {args.out}")


# --------------------------------------------------------------------------------------------- score

def binomial_tail(k, n):
    """P(k or more of n fair coin flips come up heads)."""
    return sum(math.comb(n, i) for i in range(k, n + 1)) / 2 ** n


def five_percent_line(n):
    """Smallest number correct out of n that guessing reaches less than 5% of the time, or None."""
    return next((k for k in range(n + 1) if binomial_tail(k, n) < 0.05), None)


def permutation_p(a, b, seed=0):
    """How often shuffling the labels gives a difference of means at least as large as the one seen (two-sided)."""
    pooled, na = list(a) + list(b), len(a)
    if not a or not b:
        return float("nan")

    def gap(first):
        rest = sum(pooled) - first
        return abs(first / na - rest / (len(pooled) - na))

    seen = gap(sum(a)) - 1e-12
    if math.comb(len(pooled), na) <= EXACT_LIMIT:
        hits = [gap(sum(c)) >= seen for c in itertools.combinations(pooled, na)]
        return sum(hits) / len(hits)
    rng = random.Random(seed)
    hits = sum(gap(sum(rng.sample(pooled, na))) >= seen for _ in range(DRAWS))
    return (hits + 1) / (DRAWS + 1)


def read_answers(path, n_clips):
    """{clip: (guess or None, rating or None)} from the answer sheet; exits with the line on a mistake."""
    answers = {}
    with open(path, "rb") as fh:
        raw = fh.read()
    # whatever the editor saved: UTF-8 with or without a byte-order mark, or UTF-16
    text = raw.decode("utf-16" if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig", errors="replace")
    for number, line in enumerate(text.splitlines(), 1):
        line = line.split("#")[0]
        fields = [f for f in re.split(r"[\s,;]+", line.strip()) if f]
        if not fields:
            continue
        where = f"{path}, line {number}"
        if not fields[0].isdigit() or not 1 <= int(fields[0]) <= n_clips:
            sys.exit(f"{where}: {fields[0]!r} is not a clip number between 1 and {n_clips}")
        clip, guess, rating = int(fields[0]), None, None
        if clip in answers:
            sys.exit(f"{where}: clip {clip} has two lines")
        for field in fields[1:]:
            low = field.lower()
            if low in ("b", "bach") and guess is None:
                guess = "bach"
            elif low in ("m", "model", "c", "computer") and guess is None:
                guess = "model"
            elif low.isdigit() and 1 <= int(low) <= 5 and rating is None:
                rating = int(low)
            else:
                sys.exit(f"{where}: cannot read {field!r}; write b or m, and a rating from 1 to 5")
        answers[clip] = (guess, rating)
    return answers


def pct(x):
    return f"{100 * x:.1f}%" if x >= 0.001 else "under 0.1%"


def score(args):
    key_path = os.path.join(args.dir, "key", "key.tsv")
    if not os.path.isfile(key_path):
        sys.exit(f"{args.dir} holds no test (no key/key.tsv)")
    with open(key_path, encoding="utf-8", newline="") as fh:
        key = {int(r["clip"]): r for r in csv.DictReader(fh, delimiter="\t")}
    answers = read_answers(os.path.join(args.dir, "answers.txt"), len(key))
    guessed = {c: g for c, (g, _) in answers.items() if g}
    rated = {c: r for c, (_, r) in answers.items() if r}
    if not guessed and not rated:
        sys.exit(f"{os.path.join(args.dir, 'answers.txt')} is not filled in yet")
    n_bach = sum(r["truth"] == "bach" for r in key.values())

    out = [f"# Blind listening test: {os.path.basename(os.path.normpath(args.dir))}", "",
           f"{len(key)} clips: {n_bach} real pieces, {len(key) - n_bach} model samples. "
           f"Answered: {len(guessed)} guesses, {len(rated)} ratings.", ""]
    if guessed:
        right = sum(key[c]["truth"] == g for c, g in guessed.items())
        n = len(guessed)
        line = five_percent_line(n)
        out += ["## Bach or model", "",
                f"- Correct: **{right} of {n}** ({100 * right / n:.0f}%).",
                f"- Guessing alone gets {right} or more of {n} right {pct(binomial_tail(right, n))} of the time."
                + (f" It gets {line} or more right less than 5% of the time." if line is not None else
                   f" With {n} clips even a perfect score would not rule out guessing.")]
        for truth, label in (("bach", "Real pieces"), ("model", "Model samples")):
            mine = [c for c in guessed if key[c]["truth"] == truth]
            out.append(f"- {label} called Bach: {sum(guessed[c] == 'bach' for c in mine)} of {len(mine)}.")
        out.append("")
    if rated:
        out += ["## Ratings (1 bad, 5 good)", "", "| | clips | mean | median |", "| --- | ---: | ---: | ---: |"]
        by_group = {}
        for c, r in rated.items():
            by_group.setdefault(key[c]["group"], []).append(r)
        order = ["bach"] + sorted(g for g in by_group if g != "bach")
        for g in order:
            v = sorted(by_group.get(g, []))
            if v:
                median = (v[(len(v) - 1) // 2] + v[len(v) // 2]) / 2
                out.append(f"| {'real pieces' if g == 'bach' else g} | {len(v)} | {sum(v) / len(v):.2f} | {median:g} |")
        out.append("")
        for g in order[1:]:
            a, b = by_group.get("bach", []), by_group[g]
            if a and b:
                diff = sum(a) / len(a) - sum(b) / len(b)
                out.append(f"- Real pieces minus {g}: {diff:+.2f}. Shuffling the labels gives a difference at least "
                           f"this large {pct(permutation_p(a, b))} of the time.")
        out.append("")
    out += ["## The clips", "", "| clip | was | guess | right | rating | bars | source | transposed |",
            "| ---: | --- | --- | --- | ---: | ---: | --- | ---: |"]
    for c in sorted(key):
        r = key[c]
        guess = guessed.get(c, "")
        right = "" if not guess else ("yes" if guess == r["truth"] else "no")
        was = "Bach" if r["truth"] == "bach" else r["group"]
        out.append(f"| {c} | {was} | {guess.capitalize()} | {right} | {rated.get(c, '')} | {r['bars']} | "
                   f"{r['source']} | {r['transposed']} |")
    text = "\n".join(out) + "\n"
    with open(os.path.join(args.dir, "result.md"), "w", encoding="utf-8") as fh:
        fh.write(text)
    print(text)
    print(f"wrote {os.path.join(args.dir, 'result.md')}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    mk = sub.add_parser("make", help="write the clips, the answer sheet and the hidden key")
    src = mk.add_mutually_exclusive_group(required=True)
    src.add_argument("--ckpt", help="draw fresh samples from this checkpoint (needs torch)")
    src.add_argument("--samples", nargs="+", metavar="[NAME=]FILE", help="use samples of these .jsonl files")
    mk.add_argument("--dataset", required=True, help="dataset directory; its validation and test pieces are the real clips")
    mk.add_argument("--parsed", required=True, help="directory of parsed scores")
    mk.add_argument("--out", required=True, help="directory for the test")
    mk.add_argument("--n", type=int, default=12,
                    help="model clips per group (default 12); as many real pieces are added")
    mk.add_argument("--seed", type=int, help="fixes the choice and the order; default: random")
    mk.add_argument("--temperature", type=float, default=1.0)
    mk.add_argument("--top-p", type=float, default=0.95)
    mk.add_argument("--min-bars", type=int, default=8)
    mk.add_argument("--max-bars", type=int, default=24)
    mk.add_argument("--no-parallels", action="store_true")
    mk.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    mk.add_argument("--no-transpose", action="store_true", help="keep the real pieces in their original keys")
    mk.add_argument("--tempo", type=float, default=72.0, help="quarters per minute (default 72)")
    mk.add_argument("--program", type=int, default=midi.CHURCH_ORGAN, help="General MIDI program (default 19, organ)")
    mk.add_argument("--force", action="store_true", help="replace a test that is already in --out")
    mk.set_defaults(func=make)
    sc = sub.add_parser("score", help="compare the filled-in answer sheet with the key")
    sc.add_argument("dir")
    sc.set_defaults(func=score)
    args = ap.parse_args()
    if args.command == "make" and args.n < 1:
        ap.error("--n must be at least 1")
    args.func(args)


if __name__ == "__main__":
    main()
