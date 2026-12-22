#!/usr/bin/env python3
"""Build a training dataset directory from parsed scores.

Usage:
  python3 -I scripts/build_dataset.py PARSED_DIR OUT_DIR --sources NAME [NAME ...]
          [--val-frac 0.1] [--test-frac 0.1] [--transpose -5 6] [--seed 0]
          [--min-voices 1] [--max-voices 8] [--exclude SUBSTRING ...]
          [--split-by unit|piece] [--pin DATASET_DIR ...] [--drop-doubling SHARE]
          [--keys SOURCE=N ...]

PARSED_DIR holds one Score per piece as written by scripts/parse_corpus.py.
OUT_DIR receives the layout described in docs/design.md section 7:

  meta.json    vocab_size, feature_sizes, pad_id, sequence names per split, build settings
  train.npz    tokens (int16, all sequences concatenated), offsets (int64, n+1)
  val.npz      same
  test.npz     same
  pieces.tsv   one row per piece: split, split unit, tokens, transpositions, or why it was left out

Leak control. Exact duplicates (same notes in every voice up to transposition)
are dropped. With --split-by unit (the default), pieces that share a melodic
run anywhere in the compared voices (by default 10 consecutive
interval-and-rhythm pairs, or 12 consecutive intervals whatever the rhythm, in
the top voice, up to transposition; for example two harmonizations of one
chorale tune) are linked into one split unit, transitively. A unit always
lands in one split as a whole, from a seeded hash, with the validation and
test quotas kept per source.

That linking is made for a corpus of short pieces that share tunes. In a large
mixed corpus runs of that length coincide by chance, the links chain, and most
pieces end up in one unit (the script warns when that happens). For such a
corpus use --split-by piece: every piece is its own unit.

Pinning (--pin DATASET_DIR ...). For pretraining data that must not spoil a
dataset built earlier:

* a piece that has a split in a pinned dataset keeps that split here;
* a piece that is not pinned but contains, in any voice, a melodic run of a
  held-out (validation or test) piece of a pinned dataset is left out
  (`linked_to_held_out`). The run lengths and the voices of the held-out
  piece that count are the ones the pinned dataset was built with;
* with --split-by unit, the other pieces of a unit that holds a held-out
  pinned piece go to that piece's split, and a unit that holds only pinned
  training pieces goes to training as a whole;
* an exact duplicate of a pinned piece inherits its split.

So nothing in the training split here is, or shares a tune with, a held-out
piece of a pinned dataset, and a model pretrained on this dataset can be
fine-tuned and evaluated on the pinned one.

Quality control. Pieces the parser flagged as stored upside down or as
rhythmically inconsistent, and pieces in which more than 5% of the notes are
not on a voice's main line (keyboard textures that are not voice-separated),
are left out; pieces.tsv says why.

Doubled parts (--drop-doubling SHARE, off by default). Ensemble scores often
carry a part that copies another (two continuo parts, a solo violin playing
along with the first violins). As voices of a texture those are endless
parallel unisons and octaves. With this option, while some pair of voices
has at least SHARE of the notes of its smaller voice in common (same onset,
same duration, same pitch class), the voice of that pair with fewer notes is
removed (the upper one on a tie). In the corpus fetched by fetch_data.py real
doublings measure 0.62 and up and everything else 0.51 and below, so 0.6
separates them.

Augmentation. Training pieces are transposed to every semitone shift in the
given range that keeps all pitches inside the vocabulary. Validation and test
pieces are kept in their original key only.

Balance (--keys SOURCE=N ...). Training draws sequences in proportion to
their length, so a source's weight is its share of the training tokens. To
keep one large source from crowding out the rest, --keys gives each training
piece of that source only N of the transpositions: the original key and N-1
others chosen per piece from a seeded hash.
"""
import argparse
import collections
import csv
import hashlib
import json
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))

from cpoint.util import replace_file, safe_console  # noqa: E402,F401

safe_console()

import numpy as np  # noqa: E402

from cpoint import tokens as T  # noqa: E402
from cpoint.score import Score  # noqa: E402

P_LO = T.VOCAB.index("P_21")
P_HI = T.VOCAB.index("P_108")
HELD_OUT = ("val", "test")
DOUBLING_MIN_NOTES = 20     # shorter voices are never judged to double another


def sha(text):
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def content_key(score):
    """Identical for two pieces with the same notes in every voice, up to transposition."""
    ref = next((n.pitch for v in score.voices for n in v.notes), 0)
    body = [[(str(n.onset), str(n.duration), n.pitch - ref) for n in v.notes] for v in score.voices]
    return sha(json.dumps(body))


def melodic_ngrams(score, n_rhythm, n_plain, which):
    """Every melodic run of the chosen voices that links two pieces when shared.

    Two kinds: n_rhythm consecutive (interval, inter-onset time) pairs, and
    n_plain consecutive intervals regardless of rhythm (0 turns a kind off).
    The second catches settings of one tune whose note values differ. Runs
    with fewer than three distinct elements (repeated notes, plain scales) are
    skipped: unrelated pieces share them.
    """
    out = set()
    voices = score.voices[:1] if which == "top" else score.voices
    for v in voices:
        pairs = [(b.pitch - a.pitch, b.onset - a.onset) for a, b in zip(v.notes, v.notes[1:])]
        plain = [p[0] for p in pairs]
        for kind, seq, n in (("r", pairs, n_rhythm), ("p", plain, n_plain)):
            if n <= 0:
                continue
            for i in range(len(seq) - n + 1):
                gram = tuple(seq[i:i + n])
                if len(set(gram)) >= 3:
                    out.add((kind,) + gram)
    return out


def doubling_share(a, b):
    """Share of the notes of the smaller voice that the other voice has too (onset, duration, pitch class)."""
    ka = {(n.onset, n.duration, n.pitch % 12) for n in a.notes}
    kb = {(n.onset, n.duration, n.pitch % 12) for n in b.notes}
    small = min(len(ka), len(kb))
    return len(ka & kb) / small if small >= DOUBLING_MIN_NOTES else 0.0


def drop_doublings(score, share):
    """The score without voices that double another one, and the names of the voices removed."""
    voices, dropped = list(score.voices), []
    while True:
        best = None
        for i in range(len(voices)):
            for j in range(i + 1, len(voices)):
                s = doubling_share(voices[i], voices[j])
                if s >= share and (best is None or s > best[0]):
                    best = (s, i, j)
        if best is None:
            break
        _, i, j = best
        k = i if len(voices[i].notes) <= len(voices[j].notes) else j
        dropped.append(voices[k].name)
        del voices[k]
    if not dropped:
        return score, dropped
    out = Score(piece_id=score.piece_id, voices=voices, bars=score.bars, source=score.source, title=score.title,
                composer=score.composer, key_signatures=score.key_signatures, keys=score.keys, meta=dict(score.meta))
    return out, dropped


class Groups:
    """Union-find over piece ids."""

    def __init__(self):
        self.parent = {}

    def find(self, x):
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def transpose_ids(ids, shift):
    """Token ids with every pitch token moved by `shift` semitones, or None if one leaves the vocabulary."""
    out = ids.copy()
    mask = (out >= P_LO) & (out <= P_HI)
    out[mask] += shift
    if mask.any() and (out[mask].min() < P_LO or out[mask].max() > P_HI):
        return None
    return out


def stronger(a, b):
    """Of two pinned splits (either may be None) the one that keeps more out of training."""
    for s in ("val", "test", "train"):
        if s in (a, b):
            return s
    return None


def read_pins(dirs, parsed_dir):
    """Pinned splits and the melodic runs of the held-out pinned pieces.

    Returns (pins, held_runs): pins maps piece id to split; held_runs is a
    list of (n_rhythm, n_plain, {run: piece id}), one entry per distinct pair
    of run lengths among the pinned datasets.
    """
    pins, by_params = {}, {}
    for d in dirs:
        try:
            with open(os.path.join(d, "meta.json"), encoding="utf-8") as fh:
                build = json.load(fh).get("build", {})
            with open(os.path.join(d, "pieces.tsv"), encoding="utf-8", newline="") as fh:
                rows = [r for r in csv.DictReader(fh, delimiter="\t") if r.get("split")]
        except (OSError, ValueError) as exc:
            sys.exit(f"--pin {d}: not a dataset directory ({exc})")
        n_r, n_p = int(build.get("link_ngram", 10)), int(build.get("link_interval_ngram", 12))
        which = build.get("link_voices", "top")
        runs = by_params.setdefault((n_r, n_p), {})
        count = collections.Counter()
        for row in rows:
            pid, split = row["piece_id"], row["split"]
            if pid in pins and pins[pid] != split:
                print(f"note: {pid} is {pins[pid]} in one pinned dataset and {split} in another; "
                      f"using {stronger(pins[pid], split)}", file=sys.stderr)
            pins[pid] = stronger(pins.get(pid), split)
            count[split] += 1
            if split in HELD_OUT:
                path = os.path.join(parsed_dir, *pid.split("/")) + ".json.gz"
                if not os.path.isfile(path):
                    sys.exit(f"--pin {d}: held-out piece {pid} has no parsed score at {path}")
                for g in melodic_ngrams(Score.load(path), n_r, n_p, which):
                    runs.setdefault(g, pid)
        print(f"pinned {d}: {count['train']} train, {count['val']} val, {count['test']} test "
              f"(runs of {n_r} interval-and-rhythm pairs or {n_p} intervals, {which} voice of the held-out pieces)")
    return pins, [(n_r, n_p, runs) for (n_r, n_p), runs in by_params.items()]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("parsed_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--sources", nargs="+", required=True)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--test-frac", type=float, default=0.1)
    ap.add_argument("--transpose", type=int, nargs=2, default=[-5, 6], metavar=("LOW", "HIGH"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-voices", type=int, default=1)
    ap.add_argument("--max-voices", type=int, default=8)
    ap.add_argument("--exclude", nargs="*", default=[], help="skip pieces whose id contains any of these")
    ap.add_argument("--link-ngram", type=int, default=10,
                    help="pieces sharing a melodic run of this many (interval, inter-onset) pairs form one split unit")
    ap.add_argument("--link-interval-ngram", type=int, default=12,
                    help="the same for runs of intervals regardless of rhythm; 0 turns it off")
    ap.add_argument("--skip-warnings", nargs="*", default=["voice_order_not_descending", "rhythm_inconsistent"],
                    help="leave out pieces the parser flagged with any of these warnings")
    ap.add_argument("--max-extras-share", type=float, default=0.05,
                    help="leave out pieces in which more than this share of the notes is not on a voice's main line")
    ap.add_argument("--link-voices", choices=["top", "all"], default="top",
                    help="which voices are compared when linking pieces into split units")
    ap.add_argument("--split-by", choices=["unit", "piece"], default="unit",
                    help="unit: pieces that share a melodic run stay together; piece: every piece on its own")
    ap.add_argument("--pin", nargs="*", default=[], metavar="DATASET_DIR",
                    help="datasets built earlier whose splits must be respected (see above)")
    ap.add_argument("--drop-doubling", type=float, default=0.0, metavar="SHARE",
                    help="remove voices that share at least this part of their notes with another voice; 0 = off")
    ap.add_argument("--keys", nargs="*", default=[], metavar="SOURCE=N",
                    help="training pieces of SOURCE get only N of the transpositions (the original key is one of them)")
    args = ap.parse_args()
    if not 0.0 <= args.drop_doubling <= 1.0:
        sys.exit("--drop-doubling must be between 0 and 1")
    keys = {}
    for item in args.keys:
        name, _, count = item.partition("=")
        if name not in args.sources or not count.isdigit() or int(count) < 1:
            sys.exit(f"--keys {item}: expected SOURCE=N with one of the --sources and N of at least 1")
        keys[name] = int(count)

    pins, held_runs = read_pins(args.pin, args.parsed_dir)

    pieces = []       # dicts: id, source, ids (np.int16) or None, reason
    for source in args.sources:
        root = os.path.join(args.parsed_dir, source)
        if not os.path.isdir(root):
            sys.exit(f"no parsed scores for source {source!r} under {args.parsed_dir}")
        paths = []
        for dirpath, _dirs, files in os.walk(root):
            paths += [os.path.join(dirpath, f) for f in files if f.endswith(".json.gz")]
        for path in sorted(paths):
            score = Score.load(path)
            rec = {"id": score.piece_id, "source": source, "ids": None, "reason": "", "unit": "", "split": "",
                   "voices": score.n_voices, "dropped": []}
            pieces.append(rec)
            if any(x in score.piece_id for x in args.exclude):
                rec["reason"] = "excluded"
                continue
            if args.drop_doubling > 0.0:
                score, rec["dropped"] = drop_doublings(score, args.drop_doubling)
                rec["voices"] = score.n_voices
            if not args.min_voices <= score.n_voices <= args.max_voices:
                rec["reason"] = "voice_count"
                continue
            flagged = [w for w in score.meta.get("warnings", []) if w in args.skip_warnings]
            if flagged:
                rec["reason"] = "warning:" + flagged[0]
                continue
            main = sum(len(v.notes) for v in score.voices)
            extra = sum(len(v.extras) for v in score.voices)
            if main + extra and extra / (main + extra) > args.max_extras_share:
                rec["reason"] = "extras_share"
                continue
            try:
                rec["ids"] = np.asarray(T.encode(score), dtype=np.int16)
            except T.Untokenizable as exc:
                rec["reason"] = "untokenizable:" + str(exc).split(":")[0].split()[0]
                continue
            rec["content"] = content_key(score)
            if args.split_by == "unit":
                rec["grams"] = melodic_ngrams(score, args.link_ngram, args.link_interval_ngram, args.link_voices)
            if rec["id"] not in pins:
                for n_r, n_p, runs in held_runs:
                    shared = melodic_ngrams(score, n_r, n_p, "all") & runs.keys()
                    if shared:
                        rec["near_held"] = min(runs[g] for g in shared)
                        break

    # exact duplicates: keep the first by id; the survivor inherits what a pinned duplicate was pinned to
    seen = {}
    for rec in sorted((r for r in pieces if r["ids"] is not None), key=lambda r: r["id"]):
        if rec["content"] in seen:
            first = seen[rec["content"]]
            rec["reason"] = "duplicate_of:" + first
            rec["ids"] = None
            if rec["id"] in pins:
                pins[first] = stronger(pins.get(first), pins[rec["id"]])
        else:
            seen[rec["content"]] = rec["id"]

    # pieces that contain a run of a held-out pinned piece stay out altogether (pinned pieces keep their split)
    for rec in pieces:
        if rec["ids"] is not None and rec["id"] not in pins and "near_held" in rec:
            rec["reason"] = "linked_to_held_out:" + rec["near_held"]
            rec["ids"] = None

    # split units: with --split-by unit, pieces that share any melodic run of --link-ngram pairs stay together
    kept = [r for r in pieces if r["ids"] is not None]
    groups = Groups()
    first_with = {}
    for rec in sorted(kept, key=lambda r: r["id"]):
        groups.find(rec["id"])
        for g in rec.pop("grams", ()):
            if g in first_with:
                groups.union(rec["id"], first_with[g])
            else:
                first_with[g] = rec["id"]
    del first_with
    for rec in kept:
        rec["unit"] = groups.find(rec["id"])

    # A unit lands in one split as a whole, even if its pieces come from several sources.
    # Quotas are kept per source: a unit counts toward the source of its first piece.
    units = collections.defaultdict(list)
    for r in kept:
        units[r["unit"]].append(r)
    largest = max((len(v) for v in units.values()), default=0)
    if args.split_by == "unit" and largest > max(25, len(kept) // 10):
        print(f"warning: one split unit holds {largest} of {len(kept)} pieces: melodic runs of this length link "
              "unrelated pieces in a corpus this large. Use --split-by piece, or longer --link-ngram and "
              "--link-interval-ngram.", file=sys.stderr)
    home = {r["id"]: r["source"] for r in kept}
    fixed = set()     # units whose split the pinned datasets decide
    for u, members in units.items():
        held = [pins[r["id"]] for r in members if pins.get(r["id"]) in HELD_OUT]
        if held:
            rest = "val" if "val" in held else "test"
            for r in members:
                r["split"] = pins.get(r["id"]) or rest
        elif any(r["id"] in pins for r in members):
            for r in members:
                r["split"] = "train"
        else:
            continue
        fixed.add(u)
    for source in args.sources:
        mine = sorted((u for u in units if home[u] == source), key=lambda u: sha(f"{args.seed}:{u}"))
        n = sum(len(units[u]) for u in mine)
        want_val, want_test = round(args.val_frac * n), round(args.test_frac * n)
        got_val = sum(r["split"] == "val" for u in mine if u in fixed for r in units[u])
        got_test = sum(r["split"] == "test" for u in mine if u in fixed for r in units[u])
        for u in mine:
            if u in fixed:
                continue
            if got_val < want_val:
                split, got_val = "val", got_val + len(units[u])
            elif got_test < want_test:
                split, got_test = "test", got_test + len(units[u])
            else:
                split = "train"
            for r in units[u]:
                r["split"] = split

    lo, hi = args.transpose
    out = {s: {"names": [], "arrays": []} for s in ("train", "val", "test")}
    for rec in sorted(kept, key=lambda r: r["id"]):
        shifts = list(range(lo, hi + 1)) if rec["split"] == "train" else [0]
        ready = {}
        for shift in shifts:
            ids = rec["ids"] if shift == 0 else transpose_ids(rec["ids"], shift)
            if ids is not None:
                ready[shift] = ids
        if rec["split"] == "train" and rec["source"] in keys and len(ready) > keys[rec["source"]]:
            others = sorted((x for x in ready if x != 0), key=lambda x: sha(f"{args.seed}:{rec['id']}:{x}"))
            chosen = set((([0] if 0 in ready else []) + others)[:keys[rec["source"]]])
            ready = {x: ids for x, ids in ready.items() if x in chosen}
        for shift in sorted(ready):
            out[rec["split"]]["names"].append(f"{rec['id']}@{shift:+d}")
            out[rec["split"]]["arrays"].append(ready[shift])
        rec["shifts"] = sorted(ready)

    os.makedirs(args.out_dir, exist_ok=True)
    for split, d in out.items():
        lengths = [len(a) for a in d["arrays"]]
        offsets = np.zeros(len(lengths) + 1, dtype=np.int64)
        offsets[1:] = np.cumsum(lengths)
        tokens = np.concatenate(d["arrays"]).astype(np.int16) if d["arrays"] else np.zeros(0, dtype=np.int16)
        np.savez_compressed(os.path.join(args.out_dir, split + ".npz"), tokens=tokens, offsets=offsets)
    meta = {
        "format": "cpoint-dataset-1",
        "vocab_size": T.VOCAB_SIZE,
        "feature_sizes": list(T.FEATURE_SIZES),
        "pad_id": T.PAD,
        "splits": {s: d["names"] for s, d in out.items()},
        "build": {"sources": args.sources, "val_frac": args.val_frac, "test_frac": args.test_frac,
                  "transpose": [lo, hi], "seed": args.seed, "min_voices": args.min_voices,
                  "max_voices": args.max_voices, "exclude": args.exclude,
                  "link_ngram": args.link_ngram, "link_interval_ngram": args.link_interval_ngram,
                  "link_voices": args.link_voices, "skip_warnings": args.skip_warnings,
                  "max_extras_share": args.max_extras_share, "split_by": args.split_by,
                  "pin": [os.path.basename(os.path.normpath(d)) for d in args.pin],
                  "drop_doubling": args.drop_doubling, "keys": keys},
    }
    with open(os.path.join(args.out_dir, "meta.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=1)
    with open(os.path.join(args.out_dir, "pieces.tsv"), "w", encoding="utf-8") as fh:
        fh.write("piece_id\tsource\tvoices\tsplit\tunit\ttokens\ttranspositions\tleft_out\tvoices_dropped\n")
        for r in sorted(pieces, key=lambda r: r["id"]):
            n = len(r["ids"]) if r["ids"] is not None else 0
            fh.write(f"{r['id']}\t{r['source']}\t{r['voices']}\t{r['split']}\t{r['unit']}\t{n}\t"
                     f"{len(r.get('shifts', []))}\t{r['reason']}\t{len(r['dropped'])}\n")

    print(f"{'source':24} {'pieces':>6} {'kept':>5} {'train':>6} {'val':>4} {'test':>5} {'units':>6}  left out")
    for source in args.sources:
        mine = [r for r in pieces if r["source"] == source]
        k = [r for r in mine if r["ids"] is not None]
        why = collections.Counter(r["reason"] if r["reason"].startswith(("untok", "warning")) else r["reason"].split(":")[0]
                                  for r in mine if r["ids"] is None)
        c = collections.Counter(r["split"] for r in k)
        print(f"{source:24} {len(mine):>6} {len(k):>5} {c['train']:>6} {c['val']:>4} {c['test']:>5} "
              f"{len({r['unit'] for r in k}):>6}  {dict(why) if why else ''}")
    if args.drop_doubling > 0.0:
        n = sum(1 for r in pieces if r["ids"] is not None and r["dropped"])
        print(f"doubled parts removed from {n} of the kept pieces")
    for split, d in out.items():
        total = sum(len(a) for a in d["arrays"])
        print(f"{split:5} sequences {len(d['names']):>6}  tokens {total:>10,}")


if __name__ == "__main__":
    main()
