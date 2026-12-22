#!/usr/bin/env python3
"""Build a training dataset directory from parsed scores.

Usage:
  python3 -I scripts/build_dataset.py PARSED_DIR OUT_DIR --sources NAME [NAME ...]
          [--val-frac 0.1] [--test-frac 0.1] [--transpose -5 6] [--seed 0]
          [--min-voices 1] [--max-voices 8] [--exclude SUBSTRING ...]

PARSED_DIR holds one Score per piece as written by scripts/parse_corpus.py.
OUT_DIR receives the layout described in docs/design.md section 7:

  meta.json    vocab_size, feature_sizes, pad_id, sequence names per split, build settings
  train.npz    tokens (int16, all sequences concatenated), offsets (int64, n+1)
  val.npz      same
  test.npz     same
  pieces.tsv   one row per piece: split, split unit, tokens, transpositions, or why it was left out

Leak control. Exact duplicates (same notes in every voice up to transposition)
are dropped. Pieces that share a melodic run anywhere in the compared voices
(by default 12 consecutive interval-and-rhythm pairs of the top voice, up to
transposition; for example two harmonizations of one chorale tune) are linked
into one split unit, transitively, and always land in the same split. Splits
are assigned per source, by unit, from a seeded hash, so they do not change
when other sources are added.

Augmentation. Training pieces are transposed to every semitone shift in the
given range that keeps all pitches inside the vocabulary. Validation and test
pieces are kept in their original key only.
"""
import argparse
import collections
import hashlib
import json
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))

import numpy as np  # noqa: E402

from cpoint import tokens as T  # noqa: E402
from cpoint.score import Score  # noqa: E402

P_LO = T.VOCAB.index("P_21")
P_HI = T.VOCAB.index("P_108")


def sha(text):
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def content_key(score):
    """Identical for two pieces with the same notes in every voice, up to transposition."""
    ref = next((n.pitch for v in score.voices for n in v.notes), 0)
    body = [[(str(n.onset), str(n.duration), n.pitch - ref) for n in v.notes] for v in score.voices]
    return sha(json.dumps(body))


def melodic_ngrams(score, n, which):
    """Hashes of every run of n (interval, inter-onset time) pairs in the chosen voices.

    Runs with fewer than three distinct pairs (repeated notes, plain scales in
    equal values) are skipped: they are shared by unrelated pieces.
    """
    out = set()
    voices = score.voices[:1] if which == "top" else score.voices
    for v in voices:
        seq = [(b.pitch - a.pitch, b.onset - a.onset) for a, b in zip(v.notes, v.notes[1:])]
        for i in range(len(seq) - n + 1):
            gram = tuple(seq[i:i + n])
            if len(set(gram)) >= 3:
                out.add(hash(gram))
    return out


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
    ap.add_argument("--link-ngram", type=int, default=12,
                    help="pieces sharing a melodic run of this many (interval, inter-onset) pairs form one split unit")
    ap.add_argument("--link-voices", choices=["top", "all"], default="top",
                    help="which voices are compared when linking pieces into split units")
    args = ap.parse_args()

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
                   "voices": score.n_voices}
            pieces.append(rec)
            if any(x in score.piece_id for x in args.exclude):
                rec["reason"] = "excluded"
                continue
            if not args.min_voices <= score.n_voices <= args.max_voices:
                rec["reason"] = "voice_count"
                continue
            try:
                rec["ids"] = np.asarray(T.encode(score), dtype=np.int16)
            except T.Untokenizable as exc:
                rec["reason"] = "untokenizable:" + str(exc).split(":")[0].split()[0]
                continue
            rec["content"] = content_key(score)
            rec["grams"] = melodic_ngrams(score, args.link_ngram, args.link_voices)

    # exact duplicates: keep the first by id
    seen = {}
    for rec in sorted((r for r in pieces if r["ids"] is not None), key=lambda r: r["id"]):
        if rec["content"] in seen:
            rec["reason"] = "duplicate_of:" + seen[rec["content"]]
            rec["ids"] = None
        else:
            seen[rec["content"]] = rec["id"]

    # split units: pieces that share any melodic run of --link-ngram pairs stay together
    kept = [r for r in pieces if r["ids"] is not None]
    groups = Groups()
    first_with = {}
    for rec in sorted(kept, key=lambda r: r["id"]):
        groups.find(rec["id"])
        for g in rec.pop("grams"):
            if g in first_with:
                groups.union(rec["id"], first_with[g])
            else:
                first_with[g] = rec["id"]
    for rec in kept:
        rec["unit"] = groups.find(rec["id"])

    # per-source assignment by seeded hash of the unit
    for source in args.sources:
        mine = [r for r in kept if r["source"] == source]
        units = collections.defaultdict(list)
        for r in mine:
            units[r["unit"]].append(r)
        order = sorted(units, key=lambda u: sha(f"{args.seed}:{u}"))
        n = len(mine)
        want_val, want_test = round(args.val_frac * n), round(args.test_frac * n)
        got_val = got_test = 0
        for u in order:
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
        shifts = range(lo, hi + 1) if rec["split"] == "train" else [0]
        used = []
        for shift in shifts:
            ids = rec["ids"] if shift == 0 else transpose_ids(rec["ids"], shift)
            if ids is None:
                continue
            out[rec["split"]]["names"].append(f"{rec['id']}@{shift:+d}")
            out[rec["split"]]["arrays"].append(ids)
            used.append(shift)
        rec["shifts"] = used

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
                  "link_ngram": args.link_ngram, "link_voices": args.link_voices},
    }
    with open(os.path.join(args.out_dir, "meta.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=1)
    with open(os.path.join(args.out_dir, "pieces.tsv"), "w", encoding="utf-8") as fh:
        fh.write("piece_id\tsource\tvoices\tsplit\tunit\ttokens\ttranspositions\tleft_out\n")
        for r in sorted(pieces, key=lambda r: r["id"]):
            n = len(r["ids"]) if r["ids"] is not None else 0
            fh.write(f"{r['id']}\t{r['source']}\t{r['voices']}\t{r['split']}\t{r['unit']}\t{n}\t"
                     f"{len(r.get('shifts', []))}\t{r['reason']}\n")

    print(f"{'source':24} {'pieces':>6} {'kept':>5} {'train':>6} {'val':>4} {'test':>5} {'units':>6}  left out")
    for source in args.sources:
        mine = [r for r in pieces if r["source"] == source]
        k = [r for r in mine if r["ids"] is not None]
        why = collections.Counter(r["reason"].split(":")[0] + (":" + r["reason"].split(":")[1] if r["reason"].startswith("untok") else "")
                                  for r in mine if r["ids"] is None)
        c = collections.Counter(r["split"] for r in k)
        print(f"{source:24} {len(mine):>6} {len(k):>5} {c['train']:>6} {c['val']:>4} {c['test']:>5} "
              f"{len({r['unit'] for r in k}):>6}  {dict(why) if why else ''}")
    for split, d in out.items():
        total = sum(len(a) for a in d["arrays"])
        print(f"{split:5} sequences {len(d['names']):>6}  tokens {total:>10,}")


if __name__ == "__main__":
    main()
