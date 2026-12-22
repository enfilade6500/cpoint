#!/usr/bin/env python3
"""Token-id prompt from the first bars of a parsed piece.

    python -I scripts/make_prompt.py SCORE.json.gz --bars K [--out FILE]

Encodes the score (a ``.json`` or ``.json.gz`` file as written by
``scripts/parse_corpus.py``) and writes the token ids of its first K bars,
separated by spaces: the sequence ``BOS NV_v BAR ...`` cut after the last token
of bar K, without ``EOS``. The result is a prefix for::

    python -m cpoint.sample --ckpt RUN/ckpt_best.pt --out samples.jsonl --prefix-file FILE

A pickup bar counts as a bar. The ids go to ``--out`` or, without it, to
standard output; a one-line description (piece, bars, voices, tokens) goes to
standard error. The score file is read as data only.

Exit status: 0 on success, 1 if the score cannot be read or tokenized, 2 for
bad arguments (K below 1 or above the number of bars of the piece).
"""
from __future__ import annotations

import argparse
import os
import sys
from typing import List, Optional, Sequence

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from cpoint.util import replace_file, safe_console  # noqa: E402,F401

safe_console()

from cpoint import tokens  # noqa: E402
from cpoint.score import Score  # noqa: E402


def prompt_ids(score: Score, bars: int) -> List[int]:
    """The ids of ``BOS NV_v`` and the first ``bars`` bars of ``score``; no ``EOS``.

    ``ValueError`` if the score has fewer bars, ``tokens.Untokenizable`` (a
    ``ValueError`` too) if it cannot be encoded.
    """
    ids = tokens.encode(score, add_eos=False)
    starts = tokens.bar_starts(ids)
    if not 1 <= bars <= len(starts):
        raise ValueError(f"--bars must be in 1..{len(starts)} for this piece, got {bars}")
    return ids[:starts[bars]] if bars < len(starts) else ids


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Write the token ids of the first bars of a parsed piece.")
    ap.add_argument("score", help="a parsed score, .json or .json.gz")
    ap.add_argument("--bars", type=int, required=True, help="number of bars to keep, counted from the start")
    ap.add_argument("--out", help="file to write the ids to (default: standard output)")
    args = ap.parse_args(argv)

    try:
        score = Score.load(args.score)
    except (OSError, EOFError, ValueError, KeyError, TypeError, IndexError) as exc:
        print(f"error: cannot read {args.score}: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    try:
        ids = prompt_ids(score, args.bars)
    except tokens.Untokenizable as exc:
        print(f"error: {args.score} cannot be tokenized: {exc}", file=sys.stderr)
        return 1
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    n_bars = len(score.bars)

    text = " ".join(str(i) for i in ids) + "\n"
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(text)
    else:
        sys.stdout.write(text)
    meters = []
    for bar in score.bars[:args.bars]:
        name = "%d/%d" % tuple(bar.meter)
        if not meters or meters[-1] != name:
            meters.append(name)
    print(f"{score.piece_id}: first {args.bars} of {n_bars} bars ({score.bars[args.bars - 1].end} of "
          f"{score.duration} quarters), {score.n_voices} voices, meter {' '.join(meters)}, {len(ids)} tokens"
          + (f" -> {args.out}" if args.out else ""), file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
