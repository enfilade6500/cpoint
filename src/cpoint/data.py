"""Training data: where token sequences come from and how they become batches.

A *source* hands out one training sequence at a time::

    ids, feats = source.sample(rng, context)    # int64 [T], int64 [T, 3], T <= context
    fixed = source.eval_set(context, n, seed)   # the same n sequences every time

``TokenFileSource`` reads a dataset directory (design section 7) and
``SyntheticSource`` invents sequences from a simple rule, so that the training
loop can be tested without any real data. ``collate`` turns a list of such
sequences into padded next-token batches.

This module needs numpy only. ``cpoint.tokens`` is imported inside
``TokenFileSource`` at the first sample, so everything else works without it.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

PAD, BOS = 0, 1  # design 4.2

Sample = Tuple[np.ndarray, np.ndarray]


class Source:
    """What the training loop needs from a data source."""

    def sample(self, rng: np.random.Generator, context: int) -> Sample:
        """One sequence of at most ``context`` tokens: ids ``[T]`` and features ``[T, 3]``."""
        raise NotImplementedError

    def eval_set(self, context: int, n: int, seed: int) -> List[Sample]:
        """``n`` sequences drawn with a private generator seeded with ``seed``.

        The list depends only on the source, ``context``, ``n`` and ``seed``
        (the first ``k`` entries are the same for every ``n >= k``), so a loss
        computed on it is comparable across steps and across runs.
        """
        rng = np.random.default_rng(seed)
        return [self.sample(rng, context) for _ in range(n)]

    def describe(self) -> Dict[str, Any]:
        """Short facts for the startup banner."""
        raise NotImplementedError


class SyntheticSource(Source):
    """Sequences from a rule that a tiny model learns in a few dozen steps.

    A sequence is ``BOS`` followed by groups of four tokens taken from the
    last 12 ids of the vocabulary: the first token of a group is random, each
    of the other three is its predecessor plus one (wrapping around). The
    sequence starts at a random place inside a group, and its length is random
    between ``context // 2`` and ``context``.

    Features: ``voice`` is the place in the group (1..4), ``beat`` is
    1 + the group number modulo 24 and ``sub`` is 1 + 12 * (place - 1); all 0
    on ``BOS``. The sequence starts at a random place, so the position alone
    does not tell where a group ends; the ``voice`` channel of the input does.

    One token in four is unpredictable, so the best possible loss is about
    ``ln(12) / 4 = 0.62`` nats per token (an untrained model has ``ln(207) =
    5.33``). Predicting from the current token alone, without the features,
    gives about 1.09.
    """

    ALPHABET = 12
    GROUP = 4

    def __init__(self, vocab_size: int = 207, feature_sizes: Sequence[int] = (9, 25, 49)) -> None:
        if vocab_size < 3 + self.ALPHABET:
            raise ValueError(f"vocab_size={vocab_size} is too small for the synthetic rule")
        if len(feature_sizes) != 3 or feature_sizes[0] < 5 or feature_sizes[1] < 25 or feature_sizes[2] < 38:
            raise ValueError(f"feature_sizes={tuple(feature_sizes)} is too small for the synthetic rule")
        self.vocab_size = int(vocab_size)
        self.base = self.vocab_size - self.ALPHABET

    def sample(self, rng: np.random.Generator, context: int) -> Sample:
        if context < 2:
            raise ValueError("context must be at least 2")
        n = int(rng.integers(max(2, context // 2), context + 1))
        j = np.arange(n - 1, dtype=np.int64) + int(rng.integers(0, self.GROUP))
        place, group = j % self.GROUP, j // self.GROUP
        firsts = rng.integers(0, self.ALPHABET, size=int(group[-1]) + 1)
        ids = np.empty(n, dtype=np.int64)
        ids[0] = BOS
        ids[1:] = self.base + (firsts[group] + place) % self.ALPHABET
        feats = np.zeros((n, 3), dtype=np.int64)
        feats[1:, 0] = place + 1
        feats[1:, 1] = 1 + group % 24
        feats[1:, 2] = 1 + 12 * place
        return ids, feats

    def describe(self) -> Dict[str, Any]:
        return {"kind": "synthetic", "sequences": None, "tokens": None}


class TokenFileSource(Source):
    """One split of a dataset directory.

    Layout (written by ``scripts/build_dataset.py``)::

        meta.json    {"vocab_size": 207, "feature_sizes": [9, 25, 49], "pad_id": 0,
                      "splits": {"train": [name, ...], "val": [...], "test": [...]}, ...}
        train.npz    tokens:  int16 [N]    all full-piece sequences, concatenated
                     offsets: int64 [n+1]  sequence i is tokens[offsets[i]:offsets[i+1]]
        val.npz, test.npz    the same

    ``sample`` picks a sequence with probability proportional to its length.
    If the whole piece fits in ``context`` it is returned whole with
    probability ``whole_piece_prob``. Otherwise a bar is chosen uniformly and
    the excerpt is built with ``cpoint.tokens.excerpt(ids, bar, context)``,
    where ``bar`` counts bars from 0 and bar 0 gives a sequence that still
    starts with ``BOS``. If that bar does not fit (``ValueError``), another
    bar is tried.

    Why ``whole_piece_prob``: with random bars alone, a piece that fits would
    be seen from its first bar only once in ``n_bars`` samples, so openings
    would be trained far less than endings.

    A piece that does not fit is started from its first bar (a ``BOS``-headed
    prefix of whole bars) with probability ``opening_prob``. Without it the
    opening of a long piece, a fugue exposition for instance, would be drawn
    only once in ``n_bars`` samples.
    """

    BAR_TRIES = 16
    SEQUENCE_TRIES = 64

    def __init__(self, data_dir: str, split: str, whole_piece_prob: float = 0.5,
                 tokens_module: Any = None, opening_prob: float = 0.2) -> None:
        if not 0.0 <= whole_piece_prob <= 1.0:
            raise ValueError("whole_piece_prob must be between 0 and 1")
        if not 0.0 <= opening_prob <= 1.0:
            raise ValueError("opening_prob must be between 0 and 1")
        self.data_dir = str(data_dir)
        self.split = split
        self.whole_piece_prob = float(whole_piece_prob)
        self.opening_prob = float(opening_prob)
        self._tokens_module = tokens_module  # tests pass a stand-in; None means cpoint.tokens

        meta_path = os.path.join(self.data_dir, "meta.json")
        if not os.path.isfile(meta_path):
            raise FileNotFoundError(f"{meta_path} not found: {self.data_dir!r} is not a dataset directory")
        with open(meta_path, encoding="utf-8") as fh:
            self.meta = json.load(fh)
        for key in ("vocab_size", "feature_sizes", "pad_id"):
            if key not in self.meta:
                raise ValueError(f"{meta_path} has no {key!r}")
        if self.meta["pad_id"] != PAD:
            raise ValueError(f"{meta_path}: pad_id is {self.meta['pad_id']}, this code assumes {PAD}")
        self.vocab_size = int(self.meta["vocab_size"])
        self.feature_sizes = tuple(int(n) for n in self.meta["feature_sizes"])

        npz_path = os.path.join(self.data_dir, split + ".npz")
        if not os.path.isfile(npz_path):
            raise FileNotFoundError(f"{npz_path} not found")
        with np.load(npz_path, allow_pickle=False) as z:
            for key in ("tokens", "offsets"):
                if key not in z.files:
                    raise ValueError(f"{npz_path} has no array {key!r}")
            tokens, offsets = z["tokens"], z["offsets"]
        if tokens.ndim != 1 or tokens.dtype.kind not in "iu":
            raise ValueError(f"{npz_path}: tokens must be a 1-D integer array")
        if offsets.ndim != 1 or offsets.dtype.kind not in "iu" or len(offsets) < 1:
            raise ValueError(f"{npz_path}: offsets must be a 1-D integer array with n+1 entries")
        offsets = offsets.astype(np.int64)
        if offsets[0] != 0 or offsets[-1] != len(tokens) or np.any(np.diff(offsets) < 0):
            raise ValueError(f"{npz_path}: offsets must rise from 0 to len(tokens)={len(tokens)}")
        if len(tokens) and (int(tokens.min()) < 0 or int(tokens.max()) >= self.vocab_size):
            raise ValueError(f"{npz_path}: token ids outside 0..{self.vocab_size - 1}")
        self.tokens, self.offsets = tokens, offsets

        names = self.meta.get("splits", {}).get(split)
        if names is None:
            names = [f"{split}:{i}" for i in range(len(self))]
        elif len(names) != len(self):
            raise ValueError(f"{meta_path} lists {len(names)} {split} sequences, {npz_path} holds {len(self)}")
        self.names: List[str] = list(names)
        self._n_bars: Dict[int, int] = {}

    def __len__(self) -> int:
        return len(self.offsets) - 1

    @property
    def n_tokens(self) -> int:
        return int(self.offsets[-1])

    def sequence(self, i: int) -> List[int]:
        return self.tokens[self.offsets[i]:self.offsets[i + 1]].tolist()

    def describe(self) -> Dict[str, Any]:
        return {"kind": "files", "dir": self.data_dir, "split": self.split,
                "sequences": len(self), "tokens": self.n_tokens}

    def _tk(self) -> Any:
        if self._tokens_module is None:  # deliberately late, see the module docstring
            self._tokens_module = importlib.import_module("cpoint.tokens")
        return self._tokens_module

    def sample(self, rng: np.random.Generator, context: int) -> Sample:
        if self.n_tokens == 0:
            raise ValueError(f"the {self.split} split of {self.data_dir} is empty")
        tk = self._tk()
        for _ in range(self.SEQUENCE_TRIES):
            # a uniformly random token position falls in a piece with probability ~ its length
            i = int(np.searchsorted(self.offsets[1:], rng.integers(0, self.n_tokens), side="right"))
            ids = self.sequence(i)
            if len(ids) <= context:
                if rng.random() < self.whole_piece_prob:
                    return self._finish(tk, ids, context, i)
            elif self.opening_prob > 0.0 and rng.random() < self.opening_prob:
                try:
                    return self._finish(tk, tk.excerpt(ids, 0, context), context, i)
                except ValueError:
                    pass  # the first bar alone is longer than the context; fall through to a random bar
            if i not in self._n_bars:
                self._n_bars[i] = len(tk.bar_starts(ids))
            for _ in range(self.BAR_TRIES if self._n_bars[i] else 0):
                bar = int(rng.integers(0, self._n_bars[i]))
                try:
                    out = tk.excerpt(ids, bar, context)
                except ValueError:
                    continue  # this bar alone is longer than the context
                return self._finish(tk, out, context, i)
        raise RuntimeError(
            f"no excerpt of at most {context} tokens found in the {self.split} split after "
            f"{self.SEQUENCE_TRIES} pieces; the context is too small for this data"
        )

    def _finish(self, tk: Any, ids: Sequence[int], context: int, i: int) -> Sample:
        out = np.asarray(ids, dtype=np.int64)
        if out.ndim != 1 or not 2 <= len(out) <= context:
            raise RuntimeError(
                f"excerpt of {self.names[i]} has {out.size} tokens; expected 2..{context} "
                "(cpoint.tokens.excerpt broke its contract)"
            )
        feats = np.asarray(tk.features(out.tolist()), dtype=np.int64)
        if feats.shape != (len(out), len(self.feature_sizes)):
            raise RuntimeError(
                f"cpoint.tokens.features returned shape {feats.shape} for {len(out)} tokens of {self.names[i]}"
            )
        return out, feats


def collate(samples: Sequence[Sample], pad_id: int = PAD, vocab_size: Optional[int] = None,
            feature_sizes: Optional[Sequence[int]] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Padded next-token batch: ``inputs [B, L]``, ``feats [B, L, C]``, ``targets [B, L]``.

    For a sequence ``ids`` of length T the inputs are ``ids[:-1]``, the targets
    ``ids[1:]`` and the features those of the inputs; ``L`` is the longest
    ``T - 1`` in the batch. Padding is ``pad_id`` in inputs and targets and 0
    in the features. If ``vocab_size`` and ``feature_sizes`` are given, the
    values are range-checked here, where the error message can be clear.
    """
    if not samples:
        raise ValueError("cannot collate an empty batch")
    width = max(len(ids) for ids, _ in samples) - 1
    if min(len(ids) for ids, _ in samples) < 2:
        raise ValueError("every sequence needs at least 2 tokens (one input, one target)")
    channels = samples[0][1].shape[1]
    inputs = np.full((len(samples), width), pad_id, dtype=np.int64)
    targets = np.full((len(samples), width), pad_id, dtype=np.int64)
    feats = np.zeros((len(samples), width, channels), dtype=np.int64)
    for b, (ids, f) in enumerate(samples):
        if f.shape != (len(ids), channels):
            raise ValueError(f"features of shape {f.shape} do not match {len(ids)} tokens")
        n = len(ids) - 1
        inputs[b, :n] = ids[:-1]
        targets[b, :n] = ids[1:]
        feats[b, :n] = f[:-1]
    if vocab_size is not None and (min(inputs.min(), targets.min()) < 0
                                   or max(inputs.max(), targets.max()) >= vocab_size):
        raise ValueError(f"token ids outside 0..{vocab_size - 1}")
    if feature_sizes is not None:
        top = feats.reshape(-1, channels).max(axis=0)
        if channels != len(feature_sizes) or feats.min() < 0 or np.any(top >= np.asarray(feature_sizes)):
            raise ValueError(f"feature values up to {top.tolist()} do not fit feature_sizes={tuple(feature_sizes)}")
    return inputs, feats, targets


def fingerprint(samples: Sequence[Sample]) -> str:
    """Short hash of a list of sequences, to tell whether two runs used the same evaluation set."""
    h = hashlib.sha1()
    for ids, feats in samples:
        h.update(np.asarray(ids, dtype=np.int64).tobytes())
        h.update(np.asarray(feats, dtype=np.int64).tobytes())
    return h.hexdigest()[:12]
