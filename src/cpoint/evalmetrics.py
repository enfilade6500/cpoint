"""Evaluation metrics for generated counterpoint.

``docs/evaluation.md`` is the specification; every number this module returns
is defined there. Four questions, one group of functions each:

* **Memorization** -- is a piece copied from the training set?
  ``MemorizationIndex(train_scores)`` is built once; ``index.melodic(score)``
  and ``index.polyphonic(score)`` give the longest run the score shares with
  any training piece (one voice, or all voices at once) and where it was found.
* **Imitation** -- do the voices share melodic material at a time offset?
  ``imitation(score)`` gives the share of notes inside an imitated figure and
  how the voices enter.
* **Rule rates** -- ``compare_rates(sample_profiles, reference_profiles)``
  tabulates the pooled rates of ``cpoint.rules`` side by side and marks the
  differences that the counts support.
* **Shape** -- ``shape(score)`` and ``shape_summary(shapes)``: length, notes
  and range per voice, how many voices sound.

Everything is computed from pitch differences and exact ``Fraction`` time, so
every result is unchanged when a score is transposed. Works on ``Score``
objects only; standard library and numpy.
"""
from __future__ import annotations

import bisect
import math
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from . import rules, tokens
from .score import TICKS_PER_QUARTER, Score, Slice

__all__ = [
    "melodic_sequence", "slice_sequence", "Match", "MemorizationIndex",
    "percentile_rank", "summary",
    "IMITATION_N", "IMITATION_WINDOW", "ENTRY_N", "interval_class", "Entry", "Imitation", "imitation",
    "pool_imitation",
    "HEADLINE_RATES", "NOT_FOR_GENERATED", "RateRow", "compare_rates",
    "shape", "shape_summary",
    "prefix_boundary", "ends_with_eos",
]


# =========================================================================== memorization
def melodic_sequence(score: Score, voice: int) -> List[Tuple[int, int, int]]:
    """One symbol per pair of consecutive notes of a voice: ``(interval, ioi numerator, ioi denominator)``.

    ``interval`` is the pitch difference in semitones and the inter-onset time
    is the exact distance between the two onsets in quarters (a rest between
    the notes is part of it). A voice with n notes gives n - 1 symbols.
    """
    notes = score.voices[voice].notes
    out = []
    for a, b in zip(notes, notes[1:]):
        ioi = b.onset - a.onset
        out.append((b.pitch - a.pitch, ioi.numerator, ioi.denominator))
    return out


_START = "start"


def slice_sequence(score: Score, slices: Optional[Sequence[Slice]] = None) -> List[tuple]:
    """One symbol per slice of ``Score.slices()``: ``(move, shape, duration numerator, duration denominator)``.

    The *anchor* of a slice is the pitch of its lowest-numbered sounding voice.
    ``shape`` has one entry per voice: ``None`` for a rest, else ``(pitch -
    anchor, note begins here)``. ``move`` is the anchor minus the anchor of the
    latest earlier slice in which a voice sounds (``"start"`` if there is
    none, ``None`` in a slice where nothing sounds). Two runs of consecutive
    slices have equal symbols exactly when they are the same music in every
    voice up to one common transposition (and enter their first slice by the
    same anchor move).
    """
    out = []
    anchor: Optional[int] = None
    for s in (score.slices() if slices is None else slices):
        dur = s.end - s.start
        ref = next((p for p in s.pitches if p is not None), None)
        if ref is None:
            out.append((None, (None,) * len(s.pitches), dur.numerator, dur.denominator))
            continue
        move: Any = _START if anchor is None else ref - anchor
        shape_ = tuple(None if p is None else (p - ref, o) for p, o in zip(s.pitches, s.onsets))
        out.append((move, shape_, dur.numerator, dur.denominator))
        anchor = ref
    return out


_SEP = -2        # between indexed sequences; never equal to a query code
_UNKNOWN = -1    # a query symbol that occurs nowhere in the index
_MULT = np.uint64(0x9E3779B97F4A7C15)


def _ngram_hashes(arr: np.ndarray, n: int) -> Tuple[np.ndarray, np.ndarray]:
    """64-bit hashes of the windows of length n of an int64 array, and which windows hold no negative code."""
    m = len(arr) - n + 1
    if m <= 0:
        return np.zeros(0, dtype=np.uint64), np.zeros(0, dtype=bool)
    a = (arr + 3).astype(np.uint64)
    h = np.zeros(m, dtype=np.uint64)
    for d in range(n):
        h = h * _MULT + a[d:d + m]          # wraps modulo 2**64
    bad = np.concatenate((np.zeros(1, dtype=np.int64), np.cumsum(arr < 0)))
    return h, (bad[n:] - bad[:-n]) == 0


class _SeqIndex:
    """Sequences of hashable symbols, searchable for the longest run shared with a query.

    Symbols are numbered, all sequences are laid end to end with separators,
    and the positions of every n-gram (n = ``seed``) are grouped by a 64-bit
    hash. A query looks up its own n-grams (the seeds), keeps the hits that
    cannot be extended to the left, and extends them to the right symbol by
    symbol, all hits at once. Hits are verified from their first symbol, so a
    hash collision cannot produce a false match. If no seed matches, shorter
    n-grams are tried (their tables are built on first use), so the result is
    exact for every length.
    """

    _CHUNK = 1 << 20     # most candidate pairs handled at once

    def __init__(self, seed: int) -> None:
        if seed < 1:
            raise ValueError("seed length must be at least 1")
        self.seed = seed
        self._codes: Dict[Any, int] = {}
        self._parts: List[np.ndarray] = []
        self._starts: List[int] = []
        self._owner: List[int] = []
        self._size = 0
        self._tables: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        self._text: Optional[np.ndarray] = None
        self._start_arr = np.zeros(0, dtype=np.int64)
        self._owner_arr = np.zeros(0, dtype=np.int64)

    def __len__(self) -> int:
        return len(self._starts)

    def add(self, symbols: Sequence[Any], owner: int) -> int:
        """Add one sequence belonging to piece number ``owner``; returns the sequence number."""
        codes = self._codes
        arr = np.fromiter((codes.setdefault(s, len(codes)) for s in symbols), dtype=np.int64, count=len(symbols))
        self._starts.append(self._size)
        self._owner.append(owner)
        self._parts.append(arr)
        self._parts.append(np.full(1, _SEP, dtype=np.int64))
        self._size += len(arr) + 1
        self._text = None
        self._tables.clear()
        return len(self._starts) - 1

    def _freeze(self) -> np.ndarray:
        if self._text is None:
            self._text = np.concatenate(self._parts) if self._parts else np.full(1, _SEP, dtype=np.int64)
            self._start_arr = np.asarray(self._starts, dtype=np.int64)
            self._owner_arr = np.asarray(self._owner, dtype=np.int64)
        return self._text

    def _table(self, n: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        table = self._tables.get(n)
        if table is None:
            h, valid = _ngram_hashes(self._freeze(), n)
            pos = np.flatnonzero(valid)
            hv = h[pos]
            order = np.argsort(hv, kind="stable")        # equal hashes stay in position order
            keys, first, counts = np.unique(hv[order], return_index=True, return_counts=True)
            table = (keys, first, counts, pos[order])
            self._tables[n] = table
        return table

    def longest(self, symbols: Sequence[Any], excluded: Optional[np.ndarray] = None) -> Tuple[int, int, int, int]:
        """Longest run of ``symbols`` that occurs in one indexed sequence.

        Returns ``(length, position in the query, sequence number, position in
        that sequence)``, or ``(0, -1, -1, -1)``. ``excluded`` is a bool array
        over piece numbers whose sequences are to be ignored. Of several runs
        of the same length the one earliest in the query wins, then the one
        earliest in the index.
        """
        text = self._freeze()
        codes = self._codes
        q = np.fromiter((codes.get(s, _UNKNOWN) for s in symbols), dtype=np.int64, count=len(symbols))
        m = len(q)
        if m == 0 or not self._starts:
            return 0, -1, -1, -1
        qpad = np.append(q, _UNKNOWN)
        best = (0, -1, -1)
        for n in range(min(self.seed, m), 0, -1):
            keys, first, counts, pos = self._table(n)
            if not len(keys):
                continue
            h, valid = _ngram_hashes(q, n)
            qi = np.flatnonzero(valid)
            k = np.searchsorted(keys, h[qi])
            k[k == len(keys)] = 0
            hit = keys[k] == h[qi]
            qi, k = qi[hit], k[hit]
            if not len(qi):
                continue
            cnt = counts[k]
            bounds, acc = [0], 0
            for i, c in enumerate(cnt.tolist()):
                acc += c
                if acc >= self._CHUNK:
                    bounds.append(i + 1)
                    acc = 0
            if bounds[-1] != len(cnt):
                bounds.append(len(cnt))
            for lo, hi in zip(bounds, bounds[1:]):
                c = cnt[lo:hi]
                total = int(c.sum())
                qpos = np.repeat(qi[lo:hi], c)
                within = np.arange(total, dtype=np.int64) - np.repeat(np.cumsum(c) - c, c)
                tpos = pos[np.repeat(first[k[lo:hi]], c) + within]
                if excluded is not None:
                    seq = np.searchsorted(self._start_arr, tpos, side="right") - 1
                    keep = ~excluded[self._owner_arr[seq]]
                    qpos, tpos = qpos[keep], tpos[keep]
                # a hit whose left neighbours also agree is part of a run that starts earlier
                keep = (qpos == 0) | (q[qpos - 1] != text[tpos - 1])
                qpos, tpos = qpos[keep], tpos[keep]
                length = np.zeros(len(qpos), dtype=np.int64)
                active = np.arange(len(qpos))
                step = 0
                while len(active):
                    same = qpad[qpos[active] + step] == text[tpos[active] + step]
                    active = active[same]
                    step += 1
                    length[active] = step
                if len(length):
                    b = int(np.argmax(length))
                    if int(length[b]) > best[0]:
                        best = (int(length[b]), int(qpos[b]), int(tpos[b]))
                if n < self.seed and best[0] >= n:
                    break                      # nothing longer than n exists, and one run of n is enough
            if best[0] >= n:
                break
        if best[0] == 0:
            return 0, -1, -1, -1
        seq = int(np.searchsorted(self._start_arr, best[2], side="right")) - 1
        return best[0], best[1], seq, best[2] - self._starts[seq]

    def owner_of(self, seq: int) -> int:
        return self._owner[seq]


@dataclass(frozen=True)
class Match:
    """The longest run a score shares with the indexed pieces.

    ``length`` counts symbols: melodic intervals (``length + 1`` notes) or
    slices. ``available`` is the number of symbols of the sequence the run
    lies in (that voice's intervals, or the score's slices), so a complete
    copy has ``length == available``. ``quarters`` is the time the run covers
    in the examined score: first to last onset for a melodic run, the sum of
    the slice durations for a polyphonic one. Bars are the source's bar
    numbers where known, else the bar's position counted from 1.
    """
    kind: str                                  # "melodic" or "polyphonic"
    length: int = 0
    available: int = 0
    quarters: Fraction = Fraction(0)
    sample_voice: Optional[int] = None         # melodic only
    sample_time: Optional[Fraction] = None
    sample_bar: Optional[int] = None
    piece_id: str = ""                         # the indexed piece
    ref_voice: Optional[int] = None            # melodic only
    ref_time: Optional[Fraction] = None
    ref_bar: Optional[int] = None

    @property
    def notes(self) -> int:
        """Notes of a melodic run (0 for a polyphonic one or no run)."""
        return self.length + 1 if self.kind == "melodic" and self.length else 0

    @property
    def fraction(self) -> float:
        return self.length / self.available if self.available else 0.0

    def where(self) -> str:
        """Where the run was found, e.g. ``chor012 voice 1 bar 7``; empty if there is no run."""
        if not self.length:
            return ""
        parts = [self.piece_id]
        if self.ref_voice is not None:
            parts.append("voice %d" % self.ref_voice)
        parts.append("bar %s" % self.ref_bar)
        return " ".join(parts)


def _bar_label(bars: Tuple[List[Fraction], List[Optional[int]]], t: Fraction) -> int:
    onsets, numbers = bars
    i = max(0, min(bisect.bisect_right(onsets, t) - 1, len(onsets) - 1))
    return i + 1 if numbers[i] is None else numbers[i]


def _bars_of(score: Score) -> Tuple[List[Fraction], List[Optional[int]]]:
    return [b.onset for b in score.bars], [b.number for b in score.bars]


class MemorizationIndex:
    """Index of a reference set (the training pieces) for the two memorization measures.

    Build it once (``MemorizationIndex(scores)`` or ``add``), then call
    ``melodic`` / ``polyphonic`` for each piece to examine. ``start`` limits
    the examined piece to what happens at or after that time (the generated
    part of a sample that began from a prefix); ``exclude`` names reference
    pieces to ignore (for leave-one-out checks of the reference set itself).
    """

    def __init__(self, scores: Iterable[Score] = (), melodic_seed: int = 4, polyphonic_seed: int = 2) -> None:
        self.piece_ids: List[str] = []
        self._bars: List[Tuple[List[Fraction], List[Optional[int]]]] = []
        self._mel = _SeqIndex(melodic_seed)
        self._mel_voice: List[int] = []
        self._mel_onsets: List[List[Fraction]] = []
        self._poly = _SeqIndex(polyphonic_seed)
        self._poly_starts: List[List[Fraction]] = []
        for score in scores:
            self.add(score)

    def __len__(self) -> int:
        return len(self.piece_ids)

    def add(self, score: Score) -> None:
        piece = len(self.piece_ids)
        self.piece_ids.append(score.piece_id)
        self._bars.append(_bars_of(score))
        for vi, voice in enumerate(score.voices):
            if len(voice.notes) >= 2:
                self._mel.add(melodic_sequence(score, vi), piece)
                self._mel_voice.append(vi)
                self._mel_onsets.append([n.onset for n in voice.notes])
        slices = score.slices()
        self._poly.add(slice_sequence(score, slices), piece)
        self._poly_starts.append([s.start for s in slices])

    def _excluded(self, exclude: Iterable[str]) -> Optional[np.ndarray]:
        names = set([exclude] if isinstance(exclude, str) else exclude)
        if not names:
            return None
        return np.fromiter((pid in names for pid in self.piece_ids), dtype=bool, count=len(self.piece_ids))

    def melodic(self, score: Score, start: Optional[Fraction] = None, exclude: Iterable[str] = ()) -> Match:
        """Longest run of consecutive (interval, inter-onset time) pairs of any one voice of
        ``score`` that also occurs in any one voice of an indexed piece."""
        excluded = self._excluded(exclude)
        bars = _bars_of(score)
        best: Optional[Match] = None
        most = 0
        for vi, voice in enumerate(score.voices):
            notes = voice.notes
            seq = melodic_sequence(score, vi)
            skip = 0
            if start is not None:
                # a pair belongs to the examined part if its second note begins there
                skip = max(0, bisect.bisect_left([n.onset for n in notes], start) - 1)
                seq = seq[skip:]
            most = max(most, len(seq))
            length, qpos, s, tpos = self._mel.longest(seq, excluded)
            if length and (best is None or length > best.length):
                first, last = notes[skip + qpos], notes[skip + qpos + length]
                piece = self._mel.owner_of(s)
                ref_time = self._mel_onsets[s][tpos]
                best = Match("melodic", length, len(seq), last.onset - first.onset, vi, first.onset,
                             _bar_label(bars, first.onset), self.piece_ids[piece], self._mel_voice[s],
                             ref_time, _bar_label(self._bars[piece], ref_time))
        return best if best is not None else Match("melodic", 0, most)

    def polyphonic(self, score: Score, start: Optional[Fraction] = None, exclude: Iterable[str] = ()) -> Match:
        """Longest run of consecutive slices of ``score`` that occurs in an indexed piece in all
        voices at once, up to one common transposition."""
        slices = score.slices()
        seq = slice_sequence(score, slices)
        skip = 0
        if start is not None:
            skip = bisect.bisect_left([s.start for s in slices], start)
            seq = seq[skip:]
        length, qpos, s, tpos = self._poly.longest(seq, self._excluded(exclude))
        if not length:
            return Match("polyphonic", 0, len(seq))
        first, last = slices[skip + qpos], slices[skip + qpos + length - 1]
        piece = self._poly.owner_of(s)
        ref_time = self._poly_starts[s][tpos]
        return Match("polyphonic", length, len(seq), last.end - first.start, None, first.start,
                     _bar_label(_bars_of(score), first.start), self.piece_ids[piece], None,
                     ref_time, _bar_label(self._bars[piece], ref_time))


def percentile_rank(value: float, reference: Sequence[float]) -> float:
    """Mid-rank percentile of ``value`` among ``reference``: 100 * (smaller + half of the equal) / n.

    0 when every reference value is larger, 100 when every one is smaller;
    ``nan`` for an empty reference.
    """
    n = len(reference)
    if not n:
        return math.nan
    below = sum(1 for r in reference if r < value)
    equal = sum(1 for r in reference if r == value)
    return 100.0 * (below + 0.5 * equal) / n


def summary(values: Sequence[float]) -> Dict[str, float]:
    """n, mean, min, median, 90th percentile (linear interpolation) and max of a list of numbers."""
    if not len(values):
        nan = math.nan
        return {"n": 0, "mean": nan, "min": nan, "median": nan, "p90": nan, "max": nan}
    a = np.asarray([float(v) for v in values], dtype=float)
    return {"n": int(len(a)), "mean": float(a.mean()), "min": float(a.min()), "median": float(np.median(a)),
            "p90": float(np.percentile(a, 90)), "max": float(a.max())}


# =========================================================================== imitation
IMITATION_N = 5                       # intervals in a figure (six notes)
IMITATION_WINDOW = Fraction(16)       # quarters between the two statements of a figure, at most
ENTRY_N = 4                           # intervals of the opening figure compared between entering voices

# semitones mod 12 -> 0 unison, 1 second, 2 third, 3 fourth, 4 tritone, 5 fifth, 6 sixth, 7 seventh
_SIZE = (0, 1, 1, 2, 2, 3, 4, 5, 6, 6, 7, 7)


def interval_class(semitones: int) -> int:
    """Signed size class of a melodic interval: minor and major seconds are one class, and so on.

    0 unison, 1 second (1-2 semitones), 2 third (3-4), 3 fourth (5), 4 tritone
    (6), 5 fifth (7), 6 sixth (8-9), 7 seventh (10-11), plus 8 for every
    octave; negative for a falling interval.
    """
    octaves, rest = divmod(abs(semitones), 12)
    c = _SIZE[rest] + 8 * octaves
    return c if semitones >= 0 else -c


@dataclass(frozen=True)
class Entry:
    """How one voice enters. ``kind``: ``first`` (it has the earliest onset of the piece),
    ``real`` (its opening figure repeats that of a voice that entered earlier, interval for
    interval), ``tonal`` (same rhythm and directions, every interval within two semitones),
    ``free`` (it enters later with other material)."""
    voice: int
    time: Fraction
    kind: str
    model: Optional[int] = None          # the earlier voice whose opening it repeats
    interval: Optional[int] = None       # its first pitch minus the model's first pitch, in semitones
    delay: Optional[Fraction] = None     # quarters after the model's entry


@dataclass(frozen=True)
class Imitation:
    """Result of ``imitation``; see ``docs/evaluation.md`` section 3."""
    n: int
    window: Fraction
    notes: int                # all notes of all voices
    imitated: int             # notes inside an imitated figure (interval size classes)
    imitated_exact: int       # the same with exact semitone intervals
    figures: int              # figures that are not plain (candidates)
    figures_imitated: int     # of those, the ones that have a partner in another voice
    transpositions: Tuple[Tuple[int, int], ...]   # (pitch class distance to the earlier statement, count)
    entries: Tuple[Entry, ...]

    @property
    def share(self) -> float:
        return self.imitated / self.notes if self.notes else math.nan

    @property
    def share_exact(self) -> float:
        return self.imitated_exact / self.notes if self.notes else math.nan

    @property
    def entries_possible(self) -> int:
        """Voices that could have imitated an entry: all voices with notes but one."""
        return max(0, len(self.entries) - 1)

    @property
    def entries_staggered(self) -> int:
        return sum(1 for e in self.entries if e.kind != "first")

    @property
    def entries_imitative(self) -> int:
        return sum(1 for e in self.entries if e.kind in ("real", "tonal"))


def _plain(pitches: Sequence[int], intervals: Sequence[int], iois: Sequence[Fraction]) -> bool:
    """A figure that is filler rather than material: fewer than three different pitches
    (repeated notes, a trill or tremolo), or a scale segment (steps of one or two semitones
    all in one direction in equal note values)."""
    if len(set(pitches)) < 3:
        return True
    if all(1 <= d <= 2 for d in intervals) or all(-2 <= d <= -1 for d in intervals):
        return all(t == iois[0] for t in iois)
    return False


def _covered(per_voice: Sequence[Tuple[List[int], List[Fraction], List[Fraction]]], figures: Sequence[Tuple[int, int]],
             n: int, window: Fraction, exact: bool):
    """Notes covered by imitated figures. Returns (covered sets per voice, imitated figure
    count, Counter of transposition classes)."""
    occ: Dict[Any, Dict[int, List[Tuple[Fraction, int]]]] = {}
    for vi, i in figures:
        pitches, onsets, iois = per_voice[vi]
        ivs = [pitches[j + 1] - pitches[j] for j in range(i, i + n)]
        key = (tuple(ivs) if exact else tuple(interval_class(d) for d in ivs), tuple(iois[i:i + n]))
        occ.setdefault(key, {}).setdefault(vi, []).append((onsets[i], i))
    covered = [set() for _ in per_voice]
    imitated = 0
    trans: Counter = Counter()
    for by_voice in occ.values():
        if len(by_voice) < 2:
            continue
        for vi, items in by_voice.items():
            pitches = per_voice[vi][0]
            for t, i in items:
                partner = False
                # (onset, -voice, pitch) of the latest earlier statement in another voice
                leader: Optional[Tuple[Fraction, int, int]] = None
                for vj, others in by_voice.items():
                    if vj == vi:
                        continue
                    lo = bisect.bisect_left(others, (t - window, -1))
                    for t2, i2 in others[lo:]:
                        if t2 > t + window:
                            break
                        if t2 == t:
                            continue                      # simultaneous: parallel motion, not imitation
                        partner = True
                        if t2 < t:
                            cand = (t2, -vj, per_voice[vj][0][i2])
                            if leader is None or cand[:2] > leader[:2]:
                                leader = cand
                if partner:
                    imitated += 1
                    covered[vi].update(range(i, i + n + 1))
                    if leader is not None:
                        trans[(pitches[i] - leader[2]) % 12] += 1
    return covered, imitated, trans


def _entries(score: Score, n: int) -> Tuple[Entry, ...]:
    voices = [(v.notes[0].onset, vi) for vi, v in enumerate(score.voices) if v.notes]
    if not voices:
        return ()
    voices.sort()
    earliest = voices[0][0]

    def figure(vi: int) -> Optional[Tuple[List[int], List[Fraction]]]:
        notes = score.voices[vi].notes[:n + 1]
        if len(notes) < n + 1:
            return None
        return ([b.pitch - a.pitch for a, b in zip(notes, notes[1:])],
                [b.onset - a.onset for a, b in zip(notes, notes[1:])])

    def sign(x: int) -> int:
        return (x > 0) - (x < 0)

    out = []
    for t, vi in voices:
        if t == earliest:
            out.append(Entry(vi, t, "first"))
            continue
        fig = figure(vi)
        found: Optional[Tuple[str, int, Fraction]] = None
        if fig is not None:
            for want in ("real", "tonal"):
                for t2, vj in voices:
                    if t2 >= t:
                        break
                    other = figure(vj)
                    if other is None or other[1] != fig[1]:
                        continue
                    if want == "real":
                        ok = other[0] == fig[0]
                    else:
                        ok = all(sign(a) == sign(b) and abs(a - b) <= 2 for a, b in zip(other[0], fig[0]))
                    if ok:
                        found = (want, vj, t2)
                        break
                if found:
                    break
        if found is None:
            out.append(Entry(vi, t, "free"))
        else:
            kind, vj, t2 = found
            out.append(Entry(vi, t, kind, vj, score.voices[vi].notes[0].pitch - score.voices[vj].notes[0].pitch,
                             t - t2))
    return tuple(out)


def imitation(score: Score, n: int = IMITATION_N, window: Any = IMITATION_WINDOW, entry_n: int = ENTRY_N) -> Imitation:
    """How much the voices share melodic material at a time offset.

    A *figure* is ``n`` consecutive melodic intervals of one voice (``n + 1``
    notes) with their inter-onset times. A figure is *imitated* if it is not
    plain (see ``_plain``) and the same figure -- equal inter-onset times and
    equal interval size classes (``interval_class``), so at any transposition,
    chromatic or diatonic -- starts in a different voice at a different time
    no more than ``window`` quarters earlier or later. ``share`` is the part
    of all notes that lie in at least one imitated figure. ``entries`` says
    how each voice enters (``Entry``).
    """
    window = Fraction(window)
    per_voice = []
    figures: List[Tuple[int, int]] = []
    notes_total = 0
    for vi, voice in enumerate(score.voices):
        notes = voice.notes
        notes_total += len(notes)
        pitches = [x.pitch for x in notes]
        onsets = [x.onset for x in notes]
        iois = [b - a for a, b in zip(onsets, onsets[1:])]
        per_voice.append((pitches, onsets, iois))
        for i in range(len(notes) - n):
            ivs = [pitches[j + 1] - pitches[j] for j in range(i, i + n)]
            if not _plain(pitches[i:i + n + 1], ivs, iois[i:i + n]):
                figures.append((vi, i))
    covered, imitated, trans = _covered(per_voice, figures, n, window, exact=False)
    covered_exact, _, _ = _covered(per_voice, figures, n, window, exact=True)
    return Imitation(n, window, notes_total, sum(len(c) for c in covered), sum(len(c) for c in covered_exact),
                     len(figures), imitated, tuple(sorted(trans.items())), _entries(score, entry_n))


def pool_imitation(results: Iterable[Imitation]) -> Dict[str, Any]:
    """Pooled imitation numbers of a set of pieces: counts are summed, then divided.

    Keys: ``pieces``, ``notes``, ``imitated``, ``share``, ``imitated_exact``,
    ``share_exact``, ``median_share`` (of the per-piece shares),
    ``entries_possible``, ``entries_staggered``, ``entries_imitative``,
    ``entries_real``, ``entries_tonal``, ``entry_share``, ``entry_intervals``
    (Counter of the entry interval modulo 12 over real and tonal entries) and
    ``transpositions`` (Counter modulo 12 over imitated figures).
    """
    results = list(results)
    notes = sum(r.notes for r in results)
    imitated = sum(r.imitated for r in results)
    exact = sum(r.imitated_exact for r in results)
    possible = sum(r.entries_possible for r in results)
    imitative = sum(r.entries_imitative for r in results)
    intervals: Counter = Counter()
    trans: Counter = Counter()
    for r in results:
        for e in r.entries:
            if e.interval is not None:
                intervals[e.interval % 12] += 1
        for k, c in r.transpositions:
            trans[k] += c
    shares = [r.share for r in results if r.notes]
    return {
        "pieces": len(results), "notes": notes, "imitated": imitated,
        "share": imitated / notes if notes else math.nan,
        "imitated_exact": exact, "share_exact": exact / notes if notes else math.nan,
        "median_share": float(np.median(shares)) if shares else math.nan,
        "entries_possible": possible,
        "entries_staggered": sum(r.entries_staggered for r in results),
        "entries_imitative": imitative,
        "entries_real": sum(1 for r in results for e in r.entries if e.kind == "real"),
        "entries_tonal": sum(1 for r in results for e in r.entries if e.kind == "tonal"),
        "entry_share": imitative / possible if possible else math.nan,
        "entry_intervals": intervals, "transpositions": trans,
    }


# =========================================================================== rule rates
# The rates of cpoint.rules.RATES shown first, most informative first.
HEADLINE_RATES: Tuple[str, ...] = (
    "parallel_fifths_per_motion", "parallel_octaves_per_motion",
    "direct_fifths_per_outer_motion", "direct_octaves_per_outer_motion",
    "dissonant_notes_per_note",
    "diss_passing_share", "diss_neighbour_share", "diss_suspension_share", "diss_retardation_share",
    "diss_anticipation_share", "diss_appoggiatura_share", "diss_escape_share", "diss_cambiata_share",
    "diss_other_share",
    "on_beat_not_susp_app_per_dissonance", "dissonances_left_by_leap_share",
    "melodic_steps_share", "leap_recovery_rate",
    "voice_crossing_time_share", "voice_crossings_per_pair_quarter",
    "motion_parallel_share", "motion_similar_share", "motion_contrary_share", "motion_oblique_share",
    "onset_slices_single_share", "onset_slices_all_share",
)

# Rates that need spelling or fermatas, which generated music does not have; never compared.
NOT_FOR_GENERATED = frozenset((
    "spelled_intervals_share", "augmented_seconds_per_spelled_interval",
    "chromatic_semitones_per_spelled_interval", "augmented_intervals_per_spelled_interval",
    "diminished_intervals_per_spelled_interval",
    "parallel_fifths_after_fermata_share", "parallel_octaves_after_fermata_share",
))

# Rates that are not "events out of trials": durations, means, events per unit of time.
_RATIO_RATES = frozenset((
    "voice_crossing_time_share", "voice_crossings_per_pair_quarter", "dissonant_pair_time_share",
    "sounding_time_share", "mean_voice_range", "mean_longest_run", "mean_run_length",
    "onsets_per_voice_quarter", "onsets_per_sounding_quarter",
))

_Z = 2.576          # two-sided 99 %
_MIN_PIECES = 5     # fewest pieces from which a between-piece variance is estimated
_MIN_EVENTS = 5     # fewest events for a mark (in the group with the higher rate) and for a design-effect estimate
_BIG = 1.5          # factor by which the interval limits must differ for a double mark


@dataclass(frozen=True)
class RateRow:
    """One rate compared between samples and reference.

    ``flag``: ``""`` no supported difference (the intervals overlap, or the
    higher rate rests on fewer than five events); ``+`` / ``-`` the sample
    rate is higher / lower and the intervals do not overlap; ``++`` / ``--``
    they are apart by a factor of at least 1.5 even at their nearest limits;
    ``?`` the rate could not be assessed (a zero denominator, or too few
    pieces for a rate that is not a proportion).
    """
    name: str
    numerator: str
    denominator: str
    kind: str                 # "proportion" or "ratio"
    headline: bool
    sample_num: float
    sample_den: float
    sample_rate: float
    sample_low: float
    sample_high: float
    ref_num: float
    ref_den: float
    ref_rate: float
    ref_low: float
    ref_high: float
    ratio: float              # sample_rate / ref_rate; inf if only the reference is 0, nan if undefined
    deff: float               # design effect applied to both groups (1 for a ratio rate)
    flag: str


def _proportion_interval(k: float, n: float, z: float = _Z) -> Tuple[float, float]:
    """Agresti-Coull interval of the proportion k / n (k and n need not be whole numbers).

    With ``n' = n + z*z`` and ``p' = (k + z*z/2) / n'`` it is ``p' +- z *
    sqrt(p' * (1 - p') / n')``, cut to [0, 1]. For rare events it is wider
    than the Wilson interval: with no events at all its upper limit at 99 %
    is about ``8 / n``.
    """
    if n <= 0:
        return math.nan, math.nan
    z2 = z * z
    n1 = n + z2
    p1 = min(1.0, max(0.0, (k + z2 / 2) / n1))
    half = z * math.sqrt(p1 * (1 - p1) / n1)
    return max(0.0, p1 - half), min(1.0, p1 + half)


def _t_quantile(z: float, nu: int) -> float:
    """Student t quantile for the normal quantile z (Cornish-Fisher expansion; good for nu >= 4)."""
    z3, z5, z7 = z ** 3, z ** 5, z ** 7
    return (z + (z3 + z) / (4 * nu) + (5 * z5 + 16 * z3 + 3 * z) / (96 * nu ** 2)
            + (3 * z7 + 19 * z5 + 17 * z3 - 15 * z) / (384 * nu ** 3))


class _Group:
    """Pooled numerator and denominator of one rate over a group of pieces, with the
    between-piece (linearised ratio estimator) variance of the pooled rate."""

    def __init__(self, profiles: Sequence[Mapping[str, float]], num: str, den: str) -> None:
        x = np.asarray([float(p.get(num, 0.0)) for p in profiles], dtype=float)
        d = np.asarray([float(p.get(den, 0.0)) for p in profiles], dtype=float)
        self.m = len(profiles)
        self.num = float(x.sum())
        self.den = float(d.sum())
        self.rate = self.num / self.den if self.den else math.nan
        self.var = math.nan
        if self.m >= 2 and self.den:
            self.var = self.m / (self.m - 1) * float(((x - self.rate * d) ** 2).sum()) / self.den ** 2
        self.proportion = bool(np.all(x <= d + 1e-9) and np.all(x == np.round(x)) and np.all(d == np.round(d)))

    def deff(self) -> Optional[float]:
        """Design effect: between-piece variance over binomial variance; None if not estimable."""
        if self.m < _MIN_PIECES or not self.den or self.num < _MIN_EVENTS or self.den - self.num < _MIN_EVENTS:
            return None
        binomial = self.rate * (1 - self.rate) / self.den
        return self.var / binomial if binomial > 0 else None

    def ratio_interval(self) -> Tuple[float, float]:
        if self.m < _MIN_PIECES or not self.den or not self.var > 0:
            return math.nan, math.nan
        half = _t_quantile(_Z, self.m - 1) * math.sqrt(self.var)
        return self.rate - half, self.rate + half


def compare_rates(sample_profiles: Sequence[Mapping[str, float]], reference_profiles: Sequence[Mapping[str, float]],
                  names: Optional[Sequence[str]] = None) -> List[RateRow]:
    """Pooled rule rates of the samples next to those of the reference pieces.

    Both arguments are lists of ``cpoint.rules.profile`` results, one per
    piece. Counts are summed over each group and then divided, as
    ``rules.rates`` does. The rows come in the order of ``HEADLINE_RATES``
    followed by the other rates of ``rules.RATES`` (``names`` overrides the
    selection and order); rates in ``NOT_FOR_GENERATED`` are left out.

    Each rate gets a 99 % interval per group and a mark when the two intervals
    do not overlap (``RateRow.flag``). For a proportion (events out of trials)
    the interval is the Agresti-Coull interval on the counts divided by the
    design effect, the factor by which pieces vary more than independent
    events would; the larger of the two groups' estimates is used for both,
    never less than 1. A proportion is marked only if the group with the
    higher rate has at least five events after that division. For any other
    rate the interval is the pooled rate plus or minus a t quantile times the
    between-piece standard error, available from five pieces up. See
    ``docs/evaluation.md`` section 4.
    """
    sample_profiles = list(sample_profiles)
    reference_profiles = list(reference_profiles)
    if names is None:
        names = [n for n in HEADLINE_RATES if n in rules.RATES]
        names += [n for n in rules.RATES if n not in HEADLINE_RATES and n not in NOT_FOR_GENERATED]
    unknown = [n for n in names if n not in rules.RATES]
    if unknown:
        raise ValueError("unknown rate(s): %s" % ", ".join(map(repr, unknown)))
    rows = []
    for name in names:
        num, den = rules.RATES[name]
        s = _Group(sample_profiles, num, den)
        r = _Group(reference_profiles, num, den)
        proportion = name not in _RATIO_RATES and s.proportion and r.proportion
        deff = 1.0
        if proportion:
            deff = max([1.0] + [d for d in (s.deff(), r.deff()) if d is not None])
            s_low, s_high = _proportion_interval(s.num / deff, s.den / deff)
            r_low, r_high = _proportion_interval(r.num / deff, r.den / deff)
        else:
            s_low, s_high = s.ratio_interval()
            r_low, r_high = r.ratio_interval()
        if not s.den or not r.den:
            ratio = math.nan
        elif r.rate == 0:
            ratio = math.nan if s.rate == 0 else math.inf
        else:
            ratio = s.rate / r.rate
        if any(math.isnan(v) for v in (s_low, s_high, r_low, r_high)):
            flag = "?"
        elif s_low > r_high:
            flag = "++" if s_low >= _BIG * r_high else "+"
        elif s_high < r_low:
            flag = "--" if s_high * _BIG <= r_low else "-"
        else:
            flag = ""
        if proportion and flag != "?" and flag and (s.num if flag[0] == "+" else r.num) / deff < _MIN_EVENTS:
            flag = ""                          # too few events behind the higher rate to say anything
        rows.append(RateRow(name, num, den, "proportion" if proportion else "ratio", name in HEADLINE_RATES,
                            s.num, s.den, s.rate, s_low, s_high, r.num, r.den, r.rate, r_low, r_high,
                            ratio, deff, flag))
    return rows


# =========================================================================== shape
def shape(score: Score) -> Dict[str, Any]:
    """Basic shape of one piece.

    ``voices``, ``bars``, ``quarters`` (duration), ``notes`` (per voice),
    ``ranges`` (highest minus lowest pitch per voice in semitones, ``None``
    for a voice without notes) and ``sounding`` (``sounding[k]`` is the time
    in quarters during which exactly k voices sound).
    """
    sounding = [Fraction(0)] * (score.n_voices + 1)
    for s in score.slices():
        k = sum(1 for p in s.pitches if p is not None)
        sounding[k] += s.end - s.start
    ranges: List[Optional[int]] = []
    for voice in score.voices:
        pitches = [n.pitch for n in voice.notes]
        ranges.append(max(pitches) - min(pitches) if pitches else None)
    return {"voices": score.n_voices, "bars": len(score.bars), "quarters": score.duration,
            "notes": [len(v.notes) for v in score.voices], "ranges": ranges, "sounding": sounding}


def shape_summary(shapes: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Shape statistics of a group of pieces.

    ``pieces``; ``voices`` (Counter of voice counts); ``bars`` and
    ``quarters`` (``summary`` dicts); ``notes_per_voice`` and
    ``range_per_voice`` (one ``summary`` per voice index, over the pieces that
    have that voice, for the range that have notes in it); ``sounding_share``
    (``[k]`` is the pooled share of time with exactly k voices sounding: times
    are summed over the pieces, then divided by the summed durations).
    """
    shapes = list(shapes)
    most = max((s["voices"] for s in shapes), default=0)
    total = sum((s["quarters"] for s in shapes), Fraction(0))
    sounding = []
    for k in range(most + 1):
        t = sum((s["sounding"][k] for s in shapes if k < len(s["sounding"])), Fraction(0))
        sounding.append(float(t / total) if total else math.nan)
    return {
        "pieces": len(shapes),
        "voices": Counter(s["voices"] for s in shapes),
        "bars": summary([s["bars"] for s in shapes]),
        "quarters": summary([s["quarters"] for s in shapes]),
        "notes_per_voice": [summary([s["notes"][i] for s in shapes if i < s["voices"]]) for i in range(most)],
        "range_per_voice": [summary([s["ranges"][i] for s in shapes if i < s["voices"] and s["ranges"][i] is not None])
                            for i in range(most)],
        "sounding_share": sounding,
    }


# =========================================================================== token-level helpers
def _strip_pad(ids: Sequence[int]) -> List[int]:
    seq = [int(x) for x in ids]
    while seq and seq[-1] == tokens.PAD:
        seq.pop()
    return seq


def ends_with_eos(ids: Sequence[int]) -> bool:
    """True if the last token, trailing ``PAD`` aside, is ``EOS``."""
    seq = _strip_pad(ids)
    return bool(seq) and seq[-1] == tokens.EOS


def prefix_boundary(ids: Sequence[int], prefix_len: int) -> Tuple[int, Optional[Fraction]]:
    """Where the generated part of a sample begins.

    ``ids`` is the whole sequence and its first ``prefix_len`` tokens were
    given. Returns ``(columns, time)``: the number of columns that lie wholly
    inside the prefix, and the time in quarters of the first column that does
    not (``None`` if there is no such column, i.e. nothing was generated).
    Everything at or after that time counts as generated. Raises
    ``ValueError`` for a sequence the grammar does not accept.
    """
    state = tokens.State()
    given = 0
    for i, token in enumerate(_strip_pad(ids)):
        in_column = state.voice is not None
        state.push(token)
        if in_column and state.voice is None:          # the last voice token of a column
            if i < prefix_len:
                given += 1
            else:
                return given, Fraction(state.time, TICKS_PER_QUARTER)
    return given, None
