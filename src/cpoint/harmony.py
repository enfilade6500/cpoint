"""A coarse measure of vertical sense: how much of the time the voices form a chord.

The rule checker (``cpoint.rules``) judges voice pairs and single dissonant
notes. It has no notion of harmony, so a texture in which every pair is
tolerable and the whole is not a chord goes unnoticed. This module adds the
missing whole-texture number.

Definition. Take every slice of ``Score.slices()`` in which at least three
voices sound. Its pitch-class set is a *chord* if, for some root, it equals one
of these shapes (semitones above the root):

    major triad 0 4 7          minor triad 0 3 7          diminished triad 0 3 6
    dominant seventh 0 4 7 10  minor seventh 0 3 7 10     major seventh 0 4 7 11
    half-diminished 0 3 6 10   diminished seventh 0 3 6 9

or one of the shapes that have a perfect fifth with that fifth left out
(0 4, 0 3, 0 4 10, 0 3 10, 0 4 11). ``chord_time`` is the summed duration of
the chord slices and ``texture_time`` that of all slices with three or more
voices; their ratio is the chord share. The ``_on_beat`` pair counts only
slices that begin on a quarter-note beat of the bar.

Passing notes, suspensions and other ornaments make real music fall short of
1. Bach's chorales (the 285 training pieces) measure 0.873 overall and 0.926
on the beat; that, not 1, is the target. The measure is unchanged by
transposition. It says nothing for two voices, and nothing about whether the
chords follow each other sensibly.
"""
from __future__ import annotations

from typing import Dict, FrozenSet, Iterable, Mapping, Set

from .score import Score

__all__ = ["CHORDS", "chord_profile", "chord_rates"]

_SHAPES = ((0, 4, 7), (0, 3, 7), (0, 3, 6), (0, 4, 7, 10), (0, 3, 7, 10), (0, 4, 7, 11), (0, 3, 6, 10), (0, 3, 6, 9))


def _chords() -> Set[FrozenSet[int]]:
    out: Set[FrozenSet[int]] = set()
    for root in range(12):
        for shape in _SHAPES:
            out.add(frozenset((root + x) % 12 for x in shape))
            if 7 in shape:
                out.add(frozenset((root + x) % 12 for x in shape if x != 7))
    return out


#: Every pitch-class set that counts as a chord.
CHORDS: Set[FrozenSet[int]] = _chords()


def chord_profile(score: Score, min_voices: int = 3) -> Dict[str, float]:
    """Counts for one piece: chord and texture time in quarters, overall and for slices that begin on a beat."""
    out = {"chord_time": 0.0, "texture_time": 0.0, "chord_time_on_beat": 0.0, "texture_time_on_beat": 0.0}
    for sl in score.slices():
        sounding = [p for p in sl.pitches if p is not None]
        if len(sounding) < min_voices:
            continue
        dur = float(sl.end - sl.start)
        is_chord = frozenset(p % 12 for p in sounding) in CHORDS
        on_beat = score.metric_position(sl.start)[1].denominator == 1
        out["texture_time"] += dur
        if is_chord:
            out["chord_time"] += dur
        if on_beat:
            out["texture_time_on_beat"] += dur
            if is_chord:
                out["chord_time_on_beat"] += dur
    return out


def chord_rates(profiles: Iterable[Mapping[str, float]]) -> Dict[str, float]:
    """Pooled chord shares over many pieces (times summed, then divided); nan where there is no such time."""
    total = {"chord_time": 0.0, "texture_time": 0.0, "chord_time_on_beat": 0.0, "texture_time_on_beat": 0.0}
    for p in profiles:
        for k in total:
            total[k] += p.get(k, 0.0)

    def div(a: str, b: str) -> float:
        return total[a] / total[b] if total[b] else float("nan")

    return {"chord_share": div("chord_time", "texture_time"),
            "chord_share_on_beat": div("chord_time_on_beat", "texture_time_on_beat")}
