"""How the voices share the motion: a few numbers for "plain" and "static" textures.

The rule checker says whether notes are allowed, not whether the music is
alive. A model sampled at low temperature writes pieces that break few rules
and still sound alike: block chords, the bass alone moving between the beats,
a tune without short notes, an inner voice that sits on one pitch. This module
counts those habits so that they can be compared with real music.

``texture_profile(score)`` returns counts for one piece, ``texture_rates``
pools them over many pieces (counts summed, then divided):

lone_move_share
    Of all instants at which some voice starts a note, the share at which
    exactly one voice does (``onset_slices_single_share`` in ``cpoint.rules``
    counts nearly the same thing).
lone_moves_in_bass
    Of those lone moves, the share made by the lowest voice. If the voices
    shared the motion evenly this would be 1 / number of voices.
top_short_share
    Share of the top voice's notes that last an eighth note or less.
inner_repeat_share
    Share of the melodic intervals of the inner voices (all but the top and
    the bottom one) that are repeated notes. For two voices there are no inner
    voices and the rate is nan.
static_pieces
    Share of the pieces in which some voice other than the lowest spends more
    than half of the piece on a single pitch (a drone).

All of them are unchanged by transposition. Bach's chorales (the 285 training
pieces of the chorale dataset) measure 0.265, 0.338, 0.183, 0.189 and 0.025;
those values, not 0 or 1, are the target for chorale samples.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from fractions import Fraction
from typing import Dict, Iterable, List, Mapping

from .score import Score

__all__ = ["texture_profile", "texture_rates", "STATIC_SHARE"]

#: A voice is static in a piece if it spends more than this share of the piece on one pitch.
STATIC_SHARE = 0.5
_EIGHTH = Fraction(1, 2)
_COUNTS = ("onset_instants", "lone_moves", "lone_moves_bass", "top_notes", "top_short_notes",
           "inner_intervals", "inner_repeats", "pieces", "static_pieces")


def texture_profile(score: Score) -> Dict[str, float]:
    """Counts for one piece; ``max_static_share`` is the largest share of the piece an upper voice spends on one pitch."""
    out: Dict[str, float] = {k: 0 for k in _COUNTS}
    voices = score.voices
    starts: Dict[Fraction, List[int]] = defaultdict(list)
    for vi, v in enumerate(voices):
        for n in v.notes:
            starts[n.onset].append(vi)
    out["onset_instants"] = len(starts)
    lone = [vs[0] for vs in starts.values() if len(vs) == 1]
    out["lone_moves"] = len(lone)
    out["lone_moves_bass"] = sum(1 for vi in lone if vi == len(voices) - 1)
    if voices:
        out["top_notes"] = len(voices[0].notes)
        out["top_short_notes"] = sum(1 for n in voices[0].notes if n.duration <= _EIGHTH)
    for v in voices[1:-1]:
        for a, b in zip(v.notes, v.notes[1:]):
            out["inner_intervals"] += 1
            out["inner_repeats"] += a.pitch == b.pitch
    total = float(score.duration)
    most = 0.0
    uppers = voices[:-1] if len(voices) > 1 else voices
    for v in uppers:
        time_on: Counter = Counter()
        for n in v.notes:
            time_on[n.pitch] += float(n.duration)
        if time_on and total > 0:
            most = max(most, max(time_on.values()) / total)
    out["max_static_share"] = most
    out["pieces"] = 1
    out["static_pieces"] = int(most > STATIC_SHARE)
    return out


def texture_rates(profiles: Iterable[Mapping[str, float]]) -> Dict[str, float]:
    """Pooled rates over many pieces; nan where a rate has nothing to count."""
    total = {k: 0.0 for k in _COUNTS}
    for p in profiles:
        for k in _COUNTS:
            total[k] += p.get(k, 0)

    def div(a: str, b: str) -> float:
        return total[a] / total[b] if total[b] else float("nan")

    return {"lone_move_share": div("lone_moves", "onset_instants"),
            "lone_moves_in_bass": div("lone_moves_bass", "lone_moves"),
            "top_short_share": div("top_short_notes", "top_notes"),
            "inner_repeat_share": div("inner_repeats", "inner_intervals"),
            "static_pieces": div("static_pieces", "pieces")}
