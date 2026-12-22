"""Counterpoint rule checker and style statistics (design section 6).

Works on ``Score`` objects only. Two jobs: measure how often real Bach does
each thing (the rates are the target for generated music, not zero), and later
filter and rerank generated music. Every statistic is a count with an explicit
denominator; ``docs/rules.md`` holds the exact definitions and is the
specification this module implements.

Public API::

    check(score, rules=None)  -> list[Finding]     individual events, sorted by time
    profile(score)            -> dict[str, float]  counts and denominators for one piece
    pool(profiles)            -> dict[str, float]  key-wise sums over pieces
    rates(profiles)           -> dict[str, float]  pooled ratios (sum counts, then divide)
    analyze(score)            -> (findings, profile) in one pass
    metric_weight(meter, pos) -> int               strength of a metric position
    RULES, RATES, FAMILY_RATES, PROFILE_KEYS, CATEGORIES

Everything depends on pitch differences only, so all counts are invariant under
transposition. Only ``Voice.notes`` is analysed; ``Voice.extras`` is counted
(``extra_notes``) and otherwise ignored. Standard library only.
"""
from __future__ import annotations

import bisect
import math
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from .score import Score

__all__ = [
    "Finding", "check", "profile", "pool", "rates", "analyze", "RULES", "RATES", "FAMILY_RATES",
    "PROFILE_KEYS", "CATEGORIES", "metric_weight", "metric_weight_at", "beat_length", "is_compound",
    "DOWNBEAT", "STRONG_BEAT", "BEAT", "OFFBEAT",
]

Meter = Optional[Tuple[int, int]]


# --------------------------------------------------------------------------- metric weight
DOWNBEAT = 4      # first instant of the nominal measure
STRONG_BEAT = 3   # the beat that starts the second half of a bar with an even number (>= 4) of beats
BEAT = 2          # any other beat
OFFBEAT = 1       # first division of the beat; each further division is one lower (0, -1, ...)


def _valid_meter(meter: Meter) -> bool:
    return meter is not None and len(meter) == 2 and meter[0] > 0 and meter[1] > 0


def is_compound(meter: Meter) -> bool:
    """True for 6/8, 9/8, 12/8, 6/4, 12/16 ...: numerator a multiple of 3 and at least 6."""
    return _valid_meter(meter) and meter[0] % 3 == 0 and meter[0] >= 6


def beat_length(meter: Meter) -> Fraction:
    """Length of one beat in quarters: the denominator value, or three of them in compound meters.

    An unknown meter (``None``) is given quarter-note beats.
    """
    if not _valid_meter(meter):
        return Fraction(1)
    unit = Fraction(4, meter[1])
    return 3 * unit if is_compound(meter) else unit


def _omega(n: int) -> int:
    """Number of prime factors of n counted with multiplicity (0 for n = 1)."""
    count, p = 0, 2
    while n > 1 and p * p <= n:
        while n % p == 0:
            n //= p
            count += 1
        p += 1
    return count + (1 if n > 1 else 0)


def metric_weight(meter: Meter, pos: Any) -> int:
    """Strength of metric position ``pos`` (quarters from the start of the nominal measure).

    4 downbeat, 3 strong beat, 2 beat, 1 first division of the beat, then one
    less per further division (0, -1, ...). See docs/rules.md, "Metric weight".
    """
    pos = Fraction(pos)
    if not _valid_meter(meter):
        if pos == 0:
            return DOWNBEAT
        r = pos % 1
        return BEAT if r == 0 else BEAT - _omega(r.denominator)
    num, den = meter
    unit = Fraction(4, den)
    compound = is_compound(meter)
    beat = 3 * unit if compound else unit
    beats = num // 3 if compound else num
    pos = pos % (num * unit)
    if pos == 0:
        return DOWNBEAT
    q, r = divmod(pos, beat)
    if r == 0:
        if beats >= 4 and beats % 2 == 0 and q == beats // 2:
            return STRONG_BEAT
        return BEAT
    if compound:
        r2 = r % unit
        if r2 == 0:
            return OFFBEAT
        return OFFBEAT - _omega((r2 / unit).denominator)
    return BEAT - _omega((r / beat).denominator)


def metric_weight_at(score: Score, t: Any) -> int:
    """Metric weight of time ``t`` (quarters from the start of the piece)."""
    t = Fraction(t)
    if not score.bars:
        return metric_weight(None, t)
    i, pos = score.metric_position(t)
    return metric_weight(score.bars[i].meter, pos)


# --------------------------------------------------------------------------- public tables
@dataclass(frozen=True)
class Finding:
    rule: str
    time: Fraction
    voices: Tuple[int, ...]
    detail: str


CATEGORIES: Tuple[str, ...] = (
    "passing", "neighbour", "suspension", "retardation", "anticipation",
    "appoggiatura", "escape", "cambiata", "other",
)

# Every rule name is also a key of ``profile``: profile[rule] == number of findings of that rule.
RULES: Dict[str, str] = {
    "parallel_fifths": "both voices move the same way from a perfect fifth to a perfect fifth (modulo octaves)",
    "parallel_octaves": "both voices move the same way between octaves or unisons, not both unisons",
    "parallel_unisons": "both voices move the same way from a unison to a unison",
    "contrary_fifths": "the voices move in opposite directions from a perfect fifth to a perfect fifth",
    "contrary_octaves": "the voices move in opposite directions between octaves or unisons",
    "direct_fifths": "outer sounding voices move the same way into a perfect fifth, the upper one by leap",
    "direct_octaves": "outer sounding voices move the same way into an octave, the upper one by leap",
    "parallel_fifths_across_rest": "parallel fifths separated by a rest of at most one beat",
    "parallel_octaves_across_rest": "parallel octaves or unisons separated by a rest of at most one beat",
    "parallel_fifths_interrupted": "parallel fifths separated by one note shorter than a beat",
    "parallel_octaves_interrupted": "parallel octaves or unisons separated by one note shorter than a beat",
    "voice_crossings": "a lower-indexed voice starts to sound below a higher-indexed one",
    "voice_overlaps": "a voice moves past the pitch the other voice has just left, without crossing",
    "diss_other": "dissonant note that fits none of the ornament patterns",
    "dissonances_left_by_leap": "dissonant note left by a leap of three semitones or more",
    "dissonances_on_beat_not_susp_app": "dissonance on a beat that is neither a suspension nor an appoggiatura",
    "leaps_beyond_octave": "melodic leap of more than twelve semitones",
    "tritone_leaps": "melodic leap of exactly six semitones",
    "seventh_leaps": "melodic leap of ten or eleven semitones",
    "augmented_seconds": "melodic augmented second according to the spelling (tpc known on both notes)",
}

_GENERAL_KEYS = (
    "pieces", "voices", "bars", "notes", "extra_notes", "duration_quarters", "voice_quarters",
    "sounding_quarters",
)
_PAIR_KEYS = (
    "voice_pairs", "voice_pair_sounding_time", "voice_pair_motions",
    "motion_parallel", "motion_similar", "motion_contrary", "motion_oblique",
    "parallel_fifths", "parallel_octaves", "parallel_unisons", "contrary_fifths", "contrary_octaves",
    "parallel_fifths_after_fermata", "parallel_octaves_after_fermata",
    "outer_pair_motions", "direct_fifths", "direct_octaves",
    "rest_bridged_motions", "parallel_fifths_across_rest", "parallel_octaves_across_rest",
    "interrupted_motions", "parallel_fifths_interrupted", "parallel_octaves_interrupted",
    "voice_crossings", "voice_crossing_time", "voice_overlaps",
)
_DISS_KEYS = (
    ("dissonant_pair_time", "dissonant_notes",
     "dissonances_second_seventh", "dissonances_tritone", "dissonances_fourth")
    + tuple("diss_" + c for c in CATEGORIES)
    + tuple("diss_" + c + "_accented" for c in CATEGORIES)
    + ("diss_other_arpeggiated",)
    + ("dissonances_downbeat", "dissonances_strong_beat", "dissonances_beat", "dissonances_offbeat",
       "dissonances_on_beat", "dissonances_on_beat_not_susp_app",
       "dissonances_accented", "dissonances_accented_not_susp_app", "dissonances_left_by_leap")
)
_MELODY_KEYS = (
    ("melodic_intervals", "melodic_steps", "melodic_leaps", "melodic_repeats", "mel_same")
    + tuple("mel_up_%d" % i for i in range(1, 13)) + ("mel_up_gt12",)
    + tuple("mel_down_%d" % i for i in range(1, 13)) + ("mel_down_gt12",)
    + ("leaps_beyond_octave", "tritone_leaps", "seventh_leaps",
       "spelled_intervals", "augmented_intervals", "diminished_intervals", "augmented_seconds",
       "chromatic_semitones", "augmented_fourths", "other_augmented", "diminished_fifths",
       "diminished_fourths", "diminished_sevenths", "diminished_thirds", "other_diminished",
       "leaps_fourth_or_more", "leaps_with_continuation", "leaps_recovered",
       "voices_with_notes", "voice_range_sum", "longest_run_sum",
       "direction_runs", "direction_run_intervals")
)
_TEXTURE_KEYS = ("onset_slices", "onset_slices_single", "onset_slices_multi", "onset_slices_all")

# Keys present in every profile. A profile also has the data-dependent families
# time_voices_<k>, notes_dur_<value>, and per voice i: notes_voice_<i>, quarters_voice_<i>,
# has_voice_<i>, range_voice_<i>, longest_run_voice_<i>.
PROFILE_KEYS: Tuple[str, ...] = _GENERAL_KEYS + _PAIR_KEYS + _DISS_KEYS + _MELODY_KEYS + _TEXTURE_KEYS

# rate name -> (numerator key, denominator key); both are profile keys.
RATES: Dict[str, Tuple[str, str]] = {
    # voice leading
    "motion_parallel_share": ("motion_parallel", "voice_pair_motions"),
    "motion_similar_share": ("motion_similar", "voice_pair_motions"),
    "motion_contrary_share": ("motion_contrary", "voice_pair_motions"),
    "motion_oblique_share": ("motion_oblique", "voice_pair_motions"),
    "parallel_fifths_per_motion": ("parallel_fifths", "voice_pair_motions"),
    "parallel_octaves_per_motion": ("parallel_octaves", "voice_pair_motions"),
    "parallel_unisons_per_motion": ("parallel_unisons", "voice_pair_motions"),
    "contrary_fifths_per_motion": ("contrary_fifths", "voice_pair_motions"),
    "contrary_octaves_per_motion": ("contrary_octaves", "voice_pair_motions"),
    "parallel_fifths_after_fermata_share": ("parallel_fifths_after_fermata", "parallel_fifths"),
    "parallel_octaves_after_fermata_share": ("parallel_octaves_after_fermata", "parallel_octaves"),
    "direct_fifths_per_outer_motion": ("direct_fifths", "outer_pair_motions"),
    "direct_octaves_per_outer_motion": ("direct_octaves", "outer_pair_motions"),
    "parallel_fifths_across_rest_per_rest_bridged_motion": ("parallel_fifths_across_rest", "rest_bridged_motions"),
    "parallel_octaves_across_rest_per_rest_bridged_motion": ("parallel_octaves_across_rest", "rest_bridged_motions"),
    "parallel_fifths_interrupted_per_interrupted_motion": ("parallel_fifths_interrupted", "interrupted_motions"),
    "parallel_octaves_interrupted_per_interrupted_motion": ("parallel_octaves_interrupted", "interrupted_motions"),
    "voice_crossing_time_share": ("voice_crossing_time", "voice_pair_sounding_time"),
    "voice_crossings_per_pair_quarter": ("voice_crossings", "voice_pair_sounding_time"),
    "voice_overlaps_per_motion": ("voice_overlaps", "voice_pair_motions"),
    # dissonance
    "dissonant_pair_time_share": ("dissonant_pair_time", "voice_pair_sounding_time"),
    "dissonant_notes_per_note": ("dissonant_notes", "notes"),
    "diss_passing_share": ("diss_passing", "dissonant_notes"),
    "diss_neighbour_share": ("diss_neighbour", "dissonant_notes"),
    "diss_suspension_share": ("diss_suspension", "dissonant_notes"),
    "diss_retardation_share": ("diss_retardation", "dissonant_notes"),
    "diss_anticipation_share": ("diss_anticipation", "dissonant_notes"),
    "diss_appoggiatura_share": ("diss_appoggiatura", "dissonant_notes"),
    "diss_escape_share": ("diss_escape", "dissonant_notes"),
    "diss_cambiata_share": ("diss_cambiata", "dissonant_notes"),
    "diss_other_share": ("diss_other", "dissonant_notes"),
    "diss_other_arpeggiated_share": ("diss_other_arpeggiated", "diss_other"),
    "dissonances_second_seventh_share": ("dissonances_second_seventh", "dissonant_notes"),
    "dissonances_tritone_share": ("dissonances_tritone", "dissonant_notes"),
    "dissonances_fourth_share": ("dissonances_fourth", "dissonant_notes"),
    "diss_passing_accented_share": ("diss_passing_accented", "diss_passing"),
    "diss_neighbour_accented_share": ("diss_neighbour_accented", "diss_neighbour"),
    "diss_suspension_accented_share": ("diss_suspension_accented", "diss_suspension"),
    "diss_appoggiatura_accented_share": ("diss_appoggiatura_accented", "diss_appoggiatura"),
    "dissonances_downbeat_share": ("dissonances_downbeat", "dissonant_notes"),
    "dissonances_strong_beat_share": ("dissonances_strong_beat", "dissonant_notes"),
    "dissonances_beat_share": ("dissonances_beat", "dissonant_notes"),
    "dissonances_offbeat_share": ("dissonances_offbeat", "dissonant_notes"),
    "dissonances_on_beat_share": ("dissonances_on_beat", "dissonant_notes"),
    "on_beat_not_susp_app_per_dissonance": ("dissonances_on_beat_not_susp_app", "dissonant_notes"),
    "on_beat_not_susp_app_per_on_beat_dissonance": ("dissonances_on_beat_not_susp_app", "dissonances_on_beat"),
    "on_beat_not_susp_app_per_note": ("dissonances_on_beat_not_susp_app", "notes"),
    "dissonances_accented_share": ("dissonances_accented", "dissonant_notes"),
    "accented_not_susp_app_per_dissonance": ("dissonances_accented_not_susp_app", "dissonant_notes"),
    "dissonances_left_by_leap_share": ("dissonances_left_by_leap", "dissonant_notes"),
    # melody
    "melodic_steps_share": ("melodic_steps", "melodic_intervals"),
    "melodic_leaps_share": ("melodic_leaps", "melodic_intervals"),
    "melodic_repeats_share": ("melodic_repeats", "melodic_intervals"),
    "leaps_beyond_octave_per_interval": ("leaps_beyond_octave", "melodic_intervals"),
    "tritone_leaps_per_interval": ("tritone_leaps", "melodic_intervals"),
    "seventh_leaps_per_interval": ("seventh_leaps", "melodic_intervals"),
    "spelled_intervals_share": ("spelled_intervals", "melodic_intervals"),
    "augmented_seconds_per_spelled_interval": ("augmented_seconds", "spelled_intervals"),
    "chromatic_semitones_per_spelled_interval": ("chromatic_semitones", "spelled_intervals"),
    "augmented_intervals_per_spelled_interval": ("augmented_intervals", "spelled_intervals"),
    "diminished_intervals_per_spelled_interval": ("diminished_intervals", "spelled_intervals"),
    "leap_recovery_rate": ("leaps_recovered", "leaps_with_continuation"),
    "mean_voice_range": ("voice_range_sum", "voices_with_notes"),
    "mean_longest_run": ("longest_run_sum", "voices_with_notes"),
    "mean_run_length": ("direction_run_intervals", "direction_runs"),
    # texture and rhythm
    "onsets_per_voice_quarter": ("notes", "voice_quarters"),
    "onsets_per_sounding_quarter": ("notes", "sounding_quarters"),
    "sounding_time_share": ("sounding_quarters", "voice_quarters"),
    "onset_slices_single_share": ("onset_slices_single", "onset_slices"),
    "onset_slices_multi_share": ("onset_slices_multi", "onset_slices"),
    "onset_slices_all_share": ("onset_slices_all", "onset_slices"),
}

# Families of data-dependent keys: (key prefix, denominator, rate name with {} for the key's suffix).
# A denominator ending in "_" takes the same suffix as the numerator.
FAMILY_RATES: Tuple[Tuple[str, str, str], ...] = (
    ("mel_", "melodic_intervals", "mel_{}_share"),
    ("notes_dur_", "notes", "notes_dur_{}_share"),
    ("time_voices_", "duration_quarters", "time_voices_{}_share"),
    ("notes_voice_", "quarters_voice_", "onsets_per_quarter_voice_{}"),
    ("range_voice_", "has_voice_", "mean_range_voice_{}"),
    ("longest_run_voice_", "has_voice_", "mean_longest_run_voice_{}"),
)


# --------------------------------------------------------------------------- small helpers
# generic interval class of a semitone distance modulo 12:
# 0 unison/octave, 1 second, 2 third, 3 fourth, 4 fifth, 5 sixth, 6 seventh, 7 tritone
_GENERIC = (0, 1, 1, 2, 2, 3, 7, 4, 5, 5, 6, 6)
_G_OCTAVE, _G_FIFTH = 0, 4
# dissonance of a semitone distance modulo 12: 0 consonant, 1 dissonant, 2 perfect fourth
_DISS = (0, 1, 1, 0, 0, 2, 1, 0, 0, 0, 1, 1)

_NONE, _SAME, _STEP, _LEAP = 0, 1, 2, 3     # how a note is approached or left
_STEPWISE = ("passing", "neighbour", "anticipation")   # ornaments with no leap on either side
_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")


def _name(pitch: int) -> str:
    return "%s%d" % (_NAMES[pitch % 12], pitch // 12 - 1)


def _dissonant(p: int, q: int, low: int) -> bool:
    """Is the interval between sounding pitches p and q dissonant, given the lowest sounding pitch?"""
    if p < q:
        p, q = q, p
    d = _DISS[(p - q) % 12]
    return d == 1 or (d == 2 and q == low)


def _kind(delta: int) -> int:
    if delta == 0:
        return _SAME
    return _STEP if -2 <= delta <= 2 else _LEAP


def _leave_rank(kind: int, delta: int) -> int:
    """Preference among ways of leaving a dissonance: step down, step up, repetition, leap, nothing."""
    if kind == _STEP:
        return 0 if delta < 0 else 1
    return 2 if kind == _SAME else 3 if kind == _LEAP else 4


def _frac_str(x: Fraction) -> str:
    return str(x.numerator) if x.denominator == 1 else "%d/%d" % (x.numerator, x.denominator)


# --------------------------------------------------------------------------- the analysis
class _Analysis:
    """One pass over a score: fills ``self.c`` (counts) and ``self.findings``."""

    def __init__(self, score: Score) -> None:
        self.score = score
        self.nv = nv = len(score.voices)
        self.c: Dict[str, Any] = defaultdict(int)
        self.findings: List[Finding] = []
        self._load(score)
        self._slice()
        self._texture()
        self._melody()
        for i in range(nv):
            if not self.pit[i]:
                continue
            for j in range(i + 1, nv):
                if self.pit[j]:
                    self._pair(i, j)
        self._dissonance()

    # ---------------------------------------------------------------- loading
    def _load(self, score: Score) -> None:
        den = 1
        bars = score.bars
        self.bar_meter: List[Meter] = [tuple(b.meter) if b.meter is not None else None for b in bars]
        for bar in bars:
            den = math.lcm(den, Fraction(bar.onset).denominator, Fraction(bar.length).denominator,
                           Fraction(bar.offset).denominator)
        for meter in set(self.bar_meter):
            if _valid_meter(meter):
                den = math.lcm(den, Fraction(4, meter[1]).denominator)     # whole ticks per beat
        raw = []
        for voice in score.voices:
            notes = [(Fraction(n.onset), Fraction(n.duration), n) for n in voice.notes]
            notes = [x for x in notes if x[1] > 0]
            for onset, dur, _ in notes:
                den = math.lcm(den, onset.denominator, dur.denominator)
            raw.append(notes)
        self.den = den
        self.on: List[List[int]] = []
        self.off: List[List[int]] = []
        self.pit: List[List[int]] = []
        self.tpc: List[List[Optional[int]]] = []
        self.ferm: List[List[bool]] = []
        for notes in raw:
            on = [o.numerator * (den // o.denominator) for o, _, _ in notes]
            off = [a + d.numerator * (den // d.denominator) for a, (_, d, _) in zip(on, notes)]
            self.on.append(on)
            self.off.append(off)
            self.pit.append([n.pitch for _, _, n in notes])
            # a spelling that contradicts the pitch is treated as unknown
            self.tpc.append([n.tpc if n.tpc is not None and (7 * n.tpc - n.pitch) % 12 == 0 else None
                             for _, _, n in notes])
            self.ferm.append([bool(n.fermata) for _, _, n in notes])

        def ticks(x: Any) -> int:
            x = Fraction(x)
            return x.numerator * (den // x.denominator)

        self.bar_on = [ticks(b.onset) for b in bars]
        self.bar_off = [ticks(b.offset) for b in bars]
        self.total = ticks(score.duration) if bars else 0
        self._lvl: Dict[int, int] = {}
        self._lvl_pos: Dict[Tuple[Meter, int], int] = {}
        self._beat: Dict[Meter, int] = {}
        self.pair_ticks = self.cross_ticks = self.diss_ticks = 0

    def _bar_index(self, tick: int) -> int:
        i = bisect.bisect_right(self.bar_on, tick) - 1
        return max(0, min(i, len(self.bar_on) - 1))

    def _level(self, tick: int) -> int:
        """Metric weight of a time in ticks (same position as Score.metric_position)."""
        lv = self._lvl.get(tick)
        if lv is None:
            if self.bar_on:
                b = self._bar_index(tick)
                key = (self.bar_meter[b], self.bar_off[b] + tick - self.bar_on[b])
            else:
                key = (None, tick)
            lv = self._lvl_pos.get(key)
            if lv is None:
                lv = self._lvl_pos[key] = metric_weight(key[0], Fraction(key[1], self.den))
            self._lvl[tick] = lv
        return lv

    def _beat_ticks(self, tick: int) -> int:
        """Length in ticks of one beat of the bar that contains ``tick``."""
        meter = self.bar_meter[self._bar_index(tick)] if self.bar_on else None
        b = self._beat.get(meter)
        if b is None:
            x = beat_length(meter) * self.den
            b = self._beat[meter] = x.numerator // x.denominator
        return b

    def _time(self, tick: int) -> Fraction:
        return Fraction(tick, self.den)

    def _q(self, ticks: int) -> float:
        return ticks / self.den

    # ---------------------------------------------------------------- slices
    def _slice(self) -> None:
        """Same cut as Score.slices(): at every time a voice starts or stops a note, plus 0 and the end."""
        nv = self.nv
        ts = {0, self.total}
        for v in range(nv):
            ts.update(self.on[v])
            ts.update(self.off[v])
        self.times = times = sorted(ts)
        index = {t: i for i, t in enumerate(times)}
        self.ns = ns = len(times) - 1
        self.nix: List[List[int]] = []       # note index sounding in each slice, -1 = rest
        self.sp: List[List[int]] = []        # sounding pitch in each slice, -1 = rest
        self.so: List[List[bool]] = []       # does the voice's note begin at the slice start
        for v in range(nv):
            nix = [-1] * ns
            sp = [-1] * ns
            so = [False] * ns
            pit = self.pit[v]
            for idx, (a, b) in enumerate(zip(self.on[v], self.off[v])):
                ka, kb = index[a], index[b]
                p = pit[idx]
                for k in range(ka, kb):
                    nix[k] = idx
                    sp[k] = p
                so[ka] = True
            self.nix.append(nix)
            self.sp.append(sp)
            self.so.append(so)
        self.low = low = [-1] * ns           # lowest sounding pitch
        self.nsound = nsound = [0] * ns
        self.top = top = [-1] * ns           # lowest voice index that sounds
        self.bot = bot = [-1] * ns           # highest voice index that sounds
        for k in range(ns):
            lo = -1
            n = 0
            for v in range(nv):
                p = self.sp[v][k]
                if p >= 0:
                    n += 1
                    if lo < 0 or p < lo:
                        lo = p
                    if top[k] < 0:
                        top[k] = v
                    bot[k] = v
            low[k] = lo
            nsound[k] = n

    # ---------------------------------------------------------------- texture and rhythm
    def _texture(self) -> None:
        c = self.c
        nv, ns, times = self.nv, self.ns, self.times
        total = times[-1]
        n_notes = sum(len(p) for p in self.pit)
        c["pieces"] = 1
        c["voices"] = nv
        c["bars"] = len(self.bar_on)
        c["notes"] = n_notes
        c["extra_notes"] = sum(len(v.extras) for v in self.score.voices)
        c["duration_quarters"] = self._q(total)
        c["voice_quarters"] = self._q(total * nv)
        sounding = 0
        durs: Dict[int, int] = defaultdict(int)
        for v in range(nv):
            for a, b in zip(self.on[v], self.off[v]):
                sounding += b - a
                durs[b - a] += 1
        c["sounding_quarters"] = self._q(sounding)
        for d, n in durs.items():
            c["notes_dur_" + _frac_str(Fraction(d, self.den))] = n
        by_count = [0] * (nv + 1)
        so, nsound = self.so, self.nsound
        for k in range(ns):
            ns_k = nsound[k]
            by_count[ns_k] += times[k + 1] - times[k]
            if ns_k >= 2:
                onsets = 0
                for v in range(nv):
                    if so[v][k]:
                        onsets += 1
                if onsets:
                    c["onset_slices"] += 1
                    if onsets == 1:
                        c["onset_slices_single"] += 1
                    else:
                        c["onset_slices_multi"] += 1
                    if onsets == ns_k:
                        c["onset_slices_all"] += 1
        for n, t in enumerate(by_count):
            c["time_voices_%d" % n] = self._q(t)

    # ---------------------------------------------------------------- melody
    def _melody(self) -> None:
        c = self.c
        total_q = self._q(self.times[-1])
        add = self.findings.append
        for v in range(self.nv):
            on, pit, tpc = self.on[v], self.pit[v], self.tpc[v]
            n = len(pit)
            c["notes_voice_%d" % v] = n
            c["quarters_voice_%d" % v] = total_q
            c["has_voice_%d" % v] = 1 if n else 0
            if not n:
                c["range_voice_%d" % v] = 0
                c["longest_run_voice_%d" % v] = 0
                continue
            rng = max(pit) - min(pit)
            c["voices_with_notes"] += 1
            c["range_voice_%d" % v] = rng
            c["voice_range_sum"] += rng
            run = run_dir = longest = 0
            prev: Optional[int] = None       # previous melodic interval, None after a break
            for m in range(n - 1):
                if not self._connected(v, m + 1):
                    prev = None
                    run = run_dir = 0
                    continue
                d = pit[m + 1] - pit[m]
                ad = -d if d < 0 else d
                c["melodic_intervals"] += 1
                if d == 0:
                    c["melodic_repeats"] += 1
                    c["mel_same"] += 1
                    run = run_dir = 0
                else:
                    if ad <= 2:
                        c["melodic_steps"] += 1
                    else:
                        c["melodic_leaps"] += 1
                    c["mel_%s_%s" % ("up" if d > 0 else "down", ad if ad <= 12 else "gt12")] += 1
                    direction = 1 if d > 0 else -1
                    if direction == run_dir:
                        run += 1
                    else:
                        run, run_dir = 1, direction
                        c["direction_runs"] += 1
                    c["direction_run_intervals"] += 1
                    if run > longest:
                        longest = run
                    if ad >= 5:
                        c["leaps_fourth_or_more"] += 1
                    rule = None
                    if ad > 12:
                        rule = "leaps_beyond_octave"
                    elif ad == 6:
                        rule = "tritone_leaps"
                    elif ad in (10, 11):
                        rule = "seventh_leaps"
                    if rule:
                        c[rule] += 1
                        add(Finding(rule, self._time(on[m + 1]), (v,),
                                    "%s -> %s (%+d semitones)" % (_name(pit[m]), _name(pit[m + 1]), d)))
                if prev is not None and (prev >= 5 or prev <= -5):
                    c["leaps_with_continuation"] += 1
                    if 1 <= ad <= 2 and (d > 0) != (prev > 0):
                        c["leaps_recovered"] += 1
                prev = d
                t0, t1 = tpc[m], tpc[m + 1]
                if t0 is not None and t1 is not None:
                    c["spelled_intervals"] += 1
                    # quality of the interval from the lower note up to the higher one
                    q = t1 - t0 if d > 0 else t0 - t1 if d < 0 else -abs(t1 - t0)
                    if q >= 6:
                        c["augmented_intervals"] += 1
                        key = {6: "augmented_fourths", 7: "chromatic_semitones",
                               9: "augmented_seconds"}.get(q, "other_augmented")
                        c[key] += 1
                        if q == 9:
                            add(Finding("augmented_seconds", self._time(on[m + 1]), (v,),
                                        "%s -> %s (%+d semitones)" % (_name(pit[m]), _name(pit[m + 1]), d)))
                    elif q <= -6:
                        c["diminished_intervals"] += 1
                        key = {-6: "diminished_fifths", -8: "diminished_fourths", -9: "diminished_sevenths",
                               -10: "diminished_thirds"}.get(q, "other_diminished")
                        c[key] += 1
            c["longest_run_voice_%d" % v] = longest
            c["longest_run_sum"] += longest

    # ---------------------------------------------------------------- voice leading
    def _pair(self, i: int, j: int) -> None:
        """Everything about voices i < j (i is nominally the upper one)."""
        c = self.c
        times, ns = self.times, self.ns
        ni, nj = self.nix[i], self.nix[j]
        pi, pj = self.pit[i], self.pit[j]
        fi, fj = self.ferm[i], self.ferm[j]
        top, bot = self.top, self.bot
        add = self.findings.append
        vv = (i, j)
        c["voice_pairs"] += 1

        # pair segments: maximal runs of slices in which neither voice starts or stops a note
        segs: List[Tuple[int, int, int, int]] = []
        k = 0
        while k < ns:
            a, b, k0 = ni[k], nj[k], k
            k += 1
            while k < ns and ni[k] == a and nj[k] == b:
                k += 1
            segs.append((k0, k, a, b))

        pair_ticks = cross_ticks = 0
        last_both = -1          # index of the latest segment in which both voices sound
        cross_from = -1         # first slice of the current crossing run
        was_motion = False      # did the previous segment follow its predecessor by a motion
        dur_prev = 0            # length of the previous segment in which both voices sound

        def close_crossing(k_end: int) -> None:
            ia, ib = ni[cross_from], nj[cross_from]
            add(Finding("voice_crossings", self._time(times[cross_from]), vv,
                        "voice %d on %s below voice %d on %s; crossed for %s quarters" % (
                            i, _name(pi[ia]), j, _name(pj[ib]),
                            _frac_str(self._time(times[k_end] - times[cross_from])))))

        for s, (k0, k1, a, b) in enumerate(segs):
            if a < 0 or b < 0:
                if cross_from >= 0:
                    close_crossing(k0)
                    cross_from = -1
                was_motion = False
                continue
            p1, q1 = pi[a], pj[b]
            dur = times[k1] - times[k0]
            pair_ticks += dur
            if p1 < q1:
                cross_ticks += dur
                if cross_from < 0:
                    cross_from = k0
                    c["voice_crossings"] += 1
            elif cross_from >= 0:
                close_crossing(k0)
                cross_from = -1
            motion = False
            if last_both >= 0 and last_both == s - 1:
                _, _, a0, b0 = segs[s - 1]
                p0, q0 = pi[a0], pj[b0]
                da, db = p1 - p0, q1 - q0
                if da or db:
                    motion = True
                    t = self._time(times[k0])
                    c["voice_pair_motions"] += 1
                    iv0, iv1 = abs(p0 - q0), abs(p1 - q1)
                    g0, g1 = _GENERIC[iv0 % 12], _GENERIC[iv1 % 12]
                    outer = top[k0] == i and bot[k0] == j
                    if outer:
                        c["outer_pair_motions"] += 1
                    rule = None
                    if da == 0 or db == 0:
                        c["motion_oblique"] += 1
                    elif (da > 0) == (db > 0):
                        if g0 == g1:
                            c["motion_parallel"] += 1
                            if g0 == _G_FIFTH:
                                rule = "parallel_fifths"
                            elif g0 == _G_OCTAVE:
                                rule = "parallel_unisons" if iv0 == 0 and iv1 == 0 else "parallel_octaves"
                        else:
                            c["motion_similar"] += 1
                            if outer and (da >= 3 or da <= -3):
                                if g1 == _G_FIFTH:
                                    rule = "direct_fifths"
                                elif g1 == _G_OCTAVE and iv1 > 0:
                                    rule = "direct_octaves"
                    else:
                        c["motion_contrary"] += 1
                        if g0 == g1:
                            if g0 == _G_FIFTH:
                                rule = "contrary_fifths"
                            elif g0 == _G_OCTAVE:
                                rule = "contrary_octaves"
                    detail = "%s/%s -> %s/%s" % (_name(p0), _name(q0), _name(p1), _name(q1))
                    if rule:
                        if rule in ("parallel_fifths", "parallel_octaves") and (fi[a0] or fj[b0]):
                            c[rule + "_after_fermata"] += 1
                            detail += " after fermata"
                        c[rule] += 1
                        add(Finding(rule, t, vv, detail))
                    # overlap: similar motion past the pitch the other voice has just left
                    if p0 >= q0 and p1 >= q1 and (q1 > p0 or p1 < q0):
                        c["voice_overlaps"] += 1
                        add(Finding("voice_overlaps", t, vv, detail))
                    # the same two perfect intervals around one short note of either voice
                    if was_motion and dur_prev < self._beat_ticks(times[k0]):
                        _, _, ax, bx = segs[s - 2]
                        px, qx = pi[ax], pj[bx]
                        dax, dbx = p1 - px, q1 - qx
                        between = (p0 != px and p0 != p1) or (q0 != qx and q0 != q1)
                        if between and (dax or dbx):
                            c["interrupted_motions"] += 1
                            gx = _GENERIC[abs(px - qx) % 12]
                            if (gx == g1 and gx != g0 and gx in (_G_FIFTH, _G_OCTAVE)
                                    and dax and dbx and (dax > 0) == (dbx > 0)):
                                rule = ("parallel_fifths_interrupted" if gx == _G_FIFTH
                                        else "parallel_octaves_interrupted")
                                c[rule] += 1
                                add(Finding(rule, t, vv, "%s/%s -> (%s/%s) -> %s/%s" % (
                                    _name(px), _name(qx), _name(p0), _name(q0), _name(p1), _name(q1))))
            elif last_both >= 0:
                # both sounded before, then at least one rested: compare across the gap
                kx0, kx1, ax, bx = segs[last_both]
                if times[k0] - times[kx1] <= self._beat_ticks(times[k0]):
                    px, qx = pi[ax], pj[bx]
                    dax, dbx = p1 - px, q1 - qx
                    if dax or dbx:
                        c["rest_bridged_motions"] += 1
                        gx, g1 = _GENERIC[abs(px - qx) % 12], _GENERIC[abs(p1 - q1) % 12]
                        if gx == g1 and gx in (_G_FIFTH, _G_OCTAVE) and dax and dbx and (dax > 0) == (dbx > 0):
                            rule = ("parallel_fifths_across_rest" if gx == _G_FIFTH
                                    else "parallel_octaves_across_rest")
                            c[rule] += 1
                            add(Finding(rule, self._time(times[k0]), vv, "%s/%s -> rest -> %s/%s" % (
                                _name(px), _name(qx), _name(p1), _name(q1))))
            last_both = s
            was_motion = motion
            dur_prev = dur
        if cross_from >= 0:
            close_crossing(ns)
        self.pair_ticks += pair_ticks
        self.cross_ticks += cross_ticks

    # ---------------------------------------------------------------- dissonance
    def _connected(self, v: int, j: int) -> bool:
        """Does note j of voice v follow note j-1 with a rest of at most one beat (or none)?"""
        gap = self.on[v][j] - self.off[v][j - 1]
        return gap == 0 or gap <= self._beat_ticks(self.on[v][j])

    def _depart(self, v: int, idx: int, through_repeats: bool) -> Tuple[int, int, int, int, int]:
        """How note ``idx`` of voice v is left.

        Returns (kind, semitones, time the note stops, time the next note starts,
        index of the next note). With ``through_repeats`` repetitions of the pitch
        that follow without any rest count as part of the note. The next note must
        be connected (a rest of at most one beat); otherwise the kind is _NONE,
        the index -1 and both times are the time the note stops.
        """
        on, off, pit = self.on[v], self.off[v], self.pit[v]
        n, p, j = len(pit), pit[idx], idx
        if through_repeats:
            while j + 1 < n and on[j + 1] == off[j] and pit[j + 1] == p:
                j += 1
        dep = off[j]
        if j + 1 < n and self._connected(v, j + 1):
            d = pit[j + 1] - p
            return _kind(d), d, dep, on[j + 1], j + 1
        return _NONE, 0, dep, dep, -1

    def _classify(self, v: int, idx: int, k: int, partner: int) -> Tuple[str, int, int, int, int, int]:
        """Category of note ``idx`` of voice v as a dissonance against voice ``partner`` that begins at slice k.

        Returns (category, how it is left, semitones to the next note, time it
        stops, time the next note starts, how it is approached).
        """
        on, pit = self.on[v], self.pit[v]
        t = self.times[k]
        p = pit[idx]
        if idx > 0 and self._connected(v, idx):
            da = p - pit[idx - 1]
            approach = _kind(da)
        else:
            da, approach = 0, _NONE
        # immediate repetitions belong to the note for as long as the clash with the partner lasts
        kind, d, dep, res, nxt = self._depart(v, idx, True)
        lasting = self._stays_dissonant(partner, v, k, dep)
        if not lasting and dep != self.off[v][idx]:
            kind, d, dep, res, nxt = self._depart(v, idx, False)
        cat = "other"
        if on[idx] < t or approach == _SAME:
            # prepared: already sounding, or the pitch is repeated
            if kind == _STEP and lasting:
                cat = "suspension" if d < 0 else "retardation"
        elif kind == _STEP:
            if approach == _STEP:
                cat = "passing" if (da > 0) == (d > 0) else "neighbour"
            else:
                cat = "appoggiatura"
        elif kind == _LEAP:
            if approach == _STEP:
                if (da > 0) != (d > 0):
                    cat = "escape"
                elif d in (3, 4, -3, -4) and nxt + 1 < len(pit) and self._connected(v, nxt + 1):
                    e = pit[nxt + 1] - pit[nxt]
                    if e in (1, 2, -1, -2) and (e > 0) != (d > 0):
                        cat = "cambiata"
        elif kind == _SAME:
            if self._level(t) < self._level(res):
                cat = "anticipation"
        return cat, kind, d, dep, res, approach

    def _mark(self, k: int, v: int, idx: int, partner: int,
              known: Optional[Tuple[str, int, int, int, int, int]] = None) -> None:
        """Record note ``idx`` of voice v as the dissonant note of a clash at slice k (once per note)."""
        if self.cat[v][idx] is not None:
            return
        cat, kind, _, dep, res, approach = known if known is not None else self._classify(v, idx, k, partner)
        self.cat[v][idx] = cat
        on = self.on[v]
        j = idx + 1
        while j < len(on) and on[j] < dep:      # repetitions that belong to this dissonance
            self.cat[v][j] = cat
            j += 1
        c = self.c
        t = self.times[k]
        level = self._level(t)
        accented = level > self._level(res)
        p, q = self.pit[v][idx], self.sp[partner][k]
        clash = _DISS[abs(p - q) % 12]
        c["dissonant_notes"] += 1
        c["dissonances_fourth" if clash == 2 else "dissonances_tritone" if abs(p - q) % 12 == 6
          else "dissonances_second_seventh"] += 1
        c["diss_" + cat] += 1
        if accented:
            c["diss_" + cat + "_accented"] += 1
            c["dissonances_accented"] += 1
        if cat == "other" and approach == _LEAP and kind == _LEAP:
            c["diss_other_arpeggiated"] += 1
        if level >= DOWNBEAT:
            c["dissonances_downbeat"] += 1
        elif level == STRONG_BEAT:
            c["dissonances_strong_beat"] += 1
        elif level == BEAT:
            c["dissonances_beat"] += 1
        else:
            c["dissonances_offbeat"] += 1
        sanctioned = cat in ("suspension", "appoggiatura")
        if accented and not sanctioned:
            c["dissonances_accented_not_susp_app"] += 1
        detail = None
        if cat == "other" or kind == _LEAP or (level >= BEAT and not sanctioned):
            detail = "%s against %s in voice %d, %s, metric weight %d" % (_name(p), _name(q), partner, cat, level)
        when = self._time(t)
        if level >= BEAT:
            c["dissonances_on_beat"] += 1
            if not sanctioned:
                c["dissonances_on_beat_not_susp_app"] += 1
                self.findings.append(Finding("dissonances_on_beat_not_susp_app", when, (v, partner), detail))
        if kind == _LEAP:
            c["dissonances_left_by_leap"] += 1
            self.findings.append(Finding("dissonances_left_by_leap", when, (v, partner), detail))
        if cat == "other":
            self.findings.append(Finding("diss_other", when, (v, partner), detail))

    def _stays_dissonant(self, v: int, held: int, k: int, until: int) -> bool:
        """Is voice v sounding and dissonant against voice ``held`` in every slice from k up to time ``until``?"""
        times, ns, low = self.times, self.ns, self.low
        sv, sh = self.sp[v], self.sp[held]
        while k < ns and times[k] < until:
            p = sv[k]
            if p < 0 or sh[k] < 0 or not _dissonant(p, sh[k], low[k]):
                return False
            k += 1
        return True

    def _dissonance(self) -> None:
        c = self.c
        nv, ns, times = self.nv, self.ns, self.times
        nix, sp, so, low = self.nix, self.sp, self.so, self.low
        self.cat: List[List[Optional[str]]] = [[None] * len(p) for p in self.pit]
        cat = self.cat
        diss_ticks = 0
        for k in range(ns):
            if self.nsound[k] < 2:
                continue
            lo = low[k]
            snd = [v for v in range(nv) if sp[v][k] >= 0]
            dur = times[k + 1] - times[k]
            one_moves: List[Tuple[int, int]] = []     # (voice with the onset, voice that holds)
            both_move: List[Tuple[int, int]] = []
            partners: Dict[int, List[int]] = defaultdict(list)
            for x in range(len(snd) - 1):
                v = snd[x]
                pv = sp[v][k]
                for y in range(x + 1, len(snd)):
                    w = snd[y]
                    pw = sp[w][k]
                    if not _dissonant(pv, pw, lo):
                        continue
                    diss_ticks += dur
                    ov, ow = so[v][k], so[w][k]
                    if not (ov or ow):
                        continue
                    if k and sp[v][k - 1] == pv and sp[w][k - 1] == pw and _dissonant(pv, pw, low[k - 1]):
                        continue        # the same two pitches were already clashing: not a new dissonance
                    partners[v].append(w)
                    partners[w].append(v)
                    if ov and ow:
                        both_move.append((v, w))
                    elif ov:
                        one_moves.append((v, w))
                    else:
                        one_moves.append((w, v))
            if not partners:
                continue
            best: Dict[int, Tuple[Any, ...]] = {}

            def arriving(x: int) -> Tuple[Any, ...]:
                """(rank, classification, partner) of the note voice x starts here, against the partner
                that explains it best. A lower rank is a likelier dissonant note."""
                r = best.get(x)
                if r is None:
                    for y in partners[x]:
                        kx = self._classify(x, nix[x][k], k, y)
                        rank = (kx[0] not in ("suspension", "retardation"), kx[0] == "other", kx[3],
                                _leave_rank(kx[1], kx[2]), -sp[x][k], x)
                        if r is None or rank < r[0]:
                            r = (rank, kx, y)
                    best[x] = r
                return r

            # 1. one note arrives against a note that is already sounding
            for mover, held in one_moves:
                ia, ib = nix[mover][k], nix[held][k]
                kind, _, dep, res, _ = self._depart(held, ib, True)
                held_is_agent = False
                if kind == _STEP and self._stays_dissonant(mover, held, k, dep):
                    # the held note keeps clashing with this voice until it moves on by step
                    here, there = self._level(times[k]), self._level(res)
                    if cat[held][ib] is not None or here > there:
                        held_is_agent = True
                    elif cat[mover][ia] is None:
                        how = arriving(mover)[1][0]
                        if how in _STEPWISE:
                            held_is_agent = False
                        elif how == "other":
                            held_is_agent = True
                        else:
                            # leap on one side: believed only of an upper voice on a weaker position
                            held_is_agent = not (here < there and sp[mover][k] != lo)
                if held_is_agent:
                    self._mark(k, held, ib, mover)
                else:
                    _, kx, y = arriving(mover)
                    self._mark(k, mover, ia, y, kx)
            # 2. both notes arrive together: as few dissonant notes as explain every remaining clash
            open_edges = [(v, w) for v, w in both_move
                          if cat[v][nix[v][k]] is None and cat[w][nix[w][k]] is None]
            first = True
            while open_edges:
                ends = sorted({x for e in open_edges for x in e}, key=lambda x: arriving(x)[0])
                if first:
                    # notes struck again that resolve by step like suspensions come before anything else
                    first = False
                    chosen = [x for x in ends if not arriving(x)[0][0]]
                    if not chosen:
                        continue
                else:
                    degree: Dict[int, int] = defaultdict(int)
                    for v, w in open_edges:
                        degree[v] += 1
                        degree[w] += 1
                    chosen = [min(ends, key=lambda x: (-degree[x], arriving(x)[0]))]
                for x in chosen:
                    if any(x in e for e in open_edges):
                        _, kx, y = arriving(x)
                        self._mark(k, x, nix[x][k], y, kx)
                        open_edges = [e for e in open_edges if x not in e]
        self.diss_ticks = diss_ticks

    # ---------------------------------------------------------------- results
    def profile(self) -> Dict[str, float]:
        out = {key: 0.0 for key in PROFILE_KEYS}
        for key, value in self.c.items():
            out[key] = float(value)
        out["voice_pair_sounding_time"] = self._q(self.pair_ticks)
        out["voice_crossing_time"] = self._q(self.cross_ticks)
        out["dissonant_pair_time"] = self._q(self.diss_ticks)
        return out

    def sorted_findings(self) -> List[Finding]:
        return sorted(self.findings, key=lambda f: (f.time, f.rule, f.voices, f.detail))


# --------------------------------------------------------------------------- public functions
def analyze(score: Score) -> Tuple[List[Finding], Dict[str, float]]:
    """Findings (sorted by time) and profile of one score, computed in a single pass."""
    a = _Analysis(score)
    return a.sorted_findings(), a.profile()


def check(score: Score, rules: Optional[Sequence[str]] = None) -> List[Finding]:
    """Individual events, sorted by time. ``rules`` restricts the result to those rule names."""
    if rules is not None:
        if isinstance(rules, str):
            rules = [rules]
        unknown = [r for r in rules if r not in RULES]
        if unknown:
            raise ValueError("unknown rule(s) %s; known rules: %s" % (", ".join(map(repr, unknown)),
                                                                     ", ".join(RULES)))
        wanted = set(rules)
    findings = _Analysis(score).sorted_findings()
    if rules is None:
        return findings
    return [f for f in findings if f.rule in wanted]


def profile(score: Score) -> Dict[str, float]:
    """Raw counts and their denominators for one piece (see PROFILE_KEYS and docs/rules.md)."""
    return _Analysis(score).profile()


def pool(profiles: Iterable[Mapping[str, float]]) -> Dict[str, float]:
    """Key-wise sum of profiles; a key missing from a profile counts as 0."""
    if isinstance(profiles, Mapping):
        profiles = [profiles]
    total: Dict[str, float] = {key: 0.0 for key in PROFILE_KEYS}
    for p in profiles:
        for key, value in p.items():
            total[key] = total.get(key, 0.0) + value
    return total


def rates(profiles: Iterable[Mapping[str, float]]) -> Dict[str, float]:
    """Pooled rates: counts are summed over all profiles, then divided (see RATES).

    A rate whose pooled denominator is 0 is ``nan``. A single profile may be
    passed instead of an iterable.
    """
    total = pool(profiles)
    out: Dict[str, float] = {}
    for name, (num, den) in RATES.items():
        d = total.get(den, 0.0)
        out[name] = total.get(num, 0.0) / d if d else math.nan
    for prefix, den, pattern in FAMILY_RATES:
        for key in sorted(k for k in total if k.startswith(prefix)):
            suffix = key[len(prefix):]
            d = total.get(den + suffix if den.endswith("_") else den, 0.0)
            out[pattern.format(suffix)] = total[key] / d if d else math.nan
    return out
