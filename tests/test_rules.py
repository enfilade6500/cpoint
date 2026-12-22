"""Tests for cpoint.rules: small scores whose answers are known by construction."""
import math
import os
import random
import time
from fractions import Fraction as F

import pytest

from cpoint import rules
from cpoint.rules import (BEAT, DOWNBEAT, OFFBEAT, STRONG_BEAT, Finding, analyze, beat_length, check,
                          metric_weight, metric_weight_at, pool, profile, rates)
from cpoint.score import Note, make_score

# MIDI numbers used below
C3, D3, E3, F3, G3, A3, B3 = 48, 50, 52, 53, 55, 57, 59
C4, D4, E4, F4, G4, A4, B4 = 60, 62, 64, 65, 67, 69, 71
C5, D5, E5, F5, G5 = 72, 74, 76, 77, 79


def nonzero(p, *prefixes):
    """The non-zero entries of a profile whose key starts with one of the prefixes."""
    return {k: v for k, v in p.items() if v and k.startswith(prefixes)}


def by_rule(findings):
    out = {}
    for f in findings:
        out[f.rule] = out.get(f.rule, 0) + 1
    return out


def diss(score):
    """Dissonance categories with a non-zero count, e.g. {'passing': 1}."""
    p = profile(score)
    out = {c: int(p["diss_" + c]) for c in rules.CATEGORIES if p["diss_" + c]}
    assert sum(out.values()) == p["dissonant_notes"]
    return out


def random_score(seed, n_voices, n_notes=40, meter=(4, 4), rest=0.1):
    rng = random.Random(seed)
    lines = []
    for v in range(n_voices):
        centre = 76 - 9 * v
        p = centre
        line = []
        for _ in range(n_notes):
            p = max(centre - 12, min(centre + 12, p + rng.choice([-7, -4, -3, -2, -2, -1, -1, 0, 1, 1, 2, 2, 3, 5])))
            dur = rng.choice(["1/4", "1/4", "1/2", "1/2", "1", "3/4", "3/2", "1/3"])
            line.append((None if rng.random() < rest else p, dur))
        lines.append(line)
    return make_score(lines, meter=meter)


# ------------------------------------------------------------------ metric weight
def test_metric_weight_4_4():
    m = (4, 4)
    assert [metric_weight(m, b) for b in range(4)] == [DOWNBEAT, BEAT, STRONG_BEAT, BEAT]
    assert metric_weight(m, F(1, 2)) == OFFBEAT == 1
    assert metric_weight(m, F(5, 2)) == 1
    assert metric_weight(m, F(1, 4)) == metric_weight(m, F(7, 4)) == 0
    assert metric_weight(m, F(1, 8)) == -1
    assert metric_weight(m, F(1, 3)) == metric_weight(m, F(2, 3)) == 1      # triplet eighths
    assert metric_weight(m, F(1, 6)) == 0                                   # triplet sixteenths
    assert metric_weight(m, 4) == DOWNBEAT                                  # wraps at the bar length
    assert beat_length(m) == 1


def test_metric_weight_3_4_and_2_2():
    assert [metric_weight((3, 4), b) for b in range(3)] == [DOWNBEAT, BEAT, BEAT]
    assert metric_weight((3, 4), F(3, 2)) == 1
    assert [metric_weight((2, 2), b) for b in range(4)] == [DOWNBEAT, 1, BEAT, 1]
    assert beat_length((2, 2)) == 2
    assert [metric_weight((4, 2), b) for b in (0, 2, 4, 6)] == [DOWNBEAT, BEAT, STRONG_BEAT, BEAT]
    assert [metric_weight((2, 4), b) for b in (0, 1)] == [DOWNBEAT, BEAT]
    assert [metric_weight((3, 8), F(b, 2)) for b in range(3)] == [DOWNBEAT, BEAT, BEAT]


def test_metric_weight_compound():
    m = (6, 8)
    assert beat_length(m) == F(3, 2)
    assert metric_weight(m, 0) == DOWNBEAT
    assert metric_weight(m, F(3, 2)) == BEAT
    assert [metric_weight(m, F(e, 2)) for e in (1, 2, 4, 5)] == [1, 1, 1, 1]     # the other eighths
    assert metric_weight(m, F(1, 4)) == 0                                        # sixteenths between eighths
    assert metric_weight(m, F(3, 4)) == 0       # half-way through the beat is still only a sixteenth
    assert metric_weight(m, F(1, 8)) == -1
    assert [metric_weight((9, 8), F(3 * b, 2)) for b in range(3)] == [DOWNBEAT, BEAT, BEAT]
    assert [metric_weight((12, 8), F(3 * b, 2)) for b in range(4)] == [DOWNBEAT, BEAT, STRONG_BEAT, BEAT]
    assert [metric_weight((6, 4), b) for b in range(6)] == [DOWNBEAT, 1, 1, BEAT, 1, 1]


def test_metric_weight_long_meters_and_unknown():
    m = (3, 2)
    assert beat_length(m) == 2
    assert [metric_weight(m, b) for b in range(6)] == [DOWNBEAT, 1, BEAT, 1, BEAT, 1]
    assert metric_weight(m, F(1, 2)) == 0
    assert [metric_weight((2, 1), b) for b in (0, 1, 2, 4, 6)] == [DOWNBEAT, 0, 1, BEAT, 1]
    assert [metric_weight(None, b) for b in (0, 1, 5, F(1, 2))] == [DOWNBEAT, BEAT, BEAT, 1]


def test_metric_weight_in_a_score_with_pickup():
    s = make_score([[(G4, 1), (C5, 4), (B4, 4)]], meter=(4, 4), pickup=1)
    assert metric_weight_at(s, 0) == BEAT            # the pickup is beat 4
    assert metric_weight_at(s, 1) == DOWNBEAT
    assert metric_weight_at(s, 3) == STRONG_BEAT
    assert metric_weight_at(s, F(3, 2)) == 1
    assert metric_weight_at(s, 5) == DOWNBEAT
    # the internal lookup agrees with Score.metric_position at every slice start
    a = rules._Analysis(s)
    for tick in a.times:
        t = F(tick, a.den)
        i, pos = s.metric_position(t)
        assert a._level(tick) == metric_weight(s.bars[i].meter, pos) == metric_weight_at(s, t)


def test_pickup_changes_the_metric_weight_of_a_dissonance():
    # the same passing tone: off the beat without a pickup, on the downbeat after a pickup of an eighth
    upper = [(E5, "1/2"), (D5, "1/2"), (C5, 1), (C5, 2)]
    lower = [(C4, 4)]
    p = profile(make_score([upper, lower]))
    assert p["diss_passing"] == 1 and p["dissonances_offbeat"] == 1 and p["dissonances_on_beat"] == 0
    p = profile(make_score([upper, lower], pickup="1/2"))
    assert p["diss_passing"] == 1 and p["dissonances_downbeat"] == 1 and p["diss_passing_accented"] == 1


# ------------------------------------------------------------------ voice leading
def test_parallel_fifths():
    s = make_score([[(G4, 1), (A4, 1)], [(C4, 1), (D4, 1)]])
    assert check(s) == [Finding("parallel_fifths", F(1), (0, 1), "G4/C4 -> A4/D4")]
    p = profile(s)
    assert {k: p[k] for k in rules._PAIR_KEYS if p[k]} == {
        "parallel_fifths": 1, "motion_parallel": 1, "voice_pair_motions": 1, "voice_pairs": 1,
        "voice_pair_sounding_time": 2, "outer_pair_motions": 1}
    assert rates([p])["parallel_fifths_per_motion"] == 1.0
    # a twelfth counts as a fifth
    s = make_score([[(G5, 1), (A4, 1)], [(C4, 1), (D3, 1)]])
    assert by_rule(check(s)) == {"parallel_fifths": 1, "seventh_leaps": 2}


def test_fifths_by_contrary_motion():
    s = make_score([[(G4, 1), (D5, 1)], [(C4, 1), (G3, 1)]])       # fifth, then twelfth
    assert check(s) == [Finding("contrary_fifths", F(1), (0, 1), "G4/C4 -> D5/G3")]
    p = profile(s)
    assert p["contrary_fifths"] == 1 and p["parallel_fifths"] == 0 and p["motion_contrary"] == 1


def test_parallel_octaves_unisons_and_contrary_octaves():
    s = make_score([[(C5, 1), (D5, 1)], [(C4, 1), (D4, 1)]])
    assert by_rule(check(s)) == {"parallel_octaves": 1}
    # leaving a unison upwards, the lower voice necessarily passes the upper one's old pitch: an overlap too
    s = make_score([[(C4, 1), (D4, 1)], [(C4, 1), (D4, 1)]])
    assert by_rule(check(s)) == {"parallel_unisons": 1, "voice_overlaps": 1}
    s = make_score([[(C4, 1), (D5, 1)], [(C4, 1), (D4, 1)]])       # unison to octave, same direction
    assert by_rule(check(s)) == {"parallel_octaves": 1, "voice_overlaps": 1, "leaps_beyond_octave": 1}
    s = make_score([[(C4, 1), (G4, 1)], [(C4, 1), (G3, 1)]])       # unison to octave, opposite directions
    assert by_rule(check(s)) == {"contrary_octaves": 1}


def test_repeated_and_held_fifths_are_not_parallels():
    s = make_score([[(G4, 1), (G4, 1), (G4, 2)], [(C4, 1), (C4, 1), (C4, 1), (C4, 1)]])
    p = profile(s)
    assert check(s) == [] and p["voice_pair_motions"] == 0 and p["voice_pair_sounding_time"] == 4
    # an octave leap in one voice keeps the fifth but is oblique motion
    s = make_score([[(G4, 1), (G5, 1)], [(C4, 2)]])
    assert check(s) == [] and profile(s)["motion_oblique"] == 1


def test_clean_contrary_motion_has_no_findings():
    s = make_score([[(E4, 1), (F4, 1), (G4, 1), (A4, 1)], [(C4, 1), (A3, 1), (G3, 1), (F3, 1)]])
    assert check(s) == []
    p = profile(s)
    assert p["voice_pair_motions"] == 3 and p["motion_contrary"] == 3
    assert p["dissonant_notes"] == 0 and p["dissonant_pair_time"] == 0
    assert rates([p])["motion_contrary_share"] == 1.0


def test_motion_types():
    # oblique (a repeated note against a moving one), similar, parallel thirds (minor then major), contrary
    s = make_score([[(E4, 1), (E4, 1), (F4, 1), (A4, 1), (B4, 1)],
                    [(C4, 1), (B3, 1), (D4, 1), (F4, 1), (E4, 1)]])
    p = profile(s)
    assert (p["motion_oblique"], p["motion_parallel"], p["motion_similar"], p["motion_contrary"]) == (1, 1, 1, 1)
    assert p["voice_pair_motions"] == 4


def test_direct_fifth_and_octave():
    s = make_score([[(C5, 1), (G5, 1)], [(A3, 1), (C4, 1)]])       # tenth to twelfth, upper voice leaps
    assert check(s) == [Finding("direct_fifths", F(1), (0, 1), "C5/A3 -> G5/C4")]
    assert profile(s)["motion_similar"] == 1
    s = make_score([[(E4, 1), (C5, 1)], [(G3, 1), (C4, 1)]])       # sixth to octave
    assert by_rule(check(s)) == {"direct_octaves": 1}
    # upper voice by step: not counted
    s = make_score([[(F5, 1), (G5, 1)], [(A3, 1), (C4, 1)]])
    assert check(s) == []


def test_direct_fifths_only_between_outer_sounding_voices():
    upper, lower = [(C5, 1), (G5, 1)], [(A3, 1), (C4, 1)]
    # a bass below: the pair is no longer the outer pair
    s = make_score([upper, lower, [(F3, 2)]])
    p = profile(s)
    assert p["direct_fifths"] == 0 and p["outer_pair_motions"] == 1 and p["voice_pair_motions"] == 3
    # the bass rests at the arrival: the pair is the outer sounding pair again
    s = make_score([upper, lower, [(F3, 1), (None, 1)]])
    assert profile(s)["direct_fifths"] == 1


def test_voice_crossing():
    s = make_score([[(E4, 1), (C4, 1), (E4, 2)], [(C4, 1), (E4, 1), (C4, 2)]])
    f = check(s)
    assert [(x.rule, x.time, x.voices) for x in f] == [("voice_crossings", F(1), (0, 1))]
    p = profile(s)
    assert p["voice_crossings"] == 1 and p["voice_crossing_time"] == 1 and p["voice_pair_sounding_time"] == 4
    assert p["voice_overlaps"] == 0
    assert rates([p])["voice_crossing_time_share"] == 0.25
    # a unison is not a crossing
    assert profile(make_score([[(E4, 1), (C4, 1)], [(C4, 2)]]))["voice_crossings"] == 0


def test_voice_overlap():
    s = make_score([[(E4, 1), (A4, 1)], [(C4, 1), (F4, 1)]])       # the lower voice passes the upper's E4
    assert by_rule(check(s)) == {"voice_overlaps": 1}
    s = make_score([[(A4, 1), (D4, 1)], [(F4, 1), (B3, 1)]])       # the upper voice drops below the lower's F4
    assert by_rule(check(s)) == {"voice_overlaps": 1, "tritone_leaps": 1}
    s = make_score([[(E4, 1), (A4, 1)], [(C4, 1), (E4, 1)]])       # reaching the old pitch is not past it
    assert profile(s)["voice_overlaps"] == 0


def test_parallel_fifths_across_a_rest():
    s = make_score([[(G4, 1), (None, "1/2"), (A4, 1)], [(C4, 1), (None, "1/2"), (D4, 1)]])
    assert by_rule(check(s)) == {"parallel_fifths_across_rest": 1}
    p = profile(s)
    assert p["parallel_fifths"] == 0 and p["rest_bridged_motions"] == 1 and p["voice_pair_motions"] == 0
    # only one voice rests, the other holds through
    s = make_score([[(G4, 1), (None, 1), (A4, 1)], [(C4, 2), (D4, 1)]])
    assert by_rule(check(s)) == {"parallel_fifths_across_rest": 1}
    # a rest longer than a beat separates them for good
    s = make_score([[(G4, 1), (None, 2), (A4, 1)], [(C4, 1), (None, 2), (D4, 1)]])
    p = profile(s)
    assert check(s) == [] and p["rest_bridged_motions"] == 0


def test_parallel_fifths_interrupted_by_a_short_note():
    s = make_score([[(G4, 1), (A4, 1)], [(C4, "1/2"), (E4, "1/2"), (D4, 1)]])
    assert check(s) == [Finding("parallel_fifths_interrupted", F(1), (0, 1), "G4/C4 -> (G4/E4) -> A4/D4")]
    p = profile(s)
    assert p["parallel_fifths"] == 0 and p["interrupted_motions"] == 1 and p["voice_pair_motions"] == 2
    # the note in between lasts a whole beat: not counted
    s = make_score([[(G4, 2), (A4, 1)], [(C4, 1), (E4, 1), (D4, 1)]])
    p = profile(s)
    assert check(s) == [] and p["interrupted_motions"] == 0
    # octaves
    s = make_score([[(C5, 1), (D5, 1)], [(C4, "1/2"), (E4, "1/2"), (D4, 1)]])
    assert by_rule(check(s)) == {"parallel_octaves_interrupted": 1}
    # staggered fifths (5-6-5: one voice simply moves early) have no note in between and are not counted
    s = make_score([[(G4, "1/2"), (A4, "3/2")], [(C4, 1), (D4, 1)]])
    p = profile(s)
    assert check(s) == [] and p["interrupted_motions"] == 0 and p["voice_pair_motions"] == 2


def test_fermata_is_reported_but_still_counted():
    s = make_score([[(G4, 1), (A4, 1)], [(C4, 1), (D4, 1)]])
    n = s.voices[0].notes[0]
    s.voices[0].notes[0] = Note(n.onset, n.duration, n.pitch, fermata=True)
    p = profile(s)
    assert p["parallel_fifths"] == 1 and p["parallel_fifths_after_fermata"] == 1
    assert check(s)[0].detail.endswith("after fermata")


# ------------------------------------------------------------------ dissonance
def test_passing_tone():
    s = make_score([[(E5, "1/2"), (D5, "1/2"), (C5, 1), (C5, 2)], [(C4, 4)]])
    assert diss(s) == {"passing": 1}
    assert check(s) == []                       # unaccented and left by step: nothing to report
    p = profile(s)
    assert p["dissonances_offbeat"] == 1 and p["dissonances_accented"] == 0
    assert p["dissonant_pair_time"] == 0.5


def test_accented_passing_tone_is_reported_as_on_beat():
    s = make_score([[(E5, 1), (D5, 1), (C5, 2)], [(C4, 4)]])
    assert diss(s) == {"passing": 1}
    f = check(s)
    assert [(x.rule, x.time, x.voices) for x in f] == [("dissonances_on_beat_not_susp_app", F(1), (0, 1))]
    p = profile(s)
    assert p["dissonances_beat"] == 1 and p["dissonances_on_beat_not_susp_app"] == 1
    assert p["diss_passing_accented"] == 0      # beat 2 leads to the stronger beat 3
    r = rates([p])
    assert r["on_beat_not_susp_app_per_dissonance"] == 1.0 and r["dissonances_left_by_leap_share"] == 0.0


def test_neighbour_tone():
    s = make_score([[(E5, "1/2"), (F5, "1/2"), (E5, 1), (E5, 2)], [(C4, 4)]])
    assert diss(s) == {"neighbour": 1}
    assert check(s) == []
    s = make_score([[(C5, "1/2"), (B4, "1/2"), (C5, 1), (C5, 2)], [(C4, 4)]])    # lower neighbour
    assert diss(s) == {"neighbour": 1}


def test_suspension_4_3():
    # C5 is prepared over F3, becomes a fourth over G3 on beat 3 and resolves to B4 on beat 4
    for upper in ([(None, 1), (C5, 2), (B4, 1), (C5, 4)],                 # preparation tied over
                  [(None, 1), (C5, 1), (C5, 1), (B4, 1), (C5, 4)]):       # preparation repeated
        s = make_score([upper, [(F3, 2), (G3, 2), (C3, 4)]])
        assert diss(s) == {"suspension": 1}
        assert check(s) == []
        p = profile(s)
        assert p["dissonances_strong_beat"] == 1 and p["diss_suspension_accented"] == 1
        assert p["dissonances_on_beat"] == 1 and p["dissonances_on_beat_not_susp_app"] == 0


def test_suspension_7_6_and_bass_suspension():
    s = make_score([[(None, 1), (C5, 2), (B4, 1), (C5, 4)], [(E3, 2), (D3, 2), (C3, 4)]])
    assert diss(s) == {"suspension": 1}
    assert check(s) == []
    # 2-3: the lower voice is held, the upper one moves to a second above it, the lower resolves down
    s = make_score([[(E4, 2), (D4, 2), (E4, 4)], [(None, 1), (C4, 2), (B3, 1), (C4, 4)]])
    assert diss(s) == {"suspension": 1}
    f, p = analyze(s)
    assert f == [] and p["dissonant_notes"] == 1


def test_suspension_whose_bass_changes_before_the_resolution():
    # C5 is a seventh over D3, then a fourth over G3, then resolves: one suspension, bass not blamed
    s = make_score([[(None, 2), (C5, 4), (B4, 2)], [(E3, 4), (D3, 1), (G3, 1), (G3, 2)]])
    assert diss(s) == {"suspension": 1}


def test_retardation():
    s = make_score([[(None, 1), (B4, 2), (C5, 1)], [(G3, 2), (C3, 2)]])
    assert diss(s) == {"retardation": 1}


def test_anticipation():
    s = make_score([[(B4, "3/2"), (C5, "1/2"), (C5, 2)], [(G3, 2), (C3, 2)]])
    assert diss(s) == {"anticipation": 1}
    assert check(s) == []
    assert profile(s)["dissonances_offbeat"] == 1


def test_appoggiatura():
    s = make_score([[(G4, 4), (D5, 2), (C5, 2)], [(C3, 4), (C3, 4)]])
    assert diss(s) == {"appoggiatura": 1}
    assert check(s) == []
    p = profile(s)
    assert p["dissonances_downbeat"] == 1 and p["diss_appoggiatura_accented"] == 1
    assert p["dissonances_on_beat_not_susp_app"] == 0
    # entering on a dissonance after a rest and resolving by step counts too
    s = make_score([[(None, 4), (D5, 2), (C5, 2)], [(C3, 4), (C3, 4)]])
    assert diss(s) == {"appoggiatura": 1}


def test_escape_tone():
    s = make_score([[(E5, "3/2"), (F5, "1/2"), (D5, 2)], [(C4, 2), (B3, 2)]])
    assert diss(s) == {"escape": 1}
    f = check(s)
    assert [(x.rule, x.time, x.voices) for x in f] == [("dissonances_left_by_leap", F(3, 2), (0, 1))]
    assert rates([profile(s)])["dissonances_left_by_leap_share"] == 1.0


def test_cambiata():
    s = make_score([[(C5, "1/2"), (B4, "1/2"), (G4, 1), (A4, 2)], [(C4, 4)]])
    assert diss(s) == {"cambiata": 1}
    assert by_rule(check(s)) == {"dissonances_left_by_leap": 1}
    # without the step back up it is unexplained
    s = make_score([[(C5, "1/2"), (B4, "1/2"), (G4, 1), (E4, 2)], [(C4, 4)]])
    assert diss(s) == {"other": 1}


def test_unprepared_unresolved_dissonance_is_other():
    s = make_score([[(E5, 1), (F4 + 1, 1), (E5, 2)], [(C4, 4)]])   # leap to a tritone and leap away
    assert diss(s) == {"other": 1}
    f = check(s)
    assert by_rule(f) == {"diss_other": 1, "dissonances_left_by_leap": 1,
                          "dissonances_on_beat_not_susp_app": 1, "seventh_leaps": 2}
    assert [x.time for x in f] == sorted(x.time for x in f)
    assert check(s, ["diss_other"]) == [x for x in f if x.rule == "diss_other"]
    assert check(s, ["diss_other"])[0].voices == (0, 1)
    with pytest.raises(ValueError):
        check(s, ["no_such_rule"])


def test_fourth_above_the_bass_versus_between_upper_voices():
    two = make_score([[(C5, 4)], [(G4, 4)]])
    assert diss(two) == {"other": 1}
    assert profile(two)["dissonant_pair_time"] == 4
    three = make_score([[(C5, 4)], [(G4, 4)], [(C3, 4)]])
    p = profile(three)
    assert p["dissonant_notes"] == 0 and p["dissonant_pair_time"] == 0
    # the bass leaves: the same fourth is now against the lowest sounding voice
    s = make_score([[(C5, 2), (C5, 2)], [(G4, 2), (G4, 2)], [(C3, 2), (None, 2)]])
    assert profile(s)["dissonant_pair_time"] == 2
    # tritones, seconds and sevenths are dissonant between any two voices
    s = make_score([[(F5, 4)], [(B4, 4)], [(D4, 4)]])
    assert profile(s)["dissonant_pair_time"] == 4


def test_the_note_that_moves_is_blamed_not_the_held_one():
    # lower voice passes under a held note that later leaps away
    s = make_score([[(E5, 2), (G5, 2)], [(C4, "1/2"), (D4, "1/2"), (E4, 1), (E4, 2)]])
    f, p = analyze(s)
    assert p["diss_passing"] == 1 and p["dissonant_notes"] == 1
    a = rules._Analysis(s)
    assert a.cat[1][1] == "passing" and a.cat[0][0] is None


def test_held_note_is_blamed_only_when_it_behaves_like_a_suspension():
    # a seventh that is prepared, appears on the weak beat 2 over a leaping bass and resolves on beat 3
    s = make_score([[(F5, 2), (E5, 2)], [(D4, 1), (G3, 1), (C4, 2)]])
    p = profile(s)
    assert diss(s) == {"suspension": 1} and p["diss_suspension_accented"] == 0
    # the same over a bass that steps in and leaps out: a bass is not taken for an escape tone
    s = make_score([[(F5, 2), (E5, 2)], [(F3, 1), (G3, 1), (C3, 2)]])
    assert diss(s) == {"suspension": 1}
    # ... also when dissonance and resolution are equally strong (beats 2 and 3 of 3/4)
    s = make_score([[(F5, 2), (E5, 1)], [(F3, 1), (G3, 1), (C3, 1)]], meter=(3, 4))
    assert diss(s) == {"suspension": 1}
    # a stepwise lower voice on the weak beat is a neighbour note, although the held note then steps down
    s = make_score([[(C5, 2), (B4, 2)], [(E4, 1), (D4, 1), (E4, 2)]])
    assert diss(s) == {"neighbour": 1}
    assert rules._Analysis(s).cat[0][0] is None
    # an upper voice that leaps to the weak dissonance and steps on is believed, the stepping bass is not blamed
    s = make_score([[(F5, 1), (C5, 1), (70, 2)], [(D4, 2), (61, 2)]])
    p = profile(s)
    assert diss(s) == {"appoggiatura": 1} and p["diss_appoggiatura_accented"] == 0


def test_notes_arriving_together_are_explained_by_as_few_notes_as_possible():
    # accented passing note in the bass under two voices that leap to their chord notes: one dissonant note
    s = make_score([[(G4, 1), (E4, 1), (E4, 2)], [(E4, 1), (C4, 1), (C4, 2)], [(C3, 1), (B3 - 12, 1), (A3 - 12, 2)]])
    a = rules._Analysis(s)
    assert diss(s) == {"passing": 1}
    assert a.cat[2][1] == "passing" and a.cat[0][1] is None and a.cat[1][1] is None
    p = a.profile()
    assert p["dissonances_second_seventh"] + p["dissonances_fourth"] == 1 and p["dissonances_tritone"] == 0
    # the seventh of a dominant seventh chord clashes with root and third: it is the one dissonant note
    s = make_score([[(E5, 1), (F5, 1), (E5, 2)], [(C5, 1), (B4, 1), (C5, 2)], [(C4, 1), (G3, 1), (C4, 2)]])
    a = rules._Analysis(s)
    assert diss(s) == {"neighbour": 1} and a.cat[0][1] == "neighbour" and a.cat[1][1] is None
    # a bare tritone whose notes both move by step: the one that steps down is taken
    s = make_score([[(E5, 1), (F5, 1), (E5, 2)], [(C5, 1), (B4, 1), (C5, 2)]])
    a = rules._Analysis(s)
    assert diss(s) == {"neighbour": 1} and a.cat[0][1] == "neighbour" and a.cat[1][1] is None
    assert a.profile()["dissonances_tritone"] == 1


def test_repetitions_belong_to_one_dissonance():
    # suspension struck again over a bass that moves from seventh to fourth below it: still one suspension
    s = make_score([[(None, 2), (C5, 2), (C5, 1), (C5, 1), (B4, 2)], [(E3, 4), (D3, 1), (G3, 1), (G3, 2)]])
    assert diss(s) == {"suspension": 1}
    assert rules._Analysis(s).cat[0] == [None, "suspension", "suspension", None]
    # appoggiatura struck twice before it resolves
    s = make_score([[(G4, 4), (D5, 1), (D5, 1), (C5, 2)], [(C3, 4), (C3, 4)]])
    assert diss(s) == {"appoggiatura": 1}
    # a repeated note that stops clashing before it moves on is not a suspension: the passing bass is blamed
    s = make_score([[(E5, 1), (E5, 1), (D5, 2)], [(C4, 1), (D4, "1/2"), (E4, "1/2"), (F4, 2)]])
    assert diss(s) == {"passing": 1}
    assert rules._Analysis(s).cat[1][1] == "passing"


def test_approach_and_resolution_may_bridge_a_short_rest():
    # passing note, sixteenth rest, resolution
    s = make_score([[(E5, "1/2"), (D5, "1/4"), (None, "1/4"), (C5, 1), (C5, 2)], [(C4, 4)]])
    assert diss(s) == {"passing": 1}
    # the rest is longer than a beat: the dissonance is left hanging
    s = make_score([[(E5, "1/2"), (D5, "1/2"), (None, 2), (C5, 1)], [(C4, 4)]])
    assert diss(s) == {"other": 1}
    assert by_rule(check(s)) == {"diss_other": 1}


def test_arpeggiated_dissonance_is_other_and_counted_as_such():
    s = make_score([[(E5, 1), (F4 + 1, 1), (E5, 2)], [(C4, 4)]])
    p = profile(s)
    assert p["diss_other"] == 1 and p["diss_other_arpeggiated"] == 1 and p["dissonances_tritone"] == 1
    assert rates([p])["diss_other_arpeggiated_share"] == 1.0


def test_one_note_clashing_with_two_voices_counts_once():
    s = make_score([[(E5, "1/2"), (D5, "1/2"), (C5, 1)], [(E4, 2)], [(C4, 2)]])
    p = profile(s)
    assert p["dissonant_notes"] == 1 and p["diss_passing"] == 1
    assert p["dissonant_pair_time"] == 1.0          # two pairs, half a quarter each


# ------------------------------------------------------------------ melody
def test_melodic_statistics():
    line = [60, 62, 64, 69, 67, 67, 73, 62, 76, 74]
    s = make_score([[(p, 1) for p in line]])
    f, p = analyze(s)
    assert nonzero(p, "mel") == {
        "melodic_intervals": 9, "melodic_steps": 4, "melodic_leaps": 4, "melodic_repeats": 1,
        "mel_same": 1, "mel_up_2": 2, "mel_up_5": 1, "mel_down_2": 2, "mel_up_6": 1,
        "mel_down_11": 1, "mel_up_gt12": 1}
    assert (p["tritone_leaps"], p["seventh_leaps"], p["leaps_beyond_octave"]) == (1, 1, 1)
    assert [(x.rule, x.time, x.voices) for x in f] == [
        ("tritone_leaps", F(6), (0,)), ("seventh_leaps", F(7), (0,)), ("leaps_beyond_octave", F(8), (0,))]
    assert (p["leaps_fourth_or_more"], p["leaps_with_continuation"], p["leaps_recovered"]) == (4, 4, 2)
    assert p["range_voice_0"] == 16 and p["voice_range_sum"] == 16 and p["voices_with_notes"] == 1
    assert p["longest_run_voice_0"] == 3 and p["longest_run_sum"] == 3
    assert p["direction_runs"] == 6 and p["direction_run_intervals"] == 8
    assert p["spelled_intervals"] == 0
    r = rates([p])
    assert r["melodic_steps_share"] == 4 / 9 and r["leap_recovery_rate"] == 0.5
    assert r["mel_up_2_share"] == 2 / 9 and r["mean_voice_range"] == 16


def test_melodic_intervals_across_rests():
    # a rest of one beat still connects two notes, a longer one does not
    s = make_score([[(60, 1), (None, 1), (64, 1), (None, 2), (72, 1)]])
    p = profile(s)
    assert p["melodic_intervals"] == 1 and p["mel_up_4"] == 1 and p["notes"] == 3


def test_spelled_intervals():
    # Ab B C C# G F# C Eb F#: A2, m2, chromatic semitone, A4 (G up to C#), m2, d5 (F# up to C), M6, A2
    s = make_score([[(68, 1), (71, 1), (72, 1), (73, 1), (67, 1), (66, 1), (72, 1), (63, 1), (66, 1)]])
    spell = [-4, 5, 0, 7, 1, 6, 0, -3, 6]
    s.voices[0].notes = [Note(n.onset, n.duration, n.pitch, tpc=t) for n, t in zip(s.voices[0].notes, spell)]
    f, p = analyze(s)
    assert nonzero(p, "spelled", "augmented", "diminished", "chromatic", "other_") == {
        "spelled_intervals": 8, "augmented_intervals": 4, "augmented_seconds": 2, "chromatic_semitones": 1,
        "augmented_fourths": 1, "diminished_intervals": 1, "diminished_fifths": 1}
    assert [(x.rule, x.time) for x in f if x.rule == "augmented_seconds"] == [
        ("augmented_seconds", F(1)), ("augmented_seconds", F(8))]
    # transposing with the spelling keeps every count; without it the spelled counts vanish
    assert profile(s.transpose(7, tpc_shift=1)) == p
    assert profile(s.transpose(-3, tpc_shift=3)) == p
    assert profile(s.transpose(7))["spelled_intervals"] == 0
    # a spelling that contradicts the pitch is ignored
    n = s.voices[0].notes[0]
    s.voices[0].notes[0] = Note(n.onset, n.duration, n.pitch, tpc=0)
    assert profile(s)["spelled_intervals"] == 7


# ------------------------------------------------------------------ texture and rhythm
def test_texture_and_rhythm():
    s = make_score([[(C5, 1), (D5, 1), (E5, 2)], [(None, 1), (E4, "1/2"), (F4, "1/2"), (G4, 2)]])
    p = profile(s)
    assert (p["pieces"], p["voices"], p["bars"], p["notes"]) == (1, 2, 1, 6)
    assert (p["duration_quarters"], p["voice_quarters"], p["sounding_quarters"]) == (4, 8, 7)
    assert (p["notes_voice_0"], p["notes_voice_1"], p["quarters_voice_1"]) == (3, 3, 4)
    assert nonzero(p, "notes_dur_") == {"notes_dur_1": 2, "notes_dur_2": 2, "notes_dur_1/2": 2}
    assert nonzero(p, "time_voices_") == {"time_voices_1": 1, "time_voices_2": 3}
    # onsets while two voices sound: t=1 both, t=3/2 lower only, t=2 both
    assert (p["onset_slices"], p["onset_slices_single"], p["onset_slices_multi"], p["onset_slices_all"]) == (3, 1, 2, 2)
    r = rates([p])
    assert r["onsets_per_voice_quarter"] == 0.75 and r["onset_slices_single_share"] == 1 / 3
    assert r["time_voices_2_share"] == 0.75 and r["notes_dur_1/2_share"] == 1 / 3
    assert r["onsets_per_quarter_voice_1"] == 0.75


def test_extras_are_counted_but_not_analysed():
    s = make_score([[(G4, 1), (A4, 1)], [(C4, 1), (D4, 1)]])
    before = profile(s)
    s.voices[1].extras.append(Note(F(0), F(2), 40))
    after = profile(s)
    assert after["extra_notes"] == 1 and before["extra_notes"] == 0
    assert {k: v for k, v in after.items() if k != "extra_notes"} == {
        k: v for k, v in before.items() if k != "extra_notes"}


# ------------------------------------------------------------------ whole-profile properties
def test_slices_are_those_of_the_score():
    for seed in range(4):
        s = random_score(seed, 4, rest=0.2)
        a = rules._Analysis(s)
        sl = s.slices()
        assert a.ns == len(sl)
        for k, x in enumerate(sl):
            assert F(a.times[k], a.den) == x.start and F(a.times[k + 1], a.den) == x.end
            assert tuple(None if a.sp[v][k] < 0 else a.sp[v][k] for v in range(4)) == x.pitches
            assert tuple(a.so[v][k] for v in range(4)) == x.onsets


@pytest.mark.parametrize("n_voices", [1, 2, 3, 4, 5, 6])
def test_profile_is_consistent_for_any_number_of_voices(n_voices):
    s = random_score(100 + n_voices, n_voices, meter=(6, 8) if n_voices % 2 else (3, 2))
    f, p = analyze(s)
    assert set(rules.PROFILE_KEYS) <= set(p)
    assert all(isinstance(v, float) for v in p.values())
    counts = by_rule(f)
    for rule in rules.RULES:
        assert p[rule] == counts.get(rule, 0), rule
    assert [x.time for x in f] == sorted(x.time for x in f)
    assert p["voice_pairs"] == n_voices * (n_voices - 1) // 2
    assert (p["motion_parallel"] + p["motion_similar"] + p["motion_contrary"] + p["motion_oblique"]
            == p["voice_pair_motions"])
    assert sum(p["diss_" + c] for c in rules.CATEGORIES) == p["dissonant_notes"] <= p["notes"]
    assert (p["dissonances_downbeat"] + p["dissonances_strong_beat"] + p["dissonances_beat"]
            + p["dissonances_offbeat"]) == p["dissonant_notes"]
    assert p["dissonances_on_beat"] == p["dissonances_downbeat"] + p["dissonances_strong_beat"] + p["dissonances_beat"]
    assert sum(v for k, v in p.items() if k.startswith("mel_")) == p["melodic_intervals"]
    assert p["melodic_steps"] + p["melodic_leaps"] + p["melodic_repeats"] == p["melodic_intervals"]
    assert sum(v for k, v in p.items() if k.startswith("notes_dur_")) == p["notes"]
    assert sum(v for k, v in p.items() if k.startswith("time_voices_")) == pytest.approx(p["duration_quarters"])
    assert p["voice_crossing_time"] <= p["voice_pair_sounding_time"]
    assert p["dissonant_pair_time"] <= p["voice_pair_sounding_time"]
    assert check(s) == f and profile(s) == p


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_transposition_leaves_the_profile_unchanged(seed):
    s = random_score(seed, 2 + seed, meter=(4, 4) if seed != 2 else (3, 4))
    f, p = analyze(s)
    assert p["dissonant_notes"] > 0 and p["voice_pair_motions"] > 0
    for interval in list(range(-12, 13)) + [-19, 17]:
        g, q = analyze(s.transpose(interval))
        assert q == p, interval
        assert [(x.rule, x.time, x.voices) for x in g] == [(x.rule, x.time, x.voices) for x in f]


def test_rests_and_staggered_entries():
    # a little exposition: the voices come in one after another, with rests inside the lines
    subject = [(G4, "1/2"), (A4, "1/2"), (B4, 1), (None, "1/2"), (C5, "1/2"), (B4, 1)]
    free = [(E5, 1), (None, 1), (D5, "3/2"), (C5, "1/2")]
    top = [(None, 5)] + [(p + 5 if p else None, d) for p, d in subject] + free
    middle = [(None, 1)] + subject + free + [(C4, 2), (None, 2)]
    bass = [(None, 9)] + [(p - 12 if p else None, d) for p, d in subject]
    s = make_score([top, middle, bass], meter=(4, 4))
    f, p = analyze(s)
    assert p["notes"] == sum(len(v.notes) for v in s.voices)
    assert p["time_voices_0"] > 0 and p["time_voices_1"] > 0 and p["time_voices_3"] > 0
    assert sum(v for k, v in p.items() if k.startswith("time_voices_")) == p["duration_quarters"]
    assert p["voice_pairs"] == 3
    r = rates([p])
    assert 0 < r["sounding_time_share"] < 1
    # an empty voice and a score that starts with silence are fine too
    s = make_score([[(None, 4)], [(None, 2), (C4, 1), (D4, 1)]])
    p = profile(s)
    assert p["voice_pairs"] == 0 and p["has_voice_0"] == 0 and p["has_voice_1"] == 1 and p["notes"] == 2


def test_one_voice_has_empty_pairwise_statistics():
    s = make_score([[(C4, 1), (D4, 1), (E4, 2)]])
    f, p = analyze(s)
    assert f == []
    for key in rules._PAIR_KEYS + rules._DISS_KEYS + rules._TEXTURE_KEYS:
        assert p[key] == 0, key
    assert p["melodic_intervals"] == 2 and p["time_voices_1"] == 4
    r = rates([p])
    assert math.isnan(r["parallel_fifths_per_motion"]) and math.isnan(r["diss_passing_share"])
    assert r["melodic_steps_share"] == 1.0


def test_degenerate_scores_do_not_crash():
    from cpoint.score import Bar, Score, Voice
    assert profile(Score("x", [], []))["notes"] == 0
    p = profile(Score("x", [], [Bar(F(0), F(4), (4, 4))]))
    assert p["duration_quarters"] == 4 and p["time_voices_0"] == 4 and p["voice_pairs"] == 0
    # no bars at all (not a valid score): times are measured from 0 with quarter-note beats
    voices = [Voice("a", [Note(F(0), F(1), G4), Note(F(1), F(1), A4)]),
              Voice("b", [Note(F(0), F(1), C4), Note(F(1), F(1), D4)])]
    assert by_rule(check(Score("x", voices, []))) == {"parallel_fifths": 1}
    # unknown, list-valued and unusual meters, in a bar longer than its meter
    s = make_score([[(G4, 1), (A4, 1), (B4, "1/2"), (C5, "5/2")], [(C4, 2), (D4, 3)]])
    for meter in (None, [4, 4], (5, 4), (7, 8), (24, 16)):
        s.bars = [Bar(F(0), F(5), meter)]
        f, p = analyze(s)
        assert p["voice_pair_motions"] == 3 and p["bars"] == 1


def test_rates_pool_counts_before_dividing():
    a = profile(make_score([[(G4, 1), (A4, 1)], [(C4, 1), (D4, 1)]]))                       # 1 fifth in 1 motion
    b = profile(make_score([[(E4, 1), (F4, 1), (G4, 1), (A4, 1)], [(C4, 1), (A3, 1), (G3, 1), (F3, 1)]]))
    assert rates([a, b])["parallel_fifths_per_motion"] == 0.25      # 1 in 4, not the mean of 1 and 0
    assert pool([a, b])["voice_pair_motions"] == 4 and pool([a, b])["pieces"] == 2
    assert rates(a) == rates([a])
    assert rates(iter([a, b])) == rates([a, b])
    assert set(rules.RATES) <= set(rates([a]))
    for name, (num, den) in rules.RATES.items():
        assert num in rules.PROFILE_KEYS and den in rules.PROFILE_KEYS, name
    assert all(math.isnan(v) for v in rates([]).values())


def test_a_fugue_sized_score_is_profiled_quickly():
    s = random_score(7, 4, n_notes=600, rest=0.05)
    assert sum(len(v.notes) for v in s.voices) > 2200
    t0 = time.perf_counter()
    p = profile(s)
    elapsed = time.perf_counter() - t0
    assert p["notes"] > 2200
    assert elapsed < 2.0, elapsed


def test_every_name_is_documented():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "docs", "rules.md")
    if not os.path.exists(path):
        pytest.skip("docs/rules.md not present")
    with open(path, encoding="utf-8") as fh:
        text = fh.read()
    missing = [name for name in list(rules.RULES) + list(rules.RATES) + list(rules.PROFILE_KEYS)
               if "`%s`" % name not in text and not name.startswith("mel_")]
    assert not missing, missing
