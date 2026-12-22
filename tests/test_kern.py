"""Tests for cpoint.kern. Every score here is an inline snippet written for the test."""
import csv
import os
import subprocess
import sys
from fractions import Fraction as F

import pytest

from cpoint.kern import KernError, parse_kern, parse_kern_file
from cpoint.score import Score

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def krn(text):
    """Kern text from a readable block: one record per line, fields separated by ' | '."""
    lines = [ln.strip() for ln in text.strip().splitlines()]
    return "\n".join("\t".join(f.strip() for f in ln.split(" | ")) for ln in lines) + "\n"


def one_voice(*tokens, meter="*M4/4"):
    """A one-spine file with the given data tokens, no bar lines."""
    return "\n".join(["**kern", meter, *tokens, "*-"]) + "\n"


def triples(notes):
    return [(n.onset, n.duration, n.pitch) for n in notes]


def pitches(notes):
    return [n.pitch for n in notes]


# ------------------------------------------------------------------ pitch
def test_pitch_octaves():
    s = parse_kern(one_voice("4c", "4cc", "4ccc", "4C", "4CC", "4CCC", "4b", "4B"), "t")
    assert pitches(s.voices[0].notes) == [60, 72, 84, 48, 36, 24, 71, 59]


def test_pitch_accidentals_and_spelling():
    s = parse_kern(one_voice("4c#", "4d-", "4en", "4f##", "4B--", "4g", "4a", "4f", "4e-", "4b#"), "t")
    notes = s.voices[0].notes
    assert pitches(notes) == [61, 61, 64, 67, 57, 67, 69, 65, 63, 72]
    assert [n.tpc for n in notes] == [7, -5, 4, 13, -9, 1, 3, -1, -3, 12]


def test_other_signifiers_do_not_change_the_pitch():
    s = parse_kern(one_voice("8ccLL", "8dd\\JJ", "4B-y\\", "(4f#/", "2gX)"), "t")
    assert pitches(s.voices[0].notes) == [72, 74, 58, 66, 67]
    assert all(n.ornament == "" and not n.fermata for n in s.voices[0].notes)


def test_pitch_letters_and_accidentals_count_anywhere_in_the_token():
    # slips found in real files: the second letter or the accidental separated from the first letter
    s = parse_kern(one_voice("4.f^fT", "8c^c#", "4BL-"), "t")
    assert pitches(s.voices[0].notes) == [77, 73, 58]
    assert [n.tpc for n in s.voices[0].notes] == [-1, 7, -2]


def test_rests_are_implicit():
    s = parse_kern(one_voice("4c", "4r", "4ryy", "4rGG", "4d"), "t")
    assert triples(s.voices[0].notes) == [(F(0), F(1), 60), (F(4), F(1), 62)]
    assert s.duration == 5


# -------------------------------------------------------------- durations
def test_durations_plain_and_dotted():
    s = parse_kern(one_voice("1c", "2d", "4e", "8f", "16g", "32a", "2.c", "4..d", "8.e", "8f."), "t")
    assert [n.duration for n in s.voices[0].notes] == [
        F(4), F(2), F(1), F(1, 2), F(1, 4), F(1, 8), F(3), F(7, 4), F(3, 4), F(3, 4)]
    assert s.voices[0].notes[-1].onset == F(4 + 2 + 1) + F(1, 2) + F(1, 4) + F(1, 8) + F(3) + F(7, 4) + F(3, 4)


def test_durations_tuplets_and_rational_recips():
    s = parse_kern(one_voice("12c", "12d", "12e", "6f", "6g", "6a", "3%2c", "3%2d", "3%2e", "24f", "48g"), "t")
    notes = s.voices[0].notes
    assert [n.duration for n in notes] == [F(1, 3)] * 3 + [F(2, 3)] * 3 + [F(8, 3)] * 3 + [F(1, 6), F(1, 12)]
    assert [n.onset for n in notes[:7]] == [F(0), F(1, 3), F(2, 3), F(1), F(5, 3), F(7, 3), F(3)]
    assert s.fits_lattice()


def test_durations_breve_long_maxima():
    s = parse_kern(one_voice("0c", "00d", "000e", "0.f"), "t")
    assert [n.duration for n in s.voices[0].notes] == [F(8), F(16), F(32), F(12)]
    assert s.duration == 68


def test_off_lattice_piece_is_reported_by_the_score():
    s = parse_kern(one_voice("20c", "20d", "20e", "20f", "20g"), "t")
    assert s.voices[0].notes[1].onset == F(1, 5)
    assert not s.fits_lattice()


def test_time_is_the_earliest_free_spine():
    s = parse_kern(krn("""
        **kern | **kern
        *M4/4 | *M4/4
        2C | 4c
        . | 8d
        . | 8e
        4D | 2f
        4E | .
        *- | *-
    """), "t")
    top, bass = s.voices
    assert triples(top.notes) == [(F(0), F(1), 60), (F(1), F(1, 2), 62), (F(3, 2), F(1, 2), 64), (F(2), F(2), 65)]
    assert triples(bass.notes) == [(F(0), F(2), 48), (F(2), F(1), 50), (F(3), F(1), 52)]
    assert s.meta["rhythm_inconsistencies"] == 0


def test_chord_has_the_duration_of_its_first_note():
    s = parse_kern(one_voice("4c 2e", "4d"), "t")
    v = s.voices[0]
    assert sorted(triples(v.notes + v.extras)) == [(F(0), F(1), 60), (F(0), F(1), 64), (F(1), F(1), 62)]
    assert s.duration == 2
    assert "chord_with_unequal_durations" in s.meta["warnings"]


def test_rhythmically_inconsistent_file_is_parsed_and_flagged():
    s = parse_kern(krn("""
        **kern | **kern
        4C | 2c
        2D | 4d
        4E | 4e
        *- | *-
    """), "t")
    top, bass = s.voices
    # the earliest free spine sets the time of each line, so "4d" starts under the half note c
    assert triples(top.notes) == [(F(0), F(2), 60), (F(2), F(1), 64)]
    assert triples(top.extras) == [(F(1), F(1), 62)]
    assert triples(bass.notes) == [(F(0), F(1), 48), (F(1), F(2), 50)]
    assert triples(bass.extras) == [(F(2), F(1), 52)]
    assert s.meta["rhythm_inconsistencies"] == 2
    assert "rhythm_inconsistent" in s.meta["warnings"]
    s.validate()


# ------------------------------------------------------------------- ties
def test_tie_across_bar_lines_is_one_note():
    s = parse_kern(krn("""
        **kern
        *M4/4
        =1
        2c
        [2d
        =2
        1d_
        =3
        4d]
        2.e
        ==
        *-
    """), "t")
    assert triples(s.voices[0].notes) == [(F(0), F(2), 60), (F(2), F(7), 62), (F(9), F(3), 64)]
    assert s.meta["ties_merged"] == 2
    assert s.meta["unresolved_ties"] == 0
    assert [b.onset for b in s.bars] == [0, 4, 8]


def test_ties_inside_chords_are_matched_by_pitch():
    s = parse_kern(one_voice("[2c 2e", "2c] [2g", "2g] 2b"), "t")
    v = s.voices[0]
    everything = sorted(triples(v.notes + v.extras))
    assert everything == [(F(0), F(2), 64), (F(0), F(4), 60), (F(2), F(4), 67), (F(4), F(2), 71)]
    assert s.meta["unresolved_ties"] == 0


def test_doubled_tie_marks_and_continuation_marks():
    s = parse_kern(one_voice("[[2c", "_2c_", "2c]]", "[4d", "4d_", "4d]"), "t")
    assert triples(s.voices[0].notes) == [(F(0), F(6), 60), (F(6), F(3), 62)]
    assert s.meta["unresolved_ties"] == 0 and s.meta["ties_merged"] == 4


def test_tie_keeps_first_spelling_and_collects_fermata():
    s = parse_kern(one_voice("[2c#", "2c#;]"), "t")
    (n,) = s.voices[0].notes
    assert (n.duration, n.pitch, n.tpc, n.fermata) == (F(4), 61, 7, True)


def test_unresolved_ties_are_kept_separate_and_counted():
    s = parse_kern(one_voice("[4c", "4d", "4c]", "[4e", "4r", "4e]"), "t")
    assert pitches(s.voices[0].notes) == [60, 62, 60, 64, 64]
    assert [n.duration for n in s.voices[0].notes] == [F(1)] * 5
    assert s.meta["unresolved_ties"] == 4          # two starts without an end, two ends without a start
    assert "unresolved_ties" in s.meta["warnings"]


def test_tie_is_not_followed_into_another_voice():
    s = parse_kern(krn("""
        **kern | **kern
        4C | [4c
        4c] | 4e
        *- | *-
    """), "t")
    assert [len(v.notes) for v in s.voices] == [2, 2]
    assert s.meta["unresolved_ties"] == 2


# ------------------------------------------------- chords, splits, extras
def test_chords_top_keeps_highest_bottom_keeps_lowest():
    s = parse_kern(krn("""
        **kern | **kern
        4C 4E 4G | 4c 4e 4g
        4D 4F | 4a 4f
        *- | *-
    """), "t")
    top, bass = s.voices
    assert pitches(top.notes) == [67, 69]
    assert sorted(pitches(top.extras)) == [60, 64, 65]
    assert pitches(bass.notes) == [48, 50]
    assert sorted(pitches(bass.extras)) == [52, 53, 55]
    assert s.meta["extras"] == 6 and s.meta["had_chords"] and not s.meta["had_splits"]


def test_chords_inner_voice_stays_near_its_previous_note():
    s = parse_kern(krn("""
        **kern | **kern | **kern
        4C | 4e | 4cc
        4C | 4c 4g | 4cc
        4C | 4f 4a | 4cc
        4C | 4g 4ee | 4cc
        *- | *- | *-
    """), "t")
    inner = s.voices[1]
    # from e: g (3 away) beats c (4 away); from g: f and a are both 2 away, the higher wins;
    # from a: g (2 away) beats ee (7 away)
    assert pitches(inner.notes) == [64, 67, 69, 67]
    assert sorted(pitches(inner.extras)) == [60, 65, 76]


def test_single_voice_piece_keeps_the_highest():
    s = parse_kern(one_voice("4c 4e", "4d 4f"), "t")
    assert pitches(s.voices[0].notes) == [64, 65]


def test_split_spine_one_main_line_rest_in_extras():
    s = parse_kern(krn("""
        **kern | **kern
        *M4/4 | *M4/4
        =1 | =1
        4C | 4c
        * | *^
        4D | 2e | 4g
        4E | . | 4a
        * | *v | *v
        4F | 4f
        == | ==
        *- | *-
    """), "t")
    top, bass = s.voices
    assert triples(top.notes) == [(F(0), F(1), 60), (F(1), F(1), 67), (F(2), F(1), 69), (F(3), F(1), 65)]
    assert triples(top.extras) == [(F(1), F(2), 64)]
    assert len(bass.notes) == 4 and not bass.extras
    assert s.meta["had_splits"] and s.meta["extras"] == 1
    assert s.n_voices == 2 and s.meta["kern_spines"] == 2


def test_split_main_line_never_overlaps_itself():
    # the lower sub-spine holds a whole note while the upper one moves and rests
    s = parse_kern(krn("""
        **kern | **kern
        *^ | *
        1C | 4r | 1cc
        . | 4G | .
        . | 2A | .
        *v | *v | *
        1D | 1dd
        *- | *-
    """), "t")
    bass = s.voices[1]
    assert triples(bass.notes) == [(F(0), F(4), 48), (F(4), F(4), 50)]
    assert triples(bass.extras) == [(F(1), F(1), 55), (F(2), F(2), 57)]
    for v in s.voices:
        for a, b in zip(v.notes, v.notes[1:]):
            assert a.end <= b.onset


def test_tie_is_followed_across_a_split_and_a_join():
    s = parse_kern(krn("""
        **kern
        [4g
        *^
        4e | 4g_
        4f | [4g]
        *v | *v
        4g]
        4a
        *-
    """), "t")
    v = s.voices[0]
    assert sorted(triples(v.notes + v.extras)) == [
        (F(0), F(4), 67), (F(1), F(1), 64), (F(2), F(1), 65), (F(4), F(1), 69)]
    assert s.meta["unresolved_ties"] == 0


def test_no_note_is_lost():
    text = krn("""
        **kern | **dynam | **kern
        *M3/4 | * | *M3/4
        =1 | =1 | =1
        4C 4G | f | 8qee
        . | . | [4ee 4cc
        * | * | *^
        2D | . | 4ee] | 8g
        . | . | . | 8a
        . | . | 4dd 4ff | 4b
        * | * | *v | *v
        =2 | =2 | =2
        2.C; | p | 2.cc;
        == | == | ==
        *- | *- | *-
    """)
    s = parse_kern(text, "t")
    total = sum(len(v.notes) + len(v.extras) for v in s.voices)
    # sounding notes: C G D C in the bass; ee(tied) cc g a dd ff b cc in the top voice
    assert total == 4 + 8
    assert s.meta["grace_notes_dropped"] == 1
    assert s.meta["extras"] == sum(len(v.extras) for v in s.voices)
    s.validate()


def test_join_follows_the_leftmost_sub_spine():
    # a filler rest in the right sub-spine is cut short by the join
    s = parse_kern(krn("""
        **kern | **kern
        *M4/4 | *M4/4
        * | *^
        1C | 8r | 2r
        * | *v | *v
        . | 8e
        . | 4f
        . | 2g
        *- | *-
    """), "t")
    assert triples(s.voices[0].notes) == [(F(1, 2), F(1, 2), 64), (F(1), F(1), 65), (F(2), F(2), 67)]
    assert s.meta["rhythm_inconsistencies"] == 0


# ------------------------------------------------------------ grace notes
def test_grace_notes_are_dropped_and_counted():
    s = parse_kern(one_voice("4c", "8qd", "4e", "qqf", "16qqg 16qqb", "2g", "4a 8qcc"), "t")
    assert triples(s.voices[0].notes) == [(F(0), F(1), 60), (F(1), F(1), 64), (F(2), F(2), 67), (F(4), F(1), 69)]
    assert s.meta["grace_notes_dropped"] == 5
    assert s.meta["extras"] == 0


# ------------------------------------------------------------------- bars
PICKUP = """
    **kern
    *M4/4
    4c
    =1
    1d
    =2
    2.e
    =:|!|:
    4f
    =3
    1g
    =4
    2.a
    ==
    *-
"""


def test_pickup_split_bar_and_short_last_bar():
    s = parse_kern(krn(PICKUP), "t")
    assert [(b.onset, b.length, b.offset, b.number) for b in s.bars] == [
        (F(0), F(1), F(3), 0),        # pickup: starts at metric position 3
        (F(1), F(4), F(0), 1),
        (F(5), F(3), F(0), 2),        # first part of a bar split by a repeat sign
        (F(8), F(1), F(3), None),     # second part: completes it
        (F(9), F(4), F(0), 3),
        (F(13), F(3), F(0), 4),       # short last bar, not paired with anything
    ]
    assert all(b.meter == (4, 4) for b in s.bars)
    assert s.duration == 16
    assert s.metric_position(F(8)) == (3, F(3))


def test_short_bar_after_a_pickup_is_not_its_second_half():
    s = parse_kern(krn("""
        **kern
        *M4/4
        4c
        =1
        2.d
        =2
        1e
        ==
        *-
    """), "t")
    assert [(b.length, b.offset) for b in s.bars] == [(F(1), F(3)), (F(3), F(0)), (F(4), F(0))]


def test_bar_lines_never_make_empty_bars():
    s = parse_kern(krn("""
        **kern
        *M2/4
        =1-
        2c
        =2
        =2
        2d
        =
        ==
        ==
        *-
    """), "t")
    assert [(b.onset, b.length, b.number) for b in s.bars] == [(F(0), F(2), 1), (F(2), F(2), 2)]
    assert s.bars[0].offset == 0


def test_bar_line_token_on_a_line_with_notes_is_not_a_bar_line():
    s = parse_kern(krn("""
        **kern | **kern
        *M4/4 | *M4/4
        =1 | =1
        2C | 2c
        =. | 2d
        2D | .
        =2 | =2
        1E | 1e
        == | ==
        *- | *-
    """), "t")
    assert [pitches(v.notes) for v in s.voices] == [[60, 62, 64], [48, 50, 52]]
    assert [(b.onset, b.length, b.number) for b in s.bars] == [(F(0), F(4), 1), (F(4), F(4), 2)]
    assert "barline_token_on_data_line" in s.meta["warnings"]


def test_first_bar_number_is_inferred_and_no_bar_lines_is_one_bar():
    s = parse_kern(krn("""
        **kern
        *M2/4
        2c
        =2
        2d
        *-
    """), "t")
    assert [b.number for b in s.bars] == [1, 2]
    s = parse_kern(one_voice("2c", "2d", "2e"), "t")
    assert [(b.onset, b.length, b.meter, b.offset, b.number) for b in s.bars] == [(F(0), F(6), (4, 4), F(0), None)]


def test_overlong_bar_has_no_offset():
    s = parse_kern(krn("""
        **kern
        *M2/4
        =1
        2c
        4d
        =2
        2e
        ==
        *-
    """), "t")
    assert [(b.length, b.offset) for b in s.bars] == [(F(3), F(0)), (F(2), F(0))]


def test_meter_changes():
    s = parse_kern(krn("""
        **kern | **kern
        *M4/4 | *M4/4
        =1 | =1
        1C | 1c
        =2 | =2
        *M3/4 | *M3/4
        2.D | 2.d
        =3 | =3
        2.E | 2.e
        *M6/8 | *M6/8
        =4 | =4
        2.F | 2.f
        == | ==
        *- | *-
    """), "t")
    assert [b.meter for b in s.bars] == [(4, 4), (3, 4), (3, 4), (6, 8)]
    assert [b.nominal_length for b in s.bars] == [F(4), F(3), F(3), F(3)]
    assert all(b.offset == 0 for b in s.bars)
    assert s.meta["bars_without_meter"] == 0


def test_missing_and_unusable_meters():
    s = parse_kern("**kern\n=1\n1c\n=2\n1d\n==\n*-\n", "t")
    assert [b.meter for b in s.bars] == [None, None]
    assert all(b.offset == 0 for b in s.bars)
    assert s.meta["bars_without_meter"] == 2 and "no_meter" in s.meta["warnings"]

    s = parse_kern("**kern\n*M3/3%2\n=1\n0c\n=2\n*M2/1\n0d\n==\n*-\n", "t")
    assert [b.meter for b in s.bars] == [None, (2, 1)]
    assert s.meta["bars_without_meter"] == 1
    assert "some_bars_without_meter" in s.meta["warnings"]

    s = parse_kern("**kern\n*MM120\n*met(c)\n*M3+2/8\n=1\n8c\n8d\n8e\n8f\n8g\n==\n*-\n", "t")
    assert s.bars[0].meter == (5, 8)


# ------------------------------------------------------------------- keys
def test_key_signatures_and_keys():
    s = parse_kern(krn("""
        **kern | **kern
        *k[f#c#] | *k[f#c#]
        *D: | *D:
        *M4/4 | *M4/4
        =1 | =1
        1D | 1d
        =2 | =2
        *k[b-e-a-] | *k[b-e-a-]
        *c: | *c:
        1C | 1c
        =3 | =3
        *k[] | *k[]
        *d:dor | *d:dor
        1D | 1d
        =4 | =4
        *k[f#] | *k[f#]
        *G: | *G:
        1GG | 1g
        =5 | =5
        *f#: | *f#:
        1FF# | 1f#
        =6 | =6
        *B-: | *B-:
        1BB- | 1b-
        == | ==
        *- | *-
    """), "t")
    assert s.key_signatures == [(F(0), 2), (F(4), -3), (F(8), 0), (F(12), 1)]
    assert s.keys == [(F(0), 2, "major"), (F(4), 0, "minor"), (F(8), 2, "dorian"), (F(12), 1, "major"),
                      (F(16), 6, "minor"), (F(20), -2, "major")]


def test_unknown_key_is_ignored():
    s = parse_kern("**kern\n*?:\n*k[]\n1c\n*-\n", "t")
    assert s.keys == [] and s.key_signatures == [(F(0), 0)]


# --------------------------------------------------- fermatas, ornaments
def test_fermatas_and_ornaments():
    s = parse_kern(one_voice("4c;", "4dT", "4et", "4fM", "4gm", "4aW", "4bw", "4ccS", "4dd$", "4eeO", "4ffTm;", "4gg"), "t")
    notes = s.voices[0].notes
    assert [n.fermata for n in notes] == [True] + [False] * 9 + [True, False]
    assert [n.ornament for n in notes] == ["", "T", "t", "M", "m", "W", "w", "S", "$", "O", "Tm", ""]


# ------------------------------------------------------- voices and names
def test_voice_order_is_reverse_file_order_with_names():
    s = parse_kern(krn("""
        **kern | **text | **kern | **dynam | **kern
        *Ibass | * | *Itenor | * | *Isoprn
        *I"Bass | * | *I"Tenor | * | *I"Soprano
        4C | la4c | 4c | f | 4cc
        4D | 8dd | 4d | 16q | 4dd
        *- | *- | *- | *- | *-
    """), "t")
    assert [v.name for v in s.voices] == ["Soprano", "Tenor", "Bass"]
    assert [pitches(v.notes) for v in s.voices] == [[72, 74], [60, 62], [48, 50]]
    assert s.meta["kern_spines"] == 3 and s.n_voices == 3
    assert s.meta["voice_mean_pitch"] == [73.0, 61.0, 49.0]
    assert s.meta["voice_order_ok"]
    assert s.meta["grace_notes_dropped"] == 0          # the 'q' was in a **dynam spine
    assert sorted(s.meta["other_spines"]) == ["**dynam", "**text"]


def test_default_and_fallback_voice_names():
    s = parse_kern("**kern\t**kern\t**kern\n*Icello\t*I'Vla\t*\n*ICstr\t*ICstr\t*ICstr\n4C\t4c\t4cc\n*-\t*-\t*-\n", "t")
    assert [v.name for v in s.voices] == ["v0", "Vla", "cello"]


def test_file_order_is_kept_even_when_it_is_not_descending():
    s = parse_kern(krn("""
        **kern | **kern
        4cc | 4C
        4dd | 4D
        *- | *-
    """), "t")
    assert [pitches(v.notes) for v in s.voices] == [[48, 50], [72, 74]]
    assert s.meta["voice_mean_pitch"] == [49.0, 73.0]
    assert not s.meta["voice_order_ok"]
    assert "voice_order_not_descending" in s.meta["warnings"]


def test_spine_exchange_keeps_voices_apart():
    s = parse_kern(krn("""
        **kern | **kern
        4C | 4c
        *x | *x
        4d | 4D
        *- | *-
    """), "t")
    assert [pitches(v.notes) for v in s.voices] == [[60, 62], [48, 50]]


# --------------------------------------------------------------- metadata
def test_metadata():
    text = ("!!!COM: Bach, Johann Sebastian\n!!!OTL@@DE: Aus meines Herzens Grunde\n!!!OTL@EN: From the Depths\n"
            "!! a global comment\n**kern\n*M4/4\n!a local comment\n1c\n*-\n!!!SCT: BWV 269\n")
    s = parse_kern(text, "chorales/chor001", source="chorales")
    assert (s.piece_id, s.source) == ("chorales/chor001", "chorales")
    assert s.composer == "Bach, Johann Sebastian"
    assert s.title == "Aus meines Herzens Grunde"
    for key in ("source_path", "kern_spines", "grace_notes_dropped", "extras", "unresolved_ties", "had_splits"):
        assert key in s.meta
    assert s.meta["source_path"] == "" and s.meta["kern_spines"] == 1 and s.meta["had_splits"] is False
    assert parse_kern("!!!OTL: Plain\n!!!OTL@@DE: Deutsch\n**kern\n1c\n*-\n", "t").title == "Plain"


def test_sections_are_recorded_not_expanded():
    s = parse_kern(krn("""
        **kern
        *>[A,A,B]
        *>A
        *M2/4
        =1
        2c
        =:|!
        *>B
        2d
        ==
        *-
    """), "t")
    assert pitches(s.voices[0].notes) == [60, 62]
    assert s.duration == 4
    assert s.meta["sections"] == [[0, "A"], [2, "B"]] and s.meta["expansions"] == ["[A,A,B]"]


def test_alternative_readings_only_the_first_sounds():
    s = parse_kern(krn("""
        **kern
        *M4/4
        4c
        *strophe
        *^
        *S/sic | *S/ossia
        4d | 8d
        . | 8e
        *S/fin | *S/fin
        *v | *v
        *S-
        2f
        *-
    """), "t")
    assert triples(s.voices[0].notes) == [(F(0), F(1), 60), (F(1), F(1), 62), (F(2), F(2), 65)]
    assert s.meta["strophe_notes_dropped"] == 2 and s.meta["extras"] == 0


def test_result_is_valid_and_survives_json(tmp_path):
    s = parse_kern(krn(PICKUP), "t")
    s.validate()
    path = str(tmp_path / "x.json.gz")
    s.save(path)
    back = Score.load(path)
    assert back.to_dict() == s.to_dict()
    assert [triples(v.notes) for v in back.voices] == [triples(v.notes) for v in s.voices]


def test_parse_kern_file(tmp_path):
    path = tmp_path / "inven99.krn"
    path.write_bytes(b"!!!OTL: Caf\xe9\r\n**kern\r\n*M4/4\r\n=1\r\n1c\r\n==\r\n*-\r\n")     # latin-1 and CRLF
    s = parse_kern_file(str(path), source="mine")
    assert s.piece_id == "inven99" and s.source == "mine"
    assert s.meta["source_path"] == str(path)
    assert triples(s.voices[0].notes) == [(F(0), F(4), 60)]
    assert parse_kern_file(str(path), piece_id="a/b").piece_id == "a/b"


# ----------------------------------------------------------------- errors
@pytest.mark.parametrize("text, reason", [
    ("", "exclusive interpretation"),
    ("!!!COM: nobody\n", "exclusive interpretation"),
    ("4c\n**kern\n*-\n", "before the exclusive interpretation"),
    ("**text\nla\n*-\n", "no **kern spine"),
    ("**kern\t**kern\n4c\n*-\t*-\n", "1 fields but 2 spines"),
    ("**kern\n4c\t4d\n*-\n", "2 fields but 1 spines"),
    ("**kern\n*M4/4\n=1\n==\n*-\n", "no timed notes or rests"),
    ("**kern\n4c\n*-\n4d\n", "after all spines have ended"),
    ("**kern\n4c\n*-\n**kern\n4d\n*-\n", "second exclusive interpretation"),
    ("**kern\n*+\n*\t**kern\n4c\t4d\n*-\t*-\n", "added with *+"),
    ("**kern\n4ccccccccc\n*-\n", "not valid"),
])
def test_unparseable_input_raises_kern_error(text, reason):
    with pytest.raises(KernError) as info:
        parse_kern(text, "bad")
    assert reason in str(info.value)


def test_kern_error_is_a_value_error():
    assert issubclass(KernError, ValueError)
    with pytest.raises(ValueError):
        parse_kern(b"**kern\n4c\n*-\n", "bad")


def test_error_names_the_line():
    with pytest.raises(KernError, match="line 4"):
        parse_kern("**kern\t**kern\n4c\t4e\n4d\t4f\n4e\n*-\t*-\n", "bad")


# ---------------------------------------------------------------- scripts
GOOD = krn("""
    !!!COM: Nobody
    !!!OTL: Tiny
    **kern | **kern
    *M4/4 | *M4/4
    *k[f#] | *k[f#]
    4D | 4dd
    =1 | =1
    [2G | 8b 8g
    . | 8qa
    . | 8cc
    . | 4dd
    2G] | 12ee
    . | 12dd
    . | 12cc
    . | 4b
    =2 | =2
    2.GG; | 2.g 2.b;
    == | ==
    *- | *-
""")


def make_corpus(root):
    (root / "srcA" / "sub").mkdir(parents=True)
    (root / "srcA" / ".git").mkdir()
    (root / "srcB").mkdir()
    (root / "srcA" / "sub" / "good.krn").write_text(GOOD)
    (root / "srcA" / "bad.krn").write_text("**kern\t**kern\n4c\n*-\t*-\n")
    (root / "srcA" / ".git" / "hidden.krn").write_text(GOOD)
    (root / "srcA" / "notes.txt").write_text("not kern")
    (root / "srcB" / "other.krn").write_text(GOOD)
    try:
        os.symlink(str(root / "srcA" / "sub" / "good.krn"), str(root / "srcA" / "link.krn"))
    except OSError:
        pass


def run_script(name, *args):
    return subprocess.run([sys.executable, "-I", os.path.join(REPO, "scripts", name), *args],
                          capture_output=True, text=True, cwd=REPO)


def read_tsv(path):
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def test_parse_corpus_script(tmp_path):
    data, out = tmp_path / "raw", tmp_path / "parsed"
    data.mkdir()
    make_corpus(data)
    done = run_script("parse_corpus.py", str(data), str(out))
    assert done.returncode == 0, done.stderr

    rows = read_tsv(str(out / "report.tsv"))
    assert list(rows[0]) == ["source", "path", "piece_id", "status", "error", "n_voices", "notes", "extras", "grace",
                             "bars", "duration_quarters", "fits_lattice_48", "meters", "pickup", "unresolved_ties",
                             "warnings"]
    assert [(r["source"], r["path"], r["status"]) for r in rows] == [
        ("srcA", "bad.krn", "error"), ("srcA", "sub/good.krn", "ok"), ("srcB", "other.krn", "ok")]
    bad, good = rows[0], rows[1]
    assert "fields" in bad["error"] and bad["notes"] == ""
    assert good["piece_id"] == "srcA/sub/good"
    assert (good["n_voices"], good["notes"], good["extras"], good["grace"]) == ("2", "12", "2", "1")
    assert (good["bars"], good["duration_quarters"], good["fits_lattice_48"]) == ("3", "8", "1")
    assert (good["meters"], good["pickup"], good["unresolved_ties"]) == ("4/4", "1", "0")

    assert not (out / "srcA" / "bad.json.gz").exists()
    assert not (out / "srcA" / "link.json.gz").exists()
    assert not (out / "srcA" / ".git").exists()
    score = Score.load(str(out / "srcA" / "sub" / "good.json.gz"))
    score.validate()
    assert score.piece_id == "srcA/sub/good" and score.source == "srcA"
    assert score.meta["source_path"] == "srcA/sub/good.krn"
    assert score.title == "Tiny" and score.key_signatures == [(F(0), 1)]

    # a run on one source keeps the rows of the others
    done = run_script("parse_corpus.py", str(data), str(out), "--sources", "srcB")
    assert done.returncode == 0, done.stderr
    assert [r["source"] for r in read_tsv(str(out / "report.tsv"))] == ["srcA", "srcA", "srcB"]


def test_crosscheck_script_agrees_with_verovio(tmp_path):
    pytest.importorskip("verovio")
    pytest.importorskip("mido")
    data = tmp_path / "raw"
    data.mkdir()
    make_corpus(data)
    table = tmp_path / "check.tsv"
    done = run_script("crosscheck_verovio.py", str(data), "--sources", "srcB", "--out", str(table))
    assert done.returncode == 0, done.stderr
    (row,) = read_tsv(str(table))
    assert (row["source"], row["path"]) == ("srcB", "other.krn")
    assert row["match"] == "yes", row
    assert row["raw_match"] == "no" and row["second_pass"] == "1"      # verovio plays the grace note
    assert (row["ours"], row["verovio"], row["only_ours"], row["only_verovio"]) == ("14", "14", "0", "0")
    assert row["voices_match"] == "yes" and row["dur_differ"] == "0" and row["bars_match"] == "yes"
    assert row["onset_times"] == "yes" and row["category"] == ""
