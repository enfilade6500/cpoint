"""Tests for cpoint.evalmetrics: small scores whose answers are known by construction."""
import csv
import importlib.util
import json
import math
import os
import random
from fractions import Fraction as F

import numpy as np
import pytest

from cpoint import evalmetrics as E
from cpoint import rules, tokens
from cpoint.evalmetrics import (MemorizationIndex, compare_rates, imitation, interval_class, percentile_rank,
                                pool_imitation, shape, shape_summary, summary)
from cpoint.score import make_score

H = F(1, 2)
SCRIPT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts", "evaluate_samples.py")


# --------------------------------------------------------------------------- material
def piece_a(piece_id="A"):
    """Four voices, three bars of 4/4, nine notes in every voice; slices start at every quarter up to 10."""
    return make_score([
        [(72, 1), (74, 1), (76, 2), (77, 1), (76, 1), (74, 2), (72, 1), (71, 1), (72, 2)],
        [(67, 2), (67, 1), (69, 1), (69, 2), (67, 1), (65, 1), (64, 1), (62, 1), (64, 2)],
        [(64, 1), (62, 1), (60, 2), (60, 1), (60, 1), (59, 2), (57, 1), (55, 1), (55, 2)],
        [(48, 1), (47, 1), (45, 2), (41, 1), (43, 1), (43, 2), (45, 1), (43, 1), (36, 2)],
    ], piece_id=piece_id)


def piece_b(piece_id="B"):
    """Four voices, two bars, with eighth notes; shares only very short runs with piece_a."""
    return make_score([
        [(79, H), (77, H), (76, 1), (74, H), (76, H), (77, 1), (79, 1), (81, 1), (79, 2)],
        [(71, 1), (72, 1), (71, 1), (72, 1), (74, 2), (72, 2)],
        [(62, 2), (67, 1), (69, 1), (67, 1), (65, 1), (64, 2)],
        [(55, 1), (52, 1), (50, H), (52, H), (53, 1), (47, 1), (45, 1), (48, 2)],
    ], piece_id=piece_id)


def alien(piece_id="alien"):
    """Dotted rhythms and wide leaps that occur nowhere in piece_a or piece_b."""
    dotted = [F(3, 2), H] * 4
    return make_score([
        [(p, d) for p, d in zip([60, 71, 61, 72, 62, 73, 63, 74], dotted)],
        [(p, d) for p, d in zip([50, 39, 49, 38, 48, 37, 47, 36], dotted)],
    ], piece_id=piece_id)


def random_piece(seed, piece_id, voices=4, quarters=24):
    """A random walk per voice; deterministic for a seed."""
    rnd = random.Random(seed)
    lines = []
    for v in range(voices):
        pitch = 76 - 9 * v
        t = F(0)
        line = []
        while t < quarters:
            dur = min(rnd.choice([H, H, 1, 1, 1, 2]), quarters - t)
            pitch = min(96, max(36, pitch + rnd.choice([-5, -4, -3, -2, -2, -1, -1, 1, 1, 2, 2, 3, 4, 7])))
            line.append((pitch, dur))
            t += dur
        lines.append(line)
    return make_score(lines, piece_id=piece_id)


def naive_longest(query, sequences):
    """Longest common run by brute force: (length, query position, sequence, position)."""
    best = (0, -1, -1, -1)
    for qi in range(len(query)):
        for si, seq in enumerate(sequences):
            for ti in range(len(seq)):
                n = 0
                while qi + n < len(query) and ti + n < len(seq) and query[qi + n] == seq[ti + n]:
                    n += 1
                if n > best[0]:
                    best = (n, qi, si, ti)
    return best


@pytest.fixture(scope="module")
def index():
    return MemorizationIndex([piece_a(), piece_b()])


# --------------------------------------------------------------------------- memorization
def test_sequences_are_what_the_document_says():
    s = make_score([[(72, 1), (74, H), (None, H), (71, 2)], [(60, 2), (None, 1), (55, 1)]])
    assert E.melodic_sequence(s, 0) == [(2, 1, 1), (-3, 1, 1)]            # the rest is part of the inter-onset time
    assert E.melodic_sequence(s, 1) == [(-5, 3, 1)]
    seq = E.slice_sequence(s)
    assert [x[2:] for x in seq] == [(1, 1), (1, 2), (1, 2), (1, 1), (1, 1)]
    assert seq[0] == ("start", ((0, True), (-12, True)), 1, 1)
    assert seq[1] == (2, ((0, True), (-14, False)), 1, 2)                 # the top voice moved up 2, the bass holds
    assert seq[2] == (-14, (None, (0, False)), 1, 2)                      # the anchor passes to the bass
    assert seq[3] == (11, ((0, True), None), 1, 1)
    assert seq[4] == (0, ((0, False), (-16, True)), 1, 1)
    silent = make_score([[(None, 1), (60, 1), (None, 2)], [(None, 4)]])
    assert [x[0] for x in E.slice_sequence(silent)] == [None, "start", None]


def test_exact_copy_gives_a_run_of_the_full_length(index):
    copy = piece_a("sample")
    m = index.melodic(copy)
    assert (m.length, m.available, m.notes) == (8, 8, 9)
    assert m.fraction == 1.0
    assert (m.piece_id, m.sample_voice, m.ref_voice) == ("A", 0, 0)
    assert (m.sample_time, m.ref_time, m.ref_bar, m.quarters) == (0, 0, 1, 10)
    p = index.polyphonic(copy)
    n_slices = len(copy.slices())
    assert n_slices == 11
    assert (p.length, p.available) == (n_slices, n_slices)
    assert (p.piece_id, p.sample_time, p.ref_time, p.ref_bar, p.quarters) == ("A", 0, 0, 1, 12)
    assert p.where() == "A bar 1" and m.where() == "A voice 0 bar 1"


@pytest.mark.parametrize("shift", [-7, 1, 5, 12])
def test_transposed_copy_gives_a_run_of_the_full_length(index, shift):
    copy = piece_a("sample").transpose(shift)
    m, p = index.melodic(copy), index.polyphonic(copy)
    assert (m.length, m.available, m.piece_id) == (8, 8, "A")
    assert (p.length, p.available, p.piece_id) == (11, 11, "A")


def test_every_metric_is_transposition_invariant(index):
    s = random_piece(3, "r")
    t = s.transpose(-4)
    assert index.melodic(s) == index.melodic(t)
    assert index.polyphonic(s) == index.polyphonic(t)
    assert imitation(s) == imitation(t)
    assert shape(s) == shape(t)
    ref = [rules.profile(piece_a())]
    assert repr(compare_rates([rules.profile(s)], ref)) == repr(compare_rates([rules.profile(t)], ref))   # nan-safe


def test_unrelated_piece_gives_a_short_run(index):
    m, p = index.melodic(alien()), index.polyphonic(alien())
    assert (m.length, m.piece_id, m.sample_voice, m.where()) == (0, "", None, "")
    assert m.available == 7 and m.notes == 0 and m.fraction == 0.0
    assert (p.length, p.piece_id) == (0, "")
    # random material in the same style shares a few notes at most
    big = MemorizationIndex([random_piece(i, "t%d" % i) for i in range(8)])
    other = random_piece(99, "other")
    assert 1 <= big.melodic(other).length <= 5
    assert big.polyphonic(other).length <= 1


def test_runs_shorter_than_the_seed_are_found_exactly(index):
    # the first three notes of piece_a's top voice (two intervals), then foreign material
    s = make_score([[(80, 1), (82, 1), (84, 2), (73, F(3, 2)), (62, H), (73, F(3, 2)), (62, H)]])
    m = index.melodic(s)
    assert (m.length, m.notes, m.piece_id, m.ref_voice, m.ref_time, m.sample_time) == (2, 3, "A", 0, 0, 0)
    # only "up a tone after a quarter" is shared
    one = make_score([[(80, 1), (82, F(3, 2)), (70, H), (81, F(3, 2)), (70, H)]])
    assert index.melodic(one).length == 1


def test_copy_of_one_voice_is_melodic_but_not_polyphonic(index):
    a = piece_a()
    soprano = [(n.pitch + 3, n.duration) for n in a.voices[0].notes]
    bass = [(n.pitch + 3, n.duration) for n in a.voices[3].notes]
    filler = [(57, 3), (58, 3), (57, 3), (55, 3)]
    s = make_score([soprano, filler, [(p - 12, d) for p, d in filler], [(p - 24, d) for p, d in filler]])
    m = index.melodic(s)
    assert (m.length, m.available, m.piece_id, m.sample_voice, m.ref_voice) == (8, 8, "A", 0, 0)
    assert index.polyphonic(s).length == 0
    # the bass line of the training piece in another voice of the sample is found as well
    s2 = make_score([filler, bass, [(p - 24, d) for p, d in filler]])
    m2 = index.melodic(s2)
    assert (m2.length, m2.sample_voice, m2.ref_voice) == (8, 1, 3)
    assert index.polyphonic(s2).length == 0


def test_a_copied_passage_is_located(index):
    a = piece_a()
    lines = []
    for vi, voice in enumerate(a.voices):
        tail = [(n.pitch + 2, n.duration) for n in voice.notes if n.onset >= 4]      # bars 2 and 3, a tone higher
        lines.append([(72 - 12 * vi, F(3, 2)), (79 - 12 * vi, F(5, 2))] + tail)
    s = make_score(lines, piece_id="sample")
    p = index.polyphonic(s)
    # seven slices were copied; the first is entered by a different anchor move, so six match
    assert (p.length, p.piece_id) == (6, "A")
    assert (p.sample_time, p.ref_time, p.ref_bar, p.sample_bar, p.quarters) == (5, 5, 2, 2, 7)
    m = index.melodic(s)
    assert m.length == 5 and m.piece_id == "A" and m.ref_time == 4 and m.ref_bar == 2 and m.sample_time == 4


def test_polyphonic_match_needs_the_same_vertical_intervals_voices_and_rhythm(index):
    a = piece_a()
    lines = [[(n.pitch, n.duration) for n in v.notes] for v in a.voices]
    spread = make_score([lines[0], lines[1], lines[2], [(p - 12, d) for p, d in lines[3]]])      # bass an octave lower
    assert index.melodic(spread).length == 8
    assert index.polyphonic(spread).length == 0
    three = make_score(lines[:3])
    assert index.polyphonic(three).length == 0
    slow = make_score([[(p, 2 * d) for p, d in line] for line in lines])                          # augmentation
    assert index.melodic(slow).length == 1                  # one pair (a tone up after a half note) is shared
    assert index.polyphonic(slow).length == 1               # its slice at 8 happens to equal the last slice of A
    restruck = make_score([lines[0], [(67, 1), (67, 1)] + lines[1][1:], lines[2], lines[3]])       # a tie broken
    assert index.polyphonic(restruck).length == 9


def test_start_limits_the_search_to_the_generated_part(index):
    copy = piece_a("sample")
    p = index.polyphonic(copy, start=F(4))
    assert (p.length, p.available, p.sample_time, p.ref_time) == (7, 7, 4, 4)
    m = index.melodic(copy, start=F(4))
    # six notes begin at or after 4; the pair that leads into the first of them counts too
    assert (m.length, m.available, m.sample_time) == (6, 6, 2)
    assert index.melodic(copy, start=F(12)).length == 0
    assert index.polyphonic(copy, start=F(12)).available == 0
    assert index.melodic(copy, start=F(0)) == index.melodic(copy)


def test_exclude_leaves_a_piece_out(index):
    copy = piece_a("sample")
    m = index.melodic(copy, exclude=["A"])
    p = index.polyphonic(copy, exclude="A")
    assert m.length < 4 and m.piece_id in ("B", "")
    assert p.length <= 1 and p.piece_id in ("B", "")
    assert index.melodic(copy, exclude=["B"]).length == 8
    twins = MemorizationIndex([piece_a("A1"), piece_a("A2")])
    assert twins.polyphonic(copy).piece_id == "A1"
    assert twins.polyphonic(copy, exclude=["A1"]).piece_id == "A2"


def test_index_can_grow_and_empty_inputs_are_harmless():
    idx = MemorizationIndex()
    assert len(idx) == 0
    assert idx.melodic(piece_a()).length == 0 and idx.polyphonic(piece_a()).length == 0
    idx.add(piece_b())
    assert idx.melodic(piece_a()).length < 4
    idx.add(piece_a())
    assert len(idx) == 2 and idx.piece_ids == ["B", "A"]
    assert idx.melodic(piece_a()).length == 8 and idx.polyphonic(piece_a()).length == 11
    one_note = make_score([[(60, 4)], [(None, 4)]])
    assert idx.melodic(one_note).length == 0 and idx.melodic(one_note).available == 0


@pytest.mark.parametrize("seed_len,chunk", [(1, None), (2, None), (4, None), (7, None), (1, 3), (3, 5)])
def test_seed_and_extend_agrees_with_brute_force(seed_len, chunk, monkeypatch):
    if chunk is not None:                                    # force the candidate pairs through many small batches
        monkeypatch.setattr(E._SeqIndex, "_CHUNK", chunk)
    rnd = random.Random(seed_len)
    for trial in range(60):
        alphabet = rnd.choice([2, 3, 5, 30])
        seqs = [[rnd.randrange(alphabet) for _ in range(rnd.randrange(0, 40))] for _ in range(rnd.randrange(1, 6))]
        idx = E._SeqIndex(seed_len)
        for owner, seq in enumerate(seqs):
            idx.add(seq, owner)
        query = [rnd.randrange(alphabet + 1) for _ in range(rnd.randrange(0, 30))]
        if trial % 3 == 0 and seqs[0]:                       # plant a long run
            cut = rnd.randrange(len(seqs[0]))
            query = query[:5] + seqs[0][cut:cut + 20] + query[5:]
        length, qpos, s, tpos = idx.longest(query)
        want = naive_longest(query, seqs)
        assert length == want[0]
        if length:
            assert query[qpos:qpos + length] == seqs[s][tpos:tpos + length]
            assert qpos == want[1]                           # of equal runs the earliest in the query
        # leaving out the pieces of the first sequence
        excluded = [owner == 0 for owner in range(len(seqs))]
        length2, qpos2, s2, tpos2 = idx.longest(query, np.asarray(excluded))
        want2 = naive_longest(query, [[] if i == 0 else seq for i, seq in enumerate(seqs)])
        assert length2 == want2[0]
        if length2:
            assert s2 != 0 and query[qpos2:qpos2 + length2] == seqs[s2][tpos2:tpos2 + length2]


def test_percentile_rank_and_summary():
    ref = [2, 4, 4, 6, 10]
    assert percentile_rank(1, ref) == 0
    assert percentile_rank(11, ref) == 100
    assert percentile_rank(4, ref) == pytest.approx(100 * (1 + 1) / 5)
    assert percentile_rank(6, ref) == pytest.approx(100 * 3.5 / 5)
    assert math.isnan(percentile_rank(3, []))
    s = summary([F(1), 2, 3, 10])
    assert (s["n"], s["min"], s["median"], s["max"], s["mean"]) == (4, 1.0, 2.5, 10.0, 4.0)
    assert s["p90"] == pytest.approx(7.9)
    assert summary([])["n"] == 0 and math.isnan(summary([])["median"])


# --------------------------------------------------------------------------- imitation
SUBJECT = [(60, H), (62, H), (64, 1), (60, H), (67, 1), (65, H), (64, H), (62, 1), (65, H), (64, H),
           (60, 1), (62, H), (59, H), (60, 1), (67, H), (64, H), (65, 1), (62, 2)]

C_MAJOR = [0, 2, 4, 5, 7, 9, 11]


def diatonic(line, steps):
    """The line moved by a number of scale steps in C major."""
    out = []
    for pitch, dur in line:
        octave, pc = divmod(pitch, 12)
        degree = C_MAJOR.index(pc) + steps
        out.append((12 * (octave + degree // 7) + C_MAJOR[degree % 7], dur))
    return out


def canon(delay, shift=-12, comes=None):
    comes = [(p + shift, d) for p, d in SUBJECT] if comes is None else comes
    return make_score([SUBJECT + [(None, delay)], [(None, delay)] + comes])


def test_strict_canon_is_almost_all_imitation():
    for shift in (-12, -7, -5, 0):
        r = imitation(canon(2, shift))
        assert r.notes == 2 * len(SUBJECT)
        assert r.share == 1.0 and r.share_exact == 1.0
        assert r.figures_imitated == r.figures > 0
        assert dict(r.transpositions) == {shift % 12: r.figures // 2}       # counted at the later statement
        first, second = r.entries
        assert (first.voice, first.kind, first.time) == (0, "first", 0)
        assert (second.voice, second.kind, second.model, second.interval, second.delay) == (1, "real", 0, shift, 2)
        assert (r.entries_possible, r.entries_staggered, r.entries_imitative) == (1, 1, 1)


def test_diatonic_answer_counts_but_not_as_exact():
    r = imitation(canon(3, comes=diatonic(SUBJECT, -2)))             # a third lower within the key
    assert r.share == 1.0
    assert r.share_exact < 0.5
    assert r.entries[1].kind == "tonal" and r.entries[1].interval == -3


def test_block_chords_are_not_imitation():
    # parallel thirds in the upper voices, every voice in the same rhythm
    top = [72, 74, 76, 72, 79, 77, 76, 74, 77, 76, 72, 74]
    lines = [[(p, 1) for p in top], [(p - 4, 1) for p in top],
             [(p, 1) for p in [60, 60, 59, 60, 62, 62, 60, 59, 57, 60, 57, 55]],
             [(p, 1) for p in [48, 53, 55, 45, 43, 50, 52, 55, 53, 48, 53, 43]]]
    r = imitation(make_score(lines))
    assert r.notes == 48 and r.figures > 0
    assert r.imitated == 0 and r.share == 0.0 and r.figures_imitated == 0
    assert [e.kind for e in r.entries] == ["first"] * 4
    assert (r.entries_possible, r.entries_staggered, r.entries_imitative) == (3, 0, 0)
    chorale = imitation(piece_a())
    assert chorale.share == 0.0 and chorale.entries_imitative == 0


def test_scales_repeated_notes_and_trills_are_not_figures():
    scale = [(60 + s, H) for s in (0, 2, 4, 5, 7, 9, 11, 12, 14, 16, 17, 19)]
    held = imitation(make_score([scale, [(48, 6)]]))
    assert held.figures == 0 and held.share == 0.0                        # a scale against a held note
    answered = imitation(make_score([scale + [(None, 4)], [(None, 4)] + [(p - 12, d) for p, d in scale]]))
    assert answered.figures == 0 and answered.share == 0.0                # a scale answered by a scale
    down = [(p, d) for p, d in reversed(scale)]
    assert imitation(make_score([down + [(None, 2)], [(None, 2)] + down])).share == 0.0
    repeated = [(67, H)] * 12
    assert imitation(make_score([repeated + [(None, 1)], [(None, 1)] + [(55, H)] * 12])).share == 0.0
    trill = [(72, H), (74, H)] * 6
    assert imitation(make_score([trill + [(None, 1)], [(None, 1)] + trill])).share == 0.0
    # a scale in an uneven rhythm is a figure, and so is a stepwise line that turns
    dotted = [(60 + s, d) for s, d in zip((0, 2, 4, 5, 7, 9, 11, 12), [F(3, 2), H] * 4)]
    assert imitation(make_score([dotted + [(None, 2)], [(None, 2)] + dotted])).share == 1.0
    turning = [(60 + s, H) for s in (0, 2, 4, 5, 4, 2, 4, 5, 7, 5)]
    r = imitation(make_score([turning + [(None, 2)], [(None, 2)] + turning]))
    assert r.figures == 10 and r.share == 1.0


def test_imitation_needs_another_voice_another_time_and_the_window():
    twice = SUBJECT + [(p + 2, d) for p, d in SUBJECT]                    # a sequence inside one voice
    alone = imitation(make_score([twice, [(48, 4)] * 7]))
    assert alone.figures > 0 and alone.share == 0.0
    together = imitation(make_score([SUBJECT, [(p - 9, d) for p, d in SUBJECT]]))      # parallel sixths
    assert together.share == 0.0 and together.entries_imitative == 0
    far = canon(20)
    assert imitation(far).share == 0.0                                    # 20 quarters apart, window 16
    assert imitation(far, window=20).share == 1.0
    assert imitation(far).entries[1].kind == "real"                       # the entry is still recognised
    assert imitation(canon(16)).share == 1.0


def test_same_voice_and_other_rhythm_do_not_count():
    head = SUBJECT[:6]                                                    # one figure of five intervals, 4 quarters
    # twice in the top voice, eight quarters apart; the other voice has it 40 quarters later, outside the window
    top = head + [(None, 4)] + head + [(None, 44)]
    low = [(None, 40)] + [(p - 12, d) for p, d in head] + [(36, 16)]
    r = imitation(make_score([top, low]))
    assert r.figures > 3 and r.figures_imitated == 0 and r.share == 0.0     # figures may span the rest
    assert imitation(make_score([top, low]), window=40).figures_imitated == 3
    # the same pitches in another rhythm are another figure
    even = [(p - 12, 1) for p, d in SUBJECT]
    r = imitation(make_score([SUBJECT + [(None, 4)], [(None, 2)] + even]))
    assert r.share == 0.0 and r.entries[1].kind == "free"
    double = [(p - 12, 2 * d) for p, d in SUBJECT]                        # augmentation is not found either
    assert imitation(make_score([SUBJECT + [(None, 40)], [(None, 2)] + double])).share == 0.0


def test_share_counts_notes_in_figures_only():
    # the second voice imitates the first six notes of the subject, then goes its own way in long notes
    head = [(p - 12, d) for p, d in SUBJECT[:6]]
    r = imitation(make_score([SUBJECT + [(None, 2)], [(None, 2)] + head + [(41, 3), (36, 3), (43, 3)]]))
    assert r.figures_imitated == 2 and r.imitated == 12
    assert r.notes == len(SUBJECT) + 9 and r.share == pytest.approx(12 / 27)


def test_interval_class():
    assert [interval_class(d) for d in range(13)] == [0, 1, 1, 2, 2, 3, 4, 5, 6, 6, 7, 7, 8]
    assert interval_class(-3) == -2 and interval_class(-12) == -8 and interval_class(14) == 9
    assert interval_class(1) == interval_class(2) and interval_class(6) not in (interval_class(5), interval_class(7))


def test_entries_of_a_three_voice_exposition():
    subject = [(67, 1), (72, H), (71, H), (72, 1), (74, 1), (76, 2)]            # opens with a rising fourth
    answer = [(72, 1), (79, H), (77, H), (79, 1), (81, 1), (83, 2)]             # tonal answer: a rising fifth
    free = [(60, 3), (55, 3)]
    s = make_score([
        [(None, 6)] + answer + [(84, 6)],
        subject + [(77, 6), (76, 6)],
        [(None, 12)] + [(p - 12, d) for p, d in subject],
        [(None, 14)] + free,
    ])
    r = imitation(s)
    kinds = {e.voice: (e.kind, e.model, e.interval, e.delay) for e in r.entries}
    assert kinds == {1: ("first", None, None, None), 0: ("tonal", 1, 5, 6), 2: ("real", 1, -12, 12),
                     3: ("free", None, None, None)}
    assert [e.voice for e in r.entries] == [1, 0, 2, 3]                         # in order of entry
    assert (r.entries_possible, r.entries_staggered, r.entries_imitative) == (3, 3, 2)
    pooled = pool_imitation([r, imitation(piece_a())])
    assert (pooled["entries_possible"], pooled["entries_imitative"], pooled["entries_real"],
            pooled["entries_tonal"], pooled["entries_staggered"]) == (6, 2, 1, 1, 3)
    assert pooled["entry_share"] == pytest.approx(2 / 6)
    assert dict(pooled["entry_intervals"]) == {5: 1, 0: 1}


def test_entry_kinds_at_the_limits():
    subject = [(67, 1), (72, H), (71, H), (72, 1), (74, 1), (76, 2)]            # +5 -1 +1 +2 (+2)
    tail = [(60, 4)]

    def entry(intervals, start=60, rhythm=(1, H, H, 1, 1, 2)):
        line, pitch = [(start, rhythm[0])], start
        for d, dur in zip(intervals, rhythm[1:]):
            pitch += d
            line.append((pitch, dur))
        s = make_score([subject + tail + [(None, 4)], [(None, 4)] + line + tail])
        return imitation(s).entries[1]

    assert entry([5, -1, 1, 2, 2]).kind == "real"
    assert entry([5, -1, 1, 2, -7]).kind == "real"                               # only the first four intervals count
    assert entry([7, -1, 1, 2, 2]).kind == "tonal"                               # a fourth answered by a fifth
    assert entry([7, -2, 2, 4, 2]).kind == "tonal"                               # every interval within two semitones
    assert entry([8, -1, 1, 2, 2]).kind == "free"                                # three semitones off
    assert entry([5, 1, 1, 2, 2]).kind == "free"                                 # one direction changed
    assert entry([-5, 1, -1, -2, -2]).kind == "free"                             # inversion
    assert entry([5, -1, 0, 2, 2]).kind == "free"                                # a step replaced by a repetition
    assert entry([5, -1, 1, 2, 2], rhythm=(1, H, H, 2, 1, 1)).kind == "free"     # another rhythm
    assert entry([5, -1, 1, 2, 2], rhythm=(2, H, H, 1, 1, 2)).kind == "free"     # the first note longer
    assert entry([5, -1, 1], rhythm=(1, H, H, 1)).kind == "free"                 # too few notes to compare
    e = entry([5, -1, 1, 2, 2], start=48)
    assert (e.kind, e.interval, e.model, e.delay) == ("real", -19, 0, 4)


def test_pool_imitation_sums_counts():
    a, b = imitation(canon(2)), imitation(piece_a())
    pooled = pool_imitation([a, b])
    assert pooled["pieces"] == 2 and pooled["notes"] == a.notes + b.notes
    assert pooled["share"] == pytest.approx(a.imitated / (a.notes + b.notes))
    assert pooled["median_share"] == pytest.approx(0.5)
    empty = pool_imitation([])
    assert empty["pieces"] == 0 and math.isnan(empty["share"]) and math.isnan(empty["entry_share"])
    silent = imitation(make_score([[(None, 4)], [(None, 4)]]))
    assert silent.notes == 0 and math.isnan(silent.share) and silent.entries == ()


# --------------------------------------------------------------------------- rule rates
def row(rows, name):
    return next(r for r in rows if r.name == name)


def test_rate_comparison_pools_counts():
    samples = [{"parallel_fifths": 1.0, "voice_pair_motions": 100.0},
               {"parallel_fifths": 3.0, "voice_pair_motions": 300.0}, {}]
    reference = [{"parallel_fifths": 2.0, "voice_pair_motions": 1000.0},
                 {"parallel_fifths": 0.0, "voice_pair_motions": 3000.0}]
    r = row(compare_rates(samples, reference), "parallel_fifths_per_motion")
    assert (r.numerator, r.denominator, r.kind, r.headline) == ("parallel_fifths", "voice_pair_motions",
                                                                 "proportion", True)
    assert (r.sample_num, r.sample_den, r.ref_num, r.ref_den) == (4, 400, 2, 4000)
    assert r.sample_rate == pytest.approx(0.01) and r.ref_rate == pytest.approx(0.0005)
    assert r.ratio == pytest.approx(20)
    assert r.sample_low <= r.sample_rate <= r.sample_high and r.ref_low <= r.ref_rate <= r.ref_high


def test_rate_comparison_agrees_with_rules_rates():
    group_a = [random_piece(i, "a%d" % i) for i in range(6)]
    group_b = [random_piece(50 + i, "b%d" % i, voices=3) for i in range(7)]
    pa, pb = [rules.profile(s) for s in group_a], [rules.profile(s) for s in group_b]
    rows = compare_rates(pa, pb)
    ra, rb = rules.rates(pa), rules.rates(pb)
    for r in rows:
        for got, want in ((r.sample_rate, ra[r.name]), (r.ref_rate, rb[r.name])):
            assert (math.isnan(got) and math.isnan(want)) or got == pytest.approx(want)
        pooled = rules.pool(pa)
        assert r.sample_num == pytest.approx(pooled[r.numerator])
        assert r.sample_den == pytest.approx(pooled[r.denominator])
    names = [r.name for r in rows]
    assert tuple(names[:len(E.HEADLINE_RATES)]) == E.HEADLINE_RATES
    assert all(r.headline == (r.name in E.HEADLINE_RATES) for r in rows)
    assert set(names) == set(rules.RATES) - E.NOT_FOR_GENERATED
    assert len(names) == len(set(names))
    assert set(E.HEADLINE_RATES) <= set(rules.RATES) and E.NOT_FOR_GENERATED <= set(rules.RATES)
    only = compare_rates(pa, pb, names=["leap_recovery_rate"])
    assert [r.name for r in only] == ["leap_recovery_rate"]
    with pytest.raises(ValueError):
        compare_rates(pa, pb, names=["no_such_rate"])


def one_rate(sample_counts, ref_counts, name="parallel_fifths_per_motion"):
    num, den = rules.RATES[name]
    return row(compare_rates([{num: float(k), den: float(n)} for k, n in sample_counts],
                             [{num: float(k), den: float(n)} for k, n in ref_counts]), name)


def test_small_counts_are_not_over_read():
    ref = [(1, 10000)] * 20                                    # 20 in 200000
    assert one_rate([(2, 400)], ref).flag == ""                # fifty times the rate, but two events
    assert one_rate([(3, 400)], ref).flag == ""
    assert one_rate([(2, 400)], ref).ratio == pytest.approx(50)
    assert one_rate([(40, 8000)], ref).flag == "++"            # the same rate with forty events
    # three or four events are too few even where the intervals are apart; five are enough
    three = one_rate([(3, 100)], ref)
    assert three.sample_low > three.ref_high and three.flag == ""
    assert one_rate([(4, 100)], ref).flag == ""
    assert one_rate([(5, 100)], ref).flag == "++"
    assert one_rate([(0, 3000)], [(4, 8)]).flag == ""          # the same for the reference behind a "lower"
    assert one_rate([(0, 3000)], [(5, 10)]).flag == "--"
    assert one_rate([(0, 300)], [(100, 10000)] * 20).flag == ""           # three expected, none seen
    assert one_rate([(0, 300)], [(5000, 10000)] * 20).flag == "--"
    assert one_rate([(0, 0)], ref).flag == "?"
    assert one_rate([(0, 0)], [(0, 50)]).flag == "?" and one_rate([(2, 9)], [(0, 0)]).flag == "?"
    assert math.isnan(one_rate([(0, 0)], ref).ratio)
    assert one_rate([(5, 100)], [(0, 100000)]).ratio == math.inf


def test_marks_follow_the_intervals():
    ref = [(350, 1000)] * 30
    same = one_rate([(36, 100)] * 10, ref, "melodic_steps_share")
    assert same.flag == "" and same.sample_low < same.ref_rate < same.sample_high
    higher = one_rate([(45, 100)] * 30, ref, "melodic_steps_share")
    assert higher.flag == "+" and higher.sample_low > higher.ref_high
    much_higher = one_rate([(80, 100)] * 30, ref, "melodic_steps_share")
    assert much_higher.flag == "++" and much_higher.sample_low >= 1.5 * much_higher.ref_high
    lower = one_rate([(27, 100)] * 30, ref, "melodic_steps_share")
    assert lower.flag == "-"
    much_lower = one_rate([(10, 100)] * 30, ref, "melodic_steps_share")
    assert much_lower.flag == "--"


def test_clustering_widens_the_interval():
    ref = [(350, 1000)] * 30
    even = one_rate([(50, 100)] * 10, ref, "melodic_steps_share")
    lumpy = one_rate([(100, 100)] * 5 + [(0, 100)] * 5, ref, "melodic_steps_share")      # same pooled rate
    assert even.sample_rate == lumpy.sample_rate == 0.5
    assert even.deff == 1.0 and even.flag == "+"
    assert lumpy.deff > 50 and lumpy.flag == ""
    assert lumpy.sample_high - lumpy.sample_low > 3 * (even.sample_high - even.sample_low)


def test_rates_that_are_not_proportions_need_enough_pieces():
    name = "mean_voice_range"
    ref = [(52 + i % 3, 4) for i in range(40)]                 # about 13 semitones per voice
    few = one_rate([(80, 4), (84, 4)], ref, name)
    assert few.kind == "ratio" and few.flag == "?" and few.ratio == pytest.approx(20.5 / 13.25, rel=0.01)
    enough = one_rate([(80, 4), (84, 4), (76, 4), (88, 4), (82, 4), (78, 4)], ref, name)
    assert enough.flag == "+" and enough.deff == 1.0
    assert enough.sample_low < enough.sample_rate < enough.sample_high
    wide = one_rate([(120, 4), (124, 4), (116, 4), (128, 4), (122, 4), (118, 4)], ref, name)
    assert wide.flag == "++"
    narrow = one_rate([(20, 4), (24, 4), (16, 4), (28, 4), (22, 4), (18, 4)], ref, name)
    assert narrow.flag == "--"
    close = one_rate([(52, 4), (56, 4), (50, 4), (54, 4), (53, 4), (55, 4)], ref, name)
    assert close.flag == ""
    assert row(compare_rates([], []), name).flag == "?"


def test_interval_helpers():
    assert E._t_quantile(2.5758, 5) == pytest.approx(4.032, abs=0.03)        # Student t, 99 % two-sided
    assert E._t_quantile(2.5758, 9) == pytest.approx(3.250, abs=0.005)
    assert E._t_quantile(2.5758, 30) == pytest.approx(2.750, abs=0.002)
    low, high = E._proportion_interval(0, 100)
    assert low == 0.0 and high == pytest.approx(8 / 106.6, rel=0.01)          # exact upper limit: 0.052
    assert E._proportion_interval(3, 1000)[0] == 0.0
    assert E._proportion_interval(4, 1000)[0] > 0.0
    low, high = E._proportion_interval(500, 1000)
    assert low == pytest.approx(0.5 - 2.576 * 0.0158, abs=0.002) and high == pytest.approx(1 - low)
    assert all(math.isnan(x) for x in E._proportion_interval(0, 0))


# --------------------------------------------------------------------------- shape
def test_shape_of_one_piece():
    s = make_score([[(72, 1), (79, 1), (None, 2), (70, 4)], [(None, 1), (60, 1), (None, 6)], [(None, 8)]])
    sh = shape(s)
    assert (sh["voices"], sh["bars"], sh["quarters"]) == (3, 2, 8)
    assert sh["notes"] == [3, 1, 0] and sh["ranges"] == [9, 0, None]
    assert sh["sounding"] == [2, 5, 1, 0]
    assert sum(sh["sounding"]) == s.duration


def test_shape_summary_pools_groups():
    a = shape(make_score([[(72, 1), (79, 1), (None, 2), (70, 4)], [(None, 1), (60, 1), (None, 6)], [(None, 8)]]))
    b = shape(make_score([[(60, 2), (65, 2)], [(48, 4)]]))
    sm = shape_summary([a, b])
    assert sm["pieces"] == 2 and dict(sm["voices"]) == {3: 1, 2: 1}
    assert sm["bars"]["median"] == 1.5 and sm["quarters"]["max"] == 8.0 and sm["quarters"]["min"] == 4.0
    assert [s["n"] for s in sm["notes_per_voice"]] == [2, 2, 1]
    assert sm["notes_per_voice"][0]["median"] == 2.5
    assert [s["n"] for s in sm["range_per_voice"]] == [2, 2, 0]
    assert sm["range_per_voice"][0]["max"] == 9.0
    assert sm["sounding_share"] == pytest.approx([2 / 12, 5 / 12, 5 / 12, 0])
    empty = shape_summary([])
    assert empty["pieces"] == 0 and empty["notes_per_voice"] == [] and empty["bars"]["n"] == 0
    assert len(empty["sounding_share"]) == 1 and math.isnan(empty["sounding_share"][0])


# --------------------------------------------------------------------------- token helpers
def test_prefix_boundary_and_eos():
    s = make_score([[(72, 1), (74, 1), (76, 2), (77, 4)], [(60, 2), (62, 2), (64, 4)]], pickup=0)
    ids = tokens.encode(s)
    assert E.ends_with_eos(ids) and E.ends_with_eos(ids + [tokens.PAD, tokens.PAD])
    assert not E.ends_with_eos(ids[:-1]) and not E.ends_with_eos([])
    assert E.prefix_boundary(ids, 1) == (0, 0)                    # BOS alone: everything was generated
    assert E.prefix_boundary(ids, 0) == (0, 0)
    assert E.prefix_boundary(ids, len(ids)) == (4, None)          # columns at 0, 1, 2 and 4
    ends = [i for i, t in enumerate(ids) if tokens.is_voice_token(t)][1::2]      # last voice token of each column
    assert len(ends) == 4
    assert E.prefix_boundary(ids, ends[0] + 1) == (1, 1)
    assert E.prefix_boundary(ids, ends[1] + 1) == (2, 2)
    assert E.prefix_boundary(ids, ends[1]) == (1, 1)              # a column cut in the middle counts as generated
    assert E.prefix_boundary(ids, ends[2] + 1) == (3, 4)
    upbeat = make_score([[(67, 1), (72, 4)], [(None, 1), (48, 4)]], pickup=1)
    assert E.prefix_boundary(tokens.encode(upbeat), 1) == (0, 0)
    with pytest.raises(ValueError):
        E.prefix_boundary([tokens.BOS, tokens.BAR], 1)


def test_prefix_is_excluded_from_memorization(index):
    ids = tokens.encode(piece_a("sample"))
    ends = [i for i, t in enumerate(ids) if tokens.is_voice_token(t)][3::4]
    columns, start = E.prefix_boundary(ids, ends[3] + 1)          # the columns at 0, 1, 2, 3 were given
    assert (columns, start) == (4, 4)
    decoded = tokens.decode(ids)
    assert index.polyphonic(decoded).length == 11
    assert index.polyphonic(decoded, start=start).length == 7
    assert index.melodic(decoded, start=start).length == 6


# --------------------------------------------------------------------------- the script, end to end
def load_script():
    spec = importlib.util.spec_from_file_location("evaluate_samples", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_dataset(tmp_path, splits, missing=()):
    """A parsed tree and a dataset directory with one random piece per entry of ``splits``."""
    parsed = tmp_path / "parsed"
    dataset = tmp_path / "dataset"
    (parsed / "src" / "sub").mkdir(parents=True)
    dataset.mkdir()
    pieces = {}
    with open(dataset / "pieces.tsv", "w", encoding="utf-8") as fh:
        fh.write("piece_id\tsource\tvoices\tsplit\tunit\ttokens\ttranspositions\tleft_out\n")
        for i, split in enumerate(splits):
            pid = "src/sub/p%02d" % i
            fh.write("%s\tsrc\t4\t%s\t%s\t0\t1\t%s\n" % (pid, split, pid, "" if split else "duplicate"))
            if i in missing:
                continue
            score = random_piece(i, pid)
            pieces[pid] = score
            score.save(str(parsed / (pid + ".json.gz")))
    return parsed, dataset, pieces


def test_script_end_to_end(tmp_path):
    script = load_script()
    # the last training piece has no file
    parsed, dataset, pieces = make_dataset(tmp_path, ["train"] * 6 + ["val", "test", "", "train"], missing=(9,))
    copied = pieces["src/sub/p02"]
    copy_ids = tokens.encode(copied.transpose(3))
    own_ids = tokens.encode(random_piece(77, "own"), add_eos=False)
    given = [i for i, t in enumerate(copy_ids) if tokens.is_voice_token(t)][3::4][5] + 1      # six columns
    samples = tmp_path / "samples.jsonl"
    with open(samples, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"index": 0, "prefix": [tokens.BOS], "ids": copy_ids}) + "\n")
        fh.write(json.dumps({"index": 1, "prefix": [tokens.BOS], "ids": own_ids}) + "\n")
        fh.write(json.dumps({"index": 2, "prefix": copy_ids[:given], "ids": copy_ids}) + "\n")
        fh.write(json.dumps({"index": 3, "prefix": [tokens.BOS], "ids": [tokens.BOS, tokens.EOS, 9]}) + "\n")
        fh.write("this is not JSON\n")
        fh.write("\n")
        fh.write(json.dumps({"index": 5, "tokens": [1, 2]}) + "\n")
        fh.write(json.dumps({"index": 6, "ids": [tokens.BOS, tokens.nv_token(2), tokens.BAR, tokens.tsn_token(4),
                                                  tokens.tsd_token(4)]}) + "\n")
    report = tmp_path / "report.md"
    tsv = tmp_path / "per_sample.tsv"
    code = script.main(["--samples", str(samples), "--dataset", str(dataset), "--parsed", str(parsed),
                        "--out", str(report), "--tsv", str(tsv), "--retries", "1", "--wait", "0"])
    assert code == 0
    text = report.read_text(encoding="utf-8")
    assert "7 records, 4 decoded and evaluated, 3 not" in text
    assert "6 pieces marked `train`" in text and "2 pieces marked `val` or `test`" in text
    assert "listed pieces that could not be loaded: 1" in text and "src/sub/p09" in text
    assert "longer run with a training piece than any held-out piece does: 2 of 4 (#0, #2)." in text
    assert "| ended with `EOS` | 2 of 4 evaluated samples |" in text
    assert "Samples whose prefix holds music (at least one complete column): 1 of 4" in text
    assert "## 6. Samples not evaluated" in text and "not JSON" in text and "no list of integer token ids" in text
    assert "## 5. Chords and texture" in text and "moves of the lowest voice" in text
    with open(tsv, encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    assert [r["sample"] for r in rows] == ["#0", "#1", "#2", "#3", "line 5", "#5", "#6"]
    assert [r["status"] for r in rows] == ["ok", "ok", "ok", "undecodable", "undecodable", "undecodable", "ok"]
    n_slices = len(copied.slices())
    assert rows[0]["poly_run"] == str(n_slices) and rows[0]["poly_piece"] == "src/sub/p02"
    assert rows[0]["poly_above_heldout_max"] == "1" and rows[0]["mel_above_heldout_max"] == "1"
    assert rows[0]["eos"] == "1" and rows[1]["eos"] == "0"
    assert rows[1]["poly_above_heldout_max"] == "0" and int(rows[1]["mel_run"]) <= 6
    assert rows[2]["prefix_columns"] == "6" and rows[2]["poly_run_whole"] == str(n_slices)
    assert 0 < int(rows[2]["poly_run"]) < n_slices and rows[2]["poly_above_heldout_max"] == "1"
    assert F(rows[2]["generated_from"]) > 0 and F(rows[0]["generated_from"]) == 0
    assert rows[3]["error"] and rows[4]["error"] and rows[5]["error"]
    assert rows[6]["notes"] == "0" and rows[6]["mel_run"] == "0"


def test_script_without_usable_samples_or_held_out_pieces(tmp_path):
    script = load_script()
    parsed, dataset, pieces = make_dataset(tmp_path, ["train"] * 3)          # no val, no test
    samples = tmp_path / "samples.jsonl"
    report, tsv = tmp_path / "report.md", tmp_path / "s.tsv"
    args = ["--dataset", str(dataset), "--parsed", str(parsed), "--out", str(report), "--tsv", str(tsv),
            "--samples", str(samples)]
    samples.write_text("[1, 2, 3]\n" + json.dumps({"ids": [7, 7, 7]}) + "\n" + json.dumps({"ids": "abc"}) + "\n",
                       encoding="utf-8")
    assert script.main(args) == 0
    text = report.read_text(encoding="utf-8")
    assert "3 records, 0 decoded and evaluated, 3 not" in text
    assert "No sample could be evaluated" in text and "not a JSON object" in text
    assert len(tsv.read_text(encoding="utf-8").splitlines()) == 4
    # a decodable two-voice sample, and no held-out set to compare with
    duo = tokens.encode(make_score([SUBJECT, [(p - 12, 2 * d) for p, d in SUBJECT[:9]]]))
    samples.write_text(json.dumps({"ids": duo}) + "\n" + json.dumps({"ids": tokens.encode(pieces["src/sub/p01"])})
                       + "\n", encoding="utf-8")
    assert script.main(args) == 0
    text = report.read_text(encoding="utf-8")
    assert "2 records, 2 decoded and evaluated, 0 not" in text
    assert "There is no held-out set to compare with" in text
    assert "None: every record was decoded and evaluated." in text
    with open(tsv, encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    assert [r["sample"] for r in rows] == ["line 1", "line 2"] and [r["voices"] for r in rows] == ["2", "4"]
    assert rows[1]["poly_piece"] == "src/sub/p01" and rows[1]["mel_percentile"] == "-"
    assert rows[0]["poly_run"] == "0" and rows[0]["entries_possible"] == "1"


def test_script_fails_cleanly_without_a_reference(tmp_path, capsys):
    script = load_script()
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    (tmp_path / "parsed").mkdir()
    (dataset / "pieces.tsv").write_text("piece_id\tsource\tvoices\tsplit\nsrc/x\tsrc\t4\ttrain\n", encoding="utf-8")
    samples = tmp_path / "samples.jsonl"
    samples.write_text("", encoding="utf-8")
    args = ["--samples", str(samples), "--dataset", str(dataset), "--parsed", str(tmp_path / "parsed"),
            "--out", str(tmp_path / "r.md"), "--retries", "1", "--wait", "0"]
    assert script.main(args) == 2
    assert "none of the 1 training pieces could be loaded" in capsys.readouterr().err
    assert not (tmp_path / "r.md").exists()
