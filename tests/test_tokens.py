"""Tests of the column token encoding (design section 4)."""
import os
import random
import subprocess
import sys
from fractions import Fraction as F

import numpy as np
import pytest

from cpoint import tokens as T
from cpoint.score import Bar, Note, Score, Voice, make_score
from cpoint.tokens import BAR, BOS, CONT, EOS, FROM, HOLD, PAD, REST, TO, State, Untokenizable


# ------------------------------------------------------------------- helpers
def ids_of(text):
    return [T.token_id(name) for name in text.split()]


def names(ids):
    return " ".join(T.token_name(i) for i in ids)


def norm(text):
    return " ".join(text.split())


def music(score):
    """What guarantee 4.6 compares: notes per voice and the bars."""
    return ([[(n.onset, n.duration, n.pitch) for n in v.notes] for v in score.voices],
            [(b.onset, b.length, b.meter, b.offset) for b in score.bars])


def one_voice(bars, notes):
    """A one-voice score from explicit bars and (onset, duration, pitch) notes."""
    score = Score("t", [Voice("v0", [Note(F(o), F(d), p) for o, d, p in notes])], bars)
    score.validate()
    return score


def bars_of(*specs, meter=(4, 4)):
    """Contiguous bars from (length, offset) or (length, offset, meter) tuples."""
    out, t = [], F(0)
    for spec in specs:
        length, offset = F(spec[0]), F(spec[1])
        if len(spec) > 2:
            meter = spec[2]
        out.append(Bar(t, length, meter, offset))
        t += length
    return out


def check_encoding(score, expected):
    """encode gives exactly the expected names, and the result round-trips and parses."""
    ids = T.encode(score)
    assert names(ids) == norm(expected)
    assert music(T.decode(ids)) == music(score)
    st = State()
    for token in ids:
        st.push(token)
    assert st.complete
    return ids


# ---------------------------------------------------------------- vocabulary
def test_vocabulary_layout():
    assert T.VOCAB_SIZE == 207 == len(T.VOCAB) == len(set(T.VOCAB))
    assert T.FEATURE_SIZES == (9, 25, 49)
    assert (T.PAD, T.BOS, T.EOS, T.CONT, T.BAR, T.REST, T.HOLD, T.FROM, T.TO) == tuple(range(9))
    assert T.VOCAB[:9] == ["PAD", "BOS", "EOS", "CONT", "BAR", "REST", "HOLD", "FROM", "TO"]
    assert T.VOCAB[9:17] == [f"NV_{v}" for v in range(1, 9)]
    assert T.VOCAB[17:41] == [f"TSN_{n}" for n in range(1, 25)]
    assert T.VOCAB[41:47] == ["TSD_1", "TSD_2", "TSD_4", "TSD_8", "TSD_16", "TSD_32"]
    assert T.VOCAB[47:71] == [f"BEAT_{b}" for b in range(24)]
    assert T.VOCAB[71:119] == [f"SUB_{s}" for s in range(48)]
    assert T.VOCAB[119:207] == [f"P_{m}" for m in range(21, 109)]


def test_lookups_and_classifiers():
    for i, name in enumerate(T.VOCAB):
        assert T.token_id(name) == i and T.token_name(i) == name and T.TOKEN_ID[name] == i
    assert T.token_name(207) == "?207"
    with pytest.raises(KeyError):
        T.token_id("P_20")
    assert T.pitch_token(60) == T.token_id("P_60") and T.pitch_of(T.pitch_token(60)) == 60
    assert T.pitch_of(REST) is None and T.pitch_of(T.token_id("SUB_47")) is None
    assert T.is_pitch(T.token_id("P_21")) and T.is_pitch(206) and not T.is_pitch(HOLD)
    assert [T.is_voice_token(i) for i in (REST, HOLD, 119, 206, BAR, 118, PAD)] == [True] * 4 + [False] * 3
    assert T.nv_token(3) == T.token_id("NV_3") and T.tsn_token(12) == T.token_id("TSN_12")
    assert T.tsd_token(8) == T.token_id("TSD_8") and T.beat_token(23) == T.token_id("BEAT_23")
    assert T.sub_token(47) == T.token_id("SUB_47")
    for bad in (lambda: T.nv_token(9), lambda: T.tsn_token(25), lambda: T.tsd_token(3),
                lambda: T.beat_token(24), lambda: T.sub_token(48), lambda: T.pitch_token(109)):
        with pytest.raises(ValueError):
            bad()
    assert T.kind(BAR) == "BAR" and T.kind(T.token_id("TSD_16")) == "TSD" and T.kind(206) == "P"
    for bad in (-1, 207):
        with pytest.raises(ValueError):
            T.kind(bad)
        with pytest.raises(ValueError):
            T.value(bad)
        assert not T.is_pitch(bad) and not T.is_voice_token(bad) and T.pitch_of(bad) is None
    assert T.value(T.token_id("TSD_16")) == 16 and T.value(206) == 108 and T.value(BAR) is None
    for i, name in enumerate(T.VOCAB):
        family, _, number = name.partition("_")
        assert T.kind(i) == family and T.value(i) == (int(number) if number else None)
        assert bool(T.IS_VOICE[i]) == T.is_voice_token(i) == (family in ("REST", "HOLD", "P"))
        assert bool(T.IS_PITCH[i]) == T.is_pitch(i) == (family == "P")


# ------------------------------------------------------- hand-written encodings
def test_simple_two_voice_bars():
    score = make_score([
        [(72, 1), (74, 2), (None, 1), (76, 4)],
        [(None, 2), (55, 2), (48, 4)],
    ])
    check_encoding(score, """
        BOS NV_2
        BAR TSN_4 TSD_4 BEAT_0 SUB_0 P_72 REST BEAT_1 SUB_0 P_74 REST
                        BEAT_2 SUB_0 HOLD P_55 BEAT_3 SUB_0 REST HOLD
        BAR BEAT_0 SUB_0 P_76 P_48
        EOS""")
    assert names(T.encode(score, add_eos=False)).endswith("P_76 P_48")


def test_repeated_pitch_is_not_a_hold():
    score = make_score([[(60, 1), (60, 1), (62, 2)], [(48, 4)]])
    check_encoding(score, """
        BOS NV_2 BAR TSN_4 TSD_4
        BEAT_0 SUB_0 P_60 P_48  BEAT_1 SUB_0 P_60 HOLD  BEAT_2 SUB_0 P_62 HOLD EOS""")


def test_note_tied_across_a_bar_line():
    score = make_score([[(60, 6), (62, 2)], [(48, 4), (50, 4)]])
    check_encoding(score, """
        BOS NV_2 BAR TSN_4 TSD_4 BEAT_0 SUB_0 P_60 P_48
        BAR BEAT_0 SUB_0 HOLD P_50 BEAT_2 SUB_0 P_62 HOLD EOS""")


def test_bar_in_which_nothing_changes():
    check_encoding(make_score([[(60, 12)]]), "BOS NV_1 BAR TSN_4 TSD_4 BEAT_0 SUB_0 P_60 BAR BAR EOS")
    # a rest that lasts a whole bar: the column is where the note stops
    check_encoding(make_score([[(60, 2), (None, 8), (62, 2)]]), """
        BOS NV_1 BAR TSN_4 TSD_4 BEAT_0 SUB_0 P_60 BEAT_2 SUB_0 REST BAR BAR BEAT_2 SUB_0 P_62 EOS""")


def test_opening_with_all_voices_resting():
    check_encoding(make_score([[(None, 2), (60, 2)], [(None, 4), (48, 4)]]), """
        BOS NV_2 BAR TSN_4 TSD_4 BEAT_2 SUB_0 P_60 REST BAR BEAT_0 SUB_0 REST P_48 EOS""")
    check_encoding(make_score([[(None, 4), (60, 4)]]), "BOS NV_1 BAR TSN_4 TSD_4 BAR BEAT_0 SUB_0 P_60 EOS")
    # a piece with no notes at all
    check_encoding(make_score([[(None, 8)], [(None, 8)]]), "BOS NV_2 BAR TSN_4 TSD_4 BAR EOS")


def test_pickup_bar_has_from_and_no_to():
    score = make_score([[(67, 1), (72, 4)]], pickup=1)
    check_encoding(score, """
        BOS NV_1 BAR TSN_4 TSD_4 FROM BEAT_3 SUB_0 BEAT_3 SUB_0 P_67 BAR BEAT_0 SUB_0 P_72 EOS""")
    # an eighth-note pickup in 3/4 whose first note enters a sixteenth late
    score = make_score([[(None, "1/4"), (67, "1/4"), (72, 3)]], meter=(3, 4), pickup="1/2")
    check_encoding(score, """
        BOS NV_1 BAR TSN_3 TSD_4 FROM BEAT_2 SUB_24 BEAT_2 SUB_36 P_67 BAR BEAT_0 SUB_0 P_72 EOS""")


def test_short_final_bar_has_to():
    score = one_voice(bars_of((4, 0), (3, 0)), [(0, 4, 60), (4, 3, 62)])
    check_encoding(score, """
        BOS NV_1 BAR TSN_4 TSD_4 BEAT_0 SUB_0 P_60 BAR BEAT_0 SUB_0 P_62 TO BEAT_3 SUB_0 EOS""")
    # pickup of one quarter, last bar shortened by the same amount
    score = one_voice(bars_of((1, 3), (4, 0), (3, 0)), [(0, 1, 67), (1, 4, 72), (5, 3, 71)])
    check_encoding(score, """
        BOS NV_1 BAR TSN_4 TSD_4 FROM BEAT_3 SUB_0 BEAT_3 SUB_0 P_67
        BAR BEAT_0 SUB_0 P_72 BAR BEAT_0 SUB_0 P_71 TO BEAT_3 SUB_0 EOS""")


def test_overlong_split_and_empty_irregular_bars():
    # an over-long bar: six quarters in 4/4
    score = one_voice(bars_of((6, 0), (4, 0)), [(0, 5, 60), (5, 1, 62), (6, 4, 64)])
    check_encoding(score, """
        BOS NV_1 BAR TSN_4 TSD_4 BEAT_0 SUB_0 P_60 BEAT_5 SUB_0 P_62 TO BEAT_6 SUB_0
        BAR BEAT_0 SUB_0 P_64 EOS""")
    # a bar split in two by a repeat sign: TO on the first half, FROM on the second
    score = one_voice(bars_of((2, 0), (2, 2)), [(0, 2, 60), (2, 2, 62)])
    check_encoding(score, """
        BOS NV_1 BAR TSN_4 TSD_4 BEAT_0 SUB_0 P_60 TO BEAT_2 SUB_0
        BAR FROM BEAT_2 SUB_0 BEAT_2 SUB_0 P_62 EOS""")
    # a bar that starts beyond its nominal end has both FROM and TO
    score = one_voice(bars_of((1, 3), (2, 0), meter=(2, 4)), [(0, 1, 60), (1, 2, 62)])
    check_encoding(score, """
        BOS NV_1 BAR TSN_2 TSD_4 FROM BEAT_3 SUB_0 BEAT_3 SUB_0 P_60 TO BEAT_4 SUB_0
        BAR BEAT_0 SUB_0 P_62 EOS""")
    # bars without columns keep their FROM and TO; one bar has both
    score = one_voice(bars_of((1, 3), ("3/2", 1), (4, 0)), [(F(5, 2), 4, 60)])
    check_encoding(score, """
        BOS NV_1 BAR TSN_4 TSD_4 FROM BEAT_3 SUB_0
        BAR FROM BEAT_1 SUB_0 TO BEAT_2 SUB_24 BAR BEAT_0 SUB_0 P_60 EOS""")


def test_meter_change():
    bars = bars_of((4, 0, (4, 4)), (3, 0, (3, 4)), (3, 0), (4, 0, (4, 4)), (3, 0, (6, 8)), (3, 0, (3, 4)))
    score = one_voice(bars, [(0, 4, 60), (4, 3, 62), (7, 3, 64), (10, 4, 65), (14, 3, 67), (17, 3, 69)])
    check_encoding(score, """
        BOS NV_1
        BAR TSN_4 TSD_4 BEAT_0 SUB_0 P_60
        BAR TSN_3 TSD_4 BEAT_0 SUB_0 P_62
        BAR BEAT_0 SUB_0 P_64
        BAR TSN_4 TSD_4 BEAT_0 SUB_0 P_65
        BAR TSN_6 TSD_8 BEAT_0 SUB_0 P_67
        BAR TSN_3 TSD_4 BEAT_0 SUB_0 P_69
        EOS""")


def test_32nds_and_triplets():
    score = make_score([[(60, "1/8"), (62, "1/8"), (64, "1/8"), (65, "1/8"), (67, "1/2"),
                         (60, "1/3"), (62, "1/3"), (64, "1/3")]], meter=(2, 4))
    check_encoding(score, """
        BOS NV_1 BAR TSN_2 TSD_4
        BEAT_0 SUB_0 P_60 SUB_6 P_62 SUB_12 P_64 SUB_18 P_65 SUB_24 P_67
        BEAT_1 SUB_0 P_60 SUB_16 P_62 SUB_32 P_64 EOS""")
    # triplet sixteenths against a dotted rhythm; a 64th at the very end of the beat
    score = make_score([
        [(72, "1/6"), (74, "1/6"), (76, "1/6"), (77, "1/2"), (79, "47/48"), (81, "1/48")],
        [(48, "3/4"), (50, "1/4"), (52, 1)],
    ], meter=(2, 4))
    check_encoding(score, """
        BOS NV_2 BAR TSN_2 TSD_4
        BEAT_0 SUB_0 P_72 P_48  SUB_8 P_74 HOLD  SUB_16 P_76 HOLD  SUB_24 P_77 HOLD  SUB_36 HOLD P_50
        BEAT_1 SUB_0 P_79 P_52  SUB_47 P_81 HOLD EOS""")


def test_beat_is_written_only_when_it_changes():
    # two columns in beat 2, none in beat 1, a tie over the bar line into an off-beat column
    score = make_score([[(60, 2), (62, "1/2"), (64, "7/4"), (65, "15/4")]])
    check_encoding(score, """
        BOS NV_1 BAR TSN_4 TSD_4 BEAT_0 SUB_0 P_60 BEAT_2 SUB_0 P_62 SUB_24 P_64
        BAR BEAT_0 SUB_12 P_65 EOS""")


def test_six_eight_and_three_two():
    score = make_score([[(60, "3/2"), (62, "1/2"), (64, "1/2"), (65, "1/2"), (67, 3)]], meter=(6, 8))
    check_encoding(score, """
        BOS NV_1 BAR TSN_6 TSD_8 BEAT_0 SUB_0 P_60 BEAT_1 SUB_24 P_62 BEAT_2 SUB_0 P_64 SUB_24 P_65
        BAR BEAT_0 SUB_0 P_67 EOS""")
    score = make_score([[(60, 2), (62, 2), (64, 2), (65, 6)], [(48, 6), (None, 5), (50, 1)]], meter=(3, 2))
    check_encoding(score, """
        BOS NV_2 BAR TSN_3 TSD_2 BEAT_0 SUB_0 P_60 P_48 BEAT_2 SUB_0 P_62 HOLD BEAT_4 SUB_0 P_64 HOLD
        BAR BEAT_0 SUB_0 P_65 REST BEAT_5 SUB_0 HOLD P_50 EOS""")


def test_eight_voices_and_pitch_limits():
    score = make_score([[(108 - 12 * v, 4)] for v in range(7)] + [[(21, 4)]])
    check_encoding(score, """
        BOS NV_8 BAR TSN_4 TSD_4 BEAT_0 SUB_0 P_108 P_96 P_84 P_72 P_60 P_48 P_36 P_21 EOS""")


# ------------------------------------------------------------- random scores
METERS = [(4, 4), (3, 4), (2, 2), (3, 2), (6, 8), (3, 8), (9, 8), (12, 8), (2, 4), (2, 1)]
DURATIONS = [F(1, 8), F(1, 12), F(1, 6), F(1, 4), F(1, 3), F(1, 2), F(3, 4), F(1), F(3, 2), F(2), F(3), F(4),
             F(1, 16), F(3, 8), F(3, 16), F(1, 24), F(1, 48), F(6), F(8), F(12)]
FAST = [F(1, 8), F(1, 12), F(1, 6), F(1, 4), F(1, 16), F(1, 24), F(3, 8)]
SLOW = [F(1), F(3, 2), F(2), F(3), F(4), F(6), F(8), F(12), F(20)]


def random_bars(rng):
    meter = rng.choice(METERS)
    count = rng.randint(1, 7)
    change = rng.randrange(1, count) if count > 1 and rng.random() < 0.4 else -1
    bars = []
    t = F(0)

    def add(length, offset):
        nonlocal t
        bars.append(Bar(t, length, meter, offset, len(bars)))
        t += length

    pickup = F(0)
    for i in range(count):
        if i == change:
            meter = rng.choice([m for m in METERS if m != meter])
        nominal = F(4 * meter[0], meter[1])
        part = nominal * rng.choice([F(1, 2), F(1, 3), F(2, 3), F(1, 4), F(3, 4), F(1, 6), F(1, 8)])
        r = rng.random()
        if i == 0 and r < 0.3:                       # pickup
            pickup = part
            add(part, nominal - part)
        elif i == count - 1 and pickup and i != change and r < 0.5 and pickup < nominal:
            add(nominal - pickup, F(0))              # last bar completes the pickup
        elif r < 0.07:                               # short bar
            add(part, F(0))
        elif r < 0.14:                               # over-long bar
            add(nominal + rng.choice([F(1, 2), F(1), F(2), F(1, 3)]), F(0))
        elif r < 0.20:                               # a bar split in two
            add(part, F(0))
            add(nominal - part, part)
        elif r < 0.24:                               # starts late, ends anywhere
            add(rng.choice([F(1, 4), F(1, 2), nominal, nominal - part]), part)
        else:
            add(nominal, F(0))
    return bars


def random_line(rng, total, lead):
    notes = []
    if rng.random() < 0.08:
        return notes                                 # a voice that never plays
    t = lead + (rng.choice(DURATIONS) if rng.random() < 0.3 else 0)
    pool = rng.choice([DURATIONS, DURATIONS, FAST, SLOW])
    pitch = rng.randint(21, 108)
    while t < total:
        d = min(rng.choice(pool), total - t)
        r = rng.random()
        if r >= 0.2:                                 # else a rest
            if r >= 0.4:
                pitch = rng.choice([21, 108]) if r < 0.45 else rng.randint(21, 108)
            notes.append(Note(t, d, pitch))          # 0.2 <= r < 0.4 repeats the pitch
        t += d
    return notes


def random_score(rng, name="random"):
    bars = random_bars(rng)
    total = bars[-1].end
    lead = rng.choice([F(0)] * 6 + [F(1, 2), F(1), F(3), F(9, 2)])
    voices = [Voice(f"v{v}", random_line(rng, total, lead)) for v in range(rng.randint(1, 6))]
    score = Score(name, voices, bars)
    score.validate()
    return score


@pytest.fixture(scope="module")
def random_scores():
    rng = random.Random(20261222)
    return [random_score(rng, f"random{i}") for i in range(300)]


def test_random_scores_are_varied(random_scores):
    encoded = [T.encode(s) for s in random_scores]
    seen = set()
    for ids in encoded:
        seen.update(T.kind(i) for i in ids)
    assert seen == set(T.KINDS) - {"PAD", "CONT"}
    assert {s.n_voices for s in random_scores} == {1, 2, 3, 4, 5, 6}
    assert {s.bars[0].meter for s in random_scores} == set(METERS)
    subs = {T.value(i) for ids in encoded for i in ids if T.kind(i) == "SUB"}
    assert {0, 1, 2, 3, 4, 6, 8, 9, 12, 16, 18, 24, 32, 36, 47} <= subs
    assert max(len(ids) for ids in encoded) > 1000


def test_round_trip_random(random_scores):
    for score in random_scores:
        ids = T.encode(score)
        assert all(isinstance(i, int) and 0 < i < T.VOCAB_SIZE for i in ids)
        assert ids[0] == BOS and ids[-1] == EOS and ids.count(EOS) == 1
        back = T.decode(ids, piece_id="again")
        assert back.piece_id == "again"
        assert music(back) == music(score), score.piece_id
        assert T.encode(back) == ids
        assert T.encode(score, add_eos=False) == ids[:-1]
        assert music(T.decode(ids[:-1])) == music(score)
        assert music(T.decode(np.array(ids + [PAD] * 5, dtype=np.int16))) == music(score)


def test_state_accepts_every_encoding_and_features_agree(random_scores):
    for score in random_scores:
        ids = T.encode(score)
        st = State()
        feats = []
        for token in ids:
            assert st.allowed()[token]
            st.push(token)
            feats.append(st.features())
        assert st.complete and st.n_tokens == len(ids)
        assert not st.allowed().any()
        got = T.features(ids)
        assert got.dtype == np.int64 and got.shape == (len(ids), 3)
        assert got.tolist() == [list(f) for f in feats], score.piece_id
        assert (got >= 0).all() and (got.max(axis=0) < np.array(T.FEATURE_SIZES)).all()
        assert st.n_voices == score.n_voices and st.bar_index == len(score.bars) - 1
        assert st.meter == score.bars[-1].meter


def test_state_tracks_time_and_pitches(random_scores):
    for score in random_scores[:60]:
        ids = T.encode(score)
        st = State()
        slices = {sl.start: sl.pitches for sl in score.slices()}
        for token in ids:
            st.push(token)
            if T.is_voice_token(token) and st.voice is None:        # a column has just been completed
                assert tuple(st.pitches) == slices[F(st.time, 48)]
                assert st.bar_onset == score.bars[st.bar_index].onset * 48
                assert st.bar_from == score.bars[st.bar_index].offset * 48
                assert score.metric_position(F(st.time, 48)) == (st.bar_index, F(st.position, 48))


def expected_excerpt_music(score, first, count):
    """Notes that begin inside bars [first, first + count), cut at the end of that range."""
    t0 = score.bars[first].onset
    t1 = score.bars[first + count - 1].end
    notes = [[(n.onset - t0, min(n.end, t1) - n.onset, n.pitch) for n in v.notes if t0 <= n.onset < t1]
             for v in score.voices]
    bars = [(b.onset - t0, b.length, b.meter, b.offset) for b in score.bars[first:first + count]]
    return notes, bars


def test_excerpts_of_random_scores(random_scores):
    rng = random.Random(7)
    n_cont = n_cut = n_refused = 0
    for score in random_scores[:200]:
        ids = T.encode(score)
        starts = T.bar_starts(ids)
        assert len(starts) == len(score.bars) and all(ids[i] == BAR for i in starts)
        lengths = [b - a for a, b in zip(starts, starts[1:] + [len(ids) - 1])]
        for bar in range(len(starts)):
            for max_len in (10 ** 6, rng.randint(6, 60), rng.randint(40, 400)):
                # tokens the first bar needs: BOS NV_v or CONT NV_v, plus the meter if the bar lacks it
                own_ts = T.kind(ids[starts[bar] + 1]) == "TSN"
                need = lengths[bar] + (2 if bar == 0 or own_ts else 4)
                try:
                    ex = T.excerpt(ids, bar, max_len)
                except ValueError:
                    assert need > max_len
                    n_refused += 1
                    continue
                assert need <= len(ex) <= max_len and all(isinstance(i, int) for i in ex)
                st = State()
                feats = []
                for token in ex:
                    st.push(token)
                    feats.append(list(st.features()))
                assert st.complete and T.features(ex).tolist() == feats
                count = ex.count(BAR)
                reaches_end = bar + count == len(starts)
                if bar == 0:
                    assert ex == ids[:len(ex)]
                    assert reaches_end or ex == ids[:starts[count]]
                else:
                    meter = score.bars[bar].meter
                    assert ex[:5] == [CONT, ids[1], BAR, T.tsn_token(meter[0]), T.tsd_token(meter[1])]
                    assert own_ts == (score.bars[bar - 1].meter != meter)
                    tail = ids[starts[bar] + (3 if own_ts else 1):]
                    assert ex[5:] == tail[:len(ex) - 5]
                    n_cont += 1
                if reaches_end:                         # EOS is there unless there was no room for it
                    assert ex[-1] == EOS or len(ex) == max_len
                    assert EOS not in ex[:-1]
                else:                                   # the next bar would not have fitted
                    assert EOS not in ex
                    assert len(ex) + lengths[bar + count] > max_len
                    n_cut += 1
                assert music(T.decode(ex)) == expected_excerpt_music(score, bar, count), (score.piece_id, bar)
    assert n_cont > 300 and n_cut > 100 and n_refused > 50


# ----------------------------------------------------------- excerpt details
def test_excerpt_by_hand():
    bars = bars_of((1, 3, (4, 4)), (4, 0), (3, 0, (3, 4)), (3, 0), (2, 0))
    score = Score("t", [
        Voice("a", [Note(F(0), F(1), 67), Note(F(1), F(6), 72), Note(F(8), F(5), 74)]),
        Voice("b", [Note(F(1), F(4), 48), Note(F(5), F(3), 50), Note(F(8), F(3), 52)]),
    ], bars)
    ids = T.encode(score)
    assert names(ids) == norm("""
        BOS NV_2
        BAR TSN_4 TSD_4 FROM BEAT_3 SUB_0 BEAT_3 SUB_0 P_67 REST
        BAR BEAT_0 SUB_0 P_72 P_48
        BAR TSN_3 TSD_4 BEAT_0 SUB_0 HOLD P_50 BEAT_2 SUB_0 REST HOLD
        BAR BEAT_0 SUB_0 P_74 P_52
        BAR BEAT_0 SUB_0 HOLD REST TO BEAT_2 SUB_0
        EOS""")
    assert T.bar_starts(ids) == [2, 12, 17, 28, 33]
    # bar 0: the original sequence when it fits, else a BOS prefix of whole bars
    assert T.excerpt(ids, 0, len(ids)) == ids == T.excerpt(ids, 0, 10 ** 9)
    assert T.excerpt(ids, 0, len(ids) - 1) == ids[:-1]            # everything but EOS fits
    assert T.excerpt(ids, 0, len(ids) - 2) == ids[:33]
    assert T.excerpt(ids, 0, 12) == ids[:12] and T.excerpt(ids, 0, 16) == ids[:12]
    with pytest.raises(ValueError):
        T.excerpt(ids, 0, 11)
    # the meter in force is re-stated: bar 1 does not carry one, bar 2 does, bar 3 follows a change
    assert names(T.excerpt(ids, 1, 1000)) == norm("""
        CONT NV_2 BAR TSN_4 TSD_4 BEAT_0 SUB_0 P_72 P_48
        BAR TSN_3 TSD_4 BEAT_0 SUB_0 HOLD P_50 BEAT_2 SUB_0 REST HOLD
        BAR BEAT_0 SUB_0 P_74 P_52 BAR BEAT_0 SUB_0 HOLD REST TO BEAT_2 SUB_0 EOS""")
    assert names(T.excerpt(ids, 2, 1000)) == norm("""
        CONT NV_2 BAR TSN_3 TSD_4 BEAT_0 SUB_0 HOLD P_50 BEAT_2 SUB_0 REST HOLD
        BAR BEAT_0 SUB_0 P_74 P_52 BAR BEAT_0 SUB_0 HOLD REST TO BEAT_2 SUB_0 EOS""")
    assert names(T.excerpt(ids, 3, 1000)) == norm("""
        CONT NV_2 BAR TSN_3 TSD_4 BEAT_0 SUB_0 P_74 P_52 BAR BEAT_0 SUB_0 HOLD REST TO BEAT_2 SUB_0 EOS""")
    # whole bars only, EOS only when it fits
    assert names(T.excerpt(ids, 3, 17)) == norm("""
        CONT NV_2 BAR TSN_3 TSD_4 BEAT_0 SUB_0 P_74 P_52 BAR BEAT_0 SUB_0 HOLD REST TO BEAT_2 SUB_0""")
    assert names(T.excerpt(ids, 3, 16)) == "CONT NV_2 BAR TSN_3 TSD_4 BEAT_0 SUB_0 P_74 P_52"
    assert names(T.excerpt(ids, 3, 9)) == "CONT NV_2 BAR TSN_3 TSD_4 BEAT_0 SUB_0 P_74 P_52"
    with pytest.raises(ValueError):
        T.excerpt(ids, 3, 8)
    assert T.excerpt(ids, 2, 13) == [CONT] + ids[1:2] + ids[17:28]   # that bar carries the meter itself
    with pytest.raises(ValueError):
        T.excerpt(ids, 2, 12)
    for bad in (5, -1):
        with pytest.raises(IndexError):
            T.excerpt(ids, bad, 1000)
    with pytest.raises(ValueError):
        T.excerpt(T.excerpt(ids, 1, 1000), 0, 1000)               # not a BOS sequence
    # numpy input, padding and a sequence without EOS
    padded = np.array(ids + [PAD] * 7, dtype=np.int16)
    assert T.excerpt(padded, 0, 1000) == ids and T.excerpt(padded, 3, 1000) == T.excerpt(ids, 3, 1000)
    assert T.excerpt(ids[:-1], 3, 1000) == T.excerpt(ids, 3, 1000)[:-1]
    # the held note of the top voice in the bar-2 excerpt is dropped, the rest is kept
    back = T.decode(T.excerpt(ids, 2, 1000))
    assert music(back) == ([[(F(3), F(5), 74)], [(F(0), F(3), 50), (F(3), F(3), 52)]],
                           [(F(0), F(3), (3, 4), F(0)), (F(3), F(3), (3, 4), F(0)), (F(6), F(2), (3, 4), F(0))])


# -------------------------------------------------------------- grammar fuzz
def fuzz(rng, start, steps, by_kind):
    """Random walk through the grammar; returns ids, per-token features and the last complete length."""
    st = State()
    ids, feats, complete_at = [], [], 0
    token = start
    for _ in range(steps):
        st.push(token)
        ids.append(token)
        feats.append(st.features())
        if st.complete:
            complete_at = len(ids)
        choices = np.flatnonzero(st.allowed()).tolist()
        if not choices:
            assert token == EOS
            break
        if by_kind:                                   # pick a kind first, so that rare tokens come up
            kinds = sorted({int(T.KIND_OF[c]) for c in choices})
            if len(kinds) > 1 and EOS in kinds and rng.random() < 0.97:
                kinds.remove(EOS)
            k = rng.choice(kinds)
            choices = [c for c in choices if T.KIND_OF[c] == k]
        token = rng.choice(choices)
    return ids, feats, complete_at, st


@pytest.mark.parametrize("start", [BOS, CONT])
@pytest.mark.parametrize("by_kind", [False, True])
def test_grammar_fuzz_decodes_to_valid_scores(start, by_kind):
    rng = random.Random(1000 + 2 * start + by_kind)
    seen = set()
    decoded = 0
    for _ in range(150):
        ids, feats, complete_at, st = fuzz(rng, start, rng.randint(200, 600), by_kind)
        seen.update(T.kind(i) for i in ids)
        assert T.features(ids).tolist() == [list(f) for f in feats]
        if complete_at == 0:
            with pytest.raises(ValueError):
                T.decode(ids)
            continue
        score = T.decode(ids[:complete_at])
        score.validate()
        decoded += 1
        assert score.n_voices == st.n_voices
        assert music(T.decode(ids)) == music(score)          # decode ignores the unfinished tail
        assert len(score.bars) == ids[:complete_at].count(BAR)
        # the decoded score is itself tokenizable and stable under another round trip
        again = T.encode(score)
        assert music(T.decode(again)) == music(score)
        if start == BOS and ids[-1] == EOS:
            assert len(again) <= len(ids)
    assert decoded > 140
    expected = set(T.KINDS) - {"PAD", "CONT" if start == BOS else "BOS"}
    assert seen >= expected - ({"EOS"} if by_kind else set()), expected - seen


def test_allowed_and_push_agree():
    rng = random.Random(5)
    checked = 0
    for start in (BOS, CONT):
        for by_kind in (False, True):
            for _ in range(6):
                ids, _, _, _ = fuzz(rng, start, 150, by_kind)
                st = State()
                for n, token in enumerate(ids):
                    st.push(token)
                    if n % 7:
                        continue
                    mask = st.allowed()
                    assert mask.dtype == np.bool_ and mask.shape == (T.VOCAB_SIZE,) and not mask[PAD]
                    for cand in range(-1, T.VOCAB_SIZE + 1):
                        probe = st.copy()
                        try:
                            probe.push(cand)
                            ok = True
                        except ValueError:
                            ok = False
                        assert ok == (0 <= cand < T.VOCAB_SIZE and bool(mask[cand])), (names(ids[:n + 1]), cand)
                    mask[:] = False                    # the caller owns the array
                    assert st.allowed().any() or token == EOS
                    checked += 1
    assert checked > 300


# --------------------------------------------------------- State, by hand
def allowed(st):
    return {T.VOCAB[i] for i in np.flatnonzero(st.allowed())}


def fam(name, lo, hi):
    return {f"{name}_{i}" for i in range(lo, hi + 1)}


PITCHES = fam("P", 21, 108)


def test_state_walk_through_a_piece():
    st = State()
    assert allowed(st) == {"BOS", "CONT"} and not st.complete and st.features() == (0, 0, 0)
    st.push(BOS)
    assert allowed(st) == fam("NV", 1, 8) and not st.complete
    st.push(T.nv_token(2))
    assert allowed(st) == {"BAR"} and not st.complete
    st.push(BAR)
    assert allowed(st) == fam("TSN", 1, 24) and not st.complete
    st.push(T.tsn_token(4))
    assert allowed(st) == {"TSD_1", "TSD_2", "TSD_4", "TSD_8", "TSD_16", "TSD_32"} and not st.complete
    st.push(T.tsd_token(4))
    assert allowed(st) == {"FROM", "TO", "BAR", "EOS"} | fam("BEAT", 0, 23) and st.complete
    st.push(T.beat_token(1))
    assert allowed(st) == fam("SUB", 0, 47) and not st.complete and st.features() == (0, 2, 0)
    st.push(T.sub_token(12))
    assert allowed(st) == {"REST"} | PITCHES and not st.complete and st.features() == (0, 2, 13)
    assert st.voice == 0 and st.position == 60 and st.time == 60
    st.push(T.pitch_token(60))
    assert allowed(st) == {"REST"} | PITCHES and not st.complete and st.features() == (1, 2, 13)
    st.push(REST)
    assert st.features() == (2, 2, 13) and st.complete and st.voice is None and st.pitches == [60, None]
    assert allowed(st) == {"TO", "BAR", "EOS"} | fam("BEAT", 2, 23) | fam("SUB", 13, 47)
    st.push(T.sub_token(47))
    assert allowed(st) == {"REST", "HOLD"} | PITCHES
    st.push(HOLD)
    assert allowed(st) == {"REST"} | PITCHES
    st.push(T.pitch_token(21))
    assert allowed(st) == {"TO", "BAR", "EOS"} | fam("BEAT", 2, 23)        # no SUB left in this beat
    st.push(BAR)
    assert allowed(st) == {"FROM", "TO", "BAR", "EOS"} | fam("TSN", 1, 24) | fam("BEAT", 0, 23) and st.complete
    assert st.bar_index == 1 and st.bar_onset == 192 and st.position is None and st.time is None
    st.push(T.beat_token(3))
    st.push(T.sub_token(0))
    st.push(HOLD)
    st.push(HOLD)
    assert st.pitches == [60, 21] and st.time == 192 + 144
    st.push(TO)
    assert allowed(st) == fam("BEAT", 3, 23) and not st.complete and st.features() == (0, 0, 0)
    st.push(T.beat_token(3))
    assert allowed(st) == fam("SUB", 1, 47) and not st.complete and st.features() == (0, 4, 0)
    st.push(T.sub_token(24))
    assert allowed(st) == {"BAR", "EOS"} and st.complete and st.features() == (0, 4, 25)
    st.push(BAR)
    assert st.bar_onset == 192 + 168
    st.push(EOS)
    assert allowed(st) == set() and st.complete and st.features() == (0, 0, 0)
    with pytest.raises(ValueError):
        st.push(BAR)


def test_state_from_and_first_column():
    st = State(ids_of("BOS NV_1 BAR TSN_3 TSD_4"))
    st.push(FROM)
    assert allowed(st) == fam("BEAT", 0, 23) and not st.complete
    st.push(T.beat_token(1))
    assert allowed(st) == fam("SUB", 0, 47) and not st.complete
    st.push(T.sub_token(24))
    assert st.complete and st.features() == (0, 2, 25) and st.bar_from == 72
    # FROM and its time signature cannot come again; the first column may sit on the FROM position
    assert allowed(st) == {"TO", "BAR", "EOS"} | fam("BEAT", 1, 23)
    st.push(T.beat_token(1))
    assert allowed(st) == fam("SUB", 24, 47)
    st.push(T.sub_token(24))
    st.push(T.pitch_token(60))
    assert st.time == 0 and st.position == 72
    st.push(BAR)
    assert st.bar_onset == 72                                   # the pickup lasted from 1.5 to 3
    # a time signature may be followed by FROM but not by another time signature
    st.push(T.tsn_token(6))
    st.push(T.tsd_token(8))
    assert allowed(st) == {"FROM", "TO", "BAR", "EOS"} | fam("BEAT", 0, 23)


def test_state_bar_that_passes_its_nominal_end_needs_to():
    st = State(ids_of("BOS NV_1 BAR TSN_2 TSD_4 BEAT_1 SUB_47 P_60"))
    assert st.complete and {"BAR", "EOS", "TO"} <= allowed(st)
    st.push(T.beat_token(2))                                    # 2/4 ends at beat 2
    st.push(T.sub_token(0))
    st.push(T.pitch_token(62))
    assert not st.complete
    assert allowed(st) == {"TO"} | fam("BEAT", 3, 23) | fam("SUB", 1, 47)
    for bad in (BAR, EOS):
        with pytest.raises(ValueError):
            st.copy().push(bad)
    for name in "TO BEAT_2 SUB_1".split():
        st.push(T.token_id(name))
    assert st.complete and allowed(st) == {"BAR", "EOS"}
    # the same after a FROM at or beyond the nominal end
    st = State(ids_of("BOS NV_1 BAR TSN_2 TSD_4 FROM BEAT_2 SUB_0"))
    assert not st.complete and allowed(st) == {"TO"} | fam("BEAT", 2, 23)
    # the last position is kept free for that TO, so there is never a dead end
    st = State(ids_of("BOS NV_1 BAR TSN_2 TSD_4 FROM BEAT_23"))
    assert allowed(st) == fam("SUB", 0, 46)
    st.push(T.sub_token(46))
    assert allowed(st) == {"TO", "BEAT_23"}
    st.push(T.beat_token(23))
    assert allowed(st) == {"SUB_46"}
    st.push(T.sub_token(46))
    st.push(T.pitch_token(60))
    assert allowed(st) == {"TO"}
    st.push(TO)
    assert allowed(st) == {"BEAT_23"}
    st.push(T.beat_token(23))
    assert allowed(st) == {"SUB_47"}
    st.push(T.sub_token(47))
    st.push(EOS)
    score = T.decode(ids_of("BOS NV_1 BAR TSN_2 TSD_4 FROM BEAT_23 SUB_46 BEAT_23 SUB_46 P_60 TO BEAT_23 SUB_47 EOS"))
    assert music(score) == ([[(F(0), F(1, 48), 60)]], [(F(0), F(1, 48), (2, 4), F(1150, 48))])
    # a bar of 24 quarters or more can use every position and then cannot take a TO
    st = State(ids_of("BOS NV_1 BAR TSN_24 TSD_4 BEAT_23 SUB_47 P_60"))
    assert st.complete and allowed(st) == {"BAR", "EOS"}
    st = State(ids_of("BOS NV_1 BAR TSN_24 TSD_4 TO"))
    assert allowed(st) == fam("BEAT", 0, 23)
    st.push(T.beat_token(0))
    assert allowed(st) == fam("SUB", 1, 47)                     # a bar cannot end where it starts


@pytest.mark.parametrize("meter", [(2, 4), (1, 32), (23, 4), (24, 4), (24, 2)])
def test_no_dead_end_at_any_position(meter):
    """Every FROM position and every column position leaves a way to finish the bar."""
    nominal = 192 * meter[0] // meter[1]
    top = 1151 if nominal >= 1152 else 1150                      # last position of a FROM or a column
    head = State(ids_of(f"BOS NV_1 BAR TSN_{meter[0]} TSD_{meter[1]}"))

    def options(st, family):
        """Numbers of the BEAT or SUB tokens allowed next; nothing else may be allowed with a SUB."""
        base, size = (T.BEAT_BASE, 24) if family == "BEAT" else (T.SUB_BASE, 48)
        return np.flatnonzero(st.allowed()[base:base + size]).tolist()

    def after(st, *tokens):
        st = st.copy()
        for token in tokens:
            st.push(token)
        return st

    def positions(st):
        """All (position, state after BEAT SUB) reachable from a state that may take a BEAT."""
        for beat in options(st, "BEAT"):
            with_beat = after(st, T.beat_token(beat))
            assert int(with_beat.allowed().sum()) == len(options(with_beat, "SUB")) > 0
            for sub in options(with_beat, "SUB"):
                yield 48 * beat + sub, after(with_beat, T.sub_token(sub))

    def check_bar_can_end(st, last):
        """`st` is between columns and `last` is the last position stated in its bar."""
        mask = st.allowed()
        assert st.complete == (last < nominal) == bool(mask[BAR]) == bool(mask[EOS])
        assert bool(mask[TO]) == (last < 1151) and (st.complete or mask[TO])
        if mask[TO]:                                             # TO may state any later position
            to = after(st, TO)
            first = (last + 1) // 48
            assert int(to.allowed().sum()) == 24 - first and options(to, "BEAT") == list(range(first, 24))
            with_beat = after(to, T.beat_token(first))
            assert options(with_beat, "SUB") == list(range(last + 1 - 48 * first, 48))
            assert int(with_beat.allowed().sum()) == 48 - (last + 1 - 48 * first)
            done = after(with_beat, T.sub_token(47))
            assert done.complete and allowed(done) == {"BAR", "EOS"}
            if first < 23:
                assert options(after(to, T.beat_token(23)), "SUB") == list(range(48))

    starts = dict(positions(after(head, FROM)))
    assert sorted(starts) == list(range(top + 1))
    for start, st in starts.items():
        check_bar_can_end(st, start)
        if start % 97 == 0 or start > 1140:                      # the first column: anywhere from FROM on
            assert [pos for pos, _ in positions(st)] == list(range(start, top + 1))
    columns = dict(positions(head))
    assert sorted(columns) == list(range(top + 1))
    for pos, st in columns.items():
        st.push(T.pitch_token(60))
        check_bar_can_end(st, pos)
        assert options(st, "SUB") == list(range(pos % 48 + 1, min(48, top - 48 * (pos // 48) + 1)))
        assert options(st, "BEAT") == list(range(pos // 48 + 1, 24))


def test_state_hold_rules():
    st = State(ids_of("BOS NV_3 BAR TSN_4 TSD_4 BEAT_0 SUB_0"))
    for token in (T.pitch_token(60), REST, T.pitch_token(48)):
        assert "HOLD" not in allowed(st)                        # nothing sounds before the piece
        st.push(token)
    st.push(T.sub_token(24))
    assert "HOLD" in allowed(st)
    st.push(HOLD)
    assert "HOLD" not in allowed(st)                            # the middle voice rests
    with pytest.raises(ValueError):
        st.copy().push(HOLD)
    st.push(REST)
    st.push(REST)
    st.push(T.beat_token(1))
    st.push(T.sub_token(0))
    st.push(HOLD)
    st.push(REST)
    assert "HOLD" not in allowed(st)                            # the bass has stopped
    # in an excerpt a voice may hold a note from before, until it is known to rest
    st = State(ids_of("CONT NV_2 BAR TSN_4 TSD_4 BEAT_0 SUB_0"))
    assert st.is_cont and st.pitches == [T.UNKNOWN, T.UNKNOWN]
    assert "HOLD" in allowed(st)
    st.push(HOLD)
    assert "HOLD" in allowed(st)
    st.push(REST)
    assert st.pitches == [T.UNKNOWN, None]
    st.push(T.sub_token(24))
    st.push(HOLD)
    assert "HOLD" not in allowed(st)
    st.push(T.pitch_token(50))
    assert st.pitches == [T.UNKNOWN, 50]


@pytest.mark.parametrize("prefix, bad", [
    ("", "PAD"), ("", "NV_2"), ("", "BAR"), ("", "EOS"),
    ("BOS", "BOS"), ("BOS", "BAR"), ("BOS", "PAD"),
    ("BOS NV_2", "NV_2"), ("BOS NV_2", "EOS"), ("BOS NV_2", "TSN_4"), ("BOS NV_2", "CONT"),
    ("BOS NV_2 BAR", "BEAT_0"), ("BOS NV_2 BAR", "BAR"), ("BOS NV_2 BAR", "EOS"), ("BOS NV_2 BAR", "FROM"),
    ("BOS NV_2 BAR", "TSD_4"), ("BOS NV_2 BAR", "TO"),
    ("BOS NV_2 BAR TSN_4", "TSN_4"), ("BOS NV_2 BAR TSN_4", "BAR"), ("BOS NV_2 BAR TSN_4", "BEAT_0"),
    ("BOS NV_2 BAR TSN_4 TSD_4", "TSN_4"), ("BOS NV_2 BAR TSN_4 TSD_4", "TSD_4"),
    ("BOS NV_2 BAR TSN_4 TSD_4", "SUB_0"), ("BOS NV_2 BAR TSN_4 TSD_4", "P_60"),
    ("BOS NV_2 BAR TSN_4 TSD_4", "REST"), ("BOS NV_2 BAR TSN_4 TSD_4", "PAD"), ("BOS NV_2 BAR TSN_4 TSD_4", "BOS"),
    ("BOS NV_2 BAR TSN_4 TSD_4 FROM", "SUB_0"), ("BOS NV_2 BAR TSN_4 TSD_4 FROM", "BAR"),
    ("BOS NV_2 BAR TSN_4 TSD_4 FROM BEAT_1", "BEAT_1"), ("BOS NV_2 BAR TSN_4 TSD_4 FROM BEAT_1", "P_60"),
    ("BOS NV_2 BAR TSN_4 TSD_4 FROM BEAT_1 SUB_0", "FROM"), ("BOS NV_2 BAR TSN_4 TSD_4 FROM BEAT_1 SUB_0", "TSN_4"),
    ("BOS NV_2 BAR TSN_4 TSD_4 FROM BEAT_1 SUB_0", "SUB_0"), ("BOS NV_2 BAR TSN_4 TSD_4 FROM BEAT_1 SUB_0", "BEAT_0"),
    ("BOS NV_2 BAR TSN_4 TSD_4 FROM BEAT_1 SUB_24 BEAT_1", "SUB_23"),
    ("BOS NV_2 BAR TSN_4 TSD_4 FROM BEAT_1 SUB_24 TO BEAT_1", "SUB_24"),
    ("BOS NV_2 BAR TSN_4 TSD_4 FROM BEAT_1 SUB_24 TO", "BEAT_0"),
    ("BOS NV_2 BAR TSN_4 TSD_4 BEAT_0", "BEAT_1"), ("BOS NV_2 BAR TSN_4 TSD_4 BEAT_0", "P_60"),
    ("BOS NV_2 BAR TSN_4 TSD_4 BEAT_0 SUB_0", "HOLD"), ("BOS NV_2 BAR TSN_4 TSD_4 BEAT_0 SUB_0", "SUB_1"),
    ("BOS NV_2 BAR TSN_4 TSD_4 BEAT_0 SUB_0", "BAR"), ("BOS NV_2 BAR TSN_4 TSD_4 BEAT_0 SUB_0", "PAD"),
    ("BOS NV_2 BAR TSN_4 TSD_4 BEAT_0 SUB_0 P_60", "BAR"), ("BOS NV_2 BAR TSN_4 TSD_4 BEAT_0 SUB_0 P_60", "SUB_1"),
    ("BOS NV_2 BAR TSN_4 TSD_4 BEAT_0 SUB_0 P_60", "EOS"), ("BOS NV_2 BAR TSN_4 TSD_4 BEAT_0 SUB_0 P_60", "HOLD"),
    ("BOS NV_2 BAR TSN_4 TSD_4 BEAT_0 SUB_0 P_60 P_48", "P_48"),          # a third voice token
    ("BOS NV_2 BAR TSN_4 TSD_4 BEAT_1 SUB_6 P_60 P_48", "SUB_6"),         # positions must increase
    ("BOS NV_2 BAR TSN_4 TSD_4 BEAT_1 SUB_6 P_60 P_48", "SUB_5"),
    ("BOS NV_2 BAR TSN_4 TSD_4 BEAT_1 SUB_6 P_60 P_48", "BEAT_1"),        # the beat is not repeated
    ("BOS NV_2 BAR TSN_4 TSD_4 BEAT_1 SUB_6 P_60 P_48", "BEAT_0"),
    ("BOS NV_2 BAR TSN_4 TSD_4 BEAT_1 SUB_6 P_60 P_48", "TSN_3"),
    ("BOS NV_2 BAR TSN_4 TSD_4 BEAT_1 SUB_6 P_60 P_48", "FROM"),
    ("BOS NV_2 BAR TSN_4 TSD_4 BEAT_1 SUB_6 P_60 P_48 TO", "BEAT_0"),     # TO before the last column
    ("BOS NV_2 BAR TSN_4 TSD_4 BEAT_1 SUB_6 P_60 P_48 TO BEAT_1", "SUB_6"),
    ("BOS NV_2 BAR TSN_4 TSD_4 BEAT_1 SUB_6 P_60 P_48 TO", "SUB_7"),
    ("BOS NV_2 BAR TSN_4 TSD_4 TO BEAT_0", "SUB_0"),                      # a bar of no length
    ("BOS NV_2 BAR TSN_4 TSD_4 TO BEAT_3 SUB_0", "BEAT_3"), ("BOS NV_2 BAR TSN_4 TSD_4 TO BEAT_3 SUB_0", "TO"),
    ("BOS NV_2 BAR TSN_4 TSD_4 TO BEAT_3 SUB_0", "FROM"), ("BOS NV_2 BAR TSN_4 TSD_4 TO BEAT_3 SUB_0", "P_60"),
    ("BOS NV_2 BAR TSN_4 TSD_4 BAR", "SUB_0"), ("BOS NV_2 BAR TSN_4 TSD_4 BAR", "TSD_4"),
    ("BOS NV_2 BAR TSN_4 TSD_4 BAR TSN_3", "FROM"),
    ("BOS NV_2 BAR TSN_4 TSD_4 EOS", "EOS"), ("BOS NV_2 BAR TSN_4 TSD_4 EOS", "BAR"),
    ("BOS NV_2 BAR TSN_4 TSD_4 EOS", "PAD"), ("BOS NV_2 BAR TSN_4 TSD_4 EOS", "BOS"),
    ("CONT", "CONT"), ("CONT NV_1", "EOS"), ("CONT NV_1 BAR", "BEAT_0"),
    ("CONT NV_1 BAR TSN_4 TSD_4 BEAT_0 SUB_0 REST BEAT_1 SUB_0", "HOLD"),
])
def test_push_rejects_a_disallowed_token(prefix, bad):
    st = State(ids_of(prefix))
    before = (st.n_tokens, st.complete, st.features(), allowed(st))
    with pytest.raises(ValueError) as err:
        st.push(T.token_id(bad))
    assert bad in str(err.value) and "allowed" in str(err.value)
    assert (st.n_tokens, st.complete, st.features(), allowed(st)) == before    # a refused token changes nothing


def test_push_rejects_ids_outside_the_vocabulary():
    for bad in (-1, 207, 10 ** 6):
        with pytest.raises(ValueError):
            State().push(bad)
    State().push(np.int16(BOS))                                   # numpy integers are fine
    with pytest.raises(ValueError):
        State(ids_of("BOS NV_1 EOS"))


# ----------------------------------------------------------------- features
def test_features_by_hand():
    text = """BOS NV_2 BAR TSN_3 TSD_4 FROM BEAT_2 SUB_24 BEAT_2 SUB_36 P_60 REST
              BAR BEAT_0 SUB_0 HOLD P_48 SUB_47 REST HOLD BEAT_23 SUB_5 P_108 HOLD TO BEAT_23 SUB_30 EOS PAD PAD"""
    expected = [
        (0, 0, 0), (0, 0, 0), (0, 0, 0), (0, 0, 0), (0, 0, 0),            # BOS NV BAR TSN TSD
        (0, 0, 0), (0, 3, 0), (0, 3, 25),                                 # FROM BEAT_2 SUB_24
        (0, 3, 0), (0, 3, 37), (1, 3, 37), (2, 3, 37),                    # BEAT_2 SUB_36 P_60 REST
        (0, 0, 0), (0, 1, 0), (0, 1, 1), (1, 1, 1), (2, 1, 1),            # BAR BEAT_0 SUB_0 HOLD P_48
        (0, 1, 48), (1, 1, 48), (2, 1, 48),                               # SUB_47 REST HOLD
        (0, 24, 0), (0, 24, 6), (1, 24, 6), (2, 24, 6),                   # BEAT_23 SUB_5 P_108 HOLD
        (0, 0, 0), (0, 24, 0), (0, 24, 31),                               # TO BEAT_23 SUB_30
        (0, 0, 0), (0, 0, 0), (0, 0, 0),                                  # EOS PAD PAD
    ]
    ids = ids_of(text)
    got = T.features(ids)
    assert got.dtype == np.int64 and got.shape == (len(ids), 3)
    assert [tuple(row) for row in got.tolist()] == expected
    assert [tuple(r) for r in T.features(np.array(ids, dtype=np.int16)).tolist()] == expected
    assert [tuple(r) for r in T.features(tuple(ids)).tolist()] == expected
    # a pure function of the ids: every prefix gives the prefix of the features
    for cut in range(len(ids) + 1):
        assert [tuple(r) for r in T.features(ids[:cut]).tolist()] == expected[:cut]
    st = State()
    for token, want in zip(ids[:-2], expected):
        st.push(token)
        assert st.features() == want


def test_features_edge_cases():
    empty = T.features([])
    assert empty.shape == (0, 3) and empty.dtype == np.int64
    assert T.features([PAD] * 4).tolist() == [[0, 0, 0]] * 4
    # eight voices use the whole voice channel
    ids = ids_of("CONT NV_8 BAR TSN_12 TSD_8 BEAT_5 SUB_47") + [HOLD] * 8
    assert T.features(ids)[-8:].tolist() == [[k, 6, 48] for k in range(1, 9)]
    # arbitrary token soup never fails and stays inside the channel sizes
    rng = np.random.default_rng(3)
    for _ in range(50):
        soup = rng.integers(0, T.VOCAB_SIZE, size=int(rng.integers(1, 300)))
        f = T.features(soup)
        assert f.shape == (len(soup), 3) and (f >= 0).all() and (f.max(axis=0) < np.array(T.FEATURE_SIZES)).all()
        assert (f[f[:, 1] == 0, 2] == 0).all()                    # sub is 0 wherever beat is 0
        assert (f[~T.IS_VOICE[soup], 0] == 0).all()
    for bad in ([-1], [207], [BOS, 300]):
        with pytest.raises(ValueError):
            T.features(bad)


# ---------------------------------------------------- decode, the lenient part
def test_decode_without_eos_and_cut_short():
    full = ids_of("""BOS NV_2 BAR TSN_4 TSD_4 BEAT_0 SUB_0 P_72 P_48 BEAT_2 SUB_0 P_74 HOLD
                     BAR BEAT_0 SUB_0 P_76 REST BEAT_1 SUB_0 HOLD P_50 EOS""")
    whole = ([[(F(0), F(2), 72), (F(2), F(2), 74), (F(4), F(4), 76)], [(F(0), F(4), 48), (F(5), F(3), 50)]],
             [(F(0), F(4), (4, 4), F(0)), (F(4), F(4), (4, 4), F(0))])
    assert music(T.decode(full)) == whole
    assert music(T.decode(full[:-1])) == whole
    assert music(T.decode(full + [PAD, PAD])) == whole
    # cut inside the last column, or after its position: that column is ignored
    for cut in (2, 3, 4, 5):
        got = music(T.decode(full[:-cut]))
        assert got == ([[(F(0), F(2), 72), (F(2), F(2), 74), (F(4), F(4), 76)], [(F(0), F(4), 48)]], whole[1])
    # cut right after the second BAR: the bar is there, empty, and the notes ring to its end
    assert music(T.decode(full[:14])) == ([[(F(0), F(2), 72), (F(2), F(6), 74)], [(F(0), F(8), 48)]], whole[1])
    assert music(T.decode(full[:13])) == ([[(F(0), F(2), 72), (F(2), F(2), 74)], [(F(0), F(4), 48)]], whole[1][:1])
    assert music(T.decode(ids_of("BOS NV_3 BAR TSN_6 TSD_8"))) == ([[], [], []], [(F(0), F(3), (6, 8), F(0))])
    # an unfinished FROM or TO is ignored, and so are columns beyond the bar that never got a TO
    assert music(T.decode(ids_of("BOS NV_1 BAR TSN_2 TSD_4 BAR FROM BEAT_1"))) == (
        [[]], [(F(0), F(2), (2, 4), F(0)), (F(2), F(2), (2, 4), F(0))])
    assert music(T.decode(ids_of("BOS NV_1 BAR TSN_2 TSD_4 BEAT_0 SUB_0 P_60 TO BEAT_1"))) == (
        [[(F(0), F(2), 60)]], [(F(0), F(2), (2, 4), F(0))])
    assert music(T.decode(ids_of("BOS NV_1 BAR TSN_2 TSD_4 BEAT_0 SUB_0 P_60 BEAT_3 SUB_0 P_62 SUB_24 P_64"))) == (
        [[(F(0), F(2), 60)]], [(F(0), F(2), (2, 4), F(0))])
    assert music(T.decode(ids_of("BOS NV_1 BAR TSN_2 TSD_4 BEAT_0 SUB_0 P_60 BEAT_3 SUB_0 P_62 TO BEAT_3 SUB_24"))) == (
        [[(F(0), F(3), 60), (F(3), F(1, 2), 62)]], [(F(0), F(7, 2), (2, 4), F(0))])


def test_decode_excerpt_drops_notes_held_in_from_before():
    ex = ids_of("""CONT NV_3 BAR TSN_3 TSD_4 BEAT_0 SUB_0 HOLD HOLD P_48 BEAT_1 SUB_0 HOLD REST HOLD
                   BAR BEAT_0 SUB_0 P_72 P_60 HOLD BEAT_2 SUB_24 HOLD HOLD REST""")
    score = T.decode(ex)
    assert music(score) == (
        [[(F(3), F(3), 72)], [(F(3), F(3), 60)], [(F(0), F(11, 2), 48)]],
        [(F(0), F(3), (3, 4), F(0)), (F(3), F(3), (3, 4), F(0))])
    # a voice that only ever holds has no notes at all
    assert music(T.decode(ids_of("CONT NV_1 BAR TSN_4 TSD_4 BEAT_0 SUB_0 HOLD BAR BEAT_1 SUB_0 HOLD")))[0] == [[]]


def test_decode_rejects_what_the_grammar_rejects():
    for text in ("BOS NV_2 BAR TSN_4 TSD_4 BEAT_0 SUB_0 P_60 HOLD",          # HOLD of a silent voice
                 "BOS NV_1 BAR BEAT_0 SUB_0 P_60",                           # no time signature
                 "NV_1 BAR TSN_4 TSD_4",
                 "BOS NV_1 BAR TSN_4 TSD_4 EOS BAR",
                 "BOS NV_1 BAR TSN_4 TSD_4 PAD BAR",
                 "BOS NV_1 BAR TSN_4 TSD_4 BEAT_1 SUB_0 P_60 BEAT_0 SUB_0 P_62"):
        with pytest.raises(ValueError):
            T.decode(ids_of(text))
    for text in ("", "BOS", "BOS NV_2", "CONT NV_2 BAR", "BOS NV_2 BAR TSN_4", "PAD PAD"):   # no complete bar yet
        with pytest.raises(ValueError):
            T.decode(ids_of(text))


def test_noncanonical_but_grammatical_sequences_decode():
    # a column in which nothing changes, a repeated time signature, FROM at 0, TO at the nominal end
    ids = ids_of("""BOS NV_2 BAR TSN_4 TSD_4 FROM BEAT_0 SUB_0 BEAT_0 SUB_0 P_60 REST BEAT_1 SUB_0 HOLD REST
                    TO BEAT_4 SUB_0 BAR TSN_4 TSD_4 BEAT_0 SUB_0 REST REST EOS""")
    score = T.decode(ids)
    assert music(score) == ([[(F(0), F(4), 60)], []], [(F(0), F(4), (4, 4), F(0)), (F(4), F(4), (4, 4), F(0))])
    assert names(T.encode(score)) == norm("""
        BOS NV_2 BAR TSN_4 TSD_4 BEAT_0 SUB_0 P_60 REST BAR BEAT_0 SUB_0 REST REST EOS""")


# ------------------------------------------------------------- Untokenizable
def expect_untokenizable(score, code):
    with pytest.raises(Untokenizable) as err:
        T.encode(score)
    assert err.value.code == code and str(err.value).startswith(code + ": ") and err.value.reason == str(err.value)
    assert isinstance(err.value, ValueError) and code in T.REASON_CODES
    return str(err.value)


def test_untokenizable_voices_and_pitches():
    assert "9 voices" in expect_untokenizable(make_score([[(60, 4)]] * 9), "too_many_voices")
    T.encode(make_score([[(60, 4)]] * 8))
    assert "20" in expect_untokenizable(make_score([[(60, 2), (20, 2)]]), "pitch_range")
    assert "109" in expect_untokenizable(make_score([[(60, 4)], [(109, 4)]]), "pitch_range")
    T.encode(make_score([[(21, 2), (108, 2)]]))
    # extras are not encoded, so they are not checked
    score = make_score([[(60, 4)]])
    score.voices[0].extras.append(Note(F(0), F(1, 7), 5))
    T.encode(score)


def test_untokenizable_off_lattice():
    assert "1/5" in expect_untokenizable(make_score([[(60, "1/5"), (None, "19/5")]]), "off_lattice")
    expect_untokenizable(make_score([[(None, "1/96"), (60, "383/96")]]), "off_lattice")       # onset
    expect_untokenizable(make_score([[(60, "1/32"), (None, "127/32")]]), "off_lattice")       # a 128th
    score = one_voice([Bar(F(0), F(401, 100), (4, 4)), Bar(F(401, 100), F(399, 100), (4, 4))], [(0, 4, 60)])
    expect_untokenizable(score, "off_lattice")                                                 # a bar line
    score = one_voice([Bar(F(0), F(1), (4, 4), F(299, 100)), Bar(F(1), F(4), (4, 4))], [(1, 4, 60)])
    expect_untokenizable(score, "off_lattice")                                                 # a bar offset
    T.encode(make_score([[(60, "1/48"), (62, "1/12"), (64, "1/16"), (None, "23/6")]]))


def test_untokenizable_meters():
    score = one_voice([Bar(F(0), F(4), (4, 4)), Bar(F(4), F(4), None)], [(0, 4, 60)])
    assert "bar 1" in expect_untokenizable(score, "no_meter")
    for meter in ((25, 4), (4, 3), (0, 4), (4, 64), (3, 0), (-2, 4)):
        nominal = F(4 * meter[0], meter[1]) if meter[1] else F(4)
        score = one_voice([Bar(F(0), max(nominal, F(1)), meter)], [(0, 1, 60)])
        expect_untokenizable(score, "meter_range")
    for meter in ((24, 4), (1, 32), (24, 32), (1, 1), (24, 1), (7, 16)):
        score = one_voice([Bar(F(0), F(4 * meter[0], meter[1]), meter)], [])
        assert music(T.decode(T.encode(score))) == music(score)


def test_untokenizable_positions():
    # a column at 25 quarters in an over-long 4/4 bar
    score = one_voice([Bar(F(0), F(30), (4, 4))], [(0, 25, 60), (25, 5, 62)])
    assert "25 quarters" in expect_untokenizable(score, "position_range")
    # a bar that has to state an end at 24 quarters or beyond
    for length in (24, 30):
        expect_untokenizable(one_voice([Bar(F(0), F(length), (4, 4))], [(0, 1, 60)]), "position_range")
    score = one_voice([Bar(F(0), F(24) - F(1, 48), (4, 4))], [(0, 1, 60), (F(1150, 48), F(1, 48), 62)])
    assert names(T.encode(score)).endswith("BEAT_23 SUB_46 P_62 TO BEAT_23 SUB_47 EOS")
    assert music(T.decode(T.encode(score))) == music(score)
    # a bar that starts at 24 quarters or beyond, or before 0
    expect_untokenizable(one_voice([Bar(F(0), F(4), (4, 4), F(24))], []), "position_range")
    expect_untokenizable(one_voice([Bar(F(0), F(4), (4, 4), F(-1))], []), "position_range")
    # a complete bar of exactly 24 quarters is fine, with a column on its last tick
    for meter in ((24, 4), (12, 2), (6, 1)):
        score = one_voice([Bar(F(0), F(24), meter), Bar(F(24), F(24), meter)],
                          [(0, 24, 60), (F(48) - F(1, 48), F(1, 48), 62)])
        ids = T.encode(score)
        assert names(ids).endswith("BAR BEAT_0 SUB_0 REST BEAT_23 SUB_47 P_62 EOS")
        assert music(T.decode(ids)) == music(score)
    # a longer bar is fine as long as nothing has to be stated at 24 quarters or later
    score = one_voice([Bar(F(0), F(48), (24, 2))], [(0, 30, 60)])
    expect_untokenizable(score, "position_range")                # the note stops at 30
    score = one_voice([Bar(F(0), F(48), (24, 2)), Bar(F(48), F(48), (24, 2))], [(0, 48, 60), (48, 20, 62)])
    assert names(T.encode(score)) == norm("""
        BOS NV_1 BAR TSN_24 TSD_2 BEAT_0 SUB_0 P_60 BAR BEAT_0 SUB_0 P_62 BEAT_20 SUB_0 REST EOS""")
    assert music(T.decode(T.encode(score))) == music(score)


def test_untokenizable_invalid_score():
    score = make_score([[(60, 4)]])
    score.voices[0].notes.append(Note(F(2), F(1), 62))           # overlaps
    assert "overlaps" in expect_untokenizable(score, "invalid_score")
    expect_untokenizable(Score("x", [], [Bar(F(0), F(4), (4, 4))]), "invalid_score")
    expect_untokenizable(Score("x", [Voice("v")], []), "invalid_score")
    # the exception survives pickling with its code
    import pickle
    err = pickle.loads(pickle.dumps(Untokenizable("pitch_range", "voice 0")))
    assert err.code == "pitch_range" and str(err) == "pitch_range: voice 0"
    assert str(Untokenizable("no_meter")) == "no_meter"


# ----------------------------------------------------------- describe & bars
def test_describe_and_bar_starts():
    score = make_score([[(67, 1), (72, "1/2"), (74, "7/2"), (76, 2)], [(None, 1), (48, 6)]], pickup=1)
    score = Score("t", score.voices, score.bars[:-1] + [Bar(F(5), F(2), (4, 4))])
    ids = T.encode(score)
    text = T.describe(ids + [PAD, PAD, PAD])
    assert text.splitlines() == [
        "BOS NV_2",
        "   0 @2: BAR TSN_4 TSD_4 | FROM BEAT_3 SUB_0 | BEAT_3 SUB_0 P_67 REST",
        "   1 @12: BAR | BEAT_0 SUB_0 P_72 P_48 | SUB_24 P_74 HOLD",
        "   2 @20: BAR | BEAT_0 SUB_0 P_76 HOLD | TO BEAT_2 SUB_0",
        "EOS",
        "PAD*3",
    ]
    # the token names can be read back from the dump
    words = []
    for line in T.describe(ids).splitlines():
        if ":" in line:
            line = line.split(":", 1)[1]
        words += [w for w in line.split() if w != "|"]
    assert words == names(ids).split()
    assert T.bar_starts(ids) == [2, 12, 20] == T.bar_starts(np.array(ids, dtype=np.int16))
    assert T.bar_starts([]) == [] and T.bar_starts([BOS, T.nv_token(1)]) == []
    assert T.describe([]) == "" and T.describe([PAD]) == "PAD"
    assert T.describe([BOS, 250, 3]) == "BOS ?250 CONT"            # never fails, whatever the ids
    assert len(T.describe(T.excerpt(ids, 1, 100)).splitlines()) == 4


# ------------------------------------------------------------ corpus script
def test_roundtrip_corpus_script(tmp_path):
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    script = os.path.join(repo, "scripts", "roundtrip_corpus.py")
    rng = random.Random(11)
    for source, count in (("one", 6), ("two", 4)):
        (tmp_path / source).mkdir()
        for i in range(count):
            random_score(rng, f"{source}{i}").save(str(tmp_path / source / f"piece{i}.json.gz"))
    make_score([[(60, "1/5"), (None, "19/5")]]).save(str(tmp_path / "one" / "fifth.json.gz"))
    make_score([[(60, 4)]] * 9).save(str(tmp_path / "two" / "nine.json.gz"))
    (tmp_path / "report.tsv").write_text("not a score\n")

    def run(*extra):
        # -I: no PYTHONPATH and no script directory on sys.path; the script must find src itself
        done = subprocess.run([sys.executable, "-I", script, str(tmp_path), *extra],
                              capture_output=True, text=True, cwd=str(tmp_path))
        return done.returncode, done.stdout, done.stderr

    code, out, err = run("--list")
    assert code == 0, err
    lines = [line.split() for line in out.splitlines()]
    at = next(i for i, words in enumerate(lines) if words[:1] == ["source"] and "rt_exact" in words)
    assert lines[at] == ["source", "pieces", "tokenizable", "%", "rt_exact", "rt_not_exact", "errors",
                         "too_many_voices", "off_lattice"]
    assert lines[at + 1] == ["one", "7", "6", "85.7", "6", "0", "0", ".", "1"]
    assert lines[at + 2] == ["two", "5", "4", "80.0", "4", "0", "0", "1", "."]
    assert lines[at + 3] == ["TOTAL", "12", "10", "83.3", "10", "0", "0", "1", "1"]
    assert "one/fifth: off_lattice:" in out and "two/nine: too_many_voices:" in out
    assert "piece_med" in out and "col_p90" in out and "FROM/TO" in out

    code, out, err = run("--sources", "two")
    assert code == 0 and ["one"] not in [line.split()[:1] for line in out.splitlines()]
    (tmp_path / "two" / "broken.json.gz").write_bytes(b"junk")
    code, out, err = run()
    assert code == 1 and "two/broken: load failed" in out
    code, out, err = run("--sources", "three")
    assert code == 2 and "no such source" in err
