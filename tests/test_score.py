from fractions import Fraction as F

import pytest

from cpoint.score import Bar, Note, Score, Voice, frac, make_score, to_ticks


def two_voice():
    # top: C5 quarter, D5 half (tied over nothing), rest quarter | E5 whole
    # bottom: rest half, G3 half | C3 whole
    return make_score([
        [(72, 1), (74, 2), (None, 1), (76, 4)],
        [(None, 2), (55, 2), (48, 4)],
    ])


def test_make_score_and_validate():
    s = two_voice()
    assert s.n_voices == 2
    assert s.duration == 8
    assert [b.onset for b in s.bars] == [0, 4]
    assert [n.pitch for n in s.voices[0].notes] == [72, 74, 76]
    assert s.voices[1].notes[0].onset == 2


def test_slices_cover_the_piece_and_mark_onsets():
    s = two_voice()
    sl = s.slices()
    assert sl[0].start == 0 and sl[-1].end == s.duration
    assert all(a.end == b.start for a, b in zip(sl, sl[1:]))
    assert [(x.start, x.pitches, x.onsets) for x in sl] == [
        (F(0), (72, None), (True, False)),
        (F(1), (74, None), (True, False)),
        (F(2), (74, 55), (False, True)),
        (F(3), (None, 55), (False, False)),
        (F(4), (76, 48), (True, True)),
    ]


def test_repeated_pitch_is_two_onsets():
    s = make_score([[(60, 1), (60, 1), (None, 2)]])
    sl = s.slices()
    assert [x.onsets[0] for x in sl[:2]] == [True, True]


def test_metric_position_with_pickup():
    s = make_score([[(67, 1), (72, 4), (71, 4)]], meter=(4, 4), pickup=1)
    assert [b.length for b in s.bars] == [1, 4, 4]
    assert s.bars[0].offset == 3
    assert s.metric_position(F(0)) == (0, F(3))
    assert s.metric_position(F(1)) == (1, F(0))
    assert s.metric_position(F(7, 2)) == (1, F(5, 2))


def test_json_round_trip(tmp_path):
    s = make_score([[(72, "1/3"), (74, "2/3"), (76, 3)], [(48, 4)]])
    s.voices[0].notes[0] = Note(F(0), F(1, 3), 72, tpc=0, fermata=True, ornament="t")
    s.keys.append((F(0), 0, "major"))
    s.key_signatures.append((F(0), 0))
    s.meta["grace_notes_dropped"] = 2
    for name in ("x.json", "x.json.gz"):
        p = tmp_path / name
        s.save(str(p))
        t = Score.load(str(p))
        assert t.to_dict() == s.to_dict()
        assert t.voices[0].notes[0] == s.voices[0].notes[0]
        assert t.bars == s.bars


def test_lattice():
    assert make_score([[(60, "1/12"), (62, "1/16"), (None, "185/48")]]).fits_lattice()
    assert not make_score([[(60, "1/5"), (None, "19/5")]]).fits_lattice()
    assert to_ticks(F(1, 16)) == 3
    with pytest.raises(ValueError):
        to_ticks(F(1, 5))


def test_transpose():
    s = make_score([[(60, 4)]])
    s.voices[0].notes[0] = Note(F(0), F(4), 60, tpc=0)
    up = s.transpose(7, tpc_shift=1)
    assert up.voices[0].notes[0].pitch == 67 and up.voices[0].notes[0].tpc == 1
    assert s.transpose(3).voices[0].notes[0].tpc is None
    assert s.voices[0].notes[0].pitch == 60


def test_validate_rejects_overlap_and_gaps():
    s = make_score([[(60, 4)]])
    s.voices[0].notes.append(Note(F(2), F(1), 62))
    with pytest.raises(ValueError):
        s.validate()
    bad = Score("x", [Voice("v", [Note(F(0), F(1), 60)])], [Bar(F(0), F(4)), Bar(F(5), F(4))])
    with pytest.raises(ValueError):
        bad.validate()


def test_frac():
    assert frac("3/2") == F(3, 2) and frac(2) == 2 and frac([1, 3]) == F(1, 3)
    with pytest.raises(TypeError):
        frac(0.5)
