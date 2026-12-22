"""Tests of the MIDI writer (cpoint.midi). The files are read back with mido where it is installed."""
import struct
from fractions import Fraction as F

import pytest

from cpoint import midi
from cpoint.midi import midi_bytes, resolution_for, score_to_events, write_midi
from cpoint.score import Bar, Note, Score, Voice, make_score

try:
    import mido
except ImportError:          # dev-only dependency: the tests that read files back are skipped without it
    mido = None

needs_mido = pytest.mark.skipif(mido is None, reason="mido is not installed")


# ------------------------------------------------------------------- helpers
def read(path):
    return mido.MidiFile(str(path))


def absolute(track):
    """[(tick, message)] of a mido track."""
    out, now = [], 0
    for msg in track:
        now += msg.time
        out.append((now, msg))
    return out


def notes_read(track):
    """Sorted (onset tick, end tick, pitch) of a mido track; every note on must be closed by its note off."""
    sounding, out = {}, []
    for tick, msg in absolute(track):
        if msg.type == "note_on" and msg.velocity > 0:
            assert msg.note not in sounding, f"pitch {msg.note} struck again at {tick} while it sounds"
            sounding[msg.note] = tick
        elif msg.type == "note_off" or msg.type == "note_on":
            out.append((sounding.pop(msg.note), tick, msg.note))
    assert not sounding
    return sorted(out)


def notes_written(voice, tpq):
    """What the track of a voice must hold, in ticks; fails if a time is not a whole tick."""
    out = []
    for n in voice.notes:
        on, off = n.onset * tpq, n.end * tpq
        assert on.denominator == 1 and off.denominator == 1
        out.append((int(on), int(off), n.pitch))
    return sorted(out)


def check_file(path, score, tpq=480, program=19):
    """The file parses and holds exactly the score: one track per voice with its notes, and the bars' meters."""
    mid = read(path)
    assert mid.type == 1 and mid.ticks_per_beat == tpq
    assert len(mid.tracks) == 1 + score.n_voices
    end = int(score.duration * tpq)
    channels = []
    for voice, track in zip(score.voices, mid.tracks[1:]):
        assert notes_read(track) == notes_written(voice, tpq)
        events = absolute(track)
        assert events[-1][1].type == "end_of_track" and events[-1][0] == end
        assert [m.name for _, m in events if m.type == "track_name"] == [voice.name]
        programs = [(t, m) for t, m in events if m.type == "program_change"]
        assert len(programs) == 1 and programs[0][0] == 0 and programs[0][1].program == program
        used = {m.channel for _, m in events if hasattr(m, "channel")}
        assert len(used) == 1                       # the program change and every note on one channel
        channels.append(used.pop())
        # note offs before note ons within a moment
        for (t1, m1), (t2, m2) in zip(events, events[1:]):
            if t1 == t2 and m2.type == "note_off":
                assert m1.type != "note_on"
    assert len(set(channels)) == min(len(channels), 15) and 9 not in channels
    first = absolute(mid.tracks[0])
    assert not [m for _, m in first if m.type in ("note_on", "note_off", "program_change")]
    assert first[-1][1].type == "end_of_track" and first[-1][0] == end
    signatures = [(t, m.numerator, m.denominator) for t, m in first if m.type == "time_signature"]
    expected, meter = [], None
    for bar in score.bars:
        if bar.meter != meter:
            meter = bar.meter
            expected.append((int(bar.onset * tpq), meter[0], meter[1]))
    assert signatures == expected
    return mid


def two_voices():
    return make_score([[(72, 1), (74, 1), (76, 2), (None, 1), (77, 3)],
                       [(60, 2), (60, 2), (55, 4)]], names=["soprano", "bass"])


# --------------------------------------------------------------------- tests
@needs_mido
def test_written_file_parses_and_holds_the_notes(tmp_path):
    score = two_voices()
    path = tmp_path / "a.mid"
    assert write_midi(score, path) == 480
    mid = check_file(path, score)
    first = absolute(mid.tracks[0])
    tempos = [(t, m.tempo) for t, m in first if m.type == "set_tempo"]
    assert tempos == [(0, round(60_000_000 / 72))]
    assert [m.name for _, m in first if m.type == "track_name"] == ["test"]       # the piece id
    assert abs(mid.length - 8 * 60 / 72) < 1e-5       # 8 quarters at 72 per minute; whole microseconds per quarter
    assert [m.velocity for m in mid.tracks[1] if m.type == "note_on"] == [80] * 4
    # a str path works as well, and the same score gives the same bytes
    assert write_midi(score, str(tmp_path / "b.mid")) == 480
    assert (tmp_path / "b.mid").read_bytes() == path.read_bytes() == midi_bytes(score)[1]


@needs_mido
def test_tempo_and_program(tmp_path):
    score = two_voices()
    for program, tempo in ((midi.HARPSICHORD, 120), (midi.PIANO, 54.5), (127, 300)):
        path = tmp_path / f"p{program}.mid"
        write_midi(score, path, tempo_bpm=tempo, program=program)
        mid = check_file(path, score, program=program)
        assert [m.tempo for m in mid.tracks[0] if m.type == "set_tempo"] == [round(60_000_000 / tempo)]
    assert (midi.CHURCH_ORGAN, midi.HARPSICHORD, midi.PIANO) == (19, 6, 0)


@needs_mido
def test_repeated_pitch_gets_its_note_off_first(tmp_path):
    score = make_score([[(60, 1), (60, 1), (60, F(1, 2)), (60, F(3, 2))], [(48, 2), (48, 2)]])
    path = tmp_path / "rep.mid"
    write_midi(score, path)
    mid = check_file(path, score)        # notes_read fails if a pitch is struck while it still sounds
    kinds = [(t, m.type) for t, m in absolute(mid.tracks[1]) if m.type in ("note_on", "note_off")]
    assert kinds == [(0, "note_on"), (480, "note_off"), (480, "note_on"), (960, "note_off"), (960, "note_on"),
                     (1200, "note_off"), (1200, "note_on"), (1920, "note_off")]
    assert all(m.velocity > 0 for m in mid.tracks[1] if m.type == "note_on")      # real note offs, not velocity 0


@needs_mido
def test_pickup_bar(tmp_path):
    # one quarter of pickup, then two bars of 3/4
    score = make_score([[(67, 1), (72, 2), (71, 1), (72, 3)], [(None, 1), (48, 3), (43, 2), (48, 1)]],
                       meter=(3, 4), pickup=1)
    assert [(b.onset, b.length, b.offset) for b in score.bars] == [(0, 1, 2), (1, 3, 0), (4, 3, 0)]
    path = tmp_path / "pickup.mid"
    write_midi(score, path)
    mid = check_file(path, score)        # one 3/4 signature at tick 0, the notes at their own times
    assert notes_read(mid.tracks[1])[:2] == [(0, 480, 67), (480, 1440, 72)]
    assert notes_read(mid.tracks[2])[0] == (480, 1920, 48)                        # the bass enters after the pickup


@needs_mido
def test_meter_changes(tmp_path):
    bars = [Bar(F(0), F(4), (4, 4)), Bar(F(4), F(4), (4, 4)), Bar(F(8), F(3), (3, 4)), Bar(F(11), F(3), (6, 8)),
            Bar(F(14), F(3), (6, 8)), Bar(F(17), F(6), (3, 2)), Bar(F(23), F(3, 4), (3, 16)),
            Bar(F(95, 4), F(4), (4, 4))]
    notes = [Note(F(0), F(8), 60), Note(F(8), F(3), 62), Note(F(11), F(3, 2), 64), Note(F(25, 2), F(9, 2), 65),
             Note(F(17), F(6), 67), Note(F(23), F(1, 4), 69), Note(F(93, 4), F(1, 2), 71), Note(F(95, 4), F(4), 72)]
    score = Score("meters", [Voice("line", notes)], bars)
    score.validate()
    path = tmp_path / "meters.mid"
    write_midi(score, path)
    mid = check_file(path, score)
    signatures = [(t, m.numerator, m.denominator, m.clocks_per_click, m.notated_32nd_notes_per_beat)
                  for t, m in absolute(mid.tracks[0]) if m.type == "time_signature"]
    assert signatures == [(0, 4, 4, 24, 8), (3840, 3, 4, 24, 8), (5280, 6, 8, 36, 8), (8160, 3, 2, 48, 8),
                          (11040, 3, 16, 6, 8), (11400, 4, 4, 24, 8)]


def test_meters_midi_cannot_state_are_left_out():
    bars = [Bar(F(0), F(2), None), Bar(F(2), F(2), (2, 4)), Bar(F(4), F(10, 3), (5, 6)), Bar(F(22, 3), F(2), (2, 4))]
    score = Score("odd", [Voice("v", [Note(F(0), F(2), 60)])], bars)
    tpq, tracks = score_to_events(score)
    assert tpq == 480
    signatures = [(t, data) for t, data in tracks[0] if data[:2] == b"\xff\x58"]
    assert signatures == [(960, b"\xff\x58\x04\x02\x02\x18\x08"), (3520, b"\xff\x58\x04\x02\x02\x18\x08")]


@needs_mido
def test_triplets_and_64ths(tmp_path):
    third, sixth, sf = F(1, 3), F(1, 6), F(1, 16)           # triplet eighth, triplet sixteenth, 64th
    top = [(72, third), (74, third), (76, third), (77, sixth), (76, sixth), (74, sixth), (72, F(1, 2)),
           (71, sf), (72, sf), (74, sf), (76, sf), (77, F(1, 4) + F(1, 2)), (79, 1)]
    low = [(48, F(2, 3)), (None, third), (50, F(1, 12)), (52, F(1, 12)), (53, F(5, 6)), (55, F(1, 48)),
           (None, F(47, 48)), (43, 1)]
    score = make_score([top, low])
    path = tmp_path / "fine.mid"
    assert write_midi(score, path) == 480                   # the whole 1/48 lattice fits 480 ticks
    mid = check_file(path, score)
    assert notes_read(mid.tracks[1])[:4] == [(0, 160, 72), (160, 320, 74), (320, 480, 76), (480, 560, 77)]
    assert (960, 990, 71) in notes_read(mid.tracks[1]) and (960, 970, 55) in notes_read(mid.tracks[2])


@needs_mido
def test_resolution_is_raised_when_a_time_is_not_a_whole_tick(tmp_path):
    # a 256th (1/64 quarter) needs 960; a septuplet needs 3360
    for durations, want in (([F(1, 64), F(63, 64)], 960), ([F(1, 7)] * 7, 3360), ([F(1, 64), F(1, 7), F(1, 3)], 6720)):
        score = make_score([[(60 + i, d) for i, d in enumerate(durations)], [(48, 1)]])
        assert resolution_for(score) == want
        path = tmp_path / f"r{want}.mid"
        assert write_midi(score, path) == want
        check_file(path, score, tpq=want)
    # a resolution that already fits is kept, whatever it is; one that does not becomes a multiple of 480
    triplets = make_score([[(60, F(1, 3)), (62, F(1, 3)), (64, F(1, 3)), (65, 3)]])
    for asked, want in ((96, 96), (3, 3), (960, 960), (100, 480), (64, 480), (1000, 480)):
        assert resolution_for(triplets, asked) == want
        assert write_midi(triplets, tmp_path / "t.mid", ticks_per_quarter=asked) == want
        check_file(tmp_path / "t.mid", triplets, tpq=want)


def test_resolution_limits():
    with pytest.raises(ValueError, match="32767"):
        resolution_for(make_score([[(60, F(1, 101)), (62, F(100, 101))]]))        # would need 48480
    plain = make_score([[(60, 4)]])
    for bad in (0, -480, 40000, 480.5):
        with pytest.raises(ValueError, match="ticks_per_quarter"):
            write_midi(plain, "unused.mid", ticks_per_quarter=bad)
    assert resolution_for(plain, 1) == 1 and resolution_for(plain, 32767) == 32767


@needs_mido
def test_six_voices_and_more_than_nine(tmp_path):
    six = make_score([[(84 - 7 * v, 2), (83 - 7 * v, 1), (None, F(1, 2)), (81 - 7 * v, F(1, 2))] for v in range(6)],
                     names=["cantus", "altus", "quintus", "tenor", "sextus", "bassus"])
    path = tmp_path / "six.mid"
    write_midi(six, path)
    mid = check_file(path, six)
    assert [next(m.channel for m in t if m.type == "note_on") for t in mid.tracks[1:]] == [0, 1, 2, 3, 4, 5]

    twelve = make_score([[(90 - 4 * v, 1), (91 - 4 * v, 3)] for v in range(12)])
    write_midi(twelve, path)
    mid = check_file(path, twelve)
    channels = [next(m.channel for m in t if m.type == "note_on") for t in mid.tracks[1:]]
    assert channels == [0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12]                   # channel 10 (index 9) is skipped
    assert [midi.channel_of(v) for v in (8, 9, 14, 15, 16)] == [8, 10, 15, 0, 1]


@needs_mido
def test_silent_voice_empty_names_and_a_long_piece(tmp_path):
    score = Score("", [Voice("", [Note(F(0), F(300), 60), Note(F(300), F(100), 62)]), Voice("Bäss", [])],
                  [Bar(F(k * 4), F(4), (4, 4)) for k in range(100)])
    path = tmp_path / "long.mid"
    write_midi(score, path)
    mid = read(path)
    assert notes_read(mid.tracks[1]) == [(0, 144000, 60), (144000, 192000, 62)]   # delta times above two bytes
    assert notes_read(mid.tracks[2]) == []
    assert [[m.name for m in t if m.type == "track_name"] for t in mid.tracks] == [[], ["voice 1"], ["Bäss"]]
    assert all(absolute(t)[-1][0] == 192000 for t in mid.tracks)


@needs_mido
def test_decoded_tokens_render(tmp_path):
    # what scripts/render_samples.py does: tokens -> Score -> file
    from cpoint import tokens

    original = make_score([[(67, 1), (72, F(3, 2)), (71, F(1, 2)), (72, 1), (None, 1), (74, 3)],
                           [(None, 1), (48, 2), (50, F(1, 3)), (52, F(1, 3)), (53, F(1, 3)), (55, 4)]],
                          meter=(3, 4), pickup=1)
    score = tokens.decode(tokens.encode(original))
    path = tmp_path / "decoded.mid"
    write_midi(score, path)
    check_file(path, score)
    assert notes_read(read(path).tracks[2]) == notes_written(original.voices[1], 480)


def test_file_structure_without_mido(tmp_path):
    """The chunks by hand: header, track count, lengths, and every track ending with end-of-track."""
    score = two_voices()
    path = tmp_path / "raw.mid"
    tpq = write_midi(score, path)
    data = path.read_bytes()
    assert data[:8] == b"MThd\x00\x00\x00\x06"
    fmt, n_tracks, division = struct.unpack(">HHH", data[8:14])
    assert (fmt, n_tracks, division) == (1, 3, tpq)
    pos, bodies = 14, []
    while pos < len(data):
        assert data[pos:pos + 4] == b"MTrk"
        (length,) = struct.unpack(">I", data[pos + 4:pos + 8])
        bodies.append(data[pos + 8:pos + 8 + length])
        pos += 8 + length
    assert pos == len(data) and len(bodies) == 3
    assert all(body.endswith(b"\xff\x2f\x00") for body in bodies)
    # the first voice track, byte for byte: name, program 19 on channel 0, then the notes
    assert bodies[1] == (b"\x00\xff\x03\x07soprano" b"\x00\xc0\x13"
                         b"\x00\x90\x48\x50" b"\x83\x60\x80\x48\x40" b"\x00\x90\x4a\x50" b"\x83\x60\x80\x4a\x40"
                         b"\x00\x90\x4c\x50" b"\x87\x40\x80\x4c\x40" b"\x83\x60\x90\x4d\x50" b"\x8b\x20\x80\x4d\x40"
                         b"\x00\xff\x2f\x00")
    # the second voice is on channel 1
    assert bodies[2].startswith(b"\x00\xff\x03\x04bass" b"\x00\xc1\x13" b"\x00\x91\x3c\x50")


def test_score_to_events_matches_the_score():
    score = two_voices()
    tpq, tracks = score_to_events(score, tempo_bpm=60, program=0, velocity=100)
    assert tpq == 480 and len(tracks) == 3
    assert tracks[0] == [(0, b"\xff\x03\x04test"), (0, b"\xff\x51\x03\x0f\x42\x40"),
                         (0, b"\xff\x58\x04\x04\x02\x18\x08"), (3840, b"\xff\x2f\x00")]
    for ch, (voice, track) in enumerate(zip(score.voices, tracks[1:])):
        assert all(a[0] <= b[0] for a, b in zip(track, track[1:]))               # times never go back
        ons = [(t, d[1]) for t, d in track if d[0] == 0x90 | ch]
        offs = [(t, d[1]) for t, d in track if d[0] == 0x80 | ch]
        assert ons == [(int(n.onset * 480), n.pitch) for n in voice.notes]
        assert offs == [(int(n.end * 480), n.pitch) for n in voice.notes]
        assert all(d[2] == 100 for t, d in track if d[0] == 0x90 | ch)
        assert track[1] == (0, bytes([0xC0 | ch, 0])) and track[-1] == (3840, b"\xff\x2f\x00")


def test_bad_arguments_and_invalid_scores(tmp_path):
    score = two_voices()
    for kwargs in ({"tempo_bpm": 0}, {"tempo_bpm": -3}, {"tempo_bpm": 1}, {"program": 128}, {"program": -1},
                   {"program": 1.5}, {"velocity": 0}, {"velocity": 128}):
        with pytest.raises(ValueError):
            write_midi(score, tmp_path / "bad.mid", **kwargs)
    assert not (tmp_path / "bad.mid").exists()                                   # nothing is written on an error
    overlapping = Score("x", [Voice("v", [Note(F(0), F(2), 60), Note(F(1), F(2), 62)])], [Bar(F(0), F(4), (4, 4))])
    with pytest.raises(ValueError, match="overlaps"):
        write_midi(overlapping, tmp_path / "bad.mid")
    with pytest.raises(ValueError, match="no bars"):
        write_midi(Score("x", [Voice("v")], []), tmp_path / "bad.mid")
