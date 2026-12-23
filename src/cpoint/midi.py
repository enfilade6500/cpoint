"""Standard MIDI File writer for a :class:`~cpoint.score.Score`. Standard library only.

``write_midi`` writes a format 1 file: a first track with the tempo and the
time signatures of ``score.bars``, then one track per voice (top voice first),
each on its own channel, named after the voice and set to one General MIDI
program.

Time is exact. Every bar line and every note start and end of the score is a
whole number of ticks in the file. If that is not so at the resolution asked
for, the smallest multiple of 480 ticks per quarter at which it is so is used
instead; ``write_midi`` returns the resolution it used. Only the tempo is
rounded (to a whole number of microseconds per quarter, as the format demands).

What is written and what is not:

* ``Voice.notes`` only. ``Voice.extras`` (chord notes removed from a line),
  spelling, fermatas and ornaments are not written.
* A time signature is written at the first bar and at every bar whose meter
  differs from the previous bar's, at the bar's start. A file has no way to say
  that a bar is a pickup or is otherwise shorter or longer than its meter, so a
  program that draws bar lines from the file draws them one nominal measure
  apart from the last time signature. A meter the format cannot state (a
  denominator that is not a power of two, a numerator above 255) and a bar
  without a meter write nothing.
* A note ends exactly where it ends in the score, and in every track the note
  ends of a moment come before its note starts, so a repeated pitch is struck
  again.
* Every track ends at the end of the score.
"""
from __future__ import annotations

import math
import os
from fractions import Fraction
from typing import List, Optional, Tuple, Union

from .score import Score

__all__ = ["write_midi", "midi_bytes", "score_to_events", "resolution_for", "channel_of",
           "BASE_RESOLUTION", "MAX_RESOLUTION", "PERCUSSION_CHANNEL", "CHURCH_ORGAN", "HARPSICHORD", "PIANO",
           "SQUARE_LEAD"]

BASE_RESOLUTION = 480        # ticks per quarter; finer resolutions are multiples of this
MAX_RESOLUTION = 0x7FFF      # the header gives the resolution 15 bits
PERCUSSION_CHANNEL = 9       # "channel 10" counted from one: never used for a voice
CHURCH_ORGAN, HARPSICHORD, PIANO = 19, 6, 0   # General MIDI programs, counted from zero
SQUARE_LEAD = 80                              # the sound the listening scripts use: sustained, few overtones

#: One event of a track: ``(time in ticks from the start of the piece, the event's bytes)``.
Event = Tuple[int, bytes]

_MAX_DELTA = 0x0FFFFFFF      # largest value a variable-length quantity holds


def channel_of(voice_index: int) -> int:
    """Channel (0..15) of a voice: 0..8, then 10..15; a sixteenth voice starts again at 0."""
    ch = voice_index % 15
    return ch if ch < PERCUSSION_CHANNEL else ch + 1


def resolution_for(score: Score, ticks_per_quarter: int = BASE_RESOLUTION) -> int:
    """Ticks per quarter ``write_midi`` uses for this score.

    ``ticks_per_quarter`` itself if every bar line and note boundary of the
    score is a whole number of ticks at it, else the smallest multiple of 480
    at which they all are. ``ValueError`` if that exceeds what the file format
    can state (32767).
    """
    if not 1 <= int(ticks_per_quarter) <= MAX_RESOLUTION or int(ticks_per_quarter) != ticks_per_quarter:
        raise ValueError(f"ticks_per_quarter must be a whole number in 1..{MAX_RESOLUTION}, got {ticks_per_quarter!r}")
    den = 1
    for bar in score.bars:
        den = math.lcm(den, Fraction(bar.onset).denominator, Fraction(bar.end).denominator)
    for voice in score.voices:
        for note in voice.notes:
            den = math.lcm(den, Fraction(note.onset).denominator, Fraction(note.end).denominator)
    if ticks_per_quarter % den == 0:
        return int(ticks_per_quarter)
    tpq = math.lcm(BASE_RESOLUTION, den)
    if tpq > MAX_RESOLUTION:
        raise ValueError(f"the score needs {tpq} ticks per quarter for exact times (its times are multiples of "
                         f"1/{den} quarter); a MIDI file holds at most {MAX_RESOLUTION}")
    return tpq


def _ticks(x: Fraction, tpq: int) -> int:
    t = Fraction(x) * tpq
    if t.denominator != 1:      # cannot happen after resolution_for
        raise ValueError(f"{x} quarters is not a whole number of ticks at {tpq} per quarter")
    return t.numerator


def _vlq(n: int) -> bytes:
    """Variable-length quantity: 7 bits per byte, the high bit set on all but the last."""
    if not 0 <= n <= _MAX_DELTA:
        raise ValueError(f"{n} ticks do not fit in a MIDI delta time")
    out = [n & 0x7F]
    n >>= 7
    while n:
        out.append(0x80 | (n & 0x7F))
        n >>= 7
    return bytes(reversed(out))


def _meta(kind: int, data: bytes) -> bytes:
    return bytes([0xFF, kind]) + _vlq(len(data)) + data


def _text(kind: int, text: str) -> bytes:
    return _meta(kind, text.encode("latin-1", "replace"))


def _time_signature(meter: Optional[Tuple[int, int]]) -> Optional[bytes]:
    """The time-signature event of a meter, or None if the format cannot state it."""
    if meter is None:
        return None
    n, d = int(meter[0]), int(meter[1])
    if not 1 <= n <= 255 or d < 1 or d & (d - 1):
        return None
    clocks = 96 // d if 96 % d == 0 else 24            # MIDI clocks per metronome click: one beat ...
    if n % 3 == 0 and n >= 6 and 3 * clocks <= 255:    # ... which in compound meters is three units
        clocks *= 3
    return _meta(0x58, bytes([n, d.bit_length() - 1, clocks, 8]))


_END_OF_TRACK = _meta(0x2F, b"")
# order of the events of one moment within a track
_R_HEAD, _R_OFF, _R_ON = 0, 1, 2


def score_to_events(score: Score, tempo_bpm: float = 72, program: int = CHURCH_ORGAN,
                    ticks_per_quarter: int = BASE_RESOLUTION, velocity: int = 80) -> Tuple[int, List[List[Event]]]:
    """``(ticks per quarter, tracks)``: what ``write_midi`` writes, before it is packed into bytes.

    Each track is a list of ``(time in ticks, event bytes)`` in file order and
    ends with the end-of-track event at the end of the score. Track 0 holds
    the tempo and the time signatures, track ``1 + i`` voice ``i``. Raises
    ``ValueError`` for a score that fails ``Score.validate()`` and for
    arguments out of range.
    """
    score.validate()
    if not tempo_bpm > 0:
        raise ValueError(f"tempo_bpm must be positive, got {tempo_bpm!r}")
    usec = int(round(60_000_000 / tempo_bpm))
    if not 1 <= usec <= 0xFFFFFF:
        raise ValueError(f"tempo_bpm={tempo_bpm!r} is outside what a MIDI file can state (about 3.6 to 60 million)")
    if not 0 <= int(program) <= 127 or int(program) != program:
        raise ValueError(f"program must be a General MIDI program number 0..127, got {program!r}")
    if not 1 <= int(velocity) <= 127 or int(velocity) != velocity:
        raise ValueError(f"velocity must be in 1..127, got {velocity!r}")
    tpq = resolution_for(score, ticks_per_quarter)
    end = _ticks(score.duration, tpq)

    conductor: List[Event] = []
    title = score.title or score.piece_id
    if title:
        conductor.append((0, _text(0x03, title)))
    conductor.append((0, _meta(0x51, usec.to_bytes(3, "big"))))
    meter: Optional[Tuple[int, int]] = None
    for bar in score.bars:
        bar_meter = None if bar.meter is None else (int(bar.meter[0]), int(bar.meter[1]))
        if bar_meter != meter:
            meter = bar_meter
            event = _time_signature(meter)
            if event is not None:
                conductor.append((_ticks(bar.onset, tpq), event))
    conductor.append((end, _END_OF_TRACK))
    tracks = [conductor]

    for vi, voice in enumerate(score.voices):
        ch = channel_of(vi)
        ranked: List[Tuple[int, int, bytes]] = [
            (0, _R_HEAD, _text(0x03, voice.name or f"voice {vi + 1}")),
            (0, _R_HEAD, bytes([0xC0 | ch, int(program)])),
        ]
        for note in voice.notes:
            ranked.append((_ticks(note.onset, tpq), _R_ON, bytes([0x90 | ch, note.pitch, int(velocity)])))
            ranked.append((_ticks(note.end, tpq), _R_OFF, bytes([0x80 | ch, note.pitch, 64])))
        ranked.sort(key=lambda e: (e[0], e[1]))          # stable: equal keys keep the order above
        track = [(t, data) for t, _, data in ranked]
        track.append((end, _END_OF_TRACK))
        tracks.append(track)
    return tpq, tracks


def _chunk(tag: bytes, body: bytes) -> bytes:
    return tag + len(body).to_bytes(4, "big") + body


def midi_bytes(score: Score, tempo_bpm: float = 72, program: int = CHURCH_ORGAN,
               ticks_per_quarter: int = BASE_RESOLUTION, velocity: int = 80) -> Tuple[int, bytes]:
    """``(ticks per quarter used, the bytes of the MIDI file)``; see ``write_midi``."""
    tpq, tracks = score_to_events(score, tempo_bpm, program, ticks_per_quarter, velocity)
    if len(tracks) > 0xFFFF:
        raise ValueError(f"{len(tracks) - 1} voices are more than a MIDI file can hold")
    out = [_chunk(b"MThd", (1).to_bytes(2, "big") + len(tracks).to_bytes(2, "big") + tpq.to_bytes(2, "big"))]
    for track in tracks:
        body = bytearray()
        now = 0
        for time, data in track:
            body += _vlq(time - now)
            body += data
            now = time
        out.append(_chunk(b"MTrk", bytes(body)))
    return tpq, b"".join(out)


def write_midi(score: Score, path: Union[str, "os.PathLike[str]"], tempo_bpm: float = 72,
               program: int = CHURCH_ORGAN, ticks_per_quarter: int = BASE_RESOLUTION, velocity: int = 80) -> int:
    """Write ``score`` to ``path`` as a format 1 Standard MIDI File; return the ticks per quarter used.

    ``program`` is the General MIDI program of every voice, counted from zero:
    19 church organ, 6 harpsichord, 0 piano. ``tempo_bpm`` is in quarters per
    minute. ``ticks_per_quarter`` is used as given if every time of the score
    is a whole number of ticks at it; otherwise the smallest multiple of 480
    that makes them whole is used. See the module docstring for what is written.

    Raises ``ValueError`` for an invalid score, for arguments out of range and
    for a score whose times need more than 32767 ticks per quarter.
    """
    tpq, data = midi_bytes(score, tempo_bpm, program, ticks_per_quarter, velocity)
    with open(path, "wb") as fh:
        fh.write(data)
    return tpq
