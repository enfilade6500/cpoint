"""Canonical score model: exact rational time, one melodic line per voice.

Everything downstream (tokenizer, rule checker, dataset build, evaluation)
works on this model, never on source files. Time is measured in quarter notes
as exact ``Fraction`` values and is never rounded here; resolution is a
property of the tokenizer only.

Conventions
-----------
* ``Score.voices[0]`` is the top voice, the last one is the bass.
* A voice is strictly monophonic: its notes are sorted and never overlap. Notes
  that had to be removed to make it so (chords, split sub-voices) are kept in
  ``Voice.extras`` so that nothing from the source is lost.
* Ties are already merged: one ``Note`` is one sounding note.
* Rests are implicit: a voice rests wherever it has no note.
* ``Score.bars`` is contiguous and covers ``[0, duration)``.
* ``tpc`` is the pitch spelling on the line of fifths: C=0, G=1, D=2, A=3, E=4,
  B=5, F#=6, C#=7 ...; F=-1, Bb=-2, Eb=-3, Ab=-4 ...  ``None`` if unknown.
"""
from __future__ import annotations

import bisect
import gzip
import json
from dataclasses import dataclass, field, replace
from fractions import Fraction
from typing import Any, Dict, List, Optional, Sequence, Tuple

TICKS_PER_QUARTER = 48  # tokenizer lattice: 64ths and triplet 32nds


def frac(x: Any) -> Fraction:
    """Fraction from an int, Fraction or a string such as "3/2"."""
    if isinstance(x, Fraction):
        return x
    if isinstance(x, int):
        return Fraction(x)
    if isinstance(x, str):
        return Fraction(x)
    if isinstance(x, (list, tuple)) and len(x) == 2:
        return Fraction(int(x[0]), int(x[1]))
    raise TypeError(f"cannot make an exact Fraction from {x!r}")


def _fs(x: Fraction) -> Any:
    """Compact JSON form of a Fraction: an int, or "n/d"."""
    return x.numerator if x.denominator == 1 else f"{x.numerator}/{x.denominator}"


def to_ticks(x: Fraction, tpq: int = TICKS_PER_QUARTER) -> int:
    """Exact conversion to lattice ticks; raises ValueError if off the lattice."""
    t = x * tpq
    if t.denominator != 1:
        raise ValueError(f"{x} quarters is not on the 1/{tpq} lattice")
    return t.numerator


@dataclass(frozen=True)
class Note:
    onset: Fraction
    duration: Fraction
    pitch: int                      # MIDI number, 60 = middle C
    tpc: Optional[int] = None       # spelling on the line of fifths, see module docstring
    fermata: bool = False
    ornament: str = ""              # source ornament signs, uninterpreted

    @property
    def end(self) -> Fraction:
        return self.onset + self.duration


@dataclass
class Voice:
    name: str
    notes: List[Note] = field(default_factory=list)
    extras: List[Note] = field(default_factory=list)


@dataclass(frozen=True)
class Bar:
    onset: Fraction                         # where the bar starts
    length: Fraction                        # its actual length in quarters
    meter: Optional[Tuple[int, int]] = None  # (numerator, denominator), None if unknown
    offset: Fraction = Fraction(0)          # metric position of the bar's first instant
    number: Optional[int] = None            # bar number as given in the source

    @property
    def end(self) -> Fraction:
        return self.onset + self.length

    @property
    def nominal_length(self) -> Optional[Fraction]:
        if self.meter is None:
            return None
        return Fraction(4 * self.meter[0], self.meter[1])


@dataclass(frozen=True)
class Slice:
    """A stretch of time during which no voice changes."""
    start: Fraction
    end: Fraction
    pitches: Tuple[Optional[int], ...]   # sounding pitch per voice, None = rest
    onsets: Tuple[bool, ...]             # True where that voice's note begins at `start`


@dataclass
class Score:
    piece_id: str
    voices: List[Voice]
    bars: List[Bar]
    source: str = ""
    title: str = ""
    composer: str = ""
    key_signatures: List[Tuple[Fraction, int]] = field(default_factory=list)  # (onset, +sharps / -flats)
    keys: List[Tuple[Fraction, int, str]] = field(default_factory=list)       # (onset, tonic tpc, mode)
    meta: Dict[str, Any] = field(default_factory=dict)

    # ------------------------------------------------------------------ basics
    @property
    def duration(self) -> Fraction:
        return self.bars[-1].end if self.bars else Fraction(0)

    @property
    def n_voices(self) -> int:
        return len(self.voices)

    def validate(self) -> None:
        """Raise ValueError if the score breaks any invariant of the model."""
        if not self.voices:
            raise ValueError("score has no voices")
        if not self.bars:
            raise ValueError("score has no bars")
        if self.bars[0].onset != 0:
            raise ValueError("first bar must start at 0")
        for a, b in zip(self.bars, self.bars[1:]):
            if a.length <= 0:
                raise ValueError(f"bar at {a.onset} has non-positive length")
            if a.end != b.onset:
                raise ValueError(f"bars are not contiguous at {a.end} / {b.onset}")
        if self.bars[-1].length <= 0:
            raise ValueError("last bar has non-positive length")
        total = self.duration
        for vi, voice in enumerate(self.voices):
            prev_end = Fraction(0)
            for n in voice.notes:
                if n.duration <= 0:
                    raise ValueError(f"voice {vi}: note at {n.onset} has non-positive duration")
                if not 0 <= n.pitch <= 127:
                    raise ValueError(f"voice {vi}: pitch {n.pitch} out of MIDI range")
                if n.onset < prev_end:
                    raise ValueError(f"voice {vi}: note at {n.onset} overlaps the previous note")
                if n.end > total:
                    raise ValueError(f"voice {vi}: note at {n.onset} runs past the last bar")
                prev_end = n.end

    # ------------------------------------------------------------------- time
    def bar_index_at(self, t: Fraction) -> int:
        """Index of the bar containing time t (the last bar for t >= duration)."""
        starts = [b.onset for b in self.bars]
        i = bisect.bisect_right(starts, t) - 1
        return max(0, min(i, len(self.bars) - 1))

    def metric_position(self, t: Fraction) -> Tuple[int, Fraction]:
        """(bar index, position within the nominal measure in quarters) of time t."""
        i = self.bar_index_at(t)
        bar = self.bars[i]
        return i, bar.offset + (t - bar.onset)

    def event_times(self) -> List[Fraction]:
        """Sorted distinct times at which any voice starts or stops a note, plus 0 and the end."""
        times = {Fraction(0), self.duration}
        for voice in self.voices:
            for n in voice.notes:
                times.add(n.onset)
                times.add(n.end)
        return sorted(times)

    def slices(self) -> List[Slice]:
        """The score cut at every event time; consecutive slices cover [0, duration)."""
        times = self.event_times()
        idx = [0] * len(self.voices)
        out: List[Slice] = []
        for start, end in zip(times, times[1:]):
            pitches: List[Optional[int]] = []
            onsets: List[bool] = []
            for vi, voice in enumerate(self.voices):
                notes = voice.notes
                i = idx[vi]
                while i < len(notes) and notes[i].end <= start:
                    i += 1
                idx[vi] = i
                if i < len(notes) and notes[i].onset <= start:
                    pitches.append(notes[i].pitch)
                    onsets.append(notes[i].onset == start)
                else:
                    pitches.append(None)
                    onsets.append(False)
            out.append(Slice(start, end, tuple(pitches), tuple(onsets)))
        return out

    def fits_lattice(self, tpq: int = TICKS_PER_QUARTER) -> bool:
        """True if every onset, duration and bar boundary is a whole number of 1/tpq quarters."""
        def ok(x: Fraction) -> bool:
            return (x * tpq).denominator == 1
        for bar in self.bars:
            if not (ok(bar.onset) and ok(bar.length) and ok(bar.offset)):
                return False
        return all(ok(n.onset) and ok(n.duration) for v in self.voices for n in v.notes)

    # ------------------------------------------------------------- transforms
    def transpose(self, semitones: int, tpc_shift: Optional[int] = None) -> "Score":
        """A copy shifted by `semitones`. Spelling is kept only if `tpc_shift` is given."""
        def move(n: Note) -> Note:
            if semitones == 0 and tpc_shift in (None, 0):
                return n
            tpc = None if (tpc_shift is None or n.tpc is None) else n.tpc + tpc_shift
            return replace(n, pitch=n.pitch + semitones, tpc=tpc)
        voices = [Voice(v.name, [move(n) for n in v.notes], [move(n) for n in v.extras]) for v in self.voices]
        keys = self.keys if tpc_shift in (None, 0) and semitones == 0 else (
            [] if tpc_shift is None else [(t, k + tpc_shift, m) for t, k, m in self.keys])
        sigs = self.key_signatures if semitones == 0 else (
            [] if tpc_shift is None else [(t, s + tpc_shift) for t, s in self.key_signatures])
        return Score(self.piece_id, voices, list(self.bars), self.source, self.title, self.composer,
                     list(sigs), list(keys), dict(self.meta))

    # ------------------------------------------------------------------- JSON
    def to_dict(self) -> Dict[str, Any]:
        def note(n: Note) -> List[Any]:
            return [_fs(n.onset), _fs(n.duration), n.pitch, n.tpc, int(n.fermata), n.ornament]
        return {
            "format": "cpoint-score-1",
            "piece_id": self.piece_id,
            "source": self.source,
            "title": self.title,
            "composer": self.composer,
            "voices": [{"name": v.name, "notes": [note(n) for n in v.notes],
                        "extras": [note(n) for n in v.extras]} for v in self.voices],
            "bars": [[_fs(b.onset), _fs(b.length), list(b.meter) if b.meter else None, _fs(b.offset), b.number]
                     for b in self.bars],
            "key_signatures": [[_fs(t), s] for t, s in self.key_signatures],
            "keys": [[_fs(t), k, m] for t, k, m in self.keys],
            "meta": self.meta,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Score":
        def note(a: Sequence[Any]) -> Note:
            return Note(frac(a[0]), frac(a[1]), int(a[2]), a[3], bool(a[4]), a[5] or "")
        voices = [Voice(v["name"], [note(a) for a in v["notes"]], [note(a) for a in v.get("extras", [])])
                  for v in d["voices"]]
        bars = [Bar(frac(b[0]), frac(b[1]), tuple(b[2]) if b[2] else None, frac(b[3]), b[4]) for b in d["bars"]]
        return cls(d["piece_id"], voices, bars, d.get("source", ""), d.get("title", ""), d.get("composer", ""),
                   [(frac(t), int(s)) for t, s in d.get("key_signatures", [])],
                   [(frac(t), int(k), str(m)) for t, k, m in d.get("keys", [])],
                   d.get("meta", {}))

    def save(self, path: str) -> None:
        opener = gzip.open if str(path).endswith(".gz") else open
        with opener(path, "wt", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, separators=(",", ":"), ensure_ascii=False)

    @classmethod
    def load(cls, path: str) -> "Score":
        opener = gzip.open if str(path).endswith(".gz") else open
        with opener(path, "rt", encoding="utf-8") as fh:
            return cls.from_dict(json.load(fh))


def make_score(lines: Sequence[Sequence[Tuple[Optional[int], Any]]], meter: Tuple[int, int] = (4, 4),
               pickup: Any = 0, piece_id: str = "test", names: Optional[Sequence[str]] = None) -> Score:
    """Build a score from one line per voice, top voice first. For tests and fixtures.

    Each line is a sequence of ``(pitch, duration)`` played back to back; a pitch
    of ``None`` is a rest. ``pickup`` is the length in quarters of an incomplete
    first bar (0 for none). Bars follow the meter until every line is covered.
    """
    voices: List[Voice] = []
    total = Fraction(0)
    for i, line in enumerate(lines):
        t = Fraction(0)
        notes: List[Note] = []
        for pitch, dur in line:
            d = frac(dur)
            if pitch is not None:
                notes.append(Note(t, d, int(pitch)))
            t += d
        total = max(total, t)
        voices.append(Voice(names[i] if names else f"v{i}", notes))
    nominal = Fraction(4 * meter[0], meter[1])
    bars: List[Bar] = []
    t = Fraction(0)
    pick = frac(pickup)
    number = 1
    if pick > 0:
        bars.append(Bar(t, pick, meter, nominal - pick, 0))
        t += pick
    while t < total or not bars:
        bars.append(Bar(t, nominal, meter, Fraction(0), number))
        t += nominal
        number += 1
    score = Score(piece_id, voices, bars)
    score.validate()
    return score
