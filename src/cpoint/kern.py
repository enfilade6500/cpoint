"""Humdrum ``**kern`` reader: text in, canonical :class:`cpoint.score.Score` out.

The file is read once, top to bottom; repeats and sections are not expanded.

Timing
    Every ``**kern`` (sub)spine has a *next free time*. A data line happens at
    the minimum next free time over all live kern (sub)spines, and every
    non-null token on it starts then. Durations are exact ``Fraction`` quarter
    notes: recip ``N`` is ``4/N``, ``a%b`` is ``4*b/a``, ``0``/``00``/``000``
    are 8/16/32 quarters and each dot adds half of the previous value (dots
    count wherever they stand in the token, so ``8D.`` is dotted too). A chord
    has one duration, that of its first note. Where sub-spines are joined with
    ``*v`` the joined spine goes on where its leftmost part ends. A token that
    starts while its own (sub)spine is still busy means the file is
    rhythmically inconsistent; it is parsed by the same rule and counted in
    ``meta["rhythm_inconsistencies"]``.

Voices
    One voice per initial ``**kern`` spine, top first, i.e. the reverse of the
    file order. Other spine types are ignored. Nothing is reordered by pitch;
    ``meta["voice_mean_pitch"]`` and ``meta["voice_order_ok"]`` say whether the
    file order really is top first.

One line per voice (the main-line rule)
    After ties are merged, the notes of a voice (all its sub-spines and chord
    notes together) are walked in onset order. Whenever the main line is free
    (its last note has ended) one of the notes starting at that moment joins
    ``Voice.notes``; every other note goes to ``Voice.extras``:

    * top voice (and the only voice of a one-voice piece): the highest pitch;
    * bottom voice: the lowest pitch;
    * inner voices: the pitch nearest to the previous main-line pitch, the
      higher one if two are equally near, the highest if there is no previous
      main-line note;
    * equal pitches: the longer note, then the leftmost sub-spine / chord note.

    A note that starts while the main line is still sounding is always an
    extra, so the main line never overlaps itself. No note is discarded:
    ``len(notes) + len(extras)`` over all voices is the number of sounding
    non-grace notes of the file.

Dropped, and counted in ``meta``
    Grace notes (``grace_notes_dropped``), notes without any duration
    (``no_duration_dropped``) and the notes of the second and later readings
    of a ``*strophe`` / ``*S/...`` alternative (``strophe_notes_dropped``): the
    readings are alternatives, not simultaneous notes, so only the first one
    sounds.

Ties
    ``[``, ``_`` and ``]`` chains of one pitch inside a voice become one note,
    also across bar lines and across spine splits and joins (the continuation
    is looked for first in the same sub-spine, then anywhere in the voice, and
    must start exactly where the open note ends). A tie mark without a partner
    leaves its note as it is and adds one to ``meta["unresolved_ties"]``.

Bars
    Every line of bar-line tokens is a bar boundary. Bar lines at the same
    instant (or before any data, or at the very end) never make a zero-length
    bar. The meter is the ``*M<n>/<d>`` in force where the bar starts, ``None``
    if there is none or it cannot be written as two integers. ``Bar.offset``
    is ``nominal - length`` for a short first bar (a pickup) and for a short
    bar that completes a short previous bar starting at metric position 0
    (a bar split by a repeat sign); otherwise 0.
"""
from __future__ import annotations

import os
import re
from collections import Counter
from fractions import Fraction
from typing import Any, Dict, List, Optional, Tuple

from .score import Bar, Note, Score, Voice

__all__ = ["KernError", "parse_kern", "parse_kern_file"]


class KernError(ValueError):
    """The input is not a usable ``**kern`` score."""


_RECIP = re.compile(r"(\d+)(?:%(\d+))?")
_PITCH = re.compile(r"[a-gA-G]")
_METER = re.compile(r"^\*M(\d+(?:\+\d+)*)/(\d+)$")
_METER_ANY = re.compile(r"^\*M[\d(]")
_KEY = re.compile(r"^\*([A-Ga-g])([#-]*):(.*)$")
_KEYSIG = re.compile(r"^\*k\[([^\]]*)\]")
_NUMBER = re.compile(r"\d+")
_REFERENCE = re.compile(r"^!!!(OTL|COM)(\d*)(@{0,2})([A-Za-z]*):(.*)$")

_PITCH_CLASS = {"c": 0, "d": 2, "e": 4, "f": 5, "g": 7, "a": 9, "b": 11}
_LINE_OF_FIFTHS = {"f": -1, "c": 0, "g": 1, "d": 2, "a": 3, "e": 4, "b": 5}
_ORNAMENT_SIGNS = frozenset("tTmMwWS$O")
_MODES = {"dor": "dorian", "phr": "phrygian", "lyd": "lydian", "mix": "mixolydian",
          "aeo": "aeolian", "ion": "ionian", "loc": "locrian", "maj": "major", "min": "minor"}
_MANIPULATORS = frozenset(("*^", "*v", "*-", "*+", "*x"))
_ZERO = Fraction(0)

# kinds of sub-token
_NOTE, _REST, _GRACE, _OTHER = 0, 1, 2, 3


def _duration(sub: str) -> Optional[Fraction]:
    """Duration in quarters of the first recip in a sub-token, None if it has none."""
    m = _RECIP.search(sub)
    if not m:
        return None
    num, den = m.group(1), m.group(2)
    dots = sub.count(".")                         # also "8D." with the dot after the pitch
    n = int(num)
    if den:
        if n == 0 or int(den) == 0:
            return None
        dur = Fraction(4 * int(den), n)
    elif n == 0:
        dur = Fraction(4 * 2 ** len(num))        # 0 breve, 00 long, 000 maxima
    else:
        dur = Fraction(4, n)
    if dots:
        dur = dur * (2 - Fraction(1, 2 ** dots))
    return dur


def _parse_subtoken(sub: str) -> Tuple[int, Optional[Fraction], int, int, bool, str, bool, bool]:
    """(kind, duration, midi pitch, tpc, fermata, ornament, tied from before, tied onward)."""
    dur = _duration(sub)
    pm = _PITCH.search(sub)
    if "r" in sub:
        return (_REST, dur, 0, 0, False, "", False, False)
    if pm is None:
        return (_OTHER, dur, 0, 0, False, "", False, False)
    if "q" in sub or "Q" in sub:
        return (_GRACE, None, 0, 0, False, "", False, False)
    # The octave is the number of times the pitch letter occurs and the alteration the number
    # of sharps minus flats, anywhere in the sub-token (no other signifier uses these
    # characters), so a slip such as "4.f^f" still reads as ff, as it does in humlib.
    letter = pm.group(0)[0]
    step = letter.lower()
    count = sub.count(letter)
    alter = sub.count("#") - sub.count("-")
    if letter.islower():
        midi = 60 + 12 * (count - 1)
    else:
        midi = 48 - 12 * (count - 1)
    midi += _PITCH_CLASS[step] + alter
    tpc = _LINE_OF_FIFTHS[step] + 7 * alter
    ornament = "".join(ch for ch in sub if ch in _ORNAMENT_SIGNS)
    tie_in = "]" in sub or "_" in sub
    tie_out = "[" in sub or "_" in sub
    return (_NOTE, dur, midi, tpc, ";" in sub, ornament, tie_in, tie_out)


def _parse_meter(tok: str) -> Tuple[bool, Optional[Tuple[int, int]]]:
    """(is a meter token, the meter or None if it cannot be written as n/d)."""
    m = _METER.match(tok)
    if m:
        num = sum(int(x) for x in m.group(1).split("+"))
        den = int(m.group(2))
        if num > 0 and den > 0:
            return True, (num, den)
        return True, None
    if _METER_ANY.match(tok):
        return True, None
    return False, None


def _parse_key(tok: str) -> Optional[Tuple[int, str]]:
    m = _KEY.match(tok)
    if not m:
        return None
    letter, accid, rest = m.group(1), m.group(2), m.group(3)
    tpc = _LINE_OF_FIFTHS[letter.lower()] + 7 * (accid.count("#") - accid.count("-"))
    mode = _MODES.get(rest.strip().lower()[:3])
    if mode is None:
        mode = "major" if letter.isupper() else "minor"
    return tpc, mode


class _Sub:
    """One live (sub)spine."""
    __slots__ = ("kind", "origin", "voice", "free", "sid", "strophe")

    def __init__(self, kind: str, origin: int, voice: int, free: Fraction, sid: int, strophe: int = 0):
        self.kind = kind        # exclusive interpretation, e.g. "**kern"
        self.origin = origin    # index of the initial spine it descends from
        self.voice = voice      # index among the initial **kern spines, -1 for other types
        self.free = free        # next free time (kern only)
        self.sid = sid          # identity, used to prefer tie partners in the same sub-spine
        self.strophe = strophe  # 0 none, 1 first reading, 2 later reading (not sounding)


class _RawNote:
    __slots__ = ("onset", "dur", "pitch", "tpc", "fermata", "ornament", "sid", "order")

    def __init__(self, onset: Fraction, dur: Fraction, pitch: int, tpc: int, fermata: bool,
                 ornament: str, sid: int, order: int):
        self.onset = onset
        self.dur = dur
        self.pitch = pitch
        self.tpc = tpc
        self.fermata = fermata
        self.ornament = ornament
        self.sid = sid
        self.order = order

    @property
    def end(self) -> Fraction:
        return self.onset + self.dur

    def to_note(self) -> Note:
        return Note(self.onset, self.dur, self.pitch, self.tpc, self.fermata, self.ornament)


def _fs(x: Fraction) -> Any:
    return x.numerator if x.denominator == 1 else f"{x.numerator}/{x.denominator}"


def _consensus(events: List[Tuple[Fraction, int, int, Any]]) -> Tuple[List[Tuple[Fraction, Any]], bool]:
    """Reduce per-voice settings ``(time, sequence, voice, value)`` to one timeline.

    At every time the value held by most voices wins; on a draw the one held by
    the highest voice (the last spine of the file). Returns the changes and
    whether the voices ever disagreed.
    """
    events = sorted(events, key=lambda e: (e[0], e[1]))
    current: Dict[int, Any] = {}
    out: List[Tuple[Fraction, Any]] = []
    conflict = False
    i = 0
    while i < len(events):
        t = events[i][0]
        while i < len(events) and events[i][0] == t:
            current[events[i][2]] = events[i][3]
            i += 1
        counts: Dict[Any, List[int]] = {}
        for voice, value in current.items():
            c = counts.setdefault(value, [0, -1])
            c[0] += 1
            c[1] = max(c[1], voice)
        if len(counts) > 1:
            conflict = True
        best = max(counts.items(), key=lambda kv: (kv[1][0], kv[1][1]))[0]
        if not out or out[-1][1] != best:
            out.append((t, best))
    return out, conflict


class _Parser:
    def __init__(self, piece_id: str, source: str):
        self.piece_id = piece_id
        self.source = source
        self.subs: List[_Sub] = []
        self.started = False
        self.finished = False
        self.n_voices = 0
        self.next_sid = 0
        self.order = 0
        self.seq = 0
        self.now = _ZERO
        self.end = _ZERO
        self.notes: List[List[_RawNote]] = []
        self.open: List[Dict[int, List[_RawNote]]] = []
        self.names: List[List[str]] = []          # per voice: [full, abbreviation, code]
        self.barlines: List[Tuple[Fraction, Optional[int]]] = []
        self.meter_events: List[Tuple[Fraction, int, int, Any]] = []
        self.keysig_events: List[Tuple[Fraction, int, int, Any]] = []
        self.key_events: List[Tuple[Fraction, int, int, Any]] = []
        self.sections: List[List[Any]] = []
        self.expansions: List[str] = []
        self.titles: Dict[str, str] = {}
        self.composers: List[str] = []
        self.other_types: List[str] = []
        self.counts: Counter = Counter()
        self.had_splits = False
        self.had_chords = False
        self.cache: Dict[str, Tuple[int, Optional[Fraction], int, int, bool, str, bool, bool]] = {}

    # ------------------------------------------------------------------ input
    def feed(self, text: str) -> None:
        for lineno, raw in enumerate(text.split("\n"), 1):
            line = raw.rstrip("\r")
            if not line:
                continue
            c0 = line[0]
            if c0 == "!":
                if line.startswith("!!"):
                    if line.startswith("!!!"):
                        self._reference(line)
                    continue
                continue                                    # local comment
            toks = line.split("\t")
            if c0 == "*":
                if line.startswith("**") or (self.started and any(t.startswith("**") for t in toks)):
                    self._exclusive(toks, lineno)
                    continue
                self._need_spines(toks, lineno)
                if any(t in _MANIPULATORS for t in toks):
                    self._manipulate(toks, lineno)
                else:
                    self._tandem(toks)
                continue
            self._need_spines(toks, lineno)
            if c0 == "=":
                if self._is_barline(toks):
                    self._barline(toks)
                    continue
                self.counts["mixed_barline_data_lines"] += 1
            self._data(toks)

    def _reference(self, line: str) -> None:
        m = _REFERENCE.match(line)
        if not m:
            return
        key, number, ats, lang, value = m.groups()
        value = value.strip()
        if not value:
            return
        if key == "COM":
            if value not in self.composers:
                self.composers.append(value)
        else:
            rank = "0" if not ats else ("1" if ats == "@@" else "2")
            self.titles.setdefault(rank + (number or "0"), value)

    def _exclusive(self, toks: List[str], lineno: int) -> None:
        if not self.started:
            self.started = True
            voice = 0
            for origin, tok in enumerate(toks):
                if tok == "**kern":
                    self.subs.append(_Sub(tok, origin, voice, _ZERO, self._sid()))
                    voice += 1
                else:
                    self.subs.append(_Sub(tok, origin, -1, _ZERO, self._sid()))
                    if tok not in self.other_types:
                        self.other_types.append(tok)
            if voice == 0:
                raise KernError(f"line {lineno}: no **kern spine")
            self.n_voices = voice
            self.notes = [[] for _ in range(voice)]
            self.open = [{} for _ in range(voice)]
            self.names = [["", "", ""] for _ in range(voice)]
            return
        if self.finished or not self.subs:
            raise KernError(f"line {lineno}: a second exclusive interpretation (multi-segment file) is not supported")
        if len(toks) != len(self.subs):
            raise KernError(f"line {lineno}: {len(toks)} fields but {len(self.subs)} spines")
        for tok, sub in zip(toks, self.subs):
            if tok.startswith("**") and sub.kind == "?":
                if tok == "**kern":
                    raise KernError(f"line {lineno}: a **kern spine added with *+ is not supported")
                sub.kind = tok

    def _need_spines(self, toks: List[str], lineno: int) -> None:
        if not self.started:
            raise KernError(f"line {lineno}: content before the exclusive interpretation line")
        if not self.subs:
            raise KernError(f"line {lineno}: content after all spines have ended")
        if len(toks) != len(self.subs):
            raise KernError(f"line {lineno}: {len(toks)} fields but {len(self.subs)} spines")

    def _sid(self) -> int:
        self.next_sid += 1
        return self.next_sid

    def _clock(self) -> Fraction:
        """Time of the next data line: the earliest next free time of a live kern (sub)spine."""
        best: Optional[Fraction] = None
        for sub in self.subs:
            if sub.voice >= 0 and (best is None or sub.free < best):
                best = sub.free
        if best is not None:
            self.now = best
        return self.now

    # ------------------------------------------------------- interpretations
    def _manipulate(self, toks: List[str], lineno: int) -> None:
        subs = self.subs
        new: List[_Sub] = []
        i, n = 0, len(toks)
        while i < n:
            tok, sub = toks[i], subs[i]
            if tok == "*^":
                new.append(sub)
                new.append(_Sub(sub.kind, sub.origin, sub.voice, sub.free, self._sid(), sub.strophe))
                if sub.voice >= 0:
                    self.had_splits = True
                i += 1
            elif tok == "*v":
                # The joined spine goes on where its leftmost part ends. The parts
                # normally end together; where they do not (a filler rest cut short
                # by the join) the left one is the reading humlib follows too.
                j = i + 1
                while j < n and toks[j] == "*v" and subs[j].origin == sub.origin:
                    if subs[j].free != sub.free and sub.voice >= 0:
                        self.counts["uneven_joins"] += 1
                    j += 1
                if j > i + 1:
                    sub.strophe = 0
                new.append(sub)
                i = j
            elif tok == "*-":
                if sub.voice >= 0 and sub.free > self.end:
                    self.end = sub.free
                i += 1
            elif tok == "*+":
                new.append(sub)
                new.append(_Sub("?", len(subs) + lineno * 1000 + i, -1, _ZERO, self._sid()))
                i += 1
            elif tok == "*x" and i + 1 < n and toks[i + 1] == "*x":
                new.append(subs[i + 1])
                new.append(sub)
                i += 2
            else:
                new.append(sub)
                i += 1
        self.subs = new
        if not new:
            self.finished = True

    def _tandem(self, toks: List[str]) -> None:
        now: Optional[Fraction] = None
        subs = self.subs
        for i, tok in enumerate(toks):
            if tok == "*":
                continue
            sub = subs[i]
            v = sub.voice
            if v < 0:
                continue
            if now is None:
                now = self._clock()
            c = tok[1:2]
            if c == "M":
                is_meter, meter = _parse_meter(tok)
                if is_meter:
                    self.seq += 1
                    self.meter_events.append((now, self.seq, v, meter))
                    if meter is None:
                        self.counts["unusable_meter_tokens"] += 1
            elif c == "k":
                m = _KEYSIG.match(tok)
                if m:
                    self.seq += 1
                    self.keysig_events.append((now, self.seq, v, m.group(1).count("#") - m.group(1).count("-")))
            elif c == "I":
                rest = tok[2:]
                names = self.names[v]
                if rest.startswith('"'):
                    if not names[0]:
                        names[0] = rest[1:].replace("\\n", " ").strip()
                elif rest.startswith("'"):
                    if not names[1]:
                        names[1] = rest[1:].replace("\\n", " ").strip()
                elif rest and rest[0].islower() and not names[2]:
                    names[2] = rest.strip()
            elif c == "S":
                if tok.startswith("*S/"):
                    if tok == "*S/fin":
                        sub.strophe = 0
                    elif any(o is not sub and o.origin == sub.origin and o.strophe == 1 for o in subs):
                        sub.strophe = 2
                    else:
                        sub.strophe = 1
                elif tok == "*S-":
                    sub.strophe = 0
            elif c == ">":
                if v == 0:
                    if tok.startswith("*>[") or tok.startswith("*>norep[") or "[" in tok:
                        self.expansions.append(tok[2:])
                    else:
                        self.sections.append([_fs(now), tok[2:]])
            else:
                key = _parse_key(tok)
                if key is not None:
                    self.seq += 1
                    self.key_events.append((now, self.seq, v, key))

    # ------------------------------------------------------------- bar lines
    def _is_barline(self, toks: List[str]) -> bool:
        """False for a line that starts with '=' but carries notes in a kern spine."""
        for tok, sub in zip(toks, self.subs):
            if sub.voice >= 0 and tok != "." and not tok.startswith("="):
                return False
        return True

    def _barline(self, toks: List[str]) -> None:
        now = self._clock()
        number: Optional[int] = None
        for tok, sub in zip(toks, self.subs):
            if sub.voice >= 0:
                m = _NUMBER.search(tok)
                if m:
                    number = int(m.group(0))
                    break
        self.barlines.append((now, number))

    # ------------------------------------------------------------------ data
    def _data(self, toks: List[str]) -> None:
        subs = self.subs
        now: Optional[Fraction] = None
        for sub in subs:
            if sub.voice >= 0 and (now is None or sub.free < now):
                now = sub.free
        if now is None:
            return
        self.now = now
        cache = self.cache
        counts = self.counts
        for i, tok in enumerate(toks):
            if tok == ".":
                continue
            sub = subs[i]
            v = sub.voice
            if v < 0 or tok[:1] == "=":
                continue
            parsed = []
            for part in (tok.split(" ") if " " in tok else (tok,)):
                if not part:
                    continue
                p = cache.get(part)
                if p is None:
                    p = cache[part] = _parse_subtoken(part)
                parsed.append(p)
            token_dur: Optional[Fraction] = None
            for p in parsed:
                if p[1] is not None and p[1] > 0:
                    token_dur = p[1]
                    break
            if token_dur is None:
                for p in parsed:
                    if p[0] == _GRACE:
                        counts["grace_notes_dropped"] += 1
                    elif p[0] == _NOTE:
                        counts["no_duration_dropped"] += 1
                continue
            if sub.free != now:
                counts["rhythm_inconsistencies"] += 1
            sounding = 0
            for p in parsed:
                kind = p[0]
                if kind == _NOTE:
                    # a chord has one duration, that of its first note (the kern rule, and humlib's reading)
                    if p[1] is not None and p[1] != token_dur:
                        counts["chord_notes_with_own_duration"] += 1
                    if sub.strophe == 2:
                        counts["strophe_notes_dropped"] += 1
                        continue
                    sounding += 1
                    self._note(v, sub.sid, now, token_dur, p)
                elif kind == _GRACE:
                    counts["grace_notes_dropped"] += 1
            if sounding > 1:
                self.had_chords = True
            sub.free = now + token_dur

    def _note(self, v: int, sid: int, now: Fraction, dur: Fraction,
              p: Tuple[int, Optional[Fraction], int, int, bool, str, bool, bool]) -> None:
        pitch = p[2]
        tie_in, tie_out = p[6], p[7]
        if tie_in:
            chain = self.open[v].get(pitch)
            found: Optional[_RawNote] = None
            if chain:
                live = []
                for cand in chain:
                    if cand.end < now:
                        self.counts["unresolved_ties"] += 1      # its continuation never came
                    else:
                        live.append(cand)
                chain[:] = live
                for cand in chain:
                    if cand.end == now and cand.sid == sid:
                        found = cand
                        break
                if found is None:
                    for cand in chain:
                        if cand.end == now:
                            found = cand
                            break
            if found is not None:
                found.dur += dur
                found.sid = sid
                found.fermata = found.fermata or p[4]
                if not found.ornament:
                    found.ornament = p[5]
                self.counts["ties_merged"] += 1
                if not tie_out:
                    chain.remove(found)
                return
            self.counts["unresolved_ties"] += 1
        self.order += 1
        note = _RawNote(now, dur, pitch, p[3], p[4], p[5], sid, self.order)
        self.notes[v].append(note)
        if tie_out:
            self.open[v].setdefault(pitch, []).append(note)

    # ---------------------------------------------------------------- output
    def finish(self) -> Score:
        if not self.started:
            raise KernError("no exclusive interpretation line (not a Humdrum file)")
        counts = self.counts
        for sub in self.subs:                       # spines never closed with *-
            if sub.voice >= 0 and sub.free > self.end:
                self.end = sub.free
        if self.subs:
            counts["unterminated_spines"] += 1
        for chains in self.open:
            for chain in chains.values():
                counts["unresolved_ties"] += len(chain)
        total = self.end
        for notes in self.notes:
            for n in notes:
                if n.end > total:
                    total = n.end
        if total <= 0:
            raise KernError("no timed notes or rests in any **kern spine")

        n_voices = self.n_voices
        voices: List[Voice] = []
        n_extras = 0
        n_main = 0
        means: List[Optional[float]] = []
        for top_index in range(n_voices):
            v = n_voices - 1 - top_index            # file order is bottom first
            if n_voices == 1 or top_index == 0:
                role = "top"
            elif top_index == n_voices - 1:
                role = "bottom"
            else:
                role = "inner"
            main, extras = _main_line(self.notes[v], role)
            names = self.names[v]
            name = names[0] or names[1] or names[2] or f"v{top_index}"
            voices.append(Voice(name, [n.to_note() for n in main], [n.to_note() for n in extras]))
            n_main += len(main)
            n_extras += len(extras)
            means.append(round(sum(n.pitch for n in main) / len(main), 2) if main else None)

        meters, meter_conflict = _consensus(self.meter_events)
        keysigs, keysig_conflict = _consensus(self.keysig_events)
        keys, key_conflict = _consensus(self.key_events)
        bars, bar_notes = _make_bars(self.barlines, meters, total)

        known = [m for m in means if m is not None]
        order_ok = all(b - a <= 3 for a, b in zip(known, known[1:]))

        title = ""
        if self.titles:
            title = self.titles[min(self.titles)]
        meta: Dict[str, Any] = {
            "source_path": "",
            "kern_spines": n_voices,
            "grace_notes_dropped": counts["grace_notes_dropped"],
            "extras": n_extras,
            "unresolved_ties": counts["unresolved_ties"],
            "had_splits": self.had_splits,
            "had_chords": self.had_chords,
            "ties_merged": counts["ties_merged"],
            "strophe_notes_dropped": counts["strophe_notes_dropped"],
            "no_duration_dropped": counts["no_duration_dropped"],
            "rhythm_inconsistencies": counts["rhythm_inconsistencies"],
            "bars_without_meter": sum(1 for b in bars if b.meter is None),
            "voice_mean_pitch": means,
            "voice_order_ok": order_ok,
        }
        if self.other_types:
            meta["other_spines"] = self.other_types
        if self.sections:
            meta["sections"] = self.sections
        if self.expansions:
            meta["expansions"] = self.expansions
        warnings: List[str] = []
        if counts["rhythm_inconsistencies"]:
            warnings.append("rhythm_inconsistent")
        if counts["unresolved_ties"]:
            warnings.append("unresolved_ties")
        if counts["strophe_notes_dropped"]:
            warnings.append("strophe_alternatives_dropped")
        if counts["no_duration_dropped"]:
            warnings.append("notes_without_duration_dropped")
        if counts["chord_notes_with_own_duration"]:
            warnings.append("chord_with_unequal_durations")
        if counts["uneven_joins"]:
            warnings.append("uneven_spine_join")
        if counts["mixed_barline_data_lines"]:
            warnings.append("barline_token_on_data_line")
        if counts["unterminated_spines"]:
            warnings.append("unterminated_spines")
        if meta["bars_without_meter"] == len(bars):
            warnings.append("no_meter")
        elif meta["bars_without_meter"]:
            warnings.append("some_bars_without_meter")
        if counts["unusable_meter_tokens"]:
            warnings.append("unusable_meter_token")
        if meter_conflict:
            warnings.append("voices_disagree_on_meter")
        if keysig_conflict:
            warnings.append("voices_disagree_on_key_signature")
        if key_conflict:
            warnings.append("voices_disagree_on_key")
        if not order_ok:
            warnings.append("voice_order_not_descending")
        warnings.extend(bar_notes)
        meta["warnings"] = warnings

        score = Score(
            piece_id=self.piece_id,
            voices=voices,
            bars=bars,
            source=self.source,
            title=title,
            composer="; ".join(self.composers),
            key_signatures=[(t, int(s)) for t, s in keysigs],
            keys=[(t, k[0], k[1]) for t, k in keys],
            meta=meta,
        )
        try:
            score.validate()
        except ValueError as exc:
            raise KernError(f"parsed score is not valid: {exc}") from exc
        return score


def _main_line(notes: List[_RawNote], role: str) -> Tuple[List[_RawNote], List[_RawNote]]:
    """Split the notes of one voice into the main line and the extras (see module docstring)."""
    notes = sorted(notes, key=lambda n: (n.onset, n.order))
    main: List[_RawNote] = []
    extras: List[_RawNote] = []
    main_end = _ZERO
    prev: Optional[int] = None
    i, count = 0, len(notes)
    while i < count:
        first = notes[i]
        j = i + 1
        while j < count and notes[j].onset == first.onset:
            j += 1
        if first.onset < main_end:
            extras.extend(notes[i:j])
        else:
            if j == i + 1:
                pick = first
            else:
                group = notes[i:j]
                if role == "bottom":
                    pick = min(group, key=lambda n: (n.pitch, -n.dur, n.order))
                elif role == "top" or prev is None:
                    pick = min(group, key=lambda n: (-n.pitch, -n.dur, n.order))
                else:
                    pick = min(group, key=lambda n: (abs(n.pitch - prev), -n.pitch, -n.dur, n.order))
                extras.extend(n for n in group if n is not pick)
            main.append(pick)
            main_end = pick.end
            prev = pick.pitch
        i = j
    extras.sort(key=lambda n: (n.onset, n.pitch, n.order))
    return main, extras


def _make_bars(barlines: List[Tuple[Fraction, Optional[int]]],
               meters: List[Tuple[Fraction, Any]], total: Fraction) -> Tuple[List[Bar], List[str]]:
    """Bars from bar-line times: contiguous from 0 to ``total``, none of zero length."""
    starts: List[List[Any]] = []
    for t, number in barlines:
        if t >= total:
            continue                                  # closing bar line(s)
        if starts and starts[-1][0] == t:
            if starts[-1][1] is None:
                starts[-1][1] = number                # several bar lines at one instant
            continue
        starts.append([t, number])
    if not starts or starts[0][0] > 0:
        first_number: Optional[int] = None
        if starts and starts[0][1] is not None and starts[0][1] >= 1:
            first_number = starts[0][1] - 1           # the bar before "=N" is bar N-1 (0 for a pickup)
        starts.insert(0, [_ZERO, first_number])

    notes: List[str] = []
    bar_starts = {s[0] for s in starts}
    if any(t not in bar_starts and t < total for t, _ in meters):
        notes.append("meter_change_inside_bar")

    bars: List[Bar] = []
    mi = -1
    for k, (onset, number) in enumerate(starts):
        end = starts[k + 1][0] if k + 1 < len(starts) else total
        while mi + 1 < len(meters) and meters[mi + 1][0] <= onset:
            mi += 1
        meter = meters[mi][1] if mi >= 0 else None
        length = end - onset
        offset = _ZERO
        if meter is not None:
            nominal = Fraction(4 * meter[0], meter[1])
            if length < nominal:
                if k == 0:
                    offset = nominal - length
                else:
                    prev = bars[-1]
                    if (prev.meter == meter and prev.offset == 0 and prev.length < nominal
                            and prev.length + length == nominal):
                        offset = nominal - length
        bars.append(Bar(onset, length, meter, offset, number))
    return bars, notes


def parse_kern(text: str, piece_id: str, source: str = "") -> Score:
    """Parse Humdrum ``**kern`` text into a validated :class:`Score`.

    Raises :class:`KernError` (a ``ValueError``) with a reason if the text cannot
    be read as a kern score.
    """
    if not isinstance(text, str):
        raise KernError("kern input must be text")
    if text.startswith("\ufeff"):
        text = text[1:]
    parser = _Parser(piece_id, source)
    parser.feed(text)
    return parser.finish()


def parse_kern_file(path: str, piece_id: Optional[str] = None, source: str = "") -> Score:
    """Parse a ``.krn`` file. ``piece_id`` defaults to the file name without extension."""
    with open(path, "rb") as fh:
        raw = fh.read()
    text = raw.decode("utf-8", errors="replace")
    if piece_id is None:
        piece_id = os.path.splitext(os.path.basename(str(path)))[0]
    score = parse_kern(text, piece_id, source)
    score.meta["source_path"] = str(path)
    return score
