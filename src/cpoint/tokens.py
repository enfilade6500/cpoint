"""Column token encoding of a :class:`~cpoint.score.Score` (design section 4).

A piece becomes ``(BOS | CONT) NV_v bar* [EOS]``. Each bar is ``BAR``, an
optional time signature, an optional ``FROM`` position, its columns and an
optional ``TO`` position. A column is written at every moment at which at least
one voice changes; it states its metric position (``[BEAT_b] SUB_s``, in
quarters and 1/48 quarters) and then gives one token per voice, top voice
first: ``P_m`` a note starts, ``HOLD`` the voice's note continues, ``REST`` the
voice is silent.

Public surface
--------------
``VOCAB``, ``VOCAB_SIZE``, ``FEATURE_SIZES``, the special ids, ``Untokenizable``,
``encode``, ``decode``, ``features``, ``bar_starts``, ``excerpt``, ``describe``
and the incremental grammar ``State`` are the contract of design section 4.9.
The rest are helpers: ``TOKEN_ID``, ``token_name``, ``token_id``, the
``*_BASE`` id offsets, the per-id lookup arrays ``KIND_OF``, ``VALUE_OF``,
``IS_VOICE``, ``IS_PITCH``, and the small classifier / constructor functions.

Where ``State`` is stricter than the grammar of 4.3 read literally. Each point
is needed so that every sequence ``State`` accepts decodes to a valid score and
so that ``State.allowed()`` is never empty before ``EOS``:

* a sequence needs one bar with its time signature before it may stop or take
  ``EOS`` (a score without bars is not valid);
* a bar whose ``FROM`` position or last column lies at or beyond the nominal
  end of the bar cannot end implicitly, so it needs ``TO``: until ``TO BEAT
  SUB`` has been given, ``BAR`` and ``EOS`` are not allowed and
  ``State.complete`` is false;
* so that this ``TO`` always has a position left, a ``FROM`` or a column may
  not use the last nameable position (``BEAT_23 SUB_47``) unless the nominal
  bar is 24 quarters or longer; ``encode`` never needs that position either;
* a ``TO`` position must lie after the start of the bar also when there is no
  ``FROM``, because a bar has a positive length.

``State`` does not insist on the canonical form that ``encode`` produces: a
column in which no voice changes, a time signature equal to the one in force,
``FROM`` at position 0 and ``TO`` at the nominal end are all accepted and
decode to the same score as the sequence without them.
"""
from __future__ import annotations

from fractions import Fraction
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .score import TICKS_PER_QUARTER, Bar, Note, Score, Voice

__all__ = [
    "VOCAB", "VOCAB_SIZE", "FEATURE_SIZES",
    "PAD", "BOS", "EOS", "CONT", "BAR", "REST", "HOLD", "FROM", "TO",
    "Untokenizable", "REASON_CODES",
    "encode", "decode", "features", "bar_starts", "excerpt", "describe", "State",
    "TOKEN_ID", "token_name", "token_id",
    "NV_BASE", "TSN_BASE", "TSD_BASE", "BEAT_BASE", "SUB_BASE", "PITCH_BASE",
    "MAX_VOICES", "MAX_TSN", "TSD_VALUES", "MAX_BEATS", "PITCH_MIN", "PITCH_MAX", "UNKNOWN",
    "KINDS", "KIND_OF", "VALUE_OF", "IS_VOICE", "IS_PITCH",
    "kind", "value", "is_voice_token", "is_pitch", "pitch_of",
    "nv_token", "tsn_token", "tsd_token", "beat_token", "sub_token", "pitch_token",
]

# ----------------------------------------------------------------- vocabulary
TPQ = TICKS_PER_QUARTER
if TPQ != 48:  # the SUB_0..SUB_47 tokens are the lattice
    raise ImportError("cpoint.tokens is written for a lattice of 48 ticks per quarter")

MAX_VOICES = 8
MAX_TSN = 24
TSD_VALUES = (1, 2, 4, 8, 16, 32)
MAX_BEATS = 24                      # positions are named up to, not including, 24 quarters
PITCH_MIN, PITCH_MAX = 21, 108
UNKNOWN = -1                        # State.pitches: sounding or undetermined, pitch not known

PAD, BOS, EOS, CONT, BAR, REST, HOLD, FROM, TO = 0, 1, 2, 3, 4, 5, 6, 7, 8
NV_BASE = 9          # NV_v    = NV_BASE + v - 1
TSN_BASE = 17        # TSN_n   = TSN_BASE + n - 1
TSD_BASE = 41        # TSD_d   = TSD_BASE + TSD_VALUES.index(d)
BEAT_BASE = 47       # BEAT_b  = BEAT_BASE + b
SUB_BASE = 71        # SUB_s   = SUB_BASE + s
PITCH_BASE = 119     # P_m     = PITCH_BASE + m - PITCH_MIN

VOCAB: List[str] = (
    ["PAD", "BOS", "EOS", "CONT", "BAR", "REST", "HOLD", "FROM", "TO"]
    + [f"NV_{v}" for v in range(1, MAX_VOICES + 1)]
    + [f"TSN_{n}" for n in range(1, MAX_TSN + 1)]
    + [f"TSD_{d}" for d in TSD_VALUES]
    + [f"BEAT_{b}" for b in range(MAX_BEATS)]
    + [f"SUB_{s}" for s in range(TPQ)]
    + [f"P_{m}" for m in range(PITCH_MIN, PITCH_MAX + 1)]
)
VOCAB_SIZE = 207
FEATURE_SIZES = (9, 25, 49)         # voice, beat, sub
assert len(VOCAB) == VOCAB_SIZE and len(set(VOCAB)) == VOCAB_SIZE
assert (VOCAB[NV_BASE], VOCAB[TSN_BASE], VOCAB[TSD_BASE], VOCAB[BEAT_BASE], VOCAB[SUB_BASE],
        VOCAB[PITCH_BASE]) == ("NV_1", "TSN_1", "TSD_1", "BEAT_0", "SUB_0", "P_21")

TOKEN_ID: Dict[str, int] = {name: i for i, name in enumerate(VOCAB)}

#: Kind of every token id: its name for the nine special tokens, else the family.
KINDS = ("PAD", "BOS", "EOS", "CONT", "BAR", "REST", "HOLD", "FROM", "TO",
         "NV", "TSN", "TSD", "BEAT", "SUB", "P")
_FAMILY_VALUES = (
    ("NV", NV_BASE, list(range(1, MAX_VOICES + 1))),
    ("TSN", TSN_BASE, list(range(1, MAX_TSN + 1))),
    ("TSD", TSD_BASE, list(TSD_VALUES)),
    ("BEAT", BEAT_BASE, list(range(MAX_BEATS))),
    ("SUB", SUB_BASE, list(range(TPQ))),
    ("P", PITCH_BASE, list(range(PITCH_MIN, PITCH_MAX + 1))),
)
#: int8 [VOCAB_SIZE], index into ``KINDS``.
KIND_OF = np.zeros(VOCAB_SIZE, dtype=np.int8)
KIND_OF[:NV_BASE] = np.arange(NV_BASE)
#: int16 [VOCAB_SIZE], the number a token carries (v, n, d, b, s or MIDI pitch), -1 if none.
VALUE_OF = np.full(VOCAB_SIZE, -1, dtype=np.int16)
for _name, _base, _values in _FAMILY_VALUES:
    KIND_OF[_base:_base + len(_values)] = KINDS.index(_name)
    VALUE_OF[_base:_base + len(_values)] = _values
#: bool [VOCAB_SIZE]: REST, HOLD and the pitch tokens.
IS_VOICE = np.zeros(VOCAB_SIZE, dtype=bool)
IS_VOICE[[REST, HOLD]] = True
IS_VOICE[PITCH_BASE:] = True
#: bool [VOCAB_SIZE]: the pitch tokens.
IS_PITCH = np.zeros(VOCAB_SIZE, dtype=bool)
IS_PITCH[PITCH_BASE:] = True
for _arr in (KIND_OF, VALUE_OF, IS_VOICE, IS_PITCH):
    _arr.setflags(write=False)
del _name, _base, _values, _arr


def token_name(token: int) -> str:
    """Name of a token id; ``"?<id>"`` for an id outside the vocabulary."""
    token = int(token)
    return VOCAB[token] if 0 <= token < VOCAB_SIZE else f"?{token}"


def token_id(name: str) -> int:
    """Id of a token name such as ``"P_60"``; ``KeyError`` if there is no such token."""
    return TOKEN_ID[name]


def kind(token: int) -> str:
    """One of ``KINDS``: the name of a special token, or NV, TSN, TSD, BEAT, SUB, P."""
    if not 0 <= token < VOCAB_SIZE:
        raise ValueError(f"{token} is not a token id")
    return KINDS[KIND_OF[token]]


def value(token: int) -> Optional[int]:
    """The number a token carries (v, n, d, b, s or the MIDI pitch); None for special tokens."""
    if not 0 <= token < VOCAB_SIZE:
        raise ValueError(f"{token} is not a token id")
    v = int(VALUE_OF[token])
    return None if v < 0 else v


def is_voice_token(token: int) -> bool:
    """True for the tokens that fill a column: REST, HOLD and P_m."""
    return token == REST or token == HOLD or PITCH_BASE <= token < VOCAB_SIZE


def is_pitch(token: int) -> bool:
    return PITCH_BASE <= token < VOCAB_SIZE


def pitch_of(token: int) -> Optional[int]:
    """MIDI pitch of a P_m token, None for any other token."""
    return token - PITCH_BASE + PITCH_MIN if PITCH_BASE <= token < VOCAB_SIZE else None


def _family_token(name: str, base: int, x: int, lo: int, hi: int) -> int:
    if not lo <= x <= hi:
        raise ValueError(f"no token {name}_{x}: the range is {lo}..{hi}")
    return base + int(x) - lo


def nv_token(v: int) -> int:
    return _family_token("NV", NV_BASE, v, 1, MAX_VOICES)


def tsn_token(n: int) -> int:
    return _family_token("TSN", TSN_BASE, n, 1, MAX_TSN)


def tsd_token(d: int) -> int:
    if d not in TSD_VALUES:
        raise ValueError(f"no token TSD_{d}: the denominators are {TSD_VALUES}")
    return TSD_BASE + TSD_VALUES.index(d)


def beat_token(b: int) -> int:
    return _family_token("BEAT", BEAT_BASE, b, 0, MAX_BEATS - 1)


def sub_token(s: int) -> int:
    return _family_token("SUB", SUB_BASE, s, 0, TPQ - 1)


def pitch_token(m: int) -> int:
    return _family_token("P", PITCH_BASE, m, PITCH_MIN, PITCH_MAX)


def _nominal_ticks(n: int, d: int) -> int:
    return 4 * TPQ * n // d          # exact for every denominator in TSD_VALUES


_MAX_POS = MAX_BEATS * TPQ - 1       # 1151 ticks: the last position that has a name


# ------------------------------------------------------------- Untokenizable
#: Stable reason codes, in the order ``encode`` tests them.
REASON_CODES = ("invalid_score", "too_many_voices", "pitch_range", "off_lattice",
                "no_meter", "meter_range", "position_range")


class Untokenizable(ValueError):
    """A score the encoding cannot represent.

    ``str(e)`` is ``"<code>: <detail>"``; ``e.code`` is one of ``REASON_CODES``.
    """

    def __init__(self, code: str, detail: str = "") -> None:
        super().__init__(code, detail)
        self.code = code
        self.detail = detail

    def __str__(self) -> str:
        return f"{self.code}: {self.detail}" if self.detail else self.code

    @property
    def reason(self) -> str:
        return str(self)


def _quarters(ticks: int) -> str:
    return str(Fraction(ticks, TPQ))


def _check_tokenizable(score: Score) -> None:
    try:
        score.validate()
    except ValueError as exc:
        raise Untokenizable("invalid_score", str(exc)) from None
    nv = len(score.voices)
    if nv > MAX_VOICES:
        raise Untokenizable("too_many_voices", f"{nv} voices, the limit is {MAX_VOICES}")
    for vi, voice in enumerate(score.voices):
        for note in voice.notes:
            if not PITCH_MIN <= note.pitch <= PITCH_MAX:
                raise Untokenizable(
                    "pitch_range", f"voice {vi}: pitch {note.pitch} at {note.onset} is outside "
                    f"{PITCH_MIN}..{PITCH_MAX}")
    for bi, bar in enumerate(score.bars):
        for what, x in (("onset", bar.onset), ("length", bar.length), ("offset", bar.offset)):
            if (x * TPQ).denominator != 1:
                raise Untokenizable("off_lattice", f"bar {bi}: {what} {x} is not a multiple of 1/{TPQ} quarter")
    for vi, voice in enumerate(score.voices):
        for note in voice.notes:
            for what, x in (("onset", note.onset), ("duration", note.duration)):
                if (x * TPQ).denominator != 1:
                    raise Untokenizable(
                        "off_lattice", f"voice {vi}: note {what} {x} (note at {note.onset}) is not a "
                        f"multiple of 1/{TPQ} quarter")
    for bi, bar in enumerate(score.bars):
        if bar.meter is None:
            raise Untokenizable("no_meter", f"bar {bi} at {bar.onset} has no meter")
    for bi, bar in enumerate(score.bars):
        n, d = bar.meter
        if not 1 <= n <= MAX_TSN or d not in TSD_VALUES:
            raise Untokenizable(
                "meter_range", f"bar {bi}: meter {n}/{d} needs a numerator in 1..{MAX_TSN} and a "
                f"denominator in {TSD_VALUES}")


def _position_tokens(pos: int, what: str, bar_index: int) -> Tuple[int, int]:
    if not 0 <= pos <= _MAX_POS:
        raise Untokenizable(
            "position_range", f"bar {bar_index}: {what} at metric position {_quarters(pos)} quarters; "
            f"positions must be at least 0 and below {MAX_BEATS} quarters")
    return BEAT_BASE + pos // TPQ, SUB_BASE + pos % TPQ


# --------------------------------------------------------------------- encode
def encode(score: Score, add_eos: bool = True) -> List[int]:
    """Token ids of a complete piece: ``BOS NV_v bar* [EOS]``.

    Raises :class:`Untokenizable` (a ``ValueError``) with a reason code for a
    score the encoding cannot represent (design 4.7), and with the code
    ``invalid_score`` for one that fails ``Score.validate()``.
    """
    _check_tokenizable(score)
    nv = len(score.voices)

    # One column per slice start at which some voice changes state.
    columns: List[Tuple[Fraction, List[int]]] = []
    sounding = [False] * nv
    for sl in score.slices():
        changed = False
        tokens: List[int] = []
        for v in range(nv):
            pitch = sl.pitches[v]
            if pitch is None:
                if sounding[v]:
                    changed = True
                    sounding[v] = False
                tokens.append(REST)
            elif sl.onsets[v]:
                changed = True
                sounding[v] = True
                tokens.append(PITCH_BASE + pitch - PITCH_MIN)
            else:
                tokens.append(HOLD)
        if changed:
            columns.append((sl.start, tokens))

    out: List[int] = [BOS, NV_BASE + nv - 1]
    ci = 0
    n_columns = len(columns)
    meter: Optional[Tuple[int, int]] = None
    for bi, bar in enumerate(score.bars):
        out.append(BAR)
        bar_meter = (int(bar.meter[0]), int(bar.meter[1]))
        if bar_meter != meter:
            meter = bar_meter
            out.append(TSN_BASE + meter[0] - 1)
            out.append(TSD_BASE + TSD_VALUES.index(meter[1]))
        offset = (bar.offset * TPQ).numerator
        if offset != 0:
            out.append(FROM)
            out.extend(_position_tokens(offset, "the bar starts", bi))
        bar_end = bar.end
        last_beat_tok = -1                     # BEAT_b is written when the beat changes
        while ci < n_columns and columns[ci][0] < bar_end:
            time, tokens = columns[ci]
            pos = offset + ((time - bar.onset) * TPQ).numerator
            beat_tok, sub_tok = _position_tokens(pos, "a column", bi)
            if beat_tok != last_beat_tok:
                last_beat_tok = beat_tok
                out.append(beat_tok)
            out.append(sub_tok)
            out.extend(tokens)
            ci += 1
        end = offset + (bar.length * TPQ).numerator
        if end != _nominal_ticks(*meter):
            out.append(TO)
            out.extend(_position_tokens(end, "the bar ends", bi))
    if add_eos:
        out.append(EOS)
    return out


# ---------------------------------------------------------------------- State
(_M_START, _M_NV, _M_FIRST_BAR, _M_BODY, _M_TSD, _M_FROM_BEAT, _M_FROM_SUB, _M_COL_SUB,
 _M_VOICE, _M_TO_BEAT, _M_TO_SUB, _M_BAR_END, _M_END) = range(13)
_MODE_NAMES = ("start", "after BOS/CONT", "before the first BAR", "in a bar, between columns", "after TSN",
               "after FROM", "after FROM BEAT", "after a column's BEAT", "inside a column",
               "after TO", "after TO BEAT", "after TO BEAT SUB", "after EOS")
_SILENT, _SOUNDING, _UNDETERMINED = 0, 1, 2


class State:
    """Incremental grammar of the token sequence.

    ``push`` consumes one token and raises ``ValueError`` if the grammar does
    not permit it; ``allowed`` gives the mask of tokens permitted next;
    ``complete`` tells whether the sequence may stop here; ``features`` gives
    the three input-feature values of the token pushed last.

    Read-only attributes for callers that build further masks (all times and
    positions in ticks of 1/48 quarter):

    ``n_tokens``   tokens pushed so far
    ``is_cont``    the sequence began with ``CONT``
    ``n_voices``   v of ``NV_v`` (0 before it)
    ``meter``      ``(n, d)`` in force, None before the first time signature
    ``bar_index``  index of the current bar in this sequence, -1 before the first
    ``bar_onset``  time of the current bar's start, counted from the sequence start
    ``bar_from``   metric position at which the current bar starts (0 without ``FROM``)
    ``position``   metric position of the current (last stated) column of this bar, or None
    ``time``       time of that column counted from the sequence start, or None
    ``voice``      index of the voice the next token belongs to, None outside a column
    ``pitches``    per voice: None silent, a MIDI pitch, or ``UNKNOWN`` (-1) for a voice of a
                   ``CONT`` sequence that has not been given a note or a rest yet
    ``column_changed``  True once a voice token of the current column has changed its voice:
                   ``P_m``, or ``REST`` for a voice that was sounding or undetermined. False
                   while the column has only ``HOLD`` and ``REST`` of silent voices, and
                   before the first column of a bar. ``encode`` writes no column that ends False.
    """

    def __init__(self, ids: Optional[Sequence[int]] = None) -> None:
        self._mode = _M_START
        self._feat: Tuple[int, int, int] = (0, 0, 0)
        self.n_tokens = 0
        self.is_cont = False
        self.n_voices = 0
        self.meter: Optional[Tuple[int, int]] = None
        self.bar_index = -1
        self.bar_onset = 0
        self.bar_from = 0
        self.position: Optional[int] = None
        self.voice: Optional[int] = None
        self.pitches: List[Optional[int]] = []
        self.column_changed = False
        self._vstate: List[int] = []
        self._nominal = 0            # ticks, nominal length of a bar in the current meter
        self._cap = _MAX_POS         # last position a FROM or a column may take
        self._can_ts = False         # directly after BAR
        self._can_from = False       # after BAR or its time signature
        self._tsn = 0                # numerator waiting for its TSD
        self._beat = 0               # beat waiting for its SUB
        self._to_min = 0             # lowest position the pending TO may state
        self._bar_to: Optional[int] = None
        if ids is not None:
            for token in ids:
                self.push(token)

    # ------------------------------------------------------------- queries
    @property
    def time(self) -> Optional[int]:
        if self.position is None:
            return None
        return self.bar_onset + self.position - self.bar_from

    @property
    def complete(self) -> bool:
        """The sequence may stop here: after a whole column, after ``BAR`` with its
        optional parts complete, after ``TO BEAT SUB`` or after ``EOS``. False while a
        bar has reached its nominal end and still needs its ``TO``."""
        mode = self._mode
        if mode == _M_BODY:
            return self.meter is not None and self._last_position() < self._nominal
        return mode == _M_BAR_END or mode == _M_END

    def features(self) -> Tuple[int, int, int]:
        """``(voice, beat, sub)`` of the token pushed last (design 4.8); zeros before any."""
        return self._feat

    def allowed(self) -> np.ndarray:
        """bool [VOCAB_SIZE]: exactly the tokens the grammar permits next. A new array each call."""
        mask = np.zeros(VOCAB_SIZE, dtype=bool)
        for lo, hi in self._ranges():
            mask[lo:hi] = True
        return mask

    def copy(self) -> "State":
        other = State.__new__(State)
        other.__dict__.update(self.__dict__)
        other.pitches = list(self.pitches)
        other._vstate = list(self._vstate)
        return other

    def __repr__(self) -> str:
        return (f"State({_MODE_NAMES[self._mode]}, tokens={self.n_tokens}, bar={self.bar_index}, "
                f"position={self.position}, voice={self.voice}, complete={self.complete})")

    # ------------------------------------------------------------- grammar
    def _last_position(self) -> int:
        """The position already reached in the current bar: its last column, else its start."""
        return self.bar_from if self.position is None else self.position

    def _ranges(self) -> List[Tuple[int, int]]:
        """Half-open id ranges of the tokens permitted next; the one source of the grammar."""
        mode = self._mode
        if mode == _M_VOICE:
            if self._vstate[self.voice] == _SILENT:
                return [(REST, REST + 1), (PITCH_BASE, VOCAB_SIZE)]
            return [(REST, HOLD + 1), (PITCH_BASE, VOCAB_SIZE)]
        if mode == _M_BODY:
            out: List[Tuple[int, int]] = []
            if self._can_ts:
                out.append((TSN_BASE, TSN_BASE + MAX_TSN))
            if self.meter is None:               # first bar: the time signature is mandatory
                return out
            if self._can_from:
                out.append((FROM, FROM + 1))
            cap = self._cap
            if self.position is None:            # first column: any position from the bar's start
                last = self.bar_from
                out.append((BEAT_BASE + last // TPQ, BEAT_BASE + cap // TPQ + 1))
            else:                                # later columns: strictly after the last one
                last = self.position
                b, s = divmod(last, TPQ)
                top_b = cap // TPQ
                if b < top_b:
                    out.append((BEAT_BASE + b + 1, BEAT_BASE + top_b + 1))
                top_s = min(TPQ - 1, cap - TPQ * b)
                if s < top_s:
                    out.append((SUB_BASE + s + 1, SUB_BASE + top_s + 1))
            if last < _MAX_POS:
                out.append((TO, TO + 1))
            if last < self._nominal:             # otherwise the bar needs TO before it can end
                out.append((EOS, EOS + 1))
                out.append((BAR, BAR + 1))
            return out
        if mode == _M_COL_SUB:
            base = TPQ * self._beat
            low = self.bar_from if self.position is None else self.position + 1
            return [(SUB_BASE + max(0, low - base), SUB_BASE + min(TPQ - 1, self._cap - base) + 1)]
        if mode == _M_START:
            return [(BOS, BOS + 1), (CONT, CONT + 1)]
        if mode == _M_NV:
            return [(NV_BASE, NV_BASE + MAX_VOICES)]
        if mode == _M_FIRST_BAR:
            return [(BAR, BAR + 1)]
        if mode == _M_TSD:
            return [(TSD_BASE, TSD_BASE + len(TSD_VALUES))]
        if mode == _M_FROM_BEAT:
            return [(BEAT_BASE, BEAT_BASE + self._cap // TPQ + 1)]
        if mode == _M_FROM_SUB:
            return [(SUB_BASE, SUB_BASE + min(TPQ - 1, self._cap - TPQ * self._beat) + 1)]
        if mode == _M_TO_BEAT:
            return [(BEAT_BASE + self._to_min // TPQ, BEAT_BASE + MAX_BEATS)]
        if mode == _M_TO_SUB:
            return [(SUB_BASE + max(0, self._to_min - TPQ * self._beat), SUB_BASE + TPQ)]
        if mode == _M_BAR_END:
            return [(EOS, EOS + 1), (BAR, BAR + 1)]
        return []                                # after EOS

    def _begin_bar(self) -> None:
        if self.bar_index >= 0:
            end = self._nominal if self._bar_to is None else self._bar_to
            self.bar_onset += end - self.bar_from
        self.bar_index += 1
        self.bar_from = 0
        self._bar_to = None
        self.position = None
        self.column_changed = False
        self._can_ts = True
        self._can_from = True
        self._mode = _M_BODY

    def push(self, token: int) -> None:
        """Consume one token; ``ValueError`` if the grammar does not permit it here."""
        token = int(token)
        for lo, hi in self._ranges():
            if lo <= token < hi:
                break
        else:
            raise ValueError(
                f"token {token_name(token)} is not allowed at index {self.n_tokens} "
                f"({_MODE_NAMES[self._mode]}); allowed: {_describe_ranges(self._ranges())}")
        mode = self._mode
        feat = (0, 0, 0)
        if mode == _M_VOICE:
            v = self.voice
            if token == REST:
                if self._vstate[v] != _SILENT:
                    self.column_changed = True
                self._vstate[v] = _SILENT
                self.pitches[v] = None
            elif token != HOLD:
                self.column_changed = True
                self._vstate[v] = _SOUNDING
                self.pitches[v] = token - PITCH_BASE + PITCH_MIN
            elif self._vstate[v] == _UNDETERMINED:   # held in from before a CONT excerpt
                self._vstate[v] = _SOUNDING
            v += 1
            feat = (v, 1 + self.position // TPQ, 1 + self.position % TPQ)
            if v == self.n_voices:
                self.voice = None
                self._mode = _M_BODY
            else:
                self.voice = v
        elif mode == _M_BODY:
            if token >= SUB_BASE:                    # a column in the beat of the previous one
                s = token - SUB_BASE
                beat = self.position // TPQ
                self.position = TPQ * beat + s
                self.voice = 0
                self.column_changed = False
                self._mode = _M_VOICE
                feat = (0, 1 + beat, 1 + s)
            elif token >= BEAT_BASE:                 # a column that states its beat
                self._beat = token - BEAT_BASE
                self._can_ts = self._can_from = False
                self._mode = _M_COL_SUB
                feat = (0, 1 + self._beat, 0)
            elif token >= TSN_BASE:
                self._tsn = token - TSN_BASE + 1
                self._can_ts = False
                self._mode = _M_TSD
            elif token == FROM:
                self._can_ts = self._can_from = False
                self._mode = _M_FROM_BEAT
            elif token == TO:
                self._to_min = self._last_position() + 1
                self._mode = _M_TO_BEAT
            elif token == BAR:
                self._begin_bar()
            else:
                self._mode = _M_END
        elif mode == _M_COL_SUB:
            s = token - SUB_BASE
            self.position = TPQ * self._beat + s
            self.voice = 0
            self.column_changed = False
            self._mode = _M_VOICE
            feat = (0, 1 + self._beat, 1 + s)
        elif mode == _M_START:
            self.is_cont = token == CONT
            self._mode = _M_NV
        elif mode == _M_NV:
            self.n_voices = token - NV_BASE + 1
            self._vstate = [_UNDETERMINED if self.is_cont else _SILENT] * self.n_voices
            self.pitches = [UNKNOWN if self.is_cont else None] * self.n_voices
            self._mode = _M_FIRST_BAR
        elif mode == _M_FIRST_BAR:
            self._begin_bar()
        elif mode == _M_TSD:
            self.meter = (self._tsn, TSD_VALUES[token - TSD_BASE])
            self._nominal = _nominal_ticks(*self.meter)
            # A FROM or column at or beyond the nominal end forces a TO after it, so it must
            # leave a position free for that TO.
            self._cap = _MAX_POS if self._nominal > _MAX_POS else _MAX_POS - 1
            self._mode = _M_BODY
        elif mode == _M_FROM_BEAT:
            self._beat = token - BEAT_BASE
            self._mode = _M_FROM_SUB
            feat = (0, 1 + self._beat, 0)
        elif mode == _M_FROM_SUB:
            s = token - SUB_BASE
            self.bar_from = TPQ * self._beat + s
            self._mode = _M_BODY
            feat = (0, 1 + self._beat, 1 + s)
        elif mode == _M_TO_BEAT:
            self._beat = token - BEAT_BASE
            self._mode = _M_TO_SUB
            feat = (0, 1 + self._beat, 0)
        elif mode == _M_TO_SUB:
            s = token - SUB_BASE
            self._bar_to = TPQ * self._beat + s
            self._mode = _M_BAR_END
            feat = (0, 1 + self._beat, 1 + s)
        elif token == BAR:                           # _M_BAR_END
            self._begin_bar()
        else:
            self._mode = _M_END
        self._feat = feat
        self.n_tokens += 1


def _describe_ranges(ranges: Sequence[Tuple[int, int]]) -> str:
    parts = [VOCAB[lo] if hi - lo == 1 else f"{VOCAB[lo]}..{VOCAB[hi - 1]}" for lo, hi in ranges]
    return ", ".join(parts) if parts else "nothing"


# --------------------------------------------------------------------- decode
def _as_int_list(ids: Sequence[int]) -> List[int]:
    if isinstance(ids, np.ndarray):
        return [int(x) for x in ids.reshape(-1).tolist()]
    return [int(x) for x in ids]


def decode(ids: Sequence[int], piece_id: str = "decoded") -> Score:
    """Rebuild the score of a token sequence (design 4.6).

    Accepts full pieces, excerpts (``CONT``) and sequences without ``EOS``.
    Trailing ``PAD`` is ignored, and so is anything after the last point at
    which the sequence could stop (``State.complete``): a column, ``FROM`` or
    ``TO`` cut off in the middle, or columns beyond the nominal end of a bar
    that never got their ``TO``. A ``HOLD`` of a note that began before a
    ``CONT`` excerpt is dropped. A bar without ``TO`` runs to its nominal end,
    and notes still sounding last until the end of the last bar.

    Raises ``ValueError`` for a sequence ``State`` does not accept and for one
    that has no complete bar (fewer than ``(BOS|CONT) NV_v BAR TSN_n TSD_d``).
    """
    seq = _as_int_list(ids)
    while seq and seq[-1] == PAD:
        seq.pop()
    state = State()
    n = 0
    for i, token in enumerate(seq):
        state.push(token)
        if state.complete:
            n = i + 1
    if n == 0:
        raise ValueError("decode: the sequence has no complete bar")

    nv = seq[1] - NV_BASE + 1
    notes: List[List[Note]] = [[] for _ in range(nv)]
    open_onset: List[Optional[int]] = [None] * nv     # ticks; None = no note that can be rebuilt
    open_pitch = [0] * nv
    bars: List[Bar] = []
    meter: Tuple[int, int] = (0, 0)
    bar_onset = 0                                      # ticks
    i = 2
    while i < n and seq[i] == BAR:
        i += 1
        if i < n and TSN_BASE <= seq[i] < TSD_BASE:
            meter = (seq[i] - TSN_BASE + 1, TSD_VALUES[seq[i + 1] - TSD_BASE])
            i += 2
        start = 0
        if i < n and seq[i] == FROM:
            start = TPQ * (seq[i + 1] - BEAT_BASE) + seq[i + 2] - SUB_BASE
            i += 3
        beat = 0
        while i < n and BEAT_BASE <= seq[i] < PITCH_BASE:
            if seq[i] < SUB_BASE:
                beat = seq[i] - BEAT_BASE
                i += 1
            time = bar_onset + TPQ * beat + seq[i] - SUB_BASE - start
            i += 1
            for v in range(nv):
                token = seq[i + v]
                if token == HOLD:
                    continue
                if open_onset[v] is not None:
                    notes[v].append(Note(Fraction(open_onset[v], TPQ), Fraction(time - open_onset[v], TPQ),
                                         open_pitch[v]))
                    open_onset[v] = None
                if token != REST:
                    open_onset[v] = time
                    open_pitch[v] = token - PITCH_BASE + PITCH_MIN
            i += nv
        end = _nominal_ticks(*meter)
        if i < n and seq[i] == TO:
            end = TPQ * (seq[i + 1] - BEAT_BASE) + seq[i + 2] - SUB_BASE
            i += 3
        bars.append(Bar(Fraction(bar_onset, TPQ), Fraction(end - start, TPQ), meter, Fraction(start, TPQ)))
        bar_onset += end - start
    for v in range(nv):
        if open_onset[v] is not None:
            notes[v].append(Note(Fraction(open_onset[v], TPQ), Fraction(bar_onset - open_onset[v], TPQ),
                                 open_pitch[v]))
    score = Score(piece_id, [Voice(f"v{v}", notes[v]) for v in range(nv)], bars)
    score.validate()
    return score


# ------------------------------------------------------------------- features
def _id_array(ids: Sequence[int]) -> np.ndarray:
    a = np.asarray(ids, dtype=np.int64).reshape(-1)
    if a.size and (a.min() < 0 or a.max() >= VOCAB_SIZE):
        raise ValueError("token ids must lie in 0..%d" % (VOCAB_SIZE - 1))
    return a


def features(ids: Sequence[int]) -> np.ndarray:
    """int64 [T, 3]: the ``voice``, ``beat`` and ``sub`` channels of every token (design 4.8).

    A pure function of the ids that never fails on ids of the vocabulary, so it
    also serves padded and truncated sequences:

    * ``voice``: k for the k-th of a run of consecutive voice tokens, else 0;
    * ``beat``: 1 + b on ``BEAT_b``; on ``SUB`` and voice tokens 1 + the beat of the
      nearest ``BEAT`` before them in the same bar; 0 on everything else;
    * ``sub``: 1 + s on ``SUB_s``; on voice tokens 1 + the tick of the nearest ``SUB``
      before them in the same bar; 0 on everything else and wherever ``beat`` is 0.

    For any sequence ``State`` accepts this equals ``State.features()`` token by token.
    """
    a = _id_array(ids)
    t = a.shape[0]
    out = np.zeros((t, 3), dtype=np.int64)
    if t == 0:
        return out
    idx = np.arange(t)
    is_voice = IS_VOICE[a]
    is_beat = (a >= BEAT_BASE) & (a < SUB_BASE)
    is_sub = (a >= SUB_BASE) & (a < PITCH_BASE)
    # index of the nearest non-voice token / BEAT / SUB / context reset at or before each token
    last_other = np.maximum.accumulate(np.where(is_voice, -1, idx))
    last_beat = np.maximum.accumulate(np.where(is_beat, idx, -1))
    last_sub = np.maximum.accumulate(np.where(is_sub, idx, -1))
    reset = (a == BAR) | (a == PAD) | (a == BOS) | (a == CONT) | (a == EOS)
    last_reset = np.maximum.accumulate(np.where(reset, idx, -1))
    has_beat = (is_sub | is_voice) & (last_beat > last_reset)
    has_sub = has_beat & (is_sub | (last_sub > last_reset))
    out[:, 0] = np.where(is_voice, np.minimum(idx - last_other, FEATURE_SIZES[0] - 1), 0)
    out[:, 1] = np.where(is_beat, a - (BEAT_BASE - 1), np.where(has_beat, a[last_beat] - (BEAT_BASE - 1), 0))
    out[:, 2] = np.where(has_sub, a[last_sub] - (SUB_BASE - 1), 0)
    return out


# ------------------------------------------------------- bars, excerpts, dump
def bar_starts(ids: Sequence[int]) -> List[int]:
    """Indices of the ``BAR`` tokens."""
    return np.flatnonzero(np.asarray(ids).reshape(-1) == BAR).tolist()


def excerpt(ids: Sequence[int], bar: int, max_len: int) -> List[int]:
    """A training crop of at most ``max_len`` tokens that starts at bar ``bar`` (design 4.5).

    ``ids`` is a full sequence as ``encode`` returns it and ``bar`` an index
    into ``bar_starts(ids)``. For ``bar > 0`` the crop is ``CONT NV_v BAR TSN_n
    TSD_d`` with the meter in force at that bar, then the rest of that bar,
    then as many whole following bars as fit. For ``bar == 0`` it is the
    original sequence cut after the last whole bar that fits, so it keeps
    ``BOS`` and is the whole sequence when that fits. ``EOS`` is included only
    if the crop reaches the end of the piece and there is room for it.

    Raises ``ValueError`` if not even the first bar fits in ``max_len`` (pick
    another bar) and ``IndexError`` for a bar index out of range.
    """
    a = np.asarray(ids, dtype=np.int64).reshape(-1)
    n = a.shape[0]
    while n and a[n - 1] == PAD:
        n -= 1
    if n < 2 or a[0] != BOS or not NV_BASE <= a[1] < TSN_BASE:
        raise ValueError("excerpt needs a full sequence that starts with BOS NV_v")
    has_eos = a[n - 1] == EOS
    body_end = n - 1 if has_eos else n
    starts = np.flatnonzero(a[:body_end] == BAR)
    n_bars = starts.shape[0]
    if not 0 <= bar < n_bars:
        raise IndexError(f"bar {bar} is out of range, the sequence has {n_bars} bars")
    ends = np.append(starts[1:], body_end)
    start = int(starts[bar])
    if bar == 0:
        head = a[:start].tolist()
        body = start
    else:
        after = a[np.minimum(starts[:bar + 1] + 1, n - 1)]
        with_ts = np.flatnonzero((after >= TSN_BASE) & (after < TSD_BASE))
        if with_ts.size == 0:
            raise ValueError("excerpt: no time signature at or before bar %d" % bar)
        ts = int(starts[with_ts[-1]])
        head = [CONT, int(a[1]), BAR, int(a[ts + 1]), int(a[ts + 2])]
        body = start + (3 if with_ts[-1] == bar else 1)
    last = int(np.searchsorted(ends, body + max_len - len(head), side="right")) - 1
    if last < bar:
        raise ValueError(
            f"excerpt: bar {bar} alone needs {len(head) + int(ends[bar]) - body} tokens, max_len is {max_len}")
    out = head + a[body:int(ends[last])].tolist()
    if has_eos and last == n_bars - 1 and len(out) < max_len:
        out.append(EOS)
    return out


def describe(ids: Sequence[int]) -> str:
    """Readable dump for debugging: token names, one bar per line.

    The first line holds whatever precedes the first ``BAR``. Each bar line is
    ``<bar index> @<index of its BAR token>:`` and the bar's tokens, with ``|``
    before every column and before ``FROM`` and ``TO``. ``EOS`` and padding
    (``PAD*<count>``) get lines of their own. Apart from the padding count,
    removing the line prefixes and the ``|`` leaves the token names in order.
    """
    seq = _as_int_list(ids)
    lines: List[str] = []
    cur: List[str] = []
    bar = -1
    i, n = 0, len(seq)
    while i < n:
        token = seq[i]
        if token == PAD:
            j = i
            while j < n and seq[j] == PAD:
                j += 1
            if cur:
                lines.append(" ".join(cur))
            lines.append("PAD" if j - i == 1 else f"PAD*{j - i}")
            cur = []
            i = j
            continue
        if token == BAR:
            if cur:
                lines.append(" ".join(cur))
            bar += 1
            cur = [f"{bar:>4} @{i}:", "BAR"]
        elif token == EOS:
            if cur:
                lines.append(" ".join(cur))
            lines.append("EOS")
            cur = []
        else:
            prev = seq[i - 1] if i else PAD
            in_bar = bar >= 0 and bool(cur)
            if in_bar and (
                token in (FROM, TO)
                or (BEAT_BASE <= token < SUB_BASE and prev not in (FROM, TO))
                or (SUB_BASE <= token < PITCH_BASE and not BEAT_BASE <= prev < SUB_BASE)
            ):
                cur.append("|")
            cur.append(token_name(token))
        i += 1
    if cur:
        lines.append(" ".join(cur))
    return "\n".join(lines)
