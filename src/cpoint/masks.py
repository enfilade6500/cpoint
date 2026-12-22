"""Masks for the ``mask_fn`` hook of :func:`cpoint.sample.generate`.

``generate`` always applies the grammar of :class:`cpoint.tokens.State`. A mask
from this module is called as ``mask(state, logits)`` before every sampled
token and returns a bool array ``[VOCAB_SIZE]`` (True = allowed) or ``None``
for no restriction; ``generate`` samples a token only if the grammar and the
mask both allow it::

    mask = combine(canonical(), max_bars(8, min_bars=4))
    ids = generate(model, prefix, max_new, mask_fn=mask)

``canonical()``             only what ``tokens.encode`` would write (design 4.8)
``max_bars(n, min_bars)``   at most ``n`` bars, at least ``min_bars``
``pitch_range(low, high)``  pitch limits, for all voices or per voice
``fixed_voices(n)``         the piece has ``n`` voices
``no_parallels()``          no parallel perfect fifths, octaves or unisons
``combine(*masks)``         all of them at once

Every mask is a :class:`Mask`. The masks read the state and never change it.
Apart from two counters they keep no memory of earlier steps (``no_parallels``
remembers how the voices sounded when the current column began, and checks
that the note is still about that column), so one mask object serves any
number of ``generate`` calls, and a prefix may stop anywhere, also in the
middle of a column. The arrays they return are read-only and may
be shared between calls. ``max_bars`` is the one mask that reads the logits
(see there); the others depend on the state alone.

No mask ever leaves the grammar without a token. If what a mask wants to forbid
at some step is everything the grammar allows there, it forbids nothing at that
step and adds one to its ``relaxed`` counter. The masks of this module are
written so that this does not happen, alone or combined with each other; the
counter is there to show it, and to catch a contradictory combination with a
mask from elsewhere.

The masks need the real grammar state: they use ``State.allowed()``,
``copy()``, ``features()`` and the read-only attributes ``voice``,
``n_voices``, ``pitches``, ``column_changed``, ``meter`` and ``bar_index``.
Standard library and numpy only.
"""
from __future__ import annotations

from typing import Any, Callable, List, Optional, Sequence, Tuple, Union

import numpy as np

from .tokens import (BAR, BEAT_BASE, EOS, HOLD, MAX_VOICES, NV_BASE, PITCH_BASE, PITCH_MAX, PITCH_MIN, REST,
                     SUB_BASE, TPQ, TSD_BASE, TSD_VALUES, TSN_BASE, VOCAB_SIZE)

__all__ = ["Mask", "canonical", "max_bars", "pitch_range", "fixed_voices", "no_parallels", "combine"]

#: Anything ``generate`` accepts as ``mask_fn``.
MaskFn = Callable[[Any, Optional[np.ndarray]], Optional[np.ndarray]]
Bound = Union[None, int, Sequence[Optional[int]]]


def _frozen(mask: np.ndarray) -> np.ndarray:
    mask.setflags(write=False)
    return mask


def _all_but(*tokens: int) -> np.ndarray:
    mask = np.ones(VOCAB_SIZE, dtype=bool)
    mask[list(tokens)] = False
    return _frozen(mask)


class Mask:
    """Base of the masks: ``mask(state, logits)`` is what ``generate`` calls.

    ``calls``    steps at which the mask was asked
    ``relaxed``  steps at which it gave way because it would have left the grammar no token

    Subclasses implement ``restrict``.
    """

    def __init__(self) -> None:
        self.calls = 0
        self.relaxed = 0

    def __call__(self, state: Any, logits: Optional[np.ndarray] = None) -> Optional[np.ndarray]:
        return self.apply(state, np.asarray(state.allowed(), dtype=bool), logits)

    def apply(self, state: Any, allowed: np.ndarray, logits: Optional[np.ndarray] = None) -> Optional[np.ndarray]:
        """The same as calling the mask, for a caller that already holds ``state.allowed()``."""
        self.calls += 1
        mask = self.restrict(state, allowed, logits)
        if mask is None:
            return None
        if not (mask & allowed).any():
            if allowed.any():            # after EOS the grammar itself has nothing: not a relaxation
                self.relaxed += 1
            return None
        return mask

    def restrict(self, state: Any, allowed: np.ndarray, logits: Optional[np.ndarray]) -> Optional[np.ndarray]:
        """The tokens this mask allows at this step (None = all). ``allowed`` is the grammar's mask."""
        raise NotImplementedError

    def reset(self) -> None:
        """Set the counters back to zero."""
        self.calls = 0
        self.relaxed = 0

    def __str__(self) -> str:
        """How the mask was made, e.g. ``max_bars(8, min_bars=4, end_threshold=0.5)``."""
        return self._describe()

    def __repr__(self) -> str:
        return f"<{self._describe()}: {self.calls} calls, {self.relaxed} relaxed>"

    def _describe(self) -> str:
        return type(self).__name__


# ------------------------------------------------------------------ canonical
def _completes(state: Any, sub_token: int) -> str:
    """What the grammatical ``SUB`` token would complete here: a "column" position, "from" or "to".

    The state does not say which of the three a ``BEAT`` belonged to, so the
    token is tried on a copy: a column goes on to its voice tokens, ``FROM``
    leaves the bar open for columns, ``TO`` closes it.
    """
    probe = state.copy()
    probe.push(sub_token)
    if probe.voice is not None:
        return "column"
    return "from" if probe.allowed()[BEAT_BASE:SUB_BASE].any() else "to"


class _Canonical(Mask):
    _NO_HOLD = _all_but(HOLD)
    _NO_HOLD_NO_REST = _all_but(HOLD, REST)

    def restrict(self, state: Any, allowed: np.ndarray, logits: Optional[np.ndarray]) -> Optional[np.ndarray]:
        v = state.voice
        if v is not None:
            # A column in which no voice changes: the last voice must change if none has.
            if v != state.n_voices - 1 or state.column_changed:
                return None
            return self._NO_HOLD_NO_REST if state.pitches[v] is None else self._NO_HOLD
        meter = state.meter
        if meter is None:
            return None
        if allowed[TSD_BASE]:
            # A time signature equal to the meter in force: decided at its denominator.
            token = TSD_BASE + TSD_VALUES.index(meter[1])
            probe = state.copy()
            probe.push(token)
            return _all_but(token) if probe.meter == meter else None
        _, beat, sub = state.features()
        if beat == 0 or sub != 0:
            return None
        # The last token was a BEAT: the SUB that follows completes a position.
        beat -= 1
        if beat == 0 and allowed[SUB_BASE] and _completes(state, SUB_BASE) == "from":
            return _all_but(SUB_BASE)                       # FROM at position 0
        end_beat, end_sub = divmod(4 * TPQ * meter[0] // meter[1], TPQ)
        if beat == end_beat and allowed[SUB_BASE + end_sub] and _completes(state, SUB_BASE + end_sub) == "to":
            return _all_but(SUB_BASE + end_sub)             # TO at the nominal end of the bar
        return None

    def _describe(self) -> str:
        return "canonical()"


def canonical() -> Mask:
    """Forbid what the grammar accepts but ``tokens.encode`` never writes (design 4.8).

    * a column in which no voice changes: if no earlier voice token of the
      column was a change, its last voice token must be one (``P_m``, or
      ``REST`` for a voice that was sounding or undetermined; never ``HOLD``,
      and not ``REST`` for a voice already silent);
    * a time signature equal to the meter already in force (decided at ``TSD``);
    * ``FROM`` at position 0;
    * ``TO`` at the nominal end of the bar.

    A sequence that starts with ``BOS``, was generated under this mask from a
    canonical prefix and ends with ``EOS`` satisfies ``encode(decode(ids)) ==
    ids``. Each of the four always leaves another token, so the mask never
    relaxes.
    """
    return _Canonical()


# ------------------------------------------------------------------- max_bars
def _only(*tokens: int) -> np.ndarray:
    mask = np.zeros(VOCAB_SIZE, dtype=bool)
    mask[list(tokens)] = True
    return _frozen(mask)


class _MaxBars(Mask):
    _NO_BAR = _all_but(BAR)
    _NO_EOS = _all_but(EOS)
    _NO_BAR_NO_EOS = _all_but(BAR, EOS)
    _ONLY_EOS = _only(EOS)

    def __init__(self, n: Optional[int], min_bars: Optional[int], end_threshold: Optional[float]) -> None:
        super().__init__()
        for name, value in (("n", n), ("min_bars", min_bars)):
            if value is not None and (int(value) != value or value < 1):
                raise ValueError(f"max_bars: {name} must be a whole number of bars, at least 1; got {value!r}")
        if n is not None and min_bars is not None and min_bars > n:
            raise ValueError(f"max_bars: min_bars={min_bars} is more than n={n}")
        if end_threshold is not None and not 0.0 < end_threshold <= 1.0:
            raise ValueError(f"max_bars: end_threshold must be in (0, 1] or None, got {end_threshold!r}")
        self.n = None if n is None else int(n)
        self.min_bars = None if min_bars is None else int(min_bars)
        self.end_threshold = end_threshold

    def restrict(self, state: Any, allowed: np.ndarray, logits: Optional[np.ndarray]) -> Optional[np.ndarray]:
        bars = state.bar_index + 1                           # bars begun, the current one included
        if self.n is not None and bars >= self.n:
            if not allowed[BAR]:
                return None            # inside a column or a position, or the bar must state its TO first
            # The last bar could end here: the grammar offers BAR and EOS.
            if self.end_threshold is None or logits is None:
                return self._NO_BAR
            with np.errstate(invalid="ignore", over="ignore"):
                z = np.where(allowed, np.asarray(logits, dtype=np.float64), -np.inf)
                z = np.exp(z - z.max())
                p_end = (z[BAR] + z[EOS]) / z.sum()
            if not np.isfinite(p_end):                       # non-finite logits: generate reports them
                return self._NO_BAR
            return self._ONLY_EOS if p_end >= self.end_threshold else self._NO_BAR_NO_EOS
        if self.min_bars is not None and bars < self.min_bars and allowed[EOS]:
            return self._NO_EOS
        return None

    def _describe(self) -> str:
        return f"max_bars({self.n}, min_bars={self.min_bars}, end_threshold={self.end_threshold})"


def max_bars(n: Optional[int], min_bars: Optional[int] = None, end_threshold: Optional[float] = 0.5) -> Mask:
    """At most ``n`` bars in the sequence, and at least ``min_bars`` if given.

    Bars are counted over the whole sequence, a prefix's bars included, as the
    ``BAR`` tokens so far. ``n=None`` sets no upper limit.

    * Before bar ``min_bars`` has begun, ``EOS`` is not allowed.
    * In bar ``n`` (the last one) no further ``BAR`` is allowed: the piece can
      only end, with ``EOS`` where the grammar allows it. After ``TO BEAT
      SUB`` that is the only token left.

    When is the last bar over? In this encoding nothing in the tokens says so
    before the next ``BAR``: a bar that stops after its first column and a
    bar with eight columns are both whole bars. The only judge is the model,
    and a mask cannot move the probability the model gives to ``BAR`` over to
    ``EOS``; if ``BAR`` is simply removed, that probability goes to whatever
    else is allowed, which is mostly further columns of the same bar, and the
    last bar fills up with notes the model did not want. So, wherever the last
    bar could end, the mask reads the logits: if the model's own probability
    that the bar ends here (``BAR`` plus ``EOS``, among the tokens the grammar
    allows, at temperature 1) is at least ``end_threshold``, only ``EOS`` is
    allowed; otherwise neither ``BAR`` nor ``EOS`` is, and the bar goes on.
    The end of the last bar is thus decided, not sampled.

    ``end_threshold=None``, or a call without logits, gives the plain mask: in
    the last bar ``BAR`` is removed and ``EOS`` stays wherever the grammar
    allows it.

    In the decoded score the last bar is a whole bar either way: the grammar
    gives ``EOS`` inside a bar only while the bar has not passed its nominal
    end, such a bar runs to its nominal end with its last notes held, and a
    bar of any other length states it with ``TO`` first. The mask never asks
    for ``EOS`` where the grammar withholds it and never removes every way
    on, so it does not relax.
    """
    return _MaxBars(n, min_bars, end_threshold)


# ---------------------------------------------------------------- pitch_range
def _per_voice(bound: Bound, name: str) -> Tuple[Optional[int], List[Optional[int]]]:
    """(the bound of every voice, or the bounds per voice)."""
    if bound is None or isinstance(bound, (int, np.integer)):
        return (None if bound is None else int(bound)), []
    values = [None if b is None else int(b) for b in bound]
    if not values:
        raise ValueError(f"pitch_range: {name} is an empty list")
    return None, values


class _PitchRange(Mask):
    def __init__(self, low: Bound, high: Bound) -> None:
        super().__init__()
        self._low_all, self._low = _per_voice(low, "low")
        self._high_all, self._high = _per_voice(high, "high")
        self._args = (low, high)
        self._masks: List[Optional[np.ndarray]] = []
        for v in range(MAX_VOICES):
            self._masks.append(self._build(v))

    def _build(self, v: int) -> Optional[np.ndarray]:
        lo = self._low[v] if v < len(self._low) else self._low_all
        hi = self._high[v] if v < len(self._high) else self._high_all
        if lo is None and hi is None:
            return None
        lo = PITCH_MIN if lo is None else max(lo, PITCH_MIN)
        hi = PITCH_MAX if hi is None else min(hi, PITCH_MAX)
        if lo > hi:
            raise ValueError(f"pitch_range: voice {v} is left without a pitch (low {lo}, high {hi}, "
                             f"the tokens cover {PITCH_MIN}..{PITCH_MAX})")
        mask = np.ones(VOCAB_SIZE, dtype=bool)
        mask[PITCH_BASE:] = False
        mask[PITCH_BASE + lo - PITCH_MIN:PITCH_BASE + hi - PITCH_MIN + 1] = True
        return _frozen(mask)

    def restrict(self, state: Any, allowed: np.ndarray, logits: Optional[np.ndarray]) -> Optional[np.ndarray]:
        v = state.voice
        return None if v is None else self._masks[v]

    def _describe(self) -> str:
        return "pitch_range(%r, %r)" % self._args


def pitch_range(low: Bound = None, high: Bound = None) -> Mask:
    """Only ``P_m`` with ``low <= m <= high`` (MIDI numbers, both ends included).

    ``low`` and ``high`` are each one number for all voices, ``None`` for no
    limit, or a list with one entry per voice, top voice first (an entry may be
    ``None``; voices beyond the end of a list have no limit on that side).
    ``REST`` and ``HOLD`` are not touched. Every voice keeps at least one
    pitch (``ValueError`` otherwise), so the mask never relaxes.
    """
    return _PitchRange(low, high)


# --------------------------------------------------------------- fixed_voices
class _FixedVoices(Mask):
    def __init__(self, n: int) -> None:
        super().__init__()
        if int(n) != n or not 1 <= n <= MAX_VOICES:
            raise ValueError(f"fixed_voices: n must be in 1..{MAX_VOICES}, got {n!r}")
        self.n = int(n)
        mask = np.ones(VOCAB_SIZE, dtype=bool)
        mask[NV_BASE:TSN_BASE] = False
        mask[NV_BASE + self.n - 1] = True
        self._mask = _frozen(mask)

    def restrict(self, state: Any, allowed: np.ndarray, logits: Optional[np.ndarray]) -> Optional[np.ndarray]:
        return self._mask if allowed[NV_BASE] else None

    def _describe(self) -> str:
        return f"fixed_voices({self.n})"


def fixed_voices(n: int) -> Mask:
    """``NV_n`` is the only voice count allowed. No effect on a prefix that already states one."""
    return _FixedVoices(n)


# --------------------------------------------------------------- no_parallels


class _NoParallels(Mask):
    """See :func:`no_parallels`."""

    _PITCHES = np.arange(PITCH_MIN, PITCH_MAX + 1)

    def __init__(self, fifths: bool, octaves: bool) -> None:
        super().__init__()
        self.fifths = bool(fifths)
        self.octaves = bool(octaves)
        self._before: Optional[List[Optional[int]]] = None   # the voices as they sounded before this column
        self._owner: Any = None                                # the state that was noted of
        self._at = -1                                          # its n_tokens at that moment

    def reset(self) -> None:
        super().reset()
        self._before, self._owner, self._at = None, None, -1

    def restrict(self, state: Any, allowed: np.ndarray, logits: Optional[np.ndarray]) -> Optional[np.ndarray]:
        v = state.voice
        if v is None:
            return None
        if v == 0:
            self._before, self._owner, self._at = list(state.pitches), state, state.n_tokens
            return None
        before = self._before
        if before is None or state is not self._owner or state.n_tokens != self._at + v:
            return None                       # the column did not begin under this mask (a prefix ended inside it)
        q0 = before[v]
        if q0 is None or q0 < 0:
            return None                       # this voice was silent or unknown: there is no motion to judge
        mask = None
        for j in range(v):
            p0, p1 = before[j], state.pitches[j]
            if p0 is None or p0 < 0 or p1 is None or p1 < 0 or p1 == p0:
                continue                      # the other voice rested, is unknown, or did not move
            interval = abs(p0 - q0) % 12
            if not ((interval == 7 and self.fifths) or (interval == 0 and self.octaves)):
                continue
            q1 = self._PITCHES
            bad = (q1 != q0) & ((q1 > q0) == (p1 > p0)) & (np.abs(p1 - q1) % 12 == interval)
            if bad.any():
                if mask is None:
                    mask = np.ones(VOCAB_SIZE, dtype=bool)
                mask[PITCH_BASE:PITCH_BASE + len(q1)][bad] = False
        return mask

    def _describe(self) -> str:
        if self.fifths and self.octaves:
            return "no_parallels()"
        return f"no_parallels(fifths={self.fifths}, octaves={self.octaves})"


def no_parallels(fifths: bool = True, octaves: bool = True) -> Mask:
    """No parallel perfect fifths, octaves or unisons between any two voices.

    The test is the one :mod:`cpoint.rules` counts as ``parallel_fifths``,
    ``parallel_octaves`` and ``parallel_unisons``: from one column to the next
    both voices sound, both change pitch in the same direction, and the
    distance between them is a perfect fifth (7 semitones modulo 12), or an
    octave or unison (0 modulo 12), before and after. A voice may always hold,
    rest, repeat its note or move anywhere else, so the mask never leaves the
    grammar without a token. It decides a pair of voices when the lower-numbered
    one of the two is already written in the column, which is always the case
    for one of them. Parallels across a rest or around a short note are not
    covered, nor is the first column after a prefix that ends inside it.

    Bach's own chorales are not free of these (17 parallel fifths and 6 octaves
    in 285 pieces), so the mask is slightly stricter than the style.
    """
    return _NoParallels(fifths, octaves)


# -------------------------------------------------------------------- combine
class _Combined(Mask):
    def __init__(self, masks: Sequence[MaskFn]) -> None:
        super().__init__()
        self.masks = list(masks)

    def restrict(self, state: Any, allowed: np.ndarray, logits: Optional[np.ndarray]) -> Optional[np.ndarray]:
        out: Optional[np.ndarray] = None
        for mask in self.masks:
            if isinstance(mask, Mask):
                before = mask.relaxed
                mask.calls += 1
                part = mask.restrict(state, allowed, logits)
                self.relaxed += mask.relaxed - before        # what a combination inside gave way on
            else:
                part = mask(state, None if logits is None else logits.copy())
            if part is None:
                continue
            part = np.asarray(part, dtype=bool)
            if part.shape != allowed.shape:
                raise ValueError(f"a combined mask returned shape {part.shape}, expected {allowed.shape}")
            both = part if out is None else out & part
            if not (both & allowed).any():
                # This mask contradicts the grammar or the masks before it here: leave it out.
                if allowed.any():
                    self.relaxed += 1
                    if isinstance(mask, Mask):
                        mask.relaxed += 1
                continue
            out = both
        return out

    def reset(self) -> None:
        super().reset()
        for mask in self.masks:
            if isinstance(mask, Mask):
                mask.reset()

    def _describe(self) -> str:
        return "combine(%s)" % ", ".join(str(m) if isinstance(m, Mask) else repr(m) for m in self.masks)


def combine(*masks: Optional[MaskFn]) -> Mask:
    """One mask that allows a token only if every given mask allows it.

    The arguments are masks of this module or any ``mask_fn(state, logits)``;
    ``None`` entries are skipped. Should the masks together leave the grammar
    no token at some step, they are applied in the order given and each one
    that would empty the choice is left out for that step; ``relaxed`` counts
    those cases, on the combination and on the mask left out.
    """
    return _Combined([m for m in masks if m is not None])
