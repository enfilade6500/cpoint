"""Tests of the generation masks (cpoint.masks) and of State.column_changed, which canonical() reads.

"Canonical" has one definition here: a sequence that starts with BOS and ends
with EOS is canonical exactly when ``encode(decode(ids)) == ids``.
"""
import copy
import random
import types
from fractions import Fraction as F

import numpy as np
import pytest

from cpoint import masks as M
from cpoint import tokens as T
from cpoint.score import Bar, Note, Score, Voice, make_score
from cpoint.tokens import BAR, BOS, CONT, EOS, FROM, HOLD, REST, TO, State

try:
    import torch
    from cpoint.sample import generate
except ImportError:          # the masks need numpy only; the tests that sample need torch
    torch = None

needs_torch = pytest.mark.skipif(torch is None, reason="torch is not installed")

V = T.VOCAB_SIZE
ZEROS = np.zeros(V)


# ------------------------------------------------------------------- helpers
def ids_of(text):
    return [T.token_id(name) for name in text.split()]


def names(ids):
    return " ".join(T.token_name(i) for i in ids)


def state_of(text):
    return State(ids_of(text))


def removed(mask, state):
    """Names of the tokens the grammar allows and the mask forbids at this state."""
    m = mask(state, ZEROS)
    if m is None:
        return set()
    return {T.VOCAB[i] for i in np.flatnonzero(state.allowed() & ~m)}


def complete_length(ids):
    """Number of leading tokens up to the last point at which the sequence may stop."""
    st, n = State(), 0
    for i, token in enumerate(ids):
        st.push(token)
        if st.complete:
            n = i + 1
    return n


def round_trips(ids):
    """The definition of canonical; for a sequence without EOS, the same for its complete part."""
    if ids[-1] == EOS:
        return T.encode(T.decode(ids)) == ids
    return T.encode(T.decode(ids), add_eos=False) == ids[:complete_length(ids)]


def last_bar_is_whole(ids):
    """The last bar of the decoded score ends at its nominal end unless its tokens state a TO."""
    score = T.decode(ids)
    last = score.bars[-1]
    tail = ids[T.bar_starts(ids)[-1]:]
    return TO in tail or last.offset + last.length == last.nominal_length


class Checked:
    """Wraps a mask for generate: checks every step and counts what happened."""

    def __init__(self, mask):
        self.mask = mask
        self.steps = 0
        self.restricted = 0

    def __call__(self, state, logits):
        before = copy.deepcopy(vars(state))
        allowed = state.allowed()
        m = self.mask(state, logits)
        assert vars(state) == before, "a mask changed the state"
        self.steps += 1
        if m is None:
            return None
        assert isinstance(m, np.ndarray) and m.dtype == np.bool_ and m.shape == (V,)
        assert (m & allowed).any(), f"the mask leaves no token at step {self.steps}: {state!r}"
        if (allowed & ~m).any():
            self.restricted += 1
        return m


def walk(rng, mask, max_len, prefix=(BOS,), p_bad=0.0, by_kind=False, p_eos=0.05):
    """Uniform random walk through grammar and mask, without a model.

    With probability ``p_bad`` a step takes a token the mask forbids, if there
    is one. Returns ``(ids, kinds of the forbidden tokens taken)``.
    """
    st = State(list(prefix))
    ids = list(prefix)
    bad = []
    while len(ids) < max_len:
        allowed = st.allowed()
        if not allowed.any():
            break
        m = mask(st, ZEROS)
        both = allowed if m is None else allowed & m
        assert both.any()
        forbidden = allowed & ~both
        if forbidden.any() and rng.random() < p_bad:
            token = int(rng.choice(np.flatnonzero(forbidden).tolist()))
            bad.append(T.kind(token) if not T.is_voice_token(token) else "voice")
        elif both[EOS] and rng.random() < p_eos:
            token = EOS
        else:
            choices = np.flatnonzero(both).tolist()
            if by_kind:                       # a kind first, so that FROM, TO and time signatures come up
                kinds = sorted({int(T.KIND_OF[c]) for c in choices} - {EOS})
                if kinds:
                    k = rng.choice(kinds)
                    choices = [c for c in choices if T.KIND_OF[c] == k]
            token = int(rng.choice(choices))
        st.push(token)
        ids.append(token)
        if token == EOS:
            break
    return ids, bad


METERS = [(4, 4), (3, 4), (6, 8), (2, 2), (3, 8), (12, 16), (5, 4)]
DURATIONS = [F(1, 4), F(1, 2), F(1), F(3, 2), F(2), F(1, 3), F(1, 6), F(1, 8), F(3, 4), F(1, 16)]


def random_score(rng):
    """Up to five voices and six bars; bars that start late, stop short or run long; meter changes;
    rests, repeated pitches, triplets and 64ths."""
    meter = rng.choice(METERS)
    bars, t = [], F(0)
    for k in range(rng.randint(1, 6)):
        if k and rng.random() < 0.2:
            meter = rng.choice(METERS)
        nominal = F(4 * meter[0], meter[1])
        offset, length = F(0), nominal
        r = rng.random()
        if r < 0.15:
            offset = nominal * F(rng.randint(1, 3), 4)
            length = nominal - offset
        elif r < 0.25:
            length = nominal * F(rng.randint(1, 3), 4)
        elif r < 0.30:
            length = nominal + F(rng.randint(1, 4), 2)
        bars.append(Bar(t, length, meter, offset))
        t += length
    voices = []
    for v in range(rng.randint(1, 5)):
        notes, now = [], F(0)
        while now < t:
            d = min(rng.choice(DURATIONS), t - now)
            if rng.random() < 0.8:
                repeat = notes and rng.random() < 0.3
                notes.append(Note(now, d, notes[-1].pitch if repeat else rng.randint(40, 80)))
            now += d
        voices.append(Voice(f"v{v}", notes))
    score = Score("random", voices, bars)
    score.validate()
    return score


class FixedLogits(torch.nn.Module if torch is not None else object):
    """A stand-in model: the same logits at every step (all zero = uniform over what is allowed)."""

    def __init__(self, logits=None, max_len=6000):
        super().__init__()
        self.cfg = types.SimpleNamespace(max_len=max_len)
        self.anchor = torch.nn.Parameter(torch.zeros(1))
        self.row = torch.zeros(V) if logits is None else torch.as_tensor(np.asarray(logits), dtype=torch.float32)

    def new_cache(self):
        return object()

    def forward(self, tokens, feats, cache=None):
        return self.row.expand(tokens.shape[0], tokens.shape[1], V)


def logits_with(**named):
    z = np.zeros(V, dtype=np.float32)
    for name, value in named.items():
        z[T.token_id(name)] = value
    return z


# ------------------------------------------------------- State.column_changed
def test_column_changed_by_hand():
    st = State()
    seen = []
    for name in """BOS NV_2 BAR TSN_4 TSD_4
                   BEAT_0 SUB_0 P_60 REST
                   BEAT_1 SUB_0 HOLD REST
                   SUB_24 P_60 REST
                   SUB_36 HOLD P_55
                   BEAT_2 SUB_0 REST HOLD
                   BAR BEAT_0 SUB_0 REST HOLD
                   TO BEAT_2 SUB_0 EOS""".split():
        st.push(T.token_id(name))
        seen.append((name, st.column_changed))
    by_name = [flag for _, flag in seen]
    want = [0, 0, 0, 0, 0,      # BOS NV_2 BAR TSN_4 TSD_4: nothing before the first column
            0, 0, 1, 1,         # BEAT_0 SUB_0 P_60 REST: the note starts; REST of a silent voice adds nothing
            1, 0, 0, 0,         # BEAT_1 SUB_0 HOLD REST: BEAT still shows the old column, SUB opens a new one
            0, 1, 1,            # SUB_24 P_60 REST: the same pitch again is a change
            0, 0, 1,            # SUB_36 HOLD P_55
            1, 0, 1, 1,         # BEAT_2 SUB_0 REST HOLD: REST ends the note of voice 0
            0, 0, 0, 0, 0,      # BAR BEAT_0 SUB_0 REST HOLD: BAR clears it; voice 0 is silent, voice 1 holds
            0, 0, 0, 0]         # TO BEAT_2 SUB_0 EOS
    assert by_name == [bool(x) for x in want]


def test_column_changed_in_an_excerpt_and_in_copies():
    st = state_of("CONT NV_3 BAR TSN_4 TSD_4 BEAT_0 SUB_0")
    assert not st.column_changed
    st.push(HOLD)                                    # a note held in from before the excerpt: no change
    assert not st.column_changed and st.pitches[0] == T.UNKNOWN
    twin = st.copy()
    st.push(REST)                                    # REST of a voice not yet determined counts as a change
    assert st.column_changed and not twin.column_changed
    twin.push(HOLD)
    twin.push(HOLD)
    assert not twin.column_changed and twin.voice is None
    st.push(T.pitch_token(50))
    for token in ids_of("BEAT_1 SUB_0 HOLD REST"):   # voice 0 still undetermined-but-sounding, voice 1 silent
        st.push(token)
    assert not st.column_changed
    st.push(REST)                                    # voice 2 was sounding
    assert st.column_changed
    assert State(ids_of("CONT NV_1 BAR TSN_4 TSD_4 BEAT_0 SUB_0 REST BEAT_1 SUB_0 REST")).column_changed is False


def test_every_column_that_encode_writes_has_a_change():
    rng = random.Random(7)
    columns = 0
    for _ in range(60):
        st = State()
        for token in T.encode(random_score(rng)):
            was_in_column = st.voice is not None
            st.push(token)
            if was_in_column and st.voice is None:
                assert st.column_changed
                columns += 1
    assert columns > 1000


# ------------------------------------------------------------------ canonical
def test_canonical_column_without_a_change():
    mask = M.canonical()
    pitches = {f"P_{m}" for m in range(21, 109)}
    head = "BOS NV_3 BAR TSN_4 TSD_4 BEAT_0 SUB_0 P_72 P_60 REST "
    # not the last voice: no restriction, whatever came before
    assert removed(mask, state_of(head + "BEAT_1 SUB_0")) == set()
    assert removed(mask, state_of(head + "BEAT_1 SUB_0 HOLD")) == set()
    # last voice after HOLD HOLD: it is silent, so only a pitch is a change
    st = state_of(head + "BEAT_1 SUB_0 HOLD HOLD")
    assert removed(mask, st) == {"REST"}       # the grammar itself has no HOLD for a silent voice
    assert {T.VOCAB[i] for i in np.flatnonzero(st.allowed() & mask(st, ZEROS))} == pitches
    # last voice sounding after HOLD HOLD: REST is a change, HOLD is not
    st = state_of(head + "BEAT_1 SUB_0 HOLD HOLD P_48 BEAT_2 SUB_0 HOLD HOLD")
    assert removed(mask, st) == {"HOLD"}
    # an earlier voice changed, by a new note, the same pitch again, or a rest: the last voice is free
    for first_two in ("P_74 HOLD", "HOLD P_60", "HOLD REST", "REST HOLD"):
        assert removed(mask, state_of(head + "BEAT_1 SUB_0 " + first_two)) == set()
    # REST of an already silent voice is no change
    st = state_of("BOS NV_3 BAR TSN_4 TSD_4 BEAT_0 SUB_0 REST REST")
    assert removed(mask, st) == {"REST"}
    # one voice: its only token is the last one
    assert removed(mask, state_of("BOS NV_1 BAR TSN_4 TSD_4 BEAT_0 SUB_0")) == {"REST"}
    assert removed(mask, state_of("BOS NV_1 BAR TSN_4 TSD_4 BEAT_0 SUB_0 P_60 BEAT_1 SUB_0")) == {"HOLD"}
    # an excerpt: REST and a pitch are changes for a voice not yet determined, HOLD is not
    assert removed(mask, state_of("CONT NV_2 BAR TSN_4 TSD_4 BEAT_0 SUB_0 HOLD")) == {"HOLD"}
    assert mask.relaxed == 0


def test_canonical_time_signature():
    mask = M.canonical()
    head = "BOS NV_1 BAR TSN_6 TSD_8 BEAT_0 SUB_0 P_60 BAR "
    assert removed(mask, state_of("BOS NV_1 BAR")) == set()               # the first one is required
    assert removed(mask, state_of("BOS NV_1 BAR TSN_6")) == set()
    assert removed(mask, state_of(head)) == set()                         # any numerator may come ...
    assert removed(mask, state_of(head + "TSN_6")) == {"TSD_8"}           # ... but 6/8 again may not
    assert removed(mask, state_of(head + "TSN_3")) == set()               # 3/8 is a change
    assert removed(mask, state_of(head + "TSN_6 TSD_4 BEAT_0 SUB_0 P_62 BAR TSN_6")) == {"TSD_4"}


def test_canonical_from_and_to():
    mask = M.canonical()
    head = "BOS NV_1 BAR TSN_4 TSD_4 "
    assert removed(mask, state_of(head + "FROM")) == set()
    assert removed(mask, state_of(head + "FROM BEAT_0")) == {"SUB_0"}     # FROM at 0
    assert removed(mask, state_of(head + "FROM BEAT_1")) == set()
    assert removed(mask, state_of(head + "FROM BEAT_4")) == set()         # FROM at the nominal end is no TO
    assert removed(mask, state_of(head + "BEAT_0")) == set()              # a column at 0 is fine
    assert removed(mask, state_of(head + "TO BEAT_4")) == {"SUB_0"}       # TO at the nominal end
    assert removed(mask, state_of(head + "TO BEAT_3")) == set()
    assert removed(mask, state_of(head + "TO BEAT_5")) == set()
    assert removed(mask, state_of(head + "BEAT_3 SUB_0 P_60 BEAT_4")) == set()      # a column at the end
    assert removed(mask, state_of(head + "BEAT_3 SUB_0 P_60 TO BEAT_4")) == {"SUB_0"}
    assert removed(mask, state_of(head + "FROM BEAT_2 SUB_0 TO BEAT_4")) == {"SUB_0"}
    # nominal ends that are not on a quarter: 3/8 ends at BEAT_1 SUB_24, 3/16 at BEAT_0 SUB_36
    three_eight = "BOS NV_1 BAR TSN_3 TSD_8 "
    assert removed(mask, state_of(three_eight + "TO BEAT_1")) == {"SUB_24"}
    assert removed(mask, state_of(three_eight + "BEAT_1")) == set()
    assert removed(mask, state_of(three_eight + "TO BEAT_0")) == set()
    three_sixteen = "BOS NV_1 BAR TSN_3 TSD_16 "
    assert removed(mask, state_of(three_sixteen + "TO BEAT_0")) == {"SUB_36"}
    assert removed(mask, state_of(three_sixteen + "FROM BEAT_0")) == {"SUB_0"}
    assert removed(mask, state_of(three_sixteen + "FROM BEAT_0 SUB_12 TO BEAT_0")) == {"SUB_36"}
    assert mask.relaxed == 0


def test_canonical_accepts_every_token_of_an_encoding():
    """No over-restriction: what encode writes is never forbidden."""
    rng = random.Random(11)
    mask = M.canonical()
    seen = set()
    for _ in range(150):
        ids = T.encode(random_score(rng))
        st = State()
        for i, token in enumerate(ids):
            m = mask(st, ZEROS)
            assert m is None or m[token], (names(ids[:i + 1]))
            st.push(token)
        seen.update(T.kind(t) for t in ids)
    assert {"FROM", "TO", "TSN", "HOLD", "REST"} <= seen and mask.relaxed == 0


def test_canonical_is_exactly_the_round_trip():
    """A walk that never takes a forbidden token round-trips; one that takes any does not."""
    rng = random.Random(3)
    mask = M.canonical()
    clean = dirty = 0
    kinds = set()
    for i in range(1200):
        ids, bad = walk(rng, mask, max_len=rng.randint(20, 220), p_bad=rng.choice([0.0, 0.5, 1.0]),
                        by_kind=bool(i % 2))
        if ids[-1] != EOS:
            continue
        assert round_trips(ids) == (not bad), (bad, T.describe(ids))
        clean += not bad
        dirty += bool(bad)
        kinds.update(bad)
    assert clean > 300 and dirty > 80
    assert kinds == {"voice", "TSD", "SUB"}          # columns, time signatures, FROM and TO positions
    assert mask.relaxed == 0


@pytest.mark.parametrize("text", [
    "BOS NV_2 BAR TSN_4 TSD_4 BEAT_0 SUB_0 P_60 P_48 BEAT_1 SUB_0 HOLD HOLD EOS",                # no change
    "BOS NV_2 BAR TSN_4 TSD_4 BEAT_0 SUB_0 REST REST EOS",                                       # no change
    "BOS NV_1 BAR TSN_4 TSD_4 BEAT_0 SUB_0 P_60 BAR TSN_4 TSD_4 BEAT_0 SUB_0 P_62 EOS",          # same meter
    "BOS NV_1 BAR TSN_4 TSD_4 FROM BEAT_0 SUB_0 BEAT_0 SUB_0 P_60 EOS",                          # FROM at 0
    "BOS NV_1 BAR TSN_4 TSD_4 BEAT_0 SUB_0 P_60 TO BEAT_4 SUB_0 EOS",                            # TO at the end
    "BOS NV_1 BAR TSN_3 TSD_8 BEAT_0 SUB_0 P_60 TO BEAT_1 SUB_24 EOS",
])
def test_each_noncanonical_form_is_forbidden_at_the_right_token(text):
    ids = ids_of(text)
    assert not round_trips(ids)
    mask = M.canonical()
    st = State()
    refused = []
    for i, token in enumerate(ids):
        m = mask(st, ZEROS)
        if m is not None and not m[token]:
            refused.append(i)
        st.push(token)
    assert len(refused) == 1
    # the same piece without the offending part is canonical and passes untouched
    again = T.encode(T.decode(ids))
    st = State()
    for token in again:
        m = mask(st, ZEROS)
        assert m is None or m[token]
        st.push(token)


# ------------------------------------------------------- generation: canonical
# A stand-in model that likes exactly what canonical() forbids: holds and rests, the meter 4/4
# again, FROM and TO, and the positions 0 and 4 quarters.
TEMPTING = dict(HOLD=6.0, REST=6.0, TSN_4=5.0, TSD_4=5.0, FROM=4.0, TO=4.0, BEAT_0=3.0, SUB_0=4.0, BEAT_4=4.0,
                BAR=3.0, EOS=2.0)


@needs_torch
def test_uniform_model_under_canonical_round_trips():
    model = FixedLogits()                               # all logits zero
    ended = restricted = 0
    for seed in range(140):
        checked = Checked(M.canonical())
        ids = generate(model, [BOS], 60 + 3 * seed, mask_fn=checked, seed=seed)
        assert round_trips(ids), T.describe(ids)
        assert checked.mask.relaxed == 0 and checked.steps == len(ids) - 1
        restricted += checked.restricted
        ended += ids[-1] == EOS
    assert ended >= 90 and restricted >= 40


@needs_torch
@pytest.mark.parametrize("build", [
    lambda: M.canonical(),
    lambda: M.max_bars(3),
    lambda: M.max_bars(4, min_bars=2, end_threshold=None),
    lambda: M.max_bars(None, min_bars=3),
    lambda: M.pitch_range(50, 70),
    lambda: M.pitch_range([60, 48, None], [None, 72, 55]),
    lambda: M.fixed_voices(5),
    lambda: M.combine(M.canonical(), M.max_bars(3, min_bars=3), M.pitch_range(40, 80), M.fixed_voices(2)),
    lambda: M.combine(M.fixed_voices(1), M.combine(M.max_bars(2), M.canonical())),
], ids=["canonical", "max_bars", "max_bars plain", "min_bars", "pitch_range", "pitch_range per voice", "fixed_voices",
        "combine", "nested combine"])
def test_uniform_model_with_each_mask(build):
    """All logits zero, every mask alone and combined: never a step without a token, never a mask that gives way."""
    model = FixedLogits()
    for seed in range(15):
        mask = build()
        checked = Checked(mask)
        ids = generate(model, [BOS], 400, mask_fn=checked, seed=seed)
        assert mask.relaxed == 0 and mask.calls == checked.steps == len(ids) - 1
        T.decode(ids)                                    # grammatical and a valid score
        if "canonical" in str(mask):
            assert round_trips(ids)
        if "max_bars(3" in str(mask) or "max_bars(2" in str(mask):
            assert ids.count(BAR) <= 3


@needs_torch
def test_tempted_model_round_trips_only_under_canonical():
    model = FixedLogits(logits_with(**TEMPTING))
    ended = restricted = 0
    for seed in range(140):
        checked = Checked(M.canonical())
        ids = generate(model, [BOS], 60 + 3 * seed, mask_fn=checked, seed=seed)
        assert round_trips(ids), T.describe(ids)
        assert checked.mask.relaxed == 0
        restricted += checked.restricted
        ended += ids[-1] == EOS
    assert ended >= 90 and restricted >= 300
    # the same model without the mask writes what encode never would, most of the time
    free = [generate(model, [BOS], 60 + 3 * seed, seed=seed) for seed in range(140)]
    free = [ids for ids in free if ids[-1] == EOS]
    assert len(free) >= 90 and sum(round_trips(ids) for ids in free) < len(free) / 2


@needs_torch
def test_sequences_cut_off_anywhere_are_canonical_up_to_their_last_complete_point():
    model = FixedLogits(logits_with(**TEMPTING))
    cut_inside = 0
    for seed in range(60):
        checked = Checked(M.combine(M.canonical(), M.max_bars(None, min_bars=10 ** 6)))     # EOS never allowed
        ids = generate(model, [BOS], 40 + 5 * seed, mask_fn=checked, seed=seed)
        assert ids[-1] != EOS and len(ids) == 41 + 5 * seed
        assert round_trips(ids) and checked.mask.relaxed == 0
        cut_inside += complete_length(ids) < len(ids)
    assert cut_inside >= 20


# -------------------------------------------------------------------- max_bars
def test_max_bars_arguments():
    for bad in ((0,), (-1,), (2.5,), (4, 0), (4, 5), (None, 0)):
        with pytest.raises(ValueError):
            M.max_bars(*bad)
    for bad in (0, 0.0, -0.5, 1.5):
        with pytest.raises(ValueError):
            M.max_bars(4, end_threshold=bad)
    M.max_bars(4, 4)
    M.max_bars(None, 3)
    M.max_bars(1, end_threshold=1.0)


def test_max_bars_by_hand():
    one_bar = "BOS NV_1 BAR TSN_4 TSD_4 BEAT_0 SUB_0 P_60"
    two_bars = one_bar + " BAR BEAT_0 SUB_0 P_62"
    plain = M.max_bars(2, end_threshold=None)
    assert removed(plain, state_of("BOS NV_1")) == set()                  # the first BAR is not the third
    assert removed(plain, state_of(one_bar)) == set()
    assert removed(plain, state_of(two_bars)) == {"BAR"}
    assert removed(plain, state_of(two_bars + " BEAT_1")) == set()        # inside a column: nothing to say
    assert removed(plain, state_of(two_bars + " TO BEAT_2 SUB_0")) == {"BAR"}       # only EOS is left
    # a bar past its nominal end has neither BAR nor EOS until its TO: the mask asks for nothing
    late = state_of(two_bars + " BEAT_4 SUB_0 P_64")
    assert not late.allowed()[EOS] and removed(plain, late) == set()
    assert removed(plain, state_of(two_bars + " BEAT_4 SUB_0 P_64 TO BEAT_5 SUB_0")) == {"BAR"}
    # a prefix that already has more bars: still no BAR
    assert removed(plain, state_of(two_bars + " BAR BEAT_0 SUB_0 P_64")) == {"BAR"}

    at_least = M.max_bars(None, min_bars=2)
    assert removed(at_least, state_of(one_bar)) == {"EOS"}
    assert removed(at_least, state_of(one_bar + " TO BEAT_2 SUB_0")) == {"EOS"}
    assert removed(at_least, state_of(two_bars)) == set()
    assert removed(at_least, state_of(one_bar + " BAR")) == set()         # the second bar has begun
    both = M.max_bars(2, min_bars=2, end_threshold=None)
    assert removed(both, state_of(one_bar)) == {"EOS"}
    assert removed(both, state_of(two_bars)) == {"BAR"}
    assert plain.relaxed == at_least.relaxed == both.relaxed == 0


def test_max_bars_ends_the_last_bar_on_the_models_signal():
    mask = M.max_bars(2)                                                        # end_threshold 0.5
    one_bar = state_of("BOS NV_1 BAR TSN_4 TSD_4 BEAT_0 SUB_0 P_60")
    last = state_of("BOS NV_1 BAR TSN_4 TSD_4 BEAT_0 SUB_0 P_60 BAR BEAT_0 SUB_0 P_62")
    others = {T.VOCAB[i] for i in np.flatnonzero(last.allowed())} - {"BAR", "EOS"}

    def forbidden(state, logits):
        m = mask(state, logits)
        return set() if m is None else {T.VOCAB[i] for i in np.flatnonzero(state.allowed() & ~m)}

    n = int(last.allowed().sum())                                               # tokens the grammar offers
    assert n > 10
    # the model says "next bar" (or "the end"): only EOS
    assert forbidden(last, logits_with(BAR=9.0)) == others | {"BAR"}
    assert forbidden(last, logits_with(EOS=9.0)) == others | {"BAR"}
    # the model wants more notes in this bar: neither BAR nor EOS
    assert forbidden(last, logits_with(BEAT_1=9.0)) == {"BAR", "EOS"}
    assert forbidden(last, ZEROS) == {"BAR", "EOS"}                             # uniform: 2 / n is below one half
    # exactly at the threshold: BAR and EOS together as likely as all the others together
    at = np.log((n - 2) / 2.0)
    assert forbidden(last, logits_with(BAR=at + 1e-6, EOS=at + 1e-6)) == others | {"BAR"}
    assert forbidden(last, logits_with(BAR=at - 1e-3, EOS=at - 1e-3)) == {"BAR", "EOS"}
    # tokens the grammar does not allow here do not count, whatever their logits
    assert forbidden(last, logits_with(BAR=2.0, P_60=50.0, NV_3=50.0)) == {"BAR", "EOS"}
    assert forbidden(last, logits_with(BAR=6.0, P_60=50.0, NV_3=50.0)) == others | {"BAR"}
    # before the last bar the logits are not read
    assert forbidden(one_bar, logits_with(BAR=9.0)) == set()
    # after TO the bar is over whatever the model says
    closed = state_of("BOS NV_1 BAR TSN_4 TSD_4 BEAT_0 SUB_0 P_60 BAR BEAT_0 SUB_0 P_62 TO BEAT_2 SUB_0")
    assert forbidden(closed, logits_with(BAR=-9.0, EOS=-9.0)) == {"BAR"}
    # without logits, with logits that are not numbers, and with a threshold of None: the plain mask
    assert {T.VOCAB[i] for i in np.flatnonzero(last.allowed() & ~mask(last, None))} == {"BAR"}
    assert forbidden(last, np.full(V, np.nan)) == {"BAR"} and forbidden(last, np.full(V, -np.inf)) == {"BAR"}
    # a lower threshold ends sooner, 1.0 only when nothing else has any probability
    assert forbidden(last, logits_with(BAR=1.0)) == {"BAR", "EOS"}
    eager = M.max_bars(2, end_threshold=0.01)
    assert {T.VOCAB[i] for i in np.flatnonzero(last.allowed() & ~eager(last, ZEROS))} == others | {"BAR"}
    assert mask.relaxed == eager.relaxed == 0


@needs_torch
@pytest.mark.parametrize("n,min_bars,threshold", [(1, None, 0.5), (2, 2, 0.5), (5, 3, 0.5), (4, None, None),
                                                    (3, 3, None), (6, 1, 0.5)])
def test_uniform_model_respects_the_bar_limits(n, min_bars, threshold):
    model = FixedLogits()
    counts = set()
    for seed in range(25):
        limit = M.max_bars(n, min_bars=min_bars, end_threshold=threshold)
        checked = Checked(M.combine(M.canonical(), M.fixed_voices(1 + seed % 3), limit))
        ids = generate(model, [BOS], 5000, mask_fn=checked, seed=seed)
        assert ids[-1] == EOS, "a piece that may not start another bar must end"
        bars = ids.count(BAR)
        score = T.decode(ids)
        assert len(score.bars) == bars and (min_bars or 1) <= bars <= n
        assert round_trips(ids) and last_bar_is_whole(ids)
        assert checked.mask.relaxed == 0 and limit.relaxed == 0
        counts.add(bars)
    if min_bars is None or min_bars < n:
        assert len(counts) > 1 or n == 1        # the lower bars counts do occur: the model may end early


@needs_torch
def test_min_bars_alone():
    model = FixedLogits(logits_with(EOS=4.0))           # a model that would stop at once
    for seed in range(20):
        checked = Checked(M.combine(M.canonical(), M.max_bars(None, min_bars=4)))
        ids = generate(model, [BOS], 3000, mask_fn=checked, seed=seed)
        assert ids[-1] == EOS and ids.count(BAR) >= 4 and round_trips(ids)
        assert checked.mask.relaxed == 0
    free = [generate(model, [BOS], 3000, mask_fn=M.canonical(), seed=seed).count(BAR) for seed in range(20)]
    assert min(free) < 4                                # without the mask it does stop early


@needs_torch
def test_model_that_wants_the_next_bar_ends_exactly_at_the_limit():
    eager = FixedLogits(logits_with(BAR=12.0))          # always "next bar", never EOS
    ids = generate(eager, [BOS, T.nv_token(2)], 200, mask_fn=M.combine(M.canonical(), M.max_bars(5)), seed=0)
    assert ids[2:] == ids_of("BAR") + ids[3:5] + ids_of("BAR BAR BAR BAR EOS")
    # the plain mask cannot hand BAR's probability to EOS: the last bar runs on instead
    plain = generate(eager, [BOS, T.nv_token(2)], 400, seed=0,
                     mask_fn=M.combine(M.canonical(), M.max_bars(5, end_threshold=None)))
    assert plain.count(BAR) == 5 and plain[:9] == ids[:9]
    longer = [len(generate(eager, [BOS, T.nv_token(2)], 400, seed=seed,
                           mask_fn=M.combine(M.canonical(), M.max_bars(5, end_threshold=None)))) > len(ids)
              for seed in range(12)]
    assert sum(longer) >= 9

    # a model that never wants a bar to end: the last bar goes on until it is closed, then EOS is forced
    stubborn = FixedLogits(logits_with(BAR=-12.0, EOS=-12.0))
    for seed in range(10):
        checked = Checked(M.combine(M.canonical(), M.max_bars(1)))
        ids = generate(stubborn, [BOS, T.nv_token(1)], 5000, mask_fn=checked, seed=seed)
        assert ids[-1] == EOS and ids.count(BAR) == 1 and TO in ids and round_trips(ids)
        assert checked.mask.relaxed == 0


@needs_torch
def test_bars_of_the_prefix_count():
    score = make_score([[(67, 1), (72, 2), (71, 1), (72, 3), (74, 3), (76, 3)],
                        [(None, 1), (48, 3), (43, 3), (48, 3), (36, 3)]], meter=(3, 4), pickup=1)
    full = T.encode(score, add_eos=False)
    starts = T.bar_starts(full)
    assert len(starts) == 5
    prefix = full[:starts[3]]                           # the pickup and two bars
    model = FixedLogits()
    for seed in range(20):
        checked = Checked(M.combine(M.canonical(), M.max_bars(4, min_bars=4)))
        ids = generate(model, prefix, 5000, mask_fn=checked, seed=seed)
        assert ids[:len(prefix)] == prefix and ids[-1] == EOS and ids.count(BAR) == 4
        assert round_trips(ids) and last_bar_is_whole(ids) and checked.mask.relaxed == 0
    # a prefix that is already at the limit can only finish its bar
    ids = generate(model, prefix, 5000, mask_fn=M.max_bars(3), seed=0)
    assert ids[-1] == EOS and ids.count(BAR) == 3


# ------------------------------------------------- pitch_range, fixed_voices
def test_pitch_range_by_hand():
    def kept(mask, state):
        m = mask(state, ZEROS)
        if m is None:
            return None
        return sorted(int(T.VALUE_OF[i]) for i in np.flatnonzero(m[T.PITCH_BASE:]) + T.PITCH_BASE)

    col = "BOS NV_3 BAR TSN_4 TSD_4 BEAT_0 SUB_0"
    one = M.pitch_range(60, 72)
    assert kept(one, state_of(col)) == list(range(60, 73))
    assert kept(one, state_of(col + " P_60 P_61")) == list(range(60, 73))
    assert kept(one, state_of("BOS NV_3 BAR")) is None                          # outside a column
    m = one(state_of(col), ZEROS)
    assert m[REST] and m[HOLD] and m[BAR] and not m.flags.writeable
    per_voice = M.pitch_range(low=[60, None], high=[81, 69, 60])
    assert kept(per_voice, state_of(col)) == list(range(60, 82))
    assert kept(per_voice, state_of(col + " P_60")) == list(range(21, 70))
    assert kept(per_voice, state_of(col + " P_60 P_61")) == list(range(21, 61))  # no entry in low: no lower limit
    assert kept(M.pitch_range(high=50), state_of(col)) == list(range(21, 51))
    assert kept(M.pitch_range(low=10, high=200), state_of(col)) == list(range(21, 109))
    assert kept(M.pitch_range(), state_of(col)) is None
    for bad in ((70, 60), (109, None), (None, 20), ([60, 70], [80, 65]), ([], None)):
        with pytest.raises(ValueError):
            M.pitch_range(*bad)
    with pytest.raises(ValueError):
        M.fixed_voices(0)
    with pytest.raises(ValueError):
        M.fixed_voices(9)


@needs_torch
def test_uniform_model_keeps_voices_and_ranges():
    model = FixedLogits()
    low, high = [60, 50, 36], [84, 70, 60]
    pitches = [set(), set(), set()]
    for seed in range(30):
        checked = Checked(M.combine(M.canonical(), M.fixed_voices(3), M.pitch_range(low, high), M.max_bars(3)))
        ids = generate(model, [BOS], 5000, mask_fn=checked, seed=seed)
        assert ids[1] == T.nv_token(3) and ids[-1] == EOS and round_trips(ids)
        score = T.decode(ids)
        for v, voice in enumerate(score.voices):
            assert all(low[v] <= n.pitch <= high[v] for n in voice.notes)
            pitches[v].update(n.pitch for n in voice.notes)
        assert checked.mask.relaxed == 0
    assert all(len(p) > 8 for p in pitches)
    # one pitch per voice still leaves canonical a change for the last voice of every column
    narrow = Checked(M.combine(M.canonical(), M.pitch_range(60, 60), M.max_bars(2)))
    ids = generate(model, [BOS], 5000, mask_fn=narrow, seed=1)
    assert ids[-1] == EOS and round_trips(ids) and narrow.mask.relaxed == 0
    assert {n.pitch for v in T.decode(ids).voices for n in v.notes} == {60}


# -------------------------------------------------------------------- combine
class Only(M.Mask):
    """A test mask that allows just the named tokens, everywhere."""

    def __init__(self, *tokens):
        super().__init__()
        self.mask = np.zeros(V, dtype=bool)
        self.mask[list(tokens)] = True

    def restrict(self, state, allowed, logits):
        return self.mask


def test_a_mask_gives_way_rather_than_leave_no_token():
    body = state_of("BOS NV_1 BAR TSN_4 TSD_4 BEAT_0 SUB_0 P_60")
    only_eos = Only(EOS)
    assert only_eos(body, ZEROS)[EOS] and only_eos.relaxed == 0
    column = state_of("BOS NV_1 BAR TSN_4 TSD_4 BEAT_0 SUB_0")                   # the grammar wants a voice token
    assert only_eos(column, ZEROS) is None and only_eos.relaxed == 1
    assert only_eos.calls == 2
    nothing = Only()
    assert nothing(body, ZEROS) is None and nothing.relaxed == 1
    done = state_of("BOS NV_1 BAR TSN_4 TSD_4 EOS")                              # the grammar itself has nothing left
    assert nothing(done, ZEROS) is None and nothing.relaxed == 1
    only_eos.reset()
    assert (only_eos.calls, only_eos.relaxed) == (0, 0)
    assert "relaxed" in repr(only_eos) and "max_bars(3" in repr(M.max_bars(3))
    assert str(M.combine(M.canonical(), M.max_bars(8, 4), M.fixed_voices(4), M.pitch_range(36, [84, 72]))) == \
        "combine(canonical(), max_bars(8, min_bars=4, end_threshold=0.5), fixed_voices(4), pitch_range(36, [84, 72]))"


def test_combine():
    body = state_of("BOS NV_1 BAR TSN_4 TSD_4 BEAT_0 SUB_0 P_60")
    assert M.combine()(body, ZEROS) is None
    assert M.combine(None, None)(body, ZEROS) is None
    a, b = Only(EOS, BAR, TO), Only(BAR, TO, FROM)
    both = M.combine(a, None, b)
    m = both(body, ZEROS)
    assert {T.VOCAB[i] for i in np.flatnonzero(m)} == {"BAR", "TO"}
    assert (both.calls, a.calls, b.calls, both.relaxed) == (1, 1, 1, 0)
    # two masks that contradict each other: the earlier one wins, the later one is left out and counted
    first, second = Only(EOS), Only(BAR)
    pair = M.combine(first, second)
    assert {T.VOCAB[i] for i in np.flatnonzero(pair(body, ZEROS))} == {"EOS"}
    assert (pair.relaxed, first.relaxed, second.relaxed) == (1, 0, 1)
    pair = M.combine(second, first)
    assert {T.VOCAB[i] for i in np.flatnonzero(pair(body, ZEROS))} == {"BAR"}
    # one that contradicts the grammar is left out, the others still apply
    off, on = Only(HOLD), Only(TO, EOS)
    trio = M.combine(off, on, M.canonical())
    assert {T.VOCAB[i] for i in np.flatnonzero(trio(body, ZEROS))} == {"TO", "EOS"}
    assert (trio.relaxed, off.relaxed, on.relaxed) == (1, 1, 0)
    # plain functions work as members and get their own copy of the logits
    seen = []

    def function(state, logits):
        seen.append(logits.copy())
        logits[:] = 99.0
        out = np.ones(V, dtype=bool)
        out[EOS] = False
        return out

    logits = np.arange(V, dtype=np.float64)
    mixed = M.combine(function, function, Only(EOS, TO))
    assert {T.VOCAB[i] for i in np.flatnonzero(mixed(body, logits))} == {"TO"}
    assert len(seen) == 2 and all((s == np.arange(V)).all() for s in seen) and (logits == np.arange(V)).all()
    # a function that leaves nothing is left out and counted on the combination
    empty = M.combine(lambda state, logits: np.zeros(V, dtype=bool), Only(TO))
    assert {T.VOCAB[i] for i in np.flatnonzero(empty(body, ZEROS))} == {"TO"} and empty.relaxed == 1
    with pytest.raises(ValueError, match="shape"):
        M.combine(lambda state, logits: np.ones(3, dtype=bool))(body, ZEROS)
    # combinations nest, and the outer one counts what the inner one gave way on
    inner = M.combine(Only(EOS), Only(BAR))
    outer = M.combine(inner, Only(EOS, TO))
    assert {T.VOCAB[i] for i in np.flatnonzero(outer(body, ZEROS))} == {"EOS"}
    assert (outer.relaxed, inner.relaxed) == (1, 1)
    outer.reset()
    assert (outer.relaxed, inner.relaxed, inner.calls) == (0, 0, 0)


def test_masks_never_empty_the_choice_on_random_walks():
    """Every mask and their combination, uniform walks without a model: no step without a token, no relaxing,
    and the state is left as it was."""
    rng = random.Random(21)
    builders = [
        lambda: M.canonical(),
        lambda: M.max_bars(3, min_bars=2, end_threshold=None),
        lambda: M.max_bars(2),
        lambda: M.pitch_range([55, 40], [90, 70]),
        lambda: M.fixed_voices(2),
        lambda: M.combine(M.canonical(), M.max_bars(4, min_bars=4), M.pitch_range(48, 72), M.fixed_voices(4)),
        lambda: M.combine(M.max_bars(1), M.canonical()),
    ]
    for build in builders:
        for start in (BOS, CONT):
            for i in range(12):
                mask = build()
                checked = Checked(mask)
                ids, _ = walk(rng, checked, max_len=400, prefix=(start,), by_kind=bool(i % 2), p_eos=0.02)
                assert mask.relaxed == 0 and checked.steps == mask.calls
                T.decode(ids)


# ----------------------------------------------------------------- no_parallels
def _rejections(score, mask):
    """(time in quarters, voice) of every real token of the score that the mask forbids."""
    ids = T.encode(score)
    state, out = State(), set()
    mask.reset()
    for tok in ids:
        m = mask(state, ZEROS)
        if m is not None and not m[tok]:
            out.add((F(state.time, T.TPQ), state.voice))
        state.push(tok)
    return out


def _parallel_findings(score):
    from cpoint import rules
    kinds = ("parallel_fifths", "parallel_octaves", "parallel_unisons")
    return {(f.time, max(f.voices)) for f in rules.check(score) if f.rule in kinds}


def test_no_parallels_by_hand():
    mask = M.no_parallels()
    # G4 over C4 (a fifth); the top voice then moves up to A4
    state = state_of("BOS NV_2 BAR TSN_4 TSD_4 BEAT_0 SUB_0 P_67 P_60 BEAT_1 SUB_0")
    assert mask(state, ZEROS) is None                       # top voice: nothing to compare with yet
    state.push(T.token_id("P_69"))
    gone = removed(mask, state)
    assert gone == {"P_62", "P_76", "P_88", "P_100"}        # a fifth from A4 again, reached by moving up
    # the same with an octave: C5 over C4, top voice down to B4
    state = state_of("BOS NV_2 BAR TSN_4 TSD_4 BEAT_0 SUB_0 P_72 P_60 BEAT_1 SUB_0")
    mask(state, ZEROS)
    state.push(T.token_id("P_71"))
    assert removed(mask, state) == {"P_59", "P_47", "P_35", "P_23"}
    # the top voice repeats its note, holds or rests: nothing is forbidden
    for top in ("P_72", "HOLD", "REST"):
        state = state_of("BOS NV_2 BAR TSN_4 TSD_4 BEAT_0 SUB_0 P_72 P_60 BEAT_1 SUB_0")
        mask(state, ZEROS)
        state.push(T.token_id(top))
        assert removed(mask, state) == set()
    assert removed(M.no_parallels(octaves=False), state_of("BOS NV_2 BAR TSN_4 TSD_4 BEAT_0 SUB_0 P_72")) == set()
    assert str(M.no_parallels()) == "no_parallels()" and "fifths=False" in str(M.no_parallels(fifths=False))


def test_no_parallels_forbids_exactly_what_the_rule_checker_counts():
    crafted = [
        make_score([[(67, 1), (69, 1), (71, 1), (72, 1)], [(60, 1), (62, 1), (64, 1), (65, 1)]]),      # fifths
        make_score([[(72, 1), (74, 1), (76, 2)], [(60, 1), (62, 1), (64, 2)]]),                        # octaves
        make_score([[(60, 1), (62, 1), (64, 2)], [(60, 1), (62, 1), (64, 2)]]),                        # unisons
        make_score([[(67, 1), (69, 1), (67, 2)], [(64, 1), (65, 1), (64, 2)], [(60, 1), (62, 1), (60, 2)]]),
        make_score([[(67, 1), (65, 1), (64, 2)], [(60, 1), (62, 1), (60, 2)]]),                        # contrary: fine
        make_score([[(67, 2), (69, 2)], [(60, 1), (None, 1), (62, 2)]]),                               # across a rest
    ]
    rng = random.Random(5)

    def prone(n_voices):
        """Voices a fifth or an octave apart that walk by step in mixed note values: parallels are frequent."""
        lines = []
        for v in range(n_voices):
            pitch, line, left = 76 - v * rng.choice([7, 12]), [], F(8)
            while left > 0:
                dur = min(left, rng.choice([F(1, 2), F(1), F(1), F(2)]))
                pitch += rng.choice([-2, -1, 0, 1, 2])
                line.append((None if rng.random() < 0.08 else pitch, dur))
                left -= dur
            lines.append(line)
        return make_score(lines)

    scores = crafted + [random_score(rng) for _ in range(100)] + [prone(rng.choice([2, 3, 4])) for _ in range(150)]
    mask, total = M.no_parallels(), 0
    for s in scores:
        got, want = _rejections(s, mask), _parallel_findings(s)
        assert got == want, T.describe(T.encode(s))
        total += len(got)
    assert _rejections(crafted[0], mask) == {(F(1), 1), (F(2), 1), (F(3), 1)}
    assert _rejections(crafted[4], mask) == set() and _rejections(crafted[5], mask) == set()
    assert total >= 30


def test_no_parallels_survives_a_prefix_that_ends_inside_a_column():
    mask = M.no_parallels()
    mask(state_of("BOS NV_2 BAR TSN_4 TSD_4 BEAT_0 SUB_0 P_67 P_60 BEAT_1 SUB_0"), ZEROS)   # notes another piece
    other = state_of("BOS NV_2 BAR TSN_4 TSD_4 BEAT_0 SUB_0 P_72 P_60 BEAT_1 SUB_0 P_74")   # begins inside a column
    assert mask(other, ZEROS) is None


@needs_torch
def test_uniform_model_writes_no_parallels_under_the_mask():
    from cpoint import rules
    model = FixedLogits()
    kinds = ("parallel_fifths", "parallel_octaves", "parallel_unisons")

    def count(with_mask):
        found = 0
        for seed in range(40):
            parts = [M.canonical(), M.max_bars(6, min_bars=4), M.fixed_voices(4), M.pitch_range(55, 67)]
            if with_mask:
                parts.append(M.no_parallels())
            mask = M.combine(*parts)
            ids = generate(model, [BOS], 900, mask_fn=mask, seed=seed)
            assert mask.relaxed == 0
            score = T.decode(ids)
            found += sum(1 for f in rules.check(score) if f.rule in kinds)
        return found

    assert count(False) >= 20          # the test has something to catch
    assert count(True) == 0
