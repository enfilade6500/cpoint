import copy
import json
import warnings

import numpy as np
import pytest
import torch

from cpoint.model import CpointModel, ModelConfig
from cpoint.sample import EOS, GenerationError, generate, load_model, main, pick_token

torch.set_num_threads(1)

BOS = 1
VOCAB = 16
LOW, HIGH = (4, 5, 6, 7), (8, 9, 10, 11)


class ToyState:
    """A small grammar with the interface of cpoint.tokens.State.

        sequence := BOS (low high)* EOS      low in 4..7, high in 8..11

    Features: voice 1 on a low token, 2 on a high one; beat 1 + (pair number mod 3)
    on both; sub 1 on a high token; zeros on BOS and EOS.
    """

    def __init__(self, vocab=VOCAB):
        self.vocab = vocab
        self.tokens = []
        self._feat = (0, 0, 0)

    def _allowed_ids(self):
        if not self.tokens:
            return (BOS,)
        last = self.tokens[-1]
        if last == EOS:
            return ()
        if last in LOW:
            return HIGH
        return LOW + (EOS,)

    def allowed(self):
        mask = np.zeros(self.vocab, dtype=bool)
        mask[list(self._allowed_ids())] = True
        return mask

    def push(self, token):
        if token not in self._allowed_ids():
            raise ValueError(f"token {token} is not allowed after {self.tokens}")
        pair = sum(t in LOW for t in self.tokens)
        self.tokens.append(token)
        if token in LOW:
            self._feat = (1, 1 + pair % 3, 0)
        elif token in HIGH:
            self._feat = (2, 1 + (pair - 1) % 3, 1)
        else:
            self._feat = (0, 0, 0)

    def features(self):
        return self._feat

    @property
    def complete(self):
        return bool(self.tokens) and self.tokens[-1] not in LOW


def toy_features(ids):
    state, out = ToyState(), []
    for t in ids:
        state.push(t)                 # raises if the sequence breaks the grammar
        out.append(state.features())
    return out


def no_eos(state, logits):
    mask = np.ones(VOCAB, dtype=bool)
    mask[EOS] = False
    return mask


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    cfg = ModelConfig(vocab_size=VOCAB, feature_sizes=(3, 4, 2), d_model=32, n_layers=2, n_heads=2, d_ff=64,
                      dropout=0.1, max_len=64)
    m = CpointModel(cfg)
    with torch.no_grad():             # larger weights, so that the logits are far from uniform
        m.tok_emb.weight.mul_(20)
    return m


def test_generated_tokens_never_violate_the_grammar(model):
    lengths = set()
    for seed in range(30):
        ids = generate(model, [BOS], 40, state_factory=ToyState, seed=seed)
        assert ids[0] == BOS and 1 < len(ids) <= 41
        toy_features(ids)             # replays the sequence through the grammar
        assert all(0 <= t < VOCAB for t in ids)
        lengths.add(len(ids))
    assert len(lengths) > 3           # sampling, not one fixed path


def test_each_token_was_allowed_when_it_was_chosen(model):
    seen = []

    class Recording(ToyState):
        def allowed(self):
            mask = super().allowed()
            seen.append(mask.copy())
            return mask

    ids = generate(model, [BOS, 5], 30, state_factory=Recording, mask_fn=no_eos, seed=3)
    new = ids[2:]
    assert len(new) == 30 == len(seen)
    assert all(mask[t] for mask, t in zip(seen, new))


def test_stops_at_eos(model):
    stopped = 0
    for seed in range(30):
        ids = generate(model, [BOS], 200, state_factory=ToyState, seed=seed)
        if len(ids) < 201:
            stopped += 1
            assert ids[-1] == EOS and ids.count(EOS) == 1
    assert stopped == 30              # EOS is allowed every other step; 200 steps without it is impossible

    def only_eos(state, logits):
        mask = np.zeros(VOCAB, dtype=bool)
        mask[EOS] = True
        return mask

    assert generate(model, [BOS, 4, 8], 50, state_factory=ToyState, mask_fn=only_eos, seed=0) == [BOS, 4, 8, EOS]


def test_max_new_is_respected(model):
    ids = generate(model, [BOS], 11, state_factory=ToyState, mask_fn=no_eos, seed=0)
    assert len(ids) == 12 and EOS not in ids
    assert generate(model, [BOS, 4], 0, state_factory=ToyState, seed=0) == [BOS, 4]


def test_mask_fn_is_honoured(model):
    calls = []

    def rule_mask():
        mask = np.ones(VOCAB, dtype=bool)
        mask[[4, 5, 9, EOS]] = False
        return mask

    def rule(state, logits):
        assert isinstance(state, ToyState) and state.tokens          # the live grammar state
        assert isinstance(logits, np.ndarray) and logits.shape == (VOCAB,)
        calls.append(len(state.tokens))
        logits[:] = 0.0                                              # it is a copy: this must not matter
        return rule_mask()

    for seed in range(10):
        calls.clear()
        ids = generate(model, [BOS], 30, state_factory=ToyState, mask_fn=rule, seed=seed)
        assert len(ids) == 31 and not set(ids) & {4, 5, 9, EOS}
        assert calls == list(range(1, 31))                           # once per step, before the choice
        assert ids == generate(model, [BOS], 30, state_factory=ToyState, mask_fn=lambda s, z: rule_mask(), seed=seed)

    # without the rule those tokens do turn up
    free = [t for seed in range(10) for t in generate(model, [BOS], 30, state_factory=ToyState, seed=seed)]
    assert {4, 5, 9} <= set(free)


def test_mask_fn_returning_none_changes_nothing(model):
    plain = generate(model, [BOS], 40, state_factory=ToyState, seed=5)
    assert generate(model, [BOS], 40, state_factory=ToyState, mask_fn=lambda s, z: None, seed=5) == plain


def test_fixed_seed_is_reproducible(model):
    a = generate(model, [BOS], 40, state_factory=ToyState, mask_fn=no_eos, seed=123)
    b = generate(model, [BOS], 40, state_factory=ToyState, mask_fn=no_eos, seed=123)
    c = generate(model, [BOS], 40, state_factory=ToyState, mask_fn=no_eos, seed=124)
    assert a == b and a != c
    torch.manual_seed(999)            # global generators do not matter
    np.random.seed(999)
    assert generate(model, [BOS], 40, state_factory=ToyState, mask_fn=no_eos, seed=123) == a


def test_empty_mask_raises(model):
    def after_four(state, logits):
        return np.zeros(VOCAB, dtype=bool) if len(state.tokens) >= 5 else no_eos(state, logits)

    with pytest.raises(GenerationError, match="mask_fn leaves no token") as info:
        generate(model, [BOS], 40, state_factory=ToyState, mask_fn=after_four, seed=0)
    partial = info.value.ids
    assert len(partial) == 5 and partial[0] == BOS
    toy_features(partial)

    # the grammar itself has nothing left after EOS
    with pytest.raises(GenerationError, match="grammar allows no token"):
        generate(model, [BOS, 4, 8, EOS], 5, state_factory=ToyState, seed=0)


def test_bad_arguments(model):
    with pytest.raises(ValueError, match="prefix"):
        generate(model, [], 5, state_factory=ToyState)
    with pytest.raises(ValueError, match="not allowed"):          # ungrammatical prefix: the state says so
        generate(model, [BOS, 8], 5, state_factory=ToyState)
    with pytest.raises(ValueError):
        generate(model, [BOS], 5, top_p=0.0, state_factory=ToyState)
    with pytest.raises(ValueError):
        generate(model, [BOS], 5, temperature=-1.0, state_factory=ToyState)
    with pytest.raises(ValueError, match="shape"):
        generate(model, [BOS], 5, state_factory=ToyState, mask_fn=lambda s, z: np.ones(3, dtype=bool))
    with pytest.raises(ValueError, match="shape"):
        generate(model, [BOS], 5, state_factory=lambda: ToyState(vocab=VOCAB + 1))


def test_sequence_longer_than_max_len_stops_with_a_warning(model):
    max_len = model.cfg.max_len
    with pytest.warns(UserWarning, match="max_len"):
        ids = generate(model, [BOS], 500, state_factory=ToyState, mask_fn=no_eos, seed=0)
    assert len(ids) == max_len + 1                                # every position was read once
    with warnings.catch_warnings():
        warnings.simplefilter("error")                            # exactly filling the context is fine
        assert len(generate(model, [BOS], max_len, state_factory=ToyState, mask_fn=no_eos, seed=0)) == max_len + 1
    too_long = [BOS] + [4, 8] * max_len
    with pytest.raises(ValueError, match="max_len"):
        generate(model, too_long, 5, state_factory=ToyState)


class Spy(CpointModel):
    """Records what the sampler feeds to the model."""

    def forward(self, tokens, feats, cache=None):
        self.fed.append((tokens[0].tolist(), [tuple(f) for f in feats[0].tolist()], cache is not None))
        return super().forward(tokens, feats, cache)


@pytest.mark.parametrize("use_cache", [True, False])
def test_features_come_from_the_state(model, use_cache):
    spy = Spy(model.cfg)
    spy.load_state_dict(model.state_dict())
    spy.fed = []
    ids = generate(spy, [BOS, 4, 9], 12, state_factory=ToyState, mask_fn=no_eos, seed=1, use_cache=use_cache)
    feats = toy_features(ids)
    assert len(spy.fed) == 12
    if use_cache:    # the prefix at once, then one new token per step
        tokens = [t for chunk, _, _ in spy.fed for t in chunk]
        channels = [f for _, chunk, _ in spy.fed for f in chunk]
        assert [len(chunk) for chunk, _, _ in spy.fed] == [3] + [1] * 11
        assert all(cached for _, _, cached in spy.fed)
        assert tokens == ids[:-1] and channels == feats[:-1]
    else:            # the whole sequence every step
        for n, (tokens, channels, cached) in enumerate(spy.fed, start=3):
            assert not cached and tokens == ids[:n] and channels == feats[:n]


def test_cached_and_uncached_generation_agree(model):
    for m in (model, copy.deepcopy(model).double()):
        for seed in range(5):
            cached = generate(m, [BOS], 50, state_factory=ToyState, mask_fn=no_eos, top_p=0.9, seed=seed)
            plain = generate(m, [BOS], 50, state_factory=ToyState, mask_fn=no_eos, top_p=0.9, seed=seed,
                             use_cache=False)
            assert len(cached) == 51 and cached == plain


def test_temperature_zero_is_greedy(model):
    a = generate(model, [BOS], 20, temperature=0.0, state_factory=ToyState, mask_fn=no_eos, seed=0)
    b = generate(model, [BOS], 20, temperature=0.0, state_factory=ToyState, mask_fn=no_eos, seed=77)
    c = generate(model, [BOS], 20, top_p=1e-9, state_factory=ToyState, mask_fn=no_eos, seed=5)
    assert a == b == c
    # each step took the most likely token the grammar allows
    model.eval()
    feats = toy_features(a)
    with torch.no_grad():
        logits = model(torch.tensor([a[:-1]]), torch.tensor([feats[:-1]]))[0].numpy()
    state = ToyState()
    for t, token in enumerate(a):
        if t > 0:
            allowed = state.allowed()
            allowed[EOS] = False
            assert token == int(np.argmax(np.where(allowed, logits[t - 1], -np.inf)))
        state.push(token)


def test_model_mode_is_restored(model):
    model.train()
    generate(model, [BOS], 5, state_factory=ToyState, seed=0)
    assert model.training
    with pytest.raises(GenerationError):
        generate(model, [BOS, 4, 8, EOS], 5, state_factory=ToyState, seed=0)
    assert model.training
    model.eval()
    generate(model, [BOS], 5, state_factory=ToyState, seed=0)
    assert not model.training


def test_pick_token_follows_the_masked_distribution():
    rng = np.random.default_rng(0)
    logits = np.array([2.0, 1.0, 0.0, 5.0, -1.0], dtype=np.float32)
    allowed = np.array([True, True, True, False, True])
    counts = np.bincount([pick_token(logits, allowed, 1.0, 1.0, rng) for _ in range(20000)], minlength=5)
    p = np.exp(logits) * allowed
    p /= p.sum()
    assert counts[3] == 0
    assert np.abs(counts / 20000 - p).max() < 0.015

    # temperature 2 flattens: probabilities proportional to exp(logit / 2)
    counts = np.bincount([pick_token(logits, allowed, 2.0, 1.0, rng) for _ in range(20000)], minlength=5)
    q = np.exp(logits / 2) * allowed
    q /= q.sum()
    assert np.abs(counts / 20000 - q).max() < 0.015


def test_pick_token_nucleus():
    rng = np.random.default_rng(1)
    logits = np.log(np.array([0.5, 0.3, 0.15, 0.05]))
    allowed = np.ones(4, dtype=bool)
    # top_p 0.6: 0.5 alone is not enough, 0.5 + 0.3 is; the two are renormalised to 5/8 and 3/8
    counts = np.bincount([pick_token(logits, allowed, 1.0, 0.6, rng) for _ in range(20000)], minlength=4)
    assert counts[2] == 0 and counts[3] == 0
    assert abs(counts[0] / 20000 - 0.625) < 0.015
    # top_p 0.5: the first token already reaches it
    assert {pick_token(logits, allowed, 1.0, 0.5, rng) for _ in range(200)} == {0}
    # the nucleus is taken after the mask
    masked = np.array([False, True, True, True])
    assert {pick_token(logits, masked, 1.0, 0.5, rng) for _ in range(200)} == {1}
    # a single allowed token is always chosen
    one = np.array([False, False, False, True])
    assert pick_token(logits, one, 0.7, 0.3, rng) == 3


def test_command_line_writes_samples(tmp_path, monkeypatch):
    # a real training checkpoint (3 steps on synthetic data), sampled with the toy grammar
    from cpoint import sample, train

    run = tmp_path / "run"
    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps({"d_model": 32, "n_layers": 1, "n_heads": 2, "d_ff": 64, "context": 24,
                               "batch_size": 4, "total_steps": 3, "eval_interval": 3, "eval_batches": 1,
                               "warmup_steps": 1}))
    assert train.main(["--synthetic", "--out", str(run), "--config", str(cfg), "--device", "cpu"]) == 0
    model, info = load_model(str(run / "ckpt_last.pt"))
    assert info["step"] == 3 and not model.training and model.cfg.max_len == 24

    monkeypatch.setattr(sample, "_default_state_factory", lambda: ToyState(vocab=207))
    out = tmp_path / "samples.jsonl"
    assert main(["--ckpt", str(run / "ckpt_last.pt"), "--out", str(out), "--n", "3", "--prefix", "1", "4",
                 "--seed", "7", "--device", "cpu"]) == 0
    records = [json.loads(line) for line in out.read_text().splitlines()]
    assert [r["index"] for r in records] == [0, 1, 2] and [r["seed"] for r in records] == [7, 8, 9]
    for r in records:
        assert r["ids"][:2] == [1, 4] and r["ckpt_step"] == 3
        assert r["ended"] in ("eos", "max_len", "max_new")
        assert (r["ended"] == "eos") == (r["ids"][-1] == EOS)
        toy_features(r["ids"])
