import copy
import json
import warnings

import numpy as np
import pytest

torch = pytest.importorskip("torch")   # these tests need PyTorch; see docs/training.md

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


# ------------------------------------- command line: masks and prefix files
# These use the real grammar (cpoint.tokens.State) and a model with random weights.
import os  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402

from cpoint import sample  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def tiny_checkpoint(path, max_len=2000):
    """A checkpoint as cpoint.train writes it, as far as load_model reads it; near-uniform logits."""
    torch.manual_seed(0)
    cfg = ModelConfig(vocab_size=207, d_model=16, n_layers=1, n_heads=2, d_ff=32, dropout=0.0, max_len=max_len)
    torch.save({"model_config": cfg.to_dict(), "model": CpointModel(cfg).state_dict(), "step": 5}, str(path))
    return str(path)


def read_records(path):
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh]


def pickup_prefix():
    from cpoint import tokens

    return [tokens.token_id(name) for name in
            "BOS NV_2 BAR TSN_3 TSD_4 FROM BEAT_2 SUB_0 BEAT_2 SUB_0 P_67 P_55".split()]


def test_command_line_masks_and_prefix_file(tmp_path):
    from cpoint import tokens

    ckpt = tiny_checkpoint(tmp_path / "ckpt.pt")
    prefix = pickup_prefix()
    prefix_file = tmp_path / "prompt.txt"
    prefix_file.write_text("  ".join(map(str, prefix[:5])) + "\n" + "\t".join(map(str, prefix[5:])) + "\n\n")
    assert sample.read_prefix_file(str(prefix_file)) == prefix

    out = tmp_path / "samples.jsonl"
    argv = ["--ckpt", ckpt, "--out", str(out), "--n", "5", "--seed", "3", "--device", "cpu",
            "--prefix-file", str(prefix_file), "--max-bars", "4", "--min-bars", "3"]
    assert main(argv) == 0
    records = read_records(out)
    assert [r["index"] for r in records] == [0, 1, 2, 3, 4]
    ended = 0
    for r in records:
        assert (r["canonical"], r["max_bars"], r["min_bars"]) == (True, 4, 3)
        assert r["prefix"] == prefix and r["prefix_file"] == str(prefix_file) and r["mask_relaxed"] == 0
        assert r["mask"] == "combine(canonical(), max_bars(4, min_bars=3, end_threshold=0.5))"
        assert (r["temperature"], r["top_p"], r["ckpt_step"]) == (1.0, 0.95, 5)   # the old settings are still there
        ids = r["ids"]
        assert ids[:len(prefix)] == prefix and ids.count(tokens.BAR) <= 4
        assert r["ended"] in ("eos", "max_new", "max_len") and (r["ended"] == "eos") == (ids[-1] == EOS)
        if r["ended"] == "eos":
            ended += 1
            assert 3 <= ids.count(tokens.BAR) <= 4
            assert tokens.encode(tokens.decode(ids)) == ids                         # canonical
    assert ended >= 3
    # the same command gives the same samples
    assert main(argv[:3] + [str(tmp_path / "again.jsonl")] + argv[4:]) == 0
    assert [r["ids"] for r in read_records(tmp_path / "again.jsonl")] == [r["ids"] for r in records]

    # --no-canonical and no bar limits: no mask at all; --canonical says what the default is
    assert main(["--ckpt", ckpt, "--out", str(out), "--n", "2", "--device", "cpu", "--no-canonical",
                 "--max-new", "30"]) == 0
    for r in read_records(out):
        assert (r["canonical"], r["max_bars"], r["min_bars"], r["prefix_file"]) == (False, None, None, None)
        assert r["prefix"] == [BOS] and "mask_relaxed" not in r and "mask" not in r and len(r["ids"]) <= 31
    assert main(["--ckpt", ckpt, "--out", str(out), "--n", "2", "--device", "cpu", "--canonical", "--prefix",
                 *map(str, prefix), "--max-bars", "1"]) == 0
    for r in read_records(out):
        assert (r["canonical"], r["max_bars"], r["min_bars"], r["prefix_file"]) == (True, 1, None, None)
        assert r["prefix"] == prefix and r["ids"].count(tokens.BAR) == 1 and r["mask_relaxed"] == 0


def test_command_line_argument_errors(tmp_path, capsys):
    ckpt = tiny_checkpoint(tmp_path / "ckpt.pt", max_len=40)
    out = str(tmp_path / "samples.jsonl")
    base = ["--ckpt", ckpt, "--out", out, "--n", "1", "--device", "cpu"]
    good = tmp_path / "good.txt"
    good.write_text(" ".join(map(str, pickup_prefix())))
    (tmp_path / "words.txt").write_text("1 12 BAR")
    (tmp_path / "empty.txt").write_text("\n")
    for extra in (["--prefix", "1", "--prefix-file", str(good)],
                  ["--prefix-file", str(tmp_path / "missing.txt")],
                  ["--prefix-file", str(tmp_path / "words.txt")],
                  ["--prefix-file", str(tmp_path / "empty.txt")],
                  ["--max-bars", "0"], ["--min-bars", "-2"], ["--max-bars", "3", "--min-bars", "4"]):
        with pytest.raises(SystemExit) as info:
            main(base + extra)
        assert info.value.code == 2
    capsys.readouterr()
    assert main(base + ["--prefix", "1", "4"]) == 2                       # BOS BAR: not grammatical
    assert "not a grammatical start" in capsys.readouterr().err
    two_bars = pickup_prefix() + [4]
    assert main(base + ["--prefix", *map(str, two_bars), "--max-bars", "1"]) == 2
    assert "already has 2 bars" in capsys.readouterr().err
    long_prefix = pickup_prefix() + [4, 47, 71, 160, 150] * 8             # 52 tokens, the model reads 40
    assert main(base + ["--prefix", *map(str, long_prefix)]) == 2
    assert "at most 40" in capsys.readouterr().err
    assert not os.path.exists(out)                                        # nothing was written in any of these
    assert main(base + ["--prefix-file", str(good), "--max-new", "5"]) == 0


def test_command_line_masks_need_the_cpoint_grammar(tmp_path, monkeypatch, capsys):
    ckpt = tiny_checkpoint(tmp_path / "ckpt.pt", max_len=24)
    out = tmp_path / "samples.jsonl"
    monkeypatch.setattr(sample, "_default_state_factory", lambda: ToyState(vocab=207))
    base = ["--ckpt", ckpt, "--out", str(out), "--n", "2", "--prefix", "1", "4", "--device", "cpu"]
    assert main(base) == 0                               # canonical is on by default only where it can be
    for r in read_records(out):
        assert r["canonical"] is False and "mask_relaxed" not in r
        toy_features(r["ids"])
    for extra in (["--canonical"], ["--max-bars", "3"], ["--min-bars", "2"]):
        assert main(base + extra) == 2
        assert "need the grammar of cpoint.tokens" in capsys.readouterr().err


def test_prompt_sample_render_pipeline(tmp_path):
    """scripts/make_prompt.py -> cpoint.sample --prefix-file -> scripts/render_samples.py."""
    from fractions import Fraction as F

    from cpoint import rules, tokens
    from cpoint.score import Score, make_score

    # one quarter of pickup and three bars of 3/4: 10 quarters, 11 notes
    piece = make_score([[(67, 1), (72, 2), (71, 1), (72, F(3, 2)), (74, F(1, 2)), (76, 1), (74, 3)],
                        [(None, 1), (48, 3), (43, 2), (45, 1), (41, 3)]], meter=(3, 4), pickup=1,
                       piece_id="tests/piece")
    piece.save(str(tmp_path / "piece.json.gz"))
    full = tokens.encode(piece, add_eos=False)

    def script(name, *args):
        return subprocess.run([sys.executable, "-I", os.path.join(REPO, "scripts", name), *map(str, args)],
                              capture_output=True, text=True, cwd=REPO)

    # the prompt: BOS NV and the first two bars (the pickup counts), no EOS
    prompt = tmp_path / "prompt.txt"
    done = script("make_prompt.py", tmp_path / "piece.json.gz", "--bars", 2, "--out", prompt)
    assert done.returncode == 0 and done.stdout == ""
    line = done.stderr.strip()
    assert "\n" not in line and "tests/piece" in line and "first 2 of 4 bars" in line and "2 voices" in line
    ids = [int(w) for w in prompt.read_text().split()]
    assert ids == full[:tokens.bar_starts(full)[2]] and f"{len(ids)} tokens" in line
    assert ids[0] == BOS and EOS not in ids and ids.count(tokens.BAR) == 2
    to_stdout = script("make_prompt.py", tmp_path / "piece.json.gz", "--bars", 4)
    assert to_stdout.returncode == 0 and [int(w) for w in to_stdout.stdout.split()] == full
    assert script("make_prompt.py", tmp_path / "piece.json.gz", "--bars", 5).returncode == 2
    assert script("make_prompt.py", tmp_path / "piece.json.gz", "--bars", 0).returncode == 2
    assert script("make_prompt.py", tmp_path / "nothing.json.gz", "--bars", 1).returncode == 1

    # two continuations
    ckpt = tiny_checkpoint(tmp_path / "ckpt.pt")
    samples = tmp_path / "samples.jsonl"
    assert main(["--ckpt", ckpt, "--out", str(samples), "--n", "2", "--seed", "1", "--device", "cpu",
                 "--prefix-file", str(prompt), "--max-bars", "5", "--min-bars", "5"]) == 0
    records = read_records(samples)
    assert all(r["ids"][:len(ids)] == ids for r in records)
    # plus a line without a prefix, one that cannot be decoded, one with a bad id and one that is not a sample
    with open(samples, "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"ids": tokens.encode(piece), "seed": 99}) + "\n")
        fh.write(json.dumps({"index": 7, "ids": [1, 10, 4], "ended": "max_new", "prefix": [1]}) + "\n")
        fh.write(json.dumps({"ids": [1, 10, 4, 500]}) + "\n")
        fh.write("not json\n")

    out = tmp_path / "rendered"
    done = script("render_samples.py", samples, "--out", out, "--program", 6, "--tempo", 96)
    assert done.returncode == 0, done.stderr
    assert "3 of 6 samples rendered" in done.stderr and "3 with an error" in done.stderr
    rows = [line.split("\t") for line in (out / "summary.tsv").read_text().splitlines()]
    head, rows = rows[0], [dict(zip(rows[0], row)) for row in rows[1:]]
    assert head[:5] == ["sample", "index", "seed", "tokens", "ended"] and head[-1] == "error"
    assert [r["sample"] for r in rows] == ["sample_%03d" % k for k in range(6)]
    assert [r["index"] for r in rows] == ["0", "1", "2", "7", "4", "5"]
    for k, (row, record) in enumerate(zip(rows[:2], records)):
        score = Score.load(str(out / f"sample_{k:03d}.json.gz"))
        assert row["error"] == "" and row["seed"] == str(record["seed"]) and row["tokens"] == str(len(record["ids"]))
        assert row["ended"] == record["ended"] and row["prefix_bars"] == "2" and row["voices"] == "2"
        assert int(row["bars"]) == len(score.bars) <= 5
        assert int(row["notes"]) == sum(len(v.notes) for v in score.voices)
        assert abs(float(row["duration_quarters"]) - float(score.duration)) < 1e-6
        assert [(n.onset, n.duration, n.pitch) for n in score.voices[0].notes] == \
               [(n.onset, n.duration, n.pitch) for n in tokens.decode(record["ids"]).voices[0].notes]
        assert (out / f"sample_{k:03d}.txt").read_text() == tokens.describe(record["ids"]) + "\n"
        assert (out / f"sample_{k:03d}.mid").read_bytes()[:4] == b"MThd"
        for name in ("parallel_fifths", "parallel_octaves"):
            assert float(row[name]) >= 0 and float(row[name]) == int(float(row[name]))
        for name in ("dissonant_notes_per_note", "diss_other_share", "melodic_steps_share",
                     "voice_crossing_time_share"):
            assert row[name] == "nan" or 0.0 <= float(row[name]) <= 1.0
    whole = rows[2]                                                       # the piece itself, no prefix recorded
    assert (whole["seed"], whole["ended"], whole["prefix_bars"], whole["bars"], whole["notes"], whole["error"]) == \
           ("99", "eos", "", "4", "11", "")
    profile = rules.profile(piece)
    assert whole["duration_quarters"] == "10" and profile["parallel_fifths"] == 1      # bars 2-3: G-D to A-E
    assert whole["parallel_fifths"] == "1" and whole["parallel_octaves"] == str(int(profile["parallel_octaves"]))
    assert abs(float(whole["melodic_steps_share"]) - profile["melodic_steps"] / profile["melodic_intervals"]) < 1e-5
    assert rows[3]["ended"] == "max_new" and rows[3]["prefix_bars"] == "0" and "cannot decode" in rows[3]["error"]
    assert rows[3]["bars"] == "" and "cannot decode" in rows[4]["error"] and "not a sample" in rows[5]["error"]
    for k in (3, 4, 5):
        assert not (out / f"sample_{k:03d}.mid").exists() and not (out / f"sample_{k:03d}.json.gz").exists()
    assert (out / "sample_003.txt").exists() and not (out / "sample_005.txt").exists()
    # the printed table has the same rows
    printed = done.stdout.splitlines()
    assert len(printed) == 7 and printed[0].split()[:5] == ["sample", "idx", "seed", "tok", "ended"]
    assert printed[1].split()[0] == "sample_000" and "cannot decode" in printed[4]

    mido = pytest.importorskip("mido")
    mid = mido.MidiFile(str(out / "sample_002.mid"))
    assert mid.type == 1 and len(mid.tracks) == 3 and mid.ticks_per_beat == 480
    assert [m.tempo for m in mid.tracks[0] if m.type == "set_tempo"] == [625000]            # 96 per minute
    assert [m.program for t in mid.tracks[1:] for m in t if m.type == "program_change"] == [6, 6]
    assert sum(m.type == "note_on" for t in mid.tracks for m in t) == 11
