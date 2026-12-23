import json
import math
import os
import signal
import subprocess
import sys
import time
import types

import numpy as np
import pytest

torch = pytest.importorskip("torch")   # these tests need PyTorch; see docs/training.md

from cpoint import data as data_module
from cpoint import train as train_module
from cpoint.data import PAD, SyntheticSource, TokenFileSource, collate, fingerprint
from cpoint.model import CpointModel
from cpoint.train import (DEFAULTS, load_checkpoint, load_config, load_metrics, lr_at, main, make_optimizer,
                          model_config, save_checkpoint)

torch.set_num_threads(1)  # tiny models: one thread is faster and steadier on shared cores

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TINY = os.path.join(REPO, "configs", "tiny.json")
BOS, EOS, CONT, BAR, NV4, TSN4, TSD4 = 1, 2, 3, 4, 12, 20, 43


# ------------------------------------------------------------------ helpers

def read_json(path):
    with open(path) as fh:
        return json.load(fh)


def read_jsonl(path):
    with open(path) as fh:
        return [json.loads(line) for line in fh]


def write_config(tmp_path, name="cfg.json", **changes):
    cfg = read_json(TINY)
    cfg.update(changes)
    path = tmp_path / name
    path.write_text(json.dumps(cfg))
    return str(path)


def run(*args):
    return main([str(a) for a in args] + ["--device", "cpu"])


def same_state(a, b):
    """Two checkpoints hold bit-identical training state."""
    assert a["step"] == b["step"] and a["best_val_loss"] == b["best_val_loss"]
    assert a["tokens_seen"] == b["tokens_seen"] and a["window"] == b["window"]
    assert a["model"].keys() == b["model"].keys()
    for key in a["model"]:
        assert torch.equal(a["model"][key], b["model"][key]), key
    for sa, sb in zip(a["optimizer"]["state"].values(), b["optimizer"]["state"].values()):
        for key in sa:
            assert torch.equal(torch.as_tensor(sa[key]), torch.as_tensor(sb[key])), key
    assert [g["lr"] for g in a["optimizer"]["param_groups"]] == [g["lr"] for g in b["optimizer"]["param_groups"]]
    for key in ("python", "numpy", "data"):
        assert a["rng"][key] == b["rng"][key], key
    assert torch.equal(a["rng"]["torch"], b["rng"]["torch"])


def curves(run_dir):
    keys = ("step", "train_loss", "val_loss", "lr", "grad_norm", "tokens_seen", "best_val_loss", "is_best")
    return [{k: r[k] for k in keys if k in r} for r in load_metrics(os.path.join(run_dir, "metrics.jsonl"))]


# A stand-in for cpoint.tokens, written from design 4.5/4.9, so that these tests
# do not depend on the real module.
def piece(n_bars, bar_len=5, first=120):
    """BOS NV_4, then bars of BAR [TSN_4 TSD_4] and bar_len pitch tokens, then EOS:
    4 + n_bars * (bar_len + 1) + 1 tokens."""
    ids = [BOS, NV4]
    for b in range(n_bars):
        notes = [119 + (first - 119 + b * bar_len + i) % 88 for i in range(bar_len)]
        ids += [BAR] + ([TSN4, TSD4] if b == 0 else []) + notes
    return ids + [EOS]


def fake_bar_starts(ids):
    return [i for i, t in enumerate(ids) if t == BAR]


def fake_excerpt(ids, bar, max_len):
    ids = [int(t) for t in ids]
    starts = fake_bar_starts(ids)
    body_end = len(ids) - 1 if ids[-1] == EOS else len(ids)
    ends = starts[1:] + [body_end]
    if not 0 <= bar < len(starts):
        raise IndexError(bar)
    out = ids[:starts[0]] if bar == 0 else [CONT, ids[1], BAR, TSN4, TSD4]
    last = None
    for b in range(bar, len(starts)):
        begin = starts[b] + (1 if b == bar and bar > 0 else 0)
        if len(out) + ends[b] - begin > max_len:
            break
        out += ids[begin:ends[b]]
        last = b
    if last is None:
        raise ValueError(f"bar {bar} does not fit in {max_len}")
    if last == len(starts) - 1 and ids[-1] == EOS and len(out) < max_len:
        out.append(EOS)
    return out


def fake_features(ids):
    a = np.asarray(ids, dtype=np.int64)
    return np.stack([a % 9, a % 25, a % 49], axis=1)


FAKE_TOKENS = types.SimpleNamespace(bar_starts=fake_bar_starts, excerpt=fake_excerpt, features=fake_features)


def write_dataset(root, splits, vocab_size=207, feature_sizes=(9, 25, 49), pad_id=0, names=True):
    """The directory layout of design section 7, written the way scripts/build_dataset.py does."""
    os.makedirs(root, exist_ok=True)
    meta = {"format": "cpoint-dataset-1", "vocab_size": vocab_size, "feature_sizes": list(feature_sizes),
            "pad_id": pad_id}
    if names:
        meta["splits"] = {s: [f"{s}-{i}@+0" for i in range(len(p))] for s, p in splits.items()}
    for split, pieces in splits.items():
        offsets = np.zeros(len(pieces) + 1, dtype=np.int64)
        offsets[1:] = np.cumsum([len(p) for p in pieces])
        tokens = np.concatenate(pieces).astype(np.int16) if pieces else np.zeros(0, dtype=np.int16)
        np.savez_compressed(os.path.join(root, split + ".npz"), tokens=tokens, offsets=offsets)
    with open(os.path.join(root, "meta.json"), "w") as fh:
        json.dump(meta, fh)
    return str(root)


@pytest.fixture
def dataset(tmp_path):
    splits = {
        "train": [piece(4), piece(9, first=130), piece(30, first=140), piece(6, bar_len=8)],
        "val": [piece(5, first=150), piece(12, first=125)],
        "test": [piece(3)],
    }
    return write_dataset(tmp_path / "data", splits), splits


# ------------------------------------------------------------------ schedule, optimizer, config

def test_lr_schedule():
    cfg = dict(DEFAULTS, lr=1e-3, min_lr=1e-4, warmup_steps=10, total_steps=110)
    assert lr_at(0, cfg) == pytest.approx(1e-4)            # first update: lr / warmup
    assert lr_at(4, cfg) == pytest.approx(5e-4)
    assert lr_at(9, cfg) == pytest.approx(1e-3)            # last warmup update reaches the peak
    assert lr_at(10, cfg) == pytest.approx(1e-3)           # cosine starts at the peak
    assert lr_at(60, cfg) == pytest.approx((1e-3 + 1e-4) / 2)
    assert lr_at(110, cfg) == pytest.approx(1e-4) and lr_at(500, cfg) == pytest.approx(1e-4)
    values = [lr_at(s, cfg) for s in range(111)]
    assert all(a < b for a, b in zip(values[:9], values[1:10]))
    assert all(a > b for a, b in zip(values[10:109], values[11:110]))
    assert lr_at(0, dict(cfg, warmup_steps=0)) == pytest.approx(1e-3)


def test_weight_decay_on_matrices_only():
    cfg = load_config(TINY)
    model = CpointModel(model_config(cfg))
    optimizer = make_optimizer(model, cfg)
    decayed, plain = optimizer.param_groups
    assert decayed["weight_decay"] == cfg["weight_decay"] and plain["weight_decay"] == 0.0
    name_of = {id(p): n for n, p in model.named_parameters()}
    decayed_names = {name_of[id(p)] for p in decayed["params"]}
    plain_names = {name_of[id(p)] for p in plain["params"]}
    assert decayed_names | plain_names == set(name_of.values()) and not decayed_names & plain_names
    assert all(n.endswith(".weight") and ("attn." in n or "mlp." in n) for n in decayed_names)
    assert len(decayed_names) == 4 * cfg["n_layers"]
    assert all(".bias" in n or "ln" in n or "emb" in n for n in plain_names)
    assert {"tok_emb.weight", "pos_emb.weight", "feat_emb.0.weight", "ln_f.weight"} <= plain_names
    assert optimizer.defaults["betas"] == (cfg["beta1"], cfg["beta2"])


def test_config_defaults_file_and_overrides(tmp_path):
    cfg = load_config(TINY, {"data": "/somewhere", "synthetic": None})
    assert cfg["d_model"] == 64 and cfg["data"] == "/somewhere" and cfg["synthetic"] is False
    assert set(cfg) == set(DEFAULTS)
    assert load_config(None) == DEFAULTS
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"d_modle": 64}))
    with pytest.raises(train_module.TrainError, match="d_modle"):
        load_config(str(bad))
    bad.write_text("{not json")
    with pytest.raises(train_module.TrainError, match="cannot read"):
        load_config(str(bad))
    bad.write_text(json.dumps({"batch_size": 0}))
    with pytest.raises(train_module.TrainError, match="batch_size"):
        load_config(str(bad))


@pytest.mark.parametrize("name", ["tiny", "cpu_demo", "small", "base", "pretrain_small", "finetune_small"])
def test_shipped_configs_load(name):
    cfg = load_config(os.path.join(REPO, "configs", name + ".json"))
    assert cfg["vocab_size"] == 207 and cfg["feature_sizes"] == [9, 25, 49]
    assert cfg["warmup_steps"] < cfg["total_steps"] and cfg["min_lr"] < cfg["lr"]
    assert cfg["grad_clip"] == 1.0
    assert cfg["eval_interval"] % cfg["log_interval"] == 0
    assert cfg["init_from"] is None


def test_the_two_stage_configs_fit_each_other_and_the_baseline():
    small, pre, fine = (load_config(os.path.join(REPO, "configs", n + ".json"))
                        for n in ("small", "pretrain_small", "finetune_small"))
    for key in train_module.MODEL_KEYS:                    # --init-from demands the same model
        assert small[key] == pre[key] == fine[key], key
    # the fine-tuning run evaluates on the very excerpts of a from-scratch run with small.json, so losses compare
    for key in ("eval_seed", "eval_batches", "batch_size", "context"):
        assert small[key] == fine[key], key
    assert fine["lr"] < pre["lr"] and fine["total_steps"] < small["total_steps"] < pre["total_steps"]


# ------------------------------------------------------------------ data

def test_collate_pads_and_shifts():
    a = (np.array([1, 10, 11, 12, 2]), np.arange(15).reshape(5, 3) % 9)
    b = (np.array([3, 20, 21]), np.array([[0, 0, 0], [1, 2, 3], [4, 5, 6]]))
    inputs, feats, targets = collate([a, b])
    assert inputs.dtype == feats.dtype == targets.dtype == np.int64
    assert inputs.tolist() == [[1, 10, 11, 12], [3, 20, PAD, PAD]]
    assert targets.tolist() == [[10, 11, 12, 2], [20, 21, PAD, PAD]]
    assert feats.shape == (2, 4, 3)
    assert np.array_equal(feats[0], a[1][:4])              # features of the inputs, not of the targets
    assert np.array_equal(feats[1, :2], b[1][:2]) and not feats[1, 2:].any()


def test_collate_checks():
    good = (np.array([1, 5, 6]), np.zeros((3, 3), dtype=np.int64))
    with pytest.raises(ValueError):
        collate([])
    with pytest.raises(ValueError, match="at least 2"):
        collate([good, (np.array([1]), np.zeros((1, 3), dtype=np.int64))])
    with pytest.raises(ValueError, match="do not match"):
        collate([(np.array([1, 5, 6]), np.zeros((2, 3), dtype=np.int64))])
    with pytest.raises(ValueError, match="token ids"):
        collate([(np.array([1, 5, 207]), np.zeros((3, 3), dtype=np.int64))], vocab_size=207)
    bad_feats = np.zeros((3, 3), dtype=np.int64)
    bad_feats[1, 1] = 25
    with pytest.raises(ValueError, match="feature values"):
        collate([(np.array([1, 5, 6]), bad_feats)], feature_sizes=(9, 25, 49))
    collate([good], vocab_size=207, feature_sizes=(9, 25, 49))


def test_synthetic_source_follows_its_rule():
    source = SyntheticSource()
    rng = np.random.default_rng(0)
    lengths, places = set(), set()
    for _ in range(200):
        ids, feats = source.sample(rng, 40)
        assert ids.dtype == feats.dtype == np.int64 and feats.shape == (len(ids), 3)
        assert 20 <= len(ids) <= 40 and ids[0] == BOS and not feats[0].any()
        assert ids[1:].min() >= 195 and ids.max() <= 206
        assert (feats.max(axis=0) < (9, 25, 49)).all() and feats.min() >= 0
        voice = feats[1:, 0]
        assert set(voice.tolist()) <= {1, 2, 3, 4}
        assert np.array_equal(voice[1:], voice[:-1] % 4 + 1)            # places cycle 1 2 3 4
        inside = voice[1:] != 1                                         # not the first of a group
        assert np.array_equal(ids[2:][inside], 195 + (ids[1:-1][inside] - 195 + 1) % 12)
        assert np.array_equal(feats[1:, 2], 1 + 12 * (voice - 1))
        lengths.add(len(ids))
        places.add(int(voice[0]))
    assert len(lengths) > 10 and places == {1, 2, 3, 4}
    a = source.sample(np.random.default_rng(5), 40)
    b = source.sample(np.random.default_rng(5), 40)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
    with pytest.raises(ValueError):
        SyntheticSource(vocab_size=10)


def test_eval_set_is_fixed():
    source = SyntheticSource()
    first = source.eval_set(40, 12, seed=7)
    source.sample(np.random.default_rng(0), 40)                         # training draws do not disturb it
    again = SyntheticSource().eval_set(40, 12, seed=7)
    assert fingerprint(first) == fingerprint(again)
    assert fingerprint(first[:5]) == fingerprint(source.eval_set(40, 5, seed=7))   # a prefix of the longer list
    assert fingerprint(first) != fingerprint(source.eval_set(40, 12, seed=8))


def test_token_file_source_reads_the_layout(dataset):
    root, splits = dataset
    source = TokenFileSource(root, "train", tokens_module=FAKE_TOKENS)
    assert len(source) == 4 and source.n_tokens == sum(len(p) for p in splits["train"])
    assert source.tokens.dtype == np.int16 and source.offsets.dtype == np.int64
    assert [source.sequence(i) for i in range(4)] == splits["train"]
    assert source.names == ["train-0@+0", "train-1@+0", "train-2@+0", "train-3@+0"]
    assert (source.vocab_size, source.feature_sizes) == (207, (9, 25, 49))
    assert source.describe() == {"kind": "files", "dir": root, "split": "train", "sequences": 4,
                                 "tokens": source.n_tokens}
    assert len(TokenFileSource(root, "val", tokens_module=FAKE_TOKENS)) == 2
    assert len(TokenFileSource(root, "test", tokens_module=FAKE_TOKENS)) == 1


def test_token_file_source_samples_are_valid_excerpts(dataset):
    root, splits = dataset
    pieces = splits["train"]                                            # 29, 59, 185 and 59 tokens
    assert [len(p) for p in pieces] == [29, 59, 185, 59]
    source = TokenFileSource(root, "train", tokens_module=FAKE_TOKENS)
    rng = np.random.default_rng(0)
    context = 64
    whole, cont, by_piece = 0, 0, [0, 0, 0, 0]
    for _ in range(600):
        ids, feats = source.sample(rng, context)
        assert ids.dtype == feats.dtype == np.int64 and 2 <= len(ids) <= context
        assert np.array_equal(feats, fake_features(ids))
        ids = ids.tolist()
        body = ids[5:] if ids[0] == CONT else ids                       # after CONT NV BAR TSN TSD
        owners = [i for i, p in enumerate(pieces)
                  if any(p[k:k + len(body)] == body for k in range(len(p) - len(body) + 1))]
        assert owners, "the sample is not a contiguous part of any piece"
        by_piece[owners[0]] += 1
        if ids[0] == BOS:
            whole += ids in pieces
            assert ids in pieces or len(pieces[owners[0]]) > context    # cut only if it does not fit
        else:
            assert ids[:5] == [CONT, NV4, BAR, TSN4, TSD4]
            cont += 1
        assert len(ids) == context or ids[-1] == EOS or len(ids) + 6 > context   # filled as far as bars allow
    assert whole > 100 and cont > 100
    assert by_piece[2] > max(by_piece[0], by_piece[1], by_piece[3])     # the long piece is drawn most often
    assert all(n > 0 for n in by_piece)


def test_pieces_are_chosen_in_proportion_to_their_length(tmp_path):
    root = write_dataset(tmp_path / "d", {"train": [piece(2), piece(6), piece(12)]})   # 17, 41, 77 tokens
    source = TokenFileSource(root, "train", whole_piece_prob=1.0, tokens_module=FAKE_TOKENS)
    rng = np.random.default_rng(1)
    counts = {17: 0, 41: 0, 77: 0}
    for _ in range(3000):
        counts[len(source.sample(rng, 100)[0])] += 1
    for length, n in counts.items():
        assert abs(n / 3000 - length / 135) < 0.03


def test_whole_piece_probability(tmp_path):
    whole_piece = piece(10)                                             # 65 tokens, 10 bars
    root = write_dataset(tmp_path / "d", {"train": [whole_piece]})

    def whole_fraction(prob, context=100, n=2000):
        source = TokenFileSource(root, "train", whole_piece_prob=prob, tokens_module=FAKE_TOKENS)
        rng = np.random.default_rng(2)
        return sum(source.sample(rng, context)[0].tolist() == whole_piece for _ in range(n)) / n

    assert whole_fraction(1.0) == 1.0
    assert abs(whole_fraction(0.0) - 0.1) < 0.03                        # only when bar 0 is drawn
    assert abs(whole_fraction(0.5) - 0.55) < 0.04                       # the default
    assert whole_fraction(1.0, context=64) == 0.0                       # does not fit: never whole
    with pytest.raises(ValueError):
        TokenFileSource(root, "train", whole_piece_prob=1.5)


def test_bars_that_do_not_fit_are_retried(tmp_path):
    giant = [BOS, NV4, BAR, TSN4, TSD4, 120, 121, BAR] + [130] * 60 + [BAR, 122, 123, BAR, 124, EOS]
    root = write_dataset(tmp_path / "d", {"train": [giant], "val": [[BOS, NV4, BAR, TSN4, TSD4] + [130] * 90]})
    source = TokenFileSource(root, "train", tokens_module=FAKE_TOKENS)
    rng = np.random.default_rng(3)
    seen = set()
    for _ in range(300):
        ids, _ = source.sample(rng, 20)
        assert len(ids) <= 20 and 130 not in ids
        seen.add(tuple(ids.tolist()))
    assert seen == {(BOS, NV4, BAR, TSN4, TSD4, 120, 121),                 # bar 0, cut before the giant bar
                    (CONT, NV4, BAR, TSN4, TSD4, 122, 123, BAR, 124, EOS),  # bar 2 to the end
                    (CONT, NV4, BAR, TSN4, TSD4, 124, EOS)}                 # bar 3
    hopeless = TokenFileSource(root, "val", tokens_module=FAKE_TOKENS)
    with pytest.raises(RuntimeError, match="context is too small"):
        hopeless.sample(rng, 20)


def test_token_file_source_eval_set_is_fixed(dataset):
    root, _ = dataset
    a = TokenFileSource(root, "val", tokens_module=FAKE_TOKENS)
    b = TokenFileSource(root, "val", tokens_module=FAKE_TOKENS)
    a.sample(np.random.default_rng(0), 40)
    assert fingerprint(a.eval_set(40, 20, 1234)) == fingerprint(b.eval_set(40, 20, 1234))
    assert fingerprint(a.eval_set(40, 20, 1234)) != fingerprint(a.eval_set(40, 20, 1))
    assert all(len(ids) <= 40 for ids, _ in a.eval_set(40, 20, 1234))


def test_token_file_source_rejects_bad_directories(tmp_path, dataset):
    root, splits = dataset
    with pytest.raises(FileNotFoundError, match="meta.json"):
        TokenFileSource(str(tmp_path / "nowhere"), "train")
    with pytest.raises(FileNotFoundError, match="dev.npz"):
        TokenFileSource(root, "dev")
    with pytest.raises(ValueError, match="pad_id"):
        TokenFileSource(write_dataset(tmp_path / "a", splits, pad_id=3), "train")
    with pytest.raises(ValueError, match="token ids outside"):
        TokenFileSource(write_dataset(tmp_path / "b", splits, vocab_size=150), "train")
    bad = write_dataset(tmp_path / "c", splits)
    np.savez_compressed(os.path.join(bad, "train.npz"), tokens=np.zeros(10, dtype=np.int16),
                        offsets=np.array([0, 4, 9], dtype=np.int64))
    with pytest.raises(ValueError, match="offsets"):
        TokenFileSource(bad, "train")
    np.savez_compressed(os.path.join(bad, "train.npz"), tokens=np.zeros(10, dtype=np.int16),
                        offsets=np.array([0, 4, 10], dtype=np.int64))
    with pytest.raises(ValueError, match="lists 4 train sequences"):
        TokenFileSource(bad, "train")
    unnamed = TokenFileSource(write_dataset(tmp_path / "e", splits, names=False), "val")
    assert unnamed.names == ["val:0", "val:1"]
    empty = TokenFileSource(write_dataset(tmp_path / "f", {"train": []}), "train", tokens_module=FAKE_TOKENS)
    assert len(empty) == 0
    with pytest.raises(ValueError, match="empty"):
        empty.sample(np.random.default_rng(0), 10)


def test_cpoint_tokens_is_imported_only_when_a_file_source_samples(dataset, monkeypatch):
    root, _ = dataset
    monkeypatch.setitem(sys.modules, "cpoint.tokens", None)             # makes "import cpoint.tokens" fail
    source = TokenFileSource(root, "train")                             # reading the files needs no tokenizer
    with pytest.raises(ImportError):
        source.sample(np.random.default_rng(0), 64)
    SyntheticSource().sample(np.random.default_rng(0), 64)


def test_modules_import_without_cpoint_tokens():
    code = ("import sys; sys.modules['cpoint.tokens'] = None; "
            "import cpoint.model, cpoint.data, cpoint.train, cpoint.sample; print('ok')")
    env = dict(os.environ, PYTHONPATH=os.path.join(REPO, "src"))
    done = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=120)
    assert done.returncode == 0 and done.stdout.strip() == "ok", done.stderr


# ------------------------------------------------------------------ training runs

@pytest.fixture(scope="module")
def finished_run(tmp_path_factory):
    """The tiny config on synthetic data, start to finish (80 steps, about a second)."""
    out = tmp_path_factory.mktemp("tiny") / "run"
    assert run("--synthetic", "--out", out, "--config", TINY) == 0
    return str(out)


def test_loss_falls_on_synthetic_data(finished_run):
    records = load_metrics(os.path.join(finished_run, "metrics.jsonl"))
    start, end = records[0], records[-1]
    assert start["step"] == 0 and abs(start["val_loss"] - math.log(207)) < 0.15   # untrained: uniform
    assert end["step"] == 80
    assert end["val_loss"] < 1.2 and end["train_loss"] < 1.2            # the rule's floor is 0.62
    assert end["val_loss"] < 0.25 * start["val_loss"]
    train_losses = [r["train_loss"] for r in records if "train_loss" in r]
    assert train_losses[0] > 4.0 and train_losses[-1] < 0.3 * train_losses[0]


def test_run_directory_contents(finished_run):
    assert sorted(os.listdir(finished_run)) == ["ckpt_best.pt", "ckpt_last.pt", "config.json", "metrics.jsonl"]
    cfg = read_json(os.path.join(finished_run, "config.json"))
    assert set(cfg) == set(DEFAULTS)                                    # resolved: every setting is there
    assert cfg["synthetic"] is True and cfg["d_model"] == 64 and cfg["grad_clip"] == 1.0

    lines = read_jsonl(os.path.join(finished_run, "metrics.jsonl"))
    assert [r["event"] for r in lines] == ["start"] + ["log"] * 9 + ["stop"]
    start, stop = lines[0], lines[-1]
    assert start["torch"] == torch.__version__ and start["parameters"] == 88_704 and not start["resumed"]
    assert start["device"].startswith("cpu") and start["config"] == cfg
    assert start["eval_excerpts"] == 32 and len(start["eval_fingerprint"]) == 12
    assert stop["reason"] == "finished" and stop["step"] == 80 and stop["tokens_per_sec"] > 0

    logs = lines[1:-1]
    assert [r["step"] for r in logs] == [0, 10, 20, 30, 40, 50, 60, 70, 80]
    assert [r["step"] for r in logs if "val_loss" in r] == [0, 20, 40, 60, 80]
    for r in logs[1:]:
        assert {"train_loss", "lr", "grad_norm", "tokens_per_sec", "tokens_seen", "elapsed_sec"} <= set(r)
        assert r["tokens_per_sec"] > 0 and math.isfinite(r["train_loss"])
        assert r["lr"] == pytest.approx(lr_at(r["step"] - 1, cfg))
    assert [r["elapsed_sec"] for r in logs] == sorted(r["elapsed_sec"] for r in logs)
    assert [r["tokens_seen"] for r in logs[1:]] == sorted(r["tokens_seen"] for r in logs[1:])
    vals = [r["val_loss"] for r in logs if "val_loss" in r]
    assert stop["best_val_loss"] == min(vals) == logs[-1]["best_val_loss"]


def test_checkpoints_hold_the_whole_state(finished_run):
    last = load_checkpoint(os.path.join(finished_run, "ckpt_last.pt"))   # weights_only=True inside
    best = load_checkpoint(os.path.join(finished_run, "ckpt_best.pt"))
    assert {"format", "step", "best_val_loss", "config", "model_config", "model", "optimizer", "rng",
            "elapsed_sec", "tokens_seen", "window", "torch_version"} <= set(last)
    assert last["step"] == 80 and set(last["rng"]) == {"python", "numpy", "data", "torch", "cuda"}
    assert last["config"] == read_json(os.path.join(finished_run, "config.json"))
    vals = {r["step"]: r["val_loss"] for r in load_metrics(os.path.join(finished_run, "metrics.jsonl"))
            if "val_loss" in r}
    assert best["best_val_loss"] == min(vals.values()) and vals[best["step"]] == best["best_val_loss"]
    assert best["step"] > 0
    # the checkpoint rebuilds the model, and the model reproduces the recorded validation loss
    cfg = last["config"]
    model = CpointModel(model_config(cfg))
    model.load_state_dict(best["model"])
    source = SyntheticSource()
    samples = source.eval_set(cfg["context"] + 1, cfg["eval_batches"] * cfg["batch_size"], cfg["eval_seed"])
    for size in (cfg["batch_size"], 5):      # the batch size does not change a per-token mean
        batches = [collate(samples[i:i + size]) for i in range(0, len(samples), size)]
        value = train_module.evaluate(model, batches, torch.device("cpu"))
        assert value == pytest.approx(best["best_val_loss"], abs=1e-5)
    assert not os.path.exists(os.path.join(finished_run, "ckpt_last.pt.tmp"))


def test_banner(tmp_path, capsys):
    assert run("--synthetic", "--out", tmp_path / "run", "--config", TINY, "--max-steps", 2) == 0
    out = capsys.readouterr().out
    assert torch.__version__ in out and "cpu:" in out and "88,704 parameters" in out
    assert "synthetic" in out and '"d_model": 64' in out and "eval set" in out
    assert "stopped at step 2 (max_steps)" in out and "--resume" in out


@pytest.mark.parametrize("accum", [1, 2])
def test_resume_is_exact(tmp_path, accum):
    # 50 steps in one go against 25 steps, stop, 25 more. The stop is neither a log
    # step nor an evaluation step, and dropout is on, so every piece of state matters.
    cfg = write_config(tmp_path, grad_accum=accum, batch_size=16 // accum)
    one, two = tmp_path / "one", tmp_path / "two"
    assert run("--synthetic", "--out", one, "--config", cfg, "--max-steps", 50) == 0
    assert run("--synthetic", "--out", two, "--config", cfg, "--max-steps", 25) == 0
    half = load_checkpoint(str(two / "ckpt_last.pt"))
    assert half["step"] == 25 and half["window"]["steps"] == 5
    assert run("--out", two, "--resume", "--max-steps", 50) == 0

    a, b = load_checkpoint(str(one / "ckpt_last.pt")), load_checkpoint(str(two / "ckpt_last.pt"))
    assert a["step"] == 50
    same_state(a, b)
    same_state(load_checkpoint(str(one / "ckpt_best.pt")), load_checkpoint(str(two / "ckpt_best.pt")))
    assert curves(one) == curves(two)                                   # the logged curves agree too
    events = [r["event"] for r in read_jsonl(two / "metrics.jsonl")]
    assert events.count("start") == 2 and events.count("stop") == 2

    # and the comparison is not vacuous: another seed gives other weights
    other = tmp_path / "other"
    assert run("--synthetic", "--out", other, "--config", write_config(tmp_path, "s.json", seed=1,
               grad_accum=accum, batch_size=16 // accum), "--max-steps", 50) == 0
    c = load_checkpoint(str(other / "ckpt_last.pt"))
    assert not torch.equal(a["model"]["tok_emb.weight"], c["model"]["tok_emb.weight"])


def test_resume_twice_and_to_the_end(tmp_path, finished_run):
    out = tmp_path / "run"
    assert run("--synthetic", "--out", out, "--config", TINY, "--max-steps", 13) == 0
    assert run("--out", out, "--resume", "--max-steps", 41) == 0
    assert run("--out", out, "--resume") == 0                           # to total_steps
    same_state(load_checkpoint(os.path.join(finished_run, "ckpt_last.pt")),
               load_checkpoint(str(out / "ckpt_last.pt")))
    assert curves(finished_run) == curves(out)
    assert run("--out", out, "--resume") == 0                           # nothing left to do
    assert load_checkpoint(str(out / "ckpt_last.pt"))["step"] == 80


def test_best_validation_loss_survives_a_resume(tmp_path, monkeypatch):
    out = tmp_path / "run"
    assert run("--synthetic", "--out", out, "--config", TINY, "--max-steps", 25) == 0
    at_20 = load_checkpoint(str(out / "ckpt_best.pt"))
    assert at_20["step"] == 20 and at_20["best_val_loss"] < 4.0
    monkeypatch.setattr(train_module, "evaluate", lambda model, batches, device: 99.0)   # from now on: worse
    assert run("--out", out, "--resume", "--max-steps", 45) == 0
    last = load_checkpoint(str(out / "ckpt_last.pt"))
    assert last["step"] == 45 and last["best_val_loss"] == at_20["best_val_loss"]
    assert load_checkpoint(str(out / "ckpt_best.pt"))["step"] == 20      # not overwritten by a worse model
    at_40 = [r for r in load_metrics(str(out / "metrics.jsonl")) if r["step"] == 40][0]
    assert at_40["val_loss"] == 99.0 and at_40["is_best"] is False
    assert at_40["best_val_loss"] == at_20["best_val_loss"]
    assert read_jsonl(out / "metrics.jsonl")[-1]["best_val_loss"] == at_20["best_val_loss"]


@pytest.mark.skipif(sys.platform == "win32", reason="sends POSIX signals; Windows cannot deliver them to a test")
def test_sigint_stops_cleanly_and_resume_is_exact(tmp_path, monkeypatch, capsys):
    cfg = write_config(tmp_path)
    one, two = tmp_path / "one", tmp_path / "two"
    assert run("--synthetic", "--out", one, "--config", cfg, "--max-steps", 30) == 0

    calls = {"n": 0}
    real_sample = SyntheticSource.sample

    def interrupting_sample(self, rng, context):
        calls["n"] += 1
        if calls["n"] == 32 + 16 * 11 + 3:       # 32 for the validation set, then inside step 12
            os.kill(os.getpid(), signal.SIGINT)
        return real_sample(self, rng, context)

    monkeypatch.setattr(SyntheticSource, "sample", interrupting_sample)
    before = signal.getsignal(signal.SIGINT)
    assert run("--synthetic", "--out", two, "--config", cfg, "--max-steps", 30) == 0   # exits cleanly
    assert signal.getsignal(signal.SIGINT) is before                    # our handler is gone again
    monkeypatch.setattr(SyntheticSource, "sample", real_sample)
    assert "SIGINT received" in capsys.readouterr().out
    stopped = load_checkpoint(str(two / "ckpt_last.pt"))
    assert stopped["step"] == 12                                        # the step in progress was finished
    stop = read_jsonl(two / "metrics.jsonl")[-1]
    assert stop == dict(stop, event="stop", reason="SIGINT", step=12)

    assert run("--out", two, "--resume", "--max-steps", 30) == 0
    same_state(load_checkpoint(str(one / "ckpt_last.pt")), load_checkpoint(str(two / "ckpt_last.pt")))
    assert curves(one) == curves(two)


@pytest.mark.skipif(sys.platform == "win32", reason="sends POSIX signals; Windows cannot deliver them to a test")
def test_sigterm_in_a_real_process(tmp_path):
    cfg = write_config(tmp_path, total_steps=1_000_000, log_interval=5, eval_interval=1_000_000)
    out = tmp_path / "run"
    env = dict(os.environ, PYTHONPATH=os.path.join(REPO, "src"), OMP_NUM_THREADS="1")
    proc = subprocess.Popen([sys.executable, "-m", "cpoint.train", "--synthetic", "--out", str(out),
                             "--config", cfg, "--device", "cpu"], env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True)
    try:
        metrics = out / "metrics.jsonl"
        deadline = time.time() + 120
        while time.time() < deadline and proc.poll() is None:
            if metrics.exists() and metrics.read_text().count('"train_loss"') >= 2:
                break
            time.sleep(0.05)
        assert proc.poll() is None, proc.stdout.read()
        proc.send_signal(signal.SIGTERM)
        output, _ = proc.communicate(timeout=120)
    finally:
        if proc.poll() is None:
            proc.kill()
    assert proc.returncode == 0, output
    assert "SIGTERM received" in output and "continue with: python -m cpoint.train" in output
    lines = read_jsonl(metrics)
    assert lines[-1]["event"] == "stop" and lines[-1]["reason"] == "SIGTERM"
    ckpt = load_checkpoint(str(out / "ckpt_last.pt"))
    assert ckpt["step"] == lines[-1]["step"] >= 10
    assert not (out / "ckpt_best.pt").exists()                           # no evaluation happened after step 0
    assert run("--out", out, "--resume", "--max-steps", ckpt["step"] + 3) == 0
    assert load_checkpoint(str(out / "ckpt_last.pt"))["step"] == ckpt["step"] + 3


def test_checkpoint_timer(tmp_path, monkeypatch):
    saved = []
    real_save = train_module.save_checkpoint
    monkeypatch.setattr(train_module, "save_checkpoint", lambda path, payload: (
        saved.append((os.path.basename(path), payload["step"])), real_save(path, payload))[1])
    often = write_config(tmp_path, "often.json", ckpt_minutes=0, eval_interval=1000)
    assert run("--synthetic", "--out", tmp_path / "a", "--config", often, "--max-steps", 4) == 0
    assert saved == [("ckpt_last.pt", 1), ("ckpt_last.pt", 2), ("ckpt_last.pt", 3), ("ckpt_last.pt", 4),
                     ("ckpt_last.pt", 4)]                               # every step, and once more at exit
    saved.clear()
    rarely = write_config(tmp_path, "rarely.json", ckpt_minutes=600, eval_interval=3)
    assert run("--synthetic", "--out", tmp_path / "b", "--config", rarely, "--max-steps", 7) == 0
    assert saved == [("ckpt_last.pt", 3), ("ckpt_best.pt", 3), ("ckpt_last.pt", 6), ("ckpt_best.pt", 6),
                     ("ckpt_last.pt", 7)]                               # at each evaluation, and at exit


def test_checkpoint_write_is_atomic(tmp_path, monkeypatch):
    path = str(tmp_path / "ckpt_last.pt")
    payload = {"format": train_module.CKPT_FORMAT, "step": 1, "weights": torch.arange(5)}
    save_checkpoint(path, payload)
    assert os.listdir(tmp_path) == ["ckpt_last.pt"]

    def failing_save(obj, fh):
        fh.write(b"half a checkpoint")
        raise OSError("disk full")

    monkeypatch.setattr(torch, "save", failing_save)
    with pytest.raises(OSError):
        save_checkpoint(path, dict(payload, step=2))
    monkeypatch.undo()
    assert load_checkpoint(path)["step"] == 1                           # the old file is untouched
    with pytest.raises(train_module.TrainError, match="not a cpoint-ckpt-1"):
        torch.save({"something": "else"}, str(tmp_path / "x.pt"))
        load_checkpoint(str(tmp_path / "x.pt"))


def test_load_metrics_drops_records_of_lost_steps(tmp_path):
    path = tmp_path / "metrics.jsonl"
    lines = [
        {"event": "start", "step": 0, "resumed": False},
        {"event": "log", "step": 10, "train_loss": 9.0},                # from an abandoned first attempt
        {"event": "start", "step": 0, "resumed": False},
        {"event": "log", "step": 10, "train_loss": 3.0},
        {"event": "log", "step": 20, "train_loss": 2.0},
        {"event": "log", "step": 30, "train_loss": 1.9},                # killed after this, checkpoint was at 20
        {"event": "start", "step": 20, "resumed": True},
        {"event": "log", "step": 30, "train_loss": 1.5},
        {"event": "stop", "step": 30, "reason": "finished"},
    ]
    path.write_text("\n".join(json.dumps(r) for r in lines) + '\n{"event": "log", "step": 4')   # cut-off line
    assert [(r["step"], r["train_loss"]) for r in load_metrics(str(path))] == [(10, 3.0), (20, 2.0), (30, 1.5)]


# ------------------------------------------------------------------ errors and file data

def test_refuses_to_overwrite_or_to_resume_nothing(tmp_path, finished_run, capsys):
    assert run("--synthetic", "--out", finished_run, "--config", TINY) == 2
    assert "already holds a run" in capsys.readouterr().err
    assert run("--synthetic", "--out", tmp_path / "empty", "--resume") == 2
    assert "ckpt_last.pt does not exist" in capsys.readouterr().err
    assert run("--out", finished_run, "--resume", "--config", TINY) == 2
    assert "do not pass --config" in capsys.readouterr().err
    assert run("--out", tmp_path / "nodata", "--config", TINY) == 2
    assert "--data" in capsys.readouterr().err and not (tmp_path / "nodata").exists()
    assert run("--data", tmp_path / "missing", "--out", tmp_path / "x", "--config", TINY) == 2
    assert "meta.json" in capsys.readouterr().err


@pytest.mark.skipif(torch.cuda.is_available(), reason="needs a machine without CUDA")
def test_cuda_requested_but_missing(tmp_path, capsys):
    assert main(["--synthetic", "--out", str(tmp_path / "run"), "--config", TINY, "--device", "cuda"]) == 2
    err = capsys.readouterr().err
    assert "--device cuda was requested" in err and "torch.cuda.is_available() is False" in err
    assert not (tmp_path / "run").exists()
    assert main(["--synthetic", "--out", str(tmp_path / "run"), "--config", TINY, "--device", "auto",
                 "--max-steps", "1"]) == 0                              # auto falls back to the CPU


def test_resume_with_an_edited_config(tmp_path, capsys):
    out = tmp_path / "run"
    assert run("--synthetic", "--out", out, "--config", TINY, "--max-steps", 5) == 0
    cfg = read_json(out / "config.json")
    (out / "config.json").write_text(json.dumps(dict(cfg, total_steps=7, eval_interval=7)))
    capsys.readouterr()
    assert run("--out", out, "--resume") == 0                           # a changed schedule is allowed, and said
    assert "total_steps changed since the checkpoint: 80 -> 7" in capsys.readouterr().out
    assert load_checkpoint(str(out / "ckpt_last.pt"))["step"] == 7
    (out / "config.json").write_text(json.dumps(dict(cfg, d_model=32)))
    assert run("--out", out, "--resume") == 2                           # a changed model is not
    assert "d_model=32" in capsys.readouterr().err


def test_non_finite_loss_stops_without_saving(tmp_path, monkeypatch, capsys):
    out = tmp_path / "run"
    assert run("--synthetic", "--out", out, "--config", TINY, "--max-steps", 3) == 0
    monkeypatch.setattr(train_module, "loss_fn", lambda logits, targets, reduction="mean": logits.sum() * float("nan"))
    assert run("--out", out, "--resume", "--max-steps", 6) == 2
    assert "loss became nan at step 4" in capsys.readouterr().err
    assert load_checkpoint(str(out / "ckpt_last.pt"))["step"] == 3


def test_training_from_a_dataset_directory(dataset, tmp_path, monkeypatch, capsys):
    root, splits = dataset
    fake = types.ModuleType("cpoint.tokens")
    fake.bar_starts, fake.excerpt, fake.features = fake_bar_starts, fake_excerpt, fake_features
    monkeypatch.setitem(sys.modules, "cpoint.tokens", fake)
    cfg = write_config(tmp_path, total_steps=12, eval_interval=6, log_interval=3)
    out = tmp_path / "run"
    assert run("--data", root, "--out", out, "--config", cfg) == 0
    lines = read_jsonl(out / "metrics.jsonl")
    start = lines[0]
    assert start["train_data"] == {"kind": "files", "dir": root, "split": "train", "sequences": 4,
                                   "tokens": sum(len(p) for p in splits["train"])}
    assert start["val_data"]["sequences"] == 2 and start["config"]["data"] == root
    logs = load_metrics(str(out / "metrics.jsonl"))
    assert logs[-1]["step"] == 12 and logs[-1]["val_loss"] < logs[0]["val_loss"]
    assert os.path.exists(out / "ckpt_best.pt")
    # the validation excerpts are the same in another run, whatever its training seed
    other = tmp_path / "other"
    assert run("--data", root, "--out", other, "--config", write_config(tmp_path, "o.json", seed=5),
               "--max-steps", 1) == 0
    assert read_jsonl(other / "metrics.jsonl")[0]["eval_fingerprint"] == start["eval_fingerprint"]
    # resuming needs no --data: the path is in RUN/config.json
    assert run("--out", other, "--resume", "--max-steps", 2) == 0

    capsys.readouterr()
    mismatch = write_dataset(tmp_path / "small_vocab", {"train": [[1, 12, 4, 20, 43, 50]], "val": [[1, 12, 4]]},
                             vocab_size=100)
    assert run("--data", mismatch, "--out", tmp_path / "m", "--config", cfg) == 2
    assert "vocab_size=100" in capsys.readouterr().err
    no_val = write_dataset(tmp_path / "no_val", {"train": splits["train"], "val": []})
    assert run("--data", no_val, "--out", tmp_path / "n", "--config", cfg) == 2
    assert "val split is empty" in capsys.readouterr().err
    monkeypatch.setitem(sys.modules, "cpoint.tokens", None)
    assert run("--data", root, "--out", tmp_path / "t", "--config", cfg) == 2
    assert "cpoint.tokens" in capsys.readouterr().err


def test_opening_probability_for_pieces_that_do_not_fit(tmp_path):
    long_piece = piece(30)                                              # 185 tokens, 30 bars; the context is 64
    root = write_dataset(tmp_path / "d", {"train": [long_piece]})

    def opening_fraction(prob, n=2000):
        source = TokenFileSource(root, "train", tokens_module=FAKE_TOKENS, opening_prob=prob)
        rng = np.random.default_rng(3)
        return sum(int(source.sample(rng, 64)[0][0]) == BOS for _ in range(n)) / n

    assert abs(opening_fraction(0.0) - 1 / 30) < 0.02                   # only when bar 0 is drawn
    assert abs(opening_fraction(0.5) - (0.5 + 0.5 / 30)) < 0.04
    assert opening_fraction(1.0) == 1.0
    with pytest.raises(ValueError):
        TokenFileSource(root, "train", opening_prob=-0.1)


def test_max_steps_never_extends_the_schedule(tmp_path, capsys):
    cfg = write_config(tmp_path, total_steps=6, eval_interval=3, warmup_steps=1, log_interval=3)
    assert run("--synthetic", "--out", tmp_path / "run", "--config", cfg, "--max-steps", 50) == 0
    out = capsys.readouterr().out
    assert "stopped at step 6 (finished)" in out
    assert load_checkpoint(str(tmp_path / "run" / "ckpt_last.pt"))["step"] == 6


# ------------------------------------------------------------------ warm start (--init-from)

def test_init_from_takes_the_weights_and_nothing_else(tmp_path, finished_run, capsys):
    src = load_checkpoint(os.path.join(finished_run, "ckpt_last.pt"))
    cfg = write_config(tmp_path, total_steps=20, eval_interval=10, warmup_steps=4, lr=0.001, min_lr=0.0001)
    out = tmp_path / "fine"
    capsys.readouterr()
    assert run("--synthetic", "--out", out, "--config", cfg, "--init-from",
               os.path.join(finished_run, "ckpt_last.pt"), "--max-steps", 0) == 0
    banner = capsys.readouterr().out
    assert "ckpt_last.pt (step 80 of that run" in banner and "new run" in banner

    # before the first update the run holds exactly the weights it was started from ...
    start = load_checkpoint(str(out / "ckpt_last.pt"))
    assert start["step"] == 0 and start["tokens_seen"] == 0
    for key in src["model"]:
        assert torch.equal(start["model"][key], src["model"][key]), key
    # ... and its first record is their loss on this run's validation set (the same excerpts as in the source run)
    records = read_jsonl(out / "metrics.jsonl")
    assert records[0]["event"] == "start" and records[0]["init_from"]["step"] == 80
    assert records[0]["init_from"]["best_val_loss"] == src["best_val_loss"]
    last_val = [r["val_loss"] for r in load_metrics(os.path.join(finished_run, "metrics.jsonl")) if "val_loss" in r][-1]
    assert records[1]["step"] == 0 and records[1]["val_loss"] == pytest.approx(last_val, abs=1e-6)
    assert records[1]["val_loss"] < 1.2                                  # far below an untrained model's 5.3
    assert read_json(out / "config.json")["init_from"].endswith("ckpt_last.pt")

    # the schedule and the optimizer are this run's own: step 1 uses the warmup of the new configuration
    assert run("--out", out, "--resume") == 0
    logs = load_metrics(str(out / "metrics.jsonl"))
    assert logs[-1]["step"] == 20
    first = next(r for r in logs if "lr" in r)
    assert first["lr"] <= 0.001 + 1e-12
    end = load_checkpoint(str(out / "ckpt_last.pt"))
    assert end["step"] == 20 and not torch.equal(end["model"]["tok_emb.weight"], src["model"]["tok_emb.weight"])
    assert end["best_val_loss"] <= records[1]["val_loss"]


def test_the_starting_weights_stay_the_best_if_training_does_not_improve_on_them(tmp_path, finished_run, capsys):
    src = load_checkpoint(os.path.join(finished_run, "ckpt_best.pt"))
    harmful = write_config(tmp_path, lr=1.0, min_lr=0.5, warmup_steps=1, total_steps=20, eval_interval=10)
    out = tmp_path / "worse"
    capsys.readouterr()
    assert run("--synthetic", "--out", out, "--config", harmful, "--init-from",
               os.path.join(finished_run, "ckpt_best.pt")) == 0
    shown = capsys.readouterr().out.splitlines()
    assert any(line.startswith("step      0/20 | val") and " * |" in line for line in shown)
    logs = [r for r in load_metrics(str(out / "metrics.jsonl")) if "val_loss" in r]
    assert logs[0]["step"] == 0 and logs[0]["is_best"] is True
    assert all(r["val_loss"] > logs[0]["val_loss"] and not r["is_best"] for r in logs[1:])   # it only got worse
    best = load_checkpoint(str(out / "ckpt_best.pt"))
    assert best["step"] == 0 and best["best_val_loss"] == logs[0]["val_loss"]
    for key in src["model"]:
        assert torch.equal(best["model"][key], src["model"][key]), key
    last = load_checkpoint(str(out / "ckpt_last.pt"))
    assert last["step"] == 20 and last["best_val_loss"] == logs[0]["val_loss"]
    # a run from scratch saves no best checkpoint before it has learned anything
    cold = tmp_path / "cold"
    assert run("--synthetic", "--out", cold, "--config", TINY, "--max-steps", 0) == 0
    assert not (cold / "ckpt_best.pt").exists() and "is_best" not in load_metrics(str(cold / "metrics.jsonl"))[0]


def test_resume_of_a_warm_started_run_is_exact(tmp_path, finished_run):
    # the starting weights are loaded once; a resumed run continues from its own checkpoint
    cfg = write_config(tmp_path, total_steps=30, eval_interval=10, warmup_steps=4)
    init = os.path.join(finished_run, "ckpt_best.pt")
    one, two = tmp_path / "one", tmp_path / "two"
    assert run("--synthetic", "--out", one, "--config", cfg, "--init-from", init) == 0
    assert run("--synthetic", "--out", two, "--config", cfg, "--init-from", init, "--max-steps", 13) == 0
    assert run("--out", two, "--resume") == 0
    same_state(load_checkpoint(str(one / "ckpt_last.pt")), load_checkpoint(str(two / "ckpt_last.pt")))
    assert curves(one) == curves(two)
    # not vacuous: without the starting weights the same configuration ends elsewhere
    cold = tmp_path / "cold"
    assert run("--synthetic", "--out", cold, "--config", cfg) == 0
    a, c = load_checkpoint(str(one / "ckpt_last.pt")), load_checkpoint(str(cold / "ckpt_last.pt"))
    assert not torch.equal(a["model"]["tok_emb.weight"], c["model"]["tok_emb.weight"])


def test_init_from_errors(tmp_path, finished_run, capsys):
    init = os.path.join(finished_run, "ckpt_last.pt")
    wide = write_config(tmp_path, "wide.json", d_model=32)
    assert run("--synthetic", "--out", tmp_path / "a", "--config", wide, "--init-from", init) == 2
    err = capsys.readouterr().err
    assert "d_model=64" in err and "32" in err and "would not fit" in err and not (tmp_path / "a").exists()
    assert run("--synthetic", "--out", tmp_path / "b", "--config", TINY, "--init-from", tmp_path / "nothing.pt") == 2
    assert "does not exist" in capsys.readouterr().err
    notckpt = tmp_path / "x.pt"
    torch.save({"hello": 1}, str(notckpt))
    assert run("--synthetic", "--out", tmp_path / "c", "--config", TINY, "--init-from", notckpt) == 2
    assert "is not a cpoint-ckpt-1 checkpoint" in capsys.readouterr().err
    assert run("--out", finished_run, "--resume", "--init-from", init) == 2
    assert "only starts a new run" in capsys.readouterr().err
    # dropout and the optimisation settings may differ from the source run
    other = write_config(tmp_path, "other.json", dropout=0.0, lr=0.0005, min_lr=0.0001, total_steps=4, eval_interval=2,
                         warmup_steps=1, log_interval=2)
    assert run("--synthetic", "--out", tmp_path / "d", "--config", other, "--init-from", init) == 0
