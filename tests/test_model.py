import json
import math
import os
import warnings

import pytest

torch = pytest.importorskip("torch")   # these tests need PyTorch; see docs/training.md

from cpoint.model import PAD, CpointModel, ModelConfig, loss
from cpoint.train import load_config, model_config

torch.set_num_threads(1)  # tiny models: one thread is faster and steadier on shared cores

CONFIGS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs")


def tiny(**kw):
    args = dict(vocab_size=207, feature_sizes=(9, 25, 49), d_model=32, n_layers=2, n_heads=4, d_ff=64,
                dropout=0.0, max_len=24)
    args.update(kw)
    return ModelConfig(**args)


def batch(cfg, b, t, seed=0, first_token=1):
    g = torch.Generator().manual_seed(seed)
    tokens = torch.randint(first_token, cfg.vocab_size, (b, t), generator=g)
    feats = torch.stack([torch.randint(0, n, (b, t), generator=g) for n in cfg.feature_sizes], dim=-1)
    return tokens, feats


def expected_parameters(c):
    block = (3 * c.d_model * c.d_model + 3 * c.d_model          # qkv
             + c.d_model * c.d_model + c.d_model                # attention projection
             + 2 * c.d_model * c.d_ff + c.d_ff + c.d_model      # MLP
             + 4 * c.d_model)                                   # two LayerNorms
    embeddings = (c.vocab_size + sum(c.feature_sizes) + c.max_len) * c.d_model
    return c.n_layers * block + embeddings + 2 * c.d_model      # + final LayerNorm; the head is tied


def test_shapes_and_dtype():
    cfg = tiny()
    model = CpointModel(cfg)
    tokens, feats = batch(cfg, 3, 17)
    logits = model(tokens, feats)
    assert logits.shape == (3, 17, cfg.vocab_size)
    assert logits.dtype == torch.float32
    assert torch.isfinite(logits).all()
    assert model(tokens[:, :1], feats[:, :1]).shape == (3, 1, cfg.vocab_size)
    assert model(*batch(cfg, 1, cfg.max_len)).shape == (1, cfg.max_len, cfg.vocab_size)


def test_bad_inputs_are_rejected():
    cfg = tiny()
    model = CpointModel(cfg)
    tokens, feats = batch(cfg, 2, cfg.max_len + 1)
    with pytest.raises(ValueError, match="max_len"):
        model(tokens, feats)
    with pytest.raises(ValueError, match="feats"):
        model(tokens[:, :5], feats[:, :4])
    with pytest.raises(ValueError):
        ModelConfig(d_model=30, n_heads=4)


def test_causality_later_tokens_do_not_change_earlier_logits():
    cfg = tiny()
    model = CpointModel(cfg).eval()
    tokens, feats = batch(cfg, 2, 20)
    base = model(tokens, feats)
    for cut in (1, 7, 19):
        tokens2, feats2 = tokens.clone(), feats.clone()
        tokens2[:, cut:] = (tokens2[:, cut:] + 5) % cfg.vocab_size
        feats2[:, cut:, 0] = (feats2[:, cut:, 0] + 1) % cfg.feature_sizes[0]
        changed = model(tokens2, feats2)
        assert torch.equal(changed[:, :cut], base[:, :cut])
        assert not torch.allclose(changed[:, cut:], base[:, cut:])


def test_right_padding_does_not_change_real_positions():
    # the reason no padding mask is needed: a shorter sequence padded to the batch
    # width gives the same logits as on its own
    cfg = tiny()
    model = CpointModel(cfg).eval()
    tokens, feats = batch(cfg, 1, 9)
    padded_tokens = torch.cat([tokens, torch.full((1, 6), PAD)], dim=1)
    padded_feats = torch.cat([feats, torch.zeros(1, 6, 3, dtype=torch.long)], dim=1)
    alone = model(tokens, feats)
    padded = model(padded_tokens, padded_feats)
    assert torch.allclose(padded[:, :9], alone, atol=1e-6)


def test_every_feature_channel_and_the_position_matter():
    cfg = tiny()
    model = CpointModel(cfg).eval()
    tokens, feats = batch(cfg, 1, 6)
    base = model(tokens, feats)
    for channel in range(3):
        other = feats.clone()
        other[0, 2, channel] = (other[0, 2, channel] + 1) % cfg.feature_sizes[channel]
        out = model(tokens, other)
        assert torch.equal(out[0, :2], base[0, :2]) and not torch.allclose(out[0, 2], base[0, 2])
    same = torch.full((1, 4), 7)
    logits = model(same, torch.zeros(1, 4, 3, dtype=torch.long))
    assert not torch.allclose(logits[0, 0], logits[0, 1])  # same token, different position


def test_loss_ignores_pad():
    torch.manual_seed(0)
    logits = torch.randn(2, 5, 11)
    targets = torch.tensor([[3, 4, 5, PAD, PAD], [6, PAD, PAD, PAD, PAD]])
    real = targets != PAD
    by_hand = torch.nn.functional.cross_entropy(logits[real], targets[real], reduction="sum")
    assert torch.allclose(loss(logits, targets, reduction="sum"), by_hand)
    assert torch.allclose(loss(logits, targets), by_hand / 4)
    assert torch.allclose(CpointModel.loss(logits, targets), by_hand / 4)

    noisy = logits.clone()
    noisy[~real] += 100 * torch.randn_like(noisy[~real])   # logits at padded positions are irrelevant
    assert torch.equal(loss(noisy, targets), loss(logits, targets))

    all_pad = torch.zeros(2, 5, dtype=torch.long)
    assert loss(logits, all_pad).item() == 0.0              # no real target: 0, not NaN
    with pytest.raises(ValueError):
        loss(logits, targets, reduction="none")


def test_pad_targets_give_no_gradient():
    cfg = tiny()
    model = CpointModel(cfg)
    tokens, feats = batch(cfg, 2, 8)
    targets = tokens.clone()
    targets[:, 4:] = PAD
    logits = model(tokens, feats)
    logits.retain_grad()
    loss(logits, targets).backward()
    assert logits.grad[:, 4:].abs().max().item() == 0.0
    assert logits.grad[:, :4].abs().max().item() > 0.0


def test_head_is_tied_to_the_token_embedding():
    cfg = tiny()
    model = CpointModel(cfg).eval()
    assert not [n for n, _ in model.named_parameters() if "head" in n]
    assert sum(p.numel() for p in model.state_dict().values()) == model.num_parameters()
    tokens, feats = batch(cfg, 1, 5)
    tokens = tokens.clamp(max=199)               # so that token 200 is not among the inputs
    before = model(tokens, feats)
    with torch.no_grad():
        model.tok_emb.weight[200, 0] += 1.0     # (one component: LayerNorm output sums to zero)
    after = model(tokens, feats)
    changed = (after - before).abs().amax(dim=(0, 1)) > 1e-6
    assert changed[200] and int(changed.sum()) == 1   # only that token's output logit moved
    # and the head trains the embedding: a token that is never an input still gets a gradient
    loss(after, tokens).backward()
    assert model.tok_emb.weight.grad[200].abs().sum().item() > 0


def test_causality_by_gradient():
    # exact form of the test above: the logits at position t have zero gradient
    # with respect to the embeddings of every later position
    cfg = tiny(dropout=0.1)
    model = CpointModel(cfg).eval()
    tokens, feats = batch(cfg, 1, 12)
    grabbed = []

    def grab(module, args, out):     # the summed embeddings, before the first block
        out.retain_grad()
        grabbed.append(out)

    hook = model.drop.register_forward_hook(grab)
    for t in (0, 5, 11):
        grabbed.clear()
        model(tokens, feats)[0, t].sum().backward()
        grad = grabbed[0].grad[0].abs().sum(dim=-1)
        assert (grad[:t + 1] > 0).all() and (grad[t + 1:] == 0).all()
    hook.remove()


def test_initialisation_is_gpt2_style():
    torch.manual_seed(0)
    cfg = tiny(d_model=128, n_layers=4, d_ff=512, max_len=64)
    model = CpointModel(cfg)
    assert abs(model.tok_emb.weight.std().item() - 0.02) < 0.002
    assert abs(model.pos_emb.weight.std().item() - 0.02) < 0.002
    block = model.blocks[0]
    assert abs(block.attn.qkv.weight.std().item() - 0.02) < 0.002
    assert abs(block.mlp.fc.weight.std().item() - 0.02) < 0.002
    scaled = 0.02 / math.sqrt(2 * cfg.n_layers)
    assert abs(block.attn.proj.weight.std().item() - scaled) < 0.001
    assert abs(block.mlp.proj.weight.std().item() - scaled) < 0.001
    for name, p in model.named_parameters():
        if name.endswith(".bias"):
            assert p.abs().max().item() == 0.0, name
    assert torch.equal(block.ln1.weight, torch.ones(cfg.d_model))
    # so an untrained model is close to uniform over the vocabulary
    tokens, feats = batch(cfg, 4, 32)
    targets, _ = batch(cfg, 4, 32, seed=1)
    start = loss(model(tokens, feats), targets).item()
    assert abs(start - math.log(cfg.vocab_size)) < 0.1


def test_num_parameters_matches_the_formula():
    for cfg in (tiny(), tiny(d_model=48, n_layers=3, n_heads=2, d_ff=100, max_len=10)):
        assert CpointModel(cfg).num_parameters() == expected_parameters(cfg)


@pytest.mark.parametrize("name,context,low,high", [
    ("tiny", 48, 50_000, 150_000),
    ("small", 1024, 4_500_000, 5_500_000),      # "about 5M"
    ("base", 2048, 20_000_000, 30_000_000),
])
def test_parameter_counts_of_the_configs(name, context, low, high):
    cfg = load_config(os.path.join(CONFIGS, name + ".json"))
    mcfg = model_config(cfg)
    assert mcfg.max_len == cfg["context"] == context
    assert (mcfg.vocab_size, mcfg.feature_sizes) == (207, (9, 25, 49))
    n = expected_parameters(mcfg)
    assert low <= n <= high
    if name != "base":   # building the 26M model takes a second; the formula is checked above
        assert CpointModel(mcfg).num_parameters() == n
    exact = {"tiny": 88_704, "small": 5_075_456, "base": 26_417_152}
    assert n == exact[name]


def test_dropout_only_in_training_mode():
    cfg = tiny(dropout=0.5)
    model = CpointModel(cfg)
    tokens, feats = batch(cfg, 2, 10)
    model.eval()
    assert torch.equal(model(tokens, feats), model(tokens, feats))
    model.train()
    assert not torch.equal(model(tokens, feats), model(tokens, feats))


def test_cache_matches_uncached_token_by_token():
    cfg = tiny()
    model = CpointModel(cfg).eval()
    tokens, feats = batch(cfg, 2, cfg.max_len)
    with torch.no_grad():
        full = model(tokens, feats)
        cache = model.new_cache()
        assert cache.length == 0
        steps = [model(tokens[:, t:t + 1], feats[:, t:t + 1], cache) for t in range(cfg.max_len)]
    assert cache.length == cfg.max_len
    assert torch.allclose(torch.cat(steps, dim=1), full, atol=1e-5)


@pytest.mark.parametrize("chunks", [(5, 1, 1, 1), (1, 6, 3), (4, 4), (10,), (3, 1, 6)])
def test_cache_matches_uncached_in_chunks(chunks):
    cfg = tiny()
    model = CpointModel(cfg).double().eval()     # double precision: agreement to rounding, not to 1e-5
    tokens, feats = batch(cfg, 2, sum(chunks))
    with torch.no_grad():
        full = model(tokens, feats)
        cache, parts, start = model.new_cache(), [], 0
        for n in chunks:
            parts.append(model(tokens[:, start:start + n], feats[:, start:start + n], cache))
            start += n
    assert torch.allclose(torch.cat(parts, dim=1), full, atol=1e-12)


def test_cache_limits():
    cfg = tiny(max_len=6)
    model = CpointModel(cfg)
    tokens, feats = batch(cfg, 1, 7)
    with pytest.raises(RuntimeError, match="eval"):
        model(tokens[:, :2], feats[:, :2], model.new_cache())      # still in training mode
    model.eval()
    cache = model.new_cache()
    with torch.no_grad():
        model(tokens[:, :6], feats[:, :6], cache)
        with pytest.raises(ValueError, match="max_len"):
            model(tokens[:, 6:], feats[:, 6:], cache)


def test_backward_runs_without_warnings():
    cfg = tiny(dropout=0.1)
    model = CpointModel(cfg)
    tokens, feats = batch(cfg, 2, 12)
    with warnings.catch_warnings():
        warnings.simplefilter("error")           # a deprecated call would fail here
        value = loss(model(tokens, feats), tokens)
        value.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_config_round_trips_through_json():
    cfg = tiny()
    again = ModelConfig(**json.loads(json.dumps(cfg.to_dict())))
    assert again == cfg and isinstance(again.feature_sizes, tuple)
