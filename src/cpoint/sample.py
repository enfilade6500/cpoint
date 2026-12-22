"""Sampling from a trained model under the token grammar (design section 7).

``generate`` extends a prefix one token at a time. At every step the grammar
mask of an incremental state object (``cpoint.tokens.State`` unless another
factory is given) is applied, then the optional ``mask_fn`` (for rule masks),
then temperature and nucleus sampling. The feature channels fed to the model
come from the same state object, so they match what training computed with
``cpoint.tokens.features``.

Command line, to write samples of a trained run to a file::

    python -m cpoint.sample --ckpt RUN/ckpt_best.pt --out RUN/samples.jsonl [--n 16]
           [--prefix 1 12] [--max-new N] [--temperature 1.0] [--top-p 0.95] [--seed 0] [--device auto]
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from cpoint.model import CpointModel, ModelConfig

BOS, EOS = 1, 2  # design 4.2


class GenerationError(RuntimeError):
    """Sampling cannot go on. ``ids`` holds the prefix and the tokens generated so far."""

    def __init__(self, message: str, ids: Sequence[int]) -> None:
        super().__init__(message)
        self.ids = list(ids)


def _default_state_factory() -> Any:
    from cpoint.tokens import State  # imported late so that this module works without cpoint.tokens
    return State()


def pick_token(logits: np.ndarray, allowed: np.ndarray, temperature: float, top_p: float,
               rng: np.random.Generator) -> int:
    """Sample one token id from ``logits`` restricted to ``allowed``.

    ``temperature == 0`` takes the most likely allowed token. ``top_p < 1``
    keeps the most likely tokens whose probabilities add up to at least
    ``top_p`` (always at least one) and renormalises.
    """
    z = np.where(allowed, logits.astype(np.float64), -np.inf)
    if temperature == 0:
        return int(np.argmax(z))
    z = (z - z.max()) / temperature
    p = np.exp(z)
    p /= p.sum()
    if top_p < 1.0:
        order = np.argsort(-p, kind="stable")
        before = np.cumsum(p[order]) - p[order]      # probability mass ranked above each token
        kept = order[before < top_p]
        nucleus = np.zeros_like(p)
        nucleus[kept] = p[kept]
        p = nucleus / nucleus.sum()
    cdf = np.cumsum(p)
    token = int(np.searchsorted(cdf, rng.random() * cdf[-1], side="right"))
    return min(token, int(np.flatnonzero(p)[-1]))    # guards the last bin against rounding


def generate(model: CpointModel, prefix_ids: Sequence[int], max_new: int, temperature: float = 1.0,
             top_p: float = 1.0, mask_fn: Optional[Callable[[Any, np.ndarray], Optional[np.ndarray]]] = None,
             state_factory: Optional[Callable[[], Any]] = None, seed: Optional[int] = None,
             use_cache: bool = True) -> List[int]:
    """Return ``prefix_ids`` followed by up to ``max_new`` sampled tokens.

    ``state_factory()`` must return an object with the interface of
    ``cpoint.tokens.State``: ``push(token)``, ``allowed() -> bool [vocab]``,
    ``features() -> (voice, beat, sub)`` of the token pushed last, and
    ``complete``. The prefix is pushed through it first, so it must be
    non-empty and grammatical (normally it starts with ``BOS``).

    ``mask_fn(state, logits)`` gets the state and a copy of the model's raw
    next-token logits (float array ``[vocab]``) and returns a bool array
    ``[vocab]`` of the tokens it allows, or ``None`` for no restriction. A
    token is sampled only if the grammar and ``mask_fn`` both allow it.

    Generation stops after ``EOS``, after ``max_new`` tokens, or when the
    sequence has grown to ``max_len + 1`` tokens. The model cannot read more
    than ``max_len`` positions, so in that last case the tokens so far are
    returned and a ``UserWarning`` says so; there is no sliding window yet.
    The result ends with ``EOS`` exactly when the piece was completed.

    Raises ``GenerationError`` if the masks leave no token to choose.
    ``seed`` makes the result reproducible. ``use_cache=False`` recomputes the
    whole sequence at every step (slow, same result; kept for checking).
    """
    if max_new < 0 or temperature < 0 or not 0.0 < top_p <= 1.0:
        raise ValueError("need max_new >= 0, temperature >= 0 and 0 < top_p <= 1")
    ids = [int(t) for t in prefix_ids]
    if not ids:
        raise ValueError("the prefix must hold at least one token (normally BOS)")
    max_len = model.cfg.max_len
    if len(ids) > max_len:
        raise ValueError(f"the prefix has {len(ids)} tokens, the model reads at most max_len={max_len}")

    state = (state_factory or _default_state_factory)()
    feats: List[Tuple[int, ...]] = []
    for token in ids:
        state.push(token)
        feats.append(tuple(int(f) for f in state.features()))

    rng = np.random.default_rng(seed)
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    cache = model.new_cache() if use_cache else None
    fed = 0  # positions already in the cache
    try:
        with torch.no_grad():
            for _ in range(max_new):
                if len(ids) > max_len:
                    warnings.warn(f"generation stopped: the sequence reached {len(ids)} tokens and the model "
                                  f"reads at most max_len={max_len}; the piece is unfinished")
                    break
                tokens = torch.tensor([ids[fed:]], dtype=torch.long, device=device)
                channels = torch.tensor([feats[fed:]], dtype=torch.long, device=device)
                logits = model(tokens, channels, cache)[0, -1].float().cpu().numpy()
                if use_cache:
                    fed = len(ids)

                allowed = np.asarray(state.allowed(), dtype=bool)
                if allowed.shape != logits.shape:
                    raise ValueError(f"state.allowed() has shape {allowed.shape}, the model has {logits.shape[0]} tokens")
                if not allowed.any():
                    raise GenerationError(f"the grammar allows no token after {len(ids)} tokens", ids)
                if mask_fn is not None:
                    extra = mask_fn(state, logits.copy())
                    if extra is not None:
                        extra = np.asarray(extra, dtype=bool)
                        if extra.shape != allowed.shape:
                            raise ValueError(f"mask_fn returned shape {extra.shape}, expected {allowed.shape}")
                        allowed &= extra
                        if not allowed.any():
                            raise GenerationError(
                                f"mask_fn leaves no token that the grammar allows after {len(ids)} tokens", ids)
                if not np.isfinite(logits[allowed]).all():
                    raise GenerationError(f"the model produced non-finite logits after {len(ids)} tokens", ids)

                token = pick_token(logits, allowed, temperature, top_p, rng)
                state.push(token)
                ids.append(token)
                feats.append(tuple(int(f) for f in state.features()))
                if token == EOS:
                    break
    finally:
        model.train(was_training)
    return ids


def load_model(ckpt_path: str, device: str = "cpu") -> Tuple[CpointModel, Dict[str, Any]]:
    """The model of a training checkpoint, in eval mode, and the checkpoint's other entries."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model = CpointModel(ModelConfig(**ckpt["model_config"]))
    model.load_state_dict(ckpt.pop("model"))
    ckpt.pop("optimizer", None)
    return model.to(device).eval(), ckpt


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m cpoint.sample", description="Write samples of a trained model.")
    ap.add_argument("--ckpt", required=True, help="a checkpoint written by cpoint.train")
    ap.add_argument("--out", required=True, help="output file, one JSON object per sample")
    ap.add_argument("--n", type=int, default=16, help="number of samples")
    ap.add_argument("--prefix", type=int, nargs="+", default=[BOS], help="token ids to start from (default: BOS)")
    ap.add_argument("--max-new", type=int, help="most tokens to add (default: up to the model's context)")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--seed", type=int, default=0, help="sample i uses seed + i")
    ap.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = ap.parse_args(argv)

    device = "cuda" if args.device != "cpu" and torch.cuda.is_available() else "cpu"
    if args.device == "cuda" and device != "cuda":
        print("error: --device cuda was requested but CUDA is not available", file=sys.stderr)
        return 2
    model, ckpt = load_model(args.ckpt, device)
    max_new = model.cfg.max_len if args.max_new is None else args.max_new
    print(f"model of step {ckpt['step']} on {device}; writing {args.n} samples to {args.out}", flush=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        for i in range(args.n):
            record: Dict[str, Any] = {
                "index": i, "seed": args.seed + i, "temperature": args.temperature, "top_p": args.top_p,
                "prefix": args.prefix, "ckpt_step": ckpt["step"],
            }
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", UserWarning)   # "max_len reached" is recorded as "ended"
                    ids = generate(model, args.prefix, max_new, args.temperature, args.top_p, seed=args.seed + i)
                new = len(ids) - len(args.prefix)
                record["ended"] = "eos" if ids[-1] == EOS and new > 0 else ("max_new" if new == max_new else "max_len")
            except GenerationError as exc:
                ids = exc.ids
                record["ended"] = "error"
                record["error"] = str(exc)
            record["ids"] = ids
            fh.write(json.dumps(record) + "\n")
            fh.flush()
            print(f"  sample {i}: {len(ids)} tokens, ended: {record['ended']}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
