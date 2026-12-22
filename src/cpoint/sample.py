"""Sampling from a trained model under the token grammar (design section 7).

``generate`` extends a prefix one token at a time. At every step the grammar
mask of an incremental state object (``cpoint.tokens.State`` unless another
factory is given) is applied, then the optional ``mask_fn`` (for rule masks),
then temperature and nucleus sampling. The feature channels fed to the model
come from the same state object, so they match what training computed with
``cpoint.tokens.features``.

Command line, to write samples of a trained run to a file::

    python -m cpoint.sample --ckpt RUN/ckpt_best.pt --out RUN/samples.jsonl [--n 16]
           [--prefix 1 12 | --prefix-file FILE] [--max-new N] [--temperature 1.0] [--top-p 0.95]
           [--seed 0] [--device auto] [--no-canonical] [--max-bars N] [--min-bars N]
           [--no-parallels]

``--prefix-file`` reads the prefix from a file of whitespace-separated token
ids (``scripts/make_prompt.py`` writes one from the first bars of a piece).
The masks of ``cpoint.masks`` are applied on top of the grammar: ``canonical``
unless ``--no-canonical`` is given, and ``max_bars`` for ``--max-bars`` and
``--min-bars``, which count the bars of the prefix too. Every output line
records these settings next to the ids.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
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


def read_prefix_file(path: str) -> List[int]:
    """The token ids of a prefix file: integers separated by whitespace."""
    with open(path, "r", encoding="utf-8") as fh:
        words = fh.read().split()
    try:
        ids = [int(w) for w in words]
    except ValueError:
        raise ValueError(f"{path}: a prefix file holds token ids separated by whitespace") from None
    if not ids:
        raise ValueError(f"{path}: the prefix file holds no token ids")
    return ids


def _is_cpoint_state(state: Any) -> bool:
    try:
        from cpoint.tokens import State
    except ImportError:
        return False
    return isinstance(state, State)


def _make_mask(canonical: bool, max_bars: Optional[int], min_bars: Optional[int],
               no_parallels: bool = False) -> Any:
    """The ``mask_fn`` of the command line: a fresh ``cpoint.masks`` mask, or None if nothing was asked for."""
    from cpoint import masks  # imported late, like cpoint.tokens above
    parts = []
    if canonical:
        parts.append(masks.canonical())
    if max_bars is not None or min_bars is not None:
        parts.append(masks.max_bars(max_bars, min_bars))
    if no_parallels:
        parts.append(masks.no_parallels())
    return masks.combine(*parts) if parts else None


def main(argv: Optional[Sequence[str]] = None) -> int:
    from cpoint.util import safe_console
    safe_console()
    ap = argparse.ArgumentParser(prog="python -m cpoint.sample", description="Write samples of a trained model.")
    ap.add_argument("--ckpt", required=True, help="a checkpoint written by cpoint.train")
    ap.add_argument("--out", required=True, help="output file, one JSON object per sample")
    ap.add_argument("--n", type=int, default=16, help="number of samples")
    ap.add_argument("--prefix", type=int, nargs="+", help="token ids to start from (default: BOS)")
    ap.add_argument("--prefix-file", help="file of whitespace-separated token ids to start from, as written by "
                                          "scripts/make_prompt.py (instead of --prefix)")
    ap.add_argument("--max-new", type=int, help="most tokens to add (default: up to the model's context)")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--seed", type=int, default=0, help="sample i uses seed + i")
    ap.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    ap.add_argument("--canonical", dest="canonical", action="store_true", default=None,
                    help="sample only what the encoder would write: no column without a change, no repeated "
                         "time signature, no FROM at 0, no TO at the nominal end (default)")
    ap.add_argument("--no-canonical", dest="canonical", action="store_false", help="apply the grammar only")
    ap.add_argument("--max-bars", type=int, help="the piece ends within this many bars, the prefix's bars included")
    ap.add_argument("--min-bars", type=int, help="the piece does not end before it has this many bars")
    ap.add_argument("--no-parallels", action="store_true",
                    help="forbid parallel perfect fifths, octaves and unisons between any two voices")
    args = ap.parse_args(argv)

    if args.prefix is not None and args.prefix_file is not None:
        ap.error("give --prefix or --prefix-file, not both")
    for name in ("max_bars", "min_bars"):
        if getattr(args, name) is not None and getattr(args, name) < 1:
            ap.error(f"--{name.replace('_', '-')} must be at least 1")
    if args.max_bars is not None and args.min_bars is not None and args.min_bars > args.max_bars:
        ap.error("--min-bars is more than --max-bars")
    if args.prefix_file is not None:
        try:
            prefix = read_prefix_file(args.prefix_file)
        except (OSError, ValueError) as exc:
            ap.error(str(exc))
    else:
        prefix = [BOS] if args.prefix is None else list(args.prefix)

    # The prefix must be grammatical; the masks need the grammar state of cpoint.tokens.
    state = _default_state_factory()
    try:
        for token in prefix:
            state.push(token)
    except ValueError as exc:
        print(f"error: the prefix is not a grammatical start: {exc}", file=sys.stderr)
        return 2
    if _is_cpoint_state(state):
        canonical = True if args.canonical is None else args.canonical
        prefix_bars = state.bar_index + 1
        if args.max_bars is not None and prefix_bars > args.max_bars:
            print(f"error: the prefix already has {prefix_bars} bars, --max-bars is {args.max_bars}", file=sys.stderr)
            return 2
    else:
        if args.canonical or args.max_bars is not None or args.min_bars is not None or args.no_parallels:
            print("error: --canonical, --max-bars, --min-bars and --no-parallels need the grammar of cpoint.tokens",
                  file=sys.stderr)
            return 2
        canonical = False

    from cpoint.train import TrainError, pick_device   # the same checks as training, including a test computation
    try:
        device = str(pick_device(args.device))
    except TrainError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    model, ckpt = load_model(args.ckpt, device)
    if len(prefix) > model.cfg.max_len:
        print(f"error: the prefix has {len(prefix)} tokens, the model reads at most {model.cfg.max_len}",
              file=sys.stderr)
        return 2
    max_new = model.cfg.max_len if args.max_new is None else args.max_new
    print(f"model of step {ckpt['step']} on {device}; writing {args.n} samples to {args.out}", flush=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        for i in range(args.n):
            record: Dict[str, Any] = {
                "index": i, "seed": args.seed + i, "temperature": args.temperature, "top_p": args.top_p,
                "prefix": prefix, "ckpt_step": ckpt["step"],
                "canonical": canonical, "max_bars": args.max_bars, "min_bars": args.min_bars,
                "no_parallels": args.no_parallels,
                "prefix_file": args.prefix_file,
            }
            mask = _make_mask(canonical, args.max_bars, args.min_bars, args.no_parallels)
            started = time.perf_counter()
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", UserWarning)   # "max_len reached" is recorded as "ended"
                    ids = generate(model, prefix, max_new, args.temperature, args.top_p, mask_fn=mask,
                                   seed=args.seed + i)
                new = len(ids) - len(prefix)
                record["ended"] = "eos" if ids[-1] == EOS and new > 0 else ("max_new" if new == max_new else "max_len")
            except GenerationError as exc:
                ids = exc.ids
                new = len(ids) - len(prefix)
                record["ended"] = "error"
                record["error"] = str(exc)
            seconds = time.perf_counter() - started
            if mask is not None:
                record["mask"] = str(mask)                 # how it was made, with the defaults spelled out
                record["mask_relaxed"] = mask.relaxed      # steps at which a mask had to give way; 0 is normal
            record["ids"] = ids
            fh.write(json.dumps(record) + "\n")
            fh.flush()
            speed = f", {1000 * seconds / new:.2f} ms per new token" if new > 0 else ""
            print(f"  sample {i}: {len(ids)} tokens, ended: {record['ended']}{speed}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
