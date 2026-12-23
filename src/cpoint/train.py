"""Training loop.

    python -m cpoint.train --data DATA --out RUN [--config cfg.json] [--resume] [--init-from CKPT]
                           [--device auto|cpu|cuda] [--max-steps N] [--max-hours H] [--synthetic]

Files written to RUN:

    config.json     the resolved configuration
    metrics.jsonl   one JSON object per line: a "start" record per launch, a "log"
                    record per log interval and per evaluation, a "stop" record per exit
    ckpt_last.pt    newest state: on a timer, at each evaluation, at exit and on SIGINT/SIGTERM
    ckpt_best.pt    state at the lowest validation loss so far

One *step* is one optimizer update. ``total_steps`` in the configuration is the
planned length of the run: the cosine schedule ends there and so does training.
``--max-steps`` and ``--max-hours`` only say when this launch should stop; they
never change the schedule, so a stopped run continued with ``--resume`` follows
exactly the trajectory of an uninterrupted one. On a CPU the weights are
bit-identical (tested); on a GPU the same state is restored, but CUDA kernels
do not promise bit-identical results.

The learning rate is a pure function of the step and the configuration
(``lr_at``), so the "schedule state" in a checkpoint is the step itself.

``--init-from CKPT`` starts a *new* run from the weights of a checkpoint of
another run (pretrain on a large dataset, then fine-tune on a small one). Only
the weights are taken: the optimizer, the step count, the schedule and the
best validation loss start fresh, from this run's configuration and data. The
model settings (``MODEL_KEYS``) must equal those of the checkpoint. The first
record, at step 0, is then the loss of the starting weights on this run's
validation set, and those weights are saved as ``ckpt_best.pt`` right away:
if training never improves on them, they stay the best. ``--resume`` never
looks at ``--init-from`` again: it continues from the run's own checkpoint.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import random
import signal
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from cpoint.util import replace_file, safe_console
from cpoint.data import PAD, Source, SyntheticSource, TokenFileSource, collate, fingerprint
from cpoint.model import CpointModel, ModelConfig, loss as loss_fn

CKPT_FORMAT = "cpoint-ckpt-1"

DEFAULTS: Dict[str, Any] = {
    # model
    "vocab_size": 207,
    "feature_sizes": [9, 25, 49],
    "d_model": 256,
    "n_layers": 6,
    "n_heads": 4,
    "d_ff": 1024,
    "dropout": 0.1,
    "context": 1024,          # input positions per sequence; sequences of context + 1 tokens are sampled
    # optimisation
    "batch_size": 16,         # sequences per forward/backward pass
    "grad_accum": 1,          # passes per optimizer update
    "lr": 3e-4,
    "min_lr": 3e-5,           # where the cosine ends
    "warmup_steps": 500,
    "total_steps": 10000,
    "weight_decay": 0.1,
    "beta1": 0.9,
    "beta2": 0.95,
    "grad_clip": 1.0,
    # bookkeeping
    "log_interval": 50,
    "eval_interval": 250,
    "eval_batches": 8,        # the fixed validation set has eval_batches * batch_size excerpts
    "ckpt_minutes": 10,
    "seed": 0,
    "eval_seed": 1234,        # chooses the validation excerpts; independent of "seed"
    # data
    "data": None,             # dataset directory (or pass --data)
    "synthetic": False,
    "whole_piece_prob": 0.5,  # see cpoint.data.TokenFileSource
    "opening_prob": 0.2,      # see cpoint.data.TokenFileSource
    # warm start
    "init_from": None,        # checkpoint whose weights a new run starts from (or pass --init-from)
}

# Changing one of these makes existing checkpoints of a run unusable.
MODEL_KEYS = ("vocab_size", "feature_sizes", "d_model", "n_layers", "n_heads", "d_ff", "context")


class TrainError(Exception):
    """A problem the user can fix; ``main`` prints it without a traceback."""


# ---------------------------------------------------------------- configuration

def load_config(path: Optional[str], overrides: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Defaults, then the JSON file, then ``overrides`` (entries that are None are skipped)."""
    cfg = dict(DEFAULTS)
    if path is not None:
        try:
            with open(path, encoding="utf-8") as fh:
                loaded = json.load(fh)
        except (OSError, ValueError) as exc:
            raise TrainError(f"cannot read config {path}: {exc}")
        if not isinstance(loaded, dict):
            raise TrainError(f"config {path} must be a JSON object")
        unknown = sorted(set(loaded) - set(DEFAULTS))
        if unknown:
            raise TrainError(f"config {path} has unknown keys {unknown}; known keys: {sorted(DEFAULTS)}")
        cfg.update(loaded)
    for key, value in (overrides or {}).items():
        if value is not None:
            cfg[key] = value
    cfg["feature_sizes"] = [int(n) for n in cfg["feature_sizes"]]
    for key in ("batch_size", "grad_accum", "total_steps", "log_interval", "eval_interval", "eval_batches", "context"):
        if int(cfg[key]) < 1:
            raise TrainError(f"config: {key} must be at least 1")
    if cfg["warmup_steps"] < 0 or cfg["lr"] <= 0 or cfg["min_lr"] < 0 or cfg["grad_clip"] <= 0:
        raise TrainError("config: warmup_steps and min_lr must not be negative; lr and grad_clip must be positive")
    return cfg


def model_config(cfg: Dict[str, Any]) -> ModelConfig:
    return ModelConfig(
        vocab_size=cfg["vocab_size"], feature_sizes=tuple(cfg["feature_sizes"]), d_model=cfg["d_model"],
        n_layers=cfg["n_layers"], n_heads=cfg["n_heads"], d_ff=cfg["d_ff"], dropout=cfg["dropout"],
        max_len=cfg["context"],
    )


def lr_at(step: int, cfg: Dict[str, Any]) -> float:
    """Learning rate of update number ``step + 1``: linear warmup, then a cosine down to ``min_lr``."""
    warmup, total = cfg["warmup_steps"], cfg["total_steps"]
    if step < warmup:
        return cfg["lr"] * (step + 1) / warmup
    if step >= total:
        return cfg["min_lr"]
    progress = (step - warmup) / max(1, total - warmup)
    return cfg["min_lr"] + 0.5 * (cfg["lr"] - cfg["min_lr"]) * (1.0 + math.cos(math.pi * progress))


def make_optimizer(model: CpointModel, cfg: Dict[str, Any]) -> torch.optim.Optimizer:
    """AdamW; weight decay on the matrices of linear layers only (no biases, LayerNorm or embeddings)."""
    decay = [m.weight for m in model.modules() if isinstance(m, torch.nn.Linear)]
    decay_ids = {id(p) for p in decay}
    no_decay = [p for p in model.parameters() if id(p) not in decay_ids]
    groups = [
        {"params": decay, "weight_decay": cfg["weight_decay"]},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=cfg["lr"], betas=(cfg["beta1"], cfg["beta2"]))


# ---------------------------------------------------------------- device and data

def pick_device(name: str) -> torch.device:
    if name == "cpu":
        return torch.device("cpu")
    if not torch.cuda.is_available():
        if name == "auto":
            return torch.device("cpu")
        raise TrainError(
            "--device cuda was requested but torch.cuda.is_available() is False "
            f"(torch {torch.__version__}, built for CUDA {torch.version.cuda}). "
            "Check the NVIDIA driver and that a CUDA build of torch is installed (docs/training.md), "
            "or use --device cpu."
        )
    device = torch.device("cuda")
    try:  # a GPU can be visible and still unusable, e.g. a torch build without kernels for it
        x = torch.randn(64, 64, device=device)
        (x @ x).sum().item()
    except RuntimeError as exc:
        raise TrainError(
            f"CUDA is available but a test computation on {torch.cuda.get_device_name(0)} failed: {exc}\n"
            "This torch build probably does not support this GPU; see docs/training.md for the build to install."
        )
    return device


def device_name(device: torch.device) -> str:
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(0)
        return f"cuda: {props.name}, {props.total_memory // 2**20} MiB, CUDA {torch.version.cuda}"
    return f"cpu: {platform.machine()}, {torch.get_num_threads()} threads"


def make_sources(cfg: Dict[str, Any]) -> Tuple[Source, Source]:
    """(training source, validation source)."""
    if cfg["synthetic"]:
        source = SyntheticSource(cfg["vocab_size"], cfg["feature_sizes"])
        return source, source
    if not cfg["data"]:
        raise TrainError("no data: pass --data DIR (a dataset directory) or --synthetic")
    try:
        sources = [TokenFileSource(cfg["data"], split, cfg["whole_piece_prob"], opening_prob=cfg["opening_prob"]) for split in ("train", "val")]
    except (OSError, ValueError) as exc:
        raise TrainError(f"cannot use dataset {cfg['data']}: {exc}")
    for source in sources:
        if source.vocab_size != cfg["vocab_size"] or list(source.feature_sizes) != cfg["feature_sizes"]:
            raise TrainError(
                f"dataset {cfg['data']} has vocab_size={source.vocab_size}, feature_sizes={list(source.feature_sizes)}"
                f" but the config says {cfg['vocab_size']}, {cfg['feature_sizes']}"
            )
        if source.n_tokens == 0:
            raise TrainError(f"dataset {cfg['data']}: the {source.split} split is empty")
    return sources[0], sources[1]


def to_tensors(batch: Sequence[np.ndarray], device: torch.device) -> List[torch.Tensor]:
    return [torch.from_numpy(a).to(device) for a in batch]


@torch.no_grad()
def evaluate(model: CpointModel, batches: Sequence[Sequence[np.ndarray]], device: torch.device) -> float:
    """Mean loss per real token over the fixed validation batches."""
    was_training = model.training
    model.eval()
    total, count = 0.0, 0
    for batch in batches:
        inputs, feats, targets = to_tensors(batch, device)
        total += loss_fn(model(inputs, feats), targets, reduction="sum").item()
        count += int((targets != PAD).sum().item())
    model.train(was_training)
    return total / max(count, 1)


# ---------------------------------------------------------------- checkpoints

def capture_rng(data_rng: np.random.Generator, device: torch.device) -> Dict[str, Any]:
    """All random-number state, as strings and tensors so that ``weights_only`` loading accepts it."""
    name, keys, pos, has_gauss, cached = np.random.get_state()
    return {
        "python": json.dumps(random.getstate()),
        "numpy": json.dumps([name, keys.tolist(), int(pos), int(has_gauss), float(cached)]),
        "data": json.dumps(data_rng.bit_generator.state),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
    }


def restore_rng(state: Dict[str, Any], data_rng: np.random.Generator, device: torch.device) -> None:
    version, internal, gauss = json.loads(state["python"])
    random.setstate((version, tuple(internal), gauss))
    name, keys, pos, has_gauss, cached = json.loads(state["numpy"])
    np.random.set_state((name, np.array(keys, dtype=np.uint32), pos, has_gauss, cached))
    data_rng.bit_generator.state = json.loads(state["data"])
    torch.set_rng_state(state["torch"])
    if device.type == "cuda":
        if state["cuda"] is not None and len(state["cuda"]) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all(state["cuda"])
        else:
            print("note: the checkpoint has no matching CUDA random state; dropout will not repeat exactly")


def save_checkpoint(path: str, payload: Dict[str, Any]) -> None:
    """Write to a temporary file and rename, so a crash never leaves a half-written checkpoint."""
    tmp = path + ".tmp"
    with open(tmp, "wb") as fh:
        torch.save(payload, fh)
        fh.flush()
        os.fsync(fh.fileno())
    replace_file(tmp, path)


def load_checkpoint(path: str) -> Dict[str, Any]:
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(ckpt, dict) or ckpt.get("format") != CKPT_FORMAT:
        raise TrainError(f"{path} is not a {CKPT_FORMAT} checkpoint")
    return ckpt


# ---------------------------------------------------------------- metrics

def append_record(path: str, record: Dict[str, Any]) -> None:
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")


def load_metrics(path: str) -> List[Dict[str, Any]]:
    """The "log" records of a run, one per step, in order.

    The file is append-only. If a run was killed without a clean stop and then
    resumed from an older checkpoint, records of the lost steps are still in
    it; they are dropped here (a "start" record at step S voids every earlier
    record of a later step, and a fresh start voids everything before it).
    """
    records: List[Dict[str, Any]] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except ValueError:
                continue  # a line cut short by a crash
            if rec.get("event") == "start":
                records = [r for r in records if rec.get("resumed") and r["step"] <= rec["step"]]
            elif rec.get("event") == "log":
                records.append(rec)
    return records


def format_duration(seconds: float) -> str:
    s = int(seconds)
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}"


# ---------------------------------------------------------------- the loop

class StopFlag:
    """Signal handler: the first signal asks the loop to stop after the current step,
    a second one interrupts at once (checkpoints are written atomically, so that is safe)."""

    def __init__(self) -> None:
        self.reason: Optional[str] = None

    def __call__(self, signum: int, frame: Any) -> None:
        if self.reason is not None:
            raise KeyboardInterrupt
        self.reason = signal.Signals(signum).name
        print(f"\n{self.reason} received: finishing this step, then saving a checkpoint", flush=True)


def train(out_dir: str, config_path: Optional[str] = None, resume: bool = False, device_arg: str = "auto",
          max_steps: Optional[int] = None, max_hours: Optional[float] = None,
          data: Optional[str] = None, synthetic: Optional[bool] = None,
          init_from: Optional[str] = None) -> Dict[str, Any]:
    """Run or continue the run in ``out_dir``; returns a short summary."""
    last_path = os.path.join(out_dir, "ckpt_last.pt")
    best_path = os.path.join(out_dir, "ckpt_best.pt")
    config_out = os.path.join(out_dir, "config.json")
    metrics_path = os.path.join(out_dir, "metrics.jsonl")
    overrides = {"data": data, "synthetic": synthetic, "init_from": init_from}

    ckpt = init = None
    if resume:
        if config_path is not None:
            raise TrainError("--resume continues with RUN/config.json; do not pass --config as well")
        if init_from is not None:
            raise TrainError("--resume continues the run from its own checkpoint; --init-from only starts a new run")
        if not os.path.isfile(last_path):
            raise TrainError(f"--resume: {last_path} does not exist")
        ckpt = load_checkpoint(last_path)
        if os.path.isfile(config_out):   # the file may have been edited, e.g. to extend total_steps
            cfg = load_config(config_out, overrides)
        else:
            cfg = load_config(None, {**ckpt["config"], **{k: v for k, v in overrides.items() if v is not None}})
        for key in sorted(cfg):
            if cfg[key] != ckpt["config"].get(key):
                if key in MODEL_KEYS:
                    raise TrainError(f"{config_out}: {key}={cfg[key]!r} but the checkpoint was trained with "
                                     f"{ckpt['config'].get(key)!r}; the model would not fit")
                print(f"note: {key} changed since the checkpoint: {ckpt['config'].get(key)!r} -> {cfg[key]!r}")
    else:
        if os.path.exists(last_path):
            raise TrainError(f"{out_dir} already holds a run; continue it with --resume or choose another --out")
        cfg = load_config(config_path, overrides)
        if cfg["init_from"]:
            if not os.path.isfile(cfg["init_from"]):
                raise TrainError(f"--init-from: {cfg['init_from']} does not exist")
            init = load_checkpoint(cfg["init_from"])
            for key in MODEL_KEYS:
                if cfg[key] != init["config"].get(key):
                    raise TrainError(
                        f"--init-from {cfg['init_from']}: that model was trained with {key}={init['config'].get(key)!r} "
                        f"but this run's configuration says {cfg[key]!r}; the weights would not fit. "
                        f"Use a configuration with the same model settings ({', '.join(MODEL_KEYS)}).")

    device = pick_device(device_arg)
    train_source, val_source = make_sources(cfg)
    context, batch_size, accum = cfg["context"], cfg["batch_size"], cfg["grad_accum"]

    # The validation set: the same excerpts at every evaluation and in every run of this configuration.
    try:
        eval_samples = val_source.eval_set(context + 1, cfg["eval_batches"] * batch_size, cfg["eval_seed"])
    except ImportError as exc:
        raise TrainError(f"reading a dataset needs cpoint.tokens, which failed to import: {exc}")
    eval_batches = [collate(eval_samples[i:i + batch_size], PAD, cfg["vocab_size"], cfg["feature_sizes"])
                    for i in range(0, len(eval_samples), batch_size)]
    eval_tokens = sum(len(ids) - 1 for ids, _ in eval_samples)

    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    data_rng = np.random.default_rng(cfg["seed"])  # the only generator the training data uses

    mcfg = model_config(cfg)
    model = CpointModel(mcfg).to(device)
    optimizer = make_optimizer(model, cfg)

    step, best_val, elapsed_before, tokens_seen = 0, float("inf"), 0.0, 0
    window = {"loss_sum": 0.0, "steps": 0, "tokens": 0}   # since the last "log" record
    if ckpt is not None:
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        step, best_val = ckpt["step"], ckpt["best_val_loss"]
        elapsed_before, tokens_seen, window = ckpt["elapsed_sec"], ckpt["tokens_seen"], dict(ckpt["window"])
        restore_rng(ckpt["rng"], data_rng, device)
    init_note = None
    if init is not None:
        model.load_state_dict(init["model"])
        init_note = {"path": cfg["init_from"], "step": init["step"], "best_val_loss": init["best_val_loss"]}
    del ckpt, init

    os.makedirs(out_dir, exist_ok=True)
    with open(config_out, "w", encoding="utf-8") as fh:
        json.dump(cfg, fh, indent=2)
        fh.write("\n")

    # --max-steps can stop a run early; it never extends the schedule past total_steps
    stop_step = cfg["total_steps"] if max_steps is None else min(int(max_steps), cfg["total_steps"])
    start_record = {
        "event": "start", "step": step, "resumed": bool(resume), "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "torch": str(torch.__version__), "python": platform.python_version(), "numpy": np.__version__,
        "device": device_name(device), "parameters": model.num_parameters(),
        "train_data": train_source.describe(), "val_data": val_source.describe(),
        "eval_excerpts": len(eval_samples), "eval_tokens": eval_tokens, "eval_fingerprint": fingerprint(eval_samples),
        "max_steps": max_steps, "max_hours": max_hours, "config": cfg,
    }
    if init_note is not None:
        start_record["init_from"] = init_note
    append_record(metrics_path, start_record)
    print("cpoint.train")
    for key in ("torch", "python", "numpy", "device"):
        print(f"  {key:10} {start_record[key]}")
    print(f"  {'model':10} {model.num_parameters():,} parameters")
    print(f"  {'train data':10} {start_record['train_data']}")
    print(f"  {'val data':10} {start_record['val_data']}")
    print(f"  {'eval set':10} {len(eval_samples)} excerpts, {eval_tokens:,} tokens, fingerprint "
          f"{start_record['eval_fingerprint']}")
    if init_note is not None:
        print(f"  {'weights':10} from {init_note['path']} (step {init_note['step']} of that run, "
              f"best validation loss there {init_note['best_val_loss']:.4f})")
    print(f"  {'run':10} {out_dir}: " + (f"resuming at step {step}" if resume else "new run")
          + f", stopping at step {stop_step} of {cfg['total_steps']}"
          + (f" or after {max_hours} h" if max_hours is not None else ""))
    print(f"  {'config':10} {json.dumps(cfg)}", flush=True)

    session_start = time.monotonic()

    def elapsed() -> float:
        return elapsed_before + time.monotonic() - session_start

    def checkpoint(path: str) -> None:
        save_checkpoint(path, {
            "format": CKPT_FORMAT, "step": step, "best_val_loss": best_val, "config": cfg,
            "model_config": mcfg.to_dict(), "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "rng": capture_rng(data_rng, device), "elapsed_sec": elapsed(), "tokens_seen": tokens_seen,
            "window": window,
            "torch_version": str(torch.__version__),   # str(): weights_only loading rejects TorchVersion
        })

    def log(record: Dict[str, Any]) -> None:
        append_record(metrics_path, record)
        parts = [f"step {record['step']:>6}/{cfg['total_steps']}"]
        if "train_loss" in record:
            parts.append(f"loss {record['train_loss']:.4f}")
        if "val_loss" in record:
            parts.append(f"val {record['val_loss']:.4f}" + (" *" if record.get("is_best") else ""))
        if "lr" in record:
            parts.append(f"lr {record['lr']:.2e}")
        if "tokens_per_sec" in record:
            parts.append(f"{record['tokens_per_sec']:,.0f} tok/s")
        if "gpu_mem_mb" in record:
            parts.append(f"gpu {record['gpu_mem_mb']:,.0f} MiB")
        parts.append(format_duration(record["elapsed_sec"]))
        print(" | ".join(parts), flush=True)

    flag = StopFlag()
    old_handlers = {}
    if threading.current_thread() is threading.main_thread():
        for sig in (signal.SIGINT, signal.SIGTERM):
            old_handlers[sig] = signal.signal(sig, flag)

    try:
        if step == 0 and not resume:   # an untrained model: about ln(vocab_size); with --init-from: the starting weights
            best_val = evaluate(model, eval_batches, device)
            record = {"event": "log", "step": 0, "val_loss": best_val, "best_val_loss": best_val,
                      "elapsed_sec": round(elapsed(), 3)}
            if init_note is not None:      # the starting weights are the best so far, and may stay the best
                record["is_best"] = True
                checkpoint(best_path)
            log(record)

        model.train()
        last_save = time.monotonic()
        window_time = 0.0                       # training time since the last "log" record, this launch only
        session_time, session_tokens = 0.0, 0   # the same for the whole launch
        while True:
            if step >= stop_step:
                stop_reason = "finished" if step >= cfg["total_steps"] else "max_steps"
                break
            if flag.reason is not None:
                stop_reason = flag.reason
                break
            if max_hours is not None and time.monotonic() - session_start >= max_hours * 3600:
                stop_reason = "max_hours"
                break

            t0 = time.perf_counter()
            lr = lr_at(step, cfg)
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            step_loss, step_tokens = 0.0, 0
            for _ in range(accum):
                samples = [train_source.sample(data_rng, context + 1) for _ in range(batch_size)]
                inputs, feats, targets = to_tensors(
                    collate(samples, PAD, cfg["vocab_size"], cfg["feature_sizes"]), device)
                batch_loss = loss_fn(model(inputs, feats), targets)
                (batch_loss / accum).backward()
                step_loss += batch_loss.item() / accum
                step_tokens += int((targets != PAD).sum().item())
            if not math.isfinite(step_loss):
                append_record(metrics_path, {"event": "stop", "step": step, "reason": "non-finite loss",
                                             "elapsed_sec": round(elapsed(), 3), "best_val_loss": best_val})
                raise TrainError(f"the loss became {step_loss} at step {step + 1}; nothing was saved after "
                                 f"step {step}, and {last_path} (if present) holds the last good state")
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"]).item()
            optimizer.step()
            step += 1
            tokens_seen += step_tokens
            window["loss_sum"] += step_loss
            window["steps"] += 1
            window["tokens"] += step_tokens
            step_time = time.perf_counter() - t0
            window_time += step_time
            session_time += step_time
            session_tokens += step_tokens

            do_eval = step % cfg["eval_interval"] == 0 or step == cfg["total_steps"]
            is_best = False
            if do_eval or step % cfg["log_interval"] == 0:
                record = {
                    "event": "log", "step": step, "train_loss": window["loss_sum"] / window["steps"],
                    "lr": lr, "grad_norm": grad_norm,
                    "tokens_per_sec": window["tokens"] / max(window_time, 1e-9),
                    "tokens_seen": tokens_seen, "elapsed_sec": round(elapsed(), 3),
                }
                if device.type == "cuda":
                    record["gpu_mem_mb"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
                    record["gpu_reserved_mb"] = round(torch.cuda.max_memory_reserved() / 2**20, 1)
                if do_eval:
                    val = evaluate(model, eval_batches, device)
                    is_best = val < best_val
                    best_val = min(best_val, val)
                    record.update(val_loss=val, best_val_loss=best_val, is_best=is_best)
                log(record)
                window = {"loss_sum": 0.0, "steps": 0, "tokens": 0}
                window_time = 0.0
            if do_eval or time.monotonic() - last_save >= cfg["ckpt_minutes"] * 60:
                checkpoint(last_path)
                if is_best:
                    checkpoint(best_path)
                last_save = time.monotonic()

        checkpoint(last_path)
        stop_record = {"event": "stop", "step": step, "reason": stop_reason, "elapsed_sec": round(elapsed(), 3),
                       "best_val_loss": best_val, "tokens_per_sec": session_tokens / max(session_time, 1e-9)}
        if device.type == "cuda":
            stop_record["gpu_mem_mb"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
            stop_record["gpu_reserved_mb"] = round(torch.cuda.max_memory_reserved() / 2**20, 1)
        append_record(metrics_path, stop_record)
    finally:
        for sig, handler in old_handlers.items():
            signal.signal(sig, handler)

    print(f"stopped at step {step} ({stop_reason}); checkpoint saved to {last_path}; "
          f"{stop_record['tokens_per_sec']:,.0f} tokens/s in this launch", flush=True)
    if stop_reason != "finished":
        print(f"continue with: python -m cpoint.train --out {out_dir} --resume", flush=True)
    return {"step": step, "stop_reason": stop_reason, "best_val_loss": best_val}


def main(argv: Optional[Sequence[str]] = None) -> int:
    safe_console()
    ap = argparse.ArgumentParser(prog="python -m cpoint.train", description="Train a cpoint model.")
    ap.add_argument("--data", help="dataset directory (meta.json, train.npz, val.npz)")
    ap.add_argument("--out", required=True, help="run directory")
    ap.add_argument("--config", help="JSON file with settings; anything missing takes its default")
    ap.add_argument("--resume", action="store_true", help="continue the run in --out from ckpt_last.pt")
    ap.add_argument("--init-from", metavar="CKPT",
                    help="start a new run from the weights of this checkpoint of another run (fine-tuning)")
    ap.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    ap.add_argument("--max-steps", type=int, help="stop when this many steps are done (the schedule is unchanged)")
    ap.add_argument("--max-hours", type=float, help="stop after this many hours (the schedule is unchanged)")
    ap.add_argument("--synthetic", action="store_true", default=None, help="train on generated data, no --data needed")
    args = ap.parse_args(argv)
    try:
        train(args.out, args.config, args.resume, args.device, args.max_steps, args.max_hours,
              args.data, args.synthetic, args.init_from)
    except TrainError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
