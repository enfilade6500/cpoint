# Training guide

Everything here was rehearsed end to end on CPU in a fresh clone. What could
not be tested is the GPU itself, so the first GPU run is also a test.

## 1. Set up (once)

Python 3.10 or newer. On Windows use Git Bash or WSL for the one shell script.

```bash
git clone https://github.com/enfilade6500/cpoint && cd cpoint
python -m venv .venv && source .venv/bin/activate
pip install "torch<2.15" --index-url https://download.pytorch.org/whl/cu126
pip install -e ".[dev]"
```

The `<2.15` pin is for GTX 10-series cards: 2.14 is the last PyTorch with
prebuilt wheels that support them. On a newer card any current PyTorch works.

Check the GPU:

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0)); x=torch.randn(2000,2000,device='cuda'); print((x@x).sum().item())"
```

It should print the version, `True`, the card's name and a number.

## 2. Build the chorale dataset (once, under a minute)

```bash
scripts/fetch_data.sh ~/cpoint-data A
python scripts/parse_corpus.py ~/cpoint-data ~/cpoint-parsed --sources bach-370-chorales
python scripts/build_dataset.py ~/cpoint-parsed ~/cpoint-datasets/chorales --sources bach-370-chorales
```

Expected last lines: 370 pieces, 359 kept (11 exact duplicates dropped),
285 train, 38 validation, 36 test, about 1.65M training tokens. Settings of
the same chorale tune always land in the same split, so the validation loss
is measured on tunes the model has not seen.

## 3. Train

```bash
python -m cpoint.train --data ~/cpoint-datasets/chorales --out runs/chorales-small --config configs/small.json
```

* It prints the device, the parameter count (5.1M), then one line every 25
  steps with the training loss and tokens per second, and the validation loss
  every 250 steps. A `*` marks a new best validation loss.
* Check the start against these reference values, which are the same on
  every machine if the dataset was built as above:

  ```
  model      5,075,456 parameters
  eval set   128 excerpts, 55,575 tokens, fingerprint 2c4b025823b5
  step      0/10000 | val 5.2648
  ```

  The fingerprint confirms the data is identical to what was tested. The
  step-0 loss was measured on CPU; on the GPU it should agree to the digits
  shown. If it does not, stop and send the output.
* Stop it at any time with Ctrl-C. It saves a checkpoint and exits. To
  continue, replace `--config ...` with `--resume` (the run remembers its
  settings, and passing both is an error); it picks up exactly where it
  stopped:

  ```bash
  python -m cpoint.train --data ~/cpoint-datasets/chorales --out runs/chorales-small --resume
  ```
* The run directory holds `config.json`, `metrics.jsonl` (everything that was
  printed, as JSON lines), `ckpt_last.pt` and `ckpt_best.pt` (lowest
  validation loss so far).
* The schedule is 10,000 steps. With 285 training pieces the model will start
  to overfit well before that: training loss keeps falling while validation
  loss turns upward. That is expected, and `ckpt_best.pt` is the one to use.
* `configs/cpu_demo.json` is a 0.9M-parameter model that trains in about ten
  minutes on a laptop CPU, for trying the pipeline without a GPU. It reaches a
  validation loss of about 1.40 and writes clumsy chorales.

## 4. Generate and listen

```bash
python -m cpoint.sample --ckpt runs/chorales-small/ckpt_best.pt --out runs/chorales-small/samples.jsonl --n 16 --min-bars 8 --max-bars 16
python scripts/render_samples.py runs/chorales-small/samples.jsonl --out runs/chorales-small/samples
```

`runs/chorales-small/samples/` then holds one MIDI file per sample (church
organ, one track per voice), the decoded score, a readable token dump, and
`summary.tsv` with a few rule counts per sample.

To continue a real chorale the model has never seen, give it the first bars
of a test piece (`pieces.tsv` in the dataset directory lists the splits):

```bash
python scripts/make_prompt.py ~/cpoint-parsed/bach-370-chorales/kern/chor008.json.gz --bars 2 --out prompt.txt
python -m cpoint.sample --ckpt runs/chorales-small/ckpt_best.pt --out runs/chorales-small/continuations.jsonl --n 8 --prefix-file prompt.txt --max-bars 16
```

## 5. Evaluate

```bash
python scripts/evaluate_samples.py --samples runs/chorales-small/samples.jsonl --dataset ~/cpoint-datasets/chorales --parsed ~/cpoint-parsed --out runs/chorales-small/report.md
```

The report says whether any sample copies a training piece, how the samples'
voice-leading and dissonance rates compare with Bach's own, and how much the
voices imitate each other. Definitions are in `docs/evaluation.md` and
`docs/rules.md`.

## 6. What to send back

From the run directory: `metrics.jsonl`, `config.json`, `samples.jsonl` and
`report.md`. They are small text files. The checkpoints are not needed.
