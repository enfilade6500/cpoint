# Training guide

Every command below is the same on Windows, Linux and macOS, and is run from
the `cpoint` folder. All paths are inside that folder (`data/`, `runs/`) and
are ignored by git.

What has been tested: the whole path on Linux, on CPU, with Python 3.10 and
PyTorch 2.14 and with Python 3.13 and PyTorch 2.16; and steps 1 to 5 on
Windows with conda, Python 3.10, PyTorch 2.14 and a GTX 1080 Ti, where every
reference value of step 3 matched. Section 6 (pretraining) has been run on
Linux and CPU only, at reduced size.

## 1. Set up (once)

You need git and Python 3.10 or newer. With conda (any OS):

```
git clone https://github.com/enfilade6500/cpoint
cd cpoint
conda create -n cpoint python=3.10 -y
conda activate cpoint
```

Without conda, on Linux or macOS: `python -m venv .venv && source .venv/bin/activate`.

Then install PyTorch and the project:

```
pip install "torch<2.15" --index-url https://download.pytorch.org/whl/cu126
pip install -e ".[dev]"
```

The first line matters on GTX 10-series cards. Plain `pip install torch`
installs a build without support for them, and 2.14 is the last PyTorch with
prebuilt wheels that support them. On a newer card any current PyTorch works.

Check the GPU:

```
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0)); x=torch.randn(2000,2000,device='cuda'); print((x@x).sum().item())"
```

It should print the version, `True`, the card's name and a number.

## 2. Build the chorale dataset (once, about a minute)

```
python scripts/fetch_data.py data/raw A
python scripts/parse_corpus.py data/raw data/parsed --sources bach-370-chorales
python scripts/build_dataset.py data/parsed data/datasets/chorales --sources bach-370-chorales
```

Expected last lines: 370 pieces, 359 kept (11 exact duplicates dropped),
285 train, 38 validation, 36 test, about 1.65M training tokens. Settings of
the same chorale tune always land in the same split, so the validation loss
is measured on tunes the model has not seen.

## 3. Train

```
python -m cpoint.train --data data/datasets/chorales --out runs/chorales-small --config configs/small.json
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
  shown. If either differs, stop and send the output.
* Stop it at any time with Ctrl-C. It saves a checkpoint and exits. It also
  saves one every 10 minutes, so even a hard kill loses little. To continue,
  replace `--config ...` with `--resume` (the run remembers its settings, and
  passing both is an error):

  ```
  python -m cpoint.train --data data/datasets/chorales --out runs/chorales-small --resume
  ```
* The run directory holds `config.json`, `metrics.jsonl` (everything that was
  printed, as JSON lines), `ckpt_last.pt` and `ckpt_best.pt` (lowest
  validation loss so far).
* The schedule is 10,000 steps. With 285 training pieces the model will start
  to overfit well before that: training loss keeps falling while validation
  loss turns upward. That is expected, and `ckpt_best.pt` is the one to use.
  On a GTX 1080 Ti the run takes 31 minutes at about 1.8 GB of GPU memory; the
  best validation loss was 0.7988, at step 2,750.
* `configs/cpu_demo.json` is a 0.9M-parameter model that trains in about ten
  minutes on a laptop CPU, for trying the pipeline without a GPU. It reaches a
  validation loss of about 1.40 and writes clumsy chorales.

## 4. Generate and listen

```
python -m cpoint.sample --ckpt runs/chorales-small/ckpt_best.pt --out runs/chorales-small/samples.jsonl --n 16 --min-bars 8 --max-bars 16
python scripts/render_samples.py runs/chorales-small/samples.jsonl --out runs/chorales-small/samples
```

`runs/chorales-small/samples/` then holds one MIDI file per sample (a square
synthesizer sound, one track per voice), the decoded score, a readable token
dump, and `summary.tsv` with a few rule counts per sample. `--program 19`
gives a church organ instead.

To continue a real chorale the model has never seen, give it the first bars
of a test piece (`pieces.tsv` in the dataset folder lists the splits):

```
python scripts/make_prompt.py data/parsed/bach-370-chorales/kern/chor008.json.gz --bars 2 --out runs/chorales-small/prompt.txt
python -m cpoint.sample --ckpt runs/chorales-small/ckpt_best.pt --out runs/chorales-small/continuations.jsonl --n 8 --prefix-file runs/chorales-small/prompt.txt --max-bars 16
```

### Sampling settings

Two things change what comes out without retraining:

* `--temperature` (default 1.0) and `--top-p` (default 0.95). Lower values make
  the model choose its more confident notes: fewer wrong notes, less variety.
* `--no-parallels` forbids parallel fifths, octaves and unisons between any
  two voices while sampling.

`--min-bars` and `--max-bars` bound the length. Between them the model ends
the piece itself; a sample that reaches `--max-bars` is simply stopped there.
The model reads at most 1,024 tokens, about 30 bars of chorale.

To compare several settings in one go, with the same seeds for each:

```
python scripts/sweep_sampling.py --ckpt runs/chorales-small/ckpt_best.pt --dataset data/datasets/chorales --parsed data/parsed --out runs/chorales-small/sweep
```

It samples and renders each setting into `runs/chorales-small/sweep` and
prints one row per setting under two rows for the real chorales, which are
the target. The table is also saved as `sweep.md`. Its columns come in two
groups, and both matter:

* how often notes are wrong: parallels per piece, the share of time the voices
  form a chord, how much of the time is dissonant and how the dissonances are
  treated;
* how plain the texture is: how often one voice moves alone and how often that
  voice is the bass, how many short notes the tune has, how often the inner
  voices repeat a note, and in how many pieces an upper voice sits on one
  pitch for more than half of the piece.

Lower temperature trades the first kind of fault for the second. Add `--reuse`
to tabulate sample files that are already there instead of sampling again.

## 5. Evaluate

```
python scripts/evaluate_samples.py --samples runs/chorales-small/samples.jsonl --dataset data/datasets/chorales --parsed data/parsed --out runs/chorales-small/report.md
```

The report says whether any sample copies a training piece, how the samples'
voice-leading and dissonance rates compare with Bach's own, and how much the
voices imitate each other. Definitions are in `docs/evaluation.md` and
`docs/rules.md`.

### Blind listening test

Numbers do not say whether the music is good, and listening to samples alone
has no yardstick. This puts fresh samples next to real chorales the model
never saw, in shuffled order and with nothing but the music to tell them
apart (same instrument, tempo, lengths and spread of keys):

```
python scripts/blind_test.py make --ckpt runs/chorales-ft/ckpt_best.pt --dataset data/datasets/chorales --parsed data/parsed --out runs/chorales-ft/blind
```

It writes 24 clips (12 real, 12 sampled; about a quarter of an hour of music)
and `answers.txt`. Listen, and for every clip write `b` (Bach) or `m` (model)
and a rating from 1 to 5 into `answers.txt`. Leave the `key` folder closed
until you are done. Then:

```
python scripts/blind_test.py score runs/chorales-ft/blind
```

The result says how many clips were identified, how the real pieces and the
samples were rated, and how often chance alone would do as well; it is saved
as `result.md` next to the clips. `--n` sets the number of clips per side.

## 6. Pretrain on more music, then fine-tune

The chorales alone are 137,000 tokens of music. The model of step 3 has
learned what they can teach it after 2,750 steps, and its samples show the
gap: sampled freely they have wrong notes, sampled cautiously they are plain.
The remedy to try first is more music: train on everything that is
voice-separated, then continue on the chorales alone.

Fetch and parse the other sources (once; about 50 MB and a few minutes):

```
python scripts/fetch_data.py data/raw --sources corelli-kern vivaldi-musedata jrp-scores
python scripts/parse_corpus.py data/raw data/parsed
```

Build the pretraining set (under a minute):

```
python scripts/build_dataset.py data/parsed data/datasets/pretrain --sources bach-370-chorales bach-wtc bach-inventions bach-art-of-fugue bach-musical-offering organ-fugues corelli-kern vivaldi-musedata jrp-scores --pin data/datasets/chorales --split-by piece --drop-doubling 0.6 --min-voices 2 --test-frac 0 --keys jrp-scores=4
```

What the options do:

* `--pin data/datasets/chorales`: every chorale keeps the split it has in the
  chorale dataset, and any other piece that contains a run of a held-out
  chorale's tune is left out. Nothing the chorale validation set measures is
  seen in pretraining.
* `--split-by piece`: in a corpus this large the tune-sharing links of step 2
  chain most pieces into one unit, so every other piece is split on its own.
* `--drop-doubling 0.6`: Corelli's sonatas carry two bass parts that play the
  same notes. Left in, they would teach the model parallel unisons and
  octaves. The copy is removed.
* `--keys jrp-scores=4`: the Renaissance corpus is 78% of the tokens. Giving
  its pieces 4 transpositions instead of 12 brings it down to 55%.

Expected last lines:

```
train sequences  11884  tokens 22,124,724
val   sequences    193  tokens    453,490
test  sequences     36  tokens     17,426
```

That is 1,677 training pieces, 3.9M tokens before transposition, 29 times
the chorales. Pretrain (about 1.5 hours on a GTX 1080 Ti, estimated from the
run of step 3; stop and `--resume` work as before):

```
python -m cpoint.train --data data/datasets/pretrain --out runs/pretrain-small --config configs/pretrain_small.json
```

Reference values at the start:

```
model      5,075,456 parameters
eval set   128 excerpts, 108,551 tokens, fingerprint 0c38df9cc735
step      0/30000 | val 5.3369
```

Then fine-tune on the chorales, starting from the pretrained weights (about
10 minutes):

```
python -m cpoint.train --data data/datasets/chorales --out runs/chorales-ft --config configs/finetune_small.json --init-from runs/pretrain-small/ckpt_best.pt
```

* `--init-from` takes the weights of the checkpoint and nothing else: step
  count, schedule and optimizer start fresh.
* The banner must show the eval set of step 3 again (`128 excerpts, 55,575
  tokens, fingerprint 2c4b025823b5`). The validation losses of this run and of
  step 3 are then measured on the same excerpts, and the number to beat is
  0.7988.
* The `step 0` line is the pretrained model on the chorale validation set
  before any fine-tuning.
* The validation loss is printed every 100 steps. It will bottom out early;
  `ckpt_best.pt` is the one to use.

Sample from the result as in step 4, with `runs/chorales-ft` in place of
`runs/chorales-small`:

```
python scripts/sweep_sampling.py --ckpt runs/chorales-ft/ckpt_best.pt --dataset data/datasets/chorales --parsed data/parsed --out runs/chorales-ft/sweep
```

Whether pretraining helps is the open question this run answers; it has not
been tried at this size.

## 7. Counterpoint

The chorales were the check that the pipeline works. This stage is the music
the project is after: Bach's inventions and sinfonias, fugues of the
Well-Tempered Clavier, the Art of Fugue, the Musical Offering and organ
fugues, for two to five voices. It starts from the pretrained model of
section 6, which never saw the held-out pieces used here.

Build the dataset (under a minute):

```
python scripts/build_dataset.py data/parsed data/datasets/counterpoint --sources bach-wtc bach-inventions bach-art-of-fugue bach-musical-offering organ-fugues --pin data/datasets/pretrain --split-by piece --min-voices 2 --test-frac 0 --exclude artfugue-016a
```

* `--pin data/datasets/pretrain`: every piece keeps the split it had in
  pretraining, so the 13 held-out pieces are pieces the pretrained model was
  not trained on.
* `--exclude artfugue-016a`: this held-out piece shares a line of 34 notes
  with a training piece (`artfugue-016b`, another form of the same fugue), so
  it is not a fair test piece. No other held-out piece shares more than 5
  chords in a row, or 21 notes of one voice, with anything the pretrained
  model was trained on.

Expected last lines:

```
train sequences   1500  tokens  5,104,368
val   sequences     13  tokens     48,210
test  sequences      0  tokens          0
```

That is 125 training pieces and 13 held out. Fine-tune from the pretrained
weights (about 10 minutes):

```
python -m cpoint.train --data data/datasets/counterpoint --out runs/counterpoint-ft --config configs/finetune_small.json --init-from runs/pretrain-small/ckpt_best.pt
```

The banner must show `eval set 128 excerpts, 115,803 tokens, fingerprint
ab6278d4059b`. The `step 0` line is the pretrained model on held-out
counterpoint before any fine-tuning; it is saved as `ckpt_best.pt` and stays
the best if fine-tuning does not improve on it. To compare a validation loss
with figures per voice and sixteenth note, multiply it by 0.90 (the tokens per
voice and sixteenth in these 13 pieces).

No piece of this music fits in what the model can write at once (about 22
bars), so the listening test is a different one: pairs of clips that begin
with the same four bars of a held-out piece and then go on for eight bars,
one as Bach wrote it and one as the model continues it.

```
python scripts/blind_test.py pairs --ckpt runs/counterpoint-ft/ckpt_best.pt --dataset data/datasets/counterpoint --parsed data/parsed --out runs/counterpoint-ft/pairs
```

It writes 12 pairs (`pair_01_a.mid`, `pair_01_b.mid`, ...; about a quarter of
an hour of music) and `answers.txt`. Half of the passages open a piece, half
come from inside one. For each pair, write which clip is Bach's (`a` or `b`)
and a rating from 1 to 5 for each clip, for example `3 b 2 4`. Leave the
`key` folder closed until you are done. Then:

```
python scripts/blind_test.py score runs/counterpoint-ft/pairs
python scripts/evaluate_samples.py --samples runs/counterpoint-ft/pairs/key/samples.jsonl --dataset data/datasets/counterpoint --parsed data/parsed --out runs/counterpoint-ft/pairs/report_model.md
python scripts/evaluate_samples.py --samples runs/counterpoint-ft/pairs/key/bach.jsonl --dataset data/datasets/counterpoint --parsed data/parsed --out runs/counterpoint-ft/pairs/report_bach.md
```

The first command says how often Bach's clip was picked and how the two were
rated. The other two measure the same things on the model's continuations and
on Bach's own bars of the same passages: copying from training pieces, the
rule rates, and imitation between the voices. In whole pieces of this music
38% of the notes belong to a figure that another voice imitates, against 3%
in the chorales; `report_bach.md` gives the figure for these twelve passages,
which is the one to compare the model's with.

The model gets one attempt per passage; nothing is picked by ear.

## 8. What to send back

From `runs/chorales-small`: `metrics.jsonl`, `config.json`, `samples.jsonl`
and `report.md`. After section 6: `metrics.jsonl` of `runs/pretrain-small`
and `runs/chorales-ft`, and `runs/chorales-ft/sweep/sweep.md`. After section
7: `metrics.jsonl` of `runs/counterpoint-ft`, and `result.md`,
`report_model.md` and `report_bach.md` from `runs/counterpoint-ft/pairs`.
They are small text files. The checkpoints are not needed.
