# cpoint

Training a small model to write Baroque counterpoint in the style of J. S. Bach,
on one consumer GPU.

The plan, in order: four-part chorales as a sanity check, then two- and
three-voice invention-style counterpoint, then fugue expositions.

## Status

The pipeline runs end to end: scores are parsed with exact timing, tokenized,
split without leaks, trained on, sampled from, rendered to MIDI and evaluated.

The first model (5.1M parameters, the 285 training chorales, 31 minutes on a
GTX 1080 Ti) reached a validation loss of 0.80 after 2,750 steps and then
overfit. Its samples stay in key, copy nothing and sound like chorales, but
the voices are not coordinated well enough: they form a chord 76% of the time
against Bach's 87%, and have about nine parallel fifths or octaves per piece
against Bach's one in twelve pieces. A lower sampling temperature does not
repair that; it makes the texture plain instead (block chords over a walking
bass).

Pretraining on all the voice-separated music and then fine-tuning on the
chorales (section 6 of [docs/training.md](docs/training.md)) lowered the
validation loss to 0.65 and brought the samples closer to Bach on every
measure: chords 81% of the time, a texture like Bach's, about seven parallels
per piece. Converted roughly into the unit of the published chorale models
(nats per voice per 16th note), 0.65 is about 0.38, between Coconet's 0.436
and Music Transformer's 0.335; an exact figure on the standard split has not
been measured. In a blind comparison with real chorales
(`scripts/blind_test.py make`) the one listener so far could not readily tell
the samples from Bach; the test was not completed and scored. The chorale
stage ends there: it was the check that the pipeline works.

The current stage is counterpoint: Bach's inventions, fugues and related
pieces for two to five voices, 125 for training and 13 held out (section 7 of
the training guide). No piece of that music fits in the model's context, so
it is judged on continuations: `scripts/blind_test.py pairs` plays the same
four bars of a held-out piece twice, followed by Bach's next eight bars and
by the model's. No model has been fine-tuned on this data yet.

## How it fits together

```
kern scores --cpoint.kern--> Score --cpoint.tokens--> token ids --cpoint.train--> model
                               |                                                    |
                               +--cpoint.rules, cpoint.evalmetrics <-- samples <-- cpoint.sample
```

| Where | What |
| --- | --- |
| [docs/design.md](docs/design.md) | The data model, the token encoding and the module interfaces |
| [docs/training.md](docs/training.md) | Setting up, building the dataset, training, sampling, evaluating |
| [docs/rules.md](docs/rules.md) | Exact definitions of the counterpoint statistics |
| [docs/evaluation.md](docs/evaluation.md) | Memorization, imitation and rate-comparison metrics |
| `src/cpoint/` | `score` (exact-time score model), `kern` (parser), `tokens`, `rules`, `harmony`, `texture`, `model`, `data`, `train`, `sample`, `masks`, `midi`, `evalmetrics` |
| `scripts/` | Fetching and parsing the corpus, building datasets, rendering and evaluating samples, a blind listening test, corpus diagnostics |
| `configs/` | `small` (5.1M parameters, the first chorale run), `pretrain_small` and `finetune_small` (the same model in two stages), `base` (26.4M), `cpu_demo`, `tiny` (tests) |

## Data

Raw scores are not stored in this repository. `data/sources.tsv` lists the
public source repositories and `data/sources.lock` pins the commit of each
one. `python scripts/fetch_data.py data/raw ABC` downloads them at those
commits (tier A core Bach, B other Baroque, C Renaissance; about 950 MB in
all, under a minute); `--sources NAME ...` fetches single sources, and
`--update` moves to the current upstream versions and rewrites the lock.

All 2,358 kern files in the three tiers parse. As an independent check,
verovio reads the same files and agrees on the onset and pitch of every note
in 579 of the 581 core Bach and organ-fugue files; the two exceptions are
documented in `docs/design.md`.

The source encodings keep their own licences and copyright notices; see each
source repository.

## Tests

```bash
pip install -e ".[dev]"
python -m pytest -q
```

The model, training and sampling tests need PyTorch (install it as in
`docs/training.md`) and are skipped without it.
