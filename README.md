# cpoint

Training a small model to write Baroque counterpoint in the style of J. S. Bach,
on one consumer GPU.

The plan, in order: four-part chorales as a sanity check, then two- and
three-voice invention-style counterpoint, then fugue expositions.

## Status

The pipeline runs end to end and has been rehearsed on CPU: scores are parsed
with exact timing, tokenized, split without leaks, trained on, sampled from,
rendered to MIDI and evaluated. No model has been trained on a GPU yet.

To train the first model, follow [docs/training.md](docs/training.md).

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
| `src/cpoint/` | `score` (exact-time score model), `kern` (parser), `tokens`, `rules`, `harmony`, `model`, `data`, `train`, `sample`, `masks`, `midi`, `evalmetrics` |
| `scripts/` | Fetching and parsing the corpus, building datasets, rendering and evaluating samples, corpus diagnostics |
| `configs/` | `small` (5.1M parameters, the first chorale run), `base` (26.4M), `cpu_demo`, `tiny` (tests) |

## Data

Raw scores are not stored in this repository. `data/sources.tsv` lists the
public source repositories and `data/sources.lock` pins the commit of each
one. `python scripts/fetch_data.py data/raw ABC` downloads them at those
commits (tier A core Bach, B other Baroque, C Renaissance; about 950 MB in
all, under a minute); `--update` moves to the current upstream versions and
rewrites the lock.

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
