# cpoint

Training a small model to write Baroque counterpoint in the style of J. S. Bach.

The plan, in order: four-part chorales as a sanity check, then two- and
three-voice invention-style counterpoint, then fugue expositions.

## Status

Data acquisition only. No model code yet.

## Data

Raw scores are not stored in this repository. `data/sources.tsv` lists the
public source repositories and `data/sources.lock` pins the commit of each one
that was fetched. To download them (about 950 MB, under a minute):

```bash
scripts/fetch_data.sh ~/cpoint-data ABC     # tiers: A core Bach, B other Baroque, C Renaissance
python3 scripts/inventory.py ~/cpoint-data --tsv ~/cpoint-data-inventory.tsv
python3 scripts/time_resolution.py ~/cpoint-data   # how fine a time grid each collection needs
```

The inventory reports, per source, how many pieces there are, how many voices
each has, and which files need special handling (chords or splits inside a
voice, tuplets, values finer than sixteenths).

The source encodings keep their own licences and copyright notices; see each
source repository.
