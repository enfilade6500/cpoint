# Evaluation metrics: definitions

This is the specification of `cpoint.evalmetrics` and of the report written by
`scripts/evaluate_samples.py`. Every number they produce is defined here
precisely enough to be reimplemented. The metrics answer three questions about
generated music:

1. Is it **copied** from the training set? (section 2, memorization)
2. Is it **contrapuntal** in the way Bach's music is? (section 3, imitation)
3. Is it close to Bach's own **rates** on the rule statistics of
   `cpoint.rules`? (section 4)

Section 5 adds basic shape statistics, section 6 describes the script, section
7 gives values measured on real data, section 8 the known weaknesses, and
section 9 the blind listening test, which asks the question the metrics
cannot: can a listener tell the samples from real pieces?

Contents: [1 Scope](#1-scope) · [2 Memorization](#2-memorization) ·
[3 Imitation](#3-imitation) · [4 Rule-rate comparison](#4-rule-rate-comparison) ·
[5 Shape](#5-shape) · [6 Script and report](#6-script-and-report) ·
[7 Values on real data](#7-values-on-real-data) · [8 Known weaknesses](#8-known-weaknesses) ·
[9 Blind listening test](#9-blind-listening-test)

## 1. Scope

* Input is a `Score` (`cpoint.score`). Only `Voice.notes` is used;
  `Voice.extras` is ignored. A generated sample is decoded with
  `cpoint.tokens.decode` first.
* Time is exact (`Fraction`, in quarter notes). Nothing is rounded.
* Every metric uses pitch differences only, so **every result is unchanged
  when a score is transposed** by any number of semitones. Absolute pitch is
  never reported.
* Voice `i` of one piece is compared with voice `j` of another only where a
  definition says so. "Bar" in a location is the bar number given in the
  source (`Bar.number`) where there is one, otherwise the bar's position in
  the score counted from 1.

## 2. Memorization

Two measures of the longest stretch a piece shares with a reference set (the
training pieces): one voice at a time, and all voices at once.

### 2.1 Melodic sequence and melodic run

For a voice with notes `n_0 ... n_k`, its **melodic sequence** is the list of
symbols

    e_i = (pitch(n_{i+1}) - pitch(n_i),  onset(n_{i+1}) - onset(n_i)),   i = 0 ... k-1

that is, the melodic interval in semitones and the inter-onset time in
quarters. A rest between two notes is part of the inter-onset time; note
lengths appear only through the onsets. A voice with fewer than two notes has
an empty sequence.

The **melodic run** of a piece `X` against a reference set is the largest `L`
for which `L` consecutive symbols of one voice of `X` equal `L` consecutive
symbols of one voice of one reference piece. The two voices need not have the
same index. `L` intervals are `L + 1` notes.

### 2.2 Slice sequence and polyphonic run

The piece is cut as `Score.slices()` cuts it. For a slice in which at least
one voice sounds, its **anchor** is the pitch of the lowest-numbered sounding
voice. The symbol of a slice is `(move, shape, duration)`:

* `shape` has one entry per voice: *rest*, or the pair (pitch minus anchor,
  whether the voice's note begins at the start of the slice);
* `move` is the anchor minus the anchor of the latest earlier slice in which
  a voice sounds; the special value *start* if there is no such slice;
* `duration` is the length of the slice in quarters.

A slice in which no voice sounds has the symbol (*none*, all rests, duration)
and leaves the anchor unchanged.

The **polyphonic run** of `X` is the largest `L` for which `L` consecutive
slice symbols of `X` equal `L` consecutive slice symbols of one reference
piece. Equal symbols over a run mean exactly this: the two passages have the
same number of voices, the same voices rest, all sounding voices are the same
pitch distances apart, the same voices begin a note, the slices have the same
lengths, and one transposition maps one passage onto the other for the whole
run; in addition the first sounding slice of the run is reached by the same
anchor move in both pieces. A passage of `k` slices copied into other
surroundings therefore gives a run of `k - 1` or `k`; a piece copied from its
beginning gives `k`.

### 2.3 What is reported (`Match`)

| field | meaning |
| --- | --- |
| `length` | `L`, in intervals (melodic) or slices (polyphonic); 0 if nothing is shared |
| `notes` | `L + 1` for a melodic run |
| `quarters` | time the run covers in `X`: last onset minus first onset (melodic), sum of the slice lengths (polyphonic) |
| `available` | number of symbols of the sequence the run lies in: that voice's intervals, or all slices of `X` (after the cut of 2.5). With no run: the longest voice's count |
| `fraction` | `length / available`; 1 for a complete copy |
| `sample_voice`, `sample_time`, `sample_bar` | where the run begins in `X` (voice for a melodic run only) |
| `piece_id`, `ref_voice`, `ref_time`, `ref_bar` | the reference piece and where the run begins in it |

Of several runs of the same length the one reported is: lowest voice of `X`,
then earliest in `X`, then the reference piece added to the index first
(voices top to bottom), then earliest in that piece.

### 2.4 The index

`MemorizationIndex(scores, melodic_seed=4, polyphonic_seed=2)` is built once.
Each kind of symbol is numbered; all sequences are laid end to end with
separators; every n-gram of seed length is hashed (64-bit polynomial hash) and
its positions are grouped by hash. A query hashes its own n-grams, looks up
the candidates, drops those whose left neighbours also agree (they belong to
a run found from an earlier seed) and extends the rest to the right, all at
once with numpy. Candidates are compared symbol by symbol from their first
symbol, so a hash collision cannot create a match. If no seed matches, the
same is done with n-grams one shorter, down to 1 (those tables are built on
first use). The result is therefore the exact longest run for every length,
not only for runs of at least the seed length.

`melodic(score, start=None, exclude=())` and `polyphonic(...)` take two
options: `start` (section 2.5) and `exclude`, piece ids of the reference set
to ignore, for leave-one-out checks of the reference set itself.

### 2.5 Samples that began from a prefix

A sample record may carry the token ids it was started from (`prefix`). The
**generated part** begins at the time `T` of the first column of the token
sequence that is not completely inside the prefix
(`prefix_boundary(ids, len(prefix))`). With `start = T`:

* the melodic sequence of a voice keeps only the pairs whose second note
  begins at or after `T` (so a run may start on the last given note);
* the slice sequence keeps only the slices that begin at or after `T` (the
  move into the first of them is still measured from the slice before).

A prefix that contains no complete column (`BOS` alone, or a header) excludes
nothing. A column cut by the end of the prefix counts as generated. If the
model added no complete column, the generated part is empty and both runs are
0. The script reports the runs of the generated part, and for samples whose
prefix holds at least one complete column also the runs of the whole sample.
If `ids` does not begin with `prefix`, the sample is scored whole and counted
as such in the report.

### 2.6 Reference distribution

Some overlap is normal within a style. The same two statistics are therefore
computed for every **held-out** real piece (the `val` and `test` rows of the
dataset's `pieces.tsv`), whole, against the same index. For a sample with run
length `x` and held-out run lengths `h_1 ... h_n`:

* **percentile** = `100 * (#{h < x} + #{h = x} / 2) / n` (mid-rank; 50 is the
  held-out median);
* the sample is **above the held-out maximum** if `x > max h`.

The report gives the minimum, median, 90th percentile (linear interpolation)
and maximum of the held-out runs in symbols, in quarters and as a share of
the voice or piece, and lists as suspected copies the samples that are above
the held-out maximum on either measure.

## 3. Imitation

### 3.1 Figures

A **figure** is `n = 5` consecutive melodic intervals of one voice, that is
six consecutive notes, with their five inter-onset times. It *starts* at the
onset of its first note. Figures may span rests.

A figure is **plain**, and then never counts, if

* its six notes have fewer than three different pitches (repeated notes,
  trills, tremolos), or
* it is a scale segment: all five intervals are steps of one or two semitones
  in the same direction and all five inter-onset times are equal.

This is the guard against filler: without it, two voices that both happen to
run down a scale in quarters, or that repeat notes in the same rhythm, would
count as imitating each other.

### 3.2 Imitated figures and the share

Two figures are **alike** if their inter-onset times are equal and their
intervals have the same **size class** (`interval_class`): the direction, and
by semitones modulo 12

| semitones | 0 | 1, 2 | 3, 4 | 5 | 6 | 7 | 8, 9 | 10, 11 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| class | unison | second | third | fourth | tritone | fifth | sixth | seventh |

with every full octave making a further class. Size classes ignore the
difference between minor and major, so a figure is alike to its transposition
by any interval, chromatic or within the key (tonal answers, sequences).

A figure is **imitated** if it is not plain and an alike figure starts in a
*different voice* at a *different time* at most `W = 16` quarters earlier or
later. Figures that start together are parallel motion, not imitation.

* `imitated` is the number of notes that lie in at least one imitated figure
  (both the earlier and the later statement count), `notes` the number of all
  notes, and **`share = imitated / notes`**.
* `share_exact` is the same with "alike" demanding equal semitone intervals.
* `figures` counts the figures that are not plain, `figures_imitated` those
  that are imitated.
* `transpositions`: for every imitated figure that has an alike figure
  starting earlier within `W` in another voice, the pitch of its first note
  minus that of the latest such earlier figure (ties: the lowest-numbered
  voice), modulo 12, counted per value.

For a group of pieces (`pool_imitation`) the counts are summed and then
divided, as in `cpoint.rules`; `median_share` is the median of the per-piece
shares.

### 3.3 Entries

The **entry** of a voice is its first note; its **opening figure** is its
first `m = 4` intervals with their inter-onset times (five notes). Voices are
taken in the order of their entries. Each voice with notes gets one kind:

| kind | condition |
| --- | --- |
| `first` | its entry is at the earliest onset of the piece (several voices can be) |
| `real` | it enters later, and its opening figure has the same inter-onset times and the same semitone intervals as that of a voice that entered strictly earlier |
| `tonal` | not real, but the same inter-onset times, and every interval has the same direction as, and differs by at most two semitones from, the corresponding interval of a voice that entered strictly earlier |
| `free` | it enters later with anything else (or with fewer than five notes) |

The earliest-entered voice that fits is the **model**; `interval` is the
entering voice's first pitch minus the model's first pitch in semitones,
`delay` the distance of the two entries in quarters. Per piece:
`entries_possible` = voices with notes minus one, `entries_staggered` = voices
that are not `first`, `entries_imitative` = `real` plus `tonal`. Pooled:
`entry_share = sum of entries_imitative / sum of entries_possible`, and the
entry intervals modulo 12 (0 unison or octave, 7 a fifth above or a fourth
below, 5 a fourth above or a fifth below).

### 3.4 Why these parameters

Pooled `share` on the parsed corpus for other choices of `n` and `W`
(`imitation(score, n=..., window=...)`):

| `n`, `W` | chorales (370) | inventions (15) | sinfonias (15) | WTC fugues (48) | highest chorale / lowest fugue |
| --- | --- | --- | --- | --- | --- |
| 4, 16 | 11.2% | 67.6% | 53.5% | 53.5% | 34% / 26% |
| 5, 8 | 2.1% | 48.2% | 38.1% | 34.1% | 18% / 13% |
| **5, 16** | **3.5%** | **62.7%** | **49.3%** | **47.0%** | **23.5% / 24.6%** |
| 5, 32 | 5.4% | 69.0% | 54.9% | 57.0% | 28% / 31% |
| 6, 16 | 1.0% | 58.5% | 43.7% | 40.9% | 18% / 10% |
| 5, 16, exact intervals | 1.0% | 52.0% | 37.8% | 35.6% | 18% / 16% |

Shorter figures match by chance in stepwise chorale lines; longer ones and
exact intervals miss short motives and tonal answers. With `n = 5` and size
classes no chorale reaches the least imitative fugue, though at `W = 16` only
just; `W = 16` (four bars of 4/4, the distance between the entries of most
fugue subjects) was preferred to 32 because it lets fewer chance matches into
the chorales. The groups differ by an order of magnitude in the pooled share,
not piece by piece: see section 7.

## 4. Rule-rate comparison

`compare_rates(sample_profiles, reference_profiles)` takes one
`cpoint.rules.profile` per piece for each group and returns one `RateRow` per
rate of `cpoint.rules.RATES`.

### 4.1 Rows

For a rate with numerator key `a` and denominator key `b`, and a group with
per-piece values `x_i`, `d_i`: `X = sum x_i`, `D = sum d_i`, **rate
`r = X / D`** (as `rules.rates`: pieces weigh by their size). `ratio` is the
sample rate divided by the reference rate (`inf` if only the reference rate
is 0, `nan` if a denominator is 0 or both rates are 0).

Order: first the rates of `HEADLINE_RATES`, most informative first (parallel
fifths and octaves, direct fifths and octaves, dissonant notes per note and
the nine category shares, on-beat dissonances that are neither suspension nor
appoggiatura, dissonances left by leap, step share, leap recovery, voice
crossing, the four motion types, the two rhythmic-independence shares); then
every other rate in the order of `rules.RATES`. The seven rates that need
spelling or fermatas (`NOT_FOR_GENERATED`) are left out, since generated music
has neither. The per-interval, per-note-value and per-voice families of
`rules.FAMILY_RATES` are not compared (section 5 covers voices and texture).

### 4.2 Intervals

Each rate gets a 99 % interval (`z = 2.576`) in each group.

*Between-piece variance.* With `m` pieces in the group,
`V = m / (m - 1) * sum (x_i - r * d_i)^2 / D^2` (the linearised variance of a
ratio estimator, pieces as sampling units).

*Proportions.* A rate is a proportion if it is not in the list below and in
both groups every `x_i` and `d_i` is a whole number with `x_i <= d_i` (events
out of trials). Its **design effect** in a group is `V / (r (1 - r) / D)`, the
factor by which the pooled rate varies more than independent events would; it
is estimated only from a group with at least 5 pieces, at least 5 events and
at least 5 non-events. `deff` is the larger of the two groups' estimates, at
least 1, and is applied to both groups (so a handful of samples borrows the
clustering of the reference pieces). The interval is the Agresti-Coull
interval on the effective counts `k = X / deff`, `n = D / deff`:

    n' = n + z^2,   p' = (k + z^2 / 2) / n',   p' -+ z * sqrt(p' (1 - p') / n'),   cut to [0, 1]

For rare events it is wider than the Wilson interval: with no events at all
its upper limit is about `8 / n`.

*Other rates* (`voice_crossing_time_share`, `voice_crossings_per_pair_quarter`,
`dissonant_pair_time_share`, `sounding_time_share`, `mean_voice_range`,
`mean_longest_run`, `mean_run_length`, `onsets_per_voice_quarter`,
`onsets_per_sounding_quarter`: durations, means, events per unit of time):
`r -+ t * sqrt(V)`, where `t` is the Student quantile for `m - 1` degrees of
freedom (Cornish-Fisher expansion of `z`). It exists only for a group with at
least 5 pieces and `V > 0`.

### 4.3 Marks

| mark | condition |
| --- | --- |
| `+` | the sample interval lies entirely above the reference interval |
| `++` | and its lower limit is at least 1.5 times the reference's upper limit |
| `-` | the sample interval lies entirely below the reference interval |
| `--` | and 1.5 times its upper limit is at most the reference's lower limit |
| `?` | an interval is missing: a zero denominator, or, for a rate that is not a proportion, a group of fewer than 5 pieces or without any variation between its pieces |
| (empty) | the intervals overlap: no difference the counts support |

A proportion is marked only if, in addition, the group with the higher rate
has at least five effective events (`X / deff >= 5`): the samples for `+` and
`++`, the reference for `-` and `--`. Otherwise the mark is left empty.

What keeps small counts from being over-read: no proportion is marked as
higher on fewer than five events, whatever the ratio; one with no events in
the samples is marked as lower only if the reference rate would have produced
about eight or more. Two 99 % intervals that do not overlap are a stricter
test than one test at 1 %.

*Calibration on real data* (section 7): with the 72 held-out chorales in
place of samples, 0 of 64 rates are marked; over 40 random splits of the 359
chorales into 72 and 287, 3 of 2560 comparisons are marked; into 8 and 351, 8
of 2560 (and 22 are `?`).

## 5. Shape

`shape(score)` gives, for one piece: `voices`; `bars`; `quarters` (the
duration); `notes` per voice; `ranges` per voice (highest minus lowest pitch
in semitones, none for a voice without notes); and `sounding[k]`, the time in
quarters during which exactly `k` voices sound (from the slices).

`shape_summary(shapes)` describes a group: the number of pieces, how many
pieces have each voice count, and for bars, quarters, notes of voice `i` and
range of voice `i` the mean, minimum, median, 90th percentile and maximum over
the pieces that have that voice (for the range: that have notes in it).
`sounding_share[k]` is pooled: the times with exactly `k` voices are summed
over the pieces and divided by the summed durations. Voice `i` of one piece
is pooled with voice `i` of the others, which is meaningful only for pieces
of the same layout.

A sample **ended with `EOS`** if its last token, trailing `PAD` aside, is
`EOS` (`ends_with_eos`). A sample that did not was cut off by the token
limit: `decode` fills its last bar to the nominal end and lets sounding notes
last until there, so its length and its last bar say nothing about the model.

## 6. Script and report

    python -I scripts/evaluate_samples.py --samples SAMPLES.jsonl --dataset DATASET_DIR
           --parsed PARSED_DIR --out REPORT.md [--tsv PER_SAMPLE.tsv] [--top 30]

* Reference set: the pieces marked `train` in `DATASET_DIR/pieces.tsv`, each
  loaded from `PARSED_DIR/<piece_id>.json.gz`. Held-out set: those marked
  `val` or `test`. A file that fails to load is retried (`--retries`,
  `--wait`); a piece that still fails is listed in the report and left out.
  Without any training piece the script stops with exit status 2.
* A sample is one JSON object per line with `ids` and optionally `prefix`
  and `index`. A line that is not such an object, or whose `ids` `decode`
  rejects, is counted and listed under "Samples not evaluated"; so is a
  sample on which a metric raised an error (status `failed`).
* The report has the headline first (copying, rule rates, imitation), then
  1 memorization (held-out distribution, per-sample table), 2 imitation,
  3 rule rates (headline rates, other rates), 4 shape, 5 chords and
  texture (`cpoint.harmony`, `cpoint.texture`; definitions in the docstrings
  of those modules), 6 samples not evaluated. Per-sample tables show the
  `--top` highest rows.
* Memorization is scored on the generated part (2.5). Imitation, rule rates
  and shape describe the whole sample, a prefix included.
* `--tsv` writes one row per record: status, tokens, prefix columns, the
  time the generated part begins, `EOS`, shape, both runs with their
  percentile, flag and both locations, the runs of the whole sample, the
  imitation numbers and entries, and a few raw counts of the profile.

## 7. Values on real data

Measured on the parsed corpus and the chorale dataset as they stood when this
file was written (370 chorales; dataset split 287 train, 36 val, 36 test, 11
left out). They depend on the parser output and on the split; rerun rather
than trust them.

**Imitation** (`n = 5`, `W = 16`; pooled share, then the per-piece range):

| | pieces | share | median | lowest - highest | exact | entries imitative / possible | entry intervals mod 12 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| chorales (`bach-370-chorales`) | 370 | 3.5% | 0% | 0% - 24% | 1.0% | 1 / 1110 | 5: 1 |
| two-part inventions (`inven??`) | 15 | 62.7% | 59% | 42% - 89% | 52.0% | 6 / 15 (6 real) | 0: 5, 7: 1 |
| sinfonias (`sinfo??`) | 15 | 49.3% | 54% | 10% - 74% | 37.8% | 13 / 30 (11 real, 2 tonal) | 0: 2, 5: 2, 7: 9 |
| WTC fugues (`wtc?f??`) | 48 | 47.0% | 49% | 25% - 79% | 35.6% | 113 / 118 (85 real, 28 tonal) | 0: 57, 5: 18, 7: 38 |

Per piece: 231 of the 370 chorales have a share of exactly 0, 41 reach 10 %,
2 reach 20 %, none 25 %. Every invention is above 42 % and every fugue above
24 %; 14 of the 15 sinfonias are above 23 %, the fifteenth (sinfonia 11) has
10 %. One piece's share therefore does not classify it safely near 10 - 25 %;
the pooled share or the median of a set of pieces does.

In 367 chorales all four voices enter together. In the inventions and
sinfonias a voice often begins with an accompanying figure before it takes
the subject, which the entry measure reads as `free`.

**Memorization**, the 72 held-out chorales against the 287 training chorales:

| | min | median | 90th percentile | max |
| --- | --- | --- | --- | --- |
| melodic run, intervals | 6 | 10 | 27.7 | 45 |
| melodic run, quarters | 4 | 8 | 28 | 42 |
| melodic run, share of the voice | 3.7% | 21% | 58% | 95% |
| polyphonic run, slices | 2 | 5 | 7 | 14 |
| polyphonic run, quarters | 1.5 | 3 | 5 | 9.5 |
| polyphonic run, share of the piece | 1.8% | 6.9% | 10% | 20% |

The long melodic runs are chorale tunes that occur on both sides of the
split: 18 of the 72 held-out pieces share at least 20 consecutive intervals
with a training piece, all of them soprano with soprano (chor091 and chor259
with chor215: 45 intervals; chor055 with chor321: 36 of its 38). The dataset
builder keeps harmonizations together only when their top voices *open*
alike. For chorales the melodic measure therefore says little about copying
by the model; the polyphonic one is the sharper test. Inside the training set
itself, leaving each piece out in turn, 26 of 287 pieces share a polyphonic
run above 14 slices with another training piece (up to 57: chor100 and
chor126).

**Timing** (one core): indexing the 287 training chorales (65 069 notes,
23 172 slices) 0.4 - 0.6 s; both memorization checks of one chorale-sized
piece 1 - 3 ms (the first query builds the seed tables, about 20 ms);
`imitation` 1 ms per chorale, 12 ms per fugue; `rules.profile` of the 359
pieces about 1.3 s; the whole script on two samples 4 - 5 s. An index of all
2358 parsed pieces (1.87 million notes) took 19 s to build and about 1 GB of
memory with the scores loaded; a query against it 3 - 20 ms.

## 8. Known weaknesses

* **Exact matching only.** A run ends at the first changed interval or
  inter-onset time. Copies in augmentation or diminution, in inversion, with
  added ornaments or with one altered note are found only in pieces. There is
  no approximate matching.
* **Polyphonic runs need the same voices in the same order.** A training
  passage with two voices exchanged, with a voice left out or added, or with
  a tie broken differently is not a polyphonic match; its voices are still
  found one by one by the melodic measure.
* **Run length grows with the length of the piece.** The percentile compares
  a sample with whole held-out pieces, so it understates for samples that are
  shorter (cut-off samples in particular). The flag "above the held-out
  maximum" is an absolute length and can miss a copied fragment shorter than
  that maximum; the share of the voice or piece is reported for this reason.
* **The held-out reference is small and not clean.** With 72 pieces one piece
  is 1.4 percentile points and the maximum is a noisy number; and shared
  chorale tunes inflate the melodic reference (section 7).
* **Imitation is a count of literal figure repetition.** Fixed figure length,
  exact rhythm, no inversion, augmentation or rhythmic variation. Interval
  size classes come from semitones without spelling (an augmented second is a
  third, the tritone is its own class). A sequence handed from voice to voice
  counts as much as a subject entry; an imitated scale passage does not count
  at all. Homophonic chorales still reach a few percent by chance (section 7),
  so a small share is not evidence of imitation.
* **Entries look at the first notes of each voice only.** A voice that starts
  with other material and takes the subject later is `free`; a subject of
  fewer than five notes cannot be recognised (WTC I fugue 4); the tolerance of
  two semitones for `tonal` is a rule of thumb, not an analysis of the answer.
* **Rate marks assume pieces are independent draws** and that samples vary
  between themselves about as real pieces do when there are too few samples
  to tell (fewer than 5, or fewer than 5 events). The calibration in 4.3 was
  done on chorales only. With many rates in one table an occasional false mark
  is expected (about 1 to 3 per 1000 comparisons there).
* **Rates of cut-off samples are not rates of complete pieces.** A sample
  without `EOS` has no ending, and its padded last bar adds a long final
  sonority; compare complete samples where possible.
* **A prefix is part of the sample** for imitation, rule rates and shape; only
  memorization separates it.
* **Per-voice shape numbers pool by voice index**, which is meaningful only
  across pieces of the same layout.

## 9. Blind listening test

`scripts/blind_test.py make` writes numbered MIDI clips in shuffled order:
`n` model samples (12 by default) and as many real pieces from the dataset's
validation and test splits, with an answer sheet and a hidden key.
`scripts/blind_test.py score` compares the filled-in sheet with the key.

**What is made equal**, so that only the music can give a clip away:

* Every clip, real or sampled, is decoded from tokens and rendered by the same
  code with the same instrument, tempo and loudness. A real piece therefore
  loses what the model cannot write: fermatas, ornaments, titles, voice names.
* Only samples that ended by themselves are used (`ended` is `eos` and the
  sample has fewer bars than `--max-bars`); a sample cut off by the bar limit
  or the context stops in mid-phrase.
* For every chosen sample, the real piece nearest to it in length (in
  quarters, among those not yet taken) is used.
* Real pieces are transposed by a random amount within the range the training
  data was transposed by (`build.transpose` in the dataset's `meta.json`):
  that is the spread of keys the model learned to write in.
* With `--ckpt` the samples are drawn fresh, with a random seed, so the
  listener has not heard them before.

**The listener** gives, for every clip, a guess (Bach or model) and a rating
from 1 to 5.

**What is reported.**

* *Identification*: the number of correct guesses `k` out of `n`, and the
  probability that `n` fair coin flips give `k` or more heads (the exact
  binomial tail, one-sided). With 24 clips, 17 or more correct has a
  probability under 5%; with 16 clips, 12 or more.
* *Ratings*: the mean and median rating of the real pieces and of each group
  of samples, the difference of the means, and the share of all ways to
  redistribute the labels over the ratings that give a difference at least as
  large in absolute value (a two-sided permutation test; enumerated exactly up
  to 200,000 ways, estimated from 20,000 random ones beyond that).

**Pairs.** Music that is longer than the model's context cannot be compared
piece against piece. `scripts/blind_test.py pairs` compares continuations
instead. A passage of `--prompt-bars + --bars` bars (4 + 8 by default) is cut
from a held-out piece, either from its first bar or from inside it, at least
that many bars after the start and ending at least two bars before the end.
The model is given the tokens of the passage up to and including the `BAR`
token that begins the first bar after the prompt, and writes until the passage
has its full number of bars (`--min-bars` and `--max-bars` are both set to
it). One clip of the pair is the composer's passage, the other the model's;
which is `a` and which is `b` is random. The two are identical up to the bar
line where the prompt ends.

* The model gets one attempt per passage. A continuation that does not fit the
  context is drawn again with the next seed, at most three times (the key
  records the number); a passage whose own tokens exceed 85% of the context is
  not used.
* Kinds of passage alternate, and pieces take turns in a random order.
* The listener says which clip is the composer's and rates both. Reported:
  correct picks with the binomial tail, also by kind of passage; the mean
  ratings; and the mean of the differences within pairs, with the share of all
  ways to swap the two ratings within pairs that give a mean difference at
  least as large in absolute value (a sign-flip test, exact up to 17 pairs
  with unequal ratings, estimated from 20,000 random swaps beyond).
* `key/samples.jsonl` holds the model's passages and `key/bach.jsonl` the
  composer's, both with the prompt as `prefix`, so that
  `scripts/evaluate_samples.py` measures the two on the same footing.

**What it cannot show.** One listener and two dozen clips detect only large
differences: a result at chance level means "not told apart at this sample
size", not "indistinguishable". The published tests this follows (DeepBach,
BachBot) used hundreds to thousands of listeners and short extracts; this one
uses whole pieces, which also exposes weak phrase structure. Real pieces are
heard as the tokens carry them, so without fermata holds.
