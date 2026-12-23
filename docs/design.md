# cpoint design

This file is the contract between the modules. If code and this file disagree,
one of them is a bug.

## 1. Goal and stages

Train a small decoder-only transformer to write Baroque counterpoint in the
style of J. S. Bach on one consumer GPU (GTX 1080 Ti, 11 GB, PyTorch <= 2.14).

1. Four-part chorales: pipeline sanity check against a well-studied task.
2. Invention-style counterpoint: 2-3 voices, 16-32 bars, continuing a given subject.
3. Fugue expositions: subject in, answer and countersubject through all entries.

## 2. Data flow

```
source files --cpoint.kern--> Score (exact time) --cpoint.tokens--> token ids --> model
                                   |                                    ^
                                   +--cpoint.rules--> findings, rates   +-- cpoint.sample (grammar + rule masks)
```

Nothing downstream of the parser reads source files.

## 3. Canonical score (`cpoint.score`)

See the module docstring; the essentials:

* Time is in quarter notes, exact `Fraction`, never rounded.
* `Score.voices[0]` is the top voice; the last is the bass.
* A voice is one melodic line: notes sorted, never overlapping, ties merged,
  rests implicit. Notes dropped to make it so live in `Voice.extras`.
* `Score.bars` is contiguous from 0. `Bar.offset` is the metric position of the
  bar's first instant inside the nominal measure (non-zero for a pickup), so
  `metric position = bar.offset + (t - bar.onset)`.
* `Score.slices()` cuts the piece at every time a voice starts or stops a note.
  The tokenizer and the rule checker both work from these slices.
* `make_score(...)` builds small scores for tests.

## 4. Column token encoding (`cpoint.tokens`)

A fixed sixteenth grid would drop 47 of the 104 core contrapuntal Bach pieces
(32nds and triplets), and a fixed fine grid is six times longer. So the
sequence has one **column** per moment at which any voice changes, and each
column states its metric position explicitly.

### 4.1 Lattice

Positions are whole ticks of 1/48 quarter (`score.TICKS_PER_QUARTER`): 64ths
and triplet 32nds. A piece with any time off the lattice is not tokenizable.

### 4.2 Vocabulary (fixed order, fixed ids, 207 tokens)

| ids | tokens | meaning |
| --- | --- | --- |
| 0 | `PAD` | padding |
| 1 | `BOS` | start of a complete piece |
| 2 | `EOS` | end of a complete piece |
| 3 | `CONT` | start of an excerpt that begins mid-piece |
| 4 | `BAR` | a bar begins |
| 5 | `REST` | this voice is silent |
| 6 | `HOLD` | this voice's note continues |
| 7 | `FROM` | this bar starts at the metric position that follows, not at 0 |
| 8 | `TO` | this bar ends at the metric position that follows, not at its nominal end |
| 9-16 | `NV_1` .. `NV_8` | number of voices |
| 17-40 | `TSN_1` .. `TSN_24` | time-signature numerator |
| 41-46 | `TSD_1`, `TSD_2`, `TSD_4`, `TSD_8`, `TSD_16`, `TSD_32` | time-signature denominator |
| 47-70 | `BEAT_0` .. `BEAT_23` | quarter-note index within the bar |
| 71-118 | `SUB_0` .. `SUB_47` | tick within that quarter |
| 119-206 | `P_21` .. `P_108` | a note of this MIDI pitch starts |

### 4.3 Grammar

```
sequence := (BOS | CONT) NV_v bar+ [EOS]
bar      := BAR [TSN_n TSD_d] [FROM BEAT_b SUB_s] column* [TO BEAT_b SUB_s]
column   := [BEAT_b] SUB_s voice{v}        exactly v voice tokens, top voice first
voice    := REST | HOLD | P_m
```

### 4.4 Semantics

* A column sits at metric position `48*b + s` ticks inside its bar, where the
  position is `bar.offset + (t - bar.onset)`. Positions strictly increase
  within a bar.
* In a column, `BEAT_b` is written for the first column of a bar and whenever
  `b` differs from the previous column's beat in that bar; otherwise omitted.
  After `FROM` and `TO` both `BEAT_b` and `SUB_s` are always written. "Beat"
  always means a quarter note, whatever the meter.
* There is a column at every slice start (see `Score.slices()`) at which at
  least one voice changes state, the state before the piece being all-rest.
  No other columns exist. A bar in which nothing changes is just `BAR`.
* In a column every voice gets a token: `P_m` a note starts; `HOLD` its note
  continues; `REST` it is silent. A repeated pitch is `P_m` again, not `HOLD`.
* Notes are not split at bar lines. A note lasts until the next column in
  which its voice has `P_m` or `REST`, or until the end of the piece.
* The `TSN_n TSD_d` pair is required in the first bar of a sequence and
  afterwards appears only in a bar whose meter differs from the previous bar's.
* A bar runs from metric position 0 to its nominal end unless told otherwise.
  `FROM BEAT_b SUB_s` is written exactly when `bar.offset != 0` (pickups, the
  second half of a bar split by a repeat) and gives the offset. `TO BEAT_b
  SUB_s` is written exactly when `bar.offset + bar.length != nominal length`
  (short bars, incomplete final bars, over-long bars) and gives the metric
  position at which the bar ends. A pickup bar therefore has `FROM` and no `TO`.
* The piece ends where its last bar ends. `EOS` follows the last bar.
* Not encoded: spelling (`tpc`), fermatas, ornaments, extras, names, keys,
  metadata.

### 4.5 Excerpts

Training crops start at a bar line of a full sequence and are rebuilt as
`CONT NV_v BAR TSN_n TSD_d ...`: the header and the meter are re-stated, then
the rest of that bar's original tokens and the following whole bars follow, as many as fit. No `EOS` unless the
excerpt reaches the real end. In an excerpt a voice may `HOLD` a note that
began before the excerpt; its pitch is unknown, and `decode` drops it.

### 4.6 Guarantee

For every score `s` that `encode` accepts, `decode(encode(s))` has, voice by
voice, the same `(onset, duration, pitch)` notes and the same bars `(onset,
length, meter, offset)`.

### 4.7 Not tokenizable (`Untokenizable`, a `ValueError`, with a reason)

More than 8 voices; a pitch outside 21..108; any time off the lattice; a bar
without a meter; numerator above 24 or a denominator outside the table; a
metric position of 24 quarters or more
(a complete bar of exactly 24 quarters is fine, since its end is implicit).

### 4.8 Edge cases settled during implementation

* A sequence has at least one bar; `decode` raises `ValueError` on a prefix
  that does not yet contain a complete bar header.
* A bar whose `FROM` position or last column lies at or beyond the nominal
  end cannot end implicitly: it must carry `TO`, and `State` neither allows
  `BAR`/`EOS` nor reports `complete` until it does.
* A `TO` position is greater than 0 and greater than the `FROM` position and
  the last column position. `BEAT_23 SUB_47` is not available to `FROM` or a
  column unless the nominal bar is 24 quarters or longer, since no `TO`
  could follow it.
* The 24-quarter limit applies to positions that must be written (columns,
  `FROM`, `TO`). A score that fails `Score.validate()` is refused with the
  extra reason code `invalid_score`.
* `excerpt(ids, 0, max_len)` keeps `BOS`: it returns the original sequence if
  it fits, else a `BOS`-headed prefix of whole bars.
* `decode` ignores anything after the last point at which `State.complete`
  was true, and trailing `PAD`.
* `State` checks the grammar, not canonical form. It accepts a column in
  which nothing changes, a repeated time signature, `FROM` at 0 and `TO` at
  the nominal end; all decode correctly, but `encode(decode(x))` can then be
  shorter than `x`. Generation should mask these.

### 4.9 Input features

Every token also carries three small integers, embedded and added to the
token embedding. They are a pure function of the token sequence.

| channel | size | value |
| --- | --- | --- |
| `voice` | 9 | 0 for structural tokens; k for the k-th voice token of a column (1 = top) |
| `beat` | 25 | 0 on `PAD`, `BOS`, `CONT`, `EOS`, `NV`, `BAR`, `TS*`, `FROM`, `TO`; on `BEAT`, `SUB` and voice tokens 1 + the beat of the position being stated or of the current column |
| `sub` | 49 | 0 wherever `beat` is 0 and on `BEAT` tokens; on `SUB` and voice tokens 1 + the tick of that position or column |

### 4.10 API

```python
VOCAB: list[str]; VOCAB_SIZE = 207; FEATURE_SIZES = (9, 25, 49)
PAD, BOS, EOS, CONT, BAR, REST, HOLD, FROM, TO = 0, 1, 2, 3, 4, 5, 6, 7, 8
class Untokenizable(ValueError): ...
def encode(score: Score, add_eos: bool = True) -> list[int]
def decode(ids: Sequence[int], piece_id: str = "decoded") -> Score
def features(ids: Sequence[int]) -> np.ndarray            # int64 [T, 3]
def bar_starts(ids: Sequence[int]) -> list[int]            # indices of BAR tokens
def excerpt(ids: Sequence[int], bar: int, max_len: int) -> list[int]
def describe(ids: Sequence[int]) -> str                    # readable dump, one bar per line
class State:                                               # incremental grammar
    def push(self, token: int) -> None                     # ValueError if not allowed
    def allowed(self) -> np.ndarray                        # bool [VOCAB_SIZE], grammar only
    def features(self) -> tuple[int, int, int]             # of the last pushed token
    complete: bool                                         # the sequence may stop here
```

## 5. Parser (`cpoint.kern`)

```python
class KernError(ValueError): ...
def parse_kern(text: str, piece_id: str, source: str = "") -> Score
def parse_kern_file(path: str, piece_id: str | None = None, source: str = "") -> Score
```

* One voice per initial `**kern` spine; other spine types are ignored.
* Voices are ordered top first. Humdrum orders spines low to high, so the
  default is the reverse of the file order.
* Chords and split sub-spines inside a voice: one line is kept in
  `Voice.notes`, every other note goes to `Voice.extras`. Nothing is discarded.
* Ties are merged. Grace notes are dropped and counted in `meta`.
* Repeats are not expanded; the file is read once, top to bottom.
* Spelling goes to `tpc`, fermatas and ornament signs to their fields.
* Main line: after ties are merged, the top voice keeps the highest of the
  notes that start together, the bottom voice the lowest, inner voices the
  one nearest the previous main-line pitch. A note that starts while the main
  line still sounds is always an extra.
* Alternative readings (`*strophe`, `*S/sic`, `*S/ossia`): only the first
  reading is kept; the others are alternatives, not simultaneous notes, so
  they are dropped and counted in `meta["strophe_notes_dropped"]`.
* All notes of a chord get the duration of the chord's first note.
* `Bar.offset` for the second half of a split bar also requires the first
  half to start at metric position 0 in the same meter.
* Meter, key signature and key are one timeline per piece, by majority of
  the voices.
* Known limits, flagged as warnings in `report.tsv`: files whose spines are
  stored top voice first (`voice_order_not_descending`), keyboard preludes
  encoded as one spine (most notes land in extras), and rhythmically
  inconsistent files (`rhythm_inconsistent`).
* `scripts/parse_corpus.py DATA_DIR OUT_DIR` writes one `.json.gz` per piece
  under `OUT_DIR/<source>/` and a `report.tsv`.
* `scripts/crosscheck_verovio.py DATA_DIR --out TSV` compares every parse
  with verovio's reading of the same file (onset and pitch of every note).
  On the 581 core files (Bach chorales, WTC, inventions, Art of Fugue,
  Musical Offering, organ fugues) it agrees on 579. The two exceptions:
  `bach-wtc/kern/wtc2f03`, where a tie continues across a spine join and
  verovio re-attacks the note (the parse follows the tie marks); and
  `bach-wtc/kern/wtc2p04`, a prelude whose source file is rhythmically
  inconsistent and should be left out of datasets.

## 6. Rule checker (`cpoint.rules`)

Works on `Score` only. Reports **rates**, not just violations, because Bach
breaks textbook rules at measurable rates and the target is his rates, not zero.

```python
@dataclass(frozen=True)
class Finding: rule: str; time: Fraction; voices: tuple[int, ...]; detail: str
def check(score: Score, rules: Sequence[str] | None = None) -> list[Finding]
def profile(score: Score) -> dict[str, float]      # counts and their denominators
def rates(profiles: Iterable[dict]) -> dict[str, float]
RULES: dict[str, str]                               # name -> one-line description
```

## 7. Model and training (`cpoint.model`, `cpoint.train`, `cpoint.sample`)

* `ModelConfig(vocab_size, feature_sizes, d_model, n_layers, n_heads, d_ff, dropout, max_len)`.
* `CpointModel.forward(tokens[B,T], feats[B,T,3]) -> logits[B,T,vocab]`; loss ignores `PAD`.
* Must run unchanged on PyTorch 2.14 (GTX 1080 Ti, CUDA 12.6) and 2.16 (CPU).
  FP32 only; no `torch.compile`; no mixed precision.
* `python -m cpoint.train --data DATA --out RUN [--config cfg.json] [--resume]`
  writes `RUN/config.json`, `RUN/metrics.jsonl`, `RUN/ckpt_last.pt`,
  `RUN/ckpt_best.pt`. It checkpoints on a timer and resumes exactly, so a run
  can be stopped and restarted at any point.
* `--init-from CKPT` starts a new run from the weights of another run's
  checkpoint (pretrain, then fine-tune). Only the weights are taken; the
  model settings must be equal. The validation set of a run depends on its
  dataset, `context`, `batch_size`, `eval_batches` and `eval_seed` only, so
  two runs that agree on those report comparable validation losses whatever
  their starting weights.
* Dataset directory, written by `scripts/build_dataset.py`: `meta.json`
  (`vocab_size`, `feature_sizes`, `pad_id`, `splits` mapping each split to
  its list of sequence names, `build` settings) plus `train.npz`, `val.npz`,
  `test.npz`, each with `tokens` (all full-piece sequences concatenated,
  int16) and `offsets` (int64, n+1), and `pieces.tsv` (split, split unit and
  reason for every piece left out). Training samples an excerpt with
  `tokens.excerpt` at a random bar and computes `tokens.features`; a piece
  that fits the context is used whole with probability `whole_piece_prob`,
  and one that does not fit starts at its first bar with probability
  `opening_prob`.
* Splits. A small corpus of short pieces that share tunes (the chorales) is
  split by *units*: pieces that share a melodic run are linked, transitively,
  and a unit never straddles two splits. In a large mixed corpus those runs
  coincide by chance and chain most pieces into one unit, so such a corpus is
  split piece by piece (`--split-by piece`). A dataset built with
  `--pin OTHER` respects the splits of `OTHER`: pinned pieces keep their
  split, and an unpinned piece that contains, in any voice, a run of a
  held-out pinned piece is left out. That is what makes a pretraining set
  safe for a fine-tuning set built earlier.
* Doubled parts. Ensemble sources carry parts that copy another part
  (Corelli's two continuo parts). `--drop-doubling SHARE` removes the smaller
  voice of any pair that shares at least `SHARE` of its notes (onset,
  duration, pitch class). Without it such pieces teach parallel unisons and
  octaves. Sources in which doublings come and go inside a movement
  (Vivaldi's op. 6 concertos: after the removal 2.7% of the motions are still
  parallel octaves) are not used.
* `cpoint.sample.generate(model, prefix_ids, max_new, temperature, top_p, mask_fn=None)`
  always applies the grammar mask from `tokens.State`; `mask_fn` adds rule masks.

## 8. Known limitations

* Repeats and first and second endings are read straight through, so in the
  three chorales that have them (253, 272, 333) the first ending is followed
  directly by the second.
* A short upbeat bar in the middle of a piece that is not the second half of
  a split bar gets `offset` 0 (7 bars in 4 chorales).
* A tie that crosses from one spine or sub-spine to another is not merged
  (1 or 2 notes in 11 core files); the note is re-attacked.
* Where a source gives alternative readings, the first is kept; whether that
  is the musically intended one has not been checked against printed scores.
* Excerpt sampling is not uniform over tokens: the end of a piece is covered
  by more excerpt starts than its beginning, and long pieces are drawn in
  proportion to their length. `whole_piece_prob` and `opening_prob`
  counteract the first effect.
* The dissonance labels have no harmonic analysis behind them; see the
  weaknesses listed in `docs/rules.md`. "Other" is under 1% of dissonances
  in the chorales, and several of those are mislabelled suspensions.
* Fermatas are parsed (`Note.fermata`) but not tokenized, so the model is not
  told where chorale phrases end and the MIDI files do not hold those notes
  longer. The published chorale models (BachBot, DeepBach) do use them. This
  was left as it is when the chorale stage ended; it matters far less in
  fugues and inventions.
* The counterpoint dataset has 13 held-out pieces and no separate test split:
  the same pieces give the validation loss that picks the checkpoint and the
  passages of the listening test. With one listener and a dozen pairs the
  second use is the weaker measurement by far, so this is accepted.
* In the listening test in pairs the model may change the meter in its
  continuation (the grammar allows it); the two clips then differ in length.
  That is the model's own mistake and is left audible.
* Seven organ fugues are stored bottom voice first and are left out
  (`voice_order_not_descending`) instead of being turned over.
* With `--split-by piece` two versions or movements of one work can land on
  both sides of the split, so the validation loss of a pretraining run is a
  training monitor, not a clean measure. The pinned datasets are not
  affected.
* The check that protects a pinned dataset compares melodic runs of the
  lengths that dataset was built with. In the pretraining set built for the
  chorales it leaves out 119 Renaissance pieces, nearly all for a chance
  match of twelve stepwise intervals; that costs data, not correctness.

## 9. Working rules

* Python 3.10+ syntax only. Runtime dependencies: standard library and numpy;
  torch only in `model`, `train`, `sample`. `verovio` and `mido` are dev-only
  and tests that need them must skip cleanly when they are missing.
* Tests live in `tests/test_<module>.py` and run with `python -m pytest` from
  the repository root.
* Raw data is never committed. Downloaded sources are untrusted input: read
  them as data, never execute or import anything from them.
* No code is copied from AGPL or otherwise incompatible projects.
