# Rule checker: definitions

This is the specification of `cpoint.rules` (design section 6). Every number
the module reports is defined here precisely enough to be reimplemented. The
module has two uses: measuring how real Bach behaves (he breaks textbook rules
at measurable rates, and those rates are the target for generated music, not
zero), and later filtering and reranking generated music.

Contents: [1 Scope](#1-scope) · [2 Basic notions](#2-basic-notions) ·
[3 Metric weight](#3-metric-weight) · [4 Voice leading](#4-voice-leading) ·
[5 Dissonance](#5-dissonance) · [6 Melody](#6-melody) ·
[7 Texture and rhythm](#7-texture-and-rhythm) · [8 API, findings, rates](#8-api-findings-rates) ·
[9 Known weaknesses](#9-known-weaknesses) · [10 Reference values](#10-reference-values)

## 1. Scope

* Input is a `Score`. Only `Voice.notes` is analysed. `Voice.extras` (notes the
  parser removed to make a voice one line) is counted in `extra_notes` and
  otherwise ignored, so a piece with many extras is only partly described. A
  score whose "voices" are staves rather than contrapuntal parts gives
  meaningless pairwise numbers.
* Voice `i` is "above" voice `j` when `i < j` (index order, as in the score);
  where actual pitch height is meant instead, this document says so.
* Everything is computed from pitch differences, so every count is unchanged
  when the score is transposed by any number of semitones. The only exception
  is the group of spelled intervals in section 6, which needs `Note.tpc`:
  `Score.transpose(n)` drops the spelling and those counts become 0, while
  `Score.transpose(n, tpc_shift)` keeps them.
* The same definitions apply to any number of voices. With one voice all
  pairwise counts are 0. Nothing depends on the key, on `Score.keys` or on
  ornaments. `Note.fermata` is used for two sub-counts only (section 4.2).
* Spelling is never used for vertical intervals: generated music has none
  (the tokenizer does not encode it), and the two must be measured alike.
* Time is exact. A count is an integer, a duration is in quarter notes; both
  are returned as `float`.

## 2. Basic notions

**Slice.** The piece is cut exactly as `Score.slices()` cuts it: at every time
a voice starts or stops a note, plus 0 and the end. In a slice every voice
either sounds one note or rests. A voice *has an onset* in a slice if its note
begins at the start of the slice.

**Pair segment.** For two voices, a maximal run of consecutive slices in which
neither of the two starts or stops a note. Consecutive pair segments touch. A
repeated note starts a new segment.

**Connected notes.** Two consecutive notes of a voice are *connected* if the
rest between them is at most one beat long, a beat being that of the bar in
which the second note begins (section 3). No rest at all is the common case.

**Melodic motion.** Between two notes of a voice, `d` semitones apart:
*repetition* (`d = 0`), *step* (`|d|` is 1 or 2), *leap* (`|d| >= 3`).

**Interval class.** For two sounding pitches, `i = |p - q| mod 12`:

| `i` | 0 | 1, 2 | 3, 4 | 5 | 6 | 7 | 8, 9 | 10, 11 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| class | octave/unison | second | third | fourth | tritone | fifth | sixth | seventh |

A *perfect fifth* is `i = 7` (so a twelfth counts), an *octave or unison* is
`i = 0`, a *unison* is `p = q`. Without spelling an augmented second cannot be
told from a minor third; it counts as a third.

## 3. Metric weight

`metric_weight(meter, pos) -> int` gives the strength of the position `pos`
(quarters from the start of the nominal measure, as returned by
`Score.metric_position`) in a bar with `meter = (n, d)`:

| value | constant | meaning |
| --- | --- | --- |
| 4 | `DOWNBEAT` | `pos = 0` |
| 3 | `STRONG_BEAT` | the beat that begins the second half of a bar with an even number (at least 4) of beats |
| 2 | `BEAT` | any other beat |
| 1 | `OFFBEAT` | first division of the beat |
| 0, -1, ... | | one lower for every further division |

Let the unit be `u = 4/d` quarters. The meter is *compound* if `n` is a
multiple of 3 and at least 6 (6/8, 9/8, 12/8, 6/4, 12/16 ...); then a beat is
`b = 3u` and the bar has `n/3` beats. Otherwise it is *simple*: `b = u` and
the bar has `n` beats (so the beat of 3/2 and 2/2 is a half note, of 2/1 a
whole note, of 3/8 an eighth). `beat_length(meter)` returns `b`.

1. `pos` is reduced modulo the nominal bar length `n*u` (over-long bars wrap).
2. `pos = 0`: 4.
3. `pos` is a multiple of `b`: 3 if the bar has an even number `B >= 4` of
   beats and `pos = (B/2)*b`; otherwise 2.
4. Otherwise, simple meter: write `(pos mod b)/b` in lowest terms as `a/c`;
   the weight is `2 - Ω(c)`, where `Ω(c)` is the number of prime factors of
   `c` counted with multiplicity. Halves of the beat get 1, quarters 0,
   eighths -1; triplet thirds 1, sixths 0.
5. Otherwise, compound meter: 1 if `pos` is a multiple of `u`; else write
   `(pos mod u)/u` as `a/c` and the weight is `1 - Ω(c)`.

An unknown meter (`None`, or a non-positive number in it) is treated as
quarter-note beats with a downbeat at position 0 only, and `pos` is not
reduced. `metric_weight_at(score, t)` applies the function to a time of a
piece; a time at or after the end of the piece is measured in the last bar.

| meter | weights |
| --- | --- |
| 4/4 | quarters 4 2 3 2; eighths between them 1; sixteenths 0 |
| 3/4 | quarters 4 2 2; eighths 1 |
| 2/2 | halves 4 2; the other quarters 1; eighths 0 |
| 3/2 | halves 4 2 2; the other quarters 1; eighths 0 |
| 2/1 | wholes 4 2; the other halves 1; quarters 0 |
| 6/8 | dotted quarters 4 2; the other eighths 1; sixteenths 0 |
| 9/8, 12/8 | dotted quarters 4 2 2 and 4 2 3 2 |
| pickup of one quarter in 4/4 | the pickup is position 3: weight 2 |

Two attributes of an event at time `t` are derived from the weight:
*on a beat* means weight >= 2; *accented* is relative and defined in 5.4.

## 4. Voice leading

Everything in this section is computed for every pair of voices `i < j` that
both contain at least one note (`voice_pairs`), from the pair's segments. In
a segment where both sound, `p` is the pitch of voice `i` and `q` of voice `j`.

`voice_pair_sounding_time`: total length of the segments in which both voices
sound, summed over pairs.

### 4.1 Motions

A **motion** is two consecutive pair segments in both of which both voices
sound, where at least one voice has a different pitch in the second. Its time
is the start of the second segment. With `da`, `db` the pitch changes of the
two voices:

| type | condition | key |
| --- | --- | --- |
| oblique | exactly one of `da`, `db` is 0 (a held or repeated note against a moving one) | `motion_oblique` |
| contrary | `da` and `db` have opposite signs | `motion_contrary` |
| parallel | same sign, and the interval class is the same before and after | `motion_parallel` |
| similar | same sign, and the interval class changes | `motion_similar` |

`voice_pair_motions` is their total. A major third followed by a minor third
is parallel motion. Two voices that both repeat their notes make no motion.

### 4.2 Perfect intervals in succession

For a motion from interval `p0/q0` to `p1/q1`:

| key (also a finding) | condition |
| --- | --- |
| `parallel_fifths` | same sign of `da`, `db`; perfect fifth before and after |
| `parallel_octaves` | same sign; octave or unison before and after; not both unisons |
| `parallel_unisons` | same sign; unison before and after |
| `contrary_fifths` | opposite signs; perfect fifth before and after (fifth to twelfth, or back) |
| `contrary_octaves` | opposite signs; octave or unison before and after |

`parallel_fifths_after_fermata` and `parallel_octaves_after_fermata` count the
subset in which a note of the first interval carries a fermata (a new phrase
begins). They are part of the main counts, not removed from them.

### 4.3 Direct fifths and octaves

A motion of the pair `(i, j)` is an **outer-pair motion** (`outer_pair_motions`)
if, in the first slice of its second segment, `i` is the lowest-numbered voice
that sounds and `j` the highest-numbered one.

`direct_fifths`: an outer-pair motion of type *similar* whose second interval
is a perfect fifth and in which voice `i` moves by leap (`|da| >= 3`).
`direct_octaves`: the same with the second interval an octave (`i = 0`, not a
unison). A fifth reached from a fifth is parallel, not direct.

### 4.4 The same parallels across a rest or a short note

These are reported separately and are **not** included in 4.2.

*Across a rest.* Let `Z` be a pair segment in which both voices sound and
which follows a segment where at least one of them rests, and `X` the latest
earlier segment in which both sound. If the time between the end of `X` and
the start of `Z` is at most one beat (of the bar where `Z` starts) and at
least one voice has a different pitch in `Z` than in `X`, this is a
**rest-bridged motion** (`rest_bridged_motions`). It is
`parallel_fifths_across_rest` if both voices changed pitch in the same
direction and `X` and `Z` are both perfect fifths, `parallel_octaves_across_rest`
if both are octaves or unisons.

*Around a short note.* Let `X`, `Y`, `Z` be three consecutive pair segments in
all of which both voices sound, with `Y` shorter than one beat (of the bar
where `Z` starts), such that at least one voice has in `Y` a pitch different
from its pitch in `X` and from its pitch in `Z` (a note in between), and at
least one voice has a different pitch in `Z` than in `X`. This is an
**interrupted motion** (`interrupted_motions`). It is
`parallel_fifths_interrupted` if `X` and `Z` are perfect fifths, `Y` is not,
and both voices have changed pitch in the same direction from `X` to `Z`;
`parallel_octaves_interrupted` likewise for octaves or unisons. Its time is
the start of `Z`. Two fifths that are merely staggered (one voice moves early
and waits, 5-6-5) contain no note in between and are not counted. Fifths and
octaves by contrary motion are not searched for across rests or short notes.

### 4.5 Crossing and overlap

A segment in which both sound is **crossed** if `p < q` (the upper voice is
below the lower one; a unison is not a crossing).

* `voice_crossing_time`: total length of crossed segments.
* `voice_crossings`: number of crossed segments whose preceding pair segment
  is not crossed (either not both sounding, or not crossed, or there is none).
  The finding is placed at the start of the crossing.
* `voice_overlaps`: number of motions in which neither segment is crossed and
  `q1 > p0` or `p1 < q0`: one voice moves beyond the pitch the other has just
  left. Leaving a unison in similar motion is therefore always an overlap.

All pairs are examined, not only neighbouring voices.

## 5. Dissonance

### 5.1 Dissonant intervals

In a slice, two sounding voices with pitches `p >= q` and `i = (p - q) mod 12`
are **dissonant** if `i` is 1, 2, 10 or 11 (seconds, sevenths), or 6
(tritone), or if `i = 5` (perfect fourth) and `q` is the lowest pitch sounding
in the slice. A fourth with any voice sounding below its lower note is
consonant; so is everything else.

`dissonant_pair_time`: the length of each slice, counted once for every
dissonant pair in it.

### 5.2 Which note is the dissonant one

A **new clash** is a slice `k` (starting at time `t`) and a pair of voices that
is dissonant in it, where at least one of the two has an onset at `t`, unless
both voices sounded the same two pitches in slice `k-1` and were already
dissonant there. Every new clash is attributed to one of its two notes. A note
is recorded as a **dissonant note** at most once: at the first clash attributed
to it. That clash gives the *time of the dissonance* `t` (which is later than
the note's own onset for a suspension) and the *partner* voice. Attributing a
later clash to a note already recorded adds nothing.

Slices are processed in time order; within a slice first the clashes in which
only one note arrives, then those in which both do. A note that arrives at `t`
is always classified (5.3) against the voice, among those it has a new clash
with at `t`, that gives it the lowest rank (defined in (b)); that voice is its
partner. A held note is classified against the mover of the clash.

*Terms.* The **run** of a note is the note together with the repetitions of
its pitch that follow it without any rest. A note or run is *left* by the next
note of the voice if that note is connected (section 2): by repetition, step
or leap; it is left *by nothing* otherwise. A clash between a note and a
voice **lasts until** time `e` if that voice sounds and is dissonant with the
note's pitch in every slice from `t` up to `e`.

**(a) One note arrives, the other is already sounding** (mover `m`, holder
`h`). The holder is *suspension-like* if its run is left by step and the
clash between `h` and the mover's voice lasts until the end of that run. Let
`R` be the onset of the note that leaves the run.

1. Not suspension-like: the clash is attributed to `m`.
2. Suspension-like, and `h` is already a recorded dissonant note or
   `weight(t) > weight(R)`: attributed to `h`.
3. Suspension-like, otherwise (the dissonance is not stronger than its
   resolution): if `m` is already recorded, nothing happens; else by the
   category of `m`:
   * passing, neighbour, anticipation: `m`;
   * other: `h`;
   * any other category (appoggiatura, escape, cambiata: a leap on one side;
     or a repeated note that is itself a suspension or retardation): `m` if
     `weight(t) < weight(R)` and `m` is not the lowest sounding pitch of the
     slice; otherwise `h`.

The clashes of a slice are taken in the order of their voice pairs `(i, j)`,
`i < j`, sorted by `i` and then `j`; the order matters only through "already
recorded".

So the note that moves is the usual culprit; a held note is blamed when it
goes on to resolve by step while the clash is still there, as a suspension
does. A bass is not taken for an escape tone or appoggiatura under a prepared
note.

**(b) Both notes arrive together.** Clashes one of whose notes is already
recorded (in (a) at this instant, or earlier as part of a run, 5.3) are
dropped as explained. Every arriving note `x` that still has a clash is
classified against each voice it has a new clash with at `t` (held ones
included), and the classification with the lowest *rank* is kept:

`rank = (category is not suspension/retardation, category is "other", end of the note or run, how it is left, -pitch, voice index)`

with "how it is left" ordered step down < step up < repetition < leap <
nothing. Then:

1. every arriving note whose best category is suspension or retardation is
   recorded, in rank order, if it still has an unexplained clash; its clashes
   are removed;
2. until no clash is left: among the notes of the remaining clashes, the one
   with the most remaining clashes is recorded (ties: lowest rank), and its
   clashes are removed.

So a note struck again that resolves like a suspension is preferred; otherwise
the fewest notes that explain all the clashes are chosen (the seventh of a
dominant seventh clashes with root and third and is the one dissonant note),
and between two equal candidates the one that leaves first, then the one that
steps down, then the higher one.

### 5.3 Categories

A dissonant note `n` at time `t` with partner voice `w` is classified from
three things.

* *Approach*: by the previous note of the voice if connected: repetition,
  step or leap; *none* otherwise.
* *End*: if the clash with `w` lasts until the end of the run of `n`, the
  whole run is one dissonance, its end is the end of the run, and the
  repetitions inside it are not recorded again. Otherwise the end is the end
  of `n` itself.
* *Leaving*: how the note (or run) is left, and at what time `R` the next
  note begins (`R` = the end if it is left by nothing).

`n` is **prepared** if it began before `t`, or if it is approached by
repetition.

| category | key | condition |
| --- | --- | --- |
| suspension | `diss_suspension` | prepared; left by step down; the clash lasts until the end |
| retardation | `diss_retardation` | prepared; left by step up; the clash lasts until the end |
| passing tone | `diss_passing` | not prepared; approached by step, left by step in the same direction |
| neighbour tone | `diss_neighbour` | not prepared; approached by step, left by step in the opposite direction |
| appoggiatura | `diss_appoggiatura` | not prepared; approached by leap or by nothing (after a rest), left by step |
| escape tone | `diss_escape` | not prepared; approached by step, left by leap in the opposite direction |
| cambiata-like | `diss_cambiata` | not prepared; approached by step, left by a leap of 3 or 4 semitones in the same direction, and the note after that leap is connected and a step back (opposite to the leap) |
| anticipation | `diss_anticipation` | not prepared; left by repetition, and `weight(t) < weight(R)` |
| other | `diss_other` | everything else |

Notes: the preparation need not be consonant (a chord seventh that is held
and resolves down is a suspension here). Metric position is part of the
definition of the anticipation only. "Appoggiatura" therefore includes the
unaccented leap-then-step figure (incomplete neighbour); accent is reported
separately.

### 5.4 Counts

`dissonant_notes` is the number of recorded dissonant notes; the nine
category keys sum to it. For each of them:

* **accented**: `weight(t) > weight(R)`, the dissonance is metrically stronger
  than what follows it. `dissonances_accented`, and per category
  `diss_<category>_accented` (`diss_passing_accented`, `diss_neighbour_accented`,
  `diss_suspension_accented`, `diss_retardation_accented`,
  `diss_anticipation_accented`, `diss_appoggiatura_accented`,
  `diss_escape_accented`, `diss_cambiata_accented`, `diss_other_accented`).
  `dissonances_accented_not_susp_app`: accented and neither suspension nor
  appoggiatura.
* **metric level of `t`**: `dissonances_downbeat` (4), `dissonances_strong_beat`
  (3), `dissonances_beat` (2), `dissonances_offbeat` (1 or less); these four
  sum to `dissonant_notes`. `dissonances_on_beat` is the sum of the first
  three.
* `dissonances_on_beat_not_susp_app`: on a beat and neither suspension nor
  appoggiatura. This is the "strong-beat dissonance that is not a suspension
  or appoggiatura"; "strong" means on any beat, and the per-level counts allow
  other thresholds.
* `dissonances_left_by_leap`: left by leap (any category: escape tones and
  cambiatas are included).
* `diss_other_arpeggiated`: category other, approached by leap and left by
  leap (a chord note of a dissonant harmony reached and left by skip).
* by the interval between the note and its partner at `t`:
  `dissonances_fourth` (5 semitones mod 12), `dissonances_tritone` (6),
  `dissonances_second_seventh` (the rest); they sum to `dissonant_notes`.

## 6. Melody

Per voice, over every pair of consecutive **connected** notes (a *melodic
interval*, `d` semitones, signed). Pairs separated by a longer rest are not
intervals and break runs.

* `melodic_intervals` = `melodic_repeats` + `melodic_steps` + `melodic_leaps`.
* Histogram: `mel_same` (`d = 0`), `mel_up_1` ... `mel_up_12`, `mel_up_gt12`,
  `mel_down_1` ... `mel_down_12`, `mel_down_gt12`; they sum to
  `melodic_intervals`.
* `leaps_beyond_octave`: `|d| > 12`. `tritone_leaps`: `|d| = 6`.
  `seventh_leaps`: `|d|` is 10 or 11.
* Leap recovery. `leaps_fourth_or_more`: intervals with `|d| >= 5`.
  `leaps_with_continuation`: those followed by another melodic interval.
  `leaps_recovered`: those followed by a step in the opposite direction.
* Range. `range_voice_<i>`: highest minus lowest pitch of voice `i` in
  semitones; `voice_range_sum` their sum; `voices_with_notes` the number of
  voices that have notes; `has_voice_<i>` is 1 if voice `i` has notes.
* Runs. A run is a maximal series of consecutive melodic intervals in one
  direction; a repetition or a break ends it. `longest_run_voice_<i>`: the
  longest run of voice `i`, in intervals; `longest_run_sum` their sum.
  `direction_runs`: number of runs; `direction_run_intervals`: number of
  intervals in them (all non-zero intervals).

**Spelled intervals** (need `tpc`; skipped otherwise). A note's spelling is
used only if it agrees with its pitch (`7*tpc ≡ pitch mod 12`).
`spelled_intervals` counts the melodic intervals whose two notes both have a
usable spelling. For those, `Q = tpc(higher note) - tpc(lower note)` on the
line of fifths (for two notes of equal pitch, `Q = -|difference|`):

| `Q` | key |
| --- | --- |
| `>= 6` | `augmented_intervals`, split into: 6 `augmented_fourths`, 7 `chromatic_semitones` (augmented unison, C to C sharp), 9 `augmented_seconds`, anything else `other_augmented` |
| `<= -6` | `diminished_intervals`, split into: -6 `diminished_fifths`, -8 `diminished_fourths`, -9 `diminished_sevenths`, -10 `diminished_thirds`, anything else `other_diminished` |

`Q` ignores octaves, so an augmented ninth counts as an augmented second.
None of these counts exists for generated music, which has no spelling.

## 7. Texture and rhythm

* `pieces` (1), `voices`, `bars`, `notes`, `extra_notes`.
* `duration_quarters`: from 0 to the last event (the end of the last bar).
  `voice_quarters` = `duration_quarters` times the number of voices.
  `sounding_quarters`: sum of all note durations.
* Per voice `i`: `notes_voice_<i>` and `quarters_voice_<i>` (the piece's
  duration), for an onset density per voice.
* Note values: `notes_dur_<value>` is the number of notes of exactly that
  duration in quarters, written as an integer or a fraction (`notes_dur_1/2`
  eighths, `notes_dur_3/2` dotted quarters). Ties are already merged, so a
  quarter tied to a sixteenth is `notes_dur_5/4`.
* `time_voices_<k>`: total time during which exactly `k` voices sound.
* Rhythmic independence, over the slices in which at least two voices sound
  and at least one voice has an onset (`onset_slices`): `onset_slices_single`
  exactly one voice has an onset, `onset_slices_multi` two or more,
  `onset_slices_all` every sounding voice has one.

## 8. API, findings, rates

```python
check(score, rules=None)  -> list[Finding]     # events sorted by (time, rule, voices)
profile(score)            -> dict[str, float]  # every count above, for one piece
pool(profiles)            -> dict[str, float]  # key-wise sums
rates(profiles)           -> dict[str, float]  # pooled ratios; nan where the denominator is 0
analyze(score)            -> (findings, profile)  # both in one pass
RULES, RATES, FAMILY_RATES, PROFILE_KEYS, CATEGORIES
```

`PROFILE_KEYS` lists the keys every profile has; the families with `<...>` in
their names depend on the piece. `rates` sums each count over all pieces and
then divides, so pieces weigh by their size; a mean of per-piece rates is a
different number.

**Findings.** `RULES` maps each rule name to a description. A rule name is
also a profile key, and `profile(score)[rule]` equals the number of findings
of that rule. `Finding.time` is the time defined above (the arrival for
motions, the start of a crossing, the time of the dissonance, the onset of the
second note of a melodic interval). `Finding.voices` is `(i, j)` for a pair,
`(voice of the dissonant note, partner)` for a dissonance and `(v,)` for a
melodic event. `Finding.detail` names pitches from MIDI numbers with sharps
(it is not transposition invariant and not a spelling).

| rule | section |
| --- | --- |
| `parallel_fifths`, `parallel_octaves`, `parallel_unisons`, `contrary_fifths`, `contrary_octaves` | 4.2 |
| `direct_fifths`, `direct_octaves` | 4.3 |
| `parallel_fifths_across_rest`, `parallel_octaves_across_rest`, `parallel_fifths_interrupted`, `parallel_octaves_interrupted` | 4.4 |
| `voice_crossings`, `voice_overlaps` | 4.5 |
| `diss_other`, `dissonances_left_by_leap`, `dissonances_on_beat_not_susp_app` | 5.3, 5.4 |
| `leaps_beyond_octave`, `tritone_leaps`, `seventh_leaps`, `augmented_seconds` | 6 |

One dissonant note can produce up to three findings (unexplained, left by
leap, on a beat).

**Rates.** `RATES` maps each rate to `(numerator key, denominator key)`:

| rate | numerator | denominator |
| --- | --- | --- |
| `motion_parallel_share` | `motion_parallel` | `voice_pair_motions` |
| `motion_similar_share` | `motion_similar` | `voice_pair_motions` |
| `motion_contrary_share` | `motion_contrary` | `voice_pair_motions` |
| `motion_oblique_share` | `motion_oblique` | `voice_pair_motions` |
| `parallel_fifths_per_motion` | `parallel_fifths` | `voice_pair_motions` |
| `parallel_octaves_per_motion` | `parallel_octaves` | `voice_pair_motions` |
| `parallel_unisons_per_motion` | `parallel_unisons` | `voice_pair_motions` |
| `contrary_fifths_per_motion` | `contrary_fifths` | `voice_pair_motions` |
| `contrary_octaves_per_motion` | `contrary_octaves` | `voice_pair_motions` |
| `parallel_fifths_after_fermata_share` | `parallel_fifths_after_fermata` | `parallel_fifths` |
| `parallel_octaves_after_fermata_share` | `parallel_octaves_after_fermata` | `parallel_octaves` |
| `direct_fifths_per_outer_motion` | `direct_fifths` | `outer_pair_motions` |
| `direct_octaves_per_outer_motion` | `direct_octaves` | `outer_pair_motions` |
| `parallel_fifths_across_rest_per_rest_bridged_motion` | `parallel_fifths_across_rest` | `rest_bridged_motions` |
| `parallel_octaves_across_rest_per_rest_bridged_motion` | `parallel_octaves_across_rest` | `rest_bridged_motions` |
| `parallel_fifths_interrupted_per_interrupted_motion` | `parallel_fifths_interrupted` | `interrupted_motions` |
| `parallel_octaves_interrupted_per_interrupted_motion` | `parallel_octaves_interrupted` | `interrupted_motions` |
| `voice_crossing_time_share` | `voice_crossing_time` | `voice_pair_sounding_time` |
| `voice_crossings_per_pair_quarter` | `voice_crossings` | `voice_pair_sounding_time` |
| `voice_overlaps_per_motion` | `voice_overlaps` | `voice_pair_motions` |
| `dissonant_pair_time_share` | `dissonant_pair_time` | `voice_pair_sounding_time` |
| `dissonant_notes_per_note` | `dissonant_notes` | `notes` |
| `diss_passing_share` | `diss_passing` | `dissonant_notes` |
| `diss_neighbour_share` | `diss_neighbour` | `dissonant_notes` |
| `diss_suspension_share` | `diss_suspension` | `dissonant_notes` |
| `diss_retardation_share` | `diss_retardation` | `dissonant_notes` |
| `diss_anticipation_share` | `diss_anticipation` | `dissonant_notes` |
| `diss_appoggiatura_share` | `diss_appoggiatura` | `dissonant_notes` |
| `diss_escape_share` | `diss_escape` | `dissonant_notes` |
| `diss_cambiata_share` | `diss_cambiata` | `dissonant_notes` |
| `diss_other_share` | `diss_other` | `dissonant_notes` |
| `diss_other_arpeggiated_share` | `diss_other_arpeggiated` | `diss_other` |
| `dissonances_second_seventh_share` | `dissonances_second_seventh` | `dissonant_notes` |
| `dissonances_tritone_share` | `dissonances_tritone` | `dissonant_notes` |
| `dissonances_fourth_share` | `dissonances_fourth` | `dissonant_notes` |
| `diss_passing_accented_share` | `diss_passing_accented` | `diss_passing` |
| `diss_neighbour_accented_share` | `diss_neighbour_accented` | `diss_neighbour` |
| `diss_suspension_accented_share` | `diss_suspension_accented` | `diss_suspension` |
| `diss_appoggiatura_accented_share` | `diss_appoggiatura_accented` | `diss_appoggiatura` |
| `dissonances_downbeat_share` | `dissonances_downbeat` | `dissonant_notes` |
| `dissonances_strong_beat_share` | `dissonances_strong_beat` | `dissonant_notes` |
| `dissonances_beat_share` | `dissonances_beat` | `dissonant_notes` |
| `dissonances_offbeat_share` | `dissonances_offbeat` | `dissonant_notes` |
| `dissonances_on_beat_share` | `dissonances_on_beat` | `dissonant_notes` |
| `on_beat_not_susp_app_per_dissonance` | `dissonances_on_beat_not_susp_app` | `dissonant_notes` |
| `on_beat_not_susp_app_per_on_beat_dissonance` | `dissonances_on_beat_not_susp_app` | `dissonances_on_beat` |
| `on_beat_not_susp_app_per_note` | `dissonances_on_beat_not_susp_app` | `notes` |
| `dissonances_accented_share` | `dissonances_accented` | `dissonant_notes` |
| `accented_not_susp_app_per_dissonance` | `dissonances_accented_not_susp_app` | `dissonant_notes` |
| `dissonances_left_by_leap_share` | `dissonances_left_by_leap` | `dissonant_notes` |
| `melodic_steps_share` | `melodic_steps` | `melodic_intervals` |
| `melodic_leaps_share` | `melodic_leaps` | `melodic_intervals` |
| `melodic_repeats_share` | `melodic_repeats` | `melodic_intervals` |
| `leaps_beyond_octave_per_interval` | `leaps_beyond_octave` | `melodic_intervals` |
| `tritone_leaps_per_interval` | `tritone_leaps` | `melodic_intervals` |
| `seventh_leaps_per_interval` | `seventh_leaps` | `melodic_intervals` |
| `spelled_intervals_share` | `spelled_intervals` | `melodic_intervals` |
| `augmented_seconds_per_spelled_interval` | `augmented_seconds` | `spelled_intervals` |
| `chromatic_semitones_per_spelled_interval` | `chromatic_semitones` | `spelled_intervals` |
| `augmented_intervals_per_spelled_interval` | `augmented_intervals` | `spelled_intervals` |
| `diminished_intervals_per_spelled_interval` | `diminished_intervals` | `spelled_intervals` |
| `leap_recovery_rate` | `leaps_recovered` | `leaps_with_continuation` |
| `mean_voice_range` | `voice_range_sum` | `voices_with_notes` |
| `mean_longest_run` | `longest_run_sum` | `voices_with_notes` |
| `mean_run_length` | `direction_run_intervals` | `direction_runs` |
| `onsets_per_voice_quarter` | `notes` | `voice_quarters` |
| `onsets_per_sounding_quarter` | `notes` | `sounding_quarters` |
| `sounding_time_share` | `sounding_quarters` | `voice_quarters` |
| `onset_slices_single_share` | `onset_slices_single` | `onset_slices` |
| `onset_slices_multi_share` | `onset_slices_multi` | `onset_slices` |
| `onset_slices_all_share` | `onset_slices_all` | `onset_slices` |

The key families give further rates (`FAMILY_RATES`), one per key that occurs:

| rate | numerator | denominator |
| --- | --- | --- |
| `mel_<x>_share` | `mel_<x>` | `melodic_intervals` |
| `notes_dur_<value>_share` | `notes_dur_<value>` | `notes` |
| `time_voices_<k>_share` | `time_voices_<k>` | `duration_quarters` |
| `onsets_per_quarter_voice_<i>` | `notes_voice_<i>` | `quarters_voice_<i>` |
| `mean_range_voice_<i>` | `range_voice_<i>` | `has_voice_<i>` |
| `mean_longest_run_voice_<i>` | `longest_run_voice_<i>` | `has_voice_<i>` |

Per-voice rates pool by voice index, which is meaningful only across pieces
with the same layout (voice 0 of a chorale is the soprano).

**Corpus script.** `python -I scripts/rule_rates.py PARSED_DIR [--sources NAME ...]
[--match REGEX] [--out TSV] [--all] [--list RULE ...]` prints the pooled rates
per source, each with its numerator and denominator; `--out` writes one row
per piece with every profile key; `--list` prints the findings of the given
rules with piece and bar.

## 9. Known weaknesses

These are cases the definitions get wrong or only approximate. They apply
equally to the corpus and to generated music, so comparisons stay fair, but
the labels should not be read as a harmonic analysis.

* **No harmony.** Dissonance is purely intervallic. Every chord with a tritone
  or a seventh (dominant sevenths, diminished triads and sevenths) produces a
  dissonant note, and a chord note of such a harmony that is reached and left
  by leap is "other" (`diss_other_arpeggiated`); so is an arpeggiated six-four
  (a fourth against the lowest voice). In keyboard textures this is most of
  "other" and most of the dissonances left by leap.
* **Which of two notes.** With no harmonic context the choice in 5.2 is a
  heuristic. Known wrong or arbitrary outcomes: two voices that both arrive by
  step and leave by step at the same time (the one that steps down, then the
  higher one, is taken); a repeated note that then moves by step is taken as
  a re-struck suspension or retardation whenever the clash lasts until it
  moves, even if the other voice has an accented passing or neighbour note of
  the same length; in a tritone both of whose notes are prepared and resolve
  by step, the leading note that rises is sometimes recorded as a
  "retardation".
* **Ornamented resolutions.** A suspension whose resolution is delayed by an
  intervening note (a leap to another chord note, a turn) is not recognised:
  the held note is not suspension-like, the clash is attributed to the note
  that moved, and that note is often "other".
* **Suspensions are not checked for a consonant preparation or resolution.**
  Any held or repeated note that clashes and then moves down by step while
  still clashing is a suspension, including a chord seventh on a weak beat.
  `diss_suspension_accented` separates the classical ones.
* **Preparation and resolution may bridge a rest** of up to one beat, which is
  lenient for vocal music and useful for keyboard music.
* **Metric weight** knows nothing of tempo or harmonic rhythm. In triple
  meters beats 2 and 3 are equal; 5/4 and 7/8 have no strong beat; 24/16 is
  treated as eight beats; a piece notated in 4/4 but felt in 2 is treated as
  4/4. "On a beat" means the notated beat.
* **Interval classes use semitones.** Augmented seconds count as thirds,
  diminished fourths as thirds, augmented fourths and diminished fifths alike
  as tritones. Parallel motion from a diminished to a perfect fifth (6 to 7
  semitones) is "similar" and is not reported.
* **Direct fifths and octaves** are defined by voice index; a crossing of the
  outer voices is not taken into account. The exception some textbooks make
  for a step in the upper voice is built in, others (cadences, the bass
  leaping an octave) are not.
* **Voice overlap and crossing** are counted for all pairs, including pairs
  that are not neighbours; leaving a unison in similar motion always counts
  as an overlap.
* **Interrupted parallels** need exactly one pair segment in between; two
  short notes between the fifths, or a repeated note inside the middle
  segment, hide them.
* **Extras.** Notes in `Voice.extras` are invisible: a chord in one staff
  contributes one line only.
* **Rates of rare events** (parallel fifths) rest on a handful of cases per
  corpus; compare counts, not only ratios.

## 10. Reference values

Pooled over the parsed corpus as it stood when this file was written
(`scripts/rule_rates.py /home/claude/data/parsed --sources bach-370-chorales
bach-wtc bach-inventions`, and `--match 'wtc[12]f'` for the fugues). They
depend on the parser output; rerun the script rather than trusting this table.
`bach-wtc` as a whole is not shown: 38 of its 48 preludes are parsed as a
single voice with the rest in extras.

Rare events are given as count / denominator, the rest as pooled rates.

| | chorales (370) | WTC fugues (48) | inventions and sinfonias (30) |
| --- | --- | --- | --- |
| voice parts | 1480 | 166 | 75 |
| notes analysed | 84623 | 50869 | 17507 |
| notes in extras (ignored) | 0 | 209 | 5 |
| `parallel_fifths_per_motion` | 24 / 144745 | 6 / 64371 | 0 / 16229 |
| `parallel_octaves_per_motion` | 6 / 144745 | 28 / 64371 | 0 / 16229 |
| `contrary_fifths_per_motion` | 62 / 144745 | 13 / 64371 | 17 / 16229 |
| `contrary_octaves_per_motion` | 16 / 144745 | 13 / 64371 | 8 / 16229 |
| `direct_fifths_per_outer_motion` | 95 / 23666 | 65 / 23330 | 54 / 9759 |
| `direct_octaves_per_outer_motion` | 43 / 23666 | 35 / 23330 | 20 / 9759 |
| `parallel_fifths_across_rest_per_rest_bridged_motion` | 2 / 936 | 12 / 2992 | 1 / 505 |
| `parallel_octaves_across_rest_per_rest_bridged_motion` | 2 / 936 | 9 / 2992 | 2 / 505 |
| `parallel_fifths_interrupted_per_interrupted_motion` | 280 / 70712 | 180 / 47709 | 62 / 12700 |
| `parallel_octaves_interrupted_per_interrupted_motion` | 275 / 70712 | 169 / 47709 | 39 / 12700 |
| `voice_overlaps_per_motion` | 750 / 144745 | 179 / 64371 | 22 / 16229 |
| `parallel_fifths_after_fermata` | 8 | 0 | 0 |
| `voice_crossing_time_share` | 0.40% | 0.73% | 0.45% |
| `motion_parallel_share` | 12.1% | 9.5% | 9.9% |
| `motion_similar_share` | 11.8% | 7.4% | 8.8% |
| `motion_contrary_share` | 23.6% | 18.2% | 17.4% |
| `motion_oblique_share` | 52.5% | 65.0% | 63.9% |
| `dissonant_pair_time_share` | 12.7% | 25.2% | 27.4% |
| `dissonant_notes_per_note` | 19.2% | 29.2% | 25.1% |
| `diss_passing_share` | 58.4% | 44.2% | 40.7% |
| `diss_neighbour_share` | 13.0% | 17.8% | 14.7% |
| `diss_suspension_share` | 18.7% | 12.4% | 7.6% |
| `diss_retardation_share` | 1.5% | 2.0% | 2.1% |
| `diss_anticipation_share` | 2.6% | 1.2% | 1.1% |
| `diss_appoggiatura_share` | 3.6% | 11.1% | 13.9% |
| `diss_escape_share` | 1.4% | 5.8% | 9.1% |
| `diss_cambiata_share` | 0.056% | 0.44% | 0.93% |
| `diss_other_share` | 0.76% | 5.1% | 9.9% |
| `diss_other_arpeggiated_share` | 33.3% | 67.2% | 78.7% |
| `dissonances_fourth_share` | 14.6% | 20.3% | 26.4% |
| `dissonances_tritone_share` | 27.8% | 25.2% | 20.9% |
| `dissonances_on_beat_share` | 38.4% | 27.9% | 26.1% |
| `on_beat_not_susp_app_per_dissonance` | 18.6% | 15.8% | 18.0% |
| `on_beat_not_susp_app_per_on_beat_dissonance` | 48.4% | 56.4% | 68.8% |
| `dissonances_accented_share` | 31.6% | 42.1% | 39.9% |
| `accented_not_susp_app_per_dissonance` | 14.2% | 28.4% | 29.0% |
| `dissonances_left_by_leap_share` | 2.0% | 10.4% | 19.1% |
| `melodic_steps_share` | 64.9% | 67.8% | 59.6% |
| `melodic_leaps_share` | 21.3% | 28.2% | 37.7% |
| `melodic_repeats_share` | 13.7% | 4.0% | 2.7% |
| `tritone_leaps_per_interval` | 0.37% | 1.2% | 1.4% |
| `seventh_leaps_per_interval` | 0.094% | 0.94% | 1.8% |
| `leaps_beyond_octave_per_interval` | 0.051% | 0.29% | 0.37% |
| `augmented_seconds_per_spelled_interval` | 0.000% | 0.066% | 0.12% |
| `leap_recovery_rate` | 40.1% | 36.1% | 30.2% |
| `onset_slices_single_share` | 26.6% | 42.0% | 48.6% |
| `onset_slices_all_share` | 47.5% | 26.8% | 34.9% |
| `sounding_time_share` | 99.0% | 80.4% | 91.9% |
| `mean_voice_range` | 13.53 | 24.97 | 26.73 |
| `mean_longest_run` | 4.62 | 7.17 | 6.57 |
| `mean_run_length` | 1.80 | 1.87 | 1.82 |
| `onsets_per_voice_quarter` | 1.07 | 1.36 | 2.13 |

Readings that were checked by hand: the chorale parallel fifths include the
well-known ones of chorale 8 (soprano anticipation against the tenor) and 8 of
the 24 straddle a fermata; 27 of the 28 parallel octaves in the fugues are the
two passages of WTC I fugue 10 (E minor, bars 19-20 and 38-39) that Bach
wrote in octaves; no melodic augmented second occurs in the chorales (confirmed
by an independent count from the spelling).
