#!/usr/bin/env python3
"""Evaluate generated samples: copying, imitation, rule rates and shape.

    python -I scripts/evaluate_samples.py --samples SAMPLES.jsonl --dataset DATASET_DIR
           --parsed PARSED_DIR --out REPORT.md [--tsv PER_SAMPLE.tsv] [--top 30]

SAMPLES.jsonl has one JSON object per line with ``ids`` (token ids, the prefix
included) and optionally ``prefix`` (the token ids the sample was started
from) and ``index``. DATASET_DIR is a directory written by
``scripts/build_dataset.py``: the pieces marked ``train`` in its ``pieces.tsv``
are the reference set, those marked ``val`` or ``test`` the held-out set. Each
piece is loaded from ``PARSED_DIR/<piece_id>.json.gz``.

REPORT.md gets the headline (are any samples copied, how the rule rates
compare, how imitative the samples are) and then the tables; ``--tsv`` writes
one row per sample. Definitions: docs/evaluation.md.

Memorization is scored on the generated part of a sample only, from the first
column its prefix does not contain; the run over the whole sample is reported
next to it when the prefix holds music. A sample that cannot be decoded is
counted and listed, as is a reference piece that cannot be loaded.

--top N      rows of the per-sample table in the report (default 30; the TSV has all)
--retries N  attempts to load a parsed piece before giving up on it (default 5)
--wait S     seconds between those attempts (default 1.0)
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from fractions import Fraction

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from cpoint.util import replace_file, safe_console  # noqa: E402,F401

safe_console()

from cpoint import evalmetrics as E  # noqa: E402
from cpoint import rules, tokens  # noqa: E402
from cpoint.harmony import chord_profile, chord_rates  # noqa: E402
from cpoint.score import Score  # noqa: E402
from cpoint.texture import texture_profile, texture_rates  # noqa: E402

HELD_OUT_SPLITS = ("val", "test")
PROFILE_COLUMNS = (
    "voice_pair_motions", "parallel_fifths", "parallel_octaves", "outer_pair_motions", "direct_fifths",
    "direct_octaves", "dissonant_notes", "dissonances_on_beat_not_susp_app", "dissonances_left_by_leap",
    "melodic_intervals", "melodic_steps", "voice_crossings",
)


# --------------------------------------------------------------------------- input
def read_pieces(dataset_dir):
    """split -> piece ids, from DATASET_DIR/pieces.tsv (rows without a split are left out)."""
    path = os.path.join(dataset_dir, "pieces.tsv")
    splits = {}
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            split = (row.get("split") or "").strip()
            if split and row.get("piece_id"):
                splits.setdefault(split, []).append(row["piece_id"])
    return splits


def load_score(path, retries, wait):
    """A parsed score; the file may be in the middle of being rewritten, so failures are retried."""
    last = None
    for attempt in range(max(1, retries)):
        if attempt:
            time.sleep(wait)
        try:
            score = Score.load(path)
            score.validate()
            return score
        except Exception as exc:  # noqa: BLE001 - a half-written file fails in many ways
            last = exc
    raise RuntimeError("%s: %s" % (type(last).__name__, last))


def load_set(parsed_dir, piece_ids, retries, wait):
    scores, failed = [], []
    for pid in piece_ids:
        try:
            score = load_score(os.path.join(parsed_dir, pid + ".json.gz"), retries, wait)
        except RuntimeError as exc:
            failed.append((pid, str(exc)))
            continue
        score.piece_id = pid
        scores.append(score)
    return scores, failed


def read_samples(path):
    """One record per non-empty line: label, line number, ids, prefix length, or the reason it is unusable."""
    records = []
    with open(path, encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            if not line.strip():
                continue
            rec = {"line": lineno, "label": "line %d" % lineno, "ids": None, "prefix_len": 0,
                   "prefix_mismatch": False, "error": ""}
            records.append(rec)
            try:
                obj = json.loads(line)
            except ValueError as exc:
                rec["error"] = "not JSON: %s" % exc
                continue
            if not isinstance(obj, dict):
                rec["error"] = "not a JSON object"
                continue
            if isinstance(obj.get("index"), (int, str)) and not isinstance(obj.get("index"), bool):
                rec["label"] = "#%s" % obj["index"]
            ids = obj.get("ids")
            if not isinstance(ids, list) or not all(isinstance(x, int) and not isinstance(x, bool) for x in ids):
                rec["error"] = "no list of integer token ids under 'ids'"
                continue
            rec["ids"] = ids
            prefix = obj.get("prefix")
            if isinstance(prefix, list) and prefix:
                if ids[:len(prefix)] == prefix:
                    rec["prefix_len"] = len(prefix)
                else:
                    rec["prefix_mismatch"] = True
    return records


# --------------------------------------------------------------------------- evaluation
def evaluate_reference(scores, index=None):
    """Profile, shape and imitation of real pieces; memorization too when an index is given."""
    out = []
    for score in scores:
        item = {"score": score, "profile": rules.profile(score), "shape": E.shape(score),
                "imit": E.imitation(score)}
        if index is not None:
            item["mel"] = index.melodic(score)
            item["poly"] = index.polyphonic(score)
        out.append(item)
    return out


def rank_samples(ok, held):
    """Place each evaluated sample in the held-out distribution of the two run lengths."""
    held_mel = [h["mel"].length for h in held]
    held_poly = [h["poly"].length for h in held]
    for r in ok:
        r["mel_pct"] = E.percentile_rank(r["mel"].length, held_mel)
        r["poly_pct"] = E.percentile_rank(r["poly"].length, held_poly)
        r["mel_above"] = bool(held_mel) and r["mel"].length > max(held_mel)
        r["poly_above"] = bool(held_poly) and r["poly"].length > max(held_poly)


def evaluate_sample(rec, index):
    """Fill a sample record with its metrics; sets rec['error'] and rec['status'] instead of raising."""
    rec["status"] = "undecodable"
    if rec["ids"] is None:
        return
    ids = rec["ids"]
    rec["tokens"] = len(ids)
    try:
        score = tokens.decode(ids, piece_id=rec["label"])
    except Exception as exc:  # noqa: BLE001 - anything the decoder rejects is an undecodable sample
        rec["error"] = "%s: %s" % (type(exc).__name__, exc)
        return
    rec["status"] = "failed"
    try:
        rec["eos"] = E.ends_with_eos(ids)
        columns, start = E.prefix_boundary(ids, rec["prefix_len"])
        rec["prefix_columns"] = columns
        rec["generated_from"] = start
        if start is None:
            start = score.duration                      # nothing was generated
        t0 = time.perf_counter()
        rec["mel"] = index.melodic(score, start=start)
        rec["poly"] = index.polyphonic(score, start=start)
        rec["mem_seconds"] = time.perf_counter() - t0
        if columns:
            rec["mel_whole"] = index.melodic(score)
            rec["poly_whole"] = index.polyphonic(score)
        rec["imit"] = E.imitation(score)
        rec["profile"] = rules.profile(score)
        rec["shape"] = E.shape(score)
        rec["score"] = score
        rec["status"] = "ok"
    except Exception as exc:  # noqa: BLE001 - reported per sample, never a crash of the whole run
        rec["error"] = "evaluation failed, %s: %s" % (type(exc).__name__, exc)


# --------------------------------------------------------------------------- formatting
def num(x):
    """A count or a duration: an integer where it is one."""
    if x is None or (isinstance(x, float) and x != x):
        return "-"
    if isinstance(x, Fraction):
        x = float(x)
    if float(x) == int(x) and abs(x) < 1e15:
        return str(int(x))
    return "%.6g" % x


def dec(x, digits=2):
    if x is None or (isinstance(x, float) and x != x):
        return "-"
    text = "%.*f" % (digits, float(x))
    return text.rstrip("0").rstrip(".") if "." in text else text


def pct(x):
    if x is None or x != x:
        return "-"
    if x == 0:
        return "0%"
    a = abs(x)
    if a < 0.001:
        return "%.3f%%" % (100 * x)
    if a < 0.1:
        return "%.2f%%" % (100 * x)
    return "%.1f%%" % (100 * x)


def plural(n, word):
    """'1 slice', '2 slices', '1.5 quarters'."""
    text = dec(n) if isinstance(n, (float, Fraction)) else str(n)
    return "%s %s" % (text, word if text == "1" else word + "s")


def seconds(x):
    return "%.1f ms" % (1000 * x) if x < 0.1 else "%.2f s" % x


def rate_text(row, value):
    if value != value:
        return "-"
    return pct(value) if row.kind == "proportion" else "%.3g" % value


def ratio_text(x):
    if x != x:
        return "-"
    if math.isinf(x):
        return "inf"
    return "%.2f" % x if x < 100 else "%.0f" % x


def md_table(header, rows, right=()):
    """A Markdown table; ``right`` lists the indices of right-aligned columns."""
    def cell(x):
        return str(x).replace("|", "\\|").replace("\n", " ")
    lines = ["| " + " | ".join(header) + " |",
             "| " + " | ".join("---:" if i in right else "---" for i in range(len(header))) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(cell(c) for c in row) + " |")
    return "\n".join(lines)


def spread(s, digits=1):
    """median [min - max] of a summary dict."""
    if not s["n"]:
        return "-"
    return "%s [%s - %s]" % (dec(s["median"], digits), dec(s["min"], digits), dec(s["max"], digits))


def short_names(piece_ids):
    """Display names: the last path component where that is unambiguous."""
    base = [pid.rsplit("/", 1)[-1] for pid in piece_ids]
    if len(set(base)) == len(base):
        return dict(zip(piece_ids, base))
    return {pid: pid for pid in piece_ids}


def where_text(match, names):
    if not match.length:
        return "-"
    parts = [names.get(match.piece_id, match.piece_id)]
    if match.ref_voice is not None:
        parts.append("voice %d" % match.ref_voice)
    parts.append("bar %s" % match.ref_bar)
    return " ".join(parts)


def entries_text(imit):
    parts = []
    for e in imit.entries:
        text = "%d:%s" % (e.voice, e.kind)
        if e.interval is not None:
            text += "%+d" % e.interval
        parts.append(text)
    return " ".join(parts)


# --------------------------------------------------------------------------- report
def build_report(args, records, train, held, failed_loads, timings):
    ok = [r for r in records if r["status"] == "ok"]
    bad = [r for r in records if r["status"] != "ok"]
    names = short_names([t["score"].piece_id for t in train])
    held_mel = [h["mel"].length for h in held]
    held_poly = [h["poly"].length for h in held]
    mel_sum, poly_sum = E.summary(held_mel), E.summary(held_poly)
    with_prefix = [r for r in ok if r["prefix_columns"]]
    rows = E.compare_rates([r["profile"] for r in ok], [t["profile"] for t in train])
    calib = E.compare_rates([h["profile"] for h in held], [t["profile"] for t in train]) if held else []
    imit_s = E.pool_imitation(r["imit"] for r in ok)
    imit_t = E.pool_imitation(t["imit"] for t in train)
    imit_h = E.pool_imitation(h["imit"] for h in held)
    shape_s = E.shape_summary([r["shape"] for r in ok])
    shape_t = E.shape_summary([t["shape"] for t in train])
    n_eos = sum(1 for r in ok if r["eos"])

    out = []
    add = out.append
    add("# Sample evaluation")
    add("")
    add(md_table(["", ""], [
        ["samples", "`%s`: %s, %d decoded and evaluated, %d not"
         % (args.samples, plural(len(records), "record"), len(ok), len(bad))],
        ["ended with `EOS`", "%d of %d evaluated samples" % (n_eos, len(ok))],
        ["dataset", "`%s`" % args.dataset],
        ["reference set", "%d pieces marked `train`" % len(train)],
        ["held-out set", "%d pieces marked `%s`" % (len(held), "` or `".join(HELD_OUT_SPLITS))],
        ["parsed scores", "`%s`%s" % (args.parsed, "; listed pieces that could not be loaded: %d" % len(failed_loads)
                                      if failed_loads else "")],
    ]))
    add("")
    add("Definitions of every number: `docs/evaluation.md`. All metrics are unchanged by transposition.")
    add("")

    # ---------------------------------------------------------------- headline
    add("## Headline")
    add("")
    if not ok:
        add("No sample could be evaluated; see the list at the end.")
        add("")
    else:
        # copying
        suspects = [r for r in ok if r["mel_above"] or r["poly_above"]]
        if not held:
            add("**Copying.** There is no held-out set to compare with, so the runs below have no reference "
                "distribution. Longest melodic run shared with a training piece: %d intervals; longest polyphonic "
                "run: %d slices." % (max(r["mel"].length for r in ok), max(r["poly"].length for r in ok)))
        else:
            n_mel = sum(1 for r in ok if r["mel_above"])
            n_poly = sum(1 for r in ok if r["poly_above"])
            n_mel90 = sum(1 for r in ok if r["mel"].length > mel_sum["p90"])
            n_poly90 = sum(1 for r in ok if r["poly"].length > poly_sum["p90"])
            top_m = max(ok, key=lambda r: r["mel"].length)
            top_p = max(ok, key=lambda r: r["poly"].length)
            lead = ("No sample shares a longer run with a training piece than real held-out pieces do."
                    if not suspects else
                    "Samples that share a longer run with a training piece than any held-out piece does: %d of %d "
                    "(%s)." % (len(suspects), len(ok), ", ".join(r["label"] for r in suspects[:20])
                               + (" ..." if len(suspects) > 20 else "")))

            def longest(r, key, unit):
                m = r[key]
                text = "%s (%s) in sample %s, percentile %s" % (plural(m.length, unit), plural(m.quarters, "quarter"),
                                                               r["label"], dec(r[key + "_pct"], 0))
                return text + (", found in %s" % where_text(m, names) if m.length else "")

            add("**Copying.** %s Polyphonic (all voices at once): %d of %d samples above the held-out maximum of "
                "%s, %d above the held-out 90th percentile (%s); longest run in a sample: %s. Melodic (one voice): "
                "%d of %d samples above the held-out maximum of %s, %d above the 90th percentile (%s); longest run "
                "in a sample: %s."
                % (lead, n_poly, len(ok), plural(int(poly_sum["max"]), "slice"), n_poly90, dec(poly_sum["p90"], 1),
                   longest(top_p, "poly", "slice"),
                   n_mel, len(ok), plural(int(mel_sum["max"]), "interval"), n_mel90, dec(mel_sum["p90"], 1),
                   longest(top_m, "mel", "interval")))
        add("")
        # rule rates
        head = [r for r in rows if r.headline]
        marked = [r for r in head if r.flag in ("+", "++", "-", "--")]
        strong = [r for r in marked if len(r.flag) == 2]
        unknown = [r for r in head if r.flag == "?"]
        text = ("**Rule rates.** Headline rates that differ from the reference by more than the counts can "
                "explain: %d of %d (%d by a factor of at least 1.5 even at the limits of their intervals)"
                % (len(marked), len(head), len(strong)))
        if unknown:
            text += "; not assessable: %d" % len(unknown)
        text += "."
        if marked:
            text += " Marked: " + "; ".join(
                "`%s` %s against %s" % (r.name, rate_text(r, r.sample_rate), rate_text(r, r.ref_rate))
                for r in marked) + "."
        if calib:
            n_cal = sum(1 for r in calib if r.flag in ("+", "++", "-", "--"))
            text += (" For scale: with the %d held-out real pieces in place of the samples, the same test marks "
                     "%d of %d rates." % (len(held), n_cal, len(calib)))
        add(text)
        add("")
        # imitation
        add("**Imitation.** %s of the notes of the samples lie in a figure that another voice imitates within "
            "%s quarters (median per sample %s); in the reference pieces it is %s (median %s)%s. Voices that enter "
            "later with the opening figure of an earlier voice: %d of %d possible in the samples, %d of %d in the "
            "reference."
            % (pct(imit_s["share"]), num(E.IMITATION_WINDOW), pct(imit_s["median_share"]), pct(imit_t["share"]),
               pct(imit_t["median_share"]),
               ", in the held-out pieces %s" % pct(imit_h["share"]) if held else "",
               imit_s["entries_imitative"], imit_s["entries_possible"],
               imit_t["entries_imitative"], imit_t["entries_possible"]))
        add("")
        if n_eos < len(ok):
            add("Evaluated samples that do not end with `EOS`: %d of %d. They were cut off, so their length says "
                "nothing about the model, the last bar is filled up to its nominal end, and whatever the model does "
                "at endings is missing from every number here." % (len(ok) - n_eos, len(ok)))
            add("")

    # ---------------------------------------------------------------- memorization
    add("## 1. Memorization")
    add("")
    add("Longest run shared with any training piece. *Melodic*: consecutive (interval, inter-onset time) pairs in "
        "one voice, found in one voice of a training piece. *Polyphonic*: consecutive slices equal in all voices at "
        "once, up to one common transposition. The percentile says where the run length falls among the same "
        "statistic of the held-out real pieces (mid-rank: 50 is the held-out median).")
    add("")
    if with_prefix:
        add("Runs are measured on the generated part of each sample, from the first column its prefix does not "
            "completely contain. Samples whose prefix holds music (at least one complete column): %d of %d; for them "
            "the run over the whole sample, prefix included, is given in the last two columns."
            % (len(with_prefix), len(ok)))
    else:
        add("Runs are measured on the generated part of each sample, from the first column its prefix does not "
            "completely contain. No evaluated sample has a prefix that reaches the first column, so nothing was "
            "excluded here.")
    mism = sum(1 for r in ok if r["prefix_mismatch"])
    if mism:
        add("")
        add("Samples whose `prefix` is not the beginning of their `ids`, scored whole: %d." % mism)
    add("")
    if held:
        add("Held-out reference distribution (%d pieces against the %d training pieces):" % (len(held), len(train)))
        add("")
        hrows = []
        for label, values in (
                ("melodic run, intervals", held_mel),
                ("melodic run, quarters", [h["mel"].quarters for h in held]),
                ("melodic run, share of the voice", [h["mel"].fraction for h in held]),
                ("polyphonic run, slices", held_poly),
                ("polyphonic run, quarters", [h["poly"].quarters for h in held]),
                ("polyphonic run, share of the piece", [h["poly"].fraction for h in held]),
                ("intervals in the voice that holds the run", [h["mel"].available for h in held]),
                ("slices in the piece", [h["poly"].available for h in held])):
            s = E.summary(values)
            share = "share" in label
            fmt = pct if share else (lambda v: dec(v, 1))
            hrows.append([label, fmt(s["min"]), fmt(s["median"]), fmt(s["p90"]), fmt(s["max"])])
        add(md_table(["held-out pieces", "min", "median", "90th pct", "max"], hrows, right=(1, 2, 3, 4)))
        add("")
        add("A sample shorter than the held-out pieces has less room for a long run, so for short samples the "
            "percentile understates and the share of the voice or piece is the fairer number.")
        add("")
    if ok:
        order = sorted(ok, key=lambda r: (-r["poly_pct"] if r["poly_pct"] == r["poly_pct"] else 0,
                                          -r["poly"].length, -r["mel"].length, r["line"]))
        shown = order[:args.top]
        header = ["sample", "melodic run", "quarters", "of voice", "percentile", "found in",
                  "polyphonic run", "quarters", "of piece", "percentile", "found in"]
        if with_prefix:
            header += ["whole: melodic", "whole: polyphonic"]
        srows = []
        for r in shown:
            m, p = r["mel"], r["poly"]
            row = [r["label"],
                   "%d%s" % (m.length, " **>max**" if r["mel_above"] else ""), dec(m.quarters), pct(m.fraction),
                   dec(r["mel_pct"], 0), where_text(m, names),
                   "%d%s" % (p.length, " **>max**" if r["poly_above"] else ""), dec(p.quarters), pct(p.fraction),
                   dec(r["poly_pct"], 0), where_text(p, names)]
            if with_prefix:
                row += [str(r["mel_whole"].length) if "mel_whole" in r else "-",
                        str(r["poly_whole"].length) if "poly_whole" in r else "-"]
            srows.append(row)
        add(md_table(header, srows, right=(1, 2, 3, 4, 6, 7, 8, 9)))
        if len(order) > len(shown):
            add("")
            add("The %d samples with the highest polyphonic percentile of %d are shown%s."
                % (len(shown), len(order), "; the TSV has all" if args.tsv else ""))
        add("")

    # ---------------------------------------------------------------- imitation
    add("## 2. Imitation")
    add("")
    add("Share of notes inside a figure of %d intervals (%d notes) that also starts in another voice at a different "
        "time within %s quarters, with the same rhythm and the same interval sizes (any transposition). Repeated "
        "notes, trills and plain scale segments are not figures. *Exact* demands the same semitone intervals. "
        "*Entries*: voices whose first %d intervals repeat those of a voice that entered earlier, out of all "
        "voices but one per piece." % (E.IMITATION_N, E.IMITATION_N + 1, num(E.IMITATION_WINDOW), E.ENTRY_N))
    add("")
    irows = []
    for label, pool, items in (("samples", imit_s, [r["imit"] for r in ok]),
                               ("reference (train)", imit_t, [t["imit"] for t in train]),
                               ("held-out", imit_h, [h["imit"] for h in held])):
        if not pool["pieces"]:
            continue
        shares = E.summary([i.share for i in items if i.notes])
        intervals = " ".join("%d:%d" % kv for kv in sorted(pool["entry_intervals"].items())) or "-"
        irows.append([label, pool["pieces"], pool["notes"], pct(pool["share"]), pct(shares["median"]),
                      "%s - %s" % (pct(shares["min"]), pct(shares["max"])), pct(pool["share_exact"]),
                      "%d / %d" % (pool["entries_imitative"], pool["entries_possible"]),
                      "%d real, %d tonal" % (pool["entries_real"], pool["entries_tonal"]), intervals])
    add(md_table(["group", "pieces", "notes", "imitated (pooled)", "median per piece", "range per piece", "exact",
                  "entries", "of which", "entry intervals mod 12"], irows, right=(1, 2, 3, 4, 5, 6, 7)))
    add("")
    add("Entry intervals: semitones from the first note of the imitated voice to the first note of the entering "
        "voice, modulo 12, as `interval:count` (0 unison or octave, 7 a fifth above or fourth below, 5 a fourth "
        "above or fifth below).")
    add("")
    if ok:
        shown = sorted(ok, key=lambda r: (-(r["imit"].share if r["imit"].notes else 0), r["line"]))[:args.top]
        add(md_table(["sample", "notes", "imitated", "exact", "entries"],
                     [[r["label"], r["imit"].notes, pct(r["imit"].share), pct(r["imit"].share_exact),
                       entries_text(r["imit"])] for r in shown], right=(1, 2, 3)))
        if len(ok) > len(shown):
            add("")
            add("The %d most imitative samples of %d are shown." % (len(shown), len(ok)))
        add("")

    # ---------------------------------------------------------------- rule rates
    add("## 3. Rule rates")
    add("")
    add("Pooled rates of `cpoint.rules` (counts summed over the group, then divided; definitions in "
        "`docs/rules.md`): %s against %s. *Ratio* is the sample rate over the "
        "reference rate. *Mark*: `+` / `-` the sample rate is higher / lower and the 99 %% intervals of the two "
        "rates do not overlap; `++` / `--` they are apart by a factor of at least 1.5 even at their nearest "
        "limits; `?` not assessable (a zero denominator, or fewer than five samples for a rate that is not a "
        "proportion); empty: no difference the counts support. A proportion is never marked on fewer than five "
        "events in the group with the higher rate."
        % (plural(len(ok), "sample"), plural(len(train), "reference piece")))
    add("")

    def rate_rows(selection):
        return [[("`%s`" % r.name), rate_text(r, r.sample_rate), rate_text(r, r.ref_rate), ratio_text(r.ratio),
                 "%s / %s" % (num(r.sample_num), num(r.sample_den)), "%s / %s" % (num(r.ref_num), num(r.ref_den)),
                 r.flag] for r in selection]

    header = ["rate", "samples", "reference", "ratio", "sample counts", "reference counts", "mark"]
    add(md_table(header, rate_rows([r for r in rows if r.headline]), right=(1, 2, 3, 4, 5)))
    add("")
    add("Other rates:")
    add("")
    add(md_table(header, rate_rows([r for r in rows if not r.headline]), right=(1, 2, 3, 4, 5)))
    add("")
    add("Not compared, because generated music has neither spelling nor fermatas: %s."
        % ", ".join("`%s`" % n for n in sorted(E.NOT_FOR_GENERATED)))
    add("")

    # ---------------------------------------------------------------- shape
    add("## 4. Shape")
    add("")
    add("Median [min - max] over the pieces of each group; pitch range is highest minus lowest pitch of a voice in "
        "semitones; voice 0 is the top voice. The time shares are pooled (times summed, then divided).")
    add("")
    shrows = [["pieces", shape_s["pieces"], shape_t["pieces"]],
              ["ended with `EOS`", "%d of %d" % (n_eos, len(ok)), "complete pieces"],
              ["voices", " ".join("%d:%d" % kv for kv in sorted(shape_s["voices"].items())) or "-",
               " ".join("%d:%d" % kv for kv in sorted(shape_t["voices"].items())) or "-"],
              ["bars", spread(shape_s["bars"]), spread(shape_t["bars"])],
              ["quarters", spread(shape_s["quarters"]), spread(shape_t["quarters"])]]
    most = max(len(shape_s["notes_per_voice"]), len(shape_t["notes_per_voice"]))

    def at(seq, i):
        return spread(seq[i]) if i < len(seq) else "-"

    for i in range(most):
        shrows.append(["notes, voice %d" % i, at(shape_s["notes_per_voice"], i), at(shape_t["notes_per_voice"], i)])
    for i in range(most):
        shrows.append(["pitch range, voice %d" % i, at(shape_s["range_per_voice"], i),
                       at(shape_t["range_per_voice"], i)])
    for k in range(max(len(shape_s["sounding_share"]), len(shape_t["sounding_share"]))):
        shrows.append(["time with %s sounding" % plural(k, "voice"),
                       pct(shape_s["sounding_share"][k]) if k < len(shape_s["sounding_share"]) else "-",
                       pct(shape_t["sounding_share"][k]) if k < len(shape_t["sounding_share"]) else "-"])
    add(md_table(["", "samples", "reference (train)"], shrows, right=(1, 2)))
    add("")
    add("`voices` is `voice count:pieces`. Imitation, rule rates and shape describe each sample as a whole, a "
        "prefix included.")
    add("")

    # ---------------------------------------------------------------- chords and texture
    add("## 5. Chords and texture")
    add("")
    add("Pooled over the pieces of each group. *Chord share*: the share of the time with three or more voices "
        "sounding in which they form a triad or seventh chord (`cpoint.harmony`). The other rows say how the "
        "voices share the motion (`cpoint.texture`): a sampling temperature that is too low shows here, as block "
        "chords over a walking bass, before it shows anywhere else.")
    add("")
    groups = [[r["score"] for r in ok], [t["score"] for t in train], [h["score"] for h in held]]
    chords = [chord_rates([chord_profile(s) for s in g]) for g in groups]
    textures = [[texture_profile(s) for s in g] for g in groups]
    texture = [texture_rates(t) for t in textures]
    ctrows = [["chord share"] + [pct(c["chord_share"]) for c in chords],
              ["chord share, slices that begin on a beat"] + [pct(c["chord_share_on_beat"]) for c in chords],
              ["instants with a new note at which one voice moves alone"] + [pct(t["lone_move_share"]) for t in texture],
              ["of those, moves of the lowest voice"] + [pct(t["lone_moves_in_bass"]) for t in texture],
              ["notes of the top voice that last an eighth or less"] + [pct(t["top_short_share"]) for t in texture],
              ["intervals of the inner voices that are repeated notes"] + [pct(t["inner_repeat_share"]) for t in texture],
              ["pieces in which an upper voice is on one pitch for more than half of the piece"]
              + ["%d of %d" % (sum(p["static_pieces"] for p in t), len(t)) for t in textures]]
    add(md_table(["", "samples", "reference (train)", "held-out"], ctrows, right=(1, 2, 3)))
    add("")

    # ---------------------------------------------------------------- problems
    add("## 6. Samples not evaluated")
    add("")
    if bad:
        add(md_table(["sample", "line", "tokens", "status", "reason"],
                     [[r["label"], r["line"], r.get("tokens", "-"), r["status"], r["error"][:300]] for r in bad],
                     right=(1, 2)))
    else:
        add("None: every record was decoded and evaluated.")
    add("")
    if failed_loads:
        add("## 7. Reference pieces that could not be loaded")
        add("")
        add(md_table(["piece", "reason"], [[pid, err[:300]] for pid, err in failed_loads]))
        add("")
    add("---")
    add("")
    add("Timings: %s." % "; ".join("%s %s" % (label, seconds(t)) for label, t in timings))
    add("")
    return "\n".join(out)


# --------------------------------------------------------------------------- per-sample TSV
def q(x):
    """A time in quarters as an exact fraction string."""
    return "" if x is None else str(x)


def write_tsv(path, records):
    cols = (["sample", "line", "status", "error", "tokens", "prefix_tokens", "prefix_columns", "generated_from",
             "eos", "voices", "bars", "quarters", "notes",
             "mel_run", "mel_notes", "mel_quarters", "mel_available", "mel_percentile", "mel_above_heldout_max",
             "mel_sample_voice", "mel_sample_time", "mel_sample_bar", "mel_piece", "mel_ref_voice", "mel_ref_time",
             "mel_ref_bar",
             "poly_run", "poly_quarters", "poly_available", "poly_percentile", "poly_above_heldout_max",
             "poly_sample_time", "poly_sample_bar", "poly_piece", "poly_ref_time", "poly_ref_bar",
             "mel_run_whole", "poly_run_whole",
             "imitation_share", "imitation_share_exact", "imitated_notes", "entries_imitative", "entries_possible",
             "entries"] + list(PROFILE_COLUMNS))
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, delimiter="\t", lineterminator="\n")
        w.writerow(cols)
        for r in records:
            row = {"sample": r["label"], "line": r["line"], "status": r["status"],
                   "error": r["error"].replace("\t", " ").replace("\n", " "), "tokens": r.get("tokens", ""),
                   "prefix_tokens": r["prefix_len"]}
            if r["status"] == "ok":
                m, p, im, sh = r["mel"], r["poly"], r["imit"], r["shape"]
                row.update({
                    "prefix_columns": r["prefix_columns"], "generated_from": q(r["generated_from"]),
                    "eos": int(r["eos"]), "voices": sh["voices"], "bars": sh["bars"], "quarters": q(sh["quarters"]),
                    "notes": sum(sh["notes"]),
                    "mel_run": m.length, "mel_notes": m.notes, "mel_quarters": q(m.quarters),
                    "mel_available": m.available, "mel_percentile": dec(r["mel_pct"], 1),
                    "mel_above_heldout_max": int(r["mel_above"]),
                    "mel_sample_voice": "" if m.sample_voice is None else m.sample_voice,
                    "mel_sample_time": q(m.sample_time), "mel_sample_bar": "" if m.sample_bar is None else m.sample_bar,
                    "mel_piece": m.piece_id, "mel_ref_voice": "" if m.ref_voice is None else m.ref_voice,
                    "mel_ref_time": q(m.ref_time), "mel_ref_bar": "" if m.ref_bar is None else m.ref_bar,
                    "poly_run": p.length, "poly_quarters": q(p.quarters), "poly_available": p.available,
                    "poly_percentile": dec(r["poly_pct"], 1), "poly_above_heldout_max": int(r["poly_above"]),
                    "poly_sample_time": q(p.sample_time),
                    "poly_sample_bar": "" if p.sample_bar is None else p.sample_bar,
                    "poly_piece": p.piece_id, "poly_ref_time": q(p.ref_time),
                    "poly_ref_bar": "" if p.ref_bar is None else p.ref_bar,
                    "mel_run_whole": r["mel_whole"].length if "mel_whole" in r else m.length,
                    "poly_run_whole": r["poly_whole"].length if "poly_whole" in r else p.length,
                    "imitation_share": "" if not im.notes else "%.4f" % im.share,
                    "imitation_share_exact": "" if not im.notes else "%.4f" % im.share_exact,
                    "imitated_notes": im.imitated, "entries_imitative": im.entries_imitative,
                    "entries_possible": im.entries_possible, "entries": entries_text(im),
                })
                for key in PROFILE_COLUMNS:
                    row[key] = num(r["profile"].get(key, 0.0))
            w.writerow([row.get(c, "") for c in cols])


# --------------------------------------------------------------------------- main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--samples", required=True, metavar="SAMPLES.jsonl")
    ap.add_argument("--dataset", required=True, metavar="DATASET_DIR")
    ap.add_argument("--parsed", required=True, metavar="PARSED_DIR")
    ap.add_argument("--out", required=True, metavar="REPORT.md")
    ap.add_argument("--tsv", metavar="PER_SAMPLE.tsv")
    ap.add_argument("--top", type=int, default=30, help="rows of the per-sample tables in the report")
    ap.add_argument("--retries", type=int, default=5, help="attempts to load a parsed piece")
    ap.add_argument("--wait", type=float, default=1.0, help="seconds between those attempts")
    args = ap.parse_args(argv)

    if not os.path.isfile(args.samples):
        ap.error("%s is not a file" % args.samples)
    if not os.path.isfile(os.path.join(args.dataset, "pieces.tsv")):
        ap.error("%s has no pieces.tsv" % args.dataset)
    if not os.path.isdir(args.parsed):
        ap.error("%s is not a directory" % args.parsed)

    timings = []
    t0 = time.perf_counter()
    splits = read_pieces(args.dataset)
    train_ids = splits.get("train", [])
    held_ids = [pid for split in HELD_OUT_SPLITS for pid in splits.get(split, [])]
    if not train_ids:
        print("error: %s lists no piece with split 'train'" % os.path.join(args.dataset, "pieces.tsv"),
              file=sys.stderr)
        return 2
    train_scores, failed_train = load_set(args.parsed, train_ids, args.retries, args.wait)
    held_scores, failed_held = load_set(args.parsed, held_ids, args.retries, args.wait)
    failed_loads = failed_train + failed_held
    timings.append(("loading %d pieces" % (len(train_scores) + len(held_scores)), time.perf_counter() - t0))
    for pid, err in failed_loads:
        print("warning: could not load %s (%s)" % (pid, err), file=sys.stderr)
    if not train_scores:
        print("error: none of the %d training pieces could be loaded from %s" % (len(train_ids), args.parsed),
              file=sys.stderr)
        return 2
    print("reference: %d training pieces, %d held-out pieces (%d could not be loaded)"
          % (len(train_scores), len(held_scores), len(failed_loads)), flush=True)

    t0 = time.perf_counter()
    index = E.MemorizationIndex(train_scores)
    index.melodic(train_scores[0])
    index.polyphonic(train_scores[0])                    # builds the seed tables
    timings.append(("memorization index of %d pieces" % len(train_scores), time.perf_counter() - t0))
    print("index built in %s" % seconds(timings[-1][1]), flush=True)

    t0 = time.perf_counter()
    train = evaluate_reference(train_scores)
    held = evaluate_reference(held_scores, index)
    timings.append(("rules, imitation and shape of the %d real pieces, memorization of the held-out ones"
                    % (len(train) + len(held)), time.perf_counter() - t0))

    records = read_samples(args.samples)
    t0 = time.perf_counter()
    for rec in records:
        evaluate_sample(rec, index)
    timings.append(("evaluating %s" % plural(len(records), "sample record"), time.perf_counter() - t0))
    ok = [r for r in records if r["status"] == "ok"]
    rank_samples(ok, held)
    per_sample = sum(r["mem_seconds"] for r in ok) / len(ok) if ok else 0.0
    if ok:
        timings.append(("of that, the memorization check per sample", per_sample))
    print("samples: %d records, %d evaluated, %d not; memorization check %s per sample"
          % (len(records), len(ok), len(records) - len(ok), seconds(per_sample)), flush=True)

    report = build_report(args, records, train, held, failed_loads, timings)
    for path in (args.out, args.tsv):
        if path and os.path.dirname(path):
            os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        fh.write(report)
    print("wrote %s" % args.out)
    if args.tsv:
        write_tsv(args.tsv, records)
        print("wrote %s" % args.tsv)
    return 0


if __name__ == "__main__":
    sys.exit(main())
