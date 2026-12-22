#!/usr/bin/env python3
"""Cross-check cpoint.kern against verovio as an independent **kern reader.

Usage:
  python3 -I scripts/crosscheck_verovio.py DATA_DIR [--sources NAME ...] --out TSV [--jobs N]
  python3 -I scripts/crosscheck_verovio.py DATA_DIR --show SOURCE/REL/PATH.krn

For every ``.krn`` file below DATA_DIR (symlinks and ``.git`` skipped) the kern
text is given to verovio, rendered to MIDI (repeats not expanded) and read back
with mido. The multiset of ``(onset, pitch)`` over the MIDI note-ons is compared
with the notes plus extras of our parse, and again voice by voice where the
MIDI has one track per kern spine. Durations are compared as the multiset of
``(note end, pitch)``: two notes of one pitch that overlap in a MIDI track
cannot be told apart by their note-offs, so this is what MIDI reliably holds.

What the note comparison allows for, and nothing else:

* MIDI time is whole ticks, 120 per quarter, and verovio truncates, so a
  triplet onset can come out one tick early and a 64th falls between ticks.
  Onsets and note ends are therefore compared to within one tick (1/120
  quarter, less than half of the shortest note value in the corpus).
* verovio switches every note off one tick before its end.
* verovio performs or draws some signs differently from what the notes say.
  It plays grace notes (and delays the main note after an appoggiatura); our
  parser drops them by contract. It rolls arpeggios (delays the chord notes
  by a few ticks). It draws a note marked "long note in original notation"
  (a signifier some files declare in ``!!!RDF**kern``) as a long and then
  leaves its tie unconnected, and it does the same for a tie marked invisible
  (``y``). A file that has such signs and does not match as it stands is
  compared a second time with those signs removed from the copy given to
  verovio; our parse is always of the unmodified file. ``second_pass`` is 1
  for those files and ``raw_match`` keeps the result of the unmodified
  comparison.

verovio runs in a child process with its output discarded, so its diagnostics,
a crash or a hang on one file cannot stop the run. Nothing below DATA_DIR is
imported or executed.

Output columns: source, path, match (yes/no), raw_match (yes/no), ours,
verovio, only_ours, only_verovio, voices_match (yes/no/na), onset_times
(yes/no/na: every onset time of ours is, to 1e-6 quarter, a time at which a
note starts in verovio's timemap, which is not bound to ticks), dur_compared
(our notes), dur_differ (of those, note ends verovio does not have), bars_match
(yes/no/na: our bar onsets against the measure onsets of verovio's timemap
for the unmodified file; see ``compare_bars`` for what it allows),
second_pass (0/1), category (empty for a match, else the kind of difference,
see ``explain``), reason. ``match`` is about onsets and pitches only.
``reason`` says what differs for a mismatch and what was allowed for
otherwise.
"""
import argparse
import base64
import bisect
import collections
import csv
import io
import json
import multiprocessing
import os
import re
import sys
import threading
import time
from fractions import Fraction

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from cpoint.util import replace_file, safe_console  # noqa: E402,F401

safe_console()

from cpoint.kern import parse_kern  # noqa: E402

COLUMNS = ["source", "path", "match", "raw_match", "ours", "verovio", "only_ours", "only_verovio",
           "voices_match", "onset_times", "dur_compared", "dur_differ", "bars_match", "second_pass",
           "category", "reason"]
MANIPULATORS = {"*^", "*v", "*-", "*+", "*x"}
TIMEOUT = 600  # seconds per file


def kern_files(root):
    found = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d != ".git" and not os.path.islink(os.path.join(dirpath, d)))
        for fn in sorted(filenames):
            path = os.path.join(dirpath, fn)
            if fn.lower().endswith(".krn") and not os.path.islink(path) and os.path.isfile(path):
                found.append(os.path.relpath(path, root))
    return sorted(found)


LONG_SIGN = re.compile(r"^!!!RDF\*\*kern:\s*(\S)\s*=.*\blong\b", re.M)


def for_second_hearing(text):
    """The kern text without the signs verovio performs or draws differently.

    In ``**kern`` spines: every note with ``q`` or ``Q`` (grace note) is removed,
    every ``:`` (arpeggio) is deleted, and so are two display-only signs after
    which verovio leaves a tie unconnected: the signifier the file itself
    declares as "long note in original notation" (``!!!RDF**kern: l=long ...``)
    and the ``y`` (invisible) on a note that carries a tie mark.
    A line whose kern tokens are all null afterwards is dropped whole; left in,
    humlib would give it a time of its own between its neighbours and move the
    bar line with it. Returns (text, counts by kind: grace, arpeggio, long, invisible).
    """
    m = LONG_SIGN.search(text)
    long_sign = m.group(1) if m and m.group(1) not in "qQ:[]_. " else None
    out = []
    kern = None
    removed = {"grace": 0, "arpeggio": 0, "long": 0, "invisible": 0}
    for raw in text.split("\n"):
        line = raw.rstrip("\r")
        if not line or line[0] == "!":
            out.append(line)
            continue
        toks = line.split("\t")
        if line.startswith("**"):
            kern = [t == "**kern" for t in toks]
            out.append(line)
            continue
        if kern is None or len(toks) != len(kern):
            out.append(line)
            continue
        if line[0] == "*":
            if any(t in MANIPULATORS for t in toks):
                new, i, n = [], 0, len(toks)
                while i < n:
                    t = toks[i]
                    if t == "*^":
                        new += [kern[i], kern[i]]
                        i += 1
                    elif t == "*v":
                        j = i
                        while j < n and toks[j] == "*v":
                            j += 1
                        new.append(kern[i])
                        i = j
                    elif t == "*-":
                        i += 1
                    elif t == "*+":
                        new += [kern[i], False]
                        i += 1
                    elif t == "*x" and i + 1 < n and toks[i + 1] == "*x":
                        new += [kern[i + 1], kern[i]]
                        i += 2
                    else:
                        new.append(kern[i])
                        i += 1
                kern = new
            out.append(line)
            continue
        if line[0] == "=":
            out.append(line)
            continue
        changed = False
        for i, tok in enumerate(toks):
            if not kern[i] or tok == ".":
                continue
            if ":" in tok:
                removed["arpeggio"] += tok.count(":")
                tok = toks[i] = tok.replace(":", "")
                changed = True
            if long_sign and long_sign in tok:
                removed["long"] += tok.count(long_sign)
                tok = toks[i] = tok.replace(long_sign, "")
                changed = True
            if "y" in tok and "r" not in tok and ("[" in tok or "]" in tok or "_" in tok):
                removed["invisible"] += 1
                tok = toks[i] = tok.replace("y", "")
                changed = True
            if "q" in tok or "Q" in tok:
                parts = tok.split(" ")
                keep = [p for p in parts if "r" in p or not ("q" in p or "Q" in p)]
                if len(keep) != len(parts):
                    removed["grace"] += len(parts) - len(keep)
                    toks[i] = " ".join(keep) if keep else "."
                    changed = True
        if changed and all(t == "." for t, k in zip(toks, kern) if k):
            continue
        out.append("\t".join(toks) if changed else line)
    return "\n".join(out), removed


# ----------------------------------------------------------------- verovio side
def verovio_notes(toolkit, text, want_measures=False):
    """verovio's rendering: (ticks per quarter, [(on, off, pitch, track)], note tracks, measures, start times).

    ``off`` is None if the note is never switched off. Tracks are numbered in
    file order over the tracks that contain notes (verovio writes the top staff
    first). From verovio's timemap, None unless asked for: ``measures``, the
    measure onsets in quarters without measures of no length, and the sorted
    times at which notes start.
    """
    import mido
    if not toolkit.loadData(text):
        raise RuntimeError("verovio could not load the file")
    midi = mido.MidiFile(file=io.BytesIO(base64.b64decode(toolkit.renderToMIDI())))
    notes = []
    n_tracks = 0
    for track in midi.tracks:
        tick = 0
        sounding = collections.defaultdict(list)
        mine = []
        for msg in track:
            tick += msg.time
            if msg.type == "note_on" and msg.velocity > 0:
                rec = [tick, None, msg.note, n_tracks]
                sounding[(msg.channel, msg.note)].append(rec)
                mine.append(rec)
            elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
                stack = sounding.get((msg.channel, msg.note))
                if stack:
                    stack.pop(0)[1] = tick
        if mine:
            notes += mine
            n_tracks += 1
    measures = starts = None
    if want_measures:
        timemap = toolkit.renderToTimemap({"includeMeasures": True, "includeRests": True})
        if isinstance(timemap, str):
            timemap = json.loads(timemap)
        measures = []
        starts = []
        end = 0.0
        for entry in timemap:
            q = float(entry.get("qstamp", 0.0))
            end = max(end, q)
            if "measureOn" in entry and (not measures or q - measures[-1] > 1e-6):
                measures.append(q)
            if entry.get("on"):
                starts.append(q)
        while measures and end - measures[-1] <= 1e-6:
            measures.pop()                          # a last measure with nothing in it
        starts.sort()
    return midi.ticks_per_beat, [tuple(r) for r in notes], n_tracks, measures, starts


def compare_onset_times(score, starts):
    """"yes" if every onset time of ours is, to 1e-6 quarter, a time at which a note starts in verovio's timemap.

    The timemap is not bound to MIDI ticks, so this is the exact half of the
    onset check. It lists tied continuations as starts too, so it can have
    times we do not; the note-by-note comparison is the MIDI one.
    """
    if starts is None:
        return "na"
    i = 0
    for t in sorted({n.onset for voice in score.voices for n in voice.notes + voice.extras}):
        t = float(t)
        while i < len(starts) and starts[i] < t - 1e-6:
            i += 1
        if i == len(starts) or abs(starts[i] - t) > 1e-6:
            return "no"
    return "yes"


def silent_bars(score):
    """The bars of our score in which no note of any voice sounds."""
    notes = [n for voice in score.voices for n in voice.notes + voice.extras]
    edges = sorted([(n.onset, 1) for n in notes] + [(n.onset + n.duration, -1) for n in notes])
    silent = []
    k = sounding = 0
    for bar in score.bars:
        while k < len(edges) and edges[k][0] <= bar.onset:
            sounding += edges[k][1]
            k += 1
        starts_inside = k < len(edges) and edges[k][0] < bar.onset + bar.length
        if sounding == 0 and not starts_inside:
            silent.append(bar)
    return silent


def measure_rest_warp(silent):
    """Time as verovio plays it: every all-rest bar lasts 4 quarters whatever its rests say."""
    ends = [b.onset + b.length for b in silent]
    gains = [4 - b.length for b in silent]

    def moved(t):
        return t + sum(g for e, g in zip(ends, gains) if e <= t)
    return moved


def compare_bars(score, measures):
    """("yes"/"no"/"na", note): do our bar onsets equal verovio's measure onsets?

    Two habits of verovio are allowed for and named in the note: it folds a run
    of all-rest bars into one multi-measure rest (so it lacks their onsets), and
    it plays an all-rest bar as 4 quarters (so later onsets are moved).
    """
    if measures is None:
        return "na", ""
    ours = [float(b.onset) for b in score.bars]

    def same(a, b):
        return len(a) == len(b) and all(abs(x - y) < 1e-4 for x, y in zip(a, b))
    if same(ours, measures):
        return "yes", ""
    silent = silent_bars(score)
    quiet = {id(b) for b in silent}
    folded = 0
    j = 0
    first = ""
    for i, bar in enumerate(score.bars):
        if j < len(measures) and abs(ours[i] - measures[j]) < 1e-4:
            j += 1
        elif id(bar) in quiet and ((i > 0 and id(score.bars[i - 1]) in quiet)
                                   or (i + 1 < len(ours) and id(score.bars[i + 1]) in quiet)):
            folded += 1                               # one of a run of all-rest bars
        else:
            other = f"{measures[j]:g}" if j < len(measures) else "none"
            first = f"first differ at our bar index {i} ({ours[i]:g} / {other})"
            break
    if not first and j == len(measures):
        return "yes", f"bars: verovio folds {folded} all-rest bar(s) into multi-measure rests"
    if any(b.length != 4 for b in silent):
        moved = measure_rest_warp(silent)
        if same([float(moved(b.onset)) for b in score.bars], measures):
            return "yes", "bars: equal once all-rest bars are counted as 4 quarters, as verovio plays them"
    return "no", f"bars: ours {len(ours)}, verovio {len(measures)}, {first or 'verovio has more'}"


# -------------------------------------------------------------------- comparing
def tick_candidates(x):
    """Whole ticks within one tick of the exact time x (in ticks), nearest first."""
    if x.denominator == 1:
        return (x.numerator, x.numerator - 1, x.numerator + 1)
    lo = x.numerator // x.denominator
    return (lo, lo + 1) if (x - lo) * 2 < 1 else (lo + 1, lo)


def match_notes(ours, theirs):
    """Pair our (onset ticks, pitch, duration ticks) with verovio's (on, off, pitch).

    Returns (pairs, only_ours, only_theirs).
    """
    pool = collections.defaultdict(list)
    for rec in theirs:
        pool[(rec[0], rec[2])].append(rec)
    pairs, only_ours = [], []
    for note in ours:
        for tick in tick_candidates(note[0]):
            bucket = pool.get((tick, note[1]))
            if bucket:
                pairs.append((note, bucket.pop(0)))
                break
        else:
            only_ours.append(note)
    only_theirs = [rec for bucket in pool.values() for rec in bucket]
    return pairs, only_ours, sorted(only_theirs)


def compare(score, tpq, theirs, n_tracks):
    """Compare a parsed score with verovio's notes; returns a dict of findings."""
    per_voice = []
    for voice in score.voices:
        per_voice.append([(n.onset * tpq, n.pitch, n.duration * tpq) for n in voice.notes + voice.extras])
    ours = [n for notes in per_voice for n in notes]
    pairs, only_ours, only_theirs = match_notes(ours, theirs)

    voices_match = "na"
    if n_tracks == len(per_voice):
        voices_match = "yes"
        for vi, notes in enumerate(per_voice):
            _, a, b = match_notes(notes, [r for r in theirs if r[3] == vi])
            if a or b:
                voices_match = "no"
                break

    # Durations. Two notes of one pitch that overlap in a MIDI track cannot be told apart by
    # their note-offs, so the reliable check is the multiset of (note end, pitch).
    pool = collections.defaultdict(list)
    for rec in theirs:
        if rec[1] is not None:
            pool[(rec[1] + 1, rec[2])].append(rec)      # verovio switches a note off one tick early
    dur_diffs = []
    for note in ours:
        end = note[0] + note[2]
        for tick in tick_candidates(end):
            bucket = pool.get((tick, note[1]))
            if bucket:
                bucket.pop()
                break
        else:
            dur_diffs.append(("ours", end, note[1]))
    dur_diffs += [("verovio", Fraction(key[0]), key[1]) for key, bucket in pool.items() for _ in bucket]
    return {
        "ours": len(ours), "verovio": len(theirs), "only_ours": only_ours, "only_verovio": only_theirs,
        "voices_match": voices_match, "dur_compared": len(ours),
        "dur_differ": sum(1 for d in dur_diffs if d[0] == "ours"),
        "dur_diffs": sorted(dur_diffs, key=lambda d: (d[1], d[2], d[0])),
    }


def explain(score, found, tpq):
    """(category, short reason) for a mismatch, from what differs; ("", "") for a match.

    Categories: all_rest_bars and bar_timing (the same notes, verovio gives some
    bars another length), rhythm_inconsistent, ties_verovio (verovio leaves a
    tie unconnected that we merge), ties_ours (the reverse), ties_both, other.
    """
    only_ours, only_theirs = found["only_ours"], found["only_verovio"]
    if not only_ours and not only_theirs:
        return "", ""
    first = []
    if only_ours:
        first.append(min(float(n[0] / tpq) for n in only_ours))
    if only_theirs:
        first.append(min(r[0] / tpq for r in only_theirs))
    where = f"first at quarter {min(first):g}"
    counts = f"{len(only_ours)} only ours, {len(only_theirs)} only verovio"

    rests = silent_bar_note(score, found, tpq)
    if rests:
        return "all_rest_bars", rests
    moved = moved_bars_note(score, found, tpq)
    if moved:
        return "bar_timing", moved
    if score.meta.get("rhythm_inconsistencies"):
        return "rhythm_inconsistent", (
            f"the file is rhythmically inconsistent ({score.meta['rhythm_inconsistencies']} tokens start while "
            f"their own spine is still busy), verovio times it differently: {counts}; {where}")

    # a note verovio starts in the middle of one of our notes of the same pitch: a tie we merged
    spans = collections.defaultdict(list)
    for voice in score.voices:
        for n in voice.notes + voice.extras:
            spans[n.pitch].append((n.onset * tpq, (n.onset + n.duration) * tpq))
    inside = sum(1 for r in only_theirs if any(a + 1 < r[0] < b for a, b in spans.get(r[2], ())))
    # a note of ours in the middle of a verovio note of the same pitch: a tie only verovio merged
    theirs = collections.defaultdict(list)
    for r in found["theirs"]:
        if r[1] is not None:
            theirs[r[2]].append((r[0], r[1]))
    covered = sum(1 for n in only_ours if any(a + 1 < n[0] < b for a, b in theirs.get(n[1], ())))

    if not only_ours and inside == len(only_theirs):
        return "ties_verovio", (f"ties: verovio starts {inside} note(s) inside a note we hold as one tied note "
                                f"(tie not connected by verovio); {where}")
    if not only_theirs and covered == len(only_ours):
        return "ties_ours", (f"ties: we start {covered} note(s) inside a note verovio holds as one tied note "
                             f"(tie not connected by us); {where}")
    if only_ours and only_theirs and inside == len(only_theirs) and covered == len(only_ours):
        return "ties_both", f"ties connected differently ({counts}); {where}"
    notes = []
    if inside or covered:
        notes.append(f"{inside + covered} of them tie differences")
    return "other", "; ".join([counts] + notes + [where])


def silent_bar_note(score, found, tpq):
    """Explain a mismatch by verovio's measure rests, if that explains all of it.

    verovio plays a bar in which every voice rests as 4 quarters whatever the
    rests say. If moving our notes by that difference after every such bar
    makes every onset and pitch agree, say so; otherwise return "".
    """
    silent = [b for b in silent_bars(score) if b.length != 4]
    if not silent:
        return ""
    moved = measure_rest_warp(silent)
    ours = [(moved(n.onset) * tpq, n.pitch, n.duration * tpq)
            for voice in score.voices for n in voice.notes + voice.extras]
    _, only_ours, only_theirs = match_notes(ours, found["theirs"])
    if only_ours or only_theirs:
        return ""
    return (f"all-rest bars: verovio plays {len(silent)} bar(s) in which every voice rests as 4 quarters "
            f"whatever the rests say (first at quarter {float(silent[0].onset):g}); "
            f"with our notes moved by that difference every onset and pitch agrees")


def moved_bars_note(score, found, tpq):
    """Explain a mismatch as whole bars placed at another time, if that is all it is.

    True when both sides have the same pitches in the same order and, inside
    every bar of ours, verovio's onsets differ from ours by one constant: the
    content of every bar agrees and only the time at which bars start does not.
    Our bar lengths are the sums of the written durations; verovio's differ
    where it gives a whole-bar rest a length of its own. Otherwise "".
    """
    ours = sorted((n.onset, n.pitch) for voice in score.voices for n in voice.notes + voice.extras)
    theirs = sorted((r[0], r[2]) for r in found["theirs"])
    if len(ours) != len(theirs) or any(a[1] != b[1] for a, b in zip(ours, theirs)):
        return ""
    starts = [b.onset for b in score.bars]
    shift = {}
    for (onset, _), (tick, _) in zip(ours, theirs):
        i = bisect.bisect_right(starts, onset) - 1
        d = tick - onset * tpq
        if i not in shift:
            shift[i] = d
        elif abs(d - shift[i]) > 2:
            return ""
    quiet = {id(b) for b in silent_bars(score)}
    changes = across_rests = 0
    first = None
    prev = None
    for i in sorted(shift):
        before = shift[prev] if prev is not None else 0      # the first bar with notes against no offset
        if abs(shift[i] - before) > 2:
            changes += 1
            if first is None:
                first = i
            if any(id(score.bars[k]) in quiet for k in range(0 if prev is None else prev + 1, i)):
                across_rests += 1
        prev = i
    if not changes:
        return ""
    return (f"bar timing: the same notes in the same order and the same onsets inside every bar; verovio starts "
            f"bars at another time ({changes} change(s) of offset, {across_rests} of them across all-rest bars; "
            f"first at our bar index {first}, quarter {float(score.bars[first].onset):g})")


def run_verovio(toolkit, text, score, want_measures=False):
    tpq, theirs, n_tracks, measures, starts = verovio_notes(toolkit, text, want_measures)
    found = compare(score, tpq, theirs, n_tracks)
    found["tpq"] = tpq
    found["theirs"] = theirs
    found["measures"] = measures
    found["onset_times"] = compare_onset_times(score, starts)
    return found


def check_text(toolkit, text, piece_id):
    """Cross-check one kern text. Returns (report row, findings or None, score or None)."""
    row = dict.fromkeys(COLUMNS, "")
    row.update(match="no", raw_match="no", voices_match="na", onset_times="na", bars_match="na", second_pass=0)
    try:
        score = parse_kern(text, piece_id)
    except ValueError as exc:
        score = None
        row["category"] = "parser_failed"
        row["reason"] = f"our parser failed: {exc}"
    if score is not None:
        row["ours"] = sum(len(v.notes) + len(v.extras) for v in score.voices)
    try:
        if score is None:
            row["verovio"] = len(verovio_notes(toolkit, text)[1])
            return row, None, None
        found = run_verovio(toolkit, text, score, want_measures=True)
    except Exception as exc:
        row["category"] = row["category"] or "verovio_failed"
        row["reason"] = (row["reason"] + "; " if row["reason"] else "") + f"verovio failed: {exc}"
        return row, None, score
    clean = not found["only_ours"] and not found["only_verovio"]
    row["raw_match"] = "yes" if clean else "no"
    row["bars_match"], bar_note = compare_bars(score, found["measures"])
    note = ""
    if not clean:
        second, removed = for_second_hearing(text)
        if any(removed.values()):
            raw = f"{len(found['only_ours'])} only ours, {len(found['only_verovio'])} only verovio"
            what = []
            if removed["grace"]:
                what.append(f"plays the {removed['grace']} grace notes we drop")
            if removed["arpeggio"]:
                what.append(f"rolls {removed['arpeggio']} arpeggio signs")
            if removed["long"]:
                what.append(f"does not connect ties at {removed['long']} 'long in original notation' signs")
            if removed["invisible"]:
                what.append(f"may not connect {removed['invisible']} ties marked invisible")
            try:
                measures = found["measures"]
                found = run_verovio(toolkit, second, score, want_measures=True)
                found["measures"] = measures            # bars are judged on the unmodified file
                row["second_pass"] = 1
                note = (f"verovio {', '.join(what)} (as it stands: {raw}); "
                        f"compared again with those signs removed from verovio's input")
            except Exception as exc:
                note = f"verovio failed on the second-pass copy: {exc}"
    clean = not found["only_ours"] and not found["only_verovio"]
    category, reason = explain(score, found, found["tpq"])
    row.update(
        category=category, onset_times=found["onset_times"],
        verovio=found["verovio"], only_ours=len(found["only_ours"]), only_verovio=len(found["only_verovio"]),
        voices_match=found["voices_match"], dur_compared=found["dur_compared"], dur_differ=found["dur_differ"],
        match="yes" if clean else "no",
        reason="; then: ".join(x for x in (note, reason) if x),
    )
    if bar_note:
        row["reason"] = "; ".join(x for x in (row["reason"], bar_note) if x)
    return row, found, score


# ---------------------------------------------------------------- child process
def make_toolkit():
    import verovio
    verovio.enableLog(verovio.LOG_OFF)
    toolkit = verovio.toolkit()
    toolkit.setOptions({"inputFrom": "humdrum", "expandNever": True})
    return toolkit


def worker(conn, quiet=True):
    if quiet:                                   # verovio and humlib write diagnostics to fd 1 and 2
        null = os.open(os.devnull, os.O_WRONLY)
        os.dup2(null, 1)
        os.dup2(null, 2)
    toolkit = make_toolkit()
    while True:
        task = conn.recv()
        if task is None:
            return
        path, piece_id = task
        try:
            with open(path, "rb") as fh:
                text = fh.read().decode("utf-8", errors="replace")
            row, _, _ = check_text(toolkit, text, piece_id)
        except Exception as exc:
            row = dict.fromkeys(COLUMNS, "")
            row.update(match="no", raw_match="no", voices_match="na", onset_times="na", bars_match="na", second_pass=0,
                       category="check_failed", reason=f"check failed: {type(exc).__name__}: {exc}")
        conn.send(row)


class Checker:
    """One child process running verovio; restarted if it dies or hangs."""

    def __init__(self):
        self.proc = None
        self.conn = None

    def start(self):
        ctx = multiprocessing.get_context("spawn")
        self.conn, child = ctx.Pipe()
        self.proc = ctx.Process(target=worker, args=(child,), daemon=True)
        self.proc.start()
        child.close()

    def stop(self):
        if self.proc is not None:
            try:
                self.conn.send(None)
                self.proc.join(5)
            except Exception:
                pass
            if self.proc.is_alive():
                self.proc.kill()
            self.proc = None

    def check(self, path, piece_id):
        if self.proc is None or not self.proc.is_alive():
            self.start()
        failure = ""
        try:
            self.conn.send((path, piece_id))
            if self.conn.poll(TIMEOUT):
                return self.conn.recv()
            failure = f"verovio did not finish within {TIMEOUT} s"
        except (EOFError, OSError):
            failure = "verovio crashed (child process died)"
        self.proc.kill()
        self.proc.join()
        self.proc = None
        row = dict.fromkeys(COLUMNS, "")
        row.update(match="no", raw_match="no", voices_match="na", onset_times="na", bars_match="na", second_pass=0,
                   category="verovio_failed", reason=failure)
        return row


# ------------------------------------------------------------------------- main
def show(data_dir, rel):
    """Print the differences for one file in detail."""
    path = os.path.join(data_dir, rel)
    with open(path, "rb") as fh:
        text = fh.read().decode("utf-8", errors="replace")
    null = os.open(os.devnull, os.O_WRONLY)
    saved = os.dup(1), os.dup(2)
    sys.stdout.flush()
    os.dup2(null, 1)
    os.dup2(null, 2)
    try:
        row, found, score = check_text(make_toolkit(), text, rel)
    finally:
        os.dup2(saved[0], 1)
        os.dup2(saved[1], 2)
    for key in COLUMNS[2:]:
        print(f"{key:14} {row[key]}")
    if not found:
        return
    tpq = found["tpq"]
    bars = score.bars

    def where(q):
        i = score.bar_index_at(Fraction(q))
        return f"bar#{bars[i].number} idx {i} +{float(Fraction(q) - bars[i].onset):g}"
    print(f"meta {score.meta}")
    if found["measures"] is not None and row["bars_match"] != "yes":
        ours = [float(b.onset) for b in bars]
        theirs = found["measures"]
        k = next((i for i, (a, b) in enumerate(zip(ours, theirs)) if abs(a - b) >= 1e-4), min(len(ours), len(theirs)))
        print(f"  bar onsets ours    from index {max(0, k - 2)}: {ours[max(0, k - 2):k + 6]}")
        print(f"  bar onsets verovio from index {max(0, k - 2)}: {theirs[max(0, k - 2):k + 6]}")
    for note in sorted(found["only_ours"])[:40]:
        q = note[0] / tpq
        print(f"  only ours    q={float(q):<10g} pitch {note[1]:<3} dur {float(note[2] / tpq):<8g} {where(q)}")
    for rec in found["only_verovio"][:40]:
        q = Fraction(rec[0], tpq)
        dur = "?" if rec[1] is None else f"{(rec[1] + 1 - rec[0]) / tpq:g}"
        print(f"  only verovio q={float(q):<10g} pitch {rec[2]:<3} dur {dur:<8} track {rec[3]} {where(q)}")
    for side, end, pitch in found["dur_diffs"][:40]:
        print(f"  note end only {side:<8} q={float(end / tpq):<10g} pitch {pitch:<3} {where(end / tpq)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("data_dir")
    ap.add_argument("--sources", nargs="+", help="only these source directories")
    ap.add_argument("--out", help="write the per-file table here (TSV)")
    ap.add_argument("--jobs", type=int, default=1, help="verovio processes to run side by side")
    ap.add_argument("--show", metavar="SOURCE/PATH.krn", help="print the differences for one file and stop")
    args = ap.parse_args()

    try:
        import mido  # noqa: F401
        import verovio  # noqa: F401
    except ImportError as exc:
        sys.exit(f"this check needs the dev dependencies verovio and mido: {exc}")
    if args.show:
        show(args.data_dir, args.show)
        return 0
    if not args.out:
        ap.error("--out is required")
    available = sorted(d for d in os.listdir(args.data_dir) if os.path.isdir(os.path.join(args.data_dir, d)))
    sources = args.sources if args.sources else available
    missing = [s for s in sources if s not in available]
    if missing:
        sys.exit(f"no such source under {args.data_dir}: {', '.join(missing)}")

    tasks = []
    for source in sources:
        for rel in kern_files(os.path.join(args.data_dir, source)):
            tasks.append((source, rel))
    rows = [None] * len(tasks)
    lock = threading.Lock()
    cursor = [0]
    started = time.time()

    def run():
        checker = Checker()
        while True:
            with lock:
                i = cursor[0]
                cursor[0] += 1
            if i >= len(tasks):
                break
            source, rel = tasks[i]
            stem = os.path.splitext(rel)[0].replace(os.sep, "/")
            row = checker.check(os.path.join(args.data_dir, source, rel), f"{source}/{stem}")
            row.update(source=source, path=rel.replace(os.sep, "/"))
            rows[i] = row
            with lock:
                done = sum(r is not None for r in rows)
                if done % 100 == 0:
                    print(f"  {done}/{len(tasks)} files, {time.time() - started:.0f} s", file=sys.stderr, flush=True)
        checker.stop()

    threads = [threading.Thread(target=run) for _ in range(max(1, args.jobs))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    out_dir = os.path.dirname(os.path.abspath(args.out))
    os.makedirs(out_dir, exist_ok=True)
    tmp = args.out + ".tmp"
    with open(tmp, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=COLUMNS, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        for row in rows:
            row["reason"] = " ".join(str(row["reason"]).split())[:300]
            writer.writerow(row)
    replace_file(tmp, args.out)

    print(f"{'source':24} {'files':>6} {'match':>6} {'rate':>7} {'as it stands':>12} {'voices ok':>9} "
          f"{'ends differ':>11} {'bars ok':>8} {'times exact':>11}")
    for source in sources:
        mine = [r for r in rows if r["source"] == source]
        if not mine:
            continue
        ok = sum(r["match"] == "yes" for r in mine)
        raw = sum(r["raw_match"] == "yes" for r in mine)
        vok = sum(r["voices_match"] == "yes" for r in mine)
        dd = sum(1 for r in mine if r["dur_differ"] not in ("", 0))
        bok = sum(r["bars_match"] == "yes" for r in mine)
        tok = sum(r["onset_times"] == "yes" for r in mine)
        print(f"{source:24} {len(mine):>6} {ok:>6} {100.0 * ok / len(mine):>6.1f}% {raw:>12} {vok:>9} {dd:>11} "
              f"{bok:>8} {tok:>11}")
        kinds = collections.Counter(r["category"] for r in mine if r["match"] != "yes")
        if kinds:
            print("   mismatches: " + ", ".join(f"{k or 'unexplained'} x{c}" for k, c in kinds.most_common()))
    total_ok = sum(r["match"] == "yes" for r in rows)
    print(f"wrote {args.out}: {len(rows)} files, {total_ok} match, {time.time() - started:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
