#!/usr/bin/env python3
"""Parse every **kern file under DATA_DIR into canonical scores.

Usage: python3 -I scripts/parse_corpus.py DATA_DIR OUT_DIR [--sources NAME ...]

DATA_DIR holds one directory per source. Every ``.krn`` file below a source
(symlinks and ``.git`` are skipped) is parsed with ``cpoint.kern`` and written
to ``OUT_DIR/<source>/<relative path without extension>.json.gz``; its
``piece_id`` is ``<source>/<relative path without extension>``.

``OUT_DIR/report.tsv`` has one row per file and is written last, after every
score file: its existence means the parsed corpus is complete. A report left by
an earlier run is removed first. With ``--sources`` the rows of the other
sources are carried over from the earlier report.

Reads only below DATA_DIR. Nothing there is imported or executed. A file that
cannot be parsed gets a row with status ``error`` and never stops the run.
"""
import argparse
import csv
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from cpoint.util import replace_file, safe_console  # noqa: E402,F401

safe_console()

from cpoint.kern import KernError, parse_kern_file  # noqa: E402

COLUMNS = ["source", "path", "piece_id", "status", "error", "n_voices", "notes", "extras", "grace", "bars",
           "duration_quarters", "fits_lattice_48", "meters", "pickup", "unresolved_ties", "warnings"]


def is_link_stub(path):
    """True for what git leaves on Windows in place of a symlink: a small file holding nothing but the target path."""
    try:
        if os.path.getsize(path) > 1024:
            return False
        with open(path, "rb") as fh:
            text = fh.read().decode("utf-8", errors="replace").strip()
    except OSError:
        return False
    return bool(text) and not any(c.isspace() for c in text) and text.lower().endswith(".krn")


def kern_files(root):
    """Relative paths of the .krn files below root, sorted, without symlinks and .git.

    A symlink is a second name for a file that is parsed under its own name
    anyway. Where git could not create symlinks (Windows) it writes a stub
    file with the target path instead; those are skipped too, so every
    platform parses the same set of files.
    """
    found = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d != ".git" and not os.path.islink(os.path.join(dirpath, d)))
        for fn in sorted(filenames):
            path = os.path.join(dirpath, fn)
            if (fn.lower().endswith(".krn") and not os.path.islink(path) and os.path.isfile(path)
                    and not is_link_stub(path)):
                found.append(os.path.relpath(path, root))
    return sorted(found)


def clean(text):
    return " ".join(str(text).split())


def fraction_text(x):
    return str(x.numerator) if x.denominator == 1 else f"{x.numerator}/{x.denominator}"


def parse_one(data_dir, out_dir, source, rel):
    """Parse one file, write its score, return its report row."""
    stem = os.path.splitext(rel)[0]
    piece_id = f"{source}/{stem.replace(os.sep, '/')}"
    row = dict.fromkeys(COLUMNS, "")
    row.update(source=source, path=rel.replace(os.sep, "/"), piece_id=piece_id)
    out_path = os.path.join(out_dir, source, stem + ".json.gz")
    tmp_path = os.path.join(out_dir, source, stem + ".json.tmp.gz")
    try:
        score = parse_kern_file(os.path.join(data_dir, source, rel), piece_id=piece_id, source=source)
        score.meta["source_path"] = f"{source}/{row['path']}"
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        score.save(tmp_path)
        replace_file(tmp_path, out_path)
    except Exception as exc:  # one bad file must never stop the run
        kind = "" if isinstance(exc, KernError) else type(exc).__name__ + ": "
        row.update(status="error", error=clean(kind + str(exc))[:300])
        for stale in (tmp_path, out_path):
            try:
                os.remove(stale)
            except OSError:
                pass
        return row
    meters = []
    for bar in score.bars:
        text = f"{bar.meter[0]}/{bar.meter[1]}" if bar.meter else "?"
        if text not in meters:
            meters.append(text)
    meta = score.meta
    row.update(
        status="ok",
        n_voices=score.n_voices,
        notes=sum(len(v.notes) for v in score.voices),
        extras=sum(len(v.extras) for v in score.voices),
        grace=meta.get("grace_notes_dropped", 0),
        bars=len(score.bars),
        duration_quarters=fraction_text(score.duration),
        fits_lattice_48=int(score.fits_lattice()),
        meters=",".join(meters),
        pickup=int(score.bars[0].offset != 0),
        unresolved_ties=meta.get("unresolved_ties", 0),
        warnings=";".join(meta.get("warnings", [])),
    )
    return row


def read_report(path):
    try:
        with open(path, newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh, delimiter="\t")
            if reader.fieldnames != COLUMNS:
                return []
            return list(reader)
    except OSError:
        return []


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("data_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--sources", nargs="+", help="only these source directories")
    args = ap.parse_args()

    if not os.path.isdir(args.data_dir):
        sys.exit(f"not a directory: {args.data_dir}")
    available = sorted(d for d in os.listdir(args.data_dir) if os.path.isdir(os.path.join(args.data_dir, d)))
    sources = args.sources if args.sources else available
    missing = [s for s in sources if s not in available]
    if missing:
        sys.exit(f"no such source under {args.data_dir}: {', '.join(missing)}")

    os.makedirs(args.out_dir, exist_ok=True)
    report_path = os.path.join(args.out_dir, "report.tsv")
    carried = [r for r in read_report(report_path) if r["source"] not in sources] if args.sources else []
    try:
        os.remove(report_path)                 # the corpus is incomplete until the new report exists
    except OSError:
        pass

    rows = []
    print(f"{'source':24} {'files':>6} {'ok':>6} {'error':>6} {'notes':>9} {'extras':>8} {'lattice48':>9} {'sec':>6}")
    for source in sources:
        started = time.time()
        mine = [parse_one(args.data_dir, args.out_dir, source, rel)
                for rel in kern_files(os.path.join(args.data_dir, source))]
        rows += mine
        ok = [r for r in mine if r["status"] == "ok"]
        print(f"{source:24} {len(mine):>6} {len(ok):>6} {len(mine) - len(ok):>6} "
              f"{sum(r['notes'] for r in ok):>9} {sum(r['extras'] for r in ok):>8} "
              f"{sum(r['fits_lattice_48'] for r in ok):>9} {time.time() - started:>6.1f}", flush=True)
        for r in mine:
            if r["status"] != "ok":
                print(f"   error {r['path']}: {r['error']}")

    rows = sorted(carried + rows, key=lambda r: (r["source"], r["path"]))
    tmp = report_path + ".tmp"
    with open(tmp, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=COLUMNS, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    replace_file(tmp, report_path)
    failed = sum(1 for r in rows if r["status"] != "ok")
    print(f"wrote {report_path}: {len(rows)} rows, {len(rows) - failed} ok, {failed} error")
    return 0


if __name__ == "__main__":
    sys.exit(main())
