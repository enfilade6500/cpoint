"""scripts/build_dataset.py on small invented corpora: splits, pinning, doubled parts, key limits."""
import csv
import json
import os
import random
import subprocess
import sys

import numpy as np
import pytest

from cpoint import tokens as T
from cpoint.score import make_score

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(REPO, "scripts", "build_dataset.py")


def tune(seed, n=32, start=72):
    """A melody of n quarter notes that no other seed repeats for long (wide random steps)."""
    rng = random.Random(seed)
    pitch, out = start, []
    for _ in range(n):
        out.append((pitch, 1))
        pitch = min(84, max(60, pitch + rng.choice([-5, -4, -3, -2, -1, 1, 2, 3, 4, 5])))
    return out


def under(line, by, shape=None):
    """A lower line with the rhythm of `line`; `shape` varies its distance so that it is no parallel copy."""
    shape = shape or [0]
    return [(p - by - shape[i % len(shape)], d) for i, (p, d) in enumerate(line)]


def save(parsed, source, name, lines):
    os.makedirs(os.path.join(parsed, source), exist_ok=True)
    score = make_score(lines, piece_id=f"{source}/{name}")
    score.save(os.path.join(parsed, source, name + ".json.gz"))
    return score


def build(parsed, out, *args, ok=True):
    r = subprocess.run([sys.executable, SCRIPT, str(parsed), str(out), *map(str, args)],
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    assert (r.returncode == 0) == ok, r.stdout + r.stderr
    return r


def table(out):
    with open(os.path.join(out, "pieces.tsv"), encoding="utf-8", newline="") as fh:
        return {r["piece_id"]: r for r in csv.DictReader(fh, delimiter="\t")}


def sequences(out, split):
    with open(os.path.join(out, "meta.json"), encoding="utf-8") as fh:
        names = json.load(fh)["splits"][split]
    with np.load(os.path.join(out, split + ".npz")) as z:
        tok, off = z["tokens"], z["offsets"]
    return {name: tok[off[i]:off[i + 1]].tolist() for i, name in enumerate(names)}


@pytest.fixture
def corpus(tmp_path):
    """Source "small": 20 four-part pieces. Source "big": 30 pieces, some of them related to pieces of "small"."""
    parsed = tmp_path / "parsed"
    for i in range(20):
        top = tune(i)
        save(parsed, "small", f"s{i:02d}", [top, under(top, 5, [0, 2, 4]), under(top, 9, [0, 3, 1]), under(top, 17, [0, 4, 7, 2])])
    for i in range(30):
        top = tune(100 + i)
        save(parsed, "big", f"b{i:02d}", [top, under(top, 7, [0, 1, 5]), under(top, 15, [0, 5, 2, 8])])
    return parsed


def test_default_build_and_piece_split(corpus, tmp_path):
    out = tmp_path / "small"
    build(corpus, out, "--sources", "small")
    rows = table(out)
    assert len(rows) == 20 and all(r["split"] for r in rows.values())
    counts = {s: sum(r["split"] == s for r in rows.values()) for s in ("train", "val", "test")}
    assert counts == {"train": 16, "val": 2, "test": 2}
    assert len(sequences(out, "train")) == 16 * 12 and len(sequences(out, "val")) == 2      # 12 keys, original key only
    with open(out / "meta.json", encoding="utf-8") as fh:
        b = json.load(fh)["build"]
    assert b["split_by"] == "unit" and b["pin"] == [] and b["drop_doubling"] == 0.0 and b["keys"] == {}
    # every piece its own unit: the same pieces, split by the same seeded hash of their ids
    by_piece = tmp_path / "by_piece"
    build(corpus, by_piece, "--sources", "small", "--split-by", "piece")
    assert {k: v["split"] for k, v in table(by_piece).items()} == {k: v["split"] for k, v in rows.items()}


def test_pinned_pieces_keep_their_split_and_related_pieces_stay_out(corpus, tmp_path):
    small = tmp_path / "small"
    build(corpus, small, "--sources", "small")
    pinned = {k: v["split"] for k, v in table(small).items()}
    held = sorted(k for k, s in pinned.items() if s in ("val", "test"))
    train = sorted(k for k, s in pinned.items() if s == "train")

    # three more pieces in "big": the tune of a held-out piece in an inner voice and in another key;
    # an exact copy of a held-out piece; a piece that borrows the tune of a pinned *training* piece
    def lines_of(pid):
        return [[(n.pitch, n.duration) for n in v.notes] for v in T.decode(sequences(small, pinned[pid])[pid + "@+0"]).voices]

    held_lines, train_lines = lines_of(held[0]), lines_of(train[0])
    shifted = [(p - 14, d) for p, d in held_lines[0]]
    cover = tune(999, n=len(shifted), start=79)
    save(corpus, "big", "hidden_tune", [cover, shifted, under(shifted, 9, [0, 4, 2])])
    save(corpus, "big", "aaa_copy", lines_of(held[1]))
    save(corpus, "big", "borrows_train", [train_lines[0], under(train_lines[0], 8, [0, 2, 5])])

    out = tmp_path / "pre"
    r = build(corpus, out, "--sources", "small", "big", "--pin", small, "--split-by", "piece", "--test-frac", 0)
    assert "pinned" in r.stdout and "16 train, 2 val, 2 test" in r.stdout
    rows = table(out)
    for pid, split in pinned.items():                      # every pinned piece: the same split as before
        if pid != held[1]:
            assert rows[pid]["split"] == split, pid
    assert rows["big/hidden_tune"]["split"] == "" and rows["big/hidden_tune"]["left_out"] == "linked_to_held_out:" + held[0]
    # the copy sorts before its original, so it is the one kept, and it inherits the held-out split
    assert rows[held[1]]["left_out"] == "duplicate_of:big/aaa_copy" and rows[held[1]]["split"] == ""
    assert rows["big/aaa_copy"]["split"] == pinned[held[1]]
    assert rows["big/borrows_train"]["split"] in ("train", "val")          # sharing with a training piece is no leak
    # nothing held out in the pinned dataset is in the training split here, in any key
    train_names = {name.split("@")[0] for name in sequences(out, "train")}
    assert not train_names & set(held) and "big/aaa_copy" not in train_names and "big/hidden_tune" not in train_names
    assert set(train) <= train_names
    # the unpinned source still gets its own validation quota, and no test pieces were asked for
    big = [r for r in rows.values() if r["source"] == "big" and r["split"]]
    assert sum(r["split"] == "val" for r in big) >= 3 and all(r["split"] != "test" for r in big if r["piece_id"] != "big/aaa_copy")
    with open(out / "meta.json", encoding="utf-8") as fh:
        assert json.load(fh)["build"]["pin"] == ["small"]


def test_pinning_with_units_moves_linked_pieces_out_of_training(corpus, tmp_path):
    small = tmp_path / "small"
    build(corpus, small, "--sources", "small", "--link-voices", "top")
    pinned = {k: v["split"] for k, v in table(small).items()}
    train = sorted(k for k, s in pinned.items() if s == "train")
    top = [(n.pitch, n.duration) for n in T.decode(sequences(small, "train")[train[0] + "@+0"]).voices[0].notes]
    save(corpus, "big", "same_tune_as_train", [top, under(top, 8, [0, 2, 5])])
    out = tmp_path / "pre"
    build(corpus, out, "--sources", "small", "big", "--pin", small)
    rows = table(out)
    assert all(rows[pid]["split"] == split for pid, split in pinned.items())
    # linked to a pinned training piece and to nothing held out: the whole unit trains
    assert rows["big/same_tune_as_train"]["unit"] == rows[train[0]]["unit"] and rows["big/same_tune_as_train"]["split"] == "train"


def test_doubled_parts_are_removed(tmp_path):
    parsed = tmp_path / "parsed"
    top, second = tune(1, n=40), tune(2, n=40, start=67)
    bass = under(tune(3, n=40, start=55), 0)
    octave_below = [(p - 12, d) for p, d in bass]                       # a second continuo part
    save(parsed, "trio", "doubled", [top, second, bass, octave_below])
    save(parsed, "trio", "plain", [tune(4, n=40), tune(5, n=40, start=67), under(tune(6, n=40, start=55), 0)])
    # a part that joins the bass for a third of the piece only is a voice of its own
    partly = octave_below[:13] + under(tune(7, n=27, start=50), 0)
    save(parsed, "trio", "partly", [tune(8, n=40), bass, partly])
    for i in range(8):
        save(parsed, "trio", f"more{i}", [tune(20 + i, n=40), under(tune(40 + i, n=40, start=55), 0)])

    keep = tmp_path / "keep"
    build(parsed, keep, "--sources", "trio", "--split-by", "piece")
    assert table(keep)["trio/doubled"]["voices"] == "4" and table(keep)["trio/doubled"]["voices_dropped"] == "0"

    out = tmp_path / "out"
    r = build(parsed, out, "--sources", "trio", "--split-by", "piece", "--drop-doubling", 0.6)
    rows = table(out)
    assert rows["trio/doubled"]["voices"] == "3" and rows["trio/doubled"]["voices_dropped"] == "1"
    assert rows["trio/plain"]["voices_dropped"] == "0" and rows["trio/partly"]["voices"] == "3"
    assert "doubled parts removed from 1 of the kept pieces" in r.stdout
    split = rows["trio/doubled"]["split"]
    got = T.decode(sequences(out, split)["trio/doubled@+0"])
    assert got.n_voices == 3
    # on a tie in size the upper voice of the pair goes: the true bass line stays at the bottom
    assert [(n.pitch, n.duration) for n in got.voices[2].notes] == octave_below
    assert [(n.pitch, n.duration) for n in got.voices[0].notes] == top
    build(parsed, tmp_path / "bad", "--sources", "trio", "--drop-doubling", 1.5, ok=False)


def test_keys_limits_the_transpositions_of_one_source(corpus, tmp_path):
    out = tmp_path / "out"
    build(corpus, out, "--sources", "small", "big", "--split-by", "piece", "--keys", "big=3")
    rows = table(out)
    names = list(sequences(out, "train"))
    for pid, r in rows.items():
        mine = [n for n in names if n.split("@")[0] == pid]
        if r["split"] != "train":
            assert not mine
        elif r["source"] == "big":
            assert len(mine) == 3 and pid + "@+0" in mine and r["transpositions"] == "3"
        else:
            assert len(mine) == 12
    # the choice of keys differs from piece to piece (a seeded hash), and is the same on every build
    chosen = {tuple(sorted(n.split("@")[1] for n in names if n.split("@")[0] == pid))
              for pid, r in rows.items() if r["source"] == "big" and r["split"] == "train"}
    assert len(chosen) > 5
    again = tmp_path / "again"
    build(corpus, again, "--sources", "small", "big", "--split-by", "piece", "--keys", "big=3")
    assert list(sequences(again, "train")) == names
    r = build(corpus, tmp_path / "bad", "--sources", "small", "--keys", "big=3", ok=False)
    assert "--keys" in r.stderr


def test_a_corpus_that_links_into_one_unit_is_reported(tmp_path):
    parsed = tmp_path / "parsed"
    shared = tune(77, n=16)
    for i in range(30):                                                # every piece quotes the same sixteen notes
        top = tune(200 + i, n=16) + shared
        save(parsed, "chain", f"c{i:02d}", [top, under(top, 9, [0, 3, 5])])
    r = build(parsed, tmp_path / "out", "--sources", "chain")
    assert "one split unit holds 30 of 30 pieces" in r.stderr and "--split-by piece" in r.stderr
    r = build(parsed, tmp_path / "out2", "--sources", "chain", "--split-by", "piece")
    assert "warning" not in r.stderr
    assert sum(v["split"] == "val" for v in table(tmp_path / "out2").values()) == 3
