"""scripts/blind_test.py: what goes into a blind listening test, and how a filled-in sheet is scored."""
import csv
import importlib.util
import json
import os
import random
import subprocess
import sys

import pytest

from cpoint import midi
from cpoint import tokens as T
from cpoint.score import Score, make_score

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(REPO, "scripts", "blind_test.py")
BUILD = os.path.join(REPO, "scripts", "build_dataset.py")

spec = importlib.util.spec_from_file_location("blind_test_script", SCRIPT)
blind = importlib.util.module_from_spec(spec)
spec.loader.exec_module(blind)


def piece(seed, quarters, name="test"):
    """Four voices of `quarters` quarter notes; no two seeds share a long run."""
    rng = random.Random(seed)
    pitch, top = 72, []
    for _ in range(quarters):
        top.append((pitch, 1))
        pitch = min(84, max(62, pitch + rng.choice([-5, -4, -3, -2, -1, 1, 2, 3, 4, 5])))
    lower = [[(p - by - (i * step) % 5, d) for i, (p, d) in enumerate(top)] for by, step in ((5, 1), (10, 2), (19, 3))]
    return make_score([top] + lower, piece_id=name)


def run(*args, ok=True):
    r = subprocess.run([sys.executable, SCRIPT, *map(str, args)], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                       text=True)
    assert (r.returncode == 0) == ok, r.stdout + r.stderr
    return r


def key_of(out):
    with open(os.path.join(out, "key", "key.tsv"), encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def record(index, score, **more):
    return dict({"index": index, "seed": 100 + index, "ids": [int(t) for t in T.encode(score)], "ended": "eos",
                 "max_bars": 24}, **more)


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    """A dataset of 24 pieces of 8 to 100 quarters (12 held out), and a file of 10 usable samples plus 5 that are not."""
    root = tmp_path_factory.mktemp("blind")
    parsed = root / "parsed"
    os.makedirs(parsed / "src")
    for i in range(24):
        piece(i, 8 + 4 * i, f"src/p{i:02d}").save(str(parsed / "src" / f"p{i:02d}.json.gz"))
    r = subprocess.run([sys.executable, BUILD, str(parsed), str(root / "ds"), "--sources", "src", "--split-by", "piece",
                        "--val-frac", "0.25", "--test-frac", "0.25", "--transpose", "-2", "2"],
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    with open(root / "ds" / "pieces.tsv", encoding="utf-8", newline="") as fh:
        split = {row["piece_id"]: row["split"] for row in csv.DictReader(fh, delimiter="\t")}
    assert sum(s in ("val", "test") for s in split.values()) == 12

    lines = [json.dumps(record(i, piece(500 + i, 40))) for i in range(10)]
    cut = record(10, piece(510, 40), ended="max_new")
    cut["ids"] = cut["ids"][:-1]                                      # stopped by the context: no end token
    capped = record(11, piece(511, 40))
    capped["max_bars"] = sum(t == T.BAR for t in capped["ids"])        # the end --max-bars forces
    lines += [json.dumps(cut), json.dumps(capped), "this is not JSON", json.dumps({"index": 13, "ids": [1, 2]}),
              json.dumps(record(14, piece(514, 40), ended="error"))]
    samples = root / "samples.jsonl"
    samples.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"root": root, "parsed": parsed, "ds": root / "ds", "samples": samples, "split": split}


def make(corpus, out, *args, ok=True):
    return run("make", "--dataset", corpus["ds"], "--parsed", corpus["parsed"], "--out", out, *args, ok=ok)


def test_make_writes_a_balanced_test_of_equalized_clips(corpus, tmp_path):
    out = tmp_path / "t"
    r = make(corpus, out, "--samples", corpus["samples"], "--n", 6, "--seed", 1)
    assert "15 samples, 10 ended by themselves" in r.stdout
    assert "12 clips" in r.stdout and "6 real pieces and 6 model samples" in r.stdout
    key = key_of(out)
    assert [int(k["clip"]) for k in key] == list(range(1, 13))
    assert sorted(os.listdir(out)) == ["answers.txt"] + [f"clip_{i:02d}.mid" for i in range(1, 13)] + ["key"]
    bach = [k for k in key if k["truth"] == "bach"]
    model = [k for k in key if k["truth"] == "model"]
    assert len(bach) == len(model) == 6

    # the real clips are held-out pieces, each used once; the model clips are samples that ended by themselves
    assert len({k["source"] for k in bach}) == 6
    assert all(corpus["split"][k["source"]] in ("val", "test") for k in bach)
    used = {int(k["source"].split("#")[1]) for k in model}
    assert len(used) == 6 and used <= set(range(10)) and all(k["source"].startswith("samples.jsonl#") for k in model)

    # every clip is what the tokens give, rendered alike: a real piece is transposed within the training range
    records = [json.loads(line) for line in corpus["samples"].read_text(encoding="utf-8").splitlines()[:10]]
    for k in key:
        with open(out / f"clip_{int(k['clip']):02d}.mid", "rb") as fh:
            data = fh.read()
        if k["truth"] == "model":
            want = T.decode(records[int(k["source"].split("#")[1])]["ids"])
        else:
            assert -2 <= int(k["transposed"]) <= 2
            original = Score.load(str(corpus["parsed"] / "src" / (k["source"].split("/")[1] + ".json.gz")))
            want = T.decode(T.encode(original.transpose(int(k["transposed"]))))
            assert k["source"].split("/")[1].encode() not in data and b"src" not in data
        assert data == midi.midi_bytes(want, program=midi.SQUARE_LEAD)[1]
        assert int(k["bars"]) == len(want.bars) and float(k["quarters"]) == float(want.duration)
    assert len({int(k["transposed"]) for k in bach}) > 1

    # lengths are matched: all samples have 40 quarters, so the six held-out pieces nearest to 40 are the ones used
    lengths = {pid: 8 + 4 * int(pid[-2:]) for pid, s in corpus["split"].items() if s in ("val", "test")}
    nearest = sorted(abs(q - 40) for q in lengths.values())[:6]
    assert sorted(abs(lengths[k["source"]] - 40) for k in bach) == nearest

    # the sheet lists every clip and tells nothing
    sheet = (out / "answers.txt").read_text(encoding="utf-8")
    assert [line for line in sheet.splitlines() if not line.startswith("#")] == [str(i) for i in range(1, 13)]
    settings = json.loads((out / "key" / "settings.json").read_text(encoding="utf-8"))
    assert settings["n"] == 6 and settings["seed"] == 1


def test_order_and_choice_follow_the_seed(corpus, tmp_path):
    a, b, c, d = (tmp_path / x for x in "abcd")
    for out, seed in ((a, 1), (b, 1), (c, 2)):
        make(corpus, out, "--samples", corpus["samples"], "--n", 5, "--seed", seed)
    make(corpus, d, "--samples", corpus["samples"], "--n", 5)            # no seed: a random one
    assert key_of(a) == key_of(b) and key_of(a) != key_of(c) and key_of(a) != key_of(d)
    for i in range(1, 11):
        assert (a / f"clip_{i:02d}.mid").read_bytes() == (b / f"clip_{i:02d}.mid").read_bytes()
    truths = ["".join(k["truth"][0] for k in key_of(x)) for x in (a, c, d)]
    assert all(t.count("b") == 5 for t in truths) and any(t != "bbbbbmmmmm" and t != "mmmmmbbbbb" for t in truths)
    e = tmp_path / "e"
    make(corpus, e, "--samples", corpus["samples"], "--n", 5, "--seed", 1, "--no-transpose")
    assert {k["transposed"] for k in key_of(e) if k["truth"] == "bach"} == {"0"}


def test_make_refuses_what_would_spoil_a_test(corpus, tmp_path):
    out = tmp_path / "t"
    make(corpus, out, "--samples", corpus["samples"], "--n", 6, "--seed", 1)
    before = key_of(out)
    r = make(corpus, out, "--samples", corpus["samples"], "--n", 2, "--seed", 2, ok=False)
    assert "already holds a test" in r.stderr and key_of(out) == before
    make(corpus, out, "--samples", corpus["samples"], "--n", 2, "--seed", 2, "--force")
    assert len(key_of(out)) == 4 and sorted(f for f in os.listdir(out) if f.endswith(".mid")) == [
        f"clip_{i:02d}.mid" for i in range(1, 5)]

    r = make(corpus, tmp_path / "x", "--samples", corpus["samples"], "--n", 11, ok=False)
    assert "only 10 samples ended by themselves" in r.stderr
    many = tmp_path / "many.jsonl"
    many.write_text("\n".join(json.dumps(record(i, piece(700 + i, 16))) for i in range(13)) + "\n", encoding="utf-8")
    r = make(corpus, tmp_path / "y", "--samples", many, "--n", 13, ok=False)
    assert "12 held-out pieces" in r.stderr
    assert "does not exist" in make(corpus, tmp_path / "z", "--samples", tmp_path / "none.jsonl", ok=False).stderr
    assert "does not exist" in make(corpus, tmp_path / "z", "--ckpt", tmp_path / "none.pt", ok=False).stderr
    r = run("make", "--samples", corpus["samples"], "--dataset", corpus["parsed"], "--parsed", corpus["parsed"],
            "--out", tmp_path / "w", ok=False)
    assert "not a dataset directory" in r.stderr
    assert not (tmp_path / "z").exists() and not (tmp_path / "w").exists()


def test_several_groups_of_samples(corpus, tmp_path):
    other = tmp_path / "other.jsonl"
    other.write_text("\n".join(json.dumps(record(i, piece(800 + i, 24))) for i in range(4)) + "\n", encoding="utf-8")
    out = tmp_path / "t"
    make(corpus, out, "--samples", f"plain={corpus['samples']}", f"harmonized={other}", "--n", 3, "--seed", 4)
    key = key_of(out)
    count = {g: sum(k["group"] == g for k in key) for g in ("bach", "plain", "harmonized")}
    assert count == {"bach": 6, "plain": 3, "harmonized": 3}
    assert all((k["truth"] == "bach") == (k["group"] == "bach") for k in key)
    r = make(corpus, tmp_path / "u", "--samples", f"a={corpus['samples']}", f"a={other}", "--n", 2, ok=False)
    assert "its own name" in r.stderr
    r = make(corpus, tmp_path / "v", "--samples", f"bach={other}", "--n", 2, ok=False)
    assert "its own name" in r.stderr


def test_statistics():
    assert blind.binomial_tail(12, 16) == 2517 / 65536 and blind.binomial_tail(0, 9) == 1.0
    assert blind.binomial_tail(5, 5) == 1 / 32
    assert [blind.five_percent_line(n) for n in (4, 5, 16, 24, 30)] == [None, 5, 12, 17, 20]
    # exact: of the 20 ways to split six ratings three and three, two are as far apart as this one
    assert blind.permutation_p([4, 5, 5], [1, 1, 2]) == 2 / 20
    assert blind.permutation_p([3, 3], [3, 3]) == 1.0
    assert blind.permutation_p([1, 2, 3, 4], [1, 2, 3, 4]) == 1.0
    assert blind.permutation_p([5, 4], [4, 5, 3]) == blind.permutation_p([4, 5, 3], [5, 4])
    # sampled (more splits than are enumerated): a clear difference and none at all
    assert blind.permutation_p([5] * 15, [1] * 15) < 0.001
    assert blind.permutation_p([1, 2, 3, 4, 5] * 3, [5, 4, 3, 2, 1] * 3) == 1.0
    p = blind.permutation_p([3, 4, 5, 3, 4, 5, 4, 4, 3, 5, 4, 4], [3, 3, 4, 2, 4, 3, 3, 4, 2, 3, 4, 3])
    assert 0.001 < p < 0.05 and p == blind.permutation_p([3, 4, 5, 3, 4, 5, 4, 4, 3, 5, 4, 4],
                                                         [3, 3, 4, 2, 4, 3, 3, 4, 2, 3, 4, 3])


def test_score_compares_the_sheet_with_the_key(corpus, tmp_path):
    out = tmp_path / "t"
    make(corpus, out, "--samples", corpus["samples"], "--n", 6, "--seed", 1)
    assert "not filled in yet" in run("score", out, ok=False).stderr
    key = key_of(out)
    bach = [int(k["clip"]) for k in key if k["truth"] == "bach"]
    model = [int(k["clip"]) for k in key if k["truth"] == "model"]
    wrong = {bach[0], model[0], model[1]}                          # 9 of 12 right; one real piece called model
    lines = ["\ufeff# a comment, and a byte-order mark as some editors add"]
    for k in key:
        c, truth = int(k["clip"]), k["truth"]
        guess = ("model" if truth == "bach" else "bach") if c in wrong else truth
        rating = 4 if truth == "bach" else 2
        if c == bach[1]:
            rating = 5
        if c == model[5]:
            lines.append(f"{c}")                                   # skipped
        elif c % 3 == 0:
            lines.append(f"{c}  {guess[0]}  {rating}   # so so")
        elif c % 3 == 1:
            lines.append(f"{c},{guess.upper()},{rating}")
        else:
            lines.append(f"{c};{rating};{guess[0].upper()}")
    (out / "answers.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    r = run("score", out)
    text = (out / "result.md").read_text(encoding="utf-8")
    assert text in r.stdout
    assert "12 clips: 6 real pieces, 6 model samples. Answered: 11 guesses, 11 ratings." in text
    assert "Correct: **8 of 11** (73%)" in text
    assert f"8 or more of 11 right {100 * blind.binomial_tail(8, 11):.1f}% of the time" in text
    assert "It gets 9 or more right less than 5% of the time." in text
    assert "Real pieces called Bach: 5 of 6." in text and "Model samples called Bach: 2 of 5." in text
    assert "| real pieces | 6 | 4.17 | 4 |" in text and "| model | 5 | 2.00 | 2 |" in text
    assert "Real pieces minus model: +2.17." in text
    p = blind.permutation_p([4, 5, 4, 4, 4, 4], [2, 2, 2, 2, 2])
    assert p == 1 / 462 and f"at least this large {100 * p:.1f}% of the time" in text
    row = next(line for line in text.splitlines() if line.startswith(f"| {bach[0]} |"))
    assert "| Bach | Model | no | 4 |" in row
    skipped = next(line for line in text.splitlines() if line.startswith(f"| {model[5]} |"))
    assert [cell.strip() for cell in skipped.split("|")[3:6]] == ["", "", ""]

    def sheet(*rows):
        (out / "answers.txt").write_text("\n".join(rows) + "\n", encoding="utf-8")
        return run("score", out, ok=False).stderr

    assert "'13' is not a clip number between 1 and 12" in sheet("13 b 3")
    assert "line 2: clip 1 has two lines" in sheet("1 b 3", "1 m 2")
    assert "cannot read 'x'" in sheet("1 x 3")
    assert "cannot read '7'" in sheet("2 b 7")
    assert "cannot read 'm'" in sheet("2 b m")
    assert "holds no test" in run("score", tmp_path, ok=False).stderr
    # a sheet saved as UTF-16 with Windows line ends reads the same as a plain one
    (out / "answers.txt").write_bytes("1 b 3\r\n2 m 5\r\n".encode("utf-16"))
    wide = run("score", out).stdout
    (out / "answers.txt").write_bytes(b"1 b 3\r\n2 m 5\r\n")
    assert run("score", out).stdout == wide and "Answered: 2 guesses, 2 ratings." in wide
    # only guesses, or only ratings, are fine
    (out / "answers.txt").write_text("1 b\n2 m\n", encoding="utf-8")
    assert "## Ratings" not in run("score", out).stdout
    (out / "answers.txt").write_text("1 3\n2 5\n", encoding="utf-8")
    assert "## Bach or model" not in run("score", out).stdout


def test_fresh_samples_from_a_checkpoint(corpus, tmp_path):
    pytest.importorskip("torch")
    from cpoint import train
    assert train.main(["--synthetic", "--out", str(tmp_path / "run"), "--config", os.path.join(REPO, "configs", "tiny.json"),
                       "--max-steps", "3", "--device", "cpu"]) == 0
    out = tmp_path / "t"
    r = make(corpus, out, "--ckpt", tmp_path / "run" / "ckpt_last.pt", "--n", 2, "--seed", 7, "--min-bars", 1,
             "--max-bars", 6, "--device", "cpu")
    assert "4 clips" in r.stdout and "ended:" not in r.stdout and "sample 0" not in r.stdout
    key = key_of(out)
    model = [k for k in key if k["truth"] == "model"]
    assert len(model) == 2 and len(key) == 4 and len({k["seed"] for k in model}) == 2
    assert sorted(os.listdir(out / "key")) == ["key.tsv", "samples.jsonl", "settings.json"]
    with open(out / "key" / "samples.jsonl", encoding="utf-8") as fh:
        records = {r["seed"]: r for r in map(json.loads, fh)}
    for k in model:
        rec = records[int(k["seed"])]
        assert rec["ended"] == "eos" and sum(t == T.BAR for t in rec["ids"]) < 6 == rec["max_bars"]
        assert rec["temperature"] == 1.0 and rec["top_p"] == 0.95 and rec["min_bars"] == 1
        with open(out / f"clip_{int(k['clip']):02d}.mid", "rb") as fh:
            assert fh.read() == midi.midi_bytes(T.decode(rec["ids"]), program=midi.SQUARE_LEAD)[1]
    assert "less than --max-bars" in make(corpus, tmp_path / "u", "--ckpt", tmp_path / "run" / "ckpt_last.pt",
                                          "--min-bars", 6, "--max-bars", 6, ok=False).stderr


# ------------------------------------------------------------------------------------------- pairs

def test_passage_cuts_the_same_bars_for_the_composer_and_for_the_prompt():
    score = piece(3, 40)                                   # ten bars of four quarters, four voices
    ids = [int(t) for t in T.encode(score)]
    bars = T.bar_starts(ids)
    whole, prompt = blind.passage(ids, 0, 2, 3)
    assert whole == ids[:bars[5]] and prompt == ids[:bars[2] + 1] and whole[0] == T.BOS and prompt[-1] == T.BAR
    assert whole[:len(prompt)] == prompt and T.EOS not in whole

    whole, prompt = blind.passage(ids, 4, 2, 3)            # bars 5 to 9 of the piece
    assert whole[0] == T.CONT and whole[:len(prompt)] == prompt and prompt[-1] == T.BAR
    assert sum(t == T.BAR for t in prompt) == 3 and sum(t == T.BAR for t in whole) == 5 and T.EOS not in whole
    cut = T.decode(whole)
    assert len(cut.bars) == 5 and float(cut.duration) == 20
    for mine, voice in zip(cut.voices, score.voices):
        assert [n.pitch for n in mine.notes] == [n.pitch for n in voice.notes[16:36]]
    whole, _ = blind.passage(ids, 5, 2, 2)                 # up to the last bar but one
    assert sum(t == T.BAR for t in whole) == 4 and T.EOS not in whole
    for start, n_prompt, n_more in ((0, 5, 5), (6, 2, 2), (8, 1, 1)):
        with pytest.raises((ValueError, IndexError)):
            blind.passage(ids, start, n_prompt, n_more)


def test_passages_from_inside_a_piece_keep_clear_of_its_ends():
    assert list(blind.middle_starts(10, 3)) == [3, 4, 5]       # the last one covers bars 6 to 8 of ten
    assert list(blind.middle_starts(8, 3)) == [3] and list(blind.middle_starts(7, 3)) == []
    for n_bars in range(1, 60):
        for span in (2, 5, 12):
            for start in blind.middle_starts(n_bars, span):
                assert start >= span and start + span <= n_bars - 2


def test_sign_flip_test():
    assert blind.sign_flip_p([1, 1, 1]) == 2 / 8           # of the 8 ways to swap, two give a sum of 3 or -3
    assert blind.sign_flip_p([2, -1]) == 1.0
    assert blind.sign_flip_p([0, 0, 3]) == 1.0 and blind.sign_flip_p([0, 0]) == 1.0
    assert blind.sign_flip_p([2, 2, 2, 2, 2, 2]) == 2 / 64
    assert blind.sign_flip_p([1, -1, 2, -2]) == 1.0
    assert blind.sign_flip_p([3, 1]) == blind.sign_flip_p([-3, -1]) == 0.5
    assert blind.sign_flip_p([]) != blind.sign_flip_p([])  # nothing rated: not a number
    assert blind.sign_flip_p([1] * 20) < 0.001             # sampled: more swaps than are enumerated
    assert blind.sign_flip_p([1, -1] * 10) == 1.0


def write_pairs_key(out, rows):
    os.makedirs(out / "key")
    with open(out / "key" / "key.tsv", "w", encoding="utf-8") as fh:
        fh.write("pair\tbach\tkind\tsource\tfrom_bar\tvoices\tbars\tseed\ttries\n")
        for number, (letter, kind) in enumerate(rows, 1):
            fh.write(f"{number}\t{letter}\t{kind}\tsrc/p{number:02d}\t{1 if kind == 'opening' else 9}\t3\t12\t{number}\t1\n")


def test_score_of_a_pairs_test(tmp_path):
    out = tmp_path / "t"
    write_pairs_key(out, [("a", "opening"), ("b", "middle"), ("b", "opening"), ("a", "middle"), ("a", "opening"),
                          ("b", "middle")])
    (out / "answers.txt").write_text("# nothing yet\n1\n2\n", encoding="utf-8")
    assert "not filled in yet" in run("score", out, ok=False).stderr
    # right: 1, 2, 3, 5; wrong: 4; skipped: 6. Ratings as (a, b); Bach's clip is a, b, b, a, a.
    (out / "answers.txt").write_text("\ufeff1 a 5 2\n2, B, 3, 4\n3;b;2;2\n4 b 4 1   # sure\n5 A\n6\n", encoding="utf-8")
    r = run("score", out)
    text = (out / "result.md").read_text(encoding="utf-8")
    assert text in r.stdout
    assert "6 pairs:" in text and "Answered: 5 picks, 4 pairs rated." in text
    assert "All pairs: **4 of 5** right (80%)" in text
    assert f"4 or more of 5 right {100 * blind.binomial_tail(4, 5):.1f}% of the time" in text
    assert "It gets 5 or more right less than 5% of the time." in text
    assert "Openings of pieces: 3 of 3 right." in text and "Passages from inside pieces: 1 of 2 right." in text
    # Bach's ratings 5, 4, 2, 4 against the model's 2, 3, 2, 1
    assert "| Bach's continuation | 4 | 3.75 |" in text and "| the model's continuation | 4 | 2.00 |" in text
    assert "Bach's was rated higher in 3 pairs, the model's in 0, equal in 1." in text
    p = blind.sign_flip_p([3, 1, 0, 3])
    assert p == 2 / 8 and f"Bach minus model: +1.75." in text and f"at least this large {100 * p:.1f}% of the time" in text
    rows = {int(line.split("|")[1]): [c.strip() for c in line.split("|")[2:8]]
            for line in text.splitlines() if line.startswith("| ") and line.split("|")[1].strip().isdigit()}
    assert rows[1] == ["a", "a", "yes", "5", "2", "opening"] and rows[2] == ["b", "b", "yes", "4", "3", "middle"]
    assert rows[4] == ["a", "b", "no", "4", "1", "middle"] and rows[5][:5] == ["a", "a", "yes", "", ""]
    assert rows[6][:5] == ["b", "", "", "", ""]

    def sheet(*lines):
        (out / "answers.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        return run("score", out, ok=False).stderr

    assert "'7' is not a pair number between 1 and 6" in sheet("7 a")
    assert "pair 2 has two lines" in sheet("2 a", "2 b")
    assert "one rating only" in sheet("1 a 3")
    assert "cannot read 'c'" in sheet("1 c")
    assert "cannot read '4'" in sheet("1 a 3 3 4")
    assert "cannot read '6'" in sheet("1 a 6 1")
    # one kind of passage only: no breakdown
    only = tmp_path / "u"
    write_pairs_key(only, [("a", "opening"), ("b", "opening")])
    (only / "answers.txt").write_text("1 a\n2 a\n", encoding="utf-8")
    text = run("score", only).stdout
    assert "All pairs: **1 of 2** right" in text and "Openings of pieces" not in text and "## Ratings" not in text
    assert "even a perfect score would not rule out guessing" in text


def test_pairs_from_a_checkpoint(corpus, tmp_path):
    pytest.importorskip("torch")
    from cpoint import train
    with open(os.path.join(REPO, "configs", "tiny.json"), encoding="utf-8") as fh:
        cfg = dict(json.load(fh), context=256, batch_size=4)
    (tmp_path / "cfg.json").write_text(json.dumps(cfg), encoding="utf-8")
    assert train.main(["--synthetic", "--out", str(tmp_path / "run"), "--config", str(tmp_path / "cfg.json"),
                       "--max-steps", "2", "--device", "cpu"]) == 0
    ckpt = tmp_path / "run" / "ckpt_last.pt"

    def pairs(out, *args, ok=True):
        return run("pairs", "--ckpt", ckpt, "--dataset", corpus["ds"], "--parsed", corpus["parsed"], "--out", out,
                   "--prompt-bars", 1, "--bars", 2, "--device", "cpu", *args, ok=ok)

    out = tmp_path / "t"
    r = pairs(out, "--n", 6, "--seed", 5)
    assert "wrote 6 pairs" in r.stdout and "ended:" not in r.stdout and "sample 0" not in r.stdout
    assert sorted(os.listdir(out)) == ["answers.txt", "key"] + [f"pair_{i:02d}_{x}.mid" for i in range(1, 7) for x in "ab"]
    assert sorted(os.listdir(out / "key")) == ["bach.jsonl", "key.tsv", "samples.jsonl", "settings.json"]
    key = key_of(out)
    bach = [json.loads(line) for line in (out / "key" / "bach.jsonl").read_text(encoding="utf-8").splitlines()]
    model = [json.loads(line) for line in (out / "key" / "samples.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [k["pair"] for k in key] == [str(i) for i in range(1, 7)] == [str(b["index"]) for b in bach]
    assert sorted(k["kind"] for k in key) == ["middle"] * 3 + ["opening"] * 3
    assert len({k["source"] for k in key}) == 6 and all(corpus["split"][k["source"]] in ("val", "test") for k in key)
    assert {k["bach"] for k in key} <= {"a", "b"} and len({m["seed"] for m in model}) == 6
    for k, b, m in zip(key, bach, model):
        assert m["index"] == b["index"] == int(k["pair"]) and m["ended"] == "eos" and m["prefix"] == b["prefix"]
        prompt = b["prefix"]
        assert b["ids"][:len(prompt)] == prompt == m["ids"][:len(prompt)] and prompt[-1] == T.BAR
        assert b["ids"][len(prompt):] != m["ids"][len(prompt):]
        assert m["min_bars"] == m["max_bars"] == 3 and m["temperature"] == 1.0 and m["top_p"] == 0.95
        theirs, mine = T.decode(b["ids"]), T.decode(m["ids"])
        assert len(theirs.bars) == len(mine.bars) == 3 == int(k["bars"])
        # the composer's clip is the piece's own bars: bar `from_bar` and the two after it
        original = Score.load(str(corpus["parsed"] / "src" / (k["source"].split("/")[1] + ".json.gz")))
        start = int(k["from_bar"]) - 1
        assert (k["kind"] == "opening") == (start == 0) and start + 3 <= len(original.bars) - 2
        for voice, cut in zip(original.voices, theirs.voices):
            assert [n.pitch for n in cut.notes] == [n.pitch for n in voice.notes[4 * start:4 * start + 12]]
        # the first bar of the model's clip is the composer's too
        for voice, cut in zip(original.voices, mine.voices):
            assert [n.pitch for n in cut.notes if n.onset < 4] == [n.pitch for n in voice.notes[4 * start:4 * start + 4]]
        files = {x: (out / f"pair_{int(k['pair']):02d}_{x}.mid").read_bytes() for x in "ab"}
        other = "ab"[k["bach"] == "a"]
        assert files[k["bach"]] == midi.midi_bytes(theirs, program=midi.SQUARE_LEAD)[1]
        assert files[other] == midi.midi_bytes(mine, program=midi.SQUARE_LEAD)[1]
        assert k["source"].split("/")[1].encode() not in files["a"] + files["b"]
    sheet = (out / "answers.txt").read_text(encoding="utf-8")
    assert [line for line in sheet.splitlines() if not line.startswith("#")] == [str(i) for i in range(1, 7)]

    # the same seed gives the same test; the sheet of a pairs test is scored as one
    again = tmp_path / "again"
    pairs(again, "--n", 6, "--seed", 5)
    assert key_of(again) == key and all((again / f).read_bytes() == (out / f).read_bytes()
                                        for f in os.listdir(out) if f.endswith(".mid"))
    (out / "answers.txt").write_text("".join(f"{k['pair']} {k['bach']} 3 3\n" for k in key), encoding="utf-8")
    assert "All pairs: **6 of 6** right" in run("score", out).stdout

    assert "already holds a test" in pairs(out, "--n", 2, ok=False).stderr
    pairs(out, "--n", 2, "--seed", 6, "--where", "opening", "--force")
    assert [k["kind"] for k in key_of(out)] == ["opening"] * 2
    assert sorted(f for f in os.listdir(out) if f.endswith(".mid")) == [f"pair_{i:02d}_{x}.mid" for i in (1, 2) for x in "ab"]
    assert not (out / "result.md").exists()
    r = pairs(tmp_path / "long", "--n", 2, "--bars", 40, ok=False)
    assert "no held-out piece has the 43 bars" in r.stderr and not (tmp_path / "long").exists()
    r = run("pairs", "--ckpt", tmp_path / "none.pt", "--dataset", corpus["ds"], "--parsed", corpus["parsed"],
            "--out", tmp_path / "x", ok=False)
    assert "does not exist" in r.stderr and not (tmp_path / "x").exists()
