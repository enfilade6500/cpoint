import os

import pytest

from cpoint import util


def test_replace_file_replaces(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.write_text("new")
    b.write_text("old")
    util.replace_file(str(a), str(b))
    assert b.read_text() == "new" and not a.exists()


def test_replace_file_waits_out_a_short_lock(tmp_path, monkeypatch):
    a, b = tmp_path / "a", tmp_path / "b"
    a.write_text("new")
    real, calls = os.replace, {"n": 0}

    def flaky(src, dst):
        calls["n"] += 1
        if calls["n"] <= 3:
            raise PermissionError("locked")
        real(src, dst)

    monkeypatch.setattr(util.os, "replace", flaky)
    util.replace_file(str(a), str(b), delay=0.001)
    assert calls["n"] == 4 and b.read_text() == "new"


def test_replace_file_gives_up_and_passes_other_errors_through(tmp_path, monkeypatch):
    def locked(src, dst):
        raise PermissionError("locked")

    monkeypatch.setattr(util.os, "replace", locked)
    with pytest.raises(PermissionError):
        util.replace_file("a", "b", attempts=3, delay=0.001)
    monkeypatch.undo()
    with pytest.raises(FileNotFoundError):
        util.replace_file(str(tmp_path / "missing"), str(tmp_path / "b"))


def test_safe_console_does_not_raise(capsys):
    util.safe_console()
    print("caf\u00e9 \u2192 ok")
    assert "ok" in capsys.readouterr().out
