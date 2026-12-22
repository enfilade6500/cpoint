"""Small helpers shared by the command-line tools."""
from __future__ import annotations

import os
import sys
import time


def safe_console() -> None:
    """Never let an unencodable character in a message stop a command.

    When output is redirected on Windows, Python encodes it with the ANSI code
    page, and a character outside it (in a file path or a piece title) would
    raise UnicodeEncodeError. Such characters are written as escapes instead.
    """
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="backslashreplace")
        except (AttributeError, ValueError, OSError):
            pass


def replace_file(src: str, dst: str, attempts: int = 20, delay: float = 0.05) -> None:
    """``os.replace`` that waits out a short lock on the files.

    On Windows a virus scanner or indexer can hold a freshly written file for a
    moment, and renaming it then fails with PermissionError. Retrying for a
    few seconds gets past that; any other error is raised at once.
    """
    for attempt in range(attempts):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt == attempts - 1:
                raise
            time.sleep(delay * (attempt + 1))
