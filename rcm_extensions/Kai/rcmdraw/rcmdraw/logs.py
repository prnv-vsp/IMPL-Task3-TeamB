"""Everything the app prints or logs, in one place, for the UI's log panel and logs/rcmdraw.log.

setup() (once per process, idempotent) collects:
  - Python logging (all loggers that reach the root, level DEBUG for rcmdraw.*),
  - everything written to stdout and stderr (print, Streamlit's own messages, tracebacks),
  - uncaught exceptions in threads (pose monitor, camera, playback),
  - the robot process: its log lines and its stderr (forwarded by robot.process.ProcessRunner).
Each entry: (time, level, source, text). The newest MAX_ENTRIES stay in memory; the file rotates at 5 MB.
"""
from __future__ import annotations

import io
import logging
import logging.handlers
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

LOG_DIR = Path(__file__).resolve().parents[1] / "logs"
LOG_FILE = LOG_DIR / "rcmdraw.log"
MAX_ENTRIES = 5000
LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR")

_lock = threading.Lock()
_entries: deque = deque(maxlen=MAX_ENTRIES)
_counter = 0
_installed = False


@dataclass(frozen=True)
class Entry:
    n: int
    t: float
    level: str
    source: str
    text: str

    def line(self) -> str:
        stamp = time.strftime("%H:%M:%S", time.localtime(self.t)) + f".{int(self.t * 1000) % 1000:03d}"
        return f"{stamp} {self.level:<7} {self.source}: {self.text}"


def _add(level: str, source: str, text: str) -> None:
    global _counter
    with _lock:
        _counter += 1
        _entries.append(Entry(_counter, time.time(), level, source, text))


class _BufferHandler(logging.Handler):
    def emit(self, record):
        try:
            text = record.getMessage()
            if record.exc_info:
                text += "\n" + logging.Formatter().formatException(record.exc_info)
            level = record.levelname if record.levelname in LEVELS else ("ERROR" if record.levelno >= 40 else "INFO")
            _add(level, record.name, text)
        except Exception:                               # logging must never break the app
            pass


class _Tee(io.TextIOBase):
    """Writes through to the real stream and adds every complete line to the buffer and the file."""

    def __init__(self, stream, source: str, level: str, file_logger: logging.Logger):
        self._stream, self._source, self._level, self._file = stream, source, level, file_logger
        self._part = ""
        self._local = threading.local()

    def write(self, s):
        n = self._stream.write(s)
        if getattr(self._local, "busy", False):         # never recurse
            return n
        self._local.busy = True
        try:
            self._part += s
            *lines, self._part = self._part.split("\n")
            for line in lines:
                if line.strip():
                    level = "ERROR" if self._level == "WARNING" and _looks_like_error(line) else self._level
                    _add(level, self._source, line.rstrip())
                    self._file.log(logging.WARNING if level != "INFO" else logging.INFO, "[%s] %s", self._source, line)
        finally:
            self._local.busy = False
        return n

    def flush(self):
        self._stream.flush()

    def isatty(self):
        return getattr(self._stream, "isatty", lambda: False)()

    def fileno(self):
        return self._stream.fileno()

    @property
    def encoding(self):
        return getattr(self._stream, "encoding", "utf-8")


def _looks_like_error(line: str) -> bool:
    return line.startswith(("Traceback", "  File ")) or "Error" in line.split(":")[0]


def setup() -> None:
    """Install the collectors once per process (Streamlit reruns the script, so this is idempotent)."""
    global _installed
    if _installed:
        return
    _installed = True
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s")
    file_handler = logging.handlers.RotatingFileHandler(LOG_FILE, maxBytes=5_000_000, backupCount=3, encoding="utf-8")
    file_handler.setFormatter(fmt)
    terminal = logging.StreamHandler(sys.__stderr__)     # the terminal, past the tee (no double entries)
    terminal.setFormatter(fmt)
    root = logging.getLogger()
    root.addHandler(_BufferHandler())
    root.addHandler(file_handler)
    root.addHandler(terminal)
    if root.level > logging.INFO or root.level == logging.NOTSET:
        root.setLevel(logging.INFO)
    logging.getLogger("rcmdraw").setLevel(logging.DEBUG)
    console = logging.getLogger("rcmdraw.console")       # stdout / stderr lines -> the file only (no recursion)
    console.propagate = False
    console.addHandler(file_handler)
    console.setLevel(logging.INFO)
    sys.stdout = _Tee(sys.stdout, "stdout", "INFO", console)
    sys.stderr = _Tee(sys.stderr, "stderr", "WARNING", console)

    def thread_hook(args):
        logging.getLogger("rcmdraw.thread").error(
            "uncaught exception in thread %s", getattr(args.thread, "name", "?"),
            exc_info=(args.exc_type, args.exc_value, args.exc_traceback))
    threading.excepthook = thread_hook
    logging.getLogger("rcmdraw").info("log started (file %s)", LOG_FILE)


def entries(min_level: str = "DEBUG", contains: str = "", limit: int | None = None) -> list[Entry]:
    lo = LEVELS.index(min_level) if min_level in LEVELS else 0
    needle = contains.lower()
    with _lock:
        out = [e for e in _entries if LEVELS.index(e.level) >= lo
               and (not needle or needle in e.text.lower() or needle in e.source.lower())]
    return out[-limit:] if limit else out


def count(level: str = "ERROR", since: int = 0) -> int:
    with _lock:
        return sum(1 for e in _entries if e.level == level and e.n > since)


def last_n() -> int:
    with _lock:
        return _counter


def text(min_level: str = "DEBUG", contains: str = "") -> str:
    return "\n".join(e.line() for e in entries(min_level, contains))


def clear() -> None:
    with _lock:
        _entries.clear()
