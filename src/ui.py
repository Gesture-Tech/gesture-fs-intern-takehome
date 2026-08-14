"""Terminal presentation layer.

All rendering lives here so pipeline.py stays focused on the RAG logic.
Uses plain ANSI escapes only (no extra dependencies) and degrades
gracefully: colour is dropped when the output is piped or NO_COLOR is
set, and unicode glyphs fall back to ASCII when the console encoding
cannot represent them.
"""

from __future__ import annotations

import os
import shutil
import sys
import textwrap
import threading
import time
from typing import Iterable

MAX_WIDTH = 84
SOURCE_PREVIEW_CHARS = 200


# ──────────────────────────────────────────────
# Capability detection
# ──────────────────────────────────────────────
def _enable_windows_ansi() -> bool:
    """Turn on virtual-terminal processing so escapes render on Windows."""
    try:
        import ctypes

        kernel32 = ctypes.windll.kernel32
        handle = kernel32.GetStdHandle(-11)  # STD_OUTPUT_HANDLE
        mode = ctypes.c_uint32()
        if not kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
            return False
        # 0x4 = ENABLE_VIRTUAL_TERMINAL_PROCESSING
        return bool(kernel32.SetConsoleMode(handle, mode.value | 0x4))
    except Exception:
        return False


def _supports_colour() -> bool:
    if os.environ.get("NO_COLOR"):  # https://no-color.org/
        return False
    if not sys.stdout.isatty():  # piped to a file or another process
        return False
    if sys.platform == "win32":
        return _enable_windows_ansi()
    return True


def _supports_unicode() -> bool:
    """True when the console encoding can render our box/glyph characters."""
    encoding = getattr(sys.stdout, "encoding", None) or "ascii"
    try:
        "─│╭╮╰╯❯…⠋".encode(encoding)
    except (UnicodeEncodeError, LookupError):
        return False
    return True


COLOUR = _supports_colour()
UNICODE = _supports_unicode()


def _glyph(fancy: str, plain: str) -> str:
    return fancy if UNICODE else plain


H_LINE = _glyph("─", "-")
V_LINE = _glyph("│", "|")
PROMPT = _glyph("❯", ">")
ELLIPSIS = _glyph("…", "...")


# ──────────────────────────────────────────────
# Styling
# ──────────────────────────────────────────────
RESET = "\033[0m"
BOLD = "1"
DIM = "2"
ACCENT = "38;5;209"  # warm amber
CYAN = "38;5;80"
GREEN = "38;5;114"
RED = "38;5;203"


def style(text: str, *codes: str) -> str:
    if not COLOUR or not codes:
        return text
    return f"\033[{';'.join(codes)}m{text}{RESET}"


def width() -> int:
    return min(shutil.get_terminal_size((MAX_WIDTH, 24)).columns, MAX_WIDTH)


# ──────────────────────────────────────────────
# Components
# ──────────────────────────────────────────────
def banner(chunk_count: int, source_count: int) -> None:
    """Print the welcome header."""
    line = H_LINE * (width() - 2)
    print()
    print(style(f" {line}", DIM))
    print(f" {style('Marketing Agency Assistant', BOLD, ACCENT)}")
    print(
        style(
            f" {chunk_count} chunks indexed from {source_count} document"
            f"{'s' if source_count != 1 else ''}",
            DIM,
        )
    )
    print(style(f" {line}", DIM))
    print(style(f" Ask about services, pricing or process. Type 'quit' to exit.", DIM))
    print()


def prompt() -> str:
    """The input() prompt string."""
    return f"{style(PROMPT, ACCENT)} "


def _wrap(text: str, indent: str) -> list[str]:
    available = max(width() - len(indent) - 1, 20)
    paragraph = " ".join(text.split())
    if len(paragraph) > SOURCE_PREVIEW_CHARS:
        paragraph = paragraph[:SOURCE_PREVIEW_CHARS].rstrip() + ELLIPSIS
    return textwrap.wrap(paragraph, width=available) or [""]


def render_sources(sources: Iterable[str], files: Iterable[str]) -> None:
    """Print the retrieved chunks, numbered, with their origin file."""
    sources = list(sources)
    files = list(files)
    if not sources:
        print(style("  no matching passages found", DIM))
        print()
        return

    print(f"  {style('Sources', BOLD, CYAN)}")
    bar = style(V_LINE, DIM)
    for i, chunk in enumerate(sources, 1):
        origin = files[i - 1] if i - 1 < len(files) else ""
        header = style(f"{i}", BOLD) + (f"  {style(origin, DIM, CYAN)}" if origin else "")
        print(f"  {bar} {header}")
        for line in _wrap(chunk, "  | "):
            print(f"  {bar}   {style(line, DIM)}")
        if i != len(sources):
            print(f"  {bar}")
    print()


def render_answer(answer: str, elapsed: float | None = None) -> None:
    """Print the generated answer."""
    label = style("Answer", BOLD, GREEN)
    timing = style(f"  {elapsed:.1f}s", DIM) if elapsed is not None else ""
    print(f"  {label}{timing}")
    bar = style(V_LINE, GREEN)
    for line in textwrap.wrap(" ".join(answer.split()), width=max(width() - 6, 20)) or [""]:
        print(f"  {bar} {line}")
    print()


def info(message: str) -> None:
    print(style(f"  {message}", DIM))


def error(message: str) -> None:
    print(style(f"  error  {message}", BOLD, RED), file=sys.stderr)


def farewell() -> None:
    print(style("  bye", DIM))


# ──────────────────────────────────────────────
# Spinner
# ──────────────────────────────────────────────
class Spinner:
    """Dim animated status line, shown while the model works.

    Falls back to a single static line when the terminal cannot animate,
    so piped output stays clean.
    """

    FRAMES = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"

    def __init__(self, message: str) -> None:
        self.message = message
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._animated = COLOUR and UNICODE

    def __enter__(self) -> "Spinner":
        if not self._animated:
            info(self.message)
            return self
        self._thread = threading.Thread(target=self._spin, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        if not self._animated:
            return
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        sys.stdout.write("\r" + " " * (len(self.message) + 6) + "\r")
        sys.stdout.flush()

    def _spin(self) -> None:
        for i in range(10**9):
            if self._stop.is_set():
                return
            frame = self.FRAMES[i % len(self.FRAMES)]
            sys.stdout.write("\r  " + style(f"{frame} {self.message}", DIM))
            sys.stdout.flush()
            time.sleep(0.08)
