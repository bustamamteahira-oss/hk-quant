"""Lightweight zero-dependency progress bar for TTY and log-file runs."""

from __future__ import annotations

import sys
import time
from typing import TextIO


def format_duration(seconds: float) -> str:
    """Format elapsed/ETA seconds into concise human-readable text."""
    sec = max(0, int(round(seconds)))
    if sec < 60:
        return f"{sec}s"
    mins, rem = divmod(sec, 60)
    if mins < 60:
        return f"{mins}m{rem:02d}s"
    hrs, rem_m = divmod(mins, 60)
    return f"{hrs}h{rem_m:02d}m"


def render_bar(current: int, total: int, width: int = 20) -> str:
    """Render an ASCII/Unicode block progress bar."""
    if total <= 0:
        return "[" + "░" * width + "]"
    frac = min(1.0, max(0.0, float(current) / float(total)))
    filled = int(round(frac * width))
    return "[" + ("█" * filled) + ("░" * (width - filled)) + "]"


class ProgressBar:
    """Progress reporter that stays readable in both interactive TTYs and tee/log files."""

    def __init__(
        self,
        total: int,
        desc: str = "",
        *,
        width: int = 20,
        stream: TextIO | None = None,
        min_interval: float = 0.25,
        enabled: bool = True,
    ) -> None:
        self.total = max(1, int(total))
        self.current = 0
        self.desc = desc
        self.width = max(8, int(width))
        self.stream = sys.stdout if stream is None else stream
        self.min_interval = float(min_interval)
        self.enabled = bool(enabled)
        self._is_tty = bool(getattr(self.stream, "isatty", lambda: False)())
        self._t0 = time.perf_counter()
        self._last_emit = 0.0
        self._last_len = 0
        self._closed = False

    def _emit(self, *, force: bool = False, final: bool = False) -> None:
        if not self.enabled or self._closed:
            return
        now = time.perf_counter()
        if not force and not final and (now - self._last_emit) < self.min_interval:
            return
        elapsed = now - self._t0
        pct = min(100, int(round((float(self.current) / float(self.total)) * 100.0)))
        bar = render_bar(self.current, self.total, self.width)
        eta_txt = ""
        if 0 < self.current < self.total and elapsed >= 0.5:
            eta_sec = elapsed * (float(self.total - self.current) / float(self.current))
            eta_txt = f" | 预计剩余 {format_duration(eta_sec)}"
        line = f"{bar} {pct:3d}% ({self.current}/{self.total}) {self.desc} | 已耗时 {format_duration(elapsed)}{eta_txt}"
        if self._is_tty and not final:
            pad = " " * max(0, self._last_len - len(line))
            self.stream.write("\r" + line + pad)
            self._last_len = len(line)
        elif self._is_tty and final:
            pad = " " * max(0, self._last_len - len(line))
            self.stream.write("\r" + line + pad + "\n")
            self._last_len = 0
        else:
            self.stream.write(line + "\n")
        self.stream.flush()
        self._last_emit = now

    def start(self, desc: str | None = None) -> None:
        if desc is not None:
            self.desc = desc
        self._emit(force=True)

    def advance(self, step: int = 1, desc: str | None = None, *, force: bool = False) -> None:
        if desc is not None:
            self.desc = desc
        self.current = min(self.total, self.current + max(0, int(step)))
        self._emit(force=force or (self.current >= self.total))

    def set(self, current: int, desc: str | None = None, *, force: bool = False) -> None:
        if desc is not None:
            self.desc = desc
        self.current = max(0, min(self.total, int(current)))
        self._emit(force=force or (self.current >= self.total))

    def finish(self, desc: str | None = None) -> None:
        if desc is not None:
            self.desc = desc
        self.current = self.total
        self._emit(force=True, final=True)
        self._closed = True
