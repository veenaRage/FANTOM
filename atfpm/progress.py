"""A progress bar for terminals and notebooks, without another package."""

import shutil
import sys
import time

WIDTH = 28
EVERY = 0.1                                          # seconds between two drawings


def _duration(seconds: float) -> str:
    minutes, rest = divmod(int(seconds), 60)
    return f"{minutes // 60}:{minutes % 60:02d}:{rest:02d}" if minutes >= 60 else f"{minutes}:{rest:02d}"


class Progress:
    """A bar on the last line of the standard error: the share that is done, the time so far and the time that is left.

    ``shown`` is True, False, or None to draw it only in a terminal or a notebook and not in a file.

    >>> with Progress("Reading", 3, shown=False) as bar:
    ...     for _ in range(3):
    ...         bar.advance()
    >>> bar.done
    3
    """

    def __init__(self, title: str, total: float, shown: bool | None = None, stream=None):
        self.title, self.total, self.done, self.note = title, total, 0, ""
        self._stream, self._began, self._drawn, self._width = stream or sys.stderr, time.monotonic(), 0.0, 0
        self.shown = (self._stream.isatty() or "ipykernel" in sys.modules) if shown is None else shown
        self.draw()

    def text(self) -> str:
        """The line as it is drawn."""
        share = min(1.0, self.done / self.total) if self.total else 1.0
        passed, full = time.monotonic() - self._began, int(share * WIDTH)
        left = f", {_duration(passed / share - passed)} left" if 0 < share < 1 else ""
        return (f"{self.title} |{'█' * full}{'░' * (WIDTH - full)}| {share:4.0%} {_duration(passed)}{left}"
                + (f"  {self.note}" if self.note else ""))

    def draw(self) -> None:
        """Draw the bar now."""
        if self.shown:
            line = self.text()[:shutil.get_terminal_size().columns - 1]          # a longer line would not be replaced
            self._stream.write("\r" + line.ljust(self._width))
            self._stream.flush()
            self._width, self._drawn = len(line), time.monotonic()

    def advance(self, amount: float = 1, note: str | None = None) -> None:
        """So much more is done; ``note`` tells what is going on."""
        self.done += amount
        changed = note is not None and note != self.note
        self.note = self.note if note is None else note
        if changed or time.monotonic() - self._drawn >= EVERY or self.done >= self.total:
            self.draw()

    def clear(self) -> None:
        """Remove the bar, so that something else can be printed."""
        if self.shown and self._width:
            self._stream.write("\r" + " " * self._width + "\r")
            self._stream.flush()
            self._width = 0

    def __enter__(self) -> "Progress":
        return self

    def __exit__(self, *_) -> None:
        self.note = ""
        if self.shown:
            self.draw()
            self._stream.write("\n")
            self._stream.flush()
