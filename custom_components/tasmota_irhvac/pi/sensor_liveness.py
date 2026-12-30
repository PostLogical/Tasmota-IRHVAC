"""Proof that a sensor is alive, and quarantine for readings that lack it.

Pure computation — no Home Assistant dependencies.  A battery sensor that dies
keeps showing its last value for about a day before it goes unavailable, and
until then it looks exactly like a very steady room.  The only proof of life is
the next change of any value the device reports.  So work that depends on a
reading (recording an observation) is held until every sensor involved has
changed again, and dropped if one stays silent too long.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass


@dataclass
class _Held:
    kind: str
    waiting_for: set[str]
    release: Callable[[], object]


class SensorLiveness:
    """Tracks the last change per sensor and holds work until it is proven."""

    # A tick triggered by a report runs within moments of it.
    _JUST_REPORTED_S = 5.0

    def __init__(self, max_silence_s: float) -> None:
        self._max_silence_s = max_silence_s
        self._last_change: dict[str, float] = {}
        self._values: dict[tuple[str, str], float] = {}
        self._held: list[_Held] = []

    @property
    def pending(self) -> int:
        """Number of held items."""
        return len(self._held)

    def silence(self, source: str, now: float) -> float:
        """Seconds since any value of ``source`` changed (0 if never seen)."""
        return max(0.0, now - self._last_change.get(source, now))

    def report(self, source: str, channel: str, value: float, now: float) -> bool:
        """Take a value; returns True if it proves the sensor alive.

        A repeated value proves nothing: after a dropout or restart the hub
        can replay the last one it had.
        """
        key = (source, channel)
        if self._values.get(key) == value:
            return False
        self._values[key] = value
        silent_too_long = self.silence(source, now) > self._max_silence_s
        self._last_change[source] = now
        if silent_too_long:
            self.lost(source)
            return True
        still_held: list[_Held] = []
        proven: list[_Held] = []
        for item in self._held:
            item.waiting_for.discard(source)
            (still_held if item.waiting_for else proven).append(item)
        self._held = still_held
        for item in proven:
            item.release()
        return True

    def lost(self, source: str) -> None:
        """Drop everything still waiting for ``source``."""
        self._held = [i for i in self._held if source not in i.waiting_for]

    def expire(self, now: float) -> None:
        """Drop everything waiting for a sensor that has been silent too long."""
        for source in self._last_change:
            if self.silence(source, now) > self._max_silence_s:
                self.lost(source)

    def hold(self, now: float, kind: str, release: Callable[[], object]) -> bool:
        """Hold ``release`` until proven.  False: already proven, do it now."""
        waiting_for = {
            s for s in self._last_change
            if self.silence(s, now) > self._JUST_REPORTED_S
        }
        if not waiting_for:
            return False
        self._held.append(_Held(kind, waiting_for, release))
        return True

    def clear(self, kind: str) -> None:
        """Drop held items of one kind (its destination was erased)."""
        self._held = [i for i in self._held if i.kind != kind]
