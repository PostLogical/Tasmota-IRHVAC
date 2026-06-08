"""Cross-incident probe outcome history (Probe A, future_work #138).

Tracks recent probe ANALYZE outcomes so the controller can detect
patterns across multiple separate overtemp incidents.  Per the design
plan ([[project-138-phase2-decisions]] §"Across-incident pattern
detection") and the lit grounding (Pronzato-Wang sequential D-optimal):
a single probe's ``hp_excess_significant`` could be a stochastic
outlier, but repeated positives across separate events are strong
evidence of persistent FF mis-id.

Initial pattern threshold: 3-of-5 — if 3 or more of the last 5
probes show ``hp_excess_significant``, the FF is likely wrong and
warrants an unscheduled refit.  Count-based v1; replace with Bayesian
sequential update if bench shows count threshold misbehaves.

This module is observability-first in this commit: the controller
populates ``ProbeHistory`` after each ANALYZE and exposes
``ff_refit_recommended`` for diagnostic visibility.  Automatic refit
triggering (overriding the 12h batch cadence) is deferred to a
follow-up.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any


# ── Tunables ─────────────────────────────────────────────────────────────

DEFAULT_HISTORY_SIZE: int = 20
"""Bounded depth of the ProbeHistory deque.  Larger than the pattern
window so debug bundles can see older probes for context; only the
last N (DEFAULT_PATTERN_WINDOW) participate in pattern thresholds."""

DEFAULT_PATTERN_WINDOW: int = 5
"""Number of most-recent probes considered when checking patterns.
Per design plan §"Across-incident pattern detection"."""

DEFAULT_PATTERN_THRESHOLD: int = 3
"""Minimum count of pattern-positive probes within the window to
trip the pattern.  3-of-5 default; balances sensitivity (catch real
FF mis-fit quickly) vs false-positive rate (each probe is noisy)."""


# ── Result shape ─────────────────────────────────────────────────────────


@dataclass(frozen=True, slots=True)
class ProbeOutcome:
    """One probe's outcome — minimal record for cross-incident analysis.

    Carries the probe-completion timestamp and the load-bearing flags
    from ``ProbeAnalysis``.  Full ``ProbeAnalysis`` objects are not
    persisted here — only the boolean flags + reference values that
    participate in pattern thresholds and diagnostics.
    """

    timestamp_mono: float
    """Monotonic timestamp when the probe's ANALYZE phase completed."""

    hp_excess: float
    """Raw `hp_excess` signal value (signed °C/min).  Stored for
    debug-bundle diagnostics; pattern detection uses the
    ``_significant`` boolean."""

    hp_excess_significant: bool
    """True iff |hp_excess| exceeded the analyzer's threshold at fit
    time — the load-bearing pattern signal for FF refit detection."""

    room_temp_net_change: float
    """Room temp change across the probe window (signed °C).  Sign
    matters: positive in heating = room kept rising despite HP-off
    (additive); negative in cooling = room kept dropping (additive)."""

    non_hp_excess_significant: bool
    """True iff the analyzer's predictor-consensus residual was
    significant.  Used for buffer hygiene patterns (modeled-vs-unmodeled
    source classification), not the FF refit signal."""

    latched: bool
    """Whether the action router armed the over-temp latch on this
    probe.  Useful for cross-correlating pattern strength with
    historical action."""


# ── Bounded history ──────────────────────────────────────────────────────


class ProbeHistory:
    """Bounded deque of recent ``ProbeOutcome`` records.

    Thread-safety note: caller is responsible for serializing
    ``record()`` calls.  In production, this lives on the PI
    controller and is only mutated from the PI tick loop.
    """

    def __init__(self, max_size: int = DEFAULT_HISTORY_SIZE) -> None:
        if max_size <= 0:
            raise ValueError("max_size must be positive")
        self._max_size = max_size
        self._history: deque[ProbeOutcome] = deque(maxlen=max_size)

    # ── Mutators ────────────────────────────────────────────────

    def record(self, outcome: ProbeOutcome) -> None:
        """Append a probe outcome.  Oldest entry dropped if at capacity."""
        self._history.append(outcome)

    def clear(self) -> None:
        self._history.clear()

    # ── Accessors ───────────────────────────────────────────────

    def __len__(self) -> int:
        return len(self._history)

    @property
    def max_size(self) -> int:
        return self._max_size

    def recent(self, n: int) -> list[ProbeOutcome]:
        """Most-recent ``n`` outcomes (or fewer if history is shorter)."""
        return list(self._history)[-n:] if n > 0 else []

    # ── Pattern detection ──────────────────────────────────────

    def hp_excess_pattern(
        self,
        window: int = DEFAULT_PATTERN_WINDOW,
        threshold: int = DEFAULT_PATTERN_THRESHOLD,
    ) -> bool:
        """True iff at least ``threshold`` of the last ``window`` probes
        had ``hp_excess_significant=True``.

        Returns False when history is shorter than ``threshold`` —
        can't detect a pattern from too few samples.  Note this
        differs from "shorter than window": history of length 4 with
        threshold 3 CAN trigger if 3 of those 4 are positive (we
        accept "best-effort" pattern detection with partial windows
        as long as the threshold is reachable).
        """
        recent = self.recent(window)
        if len(recent) < threshold:
            return False
        positives = sum(1 for o in recent if o.hp_excess_significant)
        return positives >= threshold

    def additive_pattern(
        self,
        is_heating: bool,
        threshold: int = DEFAULT_PATTERN_THRESHOLD,
        window: int = DEFAULT_PATTERN_WINDOW,
        room_change_threshold: float = 0.1,
    ) -> bool:
        """True iff at least ``threshold`` of the last ``window`` probes
        showed an additive room-temp change in the wrong-for-mode
        direction.  Heating: net_change > +threshold.  Cooling:
        net_change < -threshold.

        Distinct from ``hp_excess_pattern``: this catches REPEATED
        additive disturbances (e.g., recurring cooking events at the
        same time each day) for which the FF response may not be the
        right answer; pattern surfacing can drive HA Repairs / user
        notification instead.
        """
        recent = self.recent(window)
        if len(recent) < threshold:
            return False
        if is_heating:
            positives = sum(
                1 for o in recent
                if o.room_temp_net_change > room_change_threshold
            )
        else:
            positives = sum(
                1 for o in recent
                if o.room_temp_net_change < -room_change_threshold
            )
        return positives >= threshold

    # ── Persistence ─────────────────────────────────────────────

    def as_dict(self) -> dict[str, Any]:
        """Serialize for persistence (mirrors SelfStartingCusumState
        pattern — survives HA restart)."""
        return {
            "max_size": self._max_size,
            "history": [
                {
                    "timestamp_mono": o.timestamp_mono,
                    "hp_excess": o.hp_excess,
                    "hp_excess_significant": o.hp_excess_significant,
                    "room_temp_net_change": o.room_temp_net_change,
                    "non_hp_excess_significant": o.non_hp_excess_significant,
                    "latched": o.latched,
                }
                for o in self._history
            ],
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ProbeHistory:
        """Restore from persisted state."""
        h = cls(max_size=int(d.get("max_size", DEFAULT_HISTORY_SIZE)))
        for entry in d.get("history", []):
            h.record(ProbeOutcome(
                timestamp_mono=float(entry["timestamp_mono"]),
                hp_excess=float(entry["hp_excess"]),
                hp_excess_significant=bool(entry["hp_excess_significant"]),
                room_temp_net_change=float(entry["room_temp_net_change"]),
                non_hp_excess_significant=bool(
                    entry["non_hp_excess_significant"],
                ),
                latched=bool(entry["latched"]),
            ))
        return h
