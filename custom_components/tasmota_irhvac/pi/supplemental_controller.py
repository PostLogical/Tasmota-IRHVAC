"""Override/selector control for supplemental heat/cool sources.

Pure computation — no Home Assistant dependencies.  When a supplemental source
(e.g., fireplace) is heating the room, the HP enters "tracking mode": the
caller holds it at idle.  If the supplemental can't keep up (room stays cold
past a threshold, or is cold when it takes over), the HP assists by running
normally until the room recovers.
"""

from __future__ import annotations

import dataclasses
import logging
from typing import Any

_LOGGER = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True)
class SupplementalResult:
    """Result of supplemental source evaluation."""

    hp_in_control: bool
    should_reset_hold_timer: bool


class SupplementalController:
    """Override/selector control for supplemental heat/cool sources."""

    def __init__(
        self,
        sources: list[dict[str, Any]],
        deadband: float,
    ) -> None:
        self._sources: list[dict[str, Any]] = sources
        self._deadband: float = deadband
        self.tracking_mode: bool = False
        self.tracking_sources: list[str] = []
        self.failure_start: float | None = None
        self.assist_active: bool = False

    @property
    def has_sources(self) -> bool:
        """Whether any supplemental sources are configured."""
        return bool(self._sources)

    @property
    def source_configs(self) -> list[dict[str, Any]]:
        """Source config dicts (for caller to resolve entity states)."""
        return self._sources

    def evaluate(
        self,
        error_c: float,
        now_mono: float,
        active_sources: list[str],
        *,
        pi_integral: float = 0.0,
        hp_setpoint: float | None = None,
    ) -> SupplementalResult:
        """Evaluate supplemental sources and return control decision.

        Args:
            error_c: Current error in °C (desired - current).
            now_mono: Monotonic time in seconds.
            active_sources: Names of supplemental sources currently active
                (resolved by caller from HA entity states).
            pi_integral: Current PI integral (for logging only).
            hp_setpoint: Current HP setpoint (for logging only).
        """
        was_tracking = self.tracking_mode
        was_in_charge = bool(self.tracking_sources)

        if not active_sources:
            # No supplemental active → HP is in charge
            self.tracking_mode = False
            self.tracking_sources = []
            self.failure_start = None
            self.assist_active = False

            if was_tracking:
                _LOGGER.info(
                    "Supplemental override ended (sources: %s). HP resuming with integral=%.2f, setpoint=%s",
                    self.tracking_sources if self.tracking_sources else "none",
                    pi_integral, hp_setpoint,
                )
            return SupplementalResult(hp_in_control=True, should_reset_hold_timer=was_tracking)

        # At least one supplemental is active
        self.tracking_sources = active_sources

        # Failure detection: is the supplemental keeping up?
        min_threshold = min(
            s.get("failure_threshold", 900) for s in self._sources
            if s.get("name", "") in active_sources
        ) if active_sources else 900

        recovery_margin = min(
            s.get("recovery_margin", 0.3) for s in self._sources
            if s.get("name", "") in active_sources
        ) if active_sources else 0.3

        if error_c > self._deadband:
            if self.failure_start is None:
                self.failure_start = now_mono
            if not was_in_charge:
                # Already cold: keep running rather than wait to notice.
                self.assist_active = True
            time_below = now_mono - self.failure_start
            if time_below >= min_threshold:
                if not self.assist_active:
                    _LOGGER.info(
                        "Supplemental can't keep up (%.0fs below desired). HP assisting.",
                        time_below,
                    )
                self.assist_active = True
        else:
            if error_c < -recovery_margin:
                if self.assist_active:
                    _LOGGER.info("Supplemental recovered. HP deferring again.")
                self.assist_active = False
            self.failure_start = None

        if self.assist_active:
            self.tracking_mode = False  # HP active (assisting)
        else:
            self.tracking_mode = True   # HP tracking (deferred)

        if self.tracking_mode and not was_tracking:
            _LOGGER.info(
                "Supplemental override started: %s. HP entering tracking mode.",
                ", ".join(active_sources),
            )

        return SupplementalResult(
            hp_in_control=not self.tracking_mode,
            should_reset_hold_timer=was_tracking and not self.tracking_mode,
        )
