"""CUSUM-triggered probe state machine (Probe A, future_work #138).

Distinct from :class:`regime_probe.RegimeProbe` (the cal-band probe):

- **Trigger**: a CUSUM alarm on the controller's overtemp residual
  stream, NOT a calibration uncertainty zone.
- **Action**: collect baseline + probe-phase measurements, signal the
  caller when ANALYZE is ready, then enter COOLDOWN.  Does NOT update
  cal-band evidence.
- **Analysis**: caller computes the multi-signal probe analysis (see
  :mod:`probe_classifier`) using the measurements the state machine
  captured, then routes action based on the resulting
  :class:`probe_classifier.ProbeAnalysis`.

Separation of concerns: this module orchestrates **timing and
measurement capture**.  The caller (PI controller) handles:

1. **Safety check** (pre-trigger) — predicts room drop over probe
   duration and decides ``probe_target_setpoint`` (full HP-off, 2°C
   reduction, 1°C reduction, or abort).  Passes that value alongside
   ``cusum_alarm=True``.
2. **Predictor evaluation + analysis** (at ANALYZE-now signal) — calls
   ``predict_idle_rate_*`` and ``analyze_probe`` with the captured
   measurements.
3. **Action routing** — reads the analysis signals and decides latch /
   resume / abort.
4. **Integrator freeze** — honors ``CusumProbeResult.freeze_integrator``
   to apply the Aström-Hägglund §3.5 conditional-integration freeze
   during the PROBE phase (avoids back-calc Bug-2 amplification on
   resume).

Per [[project-138-phase2-decisions]] §"What's decided" — the design
chooses caller-driven safety/analysis over baking them into the state
machine, so the state machine stays a focused phase orchestrator.

State flow::

    IDLE ──(cusum_alarm + guards pass)──> BASELINE ──(min readings + duration)──>
    PROBE [freeze_integrator=True] ──(min readings + duration)──>
    ANALYZE [single tick, analyze_now=True] ──> COOLDOWN ──(elapsed)──> IDLE

Design plan: ``modular-cuddling-duckling.md`` Phase 2 (REVISED 2026-06-07
second-pass).
"""

from __future__ import annotations

import enum
import logging
from dataclasses import dataclass, field

from .regime_probe import (
    BASELINE_MIN_DURATION_S,
    BASELINE_MIN_READINGS,
    PROBE_MIN_DURATION_S,
    PROBE_MIN_READINGS,
    ProbeState,
)

_LOGGER = logging.getLogger(__name__)


# ── Constants ────────────────────────────────────────────────────────────

CUSUM_PROBE_COOLDOWN_S: float = 1800.0
"""30 min default cooldown after a CUSUM probe completes (ANALYZE → IDLE).
Initial value; the design plan calls for signal-margin re-arming (HLM
2003) which inverts the trigger condition to be event-driven rather
than time-based.  Time-based is the placeholder until signal-margin
lands."""


# ── Result type ──────────────────────────────────────────────────────────


@dataclass(frozen=True, slots=True)
class CusumProbeResult:
    """Per-tick output of the CUSUM probe state machine.

    The caller reads these flags each tick to (a) override the HP
    setpoint (``force_setpoint``), (b) freeze the integrator during
    the open-loop probe phase (``freeze_integrator``), and (c) compute
    the multi-signal probe analysis when the state machine has
    captured enough data (``analyze_now=True``, with the captured
    measurements populated in ``measurements``).

    During IDLE, BASELINE (after the first tick), and COOLDOWN, all
    action fields are False/None.  During PROBE, ``force_setpoint`` is
    the value the caller passed in at trigger time, ``freeze_integrator``
    is True, and ``analyze_now`` is False.  On the single tick when
    PROBE completes and transitions to ANALYZE, ``analyze_now`` is True
    and ``measurements`` is populated.
    """

    probe_active: bool
    """True when state is BASELINE or PROBE (probe in progress)."""

    force_setpoint: int | None
    """When in PROBE state, the hp_setpoint the caller should force on
    the actuator.  None during BASELINE / ANALYZE / IDLE / COOLDOWN."""

    freeze_integrator: bool
    """True during PROBE phase only.  Caller should freeze the PI
    integrator (no error accumulation while HP is forced to a non-PI
    setpoint).  Mirrors the existing overtemp-regime freeze pattern."""

    analyze_now: bool
    """True for the single tick when PROBE completes and transitions
    to ANALYZE.  Caller should compute predictors + call
    :func:`probe_classifier.analyze_probe` using ``measurements`` as
    input."""

    measurements: ProbeMeasurements | None
    """Populated when ``analyze_now=True``.  Carries the captured
    baseline + probe statistics needed by :func:`analyze_probe`."""


@dataclass(frozen=True, slots=True)
class ProbeMeasurements:
    """Captured baseline + probe-phase measurements for ANALYZE.

    The caller composes these with the current model's ``k_c`` and the
    predictor outputs (greybox + WLS-rate) to call
    :func:`probe_classifier.analyze_probe`.
    """

    baseline_rate: float
    """Mean room rate over the BASELINE phase (°C/min)."""

    probe_rate: float
    """Mean room rate over the PROBE phase (°C/min).  Includes
    whatever heat is acting at the probe's hp_offset (full off OR
    reduced setpoint)."""

    room_temp_start: float
    """Room temp (°C) at BASELINE phase start — first tick of the
    probe sequence."""

    room_temp_end: float
    """Room temp (°C) at PROBE phase end — last tick before ANALYZE."""

    hp_offset_at_baseline: float
    """``baseline_hp_setpoint − current_c`` captured at BASELINE start.
    Signed (positive in heating mode when controller was driving HP)."""

    hp_offset_during_probe: float
    """``probe_target_setpoint − room_temp_start_during_probe``
    captured at the start of PROBE phase.  Zero for full-HP-off
    probes; non-zero for reduced-setpoint safety-constrained probes."""


_INACTIVE = CusumProbeResult(
    probe_active=False,
    force_setpoint=None,
    freeze_integrator=False,
    analyze_now=False,
    measurements=None,
)


# ── State machine ────────────────────────────────────────────────────────


class CusumTriggeredProbe:
    """CUSUM-triggered active probe.

    Constructor parameters allow customization for tests; default values
    match production cadence (8-min probe + 3-min baseline).
    """

    def __init__(
        self,
        *,
        baseline_min_duration_s: float = BASELINE_MIN_DURATION_S,
        baseline_min_readings: int = BASELINE_MIN_READINGS,
        probe_min_duration_s: float = PROBE_MIN_DURATION_S,
        probe_min_readings: int = PROBE_MIN_READINGS,
        cooldown_s: float = CUSUM_PROBE_COOLDOWN_S,
        enabled: bool = True,
    ) -> None:
        self._enabled = enabled
        self._baseline_min_duration_s = baseline_min_duration_s
        self._baseline_min_readings = baseline_min_readings
        self._probe_min_duration_s = probe_min_duration_s
        self._probe_min_readings = probe_min_readings
        self._cooldown_s = cooldown_s

        self._state: ProbeState = ProbeState.IDLE
        self._phase_start_mono: float = 0.0
        self._cooldown_end_mono: float = 0.0

        # Captured during BASELINE phase
        self._baseline_rates: list[float] = []
        self._room_temp_at_baseline_start: float = 0.0
        self._hp_setpoint_at_baseline: int = 0
        self._is_heating_at_baseline: bool = True

        # Captured during PROBE phase
        self._probe_rates: list[float] = []
        self._probe_target_setpoint: int = 0
        self._room_temp_at_probe_start: float = 0.0
        self._last_room_temp: float = 0.0

        self._probes_completed: int = 0

    # ── Properties ───────────────────────────────────────────────────

    @property
    def state(self) -> ProbeState:
        return self._state

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def probes_completed(self) -> int:
        return self._probes_completed

    @property
    def probe_duration_s(self) -> float:
        """Configured PROBE-phase duration in seconds.  Exposed so the
        caller's pre-probe safety check can project room temp at the
        end of the probe."""
        return self._probe_min_duration_s

    # ── Main tick ────────────────────────────────────────────────────

    def tick(
        self,
        *,
        now_mono: float,
        room_temp_rate: float,
        current_c: float,
        hp_setpoint: int,
        is_heating: bool,
        cusum_alarm: bool = False,
        probe_target_setpoint: int | None = None,
        is_clamped: bool = False,
        learning_suppressed: bool = False,
    ) -> CusumProbeResult:
        """Advance the state machine by one tick.

        ``cusum_alarm`` and ``probe_target_setpoint`` are only consumed
        in IDLE state; ignored elsewhere (the state machine completes
        the in-progress probe before considering a new trigger).  This
        means a CUSUM that fires during an in-progress probe is
        silently dropped — caller must re-fire after COOLDOWN ends if
        the underlying condition still holds.  Acceptable trade-off:
        signal-margin re-arm (HLM 2003) will replace the time-based
        cooldown in a follow-up.

        ``is_clamped`` and ``learning_suppressed`` are abort guards:
        if either becomes True during BASELINE or PROBE, the probe is
        aborted (state → COOLDOWN) and ``_INACTIVE`` returned.  Mirrors
        the existing :class:`regime_probe.RegimeProbe` guard pattern.
        """
        if not self._enabled:
            return _INACTIVE

        # ── Abort guards (BASELINE/PROBE only) ───────────────
        if self._state in (ProbeState.BASELINE, ProbeState.PROBE):
            if is_clamped or learning_suppressed:
                _LOGGER.info(
                    "CUSUM probe: aborted (clamped=%s, learning_suppressed=%s)",
                    is_clamped, learning_suppressed,
                )
                self._begin_cooldown(now_mono)
                return _INACTIVE

        # ── IDLE: wait for CUSUM alarm ───────────────────────
        if self._state == ProbeState.IDLE:
            if cusum_alarm and probe_target_setpoint is not None:
                self._begin_baseline(
                    now_mono=now_mono,
                    current_c=current_c,
                    hp_setpoint=hp_setpoint,
                    is_heating=is_heating,
                    probe_target_setpoint=probe_target_setpoint,
                )
            return _INACTIVE

        # ── BASELINE: collect room_rate, wait for duration ─
        if self._state == ProbeState.BASELINE:
            self._baseline_rates.append(room_temp_rate)
            self._last_room_temp = current_c
            elapsed = now_mono - self._phase_start_mono
            if (
                len(self._baseline_rates) >= self._baseline_min_readings
                and elapsed >= self._baseline_min_duration_s
            ):
                self._begin_probe(now_mono=now_mono, current_c=current_c)
                return CusumProbeResult(
                    probe_active=True,
                    force_setpoint=self._probe_target_setpoint,
                    freeze_integrator=True,
                    analyze_now=False,
                    measurements=None,
                )
            return CusumProbeResult(
                probe_active=True,
                force_setpoint=None,  # don't force during baseline; let normal control run
                freeze_integrator=False,
                analyze_now=False,
                measurements=None,
            )

        # ── PROBE: HP forced to probe_target_setpoint ──────
        if self._state == ProbeState.PROBE:
            self._probe_rates.append(room_temp_rate)
            self._last_room_temp = current_c
            elapsed = now_mono - self._phase_start_mono
            if (
                len(self._probe_rates) >= self._probe_min_readings
                and elapsed >= self._probe_min_duration_s
            ):
                # PROBE → ANALYZE in this tick.  Emit analyze_now=True
                # with the captured measurements.
                measurements = self._build_measurements()
                self._begin_cooldown(now_mono)
                self._probes_completed += 1
                _LOGGER.info(
                    "CUSUM probe: complete (baseline_rate=%.4f, probe_rate=%.4f, "
                    "Δroom=%.3f°C)",
                    measurements.baseline_rate,
                    measurements.probe_rate,
                    measurements.room_temp_end - measurements.room_temp_start,
                )
                return CusumProbeResult(
                    probe_active=False,
                    force_setpoint=None,
                    freeze_integrator=False,
                    analyze_now=True,
                    measurements=measurements,
                )
            return CusumProbeResult(
                probe_active=True,
                force_setpoint=self._probe_target_setpoint,
                freeze_integrator=True,
                analyze_now=False,
                measurements=None,
            )

        # ── COOLDOWN: wait for elapsed time ──────────────────
        # pragma: no branch — falls through to _INACTIVE when not elapsed
        if self._state == ProbeState.COOLDOWN:
            if now_mono >= self._cooldown_end_mono:
                self._state = ProbeState.IDLE
            return _INACTIVE

        return _INACTIVE  # pragma: no cover — ANALYZE state never persists; transitions to COOLDOWN synchronously

    # ── Transitions ──────────────────────────────────────────────────

    def _begin_baseline(
        self,
        *,
        now_mono: float,
        current_c: float,
        hp_setpoint: int,
        is_heating: bool,
        probe_target_setpoint: int,
    ) -> None:
        self._state = ProbeState.BASELINE
        self._phase_start_mono = now_mono
        self._baseline_rates = []
        self._room_temp_at_baseline_start = current_c
        self._hp_setpoint_at_baseline = hp_setpoint
        self._is_heating_at_baseline = is_heating
        self._probe_target_setpoint = probe_target_setpoint
        self._last_room_temp = current_c
        _LOGGER.info(
            "CUSUM probe: baseline started (hp_setpoint=%d°C, room=%.1f°C, "
            "probe_target=%d°C, %s)",
            hp_setpoint, current_c, probe_target_setpoint,
            "heating" if is_heating else "cooling",
        )

    def _begin_probe(self, *, now_mono: float, current_c: float) -> None:
        self._state = ProbeState.PROBE
        self._phase_start_mono = now_mono
        self._probe_rates = []
        self._room_temp_at_probe_start = current_c
        _LOGGER.info(
            "CUSUM probe: probe phase started (forcing hp_setpoint=%d°C)",
            self._probe_target_setpoint,
        )

    def _begin_cooldown(self, now_mono: float) -> None:
        self._state = ProbeState.COOLDOWN
        self._cooldown_end_mono = now_mono + self._cooldown_s
        # Reset captured data (no longer needed; next baseline starts fresh)
        self._baseline_rates = []
        self._probe_rates = []

    def _build_measurements(self) -> ProbeMeasurements:
        baseline_avg = (
            sum(self._baseline_rates) / len(self._baseline_rates)
            if self._baseline_rates else 0.0
        )
        probe_avg = (
            sum(self._probe_rates) / len(self._probe_rates)
            if self._probe_rates else 0.0
        )
        return ProbeMeasurements(
            baseline_rate=baseline_avg,
            probe_rate=probe_avg,
            room_temp_start=self._room_temp_at_baseline_start,
            room_temp_end=self._last_room_temp,
            hp_offset_at_baseline=(
                self._hp_setpoint_at_baseline
                - self._room_temp_at_baseline_start
            ),
            hp_offset_during_probe=(
                self._probe_target_setpoint
                - self._room_temp_at_probe_start
            ),
        )
