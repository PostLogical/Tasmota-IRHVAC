"""Tests for the CUSUM-triggered probe state machine
(:class:`CusumTriggeredProbe`, Probe A, future_work #138).

Covers the state machine's orchestration: state transitions (IDLE →
BASELINE → PROBE → ANALYZE → COOLDOWN), measurement capture at the
right time, abort guards, freeze flag emission timing, cooldown
behavior, and the ``analyze_now`` signal that triggers the caller's
multi-signal analysis.

Tests pin **assumptions** baked into the orchestration (per
[[project-138-phase2-decisions]] §"Assumptions to test"):

- Freeze flag is True ONLY during PROBE phase (not BASELINE), so the
  caller's integrator handling matches the Aström-Hägglund §3.5
  conditional-integration pattern.
- ``force_setpoint`` is None during BASELINE (normal control runs) and
  the caller-passed target during PROBE (HP forced).
- Measurements captured at the right boundaries: ``room_temp_start`` =
  current_c at BASELINE start; ``room_temp_end`` = last current_c
  before ANALYZE; ``hp_offset_at_baseline`` from BASELINE-time
  hp_setpoint - current_c; ``hp_offset_during_probe`` from probe_target
  setpoint - current_c-at-probe-start.
- Aborts during BASELINE/PROBE leave the state machine in COOLDOWN
  (not IDLE) — same pattern as RegimeProbe — so the next trigger
  waits for cooldown to expire.
- CUSUM alarm during an in-progress probe is silently dropped (state
  machine completes the current probe first).

Design plan: ``modular-cuddling-duckling.md`` Phase 2 (REVISED
2026-06-07 second-pass).
"""

from __future__ import annotations

import pytest

from custom_components.tasmota_irhvac.pi.cusum_probe import (
    CUSUM_PROBE_COOLDOWN_S,
    CusumProbeResult,
    CusumTriggeredProbe,
    ProbeMeasurements,
)
from custom_components.tasmota_irhvac.pi.regime_probe import ProbeState


# ── Fixtures / helpers ─────────────────────────────────────────────────────


def _short_probe() -> CusumTriggeredProbe:
    """A probe with shortened phase durations for fast tests.

    Production: 180s baseline, 480s probe.  Tests use 10s/10s with
    min_readings=2 each — fast iteration without sacrificing the
    state-transition test surface (the phase boundaries are what we're
    testing, not the production duration tuning)."""
    return CusumTriggeredProbe(
        baseline_min_duration_s=10.0,
        baseline_min_readings=2,
        probe_min_duration_s=10.0,
        probe_min_readings=2,
        cooldown_s=60.0,
    )


def _advance(
    probe: CusumTriggeredProbe,
    *,
    t: float,
    rate: float = 0.005,
    current_c: float = 21.0,
    hp_setpoint: int = 22,
    is_heating: bool = True,
    cusum_alarm: bool = False,
    probe_target_setpoint: int | None = None,
    is_clamped: bool = False,
    learning_suppressed: bool = False,
) -> CusumProbeResult:
    """Tick the probe with sensible defaults."""
    return probe.tick(
        now_mono=t,
        room_temp_rate=rate,
        current_c=current_c,
        hp_setpoint=hp_setpoint,
        is_heating=is_heating,
        cusum_alarm=cusum_alarm,
        probe_target_setpoint=probe_target_setpoint,
        is_clamped=is_clamped,
        learning_suppressed=learning_suppressed,
    )


# ── IDLE / trigger behavior ───────────────────────────────────────────────


class TestIdleStateAndTrigger:
    def test_starts_idle(self):
        probe = _short_probe()
        assert probe.state is ProbeState.IDLE

    def test_no_op_without_alarm(self):
        """In IDLE without cusum_alarm, returns INACTIVE indefinitely."""
        probe = _short_probe()
        for t in range(0, 100, 10):
            result = _advance(probe, t=float(t))
            assert result.probe_active is False
            assert result.force_setpoint is None
            assert result.freeze_integrator is False
            assert result.analyze_now is False
        assert probe.state is ProbeState.IDLE

    def test_alarm_without_target_setpoint_ignored(self):
        """ASSUMPTION-TEST: cusum_alarm=True with probe_target_setpoint=None
        is treated as no-op (caller's safety check must produce a
        valid target before triggering)."""
        probe = _short_probe()
        result = _advance(probe, t=0.0, cusum_alarm=True, probe_target_setpoint=None)
        assert result.probe_active is False
        assert probe.state is ProbeState.IDLE

    def test_alarm_with_target_transitions_to_baseline(self):
        probe = _short_probe()
        result = _advance(
            probe, t=0.0, cusum_alarm=True, probe_target_setpoint=16,
        )
        # First tick after alarm = INACTIVE on output (state changed but
        # we don't emit probe_active until the next tick's BASELINE
        # measurement).
        assert probe.state is ProbeState.BASELINE

    def test_disabled_probe_ignores_alarm(self):
        probe = CusumTriggeredProbe(enabled=False)
        result = _advance(
            probe, t=0.0, cusum_alarm=True, probe_target_setpoint=16,
        )
        assert result.probe_active is False
        assert probe.state is ProbeState.IDLE


# ── BASELINE phase ─────────────────────────────────────────────────────────


class TestBaselinePhase:
    def test_baseline_does_not_force_setpoint(self):
        """ASSUMPTION-TEST: during BASELINE, force_setpoint is None —
        normal control runs while we observe rate.  Freeze is also False
        in BASELINE (no setpoint override happening yet)."""
        probe = _short_probe()
        _advance(probe, t=0.0, cusum_alarm=True, probe_target_setpoint=16)
        # Tick into BASELINE
        result = _advance(probe, t=5.0, rate=0.010)
        assert probe.state is ProbeState.BASELINE
        assert result.probe_active is True
        assert result.force_setpoint is None
        assert result.freeze_integrator is False
        assert result.analyze_now is False

    def test_baseline_advances_to_probe_after_readings_and_duration(self):
        """Transition fires when BOTH min_readings AND min_duration met."""
        probe = _short_probe()
        _advance(probe, t=0.0, cusum_alarm=True, probe_target_setpoint=16)
        _advance(probe, t=5.0, rate=0.010)  # 1 reading, 5s
        assert probe.state is ProbeState.BASELINE
        # 2nd reading, but only 8s elapsed — still BASELINE
        _advance(probe, t=8.0, rate=0.011)
        assert probe.state is ProbeState.BASELINE
        # 3rd reading + 12s elapsed → satisfies both
        result = _advance(probe, t=12.0, rate=0.012)
        assert probe.state is ProbeState.PROBE
        # Transition tick already emits PROBE-phase result
        assert result.force_setpoint == 16
        assert result.freeze_integrator is True

    def test_baseline_aborts_on_clamped(self):
        """Abort guard during BASELINE → state goes to COOLDOWN."""
        probe = _short_probe()
        _advance(probe, t=0.0, cusum_alarm=True, probe_target_setpoint=16)
        _advance(probe, t=5.0)
        result = _advance(probe, t=10.0, is_clamped=True)
        assert probe.state is ProbeState.COOLDOWN
        assert result.probe_active is False

    def test_baseline_aborts_on_learning_suppressed(self):
        probe = _short_probe()
        _advance(probe, t=0.0, cusum_alarm=True, probe_target_setpoint=16)
        _advance(probe, t=5.0)
        _advance(probe, t=10.0, learning_suppressed=True)
        assert probe.state is ProbeState.COOLDOWN


# ── PROBE phase ────────────────────────────────────────────────────────────


class TestProbePhase:
    def test_probe_emits_freeze_and_force_setpoint(self):
        """ASSUMPTION-TEST: freeze_integrator is True ONLY during PROBE.
        force_setpoint matches the caller-passed probe_target."""
        probe = _short_probe()
        _advance(probe, t=0.0, cusum_alarm=True, probe_target_setpoint=18)
        _advance(probe, t=5.0)
        result = _advance(probe, t=12.0)  # transitions BASELINE → PROBE
        assert probe.state is ProbeState.PROBE
        assert result.freeze_integrator is True
        assert result.force_setpoint == 18

        # Subsequent PROBE ticks keep the flags
        result = _advance(probe, t=15.0, rate=0.001)
        assert result.freeze_integrator is True
        assert result.force_setpoint == 18

    def test_probe_completes_and_emits_analyze_now(self):
        probe = _short_probe()
        _advance(probe, t=0.0, cusum_alarm=True, probe_target_setpoint=16)
        # Get into PROBE
        _advance(probe, t=5.0, rate=0.010, current_c=21.0)
        _advance(probe, t=12.0, rate=0.012, current_c=21.05)  # BASELINE → PROBE
        # Probe ticks: 2 readings + 10s duration needed
        _advance(probe, t=17.0, rate=0.002, current_c=21.07)  # 1 reading, 5s
        # 2nd reading + 11s elapsed → transitions to ANALYZE this tick
        result = _advance(probe, t=23.0, rate=0.003, current_c=21.06)
        assert probe.state is ProbeState.COOLDOWN  # immediately enters cooldown
        assert result.analyze_now is True
        assert result.measurements is not None

    def test_probe_aborts_on_clamped(self):
        probe = _short_probe()
        _advance(probe, t=0.0, cusum_alarm=True, probe_target_setpoint=16)
        _advance(probe, t=5.0)
        _advance(probe, t=12.0)
        # Now in PROBE — abort
        _advance(probe, t=15.0, is_clamped=True)
        assert probe.state is ProbeState.COOLDOWN

    def test_cusum_alarm_during_probe_silently_dropped(self):
        """ASSUMPTION-TEST: a new CUSUM alarm during an in-progress
        probe is ignored (the state machine completes the current probe
        first; caller must re-fire after COOLDOWN if condition holds).
        Acceptable trade-off until signal-margin re-arm lands."""
        probe = _short_probe()
        _advance(probe, t=0.0, cusum_alarm=True, probe_target_setpoint=16)
        _advance(probe, t=5.0)
        _advance(probe, t=12.0)  # PROBE
        # New alarm — should be ignored
        result = _advance(
            probe, t=15.0, cusum_alarm=True, probe_target_setpoint=14,
        )
        assert probe.state is ProbeState.PROBE
        # force_setpoint still the ORIGINAL probe_target, not the new one
        assert result.force_setpoint == 16


# ── ANALYZE / measurement capture ──────────────────────────────────────────


class TestMeasurementCapture:
    """ProbeMeasurements must carry the right values for the caller's
    analyze_probe() call.  Pin each field's semantics."""

    def _run_to_completion(
        self,
        *,
        baseline_room: float = 21.0,
        probe_room_evolution: list[float] | None = None,
        hp_setpoint_at_baseline: int = 22,
        probe_target_setpoint: int = 16,
        baseline_rates: list[float] | None = None,
        probe_rates: list[float] | None = None,
    ) -> ProbeMeasurements:
        """Run a probe to completion with controlled sequence; return
        the measurements emitted on analyze_now=True tick."""
        baseline_rates = baseline_rates or [0.010, 0.011, 0.012]
        probe_rates = probe_rates or [0.002, 0.003, 0.004]
        probe_room_evolution = probe_room_evolution or [21.05, 21.06, 21.07]

        probe = _short_probe()
        # Trigger
        _advance(
            probe, t=0.0,
            cusum_alarm=True,
            probe_target_setpoint=probe_target_setpoint,
            current_c=baseline_room,
            hp_setpoint=hp_setpoint_at_baseline,
        )
        # BASELINE: 3 ticks at 5s spacing → 2nd tick at t=10 will transition
        for i, br in enumerate(baseline_rates):
            t = 5.0 * (i + 1)
            res = _advance(
                probe, t=t,
                rate=br,
                current_c=baseline_room,
                hp_setpoint=hp_setpoint_at_baseline,
            )
            if probe.state is ProbeState.PROBE:
                # We've transitioned mid-loop; capture this tick's
                # result and exit baseline loop.
                break
        # PROBE: tick through until analyze_now
        for i, (pr, pc) in enumerate(zip(probe_rates, probe_room_evolution)):
            t = 20.0 + 5.0 * (i + 1)
            res = _advance(
                probe, t=t,
                rate=pr,
                current_c=pc,
                hp_setpoint=probe_target_setpoint,
            )
            if res.analyze_now:
                assert res.measurements is not None
                return res.measurements
        raise AssertionError("Probe never reached ANALYZE")

    def test_baseline_rate_is_mean_of_baseline_rates(self):
        m = self._run_to_completion(
            baseline_rates=[0.010, 0.020, 0.030],
        )
        # mean of all baseline readings (after transition tick captures stop)
        # Implementation appends each tick's rate; mean over what was collected.
        # Since 2nd tick triggers transition (after 10s + 2 readings), only
        # 2 readings get captured: [0.010, 0.020] → mean = 0.015.
        assert abs(m.baseline_rate - 0.015) < 1e-9

    def test_probe_rate_is_mean_of_probe_rates(self):
        m = self._run_to_completion(
            probe_rates=[0.002, 0.004, 0.006],
        )
        # Same logic — 2 readings before transition: [0.002, 0.004] mean 0.003.
        assert abs(m.probe_rate - 0.003) < 1e-9

    def test_room_temp_start_captured_at_baseline_start(self):
        m = self._run_to_completion(baseline_room=20.5)
        assert m.room_temp_start == 20.5

    def test_room_temp_end_is_last_tick_value(self):
        """ASSUMPTION-TEST: room_temp_end = current_c at the LAST tick
        before ANALYZE.  Caller computes room_temp_net_change as
        end − start; sign matters for additive detection."""
        # probe room evolution: room rises during probe (additive event)
        m = self._run_to_completion(
            baseline_room=21.0,
            probe_room_evolution=[21.05, 21.10, 21.15],
        )
        # 2 readings collected before transition → last value = 21.10
        assert m.room_temp_end == 21.10
        assert m.room_temp_start == 21.0
        # Net change (caller-derivable): 0.10
        assert abs((m.room_temp_end - m.room_temp_start) - 0.10) < 1e-9

    def test_hp_offset_at_baseline_signed_correctly(self):
        """hp_offset_at_baseline = baseline_hp_setpoint − room_temp_start.
        Positive when controller was driving HP harder (heating)."""
        m = self._run_to_completion(
            hp_setpoint_at_baseline=23,
            baseline_room=21.0,
        )
        assert m.hp_offset_at_baseline == pytest.approx(2.0)

    def test_hp_offset_during_probe_signed_correctly(self):
        """hp_offset_during_probe = probe_target_setpoint − room_temp_at_probe_start.
        Negative for full-HP-off probe in heating mode (target < current)."""
        m = self._run_to_completion(
            probe_target_setpoint=16,
            baseline_room=21.0,
            probe_room_evolution=[21.05, 21.06, 21.07],
        )
        # Probe start uses current_c at the moment of BASELINE→PROBE
        # transition.  In _run_to_completion, that's the last baseline
        # tick before the transition fires — which is the first
        # iteration where the transition happens (current_c there =
        # baseline_room = 21.0).
        # hp_offset_during_probe = 16 - 21.0 = -5.0
        assert m.hp_offset_during_probe == pytest.approx(-5.0)

    def test_reduced_setpoint_probe_captures_partial_offset(self):
        """When probe_target_setpoint is a 1°C reduction (not full off),
        hp_offset_during_probe reflects the partial reduction.
        Caller's analyze_probe uses this for the model HP-contribution
        delta."""
        m = self._run_to_completion(
            hp_setpoint_at_baseline=23,
            probe_target_setpoint=22,  # 1°C reduction
            baseline_room=21.0,
        )
        # hp_offset_at_baseline = 23 - 21 = 2
        # hp_offset_during_probe = 22 - 21 = 1 (at probe start, current_c still 21)
        # Δhp_offset = 2 - 1 = 1 (the swing the analysis uses)
        assert m.hp_offset_at_baseline == pytest.approx(2.0)
        assert m.hp_offset_during_probe == pytest.approx(1.0)


# ── COOLDOWN / re-arm ──────────────────────────────────────────────────────


class TestCooldown:
    def test_cooldown_blocks_immediate_re_trigger(self):
        """ASSUMPTION-TEST: an alarm during COOLDOWN is ignored.
        The state machine waits out the cooldown."""
        probe = _short_probe()
        # Run a complete probe
        _advance(probe, t=0.0, cusum_alarm=True, probe_target_setpoint=16)
        _advance(probe, t=5.0, rate=0.010)
        _advance(probe, t=12.0, rate=0.012)  # BASELINE → PROBE
        _advance(probe, t=17.0, rate=0.002)
        result = _advance(probe, t=23.0, rate=0.003)
        assert result.analyze_now is True
        assert probe.state is ProbeState.COOLDOWN

        # Try to re-trigger during cooldown
        result = _advance(probe, t=25.0, cusum_alarm=True, probe_target_setpoint=16)
        assert probe.state is ProbeState.COOLDOWN
        assert result.probe_active is False

    def test_cooldown_releases_after_elapsed_time(self):
        probe = _short_probe()  # cooldown_s = 60
        # Run to cooldown
        _advance(probe, t=0.0, cusum_alarm=True, probe_target_setpoint=16)
        _advance(probe, t=5.0)
        _advance(probe, t=12.0)
        _advance(probe, t=17.0)
        _advance(probe, t=23.0)
        assert probe.state is ProbeState.COOLDOWN
        # Cooldown is 60s from completion at t=23 → ends at t=83
        _advance(probe, t=50.0)  # still in cooldown
        assert probe.state is ProbeState.COOLDOWN
        _advance(probe, t=90.0)  # cooldown elapsed
        assert probe.state is ProbeState.IDLE

    def test_probes_completed_increments(self):
        probe = _short_probe()
        assert probe.probes_completed == 0
        # Run probe 1
        _advance(probe, t=0.0, cusum_alarm=True, probe_target_setpoint=16)
        _advance(probe, t=5.0)
        _advance(probe, t=12.0)
        _advance(probe, t=17.0)
        _advance(probe, t=23.0)
        assert probe.probes_completed == 1
        # Wait out cooldown, run probe 2
        _advance(probe, t=90.0)  # to IDLE
        _advance(probe, t=100.0, cusum_alarm=True, probe_target_setpoint=14)
        _advance(probe, t=105.0)
        _advance(probe, t=112.0)
        _advance(probe, t=117.0)
        _advance(probe, t=123.0)
        assert probe.probes_completed == 2


# ── Default constants pinned ───────────────────────────────────────────────


class TestDefaults:
    def test_cooldown_default_is_30_min(self):
        """Pin the design-doc cooldown default so any change is intentional."""
        assert CUSUM_PROBE_COOLDOWN_S == 1800.0

    def test_default_probe_durations_match_regime_probe(self):
        """CUSUM probe inherits phase-duration constants from
        regime_probe.  Pin that we're using the existing 3-min baseline
        + 8-min probe durations by default."""
        from custom_components.tasmota_irhvac.pi.regime_probe import (
            BASELINE_MIN_DURATION_S,
            PROBE_MIN_DURATION_S,
        )
        probe = CusumTriggeredProbe()
        assert probe._baseline_min_duration_s == BASELINE_MIN_DURATION_S
        assert probe._probe_min_duration_s == PROBE_MIN_DURATION_S
