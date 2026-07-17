"""Tests for CUSUM-triggered probe wiring inside `_pi_tick` (#138).

The state machine itself is unit-tested in :mod:`tests.test_cusum_probe`.
Classifier signals in :mod:`tests.test_probe_classifier`. Cross-incident
pattern in :mod:`tests.test_probe_history`. This file covers the
*connecting glue* in :meth:`PIController._pi_tick` (~lines 6506-6630):

- Reads ``_cusum_armed_this_tick`` + ``_cusum_probe_enabled`` + overtemp
  direction → passes ``cusum_alarm`` to ``_cusum_probe.tick(...)``.
- Calls ``_select_probe_reduction_size`` and forwards the result as
  ``probe_target_setpoint``.
- On ``analyze_now=True``, calls ``_compute_probe_analysis`` then
  ``_route_probe_action``; sets ``_probe_latch_arm_this_tick``.
- Records ``ProbeOutcome`` into ``_probe_history``.

Pattern mirrors :mod:`tests.test_overtemp_cusum_arming` (uses
``FakePIEntity`` + a local ``_tick`` helper).
"""

from __future__ import annotations

from unittest.mock import patch

import pytest

from homeassistant.components.climate.const import HVACMode

from custom_components.tasmota_irhvac.pi.probe_classifier import ProbeAnalysis
from custom_components.tasmota_irhvac.pi.regime_probe import ProbeState

from .conftest import make_pi_config
from .test_pi_controller import FakePIEntity


# ── Helpers ──────────────────────────────────────────────────────────


def _make_probe_entity(
    *,
    mode: HVACMode = HVACMode.HEAT,
    outdoor_c: float = 5.0,
    cusum_probe_enabled: bool = True,
    cusum_overtemp_arming_enabled: bool = True,
):
    """FakePIEntity with ``pi_cusum_probe_enabled`` defaulted ON.

    Mirrors ``_make_entity`` in test_overtemp_cusum_arming.py.  Enabling
    the probe flag makes the wiring block at pi_controller.py:~6536
    evaluate ``_cusum_alarm_for_probe`` non-trivially.
    """
    overrides = {
        "pi_cusum_probe_enabled": cusum_probe_enabled,
        "pi_cusum_overtemp_arming_enabled": cusum_overtemp_arming_enabled,
    }
    config = make_pi_config(overrides)
    entity = FakePIEntity(config)
    entity._attr_hvac_mode = mode
    entity._pi._inputs.outdoor_temp = outdoor_c
    return entity


async def _tick(pi, *, mono: float = 1000.0, dt_s: float = 180.0):
    """3-min production-typical tick (matches existing L2 pattern)."""
    pi._pi_last_tick_time = mono - dt_s
    pi._monotonic = lambda: mono
    pi._last_setpoint_change_time = mono - 1.0
    await pi._pi_tick()


def _position_probe_at_analyze(
    pi,
    *,
    room_temp: float = 22.0,
    hp_setpoint: int = 25,
    probe_target: int = 16,
    is_heating: bool = True,
) -> None:
    """Pre-position ``_cusum_probe`` so the NEXT tick triggers ANALYZE.

    Bypasses BASELINE→PROBE progression: places state at PROBE with
    captured rates + an old-enough ``_phase_start_mono`` that the
    duration check passes on the next tick.  Used by W4/W5 to test the
    analyze→action wiring without driving the full state-machine
    progression in test time.
    """
    probe = pi._cusum_probe
    probe._state = ProbeState.PROBE
    probe._phase_start_mono = -1e6  # arbitrarily-old; duration met
    probe._probe_rates = [0.0] * (probe._probe_min_readings + 1)
    probe._baseline_rates = [0.0] * (probe._baseline_min_readings + 1)
    probe._room_temp_at_baseline_start = room_temp
    probe._hp_setpoint_at_baseline = hp_setpoint
    probe._is_heating_at_baseline = is_heating
    probe._probe_target_setpoint = probe_target
    probe._room_temp_at_probe_start = room_temp
    probe._last_room_temp = room_temp


def _make_analysis(
    *,
    hp_excess_significant: bool = False,
    non_hp_excess_significant: bool = False,
    room_temp_net_change: float = 0.0,
    hp_excess: float = 0.0,
) -> ProbeAnalysis:
    """Build a ProbeAnalysis with controllable signals, neutral defaults.

    Used as the *input* to the analyze→action wiring (we patch
    ``_compute_probe_analysis`` to return this) so the wiring's effect
    is observable without depending on the analysis algorithm.
    """
    return ProbeAnalysis(
        baseline_rate=0.0,
        probe_rate=0.0,
        room_temp_start=22.0,
        room_temp_end=22.0 + room_temp_net_change,
        hp_offset_at_baseline=3.0,
        hp_offset_during_probe=0.0,
        hp_contribution=0.0,
        hp_excess=hp_excess,
        non_hp_excess=None,
        room_temp_net_change=room_temp_net_change,
        greybox_prediction=None,
        wls_prediction=None,
        consensus_prediction=None,
        consensus_std_err=None,
        predictors_disagree=False,
        hp_excess_significant=hp_excess_significant,
        non_hp_excess_significant=non_hp_excess_significant,
    )


# ── W1: alarm + overtemp + enabled → probe enters BASELINE ────────────


class TestProbeTriggerWiring:
    """PI tick correctly translates ``_cusum_armed_this_tick + overtemp +
    enabled`` into a ``cusum_alarm=True`` call on ``_cusum_probe.tick(...)``."""

    @pytest.mark.asyncio
    async def test_armed_overtemp_enabled_triggers_baseline(self):
        """All gates pass → state machine enters BASELINE this tick."""
        entity = _make_probe_entity()
        pi = entity._pi
        pi._desired_temp = 22.0
        pi._cal_midpoint_warmup_pending = False
        # Overtemp = +0.5°C (heat mode, room above desired)
        entity._attr_current_temperature = 22.5
        pi._hp_setpoint = 25
        pi._cusum_armed_this_tick = True

        assert pi._cusum_probe.state == ProbeState.IDLE
        await _tick(pi)
        assert pi._cusum_probe.state == ProbeState.BASELINE, (
            "Armed flag + overtemp>0 + probe_enabled should transition "
            "the CUSUM probe state machine to BASELINE this tick"
        )

    @pytest.mark.asyncio
    async def test_armed_undertemp_stays_idle(self):
        """Flag + room below desired → cusum_alarm=False → IDLE.

        The overtemp gate at pi_controller.py:~6539 rejects negative
        overtemp.  Mirrors `test_overtemp_cusum_arming`'s legacy-CUSUM
        gate test, but here we verify the *probe* wiring inherits the
        same gate (separate code path in the probe block).
        """
        entity = _make_probe_entity()
        pi = entity._pi
        pi._desired_temp = 22.0
        pi._cal_midpoint_warmup_pending = False
        # Room BELOW desired (overtemp_error = -0.3 < 0)
        entity._attr_current_temperature = 21.7
        pi._hp_setpoint = 25
        pi._cusum_armed_this_tick = True

        await _tick(pi)
        assert pi._cusum_probe.state == ProbeState.IDLE, (
            "Negative overtemp must NOT trigger probe — gate rejects "
            "undertemp CUSUM events (open window in winter, etc.)"
        )

    @pytest.mark.asyncio
    async def test_armed_at_desired_stays_idle(self):
        """Room exactly at desired → overtemp_error == 0 → no probe.

        Gate is strict ``> 0``; mirrors the legacy CUSUM-latch gate.
        """
        entity = _make_probe_entity()
        pi = entity._pi
        pi._desired_temp = 22.0
        pi._cal_midpoint_warmup_pending = False
        entity._attr_current_temperature = 22.0  # exactly at desired
        pi._hp_setpoint = 25
        pi._cusum_armed_this_tick = True

        await _tick(pi)
        assert pi._cusum_probe.state == ProbeState.IDLE, (
            "overtemp_error == 0 is not > 0; probe gate is strict"
        )

    @pytest.mark.asyncio
    async def test_armed_but_probe_disabled_stays_idle(self):
        """Flag + overtemp + probe-flag DISABLED → no probe.

        Verifies the ``_cusum_probe_enabled`` gate at
        pi_controller.py:~6538.  Production default is False; this
        confirms turning it off blocks the wire even when the legacy
        CUSUM-arming side fires.
        """
        entity = _make_probe_entity(cusum_probe_enabled=False)
        pi = entity._pi
        pi._desired_temp = 22.0
        pi._cal_midpoint_warmup_pending = False
        entity._attr_current_temperature = 22.5
        pi._hp_setpoint = 25
        pi._cusum_armed_this_tick = True

        await _tick(pi)
        assert pi._cusum_probe.state == ProbeState.IDLE, (
            "pi_cusum_probe_enabled=False must block the wire even "
            "when armed flag + overtemp would otherwise trigger"
        )


# ── W3: _select_probe_reduction_size return forwarded as probe_target ─


class TestProbeTargetSetpointWiring:
    """When the alarm fires, the helper's return value reaches the state
    machine as ``probe_target_setpoint``.  Patches the helper to inject
    a sentinel so the wire's effect is unambiguous (the helper's
    algorithm is unit-tested separately; here we only verify the
    forwarding)."""

    @pytest.mark.asyncio
    async def test_helper_return_forwarded_to_state_machine(self):
        """Patched helper returns ``SENTINEL`` → state machine stores
        ``SENTINEL`` as its ``_probe_target_setpoint``.
        """
        entity = _make_probe_entity()
        pi = entity._pi
        pi._desired_temp = 22.0
        pi._cal_midpoint_warmup_pending = False
        entity._attr_current_temperature = 22.5
        pi._hp_setpoint = 25
        pi._cusum_armed_this_tick = True

        SENTINEL = 23  # in-range int; arbitrary
        with patch.object(
            pi, "_select_probe_reduction_size",
            return_value=SENTINEL,
        ) as mocked:
            await _tick(pi)

        assert mocked.called, (
            "Helper must be called when alarm fires + gates pass"
        )
        assert pi._cusum_probe._probe_target_setpoint == SENTINEL, (
            f"State machine should store the helper's return ({SENTINEL}); "
            f"got {pi._cusum_probe._probe_target_setpoint}"
        )

    @pytest.mark.asyncio
    async def test_helper_not_called_when_gates_block(self):
        """No alarm → helper not invoked (avoids needless work).

        Defensive: catches regressions where the helper is called
        eagerly even when the wire's bool gate is False.
        """
        entity = _make_probe_entity()
        pi = entity._pi
        pi._desired_temp = 22.0
        pi._cal_midpoint_warmup_pending = False
        entity._attr_current_temperature = 21.7  # undertemp; gate blocks
        pi._hp_setpoint = 25
        pi._cusum_armed_this_tick = True

        with patch.object(
            pi, "_select_probe_reduction_size",
        ) as mocked:
            await _tick(pi)

        assert not mocked.called, (
            "Helper must not be called when overtemp gate blocks the alarm"
        )


# ── W4: analyze_now → _compute_probe_analysis + _route_probe_action → latch ─


class TestProbeAnalyzeToActionWiring:
    """When the state machine signals ``analyze_now=True``, PI calls
    ``_compute_probe_analysis``, stores the result on
    ``_last_probe_analysis``, then routes through ``_route_probe_action``
    and (when router returns True) drives the latch.

    Observable downstream effect is ``_uncontrollable_entry_latch``
    (the per-tick flag ``_probe_latch_arm_this_tick`` is set at line
    ~6601 and cleared at line ~6729 in the same tick — only its OR-
    chain consumption at line ~6725 is durable).  All tests run with
    ``current_c > desired`` so the overtemp gate at line ~6726 allows
    the consumption to fire when the wire upstream sets the flag.

    Tests patch ``_compute_probe_analysis`` to inject a controlled
    ProbeAnalysis — the router runs for real, so the wire's effect is
    a direct function of the injected signals.
    """

    @pytest.mark.asyncio
    async def test_hp_excess_significant_arms_latch(self):
        """Multiplicative-path: hp_excess_significant=True → router
        returns True → probe flag set → consumed under overtemp → latch."""
        entity = _make_probe_entity()
        pi = entity._pi
        pi._desired_temp = 22.0
        pi._cal_midpoint_warmup_pending = False
        # Overtemp = +0.3 so the consumption gate at line ~6726 fires.
        entity._attr_current_temperature = 22.3
        pi._hp_setpoint = 25
        _position_probe_at_analyze(pi)

        analysis = _make_analysis(
            hp_excess_significant=True,
            room_temp_net_change=0.0,  # only the hp side triggers
        )
        assert pi._uncontrollable_entry_latch is False
        with patch.object(
            pi, "_compute_probe_analysis", return_value=analysis,
        ):
            await _tick(pi)

        assert pi._last_probe_analysis is analysis, (
            "Wire must store the analysis result on _last_probe_analysis"
        )
        assert pi._uncontrollable_entry_latch is True, (
            "hp_excess_significant=True → route True → probe-latch flag "
            "set → consumed under overtemp → _uncontrollable_entry_latch"
        )

    @pytest.mark.asyncio
    async def test_room_rise_above_threshold_arms_latch(self):
        """Additive-path: room_temp_net_change > threshold (heating) →
        router returns True → latch armed."""
        entity = _make_probe_entity()
        pi = entity._pi
        pi._desired_temp = 22.0
        pi._cal_midpoint_warmup_pending = False
        entity._attr_current_temperature = 22.3
        pi._hp_setpoint = 25
        _position_probe_at_analyze(pi)

        # Default threshold = 0.1; use 0.5 to clear with margin.
        analysis = _make_analysis(
            hp_excess_significant=False,
            room_temp_net_change=0.5,
        )
        with patch.object(
            pi, "_compute_probe_analysis", return_value=analysis,
        ):
            await _tick(pi)

        assert pi._uncontrollable_entry_latch is True

    @pytest.mark.asyncio
    async def test_no_signals_leaves_latch_unarmed(self):
        """All signals quiet → router returns False → latch NOT armed.

        Verifies the wire does NOT spuriously fire the latch when
        analyze runs but routing rejects.
        """
        entity = _make_probe_entity()
        pi = entity._pi
        pi._desired_temp = 22.0
        pi._cal_midpoint_warmup_pending = False
        entity._attr_current_temperature = 22.3
        pi._hp_setpoint = 25
        _position_probe_at_analyze(pi)

        analysis = _make_analysis(
            hp_excess_significant=False,
            room_temp_net_change=0.0,
        )
        with patch.object(
            pi, "_compute_probe_analysis", return_value=analysis,
        ):
            await _tick(pi)

        assert pi._last_probe_analysis is analysis, (
            "Analysis still stored even when routing rejects"
        )
        assert pi._uncontrollable_entry_latch is False, (
            "Router returns False → probe-latch flag stays False → "
            "no latch arm even under overtemp"
        )

    @pytest.mark.asyncio
    async def test_analysis_none_leaves_latch_unarmed(self):
        """Defensive: analysis returns None (no k_c, no predictors, etc.)
        → latch NOT armed, ``_last_probe_analysis`` is None.
        """
        entity = _make_probe_entity()
        pi = entity._pi
        pi._desired_temp = 22.0
        pi._cal_midpoint_warmup_pending = False
        entity._attr_current_temperature = 22.3
        pi._hp_setpoint = 25
        _position_probe_at_analyze(pi)

        with patch.object(
            pi, "_compute_probe_analysis", return_value=None,
        ):
            await _tick(pi)

        assert pi._last_probe_analysis is None
        assert pi._uncontrollable_entry_latch is False, (
            "Analysis None → router not consulted → latch unarmed"
        )


# ── W5: analyze_now → ProbeOutcome recorded in _probe_history ─────────


class TestProbeHistoryWiring:
    """When the analyze path runs with a non-None analysis, a
    ``ProbeOutcome`` is appended to ``_probe_history`` carrying the
    analysis's load-bearing signals + the router's ``latched`` decision.
    Analysis None → no record.
    """

    @pytest.mark.asyncio
    async def test_outcome_recorded_with_analysis_signals(self):
        """ProbeOutcome carries the analysis's signals + latched flag."""
        entity = _make_probe_entity()
        pi = entity._pi
        pi._desired_temp = 22.0
        pi._cal_midpoint_warmup_pending = False
        entity._attr_current_temperature = 22.3
        pi._hp_setpoint = 25
        _position_probe_at_analyze(pi)

        analysis = _make_analysis(
            hp_excess_significant=True,
            non_hp_excess_significant=False,
            room_temp_net_change=0.4,
            hp_excess=0.012,
        )
        assert len(pi._probe_history) == 0
        with patch.object(
            pi, "_compute_probe_analysis", return_value=analysis,
        ):
            await _tick(pi)

        assert len(pi._probe_history) == 1, (
            "Analyze with non-None analysis must append one ProbeOutcome"
        )
        outcome = pi._probe_history.recent(1)[0]
        assert outcome.hp_excess == analysis.hp_excess
        assert outcome.hp_excess_significant is analysis.hp_excess_significant
        assert outcome.room_temp_net_change == analysis.room_temp_net_change
        assert (
            outcome.non_hp_excess_significant
            is analysis.non_hp_excess_significant
        )
        assert outcome.latched is True, (
            "Router armed (hp_excess_significant=True) → outcome.latched=True"
        )

    @pytest.mark.asyncio
    async def test_outcome_latched_false_when_route_rejects(self):
        """All signals quiet → outcome.latched=False (still recorded)."""
        entity = _make_probe_entity()
        pi = entity._pi
        pi._desired_temp = 22.0
        pi._cal_midpoint_warmup_pending = False
        entity._attr_current_temperature = 22.3
        pi._hp_setpoint = 25
        _position_probe_at_analyze(pi)

        analysis = _make_analysis(
            hp_excess_significant=False,
            room_temp_net_change=0.0,
        )
        with patch.object(
            pi, "_compute_probe_analysis", return_value=analysis,
        ):
            await _tick(pi)

        assert len(pi._probe_history) == 1
        assert pi._probe_history.recent(1)[0].latched is False

    @pytest.mark.asyncio
    async def test_no_outcome_recorded_when_analysis_none(self):
        """Analysis None → recording branch skipped → history stays empty."""
        entity = _make_probe_entity()
        pi = entity._pi
        pi._desired_temp = 22.0
        pi._cal_midpoint_warmup_pending = False
        entity._attr_current_temperature = 22.3
        pi._hp_setpoint = 25
        _position_probe_at_analyze(pi)

        with patch.object(
            pi, "_compute_probe_analysis", return_value=None,
        ):
            await _tick(pi)

        assert len(pi._probe_history) == 0, (
            "Analysis None → ProbeOutcome must NOT be recorded "
            "(record call is inside the `analysis is not None` block)"
        )
