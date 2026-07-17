"""Tests for the bench send-gate instrument (``send_gate.SendGate``).

Context — the actuation gap this instrument closes
---------------------------------------------------
Production commands the heat pump through a two-step gate: a PI tick (or
``set_temperature``) returns True, climate.py then calls ``send_ir()``, and
``send_ir`` reads ``pi._hp_setpoint`` (climate.py:1671-1672 / :1481-1482;
pi_controller.py:get_ir_temp). So the HP holds its LAST COMMANDED setpoint
until the next True-returning tick — any write to ``_hp_setpoint`` that does
NOT drive a True return never reaches the hardware.

The bench previously read ``pi._hp_setpoint`` directly after every tick
(full_stack_runner.py, adapters.py), i.e. it modeled "read the stored value",
not "read what was last commanded". That made the written-but-not-commanded
bug class invisible to the entire bench suite. ``SendGate`` models the gate;
these tests both pin its behavior and use it to make one instance of that bug
class (the regime probe forcing ``_hp_setpoint`` outside the commit gate)
observable as a currently-failing assertion.

Scope note: this file builds and exercises the INSTRUMENT. It does NOT fix the
tick's setpoint-write path — that is separate follow-on work
(memory/prompts/tick_setpoint_write_path_prompt.md). The xfail below is the
ready failing test that flips green when the tick is fixed.
"""

from __future__ import annotations

import pytest

from homeassistant.components.climate.const import HVACMode

from custom_components.tasmota_irhvac.pi.regime_probe import ProbeState

from tests.conftest import make_pi_config
from tests.hvac_bench.send_gate import SendGate
from tests.test_pi_controller import FakePIEntity


# ── SendGate unit behavior ──────────────────────────────────────────────────


def test_committed_tick_advances_commanded():
    """A True return advances the commanded setpoint to the stored value."""
    gate = SendGate(initial_setpoint=22.0)
    assert gate.commanded(committed=True, hp_setpoint=23.0) == 23.0
    assert gate.last_commanded == 23.0


def test_uncommitted_tick_holds_commanded():
    """A False return holds the last commanded setpoint, ignoring the store.

    This is the whole point: an out-of-gate write to ``_hp_setpoint`` (probe
    force) that leaves the tick returning False must NOT move the HP.
    """
    gate = SendGate(initial_setpoint=22.0)
    # Store moved to 16 (e.g. a probe forced it) but the tick did not commit.
    assert gate.commanded(committed=False, hp_setpoint=16.0) == 22.0
    assert gate.last_commanded == 22.0


def test_commanded_persists_across_uncommitted_ticks():
    gate = SendGate(initial_setpoint=22.0)
    gate.commanded(committed=True, hp_setpoint=20.0)  # commit → 20
    gate.commanded(committed=False, hp_setpoint=16.0)  # probe force, no send
    assert gate.commanded(committed=False, hp_setpoint=30.0) == 20.0


# ── Probe-off equivalence: the instrument must not perturb normal operation ──


@pytest.mark.asyncio
async def test_probe_off_commanded_equals_stored():
    """With no out-of-gate writer, commanded == stored on every tick.

    In the no-probe path ``_hp_setpoint`` changes only inside the commit gate
    (pi_controller.py:7266), which also drives the True return — so honoring
    the send-gate is identical to reading the stored value. This is why
    probe-off bench baselines do not move when the instrument is installed.
    """
    config = make_pi_config()
    entity = FakePIEntity(config)
    pi = entity._pi
    pi._desired_temp = 22.0
    pi._hp_setpoint = 22
    entity._attr_hvac_mode = HVACMode.HEAT
    entity._attr_current_temperature = 18.0  # cold → controller will push up
    pi._pi_integral = 0.0
    pi._sensor_filter_tau = 0
    pi._inputs.outdoor_temp = 5.0
    pi._monotonic = lambda v=100.0: v

    gate = SendGate(pi._hp_setpoint)
    for _ in range(5):
        committed = await pi._pi_tick()
        commanded = gate.commanded(bool(committed), pi._hp_setpoint)
        # No probe is active, so the two views never diverge.
        assert commanded == float(pi._hp_setpoint)


# ── The bug the instrument now makes visible (order #3's ready failing test) ──


@pytest.mark.xfail(
    reason="Regime probe forces _hp_setpoint outside the commit gate "
    "(pi_controller.py:6601) so the tick returns False and send_ir never "
    "fires — the forced setpoint is stored but never commanded. Fixed by the "
    "tick setpoint-write restructure (order #3, "
    "memory/prompts/tick_setpoint_write_path_prompt.md); this test flips green "
    "when the tick returns True for a probe-forced setpoint.",
    strict=True,
)
@pytest.mark.asyncio
async def test_regime_probe_force_is_actually_commanded():
    """Probe forcing HP to idle must ACTUATE, not just move the stored value.

    Setup mirrors the documented reproduction: regime probe pinned in PROBE
    state forces ``_hp_setpoint`` 22 → min (16). ``test_probe_forces_min_setpoint``
    already pins that the STORED value becomes min. This test pins the
    actuation the send-gate now models: the tick must return True so the HP is
    actually commanded to min. It currently returns False (held/no-change
    exit), so the send-gate holds the last commanded value (22) and the forced
    idle never reaches the HP.
    """
    config = make_pi_config()
    entity = FakePIEntity(config)
    pi = entity._pi
    pi._desired_temp = 22.0
    pi._hp_setpoint = 22
    entity._attr_hvac_mode = HVACMode.HEAT
    entity._attr_current_temperature = 22.5  # delta 0.5, inside cal band
    pi._pi_integral = 0.0
    pi._sensor_filter_tau = 0
    pi._inputs.outdoor_temp = 5.0

    pi._regime_probe._enabled = True
    pi._regime_probe._state = ProbeState.PROBE
    pi._regime_probe._phase_start_mono = 0.0
    pi._regime_probe._probe_hp_setpoint = 22
    pi._regime_probe._probe_current_c = 22.5
    pi._regime_probe._probe_is_heating = True
    pi._regime_probe._probe_rates = []
    pi._monotonic = lambda v=100.0: v

    gate = SendGate(pi._hp_setpoint)  # last commanded = 22
    committed = await pi._pi_tick()

    # The probe did move the stored value (existing behavior).
    assert pi._hp_setpoint == int(pi._min_temp_c)

    # ...but the send-gate instrument shows it was never actually commanded:
    commanded = gate.commanded(bool(committed), pi._hp_setpoint)
    assert commanded == int(pi._min_temp_c), (
        f"Probe forced HP to idle ({int(pi._min_temp_c)}) but the tick "
        f"returned {committed!r}, so the HP was never commanded there — it is "
        f"still holding {commanded}."
    )
