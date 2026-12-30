"""Handing control between the heat pump and a supplemental source.

Production 2026-12-21..24: the living room unit was last sent 29 degC, the
controller then deferred to the pellet stove and walked its own setpoint down
to 16 degC with IR suppressed.  Nothing was sent when the stove went off, so
the unit ran at 29 degC for three days while the controller believed 16.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from homeassistant.components.climate.const import HVACMode

from .conftest import make_pi_config
from .test_pi_controller import FakePIEntity

STOVE = "climate.stove"
FAILED = "binary_sensor.stove_failed"


class _Rig:
    """Heating controller with a stove, a settable clock and settable states."""

    def __init__(self, room=27.0, desired=18.0, setpoint=29.0, failure_entity=None):
        source = {
            "name": "Stove", "entity_id": STOVE, "failure_threshold": 900,
            "recovery_margin": 0.3, "auto_model_input": False,
        }
        if failure_entity:
            source["failure_entity"] = failure_entity
        self.entity = FakePIEntity(make_pi_config({"pi_supplemental_sources": [source]}))
        self.entity._attr_hvac_mode = HVACMode.HEAT
        self.states = {STOVE: "heat"}
        self.entity.hass.states.get.side_effect = self._get
        self.pi = self.entity._pi
        self.clock = 10_000.0
        self.pi._monotonic = lambda: self.clock
        self.pi._desired_temp = desired
        self.pi._hp_setpoint = setpoint
        self.pi._inputs.outdoor_temp = 20.0  # no feedforward: settles at 16
        self.pi.note_ir_sent()
        self.room = room

    def _get(self, entity_id):
        value = self.states.get(entity_id)
        return None if value is None else SimpleNamespace(state=value, attributes={})

    async def tick(self, minutes=15):
        self.clock += minutes * 60.0
        self.entity._attr_current_temperature = self.room
        return await self.pi._pi_tick()


@pytest.mark.asyncio
async def test_handover_sends_the_setpoint_the_unit_never_got():
    rig = _Rig()
    assert [await rig.tick() for _ in range(4)] == [False] * 4
    assert rig.pi._hp_setpoint == 16
    rig.states[STOVE] = "off"
    assert await rig.tick() is True
    assert await rig.tick() is False  # once, no extra beeps


@pytest.mark.asyncio
async def test_handover_is_silent_when_the_unit_is_already_right():
    rig = _Rig(setpoint=16.0)
    assert await rig.tick() is False
    rig.states[STOVE] = "off"
    assert await rig.tick() is False


@pytest.mark.asyncio
async def test_handover_to_assist_sends_too():
    """'Stove can't keep up' is also a handover back to the heat pump."""
    rig = _Rig()
    await rig.tick()
    rig.room = 15.0
    sends = [await rig.tick() for _ in range(3)]
    assert rig.pi._supplemental.assist_active
    assert True in sends
    assert rig.pi._last_sent_setpoint == rig.pi._hp_setpoint


@pytest.mark.asyncio
async def test_send_made_while_deferring_counts():
    """A user action mid-deferral resends the state; handover needs no repeat."""
    rig = _Rig()
    for _ in range(4):
        await rig.tick()
    rig.pi.note_ir_sent()
    rig.states[STOVE] = "off"
    assert await rig.tick() is False


@pytest.mark.asyncio
async def test_restart_during_deferral_still_hands_over():
    """The last sent setpoint is not known after a restart, so send."""
    rig = _Rig(setpoint=16.0)
    rig.pi._last_sent_setpoint = None
    await rig.tick()
    rig.states[STOVE] = "off"
    assert await rig.tick() is True


@pytest.mark.asyncio
async def test_nothing_is_learned_while_deferring():
    """The recorded setpoint is one the unit never received."""
    rig = _Rig(room=19.8, desired=20.0, setpoint=22.0)
    for i in range(6):
        rig.room = 19.8 + 0.01 * i
        await rig.tick()
    assert rig.pi._supplemental.tracking_mode
    assert len(rig.pi._greybox_buffer) == 0
    assert len(rig.pi._observation_buffer_heat) == 0
    assert rig.pi._last_observation_context.rejection_reason == "supplemental_deferring"
    rig.states[STOVE] = "off"
    rig.room = 19.9
    await rig.tick()
    assert len(rig.pi._greybox_buffer) == 1


@pytest.mark.asyncio
async def test_sensor_loss_fallback_respects_the_stove():
    rig = _Rig(room=19.8, desired=20.0, setpoint=22.0)
    await rig.tick()
    rig.pi._room_sensor_unavailable = True
    rig.pi._sensor_unavailable = True
    rig.pi._inputs.outdoor_temp = -20.0
    assert await rig.pi._pi_tick() is False
    rig.states[STOVE] = "off"
    assert await rig.pi._pi_tick() is True


@pytest.mark.asyncio
async def test_stove_stopping_during_a_restart_still_hands_over():
    rig = _Rig(setpoint=16.0)
    rig.states = {STOVE: "off"}
    rig.pi._last_sent_setpoint = None
    rig.entity.async_get_last_extra_data = AsyncMock(return_value=None)
    old = SimpleNamespace(attributes={
        "tracking_mode": True, "desired_temp": 18.0, "hp_setpoint": 16.0,
    })
    await rig.pi.async_added_to_hass(old)
    assert await rig.tick() is True
    assert await rig.tick() is False


@pytest.mark.asyncio
async def test_failed_source_gives_the_heat_pump_control_at_once():
    """Out of pellets with the thermostat still in heat mode (2026-12-29)."""
    rig = _Rig(failure_entity=FAILED)
    rig.states[FAILED] = "off"
    for _ in range(4):
        await rig.tick()
    assert rig.pi._supplemental.tracking_mode
    rig.states[FAILED] = "on"
    assert await rig.tick() is True
    assert not rig.pi._supplemental.tracking_mode
    rig.states[FAILED] = "off"
    await rig.tick()
    assert rig.pi._supplemental.tracking_mode


@pytest.mark.asyncio
async def test_nothing_is_learned_while_the_source_has_failed():
    rig = _Rig(room=19.8, desired=20.0, setpoint=22.0, failure_entity=FAILED)
    rig.states[FAILED] = "on"
    await rig.tick()
    assert len(rig.pi._greybox_buffer) == 0
    assert rig.pi._last_observation_context.rejection_reason == "supplemental_failed"
    # A stale "failed" with the stove switched off blocks nothing.
    rig.states[STOVE] = "off"
    await rig.tick()
    assert len(rig.pi._greybox_buffer) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("state", [None, "unavailable", "unknown"])
async def test_missing_failure_sensor_falls_back_to_the_thermostat(state):
    rig = _Rig(failure_entity=FAILED)
    if state:
        rig.states[FAILED] = state
    await rig.tick()
    assert rig.pi._supplemental.tracking_mode
