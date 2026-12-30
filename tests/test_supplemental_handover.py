"""Sharing a room between the heat pump and a supplemental source (a stove).

The heat pump runs until the source is putting heat into the room, then idles,
helps only if the room cannot keep up, and takes over at once if the source
stops or fails.

Production 2026-12-21..24: deferring used to mean "stop sending commands", so
the living room unit ran at its last one, 29 degC, for three days while the
controller believed 16.  Deferring now commands idle, so the recorded setpoint
is always the one the unit has.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from homeassistant.components.climate.const import HVACMode

from .conftest import make_pi_config
from .test_pi_controller import FakePIEntity

STOVE = "climate.stove"
HEATING = "binary_sensor.stove_heating"
FAILED = "binary_sensor.stove_out_of_pellets"
IDLE = 16


class _Rig:
    """Heating controller with a stove, a settable clock and settable states.

    ``unit`` is what the heat pump was last told.
    """

    def __init__(self, room=20.0, desired=20.0, setpoint=24.0, sensors=True,
                 mode=HVACMode.HEAT):
        source = {
            "name": "Stove", "entity_id": STOVE, "failure_threshold": 900,
            "recovery_margin": 0.3, "auto_model_input": False,
        }
        if sensors:
            source |= {"delivering_entity": HEATING, "failure_entity": FAILED}
        self.entity = FakePIEntity(make_pi_config({"pi_supplemental_sources": [source]}))
        self.entity._attr_hvac_mode = mode
        self.states = {STOVE: "heat", HEATING: "off", FAILED: "off"}
        self.entity.hass.states.get.side_effect = self._get
        self.pi = self.entity._pi
        self.clock = 10_000.0
        self.pi._monotonic = lambda: self.clock
        self.pi._desired_temp = desired
        self.pi._hp_setpoint = setpoint
        self.pi._inputs.outdoor_temp = 0.0
        self.unit = setpoint
        self.beeps = 0
        self.room = room

    def _get(self, entity_id):
        value = self.states.get(entity_id)
        return None if value is None else SimpleNamespace(state=value, attributes={})

    async def tick(self, minutes=5, room=None):
        self.clock += minutes * 60.0
        if room is not None:
            self.room = room
        self.entity._attr_current_temperature = self.room
        if await self.pi._pi_tick():
            self.unit = self.pi._hp_setpoint
            self.beeps += 1
        assert self.unit == self.pi._hp_setpoint, "controller lost track of the unit"

    async def take_over(self):
        self.states[HEATING] = "on"
        await self.tick()
        assert self.unit == IDLE


@pytest.mark.asyncio
async def test_heat_pump_runs_until_the_stove_puts_out_heat():
    rig = _Rig()
    for _ in range(6):
        await rig.tick()
    assert rig.unit > rig.room
    before = rig.beeps
    await rig.take_over()
    for _ in range(6):
        await rig.tick(room=21.0)
    assert rig.beeps == before + 1  # backs off once, not in steps


@pytest.mark.asyncio
async def test_stove_cycling_on_its_own_thermostat_keeps_the_room():
    """Flame off between burns and while relighting is not a handover."""
    rig = _Rig()
    await rig.take_over()
    beeps = rig.beeps
    rig.states[HEATING] = "off"
    for _ in range(12):
        await rig.tick(room=20.5)
    assert rig.unit == IDLE
    assert rig.beeps == beeps


@pytest.mark.asyncio
async def test_cold_room_keeps_the_heat_pump_until_it_recovers():
    rig = _Rig(room=16.0)
    rig.states[HEATING] = "on"
    await rig.tick()
    assert rig.unit > 20
    await rig.tick(room=20.1)
    assert rig.unit > IDLE
    # 0.3 recovery margin, on a reference the chatter bias may lift by 0.2
    await rig.tick(room=20.6)
    assert rig.unit == IDLE


@pytest.mark.asyncio
async def test_heat_pump_helps_when_the_stove_cannot_keep_up():
    rig = _Rig()
    await rig.take_over()
    await rig.tick(room=19.2)
    assert rig.unit == IDLE
    await rig.tick(minutes=15)
    assert rig.unit > rig.room


@pytest.mark.asyncio
@pytest.mark.parametrize("event", ["switched_off", "out_of_pellets"])
async def test_heat_pump_takes_over_at_once(event):
    rig = _Rig()
    await rig.take_over()
    rig.states[STOVE if event == "switched_off" else FAILED] = (
        "off" if event == "switched_off" else "on")
    rig.states[HEATING] = "off"
    await rig.tick()
    assert rig.unit > rig.room


@pytest.mark.asyncio
async def test_failed_stove_must_prove_itself_again():
    rig = _Rig()
    await rig.take_over()
    rig.states |= {FAILED: "on", HEATING: "off"}
    await rig.tick()
    rig.states[FAILED] = "off"  # refilled, relighting
    await rig.tick()
    assert rig.unit > rig.room
    await rig.take_over()


@pytest.mark.asyncio
async def test_stove_that_never_lights_never_takes_over():
    """2026-12-21: 18 h in heat mode without a flame."""
    rig = _Rig()
    for _ in range(50):
        await rig.tick()
    assert not rig.pi._supplemental.tracking_mode
    assert rig.unit > rig.room


@pytest.mark.asyncio
@pytest.mark.parametrize("state", [None, "unavailable", "unknown"])
async def test_unknown_sensors_change_nothing(state):
    rig = _Rig()
    rig.states |= {HEATING: state, FAILED: state}
    await rig.tick()
    assert rig.unit != IDLE
    rig.states |= {HEATING: "on", FAILED: "off"}
    await rig.tick()
    rig.states |= {HEATING: state, FAILED: state}
    await rig.tick()
    assert rig.unit == IDLE


@pytest.mark.asyncio
async def test_without_sensors_the_thermostat_mode_decides():
    rig = _Rig(sensors=False)
    await rig.tick()
    assert rig.unit == IDLE


@pytest.mark.asyncio
async def test_cooling_backs_off_to_the_other_end():
    rig = _Rig(room=24.0, desired=24.0, setpoint=22.0, mode=HVACMode.COOL)
    rig.states |= {STOVE: "cool", HEATING: "on"}
    await rig.tick()
    assert rig.unit == rig.pi._max_temp_c


@pytest.mark.asyncio
async def test_integral_is_not_charged_for_the_stoves_heat():
    rig = _Rig()
    await rig.take_over()
    rig.pi._pi_integral = 10.0
    for _ in range(24):
        await rig.tick(room=22.0)
    assert rig.pi._pi_integral == pytest.approx(10.0, rel=0.01)
    for _ in range(2):
        await rig.tick(room=19.8)  # nor for a short dip
    assert rig.pi._pi_integral == pytest.approx(10.0, rel=0.01)


@pytest.mark.asyncio
@pytest.mark.parametrize("why", ["supplemental_deferring", "supplemental_failed"])
async def test_nothing_is_learned_from_the_stoves_heat(why):
    rig = _Rig()
    rig.states |= {HEATING: "on"} if "deferring" in why else {FAILED: "on"}
    fed = []
    rig.pi._update_cusum = lambda *a, **k: fed.append(a)
    for _ in range(4):
        await rig.tick(room=20.4)
    assert len(rig.pi._greybox_buffer) == 0
    assert len(rig.pi._observation_buffer_heat) == 0
    assert not rig.pi._plant_id.active
    assert fed == []
    assert rig.pi._last_observation_context.rejection_reason == why
    rig.states[STOVE] = "off"
    await rig.tick()
    assert len(rig.pi._greybox_buffer) == 1


@pytest.mark.asyncio
async def test_room_sensor_loss_leaves_a_working_stove_in_charge():
    rig = _Rig()
    await rig.take_over()
    rig.pi._room_sensor_unavailable = True
    rig.pi._sensor_unavailable = True
    assert await rig.pi._pi_tick() is False
    assert rig.pi._hp_setpoint == IDLE
    rig.states[STOVE] = "off"
    assert await rig.pi._pi_tick() is True
    assert rig.pi._hp_setpoint > 20


@pytest.mark.asyncio
async def test_restart_between_burns_remembers_the_stove_has_taken_over():
    rig = _Rig(setpoint=float(IDLE))
    rig.entity.async_get_last_extra_data = AsyncMock(return_value=None)
    await rig.pi.async_added_to_hass(SimpleNamespace(attributes={
        "tracking_sources": ["Stove"], "desired_temp": 20.0, "hp_setpoint": 16.0,
    }))
    await rig.tick()
    assert rig.unit == IDLE
    rig.states[STOVE] = "off"
    await rig.tick()
    assert rig.unit > rig.room
