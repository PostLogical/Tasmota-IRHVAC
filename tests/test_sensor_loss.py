"""Room-sensor loss: say so, and keep the fallback following the weather.

Production 2026-12-25..29: the dining room sensor froze at 63.0 degF for a
day, then went unavailable for three.  Nothing was reported and the setpoint
stayed at 26 degC whatever the outdoor temperature did.
"""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from homeassistant.components.climate.const import HVACMode
from homeassistant.core import State

from .conftest import make_pi_config
from .test_pi_controller import FakePIEntity

MODULE = "custom_components.tasmota_irhvac.pi.pi_controller"
STUCK_HOURS = 3.0


def _heating_pi():
    entity = FakePIEntity(make_pi_config())
    entity._attr_hvac_mode = HVACMode.HEAT
    pi = entity._pi
    pi._desired_temp = 20.0
    pi._hp_setpoint = 20
    pi._inputs.outdoor_temp = 5.0
    return pi


@pytest.mark.asyncio
async def test_fallback_setpoint_follows_outdoor_temp():
    pi = _heating_pi()
    pi._room_sensor_unavailable = True
    pi._room_temp_c = None
    await pi._check_sensor_recovery()
    mild = pi._hp_setpoint
    pi._inputs.outdoor_temp = -20.0
    send = await pi._pi_tick()
    assert pi._hp_setpoint > mild
    assert send is True
    assert await pi._pi_tick() is False  # nothing changed, no extra beep


def test_stuck_sensor_reaches_health_status():
    pi = _heating_pi()
    clock = [1000.0]
    pi._monotonic = lambda: clock[0]
    attrs = {"unit_of_measurement": "°F"}

    def read(value):
        pi._update_room_temp_from_state(State("sensor.room", value, attrs))
        return {a.code for a in pi._build_health_snapshot().alerts}

    read("63.0")
    clock[0] += STUCK_HOURS * 3600.0 - 60.0
    assert "room_sensor_stuck" not in read("63.0")
    clock[0] += 60.0
    assert "room_sensor_stuck" in read("63.0")
    assert "room_sensor_stuck" not in read("63.1")


def test_unavailable_sensor_reaches_health_status():
    pi = _heating_pi()
    pi._sensor_unavailable = True
    codes = {a.code for a in pi._build_health_snapshot().alerts}
    assert "room_sensor_unavailable" in codes


@pytest.mark.asyncio
async def test_all_state_listeners_released_on_remove():
    config = make_pi_config()
    config["pi_model_inputs"] = [{
        "name": "Stove", "entity_id": "binary_sensor.stove",
        "seed_heat": 4.0, "seed_cool": 4.0,
    }]
    entity = FakePIEntity(config)
    pi = entity._pi
    entity._temp_sensor = "sensor.room"
    entity.async_get_last_extra_data = AsyncMock(return_value=None)
    pi._inputs._outdoor_temp_sensor = "sensor.outdoor"
    unsubs = []

    def track(*_a, **_k):
        unsubs.append(MagicMock())
        return unsubs[-1]

    with patch(f"{MODULE}.async_track_state_change_event", side_effect=track):
        await pi.async_added_to_hass()
    assert len(unsubs) == 3
    pi.async_will_remove_from_hass()
    for unsub in unsubs:
        unsub.assert_called_once()
