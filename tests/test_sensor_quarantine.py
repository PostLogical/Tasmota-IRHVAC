"""Readings count only once the sensor has proved it was alive.

Production 2026-12-25: the kitchen sensor died at 63.0 degF and reported that
value for 25 h before going unavailable.  88 dining room and 152 bunkroom
observations were learned from it, and the setpoint climbed from 20 to 30 degC.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from homeassistant.components.climate.const import HVACMode
from homeassistant.core import State

from custom_components.tasmota_irhvac.pi.sensor_liveness import SensorLiveness

from .conftest import make_pi_config
from .test_pi_controller import FakePIEntity

MODULE = "custom_components.tasmota_irhvac.pi.pi_controller"
F = {"unit_of_measurement": "°F"}
ROOM, HUMIDITY, KITCHEN = "sensor.room", "sensor.room_humidity", "sensor.kitchen"
MIN = 60.0


# ── The quarantine itself ───────────────────────────────────────────


def _live():
    live = SensorLiveness(max_silence_s=90 * MIN)
    live.report("room", "temp", 20.0, 0.0)
    return live


def test_reading_at_the_moment_of_a_report_needs_no_quarantine():
    live, got = _live(), []
    assert live.hold(0.0, "k", lambda: got.append(1)) is False


def test_held_until_the_next_change_then_released_in_order():
    live, got = _live(), []
    for i in (1, 2, 3):
        assert live.hold(i * 15 * MIN, "k", lambda i=i: got.append(i)) is True
    live.report("room", "temp", 20.0, 50 * MIN)  # same value proves nothing
    assert got == []
    live.report("room", "temp", 20.1, 60 * MIN)
    assert got == [1, 2, 3]


def test_whole_stretch_is_discarded_past_the_limit():
    live, got = _live(), []
    live.hold(15 * MIN, "k", lambda: got.append(1))
    live.report("room", "temp", 25.0, 91 * MIN)
    assert got == []
    assert live.pending == 0


def test_other_channel_of_the_same_sensor_proves_it_alive():
    live, got = _live(), []
    live.report("room", "humidity", 30.0, 0.0)
    live.hold(15 * MIN, "k", lambda: got.append(1))
    live.report("room", "humidity", 30.1, 20 * MIN)
    assert got == [1]
    assert live.silence("room", 20 * MIN) == 0.0


def test_every_sensor_involved_must_prove_itself():
    live, got = _live(), []
    live.report("kitchen", "temp", 18.0, 0.0)
    live.hold(15 * MIN, "k", lambda: got.append(1))
    live.report("room", "temp", 20.1, 20 * MIN)
    assert got == []
    live.report("kitchen", "temp", 18.1, 30 * MIN)
    assert got == [1]


def test_dropout_discards_and_a_cached_value_does_not_revive():
    live, got = _live(), []
    live.hold(15 * MIN, "k", lambda: got.append(1))
    live.lost("room")
    live.report("room", "temp", 20.0, 40 * MIN)  # hub replays its last value
    assert live.silence("room", 40 * MIN) == 40 * MIN
    live.report("room", "temp", 20.1, 45 * MIN)
    assert got == []


def test_clear_drops_only_the_named_kind():
    live, got = _live(), []
    live.hold(15 * MIN, "heat", lambda: got.append("heat"))
    live.hold(15 * MIN, "greybox", lambda: got.append("greybox"))
    live.clear("heat")
    live.report("room", "temp", 20.1, 20 * MIN)
    assert got == ["greybox"]


# ── In the controller ───────────────────────────────────────────────


class _Rig:
    def __init__(self, kitchen=False, humidity=False):
        config = make_pi_config()
        if kitchen:
            config["pi_model_inputs"] = [{
                "name": "Kitchen", "entity_id": KITCHEN, "seed_heat": 0.0,
                "seed_cool": 0.0, "delta_from_room": True,
            }]
        self.entity = FakePIEntity(config)
        self.entity._attr_hvac_mode = HVACMode.HEAT
        self.entity._temp_sensor = ROOM
        self.entity._humidity_sensor = HUMIDITY if humidity else None
        self.entity.async_get_last_extra_data = AsyncMock(return_value=None)
        self.entity.async_get_last_state = AsyncMock(return_value=None)
        self.states = {ROOM: State(ROOM, "68.0", F), KITCHEN: State(KITCHEN, "64.0", F),
                       HUMIDITY: State(HUMIDITY, "30.0")}
        self.entity.hass.states.get.side_effect = self.states.get
        self.pi = self.entity._pi
        self.clock = 10_000.0
        self.pi._monotonic = lambda: self.clock
        self.pi._desired_temp = 20.0
        self.pi._hp_setpoint = 23.0
        self.pi._inputs.outdoor_temp = 5.0
        self.listeners = []

    async def start(self):
        def track(_hass, ids, cb):
            self.listeners.append(([ids] if isinstance(ids, str) else ids, cb))
            return MagicMock()
        with patch(f"{MODULE}.async_track_state_change_event", side_effect=track):
            await self.pi.async_added_to_hass()
        return self

    def change(self, eid, value):
        attrs = {} if eid == HUMIDITY else F
        self.states[eid] = State(eid, value, attrs)
        for ids, cb in self.listeners:
            if eid in ids:
                cb(SimpleNamespace(data={"entity_id": eid, "new_state": self.states[eid]}))

    async def tick(self, minutes):
        self.clock += minutes * MIN
        return await self.pi._pi_tick()

    @property
    def learned(self):
        return len(self.pi._greybox_buffer)


@pytest.mark.asyncio
async def test_flat_readings_are_learned_once_the_sensor_moves():
    rig = await _Rig().start()
    await rig.tick(15)
    await rig.tick(15)
    assert rig.learned == 0
    assert rig.pi._last_observation_context.rejection_reason == "quarantined"
    rig.clock += 10 * MIN
    rig.change(ROOM, "68.1")
    assert rig.learned == 2
    await rig.tick(0.001)
    assert rig.learned == 3  # sensor-driven tick: proven as it arrives


@pytest.mark.asyncio
async def test_dead_sensor_teaches_nothing():
    rig = await _Rig().start()
    for _ in range(100):
        await rig.tick(15)
    rig.change(ROOM, "unavailable")
    rig.clock += 60 * MIN
    rig.change(ROOM, "66.0")
    assert rig.learned == 0


@pytest.mark.asyncio
async def test_humidity_keeps_a_steady_room_trusted():
    rig = await _Rig(humidity=True).start()
    for i in range(20):
        await rig.tick(15)
        rig.change(HUMIDITY, str(30.0 + i % 2 + 0.5))
    assert rig.learned == 20
    assert rig.pi._read_room_temp_celsius() == pytest.approx(20.0)


@pytest.mark.asyncio
async def test_dead_neighbour_sensor_is_quarantined_too():
    rig = await _Rig(kitchen=True).start()
    for i in range(20):
        rig.change(ROOM, str(68.0 + 0.1 * (i % 2 + 1)))
        await rig.tick(15)
    rig.change(KITCHEN, "60.0")
    assert rig.learned == 0
    # The room itself is fine: control carries on.
    assert rig.pi._read_room_temp_celsius() is not None


@pytest.mark.asyncio
async def test_control_stops_trusting_a_flat_reading_after_three_hours():
    rig = await _Rig().start()
    rig.pi._pi_integral = 5.0
    rig.clock += 179 * MIN
    assert rig.pi._read_room_temp_celsius() is not None
    rig.clock += 1 * MIN
    assert rig.pi._read_room_temp_celsius() is None
    await rig.pi._pi_tick()
    assert rig.pi._recovery_check_needed
    await rig.pi._check_sensor_recovery()
    assert rig.pi._sensor_unavailable
    alerts = {a.code: a for a in rig.pi._build_health_snapshot().alerts}
    assert alerts["room_sensor_stuck"].severity == "Critical"
    assert "room_sensor_unavailable" not in alerts
    rig.change(ROOM, "68.1")
    assert not rig.pi._sensor_unavailable
    assert rig.pi._read_room_temp_celsius() is not None


@pytest.mark.asyncio
async def test_step_response_is_abandoned_when_the_sensor_goes_silent():
    rig = await _Rig().start()
    rig.pi._pi_plant_id_enabled = True
    rig.pi._plant_id._enabled = True
    rig.pi._plant_id.start_observation(rig.clock, 20.0, 20.0, 3.0)
    assert rig.pi._plant_id.active
    await rig.tick(80)
    assert rig.pi._plant_id.active
    await rig.tick(15)
    assert not rig.pi._plant_id.active


@pytest.mark.asyncio
async def test_buffer_reset_also_empties_the_quarantine():
    rig = await _Rig().start()
    await rig.tick(15)
    rig.pi.flush_observation_buffer()
    rig.change(ROOM, "68.1")
    assert rig.learned == 0
    assert len(rig.pi._observation_buffer_heat) == 0


@pytest.mark.asyncio
async def test_humidity_and_pressure_of_the_same_device_are_found(hass):
    from homeassistant.helpers import device_registry as dr, entity_registry as er
    from pytest_homeassistant_custom_component.common import MockConfigEntry

    entry = MockConfigEntry(domain="mqtt")
    entry.add_to_hass(hass)
    device = dr.async_get(hass).async_get_or_create(
        config_entry_id=entry.entry_id, identifiers={("mqtt", "kitchen")})
    reg = er.async_get(hass)
    ids = {}
    for kind, cls, platform in (
        ("temperature", "temperature", "mqtt"), ("humidity", "humidity", "mqtt"),
        ("pressure", "pressure", "mqtt"), ("battery", "battery", "mqtt"),
        ("comfort", "humidity", "template"),
    ):
        ids[kind] = reg.async_get_or_create(
            "sensor", platform, f"k_{kind}", device_id=device.id,
            original_device_class=cls).entity_id
    entity = FakePIEntity(make_pi_config())
    entity.hass = hass
    assert set(entity._pi._sibling_channels(ids["temperature"])) == {
        ids["humidity"], ids["pressure"]}
    assert entity._pi._sibling_channels("sensor.unregistered") == []
