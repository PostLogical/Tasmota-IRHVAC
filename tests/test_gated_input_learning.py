"""A gated model input must be learned the way it is applied.

Production, 2026-12-30: the Bunkroom hallway input is gated by the door
contact.  Live control zeroed it with the door shut, but the stored
observations carried no gate state, so the batch fit read every closed-door
hour as an open door.
"""

import random

import pytest

from custom_components.tasmota_irhvac.pi.batch_learning import (
    Observation,
    build_feature_vector_from_raw,
    weighted_least_squares,
    weighted_least_squares_rate,
)
from custom_components.tasmota_irhvac.pi.health_checks import check_feature_diversity
from custom_components.tasmota_irhvac.pi.model_input_manager import ModelInputManager
from tests.conftest import get_climate_entity

_CELSIUS = {"unit_of_measurement": "°C"}
HALL = "sensor.hall"
DOOR = "binary_sensor.door"
HALL_INPUT = {
    "name": "Hall", "entity_id": HALL, "gate_entity": DOOR,
    "gate_invert": False, "delta_from_room": True, "input_enabled": True,
    "input_role": "adjacent_zone", "lag_tau": 0.0,
    "seed_heat": 0.5, "seed_cool": 0.5, "typical_value": 2.0,
}
ORDER = ["intercept", "outdoor_delta", "Hall", "sin_hour", "cos_hour"]


def _obs(door=1.0, *, hall=17.0, room=18.0, i=0, outdoor=0.0, sp=26.0, rate=0.0):
    readings = {HALL: hall}
    if door is not None:
        readings[DOOR] = door
    return Observation(
        timestamp=i * 900.0, wall_time=1.7977e9 + i * 900.0, hp_setpoint=sp,
        current_c=room, desired_c=18.0, effective_desired_c=18.0,
        outdoor_temp_c=outdoor, room_rate=rate, raw_readings=readings,
    )


@pytest.mark.parametrize("state,stored", [("on", 1.0), ("off", 0.0)])
def test_gate_state_is_stored_with_the_reading(state, stored):
    mgr = ModelInputManager([HALL_INPUT], None)
    mgr.read_values({HALL: ("17.0", True, "°C"), DOOR: (state, True, None)}, 18.0)
    assert mgr.build_raw_readings() == {HALL: 17.0, DOOR: stored}


def test_unknown_gate_state_is_not_stored():
    mgr = ModelInputManager([HALL_INPUT], None)
    mgr.read_values({HALL: ("17.0", True, "°C"), DOOR: ("on", True, None)}, 18.0)
    mgr.read_values({HALL: ("17.0", True, "°C"), DOOR: ("", False, None)}, 18.0)
    assert DOOR not in mgr.build_raw_readings()


@pytest.mark.parametrize("door,invert,expected", [
    (1.0, False, -1.0), (0.0, False, 0.0), (1.0, True, 0.0), (0.0, True, -1.0),
])
def test_feature_vector_applies_the_gate(door, invert, expected):
    vec = build_feature_vector_from_raw(
        _obs(door), [{**HALL_INPUT, "gate_invert": invert}], ORDER)
    assert vec[2] == expected


def test_reading_without_gate_state_is_incomplete():
    assert build_feature_vector_from_raw(_obs(None), [HALL_INPUT], ORDER) is None


def _winter(n=600, *, effect=-2.0, with_gate=True):
    """Settled hours: the hall matters only while the door is open."""
    rng = random.Random(4)
    rows = []
    for i in range(n):
        is_open = (i // 24) % 5 < 2  # 6 h blocks, open 40 % of the time
        outdoor = rng.uniform(-8.0, 8.0)
        room = 18.0 + rng.uniform(-0.3, 0.3)
        hall = room - rng.uniform(0.0, 3.0)
        offset = -0.35 * (outdoor - 18.0) + (effect * (hall - room) if is_open else 0.0)
        rows.append(_obs(
            float(is_open) if with_gate else None, hall=hall, room=room, i=i,
            outdoor=outdoor, sp=room + offset + rng.gauss(0, 0.1)))
    return rows


@pytest.mark.parametrize("detect_lag", [False, True])
def test_fit_recovers_the_open_door_effect(detect_lag):
    result = weighted_least_squares(
        _winter(), n_features=5, feature_order=ORDER, model_inputs=[HALL_INPUT],
        frozen_features={3, 4}, detect_lag=detect_lag)
    if not detect_lag:  # white-noise weather has no lag to find
        assert result.beta_batch[1] == pytest.approx(-0.35, abs=0.03)
    assert result.beta_batch[2] == pytest.approx(-2.0, abs=0.1)


def test_fit_ignores_hall_readings_of_unknown_gate_state():
    """Rows saved before the gate was stored teach nothing about the hall."""
    known = _winter()
    unknown = [_obs(None, hall=10.0, i=600 + i, outdoor=o.outdoor_temp_c,
                    sp=o.current_c - 0.35 * (o.outdoor_temp_c - 18.0), room=o.current_c)
               for i, o in enumerate(known[:300])]
    result = weighted_least_squares(
        known + unknown, n_features=5, feature_order=ORDER,
        model_inputs=[HALL_INPUT], frozen_features={3, 4}, detect_lag=False)
    assert result.beta_batch[2] == pytest.approx(-2.0, abs=0.15)


def test_rate_fit_applies_the_gate():
    order = ["intercept", "outdoor_delta", "hp_offset", "Hall"]
    rng = random.Random(5)
    rows = []
    for i in range(400):
        door = float((i // 24) % 5 < 2)
        outdoor, hall = rng.uniform(-8, 8), 18.0 - rng.uniform(0, 3)
        sp = rng.uniform(22, 30)
        rate = (0.001 * (outdoor - 18) + 0.002 * (sp - 18)
                + 0.004 * (hall - 18.0) * door)
        rows.append(_obs(door, hall=hall, i=i, outdoor=outdoor, sp=sp, rate=rate))
    result = weighted_least_squares_rate(rows, order, model_inputs=[HALL_INPUT])
    assert result.beta_rate[3] == pytest.approx(0.004, abs=2e-4)


def test_door_that_never_opened_counts_as_unseen():
    args = (3, ORDER, 0.05, 10, [HALL_INPUT])
    assert check_feature_diversity([_obs(0.0, i=i) for i in range(50)], *args)
    assert check_feature_diversity([_obs(1.0, i=i) for i in range(50)], *args) is None


async def test_help_does_not_fade_as_the_room_cools(hass, setup_pi_integration):
    """FF asks what it takes to hold the target, not the current temperature."""
    hass.states.async_set(HALL, "17.0", _CELSIUS)
    hass.states.async_set(DOOR, "on")
    entry = await setup_pi_integration({"pi_model_inputs": [HALL_INPUT]})
    pi = get_climate_entity(hass, entry)._controller
    target = pi.desired_temp_celsius
    offsets = []
    for below in (0.0, 1.5):
        hass.states.async_set("sensor.room_temp", str(target - below), _CELSIUS)
        await hass.async_block_till_done()
        await pi.pi_tick()
        assert pi._inputs.values[0] == pytest.approx(17.0 - target)
        offsets.append(pi._ff_offset)
    assert offsets[0] == pytest.approx(offsets[1], abs=0.05)
