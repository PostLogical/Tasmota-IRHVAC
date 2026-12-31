"""Feedback pushes harder the less the feedforward model can be trusted.

Production, 2026-12-30: hours after a seeds reset the Bunkroom sat 1 °C cold
while the proportional term contributed 0.45 °C.  Its weight had been set low
on the grounds that feedforward carries the load, which an unlearned model
does not.
"""

import pytest
from homeassistant.components.climate.const import HVACMode

from custom_components.tasmota_irhvac.pi.feedback_strength import FeedbackStrength
from custom_components.tasmota_irhvac.pi.pi_stored_data import PIExtraStoredData
from tests.conftest import get_climate_entity
from tests.test_supplemental_handover import STOVE, _Rig

_CELSIUS = {"unit_of_measurement": "°C"}
BUNKROOM = {"kp": 3.0, "weight": 0.15, "deadband": 0.5}
HOUR = 3600.0


def _learned():
    fs = FeedbackStrength()
    for _ in range(400):
        fs.update("heat", 900.0, observation_count=500, feedback_c=0.2)
    return fs


def test_unlearned_response():
    fs = FeedbackStrength()
    assert fs.p_term("heat", 1.0, **BUNKROOM) == pytest.approx(3.0 * 0.6 * 0.5)
    assert fs.p_term("heat", 1.5, **BUNKROOM) == pytest.approx(3.0 * 0.6 * 1.0)


@pytest.mark.parametrize("error", [1.0, 1.5, 3.0])
def test_learned_response_is_never_weaker_than_the_configured_weight(error):
    learned = _learned().p_term("heat", error, **BUNKROOM)
    assert learned >= 3.0 * 0.15 * error - 1e-3
    assert learned < FeedbackStrength().p_term("heat", error, **BUNKROOM)


@pytest.mark.parametrize("fs", [FeedbackStrength(), _learned()])
def test_no_jump_at_the_deadband_edge(fs):
    assert fs.p_term("heat", 0.4, **BUNKROOM) == 0.0
    assert 0.0 < fs.p_term("heat", 0.51, **BUNKROOM) < 0.05
    assert fs.p_term("heat", -1.0, **BUNKROOM) == -fs.p_term("heat", 1.0, **BUNKROOM)


def test_many_readings_of_a_wrong_model_earn_no_trust():
    """Before its reset the Bunkroom had 506 readings and needed 1.8 °C more."""
    fs = FeedbackStrength()
    for _ in range(400):
        fs.update("heat", 900.0, observation_count=506, feedback_c=2.0)
    assert fs.trust["heat"] == 0.0


def test_few_readings_earn_little_trust():
    fs = FeedbackStrength()
    for _ in range(400):
        fs.update("heat", 900.0, observation_count=5, feedback_c=0.0)
    assert fs.trust["heat"] == pytest.approx(0.1, abs=0.01)


def test_trust_is_lost_faster_than_it_is_earned():
    earning, losing = FeedbackStrength(), _learned()
    start = losing.trust["heat"]
    earning.update("heat", 2 * HOUR, observation_count=500, feedback_c=0.0)
    losing.update("heat", 2 * HOUR, observation_count=500, feedback_c=3.0)
    assert earning.trust["heat"] < 0.2
    assert start - losing.trust["heat"] > 0.5
    assert losing.trust["cool"] == 0.0


def test_saves_from_older_versions_start_untrusted():
    old = PIExtraStoredData(pi_integral=0.0, desired_temp=20.0, hp_setpoint=22.0).as_dict()
    del old["feedback_trust"]
    assert PIExtraStoredData.from_dict(old).feedback_trust == {}
    fs = FeedbackStrength()
    fs.restore({})
    assert fs.trust == {"heat": 0.0, "cool": 0.0}


async def _pi(hass, setup, **config):
    entry = await setup(config)
    entity = get_climate_entity(hass, entry)
    entity._attr_hvac_mode = HVACMode.HEAT
    return entity._controller


async def test_controller_uses_and_persists_trust(hass, setup_pi_integration):
    pi = await _pi(hass, setup_pi_integration)
    target = pi.desired_temp_celsius
    hass.states.async_set("sensor.room_temp", str(target - 1.5), _CELSIUS)
    await hass.async_block_till_done()
    contributions = []
    for trust in (0.0, 1.0):
        pi._feedback.trust["heat"] = trust
        pi._pi_integral = 0.0
        await pi.pi_tick()
        contributions.append(
            pi._last_raw_setpoint - target - pi._ff_offset - pi._pi_ki * pi._pi_integral
            - pi._pi_d_filtered)
    assert contributions[0] > contributions[1] > 0
    saved = pi.get_extra_stored_data().as_dict()
    assert saved["feedback_trust"]["heat"] == pytest.approx(1.0, abs=0.2)


@pytest.mark.parametrize("sign", [1.0, -1.0])
async def test_dead_time_prediction_never_reverses_the_push(
    hass, setup_pi_integration, monkeypatch, sign,
):
    """A cold room was pushed 2.3 °C colder because the predictor expected
    more rise than was missing.  A prediction may withdraw the push only."""
    pi = await _pi(hass, setup_pi_integration)
    target = pi.desired_temp_celsius
    hass.states.async_set("sensor.room_temp", str(target - sign * 1.2), _CELSIUS)
    await hass.async_block_till_done()
    pi._sensor_filtered = target - sign * 1.2

    class Predictor:
        correction = sign * 3.0

        def __getattr__(self, name):
            return lambda *a, **k: None

    pi._smith = Predictor()
    pushed = []
    p_term = pi._feedback.p_term

    def spy(mode, error, **kw):
        pushed.append(p_term(mode, error, **kw))
        return pushed[-1]

    monkeypatch.setattr(pi._feedback, "p_term", spy)
    await pi.pi_tick()
    assert pushed == [0.0]


async def test_seed_reset_drops_trust_for_that_mode(hass, setup_pi_integration):
    pi = await _pi(hass, setup_pi_integration)
    pi._feedback.trust.update(heat=0.9, cool=0.8)
    await pi.async_learning_reset(["seeds"], mode="heat")
    assert pi._feedback.trust == {"heat": 0.0, "cool": 0.8}


async def test_trust_holds_while_the_stove_heats_the_room(hass, setup_pi_integration):
    """An idled heat pump's error says nothing about its own model."""
    pi = await _pi(hass, setup_pi_integration)
    pi._feedback.trust["heat"] = 0.9
    pi._supplemental.tracking_mode = True
    pi._evaluate_supplemental_override = lambda *a: None
    hass.states.async_set("sensor.room_temp", str(pi.desired_temp_celsius - 3), _CELSIUS)
    await hass.async_block_till_done()
    await pi.pi_tick()
    assert pi._feedback.trust["heat"] == 0.9


@pytest.mark.parametrize("off_by,integral", [(-3.0, 4.0), (3.0, -4.0)])
async def test_a_strong_push_at_the_limit_leaves_the_integral_alone(off_by, integral):
    """Past the setpoint limit on the proportional term alone, the integral
    must neither wind up nor be driven the other way to compensate."""
    rig = _Rig(room=20.0 + off_by, sensors=False)
    rig.states[STOVE] = "off"
    pi = rig.pi
    pi._pi_kp, pi._pi_ki = 6.0, 0.15
    pi._pi_integral = integral
    for _ in range(5):
        pi._hp_setpoint = rig.unit = 24  # keep the heat pump off its limits
        await rig.tick(minutes=3)
        assert not pi._min_temp_c <= pi._last_raw_setpoint <= pi._max_temp_c
    assert pi._pi_integral == pytest.approx(integral, rel=0.02)
