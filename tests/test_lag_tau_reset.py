"""Railed lag-taus must not survive a restart, and a buffer reset must forget
learned lags.

Production 2026-12-29: a 39573 s stove lag (configured 600 s) kept subtracting
~3 degC of feedforward for hours after the stove had burned out.
"""

import dataclasses

import pytest

from .conftest import make_pi_config
from .test_pi_controller import FakePIEntity

CONFIGURED = 600.0


def _make_pi():
    config = make_pi_config()
    config["pi_model_inputs"] = [{
        "name": "Stove", "entity_id": "binary_sensor.stove",
        "seed_heat": 4.0, "seed_cool": 4.0, "lag_tau": CONFIGURED,
        "input_role": "heat_source", "typical_value": 1.0,
    }]
    pi = FakePIEntity(config)._pi
    pi._rls_heat.frozen[2] = False
    pi._rls_cool.frozen[2] = False
    return pi


def _restore(taus, counts):
    data = dataclasses.replace(
        _make_pi().get_extra_stored_data(),
        detected_lag_tau=taus, detected_lag_tau_counts=counts,
    )
    pi = _make_pi()
    pi.restore_extra_stored_data(data)
    return pi


def test_restore_rejects_railed_tau():
    pi = _restore(
        {"Stove:heat": 39573.0, "outdoor_delta:heat": 39600.0},
        {"Stove:heat": 51, "outdoor_delta:heat": 9},
    )
    assert pi._model_inputs[0]["lag_tau"] == CONFIGURED
    assert pi._inputs.outdoor_delta_tau == 0.0
    assert pi._detected_lag_tau == {}
    assert pi._detected_lag_tau_count == {}


def test_restore_keeps_identified_tau_next_to_railed_one():
    pi = _restore(
        {"Stove:heat": 39573.0, "Stove:cool": 1800.0},
        {"Stove:heat": 51, "Stove:cool": 2},
    )
    assert pi._model_inputs[0]["lag_tau"] == 1800.0


@pytest.mark.asyncio
@pytest.mark.parametrize("mode,expected", [
    (None, CONFIGURED), ("heat", 900.0), ("cool", 1800.0),
])
async def test_buffer_reset_forgets_learned_lags(mode, expected):
    pi = _restore(
        {"Stove:heat": 1800.0, "Stove:cool": 900.0, "outdoor_delta:heat": 3600.0},
        {"Stove:heat": 5, "Stove:cool": 2, "outdoor_delta:heat": 3},
    )
    assert pi._model_inputs[0]["lag_tau"] == 1800.0
    await pi.async_learning_reset(["buffers"], mode)
    assert pi._model_inputs[0]["lag_tau"] == expected
    assert pi._inputs.outdoor_delta_tau == (3600.0 if mode == "cool" else 0.0)
    assert not [k for k in pi._detected_lag_tau
                if mode is None or k.endswith(f":{mode}")]


@pytest.mark.asyncio
async def test_seed_only_reset_keeps_learned_lags():
    pi = _restore({"outdoor_delta:heat": 3600.0}, {"outdoor_delta:heat": 3})
    await pi.async_learning_reset(["integral"])
    assert pi._inputs.outdoor_delta_tau == 3600.0
