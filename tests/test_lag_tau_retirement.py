"""A learned lag is withdrawn when later batches stop finding it.

Closed-loop simulation, 2026-12-30: two consecutive batches on a young buffer
"confirmed" a 6.6 h outdoor lag.  The next eight rejected it, yet feedforward
trailed the weather by 6.6 h from then on.
"""

import pytest

from custom_components.tasmota_irhvac.pi.batch_learning import LagTauDiagnostic

from .conftest import make_pi_config
from .test_pi_controller import FakePIEntity

DOOR = {"name": "Hall", "entity_id": "sensor.hall", "lag_tau": 600.0,
        "delta_from_room": True, "seed_heat": 0.5, "seed_cool": 0.5}


def _diag(accepted=False, boundary_hit=False):
    return LagTauDiagnostic(
        tau=0.0, tau_opt_raw=0.0, bic_gain=0.0, bic_threshold=5.0,
        r2_improvement=0.0, beta_at_tau=0.0, n_eff=500, accepted=accepted,
        reject_reason="" if accepted else "bic_failed", boundary_hit=boundary_hit)


@pytest.fixture
def pi():
    pi = FakePIEntity(make_pi_config({"pi_model_inputs": [dict(DOOR)]}))._pi
    for name in ("outdoor_delta", "Hall"):
        pi._detected_lag_tau[f"{name}:heat"] = 23_760.0
        pi._detected_lag_tau_count[f"{name}:heat"] = 2
    pi._rls_heat.frozen[2] = False
    pi._apply_confirmed_lag_taus()
    assert pi._inputs.outdoor_delta_tau == pi._model_inputs[0]["lag_tau"] == 23_760.0
    return pi


@pytest.mark.parametrize("name", ["outdoor_delta", "Hall"])
def test_rejection_withdraws_a_barely_confirmed_lag(pi, name):
    pi._retire_rejected_lag_taus({name: _diag()}, "heat")
    applied = {"outdoor_delta": pi._inputs.outdoor_delta_tau,
               "Hall": pi._model_inputs[0]["lag_tau"]}
    assert applied.pop(name) == {"outdoor_delta": 0.0, "Hall": 600.0}[name]
    assert list(applied.values()) == [23_760.0]
    pi._retire_rejected_lag_taus({name: _diag()}, "heat")
    assert f"{name}:heat" not in pi._detected_lag_tau


def test_a_long_standing_lag_survives_a_few_rejections_only(pi):
    pi._detected_lag_tau_count["outdoor_delta:heat"] = 40
    for expected in (23_760.0, 23_760.0, 0.0):
        pi._retire_rejected_lag_taus({"outdoor_delta": _diag()}, "heat")
        assert pi._inputs.outdoor_delta_tau == expected


@pytest.mark.parametrize("diag", [_diag(accepted=True), _diag(boundary_hit=True)])
def test_only_a_clear_rejection_counts(pi, diag):
    """A search that ends at its ceiling says nothing about the lag."""
    pi._retire_rejected_lag_taus({"outdoor_delta": diag}, "heat")
    assert pi._detected_lag_tau_count["outdoor_delta:heat"] == 2


def test_other_mode_is_untouched(pi):
    pi._retire_rejected_lag_taus({"outdoor_delta": _diag()}, "cool")
    assert pi._inputs.outdoor_delta_tau == 23_760.0
