"""A coefficient has to be fitted at the lag live control applies it with.

Simulated Bunkroom, 2026-12-30: one batch detected a 7 h hallway lag and
fitted -4.66 at it (truth -2.0).  The lag was unconfirmed, so live control kept
its 10 min, but the coefficient went live and overheated the room by 1.4 °C.
"""

import math
import random

import pytest

from custom_components.tasmota_irhvac.pi import batch_learning as bl
from custom_components.tasmota_irhvac.pi.batch_learning import (
    LagTauDiagnostic,
    Observation,
    weighted_least_squares,
)

ENTITY = "sensor.hall"
ORDER = ["intercept", "outdoor_delta", "Hall", "sin_hour", "cos_hour"]


def _input(**extra):
    return {"name": "Hall", "entity_id": ENTITY, "input_enabled": True, **extra}


def _observations(n=500):
    rng = random.Random(2)
    rows, hall = [], 0.0
    for i in range(n):
        hall = 0.97 * hall + rng.gauss(0, 0.4)
        outdoor = 5.0 * math.sin(i / 37.0) + rng.gauss(0, 1.0)
        rows.append(Observation(
            timestamp=i * 900.0, wall_time=1.7977e9 + i * 900.0,
            hp_setpoint=18.0 - 0.35 * (outdoor - 18.0) - 2.0 * hall + rng.gauss(0, 0.1),
            current_c=18.0, desired_c=18.0, effective_desired_c=18.0,
            outdoor_temp_c=outdoor, room_rate=0.0, raw_readings={ENTITY: hall}))
    return rows


def _detect(monkeypatch, tau, *, railed=False):
    """Pin what the lag search reports for the hallway; no lag outdoors."""
    def fake(*args, input_role=None, **kwargs):
        if input_role == "outdoor_delta":
            return None
        return LagTauDiagnostic(
            tau=tau, tau_opt_raw=tau, bic_gain=50.0, bic_threshold=5.0,
            r2_improvement=0.3, beta_at_tau=-4.7, n_eff=500, accepted=True,
            reject_reason="", search_max_used=28800.0, boundary_hit=railed)
    monkeypatch.setattr(bl, "_detect_optimal_tau", fake)


def _fit(m_input, **kwargs):
    return weighted_least_squares(
        _observations(), n_features=5, feature_order=ORDER,
        model_inputs=[m_input], frozen_features={3, 4},
        current_beta=[0.0, -0.35, -0.5, 0.0, 0.0], **kwargs)


@pytest.mark.parametrize("in_use", [0.0, 600.0, 7200.0])
def test_fit_uses_the_lag_in_use_not_the_candidate(monkeypatch, in_use):
    expected = _fit(_input(lag_tau=in_use), freeze_tau={"Hall": in_use})
    _detect(monkeypatch, 25964.0)
    result = _fit(_input(lag_tau=in_use))
    assert result.beta_batch[2] == pytest.approx(expected.beta_batch[2])
    assert result.detected_tau["Hall"] == 25964.0  # still reported, to be confirmed


def test_input_with_a_known_lag_is_learned_when_the_search_rails(monkeypatch):
    expected = _fit(_input(lag_tau=600.0), freeze_tau={"Hall": 600.0})
    _detect(monkeypatch, 28766.0, railed=True)
    assert _fit(_input(lag_tau=600.0)).beta_batch[2] == pytest.approx(expected.beta_batch[2])


def test_input_without_a_lag_is_held_when_the_search_rails(monkeypatch):
    """#115: strong evidence of a long lag, and nothing to model it with."""
    _detect(monkeypatch, 28766.0, railed=True)
    assert 2 in _fit(_input(lag_tau=0.0)).held_features


def test_offline_fit_without_a_live_lag_uses_the_candidate(monkeypatch):
    """Analysis callers have no running filter to agree with."""
    expected = _fit(_input(), freeze_tau={"Hall": 7200.0})
    _detect(monkeypatch, 7200.0)
    assert _fit(_input()).beta_batch[2] == pytest.approx(expected.beta_batch[2])
