"""The batch blend must move linked coefficients together.

Production 2026-12-20: with cold-weather-only data the intercept was uncertain
(K=0.11) and the slope was not (K=0.98).  Blending them one at a time took the
slope without the intercept that went with it, and feedforward jumped 20 degC.
"""

import random

import pytest

from custom_components.tasmota_irhvac.pi.batch_learning import (
    BatchResult,
    compute_blended_update,
    weighted_least_squares,
)

from .test_batch_learning import (
    _make_test_obs, _test_feature_order, _test_model_inputs,
)

CURRENT = [0.0, -0.25]
BATCH = [-16.1758, -1.1310]
STD_ERR = [2.8820, 0.1279]


def _result(corr):
    return BatchResult(
        n_total=65, n_eligible=64, beta_batch=list(BATCH),
        beta_current=list(CURRENT), residual_rms=0.95,
        max_coeff_change_pct=352.0, recommend_update=True,
        beta_std_err=list(STD_ERR), beta_corr=corr,
    )


def _ff(beta, delta):
    return beta[0] + beta[1] * delta


CORR = 0.996
DATA_MEAN = -CORR * STD_ERR[0] / STD_ERR[1]  # where these errors cancel: -22.4
DATA_SD = (1 - CORR**2) ** 0.5 * STD_ERR[0] / STD_ERR[1]


def test_blend_matches_the_fit_at_the_centre_of_its_data():
    r = compute_blended_update(
        _result([[1.0, CORR], [CORR, 1.0]]), prior_std=1.0,
        max_step=float("inf"))
    assert _ff(r.beta_blended, DATA_MEAN) == pytest.approx(
        _ff(BATCH, DATA_MEAN), abs=0.5)


@pytest.mark.parametrize("n_sd", [-2, -1, 1, 2])
def test_blend_does_not_jump_across_the_data_range(n_sd):
    """The move away from the old model stays within the largest move the fit
    itself asks for anywhere in its data; one-at-a-time blending was 2-3x."""
    r = compute_blended_update(
        _result([[1.0, CORR], [CORR, 1.0]]), max_step=float("inf"))
    x = DATA_MEAN + n_sd * DATA_SD
    asked = max(
        abs(_ff(BATCH, DATA_MEAN + k * DATA_SD) - _ff(CURRENT, DATA_MEAN + k * DATA_SD))
        for k in (-2, 2))
    assert abs(_ff(r.beta_blended, x) - _ff(CURRENT, x)) <= asked


def test_no_correlation_keeps_per_coefficient_blend():
    a = compute_blended_update(_result([]), max_step=float("inf"))
    b = compute_blended_update(
        _result([[1.0, 0.0], [0.0, 1.0]]), max_step=float("inf"))
    assert a.beta_blended == pytest.approx(b.beta_blended)
    assert a.blend_gains == pytest.approx(b.blend_gains)


def test_step_cap_scales_the_whole_step():
    corr = [[1.0, 0.996], [0.996, 1.0]]
    free = compute_blended_update(_result(corr), max_step=float("inf"))
    capped = compute_blended_update(_result(corr), max_step=0.5)
    df = [b - c for b, c in zip(free.beta_blended, CURRENT)]
    dc = [b - c for b, c in zip(capped.beta_blended, CURRENT)]
    assert max(map(abs, dc)) == pytest.approx(0.5)
    assert dc[0] / dc[1] == pytest.approx(df[0] / df[1])


def test_held_coefficient_does_not_move():
    r = BatchResult(
        n_total=65, n_eligible=64, beta_batch=[*BATCH, 9.0],
        beta_current=[*CURRENT, 4.0], residual_rms=0.95,
        max_coeff_change_pct=1.0, recommend_update=True,
        held_features={2}, beta_std_err=[*STD_ERR, float("inf")],
        beta_corr=[[1.0, 0.996, 0.0], [0.996, 1.0, 0.0], [0.0, 0.0, 1.0]],
    )
    compute_blended_update(r, max_step=float("inf"))
    assert r.beta_blended[2] == 4.0
    assert r.blend_gains[2] == 0.0


def test_wls_reports_intercept_slope_correlation():
    rng = random.Random(1)
    obs = []
    for i in range(80):
        d = -22.0 + 3.0 * ((i % 10) / 9.0 - 0.5)
        obs.append(_make_test_obs(
            [1.0, d], sp=20.0 + 1.0 - 0.3 * d + rng.gauss(0, 0.3), cur=20.0))
    r = weighted_least_squares(
        obs, n_features=2, min_observations=20,
        feature_order=_test_feature_order(0),
        model_inputs=_test_model_inputs(0))
    assert r is not None
    assert r.beta_corr[0][1] > 0.98  # all-cold data: errors move together
    assert r.beta_corr[0][1] == r.beta_corr[1][0]
    assert r.beta_corr[0][0] == pytest.approx(1.0)


def test_same_data_is_blended_only_once():
    """Two batches over an unchanged buffer must not move β twice."""
    from .conftest import make_pi_config
    from .test_pi_controller import FakePIEntity

    pi = FakePIEntity(make_pi_config())._pi
    rng = random.Random(2)

    def add(k, t0):
        for i in range(k):
            d = -22.0 + 8.0 * ((i % 10) / 9.0 - 0.5)
            pi._observation_buffer_heat.add(_make_test_obs(
                [1.0, d], sp=20.0 + 2.0 - 0.5 * d + rng.gauss(0, 0.3), cur=20.0,
                wall_time=t0 + 900.0 * i))

    add(80, 1_700_000_000.0)
    pi._run_batch_analysis()
    first = list(pi._rls_heat.beta)
    assert pi._last_blended_obs_time["heat"] > 0  # the batch really applied
    pi._run_batch_analysis()
    assert list(pi._rls_heat.beta) == first
    add(10, 1_700_100_000.0)
    pi._run_batch_analysis()
    assert pi._last_blended_obs_time["heat"] > 1_700_100_000.0
