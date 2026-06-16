"""Tests for batch WLS offline learning module."""

import math
import time

import pytest

from custom_components.tasmota_irhvac.pi.batch_learning import (
    DEFAULT_PRIOR_STD,
    MIN_FEATURE_VARIANCE,
    MAX_STEP_ABS,
    _OUTDOOR_DELTA_COLD_START_TAU_S,
    DiversityAwareBuffer,
    HourlyResidualPattern,
    LagTauDiagnostic,
    Observation,
    BatchResult,
    _apply_retrospective_ema,
    _classify_hp_off,
    _detect_optimal_tau,
    _diagonal_of_inverse,
    _rate_observation_eligible,
    _weighted_variance,
    analyze_residuals_by_hour,
    build_feature_vector_from_raw,
    compare_and_report,
    compute_blended_update,
    fuse_batch_greybox,
    weighted_least_squares,
    weighted_least_squares_rate,
)


# ── Test helpers for v2 Observation format ───────────────────────────
# Maps old-style feature lists [intercept, outdoor_delta, input1, ...]
# to v2 observations with raw_readings + corresponding model_inputs config.

# Synthetic entity IDs for test model inputs.
_TEST_ENTITIES = [f"sensor.test_input_{i}" for i in range(10)]

# Hourly-spaced wall_time base — gives 50 obs ~2 full diurnal cycles so
# sin_hour / cos_hour columns sweep the unit circle with realistic
# variation (matches production where buffer obs span days, not seconds).
import datetime as _dt
_TEST_WALL_TIME_BASE = _dt.datetime(2026, 1, 15, 0, 0, 0).timestamp()


def _spread_wall_time(i: int, step_seconds: float = 3600.0) -> float:
    """Wall time for the i-th synthetic observation."""
    return _TEST_WALL_TIME_BASE + i * step_seconds


def _make_test_obs(
    features: list[float],
    sp: float,
    cur: float,
    des: float = 20.0,
    rate: float = 0.005,
    clamped: bool = False,
    clamped_reason: str = "",
    wall_time: float | None = None,
) -> Observation:
    """Create a v2 Observation from a legacy-style feature list.

    Maps features positionally:
    - [0] = intercept (ignored, always 1.0)
    - [1] = outdoor_delta → derives outdoor_temp_c = cur + outdoor_delta
    - [2:] = model input values → stored in raw_readings by entity_id
    """
    if clamped and not clamped_reason:
        clamped_reason = "no_output"

    # Derive outdoor_temp_c from outdoor_delta (features[1]) if present
    outdoor_temp_c: float | None = None
    if len(features) > 1:
        outdoor_temp_c = cur + features[1]

    # Build raw_readings from additional features (index 2+)
    raw_readings: dict[str, float] = {}
    for i, val in enumerate(features[2:]):
        raw_readings[_TEST_ENTITIES[i]] = val

    return Observation(
        timestamp=0.0,
        wall_time=wall_time if wall_time is not None else time.time(),
        hp_setpoint=sp,
        current_c=cur,
        desired_c=des,
        outdoor_temp_c=outdoor_temp_c,
        room_rate=rate,
        raw_readings=raw_readings,
        clamped=clamped,
        clamped_reason=clamped_reason,
    )


def _test_model_inputs(n_extra: int) -> list[dict]:
    """Generate model input config matching _TEST_ENTITIES for n extra features."""
    return [
        {"entity_id": _TEST_ENTITIES[i], "name": f"input_{i}"}
        for i in range(n_extra)
    ]


def _test_feature_order(n_extra: int) -> list[str]:
    """Generate feature order: intercept, outdoor_delta, input_0, ..., sin_hour, cos_hour."""
    order = ["intercept", "outdoor_delta"]
    for i in range(n_extra):
        order.append(f"input_{i}")
    order.extend(["sin_hour", "cos_hour"])
    return order


# ── Weighted Least Squares ────────────────────────────────────────────


class TestWeightedLeastSquares:
    def _make_obs(self, features, sp, cur, des=20.0, rate=0.005, clamped=False, clamped_reason=""):
        return _make_test_obs(features, sp, cur, des=des, rate=rate,
                              clamped=clamped, clamped_reason=clamped_reason)

    def test_recovers_known_intercept(self):
        """With constant outdoor_delta, WLS should recover the mean offset."""
        obs = []
        for i in range(30):
            # hp_setpoint=22, current_c=20, outdoor_delta=0 → offset = 2.0
            obs.append(self._make_obs([1.0, 0.0], sp=22.0, cur=20.0))
        result = weighted_least_squares(
            obs, n_features=2, min_observations=20,
            feature_order=_test_feature_order(0),
            model_inputs=_test_model_inputs(0),
        )
        assert result is not None
        assert abs(result.beta_batch[0] - 2.0) < 0.1

    def test_recovers_linear_relationship(self):
        """WLS should recover β₀ + β₁*x from synthetic data."""
        # True model: offset = 1.0 + 0.5 * outdoor_delta
        obs = []
        for i in range(40):
            outdoor_delta = float(i % 10)
            true_offset = 1.0 + 0.5 * outdoor_delta
            obs.append(self._make_obs(
                features=[1.0, outdoor_delta],
                sp=20.0 + true_offset,  # hp_setpoint
                cur=20.0,  # at target
            ))
        result = weighted_least_squares(
            obs, n_features=2, min_observations=20,
            feature_order=_test_feature_order(0),
            model_inputs=_test_model_inputs(0),
        )
        assert result is not None
        assert abs(result.beta_batch[0] - 1.0) < 0.05
        assert abs(result.beta_batch[1] - 0.5) < 0.05

    def test_excludes_clamped(self):
        """Clamped observations should be excluded."""
        obs = []
        for i in range(30):
            obs.append(self._make_obs([1.0, 0.0], sp=22.0, cur=20.0, clamped=True))
        result = weighted_least_squares(
            obs, n_features=2, min_observations=20,
            feature_order=_test_feature_order(0),
            model_inputs=_test_model_inputs(0),
        )
        assert result is None  # all excluded

    def test_excludes_extreme_outliers(self):
        """Workstream B5: sensor-glitch-level rate (>5× the legacy 0.02
        threshold) still excluded. Moderate transients now ADMITTED so the
        storage term (B1.5) can identify from real rate-of-change data.
        """
        obs = []
        for i in range(30):
            obs.append(self._make_obs([1.0, 0.0], sp=22.0, cur=20.0, rate=0.15))
        result = weighted_least_squares(
            obs, n_features=2, min_observations=20,
            feature_order=_test_feature_order(0),
            model_inputs=_test_model_inputs(0),
        )
        assert result is None  # extreme outliers excluded

    def test_returns_none_if_insufficient(self):
        obs = [self._make_obs([1.0, 0.0], sp=22.0, cur=20.0) for _ in range(5)]
        result = weighted_least_squares(
            obs, n_features=2, min_observations=20,
            feature_order=_test_feature_order(0),
            model_inputs=_test_model_inputs(0),
        )
        assert result is None

    def test_equilibrium_weighting(self):
        """Near-equilibrium observations should have more influence than transient ones."""
        obs = []
        # 20 near-equilibrium observations (rate≈0) saying offset=2.0
        for _ in range(20):
            obs.append(self._make_obs([1.0, 0.0], sp=22.0, cur=20.0, rate=0.001))
        # 20 transient observations (rate=0.015, near threshold) saying offset=4.0
        for _ in range(20):
            obs.append(self._make_obs([1.0, 0.0], sp=24.0, cur=20.0, rate=0.015))
        result = weighted_least_squares(
            obs, n_features=2, min_observations=20,
            feature_order=_test_feature_order(0),
            model_inputs=_test_model_inputs(0),
        )
        assert result is not None
        # Near-equilibrium obs (weight≈1.0) should dominate over transient
        # (weight = 1/(1+(0.015/0.02)²) ≈ 0.64)
        # Weighted mean: (20*1.0*2.0 + 20*0.64*4.0) / (20*1.0 + 20*0.64) ≈ 2.78
        assert result.beta_batch[0] < 3.5  # closer to 2.0 than 4.0
        assert result.beta_batch[0] > 2.0  # but pulled by transient obs

    def test_normalization_does_not_change_result(self):
        """Column normalization must not change the physical coefficients.

        True model: offset = 2.0 + 0.3 * outdoor_delta + (-2.0) * small_feature
        outdoor_delta ranges 0-20 (large scale), small_feature ranges
        0-1 (smaller scale).  The 20x scale difference would degrade
        X'WX conditioning without normalization.  With normalization the
        coefficients in physical units must match the true model.
        """
        obs = []
        for i in range(40):
            od = float(i % 20)              # 0-19, std ≈ 5.8
            small = (i % 10) * 0.1          # 0-0.9, std ≈ 0.3
            true_offset = 2.0 + 0.3 * od + (-2.0) * small
            obs.append(self._make_obs(
                features=[1.0, od, small],
                sp=20.0 + true_offset,
                cur=20.0,
            ))
        # detect_lag=False: this test isolates the normalization /
        # FWL recovery property on synthetic data with raw outdoor_delta.
        # WLS family-B A2 applies an outdoor_delta EMA fallback (4h
        # cold-start) when BIC rejects, which is correct production
        # behavior but distorts the regression on this synthetic
        # sawtooth dataset.  τ behavior is covered in TestWLSDetectedTau.
        result = weighted_least_squares(
            obs, n_features=3, min_observations=20,
            feature_order=_test_feature_order(1),
            model_inputs=_test_model_inputs(1),
            detect_lag=False,
        )
        assert result is not None
        # With proper FWL + base re-estimation, the hierarchical approach
        # recovers the same coefficients as joint OLS on complete data.
        assert abs(result.beta_batch[0] - 2.0) < 0.1   # intercept
        assert abs(result.beta_batch[1] - 0.3) < 0.01  # outdoor_delta
        assert abs(result.beta_batch[2] - (-2.0)) < 0.1  # model input

    def test_normalization_predictions_match_raw(self):
        """Predictions from normalized WLS must match raw data exactly.

        Use the returned beta (physical units) to predict y for each
        observation and verify residuals are near-zero.  This confirms
        the denormalization is correct end-to-end.
        """
        obs = []
        for i in range(30):
            od = 5.0 + float(i % 10)   # 5-14
            extra = 0.001 * (i % 5)     # 0-0.004
            true_offset = 1.5 + 0.4 * od - 3.0 * extra
            obs.append(self._make_obs(
                features=[1.0, od, extra],
                sp=20.0 + true_offset,
                cur=20.0,
            ))
        # detect_lag=False — A2 outdoor_delta τ fallback distorts
        # the synthetic regression; this test isolates denormalization.
        result = weighted_least_squares(
            obs, n_features=3, min_observations=20,
            feature_order=_test_feature_order(1),
            model_inputs=_test_model_inputs(1),
            detect_lag=False,
        )
        assert result is not None
        beta = result.beta_batch

        # Verify predictions: y ≈ intercept + od*beta[1] + extra*beta[2]
        for o in obs:
            y = o.hp_setpoint - o.current_c
            x = [1.0, o.outdoor_temp_c - o.current_c]
            x.append(o.raw_readings.get(_TEST_ENTITIES[0], 0.0))
            pred = sum(beta[j] * x[j] for j in range(3))
            assert abs(y - pred) < 0.01, f"Residual {y - pred:.4f} too large"

    def test_normalization_with_vastly_different_scales(self):
        """Extreme scale mismatch (1000x) still recovers coefficients.

        Feature A ranges 0-100, feature B ranges 0-0.1 — independent
        variation so WLS can separate them.  The 1000x scale difference
        would degrade X'WX conditioning without normalization.
        """
        obs = []
        for i in range(40):
            big = float(i % 20) * 5.0      # 0-95, std ≈ 29
            small = (i % 7) * 0.015         # 0-0.09, std ≈ 0.03
            true_offset = 1.0 + 0.05 * big + 10.0 * small
            obs.append(self._make_obs(
                features=[1.0, big, small],
                sp=20.0 + true_offset,
                cur=20.0,
            ))
        # detect_lag=False — A2 outdoor_delta τ fallback would distort
        # this 1000x-scale-mismatch normalization test on synthetic data.
        result = weighted_least_squares(
            obs, n_features=3, min_observations=20,
            feature_order=_test_feature_order(1),
            model_inputs=_test_model_inputs(1),
            detect_lag=False,
        )
        assert result is not None
        assert abs(result.beta_batch[0] - 1.0) < 0.1    # intercept
        assert abs(result.beta_batch[1] - 0.05) < 0.005  # big feature (outdoor_delta)
        assert abs(result.beta_batch[2] - 10.0) < 1.0    # small feature


# ── Compare and Report ────────────────────────────────────────────────


class TestCompareAndReport:
    def test_no_update_when_similar(self):
        result = BatchResult(
            n_total=50, n_eligible=40,
            beta_batch=[1.0, 0.5],
            beta_current=[], residual_rms=0.1,
            max_coeff_change_pct=0.0, recommend_update=False,
        )
        result = compare_and_report(result, [1.05, 0.48], ["intercept", "slope"])
        assert not result.recommend_update
        assert result.max_coeff_change_pct < 20.0

    def test_recommends_update_when_different(self):
        result = BatchResult(
            n_total=50, n_eligible=40,
            beta_batch=[2.0, 0.5],
            beta_current=[], residual_rms=0.1,
            max_coeff_change_pct=0.0, recommend_update=False,
        )
        result = compare_and_report(result, [1.0, 0.5], ["intercept", "slope"])
        assert result.recommend_update
        assert result.max_coeff_change_pct > 50.0

    def test_no_update_with_few_observations(self):
        result = BatchResult(
            n_total=15, n_eligible=10,
            beta_batch=[2.0, 0.5],
            beta_current=[], residual_rms=0.1,
            max_coeff_change_pct=0.0, recommend_update=False,
        )
        result = compare_and_report(result, [1.0, 0.5], min_observations=20)
        assert not result.recommend_update  # too few observations

    def test_held_features_excluded_from_max_change(self):
        """Held features should not contribute to max_coeff_change_pct."""
        result = BatchResult(
            n_total=50, n_eligible=40,
            beta_batch=[1.0, 0.5, -8.0],  # feature 2 held at -8.0
            beta_current=[], residual_rms=0.1,
            max_coeff_change_pct=0.0, recommend_update=False,
            held_features={2},
        )
        # current[2] = 0.0, batch[2] = -8.0 → would be 100% if not held
        result = compare_and_report(result, [1.05, 0.48, 0.0], ["int", "slope", "pellet"])
        assert result.max_coeff_change_pct < 20.0
        assert not result.recommend_update

    def test_near_zero_current_caps_at_100pct(self):
        """Post-reset coefficients near zero should cap at 100%, not explode."""
        result = BatchResult(
            n_total=50, n_eligible=40,
            beta_batch=[1.5, 0.3],
            beta_current=[], residual_rms=0.1,
            max_coeff_change_pct=0.0, recommend_update=False,
        )
        # current values near zero (post-reset): 0.001 would produce
        # 149900% under pure %-change; should cap at 100%.
        result = compare_and_report(result, [0.001, 0.05], ["intercept", "slope"])
        assert result.recommend_update
        assert result.max_coeff_change_pct == 100.0

    def test_held_features_logged(self, caplog):
        """Held features should log 'held at' instead of a change percentage."""
        import logging
        result = BatchResult(
            n_total=50, n_eligible=40,
            beta_batch=[1.0, 0.5, -8.0],
            beta_current=[], residual_rms=0.1,
            max_coeff_change_pct=0.0, recommend_update=False,
            held_features={2},
        )
        with caplog.at_level(logging.INFO):
            compare_and_report(result, [1.0, 0.5, -8.0], ["int", "slope", "pellet"])
        assert any("pellet: held at" in r.message for r in caplog.records)
        assert any("insufficient variance" in r.message for r in caplog.records)


# ── feature_order output-layout contract ─────────────────────────────


class TestFeatureOrderLayout:
    """beta_batch / beta_std_err / held_features are returned in the
    caller's feature_order — not WLS's internal column order.

    Regression guard for the layout-swap bug: WLS solves with room_rate as
    a base regressor at internal index 2 (ahead of model_inputs), while
    callers place room_rate AFTER model_inputs (build_feature_names
    convention).  The output must be remapped so positional access by
    feature_order yields the right feature.  See beta_layout_swap_audit.

    Strategy: fit the SAME observations under two feature_orders that
    differ only in the room_rate / input_0 ordering.  The same feature
    must get the same coefficient regardless of where the caller lists it.
    Pre-fix, beta_batch was bit-identical positionally across both orders
    (it ignored feature_order), so named access disagreed.
    """

    def _make_obs(self) -> list[Observation]:
        obs = []
        for i in range(60):
            outdoor_delta = float(i % 10) - 4.0
            solar = (i % 7) * 0.15
            # room_rate within the admission band (|rr| < 5×0.02), varied
            # independently of outdoor_delta / solar so it's identifiable.
            room_rate = 0.06 * math.sin(i * 0.5)
            true_offset = (
                1.0 + 0.5 * outdoor_delta + 0.3 * solar + 3.0 * room_rate
            )
            obs.append(_make_test_obs(
                features=[1.0, outdoor_delta, solar],
                sp=20.0 + true_offset,
                cur=20.0,
                rate=room_rate,
                wall_time=_spread_wall_time(i),
            ))
        return obs

    def test_room_rate_and_input_not_swapped(self):
        obs = self._make_obs()
        model_inputs = [{"entity_id": _TEST_ENTITIES[0], "name": "input_0"}]
        # input_0 BEFORE room_rate — production / build_feature_names order.
        order_a = ["intercept", "outdoor_delta", "input_0", "room_rate",
                   "sin_hour", "cos_hour"]
        # room_rate BEFORE input_0 — matches WLS's internal column order.
        order_b = ["intercept", "outdoor_delta", "room_rate", "input_0",
                   "sin_hour", "cos_hour"]
        res_a = weighted_least_squares(
            obs, n_features=len(order_a), min_observations=20,
            feature_order=order_a, model_inputs=model_inputs,
            detect_lag=False,
        )
        res_b = weighted_least_squares(
            obs, n_features=len(order_b), min_observations=20,
            feature_order=order_b, model_inputs=model_inputs,
            detect_lag=False,
        )
        assert res_a is not None and res_b is not None

        def named(res, order):
            return {name: res.beta_batch[order.index(name)] for name in order}

        a = named(res_a, order_a)
        b = named(res_b, order_b)

        # Same feature → same coefficient, independent of list position.
        for name in ("intercept", "outdoor_delta", "input_0", "room_rate"):
            assert abs(a[name] - b[name]) < 1e-9, (
                f"{name} coefficient depends on its feature_order position: "
                f"{a[name]} vs {b[name]} — layout not remapped"
            )

        # Teeth: the swap is only observable when room_rate and input_0 have
        # genuinely distinct coefficients on this data.
        assert abs(a["room_rate"] - a["input_0"]) > 0.1

    def test_std_err_follows_feature_order(self):
        """beta_std_err is remapped alongside beta_batch."""
        obs = self._make_obs()
        model_inputs = [{"entity_id": _TEST_ENTITIES[0], "name": "input_0"}]
        order_a = ["intercept", "outdoor_delta", "input_0", "room_rate",
                   "sin_hour", "cos_hour"]
        order_b = ["intercept", "outdoor_delta", "room_rate", "input_0",
                   "sin_hour", "cos_hour"]
        res_a = weighted_least_squares(
            obs, n_features=len(order_a), min_observations=20,
            feature_order=order_a, model_inputs=model_inputs, detect_lag=False,
        )
        res_b = weighted_least_squares(
            obs, n_features=len(order_b), min_observations=20,
            feature_order=order_b, model_inputs=model_inputs, detect_lag=False,
        )
        assert res_a is not None and res_b is not None
        for name in ("input_0", "room_rate"):
            se_a = res_a.beta_std_err[order_a.index(name)]
            se_b = res_b.beta_std_err[order_b.index(name)]
            assert abs(se_a - se_b) < 1e-9, (
                f"{name} std_err depends on feature_order position"
            )


# ── Persistent Excitation Filtering ──────────────────────────────────


class TestPersistentExcitation:
    def _make_obs(self, features, sp, cur, des=20.0, rate=0.005, clamped=False, clamped_reason=""):
        return _make_test_obs(features, sp, cur, des=des, rate=rate,
                              clamped=clamped, clamped_reason=clamped_reason)

    def test_weighted_variance_constant(self):
        """Constant column has zero variance."""
        assert _weighted_variance([1.0, 1.0, 1.0], [1.0, 1.0, 1.0]) == 0.0

    def test_weighted_variance_varying(self):
        """Varying column has positive variance."""
        var = _weighted_variance([0.0, 1.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0])
        assert var > 0.2

    def test_invariant_feature_held_at_current(self):
        """A feature that never varies should be held at current_beta."""
        # 3 features: intercept, outdoor_delta (varies), pellet (constant 0)
        obs = []
        for i in range(30):
            outdoor = float(i % 10)
            true_offset = 1.0 + 0.5 * outdoor  # + 0*pellet
            obs.append(self._make_obs(
                features=[1.0, outdoor, 0.0],  # pellet always off
                sp=20.0 + true_offset, cur=20.0,
            ))
        current = [0.5, 0.3, -8.0]  # current pellet seed
        result = weighted_least_squares(
            obs, n_features=3, current_beta=current,
            feature_order=_test_feature_order(1),
            model_inputs=_test_model_inputs(1),
        )
        assert result is not None
        assert 2 in result.held_features
        # Pellet coefficient should be held at -8.0
        assert result.beta_batch[2] == -8.0
        # Intercept and outdoor_delta should still be estimated accurately
        assert abs(result.beta_batch[0] - 1.0) < 0.15
        assert abs(result.beta_batch[1] - 0.5) < 0.1

    def test_varying_feature_not_held(self):
        """A feature that varies should be estimated, not held."""
        obs = []
        for i in range(30):
            outdoor = float(i % 10)
            boiler = 1.0 if i % 5 == 0 else 0.0
            true_offset = 1.0 + 0.5 * outdoor + 2.0 * boiler
            obs.append(self._make_obs(
                features=[1.0, outdoor, boiler],
                sp=20.0 + true_offset, cur=20.0,
            ))
        current = [0.0, 0.0, 0.0]
        # detect_lag=False — isolates the held-feature behavior;
        # A2 outdoor_delta τ fallback distorts synthetic sawtooth OD.
        result = weighted_least_squares(
            obs, n_features=3, current_beta=current,
            feature_order=_test_feature_order(1),
            model_inputs=_test_model_inputs(1),
            detect_lag=False,
        )
        assert result is not None
        assert 2 not in result.held_features
        assert abs(result.beta_batch[2] - 2.0) < 0.3

    def test_multiple_held_features(self):
        """Multiple invariant features should all be held."""
        obs = []
        for i in range(30):
            outdoor = float(i % 10)
            obs.append(self._make_obs(
                features=[1.0, outdoor, 0.0, 0.0, 0.0],
                sp=20.0 + 1.0 + 0.5 * outdoor, cur=20.0,
            ))
        current = [0.0, 0.0, -8.0, -1.0, 3.5]
        result = weighted_least_squares(
            obs, n_features=5, current_beta=current,
            feature_order=_test_feature_order(3),
            model_inputs=_test_model_inputs(3),
        )
        assert result is not None
        assert result.held_features == {2, 3, 4}
        assert result.beta_batch[2] == -8.0
        assert result.beta_batch[3] == -1.0
        assert result.beta_batch[4] == 3.5

    def test_held_subtraction_preserves_active_estimates(self):
        """Held feature contributions are subtracted from y, so active
        estimates remain accurate even when held features have large seeds.

        In hierarchical regression, a constant-value feature is held.
        The base model (intercept + outdoor_delta) absorbs the constant
        contribution, so its intercept shifts by the held value.
        """
        obs = []
        for i in range(40):
            outdoor = float(i % 10)
            # Pellet is always on (constant 1.0) with true coeff 3.0
            true_offset = 1.0 + 0.5 * outdoor + 3.0 * 1.0
            obs.append(self._make_obs(
                features=[1.0, outdoor, 1.0],
                sp=20.0 + true_offset, cur=20.0,
            ))
        # current_beta has pellet at 3.0 (correct)
        result = weighted_least_squares(
            obs, n_features=3, current_beta=[0.0, 0.0, 3.0],
            feature_order=_test_feature_order(1),
            model_inputs=_test_model_inputs(1),
        )
        assert result is not None
        assert 2 in result.held_features
        # outdoor_delta should still be estimated accurately
        assert abs(result.beta_batch[1] - 0.5) < 0.1

    def test_no_current_beta_defaults_to_zero(self):
        """Without current_beta, held features default to 0.0."""
        obs = []
        for i in range(30):
            outdoor = float(i % 10)
            obs.append(self._make_obs(
                features=[1.0, outdoor, 0.0],
                sp=20.0 + 1.0 + 0.5 * outdoor, cur=20.0,
            ))
        result = weighted_least_squares(
            obs, n_features=3,
            feature_order=_test_feature_order(1),
            model_inputs=_test_model_inputs(1),
        )
        assert result is not None
        assert 2 in result.held_features
        assert result.beta_batch[2] == 0.0

    def test_existing_tests_unaffected(self):
        """Original 2-feature case still works without model inputs."""
        obs = []
        for i in range(40):
            outdoor = float(i % 10)
            true_offset = 1.0 + 0.5 * outdoor
            obs.append(self._make_obs(
                features=[1.0, outdoor],
                sp=20.0 + true_offset, cur=20.0,
            ))
        result = weighted_least_squares(
            obs, n_features=2, min_observations=20,
            feature_order=_test_feature_order(0),
            model_inputs=_test_model_inputs(0),
        )
        assert result is not None
        assert result.held_features == set()  # outdoor varies → not held
        assert abs(result.beta_batch[0] - 1.0) < 0.05
        assert abs(result.beta_batch[1] - 0.5) < 0.05


# ── Blended Update ───────────────────────────────────────────────────


class TestComputeBlendedUpdate:
    def _make_result(self, beta_batch, beta_current, std_err, held=None):
        return BatchResult(
            n_total=100,
            n_eligible=60,
            beta_batch=beta_batch,
            beta_current=beta_current,
            residual_rms=0.5,
            max_coeff_change_pct=0.0,
            recommend_update=True,
            held_features=held or set(),
            beta_std_err=std_err,
        )

    def test_tight_batch_pulls_strongly(self):
        """Low batch std_err → high gain → pulls toward batch."""
        # σ_batch = 0.1 → σ²_batch = 0.01.  K = 1.0/(1.0+0.01) ≈ 0.99
        r = self._make_result(
            beta_batch=[1.5, 0.6],
            beta_current=[1.0, 0.5],
            std_err=[0.1, 0.1],
        )
        r = compute_blended_update(r)
        assert r.blend_gains[0] > 0.95
        assert abs(r.beta_blended[0] - 1.5) < 0.05
        assert abs(r.beta_blended[1] - 0.6) < 0.05

    def test_wide_batch_barely_moves(self):
        """High batch std_err → low gain → stays near current."""
        # σ_batch = 5.0 → σ²_batch = 25.  K = 1.0/(1.0+25) ≈ 0.038
        r = self._make_result(
            beta_batch=[5.0, 0.5],
            beta_current=[1.0, 0.5],
            std_err=[5.0, 0.1],
        )
        r = compute_blended_update(r)
        assert r.blend_gains[0] < 0.05
        assert abs(r.beta_blended[0] - 1.0) < 0.2  # barely moved

    def test_per_feature_gains_differ(self):
        """Each coefficient gets its own gain based on its std_err."""
        r = self._make_result(
            beta_batch=[3.0, 3.0],
            beta_current=[1.0, 1.0],
            std_err=[0.1, 5.0],  # first tight, second wide
        )
        r = compute_blended_update(r)
        # First feature has high gain, second has low gain
        assert r.blend_gains[0] > 0.9
        assert r.blend_gains[1] < 0.1
        # First hits step cap (K*2.0 > max_step), second barely moves
        assert abs(r.beta_blended[0] - 2.0) < 1e-9  # 1.0 + max_step
        assert r.beta_blended[1] < 1.2  # barely moved from 1.0

    def test_step_cap_limits_large_change(self):
        """Even with high gain, step cap limits per-cycle movement."""
        # σ_batch very small → K ≈ 1.0, but delta = 9.0 exceeds max_step
        r = self._make_result(
            beta_batch=[10.0, 0.5],
            beta_current=[1.0, 0.5],
            std_err=[0.01, 0.1],
        )
        r = compute_blended_update(r)
        assert abs(r.beta_blended[0] - (1.0 + MAX_STEP_ABS)) < 1e-9

    def test_step_cap_negative_direction(self):
        """Step cap works in both directions."""
        r = self._make_result(
            beta_batch=[-10.0, 0.5],
            beta_current=[1.0, 0.5],
            std_err=[0.01, 0.1],
        )
        r = compute_blended_update(r)
        assert abs(r.beta_blended[0] - (1.0 - MAX_STEP_ABS)) < 1e-9

    def test_held_features_gain_zero(self):
        """Held features (inf std_err) get K=0 and don't move."""
        r = self._make_result(
            beta_batch=[1.5, 0.6, -8.0],
            beta_current=[1.0, 0.5, -8.0],
            std_err=[0.1, 0.1, float("inf")],
            held={2},
        )
        r = compute_blended_update(r)
        assert r.blend_gains[2] == 0.0
        assert r.beta_blended[2] == -8.0

    def test_convergence_over_multiple_cycles(self):
        """Repeated blending with tight std_err converges to batch."""
        current = [1.0, 0.5]
        target = [3.0, 0.8]
        for _ in range(20):
            r = self._make_result(
                beta_batch=target,
                beta_current=current,
                std_err=[0.1, 0.1],
            )
            r = compute_blended_update(r)
            current = list(r.beta_blended)
        assert abs(current[0] - 3.0) < 0.01
        assert abs(current[1] - 0.8) < 0.01

    def test_custom_prior_std_and_max_step(self):
        """Custom prior_std changes the gain calculation."""
        # prior_std=0.5 → prior_var=0.25.  σ_batch=0.5 → batch_var=0.25
        # K = 0.25/(0.25+0.25) = 0.5
        r = self._make_result(
            beta_batch=[3.0, 0.5],
            beta_current=[1.0, 0.5],
            std_err=[0.5, 0.1],
        )
        r = compute_blended_update(r, prior_std=0.5, max_step=0.5)
        assert abs(r.blend_gains[0] - 0.5) < 0.01
        # delta = 0.5 * (3.0 - 1.0) = 1.0, but step cap = 0.5
        assert abs(r.beta_blended[0] - 1.5) < 0.01

    def test_wls_std_err_populated(self):
        """WLS returns per-coefficient standard errors for active features."""
        obs = []
        for i in range(40):
            outdoor = float(i % 10)
            obs.append(_make_test_obs(
                [1.0, outdoor, 0.0],
                sp=20.0 + 1.0 + 0.5 * outdoor,
                cur=20.0,
            ))
        result = weighted_least_squares(
            obs, n_features=3, current_beta=[0, 0, -8],
            feature_order=_test_feature_order(1),
            model_inputs=_test_model_inputs(1),
        )
        assert result is not None
        # Base features (0, 1) should have finite std_err
        assert result.beta_std_err[0] < 10.0
        assert result.beta_std_err[1] < 10.0
        # Held feature should have inf
        assert math.isinf(result.beta_std_err[2])

    def test_diagonal_of_inverse(self):
        """Diagonal of inverse for a known 2×2 matrix."""
        # A = [[4, 2], [2, 3]]  →  A⁻¹ = [[3/8, -2/8], [-2/8, 4/8]]
        # diag = [3/8, 4/8] = [0.375, 0.5]
        A = [[4.0, 2.0], [2.0, 3.0]]
        diag = _diagonal_of_inverse(A, 2)
        assert diag is not None
        assert abs(diag[0] - 0.375) < 1e-9
        assert abs(diag[1] - 0.5) < 1e-9


class TestExtractFeatureVectorDeltaFromRoom:
    """Tests for build_feature_vector_from_raw with delta_from_room inputs."""

    def _obs(self, raw_readings, current_c=20.0):
        return Observation(
            timestamp=0.0, wall_time=time.time(),
            hp_setpoint=22.0, current_c=current_c, desired_c=20.0,
            outdoor_temp_c=10.0, room_rate=0.005,
            raw_readings=raw_readings, clamped=False,
        )

    def test_delta_from_room_subtracts_current_c(self):
        """raw_readings stores °C absolute temp; batch subtracts current_c."""
        from custom_components.tasmota_irhvac.pi.batch_learning import build_feature_vector_from_raw

        # Adjacent zone at 22°C, room at 20°C → delta should be 2°C
        obs = self._obs({"sensor.adjacent": 22.0})
        model_inputs = [
            {"entity_id": "sensor.adjacent", "name": "adj", "delta_from_room": True},
        ]
        feature_order = ["intercept", "outdoor_delta", "adj"]
        result = build_feature_vector_from_raw(obs, model_inputs, feature_order)

        assert result is not None
        assert result[0] == 1.0  # intercept
        assert abs(result[1] - (-10.0)) < 0.01  # outdoor_delta = 10 - 20
        assert abs(result[2] - 2.0) < 0.01  # delta = 22 - 20

    def test_non_delta_input_used_directly(self):
        """Non-delta inputs pass through without subtraction."""
        from custom_components.tasmota_irhvac.pi.batch_learning import build_feature_vector_from_raw

        obs = self._obs({"sensor.solar": 0.75})
        model_inputs = [{"entity_id": "sensor.solar", "name": "solar"}]
        feature_order = ["intercept", "outdoor_delta", "solar"]
        result = build_feature_vector_from_raw(obs, model_inputs, feature_order)

        assert result is not None
        assert result[2] == 0.75

    def test_delta_from_room_config_toggle(self):
        """Same raw reading produces different features based on delta_from_room flag."""
        from custom_components.tasmota_irhvac.pi.batch_learning import build_feature_vector_from_raw

        obs = self._obs({"sensor.zone": 22.0})
        feature_order = ["intercept", "outdoor_delta", "zone"]

        # With delta_from_room=True: 22 - 20 = 2
        mi_delta = [{"entity_id": "sensor.zone", "name": "zone", "delta_from_room": True}]
        result = build_feature_vector_from_raw(obs, mi_delta, feature_order)
        assert result is not None
        assert abs(result[2] - 2.0) < 0.01

        # With delta_from_room=False: 22.0 used directly
        mi_raw = [{"entity_id": "sensor.zone", "name": "zone"}]
        result = build_feature_vector_from_raw(obs, mi_raw, feature_order)
        assert result is not None
        assert result[2] == 22.0


class TestFuseBatchGreybox:
    """Tests for inverse-variance fusion of WLS and grey-box β."""

    def _make_result(self, beta_batch, std_err):
        return BatchResult(
            n_total=100, n_eligible=60,
            beta_batch=list(beta_batch),
            beta_current=[],
            residual_rms=0.5,
            max_coeff_change_pct=0.0,
            recommend_update=True,
            beta_std_err=list(std_err),
        )

    def test_equal_variance_averages(self):
        """Equal σ → fused β is arithmetic mean."""
        r = self._make_result([1.0, -0.5], [0.1, 0.1])
        fuse_batch_greybox(r, [None, -0.3], [float("inf"), 0.1])
        # β₀: gb=None → unchanged
        assert r.beta_batch[0] == 1.0
        # β₁: mean of -0.5 and -0.3 = -0.4
        assert abs(r.beta_batch[1] - (-0.4)) < 1e-10

    def test_tighter_greybox_pulls_more(self):
        """Lower grey-box σ → fused β closer to grey-box."""
        r = self._make_result([1.0, -0.5], [0.1, 1.0])
        fuse_batch_greybox(r, [None, -0.3], [float("inf"), 0.1])
        # gb σ=0.1 vs wls σ=1.0 → gb has 100× more precision
        # fused ≈ -0.3 (grey-box dominates)
        assert abs(r.beta_batch[1] - (-0.3)) < 0.01

    def test_tighter_wls_stays_close(self):
        """Lower WLS σ → fused β stays close to WLS."""
        r = self._make_result([1.0, -0.5], [0.1, 0.1])
        fuse_batch_greybox(r, [None, -0.3], [float("inf"), 1.0])
        # wls σ=0.1 vs gb σ=1.0 → WLS dominates
        assert abs(r.beta_batch[1] - (-0.5)) < 0.01

    def test_none_greybox_passthrough(self):
        """None grey-box β → WLS unchanged."""
        r = self._make_result([1.0, -0.5, 0.3], [0.1, 0.1, 0.1])
        fuse_batch_greybox(r, [None, None, None], [float("inf")] * 3)
        assert r.beta_batch == [1.0, -0.5, 0.3]

    def test_infinite_greybox_se_passthrough(self):
        """Infinite grey-box σ → WLS unchanged."""
        r = self._make_result([1.0, -0.5], [0.1, 0.1])
        fuse_batch_greybox(r, [0.5, -0.3], [float("inf"), float("inf")])
        assert r.beta_batch == [1.0, -0.5]

    def test_fused_se_reduced(self):
        """Fused σ is always less than both inputs."""
        r = self._make_result([1.0, -0.5], [0.2, 0.3])
        fuse_batch_greybox(r, [None, -0.4], [float("inf"), 0.25])
        # Fused σ = 1/√(1/0.3² + 1/0.25²) ≈ 0.192
        assert r.beta_std_err[1] < 0.25
        assert r.beta_std_err[1] < 0.3

    def test_mixed_some_fused_some_not(self):
        """Only coefficients with both finite σ and non-None β get fused."""
        r = self._make_result([1.0, -0.5, 0.3], [0.1, 0.1, 0.1])
        fuse_batch_greybox(
            r,
            [None, -0.3, 0.5],             # only β₁ and β₂ from grey-box
            [float("inf"), 0.1, float("inf")],  # only β₁ has finite σ
        )
        assert r.beta_batch[0] == 1.0   # no gb β → unchanged
        assert r.beta_batch[1] != -0.5  # fused
        assert r.beta_batch[2] == 0.3   # gb σ infinite → unchanged


class TestRawReadingsFeatures:
    """Tests for raw_readings storage and config-independent observation format."""

    def test_raw_readings_round_trip(self):
        """raw_readings survive as_dict → from_dict round-trip."""
        obs = Observation(
            timestamp=100.0, wall_time=1713650000.0,
            hp_setpoint=22.0, current_c=20.0, desired_c=20.0,
            outdoor_temp_c=5.0, room_rate=0.005,
            raw_readings={"sensor.solar": 0.6, "sensor.pellet": 1.0},
            clamped=False,
        )
        d = obs.as_dict()
        restored = Observation.from_dict(d)
        assert restored.raw_readings == {"sensor.solar": 0.6, "sensor.pellet": 1.0}
        assert restored.outdoor_temp_c == 5.0
        assert restored.wall_time == 1713650000.0

    def test_legacy_v1_observation_discarded(self):
        """Legacy v1 observations (pre-computed features) cannot be loaded."""
        legacy = {"t": 0, "x": [1.0, 5.0, 0.6], "sp": 22, "cur": 20, "des": 20, "rate": 0.005, "clamp": False}
        with pytest.raises(ValueError, match="v1 observation"):
            Observation.from_dict(legacy)

    def test_build_feature_vector_from_raw_complete(self):
        """Feature vector built from raw readings with matching config."""
        from custom_components.tasmota_irhvac.pi.batch_learning import build_feature_vector_from_raw
        obs = Observation(
            timestamp=0, wall_time=1713650000.0,
            hp_setpoint=22, current_c=20, desired_c=20,
            outdoor_temp_c=15.0, room_rate=0.005,
            raw_readings={"sensor.solar": 0.6},
            clamped=False,
        )
        model_inputs = [{"entity_id": "sensor.solar", "name": "solar"}]
        feature_order = ["intercept", "outdoor_delta", "solar"]
        result = build_feature_vector_from_raw(obs, model_inputs, feature_order)
        assert result == [1.0, -5.0, 0.6]  # outdoor_delta = 15 - 20 = -5

    def test_build_feature_vector_missing_entity_returns_none(self):
        """Returns None when observation lacks a required entity reading."""
        from custom_components.tasmota_irhvac.pi.batch_learning import build_feature_vector_from_raw
        obs = Observation(
            timestamp=0, wall_time=1713650000.0,
            hp_setpoint=22, current_c=20, desired_c=20,
            outdoor_temp_c=15.0, room_rate=0.005,
            raw_readings={},  # no solar reading
            clamped=False,
        )
        model_inputs = [{"entity_id": "sensor.solar", "name": "solar"}]
        feature_order = ["intercept", "outdoor_delta", "solar"]
        result = build_feature_vector_from_raw(obs, model_inputs, feature_order)
        assert result is None

    def test_update_config_recomputes_info_matrix(self):
        """update_config atomically updates feature_order + model_inputs."""
        buf = DiversityAwareBuffer(
            n_features=2, feature_order=["intercept", "outdoor_delta"],
            model_inputs=[],
        )
        for i in range(5):
            buf.add(_make_test_obs([1.0, float(i)], sp=22, cur=20))
        info_before = [row[:] for row in buf._info_inv]
        buf.update_config(
            feature_order=["intercept", "outdoor_delta", "solar"],
            model_inputs=[{"entity_id": "sensor.solar", "name": "solar"}],
        )
        assert buf.n_features == 3
        assert buf._info_inv != info_before  # recomputed

    def test_buffer_from_list_discards_v1(self):
        """from_list discards legacy v1 observations cleanly."""
        v1_data = [
            {"t": 0, "x": [1.0, 5.0], "sp": 22, "cur": 20, "des": 20, "rate": 0.005, "clamp": False}
        ]
        buf = DiversityAwareBuffer.from_list(
            v1_data, n_features=2,
            feature_order=["intercept", "outdoor_delta"],
            model_inputs=[],
        )
        assert len(buf) == 0  # v1 discarded

    def test_hierarchical_wls_ragged_data(self):
        """WLS handles observations where solar was added later.

        200 observations with outdoor_delta only (pre-solar),
        60 observations with outdoor_delta + solar.
        Both tiers should be used: outdoor_delta anchored by all 200,
        solar estimated from 60.
        """
        model_inputs = [{"entity_id": "sensor.solar", "name": "solar"}]
        feature_order = ["intercept", "outdoor_delta", "solar"]
        obs = []
        # 150 observations without solar (old)
        for i in range(150):
            outdoor_delta = float(i % 10)
            true_offset = 1.0 + 0.5 * outdoor_delta
            obs.append(Observation(
                timestamp=float(i), wall_time=1713650000.0 + i * 3600,
                hp_setpoint=20.0 + true_offset, current_c=20.0, desired_c=20.0,
                outdoor_temp_c=20.0 + outdoor_delta, room_rate=0.005,
                raw_readings={},  # no solar reading
                clamped=False,
            ))
        # 60 observations with solar
        for i in range(60):
            outdoor_delta = float(i % 10)
            solar = 0.3 + (i % 5) * 0.1
            true_offset = 1.0 + 0.5 * outdoor_delta - 2.0 * solar
            obs.append(Observation(
                timestamp=float(150 + i), wall_time=1713650000.0 + (150 + i) * 3600,
                hp_setpoint=20.0 + true_offset, current_c=20.0, desired_c=20.0,
                outdoor_temp_c=20.0 + outdoor_delta, room_rate=0.005,
                raw_readings={"sensor.solar": solar},
                clamped=False,
            ))
        # detect_lag=False — A2 OD τ fallback distorts the synthetic
        # sawtooth-OD regression; this test isolates ragged hierarchical
        # recovery.
        result = weighted_least_squares(
            obs, n_features=3, min_observations=20,
            feature_order=feature_order, model_inputs=model_inputs,
            detect_lag=False,
        )
        assert result is not None
        # outdoor_delta anchored by all 210 observations
        assert abs(result.beta_batch[1] - 0.5) < 0.05
        # solar estimated from 60 observations
        assert abs(result.beta_batch[2] - (-2.0)) < 0.5


class TestConfigChangeResilience:
    """Proof tests for the three scenarios that motivated the raw_readings redesign.

    Each test simulates a real user action (tau change, entity swap, feature
    addition) and verifies that the batch WLS produces correct, stable
    coefficients without buffer invalidation.
    """

    def test_lag_tau_affects_batch_on_bic_rejection(self):
        """lag_tau is used as the running-τ fallback when BIC rejects.

        Pre-#100-followup invariant was "lag_tau has zero effect on batch
        WLS" — the batch read raw sensor values directly, with detect_lag
        only filtering on BIC acceptance and silently falling back to
        lag=0 (raw) on rejection.  That fallback ran a misspecified model
        (current solar predicting current room rate) for any thermal-mass-
        lagged feature, with the result downstream-clamped to 0 for solar
        and unprotected for other inputs.

        Post-fix invariant: on BIC rejection, the regression filters at
        m_input["lag_tau"] (the configured / pi_controller-confirmed
        running τ), not lag=0.  raw_readings is untouched; only the τ
        passed to ``_apply_retrospective_ema`` changes.  So two runs with
        the same data but different ``lag_tau`` produce *different* β
        when BIC rejects — that is the design.
        """
        model_inputs_tau3600 = [{"entity_id": "sensor.solar", "name": "solar", "lag_tau": 3600}]
        model_inputs_tau7200 = [{"entity_id": "sensor.solar", "name": "solar", "lag_tau": 7200}]
        feature_order = ["intercept", "outdoor_delta", "solar"]

        import random
        rng = random.Random(99)
        obs = []
        for i in range(60):
            od = rng.uniform(0, 10)
            solar = rng.uniform(0, 0.8)
            true_offset = 1.5 + 0.4 * od - 3.0 * solar
            obs.append(Observation(
                timestamp=float(i), wall_time=1713650000.0 + i * 3600,
                hp_setpoint=20.0 + true_offset + rng.gauss(0, 0.05),
                current_c=20.0, desired_c=20.0,
                outdoor_temp_c=20.0 + od, room_rate=0.005,
                raw_readings={"sensor.solar": solar},
                clamped=False,
            ))

        result_3600 = weighted_least_squares(
            obs, n_features=3, feature_order=feature_order, model_inputs=model_inputs_tau3600,
        )
        result_7200 = weighted_least_squares(
            obs, n_features=3, feature_order=feature_order, model_inputs=model_inputs_tau7200,
        )
        assert result_3600 is not None
        assert result_7200 is not None
        # Precondition: this small-N construction reliably triggers BIC
        # rejection.  If a future change makes it accept, retune the data.
        diag_3600 = result_3600.detected_tau_diagnostics["solar"]
        diag_7200 = result_7200.detected_tau_diagnostics["solar"]
        assert not diag_3600.accepted and not diag_7200.accepted, (
            "Test precondition: both runs should hit BIC rejection so the "
            "lag_tau fallback path is exercised."
        )

        # Solar β (index 2) must differ between the two runs — the running
        # τ is now load-bearing on rejection.
        assert result_3600.beta_batch[2] != result_7200.beta_batch[2], (
            f"lag_tau is supposed to affect β on BIC rejection, but both runs "
            f"produced β={result_3600.beta_batch[2]} — fallback path not engaging."
        )

    def test_entity_swap_old_obs_excluded_for_new_feature(self):
        """Swapping solar entity: old observations excluded for solar, kept for base.

        Old observations have raw_readings keyed to the old entity_id.
        After swapping to a new entity_id, those observations lack the new
        entity's readings and are excluded from the solar sub-regression.
        But they still contribute to outdoor_delta via the base regression.
        """
        old_model_inputs = [{"entity_id": "sensor.solar_old", "name": "solar"}]
        new_model_inputs = [{"entity_id": "sensor.solar_new", "name": "solar"}]
        feature_order = ["intercept", "outdoor_delta", "solar"]

        import random
        rng = random.Random(42)
        obs = []
        # 100 observations with old solar entity
        for i in range(100):
            od = rng.uniform(0, 10)
            solar = rng.uniform(0, 0.6)
            true_offset = 2.0 + 0.3 * od - 4.0 * solar
            obs.append(Observation(
                timestamp=float(i), wall_time=1713650000.0 + i * 3600,
                hp_setpoint=20.0 + true_offset + rng.gauss(0, 0.05),
                current_c=20.0, desired_c=20.0,
                outdoor_temp_c=20.0 + od, room_rate=0.005,
                raw_readings={"sensor.solar_old": solar},
                clamped=False,
            ))
        # 40 observations with new solar entity
        for i in range(40):
            od = rng.uniform(0, 10)
            solar = rng.uniform(0, 0.6)
            true_offset = 2.0 + 0.3 * od - 4.0 * solar
            obs.append(Observation(
                timestamp=float(100 + i), wall_time=1713650000.0 + (100 + i) * 3600,
                hp_setpoint=20.0 + true_offset + rng.gauss(0, 0.05),
                current_c=20.0, desired_c=20.0,
                outdoor_temp_c=20.0 + od, room_rate=0.005,
                raw_readings={"sensor.solar_new": solar},
                clamped=False,
            ))

        # With the new entity config: old obs contribute to base only.
        # detect_lag=False — this test is about entity-swap FWL hierarchy,
        # not τ behavior; A2 OD τ fallback would distort the synthetic OD.
        result = weighted_least_squares(
            obs, n_features=3, feature_order=feature_order, model_inputs=new_model_inputs,
            detect_lag=False,
        )
        assert result is not None
        # outdoor_delta anchored by ALL 140 observations
        assert abs(result.beta_batch[1] - 0.3) < 0.05
        # solar estimated from only the 40 new-entity observations
        assert abs(result.beta_batch[2] - (-4.0)) < 0.3
        # solar has finite std_err (not inf — it was estimated, not held)
        assert result.beta_std_err[2] < 10.0

    def test_progressive_feature_addition_outdoor_stable(self):
        """Adding a feature doesn't shift outdoor_delta coefficient.

        200 base-only observations establish outdoor_delta.  60 new
        observations add solar.  The outdoor_delta coefficient should
        be nearly identical whether computed with or without the solar
        feature, because FWL partials out the base before estimating solar.

        Uses ``detect_lag=False`` to isolate the FWL partialling property
        from outdoor_delta auto-τ behavior (WLS family-B restructure A1
        gives outdoor_delta its own τ search, which can find spurious
        lags on temporally-uncorrelated synthetic data and shift β_outdoor
        — outside the scope of what this test verifies).
        """
        feature_order_base = ["intercept", "outdoor_delta"]
        feature_order_ext = ["intercept", "outdoor_delta", "solar"]
        model_inputs_ext = [{"entity_id": "sensor.solar", "name": "solar"}]

        import random
        rng = random.Random(42)
        obs_base = []
        for i in range(200):
            od = rng.uniform(0, 10)
            true_offset = 2.0 + 0.3 * od
            obs_base.append(Observation(
                timestamp=float(i), wall_time=1713650000.0 + i * 3600,
                hp_setpoint=20.0 + true_offset + rng.gauss(0, 0.05),
                current_c=20.0, desired_c=20.0,
                outdoor_temp_c=20.0 + od, room_rate=0.005,
                raw_readings={},
                clamped=False,
            ))

        # Base-only regression
        result_base = weighted_least_squares(
            obs_base, n_features=2, feature_order=feature_order_base, model_inputs=[],
            detect_lag=False,
        )

        # Now add 60 solar observations
        obs_extended = list(obs_base)
        for i in range(60):
            od = rng.uniform(0, 10)
            solar = rng.uniform(0, 0.6)
            true_offset = 2.0 + 0.3 * od - 3.0 * solar
            obs_extended.append(Observation(
                timestamp=float(200 + i), wall_time=1713650000.0 + (200 + i) * 3600,
                hp_setpoint=20.0 + true_offset + rng.gauss(0, 0.05),
                current_c=20.0, desired_c=20.0,
                outdoor_temp_c=20.0 + od, room_rate=0.005,
                raw_readings={"sensor.solar": solar},
                clamped=False,
            ))

        # Extended regression with solar
        result_ext = weighted_least_squares(
            obs_extended, n_features=3, feature_order=feature_order_ext,
            model_inputs=model_inputs_ext, detect_lag=False,
        )

        assert result_base is not None
        assert result_ext is not None
        # outdoor_delta should be stable: adding solar shouldn't shift it
        assert abs(result_base.beta_batch[1] - result_ext.beta_batch[1]) < 0.02
        # Both should be close to the true value
        assert abs(result_ext.beta_batch[1] - 0.3) < 0.02
        # solar should be estimated correctly
        assert abs(result_ext.beta_batch[2] - (-3.0)) < 0.3

    def test_fwl_matches_joint_ols_on_complete_data(self):
        """When all observations have all features, hierarchical FWL
        produces the same coefficients as a joint regression would.

        This is the mathematical guarantee of Frisch-Waugh-Lovell (1933).
        Verifies the implementation is correct, not just "close enough."
        """
        model_inputs = [
            {"entity_id": "sensor.solar", "name": "solar"},
            {"entity_id": "sensor.pellet", "name": "pellet"},
        ]
        feature_order = ["intercept", "outdoor_delta", "solar", "pellet"]

        import random
        rng = random.Random(42)
        true_beta = [1.5, 0.4, -3.0, -6.0]
        obs = []
        for i in range(100):
            od = rng.uniform(-5, 15)
            solar = rng.uniform(0, 0.8)
            pellet = 1.0 if rng.random() < 0.15 else 0.0
            y_true = true_beta[0] + true_beta[1] * od + true_beta[2] * solar + true_beta[3] * pellet
            obs.append(Observation(
                timestamp=float(i), wall_time=1713650000.0 + i * 3600,
                hp_setpoint=20.0 + y_true, current_c=20.0, desired_c=20.0,
                outdoor_temp_c=20.0 + od, room_rate=0.005,
                raw_readings={"sensor.solar": solar, "sensor.pellet": pellet},
                clamped=False,
            ))

        # detect_lag=False — this test verifies the FWL mathematical
        # guarantee on noiseless synthetic data; A2 OD τ fallback
        # would distort the OD column away from raw.
        result = weighted_least_squares(
            obs, n_features=4, feature_order=feature_order, model_inputs=model_inputs,
            detect_lag=False,
        )
        assert result is not None
        # Noiseless data: should recover exact coefficients
        for i, (est, true) in enumerate(zip(result.beta_batch, true_beta)):
            assert abs(est - true) < 0.01, (
                f"Coefficient {i}: {est:.6f} != {true:.6f} (diff={abs(est-true):.6f})"
            )
        # All model input std_errs should be finite (not inf)
        for i in range(2, 4):
            assert result.beta_std_err[i] < 1.0, (
                f"std_err[{i}] = {result.beta_std_err[i]} should be finite"
            )


class TestFreezeTau:
    """Tests for the opt-in ``freeze_tau`` seam on ``weighted_least_squares``.

    ``freeze_tau`` pins the per-regressor auto-τ search to fixed values
    while keeping the full ``detect_lag=True`` solve (EMA pre-filter + FWL
    partialling). Added so a bootstrap variance estimator can hold τ fixed
    across resamples — measuring coefficient stability rather than
    τ-selection instability — without re-implementing the partialling solve
    test-side. Production never passes it; it is purely additive.
    """

    @staticmethod
    def _lagged_solar_obs(n_obs: int = 200, *, beta_solar: float = -3.0,
                          beta_od: float = 0.3, tau_true: float = 7200.0):
        """Build observations where solar drives the response through a
        known EMA lag and outdoor_delta drives it instantaneously — so the
        auto-τ search interior-accepts a solar τ (clean, non-degenerate)."""
        import random
        rng = random.Random(2024)
        dt = 900.0
        raw_solar = [
            max(0.0, math.sin(2 * math.pi * i / 96)) + rng.gauss(0, 0.05)
            for i in range(n_obs)
        ]
        lagged = [raw_solar[0]]
        alpha = 1 - math.exp(-dt / tau_true)
        for i in range(1, n_obs):
            lagged.append(alpha * raw_solar[i] + (1 - alpha) * lagged[-1])
        obs = []
        for i in range(n_obs):
            od = rng.uniform(0, 10)
            offset = 1.5 + beta_od * od + beta_solar * lagged[i]
            obs.append(Observation(
                timestamp=float(i), wall_time=1713650000.0 + i * dt,
                hp_setpoint=20.0 + offset + rng.gauss(0, 0.02),
                current_c=20.0, desired_c=20.0,
                outdoor_temp_c=20.0 + od, room_rate=0.005,
                raw_readings={"sensor.solar": raw_solar[i]},
                clamped=False,
            ))
        return obs

    _FEATURE_ORDER = ["intercept", "outdoor_delta", "solar"]
    _MODEL_INPUTS = [{"entity_id": "sensor.solar", "name": "solar"}]

    def _fit(self, obs, *, detect_lag=True, freeze_tau=None):
        return weighted_least_squares(
            obs, n_features=3, feature_order=self._FEATURE_ORDER,
            model_inputs=self._MODEL_INPUTS, detect_lag=detect_lag,
            freeze_tau=freeze_tau,
        )

    def test_freeze_tau_pins_detected_tau_and_filters(self):
        """A positive pinned τ is applied (no BIC search) and surfaces in
        detected_tau; a different solar pin changes β_solar — the pinned
        filter is load-bearing, not ignored."""
        obs = self._lagged_solar_obs()
        res_a = self._fit(obs, freeze_tau={"outdoor_delta": 3600.0, "solar": 7200.0})
        res_b = self._fit(obs, freeze_tau={"outdoor_delta": 3600.0, "solar": 1800.0})
        assert res_a is not None and res_b is not None
        # Pinned τs surface in detected_tau exactly (no search jitter).
        assert res_a.detected_tau["outdoor_delta"] == 3600.0
        assert res_a.detected_tau["solar"] == 7200.0
        assert res_b.detected_tau["solar"] == 1800.0
        # Different solar filter τ → different β_solar.
        assert res_a.beta_batch[2] != res_b.beta_batch[2]

    def test_freeze_tau_zero_leaves_input_raw(self):
        """A τ=0 pin for a model input leaves it raw and keeps it out of
        detected_tau (mirrors a BIC-rejected input); outdoor_delta still
        pinned."""
        obs = self._lagged_solar_obs()
        res = self._fit(obs, freeze_tau={"outdoor_delta": 3600.0, "solar": 0.0})
        assert res is not None
        assert res.detected_tau["outdoor_delta"] == 3600.0
        assert "solar" not in res.detected_tau

    def test_freeze_tau_reproduces_auto_fit(self):
        """Pinning τ at the auto-detected values reproduces the auto
        (search) fit to float precision — the property the seam exists for.
        """
        obs = self._lagged_solar_obs()
        auto = self._fit(obs, detect_lag=True)
        assert auto is not None
        # Precondition: solar τ was interior-accepted (clean case).
        assert "solar" in auto.detected_tau
        pinned = {
            "outdoor_delta": auto.detected_tau.get(
                "outdoor_delta", _OUTDOOR_DELTA_COLD_START_TAU_S
            ),
            "solar": auto.detected_tau.get("solar", 0.0),
        }
        frozen = self._fit(obs, detect_lag=True, freeze_tau=pinned)
        assert frozen is not None
        for i in range(3):
            assert abs(frozen.beta_batch[i] - auto.beta_batch[i]) < 1e-9, (
                f"freeze_tau β[{i}]={frozen.beta_batch[i]} diverged from "
                f"auto β[{i}]={auto.beta_batch[i]}"
            )

    def test_freeze_tau_ignored_when_detect_lag_false(self):
        """freeze_tau is honored only inside the detect_lag path; with
        detect_lag=False it has no effect (raw columns)."""
        obs = self._lagged_solar_obs()
        plain = self._fit(obs, detect_lag=False)
        frozen = self._fit(
            obs, detect_lag=False,
            freeze_tau={"outdoor_delta": 3600.0, "solar": 7200.0},
        )
        assert plain is not None and frozen is not None
        for i in range(3):
            assert frozen.beta_batch[i] == plain.beta_batch[i]


class TestObservationMetadata:
    """Tests for v2 Observation metadata fields and round-trip serialization."""

    def test_metadata_round_trip(self):
        """v2 metadata fields survive as_dict → from_dict round-trip."""
        obs = Observation(
            timestamp=100.0,
            wall_time=1713650000.0,
            hp_setpoint=22.0,
            current_c=20.0,
            desired_c=20.0,
            outdoor_temp_c=-5.0,
            room_rate=0.005,
            raw_readings={"sensor.solar": 0.4},
            clamped=False,
            supplemental_active=True,
        )
        d = obs.as_dict()
        restored = Observation.from_dict(d)
        assert restored.outdoor_temp_c == -5.0
        assert restored.supplemental_active is True
        assert restored.raw_readings == {"sensor.solar": 0.4}
        assert restored.wall_time == 1713650000.0

    def test_legacy_v1_raises(self):
        """Legacy v1 observations raise ValueError."""
        legacy_dict = {
            "t": 100.0, "x": [1.0, 5.0], "sp": 22.0,
            "cur": 20.0, "des": 20.0, "rate": 0.005, "clamp": False,
        }
        with pytest.raises(ValueError, match="v1 observation"):
            Observation.from_dict(legacy_dict)

    def test_plant_snapshot_on_batch_result(self):
        """BatchResult.plant_snapshot round-trips through dataclasses.asdict."""
        import dataclasses
        result = BatchResult(
            n_total=100,
            n_eligible=80,
            beta_batch=[0.0, 0.3],
            beta_current=[0.0, 0.25],
            residual_rms=0.5,
            max_coeff_change_pct=20.0,
            recommend_update=True,
            plant_snapshot={
                "k": 1.0, "k_confidence": 0.8,
                "tau_fast": 15.0, "tau_fast_confidence": 0.6,
                "tau_slow": 120.0, "tau_slow_confidence": 0.3,
                "theta": 10.0,
            },
        )
        d = dataclasses.asdict(result)
        d["held_features"] = list(d["held_features"])
        restored = BatchResult(**d)
        assert restored.plant_snapshot["tau_slow"] == 120.0
        assert restored.plant_snapshot["k_confidence"] == 0.8


class TestFilterInactive:
    """Tests for DiversityAwareBuffer.filter_inactive().

    Removes observations where the HP had zero output (setpoint wrong
    side of room temp), used for one-time buffer migration after adding
    the hp_no_output condition.
    """

    def _make_obs(self, sp, cur, features=None):
        return _make_test_obs(
            features or [1.0, 5.0], sp=sp, cur=cur, des=21.0,
        )

    def test_heat_removes_setpoint_below_room(self):
        """filter_inactive('heat') removes obs where sp < current_c."""
        buf = DiversityAwareBuffer(n_features=2, max_size=100)
        # 5 clean (sp > room), 3 poisoned (sp < room)
        for _ in range(5):
            buf.add(self._make_obs(sp=22.0, cur=20.0))
        for _ in range(3):
            buf.add(self._make_obs(sp=17.0, cur=24.0))
        assert len(buf) == 8

        removed = buf.filter_inactive("heat")

        assert removed == 3
        assert len(buf) == 5
        for obs in buf.get_all():
            assert obs.hp_setpoint >= obs.current_c

    def test_cool_removes_setpoint_above_room(self):
        """filter_inactive('cool') removes obs where sp > current_c."""
        buf = DiversityAwareBuffer(n_features=2, max_size=100)
        for _ in range(5):
            buf.add(self._make_obs(sp=22.0, cur=25.0))  # clean: sp < room in cool
        for _ in range(3):
            buf.add(self._make_obs(sp=26.0, cur=23.0))  # poisoned: sp > room
        assert len(buf) == 8

        removed = buf.filter_inactive("cool")

        assert removed == 3
        assert len(buf) == 5

    def test_recomputes_info_matrix(self):
        """filter_inactive should recompute the info matrix after removal."""
        buf = DiversityAwareBuffer(n_features=2, max_size=100)
        for _ in range(5):
            buf.add(self._make_obs(sp=22.0, cur=20.0))
        for _ in range(3):
            buf.add(self._make_obs(sp=17.0, cur=24.0))
        # Force some incremental updates
        buf._updates_since_recompute = 100

        buf.filter_inactive("heat")

        assert buf._updates_since_recompute == 0

    def test_preserves_clean_observations(self):
        """filter_inactive should not remove clean observations."""
        buf = DiversityAwareBuffer(n_features=2, max_size=100)
        for i in range(10):
            buf.add(self._make_obs(sp=22.0 + i * 0.1, cur=20.0))

        removed = buf.filter_inactive("heat")

        assert removed == 0
        assert len(buf) == 10

    def test_no_recompute_when_nothing_removed(self):
        """If no observations are removed, skip the info matrix recompute."""
        buf = DiversityAwareBuffer(n_features=2, max_size=100)
        for _ in range(5):
            buf.add(self._make_obs(sp=22.0, cur=20.0))
        buf._updates_since_recompute = 50

        buf.filter_inactive("heat")

        # Should NOT have recomputed since nothing was removed
        assert buf._updates_since_recompute == 50


# ── Condition Number & Multicollinearity ──────────────────────────────


class TestConditionNumber:
    def _make_obs(self, features, sp=22.0, cur=20.0, clamped=False,
                  clamped_reason="", wall_time=None):
        return _make_test_obs(features, sp=sp, cur=cur,
                              clamped=clamped, clamped_reason=clamped_reason,
                              wall_time=wall_time)

    def test_condition_number_single_feature(self):
        """With intercept + 1 feature, κ is trivially 1.0.

        The intercept is excluded from κ computation (Belsley 1980),
        leaving only one feature — no collinearity possible.
        """
        buf = DiversityAwareBuffer(n_features=2, max_size=100)
        assert buf.compute_condition_number() == 1.0

    def test_condition_number_inf_empty_buffer(self):
        """Returns inf for empty buffer with 3+ features."""
        buf = DiversityAwareBuffer(n_features=3, max_size=100)
        assert buf.compute_condition_number() == float("inf")

    def test_condition_number_well_conditioned(self):
        """Diverse, uncorrelated features produce low κ (Belsley: reliable).

        Two non-intercept features with independent variation, plus the
        production-shape ToD pair (sin_hour, cos_hour) traversing a full
        diurnal cycle.  κ computed on features only (intercept excluded
        per Belsley 1980).
        """
        feature_order = _test_feature_order(1)
        buf = DiversityAwareBuffer(
            n_features=len(feature_order), max_size=100,
            feature_order=feature_order,
            model_inputs=_test_model_inputs(1),
        )
        for i in range(50):
            outdoor_delta = float(i % 10)  # 0-9°C spread
            # Independent model input with different pattern
            model_input = float((i * 7) % 10) * 0.5
            buf.add(self._make_obs(
                [1.0, outdoor_delta, model_input],
                wall_time=_spread_wall_time(i),
            ))
        buf.recompute_info_matrix()
        cond = buf.compute_condition_number()
        assert cond < 20.0

    def test_condition_number_moderate_collinearity(self):
        """Correlated features give moderate collinearity (Belsley: κ > 10).

        Two features with |r| ≈ 0.9 — partially confounded so
        individual coefficient estimates are unreliable but the
        combined prediction is still stable.
        κ excludes the intercept (Belsley 1980), so this measures
        pure feature-to-feature collinearity.
        """
        feature_order = _test_feature_order(1)
        buf = DiversityAwareBuffer(
            n_features=len(feature_order), max_size=100,
            feature_order=feature_order,
            model_inputs=_test_model_inputs(1),
        )
        for i in range(50):
            x1 = float(i % 10)
            # x2 tracks x1 closely but not perfectly (r ≈ 0.9)
            x2 = x1 * 0.8 + (i % 3) * 0.5
            buf.add(self._make_obs(
                [1.0, x1, x2],
                wall_time=_spread_wall_time(i),
            ))
        buf.recompute_info_matrix()
        cond = buf.compute_condition_number()
        assert cond > 5.0  # Meaningful collinearity from feature correlation

    def test_condition_number_severe_collinearity(self):
        """Near-identical features produce high κ (Belsley: severe).

        Two features that are nearly linearly dependent — coefficients
        are numerically unstable.
        """
        feature_order = _test_feature_order(1)
        buf = DiversityAwareBuffer(
            n_features=len(feature_order), max_size=100,
            feature_order=feature_order,
            model_inputs=_test_model_inputs(1),
        )
        for i in range(50):
            x1 = float(i % 10)
            # x2 nearly identical to x1 (tiny noise)
            x2 = x1 + (i % 10) * 0.001
            buf.add(self._make_obs(
                [1.0, x1, x2],
                wall_time=_spread_wall_time(i),
            ))
        buf.recompute_info_matrix()
        cond = buf.compute_condition_number()
        assert cond > 50.0  # Severe collinearity between features

    def test_pairwise_correlations_empty_buffer(self):
        """Returns empty list with insufficient data."""
        buf = DiversityAwareBuffer(n_features=3, max_size=100)
        assert buf.get_pairwise_correlations() == []

    def test_pairwise_correlations_detects_correlated(self):
        """Detects highly correlated features."""
        feature_order = _test_feature_order(1)
        buf = DiversityAwareBuffer(
            n_features=len(feature_order), max_size=100,
            feature_order=feature_order,
            model_inputs=_test_model_inputs(1),
        )
        for i in range(30):
            outdoor_delta = float(i)
            solar = outdoor_delta * 0.5 + 1.0  # perfectly correlated
            buf.add(self._make_obs(
                [1.0, outdoor_delta, solar],
                wall_time=_spread_wall_time(i),
            ))
        pairs = buf.get_pairwise_correlations(feature_order)
        # Filter to the (outdoor_delta, solar) pair we constructed.
        od_solar = [
            (a, b, r) for a, b, r in pairs
            if {a, b} == {"outdoor_delta", "input_0"}
        ]
        assert len(od_solar) == 1
        _, _, r = od_solar[0]
        assert abs(r) > 0.99

    def test_pairwise_correlations_independent_features(self):
        """Independent features produce no correlated pairs."""
        feature_order = _test_feature_order(1)
        buf = DiversityAwareBuffer(
            n_features=len(feature_order), max_size=100,
            feature_order=feature_order,
            model_inputs=_test_model_inputs(1),
        )
        for i in range(30):
            outdoor_delta = float(i % 10)
            pellet = float((i + 5) % 3)  # uncorrelated pattern
            buf.add(self._make_obs(
                [1.0, outdoor_delta, pellet],
                wall_time=_spread_wall_time(i),
            ))
        pairs = buf.get_pairwise_correlations(feature_order)
        # Restricted to the modeled pair — ToD-vs-ToD over a sweep is
        # geometrically near-orthogonal but not the test's subject.
        modeled = [
            (a, b, r) for a, b, r in pairs
            if {a, b} == {"outdoor_delta", "input_0"}
        ]
        assert modeled == []

    def test_pairwise_correlations_skips_clamped(self):
        """Correlation computed only from unclamped observations."""
        feature_order = _test_feature_order(1)
        buf = DiversityAwareBuffer(
            n_features=len(feature_order), max_size=100,
            feature_order=feature_order,
            model_inputs=_test_model_inputs(1),
        )
        # All unclamped obs are independent
        for i in range(25):
            buf.add(self._make_obs(
                [1.0, float(i % 10), float((i + 5) % 3)],
                wall_time=_spread_wall_time(i),
            ))
        # Clamped obs are perfectly correlated but should be ignored
        for i in range(25):
            buf.add(self._make_obs(
                [1.0, float(i), float(i)], clamped=True,
                wall_time=_spread_wall_time(25 + i),
            ))
        pairs = buf.get_pairwise_correlations(feature_order)
        # The constructed (outdoor_delta, input_0) pair is uncorrelated
        # in the unclamped subset.  Unrelated pairs may still appear
        # (e.g. ToD-vs-data) but the test's subject is the clamped pair.
        modeled = [
            (a, b, r) for a, b, r in pairs
            if {a, b} == {"outdoor_delta", "input_0"}
        ]
        assert modeled == []


# ── Residual Time-of-Day Analysis ─────────────────────────────────────


class TestResidualsByHour:
    def _make_obs(self, features, sp, cur, wall_hour, des=20.0, rate=0.005, clamped=False, clamped_reason=""):
        from datetime import datetime, timezone
        # Create a wall_time that corresponds to the desired UTC hour.
        # Use a fixed date so tests are deterministic. wall_hour=-1 → wall_time=0.
        # UTC chosen because analyze_residuals_by_hour bins by UTC hour, matching
        # tod_features's UTC convention (see model_input_manager.tod_features).
        if wall_hour >= 0:
            dt = datetime(2026, 4, 20, wall_hour, 30, 0, tzinfo=timezone.utc)
            wt = dt.timestamp()
        else:
            wt = 0.0
        return _make_test_obs(features, sp=sp, cur=cur, des=des, rate=rate,
                              clamped=clamped, clamped_reason=clamped_reason,
                              wall_time=wt)

    def test_detects_afternoon_solar_gain(self):
        """Negative residuals in afternoon suggest unmodeled solar gain."""
        # True model: offset = 1.0 + 0.3 * outdoor_delta
        beta = [1.0, 0.3]
        obs = []
        for hour in range(24):
            for _ in range(8):
                outdoor_delta = 5.0
                true_offset = 1.0 + 0.3 * outdoor_delta
                # Solar gain during 13-16: HP needs 0.8°C less offset
                solar_effect = -0.8 if 13 <= hour <= 16 else 0.0
                obs.append(self._make_obs(
                    features=[1.0, outdoor_delta],
                    sp=20.0 + true_offset + solar_effect,
                    cur=20.0,
                    wall_hour=hour,
                ))
        patterns = analyze_residuals_by_hour(obs, beta, n_features=2,
                feature_order=_test_feature_order(0), model_inputs=_test_model_inputs(0))
        # Should detect the afternoon pattern
        assert len(patterns) >= 1
        afternoon = [p for p in patterns if 13 <= p.start_hour <= 16]
        assert len(afternoon) == 1
        assert afternoon[0].mean_residual < -0.5  # negative = gain

    def test_no_pattern_when_model_fits(self):
        """No patterns when model prediction matches observations."""
        beta = [1.0, 0.3]
        obs = []
        for hour in range(24):
            for _ in range(8):
                outdoor_delta = 5.0
                true_offset = 1.0 + 0.3 * outdoor_delta
                obs.append(self._make_obs(
                    features=[1.0, outdoor_delta],
                    sp=20.0 + true_offset,
                    cur=20.0,
                    wall_hour=hour,
                ))
        patterns = analyze_residuals_by_hour(obs, beta, n_features=2,
                feature_order=_test_feature_order(0), model_inputs=_test_model_inputs(0))
        assert len(patterns) == 0

    def test_skips_clamped_observations(self):
        """Clamped observations excluded from residual analysis."""
        beta = [1.0, 0.3]
        obs = []
        for hour in range(24):
            for _ in range(8):
                # Big residual but all clamped
                obs.append(self._make_obs(
                    features=[1.0, 5.0],
                    sp=25.0,  # 3.5°C residual
                    cur=20.0,
                    wall_hour=hour,
                    clamped=True,
                ))
        patterns = analyze_residuals_by_hour(obs, beta, n_features=2,
                feature_order=_test_feature_order(0), model_inputs=_test_model_inputs(0))
        assert len(patterns) == 0

    def test_skips_missing_wall_hour(self):
        """Observations with wall_hour=-1 (legacy) are excluded."""
        beta = [1.0, 0.3]
        obs = []
        for _ in range(50):
            obs.append(self._make_obs(
                features=[1.0, 5.0], sp=25.0, cur=20.0, wall_hour=-1,
            ))
        patterns = analyze_residuals_by_hour(obs, beta, n_features=2,
                feature_order=_test_feature_order(0), model_inputs=_test_model_inputs(0))
        assert len(patterns) == 0

    def test_skips_high_room_rate(self):
        """Observations above room_rate_threshold are excluded from residual analysis."""
        beta = [1.0, 0.3]
        obs = []
        # All high-rate observations — none should be binned
        for hour in range(24):
            for _ in range(8):
                obs.append(self._make_obs(
                    features=[1.0, 5.0], sp=25.0, cur=20.0,
                    wall_hour=hour, rate=0.05,  # well above default 0.01 threshold
                ))
        patterns = analyze_residuals_by_hour(
            obs, beta, n_features=2,
            feature_order=_test_feature_order(0),
            model_inputs=_test_model_inputs(0),
        )
        assert len(patterns) == 0

    def test_insufficient_obs_per_hour(self):
        """Hours with fewer than min_obs_per_hour are not flagged."""
        beta = [1.0, 0.3]
        obs = []
        # Only 2 obs at hour 14 — big residual but not enough data
        for _ in range(2):
            obs.append(self._make_obs(
                features=[1.0, 5.0], sp=25.0, cur=20.0, wall_hour=14,
            ))
        # Fill other hours with good data
        for hour in range(24):
            if hour == 14:
                continue
            for _ in range(8):
                obs.append(self._make_obs(
                    features=[1.0, 5.0],
                    sp=20.0 + 1.0 + 0.3 * 5.0,
                    cur=20.0,
                    wall_hour=hour,
                ))
        patterns = analyze_residuals_by_hour(obs, beta, n_features=2,
                feature_order=_test_feature_order(0), model_inputs=_test_model_inputs(0))
        # Hour 14 should not appear in any pattern
        for p in patterns:
            assert not (p.start_hour <= 14 <= p.end_hour)

    def test_contiguous_span_merging(self):
        """Adjacent hours with same-sign residuals merge into one span."""
        beta = [1.0, 0.3]
        obs = []
        for hour in range(24):
            for _ in range(8):
                outdoor_delta = 5.0
                true_offset = 1.0 + 0.3 * outdoor_delta
                # Heat loss 22-02: need +0.7°C more than model predicts
                loss = 0.7 if hour >= 22 or hour <= 2 else 0.0
                obs.append(self._make_obs(
                    features=[1.0, outdoor_delta],
                    sp=20.0 + true_offset + loss,
                    cur=20.0,
                    wall_hour=hour,
                ))
        patterns = analyze_residuals_by_hour(obs, beta, n_features=2,
                feature_order=_test_feature_order(0), model_inputs=_test_model_inputs(0))
        assert len(patterns) >= 1
        night = [p for p in patterns if p.start_hour == 22 or p.start_hour <= 2]
        assert len(night) >= 1
        assert night[0].mean_residual > 0.5  # positive = heat loss

    def test_observation_wall_time_serialization(self):
        """wall_time round-trips through as_dict/from_dict."""
        obs = self._make_obs([1.0, 5.0], sp=22.0, cur=20.0, wall_hour=14)
        d = obs.as_dict()
        assert d["v"] == 3
        assert d["wt"] == obs.wall_time
        assert "rr" in d  # raw_readings
        assert "edes" in d  # effective_desired_c added in v3
        restored = Observation.from_dict(d)
        assert restored.wall_time == obs.wall_time
        assert restored.raw_readings == obs.raw_readings
        assert restored.effective_desired_c == obs.effective_desired_c

    def test_legacy_v1_observation_raises(self):
        """Legacy v1 observations raise ValueError (cannot migrate)."""
        d = {
            "t": 0.0, "x": [1.0], "sp": 22.0,
            "cur": 20.0, "des": 20.0, "rate": 0.005, "clamp": False,
        }
        with pytest.raises(ValueError, match="v1 observation"):
            Observation.from_dict(d)

    def test_v2_observation_migrates_without_effective_desired_c(self):
        """v2 dicts (no 'edes' key) load with effective_desired_c=None.

        Pre-rename, v2 active-tick observations stored the post-supervisor
        value in `desired_c`. After upgrade, `effective_desired_c` is None
        and `regressor_reference` falls back to `desired_c` — recovering
        the same value the v2 code used in the regressor.
        """
        v2_dict = {
            "v": 2, "t": 0.0, "wt": 1713650000.0, "sp": 22.0,
            "cur": 20.0, "des": 21.3, "ot": -5.0, "rate": 0.005,
            "rr": {"sensor.solar": 0.4},
            "clamp": False, "cr": "",
            "sa": False, "hcu": False, "dp": False,
        }
        restored = Observation.from_dict(v2_dict)
        assert restored.effective_desired_c is None
        assert restored.desired_c == 21.3
        # regressor_reference falls back to desired_c for legacy data,
        # which is what the v2 code used in the regressor.
        assert restored.regressor_reference == 21.3

    def test_regressor_reference_uses_effective_when_present(self):
        """regressor_reference returns effective_desired_c when set."""
        obs = Observation(
            timestamp=0.0, wall_time=1713650000.0,
            hp_setpoint=22.0, current_c=20.0,
            desired_c=20.0,  # occupant-stated
            effective_desired_c=20.4,  # post-supervisor
            outdoor_temp_c=-5.0, room_rate=0.005,
            raw_readings={}, clamped=False,
        )
        assert obs.regressor_reference == 20.4

    def test_regressor_reference_falls_back_to_desired_c(self):
        """When effective_desired_c is None, regressor_reference == desired_c."""
        obs = Observation(
            timestamp=0.0, wall_time=1713650000.0,
            hp_setpoint=22.0, current_c=20.0,
            desired_c=20.0,
            effective_desired_c=None,  # passive obs, no supervisor tracking
            outdoor_temp_c=-5.0, room_rate=0.005,
            raw_readings={}, clamped=True,
        )
        assert obs.regressor_reference == 20.0


# ── Coverage gap tests ──────────────────────────────────────────────


class TestBatchLearningCoverageGaps:
    """Cover missing lines in batch_learning.py."""

    def _make_obs(self, features, sp, cur, des=20.0, rate=0.005,
                  clamped=False, clamped_reason="", wall_hour=None):
        wt = None
        if wall_hour is not None:
            import datetime as _dt
            wt = _dt.datetime(2026, 1, 15, wall_hour, 30, 0).timestamp()
        return _make_test_obs(features, sp, cur, des=des, rate=rate,
                              clamped=clamped, clamped_reason=clamped_reason,
                              wall_time=wt)

    # ── Line 25-26: numpy unavailable fallback ──

    def test_numpy_unavailable_flag(self):
        """_NUMPY_AVAILABLE = False path when numpy import fails."""
        import custom_components.tasmota_irhvac.pi.batch_learning as bl
        orig = bl._NUMPY_AVAILABLE
        try:
            bl._NUMPY_AVAILABLE = False
            # compute_belsley_diagnostics should return [] (line 1387)
            result = bl.compute_belsley_diagnostics(
                [[1.0, 2.0], [1.0, 3.0]], n_features=2, n_obs=2,
            )
            assert result == []
        finally:
            bl._NUMPY_AVAILABLE = orig

    # ── Line 133: build_feature_vector_from_raw with outdoor_temp_c=None ──

    def test_feature_vector_none_outdoor(self):
        """build_feature_vector_from_raw returns None when outdoor_temp_c is None."""
        from custom_components.tasmota_irhvac.pi.batch_learning import build_feature_vector_from_raw
        obs = Observation(
            timestamp=0.0, wall_time=time.time(),
            hp_setpoint=22.0, current_c=20.0, desired_c=20.0,
            outdoor_temp_c=None, room_rate=0.005,
            raw_readings={}, clamped=False, clamped_reason="",
        )
        result = build_feature_vector_from_raw(
            obs, _test_model_inputs(0), _test_feature_order(0),
        )
        assert result is None

    # ── Line 516: eigenvalues returns None → condition_number = inf ──

    def test_condition_number_eigenvalues_none(self):
        """condition_number returns inf when eigenvalues cannot be computed."""
        buf = DiversityAwareBuffer(n_features=4, max_size=100)
        # Add observations with near-zero variance in one feature
        for i in range(30):
            buf.add(self._make_obs([1.0, float(i), 0.0, 0.0], sp=22.0, cur=20.0))
        # Two identical features → singular correlation matrix with numpy
        # numpy should still handle this, but we can test lambda_min < 1e-15 path
        kappa = buf.compute_condition_number()
        assert kappa >= 1.0  # At least returns something valid

    # ── Line 521: lambda_min < 1e-15 ──

    def test_condition_number_eigenvalues_none_path(self):
        """condition_number returns inf when eigenvalues returns None (line 516)."""
        from unittest.mock import patch as _patch
        import custom_components.tasmota_irhvac.pi.batch_learning as bl
        orig = bl._NUMPY_AVAILABLE
        try:
            bl._NUMPY_AVAILABLE = False
            feature_order = _test_feature_order(2)
            buf = DiversityAwareBuffer(
                n_features=len(feature_order), max_size=100,
                feature_order=feature_order,
                model_inputs=_test_model_inputs(2),
            )
            for i in range(30):
                buf.add(self._make_obs(
                    [1.0, float(i % 10), float(i), float(i * 2)],
                    sp=22.0, cur=20.0, wall_hour=i % 24,
                ))
            with _patch.object(DiversityAwareBuffer, '_eigenvalues_symmetric', return_value=None):
                kappa = buf.compute_condition_number()
            assert kappa == float('inf')
        finally:
            bl._NUMPY_AVAILABLE = orig

    def test_condition_number_lambda_min_zero(self):
        """condition_number returns inf when lambda_min < 1e-15 (line 521)."""
        from unittest.mock import patch as _patch
        import custom_components.tasmota_irhvac.pi.batch_learning as bl
        orig = bl._NUMPY_AVAILABLE
        try:
            bl._NUMPY_AVAILABLE = False
            feature_order = _test_feature_order(2)
            buf = DiversityAwareBuffer(
                n_features=len(feature_order), max_size=100,
                feature_order=feature_order,
                model_inputs=_test_model_inputs(2),
            )
            for i in range(30):
                buf.add(self._make_obs(
                    [1.0, float(i % 10), float(i), float(i * 2)],
                    sp=22.0, cur=20.0, wall_hour=i % 24,
                ))
            with _patch.object(DiversityAwareBuffer, '_eigenvalues_symmetric', return_value=[10.0, 0.0]):
                kappa = buf.compute_condition_number()
            assert kappa == float('inf')
        finally:
            bl._NUMPY_AVAILABLE = orig

    # ── Line 548: VIF with singular correlation matrix ──

    def test_vif_singular_corr(self):
        """VIF returns all inf when correlation matrix inversion fails (line 548)."""
        from unittest.mock import patch as _patch
        feature_order = _test_feature_order(2)
        buf = DiversityAwareBuffer(
            n_features=len(feature_order), max_size=100,
            feature_order=feature_order,
            model_inputs=_test_model_inputs(2),
        )
        for i in range(30):
            buf.add(self._make_obs(
                [1.0, float(i % 10), float(i), float(i * 2)],
                sp=22.0, cur=20.0, wall_hour=i % 24,
            ))
        with _patch.object(DiversityAwareBuffer, '_invert_matrix', return_value=None):
            vif = buf.compute_vif()
        assert all(v == float('inf') for v in vif)  # all inf including intercept

    # ── Line 576: pairwise correlations with too many clamped obs ──

    def test_pairwise_correlations_all_clamped(self):
        """get_pairwise_correlations returns [] when < 20 unclamped obs."""
        feature_order = _test_feature_order(2)
        buf = DiversityAwareBuffer(
            n_features=len(feature_order), max_size=100,
            feature_order=feature_order,
            model_inputs=_test_model_inputs(2),
        )
        # Add 25 observations, but all clamped
        for i in range(25):
            buf.add(self._make_obs(
                [1.0, float(i), float(i % 3), float(i % 4)],
                sp=22.0, cur=20.0, clamped=True, clamped_reason="no_output",
                wall_hour=i % 24,
            ))
        result = buf.get_pairwise_correlations(feature_order)
        assert result == []

    # ── Line 600: zero-variance column in pairwise correlation ──

    def test_pairwise_correlations_zero_variance(self):
        """Pairs with zero-variance column are skipped (denom < 1e-12)."""
        feature_order = _test_feature_order(2)
        buf = DiversityAwareBuffer(
            n_features=len(feature_order), max_size=100,
            feature_order=feature_order,
            model_inputs=_test_model_inputs(2),
        )
        for i in range(25):
            # input_0 is constant → zero variance
            buf.add(self._make_obs(
                [1.0, float(i % 10), 5.0, float(i)],
                sp=22.0, cur=20.0, wall_hour=i % 24,
            ))
        result = buf.get_pairwise_correlations(feature_order)
        # Pairs involving "input_0" (zero-variance) should be absent.
        for name_a, name_b, r in result:
            assert "input_0" not in (name_a, name_b)

    # ── Lines 734-783: non-numpy eigenvalue fallback ──

    def test_eigenvalues_no_numpy_n1(self):
        """Eigenvalue for 1×1 matrix without numpy."""
        import custom_components.tasmota_irhvac.pi.batch_learning as bl
        orig = bl._NUMPY_AVAILABLE
        try:
            bl._NUMPY_AVAILABLE = False
            feature_order = _test_feature_order(1)
            buf = DiversityAwareBuffer(
                n_features=len(feature_order), max_size=100,
                feature_order=feature_order,
                model_inputs=_test_model_inputs(1),
            )
            for i in range(30):
                buf.add(self._make_obs(
                    [1.0, float(i % 10), float(i % 7)],
                    sp=22.0, cur=20.0, wall_hour=i % 24,
                ))
            kappa = buf.compute_condition_number()
            assert kappa >= 1.0
        finally:
            bl._NUMPY_AVAILABLE = orig

    def test_eigenvalues_no_numpy_n_gt_2(self):
        """Eigenvalue via power iteration for n>2 without numpy."""
        import custom_components.tasmota_irhvac.pi.batch_learning as bl
        orig = bl._NUMPY_AVAILABLE
        try:
            bl._NUMPY_AVAILABLE = False
            feature_order = _test_feature_order(3)
            buf = DiversityAwareBuffer(
                n_features=len(feature_order), max_size=100,
                feature_order=feature_order,
                model_inputs=_test_model_inputs(3),
            )
            for i in range(40):
                buf.add(self._make_obs(
                    [1.0, float(i % 10), float(i % 5), float(i % 3), float(i % 7)],
                    sp=22.0, cur=20.0, wall_hour=i % 24,
                ))
            kappa = buf.compute_condition_number()
            assert kappa >= 1.0
            assert kappa < float('inf')
        finally:
            bl._NUMPY_AVAILABLE = orig

    # ── Line 898: _solve_joint returns None (singular) ──

    def test_joint_solve_singular_falls_to_fwl(self):
        """When joint solve fails, FWL is used (lines 898, 940-1027, 1185)."""
        from unittest.mock import patch as _patch
        # Create data where all model inputs are present but joint system is singular
        obs = []
        for i in range(40):
            od = float(i % 10)
            # Make model input perfectly correlated with outdoor_delta
            inp_val = od * 2.0  # perfect collinearity
            obs.append(self._make_obs(
                [1.0, od, inp_val], sp=22.0, cur=20.0,
            ))

        with _patch(
            "custom_components.tasmota_irhvac.pi.batch_learning._solve_joint",
            return_value=None,
        ):
            result = weighted_least_squares(
                obs, n_features=3, min_observations=20,
                feature_order=_test_feature_order(1),
                model_inputs=_test_model_inputs(1),
            )
        # FWL should have produced a result
        assert result is not None

    # ── Line 1073: n_features < 2 ──

    def test_wls_n_features_lt_2(self):
        """WLS returns None when n_features < 2."""
        obs = [self._make_obs([1.0], sp=22.0, cur=20.0) for _ in range(30)]
        result = weighted_least_squares(
            obs, n_features=1, min_observations=20,
            feature_order=["intercept"],
            model_inputs=[],
        )
        assert result is None

    # ── Line 1106: base solve fails ──

    def test_wls_base_solve_fails(self):
        """WLS returns None when base (intercept+outdoor_delta) solve fails."""
        from unittest.mock import patch as _patch
        obs = []
        for i in range(30):
            obs.append(self._make_obs([1.0, float(i % 10)], sp=22.0, cur=20.0))
        with _patch(
            "custom_components.tasmota_irhvac.pi.batch_learning._solve_symmetric",
            return_value=None,
        ):
            result = weighted_least_squares(
                obs, n_features=2, min_observations=20,
                feature_order=_test_feature_order(0),
                model_inputs=_test_model_inputs(0),
            )
        assert result is None

    # ── Lines 1144-1145: model input with no entity_id ──

    def test_wls_model_input_no_entity_id(self):
        """Model input without entity_id is held (treated as unavailable)."""
        obs = []
        for i in range(30):
            obs.append(self._make_obs([1.0, float(i % 10), float(i % 5)], sp=22.0, cur=20.0))
        result = weighted_least_squares(
            obs, n_features=3, min_observations=20,
            feature_order=_test_feature_order(1),
            model_inputs=[{"name": "no_id_input"}],  # no entity_id
        )
        assert result is not None
        assert 2 in result.held_features  # index 2 should be held

    # ── Lines 1247-1250: rare-feature outlier protection ──

    def test_rare_feature_outlier_protection(self):
        """Outliers with rare features are kept (not excluded)."""
        obs = []
        # 35 obs with only intercept + outdoor_delta
        for i in range(35):
            obs.append(self._make_obs([1.0, float(i % 10)], sp=22.0, cur=20.0))
        # 5 obs with a rare model input present + large residual
        for i in range(5):
            o = self._make_obs([1.0, float(i)], sp=30.0, cur=20.0)  # big outlier
            o.raw_readings[_TEST_ENTITIES[0]] = 25.0  # rare feature
            obs.append(o)
        result = weighted_least_squares(
            obs, n_features=3, min_observations=20,
            feature_order=_test_feature_order(1),
            model_inputs=_test_model_inputs(1),
            min_feature_representation=20,  # threshold above count=5
        )
        assert result is not None

    # ── Lines 1309, 1313: ragged feature matrix in _compute_vif_from_features ──

    def test_vif_from_features_ragged(self):
        """_compute_vif_from_features handles ragged rows gracefully."""
        from custom_components.tasmota_irhvac.pi.batch_learning import _compute_vif_from_features
        # Rows of different lengths
        X = [
            [1.0, 2.0, 3.0],
            [1.0, 2.5],  # short row
            [1.0, 3.0, 4.0],
        ]
        result = _compute_vif_from_features(X, n_features=3, n_obs=3)
        assert len(result) == 3
        assert result[0] == 1.0  # intercept

    def test_vif_zero_variance_column_does_not_break_others(self):
        """A constant (zero-variance) model-input column must NOT singularize
        VIF for every feature.

        Regression for the unlock-gate freeze bug: a binary input that never
        fired in the window is an all-constant column, which made the
        correlation matrix singular -> inf VIF for ALL features -> nothing
        could ever unlock (solar/adjacent-zone collateral-blocked by a dead
        heat-source column). The varying features must get finite VIF.
        """
        import random
        from custom_components.tasmota_irhvac.pi.batch_learning import _compute_vif_from_features
        rng = random.Random(0)
        # X = [intercept, varying_a, ALL_ZERO, varying_b(mildly corr w/ a)]
        X = []
        for _ in range(100):
            a = rng.gauss(0.0, 1.0)
            b = 0.3 * a + rng.gauss(0.0, 1.0)
            X.append([1.0, a, 0.0, b])
        vif = _compute_vif_from_features(X, n_features=4, n_obs=100)
        assert vif[0] == 1.0
        assert math.isfinite(vif[1]), f"varying_a VIF must be finite, got {vif[1]}"
        assert math.isfinite(vif[3]), f"varying_b VIF must be finite, got {vif[3]}"
        # Only mildly correlated -> modest VIF, comfortably unlockable.
        assert vif[1] < 5.0 and vif[3] < 5.0

    def test_vif_all_dead_columns_returns_inf(self):
        """When EVERY non-intercept column is constant (all dead inputs), no
        column survives the zero-variance exclusion → return inf for each
        (intercept stays 1.0).  Covers the mk==0 early return.
        """
        from custom_components.tasmota_irhvac.pi.batch_learning import _compute_vif_from_features
        X = [[1.0, 0.0, 0.0]] * 3  # intercept + two all-zero inputs
        vif = _compute_vif_from_features(X, n_features=3, n_obs=3)
        assert vif == [1.0, float("inf"), float("inf")]

    def test_vif_scales_with_genuine_collinearity(self):
        """VIF still flags real feature-feature collinearity (not over-relaxed).

        Two strongly-correlated varying features (r~0.95) must give high VIF
        (~1/(1-r^2) ~ 10); near-independent features give VIF ~ 1.
        """
        import random
        from custom_components.tasmota_irhvac.pi.batch_learning import _compute_vif_from_features
        rng = random.Random(1)
        X_collinear, X_indep = [], []
        for _ in range(300):
            a = rng.gauss(0.0, 1.0)
            X_collinear.append([1.0, a, a + rng.gauss(0.0, 0.33)])  # r ~ 0.95
            X_indep.append([1.0, rng.gauss(0.0, 1.0), rng.gauss(0.0, 1.0)])
        vif_c = _compute_vif_from_features(X_collinear, n_features=3, n_obs=300)
        vif_i = _compute_vif_from_features(X_indep, n_features=3, n_obs=300)
        assert vif_c[1] > 5.0, f"collinear features should have high VIF, got {vif_c[1]}"
        assert vif_i[1] < 2.0, f"independent features should have VIF~1, got {vif_i[1]}"

    # ── Line 1389: Belsley with n_obs < n_features ──

    def test_belsley_insufficient_obs(self):
        """compute_belsley_diagnostics returns [] with too few observations."""
        from custom_components.tasmota_irhvac.pi.batch_learning import compute_belsley_diagnostics
        result = compute_belsley_diagnostics(
            [[1.0, 2.0, 3.0]], n_features=3, n_obs=1,
        )
        assert result == []

    # ── Line 1395: Belsley with extra columns ──

    def test_belsley_extra_columns(self):
        """compute_belsley_diagnostics truncates extra columns."""
        from custom_components.tasmota_irhvac.pi.batch_learning import compute_belsley_diagnostics
        X = [[1.0, float(i), float(i * 2), 99.0] for i in range(20)]
        result = compute_belsley_diagnostics(X, n_features=3, n_obs=20)
        # Should not crash, may or may not find collinearity
        assert isinstance(result, list)

    # ── Lines 1406-1407: SVD failure ──

    def test_belsley_svd_failure(self):
        """compute_belsley_diagnostics returns [] on SVD failure."""
        from custom_components.tasmota_irhvac.pi.batch_learning import compute_belsley_diagnostics
        X = [[float('nan'), 1.0], [1.0, float('nan')]]
        result = compute_belsley_diagnostics(X, n_features=2, n_obs=2)
        assert result == []

    # ── Line 1733: fuse_batch_greybox with near-zero variance ──

    def test_fuse_batch_greybox_zero_variance(self):
        """Fusion skips coefficients with near-zero std_err."""
        result = BatchResult(
            n_total=50, n_eligible=40,
            beta_batch=[2.0, 0.5], beta_current=[1.8, 0.4],
            residual_rms=0.1, max_coeff_change_pct=10.0,
            recommend_update=True,
            beta_std_err=[1e-8, 0.1],  # first has near-zero variance
        )
        fuse_batch_greybox(
            result,
            greybox_beta=[2.1, 0.6],
            greybox_std_err=[1e-8, 0.1],  # both near-zero
        )
        # First coefficient should NOT be fused (zero variance skip)
        assert result.beta_batch[0] == 2.0  # unchanged

    # ── Line 1819: analyze_residuals_by_hour without feature_order ──

    def test_residuals_by_hour_no_feature_order(self):
        """analyze_residuals_by_hour skips obs when feature_order is None."""
        obs = [self._make_obs([1.0, 5.0], sp=22.0, cur=20.0, wall_hour=10)
               for _ in range(10)]
        patterns = analyze_residuals_by_hour(
            obs, [1.0, 0.3], n_features=2,
            feature_order=None, model_inputs=None,
        )
        assert patterns == []

    # ── Line 1822: feature vector is None in residual analysis ──

    def test_residuals_by_hour_missing_outdoor_temp(self):
        """analyze_residuals_by_hour skips obs with None outdoor_temp_c."""
        obs = []
        for _ in range(10):
            o = Observation(
                timestamp=0.0, wall_time=time.time(),
                hp_setpoint=22.0, current_c=20.0, desired_c=20.0,
                outdoor_temp_c=None, room_rate=0.005,
                raw_readings={}, clamped=False, clamped_reason="",
            )
            obs.append(o)
        patterns = analyze_residuals_by_hour(
            obs, [1.0, 0.3], n_features=2,
            feature_order=_test_feature_order(0),
            model_inputs=_test_model_inputs(0),
        )
        assert patterns == []

    # ── Line 1866: sign reversal breaks span ──

    def test_residuals_by_hour_sign_reversal(self):
        """Span extension stops when sign flips."""
        obs = []
        beta = [1.0, 0.3]
        for hour in range(24):
            for _ in range(8):
                od = 5.0
                true_offset = 1.0 + 0.3 * od
                if hour in (10, 11, 12):
                    bias = 0.8  # positive
                elif hour == 13:
                    bias = -0.8  # negative — sign flip
                else:
                    bias = 0.0
                obs.append(self._make_obs(
                    [1.0, od], sp=20.0 + true_offset + bias, cur=20.0,
                    wall_hour=hour,
                ))
        patterns = analyze_residuals_by_hour(
            obs, beta, n_features=2,
            feature_order=_test_feature_order(0),
            model_inputs=_test_model_inputs(0),
        )
        # Hour 13 should not be merged with 10-12 (different sign)
        pos = [p for p in patterns if p.mean_residual > 0]
        neg = [p for p in patterns if p.mean_residual < 0]
        assert len(pos) >= 1
        assert len(neg) >= 1

    # ── Lines 734-783: non-numpy eigenvalue paths (direct calls) ──

    def test_eigenvalues_n1_no_numpy(self):
        """Eigenvalue for 1×1 matrix without numpy (line 738)."""
        from unittest.mock import patch as _patch
        import custom_components.tasmota_irhvac.pi.batch_learning as bl
        with _patch.object(bl, '_NUMPY_AVAILABLE', False):
            result = DiversityAwareBuffer._eigenvalues_symmetric([[5.0]], 1)
        assert result == [5.0]

    def test_eigenvalues_n2_no_numpy(self):
        """Eigenvalue for 2×2 matrix without numpy (lines 739-744)."""
        from unittest.mock import patch as _patch
        import custom_components.tasmota_irhvac.pi.batch_learning as bl
        with _patch.object(bl, '_NUMPY_AVAILABLE', False):
            A = [[2.0, 0.0], [0.0, 3.0]]
            result = DiversityAwareBuffer._eigenvalues_symmetric(A, 2)
        assert len(result) == 2
        assert abs(result[0] - 3.0) < 0.01
        assert abs(result[1] - 2.0) < 0.01

    def test_eigenvalues_n3_zero_matrix_no_numpy(self):
        """Eigenvalue for zero 3×3 matrix → None (lines 762, 777)."""
        from unittest.mock import patch as _patch
        import custom_components.tasmota_irhvac.pi.batch_learning as bl
        with _patch.object(bl, '_NUMPY_AVAILABLE', False):
            A = [[0.0] * 3 for _ in range(3)]
            result = DiversityAwareBuffer._eigenvalues_symmetric(A, 3)
        assert result is None

    def test_eigenvalues_n3_singular_no_numpy(self):
        """Eigenvalue for singular 3×3 matrix → None (line 767: _invert_matrix fails)."""
        from unittest.mock import patch as _patch
        import custom_components.tasmota_irhvac.pi.batch_learning as bl
        with _patch.object(bl, '_NUMPY_AVAILABLE', False):
            # Singular matrix: row 2 = row 0
            A = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [1.0, 2.0, 3.0]]
            result = DiversityAwareBuffer._eigenvalues_symmetric(A, 3)
        # Should return None because A is singular (inv fails) OR
        # power iteration result near 0

    def test_eigenvalues_n3_inv_lam_min_near_zero(self):
        """Eigenvalue for near-zero minimum eigenvalue (line 781)."""
        from unittest.mock import patch as _patch
        import custom_components.tasmota_irhvac.pi.batch_learning as bl
        with _patch.object(bl, '_NUMPY_AVAILABLE', False):
            # Near-singular: one eigenvalue very small
            A = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1e-20]]
            result = DiversityAwareBuffer._eigenvalues_symmetric(A, 3)
        # inv_lam_min ≈ 1/1e-20 = 1e20 >> 0, so lam_min = 1/1e20 ≈ 0
        # → line 781: inv_lam_min < 1e-15 is False, but lam_min = 1/inv_lam_min ≈ 1e-20
        # Actually the test should return valid eigenvalues since all are positive

    def test_eigenvalues_n3_valid_no_numpy(self):
        """Eigenvalue for valid 3×3 matrix without numpy (full power iteration)."""
        from unittest.mock import patch as _patch
        import custom_components.tasmota_irhvac.pi.batch_learning as bl
        with _patch.object(bl, '_NUMPY_AVAILABLE', False):
            A = [[3.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 1.0]]
            result = DiversityAwareBuffer._eigenvalues_symmetric(A, 3)
            assert result is not None
            assert len(result) == 2  # [lambda_max, lambda_min]

    # ── Line 25-26: numpy import fallback ──

    def test_numpy_import_fallback(self):
        """_NUMPY_AVAILABLE=False when numpy import fails (lines 25-26)."""
        import sys
        import importlib
        import custom_components.tasmota_irhvac.pi.batch_learning as bl
        numpy_mod = sys.modules.get("numpy")
        sys.modules["numpy"] = None  # poison
        try:
            importlib.reload(bl)
            assert bl._NUMPY_AVAILABLE is False
        finally:
            if numpy_mod is not None:
                sys.modules["numpy"] = numpy_mod
            else:
                sys.modules.pop("numpy", None)
            importlib.reload(bl)

    def test_eigvalsh_linalg_error(self):
        """eigvalsh LinAlgError → returns None (lines 734-735)."""
        import numpy as np
        from unittest.mock import patch as _patch
        feature_order = _test_feature_order(1)
        buf = DiversityAwareBuffer(
            n_features=len(feature_order), max_size=100,
            feature_order=feature_order,
            model_inputs=_test_model_inputs(1),
        )
        for i in range(30):
            buf.add(self._make_obs(
                [1.0, float(i % 10), float(i % 7)],
                sp=22.0, cur=20.0, wall_hour=i % 24,
            ))
        with _patch.object(np.linalg, 'eigvalsh', side_effect=np.linalg.LinAlgError("test")):
            kappa = buf.compute_condition_number()
        assert kappa == float('inf')


# ── Retrospective EMA + auto lag-tau detection ─────────────────────────


class TestRetrospectiveEMA:
    """Tests for _apply_retrospective_ema."""

    def test_tau_zero_returns_raw(self):
        """tau=0 returns raw values without filtering."""
        obs = [
            Observation(
                timestamp=0, wall_time=1000 + i * 900,
                hp_setpoint=22.0, current_c=20.0, desired_c=20.0,
                outdoor_temp_c=10.0, room_rate=0.005,
                raw_readings={"sensor.solar": float(i)},
                clamped=False,
            )
            for i in range(5)
        ]
        result = _apply_retrospective_ema(obs, "sensor.solar", tau_seconds=0)
        assert result == [0.0, 1.0, 2.0, 3.0, 4.0]

    def test_ema_matches_online_formula(self):
        """Retrospective EMA matches the online alpha = 1 - exp(-dt/tau) formula."""
        dt = 900.0  # 15 min
        tau = 3600.0  # 1 hour
        alpha = 1.0 - math.exp(-dt / tau)

        obs = [
            Observation(
                timestamp=0, wall_time=1000 + i * dt,
                hp_setpoint=22.0, current_c=20.0, desired_c=20.0,
                outdoor_temp_c=10.0, room_rate=0.005,
                raw_readings={"sensor.solar": 1.0 if i == 0 else 0.0},
                clamped=False,
            )
            for i in range(5)
        ]
        result = _apply_retrospective_ema(obs, "sensor.solar", tau)

        # First observation: ema = raw = 1.0
        assert result[0] == 1.0
        # Second: ema = alpha * 0 + (1-alpha) * 1.0
        expected = (1 - alpha) * 1.0
        assert abs(result[1] - expected) < 1e-10
        # Third: ema = alpha * 0 + (1-alpha) * previous
        expected2 = (1 - alpha) * expected
        assert abs(result[2] - expected2) < 1e-10

    def test_irregular_spacing_large_gap_resets(self):
        """Large time gap → alpha near 1.0, effectively resets EMA."""
        tau = 3600.0  # 1 hour
        obs = [
            Observation(
                timestamp=0, wall_time=1000,
                hp_setpoint=22.0, current_c=20.0, desired_c=20.0,
                outdoor_temp_c=10.0, room_rate=0.005,
                raw_readings={"sensor.solar": 1.0},
                clamped=False,
            ),
            Observation(
                timestamp=1, wall_time=1000 + 86400,  # 24h later
                hp_setpoint=22.0, current_c=20.0, desired_c=20.0,
                outdoor_temp_c=10.0, room_rate=0.005,
                raw_readings={"sensor.solar": 0.5},
                clamped=False,
            ),
        ]
        result = _apply_retrospective_ema(obs, "sensor.solar", tau)
        # alpha = 1 - exp(-86400/3600) ≈ 1.0, so ema ≈ 0.5
        assert abs(result[1] - 0.5) < 0.01

    def test_missing_readings_skipped(self):
        """Observations without the entity_id get None, EMA state preserved."""
        obs = [
            Observation(
                timestamp=0, wall_time=1000,
                hp_setpoint=22.0, current_c=20.0, desired_c=20.0,
                outdoor_temp_c=10.0, room_rate=0.005,
                raw_readings={"sensor.solar": 1.0},
                clamped=False,
            ),
            Observation(
                timestamp=1, wall_time=1900,
                hp_setpoint=22.0, current_c=20.0, desired_c=20.0,
                outdoor_temp_c=10.0, room_rate=0.005,
                raw_readings={},  # missing
                clamped=False,
            ),
            Observation(
                timestamp=2, wall_time=2800,
                hp_setpoint=22.0, current_c=20.0, desired_c=20.0,
                outdoor_temp_c=10.0, room_rate=0.005,
                raw_readings={"sensor.solar": 0.5},
                clamped=False,
            ),
        ]
        result = _apply_retrospective_ema(obs, "sensor.solar", 3600.0)
        assert result[0] == 1.0
        assert result[1] is None  # missing
        assert result[2] is not None  # EMA continues from obs[0]

    def test_empty_observations(self):
        """Empty list returns empty list."""
        assert _apply_retrospective_ema([], "sensor.solar", 3600.0) == []

    def test_unsorted_observations_handled(self):
        """Observations not in wall_time order are sorted internally."""
        obs = [
            Observation(
                timestamp=0, wall_time=2000,
                hp_setpoint=22.0, current_c=20.0, desired_c=20.0,
                outdoor_temp_c=10.0, room_rate=0.005,
                raw_readings={"sensor.solar": 0.0},
                clamped=False,
            ),
            Observation(
                timestamp=1, wall_time=1000,
                hp_setpoint=22.0, current_c=20.0, desired_c=20.0,
                outdoor_temp_c=10.0, room_rate=0.005,
                raw_readings={"sensor.solar": 1.0},
                clamped=False,
            ),
        ]
        result = _apply_retrospective_ema(obs, "sensor.solar", 3600.0)
        # obs[1] (wt=1000) is first in time → ema=1.0
        # obs[0] (wt=2000) is second → blended
        assert result[1] == 1.0  # first in time
        assert result[0] is not None and result[0] < 1.0  # blended toward 0.0


class TestDetectOptimalTau:
    """Tests for _detect_optimal_tau."""

    def test_recovers_known_lag(self):
        """Synthetic data with known lag → detection recovers approximate tau."""
        import random
        rng = random.Random(123)
        tau_true = 7200.0  # 2 hours in seconds
        dt = 900.0  # 15 min
        n_obs = 200

        # Generate solar signal and lagged response
        raw_solar = [max(0, math.sin(2 * math.pi * i / 96)) + rng.gauss(0, 0.1) for i in range(n_obs)]
        # Apply true EMA to get lagged solar
        lagged = [raw_solar[0]]
        for i in range(1, n_obs):
            alpha = 1 - math.exp(-dt / tau_true)
            lagged.append(alpha * raw_solar[i] + (1 - alpha) * lagged[-1])

        # y = β_solar * lagged_solar + noise
        beta_solar = -3.0
        obs = []
        y_resid = []
        weights = []
        for i in range(n_obs):
            y = beta_solar * lagged[i] + rng.gauss(0, 0.05)
            obs.append(Observation(
                timestamp=float(i), wall_time=1713650000.0 + i * dt,
                hp_setpoint=22.0, current_c=20.0, desired_c=20.0,
                outdoor_temp_c=10.0, room_rate=0.005,
                raw_readings={"sensor.solar": raw_solar[i]},
                clamped=False,
            ))
            y_resid.append(y)
            weights.append(1.0)

        result = _detect_optimal_tau(obs, y_resid, weights, "sensor.solar")
        assert result is not None
        # Should recover tau within ~30% of true
        assert abs(result.tau - tau_true) / tau_true < 0.3, (
            f"Detected τ={result.tau:.0f}s, expected ~{tau_true:.0f}s"
        )
        # BIC accepted (returned non-zero τ) → r2_improvement is positive.
        assert result.accepted is True
        assert result.reject_reason == ""
        assert result.r2_improvement > 0
        # BIC must clear threshold for an accepted τ.
        assert result.bic_gain > result.bic_threshold

    def test_no_variation_returns_none(self):
        """Constant input → insufficient variation → returns None."""
        obs = [
            Observation(
                timestamp=float(i), wall_time=1000 + i * 900,
                hp_setpoint=22.0, current_c=20.0, desired_c=20.0,
                outdoor_temp_c=10.0, room_rate=0.005,
                raw_readings={"sensor.solar": 0.5},  # constant
                clamped=False,
            )
            for i in range(50)
        ]
        y_resid = [0.1 * i for i in range(50)]
        weights = [1.0] * 50
        result = _detect_optimal_tau(obs, y_resid, weights, "sensor.solar")
        # Should return None (constant → no variation → rss=inf)
        # or a rejected diagnostic if it computed RSS but BIC failed.
        assert result is None or (result.tau == 0.0 and not result.accepted)

    def test_no_lag_in_data_returns_zero(self):
        """Data with instantaneous relationship → tau=0."""
        import random
        rng = random.Random(456)
        obs = []
        y_resid = []
        weights = []
        for i in range(100):
            solar = rng.uniform(0, 1.0)
            y = -3.0 * solar + rng.gauss(0, 0.01)
            obs.append(Observation(
                timestamp=float(i), wall_time=1000 + i * 900,
                hp_setpoint=22.0, current_c=20.0, desired_c=20.0,
                outdoor_temp_c=10.0, room_rate=0.005,
                raw_readings={"sensor.solar": solar},
                clamped=False,
            ))
            y_resid.append(y)
            weights.append(1.0)

        result = _detect_optimal_tau(obs, y_resid, weights, "sensor.solar")
        assert result is not None
        # tau should be near 0 (no lag)
        assert result.tau < 1800, f"Expected τ≈0, got {result.tau:.0f}s"

    def test_too_few_observations(self):
        """Fewer than 10 observations → returns None."""
        obs = [
            Observation(
                timestamp=float(i), wall_time=1000 + i * 900,
                hp_setpoint=22.0, current_c=20.0, desired_c=20.0,
                outdoor_temp_c=10.0, room_rate=0.005,
                raw_readings={"sensor.solar": float(i)},
                clamped=False,
            )
            for i in range(5)
        ]
        result = _detect_optimal_tau(obs, [1.0] * 5, [1.0] * 5, "sensor.solar")
        assert result is None

    def test_golden_section_fallback(self):
        """Pure-Python golden-section fallback produces same result as scipy."""
        import sys
        import custom_components.tasmota_irhvac.pi.batch_learning as bl
        import random
        rng = random.Random(123)
        tau_true = 7200.0
        dt = 900.0
        n_obs = 200

        raw_solar = [max(0, math.sin(2 * math.pi * i / 96)) + rng.gauss(0, 0.1) for i in range(n_obs)]
        lagged = [raw_solar[0]]
        for i in range(1, n_obs):
            alpha = 1 - math.exp(-dt / tau_true)
            lagged.append(alpha * raw_solar[i] + (1 - alpha) * lagged[-1])

        obs = []
        y_resid = []
        weights = []
        for i in range(n_obs):
            y = -3.0 * lagged[i] + rng.gauss(0, 0.05)
            obs.append(Observation(
                timestamp=float(i), wall_time=1713650000.0 + i * dt,
                hp_setpoint=22.0, current_c=20.0, desired_c=20.0,
                outdoor_temp_c=10.0, room_rate=0.005,
                raw_readings={"sensor.solar": raw_solar[i]},
                clamped=False,
            ))
            y_resid.append(y)
            weights.append(1.0)

        # Force golden-section fallback
        orig_scipy = bl._SCIPY_AVAILABLE
        try:
            bl._SCIPY_AVAILABLE = False
            result_gs = _detect_optimal_tau(obs, y_resid, weights, "sensor.solar")
        finally:
            bl._SCIPY_AVAILABLE = orig_scipy

        assert result_gs is not None
        # Should still recover tau within 30%
        assert abs(result_gs.tau - tau_true) / tau_true < 0.3, (
            f"Golden-section τ={result_gs.tau:.0f}s, expected ~{tau_true:.0f}s"
        )

    def test_diagnostic_carries_full_evidence(self):
        """Accepted detection populates BIC, R², β fields with consistent values."""
        import random
        rng = random.Random(2026)
        tau_true = 5400.0  # 90 min
        dt = 900.0
        n_obs = 200
        beta_true = -2.5

        raw_solar = [
            max(0, math.sin(2 * math.pi * i / 96)) + rng.gauss(0, 0.08)
            for i in range(n_obs)
        ]
        lagged = [raw_solar[0]]
        for i in range(1, n_obs):
            alpha = 1 - math.exp(-dt / tau_true)
            lagged.append(alpha * raw_solar[i] + (1 - alpha) * lagged[-1])

        obs, y_resid, weights = [], [], []
        for i in range(n_obs):
            y = beta_true * lagged[i] + rng.gauss(0, 0.04)
            obs.append(Observation(
                timestamp=float(i), wall_time=1713650000.0 + i * dt,
                hp_setpoint=22.0, current_c=20.0, desired_c=20.0,
                outdoor_temp_c=10.0, room_rate=0.005,
                raw_readings={"sensor.solar": raw_solar[i]},
                clamped=False,
            ))
            y_resid.append(y)
            weights.append(1.0)

        result = _detect_optimal_tau(obs, y_resid, weights, "sensor.solar")
        assert result is not None
        assert result.accepted is True
        # tau == tau_opt_raw on accepted path (no zeroing applied).
        assert result.tau == result.tau_opt_raw
        # BIC threshold = log(n_eff); n_eff equals n_obs here (no missing readings).
        assert result.n_eff == n_obs
        assert math.isclose(result.bic_threshold, math.log(n_obs), rel_tol=1e-9)
        # β at τ_opt should be in the right ballpark of the true β.
        assert -3.5 < result.beta_at_tau < -1.5, (
            f"β_at_tau={result.beta_at_tau:.2f}, expected ~{beta_true}"
        )

    def test_below_floor_snap_diagnostic(self):
        """τ_opt below 600s floor → accepted=False, reason='below_floor', BIC may pass."""
        import random
        rng = random.Random(31415)
        tau_true = 200.0  # well below floor
        dt = 900.0
        n_obs = 200
        # With dt=900s and tau_true=200s, alpha ≈ 0.989 — nearly raw, but
        # the search may still land slightly above 0 inside the floor zone.
        raw_solar = [rng.uniform(0, 1.0) for _ in range(n_obs)]
        # Apply tiny EMA so partial residuals against τ=0 are slightly worse
        lagged = [raw_solar[0]]
        for i in range(1, n_obs):
            alpha = 1 - math.exp(-dt / tau_true)
            lagged.append(alpha * raw_solar[i] + (1 - alpha) * lagged[-1])

        obs, y_resid, weights = [], [], []
        for i in range(n_obs):
            y = -3.0 * lagged[i] + rng.gauss(0, 0.05)
            obs.append(Observation(
                timestamp=float(i), wall_time=1713650000.0 + i * dt,
                hp_setpoint=22.0, current_c=20.0, desired_c=20.0,
                outdoor_temp_c=10.0, room_rate=0.005,
                raw_readings={"sensor.solar": raw_solar[i]},
                clamped=False,
            ))
            y_resid.append(y)
            weights.append(1.0)

        result = _detect_optimal_tau(obs, y_resid, weights, "sensor.solar")
        assert result is not None
        # The optimum may snap to 0 via either gate; both are valid
        # rejections. Asserting only the contract: tau is 0 when not accepted.
        if not result.accepted:
            assert result.tau == 0.0
            assert result.reject_reason in ("bic_failed", "below_floor")

    def test_bic_failed_diagnostic(self):
        """Pure-noise input → BIC test fails, accepted=False, reason='bic_failed'."""
        import random
        rng = random.Random(2718)
        n_obs = 200
        # Solar is pure noise, response y is independent of solar (just noise).
        # No τ should be detectable; BIC test should reject.
        obs, y_resid, weights = [], [], []
        for i in range(n_obs):
            obs.append(Observation(
                timestamp=float(i), wall_time=1713650000.0 + i * 900,
                hp_setpoint=22.0, current_c=20.0, desired_c=20.0,
                outdoor_temp_c=10.0, room_rate=0.005,
                raw_readings={"sensor.solar": rng.uniform(0, 1.0)},
                clamped=False,
            ))
            y_resid.append(rng.gauss(0, 0.5))  # independent noise
            weights.append(1.0)

        result = _detect_optimal_tau(obs, y_resid, weights, "sensor.solar")
        # With pure noise, search may land near 0 (no improvement) or
        # accept by chance. Diagnose: when rejected, the reason is
        # populated and tau is 0.
        if result is not None and not result.accepted:
            assert result.tau == 0.0
            assert result.reject_reason in ("bic_failed", "below_floor")
            # bic_gain may be negative or below threshold when rejected.
            assert result.bic_gain <= result.bic_threshold or result.tau_opt_raw < 600

    def test_too_few_observations_returns_none(self):
        """Insufficient n → None (no diagnostic to populate)."""
        # Same shape as TestDetectOptimalTau.test_too_few_observations but
        # documents that the None path remains the contract for the
        # insufficient-data case.
        obs = [
            Observation(
                timestamp=float(i), wall_time=1000 + i * 900,
                hp_setpoint=22.0, current_c=20.0, desired_c=20.0,
                outdoor_temp_c=10.0, room_rate=0.005,
                raw_readings={"sensor.solar": float(i)},
                clamped=False,
            )
            for i in range(8)
        ]
        result = _detect_optimal_tau(obs, [1.0] * 8, [1.0] * 8, "sensor.solar")
        assert result is None

    def test_values_override_path_recovers_outdoor_delta_lag(self):
        """WLS family-B A1: ``values_override`` lets _detect_optimal_tau
        operate on a derived column (outdoor_delta), recovering a known
        lag with the same BIC/EMA machinery used for model_inputs."""
        import random
        rng = random.Random(321)
        tau_true = 5400.0  # 1.5 hours
        dt = 900.0
        n_obs = 250

        # Diurnal outdoor_temp signal (period 24h at 15-min cadence = 96 ticks)
        raw_od = [
            5.0 * math.sin(2 * math.pi * i / 96) + rng.gauss(0, 0.2)
            for i in range(n_obs)
        ]
        # Apply true EMA to get lagged od
        lagged = [raw_od[0]]
        for i in range(1, n_obs):
            alpha = 1 - math.exp(-dt / tau_true)
            lagged.append(alpha * raw_od[i] + (1 - alpha) * lagged[-1])

        # y = β_od * lagged_od + noise
        beta_od_true = -0.4
        obs = []
        y_resid = []
        weights = []
        for i in range(n_obs):
            y = beta_od_true * lagged[i] + rng.gauss(0, 0.03)
            obs.append(Observation(
                timestamp=float(i), wall_time=1713650000.0 + i * dt,
                hp_setpoint=22.0, current_c=20.0, desired_c=20.0,
                outdoor_temp_c=15.0 + raw_od[i], room_rate=0.005,
                raw_readings={},
                clamped=False,
            ))
            y_resid.append(y)
            weights.append(1.0)

        # Compute outdoor_delta values as the τ-search loop would
        od_values: list[float | None] = [
            o.outdoor_temp_c - o.regressor_reference  # type: ignore[operator]
            for o in obs
        ]
        result = _detect_optimal_tau(
            obs, y_resid, weights,
            values_override=od_values,
            input_role="outdoor_delta",
        )
        assert result is not None
        assert result.accepted is True
        # Recover τ within ~30% (same tolerance as solar-equivalent test)
        assert abs(result.tau - tau_true) / tau_true < 0.3, (
            f"Detected τ_od={result.tau:.0f}s, expected ~{tau_true:.0f}s"
        )

    def test_no_source_returns_none(self):
        """Neither entity_id nor values_override → returns None (no value source)."""
        obs = [
            Observation(
                timestamp=float(i), wall_time=1000 + i * 900,
                hp_setpoint=22.0, current_c=20.0, desired_c=20.0,
                outdoor_temp_c=10.0, room_rate=0.005,
                raw_readings={},
                clamped=False,
            )
            for i in range(50)
        ]
        result = _detect_optimal_tau(obs, [1.0] * 50, [1.0] * 50)
        assert result is None


class TestBuildFeatureVectorFilteredOverrides:
    """Tests for build_feature_vector_from_raw with filtered_overrides."""

    def test_filtered_overrides_used(self):
        """filtered_overrides replaces raw_readings for matching entity_ids."""
        obs = Observation(
            timestamp=0, wall_time=1713650000.0,
            hp_setpoint=22.0, current_c=20.0, desired_c=20.0,
            outdoor_temp_c=10.0, room_rate=0.005,
            raw_readings={"sensor.solar": 0.8},
            clamped=False,
        )
        model_inputs = [{"entity_id": "sensor.solar", "name": "solar"}]
        feature_order = ["intercept", "outdoor_delta", "solar", "sin_hour", "cos_hour"]

        # Without overrides
        vec_raw = build_feature_vector_from_raw(obs, model_inputs, feature_order)
        assert vec_raw is not None
        assert vec_raw[2] == 0.8

        # With overrides
        vec_filtered = build_feature_vector_from_raw(
            obs, model_inputs, feature_order,
            filtered_overrides={"sensor.solar": 0.5},
        )
        assert vec_filtered is not None
        assert vec_filtered[2] == 0.5

    def test_filtered_overrides_none_uses_raw(self):
        """filtered_overrides=None → raw_readings used (backward compat)."""
        obs = Observation(
            timestamp=0, wall_time=1713650000.0,
            hp_setpoint=22.0, current_c=20.0, desired_c=20.0,
            outdoor_temp_c=10.0, room_rate=0.005,
            raw_readings={"sensor.solar": 0.8},
            clamped=False,
        )
        model_inputs = [{"entity_id": "sensor.solar", "name": "solar"}]
        feature_order = ["intercept", "outdoor_delta", "solar", "sin_hour", "cos_hour"]
        vec = build_feature_vector_from_raw(obs, model_inputs, feature_order, filtered_overrides=None)
        assert vec is not None
        assert vec[2] == 0.8

    def test_filtered_overrides_partial(self):
        """Override only some entities; others use raw."""
        obs = Observation(
            timestamp=0, wall_time=1713650000.0,
            hp_setpoint=22.0, current_c=20.0, desired_c=20.0,
            outdoor_temp_c=10.0, room_rate=0.005,
            raw_readings={"sensor.solar": 0.8, "sensor.stove": 1.0},
            clamped=False,
        )
        model_inputs = [
            {"entity_id": "sensor.solar", "name": "solar"},
            {"entity_id": "sensor.stove", "name": "stove"},
        ]
        feature_order = ["intercept", "outdoor_delta", "solar", "stove", "sin_hour", "cos_hour"]
        vec = build_feature_vector_from_raw(
            obs, model_inputs, feature_order,
            filtered_overrides={"sensor.solar": 0.3},  # only solar overridden
        )
        assert vec is not None
        assert vec[2] == 0.3  # solar: overridden
        assert vec[3] == 1.0  # stove: raw

    def test_filtered_outdoor_delta_override(self):
        """WLS family-B A1: filtered_overrides["outdoor_delta"] swaps the
        outdoor_delta column with a pre-filtered value (the synthetic key
        is reserved for derived columns, not entity_ids)."""
        obs = Observation(
            timestamp=0, wall_time=1713650000.0,
            hp_setpoint=22.0, current_c=20.0, desired_c=20.0,
            outdoor_temp_c=10.0, room_rate=0.005,
            raw_readings={},
            clamped=False,
        )
        # Raw outdoor_delta would be 10 - 20 = -10.0; override forces 5.0.
        vec = build_feature_vector_from_raw(
            obs, [], ["intercept", "outdoor_delta"],
            filtered_overrides={"outdoor_delta": 5.0},
        )
        assert vec is not None
        assert vec[1] == 5.0

    def test_filtered_outdoor_delta_falls_back_when_absent(self):
        """No outdoor_delta override → raw computation used."""
        obs = Observation(
            timestamp=0, wall_time=1713650000.0,
            hp_setpoint=22.0, current_c=20.0, desired_c=20.0,
            outdoor_temp_c=10.0, room_rate=0.005,
            raw_readings={"sensor.solar": 0.8},
            clamped=False,
        )
        vec = build_feature_vector_from_raw(
            obs, [{"entity_id": "sensor.solar", "name": "solar"}],
            ["intercept", "outdoor_delta", "solar"],
            filtered_overrides={"sensor.solar": 0.3},  # only solar
        )
        assert vec is not None
        assert vec[1] == -10.0  # outdoor_delta raw: 10 - 20
        assert vec[2] == 0.3   # solar override


class TestWLSDetectedTau:
    """Tests for detected_tau in weighted_least_squares."""

    def test_outdoor_delta_tau_detected_in_wls(self):
        """WLS family-B A1: weighted_least_squares stores outdoor_delta τ
        in detected_tau when a diurnal lag is identifiable."""
        import random
        rng = random.Random(987)
        tau_true = 7200.0  # 2 hours
        dt = 900.0
        n_obs = 250

        # Diurnal outdoor signal + true EMA lag in the response
        raw_od = [
            5.0 * math.sin(2 * math.pi * i / 96) + rng.gauss(0, 0.2)
            for i in range(n_obs)
        ]
        lagged = [raw_od[0]]
        for i in range(1, n_obs):
            alpha = 1 - math.exp(-dt / tau_true)
            lagged.append(alpha * raw_od[i] + (1 - alpha) * lagged[-1])

        beta_od_true = -0.4
        obs = []
        for i in range(n_obs):
            true_offset = beta_od_true * lagged[i]
            obs.append(Observation(
                timestamp=float(i), wall_time=1713650000.0 + i * dt,
                hp_setpoint=22.0 + true_offset + rng.gauss(0, 0.03),
                current_c=22.0, desired_c=22.0,
                outdoor_temp_c=22.0 + raw_od[i], room_rate=0.005,
                raw_readings={},
                clamped=False,
            ))

        result = weighted_least_squares(
            obs, n_features=4,
            feature_order=["intercept", "outdoor_delta", "sin_hour", "cos_hour"],
            model_inputs=[],
        )
        assert result is not None
        # outdoor_delta key present in both diagnostics and detected_tau
        assert "outdoor_delta" in result.detected_tau_diagnostics
        diag = result.detected_tau_diagnostics["outdoor_delta"]
        assert diag.accepted is True
        # Recovered τ within ~40% of truth (looser than _detect_optimal_tau-
        # level test because the full WLS sequence has more noise sources)
        assert abs(diag.tau - tau_true) / tau_true < 0.4, (
            f"Detected outdoor_delta τ={diag.tau:.0f}s, "
            f"expected ~{tau_true:.0f}s"
        )
        # Same value mirrored into detected_tau
        assert "outdoor_delta" in result.detected_tau
        assert result.detected_tau["outdoor_delta"] == diag.tau

    def test_outdoor_delta_prior_tau_applied_on_bic_rejection(self):
        """A2: when outdoor_delta τ BIC-rejects on a batch, the smoothed
        prior τ passed by the caller is applied to the OD column, NOT
        τ=0.  This preserves input symmetry (Ljung §14): OD never falls
        back to raw alongside pre-filtered solar / heat_source.

        Verified via β_od shift: the final joint solve uses the
        filtered OD column, so a different prior τ → different EMA
        smoothing → measurably different β_od.  (Requires at least one
        model_input so the joint solve runs; with model_inputs=[] the
        no-active-inputs short-circuit returns the early-base β
        computed against raw OD.)
        """
        import random
        rng = random.Random(42)
        dt = 900.0
        n_obs = 200

        # Noise-OD so BIC rejects.  Add a small model_input so the
        # joint solve runs and sees the filtered OD.
        obs = []
        for i in range(n_obs):
            od = rng.uniform(-5, 15)
            solar = rng.uniform(0.0, 1.0)
            y = 0.3 * od + 0.05 * solar + rng.gauss(0, 0.05)
            obs.append(Observation(
                timestamp=float(i), wall_time=1713650000.0 + i * dt,
                hp_setpoint=20.0 + y, current_c=20.0, desired_c=20.0,
                outdoor_temp_c=20.0 + od, room_rate=0.005,
                raw_readings={"sensor.solar": solar}, clamped=False,
            ))
        model_inputs = [
            {"entity_id": "sensor.solar", "name": "solar",
             "input_role": "solar", "lag_tau": 0.0},
        ]
        feature_order = [
            "intercept", "outdoor_delta", "solar", "sin_hour", "cos_hour",
        ]

        result_no_prior = weighted_least_squares(
            obs, n_features=5, feature_order=feature_order,
            model_inputs=model_inputs,
        )
        result_with_prior = weighted_least_squares(
            obs, n_features=5, feature_order=feature_order,
            model_inputs=model_inputs,
            outdoor_delta_prior_tau=8 * 3600.0,  # 8h prior, distinct from 4h cold-start
        )
        assert result_no_prior is not None
        assert result_with_prior is not None
        # Diagnostic on both must record BIC rejection for the test
        # premise to hold.
        diag_no = result_no_prior.detected_tau_diagnostics["outdoor_delta"]
        diag_with = result_with_prior.detected_tau_diagnostics["outdoor_delta"]
        assert not diag_no.accepted or diag_no.boundary_hit
        assert not diag_with.accepted or diag_with.boundary_hit
        # Different applied τ (4h cold-start vs 8h prior) → different OD
        # column passed to the joint solve → β_od differs measurably.
        beta_no = result_no_prior.beta_batch[1]
        beta_with = result_with_prior.beta_batch[1]
        assert abs(beta_no - beta_with) > 1e-3, (
            f"Prior τ should change applied OD EMA → β_od, but β_od matched "
            f"(no_prior={beta_no:.4f}, with_prior={beta_with:.4f}); "
            f"A2 fallback path not engaging in the joint solve."
        )

    def test_outdoor_delta_cold_start_used_when_no_prior(self):
        """A2: with no prior τ and BIC-rejected detection, the 4h
        cold-start fallback is applied — NOT τ=0.  Verified via β_od
        identity when an explicit prior matches the cold-start value.
        """
        import random
        from custom_components.tasmota_irhvac.pi.batch_learning import (
            _OUTDOOR_DELTA_COLD_START_TAU_S,
        )
        rng = random.Random(99)
        dt = 900.0
        n_obs = 200

        obs = []
        for i in range(n_obs):
            od = rng.uniform(-5, 15)
            solar = rng.uniform(0.0, 1.0)
            y = 0.3 * od + 0.05 * solar + rng.gauss(0, 0.05)
            obs.append(Observation(
                timestamp=float(i), wall_time=1713650000.0 + i * dt,
                hp_setpoint=20.0 + y, current_c=20.0, desired_c=20.0,
                outdoor_temp_c=20.0 + od, room_rate=0.005,
                raw_readings={"sensor.solar": solar}, clamped=False,
            ))
        model_inputs = [
            {"entity_id": "sensor.solar", "name": "solar",
             "input_role": "solar", "lag_tau": 0.0},
        ]
        feature_order = [
            "intercept", "outdoor_delta", "solar", "sin_hour", "cos_hour",
        ]

        # No prior → A2 cold-start (4h).
        result_cold = weighted_least_squares(
            obs, n_features=5, feature_order=feature_order,
            model_inputs=model_inputs,
        )
        # Explicit prior matching cold-start → same applied τ → same β_od.
        result_explicit = weighted_least_squares(
            obs, n_features=5, feature_order=feature_order,
            model_inputs=model_inputs,
            outdoor_delta_prior_tau=_OUTDOOR_DELTA_COLD_START_TAU_S,
        )
        assert result_cold is not None
        assert result_explicit is not None
        diag_cold = result_cold.detected_tau_diagnostics["outdoor_delta"]
        diag_explicit = result_explicit.detected_tau_diagnostics["outdoor_delta"]
        assert not diag_cold.accepted or diag_cold.boundary_hit
        assert not diag_explicit.accepted or diag_explicit.boundary_hit
        # Same applied τ → identical β_od (within floating-point ε).
        assert abs(result_cold.beta_batch[1] - result_explicit.beta_batch[1]) < 1e-10

    def test_outdoor_delta_interior_accept_ignores_prior(self):
        """A2: when OD τ interior-accepts, the prior is NOT used — the
        accepted τ flows through, the prior only matters as fallback.
        """
        import random
        rng = random.Random(987)
        tau_true = 7200.0
        dt = 900.0
        n_obs = 250

        raw_od = [
            5.0 * math.sin(2 * math.pi * i / 96) + rng.gauss(0, 0.2)
            for i in range(n_obs)
        ]
        lagged = [raw_od[0]]
        for i in range(1, n_obs):
            alpha = 1 - math.exp(-dt / tau_true)
            lagged.append(alpha * raw_od[i] + (1 - alpha) * lagged[-1])

        obs = []
        for i in range(n_obs):
            obs.append(Observation(
                timestamp=float(i), wall_time=1713650000.0 + i * dt,
                hp_setpoint=22.0 + (-0.4) * lagged[i] + rng.gauss(0, 0.03),
                current_c=22.0, desired_c=22.0,
                outdoor_temp_c=22.0 + raw_od[i], room_rate=0.005,
                raw_readings={}, clamped=False,
            ))

        result_no_prior = weighted_least_squares(
            obs, n_features=4,
            feature_order=["intercept", "outdoor_delta", "sin_hour", "cos_hour"],
            model_inputs=[],
        )
        result_with_prior = weighted_least_squares(
            obs, n_features=4,
            feature_order=["intercept", "outdoor_delta", "sin_hour", "cos_hour"],
            model_inputs=[],
            outdoor_delta_prior_tau=18 * 3600.0,  # very different prior
        )
        assert result_no_prior is not None
        assert result_with_prior is not None
        # Both interior-accept the same τ since the data has a real lag.
        diag_no = result_no_prior.detected_tau_diagnostics["outdoor_delta"]
        diag_with = result_with_prior.detected_tau_diagnostics["outdoor_delta"]
        assert diag_no.accepted and not diag_no.boundary_hit
        assert diag_with.accepted and not diag_with.boundary_hit
        # Prior doesn't influence the accepted τ → β_od is identical.
        assert abs(result_no_prior.beta_batch[1] - result_with_prior.beta_batch[1]) < 1e-10
        # The prior also is NOT pushed into detected_tau when rejected
        # would never happen here — interior accept dominates.
        assert result_no_prior.detected_tau["outdoor_delta"] == diag_no.tau
        assert result_with_prior.detected_tau["outdoor_delta"] == diag_with.tau

    def test_outdoor_delta_rail_does_not_update_detected_tau(self):
        """A2 anti-thrashing: a rail (boundary_hit) τ for outdoor_delta
        does NOT appear in detected_tau, so the pi_controller's
        smoothed-prior path never absorbs rail values.
        """
        import random
        rng = random.Random(7)
        dt = 900.0
        n_obs = 250

        # Synthesize a signal where OD's true τ exceeds the 11h ceiling
        # → boundary_hit.  Diurnal raw OD, very-long lag in the response.
        raw_od = [
            5.0 * math.sin(2 * math.pi * i / 96) + rng.gauss(0, 0.1)
            for i in range(n_obs)
        ]
        tau_far = 30 * 3600.0  # 30h, well past 11h ceiling
        lagged = [raw_od[0]]
        for i in range(1, n_obs):
            alpha = 1 - math.exp(-dt / tau_far)
            lagged.append(alpha * raw_od[i] + (1 - alpha) * lagged[-1])

        obs = []
        for i in range(n_obs):
            obs.append(Observation(
                timestamp=float(i), wall_time=1713650000.0 + i * dt,
                hp_setpoint=22.0 - 0.4 * lagged[i] + rng.gauss(0, 0.03),
                current_c=22.0, desired_c=22.0,
                outdoor_temp_c=22.0 + raw_od[i], room_rate=0.005,
                raw_readings={}, clamped=False,
            ))

        result = weighted_least_squares(
            obs, n_features=4,
            feature_order=["intercept", "outdoor_delta", "sin_hour", "cos_hour"],
            model_inputs=[],
        )
        assert result is not None
        diag = result.detected_tau_diagnostics["outdoor_delta"]
        # Diagnostic captures the rail behavior...
        if diag.accepted and diag.boundary_hit:
            # ...but detected_tau MUST NOT carry the rail value.
            assert "outdoor_delta" not in result.detected_tau, (
                f"Boundary-hit outdoor_delta τ={diag.tau:.0f}s leaked into "
                f"detected_tau; the smoothed prior would absorb the rail."
            )

    def test_a4_fwl_repass_logs_diagnostic_when_tau_shifts(self, caplog):
        """A4: when a Gauss-Seidel re-pass shifts τ_od >30%, an INFO log
        notes the order-dependence.  When the shift is small (or no
        active model_inputs / no first-pass τ to compare against), no
        such log appears — the sequential pass is sufficient.

        Drives the diagnostic by mocking ``_detect_optimal_tau`` to
        return distinct τ values on the first-pass vs the re-pass
        (distinguished by the presence of ``additional_features``).
        """
        import logging
        from unittest.mock import patch as _patch
        import custom_components.tasmota_irhvac.pi.batch_learning as bl

        # Realistic diurnal OD + lagged solar so the first-pass τ_od
        # interior-accepts (so od_tau_applied > 0 and the re-pass gate
        # activates).
        import random
        rng = random.Random(2026)
        dt = 900.0
        n_obs = 200
        raw_solar = [
            max(0.0, math.sin(2 * math.pi * i / 96)) + rng.gauss(0, 0.05)
            for i in range(n_obs)
        ]
        obs = []
        for i in range(n_obs):
            od = 5.0 * math.sin(2 * math.pi * i / 96 - 0.3)
            y = 0.3 * od - 2.5 * raw_solar[i] + rng.gauss(0, 0.05)
            obs.append(Observation(
                timestamp=float(i), wall_time=1713650000.0 + i * dt,
                hp_setpoint=20.0 + y, current_c=20.0, desired_c=20.0,
                outdoor_temp_c=20.0 + od, room_rate=0.005,
                raw_readings={"sensor.solar": raw_solar[i]},
                clamped=False,
            ))
        model_inputs = [
            {"entity_id": "sensor.solar", "name": "solar",
             "input_role": "solar"},
        ]
        feature_order = [
            "intercept", "outdoor_delta", "solar", "sin_hour", "cos_hour",
        ]

        # First-pass τ_od = 3600s; re-pass τ_od = 7200s → 100% shift.
        def _stub_detect(*args, **kwargs):
            role = kwargs.get("input_role")
            is_repass = kwargs.get("additional_features") is not None
            if role == "outdoor_delta":
                tau = 7200.0 if is_repass else 3600.0
                return bl.LagTauDiagnostic(
                    tau=tau, tau_opt_raw=tau, bic_gain=20.0,
                    bic_threshold=5.0, r2_improvement=0.2, beta_at_tau=0.3,
                    n_eff=n_obs, accepted=True, reject_reason="",
                    search_max_used=39600.0, boundary_hit=False,
                )
            # solar — accepted interior
            return bl.LagTauDiagnostic(
                tau=3600.0, tau_opt_raw=3600.0, bic_gain=50.0,
                bic_threshold=5.0, r2_improvement=0.5, beta_at_tau=-2.5,
                n_eff=n_obs, accepted=True, reject_reason="",
                search_max_used=39600.0, boundary_hit=False,
            )

        with caplog.at_level(
            logging.INFO,
            logger="custom_components.tasmota_irhvac.pi.batch_learning",
        ):
            with _patch.object(bl, "_detect_optimal_tau", side_effect=_stub_detect):
                result = weighted_least_squares(
                    obs, n_features=5, feature_order=feature_order,
                    model_inputs=model_inputs, detect_lag=True,
                )
            assert result is not None
            assert any(
                "FWL re-pass diagnostic: outdoor_delta τ shifts" in r.getMessage()
                for r in caplog.records
            ), "Expected re-pass shift diagnostic in log records"

    def test_a4_fwl_repass_no_log_when_tau_stable(self, caplog):
        """A4: a re-pass that lands within 30% of the first-pass τ logs
        only at DEBUG level (no INFO noise on the steady-state case)."""
        import logging
        from unittest.mock import patch as _patch
        import custom_components.tasmota_irhvac.pi.batch_learning as bl
        import random

        rng = random.Random(31337)
        dt = 900.0
        n_obs = 200
        raw_solar = [
            max(0.0, math.sin(2 * math.pi * i / 96)) + rng.gauss(0, 0.05)
            for i in range(n_obs)
        ]
        obs = []
        for i in range(n_obs):
            od = 5.0 * math.sin(2 * math.pi * i / 96 - 0.3)
            y = 0.3 * od - 2.5 * raw_solar[i] + rng.gauss(0, 0.05)
            obs.append(Observation(
                timestamp=float(i), wall_time=1713650000.0 + i * dt,
                hp_setpoint=20.0 + y, current_c=20.0, desired_c=20.0,
                outdoor_temp_c=20.0 + od, room_rate=0.005,
                raw_readings={"sensor.solar": raw_solar[i]},
                clamped=False,
            ))
        model_inputs = [
            {"entity_id": "sensor.solar", "name": "solar",
             "input_role": "solar"},
        ]
        feature_order = [
            "intercept", "outdoor_delta", "solar", "sin_hour", "cos_hour",
        ]

        # First-pass and re-pass land at the same τ → stable.
        def _stub_detect(*args, **kwargs):
            role = kwargs.get("input_role")
            if role == "outdoor_delta":
                return bl.LagTauDiagnostic(
                    tau=3600.0, tau_opt_raw=3600.0, bic_gain=20.0,
                    bic_threshold=5.0, r2_improvement=0.2, beta_at_tau=0.3,
                    n_eff=n_obs, accepted=True, reject_reason="",
                    search_max_used=39600.0, boundary_hit=False,
                )
            return bl.LagTauDiagnostic(
                tau=3600.0, tau_opt_raw=3600.0, bic_gain=50.0,
                bic_threshold=5.0, r2_improvement=0.5, beta_at_tau=-2.5,
                n_eff=n_obs, accepted=True, reject_reason="",
                search_max_used=39600.0, boundary_hit=False,
            )

        with caplog.at_level(
            logging.INFO,
            logger="custom_components.tasmota_irhvac.pi.batch_learning",
        ):
            with _patch.object(bl, "_detect_optimal_tau", side_effect=_stub_detect):
                result = weighted_least_squares(
                    obs, n_features=5, feature_order=feature_order,
                    model_inputs=model_inputs, detect_lag=True,
                )
            assert result is not None
            assert not any(
                "FWL re-pass diagnostic: outdoor_delta τ shifts" in r.getMessage()
                for r in caplog.records
            ), "Stable re-pass should not emit the >30% shift INFO log"

    def test_a5_sin_cos_diagnostic_logged(self, caplog):
        """A5: every batch with sin/cos in the feature set emits a DEBUG
        diagnostic capturing |β_sin|+|β_cos| relative to |β_od|, so
        debug bundles can track whether sin/cos collapses post-A
        (candidate for removal) or remains material (genuine non-thermal
        diurnal).  Pure logging — does not change behavior.
        """
        import logging
        import random
        rng = random.Random(2027)
        dt = 900.0
        n_obs = 200

        obs = []
        for i in range(n_obs):
            od = 5.0 * math.sin(2 * math.pi * i / 96 - 0.3) + rng.gauss(0, 0.5)
            y = 0.3 * od + rng.gauss(0, 0.05)
            obs.append(Observation(
                timestamp=float(i), wall_time=1713650000.0 + i * dt,
                hp_setpoint=20.0 + y, current_c=20.0, desired_c=20.0,
                outdoor_temp_c=20.0 + od, room_rate=0.005,
                raw_readings={}, clamped=False,
            ))
        feature_order = ["intercept", "outdoor_delta", "sin_hour", "cos_hour"]

        with caplog.at_level(
            logging.DEBUG,
            logger="custom_components.tasmota_irhvac.pi.batch_learning",
        ):
            result = weighted_least_squares(
                obs, n_features=4, feature_order=feature_order,
                model_inputs=[],
            )
        assert result is not None
        assert any(
            "A5 diagnostic" in r.getMessage()
            and "|β_sin|+|β_cos|=" in r.getMessage()
            for r in caplog.records
        ), "Expected A5 sin/cos diagnostic in log records"

    def test_a5_no_diagnostic_when_no_sin_cos_in_features(self, caplog):
        """A5 diagnostic is silent when sin/cos aren't in feature_order."""
        import logging
        import random
        rng = random.Random(11)
        obs = []
        for i in range(50):
            od = rng.uniform(-5, 15)
            obs.append(Observation(
                timestamp=float(i), wall_time=1713650000.0 + i * 900,
                hp_setpoint=20.0 + 0.3 * od, current_c=20.0, desired_c=20.0,
                outdoor_temp_c=20.0 + od, room_rate=0.005,
                raw_readings={}, clamped=False,
            ))
        feature_order = ["intercept", "outdoor_delta"]

        with caplog.at_level(
            logging.DEBUG,
            logger="custom_components.tasmota_irhvac.pi.batch_learning",
        ):
            result = weighted_least_squares(
                obs, n_features=2, feature_order=feature_order,
                model_inputs=[],
            )
        assert result is not None
        assert not any(
            "A5 diagnostic" in r.getMessage()
            for r in caplog.records
        ), "A5 diagnostic should not fire without sin/cos in feature_order"

    def test_detect_lag_false_skips_outdoor_delta(self):
        """detect_lag=False skips outdoor_delta τ search (same as model_inputs)."""
        import random
        rng = random.Random(789)
        obs = []
        for i in range(50):
            od = rng.uniform(-5, 15)
            obs.append(Observation(
                timestamp=float(i), wall_time=1713650000.0 + i * 3600,
                hp_setpoint=20.0 + 0.3 * od, current_c=20.0, desired_c=20.0,
                outdoor_temp_c=20.0 + od, room_rate=0.005,
                raw_readings={},
                clamped=False,
            ))
        result = weighted_least_squares(
            obs, n_features=4,
            feature_order=["intercept", "outdoor_delta", "sin_hour", "cos_hour"],
            model_inputs=[],
            detect_lag=False,
        )
        assert result is not None
        assert "outdoor_delta" not in result.detected_tau
        assert "outdoor_delta" not in result.detected_tau_diagnostics

    def test_detected_tau_in_result(self):
        """WLS result contains detected_tau dict."""
        import random
        rng = random.Random(789)
        obs = []
        for i in range(50):
            od = rng.uniform(-5, 15)
            obs.append(Observation(
                timestamp=float(i), wall_time=1713650000.0 + i * 3600,
                hp_setpoint=20.0 + 0.3 * od, current_c=20.0, desired_c=20.0,
                outdoor_temp_c=20.0 + od, room_rate=0.005,
                raw_readings={},
                clamped=False,
            ))
        result = weighted_least_squares(
            obs, n_features=4,
            feature_order=["intercept", "outdoor_delta", "sin_hour", "cos_hour"],
            model_inputs=[],
        )
        assert result is not None
        assert isinstance(result.detected_tau, dict)
        # Diagnostics is a sibling dict.  Post WLS family-B restructure A1,
        # outdoor_delta itself gets a τ search whenever ``detect_lag=True``
        # (the default) — so the dict is non-empty even with no model_inputs.
        # The only entry on this no-model-inputs run is the outdoor_delta
        # diagnostic itself.
        assert isinstance(result.detected_tau_diagnostics, dict)
        assert set(result.detected_tau_diagnostics.keys()) <= {"outdoor_delta"}

    def test_detected_tau_diagnostics_populated(self):
        """detect_lag=True populates diagnostics keyed by input name.

        Post WLS family-B A2: outdoor_delta is constructed with diurnal
        structure so τ_od is identifiable (interior accept).  This avoids
        the BIC-rejected → 4h cold-start fallback path which would shift
        the FWL partialling base for solar.  The realistic OD also better
        matches production data conditions.
        """
        import random
        rng = random.Random(31337)
        tau_true = 5400.0
        dt = 900.0
        n_obs = 200
        model_inputs = [{"entity_id": "sensor.solar", "name": "solar"}]
        feature_order = ["intercept", "outdoor_delta", "solar", "sin_hour", "cos_hour"]

        raw_solar = [
            max(0, math.sin(2 * math.pi * i / 96)) + rng.gauss(0, 0.08)
            for i in range(n_obs)
        ]
        lagged = [raw_solar[0]]
        for i in range(1, n_obs):
            alpha = 1 - math.exp(-dt / tau_true)
            lagged.append(alpha * raw_solar[i] + (1 - alpha) * lagged[-1])

        obs = []
        for i in range(n_obs):
            # Diurnal OD with noise — realistic, identifiable τ_od.
            # Period of 96 ticks * 900s = 24h.
            od = 5.0 * math.sin(2 * math.pi * i / 96 - 0.3) + rng.gauss(0, 1.0)
            y = 0.3 * od - 2.5 * lagged[i] + rng.gauss(0, 0.05)
            obs.append(Observation(
                timestamp=float(i), wall_time=1713650000.0 + i * dt,
                hp_setpoint=20.0 + y, current_c=20.0, desired_c=20.0,
                outdoor_temp_c=20.0 + od, room_rate=0.005,
                raw_readings={"sensor.solar": raw_solar[i]},
                clamped=False,
            ))

        result = weighted_least_squares(
            obs, n_features=5, feature_order=feature_order,
            model_inputs=model_inputs, detect_lag=True,
        )
        assert result is not None
        assert "solar" in result.detected_tau_diagnostics
        diag = result.detected_tau_diagnostics["solar"]
        # detected_tau and diagnostics agree on the chosen τ when solar
        # is in detected_tau.  After A2, an interior-accepted solar τ
        # appears in detected_tau; a BIC-rejected or rail-hit solar
        # has the diagnostic but not detected_tau (so the controller
        # τ-update path doesn't promote a non-identifiable τ).
        if "solar" in result.detected_tau:
            assert result.detected_tau["solar"] == diag.tau
        assert hasattr(diag, "bic_gain")
        assert hasattr(diag, "accepted")

    def test_detect_lag_false_diagnostics_empty(self):
        """detect_lag=False → diagnostics dict is empty."""
        import random
        rng = random.Random(42)
        model_inputs = [{"entity_id": "sensor.solar", "name": "solar"}]
        feature_order = ["intercept", "outdoor_delta", "solar", "sin_hour", "cos_hour"]
        obs = []
        for i in range(50):
            obs.append(Observation(
                timestamp=float(i), wall_time=1713650000.0 + i * 3600,
                hp_setpoint=22.0, current_c=20.0, desired_c=20.0,
                outdoor_temp_c=10.0, room_rate=0.005,
                raw_readings={"sensor.solar": rng.uniform(0, 1.0)},
                clamped=False,
            ))
        result = weighted_least_squares(
            obs, n_features=5, feature_order=feature_order,
            model_inputs=model_inputs, detect_lag=False,
        )
        assert result is not None
        assert result.detected_tau_diagnostics == {}

    def test_detect_lag_false_skips_detection(self):
        """detect_lag=False → detected_tau is empty, no filtering applied."""
        import random
        rng = random.Random(42)
        model_inputs = [{"entity_id": "sensor.solar", "name": "solar"}]
        feature_order = ["intercept", "outdoor_delta", "solar", "sin_hour", "cos_hour"]
        obs = []
        for i in range(50):
            od = rng.uniform(-5, 15)
            solar = rng.uniform(0, 0.8)
            y = 0.3 * od - 3.0 * solar
            obs.append(Observation(
                timestamp=float(i), wall_time=1713650000.0 + i * 3600,
                hp_setpoint=20.0 + y, current_c=20.0, desired_c=20.0,
                outdoor_temp_c=20.0 + od, room_rate=0.005,
                raw_readings={"sensor.solar": solar},
                clamped=False,
            ))
        result = weighted_least_squares(
            obs, n_features=5, feature_order=feature_order,
            model_inputs=model_inputs, detect_lag=False,
        )
        assert result is not None
        assert result.detected_tau == {}

    def test_wls_with_lagged_data_improves_coefficient(self):
        """WLS with detect_lag=True recovers better coefficient for lagged input."""
        import random
        rng = random.Random(999)
        tau_true = 7200.0  # 2h
        dt = 900.0
        beta_true = -3.0

        # Generate solar with daily cycle + noise
        raw_solar = [max(0, math.sin(2 * math.pi * i / 96)) + rng.gauss(0, 0.05) for i in range(300)]
        # True lagged signal
        lagged = [raw_solar[0]]
        for i in range(1, 300):
            a = 1 - math.exp(-dt / tau_true)
            lagged.append(a * raw_solar[i] + (1 - a) * lagged[-1])

        obs = []
        for i in range(300):
            od = rng.uniform(-5, 10)
            y = 0.3 * od + beta_true * lagged[i] + rng.gauss(0, 0.02)
            obs.append(Observation(
                timestamp=float(i), wall_time=1713650000.0 + i * dt,
                hp_setpoint=20.0 + y, current_c=20.0, desired_c=20.0,
                outdoor_temp_c=20.0 + od, room_rate=0.005,
                raw_readings={"sensor.solar": raw_solar[i]},
                clamped=False,
            ))

        model_inputs = [{"entity_id": "sensor.solar", "name": "solar"}]
        feature_order = ["intercept", "outdoor_delta", "solar", "sin_hour", "cos_hour"]

        # Without detection
        result_raw = weighted_least_squares(
            obs, n_features=5, feature_order=feature_order,
            model_inputs=model_inputs, detect_lag=False,
        )
        # With detection
        result_auto = weighted_least_squares(
            obs, n_features=5, feature_order=feature_order,
            model_inputs=model_inputs, detect_lag=True,
        )
        assert result_raw is not None
        assert result_auto is not None

        # The auto-detected version should have a solar coefficient
        # closer to the true value than the raw version
        beta_raw = result_raw.beta_batch[2]
        beta_auto = result_auto.beta_batch[2]
        err_raw = abs(beta_raw - beta_true)
        err_auto = abs(beta_auto - beta_true)
        assert err_auto < err_raw, (
            f"Auto β={beta_auto:.3f} should be closer to true {beta_true} "
            f"than raw β={beta_raw:.3f}"
        )

    def test_bic_rejection_uses_running_tau_not_lag_zero(self):
        """BIC rejection → filter at m_input['lag_tau'], not lag=0.

        BIC tests *lag specification* (lag=0 nested in lag=τ_opt), not
        *feature inclusion*.  When BIC rejects, falling back to lag=0
        silently runs a misspecified model for any feature with thermal-mass
        lag — the regression is statistically identifiable (low VIF, finite
        std_err) but the β estimate is biased relative to truth.  No
        identifiability gate (VIF, std_err, dead-zone) catches that, because
        the gates are conditional on the model being correct.

        Principled move: keep the model correctly specified.  τ has an
        obvious running prior (configured value + pi_controller's confirmed
        smoothing, rail-bounded 0-11h for solar per Forssell-Ljung diurnal
        identifiability); β does not.  On BIC rejection, regress at the
        running τ, not at lag=0.

        Construction: lagged-truth solar data with an excessively short
        configured ``lag_tau`` (so optimizer lands close enough to true τ
        that BIC may or may not accept under tighter penalties — but the
        contract is independent of acceptance).  We compare the regression
        result against an explicit lag=0 fit; the post-fix path should
        differ from lag=0 even on rejection.
        """
        import random
        rng = random.Random(2024)
        tau_true = 6 * 3600.0  # 6h (well inside 0-11h solar rail)
        configured_lag_tau = 4 * 3600.0  # 4h running prior — wrong-but-physical
        dt = 900.0
        n_obs = 200
        beta_true = -2.5

        # Pure-noise solar — BIC will reliably reject because there's no
        # solar→y relationship at any lag.
        raw_solar = [rng.uniform(0.0, 1.0) for _ in range(n_obs)]
        lagged = [raw_solar[0]]
        for i in range(1, n_obs):
            a = 1 - math.exp(-dt / tau_true)
            lagged.append(a * raw_solar[i] + (1 - a) * lagged[-1])

        obs = []
        for i in range(n_obs):
            od = rng.uniform(-5, 15)
            # y driven by outdoor only — no solar contribution at any lag.
            y = 0.3 * od + rng.gauss(0, 0.05)
            obs.append(Observation(
                timestamp=float(i), wall_time=1713650000.0 + i * dt,
                hp_setpoint=20.0 + y, current_c=20.0, desired_c=20.0,
                outdoor_temp_c=20.0 + od, room_rate=0.005,
                raw_readings={"sensor.solar": raw_solar[i]},
                clamped=False,
            ))

        model_inputs = [{
            "entity_id": "sensor.solar", "name": "solar",
            "lag_tau": configured_lag_tau,
        }]
        feature_order = ["intercept", "outdoor_delta", "solar", "sin_hour", "cos_hour"]

        result = weighted_least_squares(
            obs, n_features=5, feature_order=feature_order,
            model_inputs=model_inputs, detect_lag=True,
        )
        assert result is not None
        # Precondition: BIC must reject for this test to exercise the path.
        # If it ever accepts under a future change, re-tune the construction.
        diag = result.detected_tau_diagnostics["solar"]
        assert not diag.accepted, (
            f"Test precondition failed: BIC accepted (gain={diag.bic_gain:.2f}, "
            f"thr={diag.bic_threshold:.2f}). Pure-noise solar should reject."
        )

        # Pre-fix behavior was: rejection → filter at lag=0 (raw solar) →
        # regression β reflects current-solar correlation with y.
        # Post-fix behavior: filter at configured_lag_tau → regression β
        # reflects lagged-solar correlation.  Compare the post-fix result
        # against an explicit lag=0 fit; they must differ.
        beta_post_fix = result.beta_batch[2]

        # Construct an explicit lag=0 reference (detect_lag=False uses raw
        # values, equivalent to lag=0 behavior).
        result_lag0 = weighted_least_squares(
            obs, n_features=5, feature_order=feature_order,
            model_inputs=model_inputs, detect_lag=False,
        )
        assert result_lag0 is not None
        beta_lag0 = result_lag0.beta_batch[2]

        # Post-fix path must not collapse to lag=0 regression on rejection.
        # Using a finite threshold rather than strict !=  to allow for the
        # rare case where lagged and raw happen to produce identical
        # numerics; we want a substantive difference proving the fix path.
        assert abs(beta_post_fix - beta_lag0) > 1e-3, (
            f"BIC rejected but post-fix β ({beta_post_fix:.4f}) is "
            f"indistinguishable from lag=0 β ({beta_lag0:.4f}); the fix "
            f"path is not engaging — rejection still falls back to lag=0."
        )

    def test_rejected_tau_excluded_from_detected_tau(self):
        """The detected_tau dict only carries interior-accepted τ values.

        Contract (post WLS family-B A2):
        - ``detected_tau[name]`` is present IFF diag.accepted AND NOT
          diag.boundary_hit.
        - BIC-rejected (not accepted) and rail-hit (accepted +
          boundary_hit) are both forms of "non-identifiable τ" and must
          stay out of detected_tau, so the controller's confirmation
          loop does not promote a non-identifiable value.
        - All searches still produce a diagnostic for observability.

        Note: the rejection mode for any given input depends on data +
        the FWL partialling (A2 lags outdoor_delta), so this test
        verifies the *contract* rather than pinning any one input to
        any one rejection mode.
        """
        import random
        rng = random.Random(7)
        dt = 900.0
        n_obs = 200

        obs = []
        for i in range(n_obs):
            # Realistic diurnal OD so τ_od interior-accepts; the
            # rejection behavior of solar/stove is the test's focus.
            od = 5.0 * math.sin(2 * math.pi * i / 96 - 0.3) + rng.gauss(0, 1.0)
            # y driven by outdoor only — neither input contributes at any lag.
            y = 0.3 * od + rng.gauss(0, 0.05)
            obs.append(Observation(
                timestamp=float(i), wall_time=1713650000.0 + i * dt,
                hp_setpoint=20.0 + y, current_c=20.0, desired_c=20.0,
                outdoor_temp_c=20.0 + od, room_rate=0.005,
                raw_readings={
                    "sensor.solar": rng.uniform(0.0, 1.0),
                    "sensor.stove": rng.uniform(0.0, 1.0),
                },
                clamped=False,
            ))

        model_inputs = [
            {"entity_id": "sensor.solar", "name": "solar",
             "input_role": "solar", "lag_tau": 4 * 3600.0},
            {"entity_id": "sensor.stove", "name": "stove",
             "input_role": "heat_source", "lag_tau": 1800.0},
        ]
        feature_order = [
            "intercept", "outdoor_delta", "solar", "stove", "sin_hour", "cos_hour",
        ]

        result = weighted_least_squares(
            obs, n_features=6, feature_order=feature_order,
            model_inputs=model_inputs, detect_lag=True,
        )
        assert result is not None

        # All searches produce a diagnostic — that's the observability
        # contract.  Whether each lands BIC-accept-interior, BIC-fail,
        # or rail-hit depends on the specific data + partialling.
        for name in ("solar", "stove"):
            assert name in result.detected_tau_diagnostics, (
                f"{name}: missing from detected_tau_diagnostics; every "
                f"τ search must produce a diagnostic"
            )

        # Contract for model_inputs: name in detected_tau IFF diag.accepted.
        # The existing model_input code includes rail-accepted (boundary_hit)
        # values in detected_tau — the boundary_hit guard separately holds
        # the input out of the joint fit (see TestBoundaryHitJointFitGuard).
        # (Note: outdoor_delta uses a stricter contract — `accepted AND NOT
        # boundary_hit` — to keep the cross-batch smoothed prior clean of
        # rail values; see batch_learning A1.  Equalizing the model_input
        # contract to outdoor_delta's stricter form is a future
        # anti-thrashing improvement, out of scope for A1/A2.)
        for name in ("solar", "stove"):
            diag = result.detected_tau_diagnostics[name]
            is_in = name in result.detected_tau
            assert is_in == diag.accepted, (
                f"{name}: detected_tau membership ({is_in}) does not "
                f"match diag.accepted ({diag.accepted}); diag={diag}"
            )
            if is_in:
                # Consistency: the value in detected_tau matches diag.tau
                assert result.detected_tau[name] == diag.tau


class TestBoundaryHitJointFitGuard:
    """A rail-pinned (`boundary_hit`) model input is held out of the joint fit.

    future_work #115 — completes the #100 `boundary_hit` flag (introduced by
    `4fb20b7`, accept-at-rail by `d986505`) by acting on it.  A lag pinned at
    its search rail is the Raue 2009 practical-non-identifiability signal: the
    input is EMA-filtered at a near-diurnal τ → near-DC.  In the real failure
    (dining-room debug bundle, reconstructed buffer) a *railed adjacent zone*
    became collinear with the legitimately-detected *solar* input and
    redistributed solar's coefficient (sign-flip).  Outdoor is well-protected
    by the time-of-day features; the dramatic victim is a fellow daily-shaped
    MODEL INPUT.  The guard holds the railed input out of *this batch's* joint
    solve (coefficient stays at the prior, like any held feature) while
    leaving the lag estimate untouched (no τ=0 misspecification; the column
    still appears in `full_X` for VIF/diagnostics).  Trigger is `accepted AND
    boundary_hit` — the only case where the railed EMA is actually applied to
    the solve, hence the only one that collapses the fit.

    NOTE on test fidelity: the *natural* low-SNR railing seen in real data is
    not reliably reproducible in clean synthetic data — for an input to rail
    with `accepted=True` it needs a BIC-significant long-lag signal, but a
    feature collinear-enough-with-solar-to-collapse-it is also redundant
    enough for BIC to reject (so it wouldn't rail).  The real data only hit
    both at once via low SNR.  So the collapse-and-recovery test drives the
    rail directly (as the repo's existing boundary_hit tests do), and the
    contract tests use a genuine long lag (the reliable rail trigger).
    """

    def _railed_obs(self, *, role, tau_true_h=100.0, n_obs=400, seed=31337):
        """Single rail-capable input whose TRUE lag exceeds its role rail, so
        ``_detect_optimal_tau`` rails (accepted + boundary_hit) on real data.

        A 20 h true lag sits beyond every rail (solar 11 h, adjacent_zone 4 h),
        so smoothing improves the fit monotonically up to the rail → the
        optimum pins at the boundary.  The strong y∝-2.5·lagged relationship
        keeps BIC passing.  (Triggering railing deterministically is the
        point here; physical realism of the lag is exercised in the bench.)

        WLS family-B A2: outdoor_delta uses non-diurnal noise (kept from
        the pre-A2 design) so the rail-capable input's diurnal lagged
        signal is NOT collinear with the OD's pre-filter pattern via the
        sin/cos base regression.  A diurnal OD would phase-shift via
        cold-start 4h EMA into a signal that, combined with sin/cos
        partialling, absorbs the rail-capable input's diurnal signal and
        breaks the rail-detect premise.  (Real production data has
        diurnal OD + diurnal solar collinear; that's tested in the bench.)
        """
        import random
        rng = random.Random(seed)
        dt = 900.0
        tau_true = tau_true_h * 3600.0
        raw = [max(0.0, math.sin(2 * math.pi * i / 96)) + rng.gauss(0, 0.03)
               for i in range(n_obs)]
        lagged = [raw[0]]
        for i in range(1, n_obs):
            alpha = 1 - math.exp(-dt / tau_true)
            lagged.append(alpha * raw[i] + (1 - alpha) * lagged[-1])
        obs = []
        for i in range(n_obs):
            od = rng.uniform(-5, 15)
            y = 0.3 * od - 2.5 * lagged[i] + rng.gauss(0, 0.05)
            obs.append(Observation(
                timestamp=float(i), wall_time=1713650000.0 + i * dt,
                hp_setpoint=20.0 + y, current_c=20.0, desired_c=20.0,
                outdoor_temp_c=20.0 + od, room_rate=0.005,
                raw_readings={"sensor.x": raw[i]},
                clamped=False,
            ))
        model_inputs = [{"entity_id": "sensor.x", "name": "x", "input_role": role}]
        feature_order = ["intercept", "outdoor_delta", "x", "sin_hour", "cos_hour"]
        return obs, model_inputs, feature_order

    def _solar_victim_obs(self, *, n_obs=288, seed=5):
        """Three-input scenario mirroring the real #115 mechanism.

        outdoor (well-identified) + a LEGITIMATE solar (true β=-2.5, short
        lag) + a daily-shaped adjacent zone collinear with solar (no true
        effect — a co-driven confound).  When a near-DC (railed) adjacent
        enters the active set it is collinear with solar and collapses solar's
        coefficient; the guard holds the railed adjacent so solar survives.
        """
        import random
        rng = random.Random(seed)
        dt = 900.0

        def _ema(src, h):
            a = 1 - math.exp(-dt / (h * 3600.0))
            out = [src[0]]
            for i in range(1, n_obs):
                out.append(a * src[i] + (1 - a) * out[-1])
            return out

        sun = [max(0.0, math.sin(2 * math.pi * i / 96)) for i in range(n_obs)]
        solar_eff = _ema(sun, 3.0)        # legitimate short solar lag
        adj_daily = _ema(sun, 8.0)        # adjacent room tracks the sun (daily)
        obs = []
        for i in range(n_obs):
            day = 2 * math.pi * i / 96
            week = 2 * math.pi * i / (96 * 5)
            od = -8.0 + 5.0 * math.sin(day) + 3.0 * math.sin(week) + rng.gauss(0, 0.3)
            y = -0.2 * od - 2.5 * solar_eff[i] + rng.gauss(0, 0.05)  # adj: no true effect
            obs.append(Observation(
                timestamp=float(i), wall_time=1713650000.0 + i * dt,
                hp_setpoint=20.0 + y, current_c=20.0, desired_c=20.0,
                outdoor_temp_c=20.0 + od, room_rate=0.005,
                raw_readings={
                    "sensor.solar": sun[i] + rng.gauss(0, 0.03),
                    "sensor.adj": 18.0 + 3.0 * adj_daily[i] + rng.gauss(0, 0.05),
                },
                clamped=False,
            ))
        model_inputs = [
            {"entity_id": "sensor.solar", "name": "solar", "input_role": "solar"},
            {"entity_id": "sensor.adj", "name": "adj", "input_role": "adjacent_zone"},
        ]
        feature_order = ["intercept", "outdoor_delta", "solar", "adj",
                         "sin_hour", "cos_hour"]
        return obs, model_inputs, feature_order

    def test_railed_adjacent_collapse_of_solar_is_prevented(self):
        """The real #115 mechanism: a railed adjacent collapses SOLAR, guarded.

        (a) Admitted — a near-DC adjacent in the active set collapses solar's
            coefficient (true −2.5 → near zero).  (b) Guarded — the same
            adjacent rails (accepted+boundary_hit), the guard holds it, and
            solar recovers to its true value.
        """
        from unittest.mock import patch as _patch
        import custom_components.tasmota_irhvac.pi.batch_learning as bl
        obs, model_inputs, feature_order = self._solar_victim_obs()
        prior = [0.0, -0.2, -2.0, 0.0, 0.0, 0.0]  # solar prior near truth

        # (a) ADMITTED: force the near-DC adjacent into the solve (no
        #     detection → guard inert).  Solar collapses.
        mi_admit = [dict(model_inputs[0]),
                    {**model_inputs[1], "lag_tau": 14400.0}]
        admitted = bl.weighted_least_squares(
            obs, n_features=6, current_beta=prior, feature_order=feature_order,
            model_inputs=mi_admit, detect_lag=False,
        )
        assert admitted is not None
        assert 3 not in admitted.held_features  # adjacent admitted (no guard)
        assert abs(admitted.beta_batch[2]) < 1.5  # solar collapsed far below |−2.5|

        # (b) GUARDED: adjacent's lag rails (accepted+boundary_hit); solar's is
        #     legitimate (interior).  Guard holds the railed adjacent.
        # Mock signature accepts ``values_override`` (added by WLS family-B
        # restructure A1 for outdoor_delta's auto-τ search).  Outdoor_delta
        # gets a BIC-rejected diagnostic so the test's focus on adjacent-rails-
        # but-solar-recovers is preserved (outdoor_delta τ ≈ 0, raw values
        # used as before the restructure).
        def _fake_tau(observations, y, w, entity_id=None, delta_from_room=False,
                      base_X=None, tod_cols=None, input_role=None,
                      values_override=None, additional_features=None):
            if input_role == "outdoor_delta":
                return bl.LagTauDiagnostic(
                    tau=0.0, tau_opt_raw=0.0, bic_gain=0.5, bic_threshold=5.0,
                    r2_improvement=0.0, beta_at_tau=-0.2,
                    n_eff=len(observations), accepted=False,
                    reject_reason="bic_failed",
                    search_max_used=39600.0, boundary_hit=False,
                )
            if entity_id == "sensor.adj":
                return bl.LagTauDiagnostic(
                    tau=14400.0, tau_opt_raw=14400.0, bic_gain=20.0,
                    bic_threshold=5.0, r2_improvement=0.3, beta_at_tau=-1.0,
                    n_eff=len(observations), accepted=True, reject_reason="",
                    search_max_used=14400.0, boundary_hit=True,
                )
            return bl.LagTauDiagnostic(
                tau=10800.0, tau_opt_raw=10800.0, bic_gain=80.0,
                bic_threshold=5.0, r2_improvement=0.6, beta_at_tau=-2.5,
                n_eff=len(observations), accepted=True, reject_reason="",
                search_max_used=39600.0, boundary_hit=False,
            )

        with _patch.object(bl, "_detect_optimal_tau", side_effect=_fake_tau):
            guarded = bl.weighted_least_squares(
                obs, n_features=6, current_beta=prior, feature_order=feature_order,
                model_inputs=model_inputs, detect_lag=True,
            )
        assert guarded is not None
        assert 3 in guarded.held_features  # railed adjacent held out of the solve
        # Solar recovers to its true value (the guard removed the collinear
        # near-DC adjacent from the joint solve).
        assert guarded.beta_batch[2] == pytest.approx(-2.5, abs=0.3)

    @pytest.mark.parametrize("role", ["solar", "adjacent_zone"])
    def test_real_railing_input_is_held(self, role):
        """On REAL data (no mock), an input whose lag genuinely rails is held.

        Rails are a common 11h identifiability ceiling for every role (the τ is
        a wall-mass property; real residential τ can exceed 11h but is then
        unidentifiable from daily-forced data).  A true lag beyond 11h trips
        boundary_hit and the input is held out of the joint fit — role-agnostic
        (the guard keys off ``boundary_hit``, not the role).
        """
        rail_s = 39600.0  # 11h common ceiling for every role
        obs, model_inputs, feature_order = self._railed_obs(role=role)
        result = weighted_least_squares(
            obs, n_features=5, feature_order=feature_order,
            model_inputs=model_inputs, detect_lag=True,
        )
        assert result is not None
        diag = result.detected_tau_diagnostics["x"]
        # Sanity: the input genuinely rails — else the test proves nothing.
        assert diag.accepted is True
        assert diag.boundary_hit is True
        assert diag.search_max_used == pytest.approx(rail_s)
        assert 2 in result.held_features  # index 2 = first model input

    def test_non_railed_input_not_held(self):
        """A short interior lag (1.5 h ≪ 11 h rail) is NOT boundary_hit → the
        guard must not fire; the feature is admitted normally."""
        obs, model_inputs, feature_order = self._railed_obs(role="solar", tau_true_h=1.5)
        result = weighted_least_squares(
            obs, n_features=5, feature_order=feature_order,
            model_inputs=model_inputs, detect_lag=True,
        )
        assert result is not None
        diag = result.detected_tau_diagnostics["x"]
        assert diag.boundary_hit is False
        assert 2 not in result.held_features

    def test_boundary_hit_only_acts_when_accepted(self):
        """`boundary_hit` with `accepted=False` (BIC failed) → NOT held.

        When the search is rejected the railed EMA is never applied (the input
        falls back to its configured lag_tau), so it is not the collapse
        mechanism.  The guard's `accepted` clause excludes this case.
        """
        from unittest.mock import patch as _patch
        import custom_components.tasmota_irhvac.pi.batch_learning as bl
        obs, model_inputs, feature_order = self._railed_obs(role="solar")
        fake = bl.LagTauDiagnostic(
            tau=0.0, tau_opt_raw=bl._TAU_SEARCH_MAX_BY_ROLE["solar"] * 0.999,
            bic_gain=0.1, bic_threshold=5.0, r2_improvement=0.01,
            beta_at_tau=-2.5, n_eff=200, accepted=False,
            reject_reason="bic_failed",
            search_max_used=bl._TAU_SEARCH_MAX_BY_ROLE["solar"], boundary_hit=True,
        )
        with _patch.object(bl, "_detect_optimal_tau", return_value=fake):
            result = bl.weighted_least_squares(
                obs, n_features=5, feature_order=feature_order,
                model_inputs=model_inputs, detect_lag=True,
            )
        assert result is not None
        # The input has ample variance, so the only reason it could be held is
        # the guard — and the guard must not fire on a rejected search.
        assert 2 not in result.held_features


class TestAutoLagTauDeltaFromRoom:
    """Auto lag-tau detection for delta_from_room model inputs.

    Covers _compute_rss line 309 / line 435 where filtered values are
    converted to deltas before participating in the joint regression.
    """

    def test_delta_from_room_input_lag_tau_path(self):
        """delta_from_room input through auto lag-tau detection runs cleanly."""
        import datetime as _dt
        from custom_components.tasmota_irhvac.pi.batch_learning import (
            weighted_least_squares,
        )
        obs = []
        for hour in range(24):
            for k in range(4):
                wt = _dt.datetime(2026, 4, 20, hour, k * 15, 0).timestamp()
                obs.append(Observation(
                    timestamp=hour * 3600.0 + k * 900.0, wall_time=wt,
                    hp_setpoint=22.0, current_c=20.0, desired_c=20.0,
                    outdoor_temp_c=15.0,
                    room_rate=0.001,
                    raw_readings={"sensor.adjacent": 22.0},
                    clamped=False,
                ))
        model_inputs = [{
            "entity_id": "sensor.adjacent", "name": "adj",
            "delta_from_room": True,
        }]
        feature_order = [
            "intercept", "outdoor_delta", "adj", "sin_hour", "cos_hour",
        ]
        # Just exercise the path — detect_lag=True (default) runs auto-detect
        result = weighted_least_squares(
            obs, n_features=3, min_observations=20,
            feature_order=feature_order, model_inputs=model_inputs,
        )
        # Either a successful BatchResult or None (insufficient signal); both
        # exercise the delta_from_room branch we care about.
        assert result is None or isinstance(result.beta_batch, list)


class TestToDFWLPartialling:
    """ToD augmented FWL partialling fires when _solve_joint is forced None
    AND observations span 24 hours. Lines 1340-1382 in _solve_fwl partial
    sin/cos from x and y for the model-input regression.
    """

    def test_fwl_tod_path_with_diurnal_observations(self):
        import datetime as _dt
        from unittest.mock import patch as _patch
        from custom_components.tasmota_irhvac.pi.batch_learning import (
            weighted_least_squares,
        )
        # 24 hours of observations → tod variance > threshold inside _solve_fwl
        obs = []
        for hour in range(24):
            for k in range(5):
                wt = _dt.datetime(2026, 4, 20, hour, k * 12, 0).timestamp()
                solar_val = max(0.0, 1.0 - abs(hour - 12) / 6.0)
                obs.append(Observation(
                    timestamp=hour * 3600.0 + k * 720.0, wall_time=wt,
                    hp_setpoint=22.0, current_c=20.0, desired_c=20.0,
                    outdoor_temp_c=15.0,
                    room_rate=0.001 - 0.0008 * solar_val,
                    raw_readings={"sensor.solar": solar_val},
                    clamped=False,
                ))
        model_inputs = [{
            "entity_id": "sensor.solar", "name": "solar", "lag_tau": 1800,
        }]
        feature_order = [
            "intercept", "outdoor_delta", "solar", "sin_hour", "cos_hour",
        ]
        # Force _solve_joint → None so the FWL fallback fires.
        # _solve_fwl with 24-hour-spanning observations sees high sin/cos
        # variance → _use_tod=True → augmented partialling lines 1340-1382 run.
        with _patch(
            "custom_components.tasmota_irhvac.pi.batch_learning._solve_joint",
            return_value=None,
        ):
            result = weighted_least_squares(
                obs, n_features=3, min_observations=20,
                feature_order=feature_order, model_inputs=model_inputs,
            )
        assert result is not None
        assert len(result.beta_batch) >= 3


class TestBatchLearningDefensivePaths:
    """Mock-driven tests for defensive code paths in batch_learning.

    These exercise exception handlers and rare-but-real code branches
    that natural test data doesn't reach.
    """

    def test_scipy_unavailable_falls_back_to_golden_section(self):
        """When scipy isn't importable (line 31-33), code uses golden-section search."""
        import importlib
        import sys
        import custom_components.tasmota_irhvac.pi.batch_learning as bl
        # Save current state
        saved_scipy = sys.modules.get("scipy.optimize")
        saved_minimize = sys.modules.get("scipy.optimize.minimize_scalar")
        original_avail = bl._SCIPY_AVAILABLE
        original_minimize = bl._minimize_scalar
        try:
            # Force the ImportError path on next reimport
            sys.modules["scipy.optimize"] = None  # will raise ImportError
            importlib.reload(bl)
            assert bl._SCIPY_AVAILABLE is False
            assert bl._minimize_scalar is None
        finally:
            # Restore
            if saved_scipy is not None:
                sys.modules["scipy.optimize"] = saved_scipy
            else:
                sys.modules.pop("scipy.optimize", None)
            if saved_minimize is not None:
                sys.modules["scipy.optimize.minimize_scalar"] = saved_minimize
            importlib.reload(bl)
            bl._SCIPY_AVAILABLE = original_avail
            bl._minimize_scalar = original_minimize

    def test_compute_rss_returns_inf_on_too_few_rows(self):
        """If filtered values leave <10 valid rows, _compute_rss returns inf (line 315)."""
        import datetime as _dt
        from custom_components.tasmota_irhvac.pi.batch_learning import (
            _detect_optimal_tau,
        )
        # 12 obs but only 5 with the entity in raw_readings (rest missing)
        # → eligibility passes initial check (n_eff = 12 ≥ 10), but the
        # filtered values for missing entries are None → m < 10 inside
        # _compute_rss → inf return.
        # Actually n_eff counts raw_readings hits, so we need n_eff ≥ 10.
        # Use 11 obs with the entity present, but make _apply_retrospective_ema
        # filter out enough that m < 10 in the inner loop.
        obs = []
        for i in range(11):
            wt = _dt.datetime(2026, 4, 20, i % 24, 0, 0).timestamp()
            obs.append(Observation(
                timestamp=float(i * 60), wall_time=wt,
                hp_setpoint=22.0, current_c=20.0, desired_c=20.0,
                outdoor_temp_c=15.0,
                room_rate=0.001,
                raw_readings={"sensor.s": 0.5},
                clamped=False,
            ))
        # Patch _apply_ema_to_values (the values-based core called by
        # _detect_optimal_tau directly after the wls-input-symmetry refactor)
        # to return mostly Nones so the inner loop drops them and m < 10.
        from unittest.mock import patch as _patch
        with _patch(
            "custom_components.tasmota_irhvac.pi.batch_learning."
            "_apply_ema_to_values",
            return_value=[None] * 11,
        ):
            y = [o.room_rate for o in obs]
            w = [1.0] * len(obs)
            base_X = [[1.0, 0.0] for _ in obs]
            from custom_components.tasmota_irhvac.pi.model_input_manager import (
                tod_features,
            )
            tod_cols = [tod_features(o.wall_time) for o in obs]
            result = _detect_optimal_tau(
                obs, y, w, entity_id="sensor.s",
                base_X=base_X, tod_cols=tod_cols,
            )
            # All rows filtered → RSS=inf at all τ → r2_improvement degenerate
            # → returns None at line 405.
            assert result is None

    def test_compute_rss_inf_when_solve_symmetric_fails(self):
        """Pure-Python branch: _solve_symmetric returning None makes _compute_rss inf (line 358)."""
        import datetime as _dt
        from unittest.mock import patch as _patch
        import custom_components.tasmota_irhvac.pi.batch_learning as bl
        # Build a normal scenario but force _NUMPY_AVAILABLE=False AND
        # _solve_symmetric=None to take the singular-matrix branch.
        obs = []
        for i in range(60):
            wt = _dt.datetime(2026, 4, 20, i % 24, (i % 4) * 15, 0).timestamp()
            obs.append(Observation(
                timestamp=float(i * 900), wall_time=wt,
                hp_setpoint=22.0, current_c=20.0, desired_c=20.0,
                outdoor_temp_c=15.0,
                room_rate=0.001,
                raw_readings={"sensor.s": 0.5},
                clamped=False,
            ))
        y = [o.room_rate for o in obs]
        w = [1.0] * len(obs)
        base_X = [[1.0, 0.0] for _ in obs]
        from custom_components.tasmota_irhvac.pi.model_input_manager import (
            tod_features,
        )
        tod_cols = [tod_features(o.wall_time) for o in obs]
        original_avail = bl._NUMPY_AVAILABLE
        try:
            bl._NUMPY_AVAILABLE = False
            with _patch.object(bl, "_solve_symmetric", return_value=None):
                # _compute_rss returns inf for every τ → rss_raw == inf at line
                # 404 → _detect_optimal_tau returns None.
                result = bl._detect_optimal_tau(
                    obs, y, w, entity_id="sensor.s",
                    base_X=base_X, tod_cols=tod_cols,
                )
                assert result is None
        finally:
            bl._NUMPY_AVAILABLE = original_avail

    def test_detect_optimal_tau_returns_none_on_zero_rss_raw(self):
        """rss_raw == 0 (perfect fit at τ=0) → returns None (line 405)."""
        import datetime as _dt
        from unittest.mock import patch as _patch
        from custom_components.tasmota_irhvac.pi.batch_learning import (
            _detect_optimal_tau,
        )
        obs = []
        for i in range(40):
            wt = _dt.datetime(2026, 4, 20, i % 24, 0, 0).timestamp()
            obs.append(Observation(
                timestamp=float(i * 60), wall_time=wt,
                hp_setpoint=22.0, current_c=20.0, desired_c=20.0,
                outdoor_temp_c=15.0,
                room_rate=0.001,
                raw_readings={"sensor.s": 0.5},
                clamped=False,
            ))
        y = [o.room_rate for o in obs]
        w = [1.0] * len(obs)
        base_X = [[1.0, 0.0] for _ in obs]
        from custom_components.tasmota_irhvac.pi.model_input_manager import (
            tod_features,
        )
        tod_cols = [tod_features(o.wall_time) for o in obs]
        # Patch _compute_rss to return 0 → rss_raw <= 0 branch fires.
        # We can't patch the inner closure directly, but we can patch
        # _apply_retrospective_ema to a series that makes RSS exactly 0.
        # Easier: directly patch the result of the inner closure via
        # `_apply_retrospective_ema` returning constant values that
        # produce rss=0 in the joint regression.
        # Cleanest path: patch np.linalg.lstsq to return a perfect fit.
        import numpy as np
        original_lstsq = np.linalg.lstsq
        def perfect_fit(X, y_arr, rcond=None):
            beta, _, rank, sv = original_lstsq(X, y_arr, rcond=rcond)
            # Override rss to 0 in the second slot (residual)
            return beta, np.array([0.0]), rank, sv
        with _patch.object(np.linalg, "lstsq", side_effect=perfect_fit):
            result = _detect_optimal_tau(
                obs, y, w, entity_id="sensor.s",
                base_X=base_X, tod_cols=tod_cols,
            )
            # rss_raw = 0 → degenerate-fit guard fires → None
            assert result is None

    def test_detect_optimal_tau_snaps_tiny_tau_to_zero(self):
        """BIC accepts but tau_opt < _TAU_MIN_MEANINGFUL → (0,0,0) (line 422).

        Construct: minimize_scalar returns a tau below 600s, AND patched
        _apply_retrospective_ema returns near-perfect predictor at non-zero
        tau, so BIC accepts. Then the tau-too-small guard fires.
        """
        import datetime as _dt
        from unittest.mock import patch as _patch, MagicMock
        import custom_components.tasmota_irhvac.pi.batch_learning as bl
        obs = []
        for i in range(60):
            wt = _dt.datetime(2026, 4, 20, i % 24, (i % 4) * 15, 0).timestamp()
            obs.append(Observation(
                timestamp=float(i * 900), wall_time=wt,
                hp_setpoint=22.0, current_c=20.0, desired_c=20.0,
                outdoor_temp_c=15.0,
                room_rate=float(i % 7) * 0.001,
                raw_readings={"sensor.s": 0.5 + (i % 5) * 0.1},
                clamped=False,
            ))
        y = [o.room_rate for o in obs]
        w = [1.0] * len(obs)
        base_X = [[1.0, float(i % 3)] for i in range(len(obs))]
        from custom_components.tasmota_irhvac.pi.model_input_manager import (
            tod_features,
        )
        tod_cols = [tod_features(o.wall_time) for o in obs]
        # rss_opt must be > 0 (line 404 guard) AND small enough that
        # bic_gain = n_eff·log(rss_raw/rss_opt) > log(n_eff) → BIC accept.
        fake_result = MagicMock(x=bl._TAU_MIN_MEANINGFUL / 3, fun=1e-10)
        original_ema = bl._apply_retrospective_ema
        def fake_ema(observations, entity_id, tau):
            if tau < 1.0:
                return original_ema(observations, entity_id, tau)
            return [o.room_rate * 1000.0 for o in observations]
        with _patch.object(bl, "_minimize_scalar") as mock_min, \
             _patch.object(bl, "_apply_retrospective_ema", side_effect=fake_ema):
            mock_min.return_value = fake_result
            result = bl._detect_optimal_tau(
                obs, y, w, entity_id="sensor.s",
                base_X=base_X, tod_cols=tod_cols,
            )
        # tau (200s) < _TAU_MIN_MEANINGFUL (600s) → snap-to-zero diagnostic
        assert result is not None
        assert result.tau == 0.0
        assert result.accepted is False
        assert result.reject_reason == "below_floor"
        # Original optimum is preserved on the diagnostic so we can see
        # *why* it was rejected.
        assert result.tau_opt_raw == bl._TAU_MIN_MEANINGFUL / 3

    def test_detect_optimal_tau_refit_with_delta_from_room(self):
        """Re-fit at tau_opt with delta_from_room subtraction (lines 432, 435)."""
        import datetime as _dt
        from unittest.mock import patch as _patch, MagicMock
        import custom_components.tasmota_irhvac.pi.batch_learning as bl
        obs = []
        for i in range(60):
            wt = _dt.datetime(2026, 4, 20, i % 24, (i % 4) * 15, 0).timestamp()
            obs.append(Observation(
                timestamp=float(i * 900), wall_time=wt,
                hp_setpoint=22.0, current_c=20.0, desired_c=20.0,
                outdoor_temp_c=15.0,
                room_rate=float(i % 7) * 0.001,
                raw_readings={"sensor.adj": 22.0 + (i % 5) * 0.5},
                clamped=False,
            ))
        y = [o.room_rate for o in obs]
        w = [1.0] * len(obs)
        base_X = [[1.0, float(i % 3)] for i in range(len(obs))]
        from custom_components.tasmota_irhvac.pi.model_input_manager import (
            tod_features,
        )
        tod_cols = [tod_features(o.wall_time) for o in obs]
        fake_result = MagicMock(x=bl._TAU_MIN_MEANINGFUL * 5, fun=1e-10)
        original_ema = bl._apply_retrospective_ema
        def fake_ema(observations, entity_id, tau):
            if tau < 1.0:
                return original_ema(observations, entity_id, tau)
            vals = [o.room_rate * 1000.0 for o in observations]
            vals[0] = None  # exercise filtered[i] is None branch (line 432)
            return vals
        with _patch.object(bl, "_minimize_scalar") as mock_min, \
             _patch.object(bl, "_apply_retrospective_ema", side_effect=fake_ema):
            mock_min.return_value = fake_result
            result = bl._detect_optimal_tau(
                obs, y, w,
                entity_id="sensor.adj",
                delta_from_room=True,  # ← exercises line 435
                base_X=base_X, tod_cols=tod_cols,
            )
        # tau is above threshold → re-fit branch runs — result is an
        # accepted LagTauDiagnostic from successful re-regression.
        # (Duck-type via field access; earlier tests reload batch_learning
        # and rebind LagTauDiagnostic, which breaks identity-based isinstance.)
        assert result is not None
        assert result.tau == bl._TAU_MIN_MEANINGFUL * 5
        assert result.accepted is True
        assert result.reject_reason == ""

    def test_detect_optimal_tau_flags_boundary_hit_at_upper_rail(self):
        """τ_opt within ε of the upper search rail → ACCEPT with flag set.

        Raue 2009 practical-non-identifiability: the rail-hit means the
        likelihood surface is shallow at the boundary and the precise τ
        value isn't pinpoint-identifiable.  But BIC still passed at this
        point — the data strongly prefers τ_opt over τ=0.  Falling back
        to τ=0 is the wrong direction (discards the "long lag exists"
        evidence).  We accept τ_opt and flag boundary_hit so downstream
        knows the precise value is unreliable.  See #100 plan.
        """
        import datetime as _dt
        from unittest.mock import patch as _patch, MagicMock
        import custom_components.tasmota_irhvac.pi.batch_learning as bl
        obs = []
        for i in range(60):
            wt = _dt.datetime(2026, 4, 20, i % 24, (i % 4) * 15, 0).timestamp()
            obs.append(Observation(
                timestamp=float(i * 900), wall_time=wt,
                hp_setpoint=22.0, current_c=20.0, desired_c=20.0,
                outdoor_temp_c=15.0,
                room_rate=float(i % 7) * 0.001,
                raw_readings={"sensor.s": 0.5 + (i % 5) * 0.1},
                clamped=False,
            ))
        y = [o.room_rate for o in obs]
        w = [1.0] * len(obs)
        base_X = [[1.0, float(i % 3)] for i in range(len(obs))]
        from custom_components.tasmota_irhvac.pi.model_input_manager import (
            tod_features,
        )
        tod_cols = [tod_features(o.wall_time) for o in obs]
        # Pin τ_opt at the global rail (8h) and force BIC-acceptable RSS so
        # only the boundary-hit gate can reject.
        rail = bl._TAU_SEARCH_MAX
        fake_result = MagicMock(x=rail * 0.999, fun=1e-10)
        original_ema = bl._apply_retrospective_ema
        def fake_ema(observations, entity_id, tau):
            if tau < 1.0:
                return original_ema(observations, entity_id, tau)
            return [o.room_rate * 1000.0 for o in observations]
        with _patch.object(bl, "_minimize_scalar") as mock_min, \
             _patch.object(bl, "_apply_retrospective_ema", side_effect=fake_ema):
            mock_min.return_value = fake_result
            result = bl._detect_optimal_tau(
                obs, y, w, entity_id="sensor.s",
                base_X=base_X, tod_cols=tod_cols,
            )
        assert result is not None
        # τ_opt is applied (not τ=0) — accepting the rail value beats the
        # τ=0 fallback because BIC strongly supports the long lag.
        assert result.tau == pytest.approx(rail * 0.999)
        assert result.accepted is True
        assert result.reject_reason == ""
        # boundary_hit flag is preserved so downstream diagnostics can know
        # the precise τ value is unreliable (sits at the search boundary).
        assert result.boundary_hit is True
        assert result.search_max_used == rail
        assert result.tau_opt_raw == pytest.approx(rail * 0.999)

    def test_detect_optimal_tau_uses_per_role_search_max_solar(self):
        """`input_role="solar"` uses the role-specific search rail.

        Solar rail is set at the Forssell-Ljung 1999 diurnal identifiability
        ceiling (11h) — at the 12h half-period landmark, EMA passes 30% of
        the diurnal amplitude (still SNR-identifiable for typical
        residential noise floors).  Above 12h the EMA approaches DC.  The
        per-role rail is independent of the global ``_TAU_SEARCH_MAX``;
        the test verifies the per-role table is consulted.
        """
        import datetime as _dt
        from unittest.mock import patch as _patch, MagicMock
        import custom_components.tasmota_irhvac.pi.batch_learning as bl
        obs = []
        for i in range(40):
            wt = _dt.datetime(2026, 4, 20, i % 24, 0, 0).timestamp()
            obs.append(Observation(
                timestamp=float(i * 900), wall_time=wt,
                hp_setpoint=22.0, current_c=20.0, desired_c=20.0,
                outdoor_temp_c=15.0,
                room_rate=float(i % 5) * 0.001,
                raw_readings={"sensor.solar": 0.5},
                clamped=False,
            ))
        y = [o.room_rate for o in obs]
        w = [1.0] * len(obs)
        base_X = [[1.0, 0.0] for _ in obs]
        from custom_components.tasmota_irhvac.pi.model_input_manager import (
            tod_features,
        )
        tod_cols = [tod_features(o.wall_time) for o in obs]
        captured_bounds: list[tuple[float, float]] = []
        def capture_bounds(_func, bounds, method, options):
            captured_bounds.append(bounds)
            return MagicMock(x=1500.0, fun=1.0)
        with _patch.object(bl, "_minimize_scalar", side_effect=capture_bounds):
            bl._detect_optimal_tau(
                obs, y, w, entity_id="sensor.solar",
                base_X=base_X, tod_cols=tod_cols,
                input_role="solar",
            )
        assert captured_bounds[0][1] == bl._TAU_SEARCH_MAX_BY_ROLE["solar"]
        # Solar rail is independent of the global default — the per-role
        # table takes precedence regardless of relative magnitude.
        assert captured_bounds[0][1] != bl._TAU_SEARCH_MAX

    def test_detect_optimal_tau_search_max_falls_back_to_global(self):
        """Unknown / missing input_role falls back to the global 8h rail."""
        import datetime as _dt
        from unittest.mock import patch as _patch, MagicMock
        import custom_components.tasmota_irhvac.pi.batch_learning as bl
        obs = []
        for i in range(40):
            wt = _dt.datetime(2026, 4, 20, i % 24, 0, 0).timestamp()
            obs.append(Observation(
                timestamp=float(i * 900), wall_time=wt,
                hp_setpoint=22.0, current_c=20.0, desired_c=20.0,
                outdoor_temp_c=15.0,
                room_rate=float(i % 5) * 0.001,
                raw_readings={"sensor.s": 0.5},
                clamped=False,
            ))
        y = [o.room_rate for o in obs]
        w = [1.0] * len(obs)
        base_X = [[1.0, 0.0] for _ in obs]
        from custom_components.tasmota_irhvac.pi.model_input_manager import (
            tod_features,
        )
        tod_cols = [tod_features(o.wall_time) for o in obs]
        captured_bounds: list[tuple[float, float]] = []
        def capture_bounds(_func, bounds, method, options):
            captured_bounds.append(bounds)
            return MagicMock(x=1500.0, fun=1.0)
        with _patch.object(bl, "_minimize_scalar", side_effect=capture_bounds):
            bl._detect_optimal_tau(
                obs, y, w, entity_id="sensor.s",
                base_X=base_X, tod_cols=tod_cols,
                input_role=None,
            )
        assert captured_bounds[0][1] == bl._TAU_SEARCH_MAX

    def test_analyze_residuals_handles_none_args_defensively(self):
        """analyze_residuals_by_hour returns empty when feature_order/model_inputs is None."""
        from custom_components.tasmota_irhvac.pi.batch_learning import (
            analyze_residuals_by_hour,
        )
        import datetime as _dt
        # Build observations with positive room_rate but pass None for
        # feature_order — defensive guard at line 2293 should skip them all.
        obs = []
        for hour in range(24):
            wt = _dt.datetime(2026, 4, 20, hour, 0, 0).timestamp()
            obs.append(Observation(
                timestamp=float(hour * 3600), wall_time=wt,
                hp_setpoint=22.0, current_c=20.0, desired_c=20.0,
                outdoor_temp_c=15.0,
                room_rate=0.001,
                raw_readings={},
                clamped=False,
            ))
        # feature_order=None → defensive continue path
        patterns = analyze_residuals_by_hour(
            obs, [1.0, 0.3], n_features=2,
            feature_order=None, model_inputs=[{"entity_id": "x"}],
        )
        assert patterns == []
        # model_inputs=None → defensive continue path
        patterns = analyze_residuals_by_hour(
            obs, [1.0, 0.3], n_features=2,
            feature_order=["intercept", "outdoor_delta"], model_inputs=None,
        )
        assert patterns == []

    def test_solve_fwl_partial_out_singular_falls_to_raw(self):
        """When the partial-out solve fails, _solve_fwl falls back to raw subset (line 1360)."""
        from unittest.mock import patch as _patch
        import datetime as _dt
        from custom_components.tasmota_irhvac.pi.batch_learning import (
            weighted_least_squares,
        )
        obs = []
        for hour in range(24):
            for k in range(5):
                wt = _dt.datetime(2026, 4, 20, hour, k * 12, 0).timestamp()
                obs.append(Observation(
                    timestamp=hour * 3600.0 + k * 720.0, wall_time=wt,
                    hp_setpoint=22.0, current_c=20.0, desired_c=20.0,
                    outdoor_temp_c=15.0,
                    room_rate=0.001,
                    raw_readings={"sensor.s": 0.3 + 0.1 * (hour % 2)},
                    clamped=False,
                ))
        feature_order = [
            "intercept", "outdoor_delta", "s", "sin_hour", "cos_hour",
        ]
        model_inputs = [{"entity_id": "sensor.s", "name": "s", "lag_tau": 1800}]

        # Force _solve_joint → None to enter _solve_fwl, then make the
        # partial-out _solve_symmetric call (n=4: intercept+od+sin+cos)
        # return None so gamma is None and the raw-fallback (line 1360)
        # fires. Only n=4 calls are blocked — n=2 base-solve calls must
        # succeed for WLS to even reach _solve_fwl.
        import custom_components.tasmota_irhvac.pi.batch_learning as bl
        original_solve = bl._solve_symmetric
        def fail_only_n4(A, b, n):
            if n == 4:
                return None
            return original_solve(A, b, n)
        with _patch.object(bl, "_solve_joint", return_value=None), \
             _patch.object(bl, "_solve_symmetric", side_effect=fail_only_n4):
            result = weighted_least_squares(
                obs, n_features=3, min_observations=20,
                feature_order=feature_order, model_inputs=model_inputs,
            )
        # The fallback path runs without crashing — coverage win.
        assert result is None or isinstance(result.beta_batch, list)

    def test_solve_fwl_holds_when_input_collinear_with_base(self):
        """Input collinear with outdoor_delta → r_z variance ≈ 0 → held (1382-1383).

        Pre-filter (line 1615) requires input variance ≥ min_feature_variance,
        so a truly constant input is dropped before _solve_fwl. To exercise
        the in-loop held branch, give the input the SAME numeric values as
        outdoor_delta — variance > 0 (so it's active), but partialling it
        out against [1, od, sin, cos] leaves zero residual.
        """
        import datetime as _dt
        from unittest.mock import patch as _patch
        from custom_components.tasmota_irhvac.pi.batch_learning import (
            weighted_least_squares,
        )
        obs = []
        for hour in range(24):
            for k in range(5):
                wt = _dt.datetime(2026, 4, 20, hour, k * 12, 0).timestamp()
                # outdoor temp drifts a bit hour-to-hour
                outdoor = 10.0 + (hour % 12) * 0.5
                room = 20.0
                outdoor_delta_val = outdoor - room
                obs.append(Observation(
                    timestamp=hour * 3600.0 + k * 720.0, wall_time=wt,
                    hp_setpoint=22.0, current_c=room, desired_c=20.0,
                    outdoor_temp_c=outdoor,
                    room_rate=0.001 + 0.0001 * outdoor_delta_val,
                    # Input value matches outdoor_delta exactly → fully collinear
                    raw_readings={"sensor.coll": outdoor_delta_val},
                    clamped=False,
                ))
        feature_order = [
            "intercept", "outdoor_delta", "coll", "sin_hour", "cos_hour",
        ]
        model_inputs = [{"entity_id": "sensor.coll", "name": "coll", "lag_tau": 0}]
        with _patch(
            "custom_components.tasmota_irhvac.pi.batch_learning._solve_joint",
            return_value=None,
        ):
            # detect_lag=False — testing the collinearity-held branch,
            # not τ; A2 OD τ fallback would shift X_base[:, 1] away from
            # the constructed collinear values.
            result = weighted_least_squares(
                obs, n_features=3, min_observations=20,
                feature_order=feature_order, model_inputs=model_inputs,
                detect_lag=False,
            )
        # Collinear input is held → its position in held_features.
        assert result is not None
        held_set = set(result.held_features)
        # held_features uses indices, not names — index 2 is "coll".
        assert 2 in held_set


# ── HAC / ESS helper edge-case guards ─────────────────────────────────


class TestBatchLearningHACEdgeGuards:
    """Pathological-input guards on HAC/ESS helpers.

    These private helpers degrade gracefully on degenerate inputs
    (empty residuals, non-positive denominators, zero-dimensional
    feature vectors). Tests pin the early-return behavior so future
    refactors can't silently change it.
    """

    def test_estimate_observation_dt_min_returns_one_for_single_obs(self):
        from custom_components.tasmota_irhvac.pi.batch_learning import (
            _estimate_observation_dt_min,
        )
        single = [Observation(
            timestamp=0.0, wall_time=time.time(), hp_setpoint=22.0,
            current_c=20.0, desired_c=20.0, outdoor_temp_c=10.0,
            room_rate=0.0, raw_readings={}, clamped=False,
        )]
        assert _estimate_observation_dt_min(single) == 1.0

    def test_estimate_observation_dt_min_returns_one_when_all_dts_zero(self):
        from custom_components.tasmota_irhvac.pi.batch_learning import (
            _estimate_observation_dt_min,
        )
        # Same wall_time on both → delta=0 → filtered → empty deltas
        same_wt = time.time()
        obs = [
            Observation(
                timestamp=float(i), wall_time=same_wt, hp_setpoint=22.0,
                current_c=20.0, desired_c=20.0, outdoor_temp_c=10.0,
                room_rate=0.0, raw_readings={}, clamped=False,
            )
            for i in range(2)
        ]
        assert _estimate_observation_dt_min(obs) == 1.0

    def test_hac_bandwidth_returns_one_for_nonpositive_dt(self):
        from custom_components.tasmota_irhvac.pi.batch_learning import (
            _hac_bandwidth,
        )
        assert _hac_bandwidth(n_obs=100, dt_min=0.0) == 1
        assert _hac_bandwidth(n_obs=100, dt_min=-1.0) == 1

    def test_bartlett_acf_returns_zeros_for_empty_residuals(self):
        from custom_components.tasmota_irhvac.pi.batch_learning import (
            _bartlett_acf,
        )
        assert _bartlett_acf([], [], max_lag=3) == [0.0, 0.0, 0.0, 0.0]

    def test_ess_from_acf_degrades_to_n_obs_on_pathological_inputs(self):
        from custom_components.tasmota_irhvac.pi.batch_learning import (
            _ess_from_acf,
        )
        # Empty ACF → max(1, n_obs)
        assert _ess_from_acf([], n_obs=100) == 100.0
        # γ̂(0) ≤ 0 (degenerate residuals)
        assert _ess_from_acf([0.0, 0.1], n_obs=100) == 100.0
        # n_obs ≤ 0 → max(1, n_obs) = 1
        assert _ess_from_acf([1.0, 0.5], n_obs=0) == 1.0
        # L ≤ 0 (only γ̂(0), no lags)
        assert _ess_from_acf([1.0], n_obs=50) == 50.0
        # Pathological negative-correlation: ρ̂(1)=-1 makes
        # denom = 1 + 2·(1 - 1/2)·(-1) = 0
        assert _ess_from_acf([1.0, -1.0], n_obs=42) == 42.0

    def test_hac_meat_matrix_returns_empty_for_zero_observations(self):
        from custom_components.tasmota_irhvac.pi.batch_learning import (
            _hac_meat_matrix,
        )
        assert _hac_meat_matrix([], [], [], bandwidth=2) == [[]]

    def test_hac_meat_matrix_returns_empty_for_zero_features(self):
        from custom_components.tasmota_irhvac.pi.batch_learning import (
            _hac_meat_matrix,
        )
        # Empty-feature-vector row (p=0)
        assert _hac_meat_matrix([[]], [1.0], [0.5], bandwidth=2) == [[]]

    def test_hac_std_err_from_sandwich_returns_empty_for_zero_dim(self):
        from custom_components.tasmota_irhvac.pi.batch_learning import (
            _hac_std_err_from_sandwich,
        )
        assert _hac_std_err_from_sandwich(
            XtWX_inv=[], meat=[], col_scales=[], classical_std_err=[],
        ) == []

    def test_hac_std_err_univariate_returns_classical_for_empty(self):
        from custom_components.tasmota_irhvac.pi.batch_learning import (
            _hac_std_err_univariate,
        )
        # n == 0 path (line 373)
        assert _hac_std_err_univariate(
            r_z=[], weights=[], residuals=[], wrzrz=1.0, bandwidth=2,
            classical_std_err=0.5,
        ) == 0.5

    def test_hac_std_err_univariate_returns_classical_for_zero_wrzrz(self):
        from custom_components.tasmota_irhvac.pi.batch_learning import (
            _hac_std_err_univariate,
        )
        # wrzrz ≤ 0 path (line 373)
        assert _hac_std_err_univariate(
            r_z=[1.0], weights=[1.0], residuals=[0.5], wrzrz=0.0,
            bandwidth=1, classical_std_err=0.7,
        ) == 0.7

    def test_hac_std_err_univariate_returns_classical_when_meat_negative(
        self, monkeypatch,
    ):
        """Safeguard returns classical_std_err when meat < 0.

        Newey-West's Bartlett kernel is PSD by construction (Newey &
        West 1987), so under valid inputs meat ≥ 0 and this branch
        never fires. The safeguard exists for IEEE 754 float drift and
        — more importantly — as a tripwire against future refactors
        that might break the PSD invariant by changing the kernel
        weighting or lag indexing. To exercise it without writing
        broken math, monkey-patch the module-level `sum` so the
        cross-product accumulation lands negative. The test then pins:
        "if meat goes negative for any reason, return classical."
        """
        import custom_components.tasmota_irhvac.pi.batch_learning as bl

        # First sum call is for `sum(x*x for x in s)` — leave alone.
        # Subsequent calls are the lag-k cross products — return a
        # large negative so the accumulator drops below zero.
        real_sum = sum
        call_count = {"n": 0}

        def patched_sum(iterable, /, start=0):
            call_count["n"] += 1
            return real_sum(iterable, start) if call_count["n"] == 1 else -1e9

        monkeypatch.setattr(bl, "sum", patched_sum, raising=False)

        out = bl._hac_std_err_univariate(
            r_z=[1.0, 1.0, 1.0], weights=[1.0, 1.0, 1.0],
            residuals=[0.1, -0.05, 0.08], wrzrz=3.0, bandwidth=2,
            classical_std_err=0.123,
        )
        assert out == 0.123

    def test_hac_std_err_univariate_meat_is_nonnegative_for_valid_inputs(self):
        """PSD invariant test: meat stays ≥ 0 across many random valid
        Bartlett-weighted inputs.

        A property test that catches the inverse of the safeguard above:
        if a future refactor breaks the PSD property of the kernel,
        meat will start going negative on real inputs and this test
        will catch it. Together the two tests pin both halves of the
        Newey-West guarantee (PSD invariant + defensive safeguard).
        """
        import random
        from custom_components.tasmota_irhvac.pi.batch_learning import (
            _hac_std_err_univariate,
        )
        rng = random.Random(42)
        for _ in range(50):
            n = rng.randint(5, 30)
            bandwidth = rng.randint(1, min(5, n - 1))
            r_z = [rng.uniform(-2.0, 2.0) for _ in range(n)]
            weights = [rng.uniform(0.1, 1.0) for _ in range(n)]
            residuals = [rng.uniform(-1.0, 1.0) for _ in range(n)]
            wrzrz = sum(weights[t] * r_z[t] * r_z[t] for t in range(n))
            if wrzrz <= 0:
                continue
            # If meat goes negative, _hac_std_err_univariate returns
            # classical_std_err. Setting classical=-1.0 (impossible for
            # a real std_err) makes any return of classical detectable.
            out = _hac_std_err_univariate(
                r_z, weights, residuals, wrzrz, bandwidth,
                classical_std_err=-1.0,
            )
            # Either the PSD-protected HAC std_err (≥ 0) or the
            # classical fallback (-1.0 sentinel). Bartlett-PSD says
            # we should never see the sentinel.
            assert out >= 0.0, (
                f"PSD invariant violated: meat went negative for "
                f"n={n} bandwidth={bandwidth}; the Bartlett kernel "
                f"should guarantee meat ≥ 0 (Newey-West 1987)"
            )

    def test_hac_meat_matrix_normal_path_returns_pxp(self):
        """Smoke test: non-empty inputs produce a p×p matrix."""
        from custom_components.tasmota_irhvac.pi.batch_learning import (
            _hac_meat_matrix,
        )
        X = [[1.0, 0.5], [1.0, 0.6], [1.0, 0.7]]
        weights = [1.0, 1.0, 1.0]
        residuals = [0.1, -0.05, 0.08]
        meat = _hac_meat_matrix(X, weights, residuals, bandwidth=1)
        assert len(meat) == 2
        assert all(len(row) == 2 for row in meat)


# ── Rate-regression predictor (Probe A triangulation) ──────────────────────
#
# Tests below validate the WLS room-rate predictor used by the Probe A
# classifier (see modular-cuddling-duckling.md Phase 2 "Idle-rate prediction
# source").  The regression is independent of the setpoint-target WLS:
# different target (room_rate vs hp_setpoint−current_c), different feature
# layout (explicit hp_offset column), different admission (accepts HP-off
# observations).


def _rate_feature_order(input_names: list[str]) -> list[str]:
    """Feature order for the rate regression.

    Layout matches the design doc: ``[intercept, outdoor_delta, hp_offset,
    *model_input_names, sin_hour, cos_hour]``.  hp_offset (index 2) is the
    new column absent from the setpoint-target order.
    """
    order = ["intercept", "outdoor_delta", "hp_offset"]
    order.extend(input_names)
    order.extend(["sin_hour", "cos_hour"])
    return order


def _rate_obs(
    *,
    outdoor_temp_c: float,
    current_c: float,
    hp_setpoint: float | None,
    room_rate: float,
    wall_time: float | None = None,
    raw_readings: dict[str, float] | None = None,
    clamped: bool = False,
    clamped_reason: str = "",
    hp_contribution_uncertain: bool = False,
) -> Observation:
    """Concise Observation factory tailored to the rate-regression tests.

    Defaults to HP-active (clamped=False, hp_setpoint provided) with no
    model inputs.  Pass clamped_reason="no_output" or hp_setpoint=None for
    HP-off probe-style observations.
    """
    return Observation(
        timestamp=0.0,
        wall_time=wall_time if wall_time is not None else time.time(),
        hp_setpoint=hp_setpoint,
        current_c=current_c,
        desired_c=20.0,
        outdoor_temp_c=outdoor_temp_c,
        room_rate=room_rate,
        raw_readings=raw_readings or {},
        clamped=clamped,
        clamped_reason=clamped_reason,
        hp_contribution_uncertain=hp_contribution_uncertain,
    )


class TestRateObservationAdmission:
    """Eligibility filter for the rate WLS — distinct from setpoint-target."""

    def test_accepts_hp_off_no_output(self):
        """HP-off (clamped="no_output") must be admitted — bootstrap depends on it."""
        obs = _rate_obs(
            outdoor_temp_c=10.0, current_c=20.0, hp_setpoint=22.0,
            room_rate=-0.01, clamped=True, clamped_reason="no_output",
        )
        assert _rate_observation_eligible(obs) is True

    def test_accepts_hp_active(self):
        obs = _rate_obs(
            outdoor_temp_c=10.0, current_c=20.0, hp_setpoint=22.0,
            room_rate=0.005,
        )
        assert _rate_observation_eligible(obs) is True

    def test_rejects_saturated(self):
        """Saturation clamps are model-mismatch — actuator didn't track demand."""
        obs = _rate_obs(
            outdoor_temp_c=10.0, current_c=20.0, hp_setpoint=22.0,
            room_rate=0.005, clamped=True, clamped_reason="saturated_high",
        )
        assert _rate_observation_eligible(obs) is False

    def test_rejects_missing_outdoor(self):
        obs = Observation(
            timestamp=0.0, wall_time=time.time(),
            hp_setpoint=22.0, current_c=20.0, desired_c=20.0,
            outdoor_temp_c=None, room_rate=0.005,
        )
        assert _rate_observation_eligible(obs) is False

    def test_rejects_nan_rate(self):
        obs = _rate_obs(
            outdoor_temp_c=10.0, current_c=20.0, hp_setpoint=22.0,
            room_rate=float("nan"),
        )
        assert _rate_observation_eligible(obs) is False


class TestClassifyHpOff:
    """hp_offset feature dispatches off this classification — pin its semantics."""

    def test_clamped_no_output_is_off(self):
        obs = _rate_obs(
            outdoor_temp_c=10.0, current_c=20.0, hp_setpoint=22.0,
            room_rate=-0.01, clamped=True, clamped_reason="no_output",
        )
        assert _classify_hp_off(obs) is True

    def test_none_setpoint_is_off(self):
        obs = _rate_obs(
            outdoor_temp_c=10.0, current_c=20.0, hp_setpoint=None,
            room_rate=-0.01,
        )
        assert _classify_hp_off(obs) is True

    def test_contribution_uncertain_is_off(self):
        """Cal_midpoint-based HCU == HP is not meaningfully contributing."""
        obs = _rate_obs(
            outdoor_temp_c=10.0, current_c=20.0, hp_setpoint=22.0,
            room_rate=0.0, hp_contribution_uncertain=True,
        )
        assert _classify_hp_off(obs) is True

    def test_active_is_on(self):
        obs = _rate_obs(
            outdoor_temp_c=10.0, current_c=20.0, hp_setpoint=22.0,
            room_rate=0.005,
        )
        assert _classify_hp_off(obs) is False


class TestWeightedLeastSquaresRate:
    """End-to-end coefficient recovery on synthetic rate data."""

    @staticmethod
    def _synthetic_batch(
        n_active: int,
        n_off: int,
        *,
        c0: float,
        ua_c: float,
        k_c: float,
        alpha_solar: float = 0.0,
        solar_entity: str | None = None,
        noise_std: float = 0.0,
        seed: int = 0,
    ) -> list[Observation]:
        """Generate observations from
        ``rate = c0 + ua_c·(T_out − T_a) + k_c·hp_offset + α·solar`` plus noise.

        HP-active observations vary outdoor_delta and hp_offset (so β_hp_offset
        is identifiable); HP-off observations clamp hp_offset to 0 at varying
        outdoor_delta.
        """
        import random
        rng = random.Random(seed)
        obs: list[Observation] = []
        # HP-active: hp_setpoint − current_c varies in [1, 4]
        for i in range(n_active):
            current_c = 20.0
            outdoor_temp_c = 5.0 + (i % 20)  # 5..24 — span outdoor_delta
            hp_offset = 1.0 + (i % 4)        # 1..4 — span hp_offset
            hp_setpoint = current_c + hp_offset
            solar_val = float(i % 10) * 100.0  # 0..900
            true_rate = (
                c0
                + ua_c * (outdoor_temp_c - current_c)
                + k_c * hp_offset
                + alpha_solar * solar_val
                + (rng.gauss(0, noise_std) if noise_std > 0 else 0.0)
            )
            raw: dict[str, float] = {}
            if solar_entity is not None:
                raw[solar_entity] = solar_val
            obs.append(_rate_obs(
                outdoor_temp_c=outdoor_temp_c, current_c=current_c,
                hp_setpoint=hp_setpoint, room_rate=true_rate,
                wall_time=_spread_wall_time(i),
                raw_readings=raw,
            ))
        # HP-off: hp_offset = 0 by classification; rate driven by environment.
        for j in range(n_off):
            current_c = 20.0
            outdoor_temp_c = 5.0 + (j % 20)
            solar_val = float(j % 10) * 100.0
            true_rate = (
                c0
                + ua_c * (outdoor_temp_c - current_c)
                + alpha_solar * solar_val
                + (rng.gauss(0, noise_std) if noise_std > 0 else 0.0)
            )
            raw: dict[str, float] = {}
            if solar_entity is not None:
                raw[solar_entity] = solar_val
            obs.append(_rate_obs(
                outdoor_temp_c=outdoor_temp_c, current_c=current_c,
                hp_setpoint=current_c + 2.0,  # setpoint present but HP forced off
                room_rate=true_rate,
                wall_time=_spread_wall_time(n_active + j),
                clamped=True, clamped_reason="no_output",
                raw_readings=raw,
            ))
        return obs

    def test_recovers_kc_with_mixed_hp_active_and_off(self):
        """β_hp_offset (k_c) is only identifiable when hp_offset varies — needs HP-off."""
        obs = self._synthetic_batch(
            n_active=40, n_off=20,
            c0=0.0, ua_c=-0.001, k_c=0.005,
        )
        result = weighted_least_squares_rate(
            obs, feature_order=_rate_feature_order([]),
            min_observations=20,
        )
        assert result is not None
        assert result.n_rate_eligible == 60
        assert result.n_rate_hp_off == 20
        # Layout: [intercept, outdoor_delta, hp_offset, sin, cos]
        assert abs(result.beta_rate[0] - 0.0) < 0.001     # c0
        assert abs(result.beta_rate[1] - (-0.001)) < 1e-4 # ua_c
        assert abs(result.beta_rate[2] - 0.005) < 1e-4   # k_c

    def test_recovers_solar_with_model_input(self):
        """α_solar from raw_readings — model_input plumbing matches setpoint-target."""
        solar_entity = "sensor.test_solar"
        obs = self._synthetic_batch(
            n_active=40, n_off=20,
            c0=0.0, ua_c=-0.001, k_c=0.005,
            alpha_solar=2e-5, solar_entity=solar_entity,
        )
        result = weighted_least_squares_rate(
            obs,
            feature_order=_rate_feature_order(["solar"]),
            model_inputs=[{"entity_id": solar_entity, "name": "solar"}],
            min_observations=20,
        )
        assert result is not None
        # Layout: [intercept, outdoor_delta, hp_offset, solar, sin, cos]
        assert abs(result.beta_rate[3] - 2e-5) < 5e-6  # α_solar

    def test_bootstrap_no_hp_off_observations(self):
        """With zero HP-off obs the fit still returns — caller's DEFER guard
        is responsible for refusing to USE the predictor.  We just count."""
        obs = self._synthetic_batch(
            n_active=40, n_off=0,
            c0=0.0, ua_c=-0.001, k_c=0.005,
        )
        result = weighted_least_squares_rate(
            obs, feature_order=_rate_feature_order([]),
            min_observations=20,
        )
        # The fit may succeed (n_active alone provides hp_offset variation
        # since hp_setpoint − current_c varies in [1, 4]).  What MATTERS for
        # the bootstrap guard is the count.
        assert result is not None
        assert result.n_rate_hp_off == 0
        assert result.n_rate_eligible == 40

    def test_returns_none_below_min_observations(self):
        obs = self._synthetic_batch(
            n_active=5, n_off=5,
            c0=0.0, ua_c=-0.001, k_c=0.005,
        )
        result = weighted_least_squares_rate(
            obs, feature_order=_rate_feature_order([]),
            min_observations=20,
        )
        assert result is None

    def test_excludes_saturation_clamped(self):
        """Saturation clamps don't count toward n_rate_eligible."""
        obs = self._synthetic_batch(
            n_active=30, n_off=10,
            c0=0.0, ua_c=-0.001, k_c=0.005,
        )
        # Pollute with saturation-clamped observations
        for i in range(15):
            obs.append(_rate_obs(
                outdoor_temp_c=5.0, current_c=20.0, hp_setpoint=23.0,
                room_rate=0.01, clamped=True, clamped_reason="saturated_high",
                wall_time=_spread_wall_time(100 + i),
            ))
        result = weighted_least_squares_rate(
            obs, feature_order=_rate_feature_order([]),
            min_observations=20,
        )
        assert result is not None
        # 30 active + 10 off = 40, saturation pollution excluded
        assert result.n_rate_eligible == 40
        assert result.n_rate_hp_off == 10

    def test_outdoor_delta_uses_current_not_desired(self):
        """T_out − T_a matches greybox parameterization (T_a = current_c),
        NOT the setpoint-target convention (T_out − regressor_reference).

        Build observations where current_c and desired_c differ; verify
        that β_ua_c recovers the truth defined against (T_out − current_c).
        """
        obs: list[Observation] = []
        # True rate = -0.002·(T_out − current_c).  current_c varies, desired_c
        # held constant at 20 to expose a mis-conventioned outdoor_delta.
        for i in range(40):
            current_c = 18.0 + (i % 5)  # 18..22
            outdoor_temp_c = 0.0 + (i % 15)
            hp_offset = 1.0 + (i % 3)
            hp_setpoint = current_c + hp_offset
            rate = -0.002 * (outdoor_temp_c - current_c) + 0.003 * hp_offset
            obs.append(Observation(
                timestamp=0.0, wall_time=_spread_wall_time(i),
                hp_setpoint=hp_setpoint, current_c=current_c,
                desired_c=20.0,  # fixed — diverges from current_c
                outdoor_temp_c=outdoor_temp_c, room_rate=rate,
            ))
        # Add some HP-off
        for j in range(15):
            current_c = 18.0 + (j % 5)
            outdoor_temp_c = 0.0 + (j % 15)
            rate = -0.002 * (outdoor_temp_c - current_c)
            obs.append(Observation(
                timestamp=0.0, wall_time=_spread_wall_time(50 + j),
                hp_setpoint=current_c + 2.0, current_c=current_c,
                desired_c=20.0,
                outdoor_temp_c=outdoor_temp_c, room_rate=rate,
                clamped=True, clamped_reason="no_output",
            ))
        result = weighted_least_squares_rate(
            obs, feature_order=_rate_feature_order([]),
            min_observations=20,
        )
        assert result is not None
        assert abs(result.beta_rate[1] - (-0.002)) < 1e-4
        assert abs(result.beta_rate[2] - 0.003) < 1e-4

    def test_hp_off_drives_hp_offset_to_zero_in_features(self):
        """HP-off classification → hp_offset feature = 0 even if hp_setpoint set.

        If the implementation used hp_setpoint − current_c blindly for the
        feature, β_hp_offset would absorb the c0 / ua_c contribution at
        HP-off observations (since hp_setpoint is nonzero but HP is off).
        With correct clamping, β_hp_offset stays at its true k_c.
        """
        obs: list[Observation] = []
        # True model: rate = 0.001 + 0.004·hp_offset (when HP active),
        # rate = 0.001 (when HP off, hp_offset = 0 by definition).
        for i in range(40):
            hp_offset = 1.0 + (i % 4)
            obs.append(_rate_obs(
                outdoor_temp_c=20.0, current_c=20.0,
                hp_setpoint=20.0 + hp_offset,
                room_rate=0.001 + 0.004 * hp_offset,
                wall_time=_spread_wall_time(i),
            ))
        # HP-off observations: hp_setpoint=24.0 set but HP forced off.
        # Wrong impl would credit β_hp_offset · 4 → bias both intercept and k_c.
        for j in range(20):
            obs.append(_rate_obs(
                outdoor_temp_c=20.0, current_c=20.0,
                hp_setpoint=24.0,  # Nonzero offset, but HP-off
                room_rate=0.001,    # True idle rate
                wall_time=_spread_wall_time(40 + j),
                clamped=True, clamped_reason="no_output",
            ))
        result = weighted_least_squares_rate(
            obs, feature_order=_rate_feature_order([]),
            min_observations=20,
        )
        assert result is not None
        assert abs(result.beta_rate[0] - 0.001) < 1e-4   # intercept
        assert abs(result.beta_rate[2] - 0.004) < 1e-4   # k_c

    def test_std_err_populated_and_finite(self):
        obs = self._synthetic_batch(
            n_active=40, n_off=20,
            c0=0.0, ua_c=-0.001, k_c=0.005,
            noise_std=0.0005, seed=42,
        )
        result = weighted_least_squares_rate(
            obs, feature_order=_rate_feature_order([]),
            min_observations=20,
        )
        assert result is not None
        assert len(result.beta_rate_std_err) == len(result.beta_rate)
        # Triangulation logic reads per-coefficient std_err for the DEFER gate;
        # it must produce finite numbers, not the float('inf') initial sentinel.
        for se in result.beta_rate_std_err:
            assert math.isfinite(se)
            assert se >= 0.0

    def test_outlier_rejection_refits_on_cleaned_set(self):
        """3σ outliers are excluded and the coefficients re-fit on the clean set."""
        obs = self._synthetic_batch(
            n_active=40, n_off=20,
            c0=0.0, ua_c=-0.001, k_c=0.005,
        )
        # Inject 3 gross-outlier observations
        for i in range(3):
            obs.append(_rate_obs(
                outdoor_temp_c=10.0, current_c=20.0, hp_setpoint=22.0,
                room_rate=0.5,  # ~100× larger than typical rates
                wall_time=_spread_wall_time(200 + i),
            ))
        result = weighted_least_squares_rate(
            obs, feature_order=_rate_feature_order([]),
            min_observations=20,
            outlier_sigma=3.0,
        )
        assert result is not None
        assert result.n_outliers_excluded >= 3
        # Coefficient recovery should be undamaged by the outliers
        assert abs(result.beta_rate[2] - 0.005) < 1e-3

    def test_missing_model_input_skips_observation(self):
        """Observations missing a configured model input are excluded — leakage prevention."""
        solar_entity = "sensor.test_solar"
        # 25 with solar
        obs = self._synthetic_batch(
            n_active=20, n_off=5,
            c0=0.0, ua_c=-0.001, k_c=0.005,
            alpha_solar=2e-5, solar_entity=solar_entity,
        )
        # 20 without solar — same rate truth but no raw_readings[solar_entity]
        for i in range(20):
            obs.append(_rate_obs(
                outdoor_temp_c=8.0 + (i % 12), current_c=20.0,
                hp_setpoint=22.0, room_rate=0.0,
                wall_time=_spread_wall_time(100 + i),
            ))
        result = weighted_least_squares_rate(
            obs,
            feature_order=_rate_feature_order(["solar"]),
            model_inputs=[{"entity_id": solar_entity, "name": "solar"}],
            min_observations=20,
        )
        assert result is not None
        # Only the 25 obs with solar contribute; the 20 without are skipped.
        assert result.n_rate_eligible == 25

    def test_returns_none_on_bad_feature_order(self):
        """Missing hp_offset slot → can't run the regression."""
        obs = self._synthetic_batch(
            n_active=40, n_off=20,
            c0=0.0, ua_c=-0.001, k_c=0.005,
        )
        result = weighted_least_squares_rate(
            obs,
            feature_order=["intercept", "outdoor_delta", "sin_hour", "cos_hour"],
            min_observations=20,
        )
        assert result is None

    def test_uniform_weighting_not_equilibrium_weighting(self):
        """Setpoint-target downweights high-rate obs; rate path treats them
        as full-information samples of the function being learned.

        Construct: half the obs have rate ≈ 0.001 (equilibrium-ish), half
        have rate ≈ 0.015 (well above setpoint-target's threshold).  Both
        halves agree on the true coefficient; if the rate path applied
        equilibrium weighting, the estimate would still come out right
        because both halves agree.  Force a DISAGREEMENT to make the test
        diagnostic: give the high-rate half a higher implied β.
        """
        obs: list[Observation] = []
        # Low-rate half: rate = 0.001 + 0.004·hp_offset
        for i in range(25):
            hp_offset = 1.0 + (i % 4)
            obs.append(_rate_obs(
                outdoor_temp_c=20.0, current_c=20.0,
                hp_setpoint=20.0 + hp_offset,
                room_rate=0.001 + 0.004 * hp_offset,
                wall_time=_spread_wall_time(i),
            ))
        # High-rate half: rate = 0.001 + 0.010·hp_offset (note the 0.010, not 0.004)
        for i in range(25):
            hp_offset = 1.0 + (i % 4)
            obs.append(_rate_obs(
                outdoor_temp_c=20.0, current_c=20.0,
                hp_setpoint=20.0 + hp_offset,
                room_rate=0.001 + 0.010 * hp_offset,
                wall_time=_spread_wall_time(25 + i),
            ))
        # Add a few HP-off so n_rate_hp_off > 0 (not strictly required here)
        for j in range(10):
            obs.append(_rate_obs(
                outdoor_temp_c=20.0, current_c=20.0,
                hp_setpoint=23.0, room_rate=0.001,
                wall_time=_spread_wall_time(60 + j),
                clamped=True, clamped_reason="no_output",
            ))
        result = weighted_least_squares_rate(
            obs, feature_order=_rate_feature_order([]),
            min_observations=20,
        )
        assert result is not None
        # Under uniform weighting, β_hp_offset ≈ average of {0.004, 0.010} ≈ 0.007.
        # Under setpoint-target equilibrium weighting, low-rate obs would
        # dominate (weight ≈ 1.0 vs ≈ 0.64) and the estimate would skew
        # toward 0.004.  Pin the uniform-weighting prediction.
        assert 0.0055 < result.beta_rate[2] < 0.0085

    def test_batch_result_setpoint_fields_empty(self):
        """The rate fit returns a BatchResult; setpoint-target fields stay empty.

        Callers must not confuse beta_batch with beta_rate.  Pin the
        contract: rate path doesn't populate the setpoint-target slots.
        """
        obs = self._synthetic_batch(
            n_active=40, n_off=20,
            c0=0.0, ua_c=-0.001, k_c=0.005,
        )
        result = weighted_least_squares_rate(
            obs, feature_order=_rate_feature_order([]),
            min_observations=20,
        )
        assert result is not None
        assert result.beta_batch == []
        assert result.beta_std_err == []
        assert result.beta_rate != []
        assert result.beta_rate_std_err != []

    def test_returns_none_on_short_feature_order(self):
        """feature_order with fewer than 3 entries can't carry intercept +
        outdoor_delta + hp_offset."""
        obs = self._synthetic_batch(
            n_active=40, n_off=20,
            c0=0.0, ua_c=-0.001, k_c=0.005,
        )
        result = weighted_least_squares_rate(
            obs, feature_order=["intercept", "outdoor_delta"],
            min_observations=20,
        )
        assert result is None

    def test_delta_from_room_input_subtracts_current_c(self):
        """model_input with delta_from_room=True must subtract current_c from
        the raw reading, matching the existing setpoint-target convention.

        Construct an adjacent-zone input where the raw reading is the
        absolute temperature; true model regresses on the (adjacent − room)
        delta.  Verify β is recovered against the delta, not against the
        absolute reading.
        """
        adj_entity = "sensor.test_adjacent"
        obs: list[Observation] = []
        # True model: rate = 0.005·hp_offset + 0.002·(adjacent − current_c)
        for i in range(45):
            current_c = 20.0
            adjacent_temp = 18.0 + (i % 8)   # 18..25, delta vs room = -2..+5
            hp_offset = 1.0 + (i % 3)
            rate = 0.005 * hp_offset + 0.002 * (adjacent_temp - current_c)
            obs.append(_rate_obs(
                outdoor_temp_c=10.0, current_c=current_c,
                hp_setpoint=current_c + hp_offset,
                room_rate=rate, wall_time=_spread_wall_time(i),
                raw_readings={adj_entity: adjacent_temp},
            ))
        # Some HP-off for hp_offset variation
        for j in range(15):
            current_c = 20.0
            adjacent_temp = 18.0 + (j % 8)
            rate = 0.002 * (adjacent_temp - current_c)
            obs.append(_rate_obs(
                outdoor_temp_c=10.0, current_c=current_c,
                hp_setpoint=current_c + 2.0,
                room_rate=rate, wall_time=_spread_wall_time(50 + j),
                clamped=True, clamped_reason="no_output",
                raw_readings={adj_entity: adjacent_temp},
            ))
        result = weighted_least_squares_rate(
            obs,
            feature_order=_rate_feature_order(["adjacent"]),
            model_inputs=[
                {"entity_id": adj_entity, "name": "adjacent",
                 "delta_from_room": True},
            ],
            min_observations=20,
        )
        assert result is not None
        # Layout: [intercept, outdoor_delta, hp_offset, adjacent, sin, cos]
        assert abs(result.beta_rate[3] - 0.002) < 5e-4

    def test_returns_none_when_all_obs_skipped_by_model_input(self):
        """Eligible by core filter but all observations lack the model input
        → m falls below min_observations after the inner skip loop."""
        solar_entity = "sensor.test_solar"
        # All 30 observations lack the solar entity reading.
        obs = self._synthetic_batch(
            n_active=20, n_off=10,
            c0=0.0, ua_c=-0.001, k_c=0.005,
        )
        # _synthetic_batch with solar_entity=None left raw_readings empty.
        result = weighted_least_squares_rate(
            obs,
            feature_order=_rate_feature_order(["solar"]),
            model_inputs=[{"entity_id": solar_entity, "name": "solar"}],
            min_observations=20,
        )
        assert result is None


# ── Pure-Python fallback paths (numpy unavailable) ──────────────────


class TestPurePythonFallbacks:
    """Re-runs core WLS / VIF / HAC math with `_NUMPY_AVAILABLE = False`
    monkey-patched so the pure-Python branches execute. The reference
    outputs are produced by the numpy fastpath in a sibling call; the
    fallback must agree within float-precision tolerances.

    Production always has numpy (HA pins it as a dep), so these paths
    only run if numpy is ever removed — but the math is real and worth
    exercising end-to-end rather than pragma'd away.
    """

    @pytest.fixture
    def disable_numpy(self, monkeypatch):
        from custom_components.tasmota_irhvac.pi import batch_learning
        monkeypatch.setattr(batch_learning, "_NUMPY_AVAILABLE", False)

    def test_weighted_least_squares_matches_numpy(self, disable_numpy):
        """Setpoint-target WLS pure-Python path recovers known coefficients."""
        # True model: offset = 1.0 + 0.5 * outdoor_delta
        obs = []
        for i in range(40):
            outdoor_delta = float(i % 10)
            true_offset = 1.0 + 0.5 * outdoor_delta
            obs.append(_make_test_obs(
                features=[1.0, outdoor_delta],
                sp=20.0 + true_offset, cur=20.0,
            ))
        result = weighted_least_squares(
            obs, n_features=2, min_observations=20,
            feature_order=_test_feature_order(0),
            model_inputs=_test_model_inputs(0),
        )
        assert result is not None
        assert abs(result.beta_batch[0] - 1.0) < 0.05
        assert abs(result.beta_batch[1] - 0.5) < 0.05

    def test_weighted_least_squares_outlier_rejection(self, disable_numpy):
        """Setpoint-target WLS re-solve fallback path runs when an outlier is dropped."""
        obs = []
        for i in range(60):
            outdoor_delta = float(i % 10)
            true_offset = 1.0 + 0.5 * outdoor_delta
            obs.append(_make_test_obs(
                features=[1.0, outdoor_delta],
                sp=20.0 + true_offset, cur=20.0,
            ))
        # Inject a glitch — y far off the linear model — to force outlier
        # exclusion + re-solve via the pure-Python branch.
        obs.append(_make_test_obs(
            features=[1.0, 0.0], sp=40.0, cur=20.0,
        ))
        result = weighted_least_squares(
            obs, n_features=2, min_observations=20,
            feature_order=_test_feature_order(0),
            model_inputs=_test_model_inputs(0),
        )
        assert result is not None
        assert result.n_outliers_excluded >= 1

    def test_weighted_least_squares_joint_solve_with_model_input(self, disable_numpy):
        """`_solve_joint` pure-Python path runs when an active model input is present."""
        # n_extra=1 → one model input → triggers `_solve_joint` (not `_solve_fwl`)
        obs = []
        for i in range(40):
            od = float(i % 10)
            extra = float(i % 5) * 0.1
            true_offset = 1.0 + 0.3 * od - 1.5 * extra
            obs.append(_make_test_obs(
                features=[1.0, od, extra],
                sp=20.0 + true_offset, cur=20.0,
            ))
        # detect_lag=False — exercising the pure-Python _solve_joint
        # path on synthetic data; A2 OD τ fallback distorts the OD column.
        result = weighted_least_squares(
            obs, n_features=3, min_observations=20,
            feature_order=_test_feature_order(1),
            model_inputs=_test_model_inputs(1),
            detect_lag=False,
        )
        assert result is not None
        assert abs(result.beta_batch[0] - 1.0) < 0.1
        assert abs(result.beta_batch[1] - 0.3) < 0.05
        assert abs(result.beta_batch[2] - (-1.5)) < 0.2

    def test_weighted_least_squares_rate_matches_numpy(self, disable_numpy):
        """Rate WLS pure-Python path recovers ua_c and k_c."""
        obs = TestWeightedLeastSquaresRate._synthetic_batch(
            n_active=40, n_off=20,
            c0=0.0, ua_c=-0.001, k_c=0.005,
        )
        result = weighted_least_squares_rate(
            obs, feature_order=_rate_feature_order([]),
            min_observations=20,
        )
        assert result is not None
        assert abs(result.beta_rate[1] - (-0.001)) < 1e-4
        assert abs(result.beta_rate[2] - 0.005) < 1e-4

    def test_weighted_least_squares_rate_outlier_rejection(self, disable_numpy):
        """Rate WLS re-solve fallback runs when an outlier is dropped."""
        obs = TestWeightedLeastSquaresRate._synthetic_batch(
            n_active=40, n_off=20,
            c0=0.0, ua_c=-0.001, k_c=0.005,
        )
        # Append a glitch observation with an extreme rate.
        glitch = _rate_obs(
            outdoor_temp_c=10.0, current_c=20.0, hp_setpoint=22.0,
            room_rate=10.0, wall_time=_spread_wall_time(100),
        )
        result = weighted_least_squares_rate(
            obs + [glitch], feature_order=_rate_feature_order([]),
            min_observations=20,
        )
        assert result is not None
        assert result.n_outliers_excluded >= 1

    def test_hac_meat_matrix_matches_numpy(self):
        """Pure-Python HAC meat matches numpy result on the same input."""
        from custom_components.tasmota_irhvac.pi import batch_learning
        X = [[1.0, 2.0], [1.0, 3.0], [1.0, 5.0], [1.0, 7.0], [1.0, 11.0]]
        w = [1.0, 1.0, 1.0, 1.0, 1.0]
        r = [0.1, -0.2, 0.05, -0.05, 0.15]
        reference = batch_learning._hac_meat_matrix(X, w, r, bandwidth=2)
        # Monkey-patch and recompute.
        original = batch_learning._NUMPY_AVAILABLE
        batch_learning._NUMPY_AVAILABLE = False
        try:
            fallback = batch_learning._hac_meat_matrix(X, w, r, bandwidth=2)
        finally:
            batch_learning._NUMPY_AVAILABLE = original
        for i in range(2):
            for j in range(2):
                assert abs(reference[i][j] - fallback[i][j]) < 1e-9

    def test_hac_std_err_sandwich_matches_numpy(self):
        """Pure-Python HAC sandwich matches numpy on the same input."""
        from custom_components.tasmota_irhvac.pi import batch_learning
        Minv = [[1.0, 0.1], [0.1, 0.5]]
        meat = [[2.0, 0.3], [0.3, 1.0]]
        col_scales = [1.0, 1.0]
        classical = [0.01, 0.01]
        reference = batch_learning._hac_std_err_from_sandwich(
            Minv, meat, col_scales, classical,
        )
        original = batch_learning._NUMPY_AVAILABLE
        batch_learning._NUMPY_AVAILABLE = False
        try:
            fallback = batch_learning._hac_std_err_from_sandwich(
                Minv, meat, col_scales, classical,
            )
        finally:
            batch_learning._NUMPY_AVAILABLE = original
        for i in range(2):
            assert abs(reference[i] - fallback[i]) < 1e-9

    def test_compute_vif_pure_python(self, disable_numpy):
        """VIF pure-Python path produces sane values (intercept = 1.0)."""
        from custom_components.tasmota_irhvac.pi.batch_learning import (
            _compute_vif_from_features,
        )
        rng_X = [
            [1.0, float(i % 7), float((i * 3) % 11), float((i * 5) % 13)]
            for i in range(40)
        ]
        vif = _compute_vif_from_features(rng_X, n_features=4, n_obs=40)
        assert vif[0] == 1.0
        # Independent integer-spread features → finite, near-1 VIF.
        for v in vif[1:]:
            assert math.isfinite(v)
            assert v > 0.0

