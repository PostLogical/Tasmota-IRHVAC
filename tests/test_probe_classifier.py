"""Tests for the multi-signal probe analyzer (Probe A, future_work #138).

Covers three components of ``probe_classifier``:

1. ``predict_idle_rate_greybox`` — evaluates the greybox energy balance
   at probe-time conditions, with ``hp_offset_during_probe`` parameter
   for reduced-setpoint probes.  Rail / missing-std / cold-start guards
   + variance computation via diagonal-only delta method.
2. ``predict_idle_rate_wls`` — evaluates ``β_rate · feature_vector`` at
   probe-time conditions, with ``hp_offset_during_probe`` parameter
   for reduced-setpoint probes.  Bootstrap guard on
   ``n_rate_hp_off`` + feature-vector construction.
3. ``analyze_probe`` — multi-signal output: ``hp_excess`` (HP responsible
   / multiplicative), ``room_temp_net_change`` (additive primary —
   room continued worse during probe), ``non_hp_excess`` (additive
   sub-classification via predictor consensus, when available).

Tests are organized to pin **assumptions** baked into the math (per
[[project-138-phase2-decisions]] "Assumptions to test"), not just to
cover happy paths:

- HP excess detection when k_c_model is correct vs deliberately wrong
  (the assumption: k_c is reliable enough for hp_excess interpretation).
- Detection of co-occurring multiplicative + additive faults (must
  surface both, not collapse to one).
- Reduced-setpoint probe predictor evaluation (hp_offset != 0 path).
- Predictor disagreement gate suppresses non_hp_excess but does NOT
  block direct-measurement signals.
- Bootstrap guard on WLS rate fit.
- Rail guards on greybox parameters (including k_c when relevant).

Design: ``modular-cuddling-duckling.md`` Phase 2 (REVISED 2026-06-07
second-pass).
"""

from __future__ import annotations

import math

import pytest

from custom_components.tasmota_irhvac.pi.batch_learning import BatchResult
from custom_components.tasmota_irhvac.pi.greybox_observer import GreyboxResult
from custom_components.tasmota_irhvac.pi.probe_classifier import (
    DEFAULT_HP_EXCESS_THRESHOLD,
    DEFAULT_MAX_PREDICTOR_STD,
    DEFAULT_MIN_HP_OFF_OBSERVATIONS,
    DEFAULT_NON_HP_EXCESS_THRESHOLD,
    IdleRatePrediction,
    ProbeAnalysis,
    _form_consensus,
    analyze_probe,
    predict_idle_rate_greybox,
    predict_idle_rate_wls,
)


# ── Test fixtures ──────────────────────────────────────────────────────────


def _gb_result(
    *,
    c0: float = 0.0,
    ua_c: float = 0.005,
    k_c: float = 0.025,
    alpha_c: float = 0.05,
    std_c0: float = 0.0005,
    std_ua_c: float = 1e-4,
    std_k_c: float = 5e-4,
    std_alpha_c: float = 5e-3,
    n_observations: int = 1000,
    n_hp_on: int = 800,
    n_hp_off: int = 200,
) -> GreyboxResult:
    """GreyboxResult with non-railed defaults.

    Values selected to clear the 1%-of-bound-span rail tolerance for
    every parameter (UA_C_BOUNDS=(0.0002, 0.1) → 0.005 OK;
    ALPHA_C_BOUNDS=(0.0, 1.0) → 0.05 OK; K_C_BOUNDS=(0.001, 0.2) →
    0.025 OK).  Note priors assume normalized 0-1 solar — use small
    solar values in tests.
    """
    return GreyboxResult(
        n_observations=n_observations,
        n_hp_on=n_hp_on,
        n_hp_off=n_hp_off,
        c0=c0, ua_c=ua_c, k_c=k_c, alpha_c=alpha_c,
        tau_eff=1.0 / abs(ua_c) if ua_c != 0 else 0.0,
        residual_rms=0.002, cost=1.0, n_function_evals=10,
        param_std_err={
            "c0": std_c0, "ua_c": std_ua_c,
            "k_c": std_k_c, "alpha_c": std_alpha_c,
        },
    )


def _rate_feature_order(input_names: list[str] | None = None) -> list[str]:
    """Rate-regression feature layout matching weighted_least_squares_rate."""
    order = ["intercept", "outdoor_delta", "hp_offset"]
    order.extend(input_names or [])
    order.extend(["sin_hour", "cos_hour"])
    return order


def _batch_with_rate(
    *,
    beta_rate: list[float],
    beta_rate_std_err: list[float],
    n_rate_hp_off: int = 50,
    n_rate_eligible: int = 200,
) -> BatchResult:
    return BatchResult(
        n_total=0, n_eligible=0, beta_batch=[], beta_current=[],
        residual_rms=0.0, max_coeff_change_pct=0.0, recommend_update=False,
        beta_rate=beta_rate, beta_rate_std_err=beta_rate_std_err,
        n_rate_eligible=n_rate_eligible, n_rate_hp_off=n_rate_hp_off,
    )


# ── predict_idle_rate_greybox ──────────────────────────────────────────────


class TestPredictIdleRateGreyboxHpOffsetZero:
    """Full-HP-off probe path: hp_offset_during_probe=0 (default)."""

    def test_returns_none_for_missing_result(self):
        assert predict_idle_rate_greybox(
            None, t_out=5.0, t_a=20.0, solar=0.0,
        ) is None

    def test_evaluates_linear_combination(self):
        """Formula: y = c0 + ua_c·(T_out − T_a) + α_c·solar (no k_c term
        when hp_offset_during_probe=0)."""
        gb = _gb_result(c0=0.001, ua_c=0.002, alpha_c=0.05)
        pred = predict_idle_rate_greybox(gb, t_out=5.0, t_a=20.0, solar=0.5)
        assert pred is not None
        # Expected: 0.001 + 0.002·(5-20) + 0.05·0.5 = -0.004
        assert abs(pred.value - (-0.004)) < 1e-9

    def test_variance_excludes_k_c_when_offset_zero(self):
        """When hp_offset_during_probe=0, k_c·0 contributes 0 to value
        and k_c std_err contributes 0 to variance (regardless of k_c's
        own value).  Pin this so k_c uncertainty doesn't leak into the
        full-HP-off prediction."""
        gb = _gb_result(
            c0=0.001, ua_c=0.002, alpha_c=0.05,
            std_c0=0.0005, std_ua_c=1e-4, std_k_c=999.0,  # huge k_c std
            std_alpha_c=5e-3,
        )
        pred = predict_idle_rate_greybox(gb, t_out=5.0, t_a=20.0, solar=0.5)
        assert pred is not None
        # k_c std_err should NOT contribute when hp_offset=0
        expected_var = (
            (0.0005) ** 2
            + (15.0 ** 2) * (1e-4) ** 2
            + (0.5 ** 2) * (5e-3) ** 2
        )
        assert abs(pred.std_err - math.sqrt(expected_var)) < 1e-9

    def test_railed_c0_returns_none(self):
        from custom_components.tasmota_irhvac.pi.greybox_observer import (
            _BOUNDS_BY_NAME,
        )
        lo, hi = _BOUNDS_BY_NAME["c0"]
        gb = _gb_result(c0=hi - (hi - lo) * 0.001)
        pred = predict_idle_rate_greybox(gb, t_out=5.0, t_a=20.0, solar=0.0)
        assert pred is None

    def test_railed_k_c_OK_when_offset_zero(self):
        """k_c rail is NOT checked when hp_offset_during_probe=0
        (k_c·0 doesn't contribute to prediction; railed k_c doesn't
        corrupt the answer).  Pin this so full-HP-off probes stay
        functional even when k_c is unidentified."""
        from custom_components.tasmota_irhvac.pi.greybox_observer import (
            _BOUNDS_BY_NAME,
        )
        lo, hi = _BOUNDS_BY_NAME["k_c"]
        gb = _gb_result(k_c=hi - (hi - lo) * 0.001)  # k_c at rail
        pred = predict_idle_rate_greybox(gb, t_out=5.0, t_a=20.0, solar=0.5)
        assert pred is not None  # Should still work — k_c·0 = 0

    def test_missing_std_err_returns_none(self):
        gb = _gb_result()
        gb.param_std_err.pop("ua_c")
        pred = predict_idle_rate_greybox(gb, t_out=5.0, t_a=20.0, solar=0.0)
        assert pred is None


class TestPredictIdleRateGreyboxReducedProbe:
    """Reduced-setpoint probe path: hp_offset_during_probe != 0."""

    def test_includes_k_c_term_in_value(self):
        """At hp_offset=1.0, prediction includes k_c·1.0 term.  Setup:
        T_out=T_a (outdoor_delta=0) and solar=0 to cancel those terms;
        compare the k_c contribution against the c0 baseline."""
        gb = _gb_result(c0=0.001, ua_c=0.005, k_c=0.025, alpha_c=0.05)
        pred_hp_off = predict_idle_rate_greybox(
            gb, t_out=20.0, t_a=20.0, solar=0.0,
            hp_offset_during_probe=0.0,
        )
        pred_hp_on = predict_idle_rate_greybox(
            gb, t_out=20.0, t_a=20.0, solar=0.0,
            hp_offset_during_probe=1.0,
        )
        assert pred_hp_off is not None
        assert pred_hp_on is not None
        # Diff should be exactly k_c · 1.0 = 0.025
        assert abs((pred_hp_on.value - pred_hp_off.value) - 0.025) < 1e-9

    def test_includes_k_c_term_in_variance(self):
        """At hp_offset=1.0, k_c std_err contributes hp_offset²·σ_k_c²
        to the variance (delta-method diagonal-only).  Setup zeroes
        outdoor_delta and solar to isolate k_c's variance contribution;
        c0 std uses a tiny nonzero value (the production rail check
        rejects std=0 as physically suspect)."""
        gb = _gb_result(
            c0=0.001, ua_c=0.005, k_c=0.025, alpha_c=0.05,
            std_c0=1e-9, std_ua_c=1e-9, std_alpha_c=1e-9, std_k_c=1e-3,
        )
        pred = predict_idle_rate_greybox(
            gb, t_out=20.0, t_a=20.0, solar=0.0,
            hp_offset_during_probe=1.0,
        )
        assert pred is not None
        # Outdoor_delta=0 → ua_c term contributes 0² · σ² = 0 (regardless of σ).
        # Solar=0 → alpha_c term contributes 0.
        # c0 contributes (1e-9)² ≈ 0.
        # k_c contributes 1.0² · (1e-3)² = 1e-6 → std ≈ 1e-3.
        assert abs(pred.std_err - 1e-3) < 1e-6

    def test_railed_k_c_returns_none(self):
        """k_c rail IS checked when hp_offset_during_probe != 0."""
        from custom_components.tasmota_irhvac.pi.greybox_observer import (
            _BOUNDS_BY_NAME,
        )
        lo, hi = _BOUNDS_BY_NAME["k_c"]
        gb = _gb_result(k_c=hi - (hi - lo) * 0.001)
        pred = predict_idle_rate_greybox(
            gb, t_out=5.0, t_a=20.0, solar=0.5,
            hp_offset_during_probe=1.0,
        )
        assert pred is None

    def test_missing_k_c_std_returns_none(self):
        """When hp_offset != 0, k_c std_err is required."""
        gb = _gb_result()
        gb.param_std_err.pop("k_c")
        pred = predict_idle_rate_greybox(
            gb, t_out=5.0, t_a=20.0, solar=0.5,
            hp_offset_during_probe=1.0,
        )
        assert pred is None


# ── predict_idle_rate_wls ──────────────────────────────────────────────────


class TestPredictIdleRateWlsHpOffsetZero:
    def test_returns_none_for_missing_result(self):
        assert predict_idle_rate_wls(
            None, feature_order=_rate_feature_order(),
            t_out=5.0, t_a=20.0, raw_readings={},
            model_inputs=None, wall_time=1713650000.0,
        ) is None

    def test_evaluates_at_hp_offset_zero(self):
        """Default hp_offset_during_probe=0 → k_c·0 drops out, even if
        β_hp_offset coefficient is nonzero."""
        order = _rate_feature_order()
        # β_hp_offset = 0.025 — large, but should drop out at probe time
        beta = [0.001, -0.002, 0.025, 0.0, 0.0]
        result = _batch_with_rate(
            beta_rate=beta,
            beta_rate_std_err=[1e-4] * 5,
            n_rate_hp_off=50,
        )
        pred = predict_idle_rate_wls(
            result, feature_order=order,
            t_out=5.0, t_a=20.0, raw_readings={},
            model_inputs=None,
            wall_time=1713650000.0,
        )
        assert pred is not None
        from custom_components.tasmota_irhvac.pi.model_input_manager import (
            tod_features,
        )
        sin_h, cos_h = tod_features(1713650000.0)
        # k_c · 0 = 0; sin/cos coefficients = 0 → just intercept + outdoor
        expected = 0.001 + (-0.002) * (5.0 - 20.0)
        assert abs(pred.value - expected) < 1e-12

    def test_bootstrap_short_returns_none(self):
        order = _rate_feature_order()
        result = _batch_with_rate(
            beta_rate=[0.001, -0.002, 0.005, 0.0, 0.0],
            beta_rate_std_err=[1e-4] * 5,
            n_rate_hp_off=DEFAULT_MIN_HP_OFF_OBSERVATIONS - 1,
        )
        pred = predict_idle_rate_wls(
            result, feature_order=order,
            t_out=5.0, t_a=20.0, raw_readings={},
            model_inputs=None, wall_time=1713650000.0,
        )
        assert pred is None

    def test_returns_none_when_beta_rate_empty(self):
        result = _batch_with_rate(beta_rate=[], beta_rate_std_err=[])
        pred = predict_idle_rate_wls(
            result, feature_order=_rate_feature_order(),
            t_out=5.0, t_a=20.0, raw_readings={},
            model_inputs=None, wall_time=1713650000.0,
        )
        assert pred is None


class TestPredictIdleRateWlsReducedProbe:
    def test_includes_hp_offset_term_in_value(self):
        """When hp_offset_during_probe=1.0, β_hp_offset · 1.0 contributes."""
        order = _rate_feature_order()
        beta = [0.0, 0.0, 0.025, 0.0, 0.0]
        result = _batch_with_rate(
            beta_rate=beta, beta_rate_std_err=[1e-4] * 5,
            n_rate_hp_off=50,
        )
        pred = predict_idle_rate_wls(
            result, feature_order=order,
            t_out=5.0, t_a=5.0,  # outdoor_delta = 0
            raw_readings={},
            model_inputs=None, wall_time=1713650000.0,
            hp_offset_during_probe=1.0,
        )
        assert pred is not None
        assert abs(pred.value - 0.025) < 1e-12

    def test_includes_hp_offset_term_in_variance(self):
        order = _rate_feature_order()
        beta = [0.0, 0.0, 0.025, 0.0, 0.0]
        # Only hp_offset slot has nonzero std_err
        se = [0.0, 0.0, 1e-3, 0.0, 0.0]
        result = _batch_with_rate(
            beta_rate=beta, beta_rate_std_err=se,
            n_rate_hp_off=50,
        )
        pred = predict_idle_rate_wls(
            result, feature_order=order,
            t_out=5.0, t_a=5.0, raw_readings={},
            model_inputs=None, wall_time=1713650000.0,
            hp_offset_during_probe=1.0,
        )
        assert pred is not None
        # Only hp_offset term: 1.0² · (1e-3)² = 1e-6
        assert abs(pred.std_err - 1e-3) < 1e-9


# ── _form_consensus ────────────────────────────────────────────────────────


class TestFormConsensus:
    """Inverse-variance fusion + zero-σ defensive paths."""

    def test_equal_uncertainty(self):
        g = IdleRatePrediction(value=0.010, std_err=0.0005)
        w = IdleRatePrediction(value=0.012, std_err=0.0005)
        consensus, std = _form_consensus(g, w)
        assert abs(consensus - 0.011) < 1e-9  # midpoint
        # Combined precision: 2/σ² → σ_consensus = σ/√2
        assert abs(std - 0.0005 / math.sqrt(2)) < 1e-9

    def test_tighter_predictor_dominates(self):
        g = IdleRatePrediction(value=0.0100, std_err=0.0001)  # very tight
        w = IdleRatePrediction(value=0.0200, std_err=0.0010)  # 10× looser
        consensus, _ = _form_consensus(g, w)
        # Weight ratio 100:1 → consensus very close to g
        assert abs(consensus - 0.0101) < 0.0001

    def test_both_zero_std_uses_mean(self):
        g = IdleRatePrediction(value=0.010, std_err=0.0)
        w = IdleRatePrediction(value=0.014, std_err=0.0)
        consensus, std = _form_consensus(g, w)
        assert abs(consensus - 0.012) < 1e-9
        assert std == 0.0

    def test_greybox_zero_std_taken_as_truth(self):
        g = IdleRatePrediction(value=0.010, std_err=0.0)
        w = IdleRatePrediction(value=0.020, std_err=0.0005)
        consensus, std = _form_consensus(g, w)
        assert consensus == 0.010
        assert std == 0.0

    def test_wls_zero_std_taken_as_truth(self):
        g = IdleRatePrediction(value=0.010, std_err=0.0005)
        w = IdleRatePrediction(value=0.020, std_err=0.0)
        consensus, std = _form_consensus(g, w)
        assert consensus == 0.020
        assert std == 0.0


# ── analyze_probe ──────────────────────────────────────────────────────────


class TestAnalyzeProbeDirectMeasurementSignals:
    """hp_excess and room_temp_net_change are computed from direct
    measurement, independent of any predictor.  These tests pin that
    they work even when predictors are missing."""

    def test_hp_contribution_basic(self):
        """baseline_rate − probe_rate = hp_contribution.  Direct
        subtraction, no model needed."""
        result = analyze_probe(
            baseline_rate=0.030, probe_rate=0.005,
            room_temp_start=21.0, room_temp_end=21.1,
            hp_offset_at_baseline=2.0, hp_offset_during_probe=0.0,
            k_c_model=0.020,
            greybox=None, wls=None,
        )
        assert abs(result.hp_contribution - 0.025) < 1e-9
        assert "no_predictors" in result.notes

    def test_hp_excess_with_correct_k_c(self):
        """When k_c_model matches the actual k_c that produced the
        baseline-vs-probe rate change, hp_excess should be ~0."""
        # Synthetic: HP contributes 0.04 °C/min when hp_offset=2.0
        # → effective k_c = 0.04/2.0 = 0.020.
        # baseline=0.04 (HP-on), probe=0.0 (HP-off) → hp_contribution=0.04.
        # k_c_model=0.020 (correct) → model_change = 0.020·2.0 = 0.04.
        # hp_excess = 0.04 - 0.04 = 0.
        result = analyze_probe(
            baseline_rate=0.04, probe_rate=0.0,
            room_temp_start=21.0, room_temp_end=21.0,
            hp_offset_at_baseline=2.0, hp_offset_during_probe=0.0,
            k_c_model=0.020,
            greybox=None, wls=None,
        )
        assert abs(result.hp_excess) < 1e-9
        assert result.hp_excess_significant is False

    def test_hp_excess_with_overseeded_k_c(self):
        """ASSUMPTION-TEST: k_c is reliable enough to interpret
        hp_excess.  Here, k_c_model is 1.5× too small (model says HP
        should contribute less than it actually does).  hp_excess
        should be positive (actual exceeds model expectation).  This
        is the #135 Mode-1 scenario from the FF-mis-id side.

        Note: this test passes a TOO-SMALL k_c_model; if k_c_model
        was too LARGE we'd get negative hp_excess.  The signal
        direction is preserved by the sign of (actual − model)."""
        # Actual k_c=0.020 (HP contributed 0.04 at offset 2.0).
        # k_c_model=0.013 (under-seeded by 35%).
        # hp_contribution = 0.04; model_change = 0.013·2.0 = 0.026.
        # hp_excess = 0.04 - 0.026 = 0.014  → significant.
        result = analyze_probe(
            baseline_rate=0.04, probe_rate=0.0,
            room_temp_start=21.0, room_temp_end=21.0,
            hp_offset_at_baseline=2.0, hp_offset_during_probe=0.0,
            k_c_model=0.013,
            greybox=None, wls=None,
        )
        assert abs(result.hp_excess - 0.014) < 1e-9
        assert result.hp_excess_significant is True

    def test_hp_excess_handles_reduced_probe(self):
        """When probe didn't go full HP-off (reduced setpoint for
        safety), the delta_hp_offset is smaller, and hp_excess accounts
        for it."""
        # baseline hp_offset=3°C, probe hp_offset=1°C → Δoffset=2.
        # Actual rate change: 0.04 (still 2°C worth of k_c=0.020).
        # k_c_model=0.020 (correct) → hp_excess=0.
        result = analyze_probe(
            baseline_rate=0.040, probe_rate=0.000,
            room_temp_start=21.0, room_temp_end=21.0,
            hp_offset_at_baseline=3.0, hp_offset_during_probe=1.0,
            k_c_model=0.020,
            greybox=None, wls=None,
        )
        assert abs(result.hp_excess) < 1e-9

    def test_room_temp_net_change(self):
        result = analyze_probe(
            baseline_rate=0.010, probe_rate=0.005,
            room_temp_start=21.0, room_temp_end=21.3,
            hp_offset_at_baseline=2.0, hp_offset_during_probe=0.0,
            k_c_model=0.020,
            greybox=None, wls=None,
        )
        assert abs(result.room_temp_net_change - 0.3) < 1e-9

    def test_signals_computed_without_predictors(self):
        """ASSUMPTION-TEST: direct-measurement signals (hp_excess,
        room_temp_net_change) work even with no predictors.  This is
        load-bearing during bootstrap when predictors aren't available
        yet."""
        result = analyze_probe(
            baseline_rate=0.04, probe_rate=0.0,
            room_temp_start=21.0, room_temp_end=21.3,
            hp_offset_at_baseline=2.0, hp_offset_during_probe=0.0,
            k_c_model=0.013,  # under-seeded
            greybox=None, wls=None,
        )
        assert "no_predictors" in result.notes
        assert result.non_hp_excess is None
        # Direct signals still present:
        assert abs(result.hp_excess - 0.014) < 1e-9
        assert result.hp_excess_significant is True
        assert abs(result.room_temp_net_change - 0.3) < 1e-9


class TestAnalyzeProbePredictorSignals:
    """non_hp_excess depends on predictor consensus.  Test the gates."""

    def test_predictors_agree_produces_consensus(self):
        result = analyze_probe(
            baseline_rate=0.030, probe_rate=0.005,
            room_temp_start=21.0, room_temp_end=21.0,
            hp_offset_at_baseline=2.0, hp_offset_during_probe=0.0,
            k_c_model=0.020,
            greybox=IdleRatePrediction(value=0.005, std_err=0.0005),
            wls=IdleRatePrediction(value=0.005, std_err=0.0005),
        )
        assert result.consensus_prediction is not None
        assert abs(result.consensus_prediction - 0.005) < 1e-9
        assert result.non_hp_excess is not None
        assert abs(result.non_hp_excess) < 1e-9  # observed matches consensus
        assert result.non_hp_excess_significant is False
        assert result.notes == ()

    def test_predictors_disagree_suppresses_non_hp_excess(self):
        """ASSUMPTION-TEST: disagreement gate suppresses non_hp_excess
        signal (we can't trust either standalone), but direct
        measurement signals still work."""
        result = analyze_probe(
            baseline_rate=0.04, probe_rate=0.0,
            room_temp_start=21.0, room_temp_end=21.0,
            hp_offset_at_baseline=2.0, hp_offset_during_probe=0.0,
            k_c_model=0.013,
            # Predictors disagree by 0.015, joint spread ≈ 0.00141
            greybox=IdleRatePrediction(value=0.005, std_err=0.0005),
            wls=IdleRatePrediction(value=0.020, std_err=0.0005),
        )
        assert result.predictors_disagree is True
        assert "predictors_disagree" in result.notes
        assert result.non_hp_excess is None
        assert result.non_hp_excess_significant is False
        # Direct measurement signals STILL computed:
        assert abs(result.hp_excess - 0.014) < 1e-9
        assert result.hp_excess_significant is True

    def test_predictor_std_too_large_suppresses_non_hp_excess(self):
        big_std = DEFAULT_MAX_PREDICTOR_STD * 1.5
        result = analyze_probe(
            baseline_rate=0.030, probe_rate=0.005,
            room_temp_start=21.0, room_temp_end=21.0,
            hp_offset_at_baseline=2.0, hp_offset_during_probe=0.0,
            k_c_model=0.020,
            greybox=IdleRatePrediction(value=0.005, std_err=big_std),
            wls=IdleRatePrediction(value=0.005, std_err=0.0005),
        )
        assert "predictor_std_too_large" in result.notes
        assert result.non_hp_excess is None

    def test_one_predictor_missing(self):
        result = analyze_probe(
            baseline_rate=0.030, probe_rate=0.005,
            room_temp_start=21.0, room_temp_end=21.0,
            hp_offset_at_baseline=2.0, hp_offset_during_probe=0.0,
            k_c_model=0.020,
            greybox=IdleRatePrediction(value=0.005, std_err=0.0005),
            wls=None,
        )
        assert "no_wls" in result.notes
        assert result.non_hp_excess is None

    def test_non_hp_excess_significant_when_large(self):
        """When predictors agree at low value but observed probe_rate
        is much larger, non_hp_excess fires."""
        result = analyze_probe(
            baseline_rate=0.030, probe_rate=0.020,  # large positive
            room_temp_start=21.0, room_temp_end=21.0,
            hp_offset_at_baseline=2.0, hp_offset_during_probe=0.0,
            k_c_model=0.005,  # explain baseline minus probe via model
            greybox=IdleRatePrediction(value=0.005, std_err=0.0005),
            wls=IdleRatePrediction(value=0.005, std_err=0.0005),
        )
        # probe_rate (0.020) − consensus (0.005) = 0.015 > threshold
        assert result.non_hp_excess is not None
        assert abs(result.non_hp_excess - 0.015) < 1e-9
        assert result.non_hp_excess_significant is True


class TestAnalyzeProbeCoOccurrence:
    """Multiplicative + additive can co-occur.  Pin that the analysis
    surfaces BOTH signals independently, not collapsing to one."""

    def test_both_fire_independently(self):
        """ASSUMPTION-TEST: in a scenario where HP overdrove AND an
        unmodeled source was acting, both hp_excess and
        non_hp_excess should fire.  No verdict-flattening."""
        # Setup: HP actually contributed 0.04 °C/min at offset 2°C
        # (k_c=0.020).  Model thinks k_c=0.013 → hp_excess=0.014.
        # Meanwhile cooking adds 0.015 °C/min during probe → probe_rate=0.015
        # (would have been 0.0 without cooking).
        # Predictors predict 0.0 (no cooking in their model) → non_hp_excess=0.015.
        result = analyze_probe(
            baseline_rate=0.055,  # HP 0.04 + cooking 0.015
            probe_rate=0.015,     # HP off, cooking still 0.015
            room_temp_start=21.0, room_temp_end=21.18,  # rose during probe
            hp_offset_at_baseline=2.0, hp_offset_during_probe=0.0,
            k_c_model=0.013,
            greybox=IdleRatePrediction(value=0.0, std_err=0.0005),
            wls=IdleRatePrediction(value=0.0, std_err=0.0005),
        )
        # HP excess: actual HP = 0.04 (0.055-0.015); model = 0.013·2 = 0.026.
        # hp_excess = 0.014 → significant
        assert result.hp_excess_significant is True
        # non_hp_excess: 0.015 - 0 = 0.015 → significant
        assert result.non_hp_excess_significant is True
        # Room temp rose during probe despite HP-off
        assert result.room_temp_net_change > 0

    def test_neither_fires_on_clean_probe(self):
        """No multiplicative, no additive: hp_excess and non_hp_excess
        both small.  CUSUM was a false positive."""
        result = analyze_probe(
            baseline_rate=0.040, probe_rate=0.0,
            room_temp_start=21.0, room_temp_end=21.0,
            hp_offset_at_baseline=2.0, hp_offset_during_probe=0.0,
            k_c_model=0.020,  # correct
            greybox=IdleRatePrediction(value=0.0, std_err=0.0005),
            wls=IdleRatePrediction(value=0.0, std_err=0.0005),
        )
        assert result.hp_excess_significant is False
        assert result.non_hp_excess_significant is False

    def test_multiplicative_only(self):
        """HP overdrove, no additive source.  hp_excess fires;
        non_hp_excess does NOT (observed during probe ≈ predicted)."""
        result = analyze_probe(
            baseline_rate=0.04, probe_rate=0.0,
            room_temp_start=21.0, room_temp_end=21.0,
            hp_offset_at_baseline=2.0, hp_offset_during_probe=0.0,
            k_c_model=0.013,  # under-seeded
            greybox=IdleRatePrediction(value=0.0, std_err=0.0005),
            wls=IdleRatePrediction(value=0.0, std_err=0.0005),
        )
        assert result.hp_excess_significant is True
        assert result.non_hp_excess_significant is False

    def test_additive_only(self):
        """Cooking event, no FF mis-fit.  non_hp_excess fires;
        hp_excess does NOT."""
        # k_c=0.020 (correct), cooking adds 0.015.
        # baseline 0.055 = HP 0.04 + cooking 0.015; probe 0.015 = cooking only.
        # hp_contribution = 0.04, model_change = 0.020·2 = 0.04 → hp_excess=0.
        # non_hp_excess = 0.015 - 0 = 0.015.
        result = analyze_probe(
            baseline_rate=0.055, probe_rate=0.015,
            room_temp_start=21.0, room_temp_end=21.18,
            hp_offset_at_baseline=2.0, hp_offset_during_probe=0.0,
            k_c_model=0.020,
            greybox=IdleRatePrediction(value=0.0, std_err=0.0005),
            wls=IdleRatePrediction(value=0.0, std_err=0.0005),
        )
        assert result.hp_excess_significant is False
        assert result.non_hp_excess_significant is True
        assert result.room_temp_net_change > 0


class TestAnalyzeProbeAssumptions:
    """Tests targeting baked-in assumptions per
    [[project-138-phase2-decisions]] §Assumptions to test."""

    def test_default_thresholds_are_documented(self):
        """Pin design-doc defaults so any change is intentional."""
        assert DEFAULT_MAX_PREDICTOR_STD == 0.010
        assert DEFAULT_HP_EXCESS_THRESHOLD == 0.005
        assert DEFAULT_NON_HP_EXCESS_THRESHOLD == 0.005
        assert DEFAULT_MIN_HP_OFF_OBSERVATIONS == 10

    @pytest.mark.parametrize(
        "k_c_actual,k_c_model,expected_hp_excess",
        [
            (0.020, 0.020, 0.0),    # correct model
            (0.020, 0.010, 0.020),  # model under-seeded 2×
            (0.020, 0.030, -0.020), # model over-seeded 1.5×
            (0.020, 0.040, -0.040), # model over-seeded 2×
        ],
    )
    def test_hp_excess_sign_tracks_model_error_direction(
        self, k_c_actual, k_c_model, expected_hp_excess,
    ):
        """ASSUMPTION-TEST: even when k_c_model is wrong, the SIGN of
        hp_excess tracks the direction of the FF error.
        - Under-seeded model → positive hp_excess (HP did more than model expected)
        - Over-seeded model → negative hp_excess
        This is what the routing layer would consume; sign reliability
        is more important than magnitude precision."""
        hp_offset = 2.0
        actual_hp_contribution = k_c_actual * hp_offset
        result = analyze_probe(
            baseline_rate=actual_hp_contribution,
            probe_rate=0.0,
            room_temp_start=21.0, room_temp_end=21.0,
            hp_offset_at_baseline=hp_offset, hp_offset_during_probe=0.0,
            k_c_model=k_c_model,
            greybox=None, wls=None,
        )
        assert abs(result.hp_excess - expected_hp_excess) < 1e-9

    @pytest.mark.parametrize("noise_sigma", [0.001, 0.005, 0.010])
    def test_detection_threshold_works_across_noise_levels(self, noise_sigma):
        """ASSUMPTION-TEST: hp_excess detection at default 0.005
        threshold should work even with realistic noise variation.  At
        higher noise levels, the threshold may correctly miss small
        signals — that's OK as long as the threshold isn't blindly
        wrong."""
        # Inject noise as a known offset on hp_contribution
        result = analyze_probe(
            baseline_rate=0.040 + noise_sigma,  # noise-perturbed
            probe_rate=0.000,
            room_temp_start=21.0, room_temp_end=21.0,
            hp_offset_at_baseline=2.0, hp_offset_during_probe=0.0,
            k_c_model=0.020,  # correct
            greybox=None, wls=None,
        )
        # hp_excess = 0.040 + noise - 0.040 = noise_sigma
        assert abs(result.hp_excess - noise_sigma) < 1e-9
        # At default threshold 0.005, only noise=0.010 should fire
        # (it's strictly above 0.005 even after FP-rounding errors).
        # noise=0.001 should NOT fire.
        if noise_sigma <= 0.005:
            assert result.hp_excess_significant is False
        else:
            assert result.hp_excess_significant is True

    def test_reduced_probe_preserves_signal_direction(self):
        """ASSUMPTION-TEST: a reduced-setpoint probe (1°C reduction
        instead of full off) should still detect HP excess with the
        same sign."""
        # Setup: k_c_actual=0.020, k_c_model=0.013 (under-seeded).
        # Baseline hp_offset=3.0, probe hp_offset=2.0 → Δoffset=1.0.
        # Actual HP change = 0.020 · 1.0 = 0.020.
        # Model change = 0.013 · 1.0 = 0.013.
        # hp_excess = 0.020 - 0.013 = 0.007 (positive, FF under-seeded)
        result = analyze_probe(
            baseline_rate=0.060,  # k_c=0.020 · 3.0
            probe_rate=0.040,     # k_c=0.020 · 2.0
            room_temp_start=21.0, room_temp_end=21.0,
            hp_offset_at_baseline=3.0, hp_offset_during_probe=2.0,
            k_c_model=0.013,
            greybox=None, wls=None,
        )
        assert abs(result.hp_excess - 0.007) < 1e-9
        assert result.hp_excess_significant is True


# ── Smoke: ProbeAnalysis dataclass has expected fields ─────────────────────


class TestProbeAnalysisShape:
    def test_field_names_present(self):
        """Pin the public field set — downstream routing reads these by
        name, so changes are breaking."""
        expected = {
            "baseline_rate", "probe_rate", "room_temp_start",
            "room_temp_end", "hp_offset_at_baseline",
            "hp_offset_during_probe",
            "hp_contribution", "hp_excess", "non_hp_excess",
            "room_temp_net_change",
            "greybox_prediction", "wls_prediction",
            "consensus_prediction", "consensus_std_err",
            "predictors_disagree",
            "hp_excess_significant", "non_hp_excess_significant",
            "notes",
        }
        actual = set(ProbeAnalysis.__dataclass_fields__.keys())
        assert actual == expected
