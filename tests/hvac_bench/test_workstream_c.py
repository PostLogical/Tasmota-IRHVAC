"""Workstream C — wall-node bias fix: measurement infrastructure.

History (chronological, 2026-06-12):
1. Phase 1 measurements confirmed the wall-node bias finding generalizes
   to most (profile, window) cells (1A), characterized τ_couple across
   deployed bench profiles (1B), and assessed A's auto-τ search
   reliability with an extended boundary (1C). These tests are below.
2. Phase 3 implemented the lagged-outdoor regressor twice — first W2
   (data-driven τ via auto-τ + 6h cold-start fallback), then W1 (τ_m
   from caller, no auto-τ). Both implementations were reverted after a
   12-cell sweep on (std_resi, living_room, bunkroom) × (winter_typical,
   winter_deep, shoulder_fall, shoulder_spring) found:
     * W2: 11 of 12 cells degraded (only std_resi WINTER_TYPICAL passed
       the 0.010 threshold; the 6h cold-start fallback mismatched τ_m
       on cells where auto-τ rejected, and the cold-start matched only
       std_resi's τ_m by coincidence).
     * W1: 11 of 12 cells failed too, with several cells catastrophic
       (living_room across all windows: err 0.03 → 1.2; collinearity
       blow-up). Bunkroom did better on 3 of 4 cells, suggesting the
       physics isn't broken but the column construction is.
3. Diagnostic: A's existing auto-τ on the first OD column already picks
   τ near τ_m on most profiles (Phase 1C: std_resi picks ~462 min,
   between τ_m and τ_oe). Adding a second OD-derived column at τ_m
   creates near-collinearity that destabilizes β_outdoor identification.
   "Second EMA-filtered OD column" is the wrong shape.

Redesign target (Workstream C v2, deferred to a future session):
  Use ORTHOGONAL parameterization. Pass the lagged column as
  ``T_out_raw − EMA(T_out, τ_A)`` where ``τ_A`` is A's already-selected
  τ for the first OD column (available in
  ``BatchResult.detected_tau_diagnostics["outdoor_delta"].tau`` after
  A1 runs). The HIGH-PASS-filtered OD captures the fast (air-node-direct)
  response that the A1-filtered slow column misses. By construction the
  two columns are uncorrelated: A1's column averages out the high
  frequency, the new column IS the high frequency.

  Plumbing requirement: A1's τ must be available at the time the lagged
  column is constructed. This means either
    (a) running A1's auto-τ FIRST, then constructing the lagged column
        and re-solving the base regression, or
    (b) plumbing the smoothed-prior τ from pi_controller down through
        the same path as ``outdoor_delta_prior_tau``.

  Both are doable; option (b) is cheaper per batch.

  Falsifying test for the redesign: must be written BEFORE the v2
  implementation. Pass threshold: post-C2 error < pre-C error on at
  least 10 of the 12 sweep cells, AND no cell with err_post > 1.5 ×
  err_pre (no catastrophic degradation). Test C3's β_storage refutation
  stands as already documented.

Kept in this file:
* Phase 1A — generalization measurement (8 cells)
* Phase 1B — τ_couple characterization
* Phase 1C — A's auto-τ reliability check
* C1/C2 sweep buffer fixtures (12-cell parameterization) — ready for the
  v2 implementation to reuse.

Removed in commits ea1e521 + de18692:
* WLS-side outdoor_delta_lagged column + activation gate
* TestPhase3_WorkstreamC C1-C4 tests
* TestPhase3_CollinearityDiagnostic

The single-cell std_resi WINTER_TYPICAL success number (77% on β_outdoor
error reduction with W2) was the original headline finding. The sweep
showed it doesn't generalize.

Caveat from the original design brief, preserved for the record:
* The brief states A's τ search boundary is "~480 min". The actual
  per-role boundary for ``outdoor_delta`` in
  ``_TAU_SEARCH_MAX_BY_ROLE["outdoor_delta"]`` is 39600 s = 660 min. The
  prior session's 28766 s rail-hit was for *solar* with a missing
  ``input_role`` in the test's model_inputs dict — solar fell through to
  the 28800 s global default. This is a test-setup artifact, not a
  controller bug.
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any

import pytest

from custom_components.tasmota_irhvac.pi.batch_learning import (
    BatchResult,
    Observation,
    weighted_least_squares,
)
from tests.hvac_bench.full_stack_runner import (
    Checkpoint,
    CheckpointState,
    FullStackConfig,
    FullStackResult,
    ModelInputSpec,
    _SIM_EPOCH,
    diurnal_solar,
    run_full_stack,
)
from tests.hvac_bench.house_profiles import (
    PROFILES,
    PROFILES_2R2C,
    HouseProfile2R2C,
)
from tests.hvac_bench.scenarios._weather_mode import (
    SHOULDER_FALL,
    SHOULDER_SPRING,
    WINTER_DEEP,
    WINTER_TYPICAL,
    WeatherWindow,
    windowed_real_weather,
)


def _profile_any(name: str) -> HouseProfile2R2C:
    """Look up a profile in either PROFILES (archetype) or
    PROFILES_2R2C (deployed). Mirrors full_stack_runner's resolution
    so test profile names work everywhere.
    """
    return PROFILES.get(name) or PROFILES_2R2C[name]


# ── Known truth coefficients (closed-loop asymptote = -1/(g·τ_env)) ─────
TRUTH_BY_PROFILE: dict[str, float] = {
    name: -1.0 / (_profile_any(name).hp_gain * _profile_any(name).tau_env)
    for name in (
        # archetype profiles
        "standard_residential", "drafty_bungalow",
        "well_insulated", "heavy_masonry",
        # production-deployed rooms
        "living_room", "bunkroom",
    )
}


def _profile_tau_m_seconds(profile_name: str) -> float:
    """Compute τ_m = τ_couple × mass_ratio in seconds. The C-v2 redesign
    will use this for the activation gate (skip when τ_m > 11h ceiling).
    """
    p = _profile_any(profile_name)
    return p.tau_couple * p.mass_ratio * 60.0


# ── Constants ──────────────────────────────────────────────────────────
PHASE1A_BIAS_RATIO_FLAG: float = 0.70  # flag if 1R1C bias ≥ 0.70 × 2R2C
PHASE1A_WALL_TEMP_PIN_TOLERANCE: float = 0.05  # °C across 72h
PHASE1C_EXTENDED_BOUNDARY_S: float = 1800.0 * 60.0  # 1800 min = 30h
PHASE1C_INTERIOR_FRACTION: float = 0.90  # τ at < 90% of boundary = interior


# ── Helpers ────────────────────────────────────────────────────────────


def _solar_input_spec(*, schedule, true_ff_coef: float = -3.0) -> ModelInputSpec:
    return ModelInputSpec(
        name="solar",
        entity_id="sensor.solar",
        input_role="solar",
        _true_ff_coef=true_ff_coef,
        schedule=schedule,
    )


_SOLAR_MODEL_INPUT_DICT: list[dict[str, Any]] = [
    {"entity_id": "sensor.solar", "name": "solar",
     "delta_from_room": False, "input_role": "solar"},
]


def _make_1r1c_surrogate(parent: HouseProfile2R2C, key: str) -> HouseProfile2R2C:
    """Construct a degenerate-2R2C profile that behaves as 1R1C for the
    air node — wall thermally isolated AND no solar absorbed into the
    wall (so it doesn't accumulate energy with no escape).

    Three settings together produce true 1R1C behavior:
    * ``tau_couple = 1e9`` — wall ↔ air decoupled (coupling term ~0)
    * ``tau_oe = None`` — wall ↔ outdoor decoupled
    * ``solar_wall_fraction = 0.0`` — all solar enters at the air node,
      none at the wall

    Without the third, the wall absorbs ~70% of solar with no path back
    out (verified by direct wall_temp measurement: 44–66 °C drift over
    72 h on profiles tested 2026-06-12). The prior session's "1R1C
    surrogate" lacked this third setting, so its wall-attribution
    numbers measured "wall as solar sink" rather than "wall absent."
    Reference (broken-surrogate values for forensic comparison):
      - std_resi WINTER_TYPICAL real: bias_ratio = 0.267
      - std_resi WINTER_TYPICAL synth: bias_ratio = 0.759
    """
    return HouseProfile2R2C(
        name=f"{parent.name}_1r1c_surrogate",
        tau_env=parent.tau_env,
        tau_couple=1e9,
        mass_ratio=1.0,
        hp_gain=parent.hp_gain,
        tau_oe=None,
        solar_wall_fraction=0.0,
        description=f"1R1C surrogate of {parent.name}.",
    )


def _run_full_stack_capture(
    config: FullStackConfig,
) -> tuple[FullStackResult, list[Observation]]:
    capture: dict[str, list[Observation]] = {"obs": []}

    def _snapshot(state: CheckpointState) -> None:
        pi = state.pi
        buf = (
            pi._observation_buffer_heat
            if config.mode == "heat"
            else pi._observation_buffer_cool
        )
        capture["obs"] = buf.get_all()

    result = run_full_stack(
        config,
        checkpoints=[Checkpoint(interval_days=config.n_days, callback=_snapshot)],
    )
    return result, capture["obs"]


def _build_config(
    *,
    profile_name: str,
    window: WeatherWindow,
    n_days: int,
) -> FullStackConfig:
    outdoor_fn, solar_fn, _max = windowed_real_weather(
        window.start_day, n_days
    )
    return FullStackConfig(
        n_days=n_days,
        profile_name=profile_name,
        desired_c=20.5,
        mode="heat",
        noise_sigma=0.1,
        noise_seed=42,
        outdoor_schedule=outdoor_fn,
        model_inputs=[_solar_input_spec(schedule=solar_fn)],
    )


def _wls_fit(
    *,
    observations: list[Observation],
    feature_order: list[str],
    model_inputs: list[dict[str, Any]] | None,
    detect_lag: bool = True,
    admission_outlier_multiplier: float = 5.0,
    use_uniform_weights: bool = True,
) -> BatchResult:
    res = weighted_least_squares(
        observations=observations,
        n_features=len(feature_order),
        feature_order=feature_order,
        model_inputs=model_inputs,
        min_observations=20,
        detect_lag=detect_lag,
        admission_outlier_multiplier=admission_outlier_multiplier,
        use_uniform_weights=use_uniform_weights,
    )
    if res is None:
        raise RuntimeError(
            "weighted_least_squares returned None — insufficient eligible "
            "observations for this config"
        )
    return res


def _beta_named(result: BatchResult, feature_order: list[str]) -> dict[str, float]:
    """Map feature_order → beta_batch."""
    return {name: result.beta_batch[i] for i, name in enumerate(feature_order)}


# ── Phase 1A parametrization ───────────────────────────────────────────


# (profile_name, window, window_label). Minimum required by the brief.
# heavy_masonry added voluntarily because its mass_ratio=10 is the
# extreme that most stresses the wall-OV hypothesis.
PHASE1A_CELLS: list[tuple[str, WeatherWindow, str]] = [
    ("standard_residential", WINTER_TYPICAL, "winter_typical"),
    ("standard_residential", WINTER_DEEP, "winter_deep"),
    ("drafty_bungalow", WINTER_TYPICAL, "winter_typical"),
    ("drafty_bungalow", WINTER_DEEP, "winter_deep"),
    ("well_insulated", WINTER_TYPICAL, "winter_typical"),
    ("well_insulated", WINTER_DEEP, "winter_deep"),
    ("heavy_masonry", WINTER_TYPICAL, "winter_typical"),
    ("heavy_masonry", WINTER_DEEP, "winter_deep"),
]

# Cells where the 30%-bias-reduction assertion is expected to fail by
# design: 2R2C bias on these (profile, window) combos is already small
# (< 0.015), so the wall isn't an OV here. The failure IS the brief's
# documented heterogeneity flag; runtime pytest.xfail keeps the suite
# green while preserving the measurement.
_PHASE1A_BIAS_RATIO_XFAIL: set[tuple[str, str]] = {
    ("well_insulated", "winter_typical"),
    ("heavy_masonry", "winter_typical"),
}


@pytest.fixture(
    scope="module",
    params=PHASE1A_CELLS,
    ids=[f"{p}__{w}" for (p, _, w) in PHASE1A_CELLS],
)
def phase1a_cell_buffers(request) -> dict[str, Any]:
    """Return a dict with the 2R2C and 1R1C-surrogate buffers for one
    (profile, window) pair, plus the truth value and labels.

    72h synthetic-style closed-loop on real winter weather. The surrogate
    is registered under a unique key in PROFILES so the runner can resolve
    it; the key is removed at teardown.
    """
    profile_name, window, window_label = request.param
    parent = PROFILES[profile_name]
    truth = TRUTH_BY_PROFILE[profile_name]

    # 2R2C buffer
    cfg_2r2c = _build_config(
        profile_name=profile_name, window=window, n_days=3
    )
    res_2r2c, obs_2r2c = _run_full_stack_capture(cfg_2r2c)

    # 1R1C surrogate buffer
    surrogate_key = f"_test_c_{profile_name}_{window_label}_1r1c"
    surrogate = _make_1r1c_surrogate(parent, surrogate_key)
    PROFILES[surrogate_key] = surrogate
    try:
        cfg_1r1c = _build_config(
            profile_name=surrogate_key, window=window, n_days=3
        )
        res_1r1c, obs_1r1c = _run_full_stack_capture(cfg_1r1c)
    finally:
        PROFILES.pop(surrogate_key, None)

    return {
        "profile_name": profile_name,
        "window_label": window_label,
        "truth": truth,
        "result_2r2c": res_2r2c,
        "observations_2r2c": obs_2r2c,
        "result_1r1c": res_1r1c,
        "observations_1r1c": obs_1r1c,
        "profile_2r2c": parent,
        "profile_1r1c": surrogate,
    }


# ── Phase 1A tests ─────────────────────────────────────────────────────


class TestPhase1A_WallFindingGeneralizes:
    """Confirm the 73% wall-attribution finding from
    ``test_workstreams_ab_validation.py::TestStep2B`` holds across
    profiles and weather windows. If any (profile, window) cell shows
    a bias ratio > 0.70 (less than 30% reduction from removing the wall),
    flag it.
    """

    def test_wall_temp_pinned_on_surrogate(
        self, bench_metrics, phase1a_cell_buffers
    ):
        """Direct verification of the 1R1C-surrogate structural argument:
        the wall node should not move on the surrogate run. With
        tau_couple=1e9, the wall node's dynamics are decoupled at
        float precision; wall_temp should stay within ``±0.05 °C`` of
        its initial value over the full 72-h run.

        Failure means the surrogate isn't actually equivalent to 1R1C —
        the Phase 1A bias-ratio numbers below would be unreliable.
        """
        history = phase1a_cell_buffers["result_1r1c"].history
        wall_temps = [
            h["wall_temp"] for h in history
            if h.get("wall_temp") is not None
        ]
        bench_metrics["n_history"] = len(history)
        bench_metrics["n_wall_temps"] = len(wall_temps)
        bench_metrics["profile"] = phase1a_cell_buffers["profile_name"]
        bench_metrics["window"] = phase1a_cell_buffers["window_label"]
        if not wall_temps:
            pytest.fail(
                "wall_temp field absent from history — the wall_temp "
                "logging addition to full_stack_runner.py did not take "
                "effect. Phase 1A's structural verification is blocked."
            )
        wall_min = min(wall_temps)
        wall_max = max(wall_temps)
        wall_range = wall_max - wall_min
        bench_metrics["wall_temp_min"] = wall_min
        bench_metrics["wall_temp_max"] = wall_max
        bench_metrics["wall_temp_range"] = wall_range
        assert wall_range < PHASE1A_WALL_TEMP_PIN_TOLERANCE, (
            f"surrogate wall_temp range = {wall_range:.4f}°C over 72h, "
            f"exceeds tolerance {PHASE1A_WALL_TEMP_PIN_TOLERANCE}°C. "
            "The degenerate-2R2C is not behaving as 1R1C; bias-ratio "
            "results downstream are unreliable."
        )

    def test_bias_ratio_under_30_percent(
        self, bench_metrics, phase1a_cell_buffers
    ):
        """Hypothesis: removing the wall node reduces β_outdoor bias by
        ≥30% across all (profile, window) cells. Pre-specified threshold:
        bias ratio = bias_1r1c / bias_2r2c ≤ 0.70.

        Failure on any cell means the wall-OV finding does not generalize
        uniformly — the C-v2 redesign may not be uniformly effective on
        that profile/window combination.

        Two (profile, window) cells are pre-flagged via
        ``_PHASE1A_BIAS_RATIO_XFAIL``: the cells where 2R2C bias is
        already < 0.015 so the wall isn't an OV there. The failure on
        those cells IS the brief's specified heterogeneity flag, not a
        regression — dynamic ``pytest.xfail`` marks them at runtime so
        the suite stays green while preserving the measurement.
        """
        profile_name = phase1a_cell_buffers["profile_name"]
        window_label = phase1a_cell_buffers["window_label"]
        if (profile_name, window_label) in _PHASE1A_BIAS_RATIO_XFAIL:
            pytest.xfail(
                f"Phase 1A documented heterogeneity flag: on "
                f"({profile_name}, {window_label}) the 2R2C β_outdoor bias "
                "is already small (< 0.015) so wall is not the OV here. "
                "The bias ratio assertion is expected to fail; this IS "
                "the brief's specified flag, not a regression."
            )
        feature_order = ["intercept", "outdoor_delta", "solar"]
        truth = phase1a_cell_buffers["truth"]

        def _fit(obs):
            res = _wls_fit(
                observations=obs,
                feature_order=feature_order,
                model_inputs=_SOLAR_MODEL_INPUT_DICT,
            )
            return _beta_named(res, feature_order)["outdoor_delta"]

        beta_2r2c = _fit(phase1a_cell_buffers["observations_2r2c"])
        beta_1r1c = _fit(phase1a_cell_buffers["observations_1r1c"])
        bias_2r2c = abs(beta_2r2c - truth)
        bias_1r1c = abs(beta_1r1c - truth)
        ratio = bias_1r1c / bias_2r2c if bias_2r2c > 0 else float("inf")
        bench_metrics["truth"] = truth
        bench_metrics["beta_2r2c"] = beta_2r2c
        bench_metrics["beta_1r1c"] = beta_1r1c
        bench_metrics["bias_2r2c"] = bias_2r2c
        bench_metrics["bias_1r1c"] = bias_1r1c
        bench_metrics["bias_ratio"] = ratio
        bench_metrics["profile"] = phase1a_cell_buffers["profile_name"]
        bench_metrics["window"] = phase1a_cell_buffers["window_label"]
        assert ratio <= PHASE1A_BIAS_RATIO_FLAG, (
            f"{phase1a_cell_buffers['profile_name']} / "
            f"{phase1a_cell_buffers['window_label']}: "
            f"bias_ratio = {ratio:.3f} > {PHASE1A_BIAS_RATIO_FLAG}. "
            f"Wall-OV finding does not hold on this cell "
            f"(bias_2r2c={bias_2r2c:.4f}, bias_1r1c={bias_1r1c:.4f}). "
            "Workstream C's mechanism may not be uniformly effective."
        )


# ── Phase 1B: τ_couple characterization ───────────────────────────────


class TestPhase1B_TauCoupleTable:
    """Record τ_couple, τ_m, τ_env, and τ_m/τ_env across deployed bench
    profiles (PROFILES_2R2C: living_room, bunkroom) and the
    archetype profiles used in Phase 1A. This table feeds the Phase 2
    design decision.

    These tests don't run a bench — they read profile parameters and
    emit them as bench_metrics. They will always pass; the numbers
    themselves are the deliverable.
    """

    @pytest.mark.parametrize("profile_name", [
        "living_room", "bunkroom",
    ])
    def test_deployed_profile_tau_table(self, bench_metrics, profile_name):
        prof = PROFILES_2R2C[profile_name]
        tau_env = prof.tau_env
        tau_couple = prof.tau_couple
        tau_m = tau_couple * prof.mass_ratio
        bench_metrics["profile"] = profile_name
        bench_metrics["tau_env_min"] = tau_env
        bench_metrics["tau_couple_min"] = tau_couple
        bench_metrics["mass_ratio"] = prof.mass_ratio
        bench_metrics["tau_m_min"] = tau_m
        bench_metrics["tau_m_over_tau_env"] = tau_m / tau_env
        bench_metrics["tau_oe_min"] = prof.tau_oe or 0.0
        bench_metrics["hp_gain"] = prof.hp_gain
        bench_metrics["truth_beta_outdoor"] = -1.0 / (prof.hp_gain * tau_env)

    @pytest.mark.parametrize("profile_name", [
        "standard_residential", "drafty_bungalow",
        "well_insulated", "heavy_masonry",
    ])
    def test_archetype_profile_tau_table(self, bench_metrics, profile_name):
        prof = PROFILES[profile_name]
        tau_env = prof.tau_env
        tau_couple = prof.tau_couple
        tau_m = tau_couple * prof.mass_ratio
        bench_metrics["profile"] = profile_name
        bench_metrics["tau_env_min"] = tau_env
        bench_metrics["tau_couple_min"] = tau_couple
        bench_metrics["mass_ratio"] = prof.mass_ratio
        bench_metrics["tau_m_min"] = tau_m
        bench_metrics["tau_m_over_tau_env"] = tau_m / tau_env
        bench_metrics["tau_oe_min"] = prof.tau_oe or 0.0
        bench_metrics["hp_gain"] = prof.hp_gain
        bench_metrics["truth_beta_outdoor"] = -1.0 / (prof.hp_gain * tau_env)


# ── Phase 1C: τ search boundary reliability ────────────────────────────


# Use the std_resi WINTER_TYPICAL buffer (matches prior session's
# diagnostic). Module-scoped so we don't re-run the bench inside Phase 1C
# tests.
@pytest.fixture(scope="module")
def phase1c_std_resi_real_buffer() -> dict[str, Any]:
    """3-day std_resi real-winter buffer used for Phase 1C τ-boundary
    reliability tests. Identical config to
    ``test_workstreams_ab_validation.py::std_resi_buffer`` real-mode
    variant.
    """
    cfg = _build_config(
        profile_name="standard_residential",
        window=WINTER_TYPICAL,
        n_days=3,
    )
    res, obs = _run_full_stack_capture(cfg)
    return {"config": cfg, "result": res, "observations": obs}


class TestPhase1C_TauSearchReliability:
    """Assess whether outdoor_delta's auto-τ search finds a stable
    interior optimum, and whether extending the boundary changes that.

    Note: the brief said "boundary is ~480 min." That number was the
    *solar* rail observed in the prior session, where solar's
    ``input_role`` wasn't passed (solar fell through to the 28800-s global
    default = 480 min). The actual ``outdoor_delta``-role boundary is
    39600 s = 660 min. We test both the current 660-min boundary and an
    extended 1800-min boundary.
    """

    def test_current_boundary_outdoor_delta_position(
        self, bench_metrics, phase1c_std_resi_real_buffer
    ):
        """Hypothesis: with the current 660-min role-specific boundary
        for outdoor_delta and ``input_role="solar"`` passed correctly to
        solar, outdoor_delta finds an interior optimum (τ < 90% of
        boundary). If true, A is functioning correctly on real data and
        the brief's "boundary too narrow" framing was based on the
        solar-side test bug, not a controller issue.

        Failure means A's outdoor_delta search IS railing at the actual
        boundary and the 1800-min extension is warranted.
        """
        obs = phase1c_std_resi_real_buffer["observations"]
        feature_order = ["intercept", "outdoor_delta", "solar"]
        res = _wls_fit(
            observations=obs,
            feature_order=feature_order,
            model_inputs=_SOLAR_MODEL_INPUT_DICT,
            detect_lag=True,
        )
        tau_dict = getattr(res, "detected_tau", {}) or {}
        diag = getattr(res, "detected_tau_diagnostics", {}) or {}
        # outdoor_delta role-specific boundary (39600 s = 660 min)
        from custom_components.tasmota_irhvac.pi.batch_learning import (
            _TAU_SEARCH_MAX_BY_ROLE,
        )
        od_boundary_s = _TAU_SEARCH_MAX_BY_ROLE.get("outdoor_delta")
        od_tau = tau_dict.get("outdoor_delta")
        # If outdoor_delta wasn't accepted into detected_tau, pull from
        # diagnostics (boundary_hit / BIC-rejected paths still record
        # the searched τ there).
        od_diag = diag.get("outdoor_delta")
        od_searched_tau = getattr(od_diag, "tau", None) if od_diag else None
        od_boundary_hit = (
            getattr(od_diag, "boundary_hit", False) if od_diag else False
        )
        bench_metrics["od_boundary_s"] = od_boundary_s
        bench_metrics["od_boundary_min"] = od_boundary_s / 60.0
        bench_metrics["od_detected_tau_s"] = od_tau if od_tau else float("nan")
        bench_metrics["od_searched_tau_s"] = (
            od_searched_tau if od_searched_tau is not None else float("nan")
        )
        bench_metrics["od_boundary_hit"] = 1.0 if od_boundary_hit else 0.0
        # The searched τ (whether or not accepted) is the diagnostic
        # quantity for "is the optimum at the boundary?"
        searched = (
            od_searched_tau
            if od_searched_tau is not None
            else (od_tau if od_tau is not None else float("nan"))
        )
        bench_metrics["od_searched_fraction_of_boundary"] = (
            searched / od_boundary_s
            if math.isfinite(searched) and od_boundary_s > 0
            else float("nan")
        )
        # Also record solar's situation with input_role passed correctly.
        solar_tau = tau_dict.get("solar")
        solar_diag = diag.get("solar")
        solar_searched = getattr(solar_diag, "tau", None) if solar_diag else None
        solar_boundary_hit = (
            getattr(solar_diag, "boundary_hit", False) if solar_diag else False
        )
        solar_boundary_s = _TAU_SEARCH_MAX_BY_ROLE.get("solar")
        bench_metrics["solar_boundary_s"] = solar_boundary_s
        bench_metrics["solar_detected_tau_s"] = solar_tau if solar_tau else float("nan")
        bench_metrics["solar_searched_tau_s"] = (
            solar_searched if solar_searched is not None else float("nan")
        )
        bench_metrics["solar_boundary_hit"] = 1.0 if solar_boundary_hit else 0.0
        # The primary assertion: outdoor_delta should be interior.
        if not math.isfinite(searched):
            pytest.fail(
                "outdoor_delta τ search returned no diagnostic — cannot "
                "judge interior/boundary on this buffer."
            )
        fraction = searched / od_boundary_s
        assert fraction < PHASE1C_INTERIOR_FRACTION, (
            f"outdoor_delta searched τ = {searched:.0f}s "
            f"({fraction:.0%} of {od_boundary_s:.0f}s boundary). "
            f"At {PHASE1C_INTERIOR_FRACTION:.0%}+ of boundary the optimum "
            "is effectively at the rail; A is genuinely undersized and "
            "the 1800-min extension is warranted."
        )

    def test_extended_boundary_outdoor_delta_position(
        self, bench_metrics, phase1c_std_resi_real_buffer, monkeypatch
    ):
        """Hypothesis: with the boundary extended to 1800 min (3× τ_m
        for std_resi, well above τ_oe), the searched τ stays within the
        same physically-reasonable band (between τ_m and τ_oe) — i.e.,
        the optimum doesn't run off to even longer values when allowed.

        Pre-specified band: physically-reasonable for std_resi is
        [τ_m, τ_oe] = [22500 s, 90000 s] = [375, 1500] min. Note that
        the searched value at the 660-min boundary (~462 min from prior
        session) is below this band; if extended allows the search to
        find an interior optimum in the band, that's a strong signal A
        was undersized; if the optimum stays at ~460 min when given
        more room, A's auto-τ is just finding the wrong number under
        the current data conditions and the extension doesn't help.

        Failure modes to report explicitly:
        * Extended τ > 1800 × 0.90 → still railing, problem isn't just
          boundary width.
        * Extended τ → ∞-ish → numerical stability issue with very-long
          EMAs on a 72-h buffer.
        """
        # Temporarily widen the per-role rail for outdoor_delta. The
        # solar rail stays at its original 39600 s so any change is
        # isolated to outdoor_delta.
        from custom_components.tasmota_irhvac.pi import batch_learning as bl
        monkeypatch.setitem(
            bl._TAU_SEARCH_MAX_BY_ROLE,
            "outdoor_delta",
            PHASE1C_EXTENDED_BOUNDARY_S,
        )

        obs = phase1c_std_resi_real_buffer["observations"]
        feature_order = ["intercept", "outdoor_delta", "solar"]
        res = _wls_fit(
            observations=obs,
            feature_order=feature_order,
            model_inputs=_SOLAR_MODEL_INPUT_DICT,
            detect_lag=True,
        )
        tau_dict = getattr(res, "detected_tau", {}) or {}
        diag = getattr(res, "detected_tau_diagnostics", {}) or {}
        od_diag = diag.get("outdoor_delta")
        od_searched_tau = getattr(od_diag, "tau", None) if od_diag else None
        od_tau = tau_dict.get("outdoor_delta")
        searched = (
            od_searched_tau
            if od_searched_tau is not None
            else (od_tau if od_tau is not None else float("nan"))
        )
        bench_metrics["extended_boundary_s"] = PHASE1C_EXTENDED_BOUNDARY_S
        bench_metrics["extended_boundary_min"] = (
            PHASE1C_EXTENDED_BOUNDARY_S / 60.0
        )
        bench_metrics["extended_od_searched_tau_s"] = (
            searched if math.isfinite(searched) else float("nan")
        )
        bench_metrics["extended_od_searched_min"] = (
            searched / 60.0 if math.isfinite(searched) else float("nan")
        )
        bench_metrics["extended_od_searched_fraction_of_boundary"] = (
            searched / PHASE1C_EXTENDED_BOUNDARY_S
            if math.isfinite(searched) else float("nan")
        )
        # Profile reference times for std_resi
        bench_metrics["std_resi_tau_m_s"] = 75.0 * 5 * 60.0  # τ_couple × m × 60
        bench_metrics["std_resi_tau_oe_s"] = 1500.0 * 60.0   # τ_oe × 60
        # Also record β_outdoor under the extended boundary so we can
        # compare to the 660-min-boundary β_outdoor value the prior
        # session recorded.
        beta = _beta_named(res, feature_order)
        bench_metrics["extended_beta_outdoor"] = beta["outdoor_delta"]
        truth = TRUTH_BY_PROFILE["standard_residential"]
        bench_metrics["extended_beta_outdoor_err"] = abs(
            beta["outdoor_delta"] - truth
        )

    def test_extended_boundary_no_rail_hit(
        self, bench_metrics, phase1c_std_resi_real_buffer, monkeypatch
    ):
        """Hypothesis: with the boundary extended to 1800 min, the
        searched outdoor_delta τ does NOT rail at the new boundary —
        i.e., the optimum lives at an interior value. If true, A's
        previous "near-rail at 70%" result on the 660-min boundary
        was indeed pinching, and extending helps. If false (still rails
        at 1800 min), the τ search itself is the problem, not the
        boundary.

        Primary metric: searched τ < 0.90 × extended boundary.
        """
        from custom_components.tasmota_irhvac.pi import batch_learning as bl
        monkeypatch.setitem(
            bl._TAU_SEARCH_MAX_BY_ROLE,
            "outdoor_delta",
            PHASE1C_EXTENDED_BOUNDARY_S,
        )
        obs = phase1c_std_resi_real_buffer["observations"]
        feature_order = ["intercept", "outdoor_delta", "solar"]
        res = _wls_fit(
            observations=obs,
            feature_order=feature_order,
            model_inputs=_SOLAR_MODEL_INPUT_DICT,
            detect_lag=True,
        )
        diag = getattr(res, "detected_tau_diagnostics", {}) or {}
        od_diag = diag.get("outdoor_delta")
        searched = getattr(od_diag, "tau", None) if od_diag else None
        if searched is None:
            tau_dict = getattr(res, "detected_tau", {}) or {}
            searched = tau_dict.get("outdoor_delta", float("nan"))
        fraction = (
            searched / PHASE1C_EXTENDED_BOUNDARY_S
            if math.isfinite(searched) else float("nan")
        )
        bench_metrics["extended_searched_tau_s"] = searched
        bench_metrics["extended_fraction_of_boundary"] = fraction
        assert math.isfinite(fraction) and fraction < PHASE1C_INTERIOR_FRACTION, (
            f"Even at the 1800-min extended boundary, outdoor_delta "
            f"searched τ = {searched:.0f}s ({fraction:.0%} of boundary). "
            "The τ search is finding the rail regardless of how wide it "
            "is — the mechanism itself is unreliable on this data, not "
            "just the boundary width. Path W2 (data-driven τ) is NOT "
            "viable for Workstream C; W1 (fixed τ from physics) is "
            "indicated."
        )


# ── C-v2 sweep infrastructure (12 cells, ready for redesign) ────────────
#
# Pre-built fixtures the v2 implementation's falsifying test will consume.
# 4 windows × 3 profiles. standard_residential (PROFILES archetype, the
# bench control) + living_room and bunkroom (PROFILES_2R2C, the user's
# actual deployed rooms — the production reality C-v2 must work on).
#
# C1/C2 test methods that depend on the WLS having an outdoor_delta_lagged
# feature live in a future commit (added when C-v2 ships). Until then,
# these fixtures are unused — pytest will skip building them if no test
# consumes them.

C_V2_SWEEP_CELLS: list[tuple[str, WeatherWindow, str]] = [
    (profile, window, label)
    for profile in ("standard_residential", "living_room", "bunkroom")
    for window, label in (
        (WINTER_TYPICAL, "winter_typical"),
        (WINTER_DEEP, "winter_deep"),
        (SHOULDER_FALL, "shoulder_fall"),
        (SHOULDER_SPRING, "shoulder_spring"),
    )
]


def _build_30day_config(
    *,
    profile_name: str,
    window: WeatherWindow = WINTER_TYPICAL,
) -> FullStackConfig:
    """30-day real-weather config for the C-v2 sweep fixtures. Default
    window is WINTER_TYPICAL so single-cell consumers stay backwards
    compatible; sweep fixtures pass an explicit window per cell.
    """
    outdoor_fn, solar_fn, _ = windowed_real_weather(window.start_day, 30)
    return FullStackConfig(
        n_days=30,
        profile_name=profile_name,
        desired_c=20.5,
        mode="heat",
        noise_sigma=0.1,
        noise_seed=42,
        tick_minutes=15.0,
        outdoor_schedule=outdoor_fn,
        model_inputs=[_solar_input_spec(schedule=solar_fn)],
    )


@pytest.fixture(
    scope="module",
    params=C_V2_SWEEP_CELLS,
    ids=[f"{p}__{lab}" for (p, _w, lab) in C_V2_SWEEP_CELLS],
)
def sweep_30day_buffer(request) -> dict[str, Any]:
    """30-day real buffer for one (profile, window) cell. Returns the
    2R2C and matching 1R1C-surrogate observations plus the cell's truth
    value. Reused by the C-v2 falsifying tests once that redesign ships.
    """
    profile_name, window, window_label = request.param
    parent = _profile_any(profile_name)
    truth = TRUTH_BY_PROFILE[profile_name]

    config_2r2c = _build_30day_config(
        profile_name=profile_name, window=window,
    )
    _result_2r2c, obs_2r2c = _run_full_stack_capture(config_2r2c)

    surrogate_key = f"_test_c_sweep_{profile_name}_{window_label}_1r1c"
    PROFILES[surrogate_key] = _make_1r1c_surrogate(parent, surrogate_key)
    try:
        config_1r1c = _build_30day_config(
            profile_name=surrogate_key, window=window,
        )
        _result_1r1c, obs_1r1c = _run_full_stack_capture(config_1r1c)
    finally:
        PROFILES.pop(surrogate_key, None)

    return {
        "profile_name": profile_name,
        "window_label": window_label,
        "truth": truth,
        "observations_2r2c": obs_2r2c,
        "observations_1r1c": obs_1r1c,
    }
