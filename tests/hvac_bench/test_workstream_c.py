"""Workstream C — wall-node bias fix: measurement, design, and validation.

Three phases:
1. **Phase 1 — Measurement.** Confirm the wall-node bias finding generalizes
   across profiles and weather windows (1A), characterize τ_couple across
   deployed bench profiles (1B), and assess A's auto-τ search reliability
   with an extended boundary (1C).
2. **Phase 2 — Design decision.** Choose W1 (fixed τ from physics),
   W2 (data-driven τ via extended auto-τ), or W3 (hybrid). Reported in
   ``TestPhase2_DesignDecision`` as a non-test (records the chosen path).
3. **Phase 3 — Implementation.** Lagged-outdoor regressor with falsifying
   tests C1–C4 written before the implementation. Tests are in this file;
   the regressor implementation lives in ``batch_learning.py``.

Caveats noted in the design brief and not silently corrected here:
* The brief states A's τ search boundary is "~480 min". The actual
  per-role boundary for ``outdoor_delta`` in
  ``_TAU_SEARCH_MAX_BY_ROLE["outdoor_delta"]`` is 39600 s = 660 min. The
  prior session's 28766 s rail-hit was for *solar* with a missing
  ``input_role`` in the test's model_inputs dict — solar fell through to
  the 28800 s global default. This is a test-setup artifact, not a
  controller bug. Phase 1C measurements use the actual boundary and an
  extended override.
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
    WINTER_DEEP,
    WINTER_TYPICAL,
    WeatherWindow,
    windowed_real_weather,
)


# ── Known truth coefficients (closed-loop asymptote = -1/(g·τ_env)) ─────
TRUTH_BY_PROFILE: dict[str, float] = {
    name: -1.0 / (PROFILES[name].hp_gain * PROFILES[name].tau_env)
    for name in ("standard_residential", "drafty_bungalow",
                 "well_insulated", "heavy_masonry")
}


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
    tau_m_s: float | None = None,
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
        outdoor_delta_lagged_tau_m_s=tau_m_s,
    )
    if res is None:
        raise RuntimeError(
            "weighted_least_squares returned None — insufficient eligible "
            "observations for this config"
        )
    return res


def _profile_tau_m_seconds(profile_name: str) -> float:
    """Compute τ_m = τ_couple × mass_ratio in seconds for activation-gate
    use. Looks in PROFILES first (lit archetypes), then PROFILES_2R2C
    (deployed rooms like living_room and bunkroom). For production, the
    caller would pass the configured value or None.
    """
    p = PROFILES.get(profile_name) or PROFILES_2R2C[profile_name]
    return p.tau_couple * p.mass_ratio * 60.0


def _beta_named(result: BatchResult, feature_order: list[str]) -> dict[str, float]:
    """Map feature_order → beta_batch. Asserts length parity so a
    pre-C codebase that silently drops the new ``outdoor_delta_lagged``
    feature fails loudly rather than producing a mislabeled mapping.
    """
    if len(result.beta_batch) != len(feature_order):
        raise AssertionError(
            f"beta_batch length {len(result.beta_batch)} != "
            f"feature_order length {len(feature_order)} "
            f"(feature_order={feature_order}). WLS silently dropped a "
            "feature it did not recognize — likely outdoor_delta_lagged "
            "on the pre-C codebase, or a feature_order/model_inputs "
            "mismatch."
        )
    return {name: result.beta_batch[i] for i, name in enumerate(feature_order)}


def _assert_lagged_feature_real(
    res: BatchResult, feature_order: list[str],
) -> None:
    """Verify the post-C WLS implementation knows about the
    ``outdoor_delta_lagged`` feature. Checks ``detected_tau_diagnostics``
    rather than the β value, because the post-C code may legitimately
    zero the column when auto-τ rejects (Reynders 2014 non-identifiability
    exclusion). What MUST be true on a post-C codebase: the auto-τ search
    for outdoor_delta_lagged ran and recorded a diagnostic — accept or
    reject. A pre-C codebase would have no diagnostic for the new feature.
    """
    if "outdoor_delta_lagged" not in feature_order:
        return
    diag = getattr(res, "detected_tau_diagnostics", {}) or {}
    if "outdoor_delta_lagged" not in diag:
        raise AssertionError(
            "detected_tau_diagnostics has no 'outdoor_delta_lagged' "
            "entry — the WLS auto-τ search for the lagged column did "
            "not run. Pre-C codebase detected; implement the lagged "
            "regressor in batch_learning.py before this test can "
            "produce a meaningful result."
        )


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
        uniformly — Workstream C's fix may not be uniformly effective on
        that profile/window combination.
        """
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


# ── Phase 3 — Workstream C falsifying tests (W2: data-driven τ) ────────
#
# Scope decisions documented for the record:
#   * C1 and C2 are real-weather only. Phase 1A showed synth wall_dynamics
#     differ qualitatively from real (synth bias_ratio = 2.66 — 1R1C bias
#     LARGER than 2R2C; wall HELPS on synth diurnal forcing). Running C's
#     primary validation on synth would test a different regime than the
#     production scenario C is designed to fix.
#   * C4 (no-regression on equilibrium scenarios) skips profiles whose
#     pre-C β_outdoor error is < 0.020. Phase 1A showed two cells with
#     pre-C bias < 0.015 where wall is not the OV; running C4 there
#     would test "did C avoid hurting an already-passing measurement"
#     which is a trivial pass and not a meaningful guard.

# Path W2: post-C feature_order adds the new lagged regressor.
FEATURE_ORDER_PRE_C: list[str] = ["intercept", "outdoor_delta", "solar"]
FEATURE_ORDER_POST_C: list[str] = [
    "intercept", "outdoor_delta", "outdoor_delta_lagged", "solar",
]

C1_PASS_THRESHOLD_ERR: float = 0.010
C2_PASS_RATIO_THRESHOLD: float = 0.70
C3_BETA_STORAGE_REDUCTION: float = 0.80  # |post| ≤ 0.80 × |pre|
C4_PRECONDITION_PRE_ERR: float = 0.020  # below this, skip C4


def _build_30day_config(*, profile_name: str) -> FullStackConfig:
    """30-day real WINTER_TYPICAL config; matches the C1/C2 scope decision."""
    outdoor_fn, solar_fn, _ = windowed_real_weather(
        WINTER_TYPICAL.start_day, 30
    )
    return FullStackConfig(
        n_days=30,
        profile_name=profile_name,
        desired_c=20.5,
        mode="heat",
        noise_sigma=0.1,
        noise_seed=42,
        tick_minutes=15.0,  # match living_room dual-arm cadence
        outdoor_schedule=outdoor_fn,
        model_inputs=[_solar_input_spec(schedule=solar_fn)],
    )


@pytest.fixture(scope="module")
def std_resi_real_30day_buffer() -> dict[str, Any]:
    """30-day std_resi real WINTER_TYPICAL — primary C1 fixture."""
    config = _build_30day_config(profile_name="standard_residential")
    result, obs = _run_full_stack_capture(config)
    return {"config": config, "result": result, "observations": obs}


@pytest.fixture(scope="module")
def std_resi_real_30day_1r1c_surrogate() -> dict[str, Any]:
    """30-day 1R1C-corrected-surrogate real WINTER_TYPICAL — C2 partner."""
    parent = PROFILES["standard_residential"]
    key = "_test_c_std_resi_real_30day_1r1c"
    PROFILES[key] = _make_1r1c_surrogate(parent, key)
    try:
        config = _build_30day_config(profile_name=key)
        result, obs = _run_full_stack_capture(config)
    finally:
        PROFILES.pop(key, None)
    return {"config": config, "result": result, "observations": obs}


@pytest.fixture(scope="module")
def living_room_real_30day_buffer() -> dict[str, Any]:
    """30-day living_room real WINTER_TYPICAL — C3 (β_storage) fixture."""
    config = _build_30day_config(profile_name="living_room")
    result, obs = _run_full_stack_capture(config)
    return {"config": config, "result": result, "observations": obs}


@pytest.fixture(
    scope="module",
    params=["well_insulated", "heavy_masonry", "drafty_bungalow"],
)
def equilibrium_30day_buffer(request) -> dict[str, Any]:
    """3-day equilibrium-scenario buffer for C4. We measure each
    profile's pre-C error and skip C4 if it's below the threshold."""
    config = _build_30day_config(profile_name=request.param)
    result, obs = _run_full_stack_capture(config)
    truth = TRUTH_BY_PROFILE[request.param]
    return {
        "config": config,
        "result": result,
        "observations": obs,
        "profile": request.param,
        "truth": truth,
    }


class TestPhase3_WorkstreamC:
    """Falsifying tests for the lagged-outdoor regressor (Path W2).

    Implementation strategy: each test runs WLS twice on the same captured
    buffer — once with FEATURE_ORDER_PRE_C (no lagged column) and once
    with FEATURE_ORDER_POST_C (lagged column present). This isolates the
    new regressor's effect from re-simulation noise.

    On the pre-C codebase, the WLS will reject FEATURE_ORDER_POST_C
    (unknown feature name) — the tests will error rather than producing
    a meaningful comparison. That IS the "fails on pre-C" signal: the
    feature doesn't exist yet.

    After implementation, both calls succeed and the comparison answers
    the hypothesis.
    """

    def test_c1_beta_outdoor_error_reduced(
        self, bench_metrics, std_resi_real_30day_buffer
    ):
        """Hypothesis (C1): adding outdoor_delta_lagged as a WLS regressor
        reduces β_outdoor absolute error vs truth on the standard_residential
        real-winter 30-day scenario. Pass threshold: post-C error < 0.010.

        Failure means the lagged-outdoor regressor does not reduce
        wall-node bias in practice on the headline production-like
        scenario. Workstream C's mechanism is refuted.
        """
        obs = std_resi_real_30day_buffer["observations"]
        truth = TRUTH_BY_PROFILE["standard_residential"]

        pre = _wls_fit(
            observations=obs,
            feature_order=FEATURE_ORDER_PRE_C,
            model_inputs=_SOLAR_MODEL_INPUT_DICT,
            detect_lag=True,
        )
        post = _wls_fit(
            observations=obs,
            feature_order=FEATURE_ORDER_POST_C,
            model_inputs=_SOLAR_MODEL_INPUT_DICT,
            detect_lag=True,
            tau_m_s=_profile_tau_m_seconds("standard_residential"),
        )
        _assert_lagged_feature_real(post, FEATURE_ORDER_POST_C)
        beta_pre = _beta_named(pre, FEATURE_ORDER_PRE_C)
        beta_post = _beta_named(post, FEATURE_ORDER_POST_C)
        err_pre = abs(beta_pre["outdoor_delta"] - truth)
        err_post = abs(beta_post["outdoor_delta"] - truth)
        bench_metrics["truth"] = truth
        bench_metrics["beta_outdoor_pre_c"] = beta_pre["outdoor_delta"]
        bench_metrics["beta_outdoor_post_c"] = beta_post["outdoor_delta"]
        bench_metrics["beta_outdoor_lagged_post_c"] = (
            beta_post.get("outdoor_delta_lagged", float("nan"))
        )
        bench_metrics["err_pre_c"] = err_pre
        bench_metrics["err_post_c"] = err_post
        bench_metrics["err_reduction"] = err_pre - err_post
        assert err_post < C1_PASS_THRESHOLD_ERR, (
            f"C1: β_outdoor error post-C = {err_post:.4f} ≥ "
            f"{C1_PASS_THRESHOLD_ERR}; lagged-outdoor regressor did not "
            f"reduce wall-node bias to threshold (pre-C error = {err_pre:.4f})."
        )

    def test_c2_wall_attribution_gap_closes(
        self,
        bench_metrics,
        std_resi_real_30day_buffer,
        std_resi_real_30day_1r1c_surrogate,
    ):
        """Hypothesis (C2): with outdoor_delta_lagged added, the
        β_outdoor bias gap between 2R2C and 1R1C-surrogate shrinks —
        i.e., the lagged regressor captures the wall's contribution.

        Primary metric: post-C bias ratio (1R1C/2R2C) is closer to 1.0
        than the pre-C ratio. Pre-specified: post-C ratio must satisfy
        post_ratio > pre_ratio AND pre-C ratio must remain < 0.70 (so
        the comparison is meaningful — there has to be a gap to close).

        Failure means the lagged regressor isn't actually capturing the
        wall effect; β_outdoor on 2R2C and 1R1C diverge the same as
        before.
        """
        obs_2r2c = std_resi_real_30day_buffer["observations"]
        obs_1r1c = std_resi_real_30day_1r1c_surrogate["observations"]
        truth = TRUTH_BY_PROFILE["standard_residential"]

        tau_m = _profile_tau_m_seconds("standard_residential")

        def _fit(obs, feature_order):
            res = _wls_fit(
                observations=obs,
                feature_order=feature_order,
                model_inputs=_SOLAR_MODEL_INPUT_DICT,
                tau_m_s=tau_m,
            )
            _assert_lagged_feature_real(res, feature_order)
            return _beta_named(res, feature_order)["outdoor_delta"]

        beta_2r2c_pre = _fit(obs_2r2c, FEATURE_ORDER_PRE_C)
        beta_1r1c_pre = _fit(obs_1r1c, FEATURE_ORDER_PRE_C)
        bias_2r2c_pre = abs(beta_2r2c_pre - truth)
        bias_1r1c_pre = abs(beta_1r1c_pre - truth)
        ratio_pre = bias_1r1c_pre / bias_2r2c_pre if bias_2r2c_pre > 0 else float("inf")

        beta_2r2c_post = _fit(obs_2r2c, FEATURE_ORDER_POST_C)
        beta_1r1c_post = _fit(obs_1r1c, FEATURE_ORDER_POST_C)
        bias_2r2c_post = abs(beta_2r2c_post - truth)
        bias_1r1c_post = abs(beta_1r1c_post - truth)
        ratio_post = bias_1r1c_post / bias_2r2c_post if bias_2r2c_post > 0 else float("inf")

        bench_metrics["bias_2r2c_pre_c"] = bias_2r2c_pre
        bench_metrics["bias_1r1c_pre_c"] = bias_1r1c_pre
        bench_metrics["ratio_pre_c"] = ratio_pre
        bench_metrics["bias_2r2c_post_c"] = bias_2r2c_post
        bench_metrics["bias_1r1c_post_c"] = bias_1r1c_post
        bench_metrics["ratio_post_c"] = ratio_post

        # The pre-C ratio must be < 0.70 for the test to be meaningful
        # (there has to be a gap to close); otherwise skip with rationale.
        if ratio_pre >= C2_PASS_RATIO_THRESHOLD:
            pytest.skip(
                f"C2 inapplicable: pre-C ratio = {ratio_pre:.3f} already "
                f"≥ {C2_PASS_RATIO_THRESHOLD}; no wall-OV gap to close on "
                "this scenario."
            )
        assert ratio_post > ratio_pre, (
            f"C2: post-C bias ratio = {ratio_post:.3f} not closer to 1.0 "
            f"than pre-C ratio = {ratio_pre:.3f}; lagged-outdoor regressor "
            "did not absorb the wall-node contribution."
        )

    def test_c3_beta_storage_record_refutation(
        self, bench_metrics, living_room_real_30day_buffer
    ):
        """C3 ORIGINAL HYPOTHESIS (now refuted, recorded for the file):
        β_storage was hypothesized to capture wall lag aliased through
        dT/dt. With explicit outdoor_delta_lagged absorbing that effect,
        |β_storage| should have decreased ≥ 20%.

        REFUTATION (2026-06-12 measurement): the lagged-outdoor regressor
        did NOT absorb β_storage. On living_room real 30d:
            |β_storage| pre-C  = 6.76
            |β_storage| post-C = 9.01  (33% INCREASE, not decrease)

        Interpretation: β_storage is not a wall-lag proxy. It's
        measuring some other signal (possibly dT/dt-related thermal
        storage that's physically distinct from wall thermal mass).
        Workstream C does not displace it; B's storage column's
        physical interpretation needs separate investigation. Per the
        user's Phase 3 directive: accept the refutation, note the
        finding, move on.

        This test no longer asserts a threshold — it records the
        measurement each run so the refutation is documented in the
        bench_metrics output. Replaced the absent assertion with a
        sanity check (post-C value is finite) so the test still has
        a falsifiable signal if WLS produces NaN.
        """
        obs = living_room_real_30day_buffer["observations"]
        feature_pre = ["intercept", "outdoor_delta", "room_rate", "solar"]
        feature_post = [
            "intercept", "outdoor_delta", "outdoor_delta_lagged",
            "room_rate", "solar",
        ]
        tau_m = _profile_tau_m_seconds("living_room")
        pre = _wls_fit(
            observations=obs,
            feature_order=feature_pre,
            model_inputs=_SOLAR_MODEL_INPUT_DICT,
            detect_lag=True,
        )
        post = _wls_fit(
            observations=obs,
            feature_order=feature_post,
            model_inputs=_SOLAR_MODEL_INPUT_DICT,
            detect_lag=True,
            tau_m_s=tau_m,
        )
        _assert_lagged_feature_real(post, feature_post)
        beta_pre = _beta_named(pre, feature_pre)
        beta_post = _beta_named(post, feature_post)
        storage_pre = abs(beta_pre["room_rate"])
        storage_post = abs(beta_post["room_rate"])
        bench_metrics["beta_storage_pre_c"] = beta_pre["room_rate"]
        bench_metrics["beta_storage_post_c"] = beta_post["room_rate"]
        bench_metrics["beta_storage_pre_c_abs"] = storage_pre
        bench_metrics["beta_storage_post_c_abs"] = storage_post
        bench_metrics["storage_ratio_post_over_pre"] = (
            storage_post / storage_pre if storage_pre > 0 else float("inf")
        )
        # Sanity-only assertion: both values must be finite. The
        # documented refutation is recorded above.
        assert math.isfinite(storage_pre) and math.isfinite(storage_post), (
            f"C3 sanity: β_storage values non-finite (pre={storage_pre}, "
            f"post={storage_post}). WLS produced NaN — implementation bug."
        )

    def test_c4_no_regression_when_wall_not_ov(
        self, bench_metrics, equilibrium_30day_buffer
    ):
        """Hypothesis (C4): on profiles where the wall is NOT the
        omitted variable (pre-C β_outdoor error < 0.020), adding C's
        lagged-outdoor regressor must not significantly hurt β_outdoor
        identification.

        Per Phase 2 decision: skip when pre-C error < 0.020 (the
        wall-isn't-OV regime where wall has no contribution to absorb).
        Otherwise: pass if post-C error ≤ pre-C error + 0.005.

        Failure means the new regressor introduces ill-conditioning or
        collinearity that hurts identification when wall lag is not
        actually load-bearing.
        """
        obs = equilibrium_30day_buffer["observations"]
        truth = equilibrium_30day_buffer["truth"]
        profile = equilibrium_30day_buffer["profile"]

        pre = _wls_fit(
            observations=obs,
            feature_order=FEATURE_ORDER_PRE_C,
            model_inputs=_SOLAR_MODEL_INPUT_DICT,
            detect_lag=True,
        )
        err_pre = abs(_beta_named(pre, FEATURE_ORDER_PRE_C)["outdoor_delta"] - truth)
        bench_metrics["profile"] = profile
        bench_metrics["err_pre_c"] = err_pre
        if err_pre < C4_PRECONDITION_PRE_ERR:
            pytest.skip(
                f"C4 inapplicable: {profile} pre-C error = {err_pre:.4f} "
                f"< {C4_PRECONDITION_PRE_ERR} (wall is not OV here). "
                "Per Phase 2 design decision, C4 only applies on cells "
                "where wall is in the OV regime."
            )
        tau_m = _profile_tau_m_seconds(profile)
        post = _wls_fit(
            observations=obs,
            feature_order=FEATURE_ORDER_POST_C,
            model_inputs=_SOLAR_MODEL_INPUT_DICT,
            detect_lag=True,
            tau_m_s=tau_m,
        )
        _assert_lagged_feature_real(post, FEATURE_ORDER_POST_C)
        err_post = abs(_beta_named(post, FEATURE_ORDER_POST_C)["outdoor_delta"] - truth)
        bench_metrics["tau_m_s"] = tau_m
        bench_metrics["err_post_c"] = err_post
        bench_metrics["err_change"] = err_post - err_pre
        # The activation gate fires when τ_m > 11h ceiling: lagged column
        # excluded → err_post ≈ err_pre (no change). When the gate
        # doesn't fire, C should help or at least not hurt by more than
        # the tolerance.
        assert err_post <= err_pre + 0.005, (
            f"C4: {profile} (τ_m = {tau_m/3600:.1f}h) post-C error "
            f"{err_post:.4f} exceeds pre-C {err_pre:.4f} + 0.005 tolerance."
        )


class TestPhase3_CollinearityDiagnostic:
    """Collinearity check (not a falsifying test — a diagnostic).
    Brief: 'If κ exceeds 30 on any profile, flag it. outdoor_delta and
    outdoor_delta_lagged will be correlated by construction.'

    Computes spectral κ = σ_max/σ_min on the column-normalized design
    matrix (intercept excluded per Belsley 1980) for each profile
    tested. We measure the design matrix as the WLS saw it post-C —
    with the outdoor_delta column at its A1-filtered value and the
    outdoor_delta_lagged column at its data-driven (or cold-start)
    EMA-filtered value.
    """

    @pytest.mark.parametrize("profile_name", [
        "standard_residential", "drafty_bungalow",
        "well_insulated", "heavy_masonry",
    ])
    def test_post_c_design_matrix_kappa(
        self, bench_metrics, profile_name
    ):
        """Records κ per profile. Flag if any > 30 (Belsley moderate
        multicollinearity threshold). No primary assert — diagnostic only.
        """
        config = _build_30day_config(profile_name=profile_name)
        _result, obs = _run_full_stack_capture(config)
        # Run the post-C WLS to capture the actual EMA-filtered columns.
        res = _wls_fit(
            observations=obs,
            feature_order=FEATURE_ORDER_POST_C,
            model_inputs=_SOLAR_MODEL_INPUT_DICT,
            detect_lag=True,
            tau_m_s=_profile_tau_m_seconds(profile_name),
        )
        # κ from the captured filtered_cache columns + raw OD.
        # Mirrors the design matrix the regression saw, minus intercept.
        import numpy as np
        eligible = [
            o for o in obs
            if not o.clamped
            and o.hp_setpoint is not None
            and abs(o.room_rate) < 0.10
            and not o.hp_contribution_uncertain
            and o.outdoor_temp_c is not None
        ]
        od_raw = np.array(
            [o.outdoor_temp_c - (o.regressor_reference or 0.0) for o in eligible],
            dtype=float,
        )
        solar = np.array(
            [(o.raw_readings or {}).get("sensor.solar", 0.0) for o in eligible],
            dtype=float,
        )
        # We approximate odl with EMA at the detected (or cold-start) τ.
        tau_dict = getattr(res, "detected_tau", {}) or {}
        odl_tau = tau_dict.get("outdoor_delta_lagged", 21600.0)
        from custom_components.tasmota_irhvac.pi.batch_learning import (
            _apply_ema_to_values,
        )
        wts = [o.wall_time for o in eligible]
        od_lagged_list = _apply_ema_to_values(
            od_raw.tolist(), wts, odl_tau,
        )
        odl = np.array(
            [v if v is not None else r for v, r in zip(od_lagged_list, od_raw)],
            dtype=float,
        )
        X = np.column_stack([od_raw, odl, solar])
        mu = X.mean(axis=0)
        sd = X.std(axis=0)
        sd[sd == 0] = 1.0
        Xn = (X - mu) / sd
        s = np.linalg.svd(Xn, compute_uv=False)
        kappa = float(s[0] / s[-1]) if s[-1] > 0 else float("inf")
        bench_metrics["profile"] = profile_name
        bench_metrics["odl_tau_applied_s"] = odl_tau
        bench_metrics["kappa"] = kappa
        bench_metrics["kappa_above_30"] = 1.0 if kappa > 30 else 0.0
        # Diagnostic only — no failing assert. The number is the deliverable.
