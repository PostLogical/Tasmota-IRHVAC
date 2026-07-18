"""Hypothesis-first validation of Workstreams A and B.

Each test below states a mechanism hypothesis, fixes a pre-specified
threshold, and reports a primary metric that can falsify the hypothesis.
"Tests still pass" is *not* the success criterion for this module — these
tests must be capable of failing if the underlying mechanism does not
hold on the configured scenario.

Workstream context (do not re-derive in this module):

* **A** = outdoor_delta auto-τ EMA pre-filter for FWL symmetry between
  outdoor_delta and other slow exogenous regressors (solar, heat_source).
* **B** = room_rate (state-derived dT/dt) as a base WLS regressor plus
  relaxed admission gate (upstream + WLS-time) so transient observations
  reach the regression. B's hypothesis is that the storage column absorbs
  transient variance and reduces closed-loop bias on β_outdoor.

Pre-A / Pre-B reconstruction strategy: rather than git-revert code (which
would require a fresh worktree and is unsafe in a single session), we
capture buffers and OL probe observations from the current code state
(relaxed gate, current WLS defaults) and then call ``weighted_least_squares``
twice with different kwargs:

* Pre-A WLS: ``detect_lag=False`` (no auto-τ) and no room_rate column.
* Post-A WLS: ``detect_lag=True`` and no room_rate column.
* Pre-B WLS: no room_rate column, ``admission_outlier_multiplier=1.0``
  (recovers the equilibrium-only WLS-time filter; identical effect to a
  strict upstream gate for the buffer windows tested here).
* Post-B WLS: room_rate in feature_order, ``admission_outlier_multiplier=5.0``.

This replay approach lets the same captured observations parameterize
multiple WLS configurations, so the comparison isolates the regression
change rather than entangling it with re-simulation noise.

Pre-specified thresholds (per session brief):

* Step 0: ≥15% of buffer observations must have |room_rate| > 0.02 under
  the relaxed gate. Without that, every subsequent B-related measurement
  is meaningless because the buffer never sees transients.
* Step 1A: post-A |β_outdoor − truth| < pre-A |β_outdoor − truth|
  AND var(β_solar) post-A < pre-A across bootstrap replicates.
* Step 1B: post-B bias_over_se < 0.90 × pre-B bias_over_se (10% reduction).
* Step 2A: β_outdoor moves ≥ 5% closer to truth when integrator is added.
* Step 2B: 1R1C-surrogate β_outdoor bias ≤ 0.70 × 2R2C bias.
* Step 2C: max(β_storage across multipliers) / min(...) ≤ 1.25
  (i.e. < 25% spread).
* Step 3A: |β_outdoor pre-A − β_outdoor post-A| < 0.01 when solar = 0.
* Step 3B: post-B mean |setpoint prediction error| on transient ticks
  < pre-B's value, with both reported.

Architectural constraints documented inline:

* Step 2A: ``Observation`` does not currently log integrator state at obs
  time. We reconstruct it by joining ``obs.wall_time`` against the per-tick
  ``history[*]["integral"]`` field recorded by ``run_full_stack``. This is
  a test-side reconstruction, not a controller change.
* Step 2B: ``full_stack_runner.py`` only constructs ``ThermalModel2R2C``.
  We degenerate it to a 1R1C surrogate by setting
  ``tau_couple → very large, mass_ratio = 1.0, tau_oe = None`` so the wall
  node is thermally isolated from the air node and contributes ~0 to air
  dynamics. The bench's ``PROFILES_1R1C`` dict is intentionally unused
  here: the full-stack runner's plant is 2R2C-only; matching forcing,
  WLS config, and parameters across two distinct plant runners would
  introduce confounders. The degenerate-2R2C surrogate eliminates the
  wall node within the same runner.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, replace
from typing import Any

import pytest

from custom_components.tasmota_irhvac.pi.batch_learning import (
    _OUTDOOR_DELTA_COLD_START_TAU_S,
    BatchResult,
    Observation,
    weighted_least_squares,
)
from tests.hvac_bench.bias_attribution import (
    BiasAttributionConfig,
    run_bias_attribution,
)
from tests.hvac_bench.conftest import check_bench_metrics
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
from tests.hvac_bench.open_loop_runner import (
    OpenLoopConfig,
    make_step_excitation,
    run_open_loop_probe,
)
from tests.hvac_bench.scenarios._weather_mode import (
    WINTER_TYPICAL,
    windowed_real_weather,
)


# ── Pre-specified thresholds ──────────────────────────────────────────────
#
# All thresholds are stated in the module docstring; the constants here
# are the single point of edit for the test code itself. Edits to these
# constants require an accompanying rationale comment.
GATE_RELAXED_THRESHOLD: float = 0.10  # °C/min (current production)
GATE_STRICT_THRESHOLD: float = 0.02   # °C/min (pre-B baseline)

# Step 0
STEP0_MIN_TRANSIENT_FRACTION: float = 0.15

# β_outdoor closed-loop truth.
#
# These are the 1R1C asymptotes (-1/(g·tau_env)).  They are CORRECT only for
# 1R1C surrogates (tau_oe=None).  For the real 2R2C profiles (tau_oe set) the
# DC gain is larger in magnitude — derive it from the profile via _truth_for()
# / -profile.true_seed (the tau_oe-aware 2R2C steady-state gain, fixed in
# 870d8d5).  TRUTH_STD_RESIDENTIAL is retained because Step 2B measures the
# 1R1C *surrogate* against it (its true gain IS -0.1667 by construction).
TRUTH_STD_RESIDENTIAL: float = -0.1667  # 1R1C surrogate truth = -1/(0.10 × 60)
TRUTH_LIVING_ROOM: float = -0.2000      # 1R1C-only = -1/(0.15 × 33.333); 2R2C via _truth_for
TRUTH_DRAFTY: float = -0.2222           # 1R1C-only = -1/(0.15 × 30); 2R2C via _truth_for
TRUTH_WELL_INSULATED: float = -0.1000   # 1R1C-only = -1/(0.05 × 200); unused

# Step 1B: pre-B bias_over_se reduction target (10%)
STEP1B_BIAS_REDUCTION_FRACTION: float = 0.90

# Step 2A: integrator-as-OV
STEP2A_MIN_PROXIMITY_GAIN: float = 0.05

# Step 2B: 1R1C bias ≤ 0.70× 2R2C bias = 30% smaller
STEP2B_MAX_RATIO_1R1C_OVER_2R2C: float = 0.70

# Buffer horizon for the std_resi-family fixtures.
#
# ToD (sin/cos) regressors partial out the diurnal cycle; 72h provides only
# ~3 cycles of residual identification signal. 30 days provides broadband
# real-weather variation needed for reliable coefficient identification.
# (The auto-τ search rails on too-few cycles — see
# TestBiasDecomposition._LONG_N_DAYS rationale.)  30 days also matches the
# already-30d living_room_dual_arm fixture.
_BENCH_N_DAYS: int = 30


def _resolve_profile(profile_name: str):
    """Resolve a profile name the same way full_stack_runner does:
    PROFILES_2R2C first, then PROFILES."""
    return PROFILES_2R2C.get(profile_name) or PROFILES[profile_name]


def _truth_for(profile_name: str) -> float:
    """Closed-loop β_outdoor truth = -(2R2C steady-state DC gain).

    Uses ``profile.true_seed`` (the tau_oe-aware 2R2C DC gain fixed in
    870d8d5), negated because true_seed is a positive magnitude while the
    β_outdoor truth is negative."""
    return -_resolve_profile(profile_name).true_seed

# Step 2C: β_storage spread (max/min) limit
STEP2C_MAX_SPREAD_RATIO: float = 1.25

# Step 3A: tolerance for "β_outdoor identical pre-A vs post-A when no solar"
STEP3A_MAX_DELTA_BETA: float = 0.01

# Bootstrap replicates for β_solar variance under Step 1A.
BOOTSTRAP_REPLICATES: int = 40
BOOTSTRAP_SEED: int = 12345


# ── Helpers ──────────────────────────────────────────────────────────────


def _build_solar_model_input(
    *,
    true_ff_coef: float = -3.0,
    schedule=None,
) -> ModelInputSpec:
    """Standard solar regressor for the WLS-A tests.

    IMPORTANT: ``schedule`` defaults to ``diurnal_solar``. The runner's
    per-tick path is ``val = mi.schedule(minute) if mi.schedule is not None
    else 0.0`` (full_stack_runner.py:729) — so leaving schedule=None
    would silently feed 0 into BOTH the thermal model's solar_proxy AND
    the regressor's raw_readings. The runner's default ``solar_fn`` only
    kicks in when no ``ModelInputSpec`` has ``input_role="solar"``, so
    adding the regressor without a schedule degenerates the scenario.

    When the test wants explicitly zero solar (Step 3A) it passes
    ``lambda m: 0.0`` to make the intent visible.
    """
    return ModelInputSpec(
        name="solar",
        entity_id="sensor.solar",
        input_role="solar",
        _true_ff_coef=true_ff_coef,
        schedule=schedule if schedule is not None else diurnal_solar,
    )


def _run_full_stack_capture(
    config: FullStackConfig,
) -> tuple[FullStackResult, list[Observation]]:
    """Run a full-stack bench and return (result, captured buffer)."""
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


def _wls_fit(
    *,
    observations: list[Observation],
    feature_order: list[str],
    model_inputs: list[dict[str, Any]] | None,
    detect_lag: bool,
    admission_outlier_multiplier: float,
    use_uniform_weights: bool,
    freeze_tau: dict[str, float] | None = None,
) -> BatchResult:
    """Single source of truth for WLS invocation across the test suite.

    Raises if WLS returns None — every config we test is expected to have
    enough eligible observations on the configured scenario.

    ``freeze_tau`` (opt-in) pins the auto-τ search to fixed values while
    keeping the full detect_lag=True solve (filter + FWL partialling) —
    used by Step 1A's post-A bootstrap to hold τ fixed across resamples.
    """
    result = weighted_least_squares(
        observations=observations,
        n_features=len(feature_order),
        feature_order=feature_order,
        model_inputs=model_inputs,
        min_observations=20,
        detect_lag=detect_lag,
        freeze_tau=freeze_tau,
        admission_outlier_multiplier=admission_outlier_multiplier,
        use_uniform_weights=use_uniform_weights,
    )
    if result is None:
        raise RuntimeError(
            "weighted_least_squares returned None — insufficient eligible "
            "observations for this config. Either the buffer is too small "
            "or the admission filter is too strict for the captured scenario."
        )
    return result


def _beta_named(
    result: BatchResult, feature_order: list[str]
) -> dict[str, float]:
    """Convert positional beta_batch → name-keyed dict."""
    return {name: result.beta_batch[i] for i, name in enumerate(feature_order)}


def _bootstrap_beta(
    *,
    observations: list[Observation],
    feature_order: list[str],
    model_inputs: list[dict[str, Any]] | None,
    detect_lag: bool,
    n_replicates: int,
    seed: int,
    freeze_tau: dict[str, float] | None = None,
) -> list[dict[str, float]]:
    """Bootstrap β estimates by resampling the observation buffer with
    replacement.

    Returns ``n_replicates`` β dicts (each keyed by feature name). Used by
    Step 1A to estimate var(β_solar) and var(β_outdoor) across sub-samples
    without re-running closed loop.

    ``freeze_tau`` pins the auto-τ search to fixed values across every
    resample (post-A bootstrap) so the measured spread reflects coefficient
    stability, not τ-selection instability.
    """
    rng = random.Random(seed)
    n = len(observations)
    betas: list[dict[str, float]] = []
    for _ in range(n_replicates):
        sample = [observations[rng.randrange(n)] for _ in range(n)]
        try:
            res = _wls_fit(
                observations=sample,
                feature_order=feature_order,
                model_inputs=model_inputs,
                detect_lag=detect_lag,
                admission_outlier_multiplier=5.0,
                use_uniform_weights=True,
                freeze_tau=freeze_tau,
            )
        except RuntimeError:
            continue
        betas.append(_beta_named(res, feature_order))
    if len(betas) < max(10, n_replicates // 2):
        raise RuntimeError(
            f"Bootstrap collected only {len(betas)} valid replicates of "
            f"{n_replicates} requested — buffer too small or filter too strict."
        )
    return betas


def _variance(values: list[float]) -> float:
    """Sample variance of a finite-list metric."""
    n = len(values)
    if n < 2:
        return 0.0
    mean = sum(values) / n
    return sum((v - mean) ** 2 for v in values) / (n - 1)


def _pearson_corr(xs: list[float], ys: list[float]) -> float:
    """Pearson correlation. Defined as a sanity check on Step 1A's
    scenario premise (OD/solar correlation must be high enough for FWL
    contamination to be a real issue)."""
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den_x = math.sqrt(sum((x - mx) ** 2 for x in xs))
    den_y = math.sqrt(sum((y - my) ** 2 for y in ys))
    if den_x == 0 or den_y == 0:
        return 0.0
    return num / (den_x * den_y)


# ── Module-scoped fixtures ──────────────────────────────────────────────
#
# These are deliberately expensive (30d CL bench, 30d dual-arm). Module
# scope keeps the total suite cost bounded; each test below selects which
# fixture it consumes so independence is preserved.
#
# `weather_mode` parametrization (synth | real) runs the suite twice so a
# synthetic-vs-real comparison is built into the test outputs. Per
# ``feedback_synthetic_vs_real_bench.md``, learning verdicts must survive
# real weather; the synth-only result is informative only as a baseline.


@pytest.fixture(scope="module", params=["synth", "real"], ids=["synth", "real"])
def weather_mode(request) -> str:
    """synth | real. Drives which fixtures construct synthetic vs real
    weather schedules. Step 3A's no-solar test skips under real mode
    (real winter data has non-zero solar; the sanity check is intrinsic
    to synthetic-only)."""
    return request.param


def _real_weather_schedules(n_days: int) -> tuple:
    """Return (outdoor_fn, solar_fn) for a WINTER_TYPICAL window of
    ``n_days`` days. Solar is already W/m² ÷ 1000 ∈ [0, ~1].

    WINTER_TYPICAL (2024-01-01, NE 44.0°N 71.5°W) is the median-year
    winter window per ``_weather_mode.py``; we use it for the headline
    comparison so the result is representative, not a cold-tail extreme.
    """
    outdoor_fn, solar_fn, _max = windowed_real_weather(
        WINTER_TYPICAL.start_day, n_days
    )
    return outdoor_fn, solar_fn


@pytest.fixture(scope="module")
def std_resi_buffer(weather_mode) -> dict[str, Any]:
    """30-day CL bench on standard_residential with solar as a WLS
    regressor.

    synth mode: diurnal_solar + sinusoidal outdoor (sunny days correlated
    with warmer outdoor — Step 1A's OD/solar FWL premise).
    real mode: WINTER_TYPICAL 30-day window (2024-01-01) from the multi-
    year NE Open-Meteo CSV.

    Used by Steps 1A, 2A, 2C.
    """
    n_days = _BENCH_N_DAYS
    if weather_mode == "real":
        outdoor_fn, solar_fn = _real_weather_schedules(n_days)
        config = FullStackConfig(
            n_days=n_days,
            profile_name="standard_residential",
            desired_c=20.5,
            mode="heat",
            noise_sigma=0.1,
            noise_seed=42,
            outdoor_schedule=outdoor_fn,
            model_inputs=[_build_solar_model_input(
                true_ff_coef=-3.0, schedule=solar_fn,
            )],
        )
    else:
        config = FullStackConfig(
            n_days=n_days,
            profile_name="standard_residential",
            outdoor_base_c=-2.0,
            outdoor_diurnal_c=8.0,
            desired_c=20.5,
            mode="heat",
            noise_sigma=0.1,
            noise_seed=42,
            model_inputs=[_build_solar_model_input(true_ff_coef=-3.0)],
        )
    result, obs = _run_full_stack_capture(config)
    return {"config": config, "result": result, "observations": obs,
            "weather_mode": weather_mode,
            "profile": _resolve_profile("standard_residential")}


@pytest.fixture(scope="module")
def living_room_dual_arm(weather_mode) -> Any:
    """30-day bias-attribution comparison on living_room.

    Used by Step 1B (we re-replay the captured CL buffer + OL probe through
    pre-B and post-B WLS configs).

    synth: sinusoidal outdoor, diurnal_solar. real: WINTER_TYPICAL 30-day
    window from the multi-year CSV.

    Solar is configured as a MEASURED model input (``ModelInputSpec`` with
    ``input_role="solar"``) — NOT via the ``solar_schedule`` field. The
    distinction is load-bearing: ``solar_schedule`` is an *unmeasured*
    disturbance that ``full_stack_runner`` does not even wire (the dead
    ``solar_fn`` at full_stack_runner.py:603), so a prior version of this
    fixture that set ``solar_schedule`` got ZERO solar in the closed-loop
    arm and solar-in-plant-but-unrecorded in the open-loop arm — an
    asymmetric, solar-free scenario. A ``ModelInputSpec`` drives the plant
    AND records ``sensor.solar`` in both arms' observations, so Step 1B can
    regress solar as a real feature in both pre-B and post-B replays.
    """
    n_days = 30
    base_kwargs = dict(
        n_days=n_days,
        profile_name="living_room",
        desired_c=20.0,
        mode="heat",
        noise_sigma=0.05,
        noise_seed=42,
        tick_minutes=15.0,
    )
    if weather_mode == "real":
        outdoor_fn, solar_fn = _real_weather_schedules(n_days)
        config = BiasAttributionConfig(
            **base_kwargs,
            outdoor_schedule=outdoor_fn,
            model_inputs=[_build_solar_model_input(
                true_ff_coef=-3.0, schedule=solar_fn,
            )],
        )
    else:
        config = BiasAttributionConfig(
            **base_kwargs,
            outdoor_base_c=-2.0,
            outdoor_diurnal_c=8.0,
            model_inputs=[_build_solar_model_input(true_ff_coef=-3.0)],
        )
    result = run_bias_attribution(config)
    # Attach weather_mode for tests that need to record it.
    result._weather_mode = weather_mode  # type: ignore[attr-defined]
    return result


@pytest.fixture(scope="module")
def std_resi_1r1c_surrogate_buffer(weather_mode) -> dict[str, Any]:
    """30-day CL bench on a 1R1C surrogate of standard_residential.

    Constructed by injecting a degenerate 2R2C profile (tau_couple = 1e9,
    mass_ratio = 1.0, tau_oe = None) so the wall node is thermally isolated
    and contributes ~0 to air dynamics. Same tau_env, hp_gain, forcing,
    and WLS config as ``std_resi_buffer`` — only the wall node differs.

    Used by Step 2B. Parametrized via weather_mode for synth/real symmetry
    with std_resi_buffer.
    """
    parent = PROFILES["standard_residential"]
    surrogate = HouseProfile2R2C(
        name="standard_residential_1r1c_surrogate",
        tau_env=parent.tau_env,
        tau_couple=1e9,        # decouple wall from air
        mass_ratio=1.0,        # irrelevant given tau_couple
        hp_gain=parent.hp_gain,
        tau_oe=None,           # wall has no path to outdoor
        description="1R1C surrogate: 2R2C with wall decoupled.",
    )
    # Stash it into PROFILES under a unique key so FullStackConfig can
    # resolve it by name through the runner's lookup. We restore the dict
    # at fixture teardown to keep other tests' state clean.
    key = "_test_std_resi_1r1c_surrogate"
    PROFILES[key] = surrogate
    try:
        n_days = _BENCH_N_DAYS
        if weather_mode == "real":
            outdoor_fn, solar_fn = _real_weather_schedules(n_days)
            config = FullStackConfig(
                n_days=n_days,
                profile_name=key,
                desired_c=20.5,
                mode="heat",
                noise_sigma=0.1,
                noise_seed=42,
                outdoor_schedule=outdoor_fn,
                model_inputs=[_build_solar_model_input(
                    true_ff_coef=-3.0, schedule=solar_fn,
                )],
            )
        else:
            config = FullStackConfig(
                n_days=n_days,
                profile_name=key,
                outdoor_base_c=-2.0,
                outdoor_diurnal_c=8.0,
                desired_c=20.5,
                mode="heat",
                noise_sigma=0.1,
                noise_seed=42,
                model_inputs=[_build_solar_model_input(true_ff_coef=-3.0)],
            )
        result, obs = _run_full_stack_capture(config)
    finally:
        PROFILES.pop(key, None)
    return {"config": config, "result": result, "observations": obs,
            "profile": surrogate, "weather_mode": weather_mode}


@pytest.fixture(scope="module")
def std_resi_zero_solar_buffer() -> dict[str, Any]:
    """30-day CL bench on standard_residential with solar = 0 everywhere.

    Used by Step 3A. The thermal model still receives outdoor diurnal
    forcing, but solar input is constant zero — so any difference in
    β_outdoor pre-A vs post-A on this buffer cannot be FWL contamination.
    """
    config = FullStackConfig(
        n_days=_BENCH_N_DAYS,
        profile_name="standard_residential",
        outdoor_base_c=-2.0,
        outdoor_diurnal_c=8.0,
        desired_c=20.5,
        mode="heat",
        noise_sigma=0.1,
        noise_seed=42,
        model_inputs=[
            _build_solar_model_input(
                true_ff_coef=-3.0,
                schedule=lambda m: 0.0,
            )
        ],
    )
    result, obs = _run_full_stack_capture(config)
    return {"config": config, "result": result, "observations": obs}


# Standard model_inputs dicts for WLS calls (mirrors bias_attribution's
# format). The "solar" entry corresponds to the ModelInputSpec built by
# ``_build_solar_model_input``.
_SOLAR_MODEL_INPUT_DICT: list[dict[str, Any]] = [
    {"entity_id": "sensor.solar", "name": "solar", "delta_from_room": False}
]


# ── Step 0: Gate verification ───────────────────────────────────────────


class TestStep0_GateVerification:
    """Verifies the upstream observation-buffer gate is actually relaxed.

    Hypothesis: under the relaxed gate (threshold 0.10), a meaningful
    fraction of observations entering the WLS buffer have |room_rate|
    above the strict gate's threshold (0.02). If this is not the case,
    either the upstream gate is still effectively at 0.02 (the bug we
    came to validate), or the scenario produces no transients (in which
    case B's storage column has nothing to identify).
    """

    def test_gate_attribute_is_relaxed(self):
        """Pre-condition check: the controller's gate attribute is 0.10.

        This is a direct read of the controller field; it does not depend
        on any bench execution. Documented here so the human reading the
        failure knows whether the bug returned.
        """
        import inspect

        from custom_components.tasmota_irhvac.pi.pi_controller import (
            PIController,
        )
        from custom_components.tasmota_irhvac.pi.batch_learning import (
            WLS_FIT_RATE_CEILING,
        )
        # The gate is now single-sourced from WLS_FIT_RATE_CEILING (rate-
        # ceiling single-source pass): __init__ sets the field to the constant
        # rather than a bare 0.10 literal. Assert both the effective value and
        # the wiring, so this tripwire still fires if the premise regresses.
        # If the value diverges from 0.10 or the wiring breaks, every other
        # Workstream-B test below loses its premise.
        assert WLS_FIT_RATE_CEILING == 0.10, (
            f"WLS_FIT_RATE_CEILING is {WLS_FIT_RATE_CEILING}, not 0.10. "
            "Workstream B's premise (relaxed buffer admission) is violated; "
            "all B measurements below are meaningless until the gate is fixed."
        )
        src = inspect.getsource(PIController.__init__)
        assert (
            "self._wls_admission_rate_threshold: float = WLS_FIT_RATE_CEILING"
            in src
        ), (
            "Upstream gate is no longer wired to WLS_FIT_RATE_CEILING in "
            "PIController.__init__ — the single source and the runtime gate "
            "may have drifted apart."
        )

    def test_buffer_contains_transients_under_relaxed_gate(
        self, bench_metrics, std_resi_buffer
    ):
        """Hypothesis: with the upstream gate at 0.10, the WLS buffer
        captured during a 30-day bench contains at least 15% transient
        observations (|room_rate| > 0.02).

        Pre-condition: the buffer must be non-empty.
        Primary metric: fraction of obs with |room_rate| > 0.02.
        Pass threshold: fraction ≥ 0.15.

        If this test fails: either the upstream gate is still effectively
        at 0.02 (controller bug returned), or the scenario forcing is too
        gentle to produce transients (scenario problem). The fraction at
        |room_rate| > 0.10 is recorded as a diagnostic — it should be
        ~zero (the relaxed gate's hard cutoff).
        """
        obs = std_resi_buffer["observations"]
        assert len(obs) >= 100, (
            f"buffer too small to characterize ({len(obs)} obs); "
            "scenario likely failed to populate the buffer"
        )
        rates = [abs(o.room_rate) for o in obs]
        n = len(rates)
        frac_above_strict = sum(1 for r in rates if r > GATE_STRICT_THRESHOLD) / n
        frac_above_relaxed = sum(1 for r in rates if r > GATE_RELAXED_THRESHOLD) / n
        bench_metrics["n_obs"] = n
        bench_metrics["frac_above_0.02"] = frac_above_strict
        bench_metrics["frac_above_0.10"] = frac_above_relaxed
        bench_metrics["p50_abs_rate"] = sorted(rates)[n // 2]
        bench_metrics["p95_abs_rate"] = sorted(rates)[int(n * 0.95)]
        # Failure interpretation: see docstring above. No threshold
        # baseline-lock — this fraction is expected to vary with scenario
        # and noise seed, only the floor matters.
        assert frac_above_strict >= STEP0_MIN_TRANSIENT_FRACTION, (
            f"only {frac_above_strict:.1%} of buffer obs have |room_rate| "
            f"> 0.02 (need ≥ {STEP0_MIN_TRANSIENT_FRACTION:.0%}); "
            "either upstream gate is still strict or scenario produces "
            "no transients. Every B-related test below loses its premise."
        )


# ── Step 1A: Workstream A minimum falsifying test ──────────────────────


class TestStep1A_WorkstreamA_FalsifyingTest:
    """Workstream A's hypothesis is that the auto-τ EMA pre-filter on
    outdoor_delta reduces FWL contamination between OD and other slow
    exogenous regressors (here: solar).

    The minimum falsifying test: on a scenario with high OD/solar
    correlation, A must (a) pull β_outdoor closer to closed-loop truth
    and (b) reduce the variance of β_solar across bootstrap sub-samples.
    Both directions must hold for A's hypothesis to survive.
    """

    @staticmethod
    def _scenario_has_od_solar_correlation(
        observations: list[Observation],
    ) -> float:
        """Diagnostic helper: returns |Pearson corr| between actual
        buffer outdoor_temp_c and actual buffer solar values
        (raw_readings["sensor.solar"] populated by the runner per tick).

        Earlier revision of this helper used a synthesized cos() proxy,
        which silently passed the premise check even when the bench
        scenario was producing zero solar. The lesson: premise checks
        must read what the WLS actually saw, not what we think the
        scenario should have produced.
        """
        outdoor = [
            (o.outdoor_temp_c if o.outdoor_temp_c is not None else 0.0)
            for o in observations
        ]
        solar = [
            (o.raw_readings or {}).get("sensor.solar", 0.0)
            for o in observations
        ]
        return abs(_pearson_corr(outdoor, solar))

    def test_scenario_premise_od_solar_correlated(
        self, bench_metrics, std_resi_buffer
    ):
        """Pre-condition for the Step 1A primary test: the scenario must
        actually have OD/solar correlation, otherwise A's FWL mechanism
        has nothing to correct and a null result is uninformative.

        Pass: |corr(outdoor, solar_proxy)| > 0.30 (well above noise on
        a 30-day diurnal-forcing sample). This is a sanity check on the
        scenario, not on Workstream A.
        """
        obs = std_resi_buffer["observations"]
        corr = self._scenario_has_od_solar_correlation(obs)
        bench_metrics["od_solar_corr"] = corr
        assert corr > 0.30, (
            f"OD/solar correlation only {corr:.3f} — scenario has no FWL "
            "premise; A's effect on β_outdoor would be untestable here."
        )

    def test_workstream_a_pulls_beta_outdoor_closer_and_reduces_solar_variance(
        self, bench_metrics, std_resi_buffer
    ):
        """Hypothesis: A's auto-τ EMA pre-filter on outdoor_delta reduces
        FWL contamination → post-A β_outdoor is closer to truth AND
        var(β_solar across bootstrap) is lower than pre-A.

        Pre-condition: scenario must have OD/solar correlation (checked
        by ``test_scenario_premise_od_solar_correlated``).

        Primary assertion: BOTH (a) closeness-improvement on β_outdoor
        AND (b) variance-reduction on β_solar must hold. A bare
        β_outdoor improvement alone is not enough — A could be moving
        in the right direction by chance on this seed.

        What a fail means:
        * If (a) fails: A is not reducing β_outdoor bias here. Either
          the scenario doesn't actually have enough FWL contamination
          (re-check the correlation diagnostic), or A's auto-τ doesn't
          help on this profile/forcing.
        * If (b) fails: A's EMA filter isn't stabilizing the partialled
          solar regression as theory predicts. A may be doing something
          other than what its docstring claims.
        """
        # Truth re-baselined to the 2R2C DC gain (tau_oe-aware, 870d8d5).
        # std_resi has tau_oe=1500 → true gain ~−0.193, not the 1R1C −0.167.
        truth = -std_resi_buffer["profile"].true_seed
        assert abs(truth - (-0.193)) < 0.005, (
            f"truth sanity: got {truth:.4f}, expected ~−0.193"
        )
        obs = std_resi_buffer["observations"]
        feature_order = ["intercept", "outdoor_delta", "solar"]
        # Pre-A: no auto-τ. Otherwise identical config.
        pre_a = _wls_fit(
            observations=obs,
            feature_order=feature_order,
            model_inputs=_SOLAR_MODEL_INPUT_DICT,
            detect_lag=False,
            admission_outlier_multiplier=5.0,
            use_uniform_weights=True,
        )
        # Post-A: auto-τ enabled.
        post_a = _wls_fit(
            observations=obs,
            feature_order=feature_order,
            model_inputs=_SOLAR_MODEL_INPUT_DICT,
            detect_lag=True,
            admission_outlier_multiplier=5.0,
            use_uniform_weights=True,
        )
        beta_pre = _beta_named(pre_a, feature_order)
        beta_post = _beta_named(post_a, feature_order)

        # (a) Closeness on β_outdoor relative to closed-loop truth.
        err_pre = abs(beta_pre["outdoor_delta"] - truth)
        err_post = abs(beta_post["outdoor_delta"] - truth)

        # (b) Variance on β_solar from bootstrap replicates — separately
        # for pre-A and post-A so the comparison is apples-to-apples.
        #
        # Pre-A: raw columns, no auto-τ (detect_lag=False).
        boots_pre = _bootstrap_beta(
            observations=obs,
            feature_order=feature_order,
            model_inputs=_SOLAR_MODEL_INPUT_DICT,
            detect_lag=False,
            n_replicates=BOOTSTRAP_REPLICATES,
            seed=BOOTSTRAP_SEED,
        )
        # Post-A: freeze A's auto-τ at the FULL-sample detected values and
        # bootstrap through the SAME detect_lag=True solve (filter + FWL
        # partialling) via the ``freeze_tau`` seam. Re-running the BIC τ
        # search *per resample* would measure τ-SELECTION instability (BIC
        # dropping solar on some resamples), not coefficient stability —
        # Bug 1 in the Plan A handoff. ``post_a.detected_tau`` carries only
        # interior-accepted τs; fall back to WLS's own applied-τ policy (4h
        # cold-start for outdoor_delta, raw/τ=0 for a rejected model input)
        # so the pinned τ equals what post-A actually applied.
        tau_od_full = post_a.detected_tau.get(
            "outdoor_delta", _OUTDOOR_DELTA_COLD_START_TAU_S
        )
        tau_solar_full = post_a.detected_tau.get("solar", 0.0)
        frozen_tau = {"outdoor_delta": tau_od_full, "solar": tau_solar_full}
        bench_metrics["bootstrap_tau_od_frozen_s"] = tau_od_full
        bench_metrics["bootstrap_tau_solar_frozen_s"] = tau_solar_full
        # Faithfulness check: the pinned-τ solve on the FULL sample must
        # reproduce the post-A (auto-τ) point estimate — the freeze_tau seam
        # keeps the identical FWL-partialling solve, so β should match to
        # ~float precision. A material divergence means the pin is wrong.
        frozen_full = _wls_fit(
            observations=obs,
            feature_order=feature_order,
            model_inputs=_SOLAR_MODEL_INPUT_DICT,
            detect_lag=True,
            admission_outlier_multiplier=5.0,
            use_uniform_weights=True,
            freeze_tau=frozen_tau,
        )
        beta_frozen_full = _beta_named(frozen_full, feature_order)
        bench_metrics["beta_solar_post_a"] = beta_post["solar"]
        bench_metrics["beta_solar_frozen_full"] = beta_frozen_full["solar"]
        bench_metrics["beta_outdoor_frozen_full"] = beta_frozen_full["outdoor_delta"]
        # freeze_faithful_outdoor_abs_err documents that the pinned-τ solve
        # reproduces post-A. On REAL weather it is 0.0 (bit-exact: same OD τ
        # interior-accept, solar raw). On SYNTH it diverges because post-A is
        # itself degenerate there — A's auto-τ rails BOTH regressors (OD →
        # 4h fallback, solar → 8h ceiling) and holds solar (β_solar=0); the
        # bootstrap of a held/knife-edge coefficient is intrinsically noisy.
        # Per feedback_synthetic_vs_real_bench the verdict is read on REAL.
        bench_metrics["freeze_faithful_outdoor_abs_err"] = abs(
            beta_frozen_full["outdoor_delta"] - beta_post["outdoor_delta"]
        )
        boots_post = _bootstrap_beta(
            observations=obs,
            feature_order=feature_order,
            model_inputs=_SOLAR_MODEL_INPUT_DICT,
            detect_lag=True,
            n_replicates=BOOTSTRAP_REPLICATES,
            seed=BOOTSTRAP_SEED,
            freeze_tau=frozen_tau,
        )
        var_solar_pre = _variance([b["solar"] for b in boots_pre])
        var_solar_post = _variance([b["solar"] for b in boots_post])

        bench_metrics["beta_outdoor_pre_a"] = beta_pre["outdoor_delta"]
        bench_metrics["beta_outdoor_post_a"] = beta_post["outdoor_delta"]
        bench_metrics["err_pre_a"] = err_pre
        bench_metrics["err_post_a"] = err_post
        bench_metrics["var_beta_solar_pre_a"] = var_solar_pre
        bench_metrics["var_beta_solar_post_a"] = var_solar_post
        bench_metrics["n_bootstrap_pre"] = len(boots_pre)
        bench_metrics["n_bootstrap_post"] = len(boots_post)
        # Diagnostic: first 3 bootstrap β_solar values from each set.
        # If these are bit-identical across replicates, var=0.0 indicates
        # WLS produced the same result on different resamples — either
        # the bootstrap implementation is degenerate (test bug) or the
        # regression is so over-determined that resampling doesn't shift
        # β within float precision. Either way the variance comparison
        # is meaningless and the test interpretation must say so.
        bench_metrics["bootstrap_pre_solar_0"] = boots_pre[0]["solar"] if boots_pre else 0.0
        bench_metrics["bootstrap_pre_solar_1"] = boots_pre[1]["solar"] if len(boots_pre) > 1 else 0.0
        bench_metrics["bootstrap_pre_solar_2"] = boots_pre[2]["solar"] if len(boots_pre) > 2 else 0.0
        bench_metrics["bootstrap_post_solar_0"] = boots_post[0]["solar"] if boots_post else 0.0
        bench_metrics["bootstrap_post_solar_1"] = boots_post[1]["solar"] if len(boots_post) > 1 else 0.0
        bench_metrics["bootstrap_post_solar_2"] = boots_post[2]["solar"] if len(boots_post) > 2 else 0.0
        # Hard pre-condition: if both errors are tiny (≤ 0.001 ≈ 0.5% of
        # truth), then β_outdoor is already at truth on this buffer and
        # neither A nor anyone else can demonstrably reduce it. Surface
        # this as its own diagnostic so the failure message names the
        # right cause.
        bench_metrics["already_at_truth"] = 1.0 if max(err_pre, err_post) <= 0.001 else 0.0

        # Guard against silent re-degeneration: with the τ frozen, at least
        # one post-A resample must identify a non-zero β_solar. If every
        # replicate zeroes solar, the frozen filter has made solar
        # unidentifiable (e.g. collinear after EMA) and the variance
        # comparison is once again meaningless — the very failure mode the
        # freeze was meant to remove.
        n_post_solar_nonzero = sum(
            1 for b in boots_post if abs(b["solar"]) > 1e-9
        )
        bench_metrics["n_post_solar_nonzero"] = n_post_solar_nonzero
        assert n_post_solar_nonzero >= 1, (
            "Post-A bootstrap β_solar is zero on every replicate even with "
            "τ frozen — solar is unidentifiable under the frozen filter; the "
            "var(β_solar) comparison is degenerate. Inspect "
            f"bootstrap_tau_solar_frozen_s ({tau_solar_full:.0f}s)."
        )

        closer = err_post < err_pre
        less_variance = var_solar_post < var_solar_pre
        if max(err_pre, err_post) <= 0.001:
            pytest.fail(
                "Workstream A test inconclusive: β_outdoor is already at "
                f"truth on this buffer (err_pre={err_pre:.5f}, "
                f"err_post={err_post:.5f}). A's mechanism has no bias to "
                "fix on this scenario. The user-cited pre-A baseline of "
                "~-0.185 (11% off truth) must therefore have come from a "
                "different code path (production CL with RLS bridge, "
                "different horizon, or different forcing) — recompute it "
                "from the relevant configuration before judging A."
            )
        assert closer and less_variance, (
            f"Workstream A falsifying check failed: "
            f"β_outdoor closer-to-truth={closer} "
            f"(err pre={err_pre:.4f}, post={err_post:.4f}); "
            f"β_solar variance-reduced={less_variance} "
            f"(var pre={var_solar_pre:.6f}, post={var_solar_post:.6f}). "
            "Both must hold for A's hypothesis."
        )


# ── Step 1B: Workstream B minimum falsifying test ──────────────────────


class TestStep1B_WorkstreamB_FalsifyingTest:
    """Workstream B's hypothesis is that the storage column (room_rate)
    plus the relaxed admission gate reduces closed-loop bias on
    β_outdoor by absorbing the integrator confound that contaminated
    pre-B identification.

    Falsifying test: on the bias_attribution scenario (living_room, 30d,
    CL/OL dual arm), post-B bias_over_se must be at least 10% lower than
    pre-B. If it isn't, B's mechanism didn't deliver on closed-loop bias
    regardless of β_storage sign or xfail-conversion counts.
    """

    def _replay_arm(
        self,
        observations: list[Observation],
        *,
        post_b: bool,
        detect_lag: bool = True,
    ) -> tuple[dict[str, float], float]:
        """Replay a captured observation set through WLS for pre-B or
        post-B config and return (β dict, SE_outdoor).

        SE is from BatchResult.std_err_lower_bound (the WLS std errors,
        same field bias_attribution test uses for ol_se).

        Solar is a MEASURED regressor in BOTH arms (Bug 2 fix): the
        living_room scenario now drives solar via a ModelInputSpec, so the
        observations carry ``sensor.solar``. Including it in both pre-B and
        post-B controls for the solar omitted-variable so the pre→post bias
        change isolates B's storage column, not a solar confound.
        """
        if post_b:
            feature_order = ["intercept", "outdoor_delta", "room_rate", "solar"]
            multiplier = 5.0
        else:
            feature_order = ["intercept", "outdoor_delta", "solar"]
            multiplier = 1.0
        res = _wls_fit(
            observations=observations,
            feature_order=feature_order,
            model_inputs=_SOLAR_MODEL_INPUT_DICT,
            detect_lag=detect_lag,
            admission_outlier_multiplier=multiplier,
            use_uniform_weights=True,
        )
        beta = _beta_named(res, feature_order)
        idx = feature_order.index("outdoor_delta")
        se_list = getattr(res, "beta_std_err", None) or []
        se = se_list[idx] if idx < len(se_list) else float("nan")
        return beta, se

    def test_premise_arms_capture_real_observations(
        self, bench_metrics, living_room_dual_arm
    ):
        """Pre-condition: both CL and OL arms must have buffers we can
        replay. If the bias-attribution runner produced empty observation
        sets, the Step 1B comparison is structurally meaningless.
        """
        cl_obs = living_room_dual_arm.closed_loop.raw_full_stack.history
        ol_obs = living_room_dual_arm.open_loop.raw_open_loop.observations
        bench_metrics["cl_n_history"] = len(cl_obs)
        bench_metrics["ol_n_obs"] = len(ol_obs)
        assert len(cl_obs) > 100 and len(ol_obs) > 100, (
            "bias_attribution arms returned implausibly small data — "
            "Step 1B's primary comparison would be on noise."
        )

    def test_workstream_b_reduces_bias_over_se(
        self, bench_metrics, living_room_dual_arm
    ):
        """Hypothesis: post-B bias_over_se < 0.90 × pre-B bias_over_se.

        Both bias and SE are recomputed by replaying the captured CL
        observation buffer and OL probe observations through pre-B and
        post-B WLS configs. SE here is the WLS standard error on
        β_outdoor for the OL replay (this matches the existing
        test_outdoor_delta_bias_is_measured convention: |bias|/ol_se).

        What a fail means: B did not reduce closed-loop bias on this
        scenario. B's hypothesis is refuted regardless of β_storage sign,
        xfail counts, or downstream effects. Diagnose by:
        * Inspecting bench_metrics["delta_bias"] — did bias move at all?
        * Inspecting bench_metrics["delta_se"] — did SE move at all?
        * If both moved but the *ratio* didn't improve, B is trading
          equally on both sides → no net inferential gain.
        """
        # Pull the captured buffers from the dual-arm result.
        # CL arm: production WLS final_coefs are NOT what we want here —
        # we want the *raw observations* the WLS saw, so we can re-fit.
        cl_arm = living_room_dual_arm.closed_loop
        ol_arm = living_room_dual_arm.open_loop
        # Both arms expose the exact observation set their WLS saw via
        # ArmResult.observations (carrying raw_readings incl. sensor.solar).
        cl_pi_buf = self._extract_cl_buffer(cl_arm)
        ol_observations = ol_arm.raw_open_loop.observations

        cl_pre, _ = self._replay_arm(cl_pi_buf, post_b=False)
        ol_pre, ol_se_pre = self._replay_arm(ol_observations, post_b=False)
        cl_post, _ = self._replay_arm(cl_pi_buf, post_b=True)
        ol_post, ol_se_post = self._replay_arm(ol_observations, post_b=True)

        cl_beta_pre = cl_pre["outdoor_delta"]
        ol_beta_pre = ol_pre["outdoor_delta"]
        cl_beta_post = cl_post["outdoor_delta"]
        ol_beta_post = ol_post["outdoor_delta"]
        # Record solar β so Step 4 can confirm solar is genuinely
        # identified (not held) in both arms now that it's measured.
        bench_metrics["cl_beta_solar_pre_b"] = cl_pre.get("solar", float("nan"))
        bench_metrics["ol_beta_solar_pre_b"] = ol_pre.get("solar", float("nan"))
        bench_metrics["cl_beta_solar_post_b"] = cl_post.get("solar", float("nan"))
        bench_metrics["ol_beta_solar_post_b"] = ol_post.get("solar", float("nan"))

        bias_pre = cl_beta_pre - ol_beta_pre
        bias_post = cl_beta_post - ol_beta_post
        # Guard ol_se against pathological zero; we want a clear failure
        # signal if SE collapses rather than NaN propagation.
        bias_over_se_pre = abs(bias_pre) / ol_se_pre if ol_se_pre > 0 else float("inf")
        bias_over_se_post = abs(bias_post) / ol_se_post if ol_se_post > 0 else float("inf")

        bench_metrics["cl_beta_pre_b"] = cl_beta_pre
        bench_metrics["ol_beta_pre_b"] = ol_beta_pre
        bench_metrics["cl_beta_post_b"] = cl_beta_post
        bench_metrics["ol_beta_post_b"] = ol_beta_post
        bench_metrics["bias_pre_b"] = bias_pre
        bench_metrics["bias_post_b"] = bias_post
        bench_metrics["ol_se_pre_b"] = ol_se_pre
        bench_metrics["ol_se_post_b"] = ol_se_post
        bench_metrics["bias_over_se_pre_b"] = bias_over_se_pre
        bench_metrics["bias_over_se_post_b"] = bias_over_se_post
        bench_metrics["delta_bias"] = bias_post - bias_pre
        bench_metrics["delta_se"] = ol_se_post - ol_se_pre

        target = STEP1B_BIAS_REDUCTION_FRACTION * bias_over_se_pre
        assert bias_over_se_post < target, (
            f"Workstream B falsifying check failed: "
            f"bias_over_se pre-B = {bias_over_se_pre:.2f}σ, "
            f"post-B = {bias_over_se_post:.2f}σ; "
            f"need < {target:.2f}σ (10% reduction). "
            f"B's mechanism did not reduce closed-loop bias on this scenario."
        )

    @staticmethod
    def _extract_cl_buffer(cl_arm) -> list[Observation]:
        """Return the exact CL observation buffer the production WLS saw.

        bias_attribution now exposes the snapshotted buffer on
        ``ArmResult.observations`` (the same list it built the
        IdentifiabilityReport from), so we use it directly. These carry
        ``raw_readings`` — including model-input sensors like
        ``sensor.solar`` — so Step 1B can replay solar as a real feature.
        This replaced a history-reconstruction fallback that dropped
        ``raw_readings`` entirely and therefore silently regressed without
        solar.
        """
        obs = getattr(cl_arm, "observations", None)
        if not obs:
            raise RuntimeError(
                "Closed-loop arm exposed no observation buffer — "
                "bias_attribution must populate ArmResult.observations."
            )
        return list(obs)


# ── Step 2A: Integrator-as-omitted-variable ──────────────────────────


class TestStep2A_IntegratorOmittedVariable:
    """Tests whether the PI integrator is the primary confound on the
    β_outdoor ~10% bias. If we add the integrator value at observation
    time as a WLS regressor and β_outdoor moves substantially toward the
    closed-loop truth, that's evidence the integrator is an omitted
    variable contaminating outdoor_delta's identification.

    Architectural constraint: Observation does not currently log the
    integrator value at obs time. We reconstruct it by tick-matching
    obs.wall_time → history[*]["integral"]. The reconstruction is
    test-side; no controller change.

    Minimum logging addition proposed if this approach proves unstable:
    add ``integral_at_obs: float | None`` to ``Observation`` and populate
    it in pi_controller's buffer-admission path. Single field, single
    callsite. Not done in this session per the no-controller-changes
    constraint.
    """

    @staticmethod
    def _build_obs_with_integrator(
        observations: list[Observation],
        history: list[dict],
        tick_min: float,
    ) -> tuple[list[Observation], list[float]]:
        """Return (observations, integrator_values) aligned by wall_time.

        For each observation, find the history row whose tick closest
        matches obs.wall_time. Returns the subset of observations for
        which a match exists, plus the parallel integrator list.
        """
        sim_epoch_ts = _SIM_EPOCH.timestamp()
        # Pre-compute history → integral lookup keyed by tick index.
        tick_to_integral: dict[int, float] = {
            h["tick"]: h.get("integral", 0.0) for h in history
        }
        matched_obs: list[Observation] = []
        integrators: list[float] = []
        for o in observations:
            # tick_idx = round((wall_time - epoch_ts) / (tick_min × 60)) - 1
            sim_clock = o.wall_time - sim_epoch_ts
            tick_idx = int(round(sim_clock / (tick_min * 60.0))) - 1
            if tick_idx in tick_to_integral:
                matched_obs.append(o)
                integrators.append(tick_to_integral[tick_idx])
        return matched_obs, integrators

    def test_premise_can_match_buffer_to_history(
        self, bench_metrics, std_resi_buffer
    ):
        """Pre-condition: buffer-to-history match rate ≥ 80%. If the
        wall_time → tick join doesn't find most of the buffer, the
        reconstruction is unreliable and the integrator OV test would
        be inconclusive.
        """
        obs = std_resi_buffer["observations"]
        history = std_resi_buffer["result"].history
        tick_min = std_resi_buffer["config"].tick_minutes
        matched, _ = self._build_obs_with_integrator(obs, history, tick_min)
        match_rate = len(matched) / len(obs) if obs else 0.0
        bench_metrics["n_obs"] = len(obs)
        bench_metrics["n_matched"] = len(matched)
        bench_metrics["match_rate"] = match_rate
        assert match_rate >= 0.80, (
            f"Only {match_rate:.0%} of buffer observations match to "
            "history ticks. Integrator reconstruction unreliable; "
            "Step 2A's hypothesis can't be tested cleanly without the "
            "proposed Observation.integral_at_obs field."
        )

    def test_adding_integrator_pulls_beta_outdoor_closer(
        self, bench_metrics, std_resi_buffer
    ):
        """Hypothesis: when the PI integrator state at obs time is added
        as a WLS regressor, β_outdoor moves at least 5% closer to truth
        AND the integrator coefficient is positive (a higher integral
        means the controller is already compensating, so a less-negative
        outdoor_delta is attributed to outdoor effect).

        Pre-condition: ``test_premise_can_match_buffer_to_history`` must
        pass first; without ≥80% match rate the reconstruction can't
        carry the test.

        What a fail means:
        * β_outdoor doesn't move at all → integrator is not load-bearing
          here. Look elsewhere (wall node, solar, sensor lag).
        * β_outdoor moves but not toward truth → integrator is correlated
          with outdoor but introducing it didn't separate them well.
          Possible collinearity; FWL ordering matters.
        * Integrator coefficient has wrong sign → the mechanism is
          opposite to what the hypothesis claims; rethink the theory.
        """
        obs = std_resi_buffer["observations"]
        history = std_resi_buffer["result"].history
        tick_min = std_resi_buffer["config"].tick_minutes
        matched, integrators = self._build_obs_with_integrator(
            obs, history, tick_min
        )

        # Base config: outdoor_delta + solar, no integrator.
        feature_order_base = ["intercept", "outdoor_delta", "solar"]
        base = _wls_fit(
            observations=matched,
            feature_order=feature_order_base,
            model_inputs=_SOLAR_MODEL_INPUT_DICT,
            detect_lag=True,
            admission_outlier_multiplier=5.0,
            use_uniform_weights=True,
        )
        base_beta = _beta_named(base, feature_order_base)

        # Augmented config: add integrator as a model_input. We use the
        # ModelInputSpec dict format the WLS understands. The values come
        # from our reconstruction; for the WLS to actually see them we
        # need to attach them to the observations via a synthetic input
        # entity. The cleanest in-API way is to construct a new
        # observation list with the integrator value present.
        # Since Observation has no integrator field, we encode it via a
        # synthetic model_input dict whose values are looked up from a
        # parallel array. This requires a tiny shim — we do it via a
        # closure that builds the input vectors directly.
        # Because the WLS API takes model_inputs through entity-id
        # lookup on the observation object (it grabs raw_readings), we
        # approximate by mapping integrator into the observation's
        # raw_readings dict if available.
        aug_observations: list[Observation] = []
        for o, integ in zip(matched, integrators):
            # Observation is a frozen dataclass — must use replace().
            # raw_readings (if present) is the dict the WLS uses for
            # model_input lookup. If absent, we set a fresh dict.
            raw = dict(getattr(o, "raw_readings", {}) or {})
            raw["sensor.integrator"] = integ
            aug_observations.append(replace(o, raw_readings=raw))

        feature_order_aug = ["intercept", "outdoor_delta", "solar", "integrator"]
        integrator_input_dict = _SOLAR_MODEL_INPUT_DICT + [
            {"entity_id": "sensor.integrator", "name": "integrator",
             "delta_from_room": False}
        ]
        try:
            aug = _wls_fit(
                observations=aug_observations,
                feature_order=feature_order_aug,
                model_inputs=integrator_input_dict,
                detect_lag=True,
                admission_outlier_multiplier=5.0,
                use_uniform_weights=True,
            )
        except RuntimeError as exc:
            pytest.fail(
                f"Augmented WLS could not fit with integrator column: {exc}. "
                "This is a test-implementation gap: the WLS path requires "
                "model_input values to be present on each observation, and "
                "our reconstruction (raw_readings injection) may not be "
                "compatible with the current Observation API. Minimum fix: "
                "add Observation.integral_at_obs and populate in pi_controller "
                "buffer-admission path; rerun this test."
            )
        aug_beta = _beta_named(aug, feature_order_aug)

        # Truth re-baselined to the 2R2C DC gain (tau_oe-aware, 870d8d5).
        truth = -std_resi_buffer["profile"].true_seed
        err_base = abs(base_beta["outdoor_delta"] - truth)
        err_aug = abs(aug_beta["outdoor_delta"] - truth)
        proximity_gain = (
            (err_base - err_aug) / err_base if err_base > 0 else 0.0
        )

        bench_metrics["beta_outdoor_base"] = base_beta["outdoor_delta"]
        bench_metrics["beta_outdoor_aug"] = aug_beta["outdoor_delta"]
        bench_metrics["beta_integrator"] = aug_beta["integrator"]
        bench_metrics["err_base"] = err_base
        bench_metrics["err_aug"] = err_aug
        bench_metrics["proximity_gain"] = proximity_gain

        # Both conditions must hold.
        moved_closer = proximity_gain >= STEP2A_MIN_PROXIMITY_GAIN
        integrator_sign_ok = aug_beta["integrator"] > 0
        assert moved_closer and integrator_sign_ok, (
            f"Step 2A failed: proximity_gain={proximity_gain:.3f} "
            f"(need ≥ {STEP2A_MIN_PROXIMITY_GAIN}); "
            f"β_integrator={aug_beta['integrator']:.4f} (need > 0). "
            "Integrator is not the primary β_outdoor confound on this scenario."
        )


# ── Step 2B: Wall-node omitted variable ────────────────────────────────


class TestStep2B_WallNodeOmittedVariable:
    """Tests whether the 2R2C wall node's unmodeled thermal lag is a
    significant bias contributor on β_outdoor. Compare β_outdoor bias
    relative to truth on (1) a 1R1C-surrogate plant (wall decoupled)
    versus (2) the standard 2R2C plant. If the 1R1C bias is at least
    30% smaller, the wall node's lag is implicated.

    Note: ``PROFILES_1R1C`` exists in the bench but is not consumed by
    ``full_stack_runner`` (the runner only constructs ``ThermalModel2R2C``).
    Rather than introduce a 1R1C-capable runner variant (which would
    require new infrastructure), we degenerate the 2R2C plant by setting
    tau_couple very large and mass_ratio = 1 — wall node thermally
    isolated, contributes ~0 to air dynamics. Same hp_gain, tau_env,
    forcing, WLS config as the 2R2C run. The only difference is the
    wall node's presence vs. effective absence.
    """

    def test_premise_surrogate_truth_matches_2r2c_truth(
        self, bench_metrics, std_resi_1r1c_surrogate_buffer
    ):
        """Pre-condition: the 1R1C surrogate must have the same closed-
        loop truth value for β_outdoor as the 2R2C standard_residential
        (since hp_gain and tau_env are identical). If they don't match,
        the comparison is confounded by a different truth target.
        """
        prof = std_resi_1r1c_surrogate_buffer["profile"]
        truth = -1.0 / (prof.hp_gain * prof.tau_env)
        bench_metrics["surrogate_truth"] = truth
        bench_metrics["std_resi_truth"] = TRUTH_STD_RESIDENTIAL
        assert abs(truth - TRUTH_STD_RESIDENTIAL) < 1e-3, (
            f"surrogate truth ({truth:.4f}) differs from std_resi truth "
            f"({TRUTH_STD_RESIDENTIAL:.4f}); 1R1C/2R2C comparison "
            "isn't on a common ground truth."
        )

    def test_1r1c_surrogate_has_smaller_bias(
        self,
        bench_metrics,
        std_resi_buffer,
        std_resi_1r1c_surrogate_buffer,
    ):
        """Hypothesis: removing the wall node (1R1C surrogate) reduces
        β_outdoor bias by at least 30% relative to the 2R2C plant under
        the same WLS config.

        What a fail means: wall dynamics are NOT the primary β_outdoor
        bias contributor on this scenario. Don't add a lagged-filtered
        outdoor regressor — fix is elsewhere.
        """
        feature_order = ["intercept", "outdoor_delta", "solar"]

        def _fit(obs):
            res = _wls_fit(
                observations=obs,
                feature_order=feature_order,
                model_inputs=_SOLAR_MODEL_INPUT_DICT,
                detect_lag=True,
                admission_outlier_multiplier=5.0,
                use_uniform_weights=True,
            )
            return _beta_named(res, feature_order)["outdoor_delta"]

        beta_2r2c = _fit(std_resi_buffer["observations"])
        beta_1r1c = _fit(std_resi_1r1c_surrogate_buffer["observations"])

        # Per-plant truth: the 2R2C plant (tau_oe=1500) and its 1R1C surrogate
        # (tau_oe=None) have genuinely different DC gains. Measuring each β
        # against its OWN truth isolates wall-node identification bias from the
        # DC-gain difference (which is not a "bias").
        truth_2r2c = -std_resi_buffer["profile"].true_seed   # ~−0.193
        truth_1r1c = TRUTH_STD_RESIDENTIAL                    # −0.1667 (surrogate, tau_oe=None)
        bias_2r2c = abs(beta_2r2c - truth_2r2c)
        bias_1r1c = abs(beta_1r1c - truth_1r1c)
        ratio = bias_1r1c / bias_2r2c if bias_2r2c > 0 else float("inf")

        bench_metrics["beta_2r2c"] = beta_2r2c
        bench_metrics["beta_1r1c"] = beta_1r1c
        bench_metrics["bias_2r2c"] = bias_2r2c
        bench_metrics["bias_1r1c"] = bias_1r1c
        bench_metrics["bias_ratio_1r1c_over_2r2c"] = ratio

        assert ratio <= STEP2B_MAX_RATIO_1R1C_OVER_2R2C, (
            f"1R1C bias ({bias_1r1c:.4f}) is not at least 30% smaller "
            f"than 2R2C bias ({bias_2r2c:.4f}); ratio = {ratio:.3f} "
            f"(threshold ≤ {STEP2B_MAX_RATIO_1R1C_OVER_2R2C}). "
            "Wall dynamics are not the primary β_outdoor bias contributor."
        )


class TestStep2B_WallNodeOV_CorrectedSurrogate:
    """Re-measurement of Step 2B with a correctly-decoupled 1R1C
    surrogate.

    BACKGROUND: the original Step 2B above used a surrogate that set
    ``tau_couple=1e9`` and ``tau_oe=None`` but kept ``solar_wall_fraction=0.7``
    (the profile default). With no path out of the wall, ~70% of solar
    gain accumulated in the wall indefinitely. Direct wall_temp
    measurement (added 2026-06-12) showed the surrogate's wall drifted
    by 44–86 °C over 72 h on the profiles tested — not 1R1C behavior.

    The original Step 2B's stored bench_metrics are preserved as a
    historical artifact for forensic comparison:
      * std_resi WINTER_TYPICAL real:  bias_ratio = 0.267
      * std_resi WINTER_TYPICAL synth: bias_ratio = 0.759

    This class is the corrected measurement: the surrogate ALSO sets
    ``solar_wall_fraction=0.0`` so the wall is truly decoupled. Pre-test
    direct wall_temp verification confirms range = 0 °C across the
    30-day run. The original Step 2B's test and stored baseline are
    intentionally left unchanged.
    """

    @staticmethod
    def _make_corrected_surrogate(
        parent: HouseProfile2R2C,
    ) -> HouseProfile2R2C:
        return HouseProfile2R2C(
            name=f"{parent.name}_1r1c_corrected",
            tau_env=parent.tau_env,
            tau_couple=1e9,
            mass_ratio=1.0,
            hp_gain=parent.hp_gain,
            tau_oe=None,
            solar_wall_fraction=0.0,
            description=f"Corrected 1R1C surrogate of {parent.name}.",
        )

    def test_corrected_surrogate_pins_wall_temp(
        self, bench_metrics, weather_mode
    ):
        """Direct measurement: with the corrected surrogate, wall_temp
        must stay within 0.05 °C across the full 30-day run. This is the
        pre-condition for the bias-ratio re-measurement below to be
        meaningful.
        """
        parent = PROFILES["standard_residential"]
        key = "_test_corrected_std_resi_1r1c"
        PROFILES[key] = self._make_corrected_surrogate(parent)
        try:
            if weather_mode == "real":
                outdoor_fn, solar_fn = _real_weather_schedules(_BENCH_N_DAYS)
                config = FullStackConfig(
                    n_days=_BENCH_N_DAYS, profile_name=key, desired_c=20.5,
                    mode="heat", noise_sigma=0.1, noise_seed=42,
                    outdoor_schedule=outdoor_fn,
                    model_inputs=[_build_solar_model_input(
                        true_ff_coef=-3.0, schedule=solar_fn,
                    )],
                )
            else:
                config = FullStackConfig(
                    n_days=_BENCH_N_DAYS, profile_name=key,
                    outdoor_base_c=-2.0, outdoor_diurnal_c=8.0,
                    desired_c=20.5, mode="heat", noise_sigma=0.1,
                    noise_seed=42,
                    model_inputs=[_build_solar_model_input(true_ff_coef=-3.0)],
                )
            result, _ = _run_full_stack_capture(config)
        finally:
            PROFILES.pop(key, None)
        wall_temps = [
            h["wall_temp"] for h in result.history
            if h.get("wall_temp") is not None
        ]
        wall_range = max(wall_temps) - min(wall_temps) if wall_temps else float("inf")
        bench_metrics["wall_temp_range"] = wall_range
        assert wall_range < 0.05, (
            f"corrected surrogate wall_temp range = {wall_range:.4f}°C "
            "over 30 days; structural decoupling failed."
        )

    def test_corrected_bias_ratio(
        self, bench_metrics, std_resi_buffer, weather_mode
    ):
        """Re-measurement of bias_ratio with the corrected surrogate.

        Records the value but does NOT assert against the original
        Step 2B threshold. The point is to document what the corrected
        number actually is so the design discussion can use it.
        """
        parent = PROFILES["standard_residential"]
        key = "_test_corrected_std_resi_1r1c_bias"
        PROFILES[key] = self._make_corrected_surrogate(parent)
        try:
            if weather_mode == "real":
                outdoor_fn, solar_fn = _real_weather_schedules(_BENCH_N_DAYS)
                config = FullStackConfig(
                    n_days=_BENCH_N_DAYS, profile_name=key, desired_c=20.5,
                    mode="heat", noise_sigma=0.1, noise_seed=42,
                    outdoor_schedule=outdoor_fn,
                    model_inputs=[_build_solar_model_input(
                        true_ff_coef=-3.0, schedule=solar_fn,
                    )],
                )
            else:
                config = FullStackConfig(
                    n_days=_BENCH_N_DAYS, profile_name=key,
                    outdoor_base_c=-2.0, outdoor_diurnal_c=8.0,
                    desired_c=20.5, mode="heat", noise_sigma=0.1,
                    noise_seed=42,
                    model_inputs=[_build_solar_model_input(true_ff_coef=-3.0)],
                )
            _result_corr, obs_corr = _run_full_stack_capture(config)
        finally:
            PROFILES.pop(key, None)

        feature_order = ["intercept", "outdoor_delta", "solar"]

        def _fit(obs):
            res = _wls_fit(
                observations=obs,
                feature_order=feature_order,
                model_inputs=_SOLAR_MODEL_INPUT_DICT,
                detect_lag=True,
                admission_outlier_multiplier=5.0,
                use_uniform_weights=True,
            )
            return _beta_named(res, feature_order)["outdoor_delta"]

        beta_2r2c = _fit(std_resi_buffer["observations"])
        beta_corrected = _fit(obs_corr)
        # Per-plant truth: 2R2C plant vs its corrected 1R1C surrogate
        # (tau_oe=None, solar_wall_fraction=0 → true gain −0.1667).
        truth_2r2c = -std_resi_buffer["profile"].true_seed   # ~−0.193
        truth_corrected = TRUTH_STD_RESIDENTIAL              # −0.1667 (surrogate, tau_oe=None)
        bias_2r2c = abs(beta_2r2c - truth_2r2c)
        bias_corrected = abs(beta_corrected - truth_corrected)
        ratio = bias_corrected / bias_2r2c if bias_2r2c > 0 else float("inf")
        bench_metrics["beta_2r2c"] = beta_2r2c
        bench_metrics["beta_1r1c_corrected"] = beta_corrected
        bench_metrics["bias_2r2c"] = bias_2r2c
        bench_metrics["bias_1r1c_corrected"] = bias_corrected
        bench_metrics["bias_ratio_corrected"] = ratio
        # Live assertion (promoted from recording-only): the corrected,
        # truly-decoupled 1R1C surrogate must show ≥30% smaller β_outdoor
        # bias than the 2R2C plant, each measured against its OWN per-plant
        # truth. Prior broken-surrogate ratios (common-truth): real 0.267,
        # synth 0.759.
        assert ratio <= STEP2B_MAX_RATIO_1R1C_OVER_2R2C, (
            f"corrected 1R1C bias ({bias_corrected:.4f}) is not at least 30% "
            f"smaller than 2R2C bias ({bias_2r2c:.4f}); ratio = {ratio:.3f} "
            f"(threshold ≤ {STEP2B_MAX_RATIO_1R1C_OVER_2R2C}). Wall dynamics "
            "are not the primary β_outdoor bias contributor on this scenario."
        )


# ── Step 2C: β_storage stability ───────────────────────────────────────


class TestStep2C_StorageStability:
    """Tests whether β_storage is a stable physical estimate in the WLS
    regression. If varying the WLS-time admission filter changes β_storage
    by more than 25%, the estimator is ill-conditioned for the storage
    term — important context for deciding whether to keep the storage
    column regardless of what Step 1B shows.
    """

    def test_storage_coefficient_stable_across_admission_thresholds(
        self, bench_metrics, std_resi_buffer
    ):
        """Hypothesis: β_storage values across three admission multipliers
        (1.0×, 2.0×, 5.0× the base threshold) vary by less than 25%.

        Pre-condition: buffer must have transients (Step 0 verified).

        Primary metric: max(β_storage) / min(β_storage). Must be ≤ 1.25.
        Sign reversal is treated as failure (the ratio computation
        compares absolute values; we record raw values too).

        What a fail means: β_storage is not an identifiable physical
        parameter on this data. Either the data lacks the variation
        needed (more aggressive setpoint excitation would help) or the
        regression form is mis-specified (e.g., the dT/dt column is
        collinear with another). Either way, the storage column should
        not be relied on for downstream physical interpretation —
        keeping it for bias-reduction is still possible if Step 1B
        passes, but treat the coefficient as nuisance, not signal.
        """
        obs = std_resi_buffer["observations"]
        feature_order = ["intercept", "outdoor_delta", "solar", "room_rate"]
        betas: dict[float, float] = {}
        for mult in (1.0, 2.0, 5.0):
            try:
                res = _wls_fit(
                    observations=obs,
                    feature_order=feature_order,
                    model_inputs=_SOLAR_MODEL_INPUT_DICT,
                    detect_lag=True,
                    admission_outlier_multiplier=mult,
                    use_uniform_weights=True,
                )
            except RuntimeError:
                # At multiplier=1.0 the buffer may have too few eligible
                # transients to identify room_rate at all; record as NaN
                # and let the spread computation fail loudly below if
                # we can't form a comparison.
                betas[mult] = float("nan")
                continue
            betas[mult] = _beta_named(res, feature_order)["room_rate"]

        bench_metrics["beta_storage_x1"] = betas[1.0]
        bench_metrics["beta_storage_x2"] = betas[2.0]
        bench_metrics["beta_storage_x5"] = betas[5.0]

        valid = [v for v in betas.values() if math.isfinite(v) and v != 0]
        if len(valid) < 2:
            pytest.fail(
                f"β_storage could not be estimated for ≥2 admission "
                f"multipliers (got values {betas}). Step 2C inconclusive — "
                "buffer likely lacks transient diversity at strict "
                "admission. Re-run with longer horizon or more aggressive "
                "setpoint excitation."
            )
        abs_values = [abs(v) for v in valid]
        signs = {v > 0 for v in valid}
        spread = max(abs_values) / min(abs_values) if min(abs_values) > 0 else float("inf")
        bench_metrics["spread_ratio"] = spread
        bench_metrics["sign_consistent"] = 1.0 if len(signs) == 1 else 0.0
        assert spread <= STEP2C_MAX_SPREAD_RATIO and len(signs) == 1, (
            f"β_storage unstable: values {betas}, max/min = {spread:.3f} "
            f"(threshold ≤ {STEP2C_MAX_SPREAD_RATIO}); "
            f"signs consistent={len(signs) == 1}. "
            "Storage term is not identifiable as a physical parameter here."
        )


# ── Step 3A: A's effect without OD/solar correlation ───────────────────


class TestStep3A_AWithoutCorrelation:
    """Sanity check on Workstream A's mechanism: when solar is constant
    zero, FWL has nothing to correct, so β_outdoor should be essentially
    identical pre-A and post-A. If it isn't, A is doing something beyond
    FWL correction.
    """

    def test_premise_solar_is_zero(
        self, bench_metrics, std_resi_zero_solar_buffer
    ):
        """Pre-condition: the captured buffer's solar values are
        effectively zero. If a non-zero solar leaked through (e.g., from
        the runner's default forcing path), this scenario doesn't isolate
        A's mechanism.
        """
        obs = std_resi_zero_solar_buffer["observations"]
        # The Observation may carry solar via raw_readings; if so we
        # check it. Otherwise we check the runner's history.
        history = std_resi_zero_solar_buffer["result"].history
        # Runner records model-input values per tick as ``input_<name>``
        # (see full_stack_runner.py history.append).
        solar_vals = [abs(h["input_solar"]) for h in history if "input_solar" in h]
        if not solar_vals:
            pytest.fail(
                "history rows have no input_solar field — scenario "
                "premise unverifiable; test infrastructure bug, not a "
                "Workstream-A result."
            )
        max_solar = max(solar_vals)
        bench_metrics["max_solar"] = max_solar
        assert max_solar < 1e-6, (
            f"max solar value in history is {max_solar} — scenario did "
            "not actually zero out solar; Step 3A premise violated."
        )

    def test_beta_outdoor_invariant_under_a_when_no_solar(
        self, bench_metrics, std_resi_zero_solar_buffer
    ):
        """Hypothesis: |β_outdoor pre-A − β_outdoor post-A| < 0.01 when
        solar is constant zero.

        If this fails: A's auto-τ is doing something other than FWL
        correction (perhaps biasing the base regression even in the
        absence of cross-regressor confounders). That would be a
        mechanism mismatch worth understanding before relying on A in
        production.
        """
        obs = std_resi_zero_solar_buffer["observations"]
        feature_order = ["intercept", "outdoor_delta", "solar"]
        pre_a = _wls_fit(
            observations=obs,
            feature_order=feature_order,
            model_inputs=_SOLAR_MODEL_INPUT_DICT,
            detect_lag=False,
            admission_outlier_multiplier=5.0,
            use_uniform_weights=True,
        )
        post_a = _wls_fit(
            observations=obs,
            feature_order=feature_order,
            model_inputs=_SOLAR_MODEL_INPUT_DICT,
            detect_lag=True,
            admission_outlier_multiplier=5.0,
            use_uniform_weights=True,
        )
        beta_pre = _beta_named(pre_a, feature_order)["outdoor_delta"]
        beta_post = _beta_named(post_a, feature_order)["outdoor_delta"]
        delta = abs(beta_post - beta_pre)
        bench_metrics["beta_outdoor_pre_a"] = beta_pre
        bench_metrics["beta_outdoor_post_a"] = beta_post
        bench_metrics["delta_beta"] = delta
        assert delta < STEP3A_MAX_DELTA_BETA, (
            f"|β_outdoor post-A − pre-A| = {delta:.4f} exceeds "
            f"{STEP3A_MAX_DELTA_BETA} when solar is zero. "
            "A is doing something beyond FWL correction — investigate "
            "before relying on A's mechanism in production."
        )


# ── Step 3B: B's effect on transient comfort ───────────────────────────


class TestStep3B_BTransientComfort:
    """Even if B doesn't reduce closed-loop β_outdoor bias (Step 1B
    falsifies), B might still help on transient comfort by improving
    setpoint prediction during high-|room_rate| ticks. Measure mean
    setpoint-prediction error during transient periods under pre-B vs
    post-B WLS coefficients.

    This test is independent of Step 1B's outcome — it answers a
    separate value-proposition question.
    """

    def test_post_b_improves_transient_setpoint_prediction(
        self, bench_metrics, std_resi_buffer
    ):
        """Hypothesis: post-B WLS coefficients applied to transient ticks
        (|room_rate| > 0.02) produce smaller mean |setpoint prediction
        error| than pre-B coefficients applied to the same ticks.

        Prediction model: y_pred = β·x where x is the WLS feature vector
        the regression was fit on, and y_pred is the predicted
        (hp_setpoint − current_c). Compared to the actual (hp_setpoint −
        current_c) recorded on the transient observation.

        What a fail means: B's storage column doesn't help with
        setpoint prediction on transients either — B has no
        demonstrable value proposition on this scenario. Combined with
        a Step 1B failure, this would close the door on B as
        implemented.
        """
        all_obs = std_resi_buffer["observations"]
        transients = [
            o for o in all_obs if abs(o.room_rate) > GATE_STRICT_THRESHOLD
        ]
        bench_metrics["n_transient_obs"] = len(transients)
        if len(transients) < 20:
            pytest.skip(
                f"Only {len(transients)} transient observations — "
                "insufficient for a meaningful prediction error compare. "
                "Re-run with more aggressive forcing or a longer horizon."
            )

        feature_order_pre = ["intercept", "outdoor_delta", "solar"]
        feature_order_post = ["intercept", "outdoor_delta", "solar", "room_rate"]

        pre = _wls_fit(
            observations=all_obs,
            feature_order=feature_order_pre,
            model_inputs=_SOLAR_MODEL_INPUT_DICT,
            detect_lag=True,
            admission_outlier_multiplier=1.0,  # pre-B strict
            use_uniform_weights=True,
        )
        post = _wls_fit(
            observations=all_obs,
            feature_order=feature_order_post,
            model_inputs=_SOLAR_MODEL_INPUT_DICT,
            detect_lag=True,
            admission_outlier_multiplier=5.0,  # post-B relaxed
            use_uniform_weights=True,
        )
        beta_pre = _beta_named(pre, feature_order_pre)
        beta_post = _beta_named(post, feature_order_post)

        def _solar_value(o: Observation) -> float:
            raw = getattr(o, "raw_readings", None) or {}
            return raw.get("sensor.solar", 0.0)

        def _pred_error(o: Observation, beta: dict[str, float],
                        include_storage: bool) -> float:
            outdoor_delta = (
                o.outdoor_temp_c - o.regressor_reference
                if o.outdoor_temp_c is not None and o.regressor_reference is not None
                else 0.0
            )
            y_pred = (
                beta["intercept"]
                + beta["outdoor_delta"] * outdoor_delta
                + beta["solar"] * _solar_value(o)
            )
            if include_storage:
                y_pred += beta["room_rate"] * o.room_rate
            y_actual = (o.hp_setpoint or 0.0) - o.current_c
            return abs(y_pred - y_actual)

        err_pre = [_pred_error(o, beta_pre, include_storage=False)
                   for o in transients]
        err_post = [_pred_error(o, beta_post, include_storage=True)
                    for o in transients]
        mean_err_pre = sum(err_pre) / len(err_pre)
        mean_err_post = sum(err_post) / len(err_post)

        bench_metrics["mean_err_pre_b"] = mean_err_pre
        bench_metrics["mean_err_post_b"] = mean_err_post
        bench_metrics["err_improvement"] = mean_err_pre - mean_err_post

        # We require a strict improvement; on a healthy mechanism B
        # should noticeably reduce transient-tick error. Threshold is
        # "post < pre" with no fudge factor — we record the numbers and
        # let the comparison stand or fall on the magnitude.
        assert mean_err_post < mean_err_pre, (
            f"Post-B transient setpoint-prediction error ({mean_err_post:.4f}) "
            f"is not better than pre-B ({mean_err_pre:.4f}). "
            "B's storage column does not improve transient prediction; "
            "combined with a Step 1B failure this would close the door "
            "on B as currently implemented."
        )


# ── Bias decomposition: what actually causes the β_outdoor bias ─────────


class TestBiasDecomposition:
    """Attribution harness for the β_outdoor closed-loop bias.

    Step 3A established (synth) that with solar forcing entirely absent,
    β_outdoor recovers truth to 0.2% and A is a no-op — so the bias is
    SOLAR-COUPLED, not a plant omitted-variable (the wall node, Step 2B,
    and the integrator, Step 2A, were chasing the wrong cause). This class
    decomposes the solar-coupled bias on the captured std_resi buffer,
    varying ONE thing at a time across two axes — solar FORCING (plant) and
    solar REGRESSOR (model):

      cell 1  forcing OFF, regressor off          (control — expect ≈ truth)
      cell 4  forcing ON,  regressor OMITTED       (solar as unmodeled OVB)
      cell 2  forcing ON,  regressor raw           (pre-A; adds the regressor)
      cell 3  forcing ON,  regressor + A τ-filter  (post-A)

    Reading the table:
      * (cell 4 − cell 1)  = bias from solar as an UNMODELED disturbance
        (omitted-variable bias; only nonzero if solar ⟂ outdoor_delta).
      * (cell 2 − cell 4)  = bias change from ADDING the raw solar regressor
        (the FWL collinearity term — can be negative=helps or positive=hurts).
      * (cell 3 − cell 2)  = what A's auto-τ filter actually does.

    Non-asserting: records the full table (synth AND real) to bench_metrics
    so the attribution is reproducible and tracked. The real row is the
    load-bearing one — synth can mislead (feedback_synthetic_vs_real_bench).
    """

    TRUTH = _truth_for("standard_residential")

    # Profiles to sweep: (profile_name, closed-loop truth β_outdoor).
    # Spans thermal envelopes — tight std_resi, leaky living_room, leakier
    # drafty_bungalow — so the solar-OVB pattern can be checked across
    # different outdoor/solar dynamics, not just one house.
    _PROFILE_SWEEP = [
        ("standard_residential", _truth_for("standard_residential")),
        ("living_room", _truth_for("living_room")),
        ("drafty_bungalow", _truth_for("drafty_bungalow")),
    ]

    @staticmethod
    def _profile_buffer(
        profile_name: str, weather_mode: str, *, solar_off: bool,
        n_days: int = _BENCH_N_DAYS,
    ) -> list[Observation]:
        """``n_days``-long std-config CL run for ``profile_name``.
        ``solar_off`` pins the solar schedule to zero (cell 1); otherwise
        solar is the normal diurnal (synth) or real-weather schedule. Longer
        ``n_days`` gives more diurnal cycles for solar τ identification."""
        if weather_mode == "real":
            outdoor_fn, solar_fn = _real_weather_schedules(n_days)
        else:
            outdoor_fn, solar_fn = None, None  # None → diurnal default
        sched = (lambda m: 0.0) if solar_off else solar_fn
        kw = dict(
            n_days=n_days, profile_name=profile_name, desired_c=20.5,
            mode="heat", noise_sigma=0.1, noise_seed=42,
            model_inputs=[_build_solar_model_input(
                true_ff_coef=-3.0, schedule=sched)],
        )
        if weather_mode == "real":
            config = FullStackConfig(outdoor_schedule=outdoor_fn, **kw)
        else:
            config = FullStackConfig(
                outdoor_base_c=-2.0, outdoor_diurnal_c=8.0, **kw)
        _result, obs = _run_full_stack_capture(config)
        return obs

    @staticmethod
    def _record_decomposition(
        bench_metrics: dict[str, Any],
        obs_on: list[Observation],
        obs_off: list[Observation],
        truth: float,
    ) -> None:
        """Run the 4-cell decomposition on a solar-on buffer (cells 2/3/4)
        and a solar-off buffer (cell 1), recording the full table + deltas
        + A's detected τ to ``bench_metrics``."""
        outdoor = [
            (o.outdoor_temp_c if o.outdoor_temp_c is not None else 0.0)
            for o in obs_on
        ]
        solar = [(o.raw_readings or {}).get("sensor.solar", 0.0) for o in obs_on]
        bench_metrics["od_solar_corr"] = abs(_pearson_corr(outdoor, solar))

        FO3 = ["intercept", "outdoor_delta", "solar"]
        FO2 = ["intercept", "outdoor_delta"]

        def _fit(feature_order, model_inputs, detect_lag, observations):
            res = _wls_fit(
                observations=observations, feature_order=feature_order,
                model_inputs=model_inputs, detect_lag=detect_lag,
                admission_outlier_multiplier=5.0, use_uniform_weights=True,
            )
            beta = _beta_named(res, feature_order)["outdoor_delta"]
            return beta, abs(beta - truth), getattr(res, "detected_tau", {}) or {}

        # cell 4: forcing ON, solar regressor OMITTED
        b_omit, bias_omit, _ = _fit(FO2, None, False, obs_on)
        # cell 2: forcing ON, solar regressor raw (pre-A)
        b_raw, bias_raw, _ = _fit(FO3, _SOLAR_MODEL_INPUT_DICT, False, obs_on)
        # cell 3: forcing ON, solar regressor + A τ-filter (post-A)
        b_filt, bias_filt, tau = _fit(FO3, _SOLAR_MODEL_INPUT_DICT, True, obs_on)
        # cell 1: forcing OFF control
        b_off, bias_off, _ = _fit(FO2, None, False, obs_off)

        bench_metrics["truth"] = truth
        bench_metrics["c1_forcing_off_beta"] = b_off
        bench_metrics["c1_forcing_off_bias"] = bias_off
        bench_metrics["c4_solar_omitted_beta"] = b_omit
        bench_metrics["c4_solar_omitted_bias"] = bias_omit
        bench_metrics["c2_solar_raw_beta"] = b_raw
        bench_metrics["c2_solar_raw_bias"] = bias_raw
        bench_metrics["c3_solar_Afilter_beta"] = b_filt
        bench_metrics["c3_solar_Afilter_bias"] = bias_filt
        # Attribution deltas (the load-bearing read).
        bench_metrics["d_unmodeled_solar"] = bias_omit - bias_off   # cell4 − cell1
        bench_metrics["d_add_raw_regressor"] = bias_raw - bias_omit  # cell2 − cell4
        bench_metrics["d_A_filter"] = bias_filt - bias_raw           # cell3 − cell2
        # Experiment C: what τ does A detect (does it rail?).
        bench_metrics["tau_od_detected_s"] = tau.get("outdoor_delta", float("nan"))
        bench_metrics["tau_solar_detected_s"] = tau.get("solar", float("nan"))

    def test_beta_outdoor_bias_decomposition(self, bench_metrics, std_resi_buffer):
        """Decompose β_outdoor bias into solar-forcing vs solar-regressor
        vs A-filter contributions on std_resi. Diagnostic — records, does
        not assert. Reuses the shared std_resi_buffer for cell 2/3/4."""
        self._record_decomposition(
            bench_metrics,
            obs_on=std_resi_buffer["observations"],
            obs_off=self._profile_buffer(
                "standard_residential", std_resi_buffer["weather_mode"],
                solar_off=True,
            ),
            truth=self.TRUTH,
        )

    @pytest.mark.parametrize(
        "profile_name,truth", _PROFILE_SWEEP,
        ids=[p[0] for p in _PROFILE_SWEEP],
    )
    def test_bias_decomposition_across_profiles(
        self, bench_metrics, weather_mode, profile_name, truth,
    ):
        """Same decomposition across thermal envelopes (std_resi /
        living_room / drafty_bungalow) to check the solar-OVB pattern and
        A's behaviour generalise beyond one house. Diagnostic — records,
        does not assert."""
        self._record_decomposition(
            bench_metrics,
            obs_on=self._profile_buffer(profile_name, weather_mode, solar_off=False),
            obs_off=self._profile_buffer(profile_name, weather_mode, solar_off=True),
            truth=truth,
        )

    @pytest.mark.parametrize(
        "profile_name,truth",
        [("standard_residential", _truth_for("standard_residential")),
         ("drafty_bungalow", _truth_for("drafty_bungalow"))],
        ids=["std_resi", "drafty"],
    )
    def test_A_tau_salvage_sweep(self, bench_metrics, profile_name, truth):
        """Is A's *mechanism* salvageable, or is OD-filtering fundamentally
        wrong for β_outdoor?

        Sweep τ_od (via the freeze_tau seam, solar left raw — matching the
        best estimator cell 2) from 0 (= raw) up through the physical
        thermal range (~1h) to A's diurnal-fooled detected value (~6.5h),
        and record β_outdoor bias at each. Real weather only (the
        load-bearing mode).

        Reading: if the bias-minimising τ_od is 0, ANY OD-filtering hurts →
        A's mechanism (not just its τ-search) is wrong here → remove. If a
        physical τ_od (~3600–4500s) beats raw, A is salvageable by
        constraining its τ-search to the physical range. Diagnostic.
        """
        self._tau_sweep(bench_metrics, self._profile_buffer(
            profile_name, "real", solar_off=False), truth)

    @staticmethod
    def _tau_sweep(bench_metrics, obs, truth):
        """Sweep τ_od (freeze_tau, solar raw) and record β_outdoor bias at
        each, plus the bias-minimising τ. Shared by the salvage and long-buffer
        sweeps."""
        taus = [0.0, 1800.0, 3600.0, 4500.0, 7200.0, 14400.0, 22500.0, 28800.0]
        FO3 = ["intercept", "outdoor_delta", "solar"]
        best_tau, best_bias = None, float("inf")
        for tau in taus:
            res = _wls_fit(
                observations=obs, feature_order=FO3,
                model_inputs=_SOLAR_MODEL_INPUT_DICT, detect_lag=True,
                freeze_tau={"outdoor_delta": tau, "solar": 0.0},
                admission_outlier_multiplier=5.0, use_uniform_weights=True,
            )
            bias = abs(_beta_named(res, FO3)["outdoor_delta"] - truth)
            bench_metrics[f"tau{int(tau)}_bias"] = bias
            if bias < best_bias:
                best_bias, best_tau = bias, tau
        bench_metrics["best_tau_s"] = best_tau
        bench_metrics["best_bias"] = best_bias
        bench_metrics["raw_tau0_bias"] = bench_metrics["tau0_bias"]

    # ── Long-buffer re-investigation (solar τ id needs many diurnal cycles) ──
    # Originally a separate 30-day re-run because the base fixtures were only
    # 72h (3 cycles) — too few to identify solar's wall-mediated lag (τ_solar
    # rails). std_resi tau_wall = tau_couple × mass_ratio = 75 × 5 = 375 min =
    # 6.25h, so the EXPECTED slow lag for BOTH outdoor_delta and solar is
    # ~6.25h.  NOTE: the base std_resi-family fixtures are now also 30 days
    # (_BENCH_N_DAYS), so these long-buffer tests are no longer a distinct
    # horizon — kept for continuity/redundancy; candidates for consolidation.
    _LONG_N_DAYS = _BENCH_N_DAYS

    def test_long_buffer_decomposition(self, bench_metrics, weather_mode):
        """30-day std_resi decomposition. Records the 4 cells AND the τ_od /
        τ_solar A detects — the key question being whether τ_solar still
        rails with 30 diurnal cycles, and whether post-A (BOTH filtered)
        then helps β_outdoor instead of hurting."""
        self._record_decomposition(
            bench_metrics,
            obs_on=self._profile_buffer(
                "standard_residential", weather_mode,
                solar_off=False, n_days=self._LONG_N_DAYS),
            obs_off=self._profile_buffer(
                "standard_residential", weather_mode,
                solar_off=True, n_days=self._LONG_N_DAYS),
            truth=_truth_for("standard_residential"),
        )

    def test_long_buffer_tau_sweep(self, bench_metrics, weather_mode):
        """τ_od sweep on the 30-day std_resi buffer: does the β_outdoor
        minimum stay near tau_env (~1h) or move toward tau_wall (~6.25h)
        once there are enough cycles to identify the slow lag?"""
        self._tau_sweep(
            bench_metrics,
            self._profile_buffer(
                "standard_residential", weather_mode,
                solar_off=False, n_days=self._LONG_N_DAYS),
            _truth_for("standard_residential"),
        )


class TestClOlBetaOutdoorAcrossWindows:
    """Foundational check: does a stable closed-loop β_outdoor bias even
    EXIST?

    Every workstreams test compares β̂_outdoor to a fixed theoretical truth
    (−1/(g·tau_env)), which is window/weather-fragile and may not be the
    right reference (HP capacity derates over cold spells; closed-loop ID
    has its own asymptote). This test sidesteps the reference entirely: it
    measures the CONTROLLER-INDUCED bias directly as
    ``β_outdoor(closed-loop) − β_outdoor(open-loop)``, re-fitting BOTH arms'
    captured buffers with the SAME WLS config (detect_lag=False,
    [intercept, outdoor_delta]) so only the closed-loop-vs-open-loop DATA
    differs. Run across several real winter/shoulder windows.

    Solar-free (no model_inputs → outdoor only). Reading:
      * if CL−OL is small and sign-UNSTABLE across windows → there is no
        β_outdoor bias to fix; the suite's premise collapses.
      * if CL−OL is consistently nonzero with a STABLE sign → that is the
        real, reference-free target.
    Diagnostic — records, no assert.
    """

    # Heating-relevant real windows: 3 winters (2023/24/25) + 2 shoulders.
    _WINDOWS = [
        (10, "win23a"), (365, "win24typ"), (380, "win24b"),
        (731, "win25deep"), (740, "win25b"),
        (639, "fall24"), (820, "spring25"),
    ]
    _N_DAYS = 14

    @staticmethod
    def _refit_outdoor(observations: list[Observation]) -> float:
        """Re-fit β_outdoor with a fixed config so the only difference
        between arms is the data (CL vs OL), not the estimator."""
        res = weighted_least_squares(
            observations=observations, n_features=2,
            feature_order=["intercept", "outdoor_delta"],
            model_inputs=None, min_observations=20, detect_lag=False,
            admission_outlier_multiplier=5.0, use_uniform_weights=True,
        )
        return res.beta_batch[1] if res is not None else float("nan")

    def test_cl_ol_beta_outdoor_across_windows(self, bench_metrics):
        diffs: list[float] = []
        for start_day, label in self._WINDOWS:
            outdoor_fn, _solar_fn, _max = windowed_real_weather(
                start_day, self._N_DAYS)
            config = BiasAttributionConfig(
                n_days=self._N_DAYS, profile_name="standard_residential",
                desired_c=20.5, mode="heat", noise_sigma=0.1, noise_seed=42,
                tick_minutes=15.0, outdoor_schedule=outdoor_fn,
            )
            result = run_bias_attribution(config)
            cl = self._refit_outdoor(result.closed_loop.observations)
            ol = self._refit_outdoor(result.open_loop.observations)
            diff = cl - ol
            bench_metrics[f"cl_{label}"] = cl
            bench_metrics[f"ol_{label}"] = ol
            bench_metrics[f"diff_{label}"] = diff
            diffs.append(diff)
        finite = [d for d in diffs if d == d]  # drop NaN
        n = len(finite)
        mean = sum(finite) / n if n else float("nan")
        bench_metrics["mean_cl_ol_diff"] = mean
        bench_metrics["min_diff"] = min(finite) if finite else float("nan")
        bench_metrics["max_diff"] = max(finite) if finite else float("nan")
        bench_metrics["spread_diff"] = (
            (max(finite) - min(finite)) if finite else float("nan"))
        bench_metrics["n_positive"] = sum(1 for d in finite if d > 0)
        bench_metrics["n_negative"] = sum(1 for d in finite if d < 0)
        bench_metrics["n_windows"] = n


# ── Diagnostics (answer pointed questions about the test results) ───────


def _design_matrix_condition_number(
    observations: list[Observation],
    feature_order: list[str],
    model_inputs: list[dict[str, Any]] | None,
    *,
    admission_outlier_multiplier: float,
) -> float:
    """Compute the spectral condition number κ = σ_max / σ_min of the
    feature-only design matrix X (intercept column excluded, per Belsley
    1980 — intercept inflates κ structurally without representing real
    feature multicollinearity).

    Column-normalized via z-score before SVD so κ measures geometry, not
    scale. Same eligibility filter as ``weighted_least_squares`` (clamped /
    hp_setpoint / |room_rate| < threshold × multiplier).
    """
    import numpy as np
    threshold = 0.02  # same default as WLS
    cutoff = threshold * admission_outlier_multiplier
    eligible = [
        o for o in observations
        if not o.clamped
        and o.hp_setpoint is not None
        and abs(o.room_rate) < cutoff
        and not o.hp_contribution_uncertain
        and o.outdoor_temp_c is not None
    ]
    rows: list[list[float]] = []
    for o in eligible:
        row: list[float] = []
        for name in feature_order:
            if name == "intercept":
                continue  # excluded per Belsley
            if name == "outdoor_delta":
                row.append(o.outdoor_temp_c - (o.regressor_reference or 0.0))
            elif name == "room_rate":
                row.append(o.room_rate)
            elif name == "integrator":
                row.append((o.raw_readings or {}).get("sensor.integrator", 0.0))
            elif name == "solar":
                row.append((o.raw_readings or {}).get("sensor.solar", 0.0))
            else:
                row.append((o.raw_readings or {}).get(f"sensor.{name}", 0.0))
        rows.append(row)
    if len(rows) < 2:
        return float("inf")
    X = np.asarray(rows, dtype=float)
    # Column-normalize (z-score).
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd[sd == 0] = 1.0
    Xn = (X - mu) / sd
    s = np.linalg.svd(Xn, compute_uv=False)
    return float(s[0] / s[-1]) if s[-1] > 0 else float("inf")


class TestDiagnostics:
    """Records measurements that answer pointed questions about the
    primary tests. Each test records numbers to bench_metrics; no asserts
    that gate a verdict — these tests pass as long as the numbers can be
    computed.
    """

    def test_buffer_counts_under_both_gates(
        self, bench_metrics, std_resi_buffer
    ):
        """Q: how many observations are in the buffer after gate filtering,
        under both strict (0.02) and relaxed (0.10) conditions?

        The captured buffer was filled under the relaxed gate; the
        equivalent strict-gate buffer is the relaxed-buffer subset with
        |room_rate| < 0.02.
        """
        obs = std_resi_buffer["observations"]
        n_relaxed = len(obs)
        n_strict_equivalent = sum(
            1 for o in obs if abs(o.room_rate) < GATE_STRICT_THRESHOLD
        )
        bench_metrics["n_obs_relaxed_gate"] = n_relaxed
        bench_metrics["n_obs_strict_equivalent"] = n_strict_equivalent
        bench_metrics["n_obs_excluded_by_strict"] = n_relaxed - n_strict_equivalent

    def test_simulated_run_duration(
        self, bench_metrics, std_resi_buffer
    ):
        """Q: what was the actual simulated duration of the std_resi CL run?"""
        history = std_resi_buffer["result"].history
        cfg = std_resi_buffer["config"]
        n_ticks = len(history)
        bench_metrics["n_ticks"] = n_ticks
        bench_metrics["tick_minutes"] = cfg.tick_minutes
        bench_metrics["sim_duration_minutes"] = n_ticks * cfg.tick_minutes
        bench_metrics["sim_duration_hours"] = n_ticks * cfg.tick_minutes / 60.0

    def test_living_room_run_duration(
        self, bench_metrics, living_room_dual_arm
    ):
        """Q: what was the actual simulated duration of the living_room
        bias-attribution dual-arm run?"""
        history = living_room_dual_arm.closed_loop.raw_full_stack.history
        n_ticks = len(history)
        # bias_attribution config uses tick_minutes=15.0
        tick_min = 15.0
        bench_metrics["n_ticks"] = n_ticks
        bench_metrics["tick_minutes"] = tick_min
        bench_metrics["sim_duration_hours"] = n_ticks * tick_min / 60.0
        bench_metrics["sim_duration_days"] = n_ticks * tick_min / 1440.0

    def test_detected_tau_for_outdoor_delta(
        self, bench_metrics, std_resi_buffer
    ):
        """Q: what τ does A's auto-τ search select for outdoor_delta?
        And is it physically reasonable for the standard_residential
        profile (tau_env = 60 min = 3600s, tau_couple = 75 min = 4500s)?
        """
        obs = std_resi_buffer["observations"]
        # Solar regressor is included so the search sees the joint
        # FWL geometry — the same regression Step 1A's post-A used.
        feature_order = ["intercept", "outdoor_delta", "solar"]
        res = _wls_fit(
            observations=obs,
            feature_order=feature_order,
            model_inputs=_SOLAR_MODEL_INPUT_DICT,
            detect_lag=True,
            admission_outlier_multiplier=5.0,
            use_uniform_weights=True,
        )
        tau_dict = getattr(res, "detected_tau", {}) or {}
        tau_od = tau_dict.get("outdoor_delta", float("nan"))
        tau_solar = tau_dict.get("solar", float("nan"))
        bench_metrics["tau_outdoor_delta_s"] = tau_od
        bench_metrics["tau_outdoor_delta_min"] = (
            tau_od / 60.0 if math.isfinite(tau_od) else float("nan")
        )
        bench_metrics["tau_solar_s"] = tau_solar
        bench_metrics["tau_solar_min"] = (
            tau_solar / 60.0 if math.isfinite(tau_solar) else float("nan")
        )
        # Reference: std_resi profile constants
        bench_metrics["profile_tau_env_min"] = 60.0
        bench_metrics["profile_tau_couple_min"] = 75.0

    def test_condition_numbers_step2a_configs(
        self, bench_metrics, std_resi_buffer
    ):
        """Q: what is the condition number of the WLS design matrix
        with and without the integrator column (Step 2A)?
        Spectral κ via SVD on column-normalized X (intercept excluded
        per Belsley).
        """
        obs = std_resi_buffer["observations"]
        history = std_resi_buffer["result"].history
        tick_min = std_resi_buffer["config"].tick_minutes
        # Replicate Step 2A's wall_time → integral join.
        matched, integrators = (
            TestStep2A_IntegratorOmittedVariable._build_obs_with_integrator(
                obs, history, tick_min
            )
        )
        # Attach integrator into raw_readings for the augmented matrix.
        aug_observations: list[Observation] = []
        for o, integ in zip(matched, integrators):
            raw = dict(getattr(o, "raw_readings", {}) or {})
            raw["sensor.integrator"] = integ
            aug_observations.append(replace(o, raw_readings=raw))

        kappa_base = _design_matrix_condition_number(
            matched,
            ["intercept", "outdoor_delta", "solar"],
            _SOLAR_MODEL_INPUT_DICT,
            admission_outlier_multiplier=5.0,
        )
        kappa_aug = _design_matrix_condition_number(
            aug_observations,
            ["intercept", "outdoor_delta", "solar", "integrator"],
            _SOLAR_MODEL_INPUT_DICT + [
                {"entity_id": "sensor.integrator", "name": "integrator",
                 "delta_from_room": False}
            ],
            admission_outlier_multiplier=5.0,
        )
        bench_metrics["kappa_base_outdoor_solar"] = kappa_base
        bench_metrics["kappa_aug_with_integrator"] = kappa_aug
        # Belsley 1980 thresholds: κ > 30 = moderate multicollinearity,
        # κ > 100 = severe.
        bench_metrics["kappa_base_above_30"] = 1.0 if kappa_base > 30 else 0.0
        bench_metrics["kappa_aug_above_30"] = 1.0 if kappa_aug > 30 else 0.0
        bench_metrics["kappa_aug_above_100"] = 1.0 if kappa_aug > 100 else 0.0

    def test_1r1c_surrogate_decouples_wall_node(
        self, bench_metrics, std_resi_1r1c_surrogate_buffer
    ):
        """Q (Step 2B): is the degenerate-2R2C surrogate (tau_couple=1e9)
        actually equivalent to a true 1R1C plant?

        Verification: the wall node in the surrogate should stay
        essentially constant (decoupled from air). We measure the
        wall-node temperature range (max − min) across the full run.

        For a true 1R1C plant, wall_temp doesn't exist — it would be
        undefined / equal to a constant initial value. The surrogate
        achieves the same effect by giving the wall an infinite time
        constant so it never responds to forcing.

        Pass criterion (loose): wall-temp range < 0.05 °C over the full
        30-day run. If this holds, the degenerate-2R2C is numerically
        equivalent to a true 1R1C plant for the air dynamics.
        """
        history = std_resi_1r1c_surrogate_buffer["result"].history
        # The full_stack_runner history doesn't necessarily expose
        # wall_temp directly. Check what's available.
        sample = history[0] if history else {}
        has_wall_field = any(
            "wall" in k.lower() for k in sample.keys()
        )
        bench_metrics["wall_field_exposed"] = 1.0 if has_wall_field else 0.0
        if has_wall_field:
            wall_key = next(k for k in sample.keys() if "wall" in k.lower())
            wall_temps = [h.get(wall_key) for h in history if h.get(wall_key) is not None]
            if wall_temps:
                bench_metrics["wall_temp_min"] = min(wall_temps)
                bench_metrics["wall_temp_max"] = max(wall_temps)
                bench_metrics["wall_temp_range"] = max(wall_temps) - min(wall_temps)
        else:
            # Fall back to confirming the surrogate's tau_couple is huge.
            prof = std_resi_1r1c_surrogate_buffer["profile"]
            bench_metrics["surrogate_tau_couple"] = prof.tau_couple
            bench_metrics["surrogate_mass_ratio"] = prof.mass_ratio
            # With tau_couple ≥ 1e6, 1/tau_couple < 1e-6 → wall→air
            # coupling vanishes at float precision relative to 1/tau_env
            # (which is ~1/3600 ≈ 2.8e-4). Surrogate is mathematically
            # 1R1C within ~3 orders of magnitude.
            bench_metrics["coupling_ratio_to_envelope"] = (
                (1.0 / prof.tau_couple) / (1.0 / prof.tau_env)
            )

    def test_bootstrap_sample_count_for_variance(self, bench_metrics):
        """Q: how many bootstrap samples was Step 1A's β_solar variance
        computed over?"""
        bench_metrics["bootstrap_replicates_configured"] = BOOTSTRAP_REPLICATES
        # Step 1A's _bootstrap_beta accepts any replicate that fits;
        # the actual valid count is recorded by Step 1A as n_bootstrap_pre
        # and n_bootstrap_post. Both modes reported the full 40 in the
        # most-recent run.
        bench_metrics["bootstrap_seed"] = BOOTSTRAP_SEED

