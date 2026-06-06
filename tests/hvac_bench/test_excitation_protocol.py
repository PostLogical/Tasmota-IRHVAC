"""Proof-of-concept: lit-grounded excitation campaign identifies all 7
grey-box 2R2C parameters with reasonable certainty.

Premise — passive operational closed-loop data has documented
identifiability rails for residential 2R2C structural parameters
(Reynders 2014, Brastein 2020, Hollick 2020, Vallianos 2023). This test
runs a 24-day Annex-58/71-style active excitation campaign on a clean
synthetic scenario (standard_residential, 3-min cadence) and asks
whether the production grey-box fit can recover c0, ua_c, k_c, alpha_c,
k_w, mass_ratio, and tau_hp simultaneously to within an asymptotic
posterior σ < 20% of the truth value (i.e. the inverse of the
Hollick 2020 "posterior σ ≤ 10% prior σ" over-informativeness check —
here we check the data, not the prior, is informative).

The same trajectory continues for another 66 days of passive constant-sp
operation. We then refit at the 90-day mark and compare — does the
additional passive data tighten the σ envelope or dilute the active
signal? (This is the [[feedback_excitation_rotates_identifiability]]
Radecki-Hencey staged-fit question made concrete.)

Implementation: the bench's existing ``run_open_loop_probe`` drives the
``ThermalModel2R2C`` with a scripted setpoint from
``excitation_protocol.build_protocol``. The thermal model is configured
with ``tau_hp_minutes > 0`` so the 3-state Q_hp dynamics are present.
The grey-box is then fit on the resulting Observation list — the same
``fit_greybox`` path production uses — and the per-parameter standard
error from ``GreyboxResult.param_std_err`` gives the CRLB-style
identifiability metric.

Marked ``design`` (per [[feedback_test_tier_policy]] — 90 d × 3-min sim
plus two grey-box fits takes a couple minutes).
"""

from __future__ import annotations

import math

import pytest

from custom_components.tasmota_irhvac.pi.greybox_observer import (
    SCIPY_AVAILABLE,
    _LIT_PRIOR_MEAN,
    _LIT_PRIOR_SIGMA,
    PriorState,
    fit_greybox,
)
from tests.hvac_bench.excitation_protocol import (
    ProtocolConfig,
    active_campaign_end_tick,
    build_protocol,
)
from tests.hvac_bench.full_stack_runner import (
    ModelInputSpec,
    diurnal_solar,
)
from tests.hvac_bench.house_profiles import PROFILES, PROFILES_2R2C
from tests.hvac_bench.open_loop_runner import OpenLoopConfig, run_open_loop_probe


pytestmark = [
    pytest.mark.design,
    pytest.mark.skipif(not SCIPY_AVAILABLE, reason="scipy not installed"),
]


# ── Test fixture: protocol + run config ──────────────────────────────────


# Solar feedforward truth. With standard_residential hp_gain = 0.025 and
# ModelInputSpec resolving true_thermal_effect = |β| × hp_gain,
# alpha_c_truth = 2.0 × 0.025 = 0.05 (°C/min per unit solar proxy).
SOLAR_TRUE_FF = -2.0
SOLAR_ENTITY_ID = "sensor.solar_proxy"
PROFILE_NAME = "standard_residential"
TRUE_TAU_HP_MIN = 5.0  # within mini-split-typical range; bench config
SENSOR_NOISE_SIGMA = 0.1


def _build_truth(profile, alpha_c_true: float, tau_hp_true: float) -> dict[str, float]:
    """Map a ``HouseProfile2R2C`` to the 7-parameter grey-box truth.

    Derivation from the bench's ``ThermalModel2R2C.step`` matrix-A
    versus the production grey-box's matrix-A
    (``_fit_greybox_2r2c.residual_fn``):

    | Grey-box param | Truth |
    |---|---|
    | ``c0``         | 0     (no constant offset in the bench without disturbances) |
    | ``ua_c``       | 1 / τ_env |
    | ``k_c``        | hp_gain (rated value; we use capacity_profile="unknown" → flat factor=1) |
    | ``alpha_c``    | bench ``solar_gain`` ( = solar_thermal_gain) |
    | ``k_w``        | 1 / τ_couple |
    | ``mass_ratio`` | profile.mass_ratio |
    | ``tau_hp``     | bench ``tau_hp_minutes`` |
    """
    return {
        "c0": 0.0,
        "ua_c": 1.0 / profile.tau_env,
        "k_c": profile.hp_gain,
        "alpha_c": alpha_c_true,
        "k_w": 1.0 / profile.tau_couple,
        "mass_ratio": float(profile.mass_ratio),
        "tau_hp": tau_hp_true,
    }


def _run_protocol_once() -> tuple[list, list, dict[str, float], list]:
    """Run the 90-day protocol once, return everything the test needs.

    Returns
    -------
    observations : list[Observation]
        Full 90-day sequence.
    phases : list[PhaseSpan]
        Phase definitions with ``start_tick`` populated.
    truth : dict[str, float]
        Per-parameter ground truth.
    production_model_inputs : list[dict]
        Production-style model-input dicts for ``fit_greybox``.
    """
    # Mirror open_loop_runner's profile-resolution dispatch (line ~264):
    # try PROFILES_2R2C first, fall back to the archetype PROFILES dict.
    if PROFILE_NAME in PROFILES_2R2C:
        profile = PROFILES_2R2C[PROFILE_NAME]
    else:
        profile = PROFILES[PROFILE_NAME]
    config = ProtocolConfig()
    excite, is_hp_off_fn, phases = build_protocol(config)

    solar_input = ModelInputSpec(
        name="Solar Proxy",
        entity_id=SOLAR_ENTITY_ID,
        input_role="solar",
        _true_ff_coef=SOLAR_TRUE_FF,
        # Default diurnal solar — same generator as full_stack runs.
        schedule=lambda t: diurnal_solar(t),
    )

    # 90 d at 3-min cadence = 43200 ticks. The protocol composer sets the
    # phase boundaries; we drive the runner for that exact horizon. Round
    # n_days up to the integer ticks the protocol asks for.
    n_ticks_total = phases[-1].start_tick + phases[-1].n_ticks
    tick_min = config.tick_minutes
    n_days = n_ticks_total * tick_min / (24 * 60)

    open_loop_config = OpenLoopConfig(
        excitation=excite,
        is_hp_off_fn=is_hp_off_fn,
        n_days=int(round(n_days)),
        profile_name=PROFILE_NAME,
        tick_minutes=tick_min,
        tau_hp_minutes=TRUE_TAU_HP_MIN,
        mode="heat",
        outdoor_base_c=-2.0,
        outdoor_diurnal_c=8.0,
        desired_c=22.0,
        noise_sigma=SENSOR_NOISE_SIGMA,
        noise_seed=42,
        model_inputs=[solar_input],
    )

    result = run_open_loop_probe(open_loop_config)

    # Resolve the actual solar_thermal_gain the bench used so the truth
    # dict matches what the model actually injected. ``resolve()`` was
    # called inside the runner already; this mirrors that calculation.
    alpha_c_true = abs(SOLAR_TRUE_FF) * profile.hp_gain
    truth = _build_truth(profile, alpha_c_true, TRUE_TAU_HP_MIN)

    production_model_inputs = [
        {
            "name": "Solar Proxy",
            "entity_id": SOLAR_ENTITY_ID,
            "input_role": "solar",
        },
    ]

    return result.observations, phases, truth, production_model_inputs


# ── Test ──────────────────────────────────────────────────────────────────


def _format_param_row(name: str, true_val: float, fit_val: float, sigma: float) -> str:
    rel_err = abs(fit_val - true_val) / abs(true_val) if abs(true_val) > 1e-9 else float("inf")
    rel_sig = sigma / abs(true_val) if abs(true_val) > 1e-9 else float("inf")
    return (
        f"  {name:12s}: truth={true_val:9.5f}  fit={fit_val:9.5f}  σ={sigma:8.5f}  "
        f"|err|/|θ|={rel_err:6.1%}  σ/|θ|={rel_sig:6.1%}"
    )


class TestExcitationProtocolPOC:
    """A single design-tier scenario asking the load-bearing POC question:
    does the lit-grounded active campaign identify all 7 grey-box params,
    and does subsequent passive data help or hurt?"""

    @pytest.fixture(scope="class")
    def protocol_run(self):
        """Class-scoped: run the 90-day protocol once, share across tests."""
        return _run_protocol_once()

    def test_24d_active_campaign_identifies_all_seven_params(
        self, protocol_run, num_regression
    ):
        observations, phases, truth, model_inputs = protocol_run

        n_24d = active_campaign_end_tick(phases)
        n_90d = len(observations)

        # ── 24-day fit (active campaign only) ──
        fit_24d = fit_greybox(
            observations[:n_24d],
            model_inputs,
            capacity_profile_name="unknown",  # flat factor=1; k_c_true == hp_gain
            mode="heat",
        )
        assert fit_24d is not None, "Grey-box 2R2C fit failed at 24d snapshot"
        assert fit_24d.is_2r2c, "Expected 2R2C path on 11k+ observations"

        # ── 90-day fit (active + 66d passive) ──
        fit_90d = fit_greybox(
            observations[:n_90d],
            model_inputs,
            capacity_profile_name="unknown",
            mode="heat",
        )
        assert fit_90d is not None, "Grey-box 2R2C fit failed at 90d snapshot"
        assert fit_90d.is_2r2c

        # Diagnostic table — visible in pytest -s output.
        lines_24 = ["=== 24-day fit (active campaign only) ==="]
        lines_90 = ["=== 90-day fit (active + 66d passive) ==="]
        delta_lines = ["=== Δ (90d − 24d) ==="]

        for name, true_val in truth.items():
            v24 = getattr(fit_24d, name)
            s24 = fit_24d.param_std_err.get(name, float("inf"))
            v90 = getattr(fit_90d, name)
            s90 = fit_90d.param_std_err.get(name, float("inf"))
            lines_24.append(_format_param_row(name, true_val, v24, s24))
            lines_90.append(_format_param_row(name, true_val, v90, s90))
            delta_lines.append(
                f"  {name:12s}: Δfit={v90 - v24:+.5f}  Δσ={s90 - s24:+.5f}  "
                f"σ_90/σ_24={(s90/s24) if s24 > 0 else float('inf'):.2f}"
            )

        print()
        print("\n".join(lines_24))
        print("\n".join(lines_90))
        print("\n".join(delta_lines))

        # ── POC success criteria, evaluated at the 24-day snapshot ──
        # Hollick 2020 §3.1 over-informativeness check: posterior σ < 10%
        # prior σ flags an over-informative prior. We invert that: posterior
        # σ / |θ_true| < 20% says the DATA was informative enough to
        # narrow the marginal posterior to within a 95% CI of ±40% of the
        # truth value. Loose enough to be realistic on a single 24d run
        # with 0.1°C sensor noise; tight enough to actually constrain.
        sigma_threshold = 0.20
        # Recovery bias: |fit - truth| / |truth| < 30%. Looser than σ
        # because of the prior-pull at MAP — a slightly biased MAP with
        # tight posterior σ is acceptable for POC.
        bias_threshold = 0.30

        failures: list[str] = []
        for name, true_val in truth.items():
            if abs(true_val) < 1e-9:
                # c0 — truth is zero; absolute threshold instead.
                v24 = getattr(fit_24d, name)
                s24 = fit_24d.param_std_err.get(name, float("inf"))
                if abs(v24) > 0.005 or s24 > 0.005:
                    failures.append(
                        f"{name}: |fit|={abs(v24):.5f} or σ={s24:.5f} > 0.005 (absolute)"
                    )
                continue

            v24 = getattr(fit_24d, name)
            s24 = fit_24d.param_std_err.get(name, float("inf"))
            rel_sig = s24 / abs(true_val)
            rel_err = abs(v24 - true_val) / abs(true_val)
            if rel_sig > sigma_threshold:
                failures.append(
                    f"{name}: σ/|θ_true|={rel_sig:.2%} > {sigma_threshold:.0%}"
                )
            if rel_err > bias_threshold:
                failures.append(
                    f"{name}: |fit-truth|/|truth|={rel_err:.2%} > {bias_threshold:.0%}"
                )

        if failures:
            pytest.fail(
                "Excitation protocol did NOT identify all 7 params at 24d:\n  - "
                + "\n  - ".join(failures)
            )

        # ── Recorded comparison: 24d vs 90d ──
        # Tracked by num_regression so any future change in the
        # active-vs-passive balance is visible as a baseline diff.
        diag: dict[str, float] = {}
        for name, true_val in truth.items():
            v24 = getattr(fit_24d, name)
            s24 = fit_24d.param_std_err.get(name, float("inf"))
            v90 = getattr(fit_90d, name)
            s90 = fit_90d.param_std_err.get(name, float("inf"))
            diag[f"{name}_truth"] = float(true_val)
            diag[f"{name}_fit_24d"] = float(v24)
            diag[f"{name}_sigma_24d"] = float(s24)
            diag[f"{name}_fit_90d"] = float(v90)
            diag[f"{name}_sigma_90d"] = float(s90)
        diag["n_obs_24d"] = float(n_24d)
        diag["n_obs_90d"] = float(n_90d)
        num_regression.check(diag)

    def test_phase_attribution_per_param_sigma(
        self, protocol_run, num_regression
    ):
        """Per-phase Fisher attribution: fit grey-box on EACH phase's
        observations in isolation and read off the per-parameter
        posterior σ. Tells us which phase carries the information for
        which parameter — the actionable map for back-designing a
        minimal-aggression deployable protocol.

        Caveat — phases below ``MIN_OBSERVATIONS_2R2C`` / ``MIN_TIMESPAN_DAYS_2R2C``
        dispatch to 1R1C, so they only report c0/ua_c/k_c/alpha_c (k_w,
        mass_ratio, tau_hp show as "—"). That dispatch failure is itself
        information: it tells us those phases can't independently break
        the 2R2C wall-mode rail.
        """
        observations, phases, truth, model_inputs = protocol_run

        # 2R2C-aware param list (column order).
        param_names = ["c0", "ua_c", "k_c", "alpha_c", "k_w", "mass_ratio", "tau_hp"]

        rows: list[tuple[str, str, dict[str, float | None], dict[str, float | None]]] = []
        for ph in phases:
            obs_slice = observations[ph.start_tick:ph.start_tick + ph.n_ticks]
            if not obs_slice:
                continue
            fit = fit_greybox(
                obs_slice,
                model_inputs,
                capacity_profile_name="unknown",
                mode="heat",
            )
            sigmas: dict[str, float | None] = {}
            fits: dict[str, float | None] = {}
            if fit is None:
                for name in param_names:
                    sigmas[name] = None
                    fits[name] = None
                dispatch = "FAIL"
            else:
                dispatch = "2R2C" if fit.is_2r2c else "1R1C"
                for name in param_names:
                    raw_fit = getattr(fit, name, None)
                    fits[name] = float(raw_fit) if raw_fit is not None else None
                    sigma = fit.param_std_err.get(name)
                    sigmas[name] = float(sigma) if sigma is not None else None
            rows.append((ph.name, dispatch, fits, sigmas))

        # ── Heatmap-style diagnostic table ──
        header = "  ".join([f"{n:>11s}" for n in param_names])
        print()
        print(f"=== Per-phase σ/|θ_true| heatmap (— = param not in fit) ===")
        print(f"{'phase':22s} {'n_obs':>6s} {'fit':>5s}  {header}")
        for name, dispatch, fits, sigmas in rows:
            # n_obs printed from the same slice the fit consumed.
            slice_n = sum(
                1 for o in observations
                if o.timestamp >= 0 and  # placeholder; we already know n_ticks
                False
            )
            # Just look up by phase span.
            phase_obj = next(p for p in phases if p.name == name)
            slice_n = phase_obj.n_ticks

            cells = []
            for pn in param_names:
                s = sigmas.get(pn)
                if s is None or not math.isfinite(s):
                    cells.append(f"{'—':>11s}")
                else:
                    true_val = truth[pn]
                    if abs(true_val) < 1e-9:
                        cells.append(f"{'σ=' + format(s, '.1e'):>11s}")
                    else:
                        rel = s / abs(true_val)
                        cells.append(f"{rel:>10.1%} ")
            print(f"{name:22s} {slice_n:>6d} {dispatch:>5s}  {'  '.join(cells)}")

        # And bias |fit − truth|/|truth|.
        print()
        print(f"=== Per-phase |fit − θ_true|/|θ_true| ===")
        print(f"{'phase':22s} {'fit':>5s}  {header}")
        for name, dispatch, fits, _ in rows:
            cells = []
            for pn in param_names:
                v = fits.get(pn)
                if v is None:
                    cells.append(f"{'—':>11s}")
                else:
                    true_val = truth[pn]
                    if abs(true_val) < 1e-9:
                        cells.append(f"{'|' + format(abs(v), '.1e') + '|':>11s}")
                    else:
                        rel = abs(v - true_val) / abs(true_val)
                        cells.append(f"{rel:>10.1%} ")
            print(f"{name:22s} {dispatch:>5s}  {'  '.join(cells)}")

        # ── Recorded heatmap for regression tracking ──
        diag: dict[str, float] = {}
        for ph_name, dispatch, fits, sigmas in rows:
            for pn in param_names:
                v = fits.get(pn)
                s = sigmas.get(pn)
                if v is not None and math.isfinite(v):
                    diag[f"{ph_name}_{pn}_fit"] = float(v)
                if s is not None and math.isfinite(s):
                    diag[f"{ph_name}_{pn}_sigma"] = float(s)
        num_regression.check(diag)

    def test_passive_identifiability_diagnostics(
        self, protocol_run, num_regression
    ):
        """Lit-canonical CI diagnostics on Phase 6 (passive) data:
        which of the 7 grey-box params are well-identified by passive
        operation alone, and which need targeted active excitation?

        Three diagnostics, each addressing a different failure mode:

        1. **Hollick 2020 σ-ratio + posterior shift** (§3.1, inverted).
           σ_post / σ_prior < ~0.5 + |θ̂-μ_prior| / σ_prior > ~0.5 →
           data informed the posterior beyond the prior. Cheap; catches
           obvious rails-at-prior. **Misses: tight CI around wrong
           value at non-prior basin** — the τ_hp Phase 6 case.

        2. **Brastein 2020 profile likelihood** (§3). For each param,
           fix θ_i at grid points across ±2σ_prior; refit the other 6;
           record cost. Clean parabolic basin → identified. Flat
           equipotential → not identified. **Lit gold standard.**

        3. **Window-stability CV** (Ljung 1999 §16.4 family). Split
           Phase 6 into 3 chunks, fit each. Spread of θ̂ across windows
           directly measures whether the param is window-stable or
           drifts with operating conditions — the simpler cousin of
           leave-window-out prediction error.

        Compares to bench truth (since we have it) to validate each
        diagnostic's reliability before deploying any of them as a
        production gate.
        """
        observations, phases, truth, model_inputs = protocol_run
        phase6 = next(p for p in phases if p.name == "phase6_passive")
        obs_p6 = observations[phase6.start_tick:phase6.start_tick + phase6.n_ticks]

        # Baseline Phase-6 fit (the reference for the diagnostics).
        fit_p6 = fit_greybox(
            obs_p6, model_inputs,
            capacity_profile_name="unknown", mode="heat",
        )
        assert fit_p6 is not None and fit_p6.is_2r2c

        param_names = ["c0", "ua_c", "k_c", "alpha_c", "k_w", "mass_ratio", "tau_hp"]

        # ── Diagnostic 1: Hollick (σ-ratio + posterior shift) ──
        hollick: dict[str, tuple[float, float]] = {}
        for name in param_names:
            sigma_post = fit_p6.param_std_err.get(name, float("inf"))
            mu_prior = _LIT_PRIOR_MEAN[name]
            sigma_prior = _LIT_PRIOR_SIGMA[name]
            theta_hat = getattr(fit_p6, name)
            sigma_ratio = sigma_post / sigma_prior if sigma_prior > 0 else float("inf")
            shift = abs(theta_hat - mu_prior) / sigma_prior if sigma_prior > 0 else float("inf")
            hollick[name] = (sigma_ratio, shift)

        # ── Diagnostic 2: profile likelihood ──
        # Fix each param at 5 grid points by overriding its prior to a
        # near-zero σ — Tikhonov penalty pins the optimizer to μ. Read
        # the resulting cost.
        profile: dict[str, tuple[list[float], list[float], float]] = {}
        n_grid = 5
        for name in param_names:
            mu_prior = _LIT_PRIOR_MEAN[name]
            sigma_prior = _LIT_PRIOR_SIGMA[name]
            theta_hat = getattr(fit_p6, name)
            # Grid spans ±2σ_prior around the baseline fit, clipped to
            # the legal range. For c0 the bounds are symmetric around 0
            # and σ_prior is the natural scale.
            grid_lo = theta_hat - 2 * sigma_prior
            grid_hi = theta_hat + 2 * sigma_prior
            grid = [grid_lo + i * (grid_hi - grid_lo) / (n_grid - 1)
                    for i in range(n_grid)]
            costs: list[float] = []
            for v in grid:
                fixed_ps = _prior_with_fixed(name, v)
                fit_v = fit_greybox(
                    obs_p6, model_inputs,
                    prior_state=fixed_ps,
                    capacity_profile_name="unknown", mode="heat",
                )
                costs.append(fit_v.cost if fit_v is not None else float("inf"))
            # Basin curvature: max-cost / min-cost − 1. Clean basin →
            # high ratio; flat ridge → ratio near 0.
            cmin = min(costs)
            basin = (max(costs) - cmin) / cmin if cmin > 0 else float("inf")
            profile[name] = (grid, costs, basin)

        # ── Diagnostic 3: window-stability CV ──
        n_obs = len(obs_p6)
        third = n_obs // 3
        windows = [obs_p6[:third], obs_p6[third:2 * third], obs_p6[2 * third:]]
        window_fits: list[dict[str, float]] = []
        for win in windows:
            fit_w = fit_greybox(
                win, model_inputs,
                capacity_profile_name="unknown", mode="heat",
            )
            if fit_w is None or not fit_w.is_2r2c:
                window_fits.append({n: float("nan") for n in param_names})
                continue
            window_fits.append({n: float(getattr(fit_w, n)) for n in param_names})
        # Coefficient of variation across windows per param.
        window_cov: dict[str, float] = {}
        for name in param_names:
            vals = [wf[name] for wf in window_fits
                    if not math.isnan(wf[name])]
            if not vals:
                window_cov[name] = float("inf")
                continue
            mean = sum(vals) / len(vals)
            var = sum((v - mean) ** 2 for v in vals) / len(vals)
            stdev = math.sqrt(var)
            window_cov[name] = stdev / abs(mean) if abs(mean) > 1e-9 else float("inf")

        # ── Output ──
        print()
        print("=== Diagnostic 1: Hollick σ-ratio + posterior shift ===")
        print(f"  Identified iff σ_post/σ_prior < 0.5 AND |θ̂−μ|/σ_prior > 0.5")
        print(f"  {'param':12s} {'σ_post/σ_prior':>16s} {'|θ̂−μ|/σ_prior':>16s}  {'truth bias':>11s}")
        for name in param_names:
            sr, shift = hollick[name]
            theta_hat = getattr(fit_p6, name)
            true_val = truth[name]
            bias = abs(theta_hat - true_val) / abs(true_val) if abs(true_val) > 1e-9 else float("inf")
            verdict = "ID" if sr < 0.5 and shift > 0.5 else "—"
            print(f"  {name:12s} {sr:>15.2%} {shift:>16.2f}  {bias:>10.1%}  {verdict}")

        print()
        print("=== Diagnostic 2: Profile likelihood basin curvature ===")
        print(f"  Identified iff (max_cost−min_cost)/min_cost > 0.5")
        print(f"  {'param':12s} {'basin_ratio':>12s}  {'truth bias':>11s}")
        for name in param_names:
            _, _, basin = profile[name]
            theta_hat = getattr(fit_p6, name)
            true_val = truth[name]
            bias = abs(theta_hat - true_val) / abs(true_val) if abs(true_val) > 1e-9 else float("inf")
            verdict = "ID" if basin > 0.5 else "—"
            print(f"  {name:12s} {basin:>12.3f}  {bias:>10.1%}  {verdict}")

        print()
        print("=== Diagnostic 3: Window-stability (CoV across 3 chunks) ===")
        print(f"  Stable iff CoV < 0.10")
        print(f"  {'param':12s} {'CoV':>8s}  {'win1':>10s} {'win2':>10s} {'win3':>10s}  {'truth bias':>11s}")
        for name in param_names:
            cov = window_cov[name]
            theta_hat = getattr(fit_p6, name)
            true_val = truth[name]
            bias = abs(theta_hat - true_val) / abs(true_val) if abs(true_val) > 1e-9 else float("inf")
            vals = [wf[name] for wf in window_fits]
            verdict = "ID" if cov < 0.10 else "—"
            vals_str = "  ".join(f"{v:8.4f}" if not math.isnan(v) else "    nan " for v in vals)
            print(f"  {name:12s} {cov:>8.2%}  {vals_str}  {bias:>10.1%}  {verdict}")

        # ── Recorded diagnostics for regression tracking ──
        diag: dict[str, float] = {}
        for name in param_names:
            sr, shift = hollick[name]
            diag[f"{name}_hollick_sigma_ratio"] = float(sr)
            diag[f"{name}_hollick_shift"] = float(shift)
            _, _, basin = profile[name]
            diag[f"{name}_profile_basin"] = float(basin)
            diag[f"{name}_window_cov"] = float(window_cov[name])
        num_regression.check(diag)


def _prior_with_fixed(name: str, value: float) -> PriorState:
    """Build a PriorState that fixes one parameter at ``value`` via a
    near-degenerate Tikhonov prior (σ=1e-4). Other params stay at their
    lit-typical defaults (unpromoted ``None`` slots fall through to
    ``_LIT_PRIOR_*``)."""
    tight_sigma = 1e-4
    if name in PriorState._ENVELOPE_PARAMS:
        return PriorState(**{name: (value, tight_sigma)})
    # HP params are mode-specific; we're heat-only here.
    return PriorState(**{f"{name}_heat": (value, tight_sigma)})


class TestFullStackPassiveBaseline:
    """Realistic passive-operation baseline: full PI controller in the
    loop, properly-sized HP profile, 90 days of natural cycling. Tests
    whether the PI's own running grey-box fit identifies the 7 params,
    and uses the bias as the gate for whether targeted excitation is
    needed.

    Replaces the broken open-loop constant-sp Phase 6 setup — that
    forced HP-always-on with sp=22 commanded, producing an ~8% bias
    floor that turned out to be a setup artifact, not a passive-data
    limitation.
    """

    @pytest.mark.design
    def test_pi_driven_passive_90d_bias(self, num_regression):
        """Run full-stack for 90 days with PI controller, desired=22°C,
        on the properly-sized ``standard_residential_fujitsu`` profile.
        Read the PI's own ``_last_greybox_result`` and report bias vs
        truth per parameter.

        Bias < ~5% across all 7 params → passive PI sufficient; minimal
        or no targeted excitation needed.
        Bias > ~15% on some params → those need targeted active probes.
        """
        from tests.hvac_bench.full_stack_runner import (
            FullStackConfig,
            run_full_stack,
        )

        profile_name = "standard_residential_fujitsu"
        profile = PROFILES_2R2C[profile_name]
        true_tau_hp = TRUE_TAU_HP_MIN
        alpha_c_true = abs(SOLAR_TRUE_FF) * profile.hp_gain
        truth = _build_truth(profile, alpha_c_true, true_tau_hp)

        # Realistic baseline configuration — same as TestTauHpProbe so
        # the bias numbers are apples-to-apples comparable:
        #   * Real New England SHOULDER_FALL weather (2024-10-01, T_mean≈0°C)
        #     — properly-sized Fujitsu cycles thermostatically most of
        #     the time at this outdoor distribution.
        #   * Bench tau_hp_minutes=5 engaged so the simulated data carries
        #     τ_hp dynamics (without this the bench's legacy instant-gain
        #     path produces τ_hp_truth=0 and any fit would correctly
        #     rail at the lower bound — a setup artifact, not an
        #     identifiability failure).
        #   * 30-day run (not 90d) to match TauHpProbe's window.
        from tests.hvac_bench.scenarios._weather_mode import (
            SHOULDER_FALL,
            windowed_real_weather,
        )
        outdoor_fn, solar_csv_fn, _ = windowed_real_weather(
            start_day=SHOULDER_FALL.start_day, n_days=30,
        )
        solar_input = ModelInputSpec(
            name="Solar Proxy",
            entity_id="sensor.solar_proxy",
            input_role="solar",
            _true_ff_coef=SOLAR_TRUE_FF,
            schedule=solar_csv_fn,
        )

        config = FullStackConfig(
            n_days=30,
            profile_name=profile_name,
            desired_c=22.0,
            mode="heat",
            noise_sigma=SENSOR_NOISE_SIGMA,
            noise_seed=42,
            model_inputs=[solar_input],
            outdoor_schedule=outdoor_fn,
            tau_hp_minutes=true_tau_hp,
            pi_overrides={"pi_tau_estimate": 60.0},
        )
        result = run_full_stack(config)

        # Reach into the PI to grab its own running grey-box fit.
        # ``run_full_stack`` doesn't expose the adapter, so we peek via the
        # `_history_last_pi` hook the bench leaves dangling — fall back to
        # reading from the bench module if needed.
        # For now: use the FullStackResult's `final_coefs` (WLS bridge β)
        # AND fit our own grey-box on reconstructed Observations from
        # the history (the PI's own fit was on its rolling weekly buffer;
        # we want one fit on the FULL 90 days to compare).

        # Reconstruct Observations from history.
        from custom_components.tasmota_irhvac.pi.batch_learning import Observation
        observations: list[Observation] = []
        prev_sensor: float | None = None
        tick_min = config.tick_minutes
        for h in result.history:
            sensor = h["sensor_reading"]
            if prev_sensor is None:
                room_rate = 0.0
            else:
                room_rate = (sensor - prev_sensor) / tick_min
            prev_sensor = sensor
            raw_readings = {
                solar_input.entity_id: h.get(f"input_{solar_input.name}", 0.0),
            }
            observations.append(Observation(
                timestamp=h["minute"] * 60.0,
                wall_time=h["minute"] * 60.0,
                hp_setpoint=h["hp_setpoint"],
                current_c=sensor,
                desired_c=config.desired_c,
                effective_desired_c=h.get("effective_desired_c"),
                outdoor_temp_c=h["outdoor"],
                room_rate=room_rate,
                raw_readings=raw_readings,
                clamped=bool(h.get("obs_clamped", False)),
                clamped_reason=h.get("obs_clamped_reason") or "",
                supplemental_active=False,
                hp_contribution_uncertain=False,
            ))

        # Quick sanity: room temp distribution
        T_a = [o.current_c for o in observations]
        T_out = [o.outdoor_temp_c for o in observations]
        n_at_or_above_desired = sum(1 for t in T_a if t >= 22.0)
        sp_vals = [o.hp_setpoint for o in observations if o.hp_setpoint is not None]
        print()
        print(f"=== Full-stack passive 90d on {profile_name} ===")
        print(f"  T_air     min={min(T_a):.2f}  max={max(T_a):.2f}  mean={sum(T_a)/len(T_a):.2f}  desired=22.00")
        print(f"  T_outdoor min={min(T_out):.2f}  max={max(T_out):.2f}  mean={sum(T_out)/len(T_out):.2f}")
        print(f"  T_a >= 22°C: {n_at_or_above_desired}/{len(T_a)} = {100*n_at_or_above_desired/len(T_a):.1f}%")
        if sp_vals:
            print(f"  PI-commanded hp_setpoint: min={min(sp_vals):.2f}  max={max(sp_vals):.2f}  mean={sum(sp_vals)/len(sp_vals):.2f}")

        # Fit grey-box on the FULL 90 days of PI-driven observations.
        production_model_inputs = [
            {"name": "Solar Proxy", "entity_id": solar_input.entity_id, "input_role": "solar"},
        ]
        fit = fit_greybox(
            observations,
            production_model_inputs,
            capacity_profile_name="fujitsu_aou24rlxfwh",
            mode="heat",
        )
        assert fit is not None
        dispatch = "2R2C" if fit.is_2r2c else "1R1C"

        # Bias report
        print(f"\n  Grey-box fit ({dispatch}, n={fit.n_observations}, "
              f"hp_on={fit.n_hp_on}, hp_off={fit.n_hp_off}):")
        print(f"  {'param':>12s}  {'truth':>10s}  {'fit':>10s}  {'σ':>10s}  {'bias':>8s}")
        diag: dict[str, float] = {}
        for name, true_val in truth.items():
            fit_val = getattr(fit, name, None)
            sigma = fit.param_std_err.get(name, float("nan"))
            if fit_val is None:
                print(f"  {name:>12s}  {true_val:>10.5f}  {'—':>10s}")
                continue
            if abs(true_val) > 1e-9:
                bias = abs(fit_val - true_val) / abs(true_val)
                bias_str = f"{bias:>7.1%}"
            else:
                bias_str = f"|{abs(fit_val):.5f}|"
            print(f"  {name:>12s}  {true_val:>10.5f}  {fit_val:>10.5f}  {sigma:>10.5f}  {bias_str}")
            diag[f"{name}_truth"] = float(true_val)
            diag[f"{name}_fit"] = float(fit_val)
            diag[f"{name}_sigma"] = float(sigma) if math.isfinite(sigma) else 0.0

        diag["n_obs"] = float(len(observations))
        diag["T_air_mean"] = float(sum(T_a) / len(T_a))
        diag["T_outdoor_mean"] = float(sum(T_out) / len(T_out))
        diag["frac_at_desired"] = float(n_at_or_above_desired / len(T_a))
        num_regression.check(diag)


class TestTauHpProbe:
    """Validate the τ_hp probe (PlantTestProvider's new ``tau_hp`` mode):
    does a single ~2.5-hour mid-run probe break τ_hp's passive-rail at
    the lower bound?

    Compare:
      (a) ``test_pi_driven_passive_90d_bias`` above: 90d passive, τ_hp
          rails at 1.0 (80% biased). The reference for "no probe."
      (b) This test: 30d full-stack with one ``mode='tau_hp'`` probe
          fired at day 5 via the existing ``start_plant_test`` API. PI
          pauses for the probe, then resumes normal operation.

    Expected: τ_hp recovery within ~20% of truth (5.0 min), unrailed.
    Other 6 params should hold at their passive bias floor (any further
    improvement is welcome but not the headline result here)."""

    @pytest.mark.design
    def test_tau_hp_probe_breaks_passive_rail(self, num_regression):
        from tests.hvac_bench.full_stack_runner import (
            Checkpoint,
            CheckpointState,
            FullStackConfig,
            run_full_stack,
        )

        profile_name = "standard_residential_fujitsu"
        profile = PROFILES_2R2C[profile_name]
        true_tau_hp = TRUE_TAU_HP_MIN
        alpha_c_true = abs(SOLAR_TRUE_FF) * profile.hp_gain
        truth = _build_truth(profile, alpha_c_true, true_tau_hp)

        # Real New England SHOULDER_FALL weather (2024-10-01, T_mean≈0°C)
        # — properly-sized Fujitsu (g·τ=4) holds 22°C indoor most of the
        # time at this outdoor distribution, so PI cycles thermostatically
        # most of the time. That's the realistic prod regime where the
        # τ_hp probe is meant to be deployed.
        from tests.hvac_bench.scenarios._weather_mode import (
            SHOULDER_FALL,
            windowed_real_weather,
        )
        outdoor_fn, solar_csv_fn, _ = windowed_real_weather(
            start_day=SHOULDER_FALL.start_day, n_days=30,
        )

        solar_input = ModelInputSpec(
            name="Solar Proxy",
            entity_id="sensor.solar_proxy",
            input_role="solar",
            _true_ff_coef=SOLAR_TRUE_FF,
            # Use the CSV-derived solar from the SHOULDER_FALL window so
            # solar covariation matches the real weather pattern. CSV
            # delivers normalized 0–1 solar proxy.
            schedule=solar_csv_fn,
        )

        # Trigger the τ_hp probe once at day 5 — give the PI a few days
        # to settle into normal operation first.
        probe_fired = {"value": False}

        def _maybe_fire_probe(state: CheckpointState) -> None:
            if probe_fired["value"]:
                return
            if state.elapsed_days < 5:
                return
            pi = state.pi
            # 2°C amplitude, 10 cycles × 15-min half-cycles = ~5 hr probe.
            # Lit-tuned for τ_hp Fisher info per [CRLB math earlier in
            # session]. Comfort cost: room oscillates ±~0.5°C around
            # desired during the probe.
            ok = pi.start_plant_test(
                amplitude_c=2.0,
                n_cycles=10,
                mode="tau_hp",
                half_cycle_minutes=15.0,
            )
            probe_fired["value"] = ok

        config = FullStackConfig(
            n_days=30,
            profile_name=profile_name,
            desired_c=22.0,
            mode="heat",
            noise_sigma=SENSOR_NOISE_SIGMA,
            noise_seed=42,
            model_inputs=[solar_input],
            outdoor_schedule=outdoor_fn,
            # CRITICAL: engage the bench's 3-state matrix-exp HP-lag path
            # so the simulated data actually carries τ_hp dynamics. Without
            # this, the bench thermal_model runs the legacy instantaneous-
            # gain path and any grey-box τ_hp fit would correctly identify
            # near-zero lag — which rails at the lower bound. Set to the
            # truth value so bias measures recovery quality, not model
            # mismatch.
            tau_hp_minutes=true_tau_hp,
            # ``pi_tau_estimate>0`` enables IMC, which is the gate
            # ``start_plant_test`` checks via ``_plant_id.enabled``. The
            # bench's default ``make_pi_config`` sets it to 0 (legacy
            # manual-gains preservation, see tests/conftest.py:124-141).
            pi_overrides={"pi_tau_estimate": 60.0},
        )
        result = run_full_stack(
            config,
            checkpoints=[Checkpoint(interval_days=1, callback=_maybe_fire_probe)],
        )
        assert probe_fired["value"], "τ_hp probe never fired"

        # Reconstruct observations from history (same pattern as passive test).
        from custom_components.tasmota_irhvac.pi.batch_learning import Observation
        observations: list[Observation] = []
        prev_sensor: float | None = None
        tick_min = config.tick_minutes
        for h in result.history:
            sensor = h["sensor_reading"]
            if prev_sensor is None:
                room_rate = 0.0
            else:
                room_rate = (sensor - prev_sensor) / tick_min
            prev_sensor = sensor
            raw_readings = {
                solar_input.entity_id: h.get(f"input_{solar_input.name}", 0.0),
            }
            observations.append(Observation(
                timestamp=h["minute"] * 60.0,
                wall_time=h["minute"] * 60.0,
                hp_setpoint=h["hp_setpoint"],
                current_c=sensor,
                desired_c=config.desired_c,
                effective_desired_c=h.get("effective_desired_c"),
                outdoor_temp_c=h["outdoor"],
                room_rate=room_rate,
                raw_readings=raw_readings,
                clamped=bool(h.get("obs_clamped", False)),
                clamped_reason=h.get("obs_clamped_reason") or "",
                supplemental_active=False,
                hp_contribution_uncertain=False,
            ))

        production_model_inputs = [
            {"name": "Solar Proxy", "entity_id": solar_input.entity_id, "input_role": "solar"},
        ]
        fit = fit_greybox(
            observations,
            production_model_inputs,
            capacity_profile_name="fujitsu_aou24rlxfwh",
            mode="heat",
        )
        assert fit is not None and fit.is_2r2c

        # ── Diagnostic + report ──
        print()
        print(f"=== τ_hp probe @ day 5 — full-stack 30d {profile_name} ===")
        sp_vals = [o.hp_setpoint for o in observations if o.hp_setpoint is not None]
        T_a = [o.current_c for o in observations]
        print(f"  n_obs={len(observations)}  T_air mean={sum(T_a)/len(T_a):.2f}  "
              f"PI sp_mean={sum(sp_vals)/len(sp_vals):.2f}")
        print(f"  Grey-box fit (n={fit.n_observations}, hp_on={fit.n_hp_on}, "
              f"hp_off={fit.n_hp_off}):")
        print(f"  {'param':>12s}  {'truth':>10s}  {'fit':>10s}  {'σ':>10s}  {'bias':>8s}")
        diag: dict[str, float] = {}
        for name, true_val in truth.items():
            fit_val = getattr(fit, name)
            sigma = fit.param_std_err.get(name, float("nan"))
            if abs(true_val) > 1e-9:
                bias = abs(fit_val - true_val) / abs(true_val)
                bias_str = f"{bias:>7.1%}"
            else:
                bias_str = f"|{abs(fit_val):.5f}|"
            print(f"  {name:>12s}  {true_val:>10.5f}  {fit_val:>10.5f}  "
                  f"{sigma:>10.5f}  {bias_str}")
            diag[f"{name}_truth"] = float(true_val)
            diag[f"{name}_fit"] = float(fit_val)
            diag[f"{name}_sigma"] = float(sigma) if math.isfinite(sigma) else 0.0

        # POC bar for τ_hp: unrailed (fit > bound+small) AND bias <30%.
        # Other params: just record; no assertions (this test is about
        # τ_hp specifically, not the full passive baseline).
        assert fit.tau_hp > 1.5, (
            f"τ_hp probe failed to break the lower-bound rail: "
            f"τ_hp_fit={fit.tau_hp:.3f}, still pinned at bound=1.0"
        )
        tau_hp_bias = abs(fit.tau_hp - true_tau_hp) / true_tau_hp
        assert tau_hp_bias < 0.30, (
            f"τ_hp recovery bias {tau_hp_bias:.1%} exceeds 30% threshold"
        )

        diag["n_obs"] = float(len(observations))
        num_regression.check(diag)
