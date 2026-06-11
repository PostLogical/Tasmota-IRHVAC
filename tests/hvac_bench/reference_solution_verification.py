"""Locked solution-verification scores (Phase 3b).

Per-KPI Richardson + tick-rate-spread numbers for the canonical
reference scenarios run at three tick rates. Locked numbers here serve
the same role for *numerical-error sensitivity* as
``reference_scores.py`` does for *single-grid KPI values*: any bench
change that shifts the discretization profile must be a deliberate
relock.

Each locked entry is a :class:`SolutionVerificationExpectation` with:

* ``value_at_finest`` — the KPI value at the finest tick (5 min). The
  value any production-relevant test would actually quote.
* ``value_tolerance`` — absolute tolerance on the finest value (catches
  bench drift on the production-relevant cell).
* ``bound_max`` — upper ceiling on ``max(GCI, tick_rate_spread)``.
  Catches the kernel/controller's grid-convergence shape changing.
* ``expected_in_regime`` — locked Roache regime classification. Flags
  when a previously-asymptotic cell stops fitting the power-law form
  or vice versa (a bench change that shifts which cells the GCI
  bound applies to).

The Phase 3 plan calls for grid-converged KPIs reported with a
discretization error band alongside the MC band. Phase 3b populates
that with two scenarios — ``lr_heat_step`` and ``lr_cool_step`` —
using two reference controllers:

* ``naive_bang_bang`` — exposes the worst-case tick-coupling. Its
  ``tdis_tot`` cycles at the tick rate (Åström & Wittenmark sampled-
  data limit-cycle aliasing), so its extrapolation is misleading and
  the spread is the truer bound. We lock it anyway because that
  characterisation is itself a load-bearing fact about the bench.
* ``well_tuned_pi`` — production-relevant deterministic reference.
  Most KPIs are clean Richardson regime; ``lr_cool_step``'s
  ``tdis_tot`` exposes the 5-minute PI overcorrection that Phase 3c
  diagnoses.

The solar scenario is intentionally excluded: its hard-coded
``tick_minutes=15.0`` solar schedule aliases against the sweep, and
β_solar identification is on the Phase 4 fidelity track (see
``project_bench_solar_fidelity.md``).

Update protocol when a number is expected to change:

1. Re-run with the print harness::

       BENCH_PRINT_RICHARDSON=1 pytest \\
           tests/hvac_bench/scenarios/test_solution_verification.py -s -m slow

2. Audit deltas. A shift in ``bound_max`` is a meaningful bench change
   — either the kernel's convergence order changed or a new tick-rate-
   dependent term entered the controller path. A flip in
   ``expected_in_regime`` is also load-bearing and must be explained.

3. Update the numbers and the rationale comment.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SolutionVerificationExpectation:
    """Locked solution-verification expectation for a single KPI."""

    value_at_finest: float
    value_tolerance: float       # absolute tolerance on finest-tick value
    bound_max: float             # ceiling on max(GCI, tick_rate_spread)
    expected_in_regime: bool     # locked Roache regime classification

    def passes_value(self, observed: float) -> bool:
        return abs(observed - self.value_at_finest) <= self.value_tolerance

    def passes_bound(self, observed_bound: float) -> bool:
        return observed_bound <= self.bound_max


# Tick rates used in the locked sweep. Sorted descending (coarsest first).
# Updated #102 (2026-05-14): shifted from (30, 15, 5) to (15, 5, 1) to
# bracket the post-#93 production-default cadence (3 min).  The finest
# grid (1 min) is now finer than production, so the convergence study
# validates behavior at the operating point rather than above it.
RICHARDSON_TICK_MINUTES: tuple[float, ...] = (15.0, 5.0, 1.0)


# Layout: ``RICHARDSON_SCORES[scenario_name][controller_name][kpi_name]``
# = ``SolutionVerificationExpectation``.
#
# Numbers produced by ``BENCH_PRINT_RICHARDSON=1 pytest -s -m slow``.
# Tolerances calibrated to comfortably exceed the noise floor while
# flagging genuine bench drift.

RICHARDSON_SCORES: dict[
    str, dict[str, dict[str, SolutionVerificationExpectation]]
] = {
    # All values re-locked #102 (2026-05-14) after RICHARDSON_TICK_MINUTES
    # shifted from (30, 15, 5) to (15, 5, 1) to bracket the post-#93
    # production-default cadence.  At the new finer grids many KPIs that
    # previously sat in the asymptotic regime now fall into fallback fits
    # because their signal is at the noise floor — well-tuned PI tdis_tot
    # in particular is essentially zero at 1-min, leaving residual variance
    # dominated by sensor noise rather than discretization error.  This
    # is a real regime shift, not a regression.
    #
    # ── lr_heat_step ──────────────────────────────────────────────────
    #
    # Heat scenario, 3 days, outdoor base -5°C, desired 20.5°C.
    "lr_heat_step": {
        # Re-locked 2026-06-10 (bench-fix v3 LR re-derivation).
        # Naive bang-bang at v3 LR profile: HP gain 4× larger → bigger
        # swings, tdis_tot ~10×, ener_tot ~3×, peak_kw ~4×.
        "naive_bang_bang": {
            "tdis_tot": SolutionVerificationExpectation(
                value_at_finest=10.08,
                value_tolerance=1.0,
                bound_max=300.0,            # spread-dominated; controller property
                expected_in_regime=True,
            ),
            "ener_tot": SolutionVerificationExpectation(
                value_at_finest=22.14,
                value_tolerance=0.30,
                bound_max=8.0,
                expected_in_regime=True,
            ),
            "peak_kw": SolutionVerificationExpectation(
                value_at_finest=1.048,
                value_tolerance=0.030,
                bound_max=0.20,
                expected_in_regime=True,    # order=1.64 at v3 (was False with nan order)
            ),
        },
        # well-tuned PI at v3 LR: tdis_tot value~0.08 (essentially zero
        # at 1min — well-tuned controller recovers fast), ener_tot ~20.2
        # (~3× from v3 LR HP authority), peak_kw ~0.70.
        "well_tuned_pi": {
            "tdis_tot": SolutionVerificationExpectation(
                value_at_finest=0.085,
                value_tolerance=0.20,
                bound_max=1.2,              # raised; v3 sees gci=1.05 spread=0.34
                expected_in_regime=False,   # power-law fit still fails
            ),
            "ener_tot": SolutionVerificationExpectation(
                value_at_finest=20.23,
                value_tolerance=0.30,
                bound_max=8.0,
                expected_in_regime=False,   # order=nan (fallback) at v3
            ),
            "peak_kw": SolutionVerificationExpectation(
                value_at_finest=0.700,
                value_tolerance=0.030,
                bound_max=0.20,
                expected_in_regime=True,
            ),
        },
    },
    # ── lr_cool_step ──────────────────────────────────────────────────
    #
    # Cool scenario, 3 days, outdoor base 28°C, desired 23°C.
    "lr_cool_step": {
        # Re-locked 2026-06-10 (bench-fix v3 LR re-derivation).
        "naive_bang_bang": {
            "tdis_tot": SolutionVerificationExpectation(
                value_at_finest=6.41,
                value_tolerance=0.50,
                bound_max=150.0,
                expected_in_regime=True,
            ),
            "ener_tot": SolutionVerificationExpectation(
                value_at_finest=5.23,
                value_tolerance=0.15,
                bound_max=1.5,
                expected_in_regime=False,   # order=1.00 fallback at v3
            ),
            "peak_kw": SolutionVerificationExpectation(
                value_at_finest=0.325,
                value_tolerance=0.030,
                bound_max=0.20,
                expected_in_regime=False,   # order=0.41 at v3
            ),
        },
        # well-tuned PI cool at v3 LR: tdis_tot~1.24, ener_tot~4.97, peak_kw~0.16
        "well_tuned_pi": {
            "tdis_tot": SolutionVerificationExpectation(
                value_at_finest=1.245,
                value_tolerance=0.20,
                bound_max=2.0,
                expected_in_regime=False,
            ),
            "ener_tot": SolutionVerificationExpectation(
                value_at_finest=4.974,
                value_tolerance=0.15,
                bound_max=2.0,
                expected_in_regime=False,
            ),
            "peak_kw": SolutionVerificationExpectation(
                value_at_finest=0.164,
                value_tolerance=0.030,
                bound_max=0.10,
                expected_in_regime=False,
            ),
        },
    },
    # ── lr_heat_with_solar ────────────────────────────────────────────
    #
    # Heat scenario with solar input (β_truth = -2.0).  Added #102
    # (2026-05-14) after #101 made `_solar_schedule` cadence-clean
    # (minute-keyed); pre-#101 the schedule's hardcoded `tick_minutes=15.0`
    # aliased against the sweep, so this scenario was excluded from
    # solution verification.
    "lr_heat_with_solar": {
        # Re-locked 2026-06-10 (bench-fix v3 LR re-derivation).
        "naive_bang_bang": {
            "tdis_tot": SolutionVerificationExpectation(
                value_at_finest=10.14,
                value_tolerance=1.0,
                bound_max=300.0,
                expected_in_regime=True,
            ),
            "ener_tot": SolutionVerificationExpectation(
                value_at_finest=21.24,
                value_tolerance=0.30,
                bound_max=8.0,
                expected_in_regime=True,
            ),
            "peak_kw": SolutionVerificationExpectation(
                value_at_finest=1.044,
                value_tolerance=0.030,
                bound_max=0.20,
                expected_in_regime=True,
            ),
        },
        # well-tuned PI with solar at v3 LR.
        "well_tuned_pi": {
            "tdis_tot": SolutionVerificationExpectation(
                value_at_finest=0.463,
                value_tolerance=0.20,
                bound_max=1.5,
                expected_in_regime=False,
            ),
            "ener_tot": SolutionVerificationExpectation(
                value_at_finest=19.34,
                value_tolerance=0.30,
                bound_max=8.0,
                expected_in_regime=True,   # flipped True; v3 order=2.37 (was False)
            ),
            "peak_kw": SolutionVerificationExpectation(
                value_at_finest=0.697,
                value_tolerance=0.030,
                bound_max=0.20,
                expected_in_regime=True,
            ),
        },
    },
}


# ── Convergence-shape invariants ──────────────────────────────────────────
#
# Independent of locked numbers, certain shape invariants must hold.

CONVERGENCE_INVARIANTS: dict[str, dict] = {
    # The naive bang-bang's heating ``tdis_tot`` is a clean limit-cycle-
    # aliasing case: the cycle rate IS the tick rate, so tdis_tot scales
    # ~linearly with h.  At (15, 5, 1) the sequence is (58.4, 12.4, 1.0)
    # K·h with order ≈ 1.39 — power-law clean.  A flip to non-asymptotic
    # indicates either a controller-side change (bang-bang modified to
    # add hysteresis dwell or rate limit) or a kernel-side change that
    # broke aliasing-based limit-cycle convergence.
    #
    # (Pre-#102: this invariant was on well_tuned_pi.tdis_tot — but at the
    # post-#102 finer grids that KPI is at the noise floor and falls into
    # fallback regime.  Switched to naive_bang_bang where the discretization
    # signal is large enough to be load-bearing for shape detection.)
    "naive_bangbang_heat_tdis_is_aliasing_kernel_error": {
        "scenario": "lr_heat_step",
        "controller": "naive_bang_bang",
        "kpi": "tdis_tot",
        "must_be_in_regime": True,
    },
}
