"""Probe classifier accuracy against ground-truth disturbance scenarios (#138).

Each bench scenario carries a known disturbance phenomenology — additive
heat (`party`, `cooking`, `oil_boiler`), additive cold via envelope
(`window_open_*`), or multiplicative HP overdrive (FF over-seed).  The
probe classifier (`_compute_probe_analysis` + `_route_probe_action`)
maps each completed probe to per-signal booleans — `hp_excess_significant`
(multiplicative) and `room_continued_toward_overtemp` /
`non_hp_excess_significant` (additive).

**Purpose of this file:** characterize what the classifier actually
predicts vs ground truth, **before** committing to a Phase 3 buffer-
hygiene design.  If classifier precision/recall is low, downstream
hygiene built on classifier output inherits the error.

**Convention used here for "predicted class" from a `ProbeOutcome`:**

- `additive`     ← room_continued OR non_hp_excess_significant
- `multiplicative` ← hp_excess_significant
- `both`         ← additive AND multiplicative
- `neither`     ← NOT additive AND NOT multiplicative

Ground truth per scenario is the disturbance phenomenology, mapped to
the same classes.  Probes that fire outside the disturbance's effective
window (direct duration + transient elimination per Söderström-Stoica
§2.4 ≈ 2·τ_effective) are labeled `neither` (chronic FP, no event
present).

**This file currently REPORTS — no assertions on accuracy yet.**  The
numbers it prints feed the design decisions for the redo.  Assertions
will land once we know what's achievable.

**Known flaws in this file's test design** (surfaced 2026-06-08 — left
in place rather than silently "fixed" because the user may want to
review them):

  1. Ground-truth transient_tail of 60 min is shorter than 2·τ_effective
     for the standard_residential profile (τ_env=100 → 2τ ≈ 200 min).
     Probes firing in the 60-200 min post-disturbance window get labeled
     "chronic FP" but may be causally tied to the event.

  2. Single noise seed (42).  Not a statistical characterization.

  3. Single outdoor base (12°C) outside the 2x2 matrix.  Cold-outdoor
     case isn't covered by the post-convergence variant.

  4. Legacy CUSUM (`pi_cusum_overtemp_arming_enabled`) is OFF in every
     scenario.  No comparison against current production behavior.

  5. Recall metric collapses "did SYSTEM detect disturbance" with
     "did classifier classify correctly at probe time" — these are
     different questions and the data conflates them.
"""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from custom_components.tasmota_irhvac.pi.health_checks import (
    LatchArmingTrigger,
)
from tests.hvac_bench.full_stack_runner import (
    FullStackConfig,
    run_full_stack,
)
from tests.hvac_bench.house_profiles import PROFILES
from tests.hvac_bench.disturbances import (
    cooking,
    oil_boiler,
    party,
)


# ── Ground-truth scenario specs ───────────────────────────────────────


@dataclass(frozen=True)
class GroundTruthScenario:
    """One scenario + the expected classifier output for probes in window."""

    name: str
    n_days: int
    outdoor_base_c: float
    seed_multiplier: float
    """1.0 = perfect FF (no multiplicative bias); 1.5 = 50% over-seed."""
    disturbance_start_min: float | None
    disturbance_duration_min: float
    expected_class_in_window: str
    """One of: 'additive', 'multiplicative', 'both', 'neither'."""
    probe_enabled: bool = True
    """When False, runs with CUSUM probe disabled — diagnoses whether
    probes are corrupting greybox identification (A/B isolation test)."""


PARTY_START_MIN = 2 * 24 * 60 + 18 * 60  # day 2, 18:00 — original (early)
TRANSIENT_TAIL_MIN = 60.0
"""Söderström-Stoica §2.4 transient elimination: ≈ 2·τ_effective.  Conservative
60-min tail — likely TOO SHORT for standard_residential (τ_env=100 →
2τ ≈ 200 min).  Flagged in the file docstring."""

PARTY_START_MIN_21D = 14 * 24 * 60 + 18 * 60  # day 14, 18:00 — post-converge
"""Place party deep in the run so the classifier has a real k_c (from
3 weekly batch fits) by the time the disturbance arrives."""


SCENARIOS = [
    # 2x2 isolation matrix: {probe ON/OFF} x {disturbance present/none}.
    # Diagnoses whether the k_c bias observed in early-life probes is
    # caused by passive operational data alone, probe interaction,
    # disturbance interaction, or their combination.
    GroundTruthScenario(
        name="A_baseline_no_probe_no_disturb",
        n_days=21, outdoor_base_c=12.0, seed_multiplier=1.0,
        disturbance_start_min=None,
        disturbance_duration_min=0.0,
        expected_class_in_window="neither",
        probe_enabled=False,
    ),
    GroundTruthScenario(
        name="B_probe_only_no_disturb",
        n_days=21, outdoor_base_c=12.0, seed_multiplier=1.0,
        disturbance_start_min=None,
        disturbance_duration_min=0.0,
        expected_class_in_window="neither",
        probe_enabled=True,
    ),
    GroundTruthScenario(
        name="C_disturb_only_no_probe",
        n_days=21, outdoor_base_c=12.0, seed_multiplier=1.0,
        disturbance_start_min=PARTY_START_MIN_21D,
        disturbance_duration_min=180.0,
        expected_class_in_window="neither",  # probes off → no events
        probe_enabled=False,
    ),
    GroundTruthScenario(
        name="D_probe_and_disturb",
        n_days=21, outdoor_base_c=12.0, seed_multiplier=1.0,
        disturbance_start_min=PARTY_START_MIN_21D,
        disturbance_duration_min=180.0,
        expected_class_in_window="additive",
        probe_enabled=True,
    ),
]


# ── Run + capture helper ──────────────────────────────────────────────


def _run_scenario(scenario: GroundTruthScenario) -> tuple[object, list, list, dict]:
    """Run the bench scenario; return (FullStackResult, history, probe_diag, captured)."""
    profile = PROFILES["standard_residential"]
    seed = profile.true_seed

    captured: dict = {
        "history": [],
        "greybox_k_c_trajectory": [],
        "greybox_n_obs_trajectory": [],
        "final_greybox": None,
    }

    def _batch_cb(batch_num: int, pi) -> None:
        captured["history"] = list(pi._probe_history._history)
        gb = pi._last_greybox_result
        if gb is not None:
            captured["greybox_k_c_trajectory"].append(
                (batch_num, gb.k_c, gb.ua_c, gb.alpha_c, gb.n_observations)
            )
            captured["final_greybox"] = {
                "k_c": gb.k_c, "ua_c": gb.ua_c, "alpha_c": gb.alpha_c,
                "n_observations": gb.n_observations,
                "n_hp_off": gb.n_hp_off,
                "residual_rms": gb.residual_rms,
            }
        else:
            captured["greybox_k_c_trajectory"].append(
                (batch_num, None, None, None, 0)
            )

    thermal = []
    if scenario.disturbance_start_min is not None:
        thermal.append(party(start_minute=scenario.disturbance_start_min))

    config = FullStackConfig(
        n_days=scenario.n_days,
        profile_name="standard_residential",
        outdoor_base_c=scenario.outdoor_base_c,
        outdoor_diurnal_c=6.0,
        desired_c=20.5,
        noise_sigma=0.1,
        noise_seed=42,
        tick_minutes=3.0,
        pi_overrides={
            "pi_outdoor_seed_heat": seed * scenario.seed_multiplier,
            "pi_outdoor_seed_cool": seed * scenario.seed_multiplier,
            "pi_cusum_overtemp_arming_enabled": False,
            "pi_cusum_probe_enabled": scenario.probe_enabled,
        },
        thermal_disturbances=thermal,
        relax_kappa_gate=True,
        batch_callback=_batch_cb,
    )

    # ── Diagnostic instrumentation ────────────────────────────────────
    # Monkey-patch _compute_probe_analysis to record k_c source + raw
    # signals at each ANALYZE call.  Mirrors the resolution logic in
    # pi_controller.py:3030-3067 for readback.
    from custom_components.tasmota_irhvac.pi.pi_controller import PIController
    from custom_components.tasmota_irhvac.pi.greybox_observer import _BOUNDS_BY_NAME

    orig_method = PIController._compute_probe_analysis
    probe_diag: list = []
    _RAIL_FRACTION = 0.01
    lo, hi = _BOUNDS_BY_NAME["k_c"]
    rail_tol = max((hi - lo) * _RAIL_FRACTION, 1e-9)

    def _wrapped(self, measurements, t_a_at_analyze):
        gb = self._last_greybox_result
        gb_k_c = gb.k_c if gb is not None else None
        gb_railed = (
            gb_k_c is not None
            and (gb_k_c <= lo + rail_tol or gb_k_c >= hi - rail_tol)
        )
        br = self._last_batch_result
        wls_beta_hp = None
        wls_se_hp = None
        wls_n_hp_off = 0
        if br is not None and len(br.beta_rate) >= 3 and len(br.beta_rate_std_err) >= 3:
            wls_beta_hp = br.beta_rate[2]
            wls_se_hp = br.beta_rate_std_err[2]
            wls_n_hp_off = br.n_rate_hp_off

        result = orig_method(self, measurements, t_a_at_analyze)

        used_source = None
        if gb is not None and not gb_railed:
            used_source = "greybox"
        elif wls_beta_hp is not None and wls_se_hp is not None and wls_se_hp > 0:
            if (
                abs(wls_beta_hp) > 0
                and (wls_se_hp / abs(wls_beta_hp)) < 0.5
                and wls_n_hp_off >= 10  # DEFAULT_MIN_HP_OFF_OBSERVATIONS
            ):
                used_source = "wls_fallback"

        probe_diag.append({
            "timestamp_mono": self._monotonic(),
            "greybox_available": gb is not None,
            "greybox_k_c": gb_k_c,
            "greybox_railed": gb_railed,
            "wls_beta_hp": wls_beta_hp,
            "wls_se_hp": wls_se_hp,
            "wls_n_hp_off": wls_n_hp_off,
            "k_c_source": used_source,
            "result_is_none": result is None,
            "hp_excess": result.hp_excess if result else None,
            "hp_excess_significant": result.hp_excess_significant if result else None,
            "non_hp_excess_significant": (
                result.non_hp_excess_significant if result else None
            ),
            "room_temp_net_change": result.room_temp_net_change if result else None,
            "notes": list(result.notes) if result else None,
        })
        return result

    if scenario.probe_enabled:
        PIController._compute_probe_analysis = _wrapped
        try:
            result = run_full_stack(config)
        finally:
            PIController._compute_probe_analysis = orig_method
    else:
        result = run_full_stack(config)
    return result, captured["history"], probe_diag, captured


# ── Classification logic ──────────────────────────────────────────────


ROOM_RISE_THRESHOLD = 0.1
"""Mirrors `DEFAULT_CUSUM_PROBE_ROOM_RISE_THRESHOLD` at pi_controller.py:533."""


def _predicted_class(outcome, is_heating: bool) -> str:
    """Map a ProbeOutcome's signals to a predicted classifier class.

    Mirrors the AND/OR logic in `_route_probe_action`."""
    net = outcome.room_temp_net_change
    if is_heating:
        room_continued = net > ROOM_RISE_THRESHOLD
    else:
        room_continued = net < -ROOM_RISE_THRESHOLD
    additive = room_continued or outcome.non_hp_excess_significant
    multiplicative = outcome.hp_excess_significant
    if additive and multiplicative:
        return "both"
    if additive:
        return "additive"
    if multiplicative:
        return "multiplicative"
    return "neither"


def _ground_truth_class(
    outcome,
    scenario: GroundTruthScenario,
) -> str:
    """Ground-truth class for this probe based on whether it fired in the
    scenario's effective disturbance window (direct + transient tail)."""
    if scenario.disturbance_start_min is None:
        return "neither"
    start_s = scenario.disturbance_start_min * 60.0
    end_s = (
        scenario.disturbance_start_min
        + scenario.disturbance_duration_min
        + TRANSIENT_TAIL_MIN
    ) * 60.0
    if start_s <= outcome.timestamp_mono <= end_s:
        return scenario.expected_class_in_window
    return "neither"


def _confusion(
    history: list,
    scenario: GroundTruthScenario,
    is_heating: bool,
) -> dict[tuple[str, str], int]:
    """Build a confusion matrix: ``(predicted, truth) → count``."""
    classes = ("additive", "multiplicative", "both", "neither")
    cm = {(p, t): 0 for p in classes for t in classes}
    for outcome in history:
        p = _predicted_class(outcome, is_heating)
        t = _ground_truth_class(outcome, scenario)
        cm[(p, t)] += 1
    return cm


def _per_class_metrics(
    cm: dict[tuple[str, str], int],
    cls: str,
) -> tuple[float | None, float | None, int, int]:
    """Return (precision, recall, n_predicted, n_true) for ``cls``."""
    classes = ("additive", "multiplicative", "both", "neither")
    n_predicted = sum(cm[(cls, t)] for t in classes)
    n_true = sum(cm[(p, cls)] for p in classes)
    tp = cm[(cls, cls)]
    precision = (tp / n_predicted) if n_predicted > 0 else None
    recall = (tp / n_true) if n_true > 0 else None
    return precision, recall, n_predicted, n_true


# ── Tests ─────────────────────────────────────────────────────────────


@pytest.mark.parametrize("scenario", SCENARIOS, ids=lambda s: s.name)
def test_classifier_accuracy_reports_only(scenario: GroundTruthScenario, capsys):
    """Run scenario, print confusion matrix + per-class precision/recall.

    REPORTS ONLY — no accuracy assertions yet.  The numbers this test
    prints inform the Phase 3 redesign.
    """
    result, history, probe_diag, captured = _run_scenario(scenario)
    is_heating = True

    print()
    print("=" * 70)
    print(f"Scenario: {scenario.name}")
    print(f"  probe_enabled={scenario.probe_enabled}, "
          f"disturbance={scenario.disturbance_start_min is not None}, "
          f"n_days={scenario.n_days}, outdoor_base={scenario.outdoor_base_c}°C")

    # ── Panel A: Greybox identification quality ────────────────────────
    truth_k_c = 0.025  # standard_residential 2R2C hp_gain
    truth_ua_c = 1.0 / 100.0  # 1/tau_env
    final_gb = captured.get("final_greybox")
    print()
    print(f"  Panel A — GREYBOX IDENTIFICATION (truth k_c={truth_k_c}, ua_c={truth_ua_c})")
    if final_gb is None:
        print("    final greybox: None — buffer never produced a fit")
    else:
        k_c_err = (final_gb["k_c"] - truth_k_c) / truth_k_c * 100
        ua_c_err = (final_gb["ua_c"] - truth_ua_c) / truth_ua_c * 100
        print(f"    final k_c    = {final_gb['k_c']:.5f}  "
              f"(truth {truth_k_c:.5f}, error {k_c_err:+.1f}%)")
        print(f"    final ua_c   = {final_gb['ua_c']:.5f}  "
              f"(truth {truth_ua_c:.5f}, error {ua_c_err:+.1f}%)")
        print(f"    final alpha_c= {final_gb['alpha_c']:.5f}")
        print(f"    n_obs={final_gb['n_observations']}, "
              f"n_hp_off={final_gb['n_hp_off']}, "
              f"residual_rms={final_gb['residual_rms']:.5f}")
    print("    k_c trajectory by batch:")
    for batch_n, k_c, ua_c, alpha_c, n in captured["greybox_k_c_trajectory"]:
        k_c_str = f"{k_c:.5f}" if k_c is not None else "—"
        print(f"      batch {batch_n}: k_c={k_c_str} n_obs={n}")

    # ── Panel 0: K_c source diagnostic (probe-only) ────────────────────
    if not scenario.probe_enabled:
        print()
        print("  Panel 0/1/2/3 — N/A (probes disabled)")
        assert len(history) == 0
        return

    print()
    print(f"  Panel 0 — K_c SOURCE diagnostic ({len(probe_diag)} ANALYZE calls)")
    source_counts: dict = {}
    none_count = 0
    gb_avail_count = 0
    gb_railed_count = 0
    for d in probe_diag:
        src = d["k_c_source"] or "neither"
        source_counts[src] = source_counts.get(src, 0) + 1
        if d["result_is_none"]:
            none_count += 1
        if d["greybox_available"]:
            gb_avail_count += 1
        if d["greybox_railed"]:
            gb_railed_count += 1
    print(f"    k_c source distribution: {source_counts}")
    print(f"    greybox available at probe time: {gb_avail_count}/{len(probe_diag)}")
    print(f"    greybox railed when available:   {gb_railed_count}/{gb_avail_count if gb_avail_count else 1}")
    print(f"    classifier returned None (no k_c): {none_count}/{len(probe_diag)}")

    # Full per-probe table — let me see if the bad classifications
    # cluster pre- or post-greybox-convergence.
    HP_EXCESS_THRESHOLD = 0.005  # DEFAULT_HP_EXCESS_THRESHOLD from probe_classifier
    print(f"    HP_EXCESS_THRESHOLD = {HP_EXCESS_THRESHOLD}")
    print(f"    all {len(probe_diag)} probe diagnostics "
          f"(day = mono/86400, gb_k_c truth = {truth_k_c}):")
    print(f"      {'day':>6}  {'gb_k_c':>10}  {'gb_err':>7}  "
          f"{'hp_excess':>10}  {'|sig|':>5}  source")
    for d in probe_diag:
        day = d['timestamp_mono'] / 86400.0
        gb_k_c = d['greybox_k_c']
        gb_str = f"{gb_k_c:.5f}" if gb_k_c is not None else "—"
        gb_err = (
            f"{(gb_k_c - truth_k_c) / truth_k_c * 100:+5.1f}%"
            if gb_k_c is not None else "  —  "
        )
        hp_excess = d['hp_excess']
        he_str = f"{hp_excess:+.5f}" if hp_excess is not None else "—"
        sig = d['hp_excess_significant']
        sig_str = "SIG" if sig else " . "
        src = d['k_c_source'] or "none"
        print(f"      {day:6.2f}  {gb_str:>10}  {gb_err:>7}  "
              f"{he_str:>10}  {sig_str:>5}  {src}")

    converged = []
    not_converged = []
    for d in probe_diag:
        gb_k_c = d['greybox_k_c']
        if gb_k_c is None:
            continue
        if abs(gb_k_c - truth_k_c) / truth_k_c < 0.10:
            converged.append(d)
        else:
            not_converged.append(d)
    print(f"    probes with greybox WITHIN 10% of truth: {len(converged)}")
    if converged:
        sig_count = sum(1 for d in converged if d['hp_excess_significant'])
        print(f"      hp_excess_significant rate: {sig_count}/{len(converged)} = "
              f"{sig_count/len(converged):.0%}")
    print(f"    probes with greybox MORE than 10% off:  {len(not_converged)}")
    if not_converged:
        sig_count = sum(1 for d in not_converged if d['hp_excess_significant'])
        print(f"      hp_excess_significant rate: {sig_count}/{len(not_converged)} = "
              f"{sig_count/len(not_converged):.0%}")

    # Partition probes by whether they fired inside the disturbance's
    # effective window.
    in_window: list = []
    out_of_window: list = []
    if scenario.disturbance_start_min is None:
        out_of_window = list(history)
    else:
        start_s = scenario.disturbance_start_min * 60.0
        end_s = (
            scenario.disturbance_start_min
            + scenario.disturbance_duration_min
            + TRANSIENT_TAIL_MIN
        ) * 60.0
        for o in history:
            if start_s <= o.timestamp_mono <= end_s:
                in_window.append(o)
            else:
                out_of_window.append(o)

    print(f"  in-window probes: {len(in_window)}, "
          f"out-of-window (chronic-FP) probes: {len(out_of_window)}")

    # ── Panel 1: During-disturbance accuracy ───────────────────────────
    print()
    print(f"  Panel 1 — DURING-DISTURBANCE accuracy "
          f"(expected class: {scenario.expected_class_in_window})")
    if not in_window:
        print(f"    (no probes fired in-window — classifier wasn't exercised "
              f"on the disturbance; this is itself a finding)")
    else:
        in_window_pred: dict[str, int] = {}
        for o in in_window:
            p = _predicted_class(o, is_heating)
            in_window_pred[p] = in_window_pred.get(p, 0) + 1
        print(f"    in-window predictions: {in_window_pred}")
        n_correct = in_window_pred.get(scenario.expected_class_in_window, 0)
        n_partial = in_window_pred.get("both", 0)
        strict = n_correct / len(in_window)
        lenient = (n_correct + n_partial) / len(in_window) if scenario.expected_class_in_window != "both" else strict
        print(f"    strict accuracy:  {n_correct}/{len(in_window)} = {strict:.2%}")
        print(f"    lenient (additive ok as 'both'): "
              f"{n_correct + n_partial}/{len(in_window)} = {lenient:.2%}")

    # ── Panel 2: FP-screening recall ───────────────────────────────────
    print()
    print("  Panel 2 — FP-SCREENING recall (chronic-FP probes)")
    if not out_of_window:
        print("    (no chronic-FP probes — can't measure screening recall)")
    else:
        oow_pred: dict[str, int] = {}
        for o in out_of_window:
            p = _predicted_class(o, is_heating)
            oow_pred[p] = oow_pred.get(p, 0) + 1
        print(f"    chronic-FP predictions: {oow_pred}")
        n_screened = oow_pred.get("neither", 0)
        screening_recall = n_screened / len(out_of_window)
        print(f"    screening recall (predicted 'neither'): "
              f"{n_screened}/{len(out_of_window)} = {screening_recall:.2%}")
        non_neither = {k: v for k, v in oow_pred.items() if k != "neither"}
        if non_neither:
            print(f"    FPs upgraded to a real-event class: {non_neither} "
                  f"(precision-killer for downstream action)")

    # ── Panel 3: Confusion matrix (full picture) ───────────────────────
    print()
    print("  Panel 3 — Full confusion matrix (rows=predicted, cols=truth)")
    cm = _confusion(history, scenario, is_heating)
    classes = ("additive", "multiplicative", "both", "neither")
    header = "  " + " " * 16 + "  ".join(f"{c:>14s}" for c in classes)
    print(header)
    for p in classes:
        row = "  " + f"{p:<16s}" + "  ".join(
            f"{cm[(p, t)]:>14d}" for t in classes
        )
        print(row)

    # Sanity assert only: the scenario produced probes.
    assert len(history) > 0, (
        f"Scenario {scenario.name} completed zero probes — the run "
        f"didn't exercise the classifier at all.  Check CUSUM "
        f"triggering / probe enable / disturbance amplitude."
    )


# ── 30-day multi-disturbance, post-convergence-only analysis ──────────


@dataclass(frozen=True)
class DisturbanceEvent:
    """A single known disturbance with its expected classification."""
    name: str
    factory: object  # callable: (start_minute) -> Disturbance
    start_minute: float
    duration_minutes: float
    expected_class: str  # 'additive', 'multiplicative', 'both'


def _day_min(day: int, hour: int) -> float:
    return day * 24 * 60 + hour * 60


# Five additive heat disturbances spaced through days 15-30.  All
# placed in late-afternoon when CUSUM is more sensitive.  Magnitudes
# vary (cooking small, oil_boiler medium, party large).
MULTI_DISTURBANCES = [
    DisturbanceEvent(
        "cooking_d16",  cooking,    _day_min(16, 18), 45.0,  "additive"
    ),
    DisturbanceEvent(
        "oil_boiler_d19", oil_boiler, _day_min(19, 19), 30.0,  "additive"
    ),
    DisturbanceEvent(
        "party_d22",    party,      _day_min(22, 18), 180.0, "additive"
    ),
    DisturbanceEvent(
        "cooking_d25",  cooking,    _day_min(25, 18), 45.0,  "additive"
    ),
    DisturbanceEvent(
        "oil_boiler_d28", oil_boiler, _day_min(28, 17), 30.0,  "additive"
    ),
]


def _run_multi_disturbance_30d() -> tuple[object, list, list, dict]:
    """30-day run with 5 staggered disturbances; probe enabled."""
    profile = PROFILES["standard_residential"]
    seed = profile.true_seed

    captured: dict = {
        "history": [],
        "greybox_k_c_trajectory": [],
        "final_greybox": None,
    }

    def _batch_cb(batch_num: int, pi) -> None:
        captured["history"] = list(pi._probe_history._history)
        gb = pi._last_greybox_result
        if gb is not None:
            captured["greybox_k_c_trajectory"].append(
                (batch_num, gb.k_c, gb.ua_c, gb.n_observations)
            )
            captured["final_greybox"] = {
                "k_c": gb.k_c, "ua_c": gb.ua_c, "alpha_c": gb.alpha_c,
                "n_observations": gb.n_observations,
                "n_hp_off": gb.n_hp_off,
            }

    thermal = [
        ev.factory(start_minute=ev.start_minute) for ev in MULTI_DISTURBANCES
    ]
    config = FullStackConfig(
        n_days=30,
        profile_name="standard_residential",
        outdoor_base_c=12.0,
        outdoor_diurnal_c=6.0,
        desired_c=20.5,
        noise_sigma=0.1,
        noise_seed=42,
        tick_minutes=3.0,
        pi_overrides={
            "pi_outdoor_seed_heat": seed * 1.0,
            "pi_outdoor_seed_cool": seed * 1.0,
            "pi_cusum_overtemp_arming_enabled": False,
            "pi_cusum_probe_enabled": True,
        },
        thermal_disturbances=thermal,
        relax_kappa_gate=True,
        batch_callback=_batch_cb,
    )

    from custom_components.tasmota_irhvac.pi.pi_controller import PIController
    from custom_components.tasmota_irhvac.pi.greybox_observer import _BOUNDS_BY_NAME

    orig_method = PIController._compute_probe_analysis
    probe_diag: list = []
    _RAIL_FRACTION = 0.01
    lo, hi = _BOUNDS_BY_NAME["k_c"]
    rail_tol = max((hi - lo) * _RAIL_FRACTION, 1e-9)

    def _wrapped(self, measurements, t_a_at_analyze):
        gb = self._last_greybox_result
        gb_k_c = gb.k_c if gb is not None else None
        result = orig_method(self, measurements, t_a_at_analyze)
        probe_diag.append({
            "timestamp_mono": self._monotonic(),
            "greybox_k_c": gb_k_c,
            "hp_excess": result.hp_excess if result else None,
            "hp_excess_significant": result.hp_excess_significant if result else None,
            "non_hp_excess_significant": (
                result.non_hp_excess_significant if result else None
            ),
            "room_temp_net_change": result.room_temp_net_change if result else None,
            "result_is_none": result is None,
        })
        return result

    PIController._compute_probe_analysis = _wrapped
    try:
        result = run_full_stack(config)
    finally:
        PIController._compute_probe_analysis = orig_method
    return result, captured["history"], probe_diag, captured


def _which_disturbance_active(
    timestamp_mono_s: float,
    transient_tail_min: float = 60.0,
) -> DisturbanceEvent | None:
    """Returns the DisturbanceEvent whose effective window covers this
    timestamp, or None if no disturbance is active."""
    minute = timestamp_mono_s / 60.0
    for ev in MULTI_DISTURBANCES:
        end_min = ev.start_minute + ev.duration_minutes + transient_tail_min
        if ev.start_minute <= minute < end_min:
            return ev
    return None


def test_classifier_accuracy_30d_multi_disturbance_post_convergence(capsys):
    """30-day, 5-disturbance scenario, analyzed only for day 15-30.

    Two metrics:

      1. **Per-disturbance recall**: for each of the 5 disturbances, did
         at least one probe fire in its effective window and produce a
         non-`neither` classification?

      2. **False-positive rate**: among probes that fired OUTSIDE any
         disturbance window in day 15-30, how many were misclassified?
    """
    result, history, probe_diag, captured = _run_multi_disturbance_30d()

    DAY15_MONO = 15 * 24 * 3600
    DAY30_MONO = 30 * 24 * 3600

    # Filter probe history to day 15-30.
    post_conv = [
        o for o in history
        if DAY15_MONO <= o.timestamp_mono < DAY30_MONO
    ]

    print()
    print("=" * 70)
    print(f"30-day multi-disturbance characterization "
          f"(analysis window: day 15-30)")
    print("=" * 70)

    final_gb = captured.get("final_greybox")
    if final_gb is not None:
        truth_k_c = 0.025
        err = (final_gb["k_c"] - truth_k_c) / truth_k_c * 100
        print(f"  final greybox k_c = {final_gb['k_c']:.5f} (truth {truth_k_c}, "
              f"error {err:+.1f}%)")

    print(f"  total probes (all 30d): {len(history)}")
    print(f"  probes in day 15-30:    {len(post_conv)}")

    # Per-disturbance recall.
    print()
    print("  Per-disturbance recall:")
    print(f"  {'event':<18s}  {'start (day)':>11s}  "
          f"{'duration':>10s}  {'probes_in_win':>14s}  {'predictions':<30s}  {'detected':>8s}")
    detected_count = 0
    for ev in MULTI_DISTURBANCES:
        in_win_probes = [
            o for o in post_conv
            if _which_disturbance_active(o.timestamp_mono) == ev
        ]
        is_heating = True
        preds = [_predicted_class(o, is_heating) for o in in_win_probes]
        detected = any(p != "neither" for p in preds)
        if detected:
            detected_count += 1
        pred_summary = ", ".join(preds) if preds else "(none)"
        day = ev.start_minute / 1440
        print(f"  {ev.name:<18s}  {day:>11.2f}  "
              f"{ev.duration_minutes:>9.0f}m  {len(in_win_probes):>14d}  "
              f"{pred_summary:<30s}  {'YES' if detected else 'no':>8s}")
    n_events = len(MULTI_DISTURBANCES)
    print(f"  → recall: {detected_count}/{n_events} = {detected_count/n_events:.0%}")

    # False-positive rate.
    print()
    print("  Chronic-FP rate (probes day 15-30 OUTSIDE any disturbance window):")
    chronic_fp_probes = [
        o for o in post_conv
        if _which_disturbance_active(o.timestamp_mono) is None
    ]
    fp_preds: dict[str, int] = {}
    for o in chronic_fp_probes:
        p = _predicted_class(o, True)
        fp_preds[p] = fp_preds.get(p, 0) + 1
    print(f"    {len(chronic_fp_probes)} chronic-FP probes; predictions: {fp_preds}")
    n_screened = fp_preds.get("neither", 0)
    n_misclassified = len(chronic_fp_probes) - n_screened
    if chronic_fp_probes:
        screening = n_screened / len(chronic_fp_probes)
        fp_rate = n_misclassified / len(chronic_fp_probes)
        print(f"    correctly screened (neither): {n_screened}/{len(chronic_fp_probes)} "
              f"= {screening:.0%}")
        print(f"    false-positive misclassifications: "
              f"{n_misclassified}/{len(chronic_fp_probes)} = {fp_rate:.0%}")

    # Per-probe diagnostic for post-conv probes.
    print()
    print("  Day 15-30 per-probe table:")
    print(f"      {'day':>6}  {'in window?':<18}  {'predicted':<14}  "
          f"{'hp_excess':>10}  {'net_change':>11}")
    for o in post_conv:
        day = o.timestamp_mono / 86400.0
        active = _which_disturbance_active(o.timestamp_mono)
        win_str = active.name if active else "—"
        pred = _predicted_class(o, True)
        hp_e_str = (
            f"{o.hp_excess:+.4f}" if o.hp_excess is not None else "—"
        )
        net_str = f"{o.room_temp_net_change:+.3f}"
        print(f"      {day:6.2f}  {win_str:<18}  {pred:<14}  "
              f"{hp_e_str:>10}  {net_str:>11}")

    assert len(post_conv) > 0, (
        "No probes fired in day 15-30 — scenario didn't exercise the "
        "post-convergence regime."
    )
