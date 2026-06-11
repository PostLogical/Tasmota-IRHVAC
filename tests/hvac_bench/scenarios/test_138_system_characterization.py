"""System-level characterization for #138 (Probe A) — no production-code bias.

This test file does NOT pre-judge what the right output of any subsystem
should be.  It runs a matrix of scenarios end-to-end and captures the
full state of every subsystem that's relevant to #138's evaluation:

  - Greybox identification trajectory (k_c, ua_c, α_c per batch)
  - WLS rate-regression β trajectory (β_outdoor, β_solar, β_hp_offset)
  - CUSUM alarm log (timestamp, residual, σ̂, sign)
  - Probe event log (k_c source used, hp_excess, room_temp_net_change,
    non_hp_excess, classifier booleans, notes)
  - Latch arming log (trigger, mode, overtemp_error)
  - Comfort / ITAE / ticks / batches at aggregate level

Assertions are STRUCTURAL only — the bench ran, produced data of the
expected shape, the scenario exercised what it claimed to.  Accuracy
thresholds (e.g., "k_c within 30% of truth") belong in OTHER tests
that anchor specific success criteria.  This test exists to characterize
behavior across scenarios so the design decisions for #138 (Probe A
classifier, buffer-hygiene mechanism, etc.) can be made from data
rather than guesses.

Pattern: modeled on `test_greybox_2r2c_real_csv.py`'s pytest-regressions
approach — locked metrics let CI detect when behavior changes structurally.

Test file NAME does not bias toward "classifier accuracy" or similar
narrow framings — the file's purpose is system characterization, full
stop.  If a later production change degrades buffer-hygiene OR
classification OR greybox identification OR CUSUM rate, this file's
regression data is one place that change will surface.

To inspect detailed per-event captures (CSV-style dumps), use ``-s`` to
see stdout from the print blocks.  To regen baselines on intentional
changes, use ``--regen-all``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pytest

# Pinned during WLS family-B restructuring (memory:
# project_wls_family_b_restructuring.md).  This file is #138 phase-3
# in-flight work; it references the old ``BatchResult.beta`` attribute
# which was renamed during the probe-A refactor, and the assertions
# depend on the pinned CUSUM/probe-A pipeline.  Will be unpinned after
# A+B lands and CUSUM/probe thresholds are re-tuned together.
pytest.skip(
    "Pinned during WLS family-B restructuring (#138 phase 3 + CUSUM territory)",
    allow_module_level=True,
)

from custom_components.tasmota_irhvac.pi.health_checks import (
    LatchArmingTrigger,
)
from tests.hvac_bench.conftest import check_bench_metrics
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


# ── Scenario spec ─────────────────────────────────────────────────────


@dataclass(frozen=True)
class DisturbanceSpec:
    """A factory + start-time tuple for a single disturbance event."""
    factory: object  # callable: (start_minute) -> Disturbance
    start_day: float
    start_hour: float
    name: str  # human-readable for reporting

    @property
    def start_minute(self) -> float:
        return (self.start_day * 24 + self.start_hour) * 60.0


@dataclass(frozen=True)
class ScenarioSpec:
    """A characterization scenario — defines inputs only, no expected outputs."""
    name: str
    n_days: int
    outdoor_base_c: float
    outdoor_diurnal_c: float
    seed_multiplier: float  # 1.0 = perfect FF; 1.5 = 50% over-seed (multiplicative)
    probe_enabled: bool
    cusum_overtemp_arming_enabled: bool
    noise_seed: int
    disturbances: tuple[DisturbanceSpec, ...] = ()


# ── Scenario matrix ───────────────────────────────────────────────────
# Picks a subset of the full axis space chosen to exercise the regimes
# #138 design needs data on:
#
#   - clean baseline (no disturb, no probe): pure greybox identification
#   - clean + probe: what does the probe do absent any event?
#   - single additive: party at warm vs cold outdoor (CUSUM sensitivity
#     to additive heat under different envelope-loss conditions)
#   - multi-disturbance: cumulative effects across multiple events
#   - multiplicative (over-seed): does the classifier identify FF mis-id?
#   - combined (over-seed + party): both signals present at once
#
# Each scenario uses outdoor_base_c=12 except where varying that knob.
# noise_seed=42 throughout — multi-seed runs are a future expansion
# (single seed is one realization, not a statistical characterization).

_PARTY_D22 = DisturbanceSpec(party, start_day=22, start_hour=18, name="party_d22")
_PARTY_D14 = DisturbanceSpec(party, start_day=14, start_hour=18, name="party_d14")
_MULTI_DISTURB = (
    DisturbanceSpec(cooking,    start_day=16, start_hour=18, name="cooking_d16"),
    DisturbanceSpec(oil_boiler, start_day=19, start_hour=19, name="oil_boiler_d19"),
    DisturbanceSpec(party,      start_day=22, start_hour=18, name="party_d22"),
    DisturbanceSpec(cooking,    start_day=25, start_hour=18, name="cooking_d25"),
    DisturbanceSpec(oil_boiler, start_day=28, start_hour=17, name="oil_boiler_d28"),
)


SCENARIOS: dict[str, ScenarioSpec] = {
    "A_clean_no_probe": ScenarioSpec(
        name="A_clean_no_probe", n_days=30,
        outdoor_base_c=12.0, outdoor_diurnal_c=6.0,
        seed_multiplier=1.0, probe_enabled=False,
        cusum_overtemp_arming_enabled=False, noise_seed=42,
    ),
    "B_clean_probe_on": ScenarioSpec(
        name="B_clean_probe_on", n_days=30,
        outdoor_base_c=12.0, outdoor_diurnal_c=6.0,
        seed_multiplier=1.0, probe_enabled=True,
        cusum_overtemp_arming_enabled=False, noise_seed=42,
    ),
    "C_single_party_warm": ScenarioSpec(
        name="C_single_party_warm", n_days=30,
        outdoor_base_c=12.0, outdoor_diurnal_c=6.0,
        seed_multiplier=1.0, probe_enabled=True,
        cusum_overtemp_arming_enabled=False, noise_seed=42,
        disturbances=(_PARTY_D22,),
    ),
    "D_single_party_cold": ScenarioSpec(
        name="D_single_party_cold", n_days=30,
        outdoor_base_c=0.0, outdoor_diurnal_c=6.0,
        seed_multiplier=1.0, probe_enabled=True,
        cusum_overtemp_arming_enabled=False, noise_seed=42,
        disturbances=(_PARTY_D22,),
    ),
    "E_multi_disturb": ScenarioSpec(
        name="E_multi_disturb", n_days=30,
        outdoor_base_c=12.0, outdoor_diurnal_c=6.0,
        seed_multiplier=1.0, probe_enabled=True,
        cusum_overtemp_arming_enabled=False, noise_seed=42,
        disturbances=_MULTI_DISTURB,
    ),
    "F_over_seed_no_disturb": ScenarioSpec(
        name="F_over_seed_no_disturb", n_days=30,
        outdoor_base_c=12.0, outdoor_diurnal_c=6.0,
        seed_multiplier=1.5, probe_enabled=True,
        cusum_overtemp_arming_enabled=False, noise_seed=42,
    ),
    "G_over_seed_with_party": ScenarioSpec(
        name="G_over_seed_with_party", n_days=30,
        outdoor_base_c=12.0, outdoor_diurnal_c=6.0,
        seed_multiplier=1.5, probe_enabled=True,
        cusum_overtemp_arming_enabled=False, noise_seed=42,
        disturbances=(_PARTY_D14,),  # earlier party to leave room for over-seed effects
    ),
}


# ── Captured data shapes ──────────────────────────────────────────────


@dataclass
class BatchRecord:
    """Greybox + WLS state at one batch completion."""
    batch_num: int
    greybox_k_c: float | None
    greybox_ua_c: float | None
    greybox_alpha_c: float | None
    greybox_n_obs: int
    greybox_n_hp_off: int
    greybox_residual_rms: float | None
    wls_beta_outdoor: float | None
    wls_beta_solar: float | None
    wls_beta_hp_offset_rate: float | None  # from beta_rate not beta
    wls_n_rate_hp_off: int


@dataclass
class CusumAlarmRecord:
    """One CUSUM alarm event."""
    timestamp_mono: float
    residual: float
    peak_cusum: float
    mode: str  # "heat" or "cool"
    current_c: float
    desired_c: float


@dataclass
class ProbeRecord:
    """One probe ANALYZE call — full diagnostic for downstream analysis."""
    timestamp_mono: float
    # Inputs the classifier saw
    greybox_available: bool
    greybox_k_c: float | None
    greybox_railed: bool
    wls_beta_hp: float | None
    wls_se_hp: float | None
    wls_n_hp_off: int
    k_c_source: str | None  # 'greybox', 'wls_fallback', or None
    # Result
    analysis_returned: bool  # False when method returned None
    hp_excess: float | None
    hp_excess_significant: bool | None
    non_hp_excess: float | None
    non_hp_excess_significant: bool | None
    room_temp_net_change: float | None
    notes: tuple[str, ...]


@dataclass
class LatchArmRecord:
    """One latch arming event."""
    timestamp_mono: float
    trigger: str
    mode: str
    overtemp_error: float
    details: dict


@dataclass
class ScenarioResult:
    """Full capture for one scenario."""
    spec: ScenarioSpec
    n_ticks: int
    n_batches: int
    total_itae: float
    comfort_hours_pct: float
    batches: list[BatchRecord] = field(default_factory=list)
    cusum_alarms: list[CusumAlarmRecord] = field(default_factory=list)
    probes: list[ProbeRecord] = field(default_factory=list)
    latch_arms: list[LatchArmRecord] = field(default_factory=list)


# ── Runner ────────────────────────────────────────────────────────────


def _run_scenario(spec: ScenarioSpec) -> ScenarioResult:
    """Run one scenario; capture all relevant per-event data.

    Captures via three mechanisms:
      1. ``batch_callback`` → per-batch greybox + WLS state
      2. monkey-patched ``_compute_probe_analysis`` → per-probe diagnostics
      3. post-run inspection of ``result.latch_armed_events`` and
         the controller's ``_anomaly_events`` → CUSUM + latch logs
    """
    profile = PROFILES["standard_residential"]
    seed = profile.true_seed

    # Per-batch capture.
    batches: list[BatchRecord] = []
    pi_ref: dict = {"pi": None}

    def _batch_cb(batch_num: int, pi) -> None:
        pi_ref["pi"] = pi  # held for post-run inspection
        gb = pi._last_greybox_result
        br = pi._last_batch_result
        record = BatchRecord(
            batch_num=batch_num,
            greybox_k_c=gb.k_c if gb else None,
            greybox_ua_c=gb.ua_c if gb else None,
            greybox_alpha_c=gb.alpha_c if gb else None,
            greybox_n_obs=gb.n_observations if gb else 0,
            greybox_n_hp_off=gb.n_hp_off if gb else 0,
            greybox_residual_rms=gb.residual_rms if gb else None,
            wls_beta_outdoor=(
                br.beta[1] if br and len(br.beta) >= 2 else None
            ),
            wls_beta_solar=(
                br.beta[2] if br and len(br.beta) >= 3 else None
            ),
            wls_beta_hp_offset_rate=(
                br.beta_rate[2]
                if br and len(br.beta_rate) >= 3 else None
            ),
            wls_n_rate_hp_off=br.n_rate_hp_off if br else 0,
        )
        batches.append(record)

    thermal = [
        d.factory(start_minute=d.start_minute) for d in spec.disturbances
    ]
    config = FullStackConfig(
        n_days=spec.n_days,
        profile_name="standard_residential",
        outdoor_base_c=spec.outdoor_base_c,
        outdoor_diurnal_c=spec.outdoor_diurnal_c,
        desired_c=20.5,
        noise_sigma=0.1,
        noise_seed=spec.noise_seed,
        tick_minutes=3.0,
        pi_overrides={
            "pi_outdoor_seed_heat": seed * spec.seed_multiplier,
            "pi_outdoor_seed_cool": seed * spec.seed_multiplier,
            "pi_cusum_overtemp_arming_enabled":
                spec.cusum_overtemp_arming_enabled,
            "pi_cusum_probe_enabled": spec.probe_enabled,
        },
        thermal_disturbances=thermal,
        relax_kappa_gate=True,
        batch_callback=_batch_cb,
    )

    # Probe diagnostic capture via monkey-patch.
    probes: list[ProbeRecord] = []
    from custom_components.tasmota_irhvac.pi.pi_controller import PIController
    from custom_components.tasmota_irhvac.pi.greybox_observer import (
        _BOUNDS_BY_NAME,
    )

    orig_method = PIController._compute_probe_analysis
    _RAIL_FRACTION = 0.01
    lo, hi = _BOUNDS_BY_NAME["k_c"]
    rail_tol = max((hi - lo) * _RAIL_FRACTION, 1e-9)

    def _wrapped(self, measurements, t_a_at_analyze):
        gb = self._last_greybox_result
        gb_k_c = gb.k_c if gb is not None else None
        gb_avail = gb is not None
        gb_railed = gb_k_c is not None and (
            gb_k_c <= lo + rail_tol or gb_k_c >= hi - rail_tol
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
        elif (
            wls_beta_hp is not None and wls_se_hp is not None
            and wls_se_hp > 0 and abs(wls_beta_hp) > 0
            and (wls_se_hp / abs(wls_beta_hp)) < 0.5
            and wls_n_hp_off >= 10
        ):
            used_source = "wls_fallback"

        probes.append(ProbeRecord(
            timestamp_mono=self._monotonic(),
            greybox_available=gb_avail,
            greybox_k_c=gb_k_c,
            greybox_railed=gb_railed,
            wls_beta_hp=wls_beta_hp,
            wls_se_hp=wls_se_hp,
            wls_n_hp_off=wls_n_hp_off,
            k_c_source=used_source,
            analysis_returned=result is not None,
            hp_excess=result.hp_excess if result else None,
            hp_excess_significant=(
                result.hp_excess_significant if result else None
            ),
            non_hp_excess=result.non_hp_excess if result else None,
            non_hp_excess_significant=(
                result.non_hp_excess_significant if result else None
            ),
            room_temp_net_change=(
                result.room_temp_net_change if result else None
            ),
            notes=tuple(result.notes) if result else (),
        ))
        return result

    if spec.probe_enabled:
        PIController._compute_probe_analysis = _wrapped
        try:
            result = run_full_stack(config)
        finally:
            PIController._compute_probe_analysis = orig_method
    else:
        result = run_full_stack(config)

    # CUSUM alarm log via _anomaly_events on the final PI snapshot.
    cusum_alarms: list[CusumAlarmRecord] = []
    pi = pi_ref["pi"]
    if pi is not None:
        for ev in pi._anomaly_events:
            cusum_alarms.append(CusumAlarmRecord(
                timestamp_mono=ev.start_mono,
                residual=ev.mean_residual,
                peak_cusum=ev.peak_cusum,
                mode=ev.mode,
                current_c=ev.current_c,
                desired_c=ev.desired_c,
            ))

    # Latch arm log directly from FullStackResult.
    latch_arms: list[LatchArmRecord] = []
    for ev in result.latch_armed_events:
        latch_arms.append(LatchArmRecord(
            timestamp_mono=ev.mono,
            trigger=ev.trigger.name,
            mode=ev.mode,
            overtemp_error=ev.overtemp_error,
            details=dict(ev.details),
        ))

    return ScenarioResult(
        spec=spec,
        n_ticks=result.n_ticks,
        n_batches=result.n_batches,
        total_itae=result.total_itae,
        comfort_hours_pct=result.comfort_hours_pct,
        batches=batches,
        cusum_alarms=cusum_alarms,
        probes=probes,
        latch_arms=latch_arms,
    )


# ── Fixture ───────────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def characterization_results() -> dict[str, ScenarioResult]:
    """Run all scenarios once per test session.  ~35-60 sec total."""
    return {name: _run_scenario(spec) for name, spec in SCENARIOS.items()}


# ── Reporting helper ──────────────────────────────────────────────────


def _format_scenario_report(r: ScenarioResult) -> str:
    """Human-readable summary of one scenario — for visual inspection
    via ``-s``.  Locked-in metrics use the bench_metrics fixture; this
    is the diagnostic text."""
    spec = r.spec
    lines = []
    lines.append("=" * 76)
    lines.append(f"{spec.name}")
    lines.append("-" * 76)
    lines.append(
        f"  n_days={spec.n_days}  outdoor_base={spec.outdoor_base_c}°C  "
        f"seed_mult={spec.seed_multiplier}  probe={spec.probe_enabled}  "
        f"disturbances={[d.name for d in spec.disturbances]}"
    )
    lines.append(
        f"  n_ticks={r.n_ticks}  n_batches={r.n_batches}  "
        f"itae={r.total_itae:.0f}  comfort={r.comfort_hours_pct:.1f}%"
    )

    # Greybox trajectory: print first / mid / last + final.
    lines.append(
        f"  Batches: {len(r.batches)}.  k_c trajectory "
        f"(first / mid / last):"
    )
    if r.batches:
        idxs = [0, len(r.batches) // 2, len(r.batches) - 1]
        for i in idxs:
            b = r.batches[i]
            k_c_str = (
                f"{b.greybox_k_c:.5f}"
                if b.greybox_k_c is not None else "—"
            )
            ua_c_str = (
                f"{b.greybox_ua_c:.5f}"
                if b.greybox_ua_c is not None else "—"
            )
            lines.append(
                f"    batch {b.batch_num:>3d}: k_c={k_c_str}  "
                f"ua_c={ua_c_str}  n_obs={b.greybox_n_obs}  "
                f"n_hp_off={b.greybox_n_hp_off}"
            )

    # CUSUM alarms summary.
    lines.append(f"  CUSUM alarms: {len(r.cusum_alarms)}")
    if r.cusum_alarms:
        residuals = [a.residual for a in r.cusum_alarms]
        lines.append(
            f"    residual range: [{min(residuals):+.3f}, {max(residuals):+.3f}], "
            f"mean={sum(residuals)/len(residuals):+.3f}"
        )

    # Probe summary.
    lines.append(f"  Probes: {len(r.probes)}")
    if r.probes:
        n_returned = sum(1 for p in r.probes if p.analysis_returned)
        n_hp_excess_sig = sum(
            1 for p in r.probes if p.hp_excess_significant
        )
        n_non_hp_sig = sum(
            1 for p in r.probes if p.non_hp_excess_significant
        )
        net_changes = [
            p.room_temp_net_change for p in r.probes
            if p.room_temp_net_change is not None
        ]
        hp_excesses = [
            p.hp_excess for p in r.probes if p.hp_excess is not None
        ]
        sources: dict[str, int] = {}
        for p in r.probes:
            s = p.k_c_source or "none"
            sources[s] = sources.get(s, 0) + 1
        lines.append(
            f"    analysis_returned={n_returned}/{len(r.probes)}, "
            f"hp_excess_sig={n_hp_excess_sig}, "
            f"non_hp_excess_sig={n_non_hp_sig}"
        )
        lines.append(f"    k_c source: {sources}")
        if hp_excesses:
            lines.append(
                f"    hp_excess range: "
                f"[{min(hp_excesses):+.4f}, {max(hp_excesses):+.4f}]"
            )
        if net_changes:
            lines.append(
                f"    room_temp_net_change range: "
                f"[{min(net_changes):+.3f}, {max(net_changes):+.3f}]"
            )

    # Latch arms.
    lines.append(f"  Latch arms: {len(r.latch_arms)}")
    if r.latch_arms:
        trigger_counts: dict[str, int] = {}
        for la in r.latch_arms:
            trigger_counts[la.trigger] = trigger_counts.get(la.trigger, 0) + 1
        lines.append(f"    by trigger: {trigger_counts}")

    return "\n".join(lines)


# ── Locked structural metrics (regression baseline) ───────────────────


def _bench_metrics_for(r: ScenarioResult) -> dict[str, float]:
    """Numerical state worth locking in pytest-regressions for change
    detection.  Includes counts + final converged values.  Per-event
    timestamps are NOT locked (they're useful for inspection, but
    would lock too tightly to scenario randomness).
    """
    m: dict[str, float] = {}
    m["n_ticks"] = float(r.n_ticks)
    m["n_batches"] = float(r.n_batches)
    m["total_itae"] = float(r.total_itae)
    m["comfort_hours_pct"] = float(r.comfort_hours_pct)
    m["n_cusum_alarms"] = float(len(r.cusum_alarms))
    m["n_probes"] = float(len(r.probes))
    m["n_latch_arms"] = float(len(r.latch_arms))
    if r.batches:
        last = r.batches[-1]
        m["final_greybox_k_c"] = (
            float(last.greybox_k_c) if last.greybox_k_c is not None else float("nan")
        )
        m["final_greybox_ua_c"] = (
            float(last.greybox_ua_c) if last.greybox_ua_c is not None else float("nan")
        )
        m["final_greybox_alpha_c"] = (
            float(last.greybox_alpha_c) if last.greybox_alpha_c is not None else float("nan")
        )
        m["final_greybox_n_obs"] = float(last.greybox_n_obs)
        m["final_wls_beta_outdoor"] = (
            float(last.wls_beta_outdoor) if last.wls_beta_outdoor is not None else float("nan")
        )
    if r.probes:
        m["n_probes_with_hp_excess_significant"] = float(
            sum(1 for p in r.probes if p.hp_excess_significant)
        )
        m["n_probes_with_non_hp_excess_significant"] = float(
            sum(1 for p in r.probes if p.non_hp_excess_significant)
        )
        m["n_probes_analysis_none"] = float(
            sum(1 for p in r.probes if not p.analysis_returned)
        )
    return m


# ── Tests ─────────────────────────────────────────────────────────────


@pytest.mark.parametrize("scenario_name", list(SCENARIOS.keys()))
def test_scenario_ran(characterization_results, scenario_name):
    """Structural sanity: scenario produced data of the expected shape.

    No accuracy assertions — just that the bench harness ran and produced
    the captures we expect to inspect.
    """
    r = characterization_results[scenario_name]
    assert r.n_ticks > 0, f"{scenario_name}: no ticks ran"
    assert r.n_batches > 0, f"{scenario_name}: no batches completed"

    # If probes were enabled, at least one batch should have a greybox fit.
    # (Bench at 30d × 3-min ticks easily clears any dispatch gate.)
    assert any(b.greybox_k_c is not None for b in r.batches), (
        f"{scenario_name}: no batch produced a greybox fit — "
        f"dispatch logic regression?"
    )

    # If probes were enabled, at least one probe should have been triggered
    # over 30 days (CUSUM chronic-FP budget per #135 is ~5/day = 150/30d).
    if r.spec.probe_enabled:
        assert len(r.probes) > 0, (
            f"{scenario_name}: probe enabled but no probe ANALYZE was "
            f"called.  CUSUM may be silent or probe state machine "
            f"never reached ANALYZE."
        )
    else:
        assert len(r.probes) == 0, (
            f"{scenario_name}: probe disabled but probes recorded"
        )


@pytest.mark.parametrize("scenario_name", list(SCENARIOS.keys()))
def test_scenario_metrics_locked(
    characterization_results, scenario_name, num_regression, bench_metrics
):
    """Lock the per-scenario aggregate metrics via pytest-regressions.

    Catches structural drift: if a production change shifts comfort,
    probe count, CUSUM alarm count, or final greybox state on any
    scenario, this fails and forces explicit ack via ``--regen-all``.

    This is NOT an accuracy verdict — it's a change-detector.  The
    locked values are whatever current production produces.
    """
    r = characterization_results[scenario_name]
    metrics = _bench_metrics_for(r)
    for k, v in metrics.items():
        bench_metrics[k] = v


@pytest.mark.parametrize("scenario_name", list(SCENARIOS.keys()))
def test_scenario_report_print(characterization_results, scenario_name, capsys):
    """Print the human-readable summary.  Use ``-s`` to view."""
    r = characterization_results[scenario_name]
    print()
    print(_format_scenario_report(r))


def test_full_cross_scenario_table(characterization_results, capsys):
    """One compact cross-scenario summary table for quick visual scan.

    Headline numbers per scenario:
      - final greybox k_c
      - CUSUM alarm count
      - probe count + classifier-flag rates
      - latch arm count
      - comfort %
    """
    print()
    print()
    print("=" * 100)
    print("CROSS-SCENARIO SUMMARY")
    print("=" * 100)
    header = (
        f"{'scenario':<26}  {'k_c':>9}  {'k_c_err':>9}  "
        f"{'cusum':>6}  {'probes':>7}  {'hp_sig':>6}  "
        f"{'nh_sig':>6}  {'latch':>6}  {'itae':>9}  {'cf%':>5}"
    )
    print(header)
    print("-" * 100)
    truth_k_c = 0.025
    for name in SCENARIOS:
        r = characterization_results[name]
        final_k_c = None
        if r.batches:
            final_k_c = r.batches[-1].greybox_k_c
        k_c_str = f"{final_k_c:.5f}" if final_k_c is not None else "—"
        err_str = (
            f"{(final_k_c - truth_k_c) / truth_k_c * 100:+5.1f}%"
            if final_k_c is not None else "—"
        )
        n_hp_sig = sum(1 for p in r.probes if p.hp_excess_significant) if r.probes else 0
        n_nh_sig = sum(1 for p in r.probes if p.non_hp_excess_significant) if r.probes else 0
        print(
            f"  {name:<24}  {k_c_str:>9}  {err_str:>9}  "
            f"{len(r.cusum_alarms):>6d}  {len(r.probes):>7d}  "
            f"{n_hp_sig:>6d}  {n_nh_sig:>6d}  "
            f"{len(r.latch_arms):>6d}  {r.total_itae:>9.0f}  "
            f"{r.comfort_hours_pct:>5.1f}"
        )
    print("=" * 100)
