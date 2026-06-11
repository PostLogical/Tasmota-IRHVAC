"""30-day detection-quality bench for #138 Phase 1 + Phase 2.

Injects 6 heat-injection disturbances (mix of party / cooking /
oil_boiler) spread across 30 days, then reports:

  - Per-disturbance detection: did at least one CUSUM_ANOMALY latch
    arm fire inside the disturbance window (or its 4h recovery tail)?
  - False positives: latch arms that fired OUTSIDE any disturbance
    window.

Scope: heat mode only.  Cold-leak disturbances (door open in winter)
fire S+ residuals, which the sign filter rejects by design — they're
covered separately at L2 (test_overtemp_cusum_arming).

The test asserts minimal sanity only (run completed, ≥1 disturbance
detected).  The diagnostic report goes to stdout — view with::

    pytest tests/hvac_bench/scenarios/test_detection_quality.py -s

Or read the assertion-error message on the final cross-cutting assert,
which dumps the full report when run without ``-s``.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass, field

from custom_components.tasmota_irhvac.pi.cusum_probe import CusumTriggeredProbe
from custom_components.tasmota_irhvac.pi.health_checks import (
    LatchArmingTrigger,
)
from tests.hvac_bench.full_stack_runner import (
    FullStackConfig,
    run_full_stack,
)
from tests.hvac_bench.house_profiles import PROFILES
from tests.hvac_bench.disturbances import cooking, oil_boiler, party


# ── Disturbance schedule ──────────────────────────────────────────────


@dataclass(frozen=True)
class _DisturbanceSpec:
    """Bench injection + scoring window for one disturbance."""
    name: str
    factory: object  # callable(start_minute) -> Disturbance
    start_day: int
    start_hour: int
    duration_minutes: float  # for window scoring
    recovery_tail_h: float = 4.0  # post-event window for late detection

    @property
    def start_minute(self) -> float:
        return (self.start_day * 24 + self.start_hour) * 60.0

    @property
    def window_start_s(self) -> float:
        return (self.start_minute - 1) * 60.0  # 1-min margin pre

    @property
    def window_end_s(self) -> float:
        end_minute = self.start_minute + self.duration_minutes
        return (end_minute * 60.0) + self.recovery_tail_h * 3600.0


SCHEDULE: tuple[_DisturbanceSpec, ...] = (
    _DisturbanceSpec("cooking_d4",    cooking,    start_day=4,  start_hour=18, duration_minutes=45.0),
    _DisturbanceSpec("party_d8",      party,      start_day=8,  start_hour=19, duration_minutes=180.0),
    _DisturbanceSpec("oil_boiler_d13", oil_boiler, start_day=13, start_hour=18, duration_minutes=30.0),
    _DisturbanceSpec("cooking_d17",   cooking,    start_day=17, start_hour=18, duration_minutes=45.0),
    _DisturbanceSpec("party_d22",     party,      start_day=22, start_hour=19, duration_minutes=180.0),
    _DisturbanceSpec("oil_boiler_d27", oil_boiler, start_day=27, start_hour=18, duration_minutes=30.0),
)

N_DAYS = 30


# ── Captured results ─────────────────────────────────────────────────


@dataclass
class _DetectionScoring:
    """Aggregate metrics across THREE layers.

    Layer 1 — **CUSUM detections** (``pi._anomaly_events``): every time
        the detector statistic alarmed.  Each one that hits IDLE probe
        state forces HP off for ~8 min via the probe protocol.

    Layer 2 — **Probes run** (``pi._cusum_probe.probes_completed``):
        subset of Layer-1 that actually triggered a probe (others were
        throttled by COOLDOWN / abort guards).  Each represents one
        ~8-min HP-off comfort event.

    Layer 3 — **Latch arms** (``result.latch_armed_events`` filtered to
        CUSUM_ANOMALY): subset of Layer-2 where the router decided to
        arm the over-temp latch.  Subdivided into legacy-source (Path A
        direct arming, ``details["source"] != "probe_a"``) and probe-
        source (Path B, ``details["source"] == "probe_a"``).
    """
    # ── Layer 1: CUSUM detections ──
    cusum_in_window: dict[str, int] = field(default_factory=dict)
    cusum_fp: int = 0
    total_cusum_detections: int = 0

    # ── Layer 2: probes that ran ──
    probes_completed: int = 0
    probes_in_window: int = 0
    probes_fp: int = 0  # ran outside any window — comfort cost without justification

    # ── Layer 3: latch arms ──
    legacy_in_window: dict[str, int] = field(default_factory=dict)
    probe_in_window: dict[str, int] = field(default_factory=dict)
    legacy_fp: int = 0
    probe_fp: int = 0
    total_arms: int = 0

    @property
    def n_events_with_cusum_detection(self) -> int:
        return sum(1 for v in self.cusum_in_window.values() if v > 0)

    @property
    def n_events_with_arm(self) -> int:
        return sum(
            1 for name in self.legacy_in_window
            if self.legacy_in_window[name] + self.probe_in_window[name] > 0
        )


def _arm_source(arm) -> str:
    """Classify a LatchArmedEvent by its details payload.

    Returns ``"probe"`` if ``details["source"] == "probe_a"``, else
    ``"legacy"``.  Both paths arrive with trigger=CUSUM_ANOMALY.
    """
    if arm.details.get("source") == "probe_a":
        return "probe"
    return "legacy"


def _in_window(spec: _DisturbanceSpec, t_s: float) -> bool:
    return spec.window_start_s <= t_s <= spec.window_end_s


def _score_detection(
    cusum_events: list,
    arms: list,
    probes_completed: int,
    probe_complete_timestamps: list[float],
    schedule: tuple[_DisturbanceSpec, ...],
) -> _DetectionScoring:
    """Bucket detections + probes + arms by window."""
    out = _DetectionScoring(
        total_cusum_detections=len(cusum_events),
        total_arms=len(arms),
        probes_completed=probes_completed,
    )
    for spec in schedule:
        out.cusum_in_window[spec.name] = 0
        out.legacy_in_window[spec.name] = 0
        out.probe_in_window[spec.name] = 0

    # Layer 1: CUSUM detections
    for ev in cusum_events:
        bucketed = False
        for spec in schedule:
            if _in_window(spec, ev.start_mono):
                out.cusum_in_window[spec.name] += 1
                bucketed = True
                break
        if not bucketed:
            out.cusum_fp += 1

    # Layer 2: probe completions
    for t_s in probe_complete_timestamps:
        bucketed = False
        for spec in schedule:
            if _in_window(spec, t_s):
                out.probes_in_window += 1
                bucketed = True
                break
        if not bucketed:
            out.probes_fp += 1

    # Layer 3: latch arms (Layer 2 is just the counter)
    for arm in arms:
        source = _arm_source(arm)
        bucketed = False
        for spec in schedule:
            if _in_window(spec, arm.mono):
                if source == "probe":
                    out.probe_in_window[spec.name] += 1
                else:
                    out.legacy_in_window[spec.name] += 1
                bucketed = True
                break
        if not bucketed:
            if source == "probe":
                out.probe_fp += 1
            else:
                out.legacy_fp += 1
    return out


# ── Report formatting ────────────────────────────────────────────────


def _summarize(label: str, values: list[float]) -> str:
    """One-line stat summary: mean / median / std / min / p25 / p75 / max."""
    if not values:
        return f"    {label:<20}  (no values)"
    vs = sorted(values)
    n = len(vs)
    mean = statistics.mean(vs)
    med = statistics.median(vs)
    std = statistics.stdev(vs) if n > 1 else 0.0
    p25 = vs[n * 25 // 100]
    p75 = vs[min(n - 1, n * 75 // 100)]
    return (
        f"    {label:<20}  n={n:>3d}  mean={mean:+.3f}  std={std:.3f}  "
        f"min={vs[0]:+.3f}  p25={p25:+.3f}  med={med:+.3f}  "
        f"p75={p75:+.3f}  max={vs[-1]:+.3f}"
    )


def _hour_of_day(mono_s: float) -> int:
    """Bench mono is seconds-since-epoch; convert to wall-clock hour."""
    return int((mono_s / 3600.0) % 24)


def _nearest_history_tick(mono_s: float, history: list[dict], tick_minutes: float) -> dict | None:
    """Find the history record whose minute is closest to the given mono.

    bench uses ``minute = tick * tick_minutes``; mono is seconds.
    """
    target_minute = mono_s / 60.0
    target_tick = int(round(target_minute / tick_minutes))
    if 0 <= target_tick < len(history):
        return history[target_tick]
    return None


def _format_fp_attribution(
    cusum_events: list,
    history: list[dict],
    schedule: tuple[_DisturbanceSpec, ...],
    tick_minutes: float,
    sample_n: int = 20,
) -> str:
    """Walk a sample of FPs and dump per-FP context for attribution."""
    fps = [
        ev for ev in cusum_events
        if not any(_in_window(spec, ev.start_mono) for spec in schedule)
    ]
    lines = []
    lines.append("")
    lines.append("=" * 100)
    lines.append(f"FP ATTRIBUTION — sample of {min(sample_n, len(fps))} FPs of {len(fps)} total")
    lines.append("=" * 100)
    lines.append("")
    lines.append("  Headline distributions:")

    # Hour-of-day clustering
    hours = [_hour_of_day(ev.start_mono) for ev in fps]
    if hours:
        hour_buckets = {h: 0 for h in range(24)}
        for h in hours:
            hour_buckets[h] += 1
        peak_hours = sorted(hour_buckets.items(), key=lambda kv: -kv[1])[:5]
        lines.append(f"    Hour-of-day (top 5 buckets): {peak_hours}")

    # Outdoor temp at FP
    outdoors = []
    for ev in fps:
        h = _nearest_history_tick(ev.start_mono, history, tick_minutes)
        if h is not None:
            outdoors.append(h["outdoor"])
    if outdoors:
        outdoors_sorted = sorted(outdoors)
        n = len(outdoors_sorted)
        lines.append(
            f"    Outdoor temp at FP:  min={outdoors_sorted[0]:.1f}  "
            f"p25={outdoors_sorted[n*25//100]:.1f}  "
            f"med={outdoors_sorted[n//2]:.1f}  "
            f"p75={outdoors_sorted[min(n-1, n*75//100)]:.1f}  "
            f"max={outdoors_sorted[-1]:.1f}"
        )

    lines.append("")
    lines.append("  Per-FP context (sample):")
    lines.append(
        "    "
        f"{'hour':>5}  {'outdoor':>8}  {'room':>7}  {'setpt':>6}  "
        f"{'error':>7}  {'ff_off':>7}  {'integral':>9}  "
        f"{'overtemp':>9}  {'resid':>7}  {'peak':>6}"
    )
    lines.append("    " + "-" * 90)
    # Pick first sample_n FPs spread evenly across the timeline
    if len(fps) > sample_n:
        step = len(fps) // sample_n
        sample = [fps[i * step] for i in range(sample_n)]
    else:
        sample = fps

    for ev in sample:
        h = _nearest_history_tick(ev.start_mono, history, tick_minutes)
        if h is None:
            continue
        hour = _hour_of_day(ev.start_mono)
        room = h.get("room_temp", float("nan"))
        sensor = h.get("sensor_reading", float("nan"))
        setpt = int(h.get("hp_setpoint", 0))
        error = h.get("error", float("nan"))
        ff_off = h.get("ff_offset", float("nan"))
        integral = h.get("integral", float("nan"))
        outdoor = h.get("outdoor", float("nan"))
        overtemp = sensor - 20.5  # desired_c hard-coded in this test
        lines.append(
            f"    {hour:>5d}  "
            f"{outdoor:>+8.2f}  {sensor:>7.2f}  {setpt:>6d}  "
            f"{error:>+7.2f}  {ff_off:>+7.2f}  {integral:>+9.3f}  "
            f"{overtemp:>+9.3f}  {ev.mean_residual:>+7.2f}  "
            f"{ev.peak_cusum:>6.1f}"
        )
    lines.append("")
    lines.append("  Legend:")
    lines.append("    hour     — wall-clock hour the FP fired (0-23)")
    lines.append("    outdoor  — outdoor temp at fire time (°C)")
    lines.append("    room     — sensor reading at fire time (°C)")
    lines.append("    setpt    — HP setpoint at fire time (°C)")
    lines.append("    error    — desired − sensor (°C; + = room cold)")
    lines.append("    ff_off   — feedforward prediction (°C, signed)")
    lines.append("    integral — PI integrator state")
    lines.append("    overtemp — sensor − 20.5°C (the gate variable; > 0 → probe could fire)")
    lines.append("    resid    — mean_residual at fire (= measured−predicted hp setpoint)")
    lines.append("    peak     — peak_cusum at fire (the test statistic)")
    lines.append("=" * 100)
    return "\n".join(lines)


def _format_cusum_compare(
    cusum_events: list,
    schedule: tuple[_DisturbanceSpec, ...],
) -> str:
    """Side-by-side stat summary of CUSUM event payloads for TPs vs FPs."""
    tp_residuals, tp_peaks, tp_overtemp = [], [], []
    fp_residuals, fp_peaks, fp_overtemp = [], [], []
    for ev in cusum_events:
        # Heat mode in this bench; overtemp = current_c - desired_c.
        overtemp = ev.current_c - ev.desired_c
        in_window = any(_in_window(spec, ev.start_mono) for spec in schedule)
        if in_window:
            tp_residuals.append(ev.mean_residual)
            tp_peaks.append(ev.peak_cusum)
            tp_overtemp.append(overtemp)
        else:
            fp_residuals.append(ev.mean_residual)
            fp_peaks.append(ev.peak_cusum)
            fp_overtemp.append(overtemp)

    lines = []
    lines.append("")
    lines.append("=" * 78)
    lines.append("CUSUM PAYLOAD: TP vs FP at the DETECTION layer")
    lines.append("=" * 78)
    lines.append("")
    lines.append("  TRUE POSITIVES (CUSUM fired inside a disturbance window):")
    lines.append(_summarize("mean_residual (°C)", tp_residuals))
    lines.append(_summarize("peak_cusum",         tp_peaks))
    lines.append(_summarize("overtemp_error (°C)", tp_overtemp))
    lines.append("")
    lines.append("  FALSE POSITIVES (CUSUM fired with no disturbance present):")
    lines.append(_summarize("mean_residual (°C)", fp_residuals))
    lines.append(_summarize("peak_cusum",         fp_peaks))
    lines.append(_summarize("overtemp_error (°C)", fp_overtemp))
    lines.append("")
    lines.append("  All raw TP values (n=" + str(len(tp_residuals)) + "):")
    lines.append("    mean_residual:  " + ", ".join(f"{v:+.2f}" for v in sorted(tp_residuals)))
    lines.append("    peak_cusum:     " + ", ".join(f"{v:.1f}" for v in sorted(tp_peaks)))
    lines.append("    overtemp_error: " + ", ".join(f"{v:+.2f}" for v in sorted(tp_overtemp)))
    lines.append("=" * 78)
    return "\n".join(lines)


def _format_report(s: _DetectionScoring, schedule, n_days: int) -> str:
    lines = []
    cusum_tp = sum(s.cusum_in_window.values())
    legacy_tp = sum(s.legacy_in_window.values())
    probe_tp = sum(s.probe_in_window.values())
    lines.append("=" * 78)
    lines.append(
        f"DETECTION-QUALITY REPORT — {n_days}d, {len(schedule)} injected, "
        f"perfect FF, probe ON"
    )
    lines.append("=" * 78)
    lines.append("")
    lines.append("  Layer 1 — CUSUM DETECTOR (raw alarm stream):")
    lines.append(f"    Total detections:          {s.total_cusum_detections}")
    lines.append(f"    In-window (TPs):           {cusum_tp}")
    lines.append(f"    Out-of-window (FPs):       {s.cusum_fp}  "
                 f"({s.cusum_fp/n_days:.2f}/day)")
    lines.append(
        f"    Disturbance windows hit:   "
        f"{s.n_events_with_cusum_detection} / {len(schedule)}"
    )
    lines.append("")
    lines.append("  Layer 2 — PROBES RUN (each = ~8 min HP-off comfort cost):")
    lines.append(f"    Probes completed:          {s.probes_completed}")
    lines.append(f"    In-window (TPs):           {s.probes_in_window}")
    lines.append(
        f"    Out-of-window (FPs):       {s.probes_fp}  "
        f"({s.probes_fp/n_days:.2f}/day = {s.probes_fp*8/60:.1f}h of "
        f"unjustified HP-off over {n_days}d)"
    )
    lines.append(
        f"    Throttled CUSUM fires:     "
        f"{s.total_cusum_detections - s.probes_completed} "
        f"(dropped during cooldown / mid-probe / abort)"
    )
    lines.append("")
    lines.append("  Layer 3 — LATCH ARMS (over-temp regime entry):")
    lines.append(f"    Total arms:                {s.total_arms}")
    lines.append("    Source split (legacy | probe):")
    lines.append(f"      In-window arms (TPs):    {legacy_tp:>5d}  |  {probe_tp:>5d}")
    lines.append(f"      Out-of-window (FPs):     {s.legacy_fp:>5d}  |  {s.probe_fp:>5d}")
    lines.append(f"      FP rate per day:         "
                 f"{s.legacy_fp/n_days:>5.2f}  |  {s.probe_fp/n_days:>5.2f}")
    lines.append(
        f"    Disturbance windows armed: "
        f"{s.n_events_with_arm} / {len(schedule)}"
    )
    lines.append("")
    lines.append("  Per-disturbance arm counts (legacy | probe):")
    for spec in schedule:
        cusum_n = s.cusum_in_window[spec.name]
        leg = s.legacy_in_window[spec.name]
        prb = s.probe_in_window[spec.name]
        marker = "✓" if cusum_n > 0 else "✗"
        lines.append(
            f"    {marker} {spec.name:<20}  cusum_n={cusum_n:>2d}  "
            f"arms: {leg:>2d} | {prb:>2d}"
        )
    lines.append("")
    lines.append("  Notes:")
    lines.append("    - 'FP' at each layer = event outside ANY disturbance window")
    lines.append("    - Window = [start - 1min, start + duration + 4h recovery]")
    lines.append("    - Probe FP at Layer 2 forces HP off ~8 min even when Layer 3 doesn't arm")
    lines.append("=" * 78)
    return "\n".join(lines)


# ── Test ─────────────────────────────────────────────────────────────


def test_detection_quality_30d_mixed_disturbances(capsys):
    """30-day, 6-disturbance run → report counts at three layers.

    Layers reported:
      1. CUSUM detector raw fires (``pi._anomaly_events``)
      2. Probes that actually ran (``pi._cusum_probe.probes_completed``)
      3. Latch arms (``result.latch_armed_events``)

    Sanity assertions only.  Full report printed (and embedded in the
    final assertion error so it surfaces under output capture).
    """
    profile = PROFILES["standard_residential"]
    seed = profile.true_seed
    thermal = [s.factory(start_minute=s.start_minute) for s in SCHEDULE]

    # Capture pi reference via batch_callback so we can inspect the
    # CUSUM detection stream + probe counter after the run completes.
    pi_ref: dict = {"pi": None}

    def _capture(batch_num: int, pi) -> None:
        pi_ref["pi"] = pi

    # Capture every probe completion timestamp via a class-level
    # monkey-patch on ``_build_measurements`` — called once per probe
    # at PROBE→ANALYZE transition.  We need this because
    # ``_probe_history`` is bounded at 20 and we expect ~50+ probes.
    probe_complete_timestamps: list[float] = []
    _orig_build = CusumTriggeredProbe._build_measurements

    def _wrapped_build(self):
        # ``_phase_start_mono`` is the PROBE phase start at this point
        # — a few minutes before the actual completion, but well within
        # the disturbance window's 4h tail.
        probe_complete_timestamps.append(self._phase_start_mono)
        return _orig_build(self)

    CusumTriggeredProbe._build_measurements = _wrapped_build

    config = FullStackConfig(
        n_days=N_DAYS,
        profile_name="standard_residential",
        outdoor_base_c=0.0,
        outdoor_diurnal_c=6.0,
        desired_c=20.5,
        noise_sigma=0.1,
        noise_seed=42,
        tick_minutes=3.0,
        pi_overrides={
            "pi_outdoor_seed_heat": seed * 1.0,
            "pi_outdoor_seed_cool": seed * 1.0,
            # Path A (legacy direct CUSUM→latch) OFF — production default.
            "pi_cusum_overtemp_arming_enabled": False,
            # Path B (probe → analyze → router → arm) ON.
            "pi_cusum_probe_enabled": True,
        },
        thermal_disturbances=thermal,
        relax_kappa_gate=True,
        batch_callback=_capture,
    )
    try:
        result = run_full_stack(config)
    finally:
        CusumTriggeredProbe._build_measurements = _orig_build

    pi = pi_ref["pi"]
    assert pi is not None, "batch_callback never fired — no batches completed"

    arms = [
        e for e in result.latch_armed_events
        if e.trigger == LatchArmingTrigger.CUSUM_ANOMALY
    ]
    scoring = _score_detection(
        cusum_events=list(pi._anomaly_events),
        arms=arms,
        probes_completed=pi._cusum_probe.probes_completed,
        probe_complete_timestamps=probe_complete_timestamps,
        schedule=SCHEDULE,
    )
    report = _format_report(scoring, SCHEDULE, N_DAYS)
    print("\n" + report)
    print(_format_cusum_compare(list(pi._anomaly_events), SCHEDULE))
    print(_format_fp_attribution(
        list(pi._anomaly_events), result.history, SCHEDULE, tick_minutes=3.0,
    ))

    # Attribution sanity on every arm (mode + overtemp gate are
    # universal across legacy / probe sources).
    for arm in arms:
        assert arm.mode == "heat"
        assert arm.overtemp_error > 0

    assert result.n_ticks > 0
    assert scoring.n_events_with_cusum_detection >= 1, (
        f"Zero CUSUM detections in disturbance windows over 30 days "
        f"with 6 injected heat events.  Detector appears non-functional.\n\n"
        f"{report}"
    )
