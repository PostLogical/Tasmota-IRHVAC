"""Full-stack simulation engine for PI+RLS+WLS learning validation.

Runs the real PIController against a 2R2C thermal model with batch WLS
triggering, checkpoint callbacks, CSV weather input, and disturbance
injection.  Extracted from test_adaptive_step_cap.py::run_full_system()
and generalized for multi-timescale validation.

Usage:
    config = FullStackConfig(n_days=30, profile_name="living_room", ...)
    result = run_full_stack(config)
    # or with checkpoints:
    result = run_full_stack(config, checkpoints=[
        Checkpoint(interval_days=7, callback=assert_weekly_progress),
    ])
"""

from __future__ import annotations

import copy
import math
import random
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Callable
from unittest.mock import patch

from freezegun import freeze_time

from custom_components.tasmota_irhvac.const import DEFAULT_KAPPA_THRESHOLD
from custom_components.tasmota_irhvac.pi.pi_controller import BATCH_WLS_HOURS

from tests.benchmark_metrics import count_reversals
from tests.hvac_bench.adapters import TasmotaPIAdapter
from tests.hvac_bench.constants import (
    TICK_MINUTES_DEFAULT,
    _SIM_EPOCH,
)
from tests.hvac_bench.house_profiles import PROFILES, PROFILES_2R2C
from tests.hvac_bench.send_gate import SendGate
from tests.hvac_bench.thermal_model import ThermalModel2R2C


# ── Local derived constants ─────────────────────────────────────────────
#
# Re-exports of TICK_MINUTES_DEFAULT and _SIM_EPOCH live in
# ``tests.hvac_bench.constants``; downstream callers (open_loop_runner,
# test files) import via this module for backwards compatibility, but
# the source of truth is the constants module.  ``BATCH_WLS_HOURS`` is
# imported from production (``pi_controller``) so the bench tracks any
# future schedule change there automatically.

TICKS_PER_HOUR = int(60 / TICK_MINUTES_DEFAULT)
TICKS_PER_DAY = 24 * TICKS_PER_HOUR  # at 15-min default → 96
DEADBAND = 0.5


# ── Configuration ────────────────────────────────────────────────────────


@dataclass
class ModelInputSpec:
    """A model input with ground-truth FF coefficient.

    ``_true_ff_coef`` is the single source of truth — the steady-state
    FF coefficient the WLS should learn (°C HP-setpoint per unit input).
    ``true_thermal_effect`` (°C/min per unit input, used by the thermal
    model to inject heat) is *derived* from physics in :meth:`resolve`:

        β = -tte / hp_gain  ⇒  tte = abs(β) × hp_gain

    The default of -3.0 represents a strong solar signal (HP backs off
    3°C per unit solar). Tests override per-scenario as needed.
    """

    name: str
    entity_id: str
    input_role: str  # "solar", "adjacent_zone", "heat_source", "other"
    _true_ff_coef: float = -3.0  # ground-truth β; tte derived from this
    seed_heat: float = 0.0
    seed_cool: float = 0.0
    schedule: Callable[[float], float] | None = None  # minute -> value
    delta_from_room: bool = False
    lag_tau: int = 0
    clamp_min: float | None = None  # min in seed space (positive = warms room)
    clamp_max: float | None = None  # max in seed space
    # Gate (e.g. a door contact): minute -> open.  Heat flows, and the entity
    # reads "on", only while open.
    gate_entity: str = ""
    gate_schedule: Callable[[float], bool] | None = None
    # Derived by resolve() — not authored by tests.
    true_thermal_effect: float = field(init=False, default=0.0)

    def resolve(self, hp_gain: float) -> None:
        """Derive ``true_thermal_effect`` from ``_true_ff_coef`` × hp_gain.

        Called once by the runner before simulation starts.
        """
        self.true_thermal_effect = abs(self._true_ff_coef) * hp_gain

    def true_ff_coef(self, hp_gain: float) -> float:
        """Ground-truth FF coefficient (single source of truth)."""
        return self._true_ff_coef


@dataclass
class Disturbance:
    """Inject an anomaly into a field at a specific tick range.

    The field can be 'room_temp_offset' (sensor grab), 'solar_override',
    or any model input name.
    """

    start_tick: int
    duration_ticks: int
    field: str  # 'room_temp_offset' or model input name
    value: float  # override/offset value


@dataclass
class FullStackConfig:
    """Configuration for a full-stack simulation."""

    # Duration
    n_days: int = 30

    # House profile (key in PROFILES_2R2C or PROFILES)
    profile_name: str = "living_room"

    # Environmental conditions
    outdoor_base_c: float = -2.0
    outdoor_diurnal_c: float = 8.0
    desired_c: float = 20.5
    mode: str = "heat"

    # Sensor
    noise_sigma: float = 0.1
    noise_seed: int = 42

    # Tick interval (minutes).  Fixed for synthetic; overridden by CSV.
    tick_minutes: float = TICK_MINUTES_DEFAULT

    # Model inputs
    model_inputs: list[ModelInputSpec] = field(default_factory=list)

    # PI config overrides (passed to TasmotaPIAdapter)
    pi_overrides: dict = field(default_factory=dict)

    # Outdoor/solar schedule overrides (callable: minute -> value)
    outdoor_schedule: Callable[[float], float] | None = None
    solar_schedule: Callable[[float], float] | None = None
    # Room temperature at the start; None starts at ``desired_c``.
    initial_room_c: float | None = None
    # Optional time-varying user setpoint (callable: minute -> °C). None keeps
    # the constant ``desired_c`` (default — no behavior change for callers that
    # don't set it). Used for reference step-test / square-wave excitation.
    desired_schedule: Callable[[float], float] | None = None

    # Disturbances to inject
    disturbances: list[Disturbance] = field(default_factory=list)

    # Thermal-model disturbances (heat-loss/heat-gain perturbations applied
    # via the 2R2C model's own disturbance mechanism — used for window-open,
    # cooking events, etc. that affect physics but aren't model inputs).
    thermal_disturbances: list = field(default_factory=list)

    # If True, relax κ gate (for short sims with limited diversity)
    relax_kappa_gate: bool = False

    # True coefficients for convergence checking.
    # If None, computed from profile + model inputs.
    true_coefs: dict[str, float] | None = None

    # HP head sensor offset (°C).  The HP's internal sensor reads
    # room_temp + offset.  Positive = HP thinks room is warmer (idles
    # sooner in heat mode).  0.0 = perfect sensor match (bench default).
    head_sensor_offset: float = 0.0

    # Bench HP first-order output lag (minutes).  0 = instantaneous gain
    # (legacy behavior, byte-identical baselines).  When > 0, bench's
    # ThermalModel2R2C carries a Q_hp state that ramps toward target with
    # this time constant — used to validate production greybox's 3-state
    # model can identify τ_hp under closed-loop PI dynamics + active
    # probes.  See thermal_model.py for the math.
    tau_hp_minutes: float = 0.0

    # Head calibration bounds [min, max] for the uncertain zone.
    # None = production defaults (±2.0°C).  (0.0, 0.0) = no uncertain
    # zone (prior bench behavior).
    head_calibration_bounds: tuple[float, float] | None = None

    # Optional per-batch callback fired after pi._run_batch_analysis().
    # Receives (batch_index, pi) — useful for capturing greybox bridge state,
    # gate failures, etc. without modifying the runner. Index is 1-based.
    batch_callback: Callable[[int, object], None] | None = None


# ── Checkpoint system ────────────────────────────────────────────────────


@dataclass
class CheckpointState:
    """State snapshot passed to checkpoint callbacks."""

    tick: int
    day: int
    elapsed_days: float
    history: list[dict]
    coef_trajectory: list[dict]
    current_coefs: dict[str, float]
    true_coefs: dict[str, float]
    coef_errors: dict[str, float]
    integral_rms: float
    batch_count: int
    batches_to_converge: int | None

    # Per-period metrics (since last checkpoint or start)
    period_itae: float
    period_violations: int
    period_reversals: int
    period_mae: float

    # Cumulative metrics
    total_itae: float
    total_violations: int

    # Learning state
    ff_fraction: float  # current |FF| / (|FF| + |integral|)
    buffer_utilization: float  # current buffer len / max

    # Access to PI internals
    pi: object  # PIController instance


@dataclass
class Checkpoint:
    """Define a periodic checkpoint with a callback.

    The callback receives CheckpointState and can assert, log, or collect.
    If it raises, the simulation stops with the error.
    """

    interval_days: int  # fire every N days
    callback: Callable[[CheckpointState], None]


# ── Result ───────────────────────────────────────────────────────────────


@dataclass
class FullStackResult:
    """Results from a full-stack simulation."""

    history: list[dict]
    coef_trajectory: list[dict]  # per-batch coefficient snapshots
    final_coefs: dict[str, float]
    true_coefs: dict[str, float]
    coef_errors: dict[str, float]
    integral_rms: float
    total_itae: float
    total_violations: int
    total_reversals: int
    batches_to_converge: int | None
    n_batches: int
    n_ticks: int

    # Per-day rollups
    daily_itae: list[float]
    daily_violations: list[int]
    daily_reversals: list[int]
    daily_mae: list[float]
    daily_integral_rms: list[float]

    # Per-week rollups
    weekly_itae: list[float]
    weekly_violations: list[int]
    weekly_reversals: list[int]

    # Checkpoint results (collected by callbacks if they return values)
    checkpoint_data: list[dict]

    # ── Comfort metrics ──────────────────────────────────────────────
    comfort_hours_pct: float  # % of ticks within deadband (total)
    ctrl_comfort_pct: float  # % of HP-active ticks within deadband
    cold_violations: int  # ticks where room < desired - deadband
    warm_violations: int  # ticks where room > desired + deadband
    ctrl_violations: int  # violations when HP was outputting
    unctrl_violations: int  # violations when HP was idle
    worst_undershoot: float  # max (desired - room) when room < desired
    worst_overshoot: float  # max (room - desired) when room > desired
    longest_violation_streak: int  # max consecutive ticks outside deadband
    # Controllable-only severity/duration: same metrics restricted to ticks
    # where the HP was actively driving (hp_idle = False). Use these when a
    # test wants to assert controller behavior independent of weather windows
    # the HP can't reach (e.g. overnight cold tail past min setpoint).
    ctrl_worst_undershoot: float
    ctrl_worst_overshoot: float
    ctrl_longest_violation_streak: int
    # HP capacity-limited violations: HP active AND setpoint pinned at the
    # pushing limit (max in heat, min in cool) AND room outside band. The
    # controller is doing everything it can; outdoor conditions exceed HP
    # capacity. Distinct from `unctrl_*` (HP idle by setpoint choice) and
    # from headroom-`ctrl_*` (HP active with modulation room left).
    hp_capacity_violations: int
    # Signed (room - desired) at the worst capacity-limited tick. Negative in
    # heat mode (room below desired); positive in cool mode (room above).
    worst_hp_capacity_error: float
    longest_hp_capacity_streak: int

    # Per-day comfort rollups
    daily_comfort_pct: list[float]
    daily_ctrl_comfort_pct: list[float]  # controllable comfort per day
    daily_cold_violations: list[int]
    daily_warm_violations: list[int]

    # ── Learning metrics ─────────────────────────────────────────────
    daily_ff_fraction: list[float]  # |FF| / (|FF| + |integral|)
    daily_buffer_utilization: list[float]  # buffer len / max_size

    # Per-batch snapshots
    batch_kappa: list[float]  # condition number at each batch
    # Per-coefficient WLS standard errors at each batch.  Sum-of-squared
    # entries gives the trace of the WLS covariance matrix — same content
    # as tr(P) for the batch path.  Decreases as the buffer accumulates
    # diverse observations (CRLB / Fisher information).
    batch_std_err_trajectory: list[list[float]]

    # ── Observation yield metrics ────────────────────────────────────
    # Zone model classification across all ticks:
    ticks_hp_on: int  # ticks where HP definitely contributing
    ticks_uncertain: int  # ticks in uncertain zone (|delta| < cal band)
    ticks_hp_off: int  # ticks where HP definitely idle
    observation_yield_pct: float  # hp_on / (hp_on + uncertain) — usable fraction

    # ── Boundary estimator metrics ──────────────────────────────────
    final_cal_min: float  # final cal bound (active mode)
    final_cal_max: float
    boundary_updates: int  # confident boundary updates applied
    boundary_stall_count: int
    boundary_last_n_obs: int  # observations used in last sweep

    # ── Setpoint behavior metrics ────────────────────────────────────
    # We send IR setpoints to the HP's thermostat; we don't control the
    # compressor directly.  These measure our setpoint behavior, not
    # compressor cycling.
    daily_setpoint_limited_pct: list[float]  # % ticks at min or max SP (no room to adjust)
    daily_rapid_sp_changes: list[int]  # SP reversals within 30 min of each other
    total_rapid_sp_changes: int

    # ── Over-temp latch arming events (#135) ─────────────────────────
    # Attribution log for any trigger that armed the over-temp regime
    # latch during the run.  Today only CUSUM_ANOMALY emits here; future
    # backfill (future_work #136) would also surface HP_ESTIMATED_IDLE,
    # MODE_FLIP_OVERTEMP, SUSTAINED_OVERTEMP.  Bench tests filter by
    # `e.trigger == LatchArmingTrigger.CUSUM_ANOMALY` etc.
    latch_armed_events: tuple = ()


# ── Default weather schedules ────────────────────────────────────────────


class WeatherState:
    """AR(1) shared weather state driving both outdoor offset and solar attenuation.

    Real weather couples cloud cover and outdoor temperature through shared causes
    (frontal passages, pressure systems). The synthetic default has them as
    independent oscillators, so solar β identifies too cleanly. This class produces
    a single ~N(0, 1) trajectory W(tick) with autocorrelation half-life
    ``persistence_hours``; callers feed it into :func:`diurnal_outdoor` and
    :func:`diurnal_solar` so both schedules share residual variance.

    Calibrated to reproduce hourly residual T-vs-S correlation in the 0.10–0.30
    band measured from real Open-Meteo data (44°N, 71.5°W). See
    project_wls_buffer_literature_review.md for context.
    """

    def __init__(
        self,
        n_ticks: int,
        seed: int = 42,
        persistence_hours: float = 36.0,
        tick_minutes: float = TICK_MINUTES_DEFAULT,
    ):
        self._n_ticks = n_ticks
        self._tick_minutes = tick_minutes
        ticks_per_persistence = persistence_hours * 60.0 / tick_minutes
        # Half-life persistence: phi^ticks = 0.5 at autocorrelation half-life
        self._phi = 0.5 ** (1.0 / ticks_per_persistence)
        sigma_eps = math.sqrt(1.0 - self._phi**2)
        rng = random.Random(seed)
        self._W = [0.0] * n_ticks
        # Burn-in 200 ticks so initial state is at stationary distribution
        burn = 0.0
        for _ in range(200):
            burn = self._phi * burn + sigma_eps * rng.gauss(0.0, 1.0)
        self._W[0] = burn
        for t in range(1, n_ticks):
            self._W[t] = self._phi * self._W[t - 1] + sigma_eps * rng.gauss(0.0, 1.0)

    def __call__(self, minute: float) -> float:
        tick = int(minute / self._tick_minutes)
        if tick < 0:
            return self._W[0]
        if tick >= self._n_ticks:
            return self._W[-1]
        return self._W[tick]


def diurnal_outdoor(
    minute: float,
    base_c: float,
    amplitude_c: float,
    weather_state: Callable[[float], float] | None = None,
    weather_amp_c: float = 2.0,
) -> float:
    """Sinusoidal outdoor temp with multi-day weather-front drift.

    Coldest at 6AM, warmest at 3PM. With ``weather_state=None`` (legacy) uses a
    pure 8.0°C 5-day sine drift. With a ``WeatherState`` instance, drift becomes
    a 7.0°C *independent* 5-day sine plus ``weather_amp_c × W(minute)`` *shared*
    with the solar cloud factor. The shared term is intentionally smaller than
    the independent drift so the residual T-vs-S correlation lands near 0.20
    (average of real Open-Meteo seasons fall=0.30, winter=0.10, spring=0.26),
    not at saturation.
    """
    hour = (minute / 60.0) % 24.0
    day = minute / (60.0 * 24.0)
    if weather_state is not None:
        weather_drift = 7.0 * math.sin(2 * math.pi * day / 5.0) + weather_amp_c * weather_state(minute)
    else:
        weather_drift = 8.0 * math.sin(2 * math.pi * day / 5.0)
    return base_c + weather_drift + amplitude_c * math.cos(
        2 * math.pi * (hour - 15) / 24
    )


def diurnal_solar(
    minute: float,
    peak: float = 0.8,
    weather_state: Callable[[float], float] | None = None,
    cloud_coupling: float = 0.5,
    sunrise_hour: float = 6.0,
    sunset_hour: float = 18.0,
) -> float:
    """Solar proxy: 0 at night, peaks at noon. Variable cloud cover.

    With ``weather_state=None`` (legacy) uses a smooth 3-day cosine cloud cycle.
    With a ``WeatherState`` instance, the cloud factor is ``clip(0.7 +
    cloud_coupling × W(minute), 0.2, 1.0)`` — bursty stretches of clear/cloudy
    days emerge from AR(1) persistence, and the same W also shifts outdoor temp.
    """
    hour = (minute / 60.0) % 24.0
    if hour < sunrise_hour or hour > sunset_hour:
        return 0.0
    base = peak * math.sin(math.pi * (hour - sunrise_hour) / (sunset_hour - sunrise_hour))
    if weather_state is not None:
        cloud = max(0.2, min(1.0, 0.7 + cloud_coupling * weather_state(minute)))
    else:
        day = minute / (60.0 * 24.0)
        cloud = 0.5 + 0.5 * math.cos(2 * math.pi * day / 3.0 + 1.0)
    return base * cloud


# ── Metric helpers ───────────────────────────────────────────────────────


def _zero_crossing_rate(history: list[dict], field: str = "error") -> float:
    """Zero-crossings per hour of the error signal (oscillation proxy)."""
    if len(history) < 2:
        return 0.0
    crossings = 0
    for i in range(1, len(history)):
        if history[i - 1][field] * history[i][field] < 0:
            crossings += 1
    hours = len(history) * TICK_MINUTES_DEFAULT / 60.0
    return crossings / hours if hours > 0 else 0.0


# ── Core simulation ─────────────────────────────────────────────────────


def run_full_stack(
    config: FullStackConfig,
    checkpoints: list[Checkpoint] | None = None,
    csv_schedule: dict[str, list[tuple[float, float]]] | None = None,
) -> FullStackResult:
    """Run a full-stack simulation with the real PIController.

    Args:
        config: Simulation configuration.
        checkpoints: Optional checkpoint callbacks fired at intervals.
        csv_schedule: Optional CSV-derived schedules. Dict mapping field
            names ('outdoor_c', 'solar', or model input names) to sorted
            lists of (epoch_seconds, value) tuples. When provided, these
            override synthetic schedules. Tick dt is derived from the
            outdoor_c timestamps if present.

    Returns:
        FullStackResult with full history, rollups, and convergence data.
    """
    checkpoints = checkpoints or []

    # Resolve profile
    if config.profile_name in PROFILES_2R2C:
        profile = PROFILES_2R2C[config.profile_name]
    elif config.profile_name in PROFILES:
        profile = PROFILES[config.profile_name]
    else:
        raise ValueError(f"Unknown profile: {config.profile_name}")

    # Work on a per-run copy of the model input specs so direct callers
    # of run_full_stack don't have their inputs mutated by .resolve()
    # (monte_carlo._clone_config already deep-copies; this protects
    # callers that pass a config with shared/module-level specs).
    config = copy.copy(config)
    config.model_inputs = [copy.copy(mi) for mi in config.model_inputs]

    tick_min = config.tick_minutes
    n_ticks = int(config.n_days * 24 * 60 / tick_min)
    ticks_per_day = int(24 * 60 / tick_min)
    # Production fires `_run_batch_analysis` via async_track_time_change at
    # the hours in ``BATCH_WLS_HOURS`` (pi_controller).  We mirror that
    # schedule against _SIM_EPOCH (midnight); see #97 for the tick-modulo
    # vs wall-clock divergence the prior implementation hid.
    _BATCH_WALL_CLOCK_MINUTES: tuple[int, ...] = tuple(h * 60 for h in BATCH_WLS_HOURS)

    # Build model input config for PIController
    pi_model_inputs = []
    for mi in config.model_inputs:
        entry: dict = {
            "entity_id": mi.entity_id,
            "name": mi.name,
            "input_role": mi.input_role,
            "seed_heat": mi.seed_heat,
            "seed_cool": mi.seed_cool,
            "lag_tau": mi.lag_tau,
            "delta_from_room": mi.delta_from_room,
        }
        if mi.clamp_min is not None:
            entry["clamp_min"] = mi.clamp_min
        if mi.clamp_max is not None:
            entry["clamp_max"] = mi.clamp_max
        if mi.gate_entity:
            entry["gate_entity"] = mi.gate_entity
        pi_model_inputs.append(entry)

    # Create adapter
    pi_config = {
        "pi_model_inputs": pi_model_inputs,
        "pi_outdoor_seed_heat": profile.true_seed,
        "pi_outdoor_seed_cool": profile.true_seed,
        "pi_ki": 0.15,
        "pi_kp": 1.5,
        "pi_deadband": DEADBAND,
        "pi_setpoint_weight": 0.3,
        **config.pi_overrides,
    }
    # Bench-only κ-gate relaxation: 10000 effectively disables the gate for
    # synthetic-learning experiments. Production scenarios pass relax=False
    # and use the default 100. Threaded through PIController's ctor kwarg
    # rather than post-construction private-attr write (#84).
    kappa_threshold = 10000.0 if config.relax_kappa_gate else DEFAULT_KAPPA_THRESHOLD
    adapter = TasmotaPIAdapter(pi_config,
                               head_calibration_bounds=config.head_calibration_bounds,
                               kappa_threshold=kappa_threshold)
    pi = adapter._pi

    # Resolve model input physics: couple true_thermal_effect ↔ FF coefficient.
    for mi in config.model_inputs:
        mi.resolve(profile.hp_gain)

    # Compute solar_gain for the thermal model from solar model inputs.
    # The thermal model applies this via 2R2C physics (30% air, 70% wall).
    solar_thermal_gain = sum(
        mi.true_thermal_effect for mi in config.model_inputs
        if mi.input_role == "solar"
    )

    # Create thermal model
    initial_outdoor = config.outdoor_base_c
    if config.outdoor_schedule is not None:
        initial_outdoor = config.outdoor_schedule(0)
    model = ThermalModel2R2C(
        profile=profile,
        initial_temp=(config.desired_c if config.initial_room_c is None
                      else config.initial_room_c),
        outdoor_temp=initial_outdoor,
        sensor_noise_sigma=config.noise_sigma,
        noise_seed=config.noise_seed,
        solar_gain=solar_thermal_gain,
        stove_gain=0.0,
        head_sensor_offset=config.head_sensor_offset,
        tau_hp_minutes=config.tau_hp_minutes,
    )

    # Wire any thermal-model disturbances (window-open, cooking, etc.)
    for td in config.thermal_disturbances:
        model.add_disturbance(td)

    adapter.set_desired_temp(config.desired_c)
    adapter.set_mode(config.mode)
    # Track the schedule's last-emitted desired so we only fire the
    # production user-setpoint-change path (set_temperature → bumpless
    # transfer + side effects + tick) when the value actually changes.
    # Initialized from the initial setpoint above (which uses direct
    # assignment to model a persistence-restore).
    last_scheduled_desired = config.desired_c

    # Resolve outdoor/solar schedules
    outdoor_fn = config.outdoor_schedule or (
        lambda m: diurnal_outdoor(m, config.outdoor_base_c,
                                  config.outdoor_diurnal_c)
    )
    solar_fn = config.solar_schedule or (
        lambda m: diurnal_solar(m)
    )

    # Build disturbance lookup
    disturbance_map: dict[int, list[Disturbance]] = {}
    for d in config.disturbances:
        for t in range(d.start_tick, d.start_tick + d.duration_ticks):
            disturbance_map.setdefault(t, []).append(d)

    # True coefficients in physics-space (signed β, matching what the
    # RLS state stores internally).  ``profile.true_seed`` and
    # ``ModelInputSpec.seed_heat`` are user-facing positives ("warms
    # room"); the controller negates them on construction
    # (pi_controller.py:463, 490) before seeding RLS, so the physical
    # truth coefficient is ``-true_seed``.  ``mi.true_ff_coef`` is
    # already in physics-space (signed; e.g. -2.0 for solar), so it
    # passes through unchanged.
    true_coefs = config.true_coefs
    if true_coefs is None:
        true_coefs = {"intercept": 0.0, "outdoor_delta": -profile.true_seed}
        for mi in config.model_inputs:
            true_coefs[mi.name] = mi.true_ff_coef(profile.hp_gain)

    # ── Tracking state ───────────────────────────────────────────────
    history: list[dict] = []
    coef_trajectory: list[dict] = []
    batch_count = 0
    batches_to_converge: int | None = None
    integral_sq_sum = 0.0
    total_itae = 0.0
    total_violations = 0
    cold_violations = 0
    warm_violations = 0
    worst_undershoot = 0.0
    worst_overshoot = 0.0
    cur_violation_streak = 0
    longest_violation_streak = 0
    ctrl_worst_undershoot = 0.0
    ctrl_worst_overshoot = 0.0
    cur_ctrl_violation_streak = 0
    ctrl_longest_violation_streak = 0
    hp_capacity_violations = 0
    worst_hp_capacity_error = 0.0  # signed (room - desired) at worst tick
    cur_hp_capacity_streak = 0
    longest_hp_capacity_streak = 0
    total_rapid_sp_changes = 0

    # Zone model observation yield tracking
    ticks_hp_on = 0
    ticks_uncertain = 0
    ticks_hp_off = 0

    # Per-day accumulators
    day_itae = 0.0
    day_violations = 0
    day_cold_viols = 0
    day_warm_viols = 0
    day_integral_sq = 0.0
    day_ff_sum = 0.0
    day_ff_plus_int_sum = 0.0
    day_saturated = 0
    day_start_tick = 0
    # Controllable/uncontrollable split: HP idle (setpoint <= room in heat,
    # setpoint >= room in cool) means any error is uncontrollable.
    ctrl_violations = 0
    unctrl_violations = 0
    day_ctrl_viols = 0
    day_unctrl_viols = 0

    daily_itae: list[float] = []
    daily_violations: list[int] = []
    daily_reversals: list[int] = []
    daily_mae: list[float] = []
    daily_integral_rms: list[float] = []
    daily_comfort_pct: list[float] = []
    daily_ctrl_comfort_pct: list[float] = []
    daily_cold_violations: list[int] = []
    daily_warm_violations: list[int] = []
    daily_ff_fraction: list[float] = []
    daily_buffer_utilization: list[float] = []
    daily_setpoint_limited_pct: list[float] = []
    daily_rapid_sp_changes: list[int] = []

    batch_kappa: list[float] = []
    batch_std_err_trajectory: list[list[float]] = []

    checkpoint_data: list[dict] = []
    last_checkpoint_tick = 0

    # ── Main loop ────────────────────────────────────────────────────


    # Single freeze_time context for the whole tick loop. freezegun
    # __enter__ hashes every sys.modules entry — O(N_modules) per call.
    # Per-tick context entry was the dominant cost in long full_stack
    # runs (e.g. 14,400 ticks at 3-min × 30 days). Use the factory's
    # move_to() per tick instead (see below).
    _initial_sim_dt = _SIM_EPOCH + timedelta(seconds=adapter._sim_clock)
    _freezer = freeze_time(_initial_sim_dt)
    _frozen = _freezer.start()
    # Model production's send-gate: the sim HP is driven by the LAST COMMANDED
    # setpoint (updated only when the tick returns True → send_ir fires), not
    # by whatever is currently stored in pi._hp_setpoint. See send_gate.py.
    _send_gate = SendGate(pi._hp_setpoint)
    try:
        for tick in range(n_ticks):
            dt_seconds = tick_min * 60.0
            minute = tick * tick_min

            # Update outdoor temp
            model.outdoor_temp = outdoor_fn(minute)

            # Compute model input values.  Each input role injects heat through
            # the physical pathway it represents, per Madsen & Holst (1995) and
            # ASHRAE Handbook of Fundamentals (2021) Ch. 18:
            #   - "solar"        → 30% air / 70% wall split (radiation through
            #                      windows, partly absorbed by interior mass)
            #   - "heat_source"  → 30% air / 70% wall split (radiant stove,
            #                      ASHRAE convective fraction 0.3-0.5)
            #   - "adjacent_zone"→ 100% wall (party-wall conduction; heat must
            #                      pass through wall mass before reaching air)
            #   - "other"        → 30% air / 70% wall (default split)
            # The wall node feeds the air node via the existing tau_couple
            # dynamics, producing realistic lag and damping.
            input_values: dict[str, float] = {}
            solar_proxy_value = 0.0
            q_air_extra = 0.0
            q_wall_extra = 0.0
            for mi in config.model_inputs:
                val = mi.schedule(minute) if mi.schedule is not None else 0.0
                input_values[mi.name] = val
                if mi.input_role == "solar":
                    # Solar handled inside model.step via the 2R2C split.
                    solar_proxy_value += val
                    continue
                # Heat transfer scales with the FEATURE that drives β.  For
                # delta_from_room inputs, the schedule reports absolute °C —
                # convert to delta against current room temp before applying
                # the per-unit heat rate.
                feature_val = val - model.room_temp if mi.delta_from_room else val
                if mi.gate_schedule is not None and not mi.gate_schedule(minute):
                    feature_val = 0.0
                q_total = mi.true_thermal_effect * feature_val
                if mi.input_role == "adjacent_zone":
                    # Party-wall coupling: all heat enters at the wall node.
                    q_wall_extra += q_total
                else:
                    # heat_source / other: ASHRAE 30/70 convective/radiative.
                    q_air_extra += q_total * 0.3
                    q_wall_extra += q_total * 0.7

            # Apply disturbances
            room_temp_offset = 0.0
            if tick in disturbance_map:
                for d in disturbance_map[tick]:
                    if d.field == "room_temp_offset":
                        room_temp_offset = d.value
                    elif d.field in input_values:
                        input_values[d.field] = d.value
                        # Update solar_proxy if the disturbance overrides it
                        for mi in config.model_inputs:
                            if mi.name == d.field and mi.input_role == "solar":
                                solar_proxy_value = d.value

            # Non-solar heat enters through model.step() below — no direct
            # room_temp injection (would bypass wall-node dynamics).

            # Read sensor (with optional disturbance offset)
            sensor_reading = model.read_sensor() + room_temp_offset

            # Controller tick
            adapter._sim_clock += dt_seconds
            adapter._entity._attr_current_temperature = sensor_reading
            pi._inputs.outdoor_temp = model.outdoor_temp

            # Detect a scheduled user setpoint change at this tick boundary.
            # When the schedule emits a new value, drive the production
            # ``set_temperature`` path (bumpless transfer + event + abort +
            # cancel + power_mode + tick) instead of the regular
            # ``_pi_tick``. This mirrors what production does on a HA-UI
            # setpoint change and replaces (not supplements) the regular
            # tick at this boundary — see
            # ``TasmotaPIAdapter.apply_user_setpoint_change`` for the
            # rationale, including the fixed-interval-ticks ASSUMPTION
            # (bench's 3-min cadence > production's 60s sensor-tick
            # cooldown, so user-driven and sensor-driven ticks never
            # coincide). If the bench is ever switched to sensor-driven
            # ticks at variable cadence, this collapse needs to be
            # revisited.
            pending_setpoint = None
            if config.desired_schedule is not None:
                scheduled = config.desired_schedule(minute)
                if scheduled != last_scheduled_desired:
                    pending_setpoint = scheduled
                    last_scheduled_desired = scheduled

            # Update model input entity states via the bench's MockStates registry.
            # delta_from_room inputs need a temperature unit advertised so the
            # controller's model_input_manager converts the absolute reading
            # into a delta against current room.
            for mi in config.model_inputs:
                val = input_values[mi.name]
                unit = "°C" if mi.delta_from_room else None
                adapter.mock_states.set(mi.entity_id, val, unit)
                if mi.gate_schedule is not None:
                    adapter.mock_states.set(
                        mi.gate_entity, "on" if mi.gate_schedule(minute) else "off")

            # Sim-time wall clock: shift the outer freeze via the factory.
            # move_to() is O(1) — no module-hash invalidation. The outer
            # context (set before the loop) does the one-time patch setup.
            _sim_dt = _SIM_EPOCH + timedelta(seconds=adapter._sim_clock)
            _frozen.move_to(_sim_dt)
            if pending_setpoint is not None:
                # set_temperature() ticks internally and returns the same
                # send-gate bool the tick would (pi_controller.py:2681).
                committed = adapter._loop.run_until_complete(
                    pi.set_temperature(pending_setpoint)
                )
            else:
                committed = adapter._loop.run_until_complete(pi._pi_tick())

            # Drive the sim HP from what was actually commanded, not from the
            # stored attribute — an out-of-gate write (e.g. a probe forcing
            # _hp_setpoint while the tick returns False) must not reach the HP.
            hp_setpoint = _send_gate.commanded(bool(committed), pi._hp_setpoint)

            # Zone model classification: mirror production logic
            delta = sensor_reading - hp_setpoint
            is_heating = (config.mode == "heat")
            cal_min = (pi._head_calibration_min_heat if is_heating
                    else pi._head_calibration_min_cool)
            cal_max = (pi._head_calibration_max_heat if is_heating
                    else pi._head_calibration_max_cool)
            if is_heating:
                _hp_on = delta < cal_min
                _hp_off = delta > cal_max
            else:
                _hp_on = delta > cal_max
                _hp_off = delta < cal_min
            if _hp_on:
                ticks_hp_on += 1
                hp_state = "on"
            elif _hp_off:
                ticks_hp_off += 1
                hp_state = "off"
            else:
                ticks_uncertain += 1
                hp_state = "uncertain"

            # Advance thermal model.  All heat sources enter through the
            # 2R2C air/wall split (solar inside the model; non-solar via
            # q_air_extra / q_wall_extra computed above).
            model.step(
                hp_setpoint=hp_setpoint,
                dt_minutes=tick_min,
                solar_proxy=solar_proxy_value,
                q_air_extra=q_air_extra,
                q_wall_extra=q_wall_extra,
                tick=tick,
                mode=config.mode,
            )

            # Metrics
            error = config.desired_c - model.room_temp
            abs_error = abs(error)
            integral_sq_sum += pi._pi_integral ** 2
            day_integral_sq += pi._pi_integral ** 2

            deadband_error = max(0, abs_error - DEADBAND)
            t_hours = (tick % ticks_per_day) * tick_min / 60.0  # day-relative
            day_itae += t_hours * deadband_error
            total_itae += tick * tick_min * deadband_error  # absolute

            # HP idle: setpoint at or below room (heat) or at/above room (cool)
            # means HP is not outputting — any error is uncontrollable.
            if config.mode == "cool":
                hp_idle = hp_setpoint >= model.room_temp
            else:
                hp_idle = hp_setpoint <= model.room_temp

            is_violation = abs_error > DEADBAND
            if is_violation:
                total_violations += 1
                day_violations += 1
                cur_violation_streak += 1
                if cur_violation_streak > longest_violation_streak:
                    longest_violation_streak = cur_violation_streak
                if hp_idle:
                    unctrl_violations += 1
                    day_unctrl_viols += 1
                    # HP idle resets controllable streak: a violation the HP
                    # can't act on doesn't extend "how long was the controller
                    # stuck violating".
                    cur_ctrl_violation_streak = 0
                else:
                    ctrl_violations += 1
                    day_ctrl_viols += 1
                    cur_ctrl_violation_streak += 1
                    if cur_ctrl_violation_streak > ctrl_longest_violation_streak:
                        ctrl_longest_violation_streak = cur_ctrl_violation_streak
                # Asymmetric: cold vs warm
                if error > 0:  # error = desired - room, positive = room too cold
                    cold_violations += 1
                    day_cold_viols += 1
                    if error > worst_undershoot:
                        worst_undershoot = error
                    if not hp_idle and error > ctrl_worst_undershoot:
                        ctrl_worst_undershoot = error
                else:
                    warm_violations += 1
                    day_warm_viols += 1
                    if -error > worst_overshoot:
                        worst_overshoot = -error
                    if not hp_idle and -error > ctrl_worst_overshoot:
                        ctrl_worst_overshoot = -error
                # HP capacity-limited: HP active and pinned at its pushing limit
                # (max in heat, min in cool) while still violating — outdoor has
                # exceeded what the HP can deliver.
                at_capacity_limit = (
                    hp_setpoint >= pi._max_temp_c if config.mode == "heat"
                    else hp_setpoint <= pi._min_temp_c
                )
                if not hp_idle and at_capacity_limit:
                    hp_capacity_violations += 1
                    cur_hp_capacity_streak += 1
                    if cur_hp_capacity_streak > longest_hp_capacity_streak:
                        longest_hp_capacity_streak = cur_hp_capacity_streak
                    signed_err = model.room_temp - config.desired_c
                    if abs(signed_err) > abs(worst_hp_capacity_error):
                        worst_hp_capacity_error = signed_err
                else:
                    cur_hp_capacity_streak = 0
            else:
                cur_violation_streak = 0
                cur_ctrl_violation_streak = 0
                cur_hp_capacity_streak = 0

            # FF fraction: |FF| / (|FF| + |integral|)
            ff_abs = abs(pi._ff_offset)
            int_abs = abs(pi._pi_integral)
            denom = ff_abs + int_abs
            day_ff_sum += ff_abs
            day_ff_plus_int_sum += denom

            # Saturation: at min or max setpoint
            if hp_setpoint <= pi._min_temp_c or hp_setpoint >= pi._max_temp_c:
                day_saturated += 1

            # Record history
            oc = getattr(pi, "_last_observation_context", None)
            history.append({
                "tick": tick,
                "minute": tick * config.tick_minutes,
                "room_temp": model.room_temp,
                "wall_temp": getattr(model, "wall_temp", None),
                "sensor_reading": sensor_reading,
                "hp_setpoint": hp_setpoint,
                # Stored controller setpoint. Equals hp_setpoint (commanded)
                # on every tick UNLESS an out-of-gate writer moved _hp_setpoint
                # without a send — hp_setpoint_stored != hp_setpoint flags the
                # written-but-not-commanded divergence the send-gate now hides.
                "hp_setpoint_stored": float(pi._hp_setpoint),
                "hp_state": hp_state,
                "integral": pi._pi_integral,
                "ff_offset": pi._ff_offset,
                "ff_fraction": ff_abs / denom if denom > 0 else 0.0,
                "error": error,
                "outdoor": model.outdoor_temp,
                "d_term": getattr(pi, "_pi_d_filtered", 0.0),
                # Diagnostic fields for anti-windup analysis (not load-bearing
                # for any test assertion; used by replay tools).
                "integration_frozen": getattr(pi, "_integration_frozen", False),
                "hp_estimated_active_state": getattr(pi, "_hp_estimated_active_state", True),
                "overtemp_regime": getattr(pi, "_overtemp_regime", False),
                "sensor_filtered": getattr(pi, "_sensor_filtered", None),
                "uncontrollable_entry_latch": getattr(pi, "_uncontrollable_entry_latch", False),
                "supervisor_mode": getattr(getattr(pi, "_ref_governor", None), "mode", "NORMAL"),
                "supervisor_nudge_c": getattr(getattr(pi, "_ref_governor", None), "nudge_c", 0.0),
                "chatter_event_count": getattr(getattr(pi, "_chatter_monitor", None), "event_count", 0),
                "qref_bias": getattr(getattr(pi, "_qref_biaser", None), "bias", 0.0),
                "effective_desired_c": getattr(pi, "_last_effective_desired_c", None),
                "rls_obs_count": _mode_rls(pi, config.mode).observation_count,
                "obs_admitted": oc.admitted if oc is not None else None,
                "obs_clamped": oc.clamped if oc is not None else None,
                "obs_clamped_reason": oc.clamped_reason if oc is not None else None,
                "obs_score": oc.score if oc is not None else None,
                "obs_evicted_ts": oc.evicted_timestamp if oc is not None else None,
                "obs_min_incumbent_score": oc.min_incumbent_score if oc is not None else None,
                "obs_rejection_reason": oc.rejection_reason if oc is not None else None,
                **{f"input_{mi.name}": input_values[mi.name]
                for mi in config.model_inputs},
            })

            # Trigger batch WLS at production-faithful wall-clock 07:00/19:00.
            # The adapter advances `_sim_clock` by `dt_seconds` before
            # `pi._pi_tick()` above, so this tick completes at sim time
            # `(tick + 1) * tick_min` minutes past _SIM_EPOCH (midnight).
            sim_minute = int(round((tick + 1) * tick_min))
            if (sim_minute % 1440) in _BATCH_WALL_CLOCK_MINUTES:
                pi._run_batch_analysis()
                batch_count += 1

                if config.batch_callback is not None:
                    config.batch_callback(batch_count, pi)

                # Snapshot coefficients
                _snapshot_coefs(pi, batch_count, config.model_inputs,
                                true_coefs, coef_trajectory, mode=config.mode)

                # κ at batch time
                kappa = pi._cached_kappa
                batch_kappa.append(kappa if kappa is not None else float("inf"))

                # WLS standard errors (per-coefficient σ̂) at batch time —
                # tr(WLS covariance) = Σ σ̂² is the batch-side analog of tr(P)
                # and the right CRLB-aligned learning-quality metric since
                # online RLS was removed.
                batch_result = pi._last_batch_result
                if batch_result is not None and batch_result.beta_std_err:
                    batch_std_err_trajectory.append(list(batch_result.beta_std_err))
                else:
                    batch_std_err_trajectory.append([])

                # Check convergence
                if batches_to_converge is None:
                    snap = coef_trajectory[-1]
                    converged = all(
                        abs(snap.get(name, 0) - true_val) <= 0.3
                        for name, true_val in true_coefs.items()
                        if name in snap and not snap.get(f"{name}_frozen", True)
                    )
                    if converged:
                        batches_to_converge = batch_count

            # End-of-day rollup
            if (tick + 1) % ticks_per_day == 0 and tick > 0:
                day_slice = history[day_start_tick:tick + 1]
                day_len = len(day_slice)
                day_errors = [abs(h["room_temp"] - config.desired_c)
                            for h in day_slice]

                daily_itae.append(day_itae)
                daily_violations.append(day_violations)
                daily_reversals.append(count_reversals(day_slice))
                daily_mae.append(sum(day_errors) / day_len)
                daily_integral_rms.append(
                    math.sqrt(day_integral_sq / ticks_per_day)
                )

                # Comfort (total and controllable-only)
                in_deadband = sum(1 for e in day_errors if e <= DEADBAND)
                daily_comfort_pct.append(in_deadband / day_len * 100.0)
                ctrl_ticks = day_len - day_unctrl_viols
                ctrl_in_band = ctrl_ticks - day_ctrl_viols
                daily_ctrl_comfort_pct.append(
                    ctrl_in_band / ctrl_ticks * 100.0 if ctrl_ticks > 0 else 100.0
                )
                daily_cold_violations.append(day_cold_viols)
                daily_warm_violations.append(day_warm_viols)

                # Learning
                daily_ff_fraction.append(
                    day_ff_sum / day_ff_plus_int_sum
                    if day_ff_plus_int_sum > 0 else 0.0
                )
                buf = _mode_buf(pi, config.mode)
                buf_max = getattr(buf, "_max_size", 500)
                daily_buffer_utilization.append(
                    len(buf) / buf_max if buf_max > 0 else 0.0
                )

                # Equipment
                daily_setpoint_limited_pct.append(day_saturated / day_len * 100.0)
                daily_rapid_sp_changes.append(
                    _count_rapid_sp_changes(day_slice, tick_min)
                )
                total_rapid_sp_changes += daily_rapid_sp_changes[-1]

                # Reset accumulators
                day_itae = 0.0
                day_violations = 0
                day_cold_viols = 0
                day_warm_viols = 0
                day_ctrl_viols = 0
                day_unctrl_viols = 0
                day_integral_sq = 0.0
                day_ff_sum = 0.0
                day_ff_plus_int_sum = 0.0
                day_saturated = 0
                day_start_tick = tick + 1

            # Checkpoints
            current_day = tick // ticks_per_day
            for cp in checkpoints:
                cp_interval_ticks = cp.interval_days * ticks_per_day
                if (tick + 1) % cp_interval_ticks == 0 and tick > 0:
                    # Build period metrics (since last checkpoint)
                    period_slice = history[last_checkpoint_tick:tick + 1]
                    period_errors = [abs(h["room_temp"] - config.desired_c)
                                    for h in period_slice]
                    period_viols = sum(1 for e in period_errors if e > DEADBAND)
                    period_itae_val = sum(
                        (i * tick_min / 60.0) * max(0, e - DEADBAND)
                        for i, e in enumerate(period_errors)
                    )

                    # Current coefficients
                    current_coefs, current_errors = _get_coef_state(
                        pi, config.model_inputs, true_coefs, mode=config.mode
                    )

                    # Learning state for checkpoint
                    ff_a = abs(pi._ff_offset)
                    int_a = abs(pi._pi_integral)
                    denom_cp = ff_a + int_a
                    buf_cp = _mode_buf(pi, config.mode)
                    buf_max_cp = getattr(buf_cp, "_max_size", 500)

                    state = CheckpointState(
                        tick=tick,
                        day=current_day,
                        elapsed_days=(tick + 1) * tick_min / (60.0 * 24.0),
                        history=history,
                        coef_trajectory=coef_trajectory,
                        current_coefs=current_coefs,
                        true_coefs=true_coefs,
                        coef_errors=current_errors,
                        integral_rms=math.sqrt(
                            integral_sq_sum / (tick + 1)
                        ),
                        batch_count=batch_count,
                        batches_to_converge=batches_to_converge,
                        period_itae=period_itae_val,
                        period_violations=period_viols,
                        period_reversals=count_reversals(period_slice),
                        period_mae=(sum(period_errors) / len(period_errors)
                                    if period_errors else 0.0),
                        total_itae=total_itae,
                        total_violations=total_violations,
                        ff_fraction=ff_a / denom_cp if denom_cp > 0 else 0.0,
                        buffer_utilization=(
                            len(buf_cp) / buf_max_cp if buf_max_cp > 0 else 0.0
                        ),
                        pi=pi,
                    )
                    cp.callback(state)
                    last_checkpoint_tick = tick + 1
    finally:
        _freezer.stop()

    # ── Final results ────────────────────────────────────────────────

    final_coefs, final_errors = _get_coef_state(
        pi, config.model_inputs, true_coefs, mode=config.mode
    )

    # Weekly rollups
    weekly_itae = _rollup(daily_itae, 7)
    weekly_violations = _rollup(daily_violations, 7)
    weekly_reversals = _rollup(daily_reversals, 7)

    # Comfort totals
    in_deadband_total = sum(1 for h in history
                           if abs(h["room_temp"] - config.desired_c) <= DEADBAND)
    comfort_pct = in_deadband_total / n_ticks * 100.0 if n_ticks else 0.0
    ctrl_ticks_total = n_ticks - unctrl_violations
    ctrl_in_band_total = ctrl_ticks_total - ctrl_violations
    ctrl_comfort_pct = (
        ctrl_in_band_total / ctrl_ticks_total * 100.0
        if ctrl_ticks_total > 0 else 100.0
    )

    # Observation yield: hp_on / (hp_on + uncertain) — fraction of
    # non-HP-off ticks that produce usable observations
    non_off = ticks_hp_on + ticks_uncertain
    obs_yield_pct = ticks_hp_on / non_off * 100.0 if non_off > 0 else 100.0

    return FullStackResult(
        history=history,
        coef_trajectory=coef_trajectory,
        final_coefs=final_coefs,
        true_coefs=true_coefs,
        coef_errors=final_errors,
        integral_rms=math.sqrt(integral_sq_sum / n_ticks) if n_ticks else 0.0,
        total_itae=total_itae,
        total_violations=total_violations,
        total_reversals=count_reversals(history),
        batches_to_converge=batches_to_converge,
        n_batches=batch_count,
        n_ticks=n_ticks,
        daily_itae=daily_itae,
        daily_violations=daily_violations,
        daily_reversals=daily_reversals,
        daily_mae=daily_mae,
        daily_integral_rms=daily_integral_rms,
        weekly_itae=weekly_itae,
        weekly_violations=weekly_violations,
        weekly_reversals=weekly_reversals,
        checkpoint_data=checkpoint_data,
        # Comfort
        comfort_hours_pct=comfort_pct,
        ctrl_comfort_pct=ctrl_comfort_pct,
        cold_violations=cold_violations,
        warm_violations=warm_violations,
        ctrl_violations=ctrl_violations,
        unctrl_violations=unctrl_violations,
        worst_undershoot=worst_undershoot,
        worst_overshoot=worst_overshoot,
        longest_violation_streak=longest_violation_streak,
        ctrl_worst_undershoot=ctrl_worst_undershoot,
        ctrl_worst_overshoot=ctrl_worst_overshoot,
        ctrl_longest_violation_streak=ctrl_longest_violation_streak,
        hp_capacity_violations=hp_capacity_violations,
        worst_hp_capacity_error=worst_hp_capacity_error,
        longest_hp_capacity_streak=longest_hp_capacity_streak,
        daily_comfort_pct=daily_comfort_pct,
        daily_ctrl_comfort_pct=daily_ctrl_comfort_pct,
        daily_cold_violations=daily_cold_violations,
        daily_warm_violations=daily_warm_violations,
        # Learning
        daily_ff_fraction=daily_ff_fraction,
        daily_buffer_utilization=daily_buffer_utilization,
        batch_kappa=batch_kappa,
        batch_std_err_trajectory=batch_std_err_trajectory,
        # Equipment
        daily_setpoint_limited_pct=daily_setpoint_limited_pct,
        daily_rapid_sp_changes=daily_rapid_sp_changes,
        total_rapid_sp_changes=total_rapid_sp_changes,
        # Observation yield
        ticks_hp_on=ticks_hp_on,
        ticks_uncertain=ticks_uncertain,
        ticks_hp_off=ticks_hp_off,
        observation_yield_pct=obs_yield_pct,
        # Boundary estimator
        final_cal_min=(pi._head_calibration_min_heat if config.mode == "heat"
                       else pi._head_calibration_min_cool),
        final_cal_max=(pi._head_calibration_max_heat if config.mode == "heat"
                       else pi._head_calibration_max_cool),
        boundary_updates=pi._boundary_estimator.updates_applied,
        boundary_stall_count=pi._boundary_estimator.stall_count,
        boundary_last_n_obs=(pi._boundary_estimator.last_result.n_observations
                             if pi._boundary_estimator.last_result else 0),
        # Over-temp latch arming attribution (#135).  Snapshot as tuple
        # so the result is immutable and the list reference doesn't tie
        # the result to a live controller (pi GCs normally after return).
        latch_armed_events=tuple(pi._latch_armed_events),
    )


# ── Helpers ──────────────────────────────────────────────────────────────


def _mode_rls(pi, mode):
    """Active RLS model for the run's mode (cool runs learn in _rls_cool)."""
    return pi._rls_cool if mode == "cool" else pi._rls_heat


def _mode_buf(pi, mode):
    """Active observation buffer for the run's mode."""
    return pi._observation_buffer_cool if mode == "cool" else pi._observation_buffer_heat


def _snapshot_coefs(pi, batch_count, model_inputs, true_coefs, trajectory,
                    mode="heat"):
    """Take a coefficient snapshot after a batch cycle."""
    rls = _mode_rls(pi, mode)
    coef_dict = rls.get_coefficients()
    names = ["intercept", "outdoor_delta"] + [mi.name for mi in model_inputs]
    snapshot = {"batch": batch_count}
    for idx, name in enumerate(names):
        if idx < rls.n:
            snapshot[name] = coef_dict[idx]
            snapshot[f"{name}_frozen"] = rls.frozen[idx]
    br = getattr(pi, "_last_batch_result", None)
    if br is not None and br.detected_tau_diagnostics:
        for mi in model_inputs:
            diag = br.detected_tau_diagnostics.get(mi.name)
            if diag is None:
                continue
            snapshot[f"{mi.name}_tau"] = diag.tau
            snapshot[f"{mi.name}_tau_opt_raw"] = diag.tau_opt_raw
            snapshot[f"{mi.name}_beta_at_tau"] = diag.beta_at_tau
            snapshot[f"{mi.name}_bic_gain"] = diag.bic_gain
            snapshot[f"{mi.name}_bic_threshold"] = diag.bic_threshold
            snapshot[f"{mi.name}_tau_accepted"] = diag.accepted
    if br is not None and br.feature_vif:
        # feature_vif is indexed by full coef position [intercept, outdoor_delta, inputs...]
        for idx, name in enumerate(names):
            if idx < len(br.feature_vif):
                snapshot[f"{name}_vif"] = br.feature_vif[idx]
    trajectory.append(snapshot)


def _get_coef_state(pi, model_inputs, true_coefs, mode="heat"):
    """Get current coefficients and errors vs truth.

    Names are sourced from the controller's actual feature_order so any
    additions (Workstream B's room_rate, future regressors) automatically
    surface in final_coefs. Falls back to the pre-B layout for callers
    without the attribute.
    """
    rls = _mode_rls(pi, mode)
    coef_dict = rls.get_coefficients()
    names = list(getattr(pi, "_feature_order", []))
    if not names:
        names = ["intercept", "outdoor_delta"] + [mi.name for mi in model_inputs]
    current = {}
    errors = {}
    for idx, name in enumerate(names):
        if idx < rls.n:
            val = coef_dict[idx]
            current[name] = val
            if name in true_coefs:
                errors[name] = abs(val - true_coefs[name])
    return current, errors


# ── Post-fill identification quality ─────────────────────────────────────


@dataclass(frozen=True)
class PostFillId:
    """Trajectory-level identification metrics after the buffer fills.

    The intent is to distinguish "lands close once" from "stays close
    or improves" — a policy that gets β near truth at fill_day and
    drifts away by end-of-run shouldn't pass.

    Fields:
      coef:       coefficient name.
      truth:      lit-grounded true value (for synth scenarios).
      fill_day:   day of run at which buffer first reached capacity;
                  None if it never filled (sets all metrics to NaN).
      bias:       mean(β[fill_day:] − truth) — equilibrium offset.
      std:        std(β[fill_day:]) — post-fill variability.
      drift_per_day: OLS slope of β over [fill_day, end] in 1/day —
                  sign indicates direction of trend.
      converges:  |bias| < bias_tol AND std < std_tol.
      improves:   |β_end − truth| < |β_fill − truth| (strictly closer
                  to truth at the end than at the fill point).
    """

    coef: str
    truth: float
    fill_day: int | None
    bias: float
    std: float
    drift_per_day: float
    converges: bool
    improves: bool


def summarize_post_fill(
    result: "FullStackResult",
    bias_tols: dict[str, float],
    std_tols: dict[str, float],
    *,
    batch_interval_hours: float = 12.0,
) -> dict[str, PostFillId]:
    """Reduce ``coef_trajectory`` post-buffer-fill into per-coef metrics.

    Walks ``result.daily_buffer_utilization`` to find the first day
    that crossed 100% capacity; everything after that day is the
    "post-fill" trajectory we score against ``bias_tols`` /
    ``std_tols`` (typically lit-grounded — see Belsley 1980 for
    multicollinearity bands and the seasonal convergence test for
    coefficient-truth tolerances already in use).

    Args:
        result: FullStackResult with populated coef_trajectory and
                daily_buffer_utilization.
        bias_tols: per-coef threshold for ``|mean(β_post − truth)|``.
        std_tols:  per-coef threshold for ``std(β_post)``.
        batch_interval_hours: cadence of batch snapshots in
                ``coef_trajectory``; defaults to 12h.  Used to convert
                trajectory indices to day units when computing drift.

    Returns:
        Mapping ``coef_name → PostFillId``.  One entry per coefficient
        with a known truth value in ``result.true_coefs``.
    """
    out: dict[str, PostFillId] = {}
    truths = result.true_coefs
    if not truths:
        return out

    fill_day = next(
        (i for i, u in enumerate(result.daily_buffer_utilization) if u >= 0.999),
        None,
    )
    batches_per_day = 24.0 / batch_interval_hours

    for coef, truth in truths.items():
        bias_tol = bias_tols.get(coef, float("inf"))
        std_tol = std_tols.get(coef, float("inf"))

        if fill_day is None or not result.coef_trajectory:
            out[coef] = PostFillId(
                coef=coef, truth=truth, fill_day=None,
                bias=float("nan"), std=float("nan"),
                drift_per_day=float("nan"),
                converges=False, improves=False,
            )
            continue

        fill_idx = min(int(fill_day * batches_per_day),
                       len(result.coef_trajectory) - 1)
        post = result.coef_trajectory[fill_idx:]
        values = [snap.get(coef, float("nan")) for snap in post]
        # Skip entries where the snapshot didn't carry this coef.
        values = [v for v in values if not (isinstance(v, float) and v != v)]
        if len(values) < 2:
            out[coef] = PostFillId(
                coef=coef, truth=truth, fill_day=fill_day,
                bias=float("nan"), std=float("nan"),
                drift_per_day=float("nan"),
                converges=False, improves=False,
            )
            continue

        m = sum(values) / len(values)
        bias = m - truth
        var = sum((v - m) ** 2 for v in values) / max(1, len(values) - 1)
        std = math.sqrt(var)

        # OLS slope of β over post-fill segment, in 1/day.
        n = len(values)
        idx_days = [j / batches_per_day for j in range(n)]
        x_mean = sum(idx_days) / n
        y_mean = m
        num = sum((idx_days[j] - x_mean) * (values[j] - y_mean) for j in range(n))
        den = sum((idx_days[j] - x_mean) ** 2 for j in range(n))
        drift = num / den if den > 1e-12 else 0.0

        beta_at_fill = values[0]
        beta_at_end = values[-1]
        improves = abs(beta_at_end - truth) < abs(beta_at_fill - truth)

        converges = abs(bias) < bias_tol and std < std_tol

        out[coef] = PostFillId(
            coef=coef, truth=truth, fill_day=fill_day,
            bias=bias, std=std, drift_per_day=drift,
            converges=converges, improves=improves,
        )
    return out


def _count_rapid_sp_changes(history: list[dict], tick_min: float,
                            window_min: float = 30.0) -> int:
    """Count setpoint reversals within `window_min` minutes of each other.

    Rapid setpoint changes cause unnecessary IR blasts to the HP's
    thermostat.  We don't control the compressor directly, but rapid
    setpoint oscillation is undesirable behavior regardless.
    """
    window_ticks = int(window_min / tick_min)
    reversal_ticks = []
    prev_dir = 0
    for i in range(1, len(history)):
        delta = history[i]["hp_setpoint"] - history[i - 1]["hp_setpoint"]
        if delta > 0:
            d = 1
        elif delta < 0:
            d = -1
        else:
            continue
        if prev_dir != 0 and d != prev_dir:
            reversal_ticks.append(i)
        prev_dir = d

    short = 0
    for i in range(1, len(reversal_ticks)):
        if reversal_ticks[i] - reversal_ticks[i - 1] <= window_ticks:
            short += 1
    return short


def _rollup(daily: list, period: int) -> list:
    """Sum daily values into period-sized buckets."""
    result = []
    for i in range(0, len(daily), period):
        chunk = daily[i:i + period]
        if isinstance(chunk[0], int):
            result.append(sum(chunk))
        else:
            result.append(sum(chunk))
    return result


# ── Generic single-run summary printer (#50) ─────────────────────────────


def _mean(values) -> float:
    vals = [v for v in values if v is not None]
    return (sum(vals) / len(vals)) if vals else float("nan")


def print_full_stack_summary(
    result: FullStackResult,
    *,
    label: str = "",
) -> None:
    """Print a single-run summary covering coefficient evolution, comfort,
    integral convergence, FF/I balance, setpoint behavior, and learning health.

    Works on any ``FullStackResult`` and is the default report invoked by every
    scenario's ``run_*_summary`` (the registry in
    ``tests.hvac_bench.scenarios.run_summaries``). Per-scenario tables are
    layered on top of this; this is the always-on baseline.
    """
    title = f"Run summary: {label}" if label else "Run summary"
    print(f"\n{'=' * 72}")
    print(f"  {title}")
    print(f"{'=' * 72}")

    # ── Coefficient evolution ───────────────────────────────────────
    coef_keys = list(result.final_coefs.keys())
    print(f"{'Coefficient':<22}{'final':>12}{'true':>12}{'error':>12}")
    print("-" * 58)
    for k in coef_keys:
        final = result.final_coefs.get(k, 0.0)
        true = result.true_coefs.get(k, float("nan"))
        err = result.coef_errors.get(k, float("nan"))
        true_s = f"{true:>12.4f}" if not math.isnan(true) else f"{'-':>12}"
        err_s = f"{err:>12.4f}" if not math.isnan(err) else f"{'-':>12}"
        print(f"{k:<22}{final:>12.4f}{true_s}{err_s}")

    traj = result.coef_trajectory
    if traj:
        n = len(traj)
        marks = [
            ("start", 0),
            ("25%", n // 4),
            ("50%", n // 2),
            ("75%", (3 * n) // 4),
            ("end", n - 1),
        ]
        print("-" * 58)
        header = f"{'Trajectory':<22}" + "".join(f"{lbl:>12}" for lbl, _ in marks)
        print(header)
        for k in coef_keys:
            row = "".join(
                f"{traj[i].get(k, 0.0):>12.4f}" for _, i in marks
            )
            print(f"{k:<22}{row}")

    n_conv = result.batches_to_converge
    conv_s = f"{n_conv}" if n_conv is not None else "—"
    print("-" * 58)
    print(f"{'Batches to converge':<22}{conv_s:>12}    "
          f"of {result.n_batches} batches")

    # ── Comfort ──────────────────────────────────────────────────────
    print(f"\n{'Comfort':<22}")
    print("-" * 58)
    print(f"{'Comfort hours %':<22}{result.comfort_hours_pct:>11.2f}%")
    print(f"{'Controllable %':<22}{result.ctrl_comfort_pct:>11.2f}%")
    # Display undershoot/overshoot as signed (room - desired): undershoot
    # prints negative (room below desired), overshoot prints positive.
    print(f"{'Cold violations':<22}{result.cold_violations:>12d}    "
          f"(worst undershoot {-result.worst_undershoot:+.2f}°C, "
          f"ctrl {-result.ctrl_worst_undershoot:+.2f}°C)")
    print(f"{'Warm violations':<22}{result.warm_violations:>12d}    "
          f"(worst overshoot {result.worst_overshoot:+.2f}°C, "
          f"ctrl {result.ctrl_worst_overshoot:+.2f}°C)")
    print(f"{'Ctrl/Unctrl viols':<22}"
          f"{result.ctrl_violations:>5d} / {result.unctrl_violations:<5d}")
    print(f"{'Longest streak':<22}{result.longest_violation_streak:>12d}    "
          f"ticks outside deadband (ctrl "
          f"{result.ctrl_longest_violation_streak:d})")
    if result.hp_capacity_violations > 0:
        print(f"{'HP capacity-limited':<22}"
              f"{result.hp_capacity_violations:>12d}    "
              f"violations (worst {result.worst_hp_capacity_error:+.2f}°C, "
              f"longest streak {result.longest_hp_capacity_streak:d} ticks)")

    # ── Integral & FF/I balance (early vs late means) ───────────────
    daily_rms = result.daily_integral_rms
    daily_ff = result.daily_ff_fraction
    n_days = len(daily_rms)
    window = max(1, min(7, n_days // 4)) if n_days else 0
    print(f"\n{'Convergence':<22}")
    print("-" * 58)
    print(f"{'Total ITAE':<22}{result.total_itae:>12.2f}")
    print(f"{'Total reversals':<22}{result.total_reversals:>12d}")
    print(f"{'Integral RMS':<22}{result.integral_rms:>12.4f}")
    if n_days:
        early_rms = _mean(daily_rms[:window])
        late_rms = _mean(daily_rms[-window:])
        early_ff = _mean(daily_ff[:window]) if daily_ff else float("nan")
        late_ff = _mean(daily_ff[-window:]) if daily_ff else float("nan")
        print(f"{f'  daily RMS first {window}d':<22}{early_rms:>12.4f}")
        print(f"{f'  daily RMS last {window}d':<22}{late_rms:>12.4f}")
        if not math.isnan(early_ff):
            print(f"{f'FF fraction first {window}d':<22}{early_ff:>12.4f}")
            print(f"{f'FF fraction last {window}d':<22}{late_ff:>12.4f}")

    # ── Setpoint behavior ────────────────────────────────────────────
    sp_lim = result.daily_setpoint_limited_pct
    if sp_lim:
        print(f"\n{'Setpoint behavior':<22}")
        print("-" * 58)
        print(f"{'Saturation % (mean)':<22}{_mean(sp_lim):>11.2f}%")
        print(f"{'Saturation % (max)':<22}{max(sp_lim):>11.2f}%")
        print(f"{'Rapid SP changes':<22}{result.total_rapid_sp_changes:>12d}")

    # ── Boundary estimator ──────────────────────────────────────────
    print(f"\n{'Boundary estimator':<22}")
    print("-" * 58)
    print(f"{'Final cal band (°C)':<22}"
          f"{result.final_cal_min:>+6.2f} .. {result.final_cal_max:<+6.2f}")
    print(f"{'Updates / stalls':<22}"
          f"{result.boundary_updates:>5d} / {result.boundary_stall_count:<5d}    "
          f"(last sweep n={result.boundary_last_n_obs})")
    print(f"{'Observation yield %':<22}{result.observation_yield_pct:>11.2f}%    "
          f"(on={result.ticks_hp_on}, unc={result.ticks_uncertain}, "
          f"off={result.ticks_hp_off})")

    # ── Learning health ─────────────────────────────────────────────
    if result.batch_kappa:
        print(f"\n{'Learning health':<22}")
        print("-" * 58)
        if result.batch_kappa:
            print(f"{'κ first / last':<22}"
                  f"{result.batch_kappa[0]:>11.2f} / "
                  f"{result.batch_kappa[-1]:<11.2f}")
        if result.daily_buffer_utilization:
            print(f"{'Buffer fill (final)':<22}"
                  f"{result.daily_buffer_utilization[-1]:>11.1%}")
