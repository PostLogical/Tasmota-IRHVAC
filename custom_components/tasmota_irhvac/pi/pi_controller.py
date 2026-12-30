"""Vendor-agnostic PI + feedforward controller for IRHVAC climate entities.

Pure computation — the controller never publishes MQTT or writes HA state.
climate.py owns all I/O: it calls PI methods that return bool (True = send
needed), then decides whether to call send_ir().

Composed object (not a mixin). The climate entity creates a PIController instance
and calls its hook methods at the appropriate points. This avoids MRO issues
and minimizes changes to the upstream-derived climate.py.
"""

from __future__ import annotations

import dataclasses
import logging
import time
from collections import deque
from datetime import datetime, timedelta, timezone
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from homeassistant.core import CALLBACK_TYPE, Event, EventStateChangedData, HomeAssistant, State

    from ..climate import TasmotaIrhvac
    from .event_log import EventLogWriter

from homeassistant.components.climate.const import HVACMode
from homeassistant.const import STATE_ON, STATE_UNAVAILABLE, STATE_UNKNOWN, UnitOfTemperature
from homeassistant.core import callback
from homeassistant.helpers import entity_registry as er
from homeassistant.helpers.dispatcher import async_dispatcher_send
from homeassistant.helpers.restore_state import ExtraStoredData
from homeassistant.helpers.event import (
    async_call_later,
    async_track_state_change_event,
    async_track_time_change,
)
from homeassistant.util import dt as dt_util
from homeassistant.util.unit_conversion import TemperatureConverter

import math

from .batch_learning import WLS_FIT_RATE_CEILING, BatchResult, BufferAddResult, CollinearGroup, DiversityAwareBuffer, HourlyResidualPattern, LagTauDiagnostic, Observation, analyze_residuals_by_hour, build_feature_vector_from_raw, compute_belsley_diagnostics, fuse_batch_greybox, is_fit_eligible, is_railed_tau, weighted_least_squares, weighted_least_squares_rate, compare_and_report, compute_blended_update
from .greybox_buffer import GreyboxBuffer
from .greybox_observer import (
    GreyboxBridgeResult,
    GreyboxResult,
    PriorState,
    find_solar_entity,
    fit_greybox,
    greybox_to_beta,
    log_greybox_result,
    promote_posterior,
)
from .health_checks import AnomalyEvent, CUSUM_COOLDOWN_SEC, CUSUM_H_HAWKINS, CUSUM_K_HAWKINS, CUSUM_WARMUP_N, CUSUM_WINDOW_S, LatchArmedEvent, LatchArmingTrigger, MIN_EVENT_DURATION_SEC, SelfStartingCusumState, obs_input_reading, repair_qualifies, update_self_starting_cusum

from ..const import (
    ATTR_DESIRED_TEMP,
    ATTR_FF_OFFSET,
    ATTR_HP_SETPOINT,
    ATTR_PI_INTEGRAL,
    CONF_OUTDOOR_TEMP_SENSOR,
    CONF_PI_DEADBAND,
    CONF_PI_ENABLED,
    CONF_PI_INTERCEPT_SEED_COOL,
    CONF_PI_INTERCEPT_SEED_HEAT,
    CONF_PI_OUTDOOR_SEED_COOL,
    CONF_PI_OUTDOOR_SEED_HEAT,
    CONF_PI_OUTDOOR_SEED_CLAMP_MAX,
    CONF_PI_OUTDOOR_SEED_CLAMP_MIN,
    CONF_PI_IMC_LAMBDA,
    CONF_PI_KD,
    CONF_PI_SENSOR_FILTER_TAU,
    CONF_PI_KD_FILTER_N,
    CONF_PI_KI,
    CONF_PI_KP,
    CONF_PI_TICK_FALLBACK,
    CONF_PI_MODEL_INPUTS,
    CONF_PI_RESPONSE_LAG,
    CONF_PI_SETPOINT_HOLD,
    CONF_PI_SETPOINT_WEIGHT,
    CONF_PI_SMITH_ENABLED,
    CONF_PI_AUTO_PERTURB_ENABLED,
    CONF_PI_AUTO_PERTURB_WINDOW_START,
    CONF_PI_AUTO_PERTURB_WINDOW_END,
    CONF_PI_AUTO_PERTURB_RESEARCH_MODE,
    CONF_CUSUM_OVERTEMP_ARMING_ENABLED,
    CONF_PI_BATCH_WLS_ENABLED,
    CONF_PI_FF_ENABLED,
    CONF_PI_HP_CAPACITY_PROFILE,
    CONF_PI_PLANT_ID_ENABLED,
    CONF_PI_TAU_ESTIMATE,
    DEFAULT_CUSUM_OVERTEMP_ARMING_ENABLED,
    DEFAULT_OVERTEMP_REGIME_ENTER_C,
    DEFAULT_OVERTEMP_REGIME_EXIT_C,
    DEFAULT_OVERTEMP_REGIME_RATE_THRESHOLD_C_PER_MIN,
    DEFAULT_PATH4_SUSTAINED_MINUTES,
    DEFAULT_PATH4_SUSTAINED_OVERTEMP_C,
    HP_ESTIMATED_HYSTERESIS_C,
    CONF_SUPPLEMENTAL_DELIVERING_ENTITY,
    CONF_SUPPLEMENTAL_FAILURE_ENTITY,
    SENSOR_SILENCE_CONTROL_S,
    SENSOR_SILENCE_LEARNING_S,
    DEFAULT_PI_BATCH_WLS_ENABLED,
    DEFAULT_PI_DEADBAND,
    DEFAULT_PI_ENABLED,
    DEFAULT_PI_FF_ENABLED,
    DEFAULT_PI_INTERCEPT_SEED_COOL,
    DEFAULT_PI_INTERCEPT_SEED_HEAT,
    DEFAULT_PI_OUTDOOR_SEED_COOL,
    DEFAULT_KAPPA_THRESHOLD,
    UNLOCK_TSTAT_THRESHOLD,
    DEFAULT_PI_OUTDOOR_SEED_HEAT,
    DEFAULT_PI_OUTDOOR_SEED_CLAMP_MAX,
    DEFAULT_PI_OUTDOOR_SEED_CLAMP_MIN,
    DEFAULT_PI_IMC_LAMBDA,
    DEFAULT_PI_KD,
    DEFAULT_PI_SENSOR_FILTER_TAU,
    DEFAULT_PI_KD_FILTER_N,
    DEFAULT_PI_KI,
    DEFAULT_PI_KP,
    DEFAULT_PI_HP_CAPACITY_PROFILE,
    DEFAULT_PI_PLANT_ID_ENABLED,
    MIN_PI_KI,
    DEFAULT_PI_TICK_FALLBACK,
    DEFAULT_PI_RESPONSE_LAG,
    DEFAULT_PI_SETPOINT_HOLD,
    DEFAULT_PI_SETPOINT_WEIGHT,
    DEFAULT_PI_SMITH_ENABLED,
    DEFAULT_PI_TAU_ESTIMATE,
    DEFAULT_TAU_FAST_SEED,
    DEFAULT_TAU_SLOW_SEED,
    SIGNAL_PI_BATCH_COMPLETE,
)

from .rls_model import RLSModel
from .pi_stored_data import PIExtraStoredData
from .feedback_strength import FeedbackStrength, data_trust
from .model_input_manager import (
    FeatureLayout,
    FeatureSpec,
    ModelInputManager,
    TOD_FEATURE_NAMES,
)
from .snapshot import (
    Alert,
    AnomalyDetectedPayload,
    AutoPerturbStatePayload,
    BatchCoeff,
    BatchLearningSnapshot,
    BatchRunPayload,
    BatchSkippedPayload,
    BoundaryUpdatePayload,
    BufferResetPayload,
    ControllerConfig,
    ControllerReloadPayload,
    CorrelatedPair,
    DiagnosticsBundle,
    DriftCoefficient,
    DriftDetection,
    FFContribution,
    FFContributionsSnapshot,
    GreyboxBatchPayload,
    GreyboxSnapshot,
    HealthSnapshot,
    LagFilterSnapshot,
    LagFilterState,
    LagTauDiagnostic as LagTauDiagnosticSnapshot,
    LatchArmedPayload,
    LearningSnapshot,
    LearningSuppressionChangePayload,
    LearningSuppressionSnapshot,
    MaturityGatePayload,
    ModeChangePayload,
    MulticollinearityStats,
    ObservationBufferSnapshot,
    ObservationContext,
    PerformanceSnapshot,
    ResidualPattern,
    RLSModelSnapshot,
    SetpointChangeUserPayload,
    TickEvent,
    TickEventKind,
    TickEventPayload,
    TickOutput,
    UnlockEvaluationRecord,
)
from .health_checks import (
    check_comfort,
    check_room_sensor,
    check_feature_diversity,
    check_ff_confidence,
    check_integral,
    check_intercept_drift,
    check_model_drift,
    check_slope_drift,
)
from .performance_metrics import PerformanceMetrics
from .auto_perturbation import AutoPerturbation, PerturbState
from .ref_governor import ChatterMonitor, QRefBiaser, ReferenceGovernor
from .boundary_estimator import BoundaryEstimator
from .cusum_probe import CusumTriggeredProbe
from .probe_classifier import (
    DEFAULT_MIN_HP_OFF_OBSERVATIONS,
    ProbeAnalysis,
    analyze_probe,
    predict_idle_rate_greybox,
    predict_idle_rate_wls,
)
from .probe_history import ProbeHistory, ProbeOutcome
from .regime_probe import ProbeState, RegimeProbe
from .smith_predictor import SmithPredictor
from .sensor_liveness import SensorLiveness
from .supplemental_controller import SupplementalController
from .plant_identifier import PlantIdentifier
from .plant_model import GainUpdate

_LOGGER = logging.getLogger(__name__)


def _compute_prior_run_age_s(saved_at_wallclock: str, now: datetime) -> float | None:
    """Seconds between `saved_at_wallclock` (ISO-8601 UTC) and ``now``, or None.

    Returns None when the input is empty (legacy stored data without the
    field) or unparseable. Negative ages (clock skew) are clamped to 0.

    ``now`` is injected (rather than calling ``dt_util.utcnow()`` here) so
    bench tests that inject a sim-coherent ``utcnow`` into ``PIController``
    get a sim-coherent age. See ``PIController.__init__`` ``utcnow`` arg.
    """
    if not saved_at_wallclock:
        return None
    try:
        prior = datetime.fromisoformat(saved_at_wallclock)
    except ValueError:
        return None
    if prior.tzinfo is None:
        prior = prior.replace(tzinfo=timezone.utc)
    return max(0.0, (now - prior).total_seconds())


# Local wall-clock hours at which batch WLS analysis fires.  Single source
# of truth — production wires this into ``async_track_time_change`` in
# ``schedule_batch_analysis`` below; the bench's ``full_stack_runner``
# imports it so changes here propagate to bench fidelity automatically.
BATCH_WLS_HOURS: tuple[int, ...] = (7, 19)

# Greybox is gated to weekly cadence within the unified batch-analysis
# tick. WLS keeps the 12h cadence (operational dynamics benefit from
# intra-day refresh); greybox identifies structural building params on
# weeks-to-months timescales, so weekly is lit-canonical (CTSM-R, Sodja,
# Yi 2019). 6.5d (vs exactly 7d) ensures the first 12h batch tick on the
# 7th day fires; the half-day buffer absorbs clock-drift / startup-timing
# edge cases.
GREYBOX_MIN_INTERVAL_SECONDS: float = 7.0 * 24 * 3600.0

# |room_temp_rate| ceiling (°C/min) for the obs_integral_settled flag — a
# compound *live-rate* settledness check on the current-tick rate (not an
# observation's stored room_rate). Distinct question from FF-fit eligibility
# (WLS_FIT_RATE_CEILING); it happens to share the 0.02 pre-B literal but is
# named separately so the two cannot be accidentally coupled.
SETTLED_LIVE_RATE_CEILING: float = 0.02


# Source name of the zone's own temperature sensor in the liveness tracker.
_ROOM = "room"


def _not_recorded(reason: str) -> BufferAddResult:
    return BufferAddResult(
        admitted=False, rejection_reason=reason, candidate_score=None,
        evicted_timestamp=None, min_incumbent_score=None, policy_name="",
    )


class PIController:
    """PI + feedforward temperature controller for IRHVAC climate entities.

    Pure computation — never publishes MQTT or writes HA state. Methods return
    bool (True = new setpoint ready, caller should send IR).

    Usage in climate entity:
        __init__:           self._pi = PIController(self, config)
        async_added_to_hass:     await self._pi.async_added_to_hass(old_state)
        async_will_remove:       self._pi.async_will_remove_from_hass()
        async_set_temperature:   send = await self._pi.set_temperature(temp, hvac_mode)
        on_remote_change:        send = await self._pi.on_remote_change(reported_temp)
        sensor_changed:          send = await self._pi.sensor_changed(was_none)
        pi_tick:                 send = await self._pi.pi_tick()
        _get_ir_temp:            return self._pi.get_ir_temp()
        extra_state_attributes:  attrs.update(self._pi.get_extra_state_attributes())
        hvac_modes:              return self._pi.filter_hvac_modes(modes)
        async_set_hvac_mode:     if self._pi.should_reject_hvac_mode(mode): return
        async_write_ha_state:    self._pi.fire_dispatcher()

    Vendor subclasses use: pi_pause(), pi_resume(), pi_reset_integral()
    """

    # Health check thresholds
    HEALTH_COMFORT_WARN: float = 1.1        # °C error (~2°F)
    HEALTH_COMFORT_CRIT: float = 1.7        # °C error (~3°F)
    HEALTH_INTEGRAL_WARN: float = 2.0       # |ki × integral| correction in °C
    HEALTH_INTERCEPT_WARN: float = 1.0      # RLS intercept drift
    HEALTH_SLOPE_DRIFT_PCT: float = 30.0    # % drift from configured ff slope
    HEALTH_SLOPE_DRIFT_FLOOR: float = 0.05  # minimum absolute drift to trigger
    HEALTH_FEATURE_DIVERSITY_MIN: float = 0.05   # 5% activity floor per feature
    HEALTH_FEATURE_DIVERSITY_MIN_OBS: int = 100   # don't fire until enough data

    def __init__(
        self,
        entity: TasmotaIrhvac,
        config: dict[str, Any],
        *,
        kappa_threshold: float = DEFAULT_KAPPA_THRESHOLD,
        monotonic: Callable[[], float] = time.monotonic,
        utcnow: Callable[[], datetime] = dt_util.utcnow,
        skip_tick_output: bool = False,
    ) -> None:
        """Initialize PI controller.

        Args:
            entity: The climate entity this controller is attached to.
            config: Merged config dict (entry.data + entry.options).
            kappa_threshold: Batch WLS condition-number ceiling above which
                a recommendation is rejected. Bench-only test seam — production
                should always use the default. Not a user-facing config key.
            monotonic: Monotonic clock provider — defaults to ``time.monotonic``.
                Bench injects ``lambda: adapter._sim_clock`` for sim-coherent
                monotonic time. freezegun does NOT patch ``time.monotonic``
                (only ``time.time`` and ``datetime.now``), so this is the
                explicit injection seam. Tests that need to fix monotonic
                should pass ``monotonic=`` at construction or override
                ``pi._monotonic`` post-construction; do NOT use module-level
                ``mock.patch("time.monotonic")`` — those patches don't reach
                the controller's bound callable.
            utcnow: UTC wall-clock provider — defaults to ``dt_util.utcnow``.
                Bench injects ``lambda: _SIM_EPOCH + timedelta(seconds=adapter._sim_clock)``
                for sim-coherent wall-clock time. ``dt_util.utcnow`` is a
                ``functools.partial(datetime.now, UTC)`` constructed at HA
                import time, which captures ``datetime.now`` by reference
                before freezegun's monkey-patch installs. The result:
                ``freeze_time(...)`` does NOT intercept ``dt_util.utcnow()``
                (it only catches direct ``datetime.now()`` calls). The
                controller's CUSUM-cooldown timer and ISO-timestamp writes
                rely on this seam — without injection, bench scenarios
                that run 8 sim-hours in 2 wall-seconds see a 30-min
                wall-clock cooldown that effectively never lifts within
                the run. Tests that need to fix UTC should pass
                ``utcnow=`` at construction or override ``pi._utcnow_fn``
                post-construction.
            skip_tick_output: Bench-only seam.  When True, ``fire_dispatcher``
                returns immediately without constructing a ``TickOutput`` or
                publishing via the coordinator.  TickOutput construction is
                hot (per-tick buffer-snapshot leverage scores etc.); long
                full_stack bench runs don't read it, and skipping reclaims
                substantial wall time at fine cadences.  Production should
                always leave this False — it disables the observability
                surface that the HA dispatcher / event log consume.
        """
        self._entity = entity
        self._kappa_threshold: float = float(kappa_threshold)
        self._monotonic: Callable[[], float] = monotonic
        self._utcnow_fn: Callable[[], datetime] = utcnow
        self._skip_tick_output: bool = bool(skip_tick_output)
        self._log_prefix: str = ""  # set in async_added when entity_id is known

        # Convert entity temp limits to °C for internal PI math
        self._min_temp_c: float = TemperatureConverter.convert(
            entity._min_temp, entity._attr_temperature_unit, UnitOfTemperature.CELSIUS
        )
        self._max_temp_c: float = TemperatureConverter.convert(
            entity._max_temp, entity._attr_temperature_unit, UnitOfTemperature.CELSIUS
        )

        # PID controller config
        self._pi_enabled: bool = config.get(CONF_PI_ENABLED, DEFAULT_PI_ENABLED)
        self._pi_kp_config: float = config.get(CONF_PI_KP, DEFAULT_PI_KP)
        # Schema enforces ki >= MIN_PI_KI for new configs; this clamp catches
        # legacy entries persisted under older schemas where ki=0 was allowed.
        # ki=0 (P-only) breaks anti-windup, FF correction, and bumpless transfer
        # by design; surface the override loudly and fall back to the default.
        ki_raw = config.get(CONF_PI_KI, DEFAULT_PI_KI)
        if ki_raw < MIN_PI_KI:
            _LOGGER.warning(
                "%spi_ki=%s below minimum %s — using default %s. "
                "Re-tune in options. (P-only is not supported; toggle "
                "pi_enabled to disable PI control entirely.)",
                self._log_prefix, ki_raw, MIN_PI_KI, DEFAULT_PI_KI,
            )
            ki_raw = DEFAULT_PI_KI
        self._pi_ki_config: float = ki_raw
        self._pi_kd: float = config.get(CONF_PI_KD, DEFAULT_PI_KD)
        self._pi_kd_filter_n: float = config.get(CONF_PI_KD_FILTER_N, DEFAULT_PI_KD_FILTER_N)
        self._sensor_filter_tau: float = config.get(
            CONF_PI_SENSOR_FILTER_TAU, DEFAULT_PI_SENSOR_FILTER_TAU
        )  # Low-pass filter τ on room temperature (seconds). 0 = disabled.
        self._smith_enabled: bool = config.get(CONF_PI_SMITH_ENABLED, DEFAULT_PI_SMITH_ENABLED)
        self._greybox_blending_enabled: bool = config.get("pi_greybox_blending", False)
        # Runtime subsystem toggles — config provides initial defaults,
        # persisted state (ExtraStoredData) overrides on restore,
        # set_subsystem service toggles at runtime.
        self._control_active: bool = True
        self._pi_ff_enabled: bool = config.get(CONF_PI_FF_ENABLED, DEFAULT_PI_FF_ENABLED)
        self._pi_batch_wls_enabled: bool = config.get(
            CONF_PI_BATCH_WLS_ENABLED, DEFAULT_PI_BATCH_WLS_ENABLED)
        self._pi_plant_id_enabled: bool = config.get(
            CONF_PI_PLANT_ID_ENABLED, DEFAULT_PI_PLANT_ID_ENABLED)
        # HP capacity profile name — feeds greybox 3-state fit. "unknown" = flat
        # curve (legacy constant-k_c behavior). Validated against registry by
        # config_flow's SelectSelector; an unrecognized name (e.g. from an
        # older YAML import) falls back to "unknown" via capacity_profiles.get_profile.
        self._pi_hp_capacity_profile: str = str(config.get(
            CONF_PI_HP_CAPACITY_PROFILE, DEFAULT_PI_HP_CAPACITY_PROFILE))
        self._SETPOINT_HOLD_SECONDS: float = float(
            config.get(CONF_PI_SETPOINT_HOLD, DEFAULT_PI_SETPOINT_HOLD)
        )
        self._pi_tick_fallback: float = config.get(CONF_PI_TICK_FALLBACK, DEFAULT_PI_TICK_FALLBACK)

        # Plant identification + IMC gain scheduling.
        # CONF_PI_TAU_ESTIMATE is deprecated — kept only as an enable flag
        # (>0 = IMC on, 0 = manual Kp/Ki).  The numeric value is no longer
        # used as a τ seed; conservative internal defaults are used instead.
        imc_enabled = config.get(
            CONF_PI_TAU_ESTIMATE, DEFAULT_PI_TAU_ESTIMATE
        ) > 0
        self._plant_id = PlantIdentifier(
            tau_fast_seed=DEFAULT_TAU_FAST_SEED,
            tau_slow_seed=DEFAULT_TAU_SLOW_SEED,
            response_lag=config.get(CONF_PI_RESPONSE_LAG, DEFAULT_PI_RESPONSE_LAG),
            imc_lambda=config.get(CONF_PI_IMC_LAMBDA, DEFAULT_PI_IMC_LAMBDA),
            enabled=imc_enabled,
        )

        # Smith predictor for dead-time compensation.
        # Requires IMC (tau > 0) AND pi_smith_enabled=true.
        self._smith: SmithPredictor | None = None
        if self._plant_id.enabled and self._smith_enabled:
            self._smith = SmithPredictor(
                tau=self._plant_id.plant.tau_fast.value,
                lag=self._plant_id.response_lag,
            )

        # Auto-perturbation for plant identification (Layer 2.5).
        self._auto_perturb = AutoPerturbation(
            enabled=config.get(CONF_PI_AUTO_PERTURB_ENABLED, False),
            window_start=config.get(CONF_PI_AUTO_PERTURB_WINDOW_START),
            window_end=config.get(CONF_PI_AUTO_PERTURB_WINDOW_END),
            research_mode=config.get(CONF_PI_AUTO_PERTURB_RESEARCH_MODE, False),
        )

        # Chatter detection + reference-side quantization defense.
        # Replaces q-feedback's integrator-corrupting approach with a
        # supervisor that watches HP-change events and nudges the
        # effective reference when chatter is detected. See ref_governor.py
        # for lit citations.
        self._chatter_monitor = ChatterMonitor()
        self._ref_governor = ReferenceGovernor(
            engage_bumpless=config.get("pi_supervisor_engage_bumpless", True),
            relax_bumpless=config.get("pi_supervisor_relax_bumpless", True),
            release_bumpless=config.get("pi_supervisor_release_bumpless", True),
        )
        # Supervisor "kind" selector — "qref" (default, q_feedback's
        # mechanism applied through reference channel, integrator-clean) or
        # "governor" (legacy engage/release lifecycle from earlier session).
        # qref is the production default as of this release; "governor" kept
        # as an opt-in fallback. See project_qref_session_2026_05_18 memory.
        self._supervisor_kind: str = config.get("pi_supervisor_kind", "qref")
        # qref defaults are the aggressive mode-aware config validated on 5
        # bench scenarios (winter/summer/shoulder/april_25/cold_steady).
        self._qref_biaser = QRefBiaser(
            gain=config.get("pi_supervisor_qref_gain", 1.0),
            ema_alpha=config.get("pi_supervisor_qref_ema_alpha", 0.2),
            max_bias_c=config.get("pi_supervisor_qref_max_bias_c", 0.45),
            max_bias_up_c=config.get("pi_supervisor_qref_max_bias_up_c", None),
            max_bias_down_c=config.get("pi_supervisor_qref_max_bias_down_c", None),
            decay_alpha=config.get("pi_supervisor_qref_decay_alpha", 0.2),
        )
        # When True, qref only biases inside the in-deadband region (controller
        # is settled near desired). False (default) lets bias act during
        # transients — surprisingly improves recovery overshoot because the
        # persistent bias firmly locks HP at saturation during disturbance
        # response (see qref_sweep.py winter_typical).
        self._supervisor_qref_require_in_deadband: bool = config.get(
            "pi_supervisor_qref_require_in_deadband", False,
        )
        # Mode-aware asymmetric caps (comfort-direction semantics). Heating
        # mode: tolerable=warmer (positive bias), uncomfortable=cooler.
        # Cooling: inverse. Defaults reflect "warmer by 0.5°C tolerable, cooler
        # by 0.3°C uncomfortable" in heating; flip applies in cooling. Caller
        # may override to None to fall back to symmetric max_bias_c.
        self._qref_tolerable_cap: float | None = config.get(
            "pi_supervisor_qref_tolerable_cap_c", 0.5,
        )
        self._qref_uncomfortable_cap: float | None = config.get(
            "pi_supervisor_qref_uncomfortable_cap_c", 0.3,
        )
        # Effective desired_c the inner PI tracked on the most recent tick
        # (= r_user + auto_perturb_offset + supervisor_nudge_c). Surfaced
        # in TickOutput for debug bundles; None until first tick.
        self._last_effective_desired_c: float | None = None
        # DEPRECATED — q_feedback violates Tarbouriech-Zaccarian small-signal
        # preservation (integrator-corrupting) and is empirically dominated
        # by the qref supervisor on all bench scenarios. Default False as of
        # this release; the code path is preserved for opt-in fallback during
        # the production transition. To be removed in a future release once
        # qref is field-validated. See project_qref_session_2026_05_18 memory.
        self._q_feedback_enabled: bool = config.get(
            "pi_q_feedback_enabled", False,
        )
        # Master enable for the reference-governor supervisor. When False,
        # supervisor never runs (no chatter monitoring, no nudge, no
        # integral adjustments). Used for A/B testing against q-feedback-
        # only and no-defense baselines.
        self._supervisor_enabled: bool = config.get(
            "pi_supervisor_enabled", True,
        )

        # Active probing for HP contribution regime boundary (Layer 3).
        # Detects sensor calibration mismatch between our sensor and HP's
        # internal sensor by briefly forcing HP to min and observing room_rate.
        self._regime_probe = RegimeProbe(
            enabled=config.get(CONF_PI_AUTO_PERTURB_ENABLED, False),
        )

        # CUSUM-triggered probe (Probe A, #138).  Default OFF — wiring
        # in place but observability-first: produces ProbeAnalysis on
        # CUSUM alarm, no action routing (latch / setpoint nudge) yet.
        # Enable via config ``pi_cusum_probe_enabled`` for bench /
        # bench-validation runs.  Per [[project-138-phase2-decisions]]:
        # the probe DEPOSIT is the load-bearing scientific contribution
        # per Forssell-Ljung; classifier verdict drives action mapping
        # in a follow-up commit.
        self._cusum_probe_enabled: bool = config.get(
            "pi_cusum_probe_enabled", False,
        )
        self._cusum_probe = CusumTriggeredProbe(
            enabled=self._cusum_probe_enabled,
        )
        self._last_probe_analysis: ProbeAnalysis | None = None
        # Comfort band (°C) used by the pre-probe safety check: we
        # refuse to take HP-off action that would push room temp past
        # ``desired ± comfort_band`` at the projected probe end.  Default
        # 1°C — tight enough to protect comfort during cold-snap probes,
        # loose enough that mild-weather probes pass freely.  See
        # [[project-138-phase2-decisions]] §"Probe sizing — scales to
        # safety budget."
        self._cusum_probe_comfort_band: float = float(
            config.get("pi_cusum_probe_comfort_band", 1.0),
        )
        # Threshold for "room continued toward overtemp during HP-off
        # probe" — the load-bearing additive-detection signal.  Heating:
        # net_change > threshold means room rose (something other than
        # HP heated it).  Cooling: < -threshold (room dropped despite
        # HP-off, additive cooling source).  0.1°C corresponds to ~2σ
        # noise floor on 8-min probe windows at typical sensor noise.
        self._cusum_probe_room_rise_threshold: float = float(
            config.get("pi_cusum_probe_room_rise_threshold", 0.1),
        )
        # Per-tick flag set by the probe-action router when probe
        # analysis signals warrant latch arming.  Consumed by the
        # existing latch-arming OR-condition at the
        # ``_uncontrollable_entry_latch`` assignment site; cleared
        # after consumption (same pattern as ``_cusum_armed_this_tick``).
        self._probe_latch_arm_this_tick: bool = False
        # Cross-incident probe outcome history (Probe A, #138).
        # Each completed probe records its ANALYZE flags; pattern
        # detection (3-of-5 hp_excess_significant) drives an FF refit
        # signal exposed via ``ff_refit_recommended``.  Observability-
        # first: auto-triggering an unscheduled refit on pattern
        # detection is a follow-up.  Per
        # [[project-138-phase2-decisions]] §"Across-incident pattern
        # detection".
        self._probe_history: ProbeHistory = ProbeHistory()

        # Passive boundary estimation: detects HP on/off transition from
        # residual room_rate vs delta.  Always on — works in observe-only.
        self._boundary_estimator = BoundaryEstimator()

        # Derive effective Kp/Ki: IMC formula or manual config
        self._pi_kp: float = 0.0
        self._pi_ki: float = 0.0
        if self._plant_id.enabled:
            gains = self._plant_id.compute_gains()
            self._pi_kp = gains.kp
            self._pi_ki = gains.ki
        else:
            self._pi_kp = self._pi_kp_config
            self._pi_ki = self._pi_ki_config

        # Control parameters are stored in °C always — read directly, no conversion
        self._pi_deadband: float = config.get(CONF_PI_DEADBAND, DEFAULT_PI_DEADBAND)
        self._pi_setpoint_weight: float = config.get(CONF_PI_SETPOINT_WEIGHT, DEFAULT_PI_SETPOINT_WEIGHT)
        # Q-feedback parameters.  Upper bound 0.5 blocks real integral
        # corrections (the "bunkroom bug" where q_error=0.8 corrupted the
        # integral).  Lower bound 0.0 (continuous): 30-day full-stack sims
        # showed 0.3 caused sustained limit cycles (14-190 rev/wk) by
        # blocking q-feedback at the q_errors (0.15-0.30) needed to lock
        # onto the correct SP.  At 0.0, converges to 0-2 rev/wk within
        # 1-2 weeks.  See project_qfeedback_sweep.md.
        self._q_feedback_lower: float = 0.0
        self._q_feedback_gain: float = 0.4

        # Feedforward config — seeds are positive = warms room, negated to internal β
        self._outdoor_seed_heat: float = config.get(
            CONF_PI_OUTDOOR_SEED_HEAT, DEFAULT_PI_OUTDOOR_SEED_HEAT)
        self._outdoor_seed_cool: float = config.get(
            CONF_PI_OUTDOOR_SEED_COOL, DEFAULT_PI_OUTDOOR_SEED_COOL)
        # Intercept seeds — direct baseline offset (no negation, not directional)
        self._intercept_seed_heat: float = config.get(
            CONF_PI_INTERCEPT_SEED_HEAT, DEFAULT_PI_INTERCEPT_SEED_HEAT)
        self._intercept_seed_cool: float = config.get(
            CONF_PI_INTERCEPT_SEED_COOL, DEFAULT_PI_INTERCEPT_SEED_COOL)

        # Sensor unavailability tracking for repairs.
        # Set when outdoor_temp transitions from valid to None (not on startup).
        self._outdoor_temp_unavailable_since: float | None = None
        self._init_time: float = self._monotonic()

        # Learning suppression state (manual service + model input suppress_learning flags)
        self._manual_ff_suppress: bool = False
        self._manual_ff_suppress_reason: str = ""
        self._disturbance_suppress_active: bool = False
        self._disturbance_active_suppressors: list[str] = []

        # PI controller state
        # _desired_temp is in entity unit (system); _hp_setpoint is always °C (for IR)
        self._desired_temp: float | None = entity._attr_target_temperature
        self._vendor_precision: float = entity._temp_precision or 1.0
        # hp_setpoint is always in °C. The first PI tick will round to vendor
        # precision. No init rounding needed — the 18.889 mismatch bug is
        # prevented by climate.py's state-diff echo classification, not by
        # rounding the stored setpoint.
        self._hp_setpoint: float | None = (
            TemperatureConverter.convert(
                entity._attr_target_temperature,
                entity._attr_temperature_unit,
                UnitOfTemperature.CELSIUS,
            )
            if entity._attr_target_temperature is not None
            else None
        )
        self._pi_integral: float = 0.0
        self._ff_offset: float = 0.0
        self._pi_tick_running: bool = False
        # `None` = no setpoint change has happened yet → hold check is bypassed.
        # Distinct from 0.0 (which under monotonic-time would be the moment after
        # boot, ambiguous). Reset to `None` by supplemental-override resets so
        # the next change isn't held.
        self._last_setpoint_change_time: float | None = None
        # Why this tick must not be learned from, or None.
        self._learning_block: str | None = None
        self._ff_settled_ticks: int = 0
        self._sensor_unavailable: bool = False
        self._sensor_recovery_pending: bool = False
        self._recovery_check_needed: bool = False
        # Controller-side room-temp tracking (independent of climate.py's
        # `_attr_current_temperature`, which keeps a stale value during sensor
        # blips for HA UI continuity). `_room_temp_c` is set from our own
        # `_async_room_temp_changed` listener; reads must go through
        # `_read_room_temp_celsius()` so the freshness flag is honored.
        self._room_temp_c: float | None = None
        self._room_sensor_unavailable: bool = False
        self._room_temp_unsub: CALLBACK_TYPE | None = None
        self._input_unsubs: list[CALLBACK_TYPE] = []
        # Proof that the room sensor, and any other room's sensor used as an
        # input, is alive.  Observations wait in here until they are proven.
        self._liveness = SensorLiveness(SENSOR_SILENCE_LEARNING_S)
        # Other values of those sensors: entity_id → sources it speaks for.
        self._liveness_channels: dict[str, set[str]] = {}
        self._room_silent: bool = False
        self._pi_paused: bool = False
        self._pi_last_tick_time: float = 0.0
        self._pi_timer_unsub: CALLBACK_TYPE | None = None
        self._pi_timer_callback: Callable[[datetime], None] | None = None
        self._pi_last_error: float = 0.0
        self._pi_d_filtered: float = 0.0    # Filtered derivative term
        self._pi_last_measurement: float | None = None  # Previous temperature measurement for derivative
        self._sensor_filtered: float | None = None  # Low-pass filtered room temp (°C)
        self._last_raw_setpoint: float = float('nan')  # Pre-quantization setpoint from last tick

        # Supplemental heat source selector/override control
        supplemental_sources: list[dict[str, Any]] = config.get("pi_supplemental_sources", [])
        self._supplemental = SupplementalController(
            sources=supplemental_sources,
            deadband=self._pi_deadband,
        )

        # Sources that have put heat into the room since they were switched on.
        self._delivering_sources: set[str] = set()

        # Model inputs (replaces disturbance inputs for RLS)
        # Each: {"name": str, "entity_id": str, "seed_heat": float,
        #         "seed_cool": float, "clamp_min": float, "clamp_max": float,
        #         "lag_tau": float (seconds)}
        self._model_inputs: list[dict[str, Any]] = list(config.get(CONF_PI_MODEL_INPUTS, []))

        # Auto-generate model inputs from supplemental sources with auto_model_input=true.
        # These use the supplemental's climate entity as a binary signal (heat/cool=1, else=0).
        # The PI controller reads the entity state each tick to update the value.
        for source in supplemental_sources:
            if not source.get("input_enabled", True):
                continue
            if not source.get("auto_model_input", True):
                continue
            entity_id = source.get("entity_id", "")
            name = source.get("name", entity_id)
            # Check if user already has a manual model input for this entity
            existing = any(m.get("entity_id") == entity_id for m in self._model_inputs)
            if existing:
                _LOGGER.debug("Supplemental %s: skipping auto model input (manual input exists)", name)
                continue
            self._model_inputs.append({
                "name": f"{name} (auto)",
                "entity_id": entity_id,
                "seed_heat": float(source.get("seed_heat", 3.0)),
                "seed_cool": float(source.get("seed_cool", 3.0)),
                "lag_tau": 0,
                "suppress_learning": True,  # Learning deferred per research
                "_auto_supplemental": True,  # Internal flag for filtering
            })
        # Configured lags, kept because confirmed detections overwrite
        # ``m_input["lag_tau"]`` in place; a reset needs the originals back.
        # Batch learning fits each input at this lag, so the key must exist.
        for m in self._model_inputs:
            m.setdefault("lag_tau", 0.0)
        self._configured_lag_taus: list[float] = [
            float(m.get("lag_tau", 0) or 0) for m in self._model_inputs
        ]
        # ── Feature layout: single source of truth for vector structure ──
        # Convention: user-facing seeds are positive for "warms room".
        # Internal β = -seed (HP backs off when source warms room).
        # Intercept is not directional — stored as-is.
        # Feature scales = expected σ of each feature (van der Sluis 1969,
        # Haykin Adaptive Filter Theory §13). Normalize features to O(1)
        # for balanced P-matrix conditioning and learning rates.
        thermal_clamp_min = config.get(CONF_PI_OUTDOOR_SEED_CLAMP_MIN, DEFAULT_PI_OUTDOOR_SEED_CLAMP_MIN)
        thermal_clamp_max = config.get(CONF_PI_OUTDOOR_SEED_CLAMP_MAX, DEFAULT_PI_OUTDOOR_SEED_CLAMP_MAX)
        beta_clamp = (-thermal_clamp_max, -thermal_clamp_min)
        specs: list[FeatureSpec] = [
            FeatureSpec(
                name="intercept", role="intercept",
                seed_heat=self._intercept_seed_heat,
                seed_cool=self._intercept_seed_cool,
                clamp=None, scale=1.0, frozen_at_init=False,
            ),
            FeatureSpec(
                name="outdoor_delta", role="outdoor_delta",
                seed_heat=-self._outdoor_seed_heat,
                seed_cool=-self._outdoor_seed_cool,
                clamp=beta_clamp, scale=13.0, frozen_at_init=False,
            ),
        ]
        for m_input in self._model_inputs:
            clamp_min = m_input.get("clamp_min")
            clamp_max = m_input.get("clamp_max")
            # Auto-clamp: solar and heat_source inputs always warm the room,
            # so their seed-space coefficient must be ≥ 0 (β ≤ 0).
            # This matches the sign gate at feature unlock.
            role = m_input.get("input_role", "other")
            if role in ("solar", "heat_source") and clamp_min is None:
                clamp_min = 0
            # Clamps are in seed space (positive = warms room).
            # Internal β = -seed, so negate and flip.
            # Either side can be set independently; missing side → ±inf.
            mi_clamp: tuple[float, float] | None
            if clamp_min is not None or clamp_max is not None:
                seed_lo = float(clamp_min) if clamp_min is not None else -math.inf
                seed_hi = float(clamp_max) if clamp_max is not None else math.inf
                mi_clamp = (-seed_hi, -seed_lo)
            else:
                mi_clamp = None
            specs.append(FeatureSpec(
                name=m_input.get("name", f"input_{len(specs) - 2}"),
                role="model_input",
                seed_heat=-float(m_input.get("seed_heat", 0.0)),
                seed_cool=-float(m_input.get("seed_cool", 0.0)),
                clamp=mi_clamp,
                scale=float(m_input.get("typical_value", 0.5)),
                frozen_at_init=True,
            ))
        # Time-of-day sinusoidal features: automatic diurnal decorrelation.
        # Seeds=0 (no directional prior — direction depends on orientation/
        # schedule), unclamped, scale=0.7 (σ of sin/cos over 24h = 1/√2),
        # frozen at cold start (unlocks on first batch cycle).
        for tod_name in TOD_FEATURE_NAMES:
            specs.append(FeatureSpec(
                name=tod_name, role="time_of_day",
                seed_heat=0.0, seed_cool=0.0,
                clamp=None, scale=0.7, frozen_at_init=True,
            ))
        self._features = FeatureLayout(specs)

        # Legacy aliases — kept during refactor so downstream reads still work.
        # These are read-only views derived from FeatureLayout.
        self._heat_seeds = self._features.seeds("heat")
        self._cool_seeds = self._features.seeds("cool")
        self._rls_heat_clamps = self._features.clamps()
        self._rls_cool_clamps = self._features.clamps()
        self._feature_scales = self._features.scales
        self._n_model_inputs = self._features.n_inputs

        # RLS models (separate for heating and cooling)
        self._rls_heat = RLSModel(
            n_inputs=self._features.n_inputs,
            seed_coefficients=self._heat_seeds,
            coeff_clamps=self._rls_heat_clamps,
            feature_scales=self._feature_scales,
        )
        self._rls_cool = RLSModel(
            n_inputs=self._features.n_inputs,
            seed_coefficients=self._cool_seeds,
            coeff_clamps=self._rls_cool_clamps,
            feature_scales=self._feature_scales,
        )

        # Cold start: freeze features marked frozen_at_init (model inputs).
        # Intercept and outdoor_delta are always identifiable from base regression.
        for i, frozen in enumerate(self._features.frozen_mask()):
            if frozen:
                self._rls_heat.frozen[i] = True
                self._rls_cool.frozen[i] = True

        # Model input runtime state (values, lag filters, outdoor temp)
        self._inputs = ModelInputManager(
            model_inputs=self._model_inputs,
            outdoor_temp_sensor=config.get(CONF_OUTDOOR_TEMP_SENSOR),
        )

        # Health check state
        self._health_prev_desired: float | None = None
        self._health_comfort_skip: int = 0

        # Performance metrics (ITAE, CVH, FF load fraction, integral convergence)
        self._metrics = PerformanceMetrics()

        # Integral baselines for batch observation metadata + auto-perturbation.
        self._prev_integral_for_obs: float = 0.0
        self._prev_integral_for_oodb: float = 0.0

        # FF confidence (EMA-smoothed to prevent limit cycling from
        # tick-to-tick confidence changes near integer setpoint boundaries)
        self._ff_confidence: float = 1.0
        self._feedback = FeedbackStrength()

        # Conditional integration freeze: track state for edge-triggered logging.
        self._integration_frozen: bool = False

        # Over-temperature regime gate: physical-state anti-windup, hysteretic.
        # True when room is materially on the wrong side of desired for the
        # active mode (room > desired + ENTER in heat, room < desired - ENTER
        # in cool).  When active, HP forced to its idle setpoint and integrator
        # frozen via the existing skip_integration mechanism.
        self._overtemp_regime: bool = False

        # Uncontrollable-entry latch: tracks whether we've entered the existing
        # cal_midpoint freeze (`hp_estimated_active=False`) during the current
        # over-temp episode.  Set when existing gate fires; reset when room
        # returns to or below desired.  Required as precondition for the
        # over-temp regime gate: cold-snap brief overshoot never sets this
        # latch (HP commanded high in cold snap → existing gate doesn't fire),
        # so the gate stays dormant in cold snap.
        self._uncontrollable_entry_latch: bool = False

        # Event-driven + accumulator latch arming paths (#108 / disturbance recovery):
        # - `_mode_just_flipped_to_heat` is a per-tick flag set in the mode-
        #   change block when hvac_mode changes to HEAT; consumed by the
        #   latch arming logic later in the tick.  Mode change has no
        #   built-in bumpless transfer (unlike `set_temperature` /
        #   `on_remote_change`, which apply Åström-Hägglund P-cancel on
        #   setpoint deltas), so an explicit latch arming path is needed
        #   to catch a flip-to-heat into a warm room.
        # - `_sustained_overtemp_minutes` is the accumulated wall-clock time
        #   (in minutes, integrated tick-by-tick) that overtemp_error has
        #   been above DEFAULT_PATH4_SUSTAINED_OVERTEMP_C without a break.
        #   Path 4 (sustained-disturbance) arms the latch when this hits
        #   DEFAULT_PATH4_SUSTAINED_MINUTES; minute-keyed (not tick-keyed)
        #   so the threshold survives cadence changes.
        self._mode_just_flipped_to_heat: bool = False
        self._sustained_overtemp_minutes: float = 0.0

        # Track previous HVAC mode to detect mode changes — over-temp regime
        # state and the latch are direction-aware (heat vs cool), so they must
        # be cleared when the mode flips to avoid stale state.
        self._prev_hvac_mode: HVACMode | None = None

        # Hysteretic state for the cal_midpoint gate: persisted across ticks
        # so the per-tick `delta vs cal_midpoint` evaluation doesn't chatter
        # at the boundary.  Init True (assume HP active until proven
        # otherwise; matches original first-tick behavior).
        self._hp_estimated_active_state: bool = True

        # First-tick warmup guard for the cal_midpoint gate.  At construction,
        # `_hp_setpoint` reflects the entity's target_temperature (the user's
        # *desired*), NOT a command the controller has issued — the controller
        # hasn't run a tick yet.  Evaluating the cal_midpoint gate's
        # `current_to_setpoint_delta = current_c − hp_setpoint` against that
        # stale init value gives a misleading "HP gauged idle" answer at tick 0
        # (delta sees `room − target` instead of `room − actual_command`),
        # which then spuriously arms the over-temp regime latch.  Skip the
        # gate's update on the very first tick; the default
        # `_hp_estimated_active_state = True` carries through.  By tick 1
        # `_hp_setpoint` has been set by the controller's first computation
        # and the gate evaluates against a real value.
        self._cal_midpoint_warmup_pending: bool = True

        # HP thermostat deadband learning: the HP's internal thermostat has
        # its own hysteresis, so the compressor may still cycle even when
        # hp_setpoint is slightly below room temp (heating) or above (cooling).
        # We learn the effective deadband width from rate-based observations
        # and use it as a fast-path margin for integration freeze decisions.
        # Separate estimates per mode — asymmetric compressor cycling logic.
        self._hp_no_output_ticks: int = 0

        # Head unit calibration: bounds on the HP's effective on/off
        # transition point relative to our setpoint, as seen by our sensor.
        # The HP transitions at approximately current_c = setpoint + true_cal.
        # We don't know true_cal, so we bound it: [cal_min, cal_max].
        # delta = current_c - setpoint; HP definitely ON when delta < cal_min,
        # definitely OFF when delta > cal_max, uncertain in between.
        # Starts conservative (±2°C); shrinks via active probing + passive
        # room-rate evidence (replaces former hp_deadband_estimate).  Per mode
        # because HP heating/cooling calibration can differ.
        self._head_calibration_min_heat: float = -2.0
        self._head_calibration_max_heat: float = 2.0
        self._head_calibration_min_cool: float = -2.0
        self._head_calibration_max_cool: float = 2.0

        # Drift detection: per-coefficient history of batch correction signs.
        # Each entry is +1 (batch pushed up), -1 (batch pushed down), or 0.
        # Tracked across batch cycles to detect persistent same-direction
        # corrections that indicate a physical change.
        self._drift_correction_signs: list[list[int]] = []
        # Number of consecutive same-direction corrections to trigger alert.
        self._drift_threshold: int = 5

        # Batch learning: per-mode diversity-aware buffers of every tick's
        # state for periodic offline WLS analysis.  Heat and cool models
        # learn independently — outdoor_delta sign differs — so observations
        # must not be mixed.  Records regardless of learning gate.
        # n_features = intercept + outdoor_delta + model_inputs
        self._feature_order: list[str] = self._inputs.build_feature_names()
        _n_buf_features = len(self._feature_order)
        self._observation_buffer_heat = DiversityAwareBuffer(
            n_features=_n_buf_features,
            feature_order=self._feature_order,
            model_inputs=self._model_inputs,
            max_size=10000,
        )
        self._observation_buffer_cool = DiversityAwareBuffer(
            n_features=_n_buf_features,
            feature_order=self._feature_order,
            model_inputs=self._model_inputs,
            max_size=10000,
        )
        # Grey-box buffer: mode-agnostic, admits HP-off observations.
        # Fill-and-wipe semantics paired with the weekly-cadence gate
        # below: fills throughout the week, gets cleared by
        # ``_run_batch_analysis`` after each successful fit + chain
        # promotion. Chain continuity (Pathak §4.2) carries structural
        # parameter estimates across batches; the buffer never holds
        # more than one week's observations under normal operation.
        self._greybox_buffer = GreyboxBuffer(
            solar_entity=find_solar_entity(self._model_inputs),
        )
        # Persistence reads ``as_list()`` directly off each live buffer at
        # save time. The buffers themselves memoize the serialization and
        # invalidate it on mutation, so `get_extra_stored_data` is O(N)
        # only when the buffer has actually changed since the last save.
        # The original controller-side cache was refreshed only inside
        # ``_run_batch_analysis`` after several early-return gates: when
        # the batch kept early-returning, the cache stayed at boot value
        # and every HA restart restored stale state (future_work #146).
        self._batch_analysis_timer: CALLBACK_TYPE | None = None
        self._last_batch_result: BatchResult | None = None
        # Per-mode batch WLS standard errors (physical units), captured when a
        # batch is applied to that mode's coefficients.  Feeds the save-seeds
        # repair's "(uncertain)" flag (build_coefficient_summary).  Transient
        # (not persisted): empty until the first batch runs for the mode.
        self._last_batch_std_err_heat: list[float] = []
        self._last_batch_std_err_cool: list[float] = []
        self._last_greybox_result: GreyboxResult | None = None
        self._last_greybox_bridge: GreyboxBridgeResult | None = None
        self._last_greybox_timestamp_iso: str | None = None
        # Monotonic-clock timestamp of the last successful greybox fit, for
        # the weekly-cadence gate. None = "never fit" → first batch tick
        # always fires. Not persisted across restarts: chain prior carries
        # forward, so losing the timer just means one extra fit on restart.
        self._last_greybox_fit_time_mono: float | None = None
        self._greybox_has_been_good: bool = False
        # Pathak §4.2 transfer learning: per-zone persistent priors. Updated
        # by promote_posterior() after each passing batch fit. Cold start:
        # all params None → lit-typical defaults apply. Default-OFF; user can
        # opt in via `pi_greybox_prior_chain_enabled=True`.
        self._greybox_prior_state: PriorState = PriorState()
        self._greybox_prior_chain_enabled: bool = config.get(
            "pi_greybox_prior_chain_enabled", False,
        )
        self._last_batch_timestamp: float | None = None
        self._last_batch_wallclock: str = ""  # ISO-8601 wall-clock time
        self._detected_lag_tau: dict[str, float] = {}  # input name → smoothed detected tau (seconds)
        # mode → wall time of the newest observation already blended into β
        self._last_blended_obs_time: dict[str, float] = {}
        self._detected_lag_tau_count: dict[str, int] = {}  # input name → consecutive consistent detections
        self._last_residual_patterns: list[HourlyResidualPattern] = []
        self._last_unlock_evaluation: list[UnlockEvaluationRecord] = []
        self._has_had_stable_batch: bool = False
        self._tuning_alert_counters: dict[str, int] = {}
        # Issue IDs that we attempted to create with should_create=True on
        # the previous from_batch=True invocation of _check_tuning_health.
        # Used to emit explicit clears for issues that *vanish* between
        # batch cycles (e.g., a residual_pattern hour-window that drops
        # below detection threshold, or a model_drift coefficient that
        # stops drifting). Without this, HA's issue registry retains the
        # stale issue indefinitely because the per-issue clear branches
        # only fire while the underlying detection is still tripping.
        self._previously_active_issue_ids: set[str] = set()
        self._tuning_alert_snapshots: dict[str, float] = {}

        # Track last active mode for passive tick buffer selection
        self._last_active_heating: bool = True

        # ── Per-feature confidence gating ───────────────────────────
        # Three-state manual override per coefficient:
        #   None = auto-gating decides (default)
        #   True = force unfrozen (user manually unfroze)
        #   False = force frozen (user manually froze)
        # Auto-gating skips features where override is not None.
        self._manual_override_heat: list[bool | None] = [None] * (self._n_model_inputs + 1)
        self._manual_override_cool: list[bool | None] = [None] * (self._n_model_inputs + 1)
        self._cached_kappa: float | None = None
        self._cached_collinear_groups: list[CollinearGroup] = []
        self._batch_cycle_count: int = 0

        # ── CUSUM anomaly detection state ───────────────────────────
        # Hawkins-Olwell self-starting CUSUM (#135 Phase 1): Welford running
        # stats on a 12h rolling window estimate σ̂; t→Normal transform
        # makes the standardized statistic exactly N(0,1) under H0 regardless
        # of σ̂'s sampling-error noise. Replaces the MAD+σ̂-floor path that
        # produced 44% of historical events at the floor (#135 audit).
        # See health_checks.SelfStartingCusumState for the full state shape.
        self._cusum_state: SelfStartingCusumState = SelfStartingCusumState()
        self._anomaly_events: list[AnomalyEvent] = []
        self._exclusion_count: int = 0
        self._cusum_cooldown_until: datetime | None = None

        # ── CUSUM-driven over-temp arming (#135) ────────────────────
        # Transient per-tick flag: set in `_update_cusum` when an alarm
        # crosses with sign matching the active mode (heat→S-, cool→S+);
        # consumed by the latch-arming block on the following tick (the
        # latch block runs at line ~5712, before CUSUM at ~6114). 1-tick
        # latency is bounded by the 30-min CUSUM cooldown.
        self._cusum_armed_this_tick: bool = False
        # Snapshot of CUSUM state AT FIRE TIME (residual + peak), captured
        # in `_update_cusum` because the accumulators reset on alarm —
        # by consumption time (next tick) they read 0. Used to populate
        # LatchArmedEvent.details with accurate fire-time context.
        self._cusum_arming_context: dict | None = None
        # Cumulative attribution log: events recorded only when BOTH
        # filters pass (sign + overtemp>0). Generic across all latch
        # triggers — today only CUSUM_ANOMALY populates it; future
        # backfill of HP_ESTIMATED_IDLE / MODE_FLIP_OVERTEMP /
        # SUSTAINED_OVERTEMP uses the same list (see future_work #136).
        self._latch_armed_events: list[LatchArmedEvent] = []
        self._cusum_overtemp_arming_enabled: bool = config.get(
            CONF_CUSUM_OVERTEMP_ARMING_ENABLED,
            DEFAULT_CUSUM_OVERTEMP_ARMING_ENABLED,
        )

        # Room temperature rate of change tracking (°C/min)
        self._room_temp_history: list[tuple[float, float]] = []  # [(monotonic_time, temp_c), ...]
        self._room_temp_rate: float = 0.0  # °C/min, updated each tick
        # Upstream WLS-buffer admission gate: observations whose |room_rate|
        # exceeds this threshold are rejected before buffer admission.
        # History: pre-B value was 0.02 (equilibrium-only). Workstream B5
        # relaxed it to 0.10 (5×) so transients would enter the buffer to feed
        # the β_storage (dT/dt) regressor. That regressor has since been
        # removed, so the gate no longer feeds a storage term — it now trades
        # observation quantity against disturbance-contamination quality.
        # Kept at 0.10 (not reverted to 0.02): a clean-weather production-path
        # A/B (β_storage removed, 21-day, seed 42) found β_outdoor bias
        # marginally *lower* at 0.10 across all three QUICK_PROFILES (Δ ~3-4e-4,
        # near the noise floor) with mixed, non-directional comfort/reversal
        # effects — the fit-time Huber/outlier filter handles transient quality,
        # so the extra observations at 0.10 marginally help β identification.
        # Under evaluation pending characterization under realistic disturbances
        # (window/door/occupant loads that may correlate with a regressor) —
        # see future_work #159. Single-sourced from batch_learning so the gate
        # and the fit share one ceiling; #159 moves WLS_FIT_RATE_CEILING alone.
        self._wls_admission_rate_threshold: float = WLS_FIT_RATE_CEILING

        # ── Tick-first contract state ───────────────────────────────
        # Per-tick context populated during tick(); read by _build_tick_output().
        # Sticky across ticks: holds the most-recent value, not strictly
        # this-tick-only.
        self._last_residual: float | None = None
        self._last_observation_context: ObservationContext | None = None
        # Cached typed tick output. Refreshed in fire_dispatcher() before
        # the coordinator publishes to subscribers, so listeners reading
        # last_tick / coordinator.data always see fresh state.
        self._last_tick: TickOutput = TickOutput.empty(
            zone_label=getattr(self._entity, "entity_id", "") or ""
        )
        # Per-tick event accumulator. Cleared at the start of each tick
        # (in pi_tick) and packaged into TickOutput.events at the end of
        # fire_dispatcher.
        self._pending_events: list[TickEvent] = []
        # One-shot CONTROLLER_RELOAD payload set by async_added_to_hass
        # and emitted on the first _build_tick_output() call. Lets bundle
        # readers locate reset boundaries without scraping HA logs.
        self._pending_reload_payload: ControllerReloadPayload | None = None
        # Transition-detection state for emitter sites that compare
        # current vs prior values (mode, suppression, auto-perturb, etc.).
        # _prev_hvac_mode is initialized earlier; the rest are emitter-only.
        self._prev_disturbance_suppress_active: bool = False
        self._prev_auto_perturb_state: str | None = None
        self._prev_boundary_posterior_mean: float | None = None
        self._prev_plant_id_sources: dict[str, str] = {}
        # Opt-in persistent event log (Stage 9). When True, fire_dispatcher
        # writes each published TickOutput to a JSONL file under
        # <config>/tasmota_irhvac/log/. Default off; configured via the
        # `set_event_log_enabled` service or restored from
        # PIExtraStoredData on startup.
        self._pi_event_log_enabled: bool = False
        # Writer is lazy-created on first publish when flag is on.
        # Typed via TYPE_CHECKING import to avoid circular imports.
        self._event_log_writer: EventLogWriter | None = None

    # ── Shorthand entity access ──────────────────────────────────────

    @property
    def _hass(self) -> HomeAssistant:
        return self._entity.hass

    # ── ControllerHook Protocol properties ─────────────────────────

    @property
    def is_active(self) -> bool:
        return bool(self._pi_enabled)

    @property
    def desired_temp(self) -> float | None:
        return self._desired_temp

    @desired_temp.setter
    def desired_temp(self, value: float) -> None:
        self._desired_temp = value

    @property
    def desired_temp_celsius(self) -> float | None:
        if self._desired_temp is None:
            return None
        return round(
            TemperatureConverter.convert(
                self._desired_temp,
                self._entity.temperature_unit,
                UnitOfTemperature.CELSIUS,
            ),
            1,
        )

    @property
    def tau_estimate(self) -> float | None:
        if not self._plant_id.enabled:
            return None
        return round(self._plant_id.tau, 1)

    @property
    def is_tick_running(self) -> bool:
        return self._pi_tick_running

    # ── Lifecycle hooks (called by climate entity) ───────────────────

    async def async_added_to_hass(
        self,
        old_state: State | None = None,
        pi_autosave: dict[str, Any] | None = None,
    ) -> None:
        """Set up PI after entity is added to HA."""
        # Build log prefix from entity name (e.g. "Dining Room" from "climate.dining_room")
        eid = getattr(self._entity, "entity_id", None) or ""
        short = eid.removeprefix("climate.").replace("_", " ").title()
        self._log_prefix = f"[{short}] " if short else ""

        if not self._pi_enabled:
            return

        e = self._entity

        # Restore PI state — try sources in priority order:
        # 1. ExtraStoredData (normal restart path)
        # 2. Auto-save Store (survives PI disable→enable cycle)
        # 3. State attributes (legacy migration)
        restored = False
        prior_saved_wallclock: str = ""
        extra_data = await e.async_get_last_extra_data()
        if extra_data is not None:
            pi_data = PIExtraStoredData.from_dict(extra_data.as_dict())
            if pi_data is not None:
                self.restore_extra_stored_data(pi_data)
                _LOGGER.debug("PI: restored from ExtraStoredData")
                restored = True
                prior_saved_wallclock = pi_data.saved_at_wallclock
            else:
                # ExtraStoredData was present but unreadable — historically
                # the bare-except in from_dict hid this entirely and the
                # controller silently degraded to defaults. Surface it so
                # restore regressions don't become silent feature loss
                # (see pre52: pi_event_log_enabled was a casualty of this
                # exact pattern).
                _LOGGER.warning(
                    "%sPI: ExtraStoredData present but PIExtraStoredData."
                    "from_dict returned None — falling through to "
                    "auto-save / legacy attrs / defaults. See preceding "
                    "exception traceback for the failing field.",
                    self._log_prefix,
                )
        if not restored and pi_autosave is not None:
            pi_data = PIExtraStoredData.from_dict(pi_autosave)
            if pi_data is not None:
                self.restore_extra_stored_data(pi_data)
                _LOGGER.info(
                    "%sPI: restored from auto-save (previous PI session)",
                    self._log_prefix,
                )
                restored = True
                prior_saved_wallclock = pi_data.saved_at_wallclock
            else:
                _LOGGER.warning(
                    "%sPI: auto-save present but PIExtraStoredData."
                    "from_dict returned None — falling through to legacy "
                    "attrs / defaults.",
                    self._log_prefix,
                )
        if not restored:
            # Fall back to state attributes (migration from pre-ExtraStoredData versions)
            if old_state is None:
                old_state = await e.async_get_last_state()
            if old_state is not None:
                attrs = old_state.attributes
                if attrs.get(ATTR_PI_INTEGRAL) is not None:
                    self._pi_integral = float(attrs[ATTR_PI_INTEGRAL])
                if attrs.get(ATTR_DESIRED_TEMP) is not None:
                    self._desired_temp = float(attrs[ATTR_DESIRED_TEMP])
                if attrs.get(ATTR_HP_SETPOINT) is not None:
                    self._hp_setpoint = float(attrs[ATTR_HP_SETPOINT])
                _LOGGER.debug("PI: restored from state attributes (legacy)")
            elif extra_data is not None or pi_autosave is not None:
                # Both higher-priority sources existed but failed —
                # log the final fallback explicitly with the bool flags
                # most prone to silent regression (pi_event_log_enabled
                # is the only persisted-False default; all others are
                # active-by-default).
                _LOGGER.warning(
                    "%sPI: no usable restore source; running on factory "
                    "defaults (control_active=True, ff_enabled=True, "
                    "batch_wls_enabled=True, plant_id_enabled=True, "
                    "pi_event_log_enabled=False)",
                    self._log_prefix,
                )

        # Between burns only the past says that a source has taken over.
        if old_state is not None:
            self._delivering_sources = set(old_state.attributes.get("tracking_sources") or ())

        # Fallback: sync with restored _attr_target_temperature
        if self._desired_temp is None and e._attr_target_temperature is not None:
            self._desired_temp = e._attr_target_temperature
        if self._hp_setpoint is None and e._attr_target_temperature is not None:
            self._hp_setpoint = TemperatureConverter.convert(
                e._attr_target_temperature,
                e.temperature_unit,
                UnitOfTemperature.CELSIUS,
            )

        # Register outdoor temp sensor
        if self._inputs.outdoor_temp_sensor:
            self._input_unsubs.append(async_track_state_change_event(
                self._hass,
                self._inputs.outdoor_temp_sensor,
                self._async_outdoor_temp_changed,
            ))
            outdoor_state = self._hass.states.get(self._inputs.outdoor_temp_sensor)
            if outdoor_state is not None:
                unit = outdoor_state.attributes.get("unit_of_measurement", UnitOfTemperature.CELSIUS)
                self._inputs.update_outdoor_temp(outdoor_state.state, unit)

        # Register model input entities (including gate entities)
        model_entity_ids = [
            m["entity_id"] for m in self._model_inputs if m.get("entity_id")
        ]
        gate_entity_ids = [
            m["gate_entity"] for m in self._model_inputs
            if m.get("gate_entity") and m["gate_entity"] not in model_entity_ids
        ]
        track_ids = model_entity_ids + gate_entity_ids
        if track_ids:
            self._input_unsubs.append(async_track_state_change_event(
                self._hass,
                track_ids,
                self._async_model_input_changed,
            ))
        # Register room temp sensor — controller-side freshness tracking,
        # independent of climate.py (which keeps a stale value during sensor
        # blips for HA UI continuity).  Mirrors the outdoor-temp pattern.
        temp_sensor_eid = getattr(e, "_temp_sensor", None)
        if temp_sensor_eid:  # pragma: no branch — _temp_sensor is required in config; defensive against future schema relaxation
            self._room_temp_unsub = async_track_state_change_event(
                self._hass,
                [temp_sensor_eid],
                self._async_room_temp_changed,
            )
            initial_state = self._hass.states.get(temp_sensor_eid)
            if initial_state is not None:
                self._update_room_temp_from_state(initial_state)

        self._watch_sensor_liveness(temp_sensor_eid)


        # Compute initial feedforward offset (requires outdoor temp and desired temp)
        # outdoor_delta references desired temp, not room temp, to keep FF
        # exogenous — prevents positive feedback during transients (Åström §5).
        desired_c = self.desired_temp_celsius
        self._read_model_input_values(desired_c)
        if (self._pi_ff_enabled
                and self._inputs.outdoor_temp is not None and desired_c is not None):
            is_heating = e._attr_hvac_mode in (HVACMode.HEAT, HVACMode.HEAT_COOL, None)
            outdoor_delta = self._inputs.outdoor_temp - desired_c
            x = self._inputs.build_feature_vector(outdoor_delta, wall_time=time.time())
            rls = self._rls_heat if is_heating else self._rls_cool
            self._ff_offset = rls.predict(x)

        # Stage the reload event for the first published tick. Reason
        # uses hass.is_running because async_added_to_hass runs during
        # CoreState.starting on a fresh boot vs. CoreState.running on a
        # config-entry reload. (Options-flow change reloads the entry too,
        # but we don't currently distinguish — would need an explicit
        # update_listener on the config entry.)
        self._pending_reload_payload = ControllerReloadPayload(
            reason="ha_start" if not self._hass.is_running else "integration_reload",
            restored_from_storage=restored,
            prior_run_age_s=_compute_prior_run_age_s(
                prior_saved_wallclock, self._utcnow_fn()
            ),
        )

        # Timer and initial tick are set up by climate.py after this returns.

    def async_will_remove_from_hass(self) -> None:
        """Clean up PI state."""
        if self._pi_timer_unsub:
            self._pi_timer_unsub()
            self._pi_timer_unsub = None
        if self._batch_analysis_timer:
            self._batch_analysis_timer()
            self._batch_analysis_timer = None
        if self._room_temp_unsub:
            self._room_temp_unsub()
            self._room_temp_unsub = None
        while self._input_unsubs:
            self._input_unsubs.pop()()

    def schedule_batch_analysis(self) -> None:
        """Schedule batch WLS analysis at 07:00 and 19:00 local time.

        Uses wall-clock scheduling so reboots don't reset the countdown.
        """

        @callback
        def _run_batch(_now: datetime) -> None:
            self._run_batch_analysis()

        self._batch_analysis_timer = async_track_time_change(
            self._hass, _run_batch, hour=BATCH_WLS_HOURS, minute=0, second=0,
        )

    def _run_batch_analysis(self) -> None:
        """Run batch WLS analysis and apply the blended coefficient update.

        Analyzes accumulated near-equilibrium observations via weighted
        least squares.  The batch is the *sole* coefficient estimator
        (online RLS removed), so its result is fused toward a moderate
        scalar prior by a covariance-weighted gain (`compute_blended_update`,
        Ljung §11.4): K_i = σ²_prior / (σ²_prior + σ²_batch_i).  There is
        no per-coefficient step cap — with no online estimate to protect,
        capping the batch would only throttle legitimate corrections.  The
        guards are instead the κ gate (reject the whole recommendation when
        the condition number indicates severe multicollinearity) and the
        physical coefficient clamps applied after the write.  Note: the
        precision of a *freshly-unlocked* feature is governed by the unlock
        gate in `_evaluate_feature_unlocks`, which currently admits on
        finiteness of std_err rather than precision (see future_work #111).
        """
        if not self._pi_batch_wls_enabled or not self._pi_ff_enabled:
            _LOGGER.debug(
                "%sBatch WLS: skipped (ff_enabled=%s, batch_wls_enabled=%s)",
                self._log_prefix, self._pi_ff_enabled, self._pi_batch_wls_enabled,
            )
            return

        self._batch_cycle_count += 1
        e = self._entity
        # Convention: ``is_heating`` definitions in this file split by purpose.
        # Paths that affect what the controller *does* (write to a buffer, run
        # PI control, pick which RLS model the FF predictor reads at admit time)
        # use the *narrow* check ``== HVACMode.HEAT`` and rely on upstream
        # gates to bail in ambiguous modes (HEAT_COOL / AUTO / None). Paths
        # that affect what the controller *reports* (diagnostic attributes,
        # health-check display, Repairs payloads) use the *broad* check
        # ``in (HEAT, HEAT_COOL, None)`` so ambiguous modes default to the
        # heat-side model — a UX choice for cold-climate-dominant users.
        # See the equivalent comment block on the diagnostic-attribute side
        # at ``_extra_pi_state_attributes`` for the other half.
        is_heating = e._attr_hvac_mode == HVACMode.HEAT
        rls = self._rls_heat if is_heating else self._rls_cool
        buffer = self._observation_buffer_heat if is_heating else self._observation_buffer_cool

        # Periodic recomputation of info matrix to prevent numerical drift.
        if hasattr(buffer, 'recompute_info_matrix'):  # pragma: no branch — DiversityAwareBuffer always has it
            if buffer.needs_recompute:
                buffer.recompute_info_matrix()

        observations = buffer.get_all()
        if len(observations) < 20:
            _LOGGER.debug(
                "%sBatch WLS: insufficient observations (%d < 20)",
                self._log_prefix, len(observations),
            )
            self._emit_event(
                TickEventKind.BATCH_SKIPPED,
                BatchSkippedPayload(
                    reason="insufficient_observations",
                    buffer_size=len(observations),
                    mode="heat" if is_heating else "cool",
                ),
            )
            return

        # Get current physical coefficients before WLS so held features
        # can be filled from the online model (persistent excitation filter).
        coeff_dict = rls.get_coefficients()
        current_phys = [coeff_dict[i] for i in range(rls.n)]

        # Partial model: frozen features held (excluded from this WLS fit).
        # Coefficients from this run get applied via compute_blended_update.
        frozen_set = self._get_frozen_feature_set(rls)
        # WLS family-B restructuring A2: pass the smoothed outdoor_delta τ
        # prior into WLS so boundary_hit / BIC-failed batches fall back to
        # the prior (or 4h cold-start) rather than τ=0.  Key matches the
        # online τ-application path below: "outdoor_delta:{mode_tag}".
        mode_tag_for_prior = "heat" if is_heating else "cool"
        od_prior_tau: float | None = self._detected_lag_tau.get(
            f"outdoor_delta:{mode_tag_for_prior}"
        )
        result = weighted_least_squares(
            observations, n_features=rls.n, current_beta=current_phys,
            # Production sources the fit ceiling directly (multiplier=1.0) so
            # it is the single-sourced WLS_FIT_RATE_CEILING, not a 0.02×5.0
            # product. The A/B harness still sweeps the two knobs separately.
            room_rate_threshold=WLS_FIT_RATE_CEILING,
            admission_outlier_multiplier=1.0, min_observations=20,
            feature_order=self._feature_order,
            model_inputs=self._inputs.model_inputs,
            frozen_features=frozen_set,
            outdoor_delta_prior_tau=od_prior_tau,
        )
        if result is None:
            _LOGGER.debug(
                "%sBatch WLS: insufficient eligible observations after filtering",
                self._log_prefix,
            )
            self._emit_event(
                TickEventKind.BATCH_SKIPPED,
                BatchSkippedPayload(
                    reason="no_eligible_after_filtering",
                    buffer_size=len(observations),
                    mode="heat" if is_heating else "cool",
                ),
            )
            return

        # Per-feature unlock evaluation runs partial regressions inside
        # `_evaluate_feature_unlocks` (Bacher-Madsen 2011 forward-selection
        # pattern: add one frozen feature at a time to the active set,
        # evaluate identifiability there).  This replaces an earlier
        # all-features joint full-model fit which became rank-deficient
        # under small N — std_err = inf for every feature, blocking all
        # unlocks.

        coeff_names = self._features.names

        compare_and_report(
            result, current_phys, coeff_names,
            change_threshold_pct=20.0, min_observations=20,
            log_prefix=self._log_prefix,
        )

        # Record plant ID snapshot (needed for grey-box seeding).
        plant = self._plant_id.plant
        result.plant_snapshot = {
            "k": plant.k.value,
            "k_confidence": plant.k.confidence,
            "theta": plant.theta.value,
            "tau_fast": plant.tau_fast.value,
            "tau_fast_confidence": plant.tau_fast.confidence,
            "tau_slow": plant.tau_slow.value,
            "tau_slow_confidence": plant.tau_slow.confidence,
        }

        # ── Grey-box 1R1C energy balance + steady-state bridge ──
        # Run BEFORE fusion+blend so this cycle's grey-box can inform
        # the coefficient update (no one-cycle lag).
        # Grey-box uses its own buffer (includes HP-off observations).
        #
        # Weekly cadence gate (2026-06-04): the unified batch tick fires
        # at WLS's 12h cadence, but greybox identifies structural building
        # params and is gated to weekly here. Skip the greybox block
        # (fit + bridge + chain promotion + diagnostics) when the last
        # fit was <GREYBOX_MIN_INTERVAL_SECONDS ago. First fit (last ==
        # None) always proceeds. WLS post-processing below the greybox
        # block (drift tracking, batch-complete signal) is unaffected.
        now_mono_for_gate = self._monotonic()
        greybox_due = (
            self._last_greybox_fit_time_mono is None
            or now_mono_for_gate - self._last_greybox_fit_time_mono
                >= GREYBOX_MIN_INTERVAL_SECONDS
        )
        if not greybox_due:
            elapsed_h = (
                (now_mono_for_gate - self._last_greybox_fit_time_mono) / 3600.0
            )
            _LOGGER.debug(
                "%sGrey-box: skipped (elapsed %.1fh < %.1fh weekly cadence)",
                self._log_prefix, elapsed_h,
                GREYBOX_MIN_INTERVAL_SECONDS / 3600.0,
            )

        greybox_observations = self._greybox_buffer.get_all() if greybox_due else []
        # Greybox prior slots (envelope shared + per-mode HP params).
        _PROMOTION_SLOTS = (
            *PriorState._ENVELOPE_PARAMS,
            "k_c_heat", "tau_hp_heat", "k_c_cool", "tau_hp_cool",
        )
        # Snapshot the chain prior state BEFORE fit + promotion so the
        # GREYBOX_BATCH event can capture before/after for chain analysis.
        # Empty dict means "no slots promoted yet" (cold start / chain off).
        chain_prior_before_snapshot: dict[str, list[float]] = {}
        chain_promoted_slots: dict[str, list[float]] = {}
        if greybox_due:
            for slot in _PROMOTION_SLOTS:
                val = getattr(self._greybox_prior_state, slot)
                if val is not None:
                    chain_prior_before_snapshot[slot] = [float(val[0]), float(val[1])]
        gb_diag = self._greybox_buffer.get_diagnostics()
        # Log prior-chain state at fit start so the audit trail shows which
        # params used persistent posteriors vs lit-typical defaults.  Iterates
        # all PriorState slots (envelope + per-mode HP) so the log shows
        # which slots are populated.
        if self._greybox_prior_chain_enabled and self._greybox_prior_state.n_promotions > 0:
            promoted = [
                slot for slot in _PROMOTION_SLOTS
                if getattr(self._greybox_prior_state, slot) is not None
            ]
            _LOGGER.info(
                "%sGrey-box buffer: %d/%d obs, hp_off=%.1f%%, "
                "prior_chain=%d promotions, persisted=%s",
                self._log_prefix,
                gb_diag["total"], gb_diag["max_size"],
                gb_diag.get("hp_off_pct") or 0.0,
                self._greybox_prior_state.n_promotions,
                ",".join(promoted) if promoted else "(none)",
            )
        else:
            _LOGGER.info(
                "%sGrey-box buffer: %d/%d obs, hp_off=%.1f%%, min_leverage=%s",
                self._log_prefix,
                gb_diag["total"], gb_diag["max_size"],
                gb_diag.get("hp_off_pct") or 0.0,
                gb_diag.get("min_leverage"),
            )
        fit_prior = (
            self._greybox_prior_state
            if self._greybox_prior_chain_enabled
            else None
        )
        # Stage 1c (2026-06-03): mode-aware capacity-profile application.
        # The fit_mode is the entity's CURRENT HVAC mode at batch time —
        # an assumption that the buffer is single-mode. Stage 1d will
        # handle mixed-mode buffers by splitting per-mode subsets.
        # Cooling modes: COOL, DRY (matches existing pattern around L1865);
        # everything else (HEAT, AUTO, HEAT_COOL, None) defaults to heat.
        fit_mode = (
            "cool"
            if self._entity._attr_hvac_mode in (HVACMode.COOL, HVACMode.DRY)
            else "heat"
        )
        greybox = fit_greybox(
            greybox_observations,
            model_inputs=self._model_inputs,
            plant_tau_slow=plant.tau_slow.value if plant.tau_slow.confidence > 0 else None,
            plant_tau_slow_confidence=plant.tau_slow.confidence,
            prior_state=fit_prior,
            capacity_profile_name=self._pi_hp_capacity_profile,
            mode=fit_mode,
        )
        if greybox is not None:
            log_greybox_result(greybox, log_prefix=self._log_prefix)
            self._last_greybox_result = greybox
            self._last_greybox_timestamp_iso = self._utcnow_fn().isoformat()
            # Record monotonic timestamp for the weekly-cadence gate.
            # Only successful fits count — a None result (insufficient data,
            # solver failure) leaves the timer alone so the next batch tick
            # gets another chance.
            self._last_greybox_fit_time_mono = now_mono_for_gate

            # Bridge: convert rate coefficients to WLS-compatible β
            bridge = greybox_to_beta(
                greybox,
                model_inputs=self._model_inputs,
                log_prefix=self._log_prefix,
            )
            self._last_greybox_bridge = bridge
            if bridge.gates_passed:  # pragma: no branch — gates_passed False covered indirectly; defensive
                self._greybox_has_been_good = True

            # Pathak §4.2 transfer-learning chain: if this batch's posterior
            # qualifies for promotion, persist it as next batch's prior.
            # Mode argument routes HP params (k_c, tau_hp) to mode-specific
            # slots; envelope params update the shared slots regardless.
            # Stage 1c (2026-06-03): uses the same fit_mode as the fit itself
            # — the current HVAC mode of the entity. Single-mode-buffer
            # assumption; Stage 1d will handle mixed-mode buffers.
            if self._greybox_prior_chain_enabled:
                new_prior = promote_posterior(
                    greybox,
                    self._greybox_prior_state,
                    mode=fit_mode,
                )
                if new_prior is not self._greybox_prior_state:
                    delta = [
                        slot for slot in _PROMOTION_SLOTS
                        if (
                            getattr(new_prior, slot) is not None
                            and getattr(new_prior, slot)
                            != getattr(self._greybox_prior_state, slot)
                        )
                    ]
                    # Capture promoted slot values for the GREYBOX_BATCH event.
                    for slot in delta:
                        val = getattr(new_prior, slot)
                        chain_promoted_slots[slot] = [float(val[0]), float(val[1])]
                    _LOGGER.info(
                        "%sGrey-box prior chain: promotion #%d — updated %s",
                        self._log_prefix,
                        new_prior.n_promotions,
                        ",".join(delta) if delta else "(no-change)",
                    )
                    self._greybox_prior_state = new_prior

            # Cross-validation: compare grey-box β against WLS β
            if result.beta_batch:  # pragma: no branch — beta_batch empty only when WLS produced no params
                self._log_greybox_wls_comparison(bridge, result)

            # Feed τ_eff to plant ID as a grey-box τ_slow estimate.
            # 2R2C bridges also provide τ_fast (step-response cousin).
            if bridge.gates_passed and self._plant_id.enabled:
                gb_se = greybox.param_std_err
                ua_c_cv = gb_se.get("ua_c", float("inf")) / max(abs(greybox.ua_c), 1e-12)
                tau_fast_arg: float | None = None
                tau_fast_cv: float | None = None
                if greybox.is_2r2c and greybox.tau_fast is not None and greybox.k_w:
                    tau_fast_arg = greybox.tau_fast
                    # τ_fast depends on both ua_c and k_w; use the larger CV
                    # as a conservative confidence bound.
                    k_w_cv = gb_se.get("k_w", float("inf")) / max(abs(greybox.k_w), 1e-12)
                    tau_fast_cv = max(ua_c_cv, k_w_cv)
                gain_update = self._plant_id.update_from_greybox(
                    tau_eff=bridge.tau_eff,
                    ua_c_cv=ua_c_cv,
                    tau_fast=tau_fast_arg,
                    tau_fast_cv=tau_fast_cv,
                )
                if gain_update is not None:
                    self._pi_kp = gain_update.kp
                    self._pi_ki = gain_update.ki
                    self._imc_lambda = gain_update.imc_lambda

        # Emit the GREYBOX_BATCH event for post-hoc chain analysis when a
        # fit actually ran. Buffer is NOT cleared on the weekly cycle —
        # we use a rolling 3-month FIFO buffer per the 2026-06-04
        # architecture change (formerly fill-and-wipe); see the comment
        # block below for the rationale. Note: ``greybox`` is the result
        # variable from the fit_greybox() call above — None when
        # greybox_due was False (we skipped the fit) or when the fit
        # itself returned None (insufficient data, solver failure). We
        # only emit on successful fit so a failed batch doesn't pollute
        # the chain-analysis history.
        if greybox_due and greybox is not None:
            n_obs_consumed = len(greybox_observations)
            if n_obs_consumed >= 2:
                # wall_time, not Observation.timestamp (mono — resets on
                # host reboot, would give negative span across reboots).
                timespan_seconds = float(
                    greybox_observations[-1].wall_time
                    - greybox_observations[0].wall_time
                )
            else:
                timespan_seconds = 0.0
            gb_se = greybox.param_std_err or {}
            self._emit_event(
                TickEventKind.GREYBOX_BATCH,
                GreyboxBatchPayload(
                    n_observations=n_obs_consumed,
                    timespan_seconds=timespan_seconds,
                    dispatched_2r2c=bool(greybox.is_2r2c),
                    fit_succeeded=True,
                    fit_mode=fit_mode,
                    tau_hp=greybox.tau_hp,
                    tau_hp_se=gb_se.get("tau_hp"),
                    k_c=greybox.k_c,
                    k_c_se=gb_se.get("k_c"),
                    ua_c=greybox.ua_c,
                    ua_c_se=gb_se.get("ua_c"),
                    k_w=greybox.k_w,
                    mass_ratio=greybox.mass_ratio,
                    residual_rms=greybox.residual_rms,
                    bridge_gates_passed=(
                        self._last_greybox_bridge is not None
                        and self._last_greybox_bridge.gates_passed
                    ),
                    chain_prior_before=chain_prior_before_snapshot,
                    chain_promoted_slots=chain_promoted_slots,
                ),
            )
            # TODO(#141): formerly fill-and-wipe — now a rolling 3-month
            # FIFO buffer (DEFAULT_GREYBOX_BUFFER_SIZE in greybox_buffer.py).
            # Each weekly fit re-uses the prior window's observations;
            # continuity carried by the joint observation history rather
            # than a Gaussian-summary chain prior. Revisit once we've
            # settled on the chain architecture (see future_work #141).

        # ── Passive boundary estimation ──
        # Sweep candidate breakpoints over the greybox buffer to find
        # the HP on/off transition.  Updates cal_min/cal_max.
        is_heating_batch = e._attr_hvac_mode == HVACMode.HEAT
        be_cal_min = (
            self._head_calibration_min_heat if is_heating_batch
            else self._head_calibration_min_cool
        )
        be_cal_max = (
            self._head_calibration_max_heat if is_heating_batch
            else self._head_calibration_max_cool
        )
        be_result = self._boundary_estimator.estimate_boundary(
            greybox_observations,
            self._model_inputs,
            be_cal_min, be_cal_max,
        )
        if be_result.confident:
            _LOGGER.info(
                "%sBoundary estimator: bp=%.2f°C (σ=%.2f), "
                "residual_contrast=%.6f, n=%d (%d/%d), "
                "bounds [%.2f, %.2f] → [%.2f, %.2f]",
                self._log_prefix,
                be_result.estimated_breakpoint or 0.0,
                be_result.posterior_std or 0.0,
                be_result.rms_margin or 0.0,
                be_result.n_observations,
                be_result.n_left,
                be_result.n_right,
                be_cal_min, be_cal_max,
                be_result.new_cal_min, be_result.new_cal_max,
            )
            if is_heating_batch:
                self._head_calibration_min_heat = be_result.new_cal_min
                self._head_calibration_max_heat = be_result.new_cal_max
            else:
                self._head_calibration_min_cool = be_result.new_cal_min
                self._head_calibration_max_cool = be_result.new_cal_max
        else:
            _LOGGER.debug(
                "%sBoundary estimator: not confident "
                "(n=%d, stall=%d, μ=%.2f, σ=%.2f)",
                self._log_prefix,
                be_result.n_observations,
                self._boundary_estimator.stall_count,
                be_result.posterior_mean or 0.0,
                be_result.posterior_std or 0.0,
            )
        # If passive estimation has stalled, trigger active probe
        if self._boundary_estimator.should_trigger_probe:
            self._regime_probe.request_early_probe()
            _LOGGER.info(
                "%sBoundary estimator stalled (%d cycles), "
                "requesting active probe",
                self._log_prefix,
                self._boundary_estimator.stall_count,
            )

        # ── Grey-box fusion ──
        # If bridge available, gates pass, and blending enabled, fuse
        # grey-box β into the batch estimate before blending with the
        # online model.  When disabled (default), the bridge still runs
        # for logging/diagnostics but doesn't influence coefficients.
        if (
            self._greybox_blending_enabled
            and self._last_greybox_bridge is not None
            and self._last_greybox_bridge.gates_passed
        ):
            _LOGGER.info(
                "%sGrey-box blending: fusing into batch estimate",
                self._log_prefix,
            )
            fuse_batch_greybox(
                result,
                self._last_greybox_bridge.beta,
                self._last_greybox_bridge.beta_std_err,
            )

        # Compute and cache κ before blending (needed for per-feature caps).
        # Gate on the fit-eligible count so κ is computed over the same regime
        # the fit will use (is_fit_eligible = the single-sourced predicate).
        eligible_times = [
            o.wall_time for o in buffer.get_all() if is_fit_eligible(o)
        ]
        n_eligible = len(eligible_times)
        if n_eligible >= 2 * buffer.n_features:
            kappa = buffer.compute_condition_number()
            self._cached_kappa = kappa if not math.isinf(kappa) else None
        else:
            kappa = float("inf")
            self._cached_kappa = None

        # Batch is the sole coefficient estimator (online RLS removed).
        # Output continuity at the moment of write is preserved by the
        # bumpless-transfer adjustment to _pi_integral below — see the
        # block guarded by `if result.recommend_update and result.beta_blended`.
        compute_blended_update(
            result, prior_std=1.0, max_step=float("inf"),
            max_step_per_feature=None,
        )

        # κ gate: reject batch recommendation when condition number indicates
        # severe multicollinearity.  The coefficients may look different from
        # current values but the data geometry can't reliably separate them.
        if result.recommend_update:
            if not math.isinf(kappa) and kappa > self._kappa_threshold:
                _LOGGER.warning(
                    "%sBatch WLS: κ=%.0f (severe) — rejecting recommendation "
                    "until data geometry improves",
                    self._log_prefix, kappa,
                )
                result.recommend_update = False

        # Same-data gate: the blend weighs the fit against the current β as if
        # the two were independent.  Re-blending a fit whose data β already
        # absorbed breaks that, and walks β all the way to the fit however
        # uncertain it is (production 2026-12-21..30: one fit, every batch).
        mode_key = "heat" if is_heating else "cool"
        newest_eligible = max(eligible_times, default=0.0)
        if result.recommend_update and (
            0.0 < newest_eligible <= self._last_blended_obs_time.get(mode_key, 0.0)
        ):
            _LOGGER.info(
                "%sBatch WLS: no new eligible observations since the last "
                "applied update — not blending the same data again",
                self._log_prefix,
            )
            result.recommend_update = False

        if result.recommend_update and result.beta_blended:
            self._last_blended_obs_time[mode_key] = newest_eligible
            # Snapshot the FF the next tick *would* have produced under the
            # OLD β at the current operating point.  After the β write we
            # recompute it under the NEW β and adjust the integral so
            # raw_setpoint = desired + p + Ki·I + d + ff stays continuous
            # across the batch.  Same principle as the existing Ki-rescale
            # in _on_gain_update and the setpoint-weight back-calc — preserve
            # output, let the loop find the new equilibrium.
            bumpless_x: list[float] | None = None
            ff_eff_old: float = 0.0
            desired_c_now = self.desired_temp_celsius
            if (
                self._pi_ff_enabled
                and self._inputs.outdoor_temp is not None
                and desired_c_now is not None
            ):
                outdoor_delta = self._inputs.outdoor_temp - desired_c_now
                bumpless_x = self._inputs.build_feature_vector(
                    outdoor_delta, wall_time=time.time(),
                )
                seeds_now = self._heat_seeds if is_heating else self._cool_seeds
                seed_offset = sum(s * xi for s, xi in zip(seeds_now, bumpless_x))
                pred_old = rls.predict(bumpless_x)
                alpha_old = data_trust(rls.observation_count)
                blended_old = (1.0 - alpha_old) * seed_offset + alpha_old * pred_old
                ff_eff_old = blended_old * self._ff_confidence

            for i, val in enumerate(result.beta_blended):
                if i < rls.n:  # pragma: no branch — beta_blended sized to rls.n
                    rls.beta[i] = val * rls.feature_scales[i]

            # Apply coefficient clamps to keep batch within physical bounds
            # (e.g. solar coefficient must be ≤ 0 = "HP eases off when warmer").
            # Ideally the WLS solver itself would solve constrained LS;
            # post-write clipping is approximate but the distortion is small
            # when clamps only clip to a boundary.
            for i in range(rls.n):
                clamp = rls.coeff_clamps[i] if i < len(rls.coeff_clamps) else None
                if clamp is not None:
                    lo, hi = clamp
                    rls.beta[i] = max(lo, min(hi, rls.beta[i]))

            # Capture this mode's batch std_err (physical units) alongside the
            # coefficients it just wrote — feeds the save-seeds "(uncertain)"
            # flag and stays in sync with the deployed beta for this mode.
            if is_heating:
                self._last_batch_std_err_heat = list(result.beta_std_err)
            else:
                self._last_batch_std_err_cool = list(result.beta_std_err)

            # observation_count = batch n_eligible.  Used by the FF
            # seed→learned blend to ramp up trust as data accumulates.
            if result.n_eligible > rls.observation_count:
                rls.observation_count = result.n_eligible

            # Bumpless transfer apply: with the new β (and possibly new α),
            # recompute the effective FF at the same operating point and
            # adjust the integral by ΔFF/Ki so output is continuous.
            if bumpless_x is not None:
                seeds_now = self._heat_seeds if is_heating else self._cool_seeds
                seed_offset = sum(s * xi for s, xi in zip(seeds_now, bumpless_x))
                pred_new = rls.predict(bumpless_x)
                alpha_new = data_trust(rls.observation_count)
                blended_new = (1.0 - alpha_new) * seed_offset + alpha_new * pred_new
                ff_eff_new = blended_new * self._ff_confidence
                delta_ff = ff_eff_new - ff_eff_old
                if delta_ff != 0.0:  # pragma: no branch — delta_ff exactly 0.0 — boundary condition
                    integral_before = self._pi_integral
                    self._pi_integral -= delta_ff / self._pi_ki
                    _LOGGER.info(
                        "%sBumpless transfer: ΔFF=%+.3f → integral %+.3f → %+.3f "
                        "(Ki=%.4f)",
                        self._log_prefix, delta_ff,
                        integral_before, self._pi_integral, self._pi_ki,
                    )

            _LOGGER.info(
                "%sBatch WLS: applied blended update to %s model",
                self._log_prefix, "heat" if is_heating else "cool",
            )

        # ── Per-feature confidence gating ──
        # For each frozen feature, run a partial regression with that
        # one feature added to the active set and read its std_err / VIF
        # from that smaller fit.  Avoids the rank-deficiency trap of a
        # single full-model joint regression.
        if frozen_set:
            self._evaluate_feature_unlocks(
                observations, current_phys, rls, is_heating,
            )

        # ── Rate-regression predictor (Probe A triangulation) ───────────
        # Parallel WLS regressing finite-diff ``room_rate`` directly on
        # ``[intercept, outdoor_delta, hp_offset, *model_inputs, sin_hour,
        # cos_hour]``.  Draws from the greybox buffer (single source of
        # HP-off observations; the WLS buffer above rejects them at
        # ``hp_observation_usable``) so β_hp_offset gets the variation it
        # needs to be identified.  Result is merged into the persisted
        # BatchResult so the probe ANALYZE step (future #138 wiring) reads
        # one consolidated object.  Rate features use T_out − T_a (current
        # room temp), matching the greybox 2R2C parameterization — distinct
        # from the setpoint-target closed-loop convention above.  See
        # ``modular-cuddling-duckling.md`` Phase 2 "Idle-rate prediction
        # source" for the triangulation design.
        # Rate-WLS uses room_rate as the TARGET, so exclude it from features.
        # (Workstream B added room_rate as a setpoint-WLS regressor; rate-WLS
        # is the parallel rate-target path — see weighted_least_squares_rate
        # docstring.)
        rate_feature_order = (
            self._feature_order[:2] + ["hp_offset"]
            + [n for n in self._feature_order[2:] if n != "room_rate"]
        )
        rate_result = weighted_least_squares_rate(
            self._greybox_buffer.get_all(),
            feature_order=rate_feature_order,
            model_inputs=self._inputs.model_inputs,
            min_observations=20,
        )
        if rate_result is not None:
            result.beta_rate = rate_result.beta_rate
            result.beta_rate_std_err = rate_result.beta_rate_std_err
            result.n_rate_eligible = rate_result.n_rate_eligible
            result.n_rate_hp_off = rate_result.n_rate_hp_off

        self._last_batch_result = result
        self._last_batch_timestamp = self._monotonic()
        self._last_batch_wallclock = dt_util.now().isoformat(timespec="seconds")
        self._metrics.batch_model_rms = result.residual_rms

        # Emit typed event so the future event log captures every batch run
        self._emit_event(
            TickEventKind.BATCH_RUN,
            BatchRunPayload(
                n_eligible=result.n_eligible,
                residual_rms=round(result.residual_rms, 4),
                recommend_update=result.recommend_update,
                max_coeff_change_pct=round(result.max_coeff_change_pct, 1),
                n_outliers_excluded=result.n_outliers_excluded,
            ),
        )

        # ── Apply detected lag-tau to online path ──
        # Two-phase gate: accumulate detections per (input, mode), only
        # apply to the online EMA filter after 2+ consistent readings.
        # Keyed by (name, mode) because the detection can differ between
        # heat and cool — different observation mixes, equilibrium points,
        # and solar interaction directions.  The online path uses the tau
        # from the currently active mode.
        #
        # Additionally: do NOT push the detected τ onto ``m_input["lag_tau"]``
        # while the corresponding β is frozen for this mode.  The detection
        # is run with β free (`y ~ [1, od, sin, cos, EMA(input, τ)]`), so
        # the τ minimising RSS at a free β is paired with whatever β the
        # data implies — not the held seed the FF predictor will actually
        # multiply by.  Applying the free-β τ to a held-β filter is a
        # joint-identifiability mismatch (Almon 1965 / Box-Jenkins:
        # distributed-lag parameters are jointly identified, not staged).
        # Tracking still runs — debug bundles surface "what would the τ
        # be if we trusted it" via ``self._detected_lag_tau`` — but the
        # filter keeps the user-configured value until β unfreezes.
        _TAU_SMOOTH_ALPHA = 0.3
        _TAU_CONFIRM_COUNT = 2  # detections needed before applying
        mode_tag = "heat" if is_heating else "cool"
        self._retire_rejected_lag_taus(result.detected_tau_diagnostics, mode_tag)
        if result.detected_tau:
            # WLS family-B restructuring A2: outdoor_delta participates in
            # the smoothed-τ tracking even though it's not a configured
            # model_input.  Detection only flows into result.detected_tau
            # on interior accepts (boundary_hit and BIC-failed batches do
            # NOT write to detected_tau — anti-thrashing), so this update
            # path is safe by construction.
            if "outdoor_delta" in result.detected_tau:
                key_od = f"outdoor_delta:{mode_tag}"
                tau_new = result.detected_tau["outdoor_delta"]
                tau_old = self._detected_lag_tau.get(key_od)
                if tau_old is None:
                    tau_smoothed = tau_new
                else:
                    tau_smoothed = _TAU_SMOOTH_ALPHA * tau_new + (1 - _TAU_SMOOTH_ALPHA) * tau_old
                self._detected_lag_tau[key_od] = tau_smoothed
                count = self._detected_lag_tau_count.get(key_od, 0)
                if tau_old is None or tau_old < 60:
                    count += 1
                elif abs(tau_new - tau_old) / max(tau_old, 1.0) < 0.3:
                    count += 1
                else:
                    count = 1
                self._detected_lag_tau_count[key_od] = count
                # A3: after _TAU_CONFIRM_COUNT consistent detections,
                # apply the smoothed τ to the online OD EMA in
                # ModelInputManager (mirrors the model_input apply path
                # below — same anti-thrashing semantics).
                if count >= _TAU_CONFIRM_COUNT:
                    self._inputs.outdoor_delta_tau = tau_smoothed
                    _LOGGER.info(
                        "%sAuto lag-tau applied: outdoor_delta [%s] → "
                        "%.0fs (%.0f min), %d consistent detections",
                        self._log_prefix, mode_tag,
                        tau_smoothed, tau_smoothed / 60, count,
                    )
                else:
                    _LOGGER.info(
                        "%sAuto lag-tau tracked: outdoor_delta [%s] → %.0fs "
                        "(%.0f min), %d/%d detections before applying",
                        self._log_prefix, mode_tag,
                        tau_smoothed, tau_smoothed / 60, count,
                        _TAU_CONFIRM_COUNT,
                    )

            for j, m_input in enumerate(self._model_inputs):
                name = m_input.get("name", m_input.get("entity_id", ""))
                if name not in result.detected_tau:
                    continue
                # Rails-as-diagnosis (Reynders 2014 /
                # [[feedback_rails_are_diagnosis]]): a boundary_hit τ is
                # a rail value at the identifiability ceiling, not a
                # real estimate.  Tracking it would let rails pollute
                # the smoothed prior and eventually clobber the
                # configured ``lag_tau`` (the count-based confirmation
                # accepts repeated rail-hits as "consistent").  Skip
                # boundary_hit detections here — the diagnostic
                # remains visible in BatchResult for observability.
                # This mirrors the A1 treatment of outdoor_delta.
                diag = result.detected_tau_diagnostics.get(name)
                if diag is not None and diag.boundary_hit:
                    _LOGGER.info(
                        "%sAuto lag-tau skipped (rail): %s [%s] τ=%.0fs "
                        "(boundary_hit, non-identifiable) — smoothed "
                        "prior NOT updated.",
                        self._log_prefix, name, mode_tag,
                        result.detected_tau[name],
                    )
                    continue
                tau_new = result.detected_tau[name]
                key = f"{name}:{mode_tag}"

                # Update smoothed estimate (always, for tracking)
                tau_old = self._detected_lag_tau.get(key)
                if tau_old is None:
                    tau_smoothed = tau_new
                else:
                    tau_smoothed = _TAU_SMOOTH_ALPHA * tau_new + (1 - _TAU_SMOOTH_ALPHA) * tau_old
                self._detected_lag_tau[key] = tau_smoothed

                # Count consistent detections: within ±30% of smoothed
                count = self._detected_lag_tau_count.get(key, 0)
                if tau_old is None or tau_old < 60:
                    # First detection or near-zero: always count
                    count += 1
                elif abs(tau_new - tau_old) / max(tau_old, 1.0) < 0.3:
                    count += 1
                else:
                    # Inconsistent — reset count, keep smoothed estimate
                    count = 1
                self._detected_lag_tau_count[key] = count

                # β-frozen gate: feature index in the RLS model is
                # j + 2 (intercept + outdoor_delta come first).
                coeff_idx = j + 2
                beta_frozen = (
                    coeff_idx < rls.n and rls.frozen[coeff_idx]
                )

                if count >= _TAU_CONFIRM_COUNT and not beta_frozen:
                    m_input["lag_tau"] = tau_smoothed
                    _LOGGER.info(
                        "%sAuto lag-tau applied: %s [%s] → %.0fs (%.0f min), "
                        "%d consistent detections",
                        self._log_prefix, name, mode_tag,
                        tau_smoothed, tau_smoothed / 60, count,
                    )
                elif beta_frozen:
                    _LOGGER.info(
                        "%sAuto lag-tau held: %s [%s] → %.0fs (%.0f min), "
                        "%d detections — β still frozen, keeping user-configured "
                        "lag_tau=%.0fs",
                        self._log_prefix, name, mode_tag,
                        tau_smoothed, tau_smoothed / 60, count,
                        float(m_input.get("lag_tau", 0.0)),
                    )
                else:
                    _LOGGER.info(
                        "%sAuto lag-tau pending: %s [%s] → %.0fs (%.0f min), "
                        "%d/%d detections before applying",
                        self._log_prefix, name, mode_tag,
                        tau_smoothed, tau_smoothed / 60,
                        count, _TAU_CONFIRM_COUNT,
                    )


        # ── Residual time-of-day analysis ──
        beta_for_residuals = result.beta_blended if result.beta_blended else result.beta_batch
        self._last_residual_patterns = analyze_residuals_by_hour(
            observations, beta_for_residuals, n_features=rls.n,
            feature_order=self._feature_order,
            model_inputs=self._inputs.model_inputs,
        )
        if self._last_residual_patterns:
            for p in self._last_residual_patterns:
                _LOGGER.info(
                    "%sResidual pattern: %02d:00–%02d:59 mean=%.2f°C (%d obs)",
                    self._log_prefix, p.start_hour, p.end_hour,
                    p.mean_residual, p.n_observations,
                )

        # ── Belsley VDP collinearity diagnostic ──
        # Compute per-variable variance decomposition to identify which
        # features share ill-conditioned components.  Cached for the
        # multicollinearity repair check. Belsley (1980) VDP decomposes
        # Var(β̂) over the *actual* fit design matrix, so eligibility must match
        # the fit's → is_fit_eligible (the single-sourced predicate).
        coeff_names_vdp = self._features.names
        eligible = [o for o in observations if is_fit_eligible(o)]
        if len(eligible) >= 2 * rls.n:
            vdp_X: list[list[float]] = []
            for o in eligible:
                vec = build_feature_vector_from_raw(
                    o, self._inputs.model_inputs, self._feature_order,
                )
                if vec is not None:
                    vdp_X.append(vec)
            if len(vdp_X) >= 2 * rls.n:
                self._cached_collinear_groups = compute_belsley_diagnostics(
                    vdp_X, n_features=rls.n, n_obs=len(vdp_X),
                    feature_names=coeff_names_vdp,
                )
                for g in self._cached_collinear_groups:
                    _LOGGER.info(
                        "%sBelsley VDP: %s share ill-conditioned component (CI=%.0f)",
                        self._log_prefix,
                        " and ".join(g.features),
                        g.condition_index,
                    )
        else:
            self._cached_collinear_groups = []

        # ── Drift detection: track per-coefficient correction direction ──
        if result.beta_blended and result.beta_current:  # pragma: no branch — beta_blended/beta_current empty only when WLS rejected
            n = min(len(result.beta_blended), len(result.beta_current))
            signs = []
            for i in range(n):
                delta = result.beta_blended[i] - result.beta_current[i]
                if abs(delta) < 1e-4:
                    signs.append(0)
                elif delta > 0:
                    signs.append(1)
                else:
                    signs.append(-1)
            # Initialize history on first cycle
            if not self._drift_correction_signs:
                self._drift_correction_signs = [[] for _ in range(n)]
            # Extend history if model grew (new input added)
            while len(self._drift_correction_signs) < n:
                self._drift_correction_signs.append([])
            for i in range(n):
                self._drift_correction_signs[i].append(signs[i])
                # Keep only the last 10 cycles (5 days) of history
                if len(self._drift_correction_signs[i]) > 10:
                    self._drift_correction_signs[i].pop(0)

        # Track maturity: at least one batch cycle without recommending update
        if not result.recommend_update:
            self._has_had_stable_batch = True

        # Signal batch completion for tuning health checks
        if hasattr(self._entity, "_config_entry_id"):  # pragma: no branch — entity contract guarantees this
            async_dispatcher_send(
                self._hass,
                SIGNAL_PI_BATCH_COMPLETE.format(self._entity._config_entry_id),
            )

    def get_drifting_coefficients(self) -> list[tuple[int, str, int]]:
        """Return coefficients with persistent same-direction correction.

        Returns list of (index, direction_label, consecutive_count) for
        coefficients that have been corrected in the same direction for
        >= drift_threshold consecutive cycles.
        """
        drifting = []
        coeff_names = self._features.names

        for i, history in enumerate(self._drift_correction_signs):
            if len(history) < self._drift_threshold:
                continue
            # Check the most recent drift_threshold entries
            recent = history[-self._drift_threshold:]
            if all(s == 1 for s in recent):
                name = coeff_names[i] if i < len(coeff_names) else f"β{i}"
                drifting.append((i, name, len([s for s in history if s == recent[0]])))
            elif all(s == -1 for s in recent):
                name = coeff_names[i] if i < len(coeff_names) else f"β{i}"
                drifting.append((i, name, len([s for s in history if s == recent[0]])))
        return drifting

    # ── Probe A diagnostic properties ─────────────────────────────────

    @property
    def ff_refit_recommended(self) -> bool:
        """True iff the cross-incident probe pattern signals FF mis-id.

        Per [[project-138-phase2-decisions]] §"Across-incident pattern
        detection": 3-of-5 hp_excess_significant probes → strong
        evidence of persistent FF mis-id, warrants an unscheduled
        batch WLS refit.  This property is observability-only in this
        commit — automatic refit triggering (overriding the 12h
        cadence) is a follow-up.  Consumers today: debug bundles,
        diagnostic attributes, optional HA Repairs (when wired)."""
        return self._probe_history.hp_excess_pattern()

    @property
    def probe_history_size(self) -> int:
        """Count of completed probes recorded (≤ ProbeHistory max_size)."""
        return len(self._probe_history)

    # ── Buffer / batch sensor properties ──────────────────────────────

    @property
    def _active_buffer(self) -> DiversityAwareBuffer:
        """Return the observation buffer for the active HVAC mode.

        Defaults to heat buffer when mode is ambiguous (OFF, HEAT_COOL,
        None) — heat is the dominant mode and buffer sensors should
        report useful data in the default state.
        """
        is_cooling = self._entity._attr_hvac_mode in (HVACMode.COOL, HVACMode.DRY)
        return self._observation_buffer_cool if is_cooling else self._observation_buffer_heat

    # The per-value buffer/batch sensor stats (total / eligible /
    # oldest_age_hours / leverage_max / batch_outliers_excluded) are no
    # longer exposed as live properties: the sensors read them from the
    # TickOutput snapshot instead (``_buf_snap`` in ``_build_tick_output``
    # for the buffer stats; ``batch_learning.n_outliers_excluded`` for
    # outliers), completing tick-first Stage 7c. Do not re-add getattr
    # wrappers here — that is the drift pattern F#2/F#3 removed.
    # ``_active_buffer`` stays: still used by the batch/tick path.

    # ── Hook methods (called by climate entity) ──────────────────────

    def get_extra_stored_data(self) -> PIExtraStoredData | None:
        """Return PI data for RestoreEntity's ExtraStoredData persistence."""
        if not self._pi_enabled:
            return None
        return PIExtraStoredData(
            pi_integral=self._pi_integral,
            desired_temp=self._desired_temp,
            hp_setpoint=self._hp_setpoint,
            integral_convergence=self._metrics.integral_convergence,
            itae_accumulator=self._metrics.itae_accumulator,
            comfort_violation_hours=self._metrics.comfort_violation_hours,
            setpoint_changes=self._metrics.setpoint_changes,
            controllable_itae=self._metrics.controllable_itae,
            uncontrollable_itae=self._metrics.uncontrollable_itae,
            controllable_cvh=self._metrics.controllable_cvh,
            uncontrollable_cvh=self._metrics.uncontrollable_cvh,
            ff_load_fraction=self._metrics.ff_load_fraction,
            rls_heat_model=self._rls_heat.as_dict(),
            rls_cool_model=self._rls_cool.as_dict(),
            # Layout the RLS betas / seeds were written under, so restore can
            # remap by name if a model input is added/removed before reload.
            feature_names=list(self._features.names),
            feedback_trust=dict(self._feedback.trust),
            lag_filter_states=self._inputs.get_lag_states(),
            heat_seeds_at_learn=list(self._heat_seeds),
            cool_seeds_at_learn=list(self._cool_seeds),
            ki_at_save=self._pi_ki,
            tau_estimate=self._plant_id.tau,  # backward compat
            tau_observations=self._plant_id.observations,  # backward compat
            plant_identifier_state=self._plant_id.as_dict(),
            observation_buffer_heat=self._observation_buffer_heat.as_list(),
            observation_buffer_cool=self._observation_buffer_cool.as_list(),
            greybox_buffer=self._greybox_buffer.as_list(),
            greybox_prior_state=self._greybox_prior_state.to_dict(),
            drift_correction_signs=self._drift_correction_signs,
            last_batch_result=(
                {
                    **dataclasses.asdict(self._last_batch_result),
                    "held_features": list(self._last_batch_result.held_features),
                }
                if self._last_batch_result is not None
                else None
            ),
            last_batch_wallclock=self._last_batch_wallclock,
            tuning_alert_counters={
                **self._tuning_alert_counters,
                "had_stable_batch": int(self._has_had_stable_batch),
                "greybox_has_been_good": int(self._greybox_has_been_good),
            },
            tuning_alert_snapshots=dict(self._tuning_alert_snapshots),
            head_calibration_min_heat=self._head_calibration_min_heat,
            head_calibration_max_heat=self._head_calibration_max_heat,
            head_calibration_min_cool=self._head_calibration_min_cool,
            head_calibration_max_cool=self._head_calibration_max_cool,
            regime_probe_state=self._regime_probe.as_dict(),
            boundary_estimator_state=self._boundary_estimator.as_dict(),
            exclusion_count=self._exclusion_count,
            auto_perturb_state=self._auto_perturb.as_dict(),
            manual_override_heat=list(self._manual_override_heat),
            manual_override_cool=list(self._manual_override_cool),
            batch_cycle_count=self._batch_cycle_count,
            control_active=self._control_active,
            ff_enabled=self._pi_ff_enabled,
            batch_wls_enabled=self._pi_batch_wls_enabled,
            plant_id_enabled=self._pi_plant_id_enabled,
            detected_lag_tau=dict(self._detected_lag_tau),
            detected_lag_tau_counts=dict(self._detected_lag_tau_count),
            pi_event_log_enabled=self._pi_event_log_enabled,
            saved_at_wallclock=self._utcnow_fn().isoformat(),
            cusum_s_pos=self._cusum_state.s_pos,
            cusum_s_neg=self._cusum_state.s_neg,
            cusum_cooldown_until_epoch=(
                self._cusum_cooldown_until.timestamp()
                if self._cusum_cooldown_until is not None
                else 0.0
            ),
            # Persist residual values only (timestamps are mono_time which
            # resets across reboot — meaningless to persist). Restored
            # residuals are timestamped to now on load so they evict over
            # the next 12h window, providing warm σ̂ through the transition.
            cusum_window_residuals=[r for _, r in self._cusum_state.window],
            # Queued detections not yet drained into HA Repairs.  Persisted
            # so a restart between batches doesn't discard the actionable
            # evidence while the detector's fired-state (above) survives.
            anomaly_events=[e.as_dict() for e in self._anomaly_events],
        )

    def restore_extra_stored_data(self, data: PIExtraStoredData) -> None:
        """Restore PI data from ExtraStoredData."""
        # Scale integral if ki changed since last save, so the I-term
        # contribution (ki * integral) stays the same magnitude.
        if data.ki_at_save > 0 and data.ki_at_save != self._pi_ki:
            scale = data.ki_at_save / self._pi_ki
            _LOGGER.info(
                "PI: scaling integral %.2f by %.2f (ki changed %.3f → %.3f)",
                data.pi_integral, scale, data.ki_at_save, self._pi_ki,
            )
            self._pi_integral = data.pi_integral * scale
        else:
            self._pi_integral = data.pi_integral
        if data.desired_temp is not None:
            self._desired_temp = data.desired_temp
        if data.hp_setpoint is not None:
            self._hp_setpoint = data.hp_setpoint
        self._metrics.integral_convergence = data.integral_convergence
        self._metrics.itae_accumulator = data.itae_accumulator
        self._metrics.comfort_violation_hours = data.comfort_violation_hours
        self._metrics.setpoint_changes = data.setpoint_changes
        self._metrics.controllable_itae = data.controllable_itae
        self._metrics.uncontrollable_itae = data.uncontrollable_itae
        self._metrics.controllable_cvh = data.controllable_cvh
        self._metrics.uncontrollable_cvh = data.uncontrollable_cvh
        self._metrics.ff_load_fraction = data.ff_load_fraction
        self._feedback.restore(data.feedback_trust)
        # Restore RLS models if available. Pass seed_coefficients so that
        # if model inputs changed (different vector length), new inputs get
        # seeded instead of zeroed.
        # If the feature layout changed since the save (a model input added/
        # removed shifts the time-of-day tail), build a map from each current
        # feature index to its index in the saved vector — None for a feature
        # that didn't exist then. Restore remaps betas / seeds through this
        # instead of a positional prefix copy. None → unchanged/legacy save →
        # positional fallback.
        _restore_map = self._build_restore_map(data.feature_names)
        _frozen_at_init = self._features.frozen_mask()
        if data.rls_heat_model:
            self._rls_heat = RLSModel.from_dict(
                data.rls_heat_model, self._n_model_inputs,
                restore_map=_restore_map,
                frozen_at_init=_frozen_at_init,
                seed_coefficients=self._heat_seeds,
                coeff_clamps=self._rls_heat_clamps,
                feature_scales=self._feature_scales,
            )
        if data.rls_cool_model:
            self._rls_cool = RLSModel.from_dict(
                data.rls_cool_model, self._n_model_inputs,
                restore_map=_restore_map,
                frozen_at_init=_frozen_at_init,
                seed_coefficients=self._cool_seeds,
                coeff_clamps=self._rls_cool_clamps,
                feature_scales=self._feature_scales,
            )
        # Restore per-mode observation buffers for batch learning.
        _n_buf_features = len(self._feature_order)
        _model_inputs_cfg = self._inputs.model_inputs
        if data.observation_buffer_heat:
            self._observation_buffer_heat = DiversityAwareBuffer.from_list(
                data.observation_buffer_heat,
                n_features=_n_buf_features,
                feature_order=self._feature_order,
                model_inputs=_model_inputs_cfg,
            )
        if data.observation_buffer_cool:
            self._observation_buffer_cool = DiversityAwareBuffer.from_list(
                data.observation_buffer_cool,
                n_features=_n_buf_features,
                feature_order=self._feature_order,
                model_inputs=_model_inputs_cfg,
            )

        # Restore grey-box observation buffer.
        if data.greybox_buffer:
            self._greybox_buffer = GreyboxBuffer.from_list(
                data.greybox_buffer,
                solar_entity=find_solar_entity(self._model_inputs),
            )

        # Restore grey-box prior chain. Missing → cold-start defaults.
        if data.greybox_prior_state:
            self._greybox_prior_state = PriorState.from_dict(
                data.greybox_prior_state,
            )

        # Restore head calibration bounds and probe state
        self._head_calibration_min_heat = data.head_calibration_min_heat
        self._head_calibration_max_heat = data.head_calibration_max_heat
        self._head_calibration_min_cool = data.head_calibration_min_cool
        self._head_calibration_max_cool = data.head_calibration_max_cool

        # Migrate legacy hp_deadband_estimate into cal_max if cal is still
        # at default (first restore after upgrade).  The old estimate was the
        # positive-side bound — seed cal_max from it.
        if (data.hp_deadband_estimate_heat != 0.5
                and self._head_calibration_max_heat == 2.0):
            self._head_calibration_max_heat = data.hp_deadband_estimate_heat
            _LOGGER.info(
                "%sMigrated hp_deadband_estimate_heat %.2f → cal_max",
                self._log_prefix, data.hp_deadband_estimate_heat,
            )
        if (data.hp_deadband_estimate_cool != 0.5
                and self._head_calibration_max_cool == 2.0):
            self._head_calibration_max_cool = data.hp_deadband_estimate_cool
            _LOGGER.info(
                "%sMigrated hp_deadband_estimate_cool %.2f → cal_max",
                self._log_prefix, data.hp_deadband_estimate_cool,
            )
        if data.regime_probe_state:
            self._regime_probe.restore(data.regime_probe_state)
        if data.boundary_estimator_state:
            self._boundary_estimator.restore(data.boundary_estimator_state)
        if (self._head_calibration_min_heat > -2.0 or self._head_calibration_max_heat < 2.0
                or self._head_calibration_min_cool > -2.0 or self._head_calibration_max_cool < 2.0):
            _LOGGER.debug(
                "%sRestored head calibration: heat [%.1f, %.1f]°C, "
                "cool [%.1f, %.1f]°C",
                self._log_prefix,
                self._head_calibration_min_heat, self._head_calibration_max_heat,
                self._head_calibration_min_cool, self._head_calibration_max_cool,
            )

        # Restore anomaly exclusion count
        self._exclusion_count = data.exclusion_count

        # Restore auto-perturbation counters
        if data.auto_perturb_state:
            self._auto_perturb.restore(data.auto_perturb_state)

        # Restore manual override state (three-state: None/True/False).
        # Empty list means pre-override data → all None (auto-gating).
        n = self._rls_heat.n
        if data.manual_override_heat:
            self._manual_override_heat = [
                v if v is not None and isinstance(v, bool) else None
                for v in data.manual_override_heat
            ]
            # Pad if model grew
            while len(self._manual_override_heat) < n:
                self._manual_override_heat.append(None)
        if data.manual_override_cool:
            self._manual_override_cool = [
                v if v is not None and isinstance(v, bool) else None
                for v in data.manual_override_cool
            ]
            while len(self._manual_override_cool) < n:
                self._manual_override_cool.append(None)

        self._batch_cycle_count = data.batch_cycle_count

        # Restore drift detection history
        if data.drift_correction_signs:
            self._drift_correction_signs = data.drift_correction_signs
        # Restore tuning alert counters and snapshots
        if data.tuning_alert_counters:
            # Migration from pre39: filter out snapshot keys from old combined dict.
            # Remove this filter once all installs have restarted on pre39+.
            self._tuning_alert_counters = {
                k: int(v) for k, v in data.tuning_alert_counters.items()
                if not k.startswith("freeze_rms_")
            }
            self._has_had_stable_batch = bool(
                self._tuning_alert_counters.get("had_stable_batch", False)
            )
            self._greybox_has_been_good = bool(
                self._tuning_alert_counters.get("greybox_has_been_good", False)
            )
        if data.tuning_alert_snapshots:
            self._tuning_alert_snapshots = {
                k: float(v) for k, v in data.tuning_alert_snapshots.items()
            }
        # Restore last batch result for diagnostics continuity
        if data.last_batch_result is not None:
            br = data.last_batch_result
            # Convert held_features back to set (serialized as list)
            if "held_features" in br and isinstance(br["held_features"], list):  # pragma: no branch — persistence-format defensive — held_features always serialized as list
                br["held_features"] = set(br["held_features"])
            # Diagnostics are transient observability for debug bundles —
            # asdict() flattens LagTauDiagnostic to dicts on save, so drop
            # the field on restore and let it repopulate on the next batch.
            br.pop("detected_tau_diagnostics", None)
            self._last_batch_result = BatchResult(**br)
            self._metrics.batch_model_rms = self._last_batch_result.residual_rms
        if data.last_batch_wallclock:
            self._last_batch_wallclock = data.last_batch_wallclock
        # Seed change detection: if user edited a seed since last save,
        # reset that coefficient to the new seed and increase its uncertainty.
        # Coefficients with unchanged seeds keep their learned values.
        self._apply_seed_changes(
            data.heat_seeds_at_learn, self._heat_seeds, self._rls_heat,
            restore_map=_restore_map,
        )
        self._apply_seed_changes(
            data.cool_seeds_at_learn, self._cool_seeds, self._rls_cool,
            restore_map=_restore_map,
        )
        # Restore runtime subsystem toggle states
        self._control_active = data.control_active
        self._pi_ff_enabled = data.ff_enabled
        self._pi_batch_wls_enabled = data.batch_wls_enabled
        self._pi_plant_id_enabled = data.plant_id_enabled
        self._pi_event_log_enabled = data.pi_event_log_enabled
        # Restore CUSUM anomaly-detection state.  Without this, every
        # restart resets the accumulators (delaying detection) and
        # forgets the cooldown timer (allowing the same anomaly to
        # re-emit if a restart lands within the 30-min window).  Cooldown
        # epoch=0 means none active; otherwise convert epoch back to a
        # UTC-aware datetime to match the comparison semantics in
        # ``_update_cusum`` (which uses ``dt_util.utcnow()``).
        self._cusum_state.s_pos = data.cusum_s_pos
        self._cusum_state.s_neg = data.cusum_s_neg
        if data.cusum_cooldown_until_epoch > 0.0:
            self._cusum_cooldown_until = dt_util.utc_from_timestamp(
                data.cusum_cooldown_until_epoch,
            )
        else:
            self._cusum_cooldown_until = None
        # Restore residual window so σ̂ has a warm estimate immediately
        # rather than blanking detection through the CUSUM_WARMUP_N ramp-up
        # after every restart. Mono_time isn't preserved across reboot, so
        # timestamp each restored residual as "now" — they'll evict
        # naturally over the next 12h window.
        if data.cusum_window_residuals:
            self._cusum_state.window.clear()
            restore_mono = self._monotonic()
            self._cusum_state.window.extend(
                (restore_mono, float(r)) for r in data.cusum_window_residuals
            )
        # Restore the queued anomaly events so a restart between batches
        # doesn't drop detections the next drain would surface to Repairs.
        # Corrupt entries are skipped individually rather than failing the
        # whole restore (a lost repair notification is recoverable; losing
        # all restored state is not).
        if data.anomaly_events:
            restored_events: list[AnomalyEvent] = []
            for raw in data.anomaly_events:
                try:
                    restored_events.append(AnomalyEvent.from_dict(raw))
                except (KeyError, ValueError, TypeError):
                    _LOGGER.warning(
                        "%sDropping unparseable persisted anomaly event: %s",
                        self._log_prefix, raw,
                    )
            self._anomaly_events = restored_events
        # Restore lag filter states
        if data.lag_filter_states:
            self._inputs.restore_lag_states(data.lag_filter_states)
        # Restore detected lag-tau (keyed by "name:mode") and apply the
        # best confirmed tau for each input.  On restore we don't know
        # the current mode yet, so apply whichever mode has more
        # confirmations (the more-exercised estimate).  Same β-frozen
        # gate as the live batch path: only apply if the originating
        # mode's β for that feature is unfrozen — applying a free-β τ
        # to a held-β filter is a joint-identifiability mismatch.
        if data.detected_lag_tau:
            self._detected_lag_tau = dict(data.detected_lag_tau)
            self._detected_lag_tau_count = dict(data.detected_lag_tau_counts)
            self._drop_railed_lag_taus()
            self._apply_confirmed_lag_taus()
        # Restore plant estimate and recompute IMC gains
        if self._plant_id.enabled:
            restore_data = data.plant_identifier_state or {}
            # Migration: if no plant_identifier_state, use old single-tau fields
            if not restore_data and data.tau_estimate > 0:
                restore_data = {
                    "tau_estimate": data.tau_estimate,
                    "tau_observations": data.tau_observations,
                }
            if restore_data:
                old_ki = self._pi_ki
                gains = self._plant_id.restore(restore_data)
                self._apply_gain_update(gains)
                # Re-scale integral for the restored ki (overrides the earlier
                # scaling which used the seed-derived ki, not the restored ki)
                if old_ki != self._pi_ki:
                    rescale = old_ki / self._pi_ki
                    self._pi_integral *= rescale
                    _LOGGER.debug(
                        "PI: re-scaled integral for restored plant "
                        "(ki %.4f → %.4f, scale %.2f)",
                        old_ki, self._pi_ki, rescale,
                    )

    def _build_restore_map(
        self, saved_names: list[str] | None
    ) -> list[int | None] | None:
        """Map each current feature index → its index in the saved layout.

        Returns None (→ positional restore) when there are no saved names
        (legacy save) or the layout is unchanged. Otherwise returns a list
        where entry ``i`` is the saved-vector index feeding current feature
        ``i``, or None if that feature is new since the save.
        """
        current = self._features.names
        if not saved_names or saved_names == current:
            return None
        saved_idx = {name: i for i, name in enumerate(saved_names)}
        return [saved_idx.get(name) for name in current]

    def _apply_seed_changes(
        self,
        old_seeds: list[float],
        new_seeds: list[float],
        rls_model: RLSModel,
        restore_map: list[int | None] | None = None,
    ) -> None:
        """Detect seed changes and selectively reset affected coefficients.

        Compares seeds stored at last persist with current config seeds.
        For each coefficient where the seed changed, reset to new seed
        and increase P diagonal (high uncertainty → fast re-learning).

        ``restore_map`` (from :meth:`_build_restore_map`) aligns the saved
        seeds to the current layout when a model input was added/removed, so a
        shifted position doesn't compare a feature against an unrelated
        neighbour; features new since the save are skipped (already at their
        fresh seed). None → positional (unchanged layout / legacy save).
        """
        if not old_seeds:
            return  # No stored seeds (first run or pre-seed-detection data)
        n = min(len(new_seeds), rls_model.n)
        for i in range(n):
            src = restore_map[i] if restore_map is not None else i
            if src is None or src >= len(old_seeds):
                continue  # new feature (or truncated) — keep its fresh seed
            old_seed = old_seeds[src]
            if abs(old_seed - new_seeds[i]) > 0.001:
                scale = rls_model.feature_scales[i]
                old_val_phys = rls_model.beta[i] / scale
                rls_model.beta[i] = new_seeds[i] * scale  # normalized space
                rls_model.beta_seed[i] = new_seeds[i] * scale
                _LOGGER.info(
                    "Seed changed for coefficient %d: %.4f → %.4f "
                    "(learned was %.4f, reset)",
                    i, old_seed, new_seeds[i], old_val_phys,
                )

    async def set_temperature(
        self, temperature: float | None, hvac_mode: str | None = None
    ) -> bool:
        """Handle temperature set when PI is active. Returns True if send needed."""
        if temperature is None:
            return False
        e = self._entity
        if hvac_mode is not None:
            await e.set_mode(hvac_mode)
        old_desired = self._desired_temp
        self._desired_temp = temperature
        # Emit user-setpoint-change event for the event log
        if old_desired != temperature:
            self._emit_event(
                TickEventKind.SETPOINT_CHANGE_USER,
                SetpointChangeUserPayload(
                    from_setpoint=old_desired,
                    to_setpoint=temperature,
                ),
            )
        self._auto_perturb.abort("user_setpoint_change")
        self._plant_id.cancel_observation()
        # Bumpless transfer on user setpoint change: 2-DOF PI with setpoint
        # weighting b has u_P = kp·(b·r − y); a setpoint jump Δr causes
        # Δu_P = kp·b·Δr.  Cancel that with ΔI = (kp·b/ki)·(r_old − r_new)
        # so total (P+I) output is continuous across the step.  Applied
        # uniformly for any |Δr| — the previous >2°C "zero integral"
        # branch was removed after empirical evaluation showed it
        # interfered with the controller's natural settling on large
        # setpoint changes without principled benefit.
        if old_desired is not None:  # pragma: no branch — old_desired None only on first ever tick before persistence
            old_c = TemperatureConverter.convert(
                old_desired, e.temperature_unit, UnitOfTemperature.CELSIUS,
            )
            new_c = TemperatureConverter.convert(
                temperature, e.temperature_unit, UnitOfTemperature.CELSIUS,
            )
            self._pi_integral += (
                self._pi_kp * self._pi_setpoint_weight / self._pi_ki
            ) * (old_c - new_c)
        if e._attr_hvac_mode != HVACMode.OFF:
            e.power_mode = STATE_ON
        return await self._pi_tick()

    async def on_remote_change(self, reported_temp_ir_unit: float) -> bool:
        """Physical remote detected — update desired temp. Returns True if send needed.

        Called by climate.py when state-diff classification determines a physical
        remote was used (IrReceived + state changed). The reported temperature is
        in IR protocol units (typically °C).
        """
        if not self._pi_enabled or self._desired_temp is None or self._pi_paused:
            return False
        e = self._entity
        desired_in_entity_unit = TemperatureConverter.convert(
            reported_temp_ir_unit, e._ir_temp_unit, e.temperature_unit
        )
        _LOGGER.info(
            "%sPhysical remote detected: reported=%s -> desired=%s",
            self._log_prefix, reported_temp_ir_unit, desired_in_entity_unit,
        )
        old_desired = self._desired_temp
        self._desired_temp = desired_in_entity_unit
        self._hp_setpoint = reported_temp_ir_unit
        # Bumpless transfer (P-cancel — see set_temperature for derivation).
        # Applied uniformly for any |Δr|; the previous >2°C "zero integral"
        # branch was removed alongside its set_temperature counterpart.
        if old_desired != desired_in_entity_unit:
            old_c = TemperatureConverter.convert(
                old_desired, e.temperature_unit, UnitOfTemperature.CELSIUS,
            )
            new_c = TemperatureConverter.convert(
                desired_in_entity_unit, e.temperature_unit, UnitOfTemperature.CELSIUS,
            )
            self._pi_integral += (
                self._pi_kp * self._pi_setpoint_weight / self._pi_ki
            ) * (old_c - new_c)
        return await self._pi_tick()

    async def pi_tick(self, now: datetime | None = None) -> bool:
        """Run PI tick. Returns True if send needed. Public API for climate.py.

        Pending-event lifecycle: events accumulate via ``_emit_event`` and
        are consumed (packaged + cleared) inside ``_build_tick_output``,
        not here.  The older "clear at start of tick" pattern allowed the
        same event to appear in every TickOutput between two ticks because
        HA can call ``async_write_ha_state`` (→ ``fire_dispatcher`` →
        ``_build_tick_output``) several times per logical tick.
        """
        return await self._pi_tick(now)

    async def sensor_changed(self, was_none: bool) -> bool:
        """Handle temp sensor update. Returns True if send needed."""
        return await self._pi_async_sensor_changed(was_none=was_none)

    def get_ir_temp(self) -> float:
        """Return PI-computed setpoint for IR command.

        Safety clamp: no residential HVAC accepts temps outside 0-50°C.
        This catches corrupted _min_temp_c/_max_temp_c (e.g., from bad
        config migration) that would let the PI send impossible temps.
        """
        assert self._hp_setpoint is not None
        # TODO: round() assumes 1°C vendor resolution; use vendor setpoint_step
        return max(0, min(50, round(self._hp_setpoint)))

    def get_extra_state_attributes(self) -> dict[str, Any]:
        """Return PI state attributes to merge into entity attributes."""
        if not self._pi_enabled:
            return {}
        # RLS coefficient names
        coeff_names = self._features.names

        # Coefficients in user-facing seed space (positive = warms room).
        rls_heat_seeds = {
            coeff_names[i]: round(self._coef_in_seed_space(self._rls_heat, i), 4)
            for i in range(min(len(coeff_names), self._rls_heat.n))
        }
        rls_cool_seeds = {
            coeff_names[i]: round(self._coef_in_seed_space(self._rls_cool, i), 4)
            for i in range(min(len(coeff_names), self._rls_cool.n))
        }

        return {
            ATTR_HP_SETPOINT: self._hp_setpoint,
            ATTR_PI_INTEGRAL: round(self._pi_integral, 3),
            "d_term": round(self._pi_d_filtered, 3),
            "tracking_mode": self._supplemental.tracking_mode,
            "tracking_sources": self._supplemental.tracking_sources,
            "supplemental_assist": self._supplemental.assist_active,
            ATTR_DESIRED_TEMP: self._desired_temp,
            ATTR_FF_OFFSET: round(self._ff_offset, 2),
            "rls_heat_seeds": rls_heat_seeds,
            "rls_cool_seeds": rls_cool_seeds,
            "rls_observation_count": self._rls_heat.observation_count,
            "control_active": self._control_active,
            "ff_enabled": self._pi_ff_enabled,
            "batch_wls_enabled": self._pi_batch_wls_enabled,
            "plant_id_enabled": self._pi_plant_id_enabled,
            "ff_learning_suppressed": self._disturbance_suppress_active,
            "integral_convergence": round(self._metrics.integral_convergence, 2),
            "room_temp_rate": round(self._room_temp_rate, 4),  # °C/min
            "effective_kp": round(self._pi_kp, 3),
            "effective_ki": round(self._pi_ki, 4),
            "tau_estimate": round(self._plant_id.tau, 1) if self._plant_id.enabled else None,  # backward compat
            "tau_fast": round(self._plant_id.plant.tau_fast.value, 1) if self._plant_id.enabled else None,
            "tau_slow": round(self._plant_id.plant.tau_slow.value, 1) if self._plant_id.enabled else None,
            "tau_observations": self._plant_id.observations if self._plant_id.enabled else None,  # backward compat
            "tau_fast_observations": self._plant_id.plant.tau_fast.observations if self._plant_id.enabled else None,
            "tau_slow_observations": self._plant_id.plant.tau_slow.observations if self._plant_id.enabled else None,
            "smith_correction": (
                round(self._smith.correction, 3) if self._smith is not None else None
            ),
            "setpoint_changes_total": self._metrics.setpoint_changes,
            "sensor_filtered": (
                round(self._sensor_filtered, 3)
                if self._sensor_filtered is not None else None
            ),
            "greybox_tau_eff": (
                round(self._last_greybox_result.tau_eff, 1)
                if self._last_greybox_result is not None else None
            ),
            "greybox_tau_agreement_pct": (
                round(self._last_greybox_result.tau_agreement_pct, 1)
                if self._last_greybox_result is not None
                and self._last_greybox_result.tau_agreement_pct is not None
                else None
            ),
            "greybox_rms": (
                round(self._last_greybox_result.residual_rms, 5)
                if self._last_greybox_result is not None else None
            ),
            "greybox_last_run": self._last_greybox_timestamp_iso,
            "greybox_gates_passed": (
                self._last_greybox_bridge.gates_passed
                if self._last_greybox_bridge is not None else None
            ),
            "greybox_k_eff": (
                round(self._last_greybox_bridge.k_eff, 3)
                if self._last_greybox_bridge is not None else None
            ),
            "greybox_buffer_size": len(self._greybox_buffer),
        }

    def _log_greybox_wls_comparison(
        self,
        bridge: GreyboxBridgeResult,
        wls_result: BatchResult,
    ) -> None:
        """Log side-by-side comparison of grey-box bridge β vs WLS β."""
        names = self._coeff_names()
        wls_beta = wls_result.beta_batch
        wls_se = wls_result.beta_std_err

        _LOGGER.info(
            "%sGrey-box vs WLS cross-validation (gates %s):",
            self._log_prefix,
            "PASS" if bridge.gates_passed else "FAIL",
        )
        for i in range(min(len(bridge.beta), len(wls_beta))):
            name = names[i] if i < len(names) else f"β{i}"
            gb = bridge.beta[i]
            ws = wls_beta[i]
            gb_se = bridge.beta_std_err[i]
            ws_se = wls_se[i] if i < len(wls_se) else float("inf")

            if gb is None:
                _LOGGER.info(
                    "%s  %s: WLS=%.4f (σ=%.4f), grey-box=N/A",
                    self._log_prefix, name, ws, ws_se,
                )
            else:
                diff = abs(gb - ws)
                pct = diff / max(abs(ws), 1e-6) * 100
                _LOGGER.info(
                    "%s  %s: WLS=%.4f (σ=%.4f), grey-box=%.4f (σ=%.4f), "
                    "diff=%.4f (%.0f%%)",
                    self._log_prefix, name, ws, ws_se, gb, gb_se, diff, pct,
                )

    def _coeff_names(self) -> list[str]:
        """Return coefficient name list from FeatureLayout."""
        return self._features.names

    def _coef_in_seed_space(self, rls: RLSModel, index: int) -> float:
        """Return coefficient at index in user-facing seed space.

        `RLSModel.beta_to_seed` (rls_model.py:281) implements `seed = -β_phys`,
        which matches the convention for `outdoor_delta` and model inputs but
        NOT for `intercept` (β_phys = seed directly; pi_controller.py:431) or
        `time_of_day` features (no user-facing seed convention).  This wrapper
        dispatches per FeatureLayout role so callers iterating all features
        get correctly-signed values.
        """
        role = self._features.role(index)
        if role in ("intercept", "time_of_day"):
            return rls.get_coefficient_physical(index)
        return rls.beta_to_seed(index)

    def _coeff_role(self, index: int) -> str:
        """Map coefficient index to its input_role string.

        Returns the FeatureLayout role for base features, or the model
        input's input_role config value for model_input features.
        Out-of-range indices return "other" (defensive).
        """
        if index < 0 or index >= self._features.n:
            return "other"
        role = self._features.role(index)
        if role != "model_input":
            return role
        m_idx = index - self._features.model_input_start
        if 0 <= m_idx < len(self._model_inputs):
            return str(self._model_inputs[m_idx].get("input_role", "other"))
        return "other"

    def _get_frozen_feature_set(self, rls: RLSModel) -> set[int]:
        """Return the set of frozen coefficient indices for batch WLS."""
        return {i for i in range(rls.n) if rls.frozen[i]}

    def _select_probe_reduction_size(
        self,
        *,
        current_c: float,
        is_heating: bool,
        desired_c: float,
        probe_duration_s: float,
    ) -> int:
        """Size the probe's HP setpoint reduction.

        Per the design ([[project-138-phase2-decisions]] §"Probe sizing"
        + Forssell-Ljung framing in [[project-138-lit-pass-2026-06-06]]):
        the probe ALWAYS runs when triggered — safety adjusts the
        AMOUNT of reduction, not whether to probe.  The trigger gate
        already requires room to be on the overtemp side of desired
        (room WARMER than desired in heating; COLDER than desired in
        cooling), so reducing HP is by construction the safer
        direction.

        Candidates in priority order (largest reduction first, biggest
        SNR): full HP-off, 2°C, 1°C, **passive (no reduction)**.  Pick
        the largest whose worst-case projected room drop stays within
        the comfort band.  The passive candidate (current setpoint =
        no change) is always trivially safe and acts as the floor of
        the candidate list — when HP is already at the actuator
        minimum, the probe runs as a passive observation window for
        ``room_temp_net_change``.

        Safety projection — two paths:

        **Predictor available**: use ``predict_idle_rate_greybox`` to
        evaluate at each candidate's hp_offset.  Picks the largest
        reduction whose projected room temp at probe end stays above
        ``desired − comfort_band`` (heating) / below
        ``desired + comfort_band`` (cooling).

        **No predictor / k_c at rail**: use lit-typical conservative
        worst-case fast envelope (Bacher-Madsen residential — UA_C
        ≈ 0.015 min⁻¹ at the upper end of typical, k_c assumed 0 to
        skip any HP-helps-compensate optimism).  Same algorithm, same
        safety predicate.  Per the user feedback (2026-06-08): "use
        realistic fast decay values so that it's safe in fast,
        unidentified."

        Always returns an int — never None.  When even 1°C reduction
        projects unsafe drop, the function returns the current
        setpoint (passive observation candidate), so the probe still
        runs to deposit observations for greybox convergence.
        """
        current_setpoint = int(round(self._hp_setpoint))

        if is_heating:
            comfort_floor = desired_c - self._cusum_probe_comfort_band
        else:
            comfort_floor = desired_c + self._cusum_probe_comfort_band

        # Candidates: full off, -2°C, -1°C, passive (current).  Filter to
        # the actuator's working range.  Order matters — first safe
        # candidate wins (priority = largest reduction).
        if is_heating:
            raw_candidates = [
                int(self._min_temp_c),
                current_setpoint - 2,
                current_setpoint - 1,
                current_setpoint,  # passive observation
            ]
        else:
            raw_candidates = [
                int(self._max_temp_c),
                current_setpoint + 2,
                current_setpoint + 1,
                current_setpoint,  # passive observation
            ]
        # Filter to actuator range; dedupe while preserving order.  The
        # passive candidate is always in range (current setpoint comes
        # from the controller's own clamping).
        seen: set[int] = set()
        candidates: list[int] = []
        for c in raw_candidates:
            if self._min_temp_c <= c <= self._max_temp_c and c not in seen:
                seen.add(c)
                candidates.append(c)

        probe_minutes = probe_duration_s / 60.0
        t_out = self._inputs.outdoor_temp

        # Pick the worst-case envelope coupling for "no predictor"
        # safety bound.  Bacher-Madsen residential: UA_C_PRIOR_MEAN =
        # 0.005, σ = 0.005 → 2σ-fast-end = 0.015 min⁻¹.  Within
        # UA_C_BOUNDS = (0.0002, 0.1).  Assumes HP doesn't help compensate
        # at the reduced setpoint (k_c = 0) so the projected drop is the
        # envelope's most aggressive plausible drain.
        from .greybox_observer import (
            UA_C_PRIOR_MEAN, UA_C_PRIOR_SIGMA,
            find_solar_entity,
        )
        ua_c_worst = UA_C_PRIOR_MEAN + 2.0 * UA_C_PRIOR_SIGMA

        have_predictor = (
            self._last_greybox_result is not None
            and t_out is not None
        )
        if have_predictor:
            raw_readings = self._inputs.build_raw_readings()
            solar_entity = find_solar_entity(self._inputs.model_inputs)
            solar = (
                raw_readings.get(solar_entity, 0.0)
                if solar_entity is not None else 0.0
            )

        for candidate in candidates:
            # Passive observation candidate is trivially safe — by
            # definition the controller is already at this setpoint.
            # No room behavior change versus baseline beyond what
            # would have happened anyway.
            if candidate == current_setpoint:
                return candidate

            hp_offset_candidate = float(candidate) - current_c

            if have_predictor:
                pred = predict_idle_rate_greybox(
                    self._last_greybox_result,
                    t_out=t_out,
                    t_a=current_c,
                    solar=solar,
                    hp_offset_during_probe=hp_offset_candidate,
                )
                if pred is not None:
                    projected_rate = pred.value
                else:
                    # Predictor declined (railed param).  Fall through
                    # to worst-case lit bound for this candidate.
                    projected_rate = self._lit_worst_case_rate(
                        ua_c_worst=ua_c_worst,
                        t_out=t_out if t_out is not None else current_c,
                        t_a=current_c,
                    )
            else:
                # No predictor — use lit worst-case fast envelope.
                # Outdoor temp may be missing entirely; fall back to
                # current_c (assumes no envelope drain — generous to
                # the candidate, but the comfort_band check below
                # still catches anything pathological).
                projected_rate = self._lit_worst_case_rate(
                    ua_c_worst=ua_c_worst,
                    t_out=t_out if t_out is not None else current_c,
                    t_a=current_c,
                )

            room_at_end = current_c + (projected_rate * probe_minutes)
            if is_heating:
                safe = room_at_end >= comfort_floor
            else:
                safe = room_at_end <= comfort_floor
            if safe:
                return candidate

        # Defensive: if no candidate satisfied safety (the passive
        # candidate should always pass), return passive.  This is
        # unreachable in normal flow because the passive candidate
        # has no projected change.
        return current_setpoint  # pragma: no cover

    @staticmethod
    def _lit_worst_case_rate(
        *, ua_c_worst: float, t_out: float, t_a: float,
    ) -> float:
        """Lit-typical worst-case envelope rate (no HP contribution).

        Per Bacher-Madsen residential thermal modeling: envelope drain
        dominates at fast time constants when HP isn't compensating.
        Returns the worst-plausible rate for safety projection (no
        k_c·hp_offset term — we assume HP doesn't help at the reduced
        setpoint as the safe assumption).

        Sign convention matches greybox: positive rate = room
        warming, negative = cooling.  In heating mode with cold
        outdoor (T_out < T_a), returns negative (room drains heat).
        """
        return ua_c_worst * (t_out - t_a)

    def _compute_probe_analysis(
        self,
        measurements,  # ProbeMeasurements from cusum_probe
        t_a_at_analyze: float,
    ) -> ProbeAnalysis | None:
        """Compose the multi-signal probe analysis at ANALYZE-now time.

        Called from the PI tick when ``cusum_probe.tick()`` returns
        ``analyze_now=True``.  Evaluates greybox + WLS-rate predictors
        at the actual hp_offset during the probe (supports
        reduced-setpoint probes), then calls
        :func:`probe_classifier.analyze_probe`.

        Returns None when no k_c estimate is available — without one,
        ``hp_excess`` can't be interpreted.  Direct-measurement signals
        (room_temp_net_change, hp_contribution) would still be useful
        in that case, but committing the analysis without a k_c
        anchor is misleading.  Probe observations still deposit into
        the greybox buffer via the normal observation-recording flow
        regardless of whether analysis runs (load-bearing per the lit
        pass — Forssell-Ljung informativeness restoration).
        """
        if measurements is None:  # pragma: no cover — cusum_probe pairs analyze_now=True with measurements; defensive guard
            return None
        # Resolve k_c_model with identifiability checks.  Per user
        # 2026-06-08 catch: a k_c at the lower rail (e.g., 0.001 from
        # the K_C_BOUNDS lower clamp) is NOT identified data — it's
        # an optimizer clamp.  Using that as the model in
        # `hp_excess = actual − k_c · Δoffset` produces an artifact
        # where any actual HP contribution registers as "excess"
        # because the model thinks HP barely contributes.  Same
        # discipline as `predict_idle_rate_greybox`: skip railed k_c.
        #
        # Greybox preferred (physics-grounded + Tikhonov priors).
        # WLS β_hp_offset fallback when greybox not yet fit, gated by
        # the bootstrap (n_rate_hp_off >= min) and a coefficient-of-
        # variation check (std_err / |β| < 0.5 — β is identified at
        # ≥ 2σ confidence).  If neither source is reliable, return
        # None — the probe still RUNS (it always runs when triggered;
        # the helper sized a reduction), but the action router won't
        # have hp_excess to act on.  Direct-measurement signals
        # (room_temp_net_change, hp_contribution) still flow through
        # `analyze_probe` with greybox=None / wls=None.
        from .greybox_observer import _BOUNDS_BY_NAME
        _RAIL_FRACTION = 0.01
        k_c_model: float | None = None

        # Try greybox first.
        if self._last_greybox_result is not None:
            k_c_gb = self._last_greybox_result.k_c
            lo, hi = _BOUNDS_BY_NAME["k_c"]
            rail_tol = max((hi - lo) * _RAIL_FRACTION, 1e-9)
            railed = k_c_gb <= lo + rail_tol or k_c_gb >= hi - rail_tol
            if not railed:
                k_c_model = k_c_gb

        # Fall back to WLS β_hp_offset.  Bootstrap + std_err check
        # together = "WLS reports it has identified this coefficient".
        if k_c_model is None and self._last_batch_result is not None:
            br = self._last_batch_result
            if (
                len(br.beta_rate) >= 3
                and len(br.beta_rate_std_err) >= 3
                and br.n_rate_hp_off >= DEFAULT_MIN_HP_OFF_OBSERVATIONS
            ):
                beta = br.beta_rate[2]  # hp_offset coefficient slot
                se = br.beta_rate_std_err[2]
                # Coefficient of variation: std_err small relative to
                # |β| → identified.  Threshold 0.5 = β is at least 2σ
                # above zero.  Mirrors the design's "tight std_err"
                # discussion for predictor confidence.
                if (
                    math.isfinite(se)
                    and se > 0
                    and abs(beta) > 0
                    and (se / abs(beta)) < 0.5
                ):
                    k_c_model = beta

        if k_c_model is None:
            return None

        t_out = self._inputs.outdoor_temp
        if t_out is None:  # pragma: no cover — cusum_probe is gated upstream on outdoor sensor availability
            return None

        # Solar value at probe time (whatever the model_input pipeline
        # has) — used by both predictors.
        raw_readings = self._inputs.build_raw_readings()
        from .greybox_observer import find_solar_entity
        solar_entity = find_solar_entity(self._inputs.model_inputs)
        solar = (
            raw_readings.get(solar_entity, 0.0)
            if solar_entity is not None else 0.0
        )

        # Greybox prediction at probe-time conditions
        gb_pred = predict_idle_rate_greybox(
            self._last_greybox_result,
            t_out=t_out,
            t_a=t_a_at_analyze,
            solar=solar,
            hp_offset_during_probe=measurements.hp_offset_during_probe,
        )
        # WLS rate prediction
        rate_feature_order = (
            self._feature_order[:2] + ["hp_offset"]
            + self._feature_order[2:]
        )
        import time as _time
        wls_pred = predict_idle_rate_wls(
            self._last_batch_result,
            feature_order=rate_feature_order,
            t_out=t_out,
            t_a=t_a_at_analyze,
            raw_readings=raw_readings,
            model_inputs=self._inputs.model_inputs,
            wall_time=_time.time(),
            hp_offset_during_probe=measurements.hp_offset_during_probe,
        )
        return analyze_probe(
            baseline_rate=measurements.baseline_rate,
            probe_rate=measurements.probe_rate,
            room_temp_start=measurements.room_temp_start,
            room_temp_end=measurements.room_temp_end,
            hp_offset_at_baseline=measurements.hp_offset_at_baseline,
            hp_offset_during_probe=measurements.hp_offset_during_probe,
            k_c_model=k_c_model,
            greybox=gb_pred,
            wls=wls_pred,
        )

    def _route_probe_action(
        self,
        analysis: ProbeAnalysis,
        is_heating: bool,
    ) -> bool:
        """Map probe analysis signals to a latch-arm decision.

        Returns True iff the probe outcome warrants arming the over-
        temp latch via ``LatchArmingTrigger.CUSUM_ANOMALY``.  The two
        triggering conditions (per [[project-138-phase2-decisions]]
        §"Action mapping") are independent — either is sufficient:

        1. **Room continued toward overtemp during HP-off** — additive
           source acting independently of HP.  Heating mode:
           ``room_temp_net_change > threshold``.  Cooling mode:
           ``< -threshold``.  HP-off is safe because HP isn't the
           cause; latching prevents HP from adding to the disturbance
           when it re-engages.
        2. **HP was overdriving** (``hp_excess_significant``) —
           multiplicative FF mis-id.  Removing HP fixed the overshoot.
           Latching keeps HP at min briefly until either the next FF
           refit lands or the room recovers; the existing
           ``overtemp_error ≤ 0`` exit will release naturally.

        Returns False otherwise (probe revealed no actionable signal —
        the analysis still records to ``_last_probe_analysis`` for
        diagnostics and the observation deposits to the greybox buffer
        via the normal recording flow, but no controller action).
        """
        # Direction-aware room temp signal.  Heating mode: net_change
        # > threshold means room rose despite HP-off.  Cooling mode:
        # symmetric (negative net_change beyond -threshold).
        net = analysis.room_temp_net_change
        threshold = self._cusum_probe_room_rise_threshold
        if is_heating:
            room_continued_toward_overtemp = net > threshold
        else:
            room_continued_toward_overtemp = net < -threshold

        return room_continued_toward_overtemp or analysis.hp_excess_significant

    def _evaluate_feature_unlocks(
        self,
        observations: list[Observation],
        current_phys: list[float],
        rls: RLSModel,
        is_heating: bool,
    ) -> None:
        """Evaluate per-feature unlock conditions via partial regressions.

        For each currently-frozen feature i, fits a smaller regression
        that holds every other frozen feature but adds i to the active
        set, then reads i's std_err and VIF from that fit.  This is the
        Bacher-Madsen 2011 forward-selection pattern (likelihood-ratio
        test against the simpler model) — each candidate-for-unlock is
        evaluated against the model where that one feature is the only
        addition, not against an all-features joint regression that
        becomes rank-deficient under small N.

        Each frozen coefficient independently unfreezes when ALL of:
        1. Feature not held in its partial regression (sufficient variance)
        2. ``beta_std_err[i]`` finite there (feature estimable)
        3. Per-feature ``feature_vif[i] < 10`` (Belsley 1980)
        4. Seed-relative Wald t-stat ``|β̂[i] − seed[i]|/se[i] ≥
           UNLOCK_TSTAT_THRESHOLD`` — a model-selection (AIC/forward-selection)
           inclusion test: freeing the coefficient must improve the fit over
           holding it at its seed by enough to act on (future_work #111)
        5. For adjacent_zone inputs: additionally κ < 100
        Auto-gating skips features with a manual override (not None).

        Writes one ``UnlockEvaluationRecord`` per evaluated frozen
        coefficient into ``self._last_unlock_evaluation``.  The
        ``full_model_*`` field names are kept for snapshot wire-format
        stability — they now report the *partial-model* values, which
        is the strictly-better signal under collinearity.
        """
        n = rls.n
        coeff_names = self._coeff_names()
        manual_override = (
            self._manual_override_heat if is_heating
            else self._manual_override_cool
        )
        mode = "heat" if is_heating else "cool"

        kappa = self._cached_kappa
        current_frozen = {i for i in range(n) if rls.frozen[i]}
        records: list[UnlockEvaluationRecord] = []

        for i in current_frozen:
            if i < len(manual_override) and manual_override[i] is not None:
                continue  # Manual override — auto-gating doesn't touch

            name = coeff_names[i] if i < len(coeff_names) else f"β{i}"
            is_adjacent = self._coeff_role(i) == "adjacent_zone"
            kappa_at_decision: float | None = kappa if is_adjacent else None

            # Partial regression: keep every currently-frozen feature
            # held EXCEPT i, so i is added to the active set with the
            # same already-active features the production fit uses.
            partial_frozen = current_frozen - {i}
            partial = weighted_least_squares(
                observations, n_features=n, current_beta=current_phys,
                # Match the production fit's ceiling encoding (see primary call
                # site) so the feature-unlock partial fit sees the same regime.
                room_rate_threshold=WLS_FIT_RATE_CEILING,
                admission_outlier_multiplier=1.0, min_observations=20,
                feature_order=self._feature_order,
                model_inputs=self._inputs.model_inputs,
                frozen_features=partial_frozen,
                detect_lag=False,  # tau already detected by primary result
            )

            if partial is None:
                # Insufficient eligible observations even for the
                # smaller fit — record the gate failure and move on.
                _LOGGER.debug(
                    "%sFeature unlock: %s[%d] — insufficient data for partial fit",
                    self._log_prefix, name, i,
                )
                records.append(UnlockEvaluationRecord(
                    feature_name=name, coefficient_index=i,
                    gate_failed="insufficient_data", unfrozen=False,
                    in_full_model_held=False,
                    full_model_std_err=None, full_model_vif=None,
                    is_adjacent_zone=is_adjacent,
                    kappa_at_decision=kappa_at_decision,
                    full_model_tstat=None,
                ))
                continue

            in_held = i in partial.held_features
            se_raw = (
                partial.beta_std_err[i]
                if i < len(partial.beta_std_err)
                else float("inf")
            )
            se: float | None = se_raw if math.isfinite(se_raw) else None
            vif_raw = (
                partial.feature_vif[i]
                if i < len(partial.feature_vif)
                else float("inf")
            )
            feat_vif: float | None = vif_raw if math.isfinite(vif_raw) else None

            # Seed-relative Wald t-stat |β̂ − seed|/se for the precision gate.
            # The numerator is the *bias-reduction available* by unlocking —
            # how far the free WLS estimate wants to move the coefficient from
            # the value it's currently held at (`seed_i` = current_phys[i]).
            # This is the Wald statistic for H0: β_i = seed_i, i.e. a model-
            # selection (not significance-against-zero) criterion: it asks
            # "does freeing this coefficient improve the fit over holding it at
            # its seed?".  Correct for nonzero prod seeds (e.g. solar −4.0):
            # if the data agrees with the seed (β̂≈seed), there's nothing to
            # gain and we don't unlock.  None when se is non-finite (caught by
            # the std_err gate below).
            beta_i = (
                partial.beta_batch[i]
                if i < len(partial.beta_batch)
                else 0.0
            )
            seed_i = current_phys[i] if i < len(current_phys) else 0.0
            delta_i = abs(beta_i - seed_i)
            if not math.isfinite(se_raw):
                tstat: float | None = None
            elif se_raw <= 0.0:
                # Degenerate zero-variance estimate: infinitely precise iff
                # the coefficient differs from its seed (held gate catches
                # constants).
                tstat = float("inf") if delta_i > 0.0 else 0.0
            else:
                tstat = delta_i / se_raw

            # 1. Not held in partial model (sufficient variance in data)
            if in_held:
                _LOGGER.debug(
                    "%sFeature unlock: %s[%d] — held (insufficient variance)",
                    self._log_prefix, name, i,
                )
                records.append(UnlockEvaluationRecord(
                    feature_name=name, coefficient_index=i,
                    gate_failed="held", unfrozen=False,
                    in_full_model_held=True,
                    full_model_std_err=se, full_model_vif=feat_vif,
                    is_adjacent_zone=is_adjacent,
                    kappa_at_decision=kappa_at_decision,
                    full_model_tstat=tstat,
                ))
                continue

            # 2. Finite std_err in partial model (feature is estimable)
            if not math.isfinite(se_raw):
                _LOGGER.debug(
                    "%sFeature unlock: %s[%d] — infinite std_err",
                    self._log_prefix, name, i,
                )
                records.append(UnlockEvaluationRecord(
                    feature_name=name, coefficient_index=i,
                    gate_failed="std_err", unfrozen=False,
                    in_full_model_held=False,
                    full_model_std_err=None, full_model_vif=feat_vif,
                    is_adjacent_zone=is_adjacent,
                    kappa_at_decision=kappa_at_decision,
                    full_model_tstat=None,
                ))
                continue

            # 3. VIF < 10 (per-feature multicollinearity check)
            if vif_raw >= 10.0:
                _LOGGER.debug(
                    "%sFeature unlock: %s[%d] — VIF=%.1f (≥10, collinear)",
                    self._log_prefix, name, i, vif_raw,
                )
                records.append(UnlockEvaluationRecord(
                    feature_name=name, coefficient_index=i,
                    gate_failed="vif", unfrozen=False,
                    in_full_model_held=False,
                    full_model_std_err=se, full_model_vif=feat_vif,
                    is_adjacent_zone=is_adjacent,
                    kappa_at_decision=kappa_at_decision,
                    full_model_tstat=tstat,
                ))
                continue

            # 4. Precision (model-selection): seed-relative Wald t-stat
            #    |β̂ − seed|/se ≥ UNLOCK_TSTAT_THRESHOLD.  Estimable +
            #    non-collinear is not enough — freeing the coefficient must
            #    improve the fit over holding it at its seed by enough to act
            #    on.  This is the Wald statistic for H0: β = seed, which is an
            #    AIC/forward-selection inclusion test (|t|≈√2..2 is the
            #    prediction-oriented model-selection band, AIC's 2-per-parameter
            #    penalty ⇔ |t|>√2; |t|>1 is the bare adjusted-R² breakeven) —
            #    NOT a significance-against-zero test.  It withholds genuinely-
            #    imprecise coefficients (large se → small ratio) and ones the
            #    data says the seed already fits (β̂≈seed → small Δ), while
            #    admitting a precisely-estimated coefficient that meaningfully
            #    departs from its seed.  See future_work #111/#112.
            if tstat is None or tstat < UNLOCK_TSTAT_THRESHOLD:
                _LOGGER.debug(
                    "%sFeature unlock: %s[%d] — |β̂−seed|/se=%.2f "
                    "(<%.1f, imprecise vs seed; se=%.4f Δ=%.4f)",
                    self._log_prefix, name, i,
                    tstat if tstat is not None else 0.0,
                    UNLOCK_TSTAT_THRESHOLD, se_raw, delta_i,
                )
                records.append(UnlockEvaluationRecord(
                    feature_name=name, coefficient_index=i,
                    gate_failed="precision", unfrozen=False,
                    in_full_model_held=False,
                    full_model_std_err=se, full_model_vif=feat_vif,
                    is_adjacent_zone=is_adjacent,
                    kappa_at_decision=kappa_at_decision,
                    full_model_tstat=tstat,
                ))
                continue

            # 5. Adjacent zone: additionally require κ < 100
            if is_adjacent and kappa is not None and kappa >= 100:
                _LOGGER.debug(
                    "%sFeature unlock: %s[%d] — adjacent_zone gated by κ=%.0f",
                    self._log_prefix, name, i, kappa,
                )
                records.append(UnlockEvaluationRecord(
                    feature_name=name, coefficient_index=i,
                    gate_failed="kappa", unfrozen=False,
                    in_full_model_held=False,
                    full_model_std_err=se, full_model_vif=feat_vif,
                    is_adjacent_zone=True,
                    kappa_at_decision=kappa,
                    full_model_tstat=tstat,
                ))
                continue

            # All conditions met — unfreeze
            self.set_frozen(mode, i, frozen=False, manual=False)
            _LOGGER.info(
                "%sFeature unlock: %s[%d] unfrozen (σ=%.4f, t=%.1f, VIF=%.1f, partial fit)",
                self._log_prefix, name, i, se_raw,
                tstat if tstat is not None else float("inf"), vif_raw,
            )
            records.append(UnlockEvaluationRecord(
                feature_name=name, coefficient_index=i,
                gate_failed=None, unfrozen=True,
                in_full_model_held=False,
                full_model_std_err=se, full_model_vif=feat_vif,
                is_adjacent_zone=is_adjacent,
                kappa_at_decision=kappa_at_decision,
                full_model_tstat=tstat,
            ))

        self._last_unlock_evaluation = records

    def get_learning_state(self) -> dict[str, Any]:
        """Return learning state for the learning sensor.

        Thin transformer producing the legacy wire format from the
        typed `LearningSnapshot`. Computes fresh via
        `_build_learning_snapshot()` so callers see current state
        without needing to fire the dispatcher first.
        """
        learning = self._build_learning_snapshot()
        return {
            "state": learning.state,
            "frozen_features": list(learning.frozen_features),
            "active_features": list(learning.active_features),
            "observation_count": learning.observation_count,
            "ff_confidence": round(self._ff_confidence, 3),
            "condition_number": learning.condition_number,
        }

    def get_greybox_state(self) -> dict[str, Any]:
        """Return grey-box model state for the greybox statistics sensor.

        Computes fresh via `_build_greybox_snapshot()` (state machine)
        plus the fit/bridge/buffer details. Preserves the legacy wire
        format.
        """
        gb = self._build_greybox_snapshot()
        # Failure cases — minimal payload
        if gb.state == "Failed":
            return {"state": "Failed", "reason": gb.reason}
        if gb.state == "Learning":
            return {
                "state": "Learning",
                "buffer_total": len(self._greybox_buffer),
                "buffer_max": self._greybox_buffer._max_size,
            }

        # Normal case — assemble attributes from the typed greybox state
        # plus the fit/bridge dicts already in last_tick
        result = self._last_greybox_result
        bridge = self._last_greybox_bridge
        gb_diag = self._greybox_buffer.get_diagnostics()
        # By now we know result is non-None (state is Adequate/Good/Degraded)
        assert result is not None
        attrs: dict[str, Any] = {
            "state": gb.state,
            "tau_eff": round(result.tau_eff, 1),
            "c0": round(result.c0, 6),
            "ua_c": round(result.ua_c, 6),
            "k_c": round(result.k_c, 6),
            "alpha_c": round(result.alpha_c, 6),
            "residual_rms": round(result.residual_rms, 5),
            "n_observations": result.n_observations,
            "n_hp_on": result.n_hp_on,
            "n_hp_off": result.n_hp_off,
            "last_fit": self._last_greybox_timestamp_iso,
            "buffer_total": gb_diag["total"],
            "buffer_max": gb_diag["max_size"],
            "buffer_hp_off_pct": gb_diag.get("hp_off_pct"),
        }
        if bridge is not None:
            attrs["k_eff"] = round(bridge.k_eff, 3)
            attrs["gates_passed"] = bridge.gates_passed
            attrs["gate_details"] = {
                k: "pass" if v else "fail"
                for k, v in bridge.gate_details.items()
            }
        if result.tau_agreement_pct is not None:
            attrs["tau_agreement_pct"] = round(result.tau_agreement_pct, 1)
        if result.param_std_err:
            attrs["param_std_err"] = {
                k: round(v, 6) for k, v in result.param_std_err.items()
            }
        return attrs

    def get_full_diagnostics(self) -> dict[str, Any]:
        """Return complete PI state for HA diagnostics platform.

        Thin wrapper over `self.diagnostics().to_dict()` — the actual
        assembly lives in `_build_tick_output()` (typed) and
        `_compute_multicollinearity_stats()` (heavy buffer stats).
        """
        return self.diagnostics().to_dict()


    def get_learning_status(self) -> dict[str, Any]:
        """Return FF learning suppression state for binary_sensor platform.

        Computes fresh via `_build_learning_suppression_snapshot()`.
        Preserves the legacy wire format including the manual-suppress
        fields read directly from controller state.
        """
        ls = self._build_learning_suppression_snapshot()
        return {
            "suppressed": ls.effective_suppressed,
            "manual_suppress": self._manual_ff_suppress,
            "manual_suppress_reason": self._manual_ff_suppress_reason,
            "active_suppressors": list(ls.active_suppressors),
        }

    def has_rls_observations(self) -> bool:
        """Whether any RLS observations have been recorded (for button availability)."""
        return self._rls_heat.observation_count > 0

    def get_learned_seed_config(self) -> dict[str, Any]:
        """Return current learned coefficients as seed values for config.

        Used by the 'save learned seeds' button to write back to config.
        Uses beta_to_seed() for consistent β→seed conversion.
        """
        result: dict[str, Any] = {}

        if self._rls_heat.n > 1:  # pragma: no branch — n is always ≥ 2 (intercept + outdoor_delta)
            result["outdoor_seed_heat"] = round(self._rls_heat.beta_to_seed(1), 4)
        if self._rls_cool.n > 1:  # pragma: no branch — n is always ≥ 2 (intercept + outdoor_delta)
            result["outdoor_seed_cool"] = round(self._rls_cool.beta_to_seed(1), 4)

        input_seeds: list[dict[str, float]] = []
        for i in range(len(self._model_inputs)):
            beta_idx = i + 2  # 0=intercept, 1=outdoor_delta, 2+=model inputs
            seeds: dict[str, float] = {}
            if beta_idx < self._rls_heat.n:  # pragma: no branch — model_inputs sized to match rls.n
                seeds["seed_heat"] = round(self._rls_heat.beta_to_seed(beta_idx), 4)
            if beta_idx < self._rls_cool.n:  # pragma: no branch — model_inputs sized to match rls.n
                seeds["seed_cool"] = round(self._rls_cool.beta_to_seed(beta_idx), 4)
            input_seeds.append(seeds)
        result["input_seeds"] = input_seeds

        return result

    def apply_saved_seeds(self) -> None:
        """Update internal seeds to match current coefficients.

        Called after saving seeds to config so seed-change detection
        doesn't flag the save as a user edit.
        """
        # _heat_seeds/_cool_seeds are in PHYSICAL β space (β_phys = β_norm /
        # scale), matching what a config reload produces (seed S → β_phys = -S,
        # see FeatureSpec build and _apply_seed_changes/seeds_match consumers).
        # beta_seed, by contrast, is NORMALIZED by definition (rls_model.py:81),
        # so it takes β_norm directly.  Divide only for the seed arrays.
        heat_beta = self._rls_heat.beta
        cool_beta = self._rls_cool.beta
        heat_scales = self._rls_heat.feature_scales
        cool_scales = self._rls_cool.feature_scales
        for i in range(min(len(heat_beta), len(self._heat_seeds), self._rls_heat.n)):
            self._heat_seeds[i] = round(heat_beta[i] / heat_scales[i], 4)
            self._rls_heat.beta_seed[i] = round(heat_beta[i], 4)
        for i in range(min(len(cool_beta), len(self._cool_seeds), self._rls_cool.n)):
            self._cool_seeds[i] = round(cool_beta[i] / cool_scales[i], 4)
            self._rls_cool.beta_seed[i] = round(cool_beta[i], 4)

    def exclude_observations_by_time(
        self, start_wall: float, end_wall: float,
    ) -> int:
        """Exclude observations from both buffers by wall-time range.

        ``start_wall``/``end_wall`` are UTC epoch seconds. Called by the
        anomaly repair flow when the user chooses to exclude contaminated
        observations. Removes from both heat and cool buffers since the
        anomaly affects the zone regardless of mode.

        Returns total number of observations removed.
        """
        removed = 0
        removed += self._observation_buffer_heat.exclude_time_range(
            start_wall, end_wall,
        )
        removed += self._observation_buffer_cool.exclude_time_range(
            start_wall, end_wall,
        )
        if removed:
            self._exclusion_count += 1
            _LOGGER.info(
                "Excluded %d observations in wall-time range [%.0f, %.0f]",
                removed, start_wall, end_wall,
            )
        return removed

    @property
    def coeff_names(self) -> list[str]:
        """Public access to coefficient name list."""
        return self._coeff_names()

    @property
    def n_coefficients(self) -> int:
        """Number of coefficients per mode."""
        return self._rls_heat.n

    def _rls_for_mode(self, mode: str) -> RLSModel:
        """Return the RLS model for the given mode."""
        if mode == "cool":
            return self._rls_cool
        return self._rls_heat

    def get_coefficient(self, mode: str, index: int) -> float | None:
        """Get coefficient value in physical units."""
        rls = self._rls_for_mode(mode)
        if index >= rls.n:
            return None
        return rls.beta[index] / rls.feature_scales[index]

    def set_coefficient(self, mode: str, index: int, value: float) -> None:
        """Set coefficient value (physical units). Converts to normalized space."""
        rls = self._rls_for_mode(mode)
        if index >= rls.n:
            return
        rls.beta[index] = value * rls.feature_scales[index]
        _LOGGER.info(
            "Coefficient %s[%d] manually set to %.4f (%s mode)",
            self._coeff_names()[index] if index < len(self._coeff_names()) else f"β{index}",
            index, value, mode,
        )

    def get_frozen(self, mode: str, index: int) -> bool:
        """Get whether a coefficient is frozen."""
        rls = self._rls_for_mode(mode)
        if index >= rls.n:
            return False
        return rls.frozen[index]

    def set_frozen(self, mode: str, index: int, frozen: bool, *, manual: bool = True) -> None:
        """Set freeze state for a coefficient.

        When freezing, snapshots the current batch residual RMS so
        check_freeze_impact_repair can detect degradation.

        Args:
            manual: If True (default for user calls), sets a manual override
                so auto-gating skips this feature entirely.  Internal calls
                from _evaluate_feature_unlocks pass manual=False.
        """
        rls = self._rls_for_mode(mode)
        if index >= rls.n:
            return
        rls.frozen[index] = frozen
        # Three-state manual override: None=auto, True=force unfrozen, False=force frozen
        if manual:
            override = self._manual_override_heat if mode == "heat" else self._manual_override_cool
            if index < len(override):  # pragma: no branch — override sized to rls.n
                override[index] = not frozen  # True=unfrozen, False=frozen
        snapshot_key = f"freeze_rms_{mode}_{index}"
        counter_key = f"freeze_impact_{mode}_{index}"
        if frozen:
            # Snapshot current batch RMS for later comparison
            current_rms = self._metrics.batch_model_rms
            if current_rms is not None:
                self._tuning_alert_snapshots[snapshot_key] = current_rms
        else:
            # Clear snapshot and sustained counter on unfreeze
            self._tuning_alert_snapshots.pop(snapshot_key, None)
            self._tuning_alert_counters.pop(counter_key, None)
        name = self._coeff_names()[index] if index < len(self._coeff_names()) else f"β{index}"
        _LOGGER.info(
            "Coefficient %s[%d] %s (%s mode)",
            name, index, "frozen" if frozen else "unfrozen", mode,
        )

    def get_coefficient_clamp(self, mode: str, index: int) -> tuple[float, float] | None:
        """Get coefficient clamp in physical units, or None if unclamped."""
        rls = self._rls_for_mode(mode)
        if index >= rls.n or index >= len(rls.coeff_clamps):
            return None
        clamp = rls.coeff_clamps[index]
        if clamp is None:
            return None
        scale = rls.feature_scales[index]
        return (clamp[0] / scale, clamp[1] / scale)

    def _flush_buffers(
        self, mode: str | None = None, *, reason: str = "other",
    ) -> None:
        """Clear observation buffer(s) and batch learning state (no greybox).

        Emits a `BUFFER_RESET` TickEvent per buffer touched so debug
        bundles can distinguish "policy curated" from "history erased".
        """
        if mode in (None, "heat"):
            before = len(self._observation_buffer_heat)
            self._observation_buffer_heat.clear()
            self._emit_event(
                TickEventKind.BUFFER_RESET,
                BufferResetPayload(buffer="wls_heat", reason=reason, before_count=before),
            )
        if mode in (None, "cool"):
            before = len(self._observation_buffer_cool)
            self._observation_buffer_cool.clear()
            self._emit_event(
                TickEventKind.BUFFER_RESET,
                BufferResetPayload(buffer="wls_cool", reason=reason, before_count=before),
            )
        for key in ([mode] if mode else ["heat", "cool"]):
            self._last_blended_obs_time.pop(key, None)
            self._liveness.clear(key)
        # Learned lags came from the data just erased.
        for key in list(self._detected_lag_tau):
            if mode is None or key.endswith(f":{mode}"):
                del self._detected_lag_tau[key]
                self._detected_lag_tau_count.pop(key, None)
        self._apply_confirmed_lag_taus()
        self._last_batch_result = None
        self._last_batch_timestamp = None
        self._last_batch_wallclock = ""
        self._drift_correction_signs = []
        self._has_had_stable_batch = False
        self._tuning_alert_counters = {}
        self._tuning_alert_snapshots = {}

    def _flush_greybox(self, *, reason: str = "other") -> None:
        """Clear greybox buffer, results, and bridge.

        Emits a `BUFFER_RESET` TickEvent so bundles can correlate
        greybox state discontinuities with the event log.
        """
        before = len(self._greybox_buffer)
        self._greybox_has_been_good = False
        self._greybox_buffer.clear()
        self._liveness.clear("greybox")
        self._last_greybox_result = None
        self._last_greybox_bridge = None
        self._last_greybox_timestamp_iso = None
        self._emit_event(
            TickEventKind.BUFFER_RESET,
            BufferResetPayload(buffer="greybox", reason=reason, before_count=before),
        )

    def reset_greybox_priors(self, *, reason: str = "service_call") -> int:
        """Reset the Pathak §4.2 prior chain to lit-typical defaults.

        Used when the building genuinely changes (renovation, equipment
        swap, sensor relocation) or when troubleshooting suggests the
        chain has drifted. Returns the number of promotions discarded
        for the audit log.

        Does NOT clear the observation buffer or the last fit result;
        only the persistent priors. Next batch fits with lit defaults
        and starts a fresh chain.
        """
        before = self._greybox_prior_state.n_promotions
        self._greybox_prior_state = PriorState()
        _LOGGER.info(
            "%sGrey-box prior chain reset (reason=%s; discarded %d promotions)",
            self._log_prefix, reason, before,
        )
        return before

    def flush_observation_buffer(
        self, mode: str | None = None, *, reason: str = "service_call",
    ) -> None:
        """Clear observation buffer(s) and reset batch learning state.

        Nuclear option for major renovation or equipment change.

        Args:
            mode: "heat", "cool", or None (both).  When flushing a single
                  mode, drift correction history and batch result are also
                  cleared because they reference the now-invalid data.
            reason: why the wipe is happening.  Recorded on the emitted
                  `BUFFER_RESET` event so debug bundles can attribute later
                  state discontinuities back to a known cause.
        """
        self._flush_buffers(mode, reason=reason)
        self._flush_greybox(reason=reason)
        label = mode or "heat+cool"
        _LOGGER.info(
            "Observation buffer (%s) flushed — batch learning will restart from scratch (reason=%s)",
            label, reason,
        )

    def _check_tuning_health(self, *, from_batch: bool = False) -> list[tuple[str, str, str, dict[str, str], bool, bool, dict[str, Any] | None]]:
        """Evaluate tuning health and return issues for HA Repairs.

        Returns list of (issue_id, severity, translation_key, placeholders,
        should_create, is_fixable, data) tuples.  Called after each batch
        cycle and on startup.

        Args:
            from_batch: True when called after a batch cycle.  Sustained-cycle
                counters are only incremented during batch calls so that
                HA restarts don't inflate them.
        """
        from .health_checks import (
            check_freeze_impact_repair,
            check_high_integral_repair,
            check_intercept_absorbing_repair,
            check_model_drift_repair,
            check_multicollinearity_repair,
            check_residual_pattern_repair,
            check_save_seeds_repair,
            check_slope_divergence_repair,
        )

        entry_id = getattr(self._entity, "_config_entry_id", "unknown")
        # Zone label injected into every repair placeholders dict so the HA
        # Repairs UI shows which entity each issue belongs to. Multi-zone
        # installs were previously rendering identical titles across zones.
        zone_label = getattr(self._entity, "entity_id", "") or "unknown"
        issues: list[tuple[str, str, str, dict[str, str], bool, bool, dict[str, Any] | None]] = []

        def _attach_zone(placeholders: dict[str, str]) -> dict[str, str]:
            return {**placeholders, "zone_label": zone_label}

        if not self._pi_enabled:
            return issues

        # ── Slope divergence (heat and cool) ────────────────────────
        for mode, rls, configured in [
            ("heat", self._rls_heat, self._outdoor_seed_heat),
            ("cool", self._rls_cool, self._outdoor_seed_cool),
        ]:
            if rls.observation_count == 0:
                continue
            learned = rls.beta_to_seed(1) if rls.n > 1 else configured

            counter_key = f"slope_div_{mode}"
            # Check if currently drifting
            drift_abs = abs(learned - configured)
            drift_pct = (drift_abs / abs(configured)) * 100 if configured != 0 else 0
            if from_batch:
                if drift_pct > 30.0 and drift_abs > 0.05:
                    self._tuning_alert_counters[counter_key] = self._tuning_alert_counters.get(counter_key, 0) + 1
                else:
                    self._tuning_alert_counters[counter_key] = 0

            result = check_slope_divergence_repair(
                learned_slope=learned,
                configured_slope=configured,
                sustained_cycles=self._tuning_alert_counters.get(counter_key, 0),
                mode=mode,
            )
            if result is not None:
                key, placeholders, should_create = result
                fix_data = {
                    "repair_type": "slope_divergence",
                    "entry_id": entry_id,
                    "mode": mode,
                    "learned_slope": learned,
                    "configured_slope": configured,
                } if should_create else None
                issues.append((
                    f"{key}_{entry_id}_{mode}",
                    "warning",
                    key,
                    _attach_zone(placeholders),
                    should_create,
                    should_create, fix_data,
                ))

        # ── Save seeds ──────────────────────────────────────────────
        # Check if seeds match learned values (within rounding tolerance)
        seeds_match = True
        for i in range(min(len(self._heat_seeds), self._rls_heat.n)):
            learned_phys = self._rls_heat.beta[i] / self._rls_heat.feature_scales[i] if self._rls_heat.feature_scales[i] != 0 else 0
            if abs(round(learned_phys, 4) - round(self._heat_seeds[i], 4)) > 0.001:
                seeds_match = False
                break

        heat_coeffs = self._rls_heat.get_coefficients()
        outdoor_delta_heat = heat_coeffs.get(1, -self._outdoor_seed_heat)

        from .health_checks import build_coefficient_summary
        coeff_names = self._coeff_names()
        coeff_summary = build_coefficient_summary(
            coeff_names=coeff_names,
            coefficients=heat_coeffs,
            seeds=self._heat_seeds,
            std_errors=self._last_batch_std_err_heat,
        )

        result = check_save_seeds_repair(
            integral_convergence=self._metrics.integral_convergence,
            seeds_match_learned=seeds_match,
            already_notified=bool(self._tuning_alert_counters.get("save_seeds_notified")),
            outdoor_delta_heat=outdoor_delta_heat,
            coefficient_summary=coeff_summary,
        )
        if result is not None:
            key, placeholders, should_create = result
            if should_create:
                self._tuning_alert_counters["save_seeds_notified"] = 1
            elif not should_create and seeds_match:  # pragma: no branch — should_create + seeds_match combo specific repair-flow branch
                # Seeds were saved — allow re-notification after next significant change
                self._tuning_alert_counters["save_seeds_notified"] = 0
            fix_data = {
                "repair_type": "save_seeds",
                "entry_id": entry_id,
                "coefficient_summary": coeff_summary,
            } if should_create else None
            issues.append((
                f"{key}_{entry_id}",
                "warning",
                key,
                _attach_zone(placeholders),
                should_create,
                should_create,  # is_fixable only when creating
                fix_data,
            ))

        # ── High integral (diagnosed) ───────────────────────────────
        is_heating = self._entity._attr_hvac_mode in (HVACMode.HEAT, HVACMode.HEAT_COOL, None)
        active_mode = "heat" if is_heating else "cool"
        rls = self._rls_heat if is_heating else self._rls_cool
        configured_seed = self._outdoor_seed_heat if is_heating else self._outdoor_seed_cool
        learned_slope = rls.beta_to_seed(1) if rls.n > 1 else configured_seed

        ki_correction = abs(self._pi_ki * self._metrics.integral_convergence)

        counter_key = "high_integral"
        if from_batch:
            if ki_correction > 2.0:
                self._tuning_alert_counters[counter_key] = self._tuning_alert_counters.get(counter_key, 0) + 1
            else:
                self._tuning_alert_counters[counter_key] = 0

        result = check_high_integral_repair(
            ki_integral_correction=ki_correction,
            sustained_cycles=self._tuning_alert_counters.get(counter_key, 0),
            observation_count=rls.observation_count,
            learned_slope=learned_slope,
            configured_slope=configured_seed,
            uncontrollable_cvh=self._metrics.uncontrollable_cvh,
            total_cvh=self._metrics.comfort_violation_hours,
            pi_ki=self._pi_ki,
            integral_convergence=self._metrics.integral_convergence,
            mode=active_mode,
        )
        if result is not None:  # pragma: no branch — result None only when batch fit rejected
            key, placeholders, should_create = result
            # Only sub-case 4 (tuning) is fixable — others are diagnostic
            is_fixable = should_create and key == "high_integral_tuning"
            fix_data = {
                "repair_type": "high_integral_tuning",
                "entry_id": entry_id,
                "current_ki": self._pi_ki,
                "suggested_ki": float(placeholders.get("suggested_ki", self._pi_ki)),
            } if is_fixable else None
            issues.append((
                f"high_integral_{entry_id}",
                "warning",
                key,
                _attach_zone(placeholders),
                should_create,
                is_fixable, fix_data,
            ))

        # ── Model drift with maturity gate ──────────────────────────
        drift_results = check_model_drift_repair(
            drifting_coefficients=self.get_drifting_coefficients(),
            has_had_stable_batch=self._has_had_stable_batch,
        )
        for key, placeholders, should_create in drift_results:
            coeff_name = placeholders.get("coeff_name", "unknown")
            issues.append((
                f"{key}_{entry_id}_{coeff_name}",
                "warning",
                key,
                _attach_zone(placeholders),
                should_create,
                False, None,
            ))

        # ── Intercept absorbing coefficient ─────────────────────────
        # Check both heat and cool models
        for mode_label, rls_model, clamps in [
            ("heat", self._rls_heat, self._rls_heat_clamps),
            ("cool", self._rls_cool, self._rls_cool_clamps),
        ]:
            if rls_model.observation_count == 0:
                continue
            coeffs = rls_model.get_coefficients()
            intercept = coeffs.get(0, 0.0)
            coeff_names = self._features.names

            coeff_tuples = []
            for i in range(1, rls_model.n):
                name = coeff_names[i] if i < len(coeff_names) else f"coeff_{i}"
                clamp = clamps[i] if i < len(clamps) else None
                coeff_tuples.append((
                    name,
                    coeffs.get(i, 0.0),
                    clamp,
                ))

            result = check_intercept_absorbing_repair(
                intercept_value=intercept,
                coefficients=coeff_tuples,
            )
            if result is not None:  # pragma: no branch — result None only when batch fit rejected
                key, placeholders, should_create = result
                issues.append((
                    f"{key}_{entry_id}_{mode_label}",
                    "warning",
                    key,
                    _attach_zone(placeholders),
                    should_create,
                    False, None,
                ))

        # ── Residual time-of-day patterns ──────────────────────────
        for idx, pattern in enumerate(self._last_residual_patterns):
            counter_key = f"residual_pattern_{pattern.start_hour}_{pattern.end_hour}"
            if from_batch:
                if abs(pattern.mean_residual) > 0.5:
                    self._tuning_alert_counters[counter_key] = self._tuning_alert_counters.get(counter_key, 0) + 1
                else:
                    self._tuning_alert_counters[counter_key] = 0

            result = check_residual_pattern_repair(
                start_hour=pattern.start_hour,
                end_hour=pattern.end_hour,
                mean_residual=pattern.mean_residual,
                n_observations=pattern.n_observations,
                sustained_cycles=self._tuning_alert_counters.get(counter_key, 0),
            )
            if result is not None:
                key, placeholders, should_create = result
                issues.append((
                    f"{key}_{entry_id}_{pattern.start_hour}_{pattern.end_hour}",
                    "warning",
                    key,
                    _attach_zone(placeholders),
                    should_create,
                    False, None,
                ))

        # ── Multicollinearity / condition number ───────────────────
        is_heating_mc = self._entity._attr_hvac_mode in (HVACMode.HEAT, HVACMode.HEAT_COOL, None)
        mc_buffer = self._observation_buffer_heat if is_heating_mc else self._observation_buffer_cool
        if len(mc_buffer) >= 20:
            cond_num = mc_buffer.compute_condition_number()
            coeff_names_mc = self._features.names
            corr_pairs = mc_buffer.get_pairwise_correlations(coeff_names_mc, include_top=True)

            counter_key = "multicollinearity"
            if from_batch:  # pragma: no branch — from_batch flag specific to batch-call path
                if cond_num > 30.0:  # Belsley (1980): κ > 30 = moderate
                    self._tuning_alert_counters[counter_key] = self._tuning_alert_counters.get(counter_key, 0) + 1
                else:
                    self._tuning_alert_counters[counter_key] = 0

            result = check_multicollinearity_repair(
                condition_number=cond_num,
                correlated_pairs=corr_pairs,
                sustained_cycles=self._tuning_alert_counters.get(counter_key, 0),
                collinear_groups=self._cached_collinear_groups or None,
            )
            if result is not None:
                key, placeholders, should_create = result
                issues.append((
                    f"{key}_{entry_id}",
                    "warning",
                    key,
                    _attach_zone(placeholders),
                    should_create,
                    False, None,
                ))

        # ── Freeze impact (RMS degradation) ────────────────────────
        current_rms = self._metrics.batch_model_rms
        if current_rms is not None:
            coeff_names = self._coeff_names()
            for mode_label, rls_model in [
                ("heat", self._rls_heat),
                ("cool", self._rls_cool),
            ]:
                if rls_model.observation_count == 0:
                    continue
                for i in range(rls_model.n):
                    if not rls_model.frozen[i]:
                        continue
                    snapshot_key = f"freeze_rms_{mode_label}_{i}"
                    rms_at_freeze = self._tuning_alert_snapshots.get(snapshot_key)
                    if rms_at_freeze is None:
                        continue
                    counter_key = f"freeze_impact_{mode_label}_{i}"
                    increase_pct = ((current_rms - rms_at_freeze) / rms_at_freeze) * 100.0 if rms_at_freeze > 0 else 0.0
                    if from_batch:
                        if increase_pct > 20.0:
                            self._tuning_alert_counters[counter_key] = self._tuning_alert_counters.get(counter_key, 0) + 1
                        elif increase_pct < 5.0:  # pragma: no branch — increase_pct < 5.0 hysteresis-band branch
                            self._tuning_alert_counters[counter_key] = 0
                        # else: hysteresis band, don't change counter

                    name = coeff_names[i] if i < len(coeff_names) else f"coeff_{i}"
                    result = check_freeze_impact_repair(
                        coeff_name=name,
                        mode=mode_label,
                        rms_at_freeze=rms_at_freeze,
                        current_rms=current_rms,
                        sustained_cycles=self._tuning_alert_counters.get(counter_key, 0),
                    )
                    if result is not None:
                        key, placeholders, should_create = result
                        issues.append((
                            f"{key}_{entry_id}_{mode_label}_{name}",
                            "warning",
                            key,
                            _attach_zone(placeholders),
                            should_create,
                            False, None,
                        ))

        # ── Anomalous observations (CUSUM) ─────────────────────────
        # Filter to events that pass repair_qualifies — both-direction
        # unmodelled-input detection (additive heat in heating, open
        # window in heating, etc.). Per #135 Phase 1 + user request,
        # this dramatically reduces HA Repairs notification spam vs
        # the prior "every raw AnomalyEvent" wiring: raw Hawkins rate
        # is ~30+/7d at perfect FF, filtered repair_qualifies rate is
        # the much smaller subset that's actually actionable.
        for event in self._anomaly_events:
            if not repair_qualifies(event):
                continue
            # Cause hint based on mode and residual direction
            if event.mode == "heat":
                direction = "unexpected heat loss" if event.mean_residual > 0 else "unexpected heat gain"
            else:
                direction = "unexpected heat gain" if event.mean_residual > 0 else "unexpected heat loss"

            time_range = f"{event.start_time.strftime('%H:%M')} — {event.end_time.strftime('%H:%M')}"
            issue_key = f"anomalous_observation_{entry_id}_{event.start_time.strftime('%Y%m%d_%H%M')}"
            issues.append((
                issue_key,
                "warning",
                "anomalous_observation",
                _attach_zone({
                    "time_range": time_range,
                    "mean_residual": f"{event.mean_residual:+.2f}",
                    "direction": direction,
                    "peak_cusum": f"{event.peak_cusum:.1f}",
                }),
                True,
                True,
                {
                    "repair_type": "anomalous_observation",
                    "entry_id": entry_id,
                    # UTC epoch seconds — survives host reboots.
                    # Previously stored start_mono/end_mono (OS monotonic),
                    # which silently broke if the user delayed action past
                    # a restart; see [[project-chronology-bug-2026-06-06]].
                    "start_wall": event.start_time.timestamp(),
                    "end_wall":   event.end_time.timestamp(),
                    "time_range": time_range,
                    "direction": direction,
                    "mean_residual": f"{event.mean_residual:+.2f}",
                },
            ))
        # Clear ALL surfaced events (filtered or not) — they were
        # observed in the run-up to this check; another batch's worth
        # of fresh events will be collected for the next call.
        self._anomaly_events.clear()

        # ── Frequent exclusions escalation ─────────────────────────
        if self._exclusion_count >= 3:
            issues.append((
                f"frequent_exclusions_{entry_id}",
                "warning",
                "frequent_exclusions",
                _attach_zone({"count": str(self._exclusion_count)}),
                True,
                False, None,
            ))

        # Auto-perturbation stall
        hvac_mode = "heat" if self._entity._attr_hvac_mode == HVACMode.HEAT else "cool"
        stall_issue = self._auto_perturb.get_stall_issue(entry_id, hvac_mode)
        if stall_issue is not None:
            issues.append((
                stall_issue[0], stall_issue[1], stall_issue[2],
                _attach_zone(stall_issue[3]),
                stall_issue[4], stall_issue[5], stall_issue[6],
            ))

        # ── Outdoor temp sensor unavailability ────────────────────────
        # Only relevant when an outdoor temp sensor is configured.
        # Grace: 5 min after startup (entities often unavailable during HA boot),
        # then 30 min of continuous unavailability triggers the repair.
        if self._inputs.outdoor_temp_sensor:
            STARTUP_GRACE = 300.0   # 5 minutes
            UNAVAIL_THRESHOLD = 1800.0  # 30 minutes
            now_mono = self._monotonic()
            past_startup = (now_mono - self._init_time) > STARTUP_GRACE

            outdoor_unavail = (
                self._outdoor_temp_unavailable_since is not None
                and past_startup
                and (now_mono - self._outdoor_temp_unavailable_since) > UNAVAIL_THRESHOLD
            )
            issues.append((
                f"outdoor_temp_unavailable_{entry_id}",
                "warning",
                "outdoor_temp_unavailable",
                _attach_zone({"sensor": self._inputs.outdoor_temp_sensor}),
                outdoor_unavail,
                outdoor_unavail,
                None,
            ))

        # ── Stale-issue cleanup ──────────────────────────────────────
        # Some repair types (residual_pattern, model_drift) only emit a
        # tuple while their underlying detection is currently tripping.
        # When the trip condition vanishes (a pattern drops below
        # threshold; a coefficient stops drifting), the per-issue clear
        # branch is never reached because the for-loop doesn't iterate
        # over the now-absent key. Without explicit cleanup, HA's issue
        # registry keeps the stale issue indefinitely.
        #
        # Only run on from_batch=True so HA-restart-time evaluations
        # (which may legitimately not fire issues yet pending the first
        # batch cycle) don't wipe valid issues from the registry.
        if from_batch:
            current_active_ids: set[str] = {
                entry[0] for entry in issues if entry[4]  # should_create == True
            }
            stale_ids = self._previously_active_issue_ids - current_active_ids
            for stale_id in stale_ids:
                # Translation key is unused by the clear path
                # (`ir.async_delete_issue` only needs issue_id), but the
                # tuple shape is fixed by the consumer in __init__.py.
                issues.append((
                    stale_id,
                    "warning",
                    "",
                    {},
                    False,
                    False,
                    None,
                ))
            self._previously_active_issue_ids = current_active_ids

        return issues

    def get_health_status(self) -> dict[str, Any]:
        """Evaluate PI controller health and return status with alerts.

        Computes fresh via `_build_health_snapshot()` (which is pure;
        the grace-period side effects fire in `_build_tick_output()` so
        they don't double-fire when this getter is called separately).
        Preserves the legacy wire format: `alerts` and `reasons` are
        parallel `list[str]` rather than a typed Alert sequence.
        """
        h = self._build_health_snapshot()

        # Special-case: short payload for Disabled / OFF / OK-no-alerts states
        # that historically returned a minimal dict (no diagnostic attrs).
        if h.state == "Disabled":
            return {
                "state": "Disabled",
                "alerts": [a.message for a in h.alerts],
                "reasons": [a.code for a in h.alerts],
                "alert_count": 0,
            }
        if self._entity._attr_hvac_mode == HVACMode.OFF:
            return {
                "state": "OK",
                "alerts": [],
                "reasons": [],
                "alert_count": 0,
            }

        # Active model coefficients for the diagnostic attributes.
        # This is a *reports* path — see the does/reports convention in
        # ``_run_batch_analysis``. The broad ``in (HEAT, HEAT_COOL, None)``
        # check defaults ambiguous modes to the heat-side model so a fresh
        # boot or HEAT_COOL setup shows something sensible in HA's
        # diagnostic UI, rather than silently flipping to the cool model.
        e = self._entity
        is_heating = e._attr_hvac_mode in (HVACMode.HEAT, HVACMode.HEAT_COOL, None)
        rls = self._rls_heat if is_heating else self._rls_cool
        expected_slope = -self._outdoor_seed_heat if is_heating else -self._outdoor_seed_cool
        has_obs = rls.observation_count > 0
        coeffs = rls.get_coefficients() if has_obs else {}
        intercept = coeffs.get(0, 0.0)
        outdoor_slope = coeffs.get(1, expected_slope)

        return {
            "state": h.state,
            "alerts": [a.message for a in h.alerts],
            "reasons": [a.code for a in h.alerts],
            "alert_count": len(h.alerts),
            "pi_integral": round(self._pi_integral, 3),
            "hp_setpoint": self._hp_setpoint,
            "ff_offset": round(self._ff_offset, 2),
            "rls_intercept": round(intercept, 4),
            "rls_outdoor_slope": round(outdoor_slope, 4),
            "expected_slope": round(expected_slope, 4),
            "rls_obs_count": rls.observation_count,
            "ff_confidence": round(self._ff_confidence, 3),
            "integral_convergence": round(self._metrics.integral_convergence, 2),
            "tau_estimate": round(self._plant_id.tau, 1) if self._plant_id.enabled else None,
            "tau_fast": round(self._plant_id.plant.tau_fast.value, 1) if self._plant_id.enabled else None,
            "tau_slow": round(self._plant_id.plant.tau_slow.value, 1) if self._plant_id.enabled else None,
            "smith_correction": (
                round(self._smith.correction, 3) if self._smith is not None else None
            ),
            "auto_perturbation_state": self._auto_perturb.state.value,
        }

    def filter_hvac_modes(self, modes: list[HVACMode]) -> list[HVACMode]:
        """Filter out auto/heat_cool when PI is enabled."""
        if self._pi_enabled and modes:
            return [m for m in modes if m not in (HVACMode.AUTO, HVACMode.HEAT_COOL)]
        return modes

    def should_reject_hvac_mode(self, hvac_mode: str) -> bool:
        """Return True if PI should reject this HVAC mode."""
        return self._pi_enabled and hvac_mode in (HVACMode.AUTO, HVACMode.HEAT_COOL)

    def fire_dispatcher(self) -> None:
        """Notify companion PI sensors that state has updated.

        Builds a fresh `TickOutput`, publishes it via the
        `DataUpdateCoordinator` (all `CoordinatorEntity` subscribers
        refresh automatically), and — when the persistent event log is
        enabled — appends the tick to the daily JSONL file.

        Method retains the `fire_dispatcher` name for now because it's
        still called from many places that semantically mean "notify
        downstream that tick state changed." Could be renamed to
        `publish_tick` in a future cleanup.

        When ``skip_tick_output=True`` (bench-only), return immediately —
        ``_build_tick_output()`` is hot (per-tick buffer snapshots,
        leverage-score recomputation) and bench full_stack runs don't
        consume the resulting TickOutput.  Production always builds.
        """
        if self._skip_tick_output:
            return
        # Build typed tick output before notifying consumers — listeners
        # reading `last_tick` or `coordinator.data` must see post-tick state.
        self._last_tick = self._build_tick_output()
        coord = getattr(self._entity, "coordinator", None)
        if coord is not None:
            coord.publish(self._last_tick)
        if self._pi_event_log_enabled:
            self._append_to_event_log(self._last_tick)

    def _append_to_event_log(self, tick: TickOutput) -> None:
        """Lazy-create writer + append. No-op if hass or entity isn't ready."""
        if self._event_log_writer is None:  # pragma: no branch — event_log_writer None when event log subsystem disabled
            from pathlib import Path
            from .event_log import EventLogWriter
            try:
                log_dir = Path(self._hass.config.path("tasmota_irhvac/log"))
            except Exception:  # noqa: BLE001  # pragma: no cover — defensive on hass quirks
                return
            self._event_log_writer = EventLogWriter(
                self._hass, log_dir, tick.zone_label,
            )
        self._event_log_writer.append(tick)

    @property
    def last_tick(self) -> TickOutput:
        """Most-recent typed tick output. Always non-None.

        Initialized to an empty TickOutput at controller construction;
        refreshed in `fire_dispatcher()` after every state-write that
        notifies sensors.
        """
        return self._last_tick

    def set_event_log_enabled(self, *, enabled: bool) -> None:
        """Toggle persistent JSONL event log.

        When enabled, every TickOutput published via fire_dispatcher is
        appended to `<config>/tasmota_irhvac/log/<zone>_<YYYY-MM-DD>.jsonl`.
        Daily rotation; previous-day files gzip on rollover. Disk
        pressure ~3 GB/year compressed for 4 zones at 1-min ticks.

        Persisted via PIExtraStoredData so the setting survives
        restarts. Wired through the
        `tasmota_irhvac.set_event_log_enabled` service.
        """
        self._pi_event_log_enabled = bool(enabled)
        # Drop the cached writer when disabling so a future re-enable
        # creates a fresh one (in case the zone label or log dir
        # changed).
        if not self._pi_event_log_enabled:
            self._event_log_writer = None
        _LOGGER.info(
            "%sEvent log: enabled=%s",
            self._log_prefix, self._pi_event_log_enabled,
        )

    def _advance_health_grace_period(self) -> None:
        """Track the per-tick grace-period state machine for the comfort check.

        Called once per `_build_tick_output()` (i.e., once per
        `fire_dispatcher`). Sets `_health_comfort_skip = 1` when the
        setpoint has changed since the last call; otherwise decrements
        the skip counter. Side effect — separated from
        `_build_health_snapshot()` so that helper can be called
        idempotently from the legacy getters.
        """
        if self._desired_temp != self._health_prev_desired:
            self._health_comfort_skip = 1
            self._health_prev_desired = self._desired_temp
        elif self._health_comfort_skip > 0:
            self._health_comfort_skip -= 1

    def _emit_event(
        self, kind: TickEventKind, payload: TickEventPayload,
    ) -> None:
        """Append a typed event to the per-tick accumulator.

        Events are packaged into `TickOutput.events` at fire_dispatcher
        time, so they appear on the coordinator's published tick and
        get persisted by the (future) event log.
        """
        self._pending_events.append(TickEvent(kind=kind, payload=payload))

    def _detect_and_emit_transitions(self) -> None:
        """Detect transitions in tracked state and emit events.

        Called from `_build_tick_output()`. Compares current state
        against `_prev_*` fields, emits events for changes, then
        updates the `_prev_*` fields for next tick. Bundled here so
        transition logic lives next to the snapshot it gets packaged
        into.
        """
        # CONTROLLER_RELOAD — staged in async_added_to_hass, emitted
        # exactly once on the first tick output. Lets bundle readers
        # locate state-reset boundaries without scraping HA logs.
        if self._pending_reload_payload is not None:
            self._emit_event(
                TickEventKind.CONTROLLER_RELOAD, self._pending_reload_payload,
            )
            self._pending_reload_payload = None

        # Mode change
        current_mode = self._entity._attr_hvac_mode
        if (
            self._prev_hvac_mode is not None
            and current_mode != self._prev_hvac_mode
        ):
            self._emit_event(
                TickEventKind.MODE_CHANGE,
                ModeChangePayload(
                    from_mode=str(self._prev_hvac_mode) if self._prev_hvac_mode else "",
                    to_mode=str(current_mode) if current_mode else "",
                ),
            )
        self._prev_hvac_mode = current_mode

        # Effective suppression toggle (covers both manual + disturbance)
        current_suppressed = self._disturbance_suppress_active
        if current_suppressed != self._prev_disturbance_suppress_active:
            self._emit_event(
                TickEventKind.LEARNING_SUPPRESSION_CHANGE,
                LearningSuppressionChangePayload(
                    was_suppressed=self._prev_disturbance_suppress_active,
                    is_suppressed=current_suppressed,
                    active_suppressors=tuple(self._disturbance_active_suppressors),
                    manual=False,  # Detected via state poll, not service call
                ),
            )
        self._prev_disturbance_suppress_active = current_suppressed

        # Auto-perturb FSM transitions
        current_perturb_state = self._auto_perturb.state.value
        if (
            self._prev_auto_perturb_state is not None
            and current_perturb_state != self._prev_auto_perturb_state
        ):
            self._emit_event(
                TickEventKind.AUTO_PERTURB_STATE,
                AutoPerturbStatePayload(
                    from_state=self._prev_auto_perturb_state,
                    to_state=current_perturb_state,
                    cycles_completed=getattr(self._auto_perturb, "_cycles_completed", 0),
                ),
            )
        self._prev_auto_perturb_state = current_perturb_state

        # Boundary estimator posterior shift (>0.1°C threshold avoids noise)
        be = self._boundary_estimator
        current_posterior = be.posterior_mean
        if (
            self._prev_boundary_posterior_mean is not None
            and current_posterior is not None
            and abs(current_posterior - self._prev_boundary_posterior_mean) > 0.1
        ):
            self._emit_event(
                TickEventKind.BOUNDARY_UPDATE,
                BoundaryUpdatePayload(
                    posterior_mean_before=self._prev_boundary_posterior_mean,
                    posterior_mean_after=current_posterior,
                    posterior_std=be.posterior_std or 0.0,
                    n_observations=(
                        be.last_result.n_observations
                        if be.last_result is not None else 0
                    ),
                    confident=(
                        be.last_result.confident
                        if be.last_result is not None else False
                    ),
                ),
            )
        if current_posterior is not None:  # pragma: no branch — current_posterior None only on cold start
            self._prev_boundary_posterior_mean = current_posterior

        # Maturity gate: plant-ID parameter source changes (seed → estimate)
        if self._plant_id.enabled:
            plant = self._plant_id.plant
            for param_name, param_value in (
                ("tau_fast", plant.tau_fast),
                ("tau_slow", plant.tau_slow),
                ("k", plant.k),
                ("theta", plant.theta),
            ):
                source = getattr(param_value, "source", "seed")
                prev_source = self._prev_plant_id_sources.get(param_name)
                if prev_source is not None and source != prev_source:
                    self._emit_event(
                        TickEventKind.MATURITY_GATE,
                        MaturityGatePayload(
                            parameter=param_name,
                            source_before=prev_source,
                            source_after=source,
                            value=float(param_value.value),
                            observations=int(getattr(param_value, "observations", 0)),
                        ),
                    )
                self._prev_plant_id_sources[param_name] = source

    def _build_health_snapshot(self) -> HealthSnapshot:
        """Compute the health state-machine result (PURE — no side effects).

        Mirrors the legacy `get_health_status` logic but produces a
        typed `HealthSnapshot` (state + alerts only). The grace-period
        side effects (`_health_comfort_skip` decrement,
        `_health_prev_desired` tracking) live in
        `_advance_health_grace_period()` which fires once per
        `_build_tick_output()`.

        Diagnostic attributes (pi_integral, hp_setpoint, ...) are
        assembled by the legacy `get_health_status` transformer reading
        from the broader TickOutput.
        """
        if not self._pi_enabled:
            return HealthSnapshot(
                state="Disabled",
                alerts=(Alert(
                    message="PI controller not enabled",
                    code="pi_disabled",
                    severity="Warning",
                ),),
            )

        e = self._entity
        if e._attr_hvac_mode == HVACMode.OFF:
            return HealthSnapshot(state="OK", alerts=())

        checks: list[tuple[str, str, str] | None] = []

        checks.append(check_room_sensor(
            self._sensor_unavailable and (
                self._room_sensor_unavailable or not self._room_reading_expired()
            ),
            self._liveness.silence(_ROOM, self._monotonic()) / 3600.0,
            SENSOR_SILENCE_CONTROL_S / 3600.0,
        ))

        # Comfort check gated by the grace-period counter. `_health_comfort_skip`
        # is updated once per fire_dispatcher in `_advance_health_grace_period`;
        # this helper just reads it.
        cur_c = self._read_room_temp_celsius()
        if self._health_comfort_skip == 0 and (
            cur_c is not None
            and self._desired_temp is not None
        ):
            desired_c = TemperatureConverter.convert(
                self._desired_temp,
                e._attr_temperature_unit,
                UnitOfTemperature.CELSIUS,
            )
            checks.append(check_comfort(
                abs(cur_c - desired_c),
                self.HEALTH_COMFORT_WARN, self.HEALTH_COMFORT_CRIT,
            ))

        checks.append(check_integral(
            abs(self._pi_ki * self._pi_integral), self.HEALTH_INTEGRAL_WARN,
        ))
        checks.append(check_ff_confidence(self._ff_confidence))

        is_heating = e._attr_hvac_mode in (HVACMode.HEAT, HVACMode.HEAT_COOL, None)
        rls = self._rls_heat if is_heating else self._rls_cool
        expected_slope = -self._outdoor_seed_heat if is_heating else -self._outdoor_seed_cool
        has_obs = rls.observation_count > 0
        coeffs = rls.get_coefficients() if has_obs else {}
        intercept = coeffs.get(0, 0.0)
        outdoor_slope = coeffs.get(1, expected_slope)

        checks.append(check_intercept_drift(
            intercept, self.HEALTH_INTERCEPT_WARN, has_obs,
        ))
        checks.append(check_slope_drift(
            outdoor_slope, expected_slope,
            self.HEALTH_SLOPE_DRIFT_PCT, self.HEALTH_SLOPE_DRIFT_FLOOR, has_obs,
        ))

        checks.extend(check_model_drift(self.get_drifting_coefficients()))

        feature_names = self._features.names
        active_buf = self._active_buffer
        checks.append(check_feature_diversity(
            active_buf.get_all(),
            active_buf.n_features,
            feature_names,
            self.HEALTH_FEATURE_DIVERSITY_MIN,
            self.HEALTH_FEATURE_DIVERSITY_MIN_OBS,
            model_inputs=self._model_inputs,
            model_input_start=self._features.model_input_start,
        ))

        # Aggregate — highest severity wins
        alerts: list[Alert] = []
        severity = "OK"
        for result in checks:
            if result is None:
                continue
            msg, code, sev = result
            alerts.append(Alert(message=msg, code=code, severity=sev))
            if sev == "Critical":
                severity = "Critical"
            elif sev == "Warning" and severity != "Critical":  # pragma: no branch — severity-escalation specific Warning→Critical case
                severity = "Warning"

        return HealthSnapshot(state=severity, alerts=tuple(alerts))

    def _build_learning_snapshot(self) -> LearningSnapshot:
        """Compute the learning state-machine result.

        Mirrors the legacy `get_learning_state` logic. State transitions
        post-pre45 happen at batch boundaries (every ~12h) instead of
        gradually per-tick; the labels still mean what they did.

        `observation_count` is the SUM of buffer lengths (real-time,
        grows per tick) — not `rls.observation_count` which post-pre45
        reflects the most recent batch's `n_eligible`.
        """
        coeff_names = self._coeff_names()
        e = self._entity
        is_heating = e._attr_hvac_mode != HVACMode.COOL
        rls = self._rls_heat if is_heating else self._rls_cool
        n = rls.n

        frozen_names: list[str] = []
        active_names: list[str] = []
        # Track features that start frozen at init (model_inputs + time_of_day).
        # Base features (intercept, outdoor_delta) are always identifiable
        # and never auto-frozen — they don't represent "learning progress."
        for i, frozen_at_init in enumerate(self._features.frozen_mask()):
            if not frozen_at_init or i >= n:
                continue
            name = coeff_names[i] if i < len(coeff_names) else f"β{i}"
            if rls.frozen[i]:
                frozen_names.append(name)
            else:
                active_names.append(name)

        n_model = len(frozen_names) + len(active_names)
        n_frozen = len(frozen_names)
        if not self._control_active:
            state = "Observing"
        elif n_frozen == n_model:
            state = "Learning"
        elif n_frozen == 0:
            state = "Optimized"
        else:
            state = "Optimizing"

        return LearningSnapshot(
            state=state,
            frozen_features=tuple(frozen_names),
            active_features=tuple(active_names),
            observation_count=(
                len(self._observation_buffer_heat)
                + len(self._observation_buffer_cool)
            ),
            condition_number=(
                round(self._cached_kappa, 1) if self._cached_kappa is not None
                else None
            ),
        )

    def _build_greybox_snapshot(self) -> GreyboxSnapshot:
        """Compute the grey-box state-machine label.

        Mirrors the legacy `get_greybox_state` logic. The fit details
        (c0, ua_c, k_c, alpha_c, residual_rms, n_observations,
        n_hp_on/off) are NOT duplicated here — they're already in
        `TickOutput.greybox_observer` (opaque dict from
        `GreyboxResult.as_dict()`). The legacy getter assembles the wire
        format from both sources.
        """
        if len(self._greybox_buffer) == 0:
            return GreyboxSnapshot(state="Failed", reason="buffer empty")
        if self._last_greybox_result is None:
            return GreyboxSnapshot(state="Learning", reason=None)

        bridge = self._last_greybox_bridge
        gates_passed = bridge is not None and bridge.gates_passed
        if gates_passed:
            return GreyboxSnapshot(state="Good", reason=None)
        if self._greybox_has_been_good:
            return GreyboxSnapshot(state="Degraded", reason=None)
        return GreyboxSnapshot(state="Adequate", reason=None)

    def _build_learning_suppression_snapshot(self) -> LearningSuppressionSnapshot:
        """Compute the FF-learning suppression state.

        Mirrors the legacy `get_learning_status` logic. Manual flags
        (`_manual_ff_suppress`, `_manual_ff_suppress_reason`) live in
        `RLSModelSnapshot` already; this snapshot carries only the
        effective suppression state and the active suppressors list.
        """
        return LearningSuppressionSnapshot(
            effective_suppressed=self._disturbance_suppress_active,
            active_suppressors=tuple(self._disturbance_active_suppressors),
        )

    def _build_tick_output(self) -> TickOutput:
        """Assemble the typed TickOutput from current controller state.

        Called from `fire_dispatcher()` before the coordinator publishes
        to subscribers. Heavy fields (multicollinearity κ,
        correlated_pairs, feature active counts) are NOT computed here
        — they live in `DiagnosticsBundle` and are computed only when
        the diagnostics endpoint is queried.

        Detects transitions and emits typed events into the per-tick
        accumulator before packaging the snapshot, so events appear on
        the same `TickOutput` as the state that produced them.
        """
        # Detect transitions and emit events first — events appear in
        # this tick's output, not the next.
        self._detect_and_emit_transitions()

        coeff_names = self._coeff_names()

        # Physical β for the FF contribution math below (coef × filtered =
        # contribution to ff_offset).  Distinct from the user-facing seed
        # space we emit in RLSModelSnapshot.{heat,cool}_seeds.
        heat_phys = self._rls_heat.get_coefficients()

        # Config snapshot
        config = ControllerConfig(
            kp=self._pi_kp,
            ki=self._pi_ki,
            deadband=self._pi_deadband,
            setpoint_weight=self._pi_setpoint_weight,
            tick_fallback=self._pi_tick_fallback,
            outdoor_temp_sensor=self._inputs.outdoor_temp_sensor,
            model_inputs=list(self._model_inputs),
            ff_enabled=self._pi_ff_enabled,
            batch_wls_enabled=self._pi_batch_wls_enabled,
            plant_id_enabled=self._pi_plant_id_enabled,
        )

        # RLS model snapshot. Coefficients are emitted in user-facing seed
        # space (positive = warms room) so consumers don't track the
        # internal-β negation convention.
        rls_model = RLSModelSnapshot(
            heat_seeds={
                coeff_names[i]: round(self._coef_in_seed_space(self._rls_heat, i), 4)
                for i in range(min(len(coeff_names), self._rls_heat.n))
            },
            cool_seeds={
                coeff_names[i]: round(self._coef_in_seed_space(self._rls_cool, i), 4)
                for i in range(min(len(coeff_names), self._rls_cool.n))
            },
            heat_observation_count=self._rls_heat.observation_count,
            cool_observation_count=self._rls_cool.observation_count,
            learning_suppressed=self._manual_ff_suppress,
            manual_suppress_reason=self._manual_ff_suppress_reason,
            last_residual=self._last_residual,
            last_gain_vector=None,  # Online RLS removed in pre45
            frozen_mask_heat=tuple(self._rls_heat.frozen),
            frozen_mask_cool=tuple(self._rls_cool.frozen),
            cusum_pos=self._cusum_state.s_pos,
            cusum_neg=self._cusum_state.s_neg,
        )

        # Performance snapshot
        performance = PerformanceSnapshot(
            itae_accumulator=round(self._metrics.itae_accumulator, 2),
            comfort_violation_hours=round(self._metrics.comfort_violation_hours, 2),
            setpoint_changes=self._metrics.setpoint_changes,
            controllable_itae=round(self._metrics.controllable_itae, 2),
            uncontrollable_itae=round(self._metrics.uncontrollable_itae, 2),
            controllable_cvh=round(self._metrics.controllable_cvh, 2),
            uncontrollable_cvh=round(self._metrics.uncontrollable_cvh, 2),
            ff_load_fraction=round(self._metrics.ff_load_fraction, 4),
            batch_model_rms=(
                round(self._metrics.batch_model_rms, 3)
                if self._metrics.batch_model_rms is not None else None
            ),
        )

        # Batch learning snapshot — None if no batch has run yet
        batch_learning: BatchLearningSnapshot | None = None
        if self._last_batch_result is not None:
            br = self._last_batch_result
            batch_names = coeff_names[:len(br.beta_batch)]
            drifting = self.get_drifting_coefficients()
            batch_learning = BatchLearningSnapshot(
                last_run_mono=self._last_batch_timestamp,
                last_run_wallclock=self._last_batch_wallclock or None,
                n_total=br.n_total,
                n_eligible=br.n_eligible,
                residual_rms=round(br.residual_rms, 4),
                recommend_update=br.recommend_update,
                max_coeff_change_pct=round(br.max_coeff_change_pct, 1),
                coefficients={
                    batch_names[i]: BatchCoeff(
                        current=round(br.beta_current[i], 4),
                        batch=round(br.beta_batch[i], 4),
                    )
                    for i in range(len(batch_names))
                    if i < len(br.beta_current)
                },
                held_features=tuple(
                    batch_names[i] for i in br.held_features
                    if i < len(batch_names)
                ),
                n_outliers_excluded=br.n_outliers_excluded,
                drift_detection=DriftDetection(
                    drifting_coefficients=tuple(
                        DriftCoefficient(index=idx, name=name, consecutive_cycles=count)
                        for idx, name, count in drifting
                    ),
                    correction_history={
                        (coeff_names[i] if i < len(coeff_names) else f"β{i}"): tuple(signs)
                        for i, signs in enumerate(self._drift_correction_signs)
                    },
                ),
                residual_patterns=tuple(
                    ResidualPattern(
                        start_hour=p.start_hour,
                        end_hour=p.end_hour,
                        mean_residual=round(p.mean_residual, 3),
                        n_observations=p.n_observations,
                    )
                    for p in self._last_residual_patterns
                ),
                beta_std_err=tuple(br.beta_std_err),
                beta_blended=tuple(br.beta_blended),
                blend_gains=tuple(br.blend_gains),
                feature_vif=tuple(br.feature_vif),
                detected_tau=dict(br.detected_tau),
                plant_snapshot=dict(br.plant_snapshot),
                unlock_evaluation=tuple(self._last_unlock_evaluation),
                detected_tau_diagnostics={
                    name: LagTauDiagnosticSnapshot(
                        tau=round(d.tau, 1),
                        tau_opt_raw=round(d.tau_opt_raw, 1),
                        bic_gain=round(d.bic_gain, 3),
                        bic_threshold=round(d.bic_threshold, 3),
                        r2_improvement=round(d.r2_improvement, 4),
                        beta_at_tau=round(d.beta_at_tau, 4),
                        n_eff=d.n_eff,
                        accepted=d.accepted,
                        reject_reason=d.reject_reason,
                        search_max_used=round(d.search_max_used, 1),
                        boundary_hit=d.boundary_hit,
                    )
                    for name, d in br.detected_tau_diagnostics.items()
                },
            )

        # Observation buffer snapshots (light fields only — multicollinearity
        # heavies live in DiagnosticsBundle).
        def _buf_snap(buf: DiversityAwareBuffer) -> ObservationBufferSnapshot:
            obs = buf.get_all()
            # buffer_eligible reports "what the next fit will admit" — same
            # predicate the fit uses, so the sensor tracks fit eligibility
            # through future threshold changes instead of a stale literal.
            n_eligible = sum(1 for o in obs if is_fit_eligible(o))
            scores = buf.get_leverage_scores()
            lev_min = round(min(scores), 6) if scores else None
            lev_med = round(sorted(scores)[len(scores) // 2], 6) if scores else None
            lev_max = round(max(scores), 6) if scores else None
            oldest_age: float | None = None
            if obs:
                # wall_time, not mono — see buffer_oldest_age_hours comment.
                now_wall = self._utcnow_fn().timestamp()
                oldest_wall = min(o.wall_time for o in obs)
                oldest_age = round((now_wall - oldest_wall) / 3600, 1)
            return ObservationBufferSnapshot(
                total=len(obs),
                eligible=n_eligible,
                max_size=buf._max_size,
                leverage_min=lev_min,
                leverage_median=lev_med,
                leverage_max=lev_max,
                oldest_age_hours=oldest_age,
            )

        obs_buf_heat = _buf_snap(self._observation_buffer_heat)
        obs_buf_cool = _buf_snap(self._observation_buffer_cool)

        # Lag filter snapshot — surfaces what's currently only in PIExtraStoredData
        lag_states = self._inputs.get_lag_states()
        lag_filter = LagFilterSnapshot(
            states=tuple(
                LagFilterState(
                    entity_id=str(m_input.get("entity_id", "")),
                    filtered_value=lag_states.get(
                        m_input.get("name", str(i)),
                        self._inputs.filtered[i] if i < len(self._inputs.filtered) else 0.0,
                    ),
                    decay_constant_s=float(m_input.get("lag_tau", 0)),
                )
                for i, m_input in enumerate(self._model_inputs)
            ),
        )

        # FF contributions: per-feature breakdown of current ff_offset.
        from .model_input_manager import tod_features
        sin_now, cos_now = tod_features(time.time())
        ff_contribs: dict[str, FFContribution] = {}
        mi_start = self._features.model_input_start
        for i, name in enumerate(coeff_names):
            coef = round(heat_phys[i], 4) if i < len(heat_phys) else 0.0
            role = self._features.role(i)
            if role == "intercept":
                filtered_val = 1.0
            elif role == "outdoor_delta":
                desired_c = self.desired_temp_celsius
                if self._inputs.outdoor_temp is not None and desired_c is not None:
                    filtered_val = round(self._inputs.outdoor_temp - desired_c, 4)
                else:
                    filtered_val = 0.0
            elif role == "model_input":
                input_idx = i - mi_start
                filtered_val = round(self._inputs.filtered[input_idx], 4) if input_idx < len(self._inputs.filtered) else 0.0
            elif role == "time_of_day":
                if name == "sin_hour":
                    filtered_val = round(sin_now, 4)
                elif name == "cos_hour":
                    filtered_val = round(cos_now, 4)
                else:
                    filtered_val = 0.0
            else:
                filtered_val = 0.0
            contribution = round(coef * filtered_val, 4)
            ff_contribs[name] = FFContribution(
                coef=coef, filtered=filtered_val, contribution=contribution,
            )
        ff_sum = round(sum(c.contribution for c in ff_contribs.values()), 4)
        ff_blended = (
            round(self._ff_offset / self._ff_confidence, 4)
            if self._ff_confidence > 0.001 else None
        )
        ff_contributions = FFContributionsSnapshot(
            contributions=ff_contribs, sum=ff_sum, blended_offset=ff_blended,
        )

        # Boundary estimator: as_dict() + live extras (matches legacy shape)
        be = self._boundary_estimator
        be_diag = be.as_dict()
        be_diag["should_trigger_probe"] = be.should_trigger_probe
        if be.last_result is not None:
            be_diag["last_result"] = {
                "confident": be.last_result.confident,
                "estimated_breakpoint": be.last_result.estimated_breakpoint,
                "n_observations": be.last_result.n_observations,
            }
        else:
            be_diag["last_result"] = None
        is_heating = self._entity._attr_hvac_mode != HVACMode.COOL
        be_diag["cal_band"] = {
            "min": (self._head_calibration_min_heat if is_heating
                    else self._head_calibration_min_cool),
            "max": (self._head_calibration_max_heat if is_heating
                    else self._head_calibration_max_cool),
            "mode": "heat" if is_heating else "cool",
        }

        # Regime probe: as_dict() + live extras
        rp = self._regime_probe
        rp_diag = rp.as_dict()
        rp_diag["state"] = rp.state.name if hasattr(rp.state, "name") else str(rp.state)
        rp_diag["enabled"] = rp.enabled
        rp_diag["last_probe_delta"] = rp.last_probe_delta
        rp_diag["last_probe_hp_contributing"] = rp.last_probe_hp_contributing

        # Top-level live state + assembly
        zone_label = getattr(self._entity, "entity_id", "") or ""
        tick_output = TickOutput(
            ts_mono=self._monotonic(),
            ts_wall=time.time(),
            zone_label=zone_label,
            enabled=True,
            paused=self._pi_paused,
            desired_temp=self._desired_temp,
            hp_setpoint=self._hp_setpoint,
            integral=round(self._pi_integral, 3),
            integral_convergence=round(self._metrics.integral_convergence, 2),
            ff_offset=round(self._ff_offset, 2),
            ff_confidence=round(self._ff_confidence, 4),
            feedback_trust={m: round(t, 3) for m, t in self._feedback.trust.items()},
            outdoor_temp=self._inputs.outdoor_temp,
            sensor_unavailable=self._sensor_unavailable,
            sensor_recovery_pending=self._sensor_recovery_pending,
            room_temp_rate=round(self._room_temp_rate, 4),
            tau_estimate=round(self._plant_id.tau, 1) if self._plant_id.enabled else None,
            tau_fast=round(self._plant_id.plant.tau_fast.value, 1) if self._plant_id.enabled else None,
            tau_slow=round(self._plant_id.plant.tau_slow.value, 1) if self._plant_id.enabled else None,
            config=config,
            rls_model=rls_model,
            performance=performance,
            batch_learning=batch_learning,
            observation_buffer_heat=obs_buf_heat,
            observation_buffer_cool=obs_buf_cool,
            ff_contributions=ff_contributions,
            lag_filter=lag_filter,
            plant_identification=self._plant_id.get_diagnostics() if self._plant_id.enabled else None,
            greybox_observer=(
                self._last_greybox_result.as_dict()
                if self._last_greybox_result is not None else None
            ),
            greybox_bridge=(
                self._last_greybox_bridge.as_dict()
                if self._last_greybox_bridge is not None else None
            ),
            greybox_buffer=self._greybox_buffer.get_diagnostics(),
            greybox_prior_state=(
                self._greybox_prior_state.to_dict()
                if self._greybox_prior_chain_enabled
                else None
            ),
            boundary_estimator=be_diag,
            regime_probe=rp_diag,
            # Advance per-tick side-effect counters BEFORE building the
            # health snapshot — the helper reads `_health_comfort_skip`
            # but is otherwise pure, so this update fires once per
            # `_build_tick_output()` call.
            health=self._build_health_snapshot_with_grace_advance(),
            learning=self._build_learning_snapshot(),
            greybox=self._build_greybox_snapshot(),
            learning_suppression=self._build_learning_suppression_snapshot(),
            observation=self._last_observation_context,
            events=tuple(self._pending_events),
            overtemp_regime=self._overtemp_regime,
            # Reference governor / chatter supervisor diagnostics.
            effective_desired_c=(
                round(self._last_effective_desired_c, 3)
                if self._last_effective_desired_c is not None
                else None
            ),
            supervisor_mode=self._ref_governor.mode,
            supervisor_nudge_c=round(self._ref_governor.nudge_c, 3),
            qref_bias=round(self._qref_biaser.bias, 4),
            hp_estimated_active_state=self._hp_estimated_active_state,
            # The zone's own controlled room temp (°C) — `current_c` the PI
            # regulates — so bundles record it explicitly rather than
            # leaving consumers to guess from model-input sensors, one of
            # which may be an adjacent zone (future_work #116).
            current_room_temp_c=(
                round(self._sensor_filtered, 3)
                if self._sensor_filtered is not None
                else None
            ),
        )
        # Consume pending events: each event is published on exactly one
        # TickOutput.  HA may call ``async_write_ha_state`` (which calls
        # ``fire_dispatcher`` → here) multiple times within one logical
        # tick — clearing on consumption prevents the same event from
        # appearing in every tick output until the next ``pi_tick()``.
        # The earlier "clear at start of tick" semantics were too coarse:
        # any setpoint change / sensor change between ticks would
        # republish the previous tick's events.
        self._pending_events = []
        return tick_output

    def _build_health_snapshot_with_grace_advance(self) -> HealthSnapshot:
        """Internal: combine grace-period advance + pure snapshot build.

        Used only from `_build_tick_output()`. The legacy `get_health_status`
        getter calls `_build_health_snapshot()` directly (without the
        grace advance) so test code that mutates state and reads the
        getter without firing the dispatcher gets fresh state without
        double-decrementing the grace counter.
        """
        self._advance_health_grace_period()
        return self._build_health_snapshot()

    def _compute_multicollinearity_stats(
        self, buf: DiversityAwareBuffer,
    ) -> MulticollinearityStats:
        """Compute heavy buffer stats — only called from `diagnostics()`.

        Condition number and pairwise correlations are O(n_features²) over
        the full buffer; gating in `_build_tick_output()` keeps the hot
        path cheap by routing these here.
        """
        coeff_names = self._coeff_names()
        obs = buf.get_all()
        # Fit-eligible count for the feature_active / coeff diagnostics —
        # single-sourced predicate so it matches the fit's regime.
        n_eligible = sum(1 for o in obs if is_fit_eligible(o))
        n_features = buf.n_features
        feature_active: dict[str, int] = {}
        mi_start = self._features.model_input_start
        for j in range(mi_start, n_features):
            input_idx = j - mi_start
            name = coeff_names[j] if j < len(coeff_names) else f"feature_{j}"
            feature_active[name] = sum(
                1 for o in obs
                if abs(obs_input_reading(o, self._model_inputs[input_idx])) > 1e-6
            ) if input_idx < len(self._model_inputs) else 0

        # Multicollinearity gate: only compute when buffer has enough data
        # to avoid rank-deficient noise from the regularizer.
        condition_number: float | None = None
        condition_rating = "insufficient_data"
        correlated_pairs: tuple[CorrelatedPair, ...] = ()
        if n_eligible >= 2 * n_features:
            cond = buf.compute_condition_number()
            if not math.isinf(cond):  # pragma: no branch — finite cond when n_eligible large enough
                condition_number = round(cond, 1)
                if cond > 100:
                    condition_rating = "severe"
                elif cond > 30:
                    condition_rating = "moderate"
                else:
                    condition_rating = "weak"
            corr = buf.get_pairwise_correlations(coeff_names)
            correlated_pairs = tuple(
                CorrelatedPair(feature_a=a, feature_b=b, r=round(r, 3))
                for a, b, r in corr
            )

        return MulticollinearityStats(
            condition_number=condition_number,
            condition_rating=condition_rating,
            correlated_pairs=correlated_pairs,
            feature_active_counts=feature_active,
        )

    def diagnostics(self) -> DiagnosticsBundle:
        """Build a typed DiagnosticsBundle reflecting CURRENT controller state.

        Always rebuilds the underlying TickOutput so the result is fresh
        (not the cached `last_tick` which sensors read between dispatcher
        signals). Includes multicollinearity heavies (κ / VIF / correlated
        pairs).
        """
        fresh_tick = self._build_tick_output()
        heat_mc = self._compute_multicollinearity_stats(self._observation_buffer_heat)
        cool_mc = self._compute_multicollinearity_stats(self._observation_buffer_cool)
        return DiagnosticsBundle(
            tick=fresh_tick,
            heat_multicollinearity=heat_mc,
            cool_multicollinearity=cool_mc,
        )

    # ── Public API (for vendor subclasses via entity._pi) ────────────

    def pi_pause(self) -> None:
        """Pause PI control (e.g., during vendor-specific preset modes)."""
        self._pi_paused = True

    def pi_resume(self) -> None:
        """Resume PI control after a pause."""
        self._pi_paused = False

    def pi_reset_integral(self) -> None:
        """Zero the integral (e.g., after mode changes that invalidate it)."""
        self._pi_integral = 0.0

    # ── Plant test (Layer 3: active identification) ──────────────────

    def start_plant_test(
        self,
        amplitude_c: float = 2.0,
        comfort_min_c: float | None = None,
        comfort_max_c: float | None = None,
        n_cycles: int = 4,
        mode: str = "tau_slow",
        half_cycle_minutes: float | None = None,
    ) -> bool:
        """Start an active plant identification test.

        Pauses PI and hands control to the relay test provider.
        Returns True if started, False if preconditions not met.

        ``mode``: ``"tau_slow"`` (legacy Åström-Hägglund relay-feedback,
        midpoint-crossing-triggered + step-hold) or ``"tau_hp"``
        (fixed-duration step responses for HP first-order-lag
        identification; requires ``half_cycle_minutes``).
        """
        if not self._plant_id.enabled:
            _LOGGER.warning("%sPlant test: IMC disabled (tau_seed=0), cannot start", self._log_prefix)
            return False
        if self._plant_id.plant_test_active:
            _LOGGER.warning("%sPlant test: already running", self._log_prefix)
            return False
        if self._hp_setpoint is None:
            return False

        e = self._entity
        raw_c = self._read_room_temp_celsius()
        if raw_c is None:
            return False

        # Default comfort bounds: current temp ± 2°C if not specified
        if comfort_min_c is None:  # pragma: no branch — comfort_min_c None when feature off — defensive
            comfort_min_c = raw_c - 2.0
        if comfort_max_c is None:  # pragma: no branch — comfort_max_c None when feature off — defensive
            comfort_max_c = raw_c + 2.0

        self._pi_paused = True
        self._plant_id.start_plant_test(
            baseline_setpoint_c=self._hp_setpoint,
            amplitude_c=amplitude_c,
            current_c=raw_c,
            comfort_min_c=comfort_min_c,
            comfort_max_c=comfort_max_c,
            n_cycles=n_cycles,
            mode=mode,
            half_cycle_minutes=half_cycle_minutes,
        )
        _LOGGER.info(
            "%sPlant test started (mode=%s): amplitude=±%d°C, "
            "comfort=[%.1f, %.1f]°C, %d cycles%s",
            self._log_prefix, mode, amplitude_c, comfort_min_c, comfort_max_c, n_cycles,
            f", half_cycle={half_cycle_minutes:.0f}min" if half_cycle_minutes else "",
        )
        return True

    def abort_plant_test(self) -> None:
        """Abort any active plant test and resume PI."""
        if self._plant_id.plant_test_active:
            self._plant_id.abort_plant_test()
            self._pi_paused = False
            _LOGGER.info("%sPlant test aborted, PI resumed", self._log_prefix)

    def perturb_now(self) -> None:
        """Request an auto-perturbation cycle (service call handler)."""
        self._auto_perturb.force_start()

    async def async_suppress_ff_learning(self, reason: str = "") -> None:
        """Manually suppress FF learning (service call handler)."""
        was_suppressed = self._disturbance_suppress_active
        self._manual_ff_suppress = True
        self._manual_ff_suppress_reason = reason or ""
        _LOGGER.info("FF learning manually suppressed: %s", reason or "(no reason)")
        # Manual=True signals user-initiated; differentiates from
        # disturbance-driven suppression detected via state poll.
        self._emit_event(
            TickEventKind.LEARNING_SUPPRESSION_CHANGE,
            LearningSuppressionChangePayload(
                was_suppressed=was_suppressed,
                is_suppressed=True,
                active_suppressors=tuple(self._disturbance_active_suppressors),
                manual=True,
            ),
        )
        self.fire_dispatcher()  # Coordinator publishes; binary sensors refresh.

    async def async_resume_ff_learning(self) -> None:
        """Resume FF learning after manual suppression (service call handler)."""
        was_suppressed = self._disturbance_suppress_active
        self._manual_ff_suppress = False
        self._manual_ff_suppress_reason = ""
        _LOGGER.info("FF learning manual suppress cleared")
        self._emit_event(
            TickEventKind.LEARNING_SUPPRESSION_CHANGE,
            LearningSuppressionChangePayload(
                was_suppressed=was_suppressed,
                is_suppressed=self._disturbance_suppress_active,
                active_suppressors=tuple(self._disturbance_active_suppressors),
                manual=True,
            ),
        )
        self.fire_dispatcher()  # Coordinator publishes; binary sensors refresh.

    _SUBSYSTEM_ATTRS: dict[str, str] = {
        "control": "_control_active",
        "ff": "_pi_ff_enabled",
        "batch_wls": "_pi_batch_wls_enabled",
        "plant_id": "_pi_plant_id_enabled",
    }

    def set_subsystem(self, subsystem: str, enabled: bool) -> None:
        """Toggle a runtime subsystem on/off (service call handler)."""
        attr = self._SUBSYSTEM_ATTRS.get(subsystem)
        if attr is None:
            _LOGGER.warning("Unknown subsystem: %s", subsystem)
            return
        old = getattr(self, attr)
        setattr(self, attr, enabled)
        _LOGGER.info(
            "%sSubsystem %s: %s → %s",
            self._log_prefix, subsystem, old, enabled,
        )

    def _drop_railed_lag_taus(self) -> None:
        """Forget persisted taus that sit at the search ceiling.

        A rail value means "not identifiable", not "long lag".  The live path
        no longer records them, but older saves still carry them.
        """
        roles = {
            m.get("name", m.get("entity_id", "")): m.get("input_role")
            for m in self._model_inputs
        }
        roles["outdoor_delta"] = "outdoor_delta"
        for key, tau in list(self._detected_lag_tau.items()):
            if is_railed_tau(tau, roles.get(key.rpartition(":")[0])):
                _LOGGER.info(
                    "%sDropping saved lag-tau at search ceiling: %s τ=%.0fs",
                    self._log_prefix, key, tau,
                )
                del self._detected_lag_tau[key]
                self._detected_lag_tau_count.pop(key, None)

    def _retire_rejected_lag_taus(
        self, diagnostics: dict[str, LagTauDiagnostic], mode_tag: str,
    ) -> None:
        """Count a rejected lag search against the lag learned earlier.

        Consecutive batches share most of their data, so two agreeing
        detections can both be wrong.  Later batches have to be able to take
        a lag back, within about two days however old it is.  A search that
        ends at its ceiling is not a rejection: it carries no information.
        """
        max_credit = 4
        changed = False
        for name, diag in diagnostics.items():
            key = f"{name}:{mode_tag}"
            count = self._detected_lag_tau_count.get(key, 0)
            if count == 0 or diag.accepted or diag.boundary_hit:
                continue
            count = min(count, max_credit) - 1
            self._detected_lag_tau_count[key] = count
            changed = True
            if count == 0:
                del self._detected_lag_tau_count[key]
                self._detected_lag_tau.pop(key, None)
            _LOGGER.info(
                "%sLearned lag not found this time: %s, %d detections left",
                self._log_prefix, key, count,
            )
        if changed:
            self._apply_confirmed_lag_taus()

    def _best_confirmed_lag_tau(self, name: str) -> tuple[float, str] | None:
        """Most-confirmed (tau, mode) for a feature; needs 2+ detections."""
        best: tuple[float, str] | None = None
        best_count = 1
        for mode_tag in ("heat", "cool"):
            key = f"{name}:{mode_tag}"
            count = self._detected_lag_tau_count.get(key, 0)
            if count > best_count and key in self._detected_lag_tau:
                best = (self._detected_lag_tau[key], mode_tag)
                best_count = count
        return best

    def _apply_confirmed_lag_taus(self) -> None:
        """Point every lag filter at its confirmed tau, else its configured one.

        The current mode may be unknown (restore), so the mode with more
        confirmations wins.  For model inputs the tau is applied only when
        that mode's β is unfrozen: a free-β tau on a held-β filter is a
        joint-identifiability mismatch.  outdoor_delta is feature 1, not a
        model input, and its β is always identifiable, so it has no such gate.
        """
        for j, m_input in enumerate(self._model_inputs):
            tau = self._configured_lag_taus[j]
            best = self._best_confirmed_lag_tau(
                m_input.get("name", m_input.get("entity_id", "")))
            if best is not None:
                rls = self._rls_heat if best[1] == "heat" else self._rls_cool
                if j + 2 < rls.n and not rls.frozen[j + 2]:
                    tau = best[0]
            m_input["lag_tau"] = tau
        best = self._best_confirmed_lag_tau("outdoor_delta")
        self._inputs.outdoor_delta_tau = best[0] if best is not None else 0.0

    def _reset_seeds(self, mode: str | None = None) -> None:
        """Reset RLS models to seed values from config (no integral change)."""
        self._feedback.reset(mode)
        n = self._rls_heat.n  # same for both models

        if mode in (None, "heat"):  # pragma: no branch — reset mode-scoped branch covered partially
            heat_seeds = self._features.seeds("heat")
            heat_norm = [
                heat_seeds[i] * self._feature_scales[i] if i < len(heat_seeds) else 0.0
                for i in range(n)
            ]
            self._rls_heat.beta = heat_norm
            self._rls_heat.observation_count = 0
            # Seed reset re-freezes features marked frozen_at_init
            for i, frozen in enumerate(self._features.frozen_mask()):
                if frozen:
                    self._rls_heat.frozen[i] = True
            self._manual_override_heat = [None] * n

        if mode in (None, "cool"):
            cool_seeds = self._features.seeds("cool")
            cool_norm = [
                cool_seeds[i] * self._feature_scales[i] if i < len(cool_seeds) else 0.0
                for i in range(n)
            ]
            self._rls_cool.beta = cool_norm
            self._rls_cool.observation_count = 0
            # Seed reset re-freezes features marked frozen_at_init
            for i, frozen in enumerate(self._features.frozen_mask()):
                if frozen:
                    self._rls_cool.frozen[i] = True
            self._manual_override_cool = [None] * n

    async def async_reset_ff_seeds(self, mode: str | None = None) -> None:
        """Reset feedforward RLS models to seed values from config.

        Args:
            mode: "heat", "cool", or None (both).  Integral is always zeroed.
        """
        self._reset_seeds(mode)
        self._pi_integral = 0.0
        label = mode or "heat+cool"
        _LOGGER.info("FF models (%s) reset to seed values, integral zeroed", label)

    async def async_flush_observation_buffer(self, mode: str | None = None) -> None:
        """Clear observation buffer(s) and reset batch learning state (service handler)."""
        self.flush_observation_buffer(mode=mode, reason="service_call")

    async def async_reset_greybox_priors(self) -> None:
        """Reset the Pathak §4.2 grey-box prior chain (service handler)."""
        self.reset_greybox_priors(reason="service_call")

    def _reset_plant_id(self) -> None:
        """Abort active plant test, cancel observations, reset estimate to seeds.

        Recomputes IMC gains from the seed-restored plant estimate so that
        `_pi_kp`/`_pi_ki` track the reset rather than retaining values
        derived from the pre-reset τ.  Rescales the integral when ki
        changes to preserve the integral term's output contribution
        (mirrors the persistence-restore path).
        """
        was_testing = self._plant_id.plant_test_active
        self._plant_id.reset()
        if was_testing:
            self._pi_paused = False
        old_ki = self._pi_ki
        self._recompute_imc_gains()
        if old_ki != self._pi_ki:
            self._pi_integral *= old_ki / self._pi_ki

    async def async_learning_reset(
        self, targets: list[str], mode: str | None = None
    ) -> None:
        """Unified reset service — selectively reset learning subsystems.

        Args:
            targets: List of subsystems to reset. Valid values:
                "seeds", "buffers", "integral", "plant_id", "greybox",
                "head_offset".
            mode: "heat", "cool", or None (both). Applies to seeds and buffers.
        """
        if "seeds" in targets:
            self._reset_seeds(mode)
        if "buffers" in targets:
            self._flush_buffers(mode, reason="service_call")
        if "integral" in targets:
            self._pi_integral = 0.0
        if "plant_id" in targets:
            self._reset_plant_id()
        if "greybox" in targets:
            self._flush_greybox(reason="service_call")
        if "head_offset" in targets:
            self._reset_head_offset()
        _LOGGER.info(
            "Learning reset: targets=%s, mode=%s", targets, mode or "heat+cool"
        )

    def _reset_head_offset(self) -> None:
        """Reset the learned room-sensor ↔ HP-head-sensor offset.

        Resets the BoundaryEstimator state and the head_calibration band
        to defaults (±2°C). Use when a sensor swap, hardware change, or
        model_input change has invalidated the BE's historical narrowing
        of the band — the BE re-converges from scratch on subsequent
        batch cycles. Both modes reset together (BE state is shared).
        """
        self._boundary_estimator.reset()
        self._head_calibration_min_heat = -2.0
        self._head_calibration_max_heat = 2.0
        self._head_calibration_min_cool = -2.0
        self._head_calibration_max_cool = 2.0

    def get_learning_snapshot(self) -> dict[str, Any]:
        """Capture current learning state for save/restore."""
        return {
            "rls_heat_model": self._rls_heat.as_dict(),
            "rls_cool_model": self._rls_cool.as_dict(),
            "pi_integral": self._pi_integral,
            "manual_override_heat": list(self._manual_override_heat),
            "manual_override_cool": list(self._manual_override_cool),
            "heat_seeds_at_learn": list(self._heat_seeds),
            "cool_seeds_at_learn": list(self._cool_seeds),
        }

    def apply_learning_snapshot(self, data: dict[str, Any]) -> None:
        """Restore learning state from a saved snapshot."""
        heat_dict = data.get("rls_heat_model", {})
        if heat_dict:  # pragma: no branch — heat_dict empty only on cold start
            self._rls_heat = RLSModel.from_dict(
                heat_dict, self._n_model_inputs,
                seed_coefficients=self._heat_seeds,
                coeff_clamps=self._rls_heat_clamps,
                feature_scales=self._feature_scales,
            )

        cool_dict = data.get("rls_cool_model", {})
        if cool_dict:  # pragma: no branch — cool_dict empty only on cold start
            self._rls_cool = RLSModel.from_dict(
                cool_dict, self._n_model_inputs,
                seed_coefficients=self._cool_seeds,
                coeff_clamps=self._rls_cool_clamps,
                feature_scales=self._feature_scales,
            )

        self._pi_integral = float(data.get("pi_integral", 0.0))
        self._manual_override_heat = data.get(
            "manual_override_heat", [None] * self._rls_heat.n
        )
        self._manual_override_cool = data.get(
            "manual_override_cool", [None] * self._rls_cool.n
        )
        _LOGGER.info("Learning snapshot restored")

    def _resolve_active_supplemental_sources(self, *, failed: bool = False) -> list[str]:
        """Names of the sources in charge of the room (or, on request, failed).

        A source takes over once its delivering entity turns on, and keeps the
        room through its own thermostat's cycling until it is switched off or
        its failure entity turns on; then it has to deliver again.  Without a
        delivering entity it takes over as soon as it is switched on.  An
        unavailable entity changes nothing.
        """
        active: list[str] = []
        for source in self._supplemental.source_configs:
            if not source.get("input_enabled", True):
                continue
            entity_id = source.get("entity_id", "")
            if not entity_id:
                continue
            state = self._hass.states.get(entity_id)
            if state is None or state.state in ("unavailable", "unknown"):
                continue
            name = source.get("name", entity_id)
            switched_on = state.state in ("heat", "cool")
            has_failed = self._is_on(source.get(CONF_SUPPLEMENTAL_FAILURE_ENTITY))
            if failed:
                if switched_on and has_failed:
                    active.append(name)
                continue
            if not switched_on or has_failed:
                self._delivering_sources.discard(name)
                continue
            delivering_id = source.get(CONF_SUPPLEMENTAL_DELIVERING_ENTITY)
            if not delivering_id or self._is_on(delivering_id):
                self._delivering_sources.add(name)
            if name in self._delivering_sources:
                active.append(name)
        return active

    def _is_on(self, entity_id: str | None) -> bool:
        state = self._hass.states.get(entity_id) if entity_id else None
        return state is not None and state.state == STATE_ON

    def _evaluate_supplemental_override(self, error_c: float, now_mono: float) -> None:
        """Decide who heats the room and apply the side-effects."""
        active = self._resolve_active_supplemental_sources()
        result = self._supplemental.evaluate(
            error_c, now_mono, active,
            pi_integral=self._pi_integral, hp_setpoint=self._hp_setpoint,
        )
        if result.should_reset_hold_timer:
            self._last_setpoint_change_time = None
        # While deferring, the source is what holds the room.  A failed
        # source leaves unmodelled heat behind it and may relight.
        self._learning_block = (
            "supplemental_deferring" if self._supplemental.tracking_mode
            else "supplemental_failed"
            if self._resolve_active_supplemental_sources(failed=True)
            else None
        )
        if self._learning_block is not None:
            self._plant_id.cancel_observation()
            self._boundary_estimator.drop_pending_changes()

    def _deadband_integration_rate(self, abs_error: float) -> float:
        """Integration rate inside the deadband.

        Full-rate (1.0): the integrator accumulates the actual error.
        This actively corrects integral drift from sensor-noise-driven
        deadband boundary crossings, preventing the ratcheting that
        causes limit cycles with suspended or slow-rate integration.

        Monte Carlo with realistic sensor noise (σ=0.1°C, matching
        production DHT sensors): full-rate 0% limit cycles, variable-
        rate 2%, suspended 62%.  Full-rate's active correction inside
        the deadband counteracts the noise-driven ratcheting that
        accumulates when integration is throttled or frozen.

        Anti-cycling is handled by hysteresis (±0.5°C midpoint
        crossing), dwell timer, leaky integrator (α=0.9999), and
        quantization-error feedback — not by throttling integration.
        """
        return 1.0

    def _update_cusum(
        self,
        residual: float,
        now_mono: float,
        is_heating: bool,
        is_cooling: bool = False,
        current_c: float = 0.0,
        desired_c: float = 0.0,
        _now: datetime | None = None,
    ) -> None:
        """Feed one residual to the self-starting Hawkins-Olwell CUSUM.

        Runs on every buffer observation (every PI tick where clamped=False).
        Replaces the MAD+σ̂-floor path with Welford running stats on a 12h
        rolling window + t→Normal transform (Hawkins & Olwell 1998 §7.2).
        See health_checks.update_self_starting_cusum for the algorithm.

        Side-effect: when an alarm crosses with sign matching the active
        mode (heat→S-, cool→S+) and `_cusum_overtemp_arming_enabled` is
        True, sets `_cusum_armed_this_tick` for the latch-arming block
        to consume on the following tick (#135 / CUSUM_ANOMALY trigger).
        """
        # Capture for the typed tick output. Sticky across ticks: holds
        # the most-recent prediction residual until next observation.
        self._last_residual = residual

        now = _now or self._utcnow_fn()

        # Cooldown: suppress detection AND window updates after a recent
        # alarm. Skipping the window update is critical: a disturbance
        # produces a string of biased residuals, and if those entered the
        # σ̂ window they'd shift the running mean — then RECOVERY residuals
        # (returning toward zero) would be flagged as a downward shift
        # by Hawkins-Olwell. Skip both window + accumulators during
        # cooldown so σ̂ stays anchored to pre-disturbance baseline.
        if self._cusum_cooldown_until is not None:
            if now < self._cusum_cooldown_until:
                return
            self._cusum_cooldown_until = None

        alarmed, _U, _sigma_hat = update_self_starting_cusum(
            self._cusum_state, residual, now_mono,
        )

        if not alarmed:
            return

        # CUSUM crossed threshold — record event and reset accumulators.
        # "Fast initial response" (Lucas & Crosier, 1982): reset S⁺/S⁻
        # after detection to avoid massive accumulation during prolonged
        # anomalies. Window (and thus σ̂) is preserved.
        peak = max(self._cusum_state.s_pos, self._cusum_state.s_neg)
        cusum_pos_crossed = self._cusum_state.s_pos > CUSUM_H_HAWKINS
        cusum_neg_crossed = self._cusum_state.s_neg > CUSUM_H_HAWKINS

        # CUSUM_ANOMALY trigger (#135 / #138): set per-tick flag when
        # the alarm sign matches the active mode.  Decoupled from the
        # legacy `_cusum_overtemp_arming_enabled` kill switch as of
        # the Probe A wiring (#138) — the flag fires regardless of
        # the kill switch, and the LEGACY consumer at the latch-arm
        # site applies the kill switch separately.  This lets the new
        # Probe A path consume the flag even when the legacy direct-
        # arm path is disabled.  See `local/tools/_135_path5_fp_audit`
        # for the original two-filter design study; the legacy
        # consumer still applies the overtemp_error > 0 second filter
        # at consumption time.
        sign_matches_mode = (
            (is_heating and cusum_neg_crossed)
            or (is_cooling and cusum_pos_crossed)
        )
        if sign_matches_mode:
            self._cusum_armed_this_tick = True
            # Snapshot fire-time context — accumulators are about
            # to reset, so capture peak now for the LatchArmedEvent
            # that will be recorded on next tick's consumption.
            self._cusum_arming_context = {
                "residual": round(residual, 3),
                "peak_cusum": round(peak, 1),
            }
        event = AnomalyEvent(
            start_time=now,
            start_mono=now_mono,
            end_time=now,
            end_mono=now_mono,
            tick_count=1,
            mean_residual=residual,
            peak_cusum=peak,
            mode="heat" if is_heating else "cool",
            current_c=current_c,
            desired_c=desired_c,
        )
        self._anomaly_events.append(event)
        self._emit_event(
            TickEventKind.ANOMALY_DETECTED,
            AnomalyDetectedPayload(
                mode=event.mode,
                mean_residual=round(event.mean_residual, 3),
                peak_cusum=round(event.peak_cusum, 1),
                tick_count=event.tick_count,
            ),
        )
        _LOGGER.info(
            "Anomaly detected: %s, residual=%.3f°C, peak_cusum=%.1f",
            now.strftime("%H:%M"),
            residual,
            peak,
        )
        # Reset accumulators and enter cooldown
        self._cusum_state.reset_accumulators()
        self._cusum_cooldown_until = now + timedelta(seconds=CUSUM_COOLDOWN_SEC)

    # ── IMC Gain Scheduling (delegated to PlantIdentifier) ────────────

    def _apply_gain_update(self, gains: GainUpdate) -> None:
        """Apply a GainUpdate from PlantIdentifier to PI state and Smith predictor."""
        self._pi_kp = gains.kp
        self._pi_ki = gains.ki
        if self._smith is not None:
            self._smith.update_params(tau=gains.tau_fast, lag=gains.lag)

    def _recompute_imc_gains(self) -> None:
        """Recompute IMC gains from current τ estimate and apply them."""
        gains = self._plant_id.compute_gains()
        self._apply_gain_update(gains)

    # ── PI Internals ──────────────────────────────────────────────────

    def _resolve_model_input_states(self) -> dict[str, tuple[str, bool, str | None]]:
        """Resolve all model input and gate entity states from HA."""
        states: dict[str, tuple[str, bool, str | None]] = {}
        for m_input in self._model_inputs:
            for key in ("entity_id", "gate_entity"):
                eid = m_input.get(key, "")
                if not eid or eid in states:
                    continue
                state = self._hass.states.get(eid)
                if state is None or state.state in (STATE_UNAVAILABLE, STATE_UNKNOWN):
                    states[eid] = ("", False, None)
                else:
                    unit = state.attributes.get("unit_of_measurement")
                    states[eid] = (state.state, True, unit)
        return states

    def _read_model_input_values(self, reference_c: float | None) -> None:
        """Resolve HA entity states and update model input manager."""
        self._inputs.read_values(self._resolve_model_input_states(), reference_c)

    def _any_model_input_unavailable(self) -> bool:
        """Check if any model input entity is currently unavailable in HA."""
        return self._inputs.any_unavailable(self._resolve_model_input_states())

    @callback
    def _async_outdoor_temp_changed(self, event: Event[EventStateChangedData]) -> None:
        """Handle outdoor temperature sensor state changes."""
        new_state = event.data.get("new_state")
        if new_state is None:
            return
        if new_state.state in (STATE_UNAVAILABLE, STATE_UNKNOWN):
            if self._inputs.outdoor_temp is not None:  # pragma: no branch — outdoor_temp None when sensor unavailable — defensive
                # Transition from valid → unavailable: start tracking
                self._outdoor_temp_unavailable_since = self._monotonic()
                _LOGGER.warning(
                    "%sOutdoor temp sensor unavailable — FF frozen, learning paused",
                    self._log_prefix,
                )
            self._inputs.outdoor_temp = None
            return
        unit = new_state.attributes.get("unit_of_measurement", UnitOfTemperature.CELSIUS)
        self._inputs.update_outdoor_temp(new_state.state, unit)
        if self._outdoor_temp_unavailable_since is not None:
            duration = self._monotonic() - self._outdoor_temp_unavailable_since
            _LOGGER.info(
                "%sOutdoor temp sensor recovered after %.0f s",
                self._log_prefix, duration,
            )
            self._outdoor_temp_unavailable_since = None

    @callback
    def _async_model_input_changed(self, event: Event[EventStateChangedData]) -> None:
        """Handle model input entity state changes — refresh sensors via coordinator."""
        self.fire_dispatcher()

    def _read_room_temp_celsius(self) -> float | None:
        """Return room temp in °C if the sensor is fresh, else None.

        Single source of truth for "room temp suitable for control decisions".
        Climate.py's `_attr_current_temperature` keeps a stale value during
        sensor blips for HA UI continuity; this helper is what the controller
        uses instead so it never acts on stale data.
        """
        if self._room_sensor_unavailable or self._room_reading_expired():
            return None
        return self._room_temp_c

    def _room_reading_expired(self) -> bool:
        """True when the sensor has been silent too long to control on."""
        return self._liveness.silence(_ROOM, self._monotonic()) >= SENSOR_SILENCE_CONTROL_S

    def _sibling_channels(self, entity_id: str) -> list[str]:
        """Humidity and pressure entities of the same physical sensor."""
        registry = er.async_get(self._hass)
        entry = registry.async_get(entity_id)
        if not isinstance(entry, er.RegistryEntry) or entry.device_id is None:
            return []
        return [
            other.entity_id
            for other in er.async_entries_for_device(registry, entry.device_id)
            if other.platform == entry.platform
            and (other.device_class or other.original_device_class)
            in ("humidity", "pressure")
        ]

    def _watch_sensor_liveness(self, room_entity_id: str | None) -> None:
        """Listen to everything that can prove the temperature sensors alive."""
        channels: dict[str, set[str]] = {}
        if room_entity_id:
            humidity = getattr(self._entity, "_humidity_sensor", None)
            for eid in [humidity, *self._sibling_channels(room_entity_id)]:
                if eid:
                    channels.setdefault(eid, set()).add(_ROOM)
        for m_input in self._model_inputs:
            source = m_input.get("entity_id")
            if (source and m_input.get("delta_from_room")
                    and m_input.get("input_enabled", True)):
                for eid in [source, *self._sibling_channels(source)]:
                    channels.setdefault(eid, set()).add(source)
        self._liveness_channels = channels
        if not channels:
            return
        self._input_unsubs.append(async_track_state_change_event(
            self._hass, list(channels), self._async_liveness_changed,
        ))
        for eid in channels:
            self._update_liveness(eid, self._hass.states.get(eid))

    @callback
    def _async_liveness_changed(self, event: Event[EventStateChangedData]) -> None:
        """Handle a change of any value that speaks for a sensor."""
        self._update_liveness(event.data["entity_id"], event.data.get("new_state"))

    def _update_liveness(self, entity_id: str, state: State | None) -> None:
        if state is None:
            return
        for source in self._liveness_channels.get(entity_id, ()):
            if state.state in (STATE_UNAVAILABLE, STATE_UNKNOWN):
                if entity_id == source:
                    self._liveness.lost(source)
                continue
            try:
                value = float(state.state)
            except (TypeError, ValueError):
                continue
            self._report_sensor_value(source, entity_id, value)

    def _report_sensor_value(self, source: str, channel: str, value: float) -> None:
        """Release what this value proves; resume control if it was suspended."""
        alive = self._liveness.report(source, channel, value, self._monotonic())
        if alive and source == _ROOM and not self._room_sensor_unavailable:
            self._room_silent = False
            if self._sensor_unavailable:
                _LOGGER.info("%sPI: room sensor is reporting again", self._log_prefix)
            self._sensor_recovery_pending = False
            self._sensor_unavailable = False
            self._recovery_check_needed = False

    def _check_room_silence(self, now_mono: float) -> None:
        """Stop learning from a room sensor that has been silent too long."""
        self._liveness.expire(now_mono)
        self._room_silent = (
            self._liveness.silence(_ROOM, now_mono) > SENSOR_SILENCE_LEARNING_S
        )
        if self._room_silent:
            # Sequential estimators cannot give back what they were fed.
            self._plant_id.cancel_observation()

    def _record_greybox(self, obs: Observation) -> BufferAddResult:
        return self._record(obs, "greybox", lambda: self._greybox_buffer)

    def _record(
        self, obs: Observation, kind: str,
        buffer: Callable[[], DiversityAwareBuffer | GreyboxBuffer],
    ) -> BufferAddResult:
        """Add an observation, or hold it until its sensors prove alive."""
        if self._room_silent:
            return _not_recorded("sensor_silent")
        if self._liveness.hold(self._monotonic(), kind, lambda: buffer().add(obs)):
            return _not_recorded("quarantined")
        return buffer().add(obs)

    def _update_room_temp_from_state(self, state: State) -> None:
        """Parse a HA State into `_room_temp_c` (°C) + freshness flag.

        Sets `_room_sensor_unavailable=True` and `_room_temp_c=None` for
        unavailable/unknown states.  Otherwise converts from the sensor's
        reporting unit to Celsius and clears the flag.  An unparseable
        numeric value preserves prior controller state (degenerate case).
        """
        if state.state in (STATE_UNAVAILABLE, STATE_UNKNOWN):
            self._room_sensor_unavailable = True
            self._room_temp_c = None
            self._liveness.lost(_ROOM)
            return
        try:
            raw = float(state.state)
        except (TypeError, ValueError):
            return
        unit = state.attributes.get("unit_of_measurement", UnitOfTemperature.CELSIUS)
        new_c = TemperatureConverter.convert(raw, unit, UnitOfTemperature.CELSIUS)
        self._room_temp_c = new_c
        self._room_sensor_unavailable = False
        self._report_sensor_value(_ROOM, "temperature", new_c)

    @callback
    def _async_room_temp_changed(self, event: Event[EventStateChangedData]) -> None:
        """Handle room temp sensor state changes — controller-side freshness.

        Climate.py's listener keeps `_attr_current_temperature` populated for
        HA UI continuity (stale value preserved during blips).  This listener
        is the controller's independent source of truth: it drops `_room_temp_c`
        on unavailable transitions and clears the recovery / fallback flags
        on real recovery so subsequent ticks resume normal control.
        """
        new_state = event.data.get("new_state")
        if new_state is None:
            return
        was_unavailable = self._room_sensor_unavailable
        self._update_room_temp_from_state(new_state)
        if self._room_sensor_unavailable and not was_unavailable:
            _LOGGER.warning(
                "%sPI: room temp sensor unavailable — control gated until recovery",
                self._log_prefix,
            )
        elif was_unavailable and not self._room_sensor_unavailable:
            _LOGGER.info(
                "%sPI: room temp sensor recovered (%.2f°C)",
                self._log_prefix, self._room_temp_c,
            )
            # Clear pi-side recovery / fallback flags so the next normal tick
            # resumes full PI control instead of staying in FF-only fallback.
            self._sensor_recovery_pending = False
            self._sensor_unavailable = False
            self._recovery_check_needed = False

    async def _pi_async_sensor_changed(self, was_none: bool = False) -> bool:
        """Handle temp sensor update. Returns True if send needed."""
        if not self._pi_enabled:
            return False
        if was_none:
            # Verify the sensor actually has a numeric value — transitions from
            # None to 'unavailable' fire was_none=True but aren't real recoveries.
            if self._read_room_temp_celsius() is None:
                return False
            self._sensor_recovery_pending = False
            self._recovery_check_needed = False
            if self._sensor_unavailable:
                _LOGGER.info("%sPI: temp sensor recovered, resuming full PI control", self._log_prefix)
                self._sensor_unavailable = False
            else:
                _LOGGER.debug("PI: temp sensor just became available, running immediate tick")
            # Guard against multiple sensors coming online simultaneously
            # (e.g., temp + humidity both fire was_none=True within milliseconds).
            # Allow recovery tick only if no tick ran in the last 2 seconds.
            elapsed = self._monotonic() - self._pi_last_tick_time
            if elapsed < 2.0:
                _LOGGER.debug("PI: skipping recovery tick, another ran %.1fs ago", elapsed)
                return False
            return await self._pi_tick()

        elapsed = self._monotonic() - self._pi_last_tick_time
        min_cooldown = 60.0  # seconds between sensor-driven ticks
        if elapsed >= min_cooldown:
            return await self._pi_tick()
        return False

    async def _check_sensor_recovery(self, _now: datetime | None = None) -> bool:
        """Called 60s after sensor went unavailable. Returns True if send needed."""
        self._sensor_recovery_pending = False
        self._sensor_recovery_unsub = None
        if self._read_room_temp_celsius() is not None:
            _LOGGER.info("%sPI: temp sensor recovered during grace period", self._log_prefix)
            return await self._pi_tick()
        self._sensor_unavailable = True
        _LOGGER.warning("%sPI: temp sensor confirmed unavailable, using feedforward-only fallback", self._log_prefix)
        return self._apply_sensor_loss_fallback()

    def _apply_sensor_loss_fallback(self) -> bool:
        """Set the setpoint from feedforward alone. Returns True if send needed.

        Runs on every tick while the room sensor is gone, so the setpoint
        keeps following the outdoor temperature through a long outage.
        """
        e = self._entity
        if self._desired_temp is None:
            return False
        desired_c = TemperatureConverter.convert(
            self._desired_temp, e.temperature_unit, UnitOfTemperature.CELSIUS,
        )
        is_heating = e._attr_hvac_mode == HVACMode.HEAT
        if not is_heating and e._attr_hvac_mode not in (HVACMode.COOL, HVACMode.DRY):
            return False
        # The room error is unknown, so a working supplemental source stays in
        # charge and an assist already under way continues.
        self._evaluate_supplemental_override(0.0, self._monotonic())
        # Use RLS model for FF-only fallback (sensor unavailable)
        # outdoor_delta references desired temp (exogenous, no PV coupling)
        if self._pi_ff_enabled and self._inputs.outdoor_temp is not None:
            outdoor_delta = self._inputs.outdoor_temp - desired_c
            self._read_model_input_values(desired_c)
            x = self._inputs.build_feature_vector(outdoor_delta, wall_time=time.time())
            rls = self._rls_heat if is_heating else self._rls_cool
            self._ff_offset = rls.predict(x)
        elif not self._pi_ff_enabled:
            self._ff_offset = 0.0
        # else: ff_enabled but outdoor_temp None → keep frozen offset
        self._pi_integral = 0.0
        new_setpoint = round(max(self._min_temp_c, min(self._max_temp_c, desired_c + self._ff_offset)))
        if self._supplemental.tracking_mode:
            new_setpoint = int(self._min_temp_c if is_heating else self._max_temp_c)
        if new_setpoint != self._hp_setpoint:
            _LOGGER.info("%sPI fallback: setpoint %s -> %s (FF only)", self._log_prefix, self._hp_setpoint, new_setpoint)
            self._hp_setpoint = new_setpoint
            return True
        return False

    async def _pi_tick(self, now: datetime | None = None) -> bool:
        """PI + feedforward controller tick. Returns True if send needed.

        Publishes exactly one TickOutput at the end of the tick body —
        the contract is "one PI tick = one publication." Re-entrant
        calls (already-running guard) and disabled-PI early returns do
        not publish, since neither produced new state.
        """
        if not self._pi_enabled:
            return False
        if self._pi_tick_running:
            _LOGGER.debug("%sPI tick: skipping, already running (reentrant call)", self._log_prefix)
            return False
        self._pi_tick_running = True
        try:
            result = await self._pi_tick_inner(now)
            # Reschedule fallback timer after every tick
            if self._pi_timer_unsub:
                self._pi_timer_unsub()
            if self._pi_timer_callback:
                self._pi_timer_unsub = async_call_later(
                    self._hass, self._pi_tick_fallback, self._pi_timer_callback)
            self.fire_dispatcher()
            return result
        finally:
            self._pi_tick_running = False

    def _passive_tick(self) -> bool:
        """Observation-only tick when hvac_mode=OFF.

        Runs the observation path (temp tracking, model inputs, plant ID)
        without active control.  Keeps sensor filters warm and enables
        passive learning of building dynamics (natural cooling curves → τ).

        NOTE: Does NOT buffer observations.  The observation buffer
        architecture needs redesign before passive data can be stored —
        WLS and grey-box have fundamentally different data needs
        (see project_buffer_architecture.md).
        """
        e = self._entity

        # Zero control state but preserve observation state
        self._pi_integral = 0.0
        if self._smith is not None:
            self._smith._initialized = False

        # Need a valid temperature reading
        raw_c = self._read_room_temp_celsius()
        if raw_c is None:
            return False

        now_mono = self._monotonic()
        if self._pi_last_tick_time > 0:
            dt_seconds = min(now_mono - self._pi_last_tick_time, self._pi_tick_fallback * 2)
        else:
            dt_seconds = float(self._pi_tick_fallback)
        self._pi_last_tick_time = now_mono
        self._check_room_silence(now_mono)

        # Sensor filter (same as active path)
        if self._sensor_filter_tau > 0 and dt_seconds > 0:
            if self._sensor_filtered is None:
                self._sensor_filtered = raw_c
            alpha = 1.0 - math.exp(-dt_seconds / self._sensor_filter_tau)
            self._sensor_filtered = alpha * raw_c + (1.0 - alpha) * self._sensor_filtered
            current_c = self._sensor_filtered
        else:
            current_c = raw_c

        # Track room temperature rate of change (same as active path)
        self._room_temp_history.append((now_mono, raw_c))
        if len(self._room_temp_history) > 5:
            self._room_temp_history.pop(0)
        if len(self._room_temp_history) >= 2:
            t0, temp0 = self._room_temp_history[0]
            t1, temp1 = self._room_temp_history[-1]
            elapsed_min = (t1 - t0) / 60.0
            if elapsed_min > 0:  # pragma: no branch — elapsed_min > 0 when restart detected
                self._room_temp_rate = (temp1 - temp0) / elapsed_min

        # Plant ID: continue observations — natural cooling curves give τ
        if not self._room_silent:
            self._plant_id.check_observation(
                now_mono, raw_c, 0.0,
                hp_setpoint_c=None,
            )

        # Read model inputs and update lag filters (keeps filters warm).
        # A3: also EMA-update outdoor_delta when we have outdoor + desired
        # so the online OD filter stays warm across observe-only ticks.
        desired_c_warmup = self.desired_temp_celsius
        self._read_model_input_values(desired_c_warmup)
        od_raw_warmup = (
            self._inputs.outdoor_temp - desired_c_warmup
            if self._inputs.outdoor_temp is not None and desired_c_warmup is not None
            else None
        )
        self._inputs.update_lag_filters(dt_seconds, outdoor_delta_raw=od_raw_warmup)

        # Feed grey-box buffer (HP-off passive observations are critical
        # for isolating ua_c — WLS buffer does NOT get these).
        self._record_greybox(Observation(
            timestamp=now_mono,
            wall_time=time.time(),
            hp_setpoint=None,
            current_c=current_c,
            desired_c=self._desired_temp or current_c,
            effective_desired_c=None,  # no PI tracking: HP has no output
            outdoor_temp_c=self._inputs.outdoor_temp,
            room_rate=self._room_temp_rate,
            raw_readings=self._inputs.build_raw_readings(),
            clamped=True,
            clamped_reason="no_output",
            supplemental_active=False,
            during_perturbation=self._auto_perturb.state in (
                PerturbState.STEP_ACTIVE, PerturbState.RESTORE,
            ),
        ))

        return False  # No IR command

    def _observe_tick(self) -> bool:
        """Observation-only tick when control_active=False but HVAC is on.

        Like _passive_tick but the HP is running under its own thermostat
        logic (not PI).  Key differences from _passive_tick:
        - Integral is NOT zeroed (preserved for when control resumes)
        - Plant ID receives actual hp_setpoint (HP is heating, we observe)
        - Grey-box receives hp_setpoint (richer data than OFF-mode)
        - WLS buffer is NOT fed (data is from a different control regime)
        """
        e = self._entity

        raw_c = self._read_room_temp_celsius()
        if raw_c is None:
            return False

        now_mono = self._monotonic()
        if self._pi_last_tick_time > 0:
            dt_seconds = min(now_mono - self._pi_last_tick_time, self._pi_tick_fallback * 2)
        else:
            dt_seconds = float(self._pi_tick_fallback)
        self._pi_last_tick_time = now_mono
        self._check_room_silence(now_mono)

        # Sensor filter (keeps filter warm)
        if self._sensor_filter_tau > 0 and dt_seconds > 0:
            if self._sensor_filtered is None:
                self._sensor_filtered = raw_c
            alpha = 1.0 - math.exp(-dt_seconds / self._sensor_filter_tau)
            self._sensor_filtered = alpha * raw_c + (1.0 - alpha) * self._sensor_filtered
            current_c = self._sensor_filtered
        else:
            current_c = raw_c

        # Track room temperature rate of change
        self._room_temp_history.append((now_mono, raw_c))
        if len(self._room_temp_history) > 5:
            self._room_temp_history.pop(0)
        if len(self._room_temp_history) >= 2:
            t0, temp0 = self._room_temp_history[0]
            t1, temp1 = self._room_temp_history[-1]
            elapsed_min = (t1 - t0) / 60.0
            if elapsed_min > 0:  # pragma: no branch — elapsed_min > 0 when restart detected
                self._room_temp_rate = (temp1 - temp0) / elapsed_min

        # Plant ID: HP is running, pass actual setpoint for τ observation
        hp_sp = float(self._hp_setpoint) if self._hp_setpoint is not None else None
        if (self._pi_plant_id_enabled and self._inputs.outdoor_temp is not None
                and not self._room_silent):
            self._plant_id.check_observation(
                now_mono, raw_c, 0.0, hp_setpoint_c=hp_sp,
            )

        # Read model inputs and update lag filters
        # A3: also EMA-update outdoor_delta when outdoor + desired available.
        desired_c_clamped = self.desired_temp_celsius
        self._read_model_input_values(desired_c_clamped)
        od_raw_clamped = (
            self._inputs.outdoor_temp - desired_c_clamped
            if self._inputs.outdoor_temp is not None and desired_c_clamped is not None
            else None
        )
        self._inputs.update_lag_filters(dt_seconds, outdoor_delta_raw=od_raw_clamped)

        # Grey-box buffer: HP is running so we get heating-mode data
        self._record_greybox(Observation(
            timestamp=now_mono,
            wall_time=time.time(),
            hp_setpoint=hp_sp,
            current_c=current_c,
            desired_c=self._desired_temp or current_c,
            effective_desired_c=None,  # observe-only: PI is not actively tracking
            outdoor_temp_c=self._inputs.outdoor_temp,
            room_rate=self._room_temp_rate,
            raw_readings=self._inputs.build_raw_readings(),
            clamped=True,
            clamped_reason="observe_only",
            supplemental_active=False,
            during_perturbation=self._auto_perturb.state in (
                PerturbState.STEP_ACTIVE, PerturbState.RESTORE,
            ),
        ))

        return False  # No IR command — HP runs its own thermostat

    async def _pi_tick_inner(self, now: datetime | None = None) -> bool:
        """PI + feedforward controller tick implementation. Returns True if send needed."""
        e = self._entity
        # Detect mode change at the entry to any tick path so over-temp regime
        # state and latch don't carry stale direction (heat vs cool vs off).
        # Must run before the OFF early-return below.  Skip the reset on the
        # very first tick (prev=None initialization) — that's not a real mode
        # change, just the controller learning the initial mode.
        # Reset the per-tick mode-flip-to-heat event flag.  Set below when
        # the mode-change check fires AND new mode is HEAT.  Consumed by
        # the latch-arming logic later in the tick.
        self._mode_just_flipped_to_heat = False
        if (
            self._prev_hvac_mode is not None
            and e._attr_hvac_mode != self._prev_hvac_mode
        ):
            self._overtemp_regime = False
            self._uncontrollable_entry_latch = False
            # Reset Path 4's sustained-overtemp counter — the prior episode's
            # accumulated time is direction-dependent (heat vs cool) and
            # cannot carry across mode flips.
            self._sustained_overtemp_minutes = 0.0
            if e._attr_hvac_mode == HVACMode.HEAT:
                self._mode_just_flipped_to_heat = True
        self._prev_hvac_mode = e._attr_hvac_mode
        if e._attr_hvac_mode == HVACMode.OFF:
            return self._passive_tick()
        if not self._control_active:
            return self._observe_tick()
        if self._desired_temp is None or self._hp_setpoint is None:
            return False
        raw_c = self._read_room_temp_celsius()
        if raw_c is None:
            if self._sensor_recovery_pending:
                return False
            if self._sensor_unavailable:
                return self._apply_sensor_loss_fallback()
            _LOGGER.info("%sPI: temp sensor unavailable, requesting 60s recovery check", self._log_prefix)
            self._sensor_recovery_pending = True
            self._recovery_check_needed = True
            return False
        # Plant test (Layer 3): runs instead of normal PI when active.
        # Checked before _pi_paused because the test itself sets paused=True.
        if self._plant_id.plant_test_active:
            now_mono = self._monotonic()
            cmd = self._plant_id.tick_plant_test(now_mono, raw_c)
            if cmd.phase in ("complete", "aborted"):
                self._pi_paused = False
                if cmd.phase == "complete":  # pragma: no branch — plant_test phase complete — covered by plant_test tests
                    gains = self._plant_id.compute_gains()
                    self._apply_gain_update(gains)
                return True  # send IR to restore normal setpoint
            self._hp_setpoint = cmd.setpoint_c
            return True  # send IR with test setpoint

        if self._pi_paused:
            _LOGGER.debug("%sPI tick: skipping, paused by vendor", self._log_prefix)
            return False

        # Time since last tick (for time-normalized integral)
        now_mono = self._monotonic()
        if self._pi_last_tick_time > 0:
            dt_seconds = min(now_mono - self._pi_last_tick_time, self._pi_tick_fallback * 2)
        else:
            dt_seconds = float(self._pi_tick_fallback)
        self._pi_last_tick_time = now_mono
        self._check_room_silence(now_mono)
        dt_factor = dt_seconds / float(self._pi_tick_fallback)

        # Convert desired to °C for PI math (raw_c already in °C from helper)
        desired_c = TemperatureConverter.convert(
            self._desired_temp,
            e.temperature_unit,
            UnitOfTemperature.CELSIUS,
        )
        # True occupant setpoint in °C, captured BEFORE auto-perturb (a plant-ID
        # excitation) and the supervisor's qref bias.  Comfort-safety logic — the
        # overtemp regime — must reference what the occupant actually asked for,
        # not the qref-effective target the inner PI tracks; keying it off
        # effective both false-alarms (bias down) and goes blind to overheating
        # (bias up).  See memory project_qref_overtemp_bumpless_bugs (Bug 1).
        user_desired_c = desired_c

        # Low-pass filter on room temperature measurement.
        # Reduces sensor noise amplified through Kp.  Uses raw reading for
        # room_temp_history (rate calc, RLS gate) so those reflect reality.
        # α = 1 - exp(-dt/τ): short dt → small α (gentle), long dt → large α.
        if self._sensor_filter_tau > 0 and dt_seconds > 0:
            if self._sensor_filtered is None:
                self._sensor_filtered = raw_c  # Initialize on first reading
            alpha = 1.0 - math.exp(-dt_seconds / self._sensor_filter_tau)
            self._sensor_filtered = alpha * raw_c + (1.0 - alpha) * self._sensor_filtered
            current_c = self._sensor_filtered
        else:
            current_c = raw_c

        # Track room temperature rate of change (°C/min) from RAW readings.
        # Keep last 5 readings (~5 ticks). Compute rate from oldest to newest.
        self._room_temp_history.append((now_mono, raw_c))
        if len(self._room_temp_history) > 5:
            self._room_temp_history.pop(0)
        if len(self._room_temp_history) >= 2:
            t0, temp0 = self._room_temp_history[0]
            t1, temp1 = self._room_temp_history[-1]
            elapsed_min = (t1 - t0) / 60.0
            if elapsed_min > 0:
                self._room_temp_rate = (temp1 - temp0) / elapsed_min

        # Auto-perturbation offset (Layer 2.5): inject before error computation.
        # FF sees original desired_c (feature vectors, not error signal).
        is_heating = e._attr_hvac_mode == HVACMode.HEAT
        # Cadence-adaptive steady-state threshold: room_rate noise floor
        # for the 5-tick FD pipeline at current sensor cadence.
        # σ=0.1°C (HA temp sensor typical) × √2 / (5 × dt_min). At 60s
        # ticks this is 0.028 °C/min; the legacy fixed 0.015 threshold
        # was unreachable. See project_auto_perturb_threshold_issue.md.
        if (len(self._room_temp_history) >= 2
                and self._room_temp_history[-1][0] > self._room_temp_history[0][0]):
            window_min = (
                self._room_temp_history[-1][0]
                - self._room_temp_history[0][0]
            ) / 60.0
            noise_floor = 0.1 * math.sqrt(2.0) / max(window_min, 0.1)
        else:
            noise_floor = None  # AutoPerturbation falls back to legacy default
        desired_c += self._auto_perturb.tick(
            now_mono=now_mono,
            room_temp=current_c,
            room_temp_rate=self._room_temp_rate,
            integral_change_output=(
                abs(self._pi_integral - self._prev_integral_for_oodb) * self._pi_ki
            ),
            ff_settled_ticks=self._ff_settled_ticks,
            is_clamped=(
                self._hp_setpoint is not None
                and (self._hp_setpoint <= self._min_temp_c
                     or self._hp_setpoint >= self._max_temp_c)
            ),
            supplemental_active=(
                self._supplemental.tracking_mode or self._supplemental.assist_active
            ),
            learning_suppressed=self._manual_ff_suppress,
            plant_test_active=self._plant_id.plant_test_active,
            mode_heating=is_heating,
            plant_confidence=min(
                self._plant_id.plant.tau_fast.confidence,
                self._plant_id.plant.tau_slow.confidence,
            ) if self._plant_id.enabled else 1.0,
            current_hour=dt_util.now().hour,
            room_rate_noise_floor=noise_floor,
        )

        # Chatter supervisor: watches raw_setpoint chatter pressure and
        # nudges the effective reference when quantization-boundary
        # chatter is detected. Replaces q-feedback as the quantization
        # defense.  Uses the PREVIOUS tick's raw_setpoint (the current
        # tick's hasn't been computed yet); on the first tick it's NaN
        # and the monitor naturally suppresses the event.
        # `desired_c` here is post-auto-perturb (the perturbation is a
        # separate-layer setpoint excitation for plant ID); the
        # supervisor adds a chatter-defense nudge on top.
        #
        # The supervisor also returns a back-calc integral adjustment
        # at mode transitions so PI output stays continuous across the
        # change in effective reference (Åström-Hägglund tracking
        # bumpless; same pattern as the three other bumpless transfers
        # in this codebase — see project_back_calc_bumpless memory).
        # Supervisor follows the same principle as integration freezing: don't
        # act when the HP isn't actively contributing. Chatter "events" during
        # HP-saturated or HP-off periods aren't real chatter (the actuator
        # can't move) and engaging the supervisor in those periods perturbs
        # the integrator state for downstream active-control periods. See
        # supervisor_ab cooling-mode regression analysis.
        if self._supervisor_enabled and self._hp_estimated_active_state:
            prev_raw = self._last_raw_setpoint
            if self._supervisor_kind == "qref":
                # Mode-aware asymmetric caps: heating tolerates room warmer
                # than r_user more than cooler; cooling is the inverse.
                if (self._qref_tolerable_cap is not None
                        and self._qref_uncomfortable_cap is not None):
                    if is_heating:
                        self._qref_biaser.max_bias_up_c = self._qref_tolerable_cap
                        self._qref_biaser.max_bias_down_c = self._qref_uncomfortable_cap
                    else:
                        self._qref_biaser.max_bias_up_c = self._qref_uncomfortable_cap
                        self._qref_biaser.max_bias_down_c = self._qref_tolerable_cap
                # Reference-side q_feedback alternative. Active when HP is
                # contributing; optionally further gated on in-deadband.
                if self._supervisor_qref_require_in_deadband:
                    in_db = abs(desired_c - current_c) < self._pi_deadband
                    active_ok = self._hp_estimated_active_state and in_db
                else:
                    active_ok = self._hp_estimated_active_state
                if prev_raw == prev_raw:  # NaN guard
                    bias = self._qref_biaser.update(prev_raw, active_ok)
                else:
                    bias = self._qref_biaser.update(0.0, False)
                desired_c = desired_c + bias
            else:
                # Default: ReferenceGovernor engage/release lifecycle.
                if prev_raw == prev_raw:  # NaN guard
                    chatter_alarm = self._chatter_monitor.update(prev_raw, now_mono)
                else:
                    chatter_alarm = False
                duty_lean = self._chatter_monitor.duty_cycle_lean()
                desired_c, supervisor_integral_delta = self._ref_governor.step(
                    desired_c, current_c, chatter_alarm, duty_lean,
                    self._pi_ki, now_mono,
                )
                if supervisor_integral_delta != 0.0:
                    self._pi_integral += supervisor_integral_delta
        self._last_effective_desired_c = desired_c

        error = desired_c - current_c

        # Check ongoing τ step-response observation (raw — measures real plant).
        # Gated on toggle + all inputs available: plant ID attributes all room
        # temp change to the HP, so unmeasured disturbances contaminate τ.
        if (self._pi_plant_id_enabled
                and self._inputs.outdoor_temp is not None
                and not self._any_model_input_unavailable()
                and not self._room_silent):
            tau_gain_update = self._plant_id.check_observation(
                now_mono, raw_c, self._ff_offset,
                hp_setpoint_c=float(self._hp_setpoint) if self._hp_setpoint is not None else None,
            )
            if tau_gain_update is not None:
                self._apply_gain_update(tau_gain_update)

        # Evaluate supplemental heat source override (selector control)
        now_mono = self._monotonic()
        self._evaluate_supplemental_override(error, now_mono)

        # Smith predictor: compensate transport delay (Åström Ch. 7 §7.3,
        # I-PI variant per Normey-Rico & Camacho 2007).
        #
        # The correction term (nodelay − delayed model) represents temperature
        # change in the pipeline.  Applied ONLY to the P-term — the integral
        # accumulates on raw error for robustness to model mismatch:
        #   - Deadband uses raw error (physical room state)
        #   - P-term uses Smith-corrected error (anticipatory action)
        #   - Integral uses raw error (correct steady-state, mismatch-robust)
        #   - Metrics use raw error (actual comfort)
        smith_correction = 0.0
        if self._smith is not None:
            if not self._smith._initialized:
                self._smith.initialize(raw_c, float(self._hp_setpoint), now_mono)
            self._smith.record_setpoint(float(self._hp_setpoint), now_mono)
            self._smith.step(float(self._hp_setpoint), dt_seconds, now_mono)
            smith_correction = self._smith.correction

        # Filtered derivative on measurement (not error — avoids derivative kick).
        # D(s) = -Kd * s / (1 + Tf*s) where Tf = Kd/N.
        # Discrete: D[n] = (Tf/(Tf+dt))*D[n-1] - (Kd/(Tf+dt))*(y[n]-y[n-1])
        if self._pi_last_measurement is not None and dt_seconds > 0:
            td = self._pi_kd  # derivative time constant (minutes, used as gain)
            tf = td / max(self._pi_kd_filter_n, 1)  # filter time (minutes)
            dt_min = dt_seconds / 60.0  # convert to minutes for consistency with Kd units
            alpha_d = tf / (tf + dt_min)
            dy = current_c - self._pi_last_measurement
            self._pi_d_filtered = alpha_d * self._pi_d_filtered - (td / (tf + dt_min)) * dy
        self._pi_last_measurement = current_c

        # PID only operates in explicit HEAT, COOL, or DRY modes
        is_heating = e._attr_hvac_mode == HVACMode.HEAT
        is_cooling = e._attr_hvac_mode in (HVACMode.COOL, HVACMode.DRY)
        if not is_heating and not is_cooling:
            return False
        self._last_active_heating = is_heating

        # Read model input values and update lag filters.
        # A3: also EMA-update outdoor_delta when outdoor + desired available
        # so the online OD filter advances every tick.  Computed here so
        # the build_feature_vector call further down sees the freshest
        # filtered OD.
        self._read_model_input_values(desired_c)
        od_raw_tick = (
            self._inputs.outdoor_temp - desired_c
            if self._inputs.outdoor_temp is not None and desired_c is not None
            else None
        )
        self._inputs.update_lag_filters(dt_seconds, outdoor_delta_raw=od_raw_tick)

        # ── Feedforward computation ──────────────────────────────────
        # Three branches:
        #   ff_enabled + outdoor_temp available → full FF computation
        #   ff_enabled + outdoor_temp None → freeze offset at last valid value
        #   ff_disabled → zero offset, no feature vector
        rls = self._rls_heat if is_heating else self._rls_cool
        x: list[float] | None = None  # None = no valid feature vector

        if self._pi_ff_enabled and self._inputs.outdoor_temp is not None:
            # Compute outdoor delta: outdoor_temp - desired_temp (signed, same formula both modes)
            # References desired temp (exogenous), not room temp, to prevent positive
            # feedback during transients. Matches industry-standard heating curve
            # formulation: Q_loss = UA × (T_setpoint - T_outdoor).
            outdoor_delta = self._inputs.outdoor_temp - desired_c

            # Build feature vector and predict FF offset via RLS model
            x = self._inputs.build_feature_vector(outdoor_delta, wall_time=time.time())
            seeds = self._heat_seeds if is_heating else self._cool_seeds

            # Blend seed prediction with learned prediction based on data seen.
            # observation_count reflects the batch's n_eligible (batch is the
            # sole estimator). Anchors to seeds until enough data has informed
            # the model.
            seed_offset = sum(s * xi for s, xi in zip(seeds, x))
            rls_offset = rls.predict(x)
            alpha = data_trust(rls.observation_count)
            blended_offset = (1.0 - alpha) * seed_offset + alpha * rls_offset

            # Integral-based FF confidence: when the integral opposes the FF
            # offset direction, the model prediction is wrong in sign/magnitude
            # and the feedback loop is fighting it.  Scale FF down so the
            # integral has less to correct, accelerating convergence.
            #
            # Only activates when integral OPPOSES FF — meaning FF predicts
            # an offset the integral is trying to undo.  When they agree
            # (both wanting more/less heat), the model direction is right
            # and reducing FF would worsen an undersized-HP situation.
            #
            # Threshold of 3°C: below this, full FF trust (the integral is
            # handling normal residuals).  Above, FF scales smoothly toward
            # the integral-corrected value.  EMA-smoothed to prevent
            # limit cycling at integer setpoint boundaries.
            FF_CONFIDENCE_THRESHOLD = 3.0
            integral_opposes_ff = (self._pi_integral * blended_offset) < 0
            if integral_opposes_ff:
                model_error = abs(self._pi_ki * self._pi_integral)
                raw_confidence = 1.0 / (1.0 + max(0.0, model_error - FF_CONFIDENCE_THRESHOLD) / FF_CONFIDENCE_THRESHOLD)
            else:
                raw_confidence = 1.0
            # EMA smoothing (~10 ticks ≈ 2.5h) prevents tick-to-tick jitter
            self._ff_confidence += 0.1 * (raw_confidence - self._ff_confidence)
            self._ff_offset = blended_offset * self._ff_confidence
        elif not self._pi_ff_enabled:
            # FF disabled: pure PI, zero offset
            self._ff_offset = 0.0
        # else: ff_enabled but outdoor_temp None → freeze offset at last value

        # Learning suppression: manual service + per-input suppress_learning flag.
        # Also suppress when FF is disabled or feature vector unavailable —
        # RLS needs a valid feature vector to learn from.
        learning_suppressed = self._manual_ff_suppress or x is None
        active_suppressors: list[str] = []
        if self._manual_ff_suppress:
            active_suppressors.append("manual")
        if not self._pi_ff_enabled:
            active_suppressors.append("ff_disabled")
        elif self._inputs.outdoor_temp is None:
            active_suppressors.append("outdoor_temp_unavailable")
        for i, m_input in enumerate(self._model_inputs):
            if m_input.get("suppress_learning") and self._inputs.values[i] > 0.5:
                learning_suppressed = True
                active_suppressors.append(m_input.get("name", f"input_{i}"))
        self._disturbance_suppress_active = learning_suppressed
        self._disturbance_active_suppressors = active_suppressors

        abs_error = abs(error)

        # Deadband: if error is small, skip P term but integrate at reduced rate.
        # Variable-rate integration replaces the old integral freeze (Åström §3.5
        # warns against stopping integration near setpoint). Leaky decay bounds
        # integral growth universally. P=0 in deadband is preserved — simulation
        # confirmed it prevents quantization-driven limit cycles.
        in_deadband = abs_error < self._pi_deadband
        avg_error = (error + self._pi_last_error) / 2.0

        # Conditional integration (Åström & Hägglund, "Advanced PID
        # Control" §3.5): freeze the integrator when the HP is at the
        # limit opposite to what its mode can deliver AND the error is
        # in the direction the actuator can't help.
        #
        # Heating at min + room above target: HP can only heat but the
        # room is already too hot.  Integration is pointless and creates
        # an integral debt that delays recovery at sunset.
        #
        # Heating at min + room BELOW target: HP IS helping (heating a
        # cold room at its minimum output).  Integration must continue
        # so the integral can recover and drive the setpoint up.
        #
        # Symmetric for cooling mode at max setpoint.
        # HP compressor inactive: when setpoint < room temp in heating
        # (or > in cooling), the HP's internal thermostat turns off the
        # compressor — zero output, open loop.
        # Ljung §13.3: no plant information during actuator saturation.
        # Åström & Hägglund §6.4: stop integrating when actuator is saturated.

        # ── HP contribution zone model ────────────────────────────────
        # Three zones based on delta = current_c - setpoint and the
        # head unit's calibration bounds [cal_min, cal_max]:
        #
        #   HP definitely ON  |    uncertain    |  HP definitely OFF
        #   <─────────────────|─────────────────|──────────────────>
        #                  cal_min           cal_max
        #                        delta = current_c - setpoint
        #
        # Heating: HP active when room is cold (delta < cal_min)
        # Cooling: HP active when room is warm (delta > cal_max)
        #
        # Each consumer decides how to treat the uncertain middle:
        #   Integration:  uncertain = ON  (keep integrating, HP might cycle)
        #   Learning/RLS: uncertain = OFF (don't learn, offset unreliable)
        #   Grey-box:     uncertain = OFF (hp_offset = 0, treat as passive)
        cal_min = (
            self._head_calibration_min_heat if is_heating
            else self._head_calibration_min_cool
        )
        cal_max = (
            self._head_calibration_max_heat if is_heating
            else self._head_calibration_max_cool
        )
        current_to_setpoint_delta = current_c - self._hp_setpoint
        if is_heating:
            hp_definitely_on = current_to_setpoint_delta < cal_min
            hp_definitely_off = current_to_setpoint_delta > cal_max
        else:  # cooling: HP active when room is warm
            hp_definitely_on = current_to_setpoint_delta > cal_max
            hp_definitely_off = current_to_setpoint_delta < cal_min

        # For learning: observation is usable only when HP is clearly on
        # AND the previous tick's output wasn't saturated (raw setpoint
        # beyond min/max means the controller wanted more than the actuator
        # can deliver — Ljung §13.3).  Uses _last_raw_setpoint so the
        # saturation check matches the setpoint that was actually in effect.
        hp_observation_usable = (
            hp_definitely_on
            and self._min_temp_c <= self._last_raw_setpoint <= self._max_temp_c
        )

        # ── Integration freeze: HP estimated active? ────────────────
        # Use the midpoint of [cal_min, cal_max] as our best estimate of
        # where the HP transitions.  Integrate when the HP is probably on
        # (delta below midpoint for heating, above for cooling).
        # Hysteresis around the midpoint (HP_ESTIMATED_HYSTERESIS_C)
        # eliminates per-tick chatter at the boundary which would otherwise
        # let the integrator wind during what should be a single transition.
        cal_midpoint = (cal_min + cal_max) / 2.0
        # First-tick warmup: `_hp_setpoint` at construction reflects the
        # entity's target_temperature, not a real controller-issued command.
        # `current_to_setpoint_delta` evaluated against that stale init value
        # would spuriously flip `_hp_estimated_active_state` to False on tick
        # 0 (room is typically above target on startup, just because the user
        # set a higher target than ambient), which then arms the over-temp
        # regime latch.  Skip the update on the first tick; let the default
        # `_hp_estimated_active_state = True` carry through.  On tick 1 the
        # controller has assigned a real `_hp_setpoint` and the gate
        # evaluates honestly.  See #108 design notes.
        if self._cal_midpoint_warmup_pending:
            self._cal_midpoint_warmup_pending = False
        elif is_heating:
            if self._hp_estimated_active_state:
                if current_to_setpoint_delta > cal_midpoint + HP_ESTIMATED_HYSTERESIS_C:
                    self._hp_estimated_active_state = False
            else:
                if current_to_setpoint_delta < cal_midpoint - HP_ESTIMATED_HYSTERESIS_C:
                    self._hp_estimated_active_state = True
        else:  # cooling: signs reversed (active when delta high in cool)
            if self._hp_estimated_active_state:
                if current_to_setpoint_delta < cal_midpoint - HP_ESTIMATED_HYSTERESIS_C:
                    self._hp_estimated_active_state = False
            else:
                if current_to_setpoint_delta > cal_midpoint + HP_ESTIMATED_HYSTERESIS_C:
                    self._hp_estimated_active_state = True
        hp_estimated_active = self._hp_estimated_active_state

        # Passive calibration learning: after sustained time in the
        # "estimated inactive" zone, room_rate reveals whether the HP
        # is actually still contributing.  Updates cal_min/cal_max.
        if not hp_estimated_active:
            self._hp_no_output_ticks += 1
        else:
            self._hp_no_output_ticks = 0

        # ── Regime probe: active boundary detection ────────────────
        # Probe fires when contribution is uncertain + room is stable.
        # force_min_setpoint overrides HP to min so we can observe the
        # room rate without HP contribution and resolve the ambiguity.
        probe_prev_state = self._regime_probe.state
        # Don't report as clamped if the probe itself forced HP to min
        # on the previous tick — that would abort its own probe.
        probe_active = probe_prev_state in (
            ProbeState.BASELINE, ProbeState.PROBE,
        )
        probe_result = self._regime_probe.tick(
            now_mono=now_mono,
            room_temp_rate=self._room_temp_rate,
            hp_setpoint=int(self._hp_setpoint),
            current_c=current_c,
            min_temp_c=self._min_temp_c,
            cal_min=cal_min,
            cal_max=cal_max,
            is_heating=is_heating,
            is_clamped=(
                self._hp_setpoint <= self._min_temp_c
                or self._hp_setpoint >= self._max_temp_c
            ) and not probe_active,
            learning_suppressed=self._manual_ff_suppress,
            current_hour=dt_util.now().hour,
            auto_perturb_active=self._auto_perturb.offset != 0.0,
        )
        if probe_result.force_min_setpoint:
            # Do NOT write self._hp_setpoint here.  Like the overtemp regime
            # (:7022), the force only sets its flags/intent; the actual
            # setpoint write is deferred to the single writer in the commit
            # gate below (via the ordered ladder at :7213).  Writing early
            # pre-clobbered ``old_hp_setpoint``, so the ladder saw old==new,
            # the commit gate never fired, the tick returned False, and the
            # forced idle was stored but never commanded (no send_ir).
            hp_observation_usable = False
            hp_estimated_active = False

        # After probe completes (ANALYZE → COOLDOWN), apply margin updates.
        if (
            probe_prev_state != ProbeState.COOLDOWN
            and self._regime_probe.state == ProbeState.COOLDOWN
        ):
            new_min, new_max = self._regime_probe.compute_calibration_updates(
                cal_min, cal_max,
            )
            # Guard against band inversion from conflicting evidence
            if new_min < new_max:  # pragma: no branch — defensive guard against degenerate posterior
                if is_heating:
                    self._head_calibration_min_heat = new_min
                    self._head_calibration_max_heat = new_max
                else:
                    self._head_calibration_min_cool = new_min
                    self._head_calibration_max_cool = new_max
            self._boundary_estimator.reset_stall()
            # Feed probe result to boundary estimator Bayesian state
            probe_evidence = self._regime_probe.consume_last_probe()
            if probe_evidence is not None:  # pragma: no branch — probe_evidence None only on cold start
                self._boundary_estimator.record_probe_evidence(
                    probe_evidence[0], probe_evidence[1],
                )

        # ── CUSUM-triggered probe (Probe A, #138) — observability wiring ──
        # Tick the CUSUM probe after the cal-band probe.  Cal-band has
        # priority per the design plan ([[project-138-phase2-decisions]]):
        # when cal-band is in BASELINE/PROBE, CUSUM probe defers via
        # is_clamped=True.  This wiring is OBSERVABILITY-first: it runs
        # the state machine end-to-end and records the multi-signal
        # ProbeAnalysis on ``_last_probe_analysis`` when ANALYZE fires,
        # but does NOT route action (no latch from this signal yet).
        # Probe-target selection is full HP-off — pre-probe safety
        # check (reduced-setpoint dispatch when full-off would crash
        # comfort) is the next follow-up.  Default-OFF via
        # ``_cusum_probe_enabled`` so production behavior unchanged
        # until bench validation.
        # Overtemp-direction gate: only fire probe when room is on the
        # too-warm side of the user's desired (positive overtemp).
        # Mirrors the existing latch-arming gate.  The CUSUM raw alarm
        # fires on either S_pos or S_neg (no direction filter), which
        # means undertemp events (e.g., open window in winter pushing
        # the room cold, heating-mode S_pos accumulator) can also
        # trigger the alarm flag.  Without this gate, an undertemp
        # alarm would force HP-off for ~8min, worsening comfort.  Per
        # [[project-138-phase2-decisions]]: probe is an overtemp tool;
        # other directions get filtered by the routing layer, but it's
        # cleaner (and saves the comfort hit) to filter at trigger.
        if is_heating:
            _probe_overtemp_error = current_c - user_desired_c
        elif is_cooling:
            _probe_overtemp_error = user_desired_c - current_c
        else:  # pragma: no cover — defensive: outer mode gate blocks neither
            _probe_overtemp_error = 0.0
        _cusum_alarm_for_probe = (
            self._cusum_armed_this_tick
            and self._cusum_probe_enabled
            and _probe_overtemp_error > 0
        )
        _cal_band_active = self._regime_probe.state in (
            ProbeState.BASELINE, ProbeState.PROBE,
        )
        _cusum_probe_active = self._cusum_probe.state in (
            ProbeState.BASELINE, ProbeState.PROBE,
        )
        # Probe always runs when triggered (per design + user 2026-06-08
        # framing); safety determines the SIZE of reduction.  Passive
        # observation (current setpoint, no reduction) is always a
        # valid candidate when even 1°C reduction is unsafe.
        _probe_target_setpoint: int | None = None
        if _cusum_alarm_for_probe:
            _probe_target_setpoint = self._select_probe_reduction_size(
                current_c=current_c,
                is_heating=is_heating,
                desired_c=desired_c,
                probe_duration_s=self._cusum_probe.probe_duration_s,
            )
        cusum_probe_result = self._cusum_probe.tick(
            now_mono=now_mono,
            room_temp_rate=self._room_temp_rate,
            current_c=current_c,
            hp_setpoint=int(self._hp_setpoint),
            is_heating=is_heating,
            cusum_alarm=_cusum_alarm_for_probe,
            probe_target_setpoint=_probe_target_setpoint,
            is_clamped=(
                _cal_band_active
                or (
                    (self._hp_setpoint <= self._min_temp_c
                     or self._hp_setpoint >= self._max_temp_c)
                    and not _cusum_probe_active
                )
            ),
            learning_suppressed=self._manual_ff_suppress,
        )
        if cusum_probe_result.force_setpoint is not None:
            # PROBE-phase HP override.  Mirror the overtemp-regime
            # pattern: also disable hp_observation_usable + signal
            # hp_estimated_active=False so the WLS setpoint-target
            # buffer rejects this observation (its y-target is
            # meaningless during forced HP-off) and PI integrator
            # freeze (Aström-Hägglund §3.5) kicks in.
            #
            # Like the regime probe above, do NOT write self._hp_setpoint
            # here; the force is applied by the ordered ladder + single
            # writer in the commit gate (:7213 branch below).  The prior
            # early write both pre-clobbered ``old_hp_setpoint`` (so the
            # commit never fired) AND, lacking a ladder branch, could be
            # re-rounded away by the PI hysteresis — the force never
            # actuated.
            hp_observation_usable = False
            hp_estimated_active = False
        if cusum_probe_result.analyze_now:
            m = cusum_probe_result.measurements
            self._last_probe_analysis = self._compute_probe_analysis(
                m, t_a_at_analyze=current_c,
            )
            # Map signals to action.  Only set the latch-arm flag when
            # the analysis is non-None (need k_c-anchored signals to
            # interpret) and routing says arm.  The existing latch OR
            # picks up _probe_latch_arm_this_tick below.
            probe_armed_this = False
            if self._last_probe_analysis is not None:
                if self._route_probe_action(
                    self._last_probe_analysis, is_heating,
                ):
                    self._probe_latch_arm_this_tick = True
                    probe_armed_this = True
                # Record outcome for cross-incident pattern detection.
                # Per-probe ProbeOutcome carries the load-bearing flags;
                # 3-of-5 hp_excess_significant fires the FF refit signal
                # (consumed via the ff_refit_recommended property).
                self._probe_history.record(ProbeOutcome(
                    timestamp_mono=now_mono,
                    hp_excess=self._last_probe_analysis.hp_excess,
                    hp_excess_significant=(
                        self._last_probe_analysis.hp_excess_significant
                    ),
                    room_temp_net_change=(
                        self._last_probe_analysis.room_temp_net_change
                    ),
                    non_hp_excess_significant=(
                        self._last_probe_analysis.non_hp_excess_significant
                    ),
                    latched=probe_armed_this,
                ))

        # Boundary estimator Layer 2: track room_rate after setpoint changes
        if not self._room_silent:
            self._boundary_estimator.tick(
                self._room_temp_rate, current_c, is_heating,
            )

        # ── Over-temperature regime gate (physical-state anti-windup) ──
        # Mode-change reset is handled at the tick entry point so it fires
        # for any mode transition (including HEAT→OFF which short-circuits
        # before reaching this code).
        # When room is materially on the wrong side of desired AND the
        # existing cal_midpoint gate has already classified HP as
        # estimated-inactive, force HP to its idle setpoint and keep the
        # integrator frozen even when FF subsequently nudges the setpoint
        # back above current temperature.  Hysteretic on temperature.
        #
        # Precondition (`hp_estimated_active=False`) excludes cold-snap
        # brief overshoot: in cold snap, FF is aggressive, setpoint
        # commanded high, current well below setpoint, so the existing
        # gate sees HP as active and this gate stays dormant — HP keeps
        # contributing as it must during cold snap.
        # Reference the occupant setpoint (user_desired_c), NOT the qref-biased
        # desired_c the inner PI tracks — this is comfort-safety, not control.
        if is_heating:
            overtemp_error = current_c - user_desired_c     # >0 when over-heated
        elif is_cooling:
            overtemp_error = user_desired_c - current_c     # >0 when over-cooled
        else:  # pragma: no cover — defensive: line 4670 returns False if neither
            overtemp_error = 0.0
        # Update uncontrollable-entry latch.  Four arming triggers (see
        # LatchArmingTrigger enum in health_checks.py):
        #   HP_ESTIMATED_IDLE (was Path 1) — `not hp_estimated_active` —
        #      cal_midpoint observes HP idle (room ≥ hp_setpoint +
        #      cal_midpoint + HYST).  Controller-state path: integral has
        #      wound far enough that hp_setpoint dropped to within ~0.3°C
        #      of room.  Catches sustained disturbance late-stage and
        #      aggressive-heat-up overshoot late-stage.
        #   MODE_FLIP_OVERTEMP (was Path 3) — user just turned on heat
        #      mode in a room already over desired.  No false positives —
        #      event-driven on an explicit user action.  Mode change has
        #      no built-in bumpless transfer, unlike setpoint changes
        #      (see `set_temperature` and `on_remote_change` for the
        #      Åström-Hägglund P-cancel bumpless that handles setpoint-
        #      down naturally without needing a latch arming path).
        #   SUSTAINED_OVERTEMP (was Path 4) — `overtemp_error` has
        #      exceeded DEFAULT_PATH4_SUSTAINED_OVERTEMP_C (1.5°C)
        #      continuously for DEFAULT_PATH4_SUSTAINED_MINUTES (30 min)
        #      of wall-clock time.  Thresholds chosen from the 2026-05-29
        #      sweep to cleanly separate strong external disturbances
        #      (party, oil_boiler) from chronic FF mismatch up to 1.5×
        #      over-seed.
        #   CUSUM_ANOMALY (#135) — `_cusum_armed_this_tick` set last tick
        #      by `_update_cusum` when a sign-matched alarm fired (heat→
        #      S-, cool→S+), AND `overtemp_error > 0` here.  Two-filter
        #      design from `local/tools/_135_path5_fp_audit`: 36 chronic
        #      FPs / 7d unfiltered → 1 with two-filter, while retaining
        #      100% per-disturbance detection.  Closes the sub-1.5°C
        #      cooking-tier gap that SUSTAINED_OVERTEMP misses.
        #
        # Reset when room returns to or below desired (we've left the
        # over-temp episode).  Latch persists across transient flicker.
        #
        # Future_work #136: rename `mode_flip_to_heat_event`,
        # `path_4_sustained_disturbance`, and the underlying constants /
        # test names to match the trigger nomenclature.  Backfill
        # LatchArmedEvent emits for HP_ESTIMATED_IDLE / MODE_FLIP_OVERTEMP
        # / SUSTAINED_OVERTEMP (today only CUSUM_ANOMALY emits).
        mode_flip_to_heat_event = (
            self._mode_just_flipped_to_heat
        )
        # SUSTAINED_OVERTEMP: minute-integrated sustained overtemp.
        # Reset on any tick where overtemp drops to or below the
        # threshold, so the counter only reflects continuous (not
        # cumulative) episodes.
        if overtemp_error > DEFAULT_PATH4_SUSTAINED_OVERTEMP_C:
            self._sustained_overtemp_minutes += dt_seconds / 60.0
        else:
            self._sustained_overtemp_minutes = 0.0
        path_4_sustained_disturbance = (
            self._sustained_overtemp_minutes >= DEFAULT_PATH4_SUSTAINED_MINUTES
        )
        # CUSUM_ANOMALY: read-and-clear the per-tick flag set by
        # _update_cusum last tick.  Overtemp gate (> 0) is applied here
        # (not in CUSUM) because (a) it uses CURRENT overtemp_error not
        # the value at CUSUM-fire time, and (b) keeps CUSUM concerned
        # only with detection, not latch policy.
        # Legacy direct-CUSUM-to-latch consumer (#135 Option-B).
        # Gated by the kill switch HERE (the flag is set
        # unconditionally upstream, so Probe A can also consume it).
        cusum_anomaly_arm = (
            self._cusum_armed_this_tick
            and overtemp_error > 0
            and self._cusum_overtemp_arming_enabled
        )
        # Always clear the flag — consumed or not — so a stale True
        # never carries across ticks.
        self._cusum_armed_this_tick = False

        # Probe-driven latch arm (Probe A, #138).  Set by the action
        # router at the ANALYZE tick when probe analysis signals warrant
        # latching (room continued toward overtemp during HP-off, OR
        # hp_excess significant).  Gated by overtemp_error > 0 — same
        # principle as cusum_anomaly_arm: detection is one layer,
        # latch-policy gate is here.
        probe_latch_arm = (
            self._probe_latch_arm_this_tick and overtemp_error > 0
        )
        # Clear the flag after read so it's never stale across ticks.
        self._probe_latch_arm_this_tick = False

        if (not hp_estimated_active
                or (mode_flip_to_heat_event and overtemp_error > 0)
                or path_4_sustained_disturbance
                or cusum_anomaly_arm
                or probe_latch_arm):
            self._uncontrollable_entry_latch = True
        elif overtemp_error <= 0.0:
            self._uncontrollable_entry_latch = False

        # Record CUSUM_ANOMALY arming for bench attribution + future
        # Repairs.  Only CUSUM emits today; other triggers are silent
        # (see future_work #136).  Use fire-time context (captured in
        # _update_cusum) rather than current accumulator state — by now
        # the accumulators have reset.  Falls back to current _last_residual
        # if context wasn't captured (defensive — shouldn't happen).
        if cusum_anomaly_arm:
            mode_label = "heat" if is_heating else "cool"
            now_utc = self._utcnow_fn()
            details = self._cusum_arming_context or {
                "residual": (
                    round(self._last_residual, 3)
                    if self._last_residual is not None
                    else None
                ),
                "peak_cusum": 0.0,
            }
            self._latch_armed_events.append(LatchArmedEvent(
                time=now_utc,
                mono=now_mono,
                trigger=LatchArmingTrigger.CUSUM_ANOMALY,
                mode=mode_label,
                overtemp_error=round(overtemp_error, 3),
                details=details,
            ))
            self._emit_event(
                TickEventKind.OVERTEMP_LATCH_ARMED,
                LatchArmedPayload(
                    trigger=LatchArmingTrigger.CUSUM_ANOMALY.value,
                    mode=mode_label,
                    overtemp_error=round(overtemp_error, 3),
                    details=details,
                ),
            )
        # Always clear the fire-time context — consumed or not — so it
        # can't be replayed on a later tick.
        self._cusum_arming_context = None

        # Probe-driven latch arming event (Probe A).  Same trigger value
        # as cusum_anomaly_arm (per [[project-138-phase2-decisions]]:
        # single CUSUM_ANOMALY value; diagnostic distinctions live in
        # the details payload).  Details carry the probe analysis
        # signals so debug bundles can reconstruct what fired the
        # latch.
        if probe_latch_arm and self._last_probe_analysis is not None:
            mode_label = "heat" if is_heating else "cool"
            now_utc = self._utcnow_fn()
            analysis = self._last_probe_analysis
            details = {
                "source": "probe_a",
                "hp_contribution": round(analysis.hp_contribution, 5),
                "hp_excess": round(analysis.hp_excess, 5),
                "hp_excess_significant": analysis.hp_excess_significant,
                "non_hp_excess": (
                    round(analysis.non_hp_excess, 5)
                    if analysis.non_hp_excess is not None else None
                ),
                "non_hp_excess_significant": analysis.non_hp_excess_significant,
                "room_temp_net_change": round(analysis.room_temp_net_change, 5),
                "predictors_disagree": analysis.predictors_disagree,
                "notes": list(analysis.notes),
            }
            self._latch_armed_events.append(LatchArmedEvent(
                time=now_utc,
                mono=now_mono,
                trigger=LatchArmingTrigger.CUSUM_ANOMALY,
                mode=mode_label,
                overtemp_error=round(overtemp_error, 3),
                details=details,
            ))
            self._emit_event(
                TickEventKind.OVERTEMP_LATCH_ARMED,
                LatchArmedPayload(
                    trigger=LatchArmingTrigger.CUSUM_ANOMALY.value,
                    mode=mode_label,
                    overtemp_error=round(overtemp_error, 3),
                    details=details,
                ),
            )

        # Over-temp regime gate — rate-based redesign (#108).
        #
        # Entry: latch armed AND the room is NOT actively recovering on its own
        #   (`room_temp_rate ≥ DEFAULT_OVERTEMP_REGIME_RATE_THRESHOLD_C_PER_MIN`,
        #   default −0.02 °C/min).  The latch (set by `not hp_estimated_active`)
        #   already implies a sustained controller ease-off; the rate filters
        #   out cases where the room is recovering on its own and the regime
        #   would be a no-op.  No absolute-temperature threshold (the legacy
        #   `> 1.0` was a proxy that missed slow steady rises and tripped
        #   chatter); the rate signal is the physically-grounded discriminator.
        #
        # Exit: `overtemp_error ≤ 0` — same event that resets the latch.
        #   Unifying these removes the post-exit chatter window the legacy
        #   `+0.5` hysteresis created (it was qref-effective-protection that
        #   became obsolete when Bug 1 was fixed; see
        #   project_qref_overtemp_bumpless_bugs).
        #
        # On exit: plant the integrator at the value that produces sp =
        #   `ceil(room + cal_midpoint + HP_ESTIMATED_HYSTERESIS_C)` — the
        #   lowest integer setpoint that keeps the HP nominally active.  All
        #   inputs are instantaneous to this tick (no stale memory like the
        #   removed bumpless EMA target), so the 1/Ki amplification mode is
        #   bounded to one-shot use of current FF rather than a chronic loop.
        #   Lets PI resume from a gentle starting point — prevents the
        #   reheating-into-the-gate limit cycle the legacy design suffered.
        #
        # No debounce: the 5-tick `_room_temp_rate` is itself a noise filter.
        #
        # Rate-signal validity guard: the rate is computed from
        # `_room_temp_history`, which grows from 0 → 5 entries over the first
        # ~5 ticks.  Until the history is full, the rate is either undefined
        # (history empty) or computed over a short window with σ_rate higher
        # than the threshold's noise margin.  Don't trust the gate's input
        # until the rate window is fully populated.  Belt-and-suspenders with
        # the cal_midpoint warmup guard (which only covers tick 0): this
        # extends the protection across the rest of the rate window for the
        # sensor-recovery / restart / cold-install edge cases where the
        # cal_midpoint guard wouldn't catch a stale signal.
        # Wrong-side guard: `overtemp_error > 0` is required on entry.  The
        # HP_ESTIMATED_IDLE latch arm has no temperature condition of its own,
        # so without it an under-served room with an idle HP and a flat rate
        # re-entered every other tick and was pinned at the idle setpoint
        # (production 2026-12-30: heat zone held at 16°C for 7.5 h, room 60°F).
        enter_cond = (
            self._uncontrollable_entry_latch
            and overtemp_error > 0.0
            and len(self._room_temp_history) >= 5
            and self._room_temp_rate
            >= DEFAULT_OVERTEMP_REGIME_RATE_THRESHOLD_C_PER_MIN
        )
        exit_cond = overtemp_error <= 0.0
        if self._overtemp_regime:
            if exit_cond:
                self._overtemp_regime = False
                # Frozen carry-forward: leave the integrator at whatever value
                # the freeze held it at.  An earlier "integral-set" tried to
                # plant I such that sp = ceil(room + 0.4) at exit; the bench
                # showed that under sustained-learning FF excursions, the
                # 1/Ki amplification of FF (chronic, not one-shot as we'd
                # thought) drove |I| to 280+ across multi-day runs and pushed
                # the room into comfort failures (cold_snap 2.4 °C undershoot).
                # Frozen leaves I bounded — FF volatility shows up in the
                # setpoint (combined bias = Ki·I + FF, FF dominates), which
                # clamps harmlessly when extreme, rather than in I, which
                # would take O(1/Ki) ticks to unwind.  The remaining
                # post-exit transient — where PI's normal computation may
                # briefly overshoot — is bounded by the rate-based gate's
                # latch behaviour (the latch only re-arms when HP genuinely
                # re-disengages).
                _LOGGER.debug(
                    "%sOver-temp regime exit (room=%.2f°C, desired=%.2f°C, "
                    "mode=%s) → I=%.2f preserved",
                    self._log_prefix, current_c, desired_c,
                    "heat" if is_heating else "cool" if is_cooling else "off",
                    self._pi_integral,
                )
        else:
            if enter_cond:
                self._overtemp_regime = True
                _LOGGER.debug(
                    "%sOver-temp regime enter (room=%.2f°C, desired=%.2f°C, "
                    "room_rate=%.3f°C/min) → HP forced to idle setpoint",
                    self._log_prefix, current_c, desired_c,
                    self._room_temp_rate,
                )
        if self._overtemp_regime:
            # Freeze integrator and exclude WLS observation for this tick.
            # Setpoint force-to-idle happens in the hysteresis block below
            # (early force is overridden by the end-of-tick hysteresis).
            hp_observation_usable = False
            hp_estimated_active = False

        # Deferring to a supplemental source: the HP is held at idle (ladder
        # below), so the room says nothing about it.
        deferring = self._supplemental.tracking_mode
        if deferring:
            hp_observation_usable = False
            hp_estimated_active = False

        # Conditional integration, by direction (clamping anti-windup).  An idle
        # HP is saturated at zero output: integrating toward still less output
        # is windup, integrating toward more is the only thing that restarts
        # it.  Blocking both locked a cold zone out for 7.5 h (2026-12-30).
        # A probe, the over-temp regime or deferring to another source holds
        # the HP down on purpose, so there the error says nothing about the PI and both are blocked.
        held_down = (
            probe_result.force_min_setpoint
            or cusum_probe_result.force_setpoint is not None
            or self._overtemp_regime
            or deferring
        )
        wants_more_output = avg_error > 0 if is_heating else avg_error < 0
        idle_blocks_integration = not hp_estimated_active and (
            held_down or not wants_more_output
        )
        skip_integration = (
            (is_heating and self._hp_setpoint <= self._min_temp_c and error < 0)
            or (is_cooling and self._hp_setpoint >= self._max_temp_c and error > 0)
            or idle_blocks_integration
        )

        # Log transitions into/out of conditional integration freeze.
        if skip_integration and not self._integration_frozen:
            _LOGGER.debug(
                "%sIntegration frozen: %s (setpoint=%d°C, room=%.1f°C, "
                "cal=[%.1f,%.1f], mid=%.1f, error=%.2f)",
                self._log_prefix,
                "HP estimated inactive" if not hp_estimated_active
                else ("min limit" if is_heating else "max limit"),
                self._hp_setpoint, current_c,
                cal_min, cal_max, cal_midpoint, error,
            )
        elif not skip_integration and self._integration_frozen:
            _LOGGER.debug(
                "%sIntegration unfrozen: HP active or more output wanted "
                "(setpoint=%d°C, room=%.1f°C, cal=[%.1f,%.1f], mid=%.1f)",
                self._log_prefix, self._hp_setpoint, current_c,
                cal_min, cal_max, cal_midpoint,
            )
        self._integration_frozen = skip_integration

        feedback_mode = "heat" if is_heating else "cool"
        integral_before = self._pi_integral
        if in_deadband:
            self._ff_settled_ticks += 1
            # Full-rate integration in deadband: accumulate the actual error.
            # Active correction prevents noise-driven integral ratcheting.
            rate = self._deadband_integration_rate(abs_error)
            if not skip_integration:
                self._pi_integral += avg_error * dt_factor * rate

            # Track integral baseline for batch observation metadata.
            self._prev_integral_for_obs = self._pi_integral

            if learning_suppressed and self._ff_settled_ticks >= 2:
                _LOGGER.debug(
                    "PI: FF learning suppressed by %s",
                    active_suppressors if active_suppressors else "manual",
                )
            p_term = 0.0
        else:
            self._ff_settled_ticks = 0

            # Track integral baseline for batch observation metadata.
            self._prev_integral_for_oodb = self._pi_integral

            # P-term on the error beyond the deadband, stronger while
            # feedforward is unproven (see feedback_strength).
            # Smith correction only applied when it prevents overshoot
            # (same sign as error) — don't fight recovery when signs differ.
            effective_smith = smith_correction if smith_correction * error > 0 else 0.0
            p_term = self._feedback.p_term(
                feedback_mode, error - effective_smith, kp=self._pi_kp,
                weight=self._pi_setpoint_weight, deadband=self._pi_deadband,
            )
            if not skip_integration:
                self._pi_integral += avg_error * dt_factor

        # Leaky integrator: weak decay bounds integral growth universally.
        # α=0.9999 per nominal tick ≈ 10000-tick time constant (~104 days at
        # 15-min ticks). Scaled by dt_factor for variable sample intervals.
        # Weaker than α=0.999 to avoid draining integral correction needed by
        # slow-τ houses (well-insulated). Sim-validated across 3 profiles.
        #
        # NOTE: this leak runs unconditionally — including during overtemp
        # regime / saturated-rail / HP-inactive periods when the additive
        # ``+= avg_error`` term above is suppressed via ``skip_integration``.
        # The "freeze" semantics are partial-by-design: stop *adding* to the
        # integrator on inputs that aren't actuating, but keep draining stale
        # accumulated state so it doesn't carry indefinitely across long
        # rail-saturated periods.  Per-tick magnitude at integral=10 is
        # ~6.7e-5, so production rounding (3 dp on the snapshot) makes this
        # appear as occasional 0.001 jumps in debug bundles — by design.
        self._pi_integral *= 0.9999 ** dt_factor

        self._pi_last_error = error

        # Performance metrics accumulation
        self._metrics.accumulate_convergence(self._pi_integral)
        if not self._supplemental.tracking_mode:
            self._metrics.accumulate_tick(
                abs_error=abs_error,
                dt_seconds=dt_seconds,
                pi_deadband=self._pi_deadband,
                is_heating=is_heating,
                is_cooling=is_cooling,
                error=error,
                hp_setpoint=self._hp_setpoint,
                min_temp_c=self._min_temp_c,
                max_temp_c=self._max_temp_c,
            )
        self._metrics.accumulate_ff_load(
            ki_integral=self._pi_ki * self._pi_integral,
            ff_offset=self._ff_offset,
        )

        i_term = self._pi_ki * self._pi_integral
        if not held_down:
            self._feedback.update(
                feedback_mode, dt_seconds,
                observation_count=rls.observation_count if self._pi_ff_enabled else 0,
                feedback_c=p_term + i_term,
            )
        d_term = self._pi_d_filtered
        raw_setpoint = desired_c + p_term + i_term + d_term + self._ff_offset
        self._last_raw_setpoint = raw_setpoint
        clamped_setpoint = max(self._min_temp_c, min(self._max_temp_c, raw_setpoint))

        # Anti-windup at the setpoint limits.  The integral may hold no more
        # than takes desired + FF to the limit, and does not grow further into
        # a limit already reached.  The proportional term is left out of that
        # sum on purpose: it fades by itself as the error closes, so charging
        # its excess to the integral would erase a correction that is still
        # needed, or drive it to the opposite sign.
        if clamped_setpoint != raw_setpoint and not skip_integration:
            limit = (clamped_setpoint - desired_c - self._ff_offset) / self._pi_ki
            if raw_setpoint > clamped_setpoint and self._pi_integral > 0:
                self._pi_integral = min(
                    self._pi_integral, max(limit, 0.0), max(integral_before, 0.0))
            elif raw_setpoint < clamped_setpoint and self._pi_integral < 0:
                self._pi_integral = max(
                    self._pi_integral, min(limit, 0.0), min(integral_before, 0.0))

        # Quantization-error feedback: nudge integral so clamped_setpoint
        # lands near an integer, preventing limit cycles from 1°C HP steps.
        # Only acts on small misalignments (≤ 0.5°C, half a step) — large
        # gaps are real integral corrections, not quantization artifacts.
        # Gated on FF: without feedforward the integral carries the full
        # steady-state correction and q-feedback nudges are negligible
        # against it.  With FF converged the integral is near zero and
        # q-feedback is the dominant force at the quantization boundary.
        #
        # Scaled by ``dt_factor`` so the per-wall-clock effective gain is
        # cadence-invariant — matches the ``+= avg_error * dt_factor``
        # integration above and the ``** dt_factor`` leaky decay below.
        # Without this, q-feedback at 1-min ticks fires 15× more often
        # than at the 15-min cadence at which gain=0.4 was tuned, which
        # over-suppresses integral build at faster cadences and creates
        # the very limit cycle q-feedback was designed to prevent.
        # pragma: no cover — DEPRECATED. q_feedback (integrator-side quantization
        # defense) was superseded by the reference-side qref supervisor
        # (da4d5ae) and is default-off; it is no longer field-used and is kept
        # only as an opt-in fallback. Not exercised by the unit suite.
        if self._pi_ff_enabled and in_deadband and self._q_feedback_enabled:  # pragma: no cover
            q_error = float(self._hp_setpoint) - clamped_setpoint
            if self._q_feedback_lower < abs(q_error) <= 0.5:
                self._pi_integral += (
                    (q_error / self._pi_ki) * self._q_feedback_gain * dt_factor
                )

        # ── Observation recording ────────────────────────────────────
        # Gate on data quality: don't record observations with stale or
        # missing input data.  Good observations are plentiful when all
        # sensors are working; no reason to accept degraded data.
        data_complete = (
            self._inputs.outdoor_temp is not None
            and not self._any_model_input_unavailable()
        )

        # Clamped status computed unconditionally (used by hysteresis below).
        # Use raw_setpoint (pre-clamp) with strict inequality: being exactly
        # at the boundary is a valid operating point, not saturation.
        if hp_definitely_off:
            obs_clamped = True
            obs_clamped_reason = "no_output"
        elif raw_setpoint < self._min_temp_c:
            obs_clamped = True
            obs_clamped_reason = "saturated_low"
        elif raw_setpoint > self._max_temp_c:
            obs_clamped = True
            obs_clamped_reason = "saturated_high"
        else:
            obs_clamped = False
            obs_clamped_reason = ""

        # ── Setpoint decision (moved BEFORE Observation creation) ──
        #
        # Convention A (2026-06-04 fix): obs.hp_setpoint records the setpoint
        # that is ACTIVE GOING FORWARD from observation time — i.e., the
        # value AFTER this tick's PI decision. Previously the Observation
        # was created BEFORE this block, so it captured the OLD setpoint
        # (from the previous tick) — that mismatched what greybox's
        # residual_fn expects (`hp_setpoint_arr[i-1]` as the ZOH input
        # for propagation [t_{i-1}, t_i]), causing a 1-tick offset that
        # silently broke τ_hp identification on setpoint transients. The
        # bug was masked at steady state (where consecutive obs share the
        # same sp) but bit hard on greybox 2R2C transient signal.
        #
        # All "from→to" arithmetic still needs the OLD value — captured
        # in ``old_hp_setpoint`` and used everywhere ``self._hp_setpoint``
        # appeared in the old structure.
        old_hp_setpoint = self._hp_setpoint

        # ── Ordered setpoint-decision ladder ────────────────────────
        # This if/elif chain is the SOLE arbiter of the next setpoint.
        # Every subsystem that wants to force the HP (regime probe, overtemp
        # regime, CUSUM probe) sets flags/intent earlier in the tick but does
        # NOT write self._hp_setpoint; the chosen value flows through the
        # single writer in the commit gate below.  Precedence is deliberate
        # and lives in branch ORDER (highest first):
        #   1. deferring to a supplemental source
        #   2. regime (cal-band) probe force
        #   3. overtemp safety regime
        #   4. CUSUM probe force
        #   5. PI midpoint-crossing hysteresis (normal control)
        new_setpoint = old_hp_setpoint
        if deferring:
            # Another source heats the room: idle in one step.
            new_setpoint = int(self._min_temp_c if is_heating else self._max_temp_c)
        elif probe_result.force_min_setpoint:
            # Regime probe is actively forcing HP to min to observe room
            # rate without HP contribution. Probe wins over PI math; the
            # hysteresis below would otherwise re-round `clamped_setpoint`
            # (PI's normal output) and undo the probe's force.
            new_setpoint = int(self._min_temp_c)
        elif self._overtemp_regime:
            # Over-temp regime forces HP to the idle setpoint for the active
            # mode (heat: min, cool: max).  Overrides hysteresis because the
            # gate is acting on physical state, not the PI's commanded value.
            # Ordered ABOVE the CUSUM probe: an active safety regime must win
            # over a diagnostic probe reduction.
            new_setpoint = int(self._min_temp_c if is_heating else self._max_temp_c)
        elif cusum_probe_result.force_setpoint is not None:
            # CUSUM-triggered probe (#138, default-off) forcing HP to its
            # reduced/idle probe target.  Precedence guard, made explicit
            # here rather than relying on it implicitly: the cal-band probe
            # (branch 1) already defers CUSUM upstream — CUSUM's tick input
            # is_clamped is True whenever cal-band is BASELINE/PROBE (:6690),
            # so force_setpoint is None while branch 1 could fire.  Ordering
            # CUSUM after regime+overtemp keeps that precedence correct even
            # if that upstream invariant ever changes.  Placed ABOVE the PI
            # hysteresis so the probe target actuates instead of being
            # re-rounded away by PI's clamped_setpoint.
            new_setpoint = int(cusum_probe_result.force_setpoint)
        elif clamped_setpoint > old_hp_setpoint + 0.5:
            new_setpoint = round(clamped_setpoint)
        elif clamped_setpoint < old_hp_setpoint - 0.5:
            new_setpoint = round(clamped_setpoint)
        # TODO: int() assumes 1°C vendor resolution; use vendor setpoint_step
        new_setpoint = int(max(self._min_temp_c, min(self._max_temp_c, new_setpoint)))

        # A probe force (regime or CUSUM) is an ARTIFICIAL setpoint excursion
        # driven to observe the room, not a control response to error.  It must
        # actuate (single write + True return + IR send) so the HP actually
        # goes to its idle/min target — that is the whole point of the
        # restructure — but it must be INVISIBLE to control/learning
        # bookkeeping (dwell timer, metrics, boundary Layer 2, plant_id); see
        # the commit-exit block below for the per-consumer rationale.  It DOES
        # deposit a greybox observation (carrying the real forced setpoint,
        # e.g. min, plus the hp-uncertain flag — NOT a null "HP off"), which is
        # the probe's payoff for isolating ua_c.  It also bypasses the dwell
        # hold on entry (below) so the force is not throttled by anti-chatter.
        # Overtemp is deliberately excluded: it is a genuine physical-state
        # response, keeps its hooks, and its behavior must not move.
        probe_force_active = (
            probe_result.force_min_setpoint
            or cusum_probe_result.force_setpoint is not None
        )

        # Decide whether to commit the change.  Carries the IR-send /
        # logging / boundary / plant-id updates that follow Observation
        # creation below.
        sp_change_committed = False
        sp_change_held = False  # change wanted but blocked by hold
        time_since_last = float("inf")  # default; populated if change wanted
        change = 0
        if new_setpoint != old_hp_setpoint:
            # Minimum dwell time: wait after a setpoint change before allowing
            # another.  A 1°C change takes ~15-25 min to propagate through the
            # HP response chain (compressor → heat exchanger → room → sensor).
            # Without a hold the PI reacts to incomplete information and
            # oscillates in the 0.3-1.0°C error band.
            #
            # With Smith predictor active the pipeline effect is modelled
            # explicitly, so the hold can be shorter (10 min safety net vs
            # the original 30 min).  Without Smith the 10-min hold still
            # works because the 1°C urgent bypass covers large errors and
            # hysteresis prevents sub-step changes.
            #
            # Bypass: error >1°C skips the hold (urgent demand).
            change = new_setpoint - old_hp_setpoint
            if self._last_setpoint_change_time is None:
                # No prior change has happened — hold doesn't apply.
                # Without this, a fresh-boot first tick where `now_mono` is
                # small (<1200) would incorrectly hold the initial setpoint
                # for ~20 minutes before allowing any change.
                can_change = True
            else:
                time_since_last = now_mono - self._last_setpoint_change_time
                can_change = time_since_last >= self._SETPOINT_HOLD_SECONDS
            if abs_error > 1.0 or probe_force_active or deferring:
                # Large error = urgent demand, bypass hold.  A probe force also
                # bypasses: the dwell hold is anti-chatter for PI control, but a
                # probe is a deliberate observation action on its own state-
                # machine schedule.  Without this, the probe (which fires when
                # the room is STABLE, so abs_error is small and the urgent
                # bypass does not apply) would be silently held, the HP would
                # never reach idle, and the probe would observe a non-idle HP —
                # corrupting the identified τ_hp.  See ``probe_force_active``.
                can_change = True
            if can_change:
                self._hp_setpoint = new_setpoint
                sp_change_committed = True
            else:
                sp_change_held = True

        if data_complete:
            # Observation metadata for batch diagnostics.
            obs_integral_change = abs(self._pi_integral - self._prev_integral_for_obs)
            obs_output_change = obs_integral_change * self._pi_ki
            obs_integral_settled = (
                obs_output_change < 0.045
                and abs(self._room_temp_rate) < SETTLED_LIVE_RATE_CEILING
            )
            obs_seconds_since_sp = (
                now_mono - self._last_setpoint_change_time
                if self._last_setpoint_change_time is not None else 0.0
            )
            obs_supplemental_active = (
                self._supplemental.tracking_mode or self._supplemental.assist_active
            )

            # desired_c here is the post-supervisor local (effective reference
            # the PI tracked this tick). Store the occupant-stated setpoint in
            # ``desired_c`` (user frame) and the post-supervisor reference in
            # ``effective_desired_c`` (controller frame). See Observation
            # docstring for the rationale.
            obs = Observation(
                timestamp=now_mono,
                wall_time=time.time(),
                hp_setpoint=float(self._hp_setpoint),  # Convention A: NEW value
                current_c=current_c,
                desired_c=self._desired_temp if self._desired_temp is not None else current_c,
                effective_desired_c=desired_c,
                outdoor_temp_c=self._inputs.outdoor_temp,
                room_rate=self._room_temp_rate,
                raw_readings=self._inputs.build_raw_readings(),
                clamped=obs_clamped,
                clamped_reason=obs_clamped_reason,
                supplemental_active=obs_supplemental_active,
                # Use the cal_midpoint-based hp_estimated_active (which is
                # hysteretic and auto-adapts as the boundary estimator
                # tightens the calibration band) rather than the more
                # conservative ``hp_definitely_on`` (requires delta < cal_min
                # = −2°C default). The cal_min-based check flagged ~13.5% of
                # otherwise-good observations as uncertain in normal
                # cycling regimes (delta within the ±2°C band around sp),
                # which corrupts grey-box structural identification (mass
                # ratio + τ_slow rail). hp_observation_usable (line above)
                # remains the stricter WLS gate.
                hp_contribution_uncertain=not hp_estimated_active,
                during_perturbation=self._auto_perturb.state in (
                    PerturbState.STEP_ACTIVE, PerturbState.RESTORE,
                ),
            )
            # RLS observation buffer: only when we have a valid feature vector
            # (ff_enabled + outdoor temp available) and HP is clearly contributing.
            # When the upstream gate rejects, classify the cause for observability
            # — overrides take precedence over physical state, then clamp reasons,
            # then the calibration-band catch-all.
            wls_result: BufferAddResult | None = None
            upstream_rej: str | None = None
            if self._learning_block is not None:
                upstream_rej = self._learning_block
            elif x is None:
                upstream_rej = "ff_disabled"
            elif self._overtemp_regime:
                upstream_rej = "overtemp_regime"
            elif probe_result.force_min_setpoint:
                upstream_rej = "regime_probe_active"
            elif obs_clamped:
                upstream_rej = obs_clamped_reason
            elif not hp_observation_usable:
                upstream_rej = "hp_uncertain"
            elif not (abs(self._room_temp_rate) < self._wls_admission_rate_threshold):
                # Upstream buffer admission gate on |room_rate|. Pre-B: hardcoded
                # 0.02 (equilibrium-only) — matched the WLS fit-time filter, so
                # transient observations were rejected upstream to save buffer
                # capacity for diurnal-cycle variance reduction.
                # Workstream B context: with room_rate as a regressor (B1.5),
                # transients ARE the signal β_storage needs to identify. This
                # gate must be relaxed (or removed) for B's storage term to do
                # what it was designed for. Threshold now single-sourced from
                # ``self._wls_admission_rate_threshold`` (= WLS_FIT_RATE_CEILING,
                # currently 0.10 post-B); #159 moves that one constant.
                upstream_rej = "non_equilibrium"
            else:
                wls_result = self._record(
                    obs, "heat" if is_heating else "cool",
                    lambda: self._observation_buffer_heat if is_heating
                    else self._observation_buffer_cool,
                )
            # Grey-box buffer gets ALL observations (including HP-off) when
            # data is complete — greybox learns from room_rate + outdoor temp
            # independently of FF.
            gb_result = (
                self._record_greybox(obs) if self._learning_block is None
                else _not_recorded(self._learning_block)
            )
            # Capture per-tick observation context for the typed tick output.
            # `admitted` reflects ACTUAL buffer admission, not "add() was
            # called" — a candidate that loses on leverage to a full buffer
            # is recorded as admitted=False with rejection_reason.
            if wls_result is not None:
                wls_admitted = wls_result.admitted
                wls_score = wls_result.candidate_score
                wls_evicted = wls_result.evicted_timestamp
                wls_min_inc = wls_result.min_incumbent_score
                wls_rej = wls_result.rejection_reason
            else:
                wls_admitted = False
                wls_score = None
                wls_evicted = None
                wls_min_inc = None
                wls_rej = upstream_rej
            self._last_observation_context = ObservationContext(
                admitted=wls_admitted,
                clamped=obs_clamped,
                clamped_reason=obs_clamped_reason or "",
                score=wls_score,
                mode="heat" if is_heating else "cool",
                raw_readings=dict(obs.raw_readings),
                feature_vector=tuple(x) if x is not None else (),
                evicted_timestamp=wls_evicted,
                min_incumbent_score=wls_min_inc,
                rejection_reason=wls_rej,
                gb_admitted=gb_result.admitted,
                gb_score=gb_result.candidate_score,
                gb_evicted_timestamp=gb_result.evicted_timestamp,
                gb_min_incumbent_score=gb_result.min_incumbent_score,
                gb_rejection_reason=gb_result.rejection_reason,
            )

        # CUSUM anomaly detection — requires valid feature vector (x).
        # Now reads ``self._hp_setpoint`` AFTER the tick's decision, so
        # the residual is "current action minus current prediction"
        # rather than the prior 1-tick-lagged version.
        if (x is not None and not obs_clamped and not self._room_silent
                and self._learning_block is None):
            cusum_residual = (float(self._hp_setpoint) - desired_c) - rls.predict(x)
            self._update_cusum(
                cusum_residual, now_mono, is_heating, is_cooling,
                current_c=current_c, desired_c=desired_c,
            )

        # ── IR send + logging + downstream updates ──
        #
        # All path branches below MUST preserve the original return value
        # semantics: True when an IR command needs to be sent (committed
        # change + non-tracking mode), False otherwise.
        if sp_change_committed:
            _LOGGER.info(
                "%sPI: error=%.1f smith=%.2f P=%.1f I=%.1f D=%.1f FF=%.1f raw=%.1f setpoint %s -> %s",
                self._log_prefix, error, smith_correction, p_term, i_term, d_term, self._ff_offset,
                clamped_setpoint, old_hp_setpoint, new_setpoint,
            )
            # Commit bookkeeping — ALL of it is suppressed for a probe force.
            # A probe force actuates the hardware (the single write above +
            # this True return + IR send + the greybox observation below) but
            # is INVISIBLE to every control/learning bookkeeping consumer,
            # because it is an artificial excitation, not a demand-driven
            # change:
            #   • dwell timer — not reset, so the probe's own restore (and the
            #     next genuine change) are not throttled by the probe's entry.
            #   • metrics counter — a probe force is not a control setpoint
            #     change for chatter accounting.
            #   • boundary Layer 2 (record_setpoint_change) — the probe has its
            #     own intake (record_probe_evidence at COOLDOWN); feeding the
            #     forced transient here would double-count.
            #   • plant_id τ observation — probe-as-excitation for identification
            #     is the parked #138 dual-control question.
            # This mirrors the pre-restructure model, where a probe force never
            # committed and so touched none of these — but now the actuation is
            # correct (the tick returns True) instead of silently dropped.
            # Overtemp is deliberately NOT covered (probe_force_active excludes
            # it): it is a genuine physical-state response and keeps its hooks.
            if not probe_force_active:
                self._last_setpoint_change_time = now_mono
                self._metrics.record_setpoint_change()
                if self._learning_block is None:
                    self._boundary_estimator.record_setpoint_change(
                        mono_time=now_mono,
                        old_setpoint=int(old_hp_setpoint),
                        new_setpoint=new_setpoint,
                        current_c=current_c,
                        room_rate=self._room_temp_rate,
                    )
                # Start τ observation on significant setpoint changes
                if (self._pi_plant_id_enabled
                        and self._inputs.outdoor_temp is not None
                        and not self._any_model_input_unavailable()
                        and not self._room_silent
                        and self._learning_block is None):
                    self._plant_id.start_observation(now_mono, current_c, desired_c, float(change), self._ff_offset)
            return True

        if sp_change_held:
            _LOGGER.debug(
                "%sPI: setpoint %s -> %s held (%.0fs since last change, need %.0fs)",
                self._log_prefix, old_hp_setpoint, new_setpoint, time_since_last,
                self._SETPOINT_HOLD_SECONDS,
            )
        else:
            _LOGGER.debug(
                "%sPI: error=%.1f raw=%.1f setpoint=%s (held)",
                self._log_prefix, error, clamped_setpoint, self._hp_setpoint,
            )

        return False
