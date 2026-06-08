"""Probe ANALYZE multi-signal analysis (Probe A, future_work #138).

At probe time the HP is forced to a known setpoint (full off or a
reduced offset for safety-constrained probes) for a short window.  This
module computes the **independent signals** that drive Probe A's action
routing and buffer-hygiene tagging.

Per the design plan (``modular-cuddling-duckling.md`` Phase 2, REVISED
2026-06-07 second-pass) and [[project-138-phase2-decisions]]:

- **Multiplicative** = HP is responsible for the overtemp.  FF mis-id →
  controller commanded too-high setpoint → HP overdrove → room
  overshot.  Detected via ``hp_excess = actual_hp_contribution −
  model_hp_contribution``.
- **Additive** = something OTHER than HP is heating the room.  Source
  can be modeled (solar via α_c, adjacent zone via heat-source input)
  or unmodeled (cooking, fireplace, party).  Detected via
  ``room_temp_net_change`` (room ended higher than it started despite
  HP-off) AND/OR ``non_hp_excess`` (rate at probe exceeds the model's
  prediction even with HP contribution accounted for).
- **They can co-occur** — both, either, or neither true on any given
  probe.  The classifier does NOT force a single verdict; it surfaces
  the signals independently so the routing layer can decide action and
  buffer-tagging.

Two independent predictors feed the ``non_hp_excess`` signal as a
triangulation:

- **Greybox 2R2C** — physics-grounded fit with Tikhonov priors
  (params: ``c0, ua_c, k_c, alpha_c, ...``).
- **WLS room-rate** — linear regression of finite-diff ``room_rate``
  with explicit ``hp_offset`` feature, no priors.  Fit by
  :func:`weighted_least_squares_rate`; reads from the **greybox
  buffer** (HP-off observations live there; WLS setpoint-target buffer
  rejects them).

When the two predictors agree we use their inverse-variance-weighted
consensus.  When they disagree by more than their joint sampling
spread, the ``non_hp_excess`` signal is suppressed (we don't trust
either standalone) but ``hp_excess`` and ``room_temp_net_change`` are
still computed from direct measurement and remain valid.

Predictors evaluate at the **actual hp_offset during the probe**, not
forced to zero — supports reduced-setpoint probes for safety-
constrained cases (cold day + close to comfort floor, where full HP-off
would crash the room).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from .batch_learning import BatchResult
from .greybox_observer import _BOUNDS_BY_NAME, GreyboxResult
from .model_input_manager import tod_features


# ── Tunable thresholds ────────────────────────────────────────────────────
#
# All thresholds below are initial values from the design notes; they
# are expected to be bench-tuned on real-Fujitsu CSVs and the #135
# Mode-1 1.5× over-seed scenario before production rollout.

# Per-predictor σ above which the predictor's contribution is rejected
# from the consensus.  Initial: 2× the measurement noise floor (~0.005
# °C/min from room_rate sensor noise).  If a predictor's uncertainty
# exceeds the noise floor by 2×, FF is the limiting factor and that
# predictor doesn't add information beyond the measurement.
DEFAULT_MAX_PREDICTOR_STD: float = 0.010  # °C/min

# Minimum |hp_excess| to call HP overdrive significant.  Below this,
# the difference between actual and model HP contribution is in the
# noise.  Initial: ~1× rate measurement noise floor.
DEFAULT_HP_EXCESS_THRESHOLD: float = 0.005  # °C/min

# Minimum |non_hp_excess| to call a non-HP source significant.  Below
# this, observed rate matches predicted within noise → no exogenous
# heat source signal.  Same scale as HP excess.
DEFAULT_NON_HP_EXCESS_THRESHOLD: float = 0.005  # °C/min

# Bootstrap guard: minimum HP-off observations the WLS rate fit must
# have seen before its predictions are trusted (the explicit hp_offset
# feature needs HP-off data to be identifiable).  Initial: design
# doc's "say N ≥ 10".
DEFAULT_MIN_HP_OFF_OBSERVATIONS: int = 10

# Rail tolerance: a greybox parameter within this fraction of its
# bound span is considered railed (Reynders 2014 non-identifiability
# signal).  Mirrors the value used in
# ``greybox_observer.promote_posterior``.
_RAIL_FRACTION: float = 0.01


# ── Result shapes ─────────────────────────────────────────────────────────


@dataclass(frozen=True, slots=True)
class IdleRatePrediction:
    """One predictor's room-rate estimate + standard error at a given
    operating point (T_out, T_a, solar, hp_offset_during_probe).

    Both fields are in the units of the rate target (°C/min).  Returned
    by :func:`predict_idle_rate_greybox` and :func:`predict_idle_rate_wls`;
    consumed by :func:`analyze_probe` to form the inverse-variance
    consensus for the ``non_hp_excess`` signal.
    """

    value: float
    std_err: float


@dataclass(frozen=True, slots=True)
class ProbeAnalysis:
    """Multi-signal probe analysis result.

    Replaces the single-verdict ``ClassificationResult`` shape (dropped
    2026-06-07 second-pass — see [[project-138-phase2-decisions]]).
    Each signal is computed independently; the routing layer reads
    them and decides action (latch, resume normal, abort) and
    buffer-tagging.

    The two PRIMARY signals are ``hp_excess`` (multiplicative — HP
    overdriving vs model expectation) and ``room_temp_net_change``
    (additive — room ended higher than it started despite HP being
    forced off/reduced).  These can co-occur, indicating both faults
    simultaneously, and are computed from direct measurement
    independent of any predictor.

    The SECONDARY signal ``non_hp_excess`` distinguishes the
    *source* of an additive event for buffer-hygiene tagging:
    in-model (residual matches consensus → solar or another input the
    model accounts for) vs out-of-model (residual exceeds consensus →
    unmodeled disturbance).  Depends on the two predictors agreeing;
    suppressed (None) when they disagree.

    ``notes`` records diagnostic slugs explaining any signal that
    couldn't be computed: see the class docstring fields.
    """

    # ── Raw measurements ────────────────────────────────────────
    baseline_rate: float
    """Room rate (°C/min) measured during the BASELINE phase (HP on at
    normal control output, immediately before the probe begins)."""

    probe_rate: float
    """Room rate (°C/min) measured during the PROBE phase (HP forced
    to ``hp_offset_during_probe``, which may be full-off or a reduced
    setpoint per the safety check)."""

    room_temp_start: float
    """Room temp (°C) at probe start."""

    room_temp_end: float
    """Room temp (°C) at probe end."""

    hp_offset_at_baseline: float
    """``hp_setpoint − current_c`` at baseline (signed; positive in
    heating mode when controller was driving HP harder)."""

    hp_offset_during_probe: float
    """``hp_setpoint − current_c`` during the probe.  Zero for
    full-HP-off probes; nonzero for safety-constrained reduced probes."""

    # ── Derived signals ────────────────────────────────────────
    hp_contribution: float
    """``baseline_rate − probe_rate``.  How much rate HP was adding at
    baseline (above what HP was adding during probe).  Direct
    measurement, no model needed."""

    hp_excess: float
    """``hp_contribution − k_c_model · Δhp_offset``.  Difference
    between actual HP contribution and what the model expected at the
    baseline-vs-probe hp_offset change.  Positive → HP was overdriving
    vs model (multiplicative fault).  Caveat: assumes ``k_c_model`` is
    approximately correct; if k_c itself is mis-fit (the thing this
    signal might detect), interpretation is degraded — see
    [[project-138-phase2-decisions]] "Assumptions to test"."""

    non_hp_excess: float | None
    """``probe_rate − consensus_prediction``.  Heat the model can't
    account for after subtracting HP contribution at the probe's
    operating point.  None when the predictor consensus couldn't be
    formed (predictors missing, σ too large, or disagreement)."""

    room_temp_net_change: float
    """``room_temp_end − room_temp_start``.  Sign-based primary signal
    for "did the situation get worse during HP-off."  Positive in
    heating mode with HP-off + room rising = additive source acting,
    HP not responsible."""

    # ── Predictor diagnostics ────────────────────────────────────
    greybox_prediction: IdleRatePrediction | None
    wls_prediction: IdleRatePrediction | None
    consensus_prediction: float | None
    consensus_std_err: float | None
    predictors_disagree: bool

    # ── Boolean significance flags ────────────────────────────────
    hp_excess_significant: bool
    """True iff ``|hp_excess| > hp_excess_threshold``.  Multiplicative
    fault detection at default threshold."""

    non_hp_excess_significant: bool
    """True iff a consensus was formed AND ``|non_hp_excess| >
    non_hp_excess_threshold``.  Used for buffer-hygiene tagging
    (unmodeled source).  Note: room_temp_net_change is the PRIMARY
    additive signal; non_hp_excess only distinguishes modeled vs
    unmodeled cause."""

    # ── Diagnostic notes ────────────────────────────────────────
    notes: tuple[str, ...] = field(default_factory=tuple)
    """Diagnostic slugs explaining why optional signals were not
    computed.  Values: ``"no_predictors"`` (both None — cold start, rail,
    bootstrap-short on both), ``"no_greybox"`` / ``"no_wls"`` (one
    missing), ``"predictor_std_too_large"`` (predictor σ above noise
    floor), ``"predictors_disagree"`` (joint-spread gate tripped —
    Risk #3 JOINT case)."""


# ── Predictor evaluation ──────────────────────────────────────────────────


def predict_idle_rate_greybox(
    result: GreyboxResult | None,
    t_out: float,
    t_a: float,
    solar: float,
    hp_offset_during_probe: float = 0.0,
) -> IdleRatePrediction | None:
    """Evaluate the greybox energy balance at probe-time conditions.

    Formula (2R2C / 1R1C identical at the c0/ua_c/k_c/α_c level):

        rate = c0 + ua_c·(T_out − T_a) + k_c·hp_offset_during_probe + α_c·solar

    ``hp_offset_during_probe`` defaults to 0 (full HP-off probe).  Set
    to the actual reduced offset for safety-constrained probes.

    Returns None when:
    - No greybox result is available yet (cold start).
    - Any of {``c0``, ``ua_c``, ``alpha_c``} is within ``_RAIL_FRACTION``
      of its bound span (Reynders 2014 non-identifiability).
    - When ``hp_offset_during_probe != 0``: ``k_c`` also subject to
      rail check (its term contributes to the prediction).
    - Any required parameter is missing its standard error.

    Variance via diagonal-only delta method:
        Var ≈ σ_c0² + (T_out−T_a)²·σ_ua_c²
              + hp_offset_during_probe²·σ_k_c²    (when offset != 0)
              + solar²·σ_alpha_c²

    Off-diagonal covariance ignored (greybox does not surface the full
    Jacobian).  Diagonal-only is pessimistic when correlations are 0 —
    safer toward DEFER than overconfident, per design Q7.
    """
    if result is None:
        return None

    std = result.param_std_err or {}
    params_to_check = ["c0", "ua_c", "alpha_c"]
    if abs(hp_offset_during_probe) > 1e-9:
        params_to_check.append("k_c")

    for name in params_to_check:
        value = getattr(result, name, None)
        if value is None or not math.isfinite(value):
            return None
        lo, hi = _BOUNDS_BY_NAME[name]
        rail_tol = max((hi - lo) * _RAIL_FRACTION, 1e-9)
        if value <= lo + rail_tol or value >= hi - rail_tol:
            return None
        sigma = std.get(name)
        if sigma is None or not math.isfinite(sigma) or sigma <= 0:
            return None

    od = t_out - t_a
    value = (
        result.c0
        + result.ua_c * od
        + result.k_c * hp_offset_during_probe
        + result.alpha_c * solar
    )
    var = (
        std["c0"] ** 2
        + (od ** 2) * std["ua_c"] ** 2
        + (solar ** 2) * std["alpha_c"] ** 2
    )
    if abs(hp_offset_during_probe) > 1e-9:
        var += (hp_offset_during_probe ** 2) * std["k_c"] ** 2
    return IdleRatePrediction(value=value, std_err=math.sqrt(max(0.0, var)))


def predict_idle_rate_wls(
    result: BatchResult | None,
    feature_order: list[str],
    t_out: float,
    t_a: float,
    raw_readings: dict[str, float],
    model_inputs: list[dict] | None,
    wall_time: float,
    hp_offset_during_probe: float = 0.0,
    min_hp_off_observations: int = DEFAULT_MIN_HP_OFF_OBSERVATIONS,
) -> IdleRatePrediction | None:
    """Evaluate ``β_rate · feature_vector`` at probe-time conditions.

    ``feature_order`` MUST match the layout used at fit time
    (``[intercept, outdoor_delta, hp_offset, *model_input_names,
    sin_hour, cos_hour]``).  ``hp_offset_during_probe`` is plugged
    directly into the hp_offset feature slot — supports reduced-setpoint
    probes (nonzero value) as well as full HP-off (default 0).

    Returns None when:
    - No rate fit available yet (``result.beta_rate`` empty).
    - HP-off observation count below the bootstrap minimum (rate
      regression hasn't seen enough HP-off data for β_hp_offset to be
      reliably identified).
    - Any required model input reading is missing from ``raw_readings``.
    - Any standard-error entry is non-finite or zero.

    Variance via diagonal-only delta method (same caveats as the
    greybox predictor).
    """
    if result is None:
        return None
    if not result.beta_rate or not result.beta_rate_std_err:
        return None
    if result.n_rate_hp_off < min_hp_off_observations:
        return None

    n_features = len(feature_order)
    if (
        len(result.beta_rate) != n_features
        or len(result.beta_rate_std_err) != n_features
    ):
        return None

    try:
        intercept_idx = feature_order.index("intercept")
        od_idx = feature_order.index("outdoor_delta")
        hp_idx = feature_order.index("hp_offset")
    except ValueError:
        return None

    x = [0.0] * n_features
    x[intercept_idx] = 1.0
    x[od_idx] = t_out - t_a
    x[hp_idx] = hp_offset_during_probe

    m_inputs = model_inputs or []
    for m_input in m_inputs:
        name = m_input.get("name", m_input.get("entity_id", ""))
        entity_id = m_input.get("entity_id", "")
        if not entity_id or entity_id not in raw_readings:
            return None
        try:
            idx = feature_order.index(name)
        except ValueError:
            return None
        val = raw_readings[entity_id]
        if m_input.get("delta_from_room"):
            val = val - t_a
        x[idx] = val

    if "sin_hour" in feature_order:
        sin_h, cos_h = tod_features(wall_time)
        x[feature_order.index("sin_hour")] = sin_h
        if "cos_hour" in feature_order:
            x[feature_order.index("cos_hour")] = cos_h

    for se in result.beta_rate_std_err:
        if not math.isfinite(se) or se < 0:
            return None

    value = sum(result.beta_rate[i] * x[i] for i in range(n_features))
    var = sum(
        (x[i] ** 2) * (result.beta_rate_std_err[i] ** 2)
        for i in range(n_features)
    )
    return IdleRatePrediction(value=value, std_err=math.sqrt(max(0.0, var)))


# ── Consensus formation (separated for testability) ───────────────────────


def _form_consensus(
    greybox: IdleRatePrediction,
    wls: IdleRatePrediction,
) -> tuple[float, float]:
    """Inverse-variance-weighted consensus of two independent predictors.

    Guards against std_err=0 in either or both predictors (edge case
    when a predictor reports zero uncertainty — physically unrealistic
    but pin the defensive path):

    - Both σ=0 → arithmetic mean, consensus σ=0.
    - One σ=0 → take that predictor as truth.
    - Both σ>0 → standard inverse-variance fusion.
    """
    if greybox.std_err <= 0 and wls.std_err <= 0:
        return 0.5 * (greybox.value + wls.value), 0.0
    if greybox.std_err <= 0:
        return greybox.value, 0.0
    if wls.std_err <= 0:
        return wls.value, 0.0
    wg = 1.0 / (greybox.std_err ** 2)
    ww = 1.0 / (wls.std_err ** 2)
    consensus = (greybox.value * wg + wls.value * ww) / (wg + ww)
    consensus_std = math.sqrt(1.0 / (wg + ww))
    return consensus, consensus_std


# ── Multi-signal probe analysis ───────────────────────────────────────────


def analyze_probe(
    baseline_rate: float,
    probe_rate: float,
    room_temp_start: float,
    room_temp_end: float,
    hp_offset_at_baseline: float,
    hp_offset_during_probe: float,
    k_c_model: float,
    greybox: IdleRatePrediction | None,
    wls: IdleRatePrediction | None,
    max_predictor_std: float = DEFAULT_MAX_PREDICTOR_STD,
    hp_excess_threshold: float = DEFAULT_HP_EXCESS_THRESHOLD,
    non_hp_excess_threshold: float = DEFAULT_NON_HP_EXCESS_THRESHOLD,
) -> ProbeAnalysis:
    """Compute the multi-signal probe analysis.

    Each signal is computed independently; the result surfaces all of
    them so the routing layer can decide action (latch HP off, resume
    normal, abort) and buffer-hygiene tagging based on which signals
    are significant.  See class docstring on :class:`ProbeAnalysis`
    for what each signal represents.

    The PRIMARY signals (``hp_excess``, ``room_temp_net_change``) are
    always computed from direct measurement.  The SECONDARY signal
    (``non_hp_excess``) requires a valid predictor consensus; if the
    predictors disagree or are unavailable, ``non_hp_excess`` is None
    and ``notes`` records the reason.

    ``k_c_model`` is the current FF model's HP gain coefficient — used
    to compute the model's expected HP contribution change between
    baseline and probe phases.  If ``k_c_model`` itself is mis-fit
    (which a positive ``hp_excess`` may be detecting), the
    interpretation is degraded but the signal direction is preserved.
    """
    # ── Direct-measurement signals (always computed) ──
    hp_contribution = baseline_rate - probe_rate
    delta_hp_offset = hp_offset_at_baseline - hp_offset_during_probe
    model_hp_contribution_change = k_c_model * delta_hp_offset
    hp_excess = hp_contribution - model_hp_contribution_change
    room_temp_net_change = room_temp_end - room_temp_start

    # ── Predictor-based signals ──
    notes_list: list[str] = []
    consensus_prediction: float | None = None
    consensus_std_err: float | None = None
    non_hp_excess: float | None = None
    predictors_disagree = False

    if greybox is None and wls is None:
        notes_list.append("no_predictors")
    elif greybox is None:
        notes_list.append("no_greybox")
    elif wls is None:
        notes_list.append("no_wls")
    elif greybox.std_err > max_predictor_std or wls.std_err > max_predictor_std:
        notes_list.append("predictor_std_too_large")
    else:
        disagreement = abs(greybox.value - wls.value)
        joint_spread = 2.0 * math.sqrt(
            greybox.std_err ** 2 + wls.std_err ** 2
        )
        if disagreement > joint_spread:
            predictors_disagree = True
            notes_list.append("predictors_disagree")
        else:
            consensus_prediction, consensus_std_err = _form_consensus(
                greybox, wls,
            )
            non_hp_excess = probe_rate - consensus_prediction

    # ── Significance flags ──
    hp_excess_significant = abs(hp_excess) > hp_excess_threshold
    non_hp_excess_significant = (
        non_hp_excess is not None
        and not predictors_disagree
        and abs(non_hp_excess) > non_hp_excess_threshold
    )

    return ProbeAnalysis(
        baseline_rate=baseline_rate,
        probe_rate=probe_rate,
        room_temp_start=room_temp_start,
        room_temp_end=room_temp_end,
        hp_offset_at_baseline=hp_offset_at_baseline,
        hp_offset_during_probe=hp_offset_during_probe,
        hp_contribution=hp_contribution,
        hp_excess=hp_excess,
        non_hp_excess=non_hp_excess,
        room_temp_net_change=room_temp_net_change,
        greybox_prediction=greybox,
        wls_prediction=wls,
        consensus_prediction=consensus_prediction,
        consensus_std_err=consensus_std_err,
        predictors_disagree=predictors_disagree,
        hp_excess_significant=hp_excess_significant,
        non_hp_excess_significant=non_hp_excess_significant,
        notes=tuple(notes_list),
    )
