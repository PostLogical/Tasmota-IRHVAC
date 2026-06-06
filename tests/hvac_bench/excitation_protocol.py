"""Multi-phase active excitation protocol for 2R2C parameter identification.

Composes the lit-canonical residential thermal-ID excitation campaign as a
single tick-indexed setpoint signal + forced-HP-off mask, ready to feed
into ``run_open_loop_probe``. The campaign is designed to break the
passive-operational identifiability rails that lit (Reynders 2014,
Brastein 2020, Hollick 2020, Vallianos 2023) confirms exist for 2R2C
structural parameters identified from typical thermostat data.

Five active phases (sized for 24 days at 3-min cadence), optionally
followed by a long passive-operation phase to test whether subsequent
natural data reinforces or dilutes the active-excitation signal:

  1. Sharp τ_hp steps — square wave alternating sp_high/sp_low at a fast
     period. Identifies τ_hp from the initial transient after each
     setpoint flip (Bacher-Madsen 2011 PRBS rationale, adapted to the
     mini-split HP-min-cycle constraint by using long enough dwell that
     the HP fully commits to on/off each half-period).
  2. Short-period PRBS — Söderström-Stoica binary sequence at T=20 min,
     n=6 (sequence length 63), 2 periods (~42 h). Identifies the fast
     modes: k_c, fast k_w air-coupling. Annex 58 ST3 §4.5 recipe.
  3. Long-period PRBS — T=20 h, n=4 (sequence length 15), 1 period
     (~12.5 d). Identifies slow modes: ua_c (envelope), mass_ratio.
     Annex 58 ST3 §4.5 dual-PRBS recipe.
  4. Forced free-float — HP held off for 7 d. Identifies ua_c from
     the slow envelope decay, alpha_c cleanly (no HP confound, Reynders
     2014 mid-season finding), confirms k_w and mass_ratio from the
     bimodal relaxation shape.
  5. Replicate Phase 2 — drift / replicability check.

  6. (Optional) Passive constant-sp operation — runs for an arbitrary
     duration after the active campaign. Used to A/B test whether
     subsequent natural data improves or degrades the active-only fit.

References:
- Annex 58 ST3b Final Report (Madsen et al. 2016, IEA EBC):
  iea-ebc.org/Data/publications/EBC_Annex_58_Final_Report_ST3b.pdf
- Annex 71 ST2 (Roels et al., IEA EBC):
  iea-ebc.org/Data/publications/EBC_Annex71-ST2-Building_behaviour_identification.pdf
- Söderström & Stoica, *System Identification* (1989) §5.6 — PRBS
  min_hold ≈ τ/4 rule of thumb.
- Goodwin & Payne, *Dynamic System Identification* (1977) — optimal-input
  asymptotic for sum-of-harmonics; cited by Annex 58 ST3.
"""

from __future__ import annotations

import bisect
from dataclasses import dataclass
from typing import Callable

from tests.hvac_bench.full_stack_runner import TICK_MINUTES_DEFAULT
from tests.hvac_bench.open_loop_runner import Excitation, make_prbs_excitation


# ── Configuration ─────────────────────────────────────────────────────────


@dataclass
class ProtocolConfig:
    """Knobs for the multi-phase excitation campaign.

    Defaults size the active campaign to ~24 days at 3-min cadence
    (Annex 58 ST3 short+long PRBS + Annex 71 ST2 free-float + replicate),
    plus an optional 66-day passive tail so a single 90-day run covers
    both regimes.
    """

    # Setpoint extremes for the binary active excitation. sp_high should
    # be above any plausible room temp so the HP runs flat-out; sp_low
    # below so the HP naturally idles (and during forced-off the sp
    # doesn't matter — the runner passes ``mode="off"`` to the model).
    sp_high_c: float = 30.0
    sp_low_c: float = 14.0
    sp_passive_c: float = 22.0

    # Phase 1 — sharp τ_hp steps
    phase1_n_days: float = 1.0
    phase1_period_minutes: float = 60.0  # full period (sp_high + sp_low halves)

    # Phase 2 — short PRBS
    phase2_n_days: float = 1.75
    phase2_min_hold_minutes: float = 20.0
    phase2_seed: int = 1001

    # Phase 3 — long PRBS
    phase3_n_days: float = 12.5
    phase3_min_hold_minutes: float = 1200.0  # 20 hr
    phase3_seed: int = 1002

    # Phase 4 — forced free-float
    phase4_n_days: float = 7.0

    # Phase 5 — replicate short PRBS, different seed
    phase5_n_days: float = 1.75
    phase5_min_hold_minutes: float = 20.0
    phase5_seed: int = 1003

    # Phase 6 — passive constant sp. Set to 0 to skip.
    phase6_n_days: float = 66.0

    tick_minutes: float = TICK_MINUTES_DEFAULT


@dataclass
class PhaseSpan:
    """One phase of the composite protocol.

    ``start_tick`` is set during ``build_protocol``; the factory is
    pre-built so that subsequent ``excite(tick)`` lookups don't pay any
    construction cost.
    """

    name: str
    n_ticks: int
    excitation: Excitation
    forces_hp_off: bool = False
    start_tick: int = 0


# ── Phase factories ───────────────────────────────────────────────────────


def _square_wave(sp_high: float, sp_low: float, half_period_ticks: int) -> Excitation:
    def excite(tick: int) -> float:
        phase = (tick // half_period_ticks) % 2
        return sp_high if phase == 0 else sp_low
    return excite


def _constant(value: float) -> Excitation:
    def excite(tick: int) -> float:
        return value
    return excite


def _prbs_binary(sp_high: float, sp_low: float, min_hold_minutes: float,
                 seed: int, tick_minutes: float) -> Excitation:
    """Binary PRBS between sp_high and sp_low."""
    center = (sp_high + sp_low) / 2.0
    amplitude = (sp_high - sp_low) / 2.0
    return make_prbs_excitation(
        center_c=center,
        amplitude_c=amplitude,
        min_hold_minutes=min_hold_minutes,
        seed=seed,
        tick_minutes=tick_minutes,
    )


# ── Composer ──────────────────────────────────────────────────────────────


def build_protocol(config: ProtocolConfig) -> tuple[
    Excitation, Callable[[int], bool], list[PhaseSpan]
]:
    """Compose the multi-phase protocol.

    Returns ``(excite, is_hp_off_fn, phases)``:

    - ``excite(tick)`` is the composite setpoint signal across all
      configured phases. Each phase's internal excitation is called with
      a tick offset local to that phase (matters for the PRBS path,
      which requires monotonic tick indexing).
    - ``is_hp_off_fn(tick)`` returns True during phases marked
      ``forces_hp_off=True`` (Phase 4).
    - ``phases`` is the ordered list of ``PhaseSpan`` with
      ``start_tick`` populated. Phases with ``n_ticks=0`` (e.g. when
      ``phase6_n_days=0``) are still included in the list with zero span,
      so callers can use ``phases[i].name`` to identify boundaries.
    """
    tick_min = config.tick_minutes

    def d_to_ticks(days: float) -> int:
        return int(round(days * 24 * 60 / tick_min))

    phase1_half = max(1, int(round(config.phase1_period_minutes / 2 / tick_min)))

    specs = [
        PhaseSpan(
            name="phase1_sharp_steps",
            n_ticks=d_to_ticks(config.phase1_n_days),
            excitation=_square_wave(config.sp_high_c, config.sp_low_c, phase1_half),
        ),
        PhaseSpan(
            name="phase2_short_prbs",
            n_ticks=d_to_ticks(config.phase2_n_days),
            excitation=_prbs_binary(
                config.sp_high_c, config.sp_low_c,
                config.phase2_min_hold_minutes, config.phase2_seed, tick_min,
            ),
        ),
        PhaseSpan(
            name="phase3_long_prbs",
            n_ticks=d_to_ticks(config.phase3_n_days),
            excitation=_prbs_binary(
                config.sp_high_c, config.sp_low_c,
                config.phase3_min_hold_minutes, config.phase3_seed, tick_min,
            ),
        ),
        PhaseSpan(
            name="phase4_free_float",
            n_ticks=d_to_ticks(config.phase4_n_days),
            # During forced-off the runner passes ``mode="off"`` to the
            # model; the sp here is just what the commanded-setpoint
            # trajectory reports (sp_low for interpretability).
            excitation=_constant(config.sp_low_c),
            forces_hp_off=True,
        ),
        PhaseSpan(
            name="phase5_replicate",
            n_ticks=d_to_ticks(config.phase5_n_days),
            excitation=_prbs_binary(
                config.sp_high_c, config.sp_low_c,
                config.phase5_min_hold_minutes, config.phase5_seed, tick_min,
            ),
        ),
        PhaseSpan(
            name="phase6_passive",
            n_ticks=d_to_ticks(config.phase6_n_days),
            excitation=_constant(config.sp_passive_c),
        ),
    ]

    start = 0
    for spec in specs:
        spec.start_tick = start
        start += spec.n_ticks

    # bisect.bisect_right on phase start_ticks gives the phase containing
    # ``tick``. The +1 keeps the list aligned with phase indices.
    starts = [spec.start_tick for spec in specs]

    def _locate(tick: int) -> int:
        idx = bisect.bisect_right(starts, tick) - 1
        return max(0, min(idx, len(specs) - 1))

    def excite(tick: int) -> float:
        i = _locate(tick)
        return specs[i].excitation(tick - specs[i].start_tick)

    def is_hp_off_fn(tick: int) -> bool:
        i = _locate(tick)
        return specs[i].forces_hp_off

    return excite, is_hp_off_fn, specs


def active_campaign_end_tick(phases: list[PhaseSpan]) -> int:
    """Tick index where the active campaign ends (start of phase6 if
    present, else end of last phase). Used by the dual-fit test to slice
    observations into ``active-only`` and ``active + passive`` windows.
    """
    for spec in phases:
        if spec.name == "phase6_passive":
            return spec.start_tick
    return phases[-1].start_tick + phases[-1].n_ticks
