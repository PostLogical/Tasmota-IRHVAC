"""Parameterized house archetypes for benchmark scenarios.

Each profile captures the thermal characteristics that matter for control:
time constant, HP effectiveness, and solar sensitivity. These are meant
to be representative, not exact — the goal is testing across a range of
building types, not modeling a specific house.
"""

from dataclasses import dataclass

# 2026-06-03 Stage 1e refactor: the bench used to define its own HPCapacityCurve
# dataclass (single-design/rated/mild/cutoff parameterization, linear ramps
# between). That implementation has been superseded by production's
# CapacityProfile registry, which uses 10-anchor piecewise-linear curves sourced
# directly from manufacturer engineering data (Fujitsu D&T Manuals, NEEP CCASHP
# spec). The bench now imports from production so there's a single source of
# truth — earlier 3-anchor linear approximations of the Fujitsu curves diverged
# ~2% from the actual manufacturer table at intermediate temps (e.g. -10°C).
#
# API compatibility: production's CapacityProfile.factor(temp_c, mode) returns
# the same scalar multiplier as the old HPCapacityCurve.factor — drop-in for
# bench consumers (ThermalModel.step, scenario tests).
from custom_components.tasmota_irhvac.pi.capacity_profiles import (
    CapacityProfile,
    get_profile as _get_capacity_profile,
)

# Convenience references to production's registry entries. These replace the
# bench-local curve constants while preserving the names that scenario tests
# already import.
STANDARD_HP_CAPACITY: CapacityProfile = _get_capacity_profile("standard_inverter")
COLD_CLIMATE_HP_CAPACITY: CapacityProfile = _get_capacity_profile("cold_climate_inverter")
FUJITSU_HYPERHEAT_CAPACITY: CapacityProfile = _get_capacity_profile("fujitsu_aou24rlxfwh")
FUJITSU_AOU36RLXFZH_CAPACITY: CapacityProfile = _get_capacity_profile("fujitsu_aou36rlxfzh")


@dataclass(frozen=True)
class HouseProfile:
    """Thermal characteristics of a building zone (1R1C model).

    Attributes:
        name: Human-readable label.
        tau_minutes: Thermal time constant in minutes. Higher = more insulated.
            Determines how fast the room exchanges heat with outdoors.
        hp_gain: Heat pump effectiveness (°C/min per °C setpoint above equilibrium).
            Derived from tau: gain ≈ 1 / (tau * some_factor). Higher = smaller room
            or more powerful HP.
        hp_capacity: Optional capacity curve scaling hp_gain by outdoor temp.
            None = legacy fixed-gain behavior.
        description: What kind of building this represents.
    """
    name: str
    tau_minutes: float
    hp_gain: float
    description: str = ""
    hp_capacity: CapacityProfile | None = None


@dataclass(frozen=True)
class HouseProfile2R2C:
    """Two-node thermal model: air + wall/mass (2R2C).

    Models the room as two coupled thermal nodes:
    - Air node: heated directly by HP, loses heat to outdoors through
      envelope, exchanges heat with thermal mass. The sensor reads this.
    - Wall/mass node: walls, floors, furniture. Only exchanges heat with
      air. Provides thermal inertia that buffers temperature swings.

    ODEs (all time constants in minutes):
        dT_air/dt  = (T_out - T_air)/τ_env + hp_gain*(sp - T_air)
                     + (T_wall - T_air)/τ_couple + solar + stove
        dT_wall/dt = (T_air - T_wall)/(τ_couple * mass_ratio)

    Attributes:
        name: Human-readable label.
        tau_env: Envelope time constant (min). Air-to-outdoor through
            insulation, windows, infiltration. Lower = draftier.
            Typical: 30-60 min (drafty old house), 100-200 (modern).
        tau_couple: Air-wall coupling time constant (min). How fast air
            equilibrates with thermal mass. Lower = better coupling
            (e.g., exposed brick/concrete). Typical: 60-200 min.
        mass_ratio: C_wall/C_air. Ratio of wall thermal capacitance to
            air capacitance. Higher = more thermal mass (thick masonry,
            concrete slab). Typical: 3-10 (Bacher & Madsen 2011 found
            C_s/C_i ≈ 5-10 for residential). The wall time constant
            seen from the wall side is τ_couple * mass_ratio.
        hp_gain: HP effectiveness (1/min). HP heating rate per °C of
            setpoint above room temp. Typical: 0.02-0.08.
        solar_wall_fraction: Fraction of incoming solar gain absorbed by
            the wall/mass node (rest goes directly to air). Per ASHRAE
            Fundamentals Ch. 18 (RTS method, Table 14): the *absorbed*
            solar at the glass splits ~70% radiant / 30% convective; for
            *transmitted-beam* solar through unshaded glass the canonical
            treatment is 100% radiant (deposited on interior surfaces).
            Default 0.7 is conservative-residential (mixed glazing,
            partial shading); raise to ~0.9 for sun-exposed rooms with
            single-pane / sunroom direct beam. Bacher & Madsen 2011
            §2 don't fix this ratio — they treat solar A_w·Φ_s as an
            input that enters interior or sensor node depending on model
            order. Sources: ASHRAE F18 Ch.18 RTS; Bacher & Madsen 2011.
        description: What kind of building this represents.
    """
    name: str
    tau_env: float
    tau_couple: float
    mass_ratio: float
    hp_gain: float
    description: str = ""
    hp_capacity: CapacityProfile | None = None
    solar_wall_fraction: float = 0.7
    tau_oe: float | None = None
    """Wall-to-outdoor coupling time constant (minutes).

    When set, the wall node also loses heat to outdoor directly:
        dT_w/dt = (T_a - T_w)/τ_m + (T_out - T_w)/τ_oe + Q_solar_wall

    Pre-existing bench behavior (asymmetric, T_out → air only) is
    preserved when ``tau_oe is None`` — no wall-outdoor coupling, wall
    sees outdoor only via the air-feedback term.

    Physical motivation: real residential walls lose heat to outdoor
    directly (R_oe ~ insulation R-value).  Without τ_oe, T_out and any
    wall-mediated input (e.g. solar via ``solar_wall_fraction=0.7``)
    enter the wall node through the SAME (T_a − T_w)/τ_couple feedback
    term, which makes them structurally collinear in identification
    regressions — an artifact of the asymmetric model, not a property
    of real buildings.

    Typical residential values: 5-40h (300-2400 min).  Bacher & Madsen
    2011 identified τ_envelope-ambient ≈ 19h (1158 min) for DTU
    FlexHouse.  Default heuristic: τ_oe ≈ 10·τ_env (wall→outdoor
    pathway substantially slower than air→outdoor direct path).
    """

    @property
    def true_seed(self) -> float:
        """Physical FF seed = the 2R2C steady-state outdoor→offset gain.

        Solve the 2R2C steady state with the air node held at setpoint
        (HP active).  Two equations:
          wall:  (T_a−T_w)/τ_wall + (T_out−T_w)/τ_oe = 0
                 ⇒ T_w = (T_a/τ_wall + T_out/τ_oe)/(1/τ_wall + 1/τ_oe)
          air:   g·(sp−T_a) + (T_w−T_a)/τ_couple − (T_a−T_out)/τ_env = 0
        Differentiating sp w.r.t. T_out at fixed T_a gives the required FF
        gain magnitude:
            (1/τ_env + (1/τ_couple)·(1/τ_oe)/(1/τ_wall + 1/τ_oe)) / g
        When τ_oe → ∞ (no direct wall→outdoor path) the wall term vanishes
        and this reduces to the 1R1C value 1/(g·τ_env).

        NOTE (2026-06-16): previously this returned 1/(g·τ_env) even with
        τ_oe set, calling the wall correction "small".  It is NOT small once
        outdoor is routed through the wall — e.g. living_room (τ_oe=800)
        differs by ~12% (−0.202 → −0.229).  That stale 1R1C truth made an
        accurately-identified β_outdoor look ~16% biased.  Verified by
        closed-form + numerical DC-gain agreement and the τ_oe=None limit.
        """
        inv_tau_oe = (1.0 / self.tau_oe) if (self.tau_oe and self.tau_oe > 0) else 0.0
        wall_term = (
            (1.0 / self.tau_couple) * inv_tau_oe
            / (1.0 / self.tau_wall + inv_tau_oe)
        )
        return (1.0 / self.tau_env + wall_term) / self.hp_gain

    @property
    def tau_wall(self) -> float:
        """Wall-side time constant: τ_couple * mass_ratio."""
        return self.tau_couple * self.mass_ratio

    @property
    def tau_minutes(self) -> float:
        """Apparent system time constant for IMC gain scheduling.

        Returns the fast mode time constant, which is what the PI
        controller's tau estimator would measure from step responses.
        This is the relevant tau for Kp = τ/(λ+L) gain scheduling.
        """
        return self.fast_tau

    @property
    def fast_tau(self) -> float:
        """Fast mode time constant (approximate, dominated by air node)."""
        a11 = 1.0 / self.tau_env + self.hp_gain + 1.0 / self.tau_couple
        a22 = 1.0 / self.tau_wall
        tr = a11 + a22
        det = a11 * a22 - (1.0 / self.tau_couple) * (1.0 / self.tau_wall)
        disc = max(0.0, tr * tr - 4 * det)
        lam_fast = (tr + disc ** 0.5) / 2
        return 1.0 / lam_fast if lam_fast > 0 else 999.0

    @property
    def slow_tau(self) -> float:
        """Slow mode time constant (approximate, dominated by wall node)."""
        a11 = 1.0 / self.tau_env + self.hp_gain + 1.0 / self.tau_couple
        a22 = 1.0 / self.tau_wall
        tr = a11 + a22
        det = a11 * a22 - (1.0 / self.tau_couple) * (1.0 / self.tau_wall)
        disc = max(0.0, tr * tr - 4 * det)
        lam_slow = (tr - disc ** 0.5) / 2
        return 1.0 / lam_slow if lam_slow > 0 else 999.0


# ── Standard 1R1C profiles (legacy) ───────────────────────────────────────

PROFILES_1R1C = {
    "studio_apartment": HouseProfile(
        name="Studio Apartment",
        tau_minutes=15,
        hp_gain=0.08,
        description="Small volume, fast response, high solar exposure",
    ),
    "drafty_bungalow": HouseProfile(
        name="Drafty Bungalow",
        tau_minutes=25,
        hp_gain=0.12,
        description="Older construction, poor insulation, single story — HP sized for -5°C design",
    ),
    "standard_residential": HouseProfile(
        name="Standard Residential",
        tau_minutes=50,
        hp_gain=0.06,
        description="Typical modern home with decent insulation, HP sized for -5°C design",
    ),
    "well_insulated": HouseProfile(
        name="Well Insulated",
        tau_minutes=120,
        hp_gain=0.025,
        description="High-performance envelope, triple glazing, minimal infiltration",
    ),
    "heavy_masonry": HouseProfile(
        name="Heavy Masonry",
        tau_minutes=150,
        hp_gain=0.02,
        description="Brick/concrete construction with high thermal mass",
    ),
}

# ── Standard 2R2C profiles (archetype) ───────────────────────────────────
#
# Designed to cover the same range of building types as the 1R1C profiles
# but with physically decomposed parameters. Each profile can maintain
# ~20°C at -5°C outdoor with HP at 30°C.

# Profile values follow the methodology documented in
# project_bench_profile_methodology.md (Vallianos 2023 29,530-home distribution
# + Bacher-Madsen 2011 verification anchor + physics-derived τ_env).
#
# Target g·τ_env ∈ [4, 10] so β_outdoor truth lands in [0.09, 0.25], the
# identifiable range under closed-loop daily-forced operation.
# Verified via local/tools/investigate_bench_excitation.py.
PROFILES = {
    "studio_apartment": HouseProfile2R2C(
        name="Studio Apartment",
        # 60m³, 0.7 ACH + 6m² R-2.5 single-pane windows + 5 W/K misc
        # → UA_oa_air ≈ 33 W/K, τ_env = (1.2·1005·60)/33 ≈ 37 min → 35
        tau_env=35,
        # τ_couple within B-M TiTm 30-90 min; thin partitions, fast coupling
        tau_couple=60,
        # mass_ratio 3 = Vallianos P10-P25 (lightweight timber framing)
        mass_ratio=3,
        # AOU9 ~2.6 kW on 60m³: max dT/dt ≈ 2.16 K/min; prop band ~10°C
        hp_gain=0.22,
        # Vallianos τ_e P5 region (small leaky envelope ≈ fastest 5% of homes)
        tau_oe=700,
        description="Small volume, fast air response, high solar exposure. "
                    "Vallianos P5 envelope, g·τ_env=7.7 → β_od ≈ -0.13.",
    ),
    "drafty_bungalow": HouseProfile2R2C(
        name="Drafty Bungalow",
        # 150m³, 1.0 ACH + 15m² R-2 single-pane windows + 15 W/K misc
        # → UA_oa_air ≈ 107 W/K, τ_env = (1.2·1005·150)/107 ≈ 28 min → 30
        tau_env=30,
        tau_couple=50,
        # mass_ratio 4 = Vallianos P10-P25 (older timber + plaster, no masonry)
        mass_ratio=4,
        # AOU24 ~7kW on 150m³ but leaky envelope wastes capacity → somewhat under-sized
        # Prop band ~15°C → g ≈ 0.15
        hp_gain=0.15,
        # Vallianos τ_e P10 = 1044 min (10% of N. American homes this fast)
        tau_oe=1000,
        description="Older construction, poor insulation, single story. "
                    "Vallianos P10 envelope, g·τ_env=4.5 → β_od ≈ -0.22.",
    ),
    "standard_residential": HouseProfile2R2C(
        name="Standard Residential",
        # 200m³, 0.35 ACH + 20m² R-3 windows + 15 W/K misc
        # → UA_oa_air ≈ 76 W/K, τ_env = (1.2·1005·200)/76 ≈ 53 min → 60 (slight insulation buffer)
        tau_env=60,
        # B-M TiTm middle; τ_couple × mass_ratio = 375 ≈ Vallianos τ_m median 384
        tau_couple=75,
        # mass_ratio 5 ≈ Vallianos C_m/C_i median 4.5 (typical N. American home)
        mass_ratio=5,
        # AOU24 7kW on 200m³: prop band ~17°C → g ≈ 0.10 (well-sized, moderate aggression)
        hp_gain=0.10,
        # Vallianos τ_e P25 region (~1500 min: typical-to-moderately-tight modern home)
        tau_oe=1500,
        description="Modern home, decent insulation, HP sized for -5°C design. "
                    "Vallianos P25-P40 envelope, g·τ_env=6.0 → β_od ≈ -0.17.",
    ),
    "well_insulated": HouseProfile2R2C(
        name="Well Insulated",
        # 200m³, 0.10 ACH + 20m² R-7 windows + 5 W/K misc
        # → UA_oa_air ≈ 27 W/K, τ_env = (1.2·1005·200)/27 ≈ 149 min; lean slow → 200
        tau_env=200,
        # τ_couple at upper end of B-M TiTm; deep insulation = slow surface coupling
        tau_couple=120,
        # mass_ratio 8 = Vallianos P75 (passive house often pairs insulation with mass)
        mass_ratio=8,
        # AOU12 ~3.5kW sized for tight envelope: prop band ~25°C → g ≈ 0.05
        hp_gain=0.05,
        # Vallianos τ_e median ≈ 3090 min (typical tight-modern construction)
        tau_oe=3000,
        description="High-performance envelope, triple glazing, minimal infiltration. "
                    "Vallianos P75 envelope, g·τ_env=10.0 → β_od ≈ -0.10 "
                    "(challenging-but-possible identifiability, by design).",
    ),
    "heavy_masonry": HouseProfile2R2C(
        name="Heavy Masonry",
        tau_env=100,
        # B-M TiTm upper bound; thick masonry → slow air-to-surface coupling
        tau_couple=90,
        # mass_ratio 10 = B-M residential upper / ASHRAE F18 heavyweight
        mass_ratio=10,
        # Prop band ~22°C → g ≈ 0.08 for heavy thermal mass
        hp_gain=0.08,
        # Vallianos τ_e P50-P75 region; masonry slows wall response
        tau_oe=2500,
        description="Brick/concrete construction with high thermal mass. "
                    "Vallianos P50 envelope + P90 mass_ratio, g·τ_env=8.0 "
                    "→ β_od ≈ -0.13.",
    ),
}

# Subset for quick test runs
QUICK_PROFILES = {k: PROFILES[k] for k in ["drafty_bungalow", "standard_residential", "well_insulated"]}


# ── 2R2C profiles (production-calibrated) ─────────────────────────────

# PROFILES_2R2C: legacy entries named after user's deployed rooms.
# Previously "production-calibrated" from 48-72h of Apr 2026 data; the
# calibration was flagged as suspect (feedback_living_room_calibration_suspect)
# and bench-fix v1 (138876f) over-corrected hp_gain to 0.44 / 0.20 — outside
# the identifiability band per project_bench_profile_methodology.  v3
# re-derives these from physics-based assumptions about the rooms
# (instead of 48h of suspect data) using the same Vallianos+physics
# methodology as the lit-archetype set.
PROFILES_2R2C = {
    "living_room": HouseProfile2R2C(
        name="Living Room (small leaky sunroom archetype)",
        # Effective heated zone = LR (30×12×7.5ft = 76m³) + hallway
        # (~10m³, open doorways including stairwell to upstairs) +
        # half-coupled sunroom (~17m³ via half-open french doors), so
        # V_eff ≈ 100-150 m³, C_air ≈ 181 kJ/K.
        # Outdoor UA components (real measurements):
        #   LR: 4 × 90s double-hung windows ≈ 12m² R-3 (~22.6 W/K)
        #       + retrofit-or-not walls (~14 W/K)
        #       + 0.4 ACH infiltration (~10 W/K)
        #     → LR direct: ~47 W/K
        #   Sunroom (PRE-2026-summer replacement): 30ft × 5ft windows =
        #     14m² single-pane R-1 = 78 W/K, half-coupled via doors → +39 W/K
        #   Upstairs stack leak via hallway: rough estimate
        # Total UA_eff ≈ 86 W/K → τ_env = 181000/86 = 35 min ≈ 33.
        # NOTE: when the sunroom + DR single-pane windows are replaced
        # this summer, sunroom UA drops to ~26 W/K and τ_env increases
        # to ~50 min.  Profile will need re-derivation post-replacement.
        tau_env=33,
        # B-M TiTm middle; τ_couple × mass_ratio = 200 ≈ Vallianos τ_m P10-P15
        tau_couple=50,
        # mass_ratio 4 — combined zone (LR+hallway+half-sunroom) has more
        # interior thermal mass than LR alone would.
        mass_ratio=4,
        # AOU24 7kW on V_eff ≈ 150 m³ effective heated zone:
        # max dT/dt = 7000/181kJ = 1.93 K/min; wide prop band 13°C
        # → hp_gain = 0.15.  g·τ_env = 5.0 ✓ in [4, 10] band.
        # At sp=22, T_out=0: T_a_ss ≈ 18°C (4°C below setpoint —
        # realistic for leaky sunroom at mild winter; deep cold defeats
        # the HP, which matches user's real-house experience).
        hp_gain=0.15,
        # Vallianos τ_e P5 region (small old leaky envelope)
        tau_oe=800,
        description="100yo house with 90s LR windows + old single-pane "
                    "sunroom (replacement this summer).  V_eff ≈ 150m³ "
                    "(LR + hallway + half-coupled sunroom via half-open "
                    "french doors).  v3-refined: lit-physics + user-"
                    "provided real measurements; replaces 48h-of-suspect-"
                    "data calibration (feedback_living_room_calibration_"
                    "suspect.md).  g·τ_env=5.0 → β_od ≈ -0.20.  Post-"
                    "summer window replacement will need re-derivation.",
    ),
    "bunkroom": HouseProfile2R2C(
        name="Bunkroom (small interior room archetype)",
        # 60m³, 0.5 ACH (less leaky than LR, no big windows) + 2m² R-3
        # windows + ~5 W/K misc → UA_oa_air ≈ 19 W/K, τ_env = 72.4kJ/K/19 = 63 min
        tau_env=63,
        # τ_couple × mass_ratio = 240 min, ≈ Vallianos τ_m P10-P15
        tau_couple=60,
        # mass_ratio 4 = Vallianos P10-P15 (interior room, more plaster)
        mass_ratio=4,
        # AOU36 multi-split per-head ~2.6 kW on 60m³: max dT/dt=2.16
        # K/min; prop band 22°C → hp_gain=0.10.  g·τ_env=6.3 ✓ in band.
        hp_gain=0.10,
        # Vallianos τ_e P10 region (slightly slower than LR — less window/wall area)
        tau_oe=800,
        description="100yo house, smaller interior zone, no direct solar. "
                    "v3: lit-physics derivation replaces 72h-of-suspect-data "
                    "calibration.  Vallianos P10 envelope, g·τ_env=6.3 → "
                    "β_od ≈ -0.16.",
    ),
    # dining_room: NOT calibrated — only 41 active heating ticks in Apr data.
    # HP barely ran (solar/stove heated the zone). Needs winter data.
}

# ── Literature-grounded 2R2C archetypes (parallel to PROFILES_1R1C) ──────
#
# Five 2R2C entries paralleling the 1R1C archetype dict, with each parameter
# grounded in Bacher-Madsen 2011 §5 typical-value ranges:
#   τ_env       — air-to-outdoor envelope time constant; inherits 1R1C τ
#                 (the 1R1C lumped tau collapses to envelope-air timescale
#                 in the air-node-only single-state model).
#   τ_couple    — air-to-wall surface coupling time constant; lands in the
#                 Bacher-Madsen TiTm 30–90 min range, lower for lightweight/
#                 timber surfaces, upper for masonry.
#   mass_ratio  — C_wall/C_air; Bacher-Madsen residential typical 5–10,
#                 below for very lightweight construction (timber/gypsum
#                 studio), at the upper bound for masonry (also matches
#                 ASHRAE F18 Ch.18 heavyweight category).
#   hp_gain     — matches the 1R1C value so the steady-state offset
#                 (FF seed = 1/(g·τ_env)) and HP authority at the air node
#                 are identical between the 1R1C and 2R2C archetypes.
#
# Use these for bench tests that need 2R2C dynamics without relying on the
# production-calibrated living_room/bunkroom entries (which hit Reynders
# 2014 identifiability rails — see project_lr_2r2c_calibration_2026_05).

# PROFILES_2R2C lit-archetype set: mirrors the PROFILES dict above (with the
# same methodology-derived values).  Kept as a separate dict so test code can
# distinguish "lit-archetype" from "production-calibrated" (living_room /
# bunkroom).  Per-parameter rationale lives in PROFILES above.
for _archetype_name in ("studio_apartment", "drafty_bungalow", "standard_residential",
                        "well_insulated", "heavy_masonry"):
    _parent = PROFILES[_archetype_name]
    PROFILES_2R2C[f"{_archetype_name}_2r2c"] = HouseProfile2R2C(
        name=f"{_parent.name} (2R2C lit-archetype)",
        tau_env=_parent.tau_env,
        tau_couple=_parent.tau_couple,
        mass_ratio=_parent.mass_ratio,
        hp_gain=_parent.hp_gain,
        tau_oe=_parent.tau_oe,
        description=f"Mirrors PROFILES['{_archetype_name}'].  " + _parent.description,
    )
del _archetype_name, _parent

# Quick subset for fast-running tests; parallels QUICK_PROFILES selection
# (drafty / standard / well_insulated) but indexes the lit-grounded 2R2C
# entries above.
QUICK_PROFILES_2R2C = {
    k: PROFILES_2R2C[k]
    for k in ["drafty_bungalow_2r2c", "standard_residential_2r2c", "well_insulated_2r2c"]
}


# Capacity-curve variants of the calibrated profiles, for benches that need
# realistic cold-snap saturation (#43).  Same thermal/HP-gain parameters as
# the rated-conditions profiles above; the capacity curve scales hp_gain
# down as outdoor temp drops, so winter scenarios saturate more.  These are
# opt-in — existing tests using the non-capacity profiles are unchanged.
# Capacity / Fujitsu variants: same envelope params as the parent,
# different HP capacity curve.  Parent-reference pattern so the envelope
# values track any future updates to living_room / bunkroom.
PROFILES_2R2C["living_room_capacity"] = HouseProfile2R2C(
    name="Living Room with STANDARD_HP_CAPACITY",
    tau_env=PROFILES_2R2C["living_room"].tau_env,
    tau_couple=PROFILES_2R2C["living_room"].tau_couple,
    mass_ratio=PROFILES_2R2C["living_room"].mass_ratio,
    hp_gain=PROFILES_2R2C["living_room"].hp_gain,
    tau_oe=PROFILES_2R2C["living_room"].tau_oe,
    description="living_room envelope with STANDARD_HP_CAPACITY for cold-snap "
                "realism.  Use when the test cares about HP saturation/Tobit-"
                "style censoring, not coefficient convergence under fixed gain.",
    hp_capacity=STANDARD_HP_CAPACITY,
)

PROFILES_2R2C["bunkroom_capacity"] = HouseProfile2R2C(
    name="Bunkroom with STANDARD_HP_CAPACITY",
    tau_env=PROFILES_2R2C["bunkroom"].tau_env,
    tau_couple=PROFILES_2R2C["bunkroom"].tau_couple,
    mass_ratio=PROFILES_2R2C["bunkroom"].mass_ratio,
    hp_gain=PROFILES_2R2C["bunkroom"].hp_gain,
    tau_oe=PROFILES_2R2C["bunkroom"].tau_oe,
    description="bunkroom envelope with STANDARD_HP_CAPACITY for cold-snap "
                "realism.  With capacity curve, deep cold makes HP effectively "
                "zero.",
    hp_capacity=STANDARD_HP_CAPACITY,
)

# Fujitsu hyper-heat variants — match the deployed system class. CCASHP
# capacity holds 50% at -26°C design and runs down to -32°C cutout, instead
# of the cliff-at-design behavior of STANDARD_HP_CAPACITY.
PROFILES_2R2C["living_room_fujitsu"] = HouseProfile2R2C(
    name="Living Room with AOU24RLXFWH capacity",
    tau_env=PROFILES_2R2C["living_room"].tau_env,
    tau_couple=PROFILES_2R2C["living_room"].tau_couple,
    mass_ratio=PROFILES_2R2C["living_room"].mass_ratio,
    hp_gain=PROFILES_2R2C["living_room"].hp_gain,
    tau_oe=PROFILES_2R2C["living_room"].tau_oe,
    description="living_room envelope with FUJITSU_HYPERHEAT_CAPACITY = "
                "AOU24RLXFWH single-zone (the LR deployed unit per "
                "user_profile.md).  Linear capacity 1.00 at +8.3°C → 0.54 at "
                "-26°C cutoff.  Use for tests that need realistic capacity "
                "derating in cold weather.",
    hp_capacity=FUJITSU_HYPERHEAT_CAPACITY,
)

PROFILES_2R2C["bunkroom_fujitsu"] = HouseProfile2R2C(
    name="Bunkroom with AOU36RLXFZH multi-split capacity",
    tau_env=PROFILES_2R2C["bunkroom"].tau_env,
    tau_couple=PROFILES_2R2C["bunkroom"].tau_couple,
    mass_ratio=PROFILES_2R2C["bunkroom"].mass_ratio,
    hp_gain=PROFILES_2R2C["bunkroom"].hp_gain,
    tau_oe=PROFILES_2R2C["bunkroom"].tau_oe,
    description="bunkroom envelope with FUJITSU_AOU36RLXFZH_CAPACITY = "
                "AOU36RLXFZH 4-zone multi-split (the DR/BR/NU deployed unit "
                "per user_profile.md).  Wide flat top down to ~+5°F then "
                "cliff drop; linear fit prioritizes cold-end accuracy.",
    hp_capacity=FUJITSU_AOU36RLXFZH_CAPACITY,
)

# ``standard_residential_fujitsu`` follows the same suffix convention as
# ``living_room_capacity`` / ``living_room_fujitsu``: same envelope as the
# parent (``standard_residential``), different HP profile (AOU24RLXFWH
# cold-climate hyper-heat). ``hp_gain`` upsized from the parent's 0.025
# (flat-capacity legacy) to 0.04 so the Fujitsu unit is properly sized for
# the modern-home envelope — g·τ = 4 holds 22°C indoor down to ~−5°C
# outdoor at sp_max=30°C, matching the parent's "HP sized for −5°C design"
# intent and giving realistic cold-climate operation in the bench's
# −17→+13°C weather (PI cycles thermostatically most of the time;
# saturates in deep cold snaps).
PROFILES_2R2C["standard_residential_fujitsu"] = HouseProfile2R2C(
    name="Standard Residential with AOU24RLXFWH capacity",
    tau_env=PROFILES["standard_residential"].tau_env,
    tau_couple=PROFILES["standard_residential"].tau_couple,
    mass_ratio=PROFILES["standard_residential"].mass_ratio,
    hp_gain=PROFILES["standard_residential"].hp_gain,
    tau_oe=PROFILES["standard_residential"].tau_oe,
    description="standard_residential envelope paired with AOU24RLXFWH "
                "cold-climate hyper-heat capacity (the LR deployed unit per "
                "user_profile.md). Linear capacity 1.00 at +8.3°C → 0.54 at "
                "-26°C; below cutoff HP idles. Use this for tests that need "
                "realistic cold-weather capacity derating on a modern "
                "well-sized envelope.",
    hp_capacity=FUJITSU_HYPERHEAT_CAPACITY,
)

# ``lit_typical_fujitsu`` — Bacher-Madsen 2011 §5 lit-typical residential
# centres (leakier envelope, faster surface coupling), paired with a
# larger AOU36-class Fujitsu unit properly sized for that envelope. Use
# this when the test wants the lit-canonical "older / less-insulated
# residential" envelope rather than the modern-construction
# ``standard_residential`` envelope. hp_gain=0.10 (vs the prior 0.06)
# ensures the HP can realistically handle the bench's −17→+13°C weather
# at 22°C comfort target.
PROFILES_2R2C["lit_typical_fujitsu"] = HouseProfile2R2C(
    name="Lit-typical residential with Fujitsu hyper-heat",
    # Between drafty and standard_residential: typical older N. American
    # housing stock as it commonly enters retrofit / Fujitsu deployment.
    tau_env=50,            # leakier than standard, tighter than drafty
    tau_couple=60,         # B-M TiTm middle
    mass_ratio=5,          # Vallianos median
    hp_gain=0.12,          # prop band ~17°C on leakier envelope; g·τ_env=6
    tau_oe=1200,           # Vallianos τ_e P15-P25 region (older but typical)
    description="Lit-typical N. American older-housing envelope paired with "
                "AOU36-class Fujitsu multi-split capacity. g·τ_env=6.0 → "
                "β_od ≈ -0.17, identifiable. Use this for tau_hp / capacity-"
                "profile bench tests that need a leakier-envelope ground "
                "truth than standard_residential.",
    hp_capacity=FUJITSU_HYPERHEAT_CAPACITY,
)
