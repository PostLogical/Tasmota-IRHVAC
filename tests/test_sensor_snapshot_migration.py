"""Differential + regression tests for the PI-sensor snapshot migration.

Background (verified from git history, not inferred): the tick-first
refactor's Stage 7c (commit ``d79a1c83``, "Migrate sensors +
binary_sensors to CoordinatorEntity") repointed the *state-machine*
sensors (health / learning / greybox) at ``coordinator.data`` but left
the 20 per-value ``TasmotaIrhvacPISensor`` descriptors reading live
controller state via ``getattr(pi, climate_attr)``. A later
performance-metrics refactor moved 10 of those live attrs into
``self._metrics``; because the read used ``getattr(..., None)``, the
rename turned into 10 silently-blank sensors (audit F#2/F#3).

This migration finishes Stage 7c for those 20 descriptors — the read
moves to the typed ``TickOutput`` snapshot, matching the three
state-machine sensors already converted. These tests pin that the move
is behaviour-preserving.

Two tests:

``test_broken_metric_sensors_populated_after_tick`` — the TDD tripwire.
The 10 sensors whose live attrs no longer exist must report the real
metric (non-``None``, and equal to the live ``_metrics`` value carried
through the snapshot) after a real tick. RED before the migration
(getattr returns ``None``).

``test_sensor_reads_match_live_both_modes`` — the differential oracle.
For every descriptor, the migrated ``native_value`` must equal what the
OLD ``getattr(pi, climate_attr)`` path returned, modulo the snapshot's
documented rounding. Run in HEAT and COOL so the active-mode buffer
selection is exercised. This proves the repoint changes no value; the
old live attrs/properties are still present at write time and serve as
the reference oracle.
"""

from __future__ import annotations

import pytest

from homeassistant.components.climate import HVACMode

from custom_components.tasmota_irhvac.pi.batch_learning import BatchResult, is_fit_eligible
from custom_components.tasmota_irhvac.sensor import (
    PI_SENSOR_DESCRIPTIONS,
    TasmotaIrhvacPISensor,
)

from .conftest import get_climate_entity

# descriptor key -> the live attr/property the sensor read BEFORE the
# migration (the getattr target). Hardcoded here (not read from the
# descriptor) so it survives removal of the `climate_attr` field and
# stays a fixed reference oracle.
OLD_ATTR = {
    "hp_setpoint": "_hp_setpoint",
    "user_setpoint": "desired_temp_celsius",
    "pi_integral": "_pi_integral",
    "ff_offset": "_ff_offset",
    "integral_convergence": "_integral_convergence",
    "itae": "_itae_accumulator",
    "comfort_violation_hours": "_comfort_violation_hours",
    "setpoint_changes": "_setpoint_changes",
    "controllable_itae": "_controllable_itae",
    "uncontrollable_itae": "_uncontrollable_itae",
    "controllable_cvh": "_controllable_cvh",
    "uncontrollable_cvh": "_uncontrollable_cvh",
    "ff_load_fraction": "_ff_load_fraction",
    "batch_model_rms": "_batch_model_rms",
    "buffer_eligible": "buffer_eligible",
    "buffer_total": "buffer_total",
    "buffer_oldest_age_hours": "buffer_oldest_age_hours",
    "buffer_leverage_max": "buffer_leverage_max",
    "batch_outliers_excluded": "batch_outliers_excluded",
    "tau_estimate": "tau_estimate",
}

# The 10 descriptors whose live attr was deleted in the metrics refactor
# → getattr returns None today (the F#2/F#3 bug). These flip to a real
# value once the read moves to the snapshot.
BROKEN = {
    "integral_convergence",
    "itae",
    "comfort_violation_hours",
    "setpoint_changes",
    "controllable_itae",
    "uncontrollable_itae",
    "controllable_cvh",
    "uncontrollable_cvh",
    "ff_load_fraction",
    "batch_model_rms",
}

# Broken key -> (live `_metrics` field, snapshot rounding precision).
# `integral_convergence` is promoted to a top-level TickOutput field but
# still sourced from `_metrics`. Used to assert the snapshot faithfully
# carries the live metric (and the descriptor maps to the right field —
# the values below are set distinct in the fixture to catch a mis-map).
METRIC_FIELD = {
    "integral_convergence": ("integral_convergence", 2),
    "itae": ("itae_accumulator", 2),
    "comfort_violation_hours": ("comfort_violation_hours", 2),
    "setpoint_changes": ("setpoint_changes", None),
    "controllable_itae": ("controllable_itae", 2),
    "uncontrollable_itae": ("uncontrollable_itae", 2),
    "controllable_cvh": ("controllable_cvh", 2),
    "uncontrollable_cvh": ("uncontrollable_cvh", 2),
    "ff_load_fraction": ("ff_load_fraction", 4),
    "batch_model_rms": ("batch_model_rms", 3),
}

# Working descriptors whose snapshot value is pre-rounded below the live
# attr's precision (the tick stores `round(_pi_integral, 3)` etc.). The
# migrated read therefore equals the live value rounded to this many
# places — a precision reduction at/below display precision, not a value
# change.
SNAPSHOT_ROUND = {"pi_integral": 3, "ff_offset": 2}

# The 5 sensor-only live properties deleted in the same change. After
# deletion getattr(pi, ...) no longer resolves them, so the differential
# oracle recomputes the reference from the surviving primitives
# (`_active_buffer` / `_last_batch_result`) — the exact logic the deleted
# properties held, now independent of `_buf_snap` so this stays a genuine
# cross-check of the snapshot builder rather than a tautology.
DELETED_PROPS = {
    "buffer_eligible",
    "buffer_total",
    "buffer_oldest_age_hours",
    "buffer_leverage_max",
    "batch_outliers_excluded",
}


def _old_reference(pi, key):
    """Reference value for a deleted-property descriptor, computed from
    surviving controller primitives (mirrors the removed property)."""
    if key == "buffer_total":
        return len(pi._active_buffer)
    if key == "buffer_eligible":
        # Post rate-ceiling single-source: buffer_eligible tracks the fit's
        # own admission predicate (is_fit_eligible), not the old bare-0.02
        # count. The oracle mirrors that decided definition so the snapshot
        # differential still verifies the read path carries the intended value.
        return sum(
            1 for o in pi._active_buffer.get_all() if is_fit_eligible(o)
        )
    if key == "buffer_oldest_age_hours":
        obs = pi._active_buffer.get_all()
        if not obs:
            return None
        now_wall = pi._utcnow_fn().timestamp()
        return round((now_wall - min(o.wall_time for o in obs)) / 3600, 1)
    if key == "buffer_leverage_max":
        scores = pi._active_buffer.get_leverage_scores()
        return round(max(scores), 6) if scores else None
    if key == "batch_outliers_excluded":
        return (
            pi._last_batch_result.n_outliers_excluded
            if pi._last_batch_result is not None else None
        )
    raise AssertionError(f"no reference for {key}")


async def _driven(hass, setup_pi_integration, mode):
    """Build a PI entity, populate the lost-attr metrics with distinct
    values + a batch result, and drive one real tick (which rebuilds and
    publishes the TickOutput). Returns (entity, pi)."""
    entry = await setup_pi_integration({"pi_tau_estimate": 60})
    entity = get_climate_entity(hass, entry)
    pi = entity._pi

    entity._attr_hvac_mode = mode
    heating = mode == HVACMode.HEAT
    pi._desired_temp = 22.0
    pi._hp_setpoint = 21.5
    pi._pi_integral = 0.3756
    pi._pi_last_tick_time = 0
    pi._inputs.outdoor_temp = 5.0 if heating else 30.0
    entity._attr_current_temperature = 20.0 if heating else 26.0

    # Distinct values so a descriptor-to-field mis-map is detectable.
    pi._metrics.integral_convergence = 0.42
    pi._metrics.itae_accumulator = 11.11
    pi._metrics.comfort_violation_hours = 12.12
    pi._metrics.setpoint_changes = 13
    pi._metrics.controllable_itae = 14.14
    pi._metrics.uncontrollable_itae = 15.15
    pi._metrics.controllable_cvh = 16.16
    pi._metrics.uncontrollable_cvh = 17.17
    pi._metrics.ff_load_fraction = 0.1818
    pi._metrics.batch_model_rms = 0.1919

    # A batch result so batch_learning (and batch_outliers_excluded) is
    # non-None and the mapping is exercised on the populated path.
    pi._last_batch_result = BatchResult(
        n_total=40,
        n_eligible=30,
        beta_batch=[0.0] * pi._rls_heat.n,
        beta_current=[0.0] * pi._rls_heat.n,
        residual_rms=0.1,
        max_coeff_change_pct=5.0,
        recommend_update=False,
        n_outliers_excluded=7,
    )
    pi._last_batch_timestamp = 0.0
    pi._last_batch_wallclock = "2026-05-02T10:00:00"

    await pi._pi_tick()
    return entity, pi


def _sensors(entity):
    return {
        d.key: TasmotaIrhvacPISensor(
            coordinator=entity.coordinator, climate_entity=entity, description=d,
        )
        for d in PI_SENSOR_DESCRIPTIONS
    }


@pytest.mark.asyncio
async def test_broken_metric_sensors_populated_after_tick(
    hass, setup_pi_integration,
):
    """The 10 metric sensors whose live attrs were deleted must report the
    real value (non-None) after a tick — RED before the migration."""
    entity, pi = await _driven(hass, setup_pi_integration, HVACMode.HEAT)
    sensors = _sensors(entity)

    for key in BROKEN:
        value = sensors[key].native_value
        assert value is not None, f"{key} is blank (getattr-drift bug not fixed)"
        field, prec = METRIC_FIELD[key]
        live = getattr(pi._metrics, field)
        expected = live if prec is None else round(live, prec)
        assert value == pytest.approx(expected), (
            f"{key}: sensor {value} != live _metrics.{field} {expected}"
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", [HVACMode.HEAT, HVACMode.COOL])
async def test_sensor_reads_match_live_both_modes(
    hass, setup_pi_integration, mode,
):
    """Every migrated sensor equals the OLD getattr value (mod documented
    rounding), in both active modes. Proves the repoint changes no value
    and that the 10 broken sensors flip None -> populated."""
    entity, pi = await _driven(hass, setup_pi_integration, mode)
    sensors = _sensors(entity)

    for key, old_attr in OLD_ATTR.items():
        new = sensors[key].native_value
        # For the 5 deleted properties the live attr no longer resolves;
        # recompute the reference from surviving primitives instead.
        old = (
            _old_reference(pi, key) if key in DELETED_PROPS
            else getattr(pi, old_attr, None)
        )

        if key in BROKEN:
            assert old is None, f"{key}: expected live attr absent, got {old!r}"
            assert new is not None, f"{key}: still blank after migration"
            continue

        if old is None:
            assert new is None, f"{key}: old None but new={new!r}"
            continue

        if key in SNAPSHOT_ROUND:
            assert new == pytest.approx(round(old, SNAPSHOT_ROUND[key])), (
                f"{key}: new {new} != round(old {old}, {SNAPSHOT_ROUND[key]})"
            )
        elif key == "buffer_oldest_age_hours":
            # Both compute age from utcnow at slightly different instants
            # (snapshot during tick, property at read); rounds to 0.1h.
            assert new == pytest.approx(old, abs=0.2), (
                f"{key}: new {new} != old {old}"
            )
        else:
            assert new == pytest.approx(old), f"{key}: new {new} != old {old}"
