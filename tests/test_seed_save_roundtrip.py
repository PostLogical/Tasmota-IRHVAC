"""Seed-save pipeline round-trip tests (audit group G1: R8 + R10).

Two invariants, verified against the code's own conventions (not current output):

R8 — ``apply_saved_seeds()`` must leave ``_heat_seeds``/``_cool_seeds`` in the
     SAME numeric space a fresh config-load produces, so that seed-change
     detection does not flag the save as a user edit.

     Space of ``_heat_seeds`` is PHYSICAL β (β_phys = β_norm / scale), no extra
     sign flip.  Verified from three independent consumers:
       - pi_controller.py:3937  seeds_match: compares ``beta[i]/scale`` to seed
       - pi_controller.py:2633  _apply_seed_changes: ``beta[i] = seed * scale``
       - rls_model.py:71-76     constructor: ``beta[i] = seed_coef[i] * scale``
     And the config round trip: user seed S → FeatureSpec.seed = -S = β_phys
     (pi_controller.py:704/731), so ``_heat_seeds`` holds β_phys directly.

R10 — a save on a subentry-configured entry must survive a restart.  climate.py
      rebuilds ``config[CONF_PI_MODEL_INPUTS]`` from subentry data when
      subentries exist (climate.py:602-614), so a save that only writes
      ``options[CONF_PI_MODEL_INPUTS]`` is lost for the current UI path.
"""

import pytest
from unittest.mock import MagicMock, AsyncMock

from homeassistant.components.climate.const import HVACMode
from homeassistant.const import STATE_ON, UnitOfTemperature

from custom_components.tasmota_irhvac.pi.pi_controller import PIController

from .conftest import make_pi_config


class _FakeEntity:
    """Minimal entity host for a PIController (mirrors test_sign_convention)."""

    _attr_hvac_modes = [HVACMode.HEAT, HVACMode.COOL, HVACMode.OFF]
    _attr_temperature_unit = UnitOfTemperature.CELSIUS
    _ir_temp_unit = UnitOfTemperature.CELSIUS
    _temp_precision = 1.0

    @property
    def temperature_unit(self):
        return self._attr_temperature_unit

    def __init__(self, config, hvac_mode=HVACMode.HEAT, room_temp=20.5):
        self.hass = MagicMock()
        self.hass.states.get = MagicMock(return_value=None)
        self._attr_hvac_mode = hvac_mode
        self._attr_current_temperature = room_temp
        self._attr_target_temperature = 22.0
        self._temp_sensor = "sensor.room_temp"
        self._min_temp = 16
        self._max_temp = 30
        self.power_mode = STATE_ON
        self._mqtt_delay = "0"
        self._config_entry_id = "test_entry"
        self.send_ir = AsyncMock()
        self.async_schedule_update_ha_state = MagicMock()
        self.async_write_ha_state = MagicMock()
        self.async_get_last_state = AsyncMock(return_value=None)
        self._pi = PIController(self, config)


class TestApplySavedSeedsSpace:
    """R8: apply_saved_seeds must write PHYSICAL β into the seed arrays."""

    def _pi_with_input(self):
        # outdoor_delta scale = 13.0 (index 1); model input scale = typical_value
        # = 0.5 (index 2).  Non-unit scales are what expose the missing division.
        config = make_pi_config({
            "pi_model_inputs": [{
                "name": "solar", "entity_id": "sensor.solar",
                "seed_heat": 3.5, "seed_cool": 3.5,
                "typical_value": 0.5,
            }],
        })
        return _FakeEntity(config)._pi

    def test_heat_seeds_land_in_physical_space(self):
        pi = self._pi_with_input()
        rls = pi._rls_heat
        # Simulate learning: set known normalized β with non-unit scales.
        rls.beta[1] = -3.9   # scale 13.0 → physical -0.30
        rls.beta[2] = -1.75  # scale 0.5  → physical -3.50

        pi.apply_saved_seeds()

        # Spec: _heat_seeds holds β_phys = β_norm / scale (the value a config
        # reload round-trips to).  Assert to convention, not to current output.
        for i in range(rls.n):
            expected_phys = rls.beta[i] / rls.feature_scales[i]
            assert pi._heat_seeds[i] == pytest.approx(round(expected_phys, 4)), (
                f"_heat_seeds[{i}] should be physical β {expected_phys}, "
                f"got {pi._heat_seeds[i]} (scale={rls.feature_scales[i]})"
            )

    def test_beta_seed_stays_normalized(self):
        """beta_seed IS normalized by definition (rls_model.py:81) — unchanged."""
        pi = self._pi_with_input()
        rls = pi._rls_heat
        rls.beta[1] = -3.9
        rls.beta[2] = -1.75

        pi.apply_saved_seeds()

        for i in range(rls.n):
            assert rls.beta_seed[i] == pytest.approx(round(rls.beta[i], 4))

    def test_save_then_detect_no_spurious_change(self):
        """The method's stated purpose: after save, seed-change detection must
        NOT fire.  seeds_match (pi_controller.py:3935-3939) compares β_phys to
        _heat_seeds; a scale mismatch makes it report a phantom edit."""
        pi = self._pi_with_input()
        rls = pi._rls_heat
        rls.beta[1] = -3.9
        rls.beta[2] = -1.75

        pi.apply_saved_seeds()

        for i in range(min(len(pi._heat_seeds), rls.n)):
            learned_phys = rls.beta[i] / rls.feature_scales[i]
            assert abs(round(learned_phys, 4) - round(pi._heat_seeds[i], 4)) <= 0.001, (
                f"coefficient {i} would be flagged as a user seed edit after save"
            )


class TestSubentrySeedSaveSurvivesReload:
    """R10: a model-input seed save on a subentry-configured entry must survive
    a restart.  climate.py rebuilds model inputs from subentries, so a save that
    only writes options[CONF_PI_MODEL_INPUTS] is silently dropped on reload."""

    async def _add_model_input_subentry(self, hass, entry, seed_heat):
        result = await hass.config_entries.subentries.async_init(
            (entry.entry_id, "model_input"),
            context={"source": "user"},
        )
        result = await hass.config_entries.subentries.async_configure(
            result["flow_id"],
            user_input={
                "name": "Stove",
                "entity_id": "input_boolean.stove",
                "seed_heat": seed_heat,
                "seed_cool": 0.0,
            },
        )
        assert result["type"].value == "create_entry" or str(result["type"]).endswith("CREATE_ENTRY")

    @pytest.mark.asyncio
    async def test_learned_input_seed_survives_reload(self, hass, setup_pi_integration):
        from .conftest import get_climate_entity
        from custom_components.tasmota_irhvac.repairs import SaveSeedsRepairFlow

        hass.states.async_set("input_boolean.stove", "off")
        entry = await setup_pi_integration()

        # Configure a model input via the current UI path (subentry), seed 3.0.
        await self._add_model_input_subentry(hass, entry, seed_heat=3.0)
        await hass.config_entries.async_reload(entry.entry_id)
        await hass.async_block_till_done()

        pi = get_climate_entity(hass, entry)._pi
        # index 2 = first model input (0=intercept, 1=outdoor_delta).
        scale = pi._rls_heat.feature_scales[2]
        # Simulate a learned coefficient distinct from the seed: physical β = -2.0
        # (config seed 3.0 → β_phys started at -3.0).
        target_phys = -2.0
        pi._rls_heat.beta[2] = target_phys * scale
        pi._rls_cool.beta[2] = target_phys * scale
        pi._rls_heat.observation_count = 100
        pi._rls_cool.observation_count = 100

        # Save via the repair flow (same write path as the button).
        flow = SaveSeedsRepairFlow({
            "entry_id": entry.entry_id, "coefficient_summary": "test",
        })
        flow.hass = hass
        result = await flow.async_step_confirm(user_input={})
        assert result["type"] == "create_entry"

        # Restart: reload rebuilds the model from config (subentries).
        await hass.config_entries.async_reload(entry.entry_id)
        await hass.async_block_till_done()

        pi2 = get_climate_entity(hass, entry)._pi
        # After reload, the seed must reflect the learned coefficient, not the
        # original 3.0.  _heat_seeds is physical β, so it should equal target_phys.
        assert pi2._heat_seeds[2] == pytest.approx(target_phys, abs=1e-3), (
            f"learned model-input seed was lost on reload: "
            f"_heat_seeds[2]={pi2._heat_seeds[2]} (expected {target_phys}, "
            f"original config seed would give {-3.0})"
        )
