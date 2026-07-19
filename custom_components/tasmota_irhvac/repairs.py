"""HA Repairs fix flows for Tasmota IRHVAC.

Propagation invariant (R12)
---------------------------
Options written outside the options flow do NOT reach the running controller.
`OptionsFlowWithReload` (config_flow.py) reloads the entry only on options-flow
completion, and HA forbids registering an entry update listener alongside it
(runtime-enforced: ValueError in config_entries.py). Repairs bypass the options
flow, so a bare `async_update_entry` leaves the live controller on the stale
value until an unrelated restart — and the health check that raised the issue
keeps reading the stale in-memory value and re-firing.

Every fix flow must therefore reach the controller by exactly one of two paths,
never both:

  * push-to-runtime — mutate the live controller directly (SaveSeeds via
    `apply_saved_seeds`, AnomalousObservation via `exclude_observations_by_time`,
    AutoPerturbStall via `perturb_now`). These MUST NOT schedule a reload — a
    reload would discard the in-place mutation.
  * write-then-reload — persist to `entry.options` then
    `async_schedule_reload(entry_id)`. The controller rebuilds from the new
    options; all learned PI state survives via the autosave round-trip in
    `async_will_remove_from_hass` → `async_added_to_hass`. Used by the two flows
    that only touch config (SlopeDivergence, HighIntegralTuning).
"""

from __future__ import annotations

import logging
from typing import Any

import voluptuous as vol
from homeassistant import data_entry_flow
from homeassistant.components.repairs import RepairsFlow
from homeassistant.core import HomeAssistant

from .const import DATA_KEY, DOMAIN

_LOGGER = logging.getLogger(__name__)


async def async_create_fix_flow(
    hass: HomeAssistant,
    issue_id: str,
    data: dict[str, str | int | float | None] | None,
) -> RepairsFlow:
    """Route fixable issues to the appropriate repair flow."""
    if data is None:
        data = {}

    repair_type = data.get("repair_type", "")

    if repair_type == "save_seeds":
        return SaveSeedsRepairFlow(data)
    if repair_type == "slope_divergence":
        return SlopeDivergenceRepairFlow(data)
    if repair_type == "high_integral_tuning":
        return HighIntegralTuningRepairFlow(data)
    if repair_type == "anomalous_observation":
        return AnomalousObservationRepairFlow(data)
    if repair_type == "auto_perturb_stall":
        return AutoPerturbStallRepairFlow(data)

    return UnknownRepairFlow()


class SaveSeedsRepairFlow(RepairsFlow):
    """Apply learned coefficients as new seeds."""

    def __init__(self, data: dict[str, Any]) -> None:
        """Initialize with issue data."""
        super().__init__()
        self._entry_id: str = data.get("entry_id", "")
        self._coefficient_summary: str = data.get("coefficient_summary", "")

    async def async_step_init(
        self, user_input: dict[str, str] | None = None
    ) -> data_entry_flow.FlowResult:
        """Handle init step — delegate to confirm."""
        return await self.async_step_confirm()

    async def async_step_confirm(
        self, user_input: dict[str, str] | None = None
    ) -> data_entry_flow.FlowResult:
        """Confirm and apply learned seeds."""
        if user_input is not None:
            entry = self.hass.config_entries.async_get_entry(self._entry_id)
            if entry is None:
                return self.async_abort(reason="entry_not_found")

            climate = self.hass.data.get(DATA_KEY, {}).get(self._entry_id)
            if climate is None or not hasattr(climate, "_pi") or climate._pi is None:
                return self.async_abort(reason="pi_not_available")

            pi = climate._pi
            if not hasattr(pi, "get_learned_seed_config"):
                return self.async_abort(reason="pi_not_available")

            learned = pi.get_learned_seed_config()

            from .seed_save import write_learned_seeds
            write_learned_seeds(self.hass, entry, learned)
            pi.apply_saved_seeds()

            _LOGGER.info(
                "Repair flow: saved learned seeds for %s", self._entry_id,
            )
            return self.async_create_entry(title="", data={})

        return self.async_show_form(
            step_id="confirm",
            data_schema=vol.Schema({}),
            description_placeholders={
                "coefficient_summary": self._coefficient_summary,
            },
        )


class SlopeDivergenceRepairFlow(RepairsFlow):
    """Update configured FF slope to match learned value."""

    def __init__(self, data: dict[str, Any]) -> None:
        """Initialize with issue data."""
        super().__init__()
        self._entry_id: str = data.get("entry_id", "")
        self._mode: str = data.get("mode", "heat")
        self._learned: float = float(data.get("learned_slope", 0.0))
        self._configured: float = float(data.get("configured_slope", 0.0))

    async def async_step_init(
        self, user_input: dict[str, str] | None = None
    ) -> data_entry_flow.FlowResult:
        """Handle init step — delegate to confirm."""
        return await self.async_step_confirm()

    async def async_step_confirm(
        self, user_input: dict[str, str] | None = None
    ) -> data_entry_flow.FlowResult:
        """Confirm and update slope."""
        if user_input is not None:
            entry = self.hass.config_entries.async_get_entry(self._entry_id)
            if entry is None:
                return self.async_abort(reason="entry_not_found")

            from .const import CONF_PI_OUTDOOR_SEED_COOL, CONF_PI_OUTDOOR_SEED_HEAT

            conf_key = (
                CONF_PI_OUTDOOR_SEED_HEAT if self._mode == "heat"
                else CONF_PI_OUTDOOR_SEED_COOL
            )
            new_options = {**entry.options, conf_key: round(self._learned, 4)}
            self.hass.config_entries.async_update_entry(entry, options=new_options)
            # write-then-reload (see module docstring): reach the live controller.
            self.hass.config_entries.async_schedule_reload(self._entry_id)

            _LOGGER.info(
                "Repair flow: updated %s slope from %.4f to %.4f for %s",
                self._mode, self._configured, self._learned, self._entry_id,
            )
            return self.async_create_entry(title="", data={})

        return self.async_show_form(
            step_id="confirm",
            data_schema=vol.Schema({}),
            description_placeholders={
                "mode": self._mode,
                "configured": f"{self._configured:.4f}",
                "learned": f"{self._learned:.4f}",
            },
        )


class HighIntegralTuningRepairFlow(RepairsFlow):
    """Update Ki to suggested value."""

    def __init__(self, data: dict[str, Any]) -> None:
        """Initialize with issue data."""
        super().__init__()
        self._entry_id: str = data.get("entry_id", "")
        self._current_ki: float = float(data.get("current_ki", 0.0))
        self._suggested_ki: float = float(data.get("suggested_ki", 0.0))

    async def async_step_init(
        self, user_input: dict[str, str] | None = None
    ) -> data_entry_flow.FlowResult:
        """Handle init step — delegate to confirm."""
        return await self.async_step_confirm()

    async def async_step_confirm(
        self, user_input: dict[str, str] | None = None
    ) -> data_entry_flow.FlowResult:
        """Confirm and update Ki."""
        if user_input is not None:
            entry = self.hass.config_entries.async_get_entry(self._entry_id)
            if entry is None:
                return self.async_abort(reason="entry_not_found")

            from .const import CONF_PI_KI

            new_options = {**entry.options, CONF_PI_KI: round(self._suggested_ki, 3)}
            self.hass.config_entries.async_update_entry(entry, options=new_options)
            # write-then-reload (see module docstring): reach the live controller.
            # NOTE: under default (IMC) config, CONF_PI_KI is not consumed by the
            # controller (see R11) — reload propagates the write but the effective
            # gain is unchanged until R11 is resolved. It IS consumed on legacy
            # manual-gain installs (pi_tau_estimate == 0), where reload applies it.
            self.hass.config_entries.async_schedule_reload(self._entry_id)

            _LOGGER.info(
                "Repair flow: updated Ki from %.3f to %.3f for %s",
                self._current_ki, self._suggested_ki, self._entry_id,
            )
            return self.async_create_entry(title="", data={})

        return self.async_show_form(
            step_id="confirm",
            data_schema=vol.Schema({}),
            description_placeholders={
                "current_ki": f"{self._current_ki:.3f}",
                "suggested_ki": f"{self._suggested_ki:.3f}",
            },
        )


class AnomalousObservationRepairFlow(RepairsFlow):
    """Exclude or dismiss anomalous observations."""

    def __init__(self, data: dict[str, Any]) -> None:
        """Initialize with issue data."""
        super().__init__()
        self._entry_id: str = data.get("entry_id", "")
        # UTC epoch seconds; survives host reboots (was start_mono / end_mono,
        # which silently broke if the user delayed action past a restart;
        # see [[project-chronology-bug-2026-06-06]]).
        self._start_wall: float = float(data.get("start_wall", 0.0))
        self._end_wall: float = float(data.get("end_wall", 0.0))
        self._time_range: str = data.get("time_range", "")
        self._direction: str = data.get("direction", "")
        self._mean_residual: str = data.get("mean_residual", "")

    async def async_step_init(
        self, user_input: dict[str, str] | None = None
    ) -> data_entry_flow.FlowResult:
        """Handle init step — delegate to confirm."""
        return await self.async_step_confirm()

    async def async_step_confirm(
        self, user_input: dict[str, str] | None = None
    ) -> data_entry_flow.FlowResult:
        """Show exclude/dismiss choice and apply."""
        if user_input is not None:
            action = user_input.get("action", "dismiss")
            if action == "exclude":
                climate = self.hass.data.get(DATA_KEY, {}).get(self._entry_id)
                if climate is not None and hasattr(climate, "_pi") and climate._pi is not None:
                    pi = climate._pi
                    if hasattr(pi, "exclude_observations_by_time"):
                        removed = pi.exclude_observations_by_time(
                            self._start_wall, self._end_wall,
                        )
                        _LOGGER.info(
                            "Repair flow: excluded %d observations for %s",
                            removed, self._entry_id,
                        )
            return self.async_create_entry(title="", data={})

        return self.async_show_form(
            step_id="confirm",
            data_schema=vol.Schema({
                vol.Required("action", default="exclude"): vol.In({
                    "exclude": "Exclude these observations from learning",
                    "dismiss": "Dismiss (keep observations)",
                }),
            }),
            description_placeholders={
                "time_range": self._time_range,
                "direction": self._direction,
                "mean_residual": self._mean_residual,
            },
        )


class AutoPerturbStallRepairFlow(RepairsFlow):
    """Reset auto-perturbation stall counter."""

    def __init__(self, data: dict[str, Any]) -> None:
        super().__init__()
        self._entry_id: str = data.get("entry_id", "")

    async def async_step_init(
        self, user_input: dict[str, str] | None = None
    ) -> data_entry_flow.FlowResult:
        return await self.async_step_confirm()

    async def async_step_confirm(
        self, user_input: dict[str, str] | None = None
    ) -> data_entry_flow.FlowResult:
        """Confirm and reset stall counter."""
        if user_input is not None:
            climate = self.hass.data.get(DATA_KEY, {}).get(self._entry_id)
            if climate is not None and hasattr(climate, "_pi") and climate._pi is not None:
                climate._pi.perturb_now()  # clears stall + starts new cycle
                _LOGGER.info(
                    "Repair flow: reset auto-perturbation stall for %s",
                    self._entry_id,
                )
            return self.async_create_entry(title="", data={})

        return self.async_show_form(
            step_id="confirm",
            data_schema=vol.Schema({}),
        )


class UnknownRepairFlow(RepairsFlow):
    """Fallback for unrecognized fixable issues."""

    async def async_step_init(
        self, user_input: dict[str, str] | None = None
    ) -> data_entry_flow.FlowResult:
        """Abort — unknown issue type."""
        return self.async_abort(reason="unknown_issue")
