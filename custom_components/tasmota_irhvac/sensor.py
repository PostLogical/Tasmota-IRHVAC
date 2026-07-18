"""Companion sensor entities for the Tasmota IRHVAC PI controller.

All sensors are `CoordinatorEntity[TasmotaIRHVACCoordinator]` subclasses
— refresh is automatic when the controller publishes a new TickOutput.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from homeassistant.helpers.device_registry import DeviceInfo

    from .climate import TasmotaIrhvac
    from .pi import PIController
    from .pi.snapshot import TickOutput

from homeassistant.components.climate import HVACMode
from homeassistant.components.sensor import (
    SensorDeviceClass,
    SensorEntity,
    SensorEntityDescription,
    SensorStateClass,
)
from homeassistant.config_entries import ConfigEntry
from homeassistant.const import EntityCategory, UnitOfTemperature, UnitOfTime
from homeassistant.core import HomeAssistant
from homeassistant.helpers.entity_platform import AddEntitiesCallback
from homeassistant.helpers.update_coordinator import CoordinatorEntity
from homeassistant.util.unit_conversion import TemperatureConverter

from .const import DATA_KEY
from .pi.coordinator import TasmotaIRHVACCoordinator

_LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True, kw_only=True)
class TasmotaIrhvacPISensorDescription(SensorEntityDescription):
    """Describe a Tasmota IRHVAC PI sensor.

    ``value_fn`` reads the sensor's value from the published ``TickOutput``
    snapshot (``coordinator.data``) — the tick-first read path shared with
    the health/learning/greybox sensors. It also receives the climate
    entity for the two descriptors that need live entity context:
    ``user_setpoint`` (entity-unit → Celsius conversion) and the buffer
    stats (active-mode heat/cool selection, mirroring
    ``PIController._active_buffer``).
    """

    value_fn: Callable[[TickOutput, TasmotaIrhvac], float | int | str | None]


def _active_obs_buffer(tick: TickOutput, climate: TasmotaIrhvac):
    """Return the active mode's observation-buffer snapshot.

    Mirrors ``PIController._active_buffer``: cool buffer when the entity is
    in COOL/DRY, else heat (heat is the default for OFF/HEAT_COOL/None).
    """
    is_cooling = climate._attr_hvac_mode in (HVACMode.COOL, HVACMode.DRY)
    return tick.observation_buffer_cool if is_cooling else tick.observation_buffer_heat


def _user_setpoint_c(tick: TickOutput, climate: TasmotaIrhvac) -> float | None:
    """User setpoint in °C.

    ``tick.desired_temp`` is stored in the entity's unit (e.g. °F); this
    sensor reports Celsius — mirrors ``PIController.desired_temp_celsius``.
    """
    if tick.desired_temp is None:
        return None
    return round(
        TemperatureConverter.convert(
            tick.desired_temp,
            climate.temperature_unit,
            UnitOfTemperature.CELSIUS,
        ),
        1,
    )


PI_SENSOR_DESCRIPTIONS: tuple[TasmotaIrhvacPISensorDescription, ...] = (
    TasmotaIrhvacPISensorDescription(
        key="hp_setpoint",
        translation_key="hp_setpoint",
        value_fn=lambda t, c: t.hp_setpoint,
        device_class=SensorDeviceClass.TEMPERATURE,
        native_unit_of_measurement=UnitOfTemperature.CELSIUS,
        state_class=SensorStateClass.MEASUREMENT,
        entity_category=None,
        suggested_display_precision=1,
    ),
    TasmotaIrhvacPISensorDescription(
        key="user_setpoint",
        translation_key="user_setpoint",
        value_fn=_user_setpoint_c,
        device_class=SensorDeviceClass.TEMPERATURE,
        native_unit_of_measurement=UnitOfTemperature.CELSIUS,
        state_class=SensorStateClass.MEASUREMENT,
        entity_category=None,
        suggested_display_precision=1,
    ),
    TasmotaIrhvacPISensorDescription(
        key="pi_integral",
        translation_key="pi_integral",
        value_fn=lambda t, c: t.integral,
        device_class=None,
        native_unit_of_measurement=None,
        state_class=SensorStateClass.MEASUREMENT,
        entity_category=EntityCategory.DIAGNOSTIC,
        suggested_display_precision=3,
    ),
    TasmotaIrhvacPISensorDescription(
        key="ff_offset",
        translation_key="ff_offset",
        value_fn=lambda t, c: t.ff_offset,
        device_class=None,
        native_unit_of_measurement="°C",
        state_class=SensorStateClass.MEASUREMENT,
        entity_category=EntityCategory.DIAGNOSTIC,
        suggested_display_precision=2,
    ),
    TasmotaIrhvacPISensorDescription(
        key="integral_convergence",
        translation_key="integral_convergence",
        value_fn=lambda t, c: t.integral_convergence,
        device_class=None,
        native_unit_of_measurement=None,
        state_class=SensorStateClass.MEASUREMENT,
        entity_category=EntityCategory.DIAGNOSTIC,
        suggested_display_precision=2,
    ),
    TasmotaIrhvacPISensorDescription(
        key="itae",
        translation_key="itae",
        value_fn=lambda t, c: t.performance.itae_accumulator,
        device_class=None,
        native_unit_of_measurement=None,
        state_class=SensorStateClass.TOTAL_INCREASING,
        entity_category=EntityCategory.DIAGNOSTIC,
        suggested_display_precision=1,
    ),
    TasmotaIrhvacPISensorDescription(
        key="comfort_violation_hours",
        translation_key="comfort_violation_hours",
        value_fn=lambda t, c: t.performance.comfort_violation_hours,
        device_class=None,
        native_unit_of_measurement="h",
        state_class=SensorStateClass.TOTAL_INCREASING,
        entity_category=EntityCategory.DIAGNOSTIC,
        suggested_display_precision=2,
    ),
    TasmotaIrhvacPISensorDescription(
        key="setpoint_changes",
        translation_key="setpoint_changes",
        value_fn=lambda t, c: t.performance.setpoint_changes,
        device_class=None,
        native_unit_of_measurement=None,
        state_class=SensorStateClass.TOTAL_INCREASING,
        entity_category=EntityCategory.DIAGNOSTIC,
        suggested_display_precision=0,
    ),
    TasmotaIrhvacPISensorDescription(
        key="controllable_itae",
        translation_key="controllable_itae",
        value_fn=lambda t, c: t.performance.controllable_itae,
        device_class=None,
        native_unit_of_measurement=None,
        state_class=SensorStateClass.TOTAL_INCREASING,
        entity_category=EntityCategory.DIAGNOSTIC,
        suggested_display_precision=1,
    ),
    TasmotaIrhvacPISensorDescription(
        key="uncontrollable_itae",
        translation_key="uncontrollable_itae",
        value_fn=lambda t, c: t.performance.uncontrollable_itae,
        device_class=None,
        native_unit_of_measurement=None,
        state_class=SensorStateClass.TOTAL_INCREASING,
        entity_category=EntityCategory.DIAGNOSTIC,
        suggested_display_precision=1,
    ),
    TasmotaIrhvacPISensorDescription(
        key="controllable_cvh",
        translation_key="controllable_cvh",
        value_fn=lambda t, c: t.performance.controllable_cvh,
        device_class=None,
        native_unit_of_measurement="h",
        state_class=SensorStateClass.TOTAL_INCREASING,
        entity_category=EntityCategory.DIAGNOSTIC,
        suggested_display_precision=2,
    ),
    TasmotaIrhvacPISensorDescription(
        key="uncontrollable_cvh",
        translation_key="uncontrollable_cvh",
        value_fn=lambda t, c: t.performance.uncontrollable_cvh,
        device_class=None,
        native_unit_of_measurement="h",
        state_class=SensorStateClass.TOTAL_INCREASING,
        entity_category=EntityCategory.DIAGNOSTIC,
        suggested_display_precision=2,
    ),
    TasmotaIrhvacPISensorDescription(
        key="ff_load_fraction",
        translation_key="ff_load_fraction",
        value_fn=lambda t, c: t.performance.ff_load_fraction,
        device_class=None,
        native_unit_of_measurement=None,
        state_class=SensorStateClass.MEASUREMENT,
        entity_category=EntityCategory.DIAGNOSTIC,
        suggested_display_precision=2,
    ),
    TasmotaIrhvacPISensorDescription(
        key="batch_model_rms",
        translation_key="batch_model_rms",
        value_fn=lambda t, c: t.performance.batch_model_rms,
        device_class=None,
        native_unit_of_measurement="°C",
        state_class=SensorStateClass.MEASUREMENT,
        entity_category=EntityCategory.DIAGNOSTIC,
        suggested_display_precision=3,
    ),
    TasmotaIrhvacPISensorDescription(
        key="buffer_eligible",
        translation_key="buffer_eligible",
        value_fn=lambda t, c: _active_obs_buffer(t, c).eligible,
        device_class=None,
        native_unit_of_measurement=None,
        state_class=SensorStateClass.MEASUREMENT,
        entity_category=EntityCategory.DIAGNOSTIC,
        suggested_display_precision=0,
    ),
    TasmotaIrhvacPISensorDescription(
        key="buffer_total",
        translation_key="buffer_total",
        value_fn=lambda t, c: _active_obs_buffer(t, c).total,
        device_class=None,
        native_unit_of_measurement=None,
        state_class=SensorStateClass.MEASUREMENT,
        entity_category=EntityCategory.DIAGNOSTIC,
        suggested_display_precision=0,
    ),
    TasmotaIrhvacPISensorDescription(
        key="buffer_oldest_age_hours",
        translation_key="buffer_oldest_age_hours",
        value_fn=lambda t, c: _active_obs_buffer(t, c).oldest_age_hours,
        device_class=SensorDeviceClass.DURATION,
        native_unit_of_measurement=UnitOfTime.HOURS,
        state_class=SensorStateClass.MEASUREMENT,
        entity_category=EntityCategory.DIAGNOSTIC,
        suggested_display_precision=1,
    ),
    TasmotaIrhvacPISensorDescription(
        key="buffer_leverage_max",
        translation_key="buffer_leverage_max",
        value_fn=lambda t, c: _active_obs_buffer(t, c).leverage_max,
        device_class=None,
        native_unit_of_measurement=None,
        state_class=SensorStateClass.MEASUREMENT,
        entity_category=EntityCategory.DIAGNOSTIC,
        suggested_display_precision=4,
    ),
    TasmotaIrhvacPISensorDescription(
        key="batch_outliers_excluded",
        translation_key="batch_outliers_excluded",
        value_fn=lambda t, c: (
            t.batch_learning.n_outliers_excluded
            if t.batch_learning is not None else None
        ),
        device_class=None,
        native_unit_of_measurement=None,
        state_class=SensorStateClass.MEASUREMENT,
        entity_category=EntityCategory.DIAGNOSTIC,
        suggested_display_precision=0,
    ),
    TasmotaIrhvacPISensorDescription(
        key="tau_estimate",
        translation_key="tau_estimate",
        value_fn=lambda t, c: t.tau_estimate,
        device_class=SensorDeviceClass.DURATION,
        native_unit_of_measurement=UnitOfTime.MINUTES,
        state_class=SensorStateClass.MEASUREMENT,
        entity_category=EntityCategory.DIAGNOSTIC,
        suggested_display_precision=1,
    ),
)


async def async_setup_entry(
    hass: HomeAssistant,
    entry: ConfigEntry,
    async_add_entities: AddEntitiesCallback,
) -> None:
    """Set up PI sensor entities from a config entry."""
    climate_entity = hass.data.get(DATA_KEY, {}).get(entry.entry_id)
    if climate_entity is None:
        return

    if not climate_entity._pi:
        return
    if not climate_entity._pi.is_active:
        return

    coordinator = climate_entity.coordinator
    if coordinator is None:  # pragma: no cover — unreachable: PI-enabled entities always have a coordinator
        return

    sensors: list[SensorEntity] = [
        TasmotaIrhvacPISensor(
            coordinator=coordinator,
            climate_entity=climate_entity,
            description=desc,
        )
        for desc in PI_SENSOR_DESCRIPTIONS
    ]
    sensors.append(
        TasmotaIrhvacHealthSensor(
            coordinator=coordinator, climate_entity=climate_entity,
        )
    )
    sensors.append(
        TasmotaIrhvacLearningSensor(
            coordinator=coordinator, climate_entity=climate_entity,
        )
    )
    sensors.append(
        TasmotaIrhvacGreyboxSensor(
            coordinator=coordinator, climate_entity=climate_entity,
        )
    )
    async_add_entities(sensors)


class TasmotaIrhvacPISensor(
    CoordinatorEntity[TasmotaIRHVACCoordinator], SensorEntity,
):
    """Sensor that mirrors a PI controller value via the coordinator."""

    _attr_has_entity_name = True
    entity_description: TasmotaIrhvacPISensorDescription

    def __init__(
        self,
        coordinator: TasmotaIRHVACCoordinator,
        climate_entity: TasmotaIrhvac,
        description: TasmotaIrhvacPISensorDescription,
    ) -> None:
        """Initialize the PI sensor."""
        super().__init__(coordinator)
        self.entity_description = description
        self._climate = climate_entity
        self._attr_unique_id = f"{climate_entity.unique_id}_{description.key}"

    @property
    def device_info(self) -> DeviceInfo:
        """Return device info to group sensor with climate entity."""
        return self._climate.device_info

    @property
    def native_value(self) -> float | int | str | None:
        """Read current value from the published tick snapshot.

        Reads ``coordinator.data`` (the latest ``TickOutput``) via the
        descriptor's ``value_fn`` — the same tick-first path the
        health/learning/greybox sensors use. The coordinator rebuilds and
        republishes the snapshot from live controller state on every tick
        and off-tick state-write (``fire_dispatcher``), so the value is
        current whenever HA samples it.
        """
        pi = self._climate._pi
        if pi is None:
            return None
        return self.entity_description.value_fn(self.coordinator.data, self._climate)

    @property
    def available(self) -> bool:
        """Sensor is available when the climate entity is available."""
        return bool(self._climate.available)


class TasmotaIrhvacHealthSensor(
    CoordinatorEntity[TasmotaIRHVACCoordinator], SensorEntity,
):
    """Sensor that evaluates PI controller health status.

    Reads typed `coordinator.data.health` for state; falls back to the
    legacy getter for the rich attribute set (which already reads from
    `last_tick` since Stage 5c).
    """

    _attr_has_entity_name = True
    _attr_device_class = SensorDeviceClass.ENUM
    _attr_options = ["OK", "Warning", "Critical", "Disabled"]
    _attr_translation_key = "health"
    _attr_entity_category = EntityCategory.DIAGNOSTIC

    def __init__(
        self,
        coordinator: TasmotaIRHVACCoordinator,
        climate_entity: TasmotaIrhvac,
    ) -> None:
        """Initialize the health sensor."""
        super().__init__(coordinator)
        self._climate = climate_entity
        self._attr_unique_id = f"{climate_entity.unique_id}_health"

    @property
    def device_info(self) -> DeviceInfo:
        """Return device info to group sensor with climate entity."""
        return self._climate.device_info

    @property
    def _pi(self) -> PIController | None:
        """Return the PI controller, narrowed from the union type."""
        from .pi import PIController
        pi = self._climate._pi
        return pi if isinstance(pi, PIController) else None

    @property
    def native_value(self) -> str | None:
        """Return current health state from the typed snapshot."""
        return self.coordinator.data.health.state

    @property
    def extra_state_attributes(self) -> dict[str, Any]:
        """Return health details as attributes."""
        pi = self._pi
        if pi is None:
            return {}
        status = pi.get_health_status()
        attrs = dict(status)
        # Join alerts as semicolon-separated string for HA display
        attrs["alerts"] = "; ".join(status["alerts"]) if status["alerts"] else ""
        return attrs

    @property
    def available(self) -> bool:
        """Sensor is available when the climate entity is available."""
        return bool(self._climate.available)


class TasmotaIrhvacGreyboxSensor(
    CoordinatorEntity[TasmotaIRHVACCoordinator], SensorEntity,
):
    """Sensor that reports grey-box model identification state."""

    _attr_has_entity_name = True
    _attr_device_class = SensorDeviceClass.ENUM
    _attr_options = ["Failed", "Learning", "Adequate", "Good", "Degraded"]
    _attr_translation_key = "greybox"
    _attr_entity_category = EntityCategory.DIAGNOSTIC

    def __init__(
        self,
        coordinator: TasmotaIRHVACCoordinator,
        climate_entity: TasmotaIrhvac,
    ) -> None:
        """Initialize the grey-box sensor."""
        super().__init__(coordinator)
        self._climate = climate_entity
        self._attr_unique_id = f"{climate_entity.unique_id}_greybox"

    @property
    def device_info(self) -> DeviceInfo:
        """Return device info to group sensor with climate entity."""
        return self._climate.device_info

    @property
    def _pi(self) -> PIController | None:
        """Return the PI controller, narrowed from the union type."""
        from .pi import PIController
        pi = self._climate._pi
        return pi if isinstance(pi, PIController) else None

    @property
    def native_value(self) -> str | None:
        """Return current grey-box model state from the typed snapshot."""
        return self.coordinator.data.greybox.state

    @property
    def extra_state_attributes(self) -> dict[str, Any]:
        """Return grey-box model details as attributes."""
        pi = self._pi
        if pi is None:
            return {}
        state = pi.get_greybox_state()
        attrs = dict(state)
        # Convert gate_details dict to semicolon-separated string for HA display.
        if "gate_details" in attrs and isinstance(attrs["gate_details"], dict):
            attrs["gate_details"] = "; ".join(
                f"{k}={v}" for k, v in attrs["gate_details"].items()
            )
        return attrs

    @property
    def available(self) -> bool:
        """Sensor is available when the climate entity is available."""
        return bool(self._climate.available)


class TasmotaIrhvacLearningSensor(
    CoordinatorEntity[TasmotaIRHVACCoordinator], SensorEntity,
):
    """Sensor that reports learning state of the PI controller."""

    _attr_has_entity_name = True
    _attr_device_class = SensorDeviceClass.ENUM
    _attr_options = ["Observing", "Learning", "Optimizing", "Optimized"]
    _attr_translation_key = "learning"
    _attr_entity_category = EntityCategory.DIAGNOSTIC

    def __init__(
        self,
        coordinator: TasmotaIRHVACCoordinator,
        climate_entity: TasmotaIrhvac,
    ) -> None:
        """Initialize the learning sensor."""
        super().__init__(coordinator)
        self._climate = climate_entity
        self._attr_unique_id = f"{climate_entity.unique_id}_learning"

    @property
    def device_info(self) -> DeviceInfo:
        """Return device info to group sensor with climate entity."""
        return self._climate.device_info

    @property
    def _pi(self) -> PIController | None:
        """Return the PI controller, narrowed from the union type."""
        from .pi import PIController
        pi = self._climate._pi
        return pi if isinstance(pi, PIController) else None

    @property
    def native_value(self) -> str | None:
        """Return current learning state from the typed snapshot."""
        return self.coordinator.data.learning.state

    @property
    def extra_state_attributes(self) -> dict[str, Any]:
        """Return learning details as attributes."""
        pi = self._pi
        if pi is None:
            return {}
        state = pi.get_learning_state()
        attrs = dict(state)
        attrs["frozen_features"] = ", ".join(state["frozen_features"]) if state["frozen_features"] else ""
        attrs["active_features"] = ", ".join(state["active_features"]) if state["active_features"] else ""
        return attrs

    @property
    def available(self) -> bool:
        """Sensor is available when the climate entity is available."""
        return bool(self._climate.available)
