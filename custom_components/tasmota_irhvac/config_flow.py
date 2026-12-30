"""Config flow for Tasmota IRHVAC integration."""

from __future__ import annotations

import logging
from typing import Any

import voluptuous as vol
from homeassistant import config_entries
from homeassistant.components.climate.const import (
    FAN_AUTO,
    FAN_DIFFUSE,
    FAN_FOCUS,
    FAN_HIGH,
    FAN_LOW,
    FAN_MEDIUM,
    FAN_MIDDLE,
    FAN_OFF,
    FAN_ON,
    HVACMode,
    PRESET_BOOST,
    PRESET_ECO,
    SWING_BOTH,
    SWING_HORIZONTAL,
    SWING_OFF,
    SWING_VERTICAL,
)
from homeassistant.config_entries import (
    ConfigEntry,
    ConfigSubentryFlow,
    OptionsFlowWithReload,
    SubentryFlowResult,
)
from homeassistant.const import (
    CONF_NAME,
    PRECISION_HALVES,
    PRECISION_TENTHS,
    PRECISION_WHOLE,
)
from homeassistant.core import callback
from homeassistant.helpers.selector import (
    BooleanSelector,
    EntitySelector,
    EntitySelectorConfig,
    NumberSelector,
    NumberSelectorConfig,
    NumberSelectorMode,
    SelectOptionDict,
    SelectSelector,
    SelectSelectorConfig,
    SelectSelectorMode,
    TextSelector,
)

from .vendors import KNOWN_VENDORS
from .const import (
    CONF_AVAILABILITY_TOPIC,
    CONF_AWAY_TEMP,
    CONF_BEEP,
    CONF_CELSIUS,
    CONF_CLEAN,
    CONF_COMMAND_TOPIC,
    CONF_IR_PROTOCOL_UNIT,
    CONF_ECONO,
    CONF_EXCLUSIVE_GROUP_VENDOR,
    CONF_FAN_LIST,
    CONF_FILTER,
    CONF_HUMIDITY_SENSOR,
    CONF_IGNORE_OFF_TEMP,
    CONF_INITIAL_OPERATION_MODE,
    CONF_KEEP_MODE,
    CONF_LIGHT,
    CONF_MAX_TEMP,
    CONF_MIN_TEMP,
    CONF_MODEL,
    CONF_MODES_LIST,
    CONF_MQTT_DELAY,
    CONF_POWER_SENSOR,
    CONF_PRECISION,
    CONF_PROTOCOL,
    CONF_QUIET,
    CONF_SLEEP,
    CONF_SPECIAL_MODE,
    CONF_STATE_TOPIC,
    CONF_STATE_TOPIC_2,
    CONF_SWING_LIST,
    CONF_SWINGH,
    CONF_SWINGV,
    CONF_TARGET_TEMP,
    CONF_TEMP_SENSOR,
    CONF_TEMP_STEP,
    CONF_TOGGLE_LIST,
    CONF_TURBO,
    CONF_VENDOR,
    CONF_OUTDOOR_TEMP_SENSOR,
    CONF_PI_DEADBAND,
    CONF_PI_ENABLED,
    CONF_PI_OUTDOOR_SEED_COOL,
    CONF_PI_OUTDOOR_SEED_HEAT,
    CONF_PI_OUTDOOR_SEED_CLAMP_MAX,
    CONF_PI_OUTDOOR_SEED_CLAMP_MIN,
    CONF_PI_KD,
    CONF_PI_KD_FILTER_N,
    CONF_PI_IMC_LAMBDA,
    CONF_PI_KI,
    CONF_PI_KP,
    CONF_PI_TICK_FALLBACK,
    CONF_PI_RESPONSE_LAG,
    CONF_PI_SENSOR_FILTER_TAU,
    CONF_PI_SETPOINT_HOLD,
    CONF_PI_SETPOINT_WEIGHT,
    CONF_PI_SMITH_ENABLED,
    CONF_PI_AUTO_PERTURB_ENABLED,
    CONF_PI_AUTO_PERTURB_WINDOW_START,
    CONF_PI_AUTO_PERTURB_WINDOW_END,
    CONF_PI_AUTO_PERTURB_RESEARCH_MODE,
    CONF_PI_BATCH_WLS_ENABLED,
    CONF_PI_FF_ENABLED,
    CONF_PI_INTERCEPT_SEED_COOL,
    CONF_PI_INTERCEPT_SEED_HEAT,
    CONF_PI_PLANT_ID_ENABLED,
    CONF_PI_HP_CAPACITY_PROFILE,
    CONF_PI_MODEL_INPUTS,
    CONF_SUPPLEMENTAL_AUTO_MODEL_INPUT,
    CONF_SUPPLEMENTAL_ENTITY,
    CONF_SUPPLEMENTAL_DELIVERING_ENTITY,
    CONF_SUPPLEMENTAL_FAILURE_ENTITY,
    CONF_SUPPLEMENTAL_FAILURE_THRESHOLD,
    CONF_SUPPLEMENTAL_NAME,
    CONF_SUPPLEMENTAL_RECOVERY_MARGIN,
    CONF_SUPPLEMENTAL_SEED_COOL,
    CONF_SUPPLEMENTAL_SEED_HEAT,
    DEFAULT_SUPPLEMENTAL_FAILURE_THRESHOLD,
    DEFAULT_SUPPLEMENTAL_RECOVERY_MARGIN,
    DEFAULT_SUPPLEMENTAL_SEED,
    SUBENTRY_MODEL_INPUT,
    SUBENTRY_SUPPLEMENTAL_SOURCE,
    DEFAULT_COMMAND_TOPIC,
    DEFAULT_CONF_BEEP,
    DEFAULT_CONF_CELSIUS,
    DEFAULT_CONF_CLEAN,
    DEFAULT_IR_PROTOCOL_UNIT,
    DEFAULT_CONF_ECONO,
    DEFAULT_CONF_FILTER,
    DEFAULT_CONF_KEEP_MODE,
    DEFAULT_CONF_LIGHT,
    DEFAULT_CONF_MODEL,
    DEFAULT_CONF_QUIET,
    DEFAULT_CONF_SLEEP,
    DEFAULT_CONF_TURBO,
    DEFAULT_IGNORE_OFF_TEMP,
    DEFAULT_MAX_TEMP,
    DEFAULT_PI_DEADBAND,
    DEFAULT_PI_ENABLED,
    DEFAULT_PI_BATCH_WLS_ENABLED,
    DEFAULT_PI_FF_ENABLED,
    DEFAULT_PI_INTERCEPT_SEED_COOL,
    DEFAULT_PI_INTERCEPT_SEED_HEAT,
    DEFAULT_PI_OUTDOOR_SEED_COOL,
    DEFAULT_PI_OUTDOOR_SEED_HEAT,
    DEFAULT_PI_PLANT_ID_ENABLED,
    DEFAULT_PI_HP_CAPACITY_PROFILE,
    DEFAULT_PI_OUTDOOR_SEED_CLAMP_MAX,
    DEFAULT_PI_OUTDOOR_SEED_CLAMP_MIN,
    DEFAULT_PI_KD,
    DEFAULT_PI_KD_FILTER_N,
    DEFAULT_PI_IMC_LAMBDA,
    DEFAULT_PI_KI,
    MIN_PI_KI,
    DEFAULT_PI_KP,
    DEFAULT_PI_TICK_FALLBACK,
    DEFAULT_PI_RESPONSE_LAG,
    DEFAULT_PI_SENSOR_FILTER_TAU,
    DEFAULT_PI_SETPOINT_HOLD,
    DEFAULT_PI_SETPOINT_WEIGHT,
    DEFAULT_PI_SMITH_ENABLED,
    DEFAULT_MIN_TEMP,
    DEFAULT_MQTT_DELAY,
    DEFAULT_NAME,
    DEFAULT_PRECISION,
    DEFAULT_STATE_TOPIC,
    DEFAULT_TARGET_TEMP,
    DOMAIN,
    HVAC_FAN_AUTO_MAX,
    HVAC_FAN_MAX,
    HVAC_FAN_MAX_HIGH,
    HVAC_FAN_MIN,
    HVAC_MODE_AUTO_FAN,
    HVAC_MODE_FAN_AUTO,
    HVAC_MODES,
    CONF_HAS_SET_H,
    CONF_HAS_SET_V,
    CONF_IR_ACTIONS,
    CONF_PRESET_MODES_LIST,
    PRESET_MIN_HEAT,
    TOGGLE_ALL_LIST,
)

_LOGGER = logging.getLogger(__name__)

# Keys stored in entry.data (connection/identity)
DATA_KEYS = {
    CONF_NAME,
    CONF_VENDOR,
    CONF_COMMAND_TOPIC,
    CONF_STATE_TOPIC,
    CONF_STATE_TOPIC_2,
    CONF_AVAILABILITY_TOPIC,
}

# All valid fan speed options (HA standard + Tasmota-specific)
ALL_FAN_SPEEDS = [
    FAN_ON, FAN_OFF, FAN_AUTO, FAN_LOW, FAN_MEDIUM, FAN_HIGH,
    FAN_MIDDLE, FAN_FOCUS, FAN_DIFFUSE,
    HVAC_FAN_MIN, HVAC_FAN_MAX,
    HVAC_FAN_MAX_HIGH, HVAC_FAN_AUTO_MAX,
]

# Default fan speed list
DEFAULT_FAN_LIST = [HVAC_FAN_AUTO_MAX, HVAC_FAN_MAX_HIGH, FAN_MEDIUM, HVAC_FAN_MIN]

# Default modes list
DEFAULT_MODES_LIST = [
    HVACMode.OFF, HVACMode.HEAT, HVACMode.COOL, HVACMode.DRY,
    HVACMode.FAN_ONLY, HVACMode.AUTO,
]

DEFAULT_SWING_LIST = [SWING_OFF, SWING_VERTICAL]

# Keys whose SelectSelector values need coercion from str to float
_FLOAT_KEYS = (CONF_PRECISION, CONF_TEMP_STEP)


# HP capacity profile dropdown options, sourced from the capacity_profiles
# registry. Captured at module import time — the registry is immutable.
from .pi.capacity_profiles import available_profile_names as _available_profile_names
_AVAILABLE_HP_CAPACITY_PROFILES: tuple[str, ...] = _available_profile_names()


# Reusable selector configs
_ON_OFF_SELECTOR = SelectSelectorConfig(
    options=["off", "on"], mode=SelectSelectorMode.DROPDOWN
)

# IR protocol temperature unit — what unit the AC's IR protocol uses
_IR_TEMP_UNIT_OPTIONS: list[SelectOptionDict] = [
    SelectOptionDict(value="celsius", label="Celsius (°C)"),
    SelectOptionDict(value="fahrenheit", label="Fahrenheit (°F)"),
]
_IR_TEMP_UNIT_SELECTOR = SelectSelectorConfig(
    options=_IR_TEMP_UNIT_OPTIONS,
    mode=SelectSelectorMode.DROPDOWN,
)

_PRECISION_OPTIONS: list[SelectOptionDict] = [
    SelectOptionDict(value=str(PRECISION_TENTHS), label="0.1"),
    SelectOptionDict(value=str(PRECISION_HALVES), label="0.5"),
    SelectOptionDict(value=str(PRECISION_WHOLE), label="1"),
]
_PRECISION_SELECTOR = SelectSelector(
    SelectSelectorConfig(
        options=_PRECISION_OPTIONS,
        mode=SelectSelectorMode.DROPDOWN,
    )
)

_TEMP_STEP_OPTIONS: list[SelectOptionDict] = [
    SelectOptionDict(value=str(PRECISION_HALVES), label="0.5"),
    SelectOptionDict(value=str(PRECISION_WHOLE), label="1"),
    SelectOptionDict(value="2.0", label="2"),
]
_TEMP_STEP_SELECTOR = SelectSelector(
    SelectSelectorConfig(
        options=_TEMP_STEP_OPTIONS,
        mode=SelectSelectorMode.DROPDOWN,
    )
)


def _coerce_floats(data: dict[str, Any]) -> dict[str, Any]:
    """Coerce SelectSelector string values to float for numeric keys."""
    for key in _FLOAT_KEYS:
        if key in data and isinstance(data[key], str):
            data[key] = float(data[key])
    return data


def _stringify_for_ui(data: dict[str, Any] | Any) -> dict[str, Any]:
    """Convert stored float values to strings for SelectSelector suggested values."""
    out = dict(data)
    for key in _FLOAT_KEYS:
        if key in out and not isinstance(out[key], str):
            val = out[key]
            # SelectSelector options use "1" not "1.0" — strip trailing .0
            if isinstance(val, float) and val == int(val):
                out[key] = str(int(val))
            else:
                out[key] = str(val)
    return out


# ---------------------------------------------------------------------------
# Options flow schemas (defined once, populated via add_suggested_values_to_schema)
# ---------------------------------------------------------------------------

OPTIONS_MQTT_SCHEMA = vol.Schema(
    {
        vol.Optional(CONF_MQTT_DELAY): NumberSelector(
            NumberSelectorConfig(min=0, max=30, step=0.1, mode=NumberSelectorMode.BOX)
        ),
    }
)

OPTIONS_TEMPERATURE_SCHEMA = vol.Schema(
    {
        vol.Optional(CONF_MIN_TEMP): NumberSelector(
            NumberSelectorConfig(min=0, max=120, step=1, mode=NumberSelectorMode.BOX)
        ),
        vol.Optional(CONF_MAX_TEMP): NumberSelector(
            NumberSelectorConfig(min=0, max=120, step=1, mode=NumberSelectorMode.BOX)
        ),
        vol.Optional(CONF_TARGET_TEMP): NumberSelector(
            NumberSelectorConfig(min=0, max=120, step=1, mode=NumberSelectorMode.BOX)
        ),
        vol.Optional(CONF_PRECISION): _PRECISION_SELECTOR,
        vol.Optional(CONF_TEMP_STEP): _TEMP_STEP_SELECTOR,
        vol.Optional(CONF_IR_PROTOCOL_UNIT): SelectSelector(_IR_TEMP_UNIT_SELECTOR),
        vol.Optional(CONF_AWAY_TEMP): NumberSelector(
            NumberSelectorConfig(min=0, max=120, step=1, mode=NumberSelectorMode.BOX)
        ),
        vol.Optional(CONF_IGNORE_OFF_TEMP): BooleanSelector(),
    }
)

OPTIONS_MODES_SCHEMA = vol.Schema(
    {
        vol.Optional(CONF_MODES_LIST): SelectSelector(
            SelectSelectorConfig(
                options=HVAC_MODES, multiple=True, mode=SelectSelectorMode.DROPDOWN
            )
        ),
        vol.Optional(CONF_FAN_LIST): SelectSelector(
            SelectSelectorConfig(
                options=ALL_FAN_SPEEDS, multiple=True, mode=SelectSelectorMode.DROPDOWN
            )
        ),
        vol.Optional(CONF_SWING_LIST): SelectSelector(
            SelectSelectorConfig(
                options=[SWING_OFF, SWING_VERTICAL, SWING_HORIZONTAL, SWING_BOTH],
                multiple=True,
                mode=SelectSelectorMode.DROPDOWN,
            )
        ),
        vol.Optional(CONF_INITIAL_OPERATION_MODE): SelectSelector(
            SelectSelectorConfig(
                options=HVAC_MODES, mode=SelectSelectorMode.DROPDOWN
            )
        ),
        vol.Optional(CONF_KEEP_MODE): BooleanSelector(),
    }
)

OPTIONS_DEFAULTS_SCHEMA = vol.Schema(
    {
        vol.Optional(CONF_QUIET): SelectSelector(_ON_OFF_SELECTOR),
        vol.Optional(CONF_TURBO): SelectSelector(_ON_OFF_SELECTOR),
        vol.Optional(CONF_ECONO): SelectSelector(_ON_OFF_SELECTOR),
        vol.Optional(CONF_MODEL): TextSelector(),
        vol.Optional(CONF_LIGHT): SelectSelector(_ON_OFF_SELECTOR),
        vol.Optional(CONF_FILTER): SelectSelector(_ON_OFF_SELECTOR),
        vol.Optional(CONF_CLEAN): SelectSelector(_ON_OFF_SELECTOR),
        vol.Optional(CONF_BEEP): SelectSelector(_ON_OFF_SELECTOR),
        vol.Optional(CONF_SLEEP): TextSelector(),
        vol.Optional(CONF_SWINGV): SelectSelector(
            SelectSelectorConfig(
                options=["off", "auto", "highest", "high", "middle", "low", "lowest"],
                mode=SelectSelectorMode.DROPDOWN,
            )
        ),
        vol.Optional(CONF_SWINGH): SelectSelector(
            SelectSelectorConfig(
                options=["off", "auto", "left max", "left", "middle", "right", "right max", "wide"],
                mode=SelectSelectorMode.DROPDOWN,
            )
        ),
    }
)

OPTIONS_SENSORS_SCHEMA = vol.Schema(
    {
        vol.Optional(CONF_TEMP_SENSOR): EntitySelector(
            EntitySelectorConfig(domain="sensor")
        ),
        vol.Optional(CONF_HUMIDITY_SENSOR): EntitySelector(
            EntitySelectorConfig(domain="sensor")
        ),
        vol.Optional(CONF_POWER_SENSOR): EntitySelector(
            EntitySelectorConfig(domain=["binary_sensor", "sensor"])
        ),
    }
)

OPTIONS_ADVANCED_SCHEMA = vol.Schema(
    {
        vol.Optional(CONF_TOGGLE_LIST): SelectSelector(
            SelectSelectorConfig(
                options=TOGGLE_ALL_LIST,
                multiple=True,
                mode=SelectSelectorMode.DROPDOWN,
            )
        ),
        vol.Optional(CONF_SPECIAL_MODE): SelectSelector(
            SelectSelectorConfig(
                options=["", "auto", "cool", "dry", "fan_only", "heat", "off"],
                mode=SelectSelectorMode.DROPDOWN,
            )
        ),
    }
)

OPTIONS_PI_GAINS_SCHEMA = vol.Schema(
    {
        vol.Optional(CONF_PI_ENABLED, default=DEFAULT_PI_ENABLED): BooleanSelector(),
        vol.Optional(CONF_PI_KP, default=DEFAULT_PI_KP): NumberSelector(
            NumberSelectorConfig(min=0, max=20, step=0.1, mode=NumberSelectorMode.BOX)
        ),
        vol.Optional(CONF_PI_KI, default=DEFAULT_PI_KI): NumberSelector(
            NumberSelectorConfig(min=MIN_PI_KI, max=5, step=0.01, mode=NumberSelectorMode.BOX)
        ),
        vol.Optional(CONF_PI_KD, default=DEFAULT_PI_KD): NumberSelector(
            NumberSelectorConfig(min=0, max=10, step=0.1, mode=NumberSelectorMode.BOX)
        ),
        vol.Optional(CONF_PI_KD_FILTER_N, default=DEFAULT_PI_KD_FILTER_N): NumberSelector(
            NumberSelectorConfig(min=1, max=20, step=1, mode=NumberSelectorMode.BOX)
        ),
        vol.Optional(CONF_PI_DEADBAND, default=DEFAULT_PI_DEADBAND): NumberSelector(
            NumberSelectorConfig(min=0, max=10, step=0.1, unit_of_measurement="°C", mode=NumberSelectorMode.BOX)
        ),
    }
)

OPTIONS_PI_SEEDS_SCHEMA = vol.Schema(
    {
        vol.Optional(CONF_OUTDOOR_TEMP_SENSOR): EntitySelector(
            EntitySelectorConfig(domain="sensor")
        ),
        vol.Optional(CONF_PI_OUTDOOR_SEED_HEAT, default=DEFAULT_PI_OUTDOOR_SEED_HEAT): NumberSelector(
            NumberSelectorConfig(min=0, max=5, step=0.01, mode=NumberSelectorMode.BOX)
        ),
        vol.Optional(CONF_PI_OUTDOOR_SEED_COOL, default=DEFAULT_PI_OUTDOOR_SEED_COOL): NumberSelector(
            NumberSelectorConfig(min=0, max=5, step=0.01, mode=NumberSelectorMode.BOX)
        ),
        vol.Optional(CONF_PI_INTERCEPT_SEED_HEAT, default=DEFAULT_PI_INTERCEPT_SEED_HEAT): NumberSelector(
            NumberSelectorConfig(min=-5, max=5, step=0.1, mode=NumberSelectorMode.BOX)
        ),
        vol.Optional(CONF_PI_INTERCEPT_SEED_COOL, default=DEFAULT_PI_INTERCEPT_SEED_COOL): NumberSelector(
            NumberSelectorConfig(min=-5, max=5, step=0.1, mode=NumberSelectorMode.BOX)
        ),
        vol.Optional(CONF_PI_OUTDOOR_SEED_CLAMP_MIN, default=DEFAULT_PI_OUTDOOR_SEED_CLAMP_MIN): NumberSelector(
            NumberSelectorConfig(min=0, max=10, step=0.1, mode=NumberSelectorMode.BOX)
        ),
        vol.Optional(CONF_PI_OUTDOOR_SEED_CLAMP_MAX, default=DEFAULT_PI_OUTDOOR_SEED_CLAMP_MAX): NumberSelector(
            NumberSelectorConfig(min=0, max=10, step=0.1, mode=NumberSelectorMode.BOX)
        ),
    }
)

OPTIONS_PI_TIMING_SCHEMA = vol.Schema(
    {
        vol.Optional(CONF_PI_TICK_FALLBACK, default=DEFAULT_PI_TICK_FALLBACK): NumberSelector(
            NumberSelectorConfig(min=60, max=3600, step=60, mode=NumberSelectorMode.BOX)
        ),
        # CONF_PI_TAU_ESTIMATE is deprecated and no longer surfaced in the UI.
        # Existing entries preserve their value; new installs use internal
        # τ seeds (DEFAULT_TAU_FAST_SEED / DEFAULT_TAU_SLOW_SEED).
        vol.Optional(CONF_PI_RESPONSE_LAG, default=DEFAULT_PI_RESPONSE_LAG): NumberSelector(
            NumberSelectorConfig(min=0, max=60, step=1, unit_of_measurement="min", mode=NumberSelectorMode.BOX)
        ),
        vol.Optional(CONF_PI_IMC_LAMBDA, default=DEFAULT_PI_IMC_LAMBDA): NumberSelector(
            NumberSelectorConfig(min=0, max=300, step=5, unit_of_measurement="min", mode=NumberSelectorMode.BOX)
        ),
        vol.Optional(CONF_PI_SENSOR_FILTER_TAU, default=DEFAULT_PI_SENSOR_FILTER_TAU): NumberSelector(
            NumberSelectorConfig(min=0, max=600, step=10, unit_of_measurement="s", mode=NumberSelectorMode.BOX)
        ),
        vol.Optional(CONF_PI_SETPOINT_HOLD, default=DEFAULT_PI_SETPOINT_HOLD): NumberSelector(
            NumberSelectorConfig(min=0, max=3600, step=60, unit_of_measurement="s", mode=NumberSelectorMode.BOX)
        ),
    }
)

OPTIONS_PI_ADVANCED_SCHEMA = vol.Schema(
    {
        vol.Optional(CONF_PI_SETPOINT_WEIGHT, default=DEFAULT_PI_SETPOINT_WEIGHT): NumberSelector(
            NumberSelectorConfig(min=0, max=1, step=0.05, mode=NumberSelectorMode.BOX)
        ),
        vol.Optional(CONF_PI_SMITH_ENABLED, default=DEFAULT_PI_SMITH_ENABLED): BooleanSelector(),
        vol.Optional(CONF_PI_AUTO_PERTURB_ENABLED, default=False): BooleanSelector(),
        vol.Optional(CONF_PI_AUTO_PERTURB_WINDOW_START): NumberSelector(
            NumberSelectorConfig(min=0, max=23, step=1, mode=NumberSelectorMode.BOX)
        ),
        vol.Optional(CONF_PI_AUTO_PERTURB_WINDOW_END): NumberSelector(
            NumberSelectorConfig(min=0, max=23, step=1, mode=NumberSelectorMode.BOX)
        ),
        vol.Optional(CONF_PI_AUTO_PERTURB_RESEARCH_MODE, default=False): BooleanSelector(),
        vol.Optional(
            CONF_PI_HP_CAPACITY_PROFILE,
            default=DEFAULT_PI_HP_CAPACITY_PROFILE,
        ): SelectSelector(
            SelectSelectorConfig(
                # Profile names come from the capacity_profiles registry. If a
                # user picks an unrecognized name (e.g. via YAML import from an
                # older config), the greybox dispatcher silently falls back to
                # "unknown" — see capacity_profiles.get_profile.
                options=list(_AVAILABLE_HP_CAPACITY_PROFILES),
                mode=SelectSelectorMode.DROPDOWN,
            )
        ),
    }
)


# ---------------------------------------------------------------------------
# Config flow
# ---------------------------------------------------------------------------

class TasmotaIrhvacConfigFlow(config_entries.ConfigFlow, domain=DOMAIN):
    """Handle a config flow for Tasmota IRHVAC."""

    VERSION = 1
    MINOR_VERSION = 12  # v1.12: PI re-tune, tick_fallback rename (supersedes legacy v1.11)

    @classmethod
    @callback
    def async_get_supported_subentry_types(
        cls, config_entry: ConfigEntry
    ) -> dict[str, type[ConfigSubentryFlow]]:
        """Return subentry types supported by this config entry."""
        return {
            SUBENTRY_MODEL_INPUT: ModelInputSubentryFlow,
            SUBENTRY_SUPPLEMENTAL_SOURCE: SupplementalSourceSubentryFlow,
        }

    def __init__(self) -> None:
        """Initialize the config flow."""
        self._user_input: dict[str, Any] = {}

    async def async_step_user(
        self, user_input: dict[str, Any] | None = None
    ) -> config_entries.ConfigFlowResult:
        """Step 1: Device Setup."""
        errors: dict[str, str] = {}

        if user_input is not None:
            vendor = user_input.get(CONF_VENDOR, "")
            if not vendor:
                errors[CONF_VENDOR] = "vendor_required"
            else:
                self._user_input.update(user_input)
                return await self.async_step_climate()

        return self.async_show_form(
            step_id="user",
            data_schema=vol.Schema(
                {
                    vol.Required(CONF_NAME, default=DEFAULT_NAME): TextSelector(),
                    vol.Required(CONF_VENDOR): SelectSelector(
                        SelectSelectorConfig(
                            options=KNOWN_VENDORS,
                            mode=SelectSelectorMode.DROPDOWN,
                            custom_value=True,
                            sort=True,
                        )
                    ),
                    vol.Required(
                        CONF_COMMAND_TOPIC, default="cmnd/your_device/irhvac"
                    ): TextSelector(),
                    vol.Required(
                        CONF_STATE_TOPIC, default="tele/your_device/RESULT"
                    ): TextSelector(),
                    vol.Optional(CONF_STATE_TOPIC_2): TextSelector(),
                    vol.Optional(CONF_AVAILABILITY_TOPIC): TextSelector(),
                    vol.Optional(
                        CONF_MQTT_DELAY, default=DEFAULT_MQTT_DELAY
                    ): NumberSelector(
                        NumberSelectorConfig(
                            min=0, max=30, step=0.1, mode=NumberSelectorMode.BOX
                        )
                    ),
                }
            ),
            errors=errors,
        )

    async def async_step_climate(
        self, user_input: dict[str, Any] | None = None
    ) -> config_entries.ConfigFlowResult:
        """Step 2: Climate Settings."""
        if user_input is not None:
            self._user_input.update(user_input)
            return await self.async_step_advanced()

        return self.async_show_form(
            step_id="climate",
            data_schema=vol.Schema(
                {
                    vol.Optional(
                        CONF_MIN_TEMP, default=DEFAULT_MIN_TEMP
                    ): NumberSelector(
                        NumberSelectorConfig(
                            min=0, max=50, step=1, mode=NumberSelectorMode.BOX
                        )
                    ),
                    vol.Optional(
                        CONF_MAX_TEMP, default=DEFAULT_MAX_TEMP
                    ): NumberSelector(
                        NumberSelectorConfig(
                            min=0, max=50, step=1, mode=NumberSelectorMode.BOX
                        )
                    ),
                    vol.Optional(
                        CONF_TARGET_TEMP, default=DEFAULT_TARGET_TEMP
                    ): NumberSelector(
                        NumberSelectorConfig(
                            min=0, max=50, step=1, mode=NumberSelectorMode.BOX
                        )
                    ),
                    vol.Optional(
                        CONF_PRECISION, default=str(DEFAULT_PRECISION)
                    ): _PRECISION_SELECTOR,
                    vol.Optional(
                        CONF_TEMP_STEP, default=str(PRECISION_WHOLE)
                    ): _TEMP_STEP_SELECTOR,
                    vol.Optional(
                        CONF_IR_PROTOCOL_UNIT, default=DEFAULT_IR_PROTOCOL_UNIT
                    ): SelectSelector(_IR_TEMP_UNIT_SELECTOR),
                    vol.Optional(CONF_AWAY_TEMP): NumberSelector(
                        NumberSelectorConfig(
                            min=0, max=50, step=1, mode=NumberSelectorMode.BOX
                        )
                    ),
                    vol.Optional(
                        CONF_IGNORE_OFF_TEMP, default=DEFAULT_IGNORE_OFF_TEMP
                    ): BooleanSelector(),
                    vol.Optional(
                        CONF_MODES_LIST, default=DEFAULT_MODES_LIST
                    ): SelectSelector(
                        SelectSelectorConfig(
                            options=HVAC_MODES,
                            multiple=True,
                            mode=SelectSelectorMode.DROPDOWN,
                        )
                    ),
                    vol.Optional(
                        CONF_FAN_LIST, default=DEFAULT_FAN_LIST
                    ): SelectSelector(
                        SelectSelectorConfig(
                            options=ALL_FAN_SPEEDS,
                            multiple=True,
                            mode=SelectSelectorMode.DROPDOWN,
                        )
                    ),
                    vol.Optional(
                        CONF_SWING_LIST, default=DEFAULT_SWING_LIST
                    ): SelectSelector(
                        SelectSelectorConfig(
                            options=[SWING_OFF, SWING_VERTICAL, SWING_HORIZONTAL, SWING_BOTH],
                            multiple=True,
                            mode=SelectSelectorMode.DROPDOWN,
                        )
                    ),
                    vol.Optional(
                        CONF_INITIAL_OPERATION_MODE, default=HVACMode.OFF
                    ): SelectSelector(
                        SelectSelectorConfig(
                            options=HVAC_MODES,
                            mode=SelectSelectorMode.DROPDOWN,
                        )
                    ),
                    vol.Optional(
                        CONF_PRESET_MODES_LIST
                    ): SelectSelector(
                        SelectSelectorConfig(
                            options=[
                                PRESET_BOOST,
                                PRESET_ECO,
                                PRESET_MIN_HEAT,
                            ],
                            multiple=True,
                            mode=SelectSelectorMode.DROPDOWN,
                            custom_value=True,
                        )
                    ),
                    vol.Optional(
                        CONF_KEEP_MODE, default=DEFAULT_CONF_KEEP_MODE
                    ): BooleanSelector(),
                }
            ),
        )

    def _vendor_is_fujitsu(self) -> bool:
        """Check if the configured vendor is a Fujitsu model."""
        vendor: str = self._user_input.get(CONF_VENDOR, "")
        return vendor.upper().startswith("FUJITSU")

    async def async_step_advanced(
        self, user_input: dict[str, Any] | None = None
    ) -> config_entries.ConfigFlowResult:
        """Step 3: Advanced & Sensors."""
        if user_input is not None:
            self._user_input.update(user_input)
            if user_input.get(CONF_PI_ENABLED):
                return await self.async_step_pi_gains()
            return await self._create_entry()

        schema = vol.Schema(
            {
                vol.Optional(
                    CONF_QUIET, default=DEFAULT_CONF_QUIET
                ): SelectSelector(_ON_OFF_SELECTOR),
                vol.Optional(
                    CONF_TURBO, default=DEFAULT_CONF_TURBO
                ): SelectSelector(_ON_OFF_SELECTOR),
                vol.Optional(
                    CONF_ECONO, default=DEFAULT_CONF_ECONO
                ): SelectSelector(_ON_OFF_SELECTOR),
                vol.Optional(
                    CONF_MODEL, default=DEFAULT_CONF_MODEL
                ): TextSelector(),
                vol.Optional(
                    CONF_LIGHT, default=DEFAULT_CONF_LIGHT
                ): SelectSelector(_ON_OFF_SELECTOR),
                vol.Optional(
                    CONF_FILTER, default=DEFAULT_CONF_FILTER
                ): SelectSelector(_ON_OFF_SELECTOR),
                vol.Optional(
                    CONF_CLEAN, default=DEFAULT_CONF_CLEAN
                ): SelectSelector(_ON_OFF_SELECTOR),
                vol.Optional(
                    CONF_BEEP, default=DEFAULT_CONF_BEEP
                ): SelectSelector(_ON_OFF_SELECTOR),
                vol.Optional(
                    CONF_SLEEP, default=DEFAULT_CONF_SLEEP
                ): TextSelector(),
                vol.Optional(CONF_SWINGV): SelectSelector(
                    SelectSelectorConfig(
                        options=["off", "auto", "highest", "high", "middle", "low", "lowest"],
                        mode=SelectSelectorMode.DROPDOWN,
                    )
                ),
                vol.Optional(CONF_SWINGH): SelectSelector(
                    SelectSelectorConfig(
                        options=["off", "auto", "left max", "left", "middle", "right", "right max", "wide"],
                        mode=SelectSelectorMode.DROPDOWN,
                    )
                ),
                vol.Optional(
                    CONF_TOGGLE_LIST, default=[]
                ): SelectSelector(
                    SelectSelectorConfig(
                        options=TOGGLE_ALL_LIST,
                        multiple=True,
                        mode=SelectSelectorMode.DROPDOWN,
                    )
                ),
                vol.Optional(
                    CONF_SPECIAL_MODE, default=""
                ): SelectSelector(
                    SelectSelectorConfig(
                        options=["", "auto", "cool", "dry", "fan_only", "heat", "off"],
                        mode=SelectSelectorMode.DROPDOWN,
                    )
                ),
                vol.Optional(CONF_TEMP_SENSOR): EntitySelector(
                    EntitySelectorConfig(domain="sensor")
                ),
                vol.Optional(CONF_HUMIDITY_SENSOR): EntitySelector(
                    EntitySelectorConfig(domain="sensor")
                ),
                vol.Optional(CONF_POWER_SENSOR): EntitySelector(
                    EntitySelectorConfig(domain=["binary_sensor", "sensor"])
                ),
                vol.Optional(
                    CONF_PI_ENABLED, default=DEFAULT_PI_ENABLED
                ): BooleanSelector(),
            }
        )
        # Vane buttons only apply to Fujitsu (hardcoded IR codes)
        if self._vendor_is_fujitsu():
            schema = schema.extend({
                vol.Optional(
                    CONF_HAS_SET_V, default=False
                ): BooleanSelector(),
                vol.Optional(
                    CONF_HAS_SET_H, default=False
                ): BooleanSelector(),
            })
        return self.async_show_form(step_id="advanced", data_schema=schema)

    async def async_step_pi_gains(
        self, user_input: dict[str, Any] | None = None
    ) -> config_entries.ConfigFlowResult:
        """PI setup step 1: PID gains & deadband."""
        if user_input is not None:
            self._user_input.update(user_input)
            return await self.async_step_pi_seeds()

        # Reuse options schema minus pi_enabled (already set in advanced step)
        schema = vol.Schema(
            {k: v for k, v in OPTIONS_PI_GAINS_SCHEMA.schema.items()
             if str(k) != CONF_PI_ENABLED}
        )
        return self.async_show_form(step_id="pi_gains", data_schema=schema)

    async def async_step_pi_seeds(
        self, user_input: dict[str, Any] | None = None
    ) -> config_entries.ConfigFlowResult:
        """PI setup step 2: Feed-forward seeds."""
        if user_input is not None:
            self._user_input.update(user_input)
            return await self.async_step_pi_timing()

        return self.async_show_form(
            step_id="pi_seeds", data_schema=OPTIONS_PI_SEEDS_SCHEMA
        )

    async def async_step_pi_timing(
        self, user_input: dict[str, Any] | None = None
    ) -> config_entries.ConfigFlowResult:
        """PI setup step 3: Timing & filtering."""
        if user_input is not None:
            self._user_input.update(user_input)
            return await self.async_step_pi_advanced()

        return self.async_show_form(
            step_id="pi_timing", data_schema=OPTIONS_PI_TIMING_SCHEMA
        )

    async def async_step_pi_advanced(
        self, user_input: dict[str, Any] | None = None
    ) -> config_entries.ConfigFlowResult:
        """PI setup step 4: Advanced PI settings."""
        if user_input is not None:
            self._user_input.update(user_input)
            return await self._create_entry()

        return self.async_show_form(
            step_id="pi_advanced", data_schema=OPTIONS_PI_ADVANCED_SCHEMA
        )

    async def _create_entry(self) -> config_entries.ConfigFlowResult:
        """Create the config entry from accumulated user input."""
        vendor = self._user_input.get(CONF_VENDOR, "")
        topic = self._user_input.get(CONF_COMMAND_TOPIC, "")

        await self.async_set_unique_id(f"{vendor}_{topic}")
        self._abort_if_unique_id_configured()

        data = {k: v for k, v in self._user_input.items() if k in DATA_KEYS}
        options = _coerce_floats(
            {k: v for k, v in self._user_input.items() if k not in DATA_KEYS}
        )

        return self.async_create_entry(
            title=data.get(CONF_NAME, DEFAULT_NAME),
            data=data,
            options=options,
        )

    async def async_step_import(
        self, import_data: dict[str, Any]
    ) -> config_entries.ConfigFlowResult:
        """Handle YAML import."""
        # Normalize protocol -> vendor
        if CONF_PROTOCOL in import_data and CONF_VENDOR not in import_data:
            import_data[CONF_VENDOR] = import_data.pop(CONF_PROTOCOL)

        # Handle the old state_topic + "_2" key
        # NOTE: old_key == CONF_STATE_TOPIC_2 ("state_topic_2"), so this condition
        # is always False. Dead code from upstream — kept for compatibility.
        old_key = CONF_STATE_TOPIC + "_2"
        if old_key in import_data and CONF_STATE_TOPIC_2 not in import_data:  # pragma: no cover
            import_data[CONF_STATE_TOPIC_2] = import_data.pop(old_key)

        vendor = import_data.get(CONF_VENDOR, "")
        topic = import_data.get(CONF_COMMAND_TOPIC, "")
        await self.async_set_unique_id(f"{vendor}_{topic}")
        self._abort_if_unique_id_configured()

        data = {k: v for k, v in import_data.items() if k in DATA_KEYS}
        options = _coerce_floats(
            {k: v for k, v in import_data.items() if k not in DATA_KEYS}
        )

        return self.async_create_entry(
            title=data.get(CONF_NAME, DEFAULT_NAME),
            data=data,
            options=options,
        )

    async def async_step_reconfigure(
        self, user_input: dict[str, Any] | None = None
    ) -> config_entries.ConfigFlowResult:
        """Handle reconfiguration of connection/identity settings."""
        entry = self._get_reconfigure_entry()
        errors: dict[str, str] = {}

        if user_input is not None:
            vendor = user_input.get(CONF_VENDOR, "")
            if not vendor:
                errors[CONF_VENDOR] = "vendor_required"
            else:
                return self.async_update_reload_and_abort(
                    entry,
                    data={**entry.data, **user_input},
                )

        return self.async_show_form(
            step_id="reconfigure",
            data_schema=self.add_suggested_values_to_schema(
                vol.Schema(
                    {
                        vol.Required(CONF_NAME): TextSelector(),
                        vol.Required(CONF_VENDOR): SelectSelector(
                            SelectSelectorConfig(
                                options=KNOWN_VENDORS,
                                mode=SelectSelectorMode.DROPDOWN,
                                custom_value=True,
                                sort=True,
                            )
                        ),
                        vol.Required(CONF_COMMAND_TOPIC): TextSelector(),
                        vol.Required(CONF_STATE_TOPIC): TextSelector(),
                        vol.Optional(CONF_STATE_TOPIC_2): TextSelector(),
                        vol.Optional(CONF_AVAILABILITY_TOPIC): TextSelector(),
                    }
                ),
                entry.data,
            ),
            errors=errors,
        )

    @staticmethod
    @callback
    def async_get_options_flow(config_entry: ConfigEntry) -> TasmotaIrhvacOptionsFlow:
        """Get the options flow handler."""
        return TasmotaIrhvacOptionsFlow()


# ---------------------------------------------------------------------------
# Options flow
# ---------------------------------------------------------------------------

class TasmotaIrhvacOptionsFlow(OptionsFlowWithReload):
    """Handle options flow for Tasmota IRHVAC."""

    def _vendor_is_fujitsu(self) -> bool:
        """Check if the configured vendor is a Fujitsu model."""
        vendor: str = self.config_entry.data.get(CONF_VENDOR, "")
        return vendor.upper().startswith("FUJITSU")

    async def async_step_init(
        self, user_input: dict[str, Any] | None = None
    ) -> config_entries.ConfigFlowResult:
        """Show the options menu."""
        menu = [
            "mqtt",
            "temperature",
            "modes",
            "defaults",
            "sensors",
            "advanced_options",
            "pi_controller",
            "ir_actions",
        ]
        return self.async_show_menu(
            step_id="init",
            menu_options=menu,
        )

    async def async_step_mqtt(
        self, user_input: dict[str, Any] | None = None
    ) -> config_entries.ConfigFlowResult:
        """MQTT options."""
        if user_input is not None:
            return self.async_create_entry(
                data={**self.config_entry.options, **user_input}
            )

        return self.async_show_form(
            step_id="mqtt",
            data_schema=self.add_suggested_values_to_schema(
                OPTIONS_MQTT_SCHEMA, self.config_entry.options
            ),
        )

    async def async_step_temperature(
        self, user_input: dict[str, Any] | None = None
    ) -> config_entries.ConfigFlowResult:
        """Temperature options."""
        if user_input is not None:
            merged = _coerce_floats({**self.config_entry.options, **user_input})
            # Remove optional keys the user cleared (not in user_input)
            if CONF_AWAY_TEMP not in user_input:
                merged.pop(CONF_AWAY_TEMP, None)
            return self.async_create_entry(data=merged)

        return self.async_show_form(
            step_id="temperature",
            data_schema=self.add_suggested_values_to_schema(
                OPTIONS_TEMPERATURE_SCHEMA,
                _stringify_for_ui(self.config_entry.options),
            ),
        )

    async def async_step_modes(
        self, user_input: dict[str, Any] | None = None
    ) -> config_entries.ConfigFlowResult:
        """Mode options."""
        if user_input is not None:
            return self.async_create_entry(
                data={**self.config_entry.options, **user_input}
            )

        return self.async_show_form(
            step_id="modes",
            data_schema=self.add_suggested_values_to_schema(
                OPTIONS_MODES_SCHEMA, self.config_entry.options
            ),
        )

    async def async_step_defaults(
        self, user_input: dict[str, Any] | None = None
    ) -> config_entries.ConfigFlowResult:
        """Default values options."""
        if user_input is not None:
            return self.async_create_entry(
                data={**self.config_entry.options, **user_input}
            )

        return self.async_show_form(
            step_id="defaults",
            data_schema=self.add_suggested_values_to_schema(
                OPTIONS_DEFAULTS_SCHEMA, self.config_entry.options
            ),
        )

    async def async_step_sensors(
        self, user_input: dict[str, Any] | None = None
    ) -> config_entries.ConfigFlowResult:
        """Sensor entity options."""
        if user_input is not None:
            return self.async_create_entry(
                data={**self.config_entry.options, **user_input}
            )

        return self.async_show_form(
            step_id="sensors",
            data_schema=self.add_suggested_values_to_schema(
                OPTIONS_SENSORS_SCHEMA, self.config_entry.options
            ),
        )

    async def async_step_advanced_options(
        self, user_input: dict[str, Any] | None = None
    ) -> config_entries.ConfigFlowResult:
        """Advanced options."""
        if user_input is not None:
            return self.async_create_entry(
                data={**self.config_entry.options, **user_input}
            )

        schema = OPTIONS_ADVANCED_SCHEMA
        # Vane buttons only apply to Fujitsu (hardcoded IR codes)
        if self._vendor_is_fujitsu():
            schema = schema.extend({
                vol.Optional(
                    CONF_HAS_SET_V, default=False
                ): BooleanSelector(),
                vol.Optional(
                    CONF_HAS_SET_H, default=False
                ): BooleanSelector(),
            })
        return self.async_show_form(
            step_id="advanced_options",
            data_schema=self.add_suggested_values_to_schema(
                schema, self.config_entry.options
            ),
        )

    async def async_step_pi_controller(
        self, user_input: dict[str, Any] | None = None
    ) -> config_entries.ConfigFlowResult:
        """PI controller sub-menu."""
        return self.async_show_menu(
            step_id="pi_controller",
            menu_options=["pi_gains", "pi_seeds", "pi_timing", "pi_advanced"],
        )

    async def async_step_pi_gains(
        self, user_input: dict[str, Any] | None = None
    ) -> config_entries.ConfigFlowResult:
        """PI options: PID gains & deadband."""
        if user_input is not None:
            return self.async_create_entry(
                data={**self.config_entry.options, **user_input}
            )
        return self.async_show_form(
            step_id="pi_gains",
            data_schema=self.add_suggested_values_to_schema(
                OPTIONS_PI_GAINS_SCHEMA, self.config_entry.options
            ),
        )

    async def async_step_pi_seeds(
        self, user_input: dict[str, Any] | None = None
    ) -> config_entries.ConfigFlowResult:
        """PI options: Feed-forward seeds."""
        if user_input is not None:
            merged = {**self.config_entry.options, **user_input}
            # Clear optional entity if user removed it
            if CONF_OUTDOOR_TEMP_SENSOR not in user_input:
                merged.pop(CONF_OUTDOOR_TEMP_SENSOR, None)
            return self.async_create_entry(data=merged)
        return self.async_show_form(
            step_id="pi_seeds",
            data_schema=self.add_suggested_values_to_schema(
                OPTIONS_PI_SEEDS_SCHEMA, self.config_entry.options
            ),
        )

    async def async_step_pi_timing(
        self, user_input: dict[str, Any] | None = None
    ) -> config_entries.ConfigFlowResult:
        """PI options: Timing & filtering."""
        if user_input is not None:
            return self.async_create_entry(
                data={**self.config_entry.options, **user_input}
            )
        return self.async_show_form(
            step_id="pi_timing",
            data_schema=self.add_suggested_values_to_schema(
                OPTIONS_PI_TIMING_SCHEMA, self.config_entry.options
            ),
        )

    async def async_step_pi_advanced(
        self, user_input: dict[str, Any] | None = None
    ) -> config_entries.ConfigFlowResult:
        """PI options: Advanced settings."""
        if user_input is not None:
            merged = {**self.config_entry.options, **user_input}
            # Clear optional fields if user removed them
            for key in (CONF_PI_AUTO_PERTURB_WINDOW_START, CONF_PI_AUTO_PERTURB_WINDOW_END):
                if key not in user_input:
                    merged.pop(key, None)
            return self.async_create_entry(data=merged)
        return self.async_show_form(
            step_id="pi_advanced",
            data_schema=self.add_suggested_values_to_schema(
                OPTIONS_PI_ADVANCED_SCHEMA, self.config_entry.options
            ),
        )

    # ── Model Inputs — managed via subentries (ModelInputSubentryFlow) ──
    # ── IR Actions ────────────────────────────────────────────────────

    async def async_step_ir_actions(
        self, user_input: dict[str, Any] | None = None
    ) -> config_entries.ConfigFlowResult:
        """IR actions management menu."""
        actions = self.config_entry.options.get(CONF_IR_ACTIONS, [])
        menu = ["ir_actions_add"]
        if actions:
            menu.append("ir_actions_remove")
        return self.async_show_menu(
            step_id="ir_actions",
            menu_options=menu,
            description_placeholders={
                "count": str(len(actions)),
                "actions": ", ".join(a["name"] for a in actions) if actions else "none",
            },
        )

    async def async_step_ir_actions_add(
        self, user_input: dict[str, Any] | None = None
    ) -> config_entries.ConfigFlowResult:
        """Add a new IR action."""
        if user_input is not None:
            actions = list(self.config_entry.options.get(CONF_IR_ACTIONS, []))
            new_action = {
                "name": user_input["ir_action_name"],
                "type": user_input["ir_action_type"],
                "ir_code": user_input["ir_action_code"],
            }
            # Optional fields for presets
            if user_input.get("ir_action_exit_code"):
                new_action["exit_ir_code"] = user_input["ir_action_exit_code"]
            if user_input.get("ir_action_auto_clear"):
                new_action["auto_clear_seconds"] = int(user_input["ir_action_auto_clear"])
            if user_input.get("ir_action_pause_pi"):
                new_action["pause_pi"] = True

            actions.append(new_action)
            return self.async_create_entry(
                data={**self.config_entry.options, CONF_IR_ACTIONS: actions}
            )

        return self.async_show_form(
            step_id="ir_actions_add",
            data_schema=vol.Schema(
                {
                    vol.Required("ir_action_name"): TextSelector(),
                    vol.Required("ir_action_type", default="button"): SelectSelector(
                        SelectSelectorConfig(
                            options=["button", "preset"],
                            mode=SelectSelectorMode.DROPDOWN,
                        )
                    ),
                    vol.Required("ir_action_code"): TextSelector(),
                    vol.Optional("ir_action_exit_code"): TextSelector(),
                    vol.Optional("ir_action_auto_clear"): NumberSelector(
                        NumberSelectorConfig(
                            min=0, max=7200, step=60, mode=NumberSelectorMode.BOX
                        )
                    ),
                    vol.Optional("ir_action_pause_pi", default=False): BooleanSelector(),
                }
            ),
        )

    async def async_step_ir_actions_remove(
        self, user_input: dict[str, Any] | None = None
    ) -> config_entries.ConfigFlowResult:
        """Remove IR actions."""
        actions = list(self.config_entry.options.get(CONF_IR_ACTIONS, []))
        if user_input is not None:
            names_to_remove = set(user_input.get("ir_actions_to_remove", []))
            actions = [a for a in actions if a["name"] not in names_to_remove]
            return self.async_create_entry(
                data={**self.config_entry.options, CONF_IR_ACTIONS: actions}
            )

        action_names = [a["name"] for a in actions]
        if not action_names:  # pragma: no cover — menu hides remove when empty, defensive redirect
            return await self.async_step_ir_actions()

        return self.async_show_form(
            step_id="ir_actions_remove",
            data_schema=vol.Schema(
                {
                    vol.Required("ir_actions_to_remove"): SelectSelector(
                        SelectSelectorConfig(
                            options=action_names,
                            multiple=True,
                            mode=SelectSelectorMode.DROPDOWN,
                        )
                    ),
                }
            ),
        )


# ── Subentry Flows ────────────────────────────────────────────────────────


class ModelInputSubentryFlow(ConfigSubentryFlow):
    """Handle adding/editing a model input subentry."""

    async def async_step_user(
        self, user_input: dict[str, Any] | None = None
    ) -> SubentryFlowResult:
        """Add a new model input."""
        if user_input is not None:
            entity_id = user_input.get("entity_id", "")
            gate_entity = user_input.get("gate_entity", "")
            # Unique ID includes gate_entity so the same sensor can have
            # multiple model inputs with different gates (e.g., conductive
            # vs convective paths from same temp sensor).
            unique_id = f"{entity_id}|{gate_entity}" if gate_entity else entity_id
            entry = self._get_entry()
            for sub in entry.subentries.values():
                if (sub.subentry_type == SUBENTRY_MODEL_INPUT
                        and sub.unique_id == unique_id):
                    return self.async_abort(reason="already_configured")
            # Seeds and clamps are always in °C — no conversion needed.
            # They represent HP setpoint adjustments, not temperatures.
            return self.async_create_entry(
                title=user_input.get("name", "Model Input"),
                data=user_input,
                unique_id=unique_id,
            )

        return self.async_show_form(
            step_id="user",
            data_schema=vol.Schema(
                {
                    vol.Required("name"): TextSelector(),
                    vol.Required("entity_id"): EntitySelector(
                        EntitySelectorConfig(domain=["sensor", "binary_sensor", "input_boolean", "input_number", "climate"])
                    ),
                    vol.Optional("seed_heat", default=0.0): NumberSelector(
                        NumberSelectorConfig(min=-20, max=20, step=0.01, unit_of_measurement="°C", mode=NumberSelectorMode.BOX)
                    ),
                    vol.Optional("seed_cool", default=0.0): NumberSelector(
                        NumberSelectorConfig(min=-20, max=20, step=0.01, unit_of_measurement="°C", mode=NumberSelectorMode.BOX)
                    ),
                    vol.Optional("clamp_min"): NumberSelector(
                        NumberSelectorConfig(min=-50, max=50, step=0.1, unit_of_measurement="°C", mode=NumberSelectorMode.BOX)
                    ),
                    vol.Optional("clamp_max"): NumberSelector(
                        NumberSelectorConfig(min=-50, max=50, step=0.1, unit_of_measurement="°C", mode=NumberSelectorMode.BOX)
                    ),
                    vol.Optional("lag_tau", default=0): NumberSelector(
                        NumberSelectorConfig(min=0, max=7200, step=60, mode=NumberSelectorMode.BOX)
                    ),
                    vol.Optional("suppress_learning", default=False): BooleanSelector(),
                    vol.Optional("delta_from_room", default=False): BooleanSelector(),
                    vol.Optional("typical_value", default=0.5): NumberSelector(
                        NumberSelectorConfig(min=0.01, max=100, step=0.01, mode=NumberSelectorMode.BOX)
                    ),
                    vol.Optional("gate_entity"): EntitySelector(
                        EntitySelectorConfig(domain=["binary_sensor", "input_boolean", "switch"])
                    ),
                    vol.Optional("gate_invert", default=False): BooleanSelector(),
                    vol.Optional("input_role", default="other"): SelectSelector(
                        SelectSelectorConfig(
                            options=[
                                SelectOptionDict(value="solar", label="Solar Proxy"),
                                SelectOptionDict(value="heat_source", label="Heat Source"),
                                SelectOptionDict(value="adjacent_zone", label="Adjacent Zone"),
                                SelectOptionDict(value="other", label="Other"),
                            ],
                            mode=SelectSelectorMode.DROPDOWN,
                        )
                    ),
                    vol.Optional("input_enabled", default=True): BooleanSelector(),
                }
            ),
        )

    async def async_step_reconfigure(
        self, user_input: dict[str, Any] | None = None
    ) -> SubentryFlowResult:
        """Edit an existing model input."""
        subentry = self._get_reconfigure_subentry()

        if user_input is not None:
            # Seeds and clamps are in °C always — store as entered
            return self.async_update_reload_and_abort(
                self._get_entry(),
                subentry,
                data=user_input,
                title=user_input.get("name", subentry.title),
            )

        return self.async_show_form(
            step_id="reconfigure",
            data_schema=self.add_suggested_values_to_schema(
                vol.Schema(
                    {
                        vol.Required("name"): TextSelector(),
                        vol.Required("entity_id"): EntitySelector(
                            EntitySelectorConfig(domain=["sensor", "binary_sensor", "input_boolean", "input_number", "climate"])
                        ),
                        vol.Optional("seed_heat", default=0.0): NumberSelector(
                            NumberSelectorConfig(min=-20, max=20, step=0.01, unit_of_measurement="°C", mode=NumberSelectorMode.BOX)
                        ),
                        vol.Optional("seed_cool", default=0.0): NumberSelector(
                            NumberSelectorConfig(min=-20, max=20, step=0.01, unit_of_measurement="°C", mode=NumberSelectorMode.BOX)
                        ),
                        vol.Optional("clamp_min"): NumberSelector(
                            NumberSelectorConfig(min=-50, max=50, step=0.1, unit_of_measurement="°C", mode=NumberSelectorMode.BOX)
                        ),
                        vol.Optional("clamp_max"): NumberSelector(
                            NumberSelectorConfig(min=-50, max=50, step=0.1, unit_of_measurement="°C", mode=NumberSelectorMode.BOX)
                        ),
                        vol.Optional("lag_tau", default=0): NumberSelector(
                            NumberSelectorConfig(min=0, max=7200, step=60, mode=NumberSelectorMode.BOX)
                        ),
                        vol.Optional("suppress_learning", default=False): BooleanSelector(),
                        vol.Optional("delta_from_room", default=False): BooleanSelector(),
                        vol.Optional("typical_value", default=0.5): NumberSelector(
                            NumberSelectorConfig(min=0.01, max=100, step=0.01, mode=NumberSelectorMode.BOX)
                        ),
                        vol.Optional("gate_entity"): EntitySelector(
                            EntitySelectorConfig(domain=["binary_sensor", "input_boolean", "switch"])
                        ),
                        vol.Optional("gate_invert", default=False): BooleanSelector(),
                        vol.Optional("input_role", default="other"): SelectSelector(
                            SelectSelectorConfig(
                                options=[
                                    SelectOptionDict(value="solar", label="Solar Proxy"),
                                    SelectOptionDict(value="heat_source", label="Heat Source"),
                                    SelectOptionDict(value="adjacent_zone", label="Adjacent Zone"),
                                    SelectOptionDict(value="other", label="Other"),
                                ],
                                mode=SelectSelectorMode.DROPDOWN,
                            )
                        ),
                        vol.Optional("input_enabled", default=True): BooleanSelector(),
                    }
                ),
                dict(subentry.data),
            ),
        )


class SupplementalSourceSubentryFlow(ConfigSubentryFlow):
    """Handle adding/editing a supplemental heat source subentry."""

    async def async_step_user(
        self, user_input: dict[str, Any] | None = None
    ) -> SubentryFlowResult:
        """Add a new supplemental source."""
        if user_input is not None:
            entity_id = user_input.get(CONF_SUPPLEMENTAL_ENTITY, "")
            # Check for duplicate entity_id across supplemental subentries
            entry = self._get_entry()
            for sub in entry.subentries.values():
                if (sub.subentry_type == SUBENTRY_SUPPLEMENTAL_SOURCE
                        and sub.unique_id == entity_id):
                    return self.async_abort(reason="already_configured")
            # Seeds are in °C always — store as entered
            return self.async_create_entry(
                title=user_input.get(CONF_SUPPLEMENTAL_NAME, "Supplemental Source"),
                data=user_input,
                unique_id=entity_id,
            )

        return self.async_show_form(
            step_id="user",
            data_schema=vol.Schema(
                {
                    vol.Required(CONF_SUPPLEMENTAL_NAME): TextSelector(),
                    vol.Required(CONF_SUPPLEMENTAL_ENTITY): EntitySelector(
                        EntitySelectorConfig(domain=["climate"])
                    ),
                    vol.Optional(CONF_SUPPLEMENTAL_DELIVERING_ENTITY): EntitySelector(
                        EntitySelectorConfig(domain=["binary_sensor", "input_boolean"])
                    ),
                    vol.Optional(CONF_SUPPLEMENTAL_FAILURE_ENTITY): EntitySelector(
                        EntitySelectorConfig(domain=["binary_sensor", "input_boolean"])
                    ),
                    vol.Optional(
                        CONF_SUPPLEMENTAL_SEED_HEAT, default=DEFAULT_SUPPLEMENTAL_SEED
                    ): NumberSelector(
                        NumberSelectorConfig(min=-20, max=20, step=0.1, unit_of_measurement="°C", mode=NumberSelectorMode.BOX)
                    ),
                    vol.Optional(
                        CONF_SUPPLEMENTAL_SEED_COOL, default=DEFAULT_SUPPLEMENTAL_SEED
                    ): NumberSelector(
                        NumberSelectorConfig(min=-20, max=20, step=0.1, unit_of_measurement="°C", mode=NumberSelectorMode.BOX)
                    ),
                    vol.Optional(
                        CONF_SUPPLEMENTAL_FAILURE_THRESHOLD,
                        default=DEFAULT_SUPPLEMENTAL_FAILURE_THRESHOLD,
                    ): NumberSelector(
                        NumberSelectorConfig(min=60, max=7200, step=60, mode=NumberSelectorMode.BOX)
                    ),
                    vol.Optional(
                        CONF_SUPPLEMENTAL_RECOVERY_MARGIN,
                        default=DEFAULT_SUPPLEMENTAL_RECOVERY_MARGIN,
                    ): NumberSelector(
                        NumberSelectorConfig(min=0.1, max=3.0, step=0.1, unit_of_measurement="°C", mode=NumberSelectorMode.BOX)
                    ),
                    vol.Optional(
                        CONF_SUPPLEMENTAL_AUTO_MODEL_INPUT, default=True
                    ): BooleanSelector(),
                    vol.Optional("input_enabled", default=True): BooleanSelector(),
                }
            ),
        )

    async def async_step_reconfigure(
        self, user_input: dict[str, Any] | None = None
    ) -> SubentryFlowResult:
        """Edit an existing supplemental source."""
        subentry = self._get_reconfigure_subentry()

        if user_input is not None:
            data = dict(user_input)
            return self.async_update_reload_and_abort(
                self._get_entry(),
                subentry,
                data=data,
                title=data.get(CONF_SUPPLEMENTAL_NAME, subentry.title),
            )

        display_data = dict(subentry.data)

        return self.async_show_form(
            step_id="reconfigure",
            data_schema=self.add_suggested_values_to_schema(
                vol.Schema(
                    {
                        vol.Required(CONF_SUPPLEMENTAL_NAME): TextSelector(),
                        vol.Required(CONF_SUPPLEMENTAL_ENTITY): EntitySelector(
                            EntitySelectorConfig(domain=["climate"])
                        ),
                        vol.Optional(CONF_SUPPLEMENTAL_DELIVERING_ENTITY): EntitySelector(
                            EntitySelectorConfig(domain=["binary_sensor", "input_boolean"])
                        ),
                        vol.Optional(CONF_SUPPLEMENTAL_FAILURE_ENTITY): EntitySelector(
                            EntitySelectorConfig(domain=["binary_sensor", "input_boolean"])
                        ),
                        vol.Optional(
                            CONF_SUPPLEMENTAL_SEED_HEAT, default=DEFAULT_SUPPLEMENTAL_SEED
                        ): NumberSelector(
                            NumberSelectorConfig(min=-40, max=40, step=0.1, unit_of_measurement="°C", mode=NumberSelectorMode.BOX)
                        ),
                        vol.Optional(
                            CONF_SUPPLEMENTAL_SEED_COOL, default=DEFAULT_SUPPLEMENTAL_SEED
                        ): NumberSelector(
                            NumberSelectorConfig(min=-40, max=40, step=0.1, unit_of_measurement="°C", mode=NumberSelectorMode.BOX)
                        ),
                        vol.Optional(
                            CONF_SUPPLEMENTAL_FAILURE_THRESHOLD,
                            default=DEFAULT_SUPPLEMENTAL_FAILURE_THRESHOLD,
                        ): NumberSelector(
                            NumberSelectorConfig(min=60, max=7200, step=60, mode=NumberSelectorMode.BOX)
                        ),
                        vol.Optional(
                            CONF_SUPPLEMENTAL_RECOVERY_MARGIN,
                            default=DEFAULT_SUPPLEMENTAL_RECOVERY_MARGIN,
                        ): NumberSelector(
                            NumberSelectorConfig(min=0.1, max=3.0, step=0.1, unit_of_measurement="°C", mode=NumberSelectorMode.BOX)
                        ),
                        vol.Optional(
                            CONF_SUPPLEMENTAL_AUTO_MODEL_INPUT, default=True
                        ): BooleanSelector(),
                        vol.Optional("input_enabled", default=True): BooleanSelector(),
                    }
                ),
                dict(subentry.data),
            ),
        )
