"""Unit tests for ModelInputManager — no PIController or HA dependencies."""

import math

from custom_components.tasmota_irhvac.pi.model_input_manager import ModelInputManager


STOVE_INPUT = {
    "name": "Stove",
    "entity_id": "input_boolean.stove",
    "seed_heat": 3.0,
    "seed_cool": 0.0,
    "lag_tau": 0,
}


class TestLagFilters:
    """Tests for exponential lag filter update."""

    def test_lag_filter_with_tau(self):
        """Lag filter with tau > 0 applies exponential smoothing."""
        m_input = {**STOVE_INPUT, "lag_tau": 1800}  # 30 min in seconds
        mgr = ModelInputManager(model_inputs=[m_input], outdoor_temp_sensor=None)

        mgr.values[0] = 1.0
        mgr.filtered[0] = 0.0
        mgr.update_lag_filters(900)  # dt = 15 min (half of tau)

        # Should be partially ramped up (not 0 and not 1)
        assert 0.0 < mgr.filtered[0] < 1.0
        # Exact: 1 - exp(-900/1800) ≈ 0.3935
        expected = 1.0 - math.exp(-900 / 1800)
        assert abs(mgr.filtered[0] - expected) < 0.001

    def test_lag_filter_with_zero_tau(self):
        """Lag filter with tau=0 passes through raw value."""
        mgr = ModelInputManager(model_inputs=[STOVE_INPUT], outdoor_temp_sensor=None)

        mgr.values[0] = 1.0
        mgr.filtered[0] = 0.5
        mgr.update_lag_filters(900)

        assert mgr.filtered[0] == 1.0


class TestReadValues:
    """Tests for read_values with resolved entity states."""

    def test_empty_entity_id_skipped(self):
        """Model input with empty entity_id is skipped."""
        m_input = {**STOVE_INPUT, "entity_id": ""}
        mgr = ModelInputManager(model_inputs=[m_input], outdoor_temp_sensor=None)
        mgr.values[0] = 99.0

        mgr.read_values({})
        assert mgr.values[0] == 99.0  # Unchanged

    def test_unavailable_entity_keeps_last_value(self):
        """Unavailable entity keeps previous value."""
        mgr = ModelInputManager(model_inputs=[STOVE_INPUT], outdoor_temp_sensor=None)
        mgr.values[0] = 1.0

        mgr.read_values({"input_boolean.stove": ("unavailable", False, None)})
        assert mgr.values[0] == 1.0

    def test_missing_entity_keeps_last_value(self):
        """Entity not in states dict keeps previous value."""
        mgr = ModelInputManager(model_inputs=[STOVE_INPUT], outdoor_temp_sensor=None)
        mgr.values[0] = 0.5

        mgr.read_values({})  # Entity not present
        assert mgr.values[0] == 0.5

    def test_numeric_entity_parsed(self):
        """Numeric state string is parsed to float."""
        mgr = ModelInputManager(model_inputs=[STOVE_INPUT], outdoor_temp_sensor=None)
        mgr.read_values({"input_boolean.stove": ("23.5", True, None)})
        assert mgr.values[0] == 23.5

    def test_binary_entity_mapped(self):
        """Non-numeric state mapped: 'on'→1.0, 'off'→0.0."""
        mgr = ModelInputManager(model_inputs=[STOVE_INPUT], outdoor_temp_sensor=None)

        mgr.read_values({"input_boolean.stove": ("on", True, None)})
        assert mgr.values[0] == 1.0

        mgr.read_values({"input_boolean.stove": ("off", True, None)})
        assert mgr.values[0] == 0.0

    def test_climate_states_mapped(self):
        """Climate states like 'heat', 'cool' map to 1.0."""
        mgr = ModelInputManager(model_inputs=[STOVE_INPUT], outdoor_temp_sensor=None)
        for state in ("heat", "cool", "heating", "cooling", "burning"):
            mgr.read_values({"input_boolean.stove": (state, True, None)})
            assert mgr.values[0] == 1.0, f"'{state}' should map to 1.0"


class TestAnyUnavailable:
    """Tests for any_unavailable check."""

    def test_empty_entity_id_not_unavailable(self):
        """Empty entity_id is skipped, not flagged unavailable."""
        m_input = {**STOVE_INPUT, "entity_id": ""}
        mgr = ModelInputManager(model_inputs=[m_input], outdoor_temp_sensor=None)
        assert mgr.any_unavailable({}) is False

    def test_unavailable_entity_returns_true(self):
        mgr = ModelInputManager(model_inputs=[STOVE_INPUT], outdoor_temp_sensor=None)
        assert mgr.any_unavailable({"input_boolean.stove": ("", False, None)}) is True

    def test_available_entity_returns_false(self):
        mgr = ModelInputManager(model_inputs=[STOVE_INPUT], outdoor_temp_sensor=None)
        assert mgr.any_unavailable({"input_boolean.stove": ("off", True, None)}) is False

    def test_missing_entity_returns_true(self):
        mgr = ModelInputManager(model_inputs=[STOVE_INPUT], outdoor_temp_sensor=None)
        assert mgr.any_unavailable({}) is True  # Not in dict


class TestFeatureVector:
    """Tests for build_feature_vector."""

    def test_basic_vector(self):
        """Feature vector is [1, outdoor_delta, filtered_inputs..., room_rate, sin/cos]."""
        mgr = ModelInputManager(model_inputs=[STOVE_INPUT], outdoor_temp_sensor=None)
        mgr.filtered[0] = 0.75
        x = mgr.build_feature_vector(10.0)
        # [intercept, outdoor_delta, stove_filtered, room_rate, sin_hour, cos_hour]
        assert x[:3] == [1.0, 10.0, 0.75]
        assert len(x) == 6  # +1 room_rate (Workstream B) +2 ToD
        # default room_rate=0.0 (cold-start signal)
        assert x[3] == 0.0
        # wall_time=None → ToD features are 0.0
        assert x[4] == 0.0
        assert x[5] == 0.0

    def test_empty_inputs(self):
        """No model inputs → [1, outdoor_delta, room_rate, sin_hour, cos_hour]."""
        mgr = ModelInputManager(model_inputs=[], outdoor_temp_sensor=None)
        x = mgr.build_feature_vector(5.0)
        assert x[:2] == [1.0, 5.0]
        assert len(x) == 5  # intercept + outdoor_delta + room_rate + 2 ToD


class TestOutdoorTemp:
    """Tests for outdoor temperature management."""

    def test_update_outdoor_temp_celsius(self):
        mgr = ModelInputManager(model_inputs=[], outdoor_temp_sensor="sensor.outdoor")
        mgr.update_outdoor_temp("10.5", "°C")
        assert mgr.outdoor_temp == 10.5

    def test_update_outdoor_temp_fahrenheit(self):
        mgr = ModelInputManager(model_inputs=[], outdoor_temp_sensor="sensor.outdoor")
        mgr.update_outdoor_temp("50.0", "°F")
        assert mgr.outdoor_temp is not None
        assert abs(mgr.outdoor_temp - 10.0) < 0.1

    def test_update_outdoor_temp_invalid_sets_none(self):
        """Parse failure sets outdoor_temp to None (defense-in-depth, prevents stale data)."""
        mgr = ModelInputManager(model_inputs=[], outdoor_temp_sensor="sensor.outdoor")
        mgr.outdoor_temp = 5.0
        mgr.update_outdoor_temp("unavailable", "°C")
        assert mgr.outdoor_temp is None

    def test_update_outdoor_temp_nan_sets_none(self):
        """NaN-like string also clears outdoor_temp."""
        mgr = ModelInputManager(model_inputs=[], outdoor_temp_sensor="sensor.outdoor")
        mgr.outdoor_temp = 5.0
        mgr.update_outdoor_temp("unknown", "°C")
        assert mgr.outdoor_temp is None


DELTA_INPUT = {
    "name": "LR Delta",
    "entity_id": "sensor.living_room_temp",
    "seed_heat": 1.0,
    "seed_cool": 0.0,
    "lag_tau": 0,
    "delta_from_room": True,
}


class TestDeltaFromRoom:
    """Tests for delta_from_room temperature delta computation."""

    def test_delta_celsius(self):
        """delta_from_room computes (entity_c − room_c) when unit is °C."""
        mgr = ModelInputManager(model_inputs=[DELTA_INPUT], outdoor_temp_sensor=None)

        mgr.read_values(
            {"sensor.living_room_temp": ("22.0", True, "°C")},
            room_temp_c=20.0,
        )
        assert abs(mgr.values[0] - 2.0) < 0.01

    def test_delta_fahrenheit(self):
        """delta_from_room converts °F entity to °C before subtracting."""
        mgr = ModelInputManager(model_inputs=[DELTA_INPUT], outdoor_temp_sensor=None)

        # 71.6°F = 22°C, room = 20°C → delta = 2°C
        mgr.read_values(
            {"sensor.living_room_temp": ("71.6", True, "°F")},
            room_temp_c=20.0,
        )
        assert abs(mgr.values[0] - 2.0) < 0.1

    def test_delta_no_room_temp_skips(self):
        """When room_temp_c is None, delta_from_room keeps raw value."""
        mgr = ModelInputManager(model_inputs=[DELTA_INPUT], outdoor_temp_sensor=None)

        mgr.read_values(
            {"sensor.living_room_temp": ("22.0", True, "°C")},
            room_temp_c=None,
        )
        # Raw value stored, no delta
        assert mgr.values[0] == 22.0

    def test_delta_unknown_unit_keeps_previous(self):
        """When unit is None (sensor had no unit attribute), keep previous value."""
        mgr = ModelInputManager(model_inputs=[DELTA_INPUT], outdoor_temp_sensor=None)
        mgr.values[0] = 1.5  # Previous good delta

        mgr.read_values(
            {"sensor.living_room_temp": ("73.5", True, None)},
            room_temp_c=20.0,
        )
        # Should keep previous value, NOT treat 73.5 as °C
        assert mgr.values[0] == 1.5

    def test_delta_unrecognized_unit_keeps_previous(self):
        """When unit is unrecognized (not °C or °F), keep previous value."""
        mgr = ModelInputManager(model_inputs=[DELTA_INPUT], outdoor_temp_sensor=None)
        mgr.values[0] = 2.0

        mgr.read_values(
            {"sensor.living_room_temp": ("22.0", True, "K")},
            room_temp_c=20.0,
        )
        assert mgr.values[0] == 2.0

    def test_delta_unit_resolved_on_each_call(self):
        """Unit is read fresh each tick — no stale cache."""
        mgr = ModelInputManager(model_inputs=[DELTA_INPUT], outdoor_temp_sensor=None)

        # First call: unit unavailable, keeps default 0.0
        mgr.read_values(
            {"sensor.living_room_temp": ("71.6", True, None)},
            room_temp_c=20.0,
        )
        assert mgr.values[0] == 0.0  # Previous default

        # Second call: unit now available as °F
        mgr.read_values(
            {"sensor.living_room_temp": ("71.6", True, "°F")},
            room_temp_c=20.0,
        )
        assert abs(mgr.values[0] - 2.0) < 0.1

    def test_non_delta_input_ignores_room_temp(self):
        """Normal inputs are unaffected by room_temp_c parameter."""
        mgr = ModelInputManager(model_inputs=[STOVE_INPUT], outdoor_temp_sensor=None)

        mgr.read_values(
            {"input_boolean.stove": ("on", True, None)},
            room_temp_c=20.0,
        )
        assert mgr.values[0] == 1.0

    def test_delta_negative_when_room_warmer(self):
        """Delta is negative when room is warmer than adjacent zone."""
        mgr = ModelInputManager(model_inputs=[DELTA_INPUT], outdoor_temp_sensor=None)

        mgr.read_values(
            {"sensor.living_room_temp": ("18.0", True, "°C")},
            room_temp_c=20.0,
        )
        assert abs(mgr.values[0] - (-2.0)) < 0.01

    def test_delta_unavailable_keeps_last(self):
        """Unavailable delta input keeps its last computed delta."""
        mgr = ModelInputManager(model_inputs=[DELTA_INPUT], outdoor_temp_sensor=None)

        # First read: compute delta
        mgr.read_values(
            {"sensor.living_room_temp": ("22.0", True, "°C")},
            room_temp_c=20.0,
        )
        assert abs(mgr.values[0] - 2.0) < 0.01

        # Second read: unavailable
        mgr.read_values(
            {"sensor.living_room_temp": ("", False, None)},
            room_temp_c=19.0,
        )
        # Should keep 2.0, not recompute
        assert abs(mgr.values[0] - 2.0) < 0.01

    def test_mixed_inputs(self):
        """Delta and non-delta inputs coexist correctly."""
        mgr = ModelInputManager(
            model_inputs=[STOVE_INPUT, DELTA_INPUT],
            outdoor_temp_sensor=None,
        )

        mgr.read_values(
            {
                "input_boolean.stove": ("on", True, None),
                "sensor.living_room_temp": ("23.0", True, "°C"),
            },
            room_temp_c=20.0,
        )
        assert mgr.values[0] == 1.0  # Stove: binary, unaffected
        assert abs(mgr.values[1] - 3.0) < 0.01  # Delta: 23 - 20


GATED_INPUT = {
    "name": "Hallway Convective",
    "entity_id": "sensor.hallway_temp",
    "seed_heat": 1.0,
    "seed_cool": 0.0,
    "lag_tau": 300,
    "delta_from_room": True,
    "gate_entity": "binary_sensor.bunkroom_door",
    "gate_invert": False,
}


class TestGateEntity:
    """Tests for gate_entity gating model input values."""

    def test_gate_on_passes_value(self):
        """When gate entity is on (active), value passes through."""
        mgr = ModelInputManager(model_inputs=[GATED_INPUT], outdoor_temp_sensor=None)

        mgr.read_values(
            {
                "sensor.hallway_temp": ("22.0", True, "°C"),
                "binary_sensor.bunkroom_door": ("on", True, None),
            },
            room_temp_c=20.0,
        )
        # delta_from_room: 22 - 20 = 2.0, gate is on → value passes
        assert abs(mgr.values[0] - 2.0) < 0.01

    def test_gate_off_zeros_value(self):
        """When gate entity is off (inactive), value forced to zero."""
        mgr = ModelInputManager(model_inputs=[GATED_INPUT], outdoor_temp_sensor=None)

        mgr.read_values(
            {
                "sensor.hallway_temp": ("22.0", True, "°C"),
                "binary_sensor.bunkroom_door": ("off", True, None),
            },
            room_temp_c=20.0,
        )
        assert mgr.values[0] == 0.0

    def test_gate_invert_on_zeros_value(self):
        """With gate_invert=True, gate ON forces value to zero."""
        m_input = {**GATED_INPUT, "gate_invert": True}
        mgr = ModelInputManager(model_inputs=[m_input], outdoor_temp_sensor=None)

        mgr.read_values(
            {
                "sensor.hallway_temp": ("22.0", True, "°C"),
                "binary_sensor.bunkroom_door": ("on", True, None),
            },
            room_temp_c=20.0,
        )
        assert mgr.values[0] == 0.0

    def test_gate_invert_off_passes_value(self):
        """With gate_invert=True, gate OFF passes value through."""
        m_input = {**GATED_INPUT, "gate_invert": True}
        mgr = ModelInputManager(model_inputs=[m_input], outdoor_temp_sensor=None)

        mgr.read_values(
            {
                "sensor.hallway_temp": ("22.0", True, "°C"),
                "binary_sensor.bunkroom_door": ("off", True, None),
            },
            room_temp_c=20.0,
        )
        assert abs(mgr.values[0] - 2.0) < 0.01

    def test_gate_unavailable_keeps_last_value(self):
        """Unavailable gate entity keeps last value (doesn't zero)."""
        mgr = ModelInputManager(model_inputs=[GATED_INPUT], outdoor_temp_sensor=None)

        # First read: gate on, value set
        mgr.read_values(
            {
                "sensor.hallway_temp": ("22.0", True, "°C"),
                "binary_sensor.bunkroom_door": ("on", True, None),
            },
            room_temp_c=20.0,
        )
        assert abs(mgr.values[0] - 2.0) < 0.01

        # Second read: gate unavailable, keeps 2.0
        mgr.read_values(
            {
                "sensor.hallway_temp": ("22.0", True, "°C"),
                "binary_sensor.bunkroom_door": ("", False, None),
            },
            room_temp_c=20.0,
        )
        assert abs(mgr.values[0] - 2.0) < 0.01

    def test_gate_missing_from_states_keeps_last_value(self):
        """Gate entity not in states dict keeps last value."""
        mgr = ModelInputManager(model_inputs=[GATED_INPUT], outdoor_temp_sensor=None)
        mgr.values[0] = 1.5

        mgr.read_values(
            {"sensor.hallway_temp": ("22.0", True, "°C")},
            room_temp_c=20.0,
        )
        # Gate entity missing → keeps value (delta was recomputed but gate
        # unavailable path preserves it)
        # The delta is computed (22-20=2), then gate is missing → keep value
        assert abs(mgr.values[0] - 2.0) < 0.01

    def test_no_gate_entity_passes_value(self):
        """Input without gate_entity is unaffected."""
        mgr = ModelInputManager(model_inputs=[STOVE_INPUT], outdoor_temp_sensor=None)
        mgr.read_values({"input_boolean.stove": ("on", True, None)})
        assert mgr.values[0] == 1.0

    def test_gate_with_numeric_input_no_delta(self):
        """Gate works on numeric (non-delta) inputs too."""
        m_input = {
            "name": "Solar Gated",
            "entity_id": "sensor.solar_proxy",
            "seed_heat": 2.0,
            "seed_cool": 0.0,
            "lag_tau": 0,
            "gate_entity": "input_boolean.solar_gate",
            "gate_invert": False,
        }
        mgr = ModelInputManager(model_inputs=[m_input], outdoor_temp_sensor=None)

        # Gate off → zero
        mgr.read_values(
            {
                "sensor.solar_proxy": ("0.7", True, None),
                "input_boolean.solar_gate": ("off", True, None),
            },
        )
        assert mgr.values[0] == 0.0

        # Gate on → passes
        mgr.read_values(
            {
                "sensor.solar_proxy": ("0.7", True, None),
                "input_boolean.solar_gate": ("on", True, None),
            },
        )
        assert mgr.values[0] == 0.7

    def test_mixed_gated_and_ungated(self):
        """Gated and ungated inputs coexist correctly."""
        ungated = {**STOVE_INPUT}
        gated = {**GATED_INPUT}
        mgr = ModelInputManager(
            model_inputs=[ungated, gated], outdoor_temp_sensor=None
        )

        mgr.read_values(
            {
                "input_boolean.stove": ("on", True, None),
                "sensor.hallway_temp": ("22.0", True, "°C"),
                "binary_sensor.bunkroom_door": ("off", True, None),
            },
            room_temp_c=20.0,
        )
        assert mgr.values[0] == 1.0  # Ungated stove: on
        assert mgr.values[1] == 0.0  # Gated door closed: zeroed


class TestPersistence:
    """Tests for lag state save/restore."""

    def test_round_trip(self):
        mgr = ModelInputManager(model_inputs=[STOVE_INPUT], outdoor_temp_sensor=None)
        mgr.filtered[0] = 0.75
        states = mgr.get_lag_states()
        assert states == {"Stove": 0.75}

        mgr2 = ModelInputManager(model_inputs=[STOVE_INPUT], outdoor_temp_sensor=None)
        mgr2.restore_lag_states(states)
        assert mgr2.filtered[0] == 0.75


class TestEnabledToggle:
    """Tests for the enabled/disabled toggle on model inputs."""

    def test_disabled_input_zeroed(self):
        """Disabled input forces value to zero."""
        m_input = {**STOVE_INPUT, "input_enabled": False}
        mgr = ModelInputManager(model_inputs=[m_input], outdoor_temp_sensor=None)
        mgr.read_values(
            {"input_boolean.stove": ("on", True, None)},
        )
        assert mgr.values[0] == 0.0

    def test_enabled_input_reads_normally(self):
        """Enabled input (default) reads the entity value."""
        mgr = ModelInputManager(model_inputs=[STOVE_INPUT], outdoor_temp_sensor=None)
        mgr.read_values(
            {"input_boolean.stove": ("on", True, None)},
        )
        assert mgr.values[0] == 1.0

    def test_enabled_default_true(self):
        """Missing 'enabled' key defaults to True."""
        mgr = ModelInputManager(model_inputs=[STOVE_INPUT], outdoor_temp_sensor=None)
        mgr.read_values(
            {"input_boolean.stove": ("on", True, None)},
        )
        assert mgr.values[0] == 1.0  # not zeroed

    def test_disabled_input_unavailable_not_flagged(self):
        """Disabled input that's unavailable should NOT trigger any_unavailable."""
        m_input = {**STOVE_INPUT, "input_enabled": False}
        mgr = ModelInputManager(model_inputs=[m_input], outdoor_temp_sensor=None)
        # Entity not in states → would be unavailable if enabled
        assert mgr.any_unavailable({}) is False

    def test_enabled_input_unavailable_flagged(self):
        """Enabled input that's unavailable should trigger any_unavailable."""
        mgr = ModelInputManager(model_inputs=[STOVE_INPUT], outdoor_temp_sensor=None)
        # Entity not in states → unavailable
        assert mgr.any_unavailable({}) is True


class TestNamedFeatures:
    """Tests for build_feature_names and build_named_features."""

    def test_build_feature_names(self):
        mgr = ModelInputManager(
            model_inputs=[STOVE_INPUT, DELTA_INPUT],
            outdoor_temp_sensor=None,
        )
        names = mgr.build_feature_names()
        assert names == ["intercept", "outdoor_delta", "Stove", "LR Delta", "room_rate", "sin_hour", "cos_hour"]

    def test_build_named_features(self):
        mgr = ModelInputManager(
            model_inputs=[STOVE_INPUT],
            outdoor_temp_sensor=None,
        )
        mgr.filtered[0] = 0.75
        features = mgr.build_named_features(10.0)
        assert features["intercept"] == 1.0
        assert features["outdoor_delta"] == 10.0
        assert features["Stove"] == 0.75
        assert features["sin_hour"] == 0.0  # wall_time=None → 0.0
        assert features["cos_hour"] == 0.0


class TestTimeOfDayFeatures:
    """Tests for automatic time-of-day sinusoidal features."""

    def test_tod_features_none_returns_zeros(self):
        """wall_time=None produces (0, 0)."""
        from custom_components.tasmota_irhvac.pi.model_input_manager import tod_features
        assert tod_features(None) == (0.0, 0.0)

    def test_tod_features_zero_returns_zeros(self):
        """wall_time=0 produces (0, 0)."""
        from custom_components.tasmota_irhvac.pi.model_input_manager import tod_features
        assert tod_features(0.0) == (0.0, 0.0)

    def test_tod_features_midnight(self):
        """At UTC midnight, sin=0, cos=1."""
        from datetime import datetime, timezone
        from custom_components.tasmota_irhvac.pi.model_input_manager import tod_features
        midnight_utc = datetime(2026, 1, 15, 0, 0, 0, tzinfo=timezone.utc)
        sin_h, cos_h = tod_features(midnight_utc.timestamp())
        assert abs(sin_h) < 0.01  # sin(0) = 0
        assert abs(cos_h - 1.0) < 0.01  # cos(0) = 1

    def test_tod_features_noon(self):
        """At UTC noon, sin≈0, cos≈-1."""
        from datetime import datetime, timezone
        from custom_components.tasmota_irhvac.pi.model_input_manager import tod_features
        noon_utc = datetime(2026, 1, 15, 12, 0, 0, tzinfo=timezone.utc)
        sin_h, cos_h = tod_features(noon_utc.timestamp())
        assert abs(sin_h) < 0.01  # sin(π) ≈ 0
        assert abs(cos_h + 1.0) < 0.01  # cos(π) ≈ -1

    def test_tod_features_6am(self):
        """At UTC 6am, sin=1, cos=0."""
        from datetime import datetime, timezone
        from custom_components.tasmota_irhvac.pi.model_input_manager import tod_features
        six_am_utc = datetime(2026, 1, 15, 6, 0, 0, tzinfo=timezone.utc)
        sin_h, cos_h = tod_features(six_am_utc.timestamp())
        assert abs(sin_h - 1.0) < 0.01  # sin(π/2) = 1
        assert abs(cos_h) < 0.01  # cos(π/2) = 0

    def test_feature_vector_with_wall_time(self):
        """Feature vector includes non-zero ToD when wall_time is provided."""
        from datetime import datetime, timezone
        mgr = ModelInputManager(model_inputs=[], outdoor_temp_sensor=None)
        six_am_utc = datetime(2026, 1, 15, 6, 0, 0, tzinfo=timezone.utc)
        x = mgr.build_feature_vector(5.0, wall_time=six_am_utc.timestamp())
        assert len(x) == 5  # intercept + outdoor_delta + room_rate + 2 ToD
        # x[2] = room_rate (default 0.0), x[3] = sin_hour, x[4] = cos_hour
        assert x[2] == 0.0  # room_rate default
        assert abs(x[3] - 1.0) < 0.01  # sin(6h) ≈ 1
        assert abs(x[4]) < 0.01  # cos(6h) ≈ 0

    def test_n_model_inputs_includes_tod(self):
        """n_model_inputs counts outdoor_delta + model inputs + room_rate + 2 ToD."""
        mgr = ModelInputManager(model_inputs=[STOVE_INPUT], outdoor_temp_sensor=None)
        # 1 (outdoor_delta) + 1 (stove) + 1 (room_rate) + 2 (ToD) = 5
        assert mgr.n_model_inputs == 5


class TestOutdoorDeltaLagFilter:
    """WLS family-B restructuring A3: online outdoor_delta EMA filter.

    Mirrors the model_input lag_tau behavior so OD enters the regression
    pre-filtered the same way solar / heat_source do.  τ=0 is the
    transparent default; non-zero τ is pushed by pi_controller after
    detection confirmation.
    """

    def test_tau_zero_passes_raw_through(self):
        """τ=0 (default) → raw OD passes through build_feature_vector."""
        mgr = ModelInputManager(model_inputs=[], outdoor_temp_sensor=None)
        assert mgr.outdoor_delta_tau == 0.0
        mgr.update_lag_filters(60.0, outdoor_delta_raw=5.0)
        x = mgr.build_feature_vector(5.0)
        assert x[1] == 5.0  # raw OD passed through

    def test_tau_positive_seeds_filter_on_first_update(self):
        """First update with τ > 0 seeds the EMA from the raw value
        (avoids climbing out of 0.0 — matches batch _apply_ema_to_values).
        """
        mgr = ModelInputManager(model_inputs=[], outdoor_temp_sensor=None)
        mgr.outdoor_delta_tau = 3600.0  # 1h
        mgr.update_lag_filters(900.0, outdoor_delta_raw=7.0)
        assert mgr._outdoor_delta_filtered == 7.0
        x = mgr.build_feature_vector(8.0)  # raw arg ignored — filter is primed
        assert x[1] == 7.0

    def test_tau_positive_ema_smooths_subsequent_updates(self):
        """After seeding, EMA blends new raw OD with prior state."""
        mgr = ModelInputManager(model_inputs=[], outdoor_temp_sensor=None)
        mgr.outdoor_delta_tau = 3600.0  # 1h
        dt = 900.0  # 15 min
        mgr.update_lag_filters(dt, outdoor_delta_raw=10.0)  # seed
        mgr.update_lag_filters(dt, outdoor_delta_raw=14.0)  # step
        alpha = 1.0 - math.exp(-dt / 3600.0)
        expected = alpha * 14.0 + (1.0 - alpha) * 10.0
        assert abs(mgr._outdoor_delta_filtered - expected) < 1e-9

    def test_tau_change_at_runtime_takes_effect_on_next_update(self):
        """Setting outdoor_delta_tau then calling update_lag_filters
        switches the filter behavior — mimics pi_controller pushing a
        confirmed smoothed τ from batch detection.
        """
        mgr = ModelInputManager(model_inputs=[], outdoor_temp_sensor=None)
        # Start τ=0, raw passthrough.
        mgr.update_lag_filters(900.0, outdoor_delta_raw=5.0)
        assert mgr._outdoor_delta_filtered == 5.0
        # Apply τ via the smoothed-prior path (pi_controller).
        mgr.outdoor_delta_tau = 7200.0  # 2h
        mgr.update_lag_filters(900.0, outdoor_delta_raw=10.0)
        # τ>0 path now active — EMA blends prior (5.0) with new (10.0).
        alpha = 1.0 - math.exp(-900.0 / 7200.0)
        expected = alpha * 10.0 + (1.0 - alpha) * 5.0
        assert abs(mgr._outdoor_delta_filtered - expected) < 1e-9

    def test_build_feature_vector_uses_filtered_when_tau_positive(self):
        """When τ>0 and the filter is primed, build_feature_vector returns
        the filtered OD regardless of the raw argument."""
        mgr = ModelInputManager(model_inputs=[], outdoor_temp_sensor=None)
        mgr.outdoor_delta_tau = 1800.0  # 30 min
        mgr.update_lag_filters(900.0, outdoor_delta_raw=6.0)  # seeded at 6.0
        # Caller passes 100 — but the filtered state takes precedence.
        x = mgr.build_feature_vector(100.0)
        assert x[1] == 6.0

    def test_build_feature_vector_passes_raw_when_filter_not_primed(self):
        """If τ>0 but no update has primed the filter (cold-start before
        first tick), build_feature_vector falls through to the raw arg."""
        mgr = ModelInputManager(model_inputs=[], outdoor_temp_sensor=None)
        mgr.outdoor_delta_tau = 1800.0  # 30 min — not yet primed
        assert mgr._outdoor_delta_filtered is None
        x = mgr.build_feature_vector(5.0)
        assert x[1] == 5.0  # raw arg used as fallback

    def test_outdoor_delta_raw_none_skips_update(self):
        """update_lag_filters with outdoor_delta_raw=None leaves the
        OD filter state untouched (used at boot before outdoor_temp +
        desired_temp are both available)."""
        mgr = ModelInputManager(model_inputs=[], outdoor_temp_sensor=None)
        mgr.outdoor_delta_tau = 1800.0
        mgr.update_lag_filters(900.0, outdoor_delta_raw=10.0)
        assert mgr._outdoor_delta_filtered == 10.0
        mgr.update_lag_filters(900.0, outdoor_delta_raw=None)
        # State unchanged
        assert mgr._outdoor_delta_filtered == 10.0


class TestFeatureLayout:
    """Direct tests for FeatureLayout / FeatureSpec accessors.

    The class is exercised indirectly through PIController.__init__, but
    the methods themselves need direct coverage.
    """

    def _layout(self) -> "FeatureLayout":
        from custom_components.tasmota_irhvac.pi.model_input_manager import (
            FeatureLayout, FeatureSpec,
        )
        specs = [
            FeatureSpec(
                name="intercept", role="intercept",
                seed_heat=0.0, seed_cool=0.0,
                clamp=None, scale=1.0, frozen_at_init=False,
            ),
            FeatureSpec(
                name="outdoor_delta", role="outdoor_delta",
                seed_heat=-0.25, seed_cool=-0.30,
                clamp=(-2.0, 0.0), scale=13.0, frozen_at_init=False,
            ),
            FeatureSpec(
                name="solar", role="model_input",
                seed_heat=-1.5, seed_cool=0.0,
                clamp=(-3.0, 0.0), scale=0.5, frozen_at_init=True,
            ),
            FeatureSpec(
                name="sin_hour", role="time_of_day",
                seed_heat=0.0, seed_cool=0.0,
                clamp=None, scale=0.7, frozen_at_init=True,
            ),
        ]
        return FeatureLayout(specs)

    def test_n_includes_intercept(self):
        layout = self._layout()
        assert layout.n == 4

    def test_n_inputs_excludes_intercept(self):
        layout = self._layout()
        assert layout.n_inputs == 3

    def test_names(self):
        layout = self._layout()
        assert layout.names == ["intercept", "outdoor_delta", "solar", "sin_hour"]

    def test_seeds_heat(self):
        layout = self._layout()
        assert layout.seeds("heat") == [0.0, -0.25, -1.5, 0.0]

    def test_seeds_cool(self):
        layout = self._layout()
        assert layout.seeds("cool") == [0.0, -0.30, 0.0, 0.0]

    def test_seeds_unknown_mode_falls_back_to_heat(self):
        """Unknown mode strings default to heat (not 'cool' branch)."""
        layout = self._layout()
        assert layout.seeds("auto") == [0.0, -0.25, -1.5, 0.0]

    def test_clamps(self):
        layout = self._layout()
        assert layout.clamps() == [None, (-2.0, 0.0), (-3.0, 0.0), None]

    def test_scales(self):
        layout = self._layout()
        assert layout.scales == [1.0, 13.0, 0.5, 0.7]

    def test_role_returns_role(self):
        layout = self._layout()
        assert layout.role(0) == "intercept"
        assert layout.role(1) == "outdoor_delta"
        assert layout.role(2) == "model_input"
        assert layout.role(3) == "time_of_day"

    def test_role_out_of_range_returns_other(self):
        """Negative or past-end indices return 'other' (defensive)."""
        layout = self._layout()
        assert layout.role(99) == "other"
        assert layout.role(-1) == "other"

    def test_frozen_mask(self):
        layout = self._layout()
        assert layout.frozen_mask() == [False, False, True, True]

    def test_model_input_start(self):
        layout = self._layout()
        assert layout.model_input_start == 2

    def test_model_input_start_no_model_inputs(self):
        """When no model_input role exists, returns len(specs) (off-the-end)."""
        from custom_components.tasmota_irhvac.pi.model_input_manager import (
            FeatureLayout, FeatureSpec,
        )
        layout = FeatureLayout([
            FeatureSpec(name="intercept", role="intercept",
                        seed_heat=0.0, seed_cool=0.0,
                        clamp=None, scale=1.0, frozen_at_init=False),
            FeatureSpec(name="outdoor_delta", role="outdoor_delta",
                        seed_heat=-0.25, seed_cool=-0.25,
                        clamp=None, scale=13.0, frozen_at_init=False),
        ])
        assert layout.model_input_start == 2  # = len(specs)

    def test_model_input_index_for_model_input(self):
        layout = self._layout()
        # solar is at feature index 2, mi_start=2 → relative index 0
        assert layout.model_input_index(2) == 0

    def test_model_input_index_raises_for_base_features(self):
        """Calling model_input_index on intercept/outdoor_delta raises IndexError."""
        import pytest
        layout = self._layout()
        with pytest.raises(IndexError):
            layout.model_input_index(0)
        with pytest.raises(IndexError):
            layout.model_input_index(1)
