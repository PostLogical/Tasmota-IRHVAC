"""A replaced controller must stop listening.

Production, 2026-12-20: turning PI off and on left the old Bunkroom controller
subscribed to its outdoor and model-input sensors, so it kept writing frozen
rows into the zone's tick log beside the live controller's.
"""

import pytest

from tests.conftest import get_climate_entity

_CELSIUS = {"unit_of_measurement": "°C"}
_HALL = {
    "name": "Hall", "entity_id": "sensor.hall", "seed_heat": 0.5,
    "seed_cool": 0.5, "lag_tau": 600.0, "delta_from_room": True,
    "typical_value": 2.0,
}


@pytest.mark.parametrize("pi_states", [(True,), (False, True)],
                         ids=["reload", "pi_off_then_on"])
async def test_replaced_controller_goes_silent(hass, setup_pi_integration, pi_states):
    hass.states.async_set("sensor.hall", "17.0", _CELSIUS)
    entry = await setup_pi_integration({"pi_model_inputs": [_HALL]})
    old = get_climate_entity(hass, entry)._controller
    published = []
    original = old.fire_dispatcher

    def _spy():
        published.append(True)
        original()

    old.fire_dispatcher = _spy

    async def change_each_sensor(step):
        for entity_id, base in (("sensor.outdoor_temp", 3.0),
                                ("sensor.room_temp", 20.0), ("sensor.hall", 18.0)):
            hass.states.async_set(entity_id, str(base + step), _CELSIUS)
            await hass.async_block_till_done()

    await change_each_sensor(0.1)
    assert published, "the live controller must react, or this proves nothing"

    config = dict(entry.data)
    for enabled in pi_states:
        hass.config_entries.async_update_entry(
            entry, data={**config, "pi_enabled": enabled})
        await hass.config_entries.async_reload(entry.entry_id)
        await hass.async_block_till_done()

    assert get_climate_entity(hass, entry)._controller is not old
    published.clear()
    outdoor_before = old._inputs.outdoor_temp
    await change_each_sensor(0.5)
    assert published == []
    assert old._inputs.outdoor_temp == outdoor_before
