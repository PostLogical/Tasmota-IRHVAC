"""Shared write path for the 'save learned seeds' action.

Used by both the Save-Learned-Seeds button and the SaveSeeds repair flow so the
two stay in lockstep.  The subtlety (audit R10): when an entry is configured via
subentries — the current UI path — climate.py rebuilds
``config[CONF_PI_MODEL_INPUTS]`` from subentry data and ignores the options list
(see climate.py ``async_setup_entry``).  A save that writes only
``options[CONF_PI_MODEL_INPUTS]`` is therefore silently dropped on the next
restart.  Outdoor seeds are unaffected: they live in options keys that
subentries do not shadow.
"""

from __future__ import annotations

from typing import Any

from homeassistant.config_entries import ConfigEntry
from homeassistant.core import HomeAssistant

from .const import (
    CONF_PI_MODEL_INPUTS,
    CONF_PI_OUTDOOR_SEED_COOL,
    CONF_PI_OUTDOOR_SEED_HEAT,
    SUBENTRY_MODEL_INPUT,
)


def write_learned_seeds(
    hass: HomeAssistant, entry: ConfigEntry, learned: dict[str, Any],
) -> None:
    """Persist learned seeds so they are actually reloaded on next start.

    ``learned`` is the dict returned by ``PIController.get_learned_seed_config``:
    optional ``outdoor_seed_heat``/``outdoor_seed_cool`` plus an ``input_seeds``
    list (one ``{"seed_heat", "seed_cool"}`` dict per model input, in the same
    order as the loaded model inputs).

    Outdoor seeds always go to options.  Per-model-input seeds go to the
    ``model_input`` subentries when present (matching climate.py's read path);
    otherwise they fall back to the legacy options list.
    """
    new_options = dict(entry.options)
    if "outdoor_seed_heat" in learned:
        new_options[CONF_PI_OUTDOOR_SEED_HEAT] = learned["outdoor_seed_heat"]
    if "outdoor_seed_cool" in learned:
        new_options[CONF_PI_OUTDOOR_SEED_COOL] = learned["outdoor_seed_cool"]

    input_seeds: list[dict[str, float]] = learned.get("input_seeds", [])

    # climate.py builds the model input list from
    # ``entry.subentries.values()`` filtered to model_input type, in iteration
    # order — and get_learned_seed_config emits input_seeds in that same order.
    # So model_input_subs[i] corresponds to input_seeds[i].
    model_input_subs = [
        s for s in entry.subentries.values()
        if s.subentry_type == SUBENTRY_MODEL_INPUT
    ] if getattr(entry, "subentries", None) else []

    if model_input_subs:
        for i, seeds in enumerate(input_seeds):
            if i < len(model_input_subs):
                sub = model_input_subs[i]
                hass.config_entries.async_update_subentry(
                    entry, sub, data={**sub.data, **seeds},
                )
    else:
        model_inputs = list(new_options.get(CONF_PI_MODEL_INPUTS, []))
        for i, seeds in enumerate(input_seeds):
            if i < len(model_inputs):
                model_inputs[i] = {**model_inputs[i], **seeds}
        new_options[CONF_PI_MODEL_INPUTS] = model_inputs

    hass.config_entries.async_update_entry(entry, options=new_options)
