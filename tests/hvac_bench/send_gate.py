"""Models production's two-step actuation gate for the bench.

Production commands the heat pump through a gate, not by reading the
controller's stored setpoint:

    pi_tick() (or set_temperature()) returns True
        -> climate.py calls send_ir()
        -> send_ir reads self._hp_setpoint

See ``climate.py:1671-1672`` / ``:1481-1482`` and
``pi_controller.py:get_ir_temp``.  The heat pump therefore holds its LAST
COMMANDED setpoint until the next tick that returns True; any write to
``_hp_setpoint`` that does NOT drive a True return (e.g. a probe forcing
``_hp_setpoint`` at ``pi_controller.py:6601``/``:6707`` outside the commit
gate) never reaches the hardware.

The bench historically read ``pi._hp_setpoint`` directly after each tick
(``full_stack_runner.py:815``, ``adapters.py:148``/``:189``), i.e. it modeled
"read the stored value" rather than "read what was last commanded".  That
makes the entire written-but-not-commanded bug class invisible.

``SendGate`` closes that gap with the minimal faithful model: track the last
commanded setpoint, advance it only on a committed (True-returning) tick, and
drive the simulated HP from THAT.

Invariant for probe-off scenarios: ``_hp_setpoint`` changes only on a
committed tick (``pi_controller.py:7266`` commit gate, or the ``:5896``
FF-only fallback which assigns and returns True together), so
``commanded == pi._hp_setpoint`` on every tick and baselines are unchanged.
The gate only bites when an out-of-gate writer is active.
"""

from __future__ import annotations


class SendGate:
    """Track the last setpoint actually commanded to the heat pump."""

    def __init__(self, initial_setpoint: float) -> None:
        # At sim start the HP is holding whatever the controller was
        # constructed with — treat that as the last commanded value.
        self.last_commanded: float = float(initial_setpoint)

    def commanded(self, committed: bool, hp_setpoint: float) -> float:
        """Advance the gate for one tick and return the commanded setpoint.

        ``committed`` is the tick's (or ``set_temperature``'s) return value —
        True iff production would call ``send_ir()``.  ``hp_setpoint`` is the
        controller's ``_hp_setpoint`` at the end of the tick, i.e. what
        ``send_ir`` would read.
        """
        if committed:
            self.last_commanded = float(hp_setpoint)
        return self.last_commanded
