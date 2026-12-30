"""How hard the proportional term pushes, given how far to trust feedforward.

A weak proportional term is right when feedforward already supplies what the
room needs: more would only add setpoint changes.  Until the model has proved
that, the room depends on feedback, so feedback has to be strong.

Trust needs both enough observations and a small recent miss.  A count alone
is not evidence: a model can be fitted to plenty of data and still be wrong.
The miss is what feedback had to add on top of feedforward.
"""

from __future__ import annotations

import math
from typing import Any

FULL_TRUST_OBSERVATIONS = 50

# A miss up to half a setpoint step (1 °C) cannot be told from rounding.  At
# two steps the model is no better than the seeds it replaced.
_MISS_GOOD_C = 0.5
_MISS_BAD_C = 2.0

# Earned over a day's range of conditions, lost within a couple of hours.
_EARN_TAU_S = 12 * 3600.0
_LOSE_TAU_S = 2 * 3600.0

# Push while the model is unproven, relative to Kp.
UNPROVEN_P_STRENGTH = 0.6


def data_trust(observation_count: int) -> float:
    """Share of trust the amount of data allows, 0 to 1."""
    return min(observation_count / FULL_TRUST_OBSERVATIONS, 1.0)


class FeedbackStrength:
    """Per-mode trust in feedforward, and the proportional law it sets."""

    def __init__(self) -> None:
        self.trust: dict[str, float] = {"heat": 0.0, "cool": 0.0}

    def update(
        self, mode: str, dt_seconds: float, *,
        observation_count: int, feedback_c: float,
    ) -> None:
        """Move trust toward what the data and the latest miss justify."""
        accuracy = (_MISS_BAD_C - abs(feedback_c)) / (_MISS_BAD_C - _MISS_GOOD_C)
        target = data_trust(observation_count) * max(0.0, min(1.0, accuracy))
        old = self.trust[mode]
        tau = _EARN_TAU_S if target > old else _LOSE_TAU_S
        self.trust[mode] = old + (target - old) * (1.0 - math.exp(-dt_seconds / tau))

    def p_term(
        self, mode: str, error: float, *,
        kp: float, weight: float, deadband: float,
    ) -> float:
        """Proportional contribution in °C, zero at the deadband edge.

        Acts on the error beyond the deadband.  At full trust it equals
        ``kp * weight * error`` for an error of 1 °C and exceeds it above.
        """
        beyond = abs(error) - deadband
        if beyond <= 0.0:
            return 0.0
        learned = min(1.0, weight / max(1.0 - deadband, 0.25))
        unproven = max(UNPROVEN_P_STRENGTH, learned)
        strength = unproven - self.trust[mode] * (unproven - learned)
        return math.copysign(kp * strength * beyond, error)

    def reset(self, mode: str | None = None) -> None:
        for m in self.trust:
            if mode in (None, m):
                self.trust[m] = 0.0

    def restore(self, saved: dict[str, Any]) -> None:
        for m in self.trust:
            self.trust[m] = max(0.0, min(1.0, float(saved.get(m, 0.0))))
