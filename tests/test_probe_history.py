"""Tests for cross-incident probe history + pattern detection
(:class:`probe_history.ProbeHistory`, Probe A #138).

Pins assumptions per [[project-138-phase2-decisions]] §"Across-incident
pattern detection":

- 3-of-5 hp_excess threshold for FF refit signal
- Pattern requires at least ``threshold`` outcomes to fire (no
  spurious firings on short history)
- Older outcomes beyond the window are ignored when checking
  patterns (sliding window semantics)
- Bounded history (oldest dropped at max_size)
- Persistence round-trip survives HA restart
- Sign-aware additive pattern (heating: positive net_change;
  cooling: negative)
"""

from __future__ import annotations

import pytest

from custom_components.tasmota_irhvac.pi.probe_history import (
    DEFAULT_HISTORY_SIZE,
    DEFAULT_PATTERN_THRESHOLD,
    DEFAULT_PATTERN_WINDOW,
    ProbeHistory,
    ProbeOutcome,
)


# ── Helpers ────────────────────────────────────────────────────────────────


def _outcome(
    *,
    t: float = 0.0,
    hp_excess: float = 0.0,
    hp_excess_significant: bool = False,
    room_change: float = 0.0,
    non_hp_excess_significant: bool = False,
    latched: bool = False,
) -> ProbeOutcome:
    return ProbeOutcome(
        timestamp_mono=t,
        hp_excess=hp_excess,
        hp_excess_significant=hp_excess_significant,
        room_temp_net_change=room_change,
        non_hp_excess_significant=non_hp_excess_significant,
        latched=latched,
    )


# ── Construction + basic semantics ────────────────────────────────────────


class TestProbeHistoryBasic:
    def test_starts_empty(self):
        h = ProbeHistory()
        assert len(h) == 0
        assert h.max_size == DEFAULT_HISTORY_SIZE

    def test_record_appends(self):
        h = ProbeHistory()
        h.record(_outcome(t=10.0))
        h.record(_outcome(t=20.0))
        assert len(h) == 2

    def test_bounded_at_max_size(self):
        """ASSUMPTION-TEST: history is bounded — oldest dropped past
        max_size.  Pin so it can't grow unbounded across long uptime."""
        h = ProbeHistory(max_size=3)
        for i in range(10):
            h.record(_outcome(t=float(i)))
        assert len(h) == 3
        # Newest three retained
        recent = h.recent(3)
        assert [o.timestamp_mono for o in recent] == [7.0, 8.0, 9.0]

    def test_clear(self):
        h = ProbeHistory()
        h.record(_outcome())
        h.record(_outcome())
        h.clear()
        assert len(h) == 0

    def test_zero_max_size_rejected(self):
        with pytest.raises(ValueError):
            ProbeHistory(max_size=0)
        with pytest.raises(ValueError):
            ProbeHistory(max_size=-1)

    def test_recent_clamps_to_available(self):
        h = ProbeHistory()
        h.record(_outcome(t=1.0))
        h.record(_outcome(t=2.0))
        assert len(h.recent(10)) == 2  # only 2 available
        assert len(h.recent(0)) == 0


# ── hp_excess pattern (3-of-5 default) ─────────────────────────────────────


class TestHpExcessPattern:
    def test_default_thresholds_match_design(self):
        """Pin the design-doc defaults (3-of-5) so any change is intentional."""
        assert DEFAULT_PATTERN_WINDOW == 5
        assert DEFAULT_PATTERN_THRESHOLD == 3

    def test_3_of_5_significant_fires_pattern(self):
        """ASSUMPTION-TEST: 3-of-5 hp_excess_significant → pattern fires."""
        h = ProbeHistory()
        # 5 probes, 3 with hp_excess significant
        flags = [True, False, True, False, True]
        for i, sig in enumerate(flags):
            h.record(_outcome(t=float(i), hp_excess_significant=sig))
        assert h.hp_excess_pattern() is True

    def test_2_of_5_does_not_fire(self):
        h = ProbeHistory()
        flags = [True, False, True, False, False]
        for i, sig in enumerate(flags):
            h.record(_outcome(t=float(i), hp_excess_significant=sig))
        assert h.hp_excess_pattern() is False

    def test_insufficient_history_does_not_fire(self):
        """ASSUMPTION-TEST: fewer than `threshold` outcomes total → pattern
        returns False even if all are significant (can't trust the signal
        from <3 samples)."""
        h = ProbeHistory()
        h.record(_outcome(t=0.0, hp_excess_significant=True))
        h.record(_outcome(t=1.0, hp_excess_significant=True))
        # 2 outcomes, both significant — but threshold is 3
        assert h.hp_excess_pattern() is False

    def test_threshold_reachable_with_partial_window(self):
        """ASSUMPTION-TEST: with history of length 4 and 3 significant,
        pattern fires (we don't require the full 5-sample window —
        threshold is the load-bearing gate)."""
        h = ProbeHistory()
        flags = [True, True, True, False]  # 3 of 4
        for i, sig in enumerate(flags):
            h.record(_outcome(t=float(i), hp_excess_significant=sig))
        assert h.hp_excess_pattern() is True

    def test_older_outcomes_outside_window_ignored(self):
        """ASSUMPTION-TEST: sliding window — old significant outcomes
        beyond `window` don't count.  Pin so transient bad-FF eras
        don't keep firing patterns months later."""
        h = ProbeHistory(max_size=20)
        # 5 old significant + 5 recent non-significant
        for i in range(5):
            h.record(_outcome(t=float(i), hp_excess_significant=True))
        for i in range(5, 10):
            h.record(_outcome(t=float(i), hp_excess_significant=False))
        # Default window=5, threshold=3.  Last 5 are all False → no pattern.
        assert h.hp_excess_pattern() is False

    def test_custom_threshold_parameter(self):
        h = ProbeHistory()
        for i in range(5):
            h.record(_outcome(t=float(i), hp_excess_significant=True))
        # 5-of-5 with threshold 5 → fires
        assert h.hp_excess_pattern(threshold=5) is True
        # threshold 6 → impossible with window 5
        assert h.hp_excess_pattern(threshold=6) is False

    def test_custom_window_parameter(self):
        h = ProbeHistory()
        # 3 oldest significant, then 2 non-significant
        flags = [True, True, True, False, False]
        for i, sig in enumerate(flags):
            h.record(_outcome(t=float(i), hp_excess_significant=sig))
        # window=3: last 3 = [True, False, False] → 1 sig, < threshold 3
        assert h.hp_excess_pattern(window=3) is False
        # window=5: 3 significant + 2 not → 3 ≥ 3
        assert h.hp_excess_pattern(window=5) is True


# ── Additive pattern (mode-aware) ──────────────────────────────────────────


class TestAdditivePattern:
    def test_heating_positive_changes_fire(self):
        """ASSUMPTION-TEST: in heating mode, REPEATED positive room
        net-changes (room kept rising despite HP-off) → additive
        pattern.  Catches recurring disturbances like daily cooking."""
        h = ProbeHistory()
        # 5 probes, 3 with room_temp_net_change > 0.1 (heating-additive direction)
        changes = [0.2, 0.05, 0.3, 0.0, 0.15]
        for i, c in enumerate(changes):
            h.record(_outcome(t=float(i), room_change=c))
        assert h.additive_pattern(is_heating=True) is True

    def test_cooling_positive_changes_do_not_fire_in_cooling(self):
        """ASSUMPTION-TEST: in cooling mode, positive net-change is the
        WRONG-direction signal (room rising slightly during HP-off cool
        is expected envelope drift, not additive).  Pattern should NOT
        fire on positive changes in cooling."""
        h = ProbeHistory()
        for i in range(5):
            h.record(_outcome(t=float(i), room_change=0.2))
        assert h.additive_pattern(is_heating=False) is False

    def test_cooling_negative_changes_fire(self):
        """Cooling mode: negative net-change beyond -threshold (room
        kept DROPPING during HP-off — additive cooling source) fires."""
        h = ProbeHistory()
        changes = [-0.2, 0.0, -0.3, 0.0, -0.15]
        for i, c in enumerate(changes):
            h.record(_outcome(t=float(i), room_change=c))
        assert h.additive_pattern(is_heating=False) is True

    def test_heating_negative_changes_do_not_fire(self):
        h = ProbeHistory()
        for i in range(5):
            h.record(_outcome(t=float(i), room_change=-0.2))
        assert h.additive_pattern(is_heating=True) is False

    def test_insufficient_history_does_not_fire_additive(self):
        h = ProbeHistory()
        h.record(_outcome(t=0.0, room_change=0.3))
        h.record(_outcome(t=1.0, room_change=0.3))
        # Only 2 outcomes; threshold default 3.
        assert h.additive_pattern(is_heating=True) is False


# ── Persistence ────────────────────────────────────────────────────────────


class TestProbeHistoryPersistence:
    def test_round_trip_preserves_history(self):
        """ASSUMPTION-TEST: as_dict / from_dict survive HA restart.
        Probe outcomes from prior boot continue contributing to
        pattern detection so the 3-of-5 threshold doesn't reset on
        every restart."""
        h = ProbeHistory(max_size=10)
        outcomes = [
            _outcome(
                t=float(i),
                hp_excess=0.014 if i % 2 == 0 else 0.001,
                hp_excess_significant=(i % 2 == 0),
                room_change=0.2 if i % 3 == 0 else 0.0,
                non_hp_excess_significant=(i == 4),
                latched=(i in (0, 4)),
            )
            for i in range(5)
        ]
        for o in outcomes:
            h.record(o)
        snapshot = h.as_dict()
        restored = ProbeHistory.from_dict(snapshot)
        assert len(restored) == 5
        assert restored.max_size == 10
        recent = restored.recent(5)
        for original, after in zip(outcomes, recent):
            assert after == original

    def test_round_trip_empty(self):
        h = ProbeHistory()
        snapshot = h.as_dict()
        restored = ProbeHistory.from_dict(snapshot)
        assert len(restored) == 0

    def test_round_trip_preserves_pattern_detection(self):
        """After restore, pattern detection works exactly as before."""
        h = ProbeHistory()
        for i in range(5):
            h.record(_outcome(
                t=float(i),
                hp_excess_significant=(i in (0, 2, 4)),  # 3-of-5
            ))
        assert h.hp_excess_pattern() is True
        restored = ProbeHistory.from_dict(h.as_dict())
        assert restored.hp_excess_pattern() is True
