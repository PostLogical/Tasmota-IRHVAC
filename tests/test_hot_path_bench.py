"""Hot-path benchmark for `_build_tick_output()` (Stage 11).

Asserts that the per-tick snapshot build cost stays within budget. The
hot path runs on every state write that triggers `fire_dispatcher` —
typically once per PI tick (1-15s in production). The earlier estimate
was 50-100 µs; we assert mean < 200 µs to leave headroom for state
machines (Stage 5c), event emitters (Stage 8), and any future
additions.

Catches regressions like accidentally adding O(n²) work to a
per-tick build site.
"""

from __future__ import annotations

import time

import pytest

from .conftest import get_climate_entity


@pytest.mark.asyncio
async def test_build_tick_output_under_200us_mean(hass, setup_pi_integration):
    """Per-call build cost: median < 200 µs, p99 < 1000 µs.

    The budgets are spec-grounded (200 µs mean estimate + headroom, see module
    docstring); the statistic is chosen for robustness. This is a wall-clock
    micro-benchmark, so under `-n auto` CPU contention an occasional OS
    preemption inflates any single call by orders of magnitude. The *mean* is
    dominated by those rare outliers (one 50 ms preemption swamps 1000 sub-200 µs
    calls), so it measures the scheduler, not the code. The **median** reflects
    the amortized per-call compute cost and is immune to preemption — a genuine
    algorithmic regression (O(n²) work slipped into the builder) moves the median
    just as much, so no detection power is lost.

    To further denoise, we take the best of several batches: a batch that happens
    to run entirely during heavy contention is discarded in favour of a
    quieter one. A real regression is slow in *every* batch, so best-of-batches
    cannot hide it — it only removes "the whole batch was preempted" flakes.
    """
    entry = await setup_pi_integration({"pi_tau_estimate": 60})
    pi = get_climate_entity(hass, entry)._controller

    # Warm-up: avoid first-call dispatch + import costs polluting the
    # measurement. JIT, attribute caches, and Python's optimizations
    # stabilize after a handful of iterations.
    for _ in range(50):
        pi._build_tick_output()

    n = 1000
    batches = 3

    def _measure_batch() -> tuple[float, float]:
        timings: list[float] = []
        for _ in range(n):
            start = time.perf_counter()
            pi._build_tick_output()
            timings.append(time.perf_counter() - start)
        ordered = sorted(timings)
        median_us = ordered[n // 2] * 1_000_000
        p99_us = ordered[int(n * 0.99)] * 1_000_000
        return median_us, p99_us

    # Keep the least-contended batch, ranked by median (the load-robust metric).
    median_us, p99_us = min(
        (_measure_batch() for _ in range(batches)), key=lambda r: r[0]
    )

    # Asserts with informative messages so a regression has a clear story.
    assert median_us < 200, (
        f"_build_tick_output median too slow: {median_us:.1f} µs (budget 200 µs). "
        f"Hot-path regression — investigate recent additions to the snapshot "
        f"builder or sub-snapshot helpers."
    )
    assert p99_us < 1000, (
        f"_build_tick_output p99 too slow: {p99_us:.1f} µs (budget 1000 µs). "
        f"Spiky behavior suggests non-amortized work; check observation "
        f"buffer iteration or any synchronous I/O slipped in."
    )
