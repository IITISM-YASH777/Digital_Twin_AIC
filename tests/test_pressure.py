"""Pressure definition -- monotonicity and boundary behaviour.

Pressure is the coupling variable the whole prototype rests on, and it is used
in two places that must agree: the plant computes it from quantities it knows,
the twin computes it from quantities it estimated. If the function itself
misbehaves at the boundaries, the two series diverge for reasons that have
nothing to do with estimation error and metric M6 becomes meaningless.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from twin.kernel import pressure as P                    # noqa: E402
from twin.plant.hidden import f_pressure                 # noqa: E402

TAKT = 60.0


def _avail(blocked=0.0, starved=0.0, late=0.0):
    return float(P.available_time(TAKT, blocked, starved, late))


def test_pressure_rises_with_work_content():
    a = _avail()
    grid = np.linspace(20, 80, 25)
    p = P.pressure(grid, a)
    assert (np.diff(p) > 0).all()


def test_pressure_falls_as_the_window_widens():
    grid = np.linspace(20, 60, 25)
    p = P.pressure(50.0, grid)
    assert (np.diff(p) < 0).all()


def test_blocking_shrinks_the_window_and_starving_widens_it():
    base = _avail()
    assert _avail(blocked=8.0) < base
    assert _avail(starved=8.0) > base


def test_lateness_shrinks_the_window_but_only_upward():
    base = _avail()
    assert _avail(late=600.0) < base
    # A unit that is EARLY does not get extra time -- the line does not slow
    # down to reward being ahead.
    assert _avail(late=-600.0) == base


def test_recovery_compression_is_capped():
    """No line asks an operator to absorb an unbounded catch-up."""
    huge = P.recovery_compression(1e6, TAKT)
    assert float(huge) == P.RECOVERY_CAP_FRACTION * TAKT


def test_available_time_is_clamped_both_ways():
    """Floor stops a blocking spike dividing by ~0. Ceiling stops chronic
    starving inflating the window past the station's physical work zone."""
    assert _avail(blocked=1e6) == P.FLOOR_FRACTION * TAKT
    assert _avail(starved=1e6) == P.MAX_WINDOW_FRACTION * TAKT


def test_transit_lateness_is_zero_on_a_perfectly_paced_line():
    """A unit taking exactly one takt per station is, by definition, on time."""
    i = np.arange(42)
    t_arrive = i * TAKT
    late = P.transit_lateness(t_arrive, 0.0, i, TAKT)
    np.testing.assert_allclose(late, 0.0, atol=1e-9)


def test_transit_lateness_measures_upstream_delay_only():
    i = np.arange(10)
    t_arrive = i * TAKT
    t_arrive[5:] += 90.0                    # a 90 s stop before station 6
    late = P.transit_lateness(t_arrive, 0.0, i, TAKT)
    assert late[:5].max() == 0.0
    np.testing.assert_allclose(late[5:], 90.0)


def test_causal_ewma_never_sees_the_current_observation():
    """The EWMA feeding available_time must lag by one unit. If it folded in the
    current unit's own blocked time, every pressure feature would leak the
    outcome it is supposed to predict."""
    values = np.array([0.0, 0.0, 0.0, 100.0, 0.0])
    out = P.ewma_series(values, alpha=0.5, init=0.0)
    assert out[3] == 0.0, "EWMA saw the spike on the same step it occurred"
    assert out[4] > 0.0, "EWMA failed to carry the spike forward"


# --- the knee -----------------------------------------------------------------

def test_bias_knee_is_flat_below_090():
    assert float(f_pressure(0.5)) == 0.0
    assert float(f_pressure(0.90)) == 0.0


def test_bias_knee_is_monotone_and_steepens_through_one():
    grid = np.linspace(0.85, 1.25, 200)
    y = f_pressure(grid)
    assert (np.diff(y) >= -1e-12).all(), "knee is not monotone"

    # Slope above 1.0 must be materially steeper than the slope just below it:
    # that gap is what makes a forward-simulated pressure forecast informative
    # where a lagging cycle-time control chart is not.
    lo = float(f_pressure(1.00) - f_pressure(0.95))
    hi = float(f_pressure(1.10) - f_pressure(1.05))
    assert hi > 2.5 * lo, f"knee too soft: {lo:.3f} below 1.0 vs {hi:.3f} above"


def test_bias_knee_saturates():
    """A pathological pressure must not produce an unbounded bias."""
    assert float(f_pressure(50.0)) == float(f_pressure(5.0)) == 1.5
