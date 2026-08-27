"""P1 gate -- the discrete-event simulation conserves vehicles and causality.

A DES that quietly loses or duplicates units produces plausible-looking metrics
built on nonsense. These invariants are cheap and they catch the whole class.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from twin.config import load_line, seed_for                       # noqa: E402
from twin.plant.hidden import HiddenState                         # noqa: E402
from twin.plant.world import build_sequence, simulate_day         # noqa: E402


@pytest.fixture(scope="module")
def day():
    cfg = load_line("config/line_alpha.yaml")
    rng = np.random.default_rng(seed_for("hidden_state") + 1)
    hidden = HiddenState(cfg, rng, 1)
    return cfg, simulate_day(cfg, hidden, rng, 1, t0=0.0, vin_start=0)


def test_every_vehicle_visits_every_station_once(day):
    cfg, d = day
    assert d.t_arrive.shape == (cfg.vehicles_per_shift * cfg.shifts_per_day,
                                cfg.n_stations)
    assert np.isfinite(d.t_arrive).all()
    assert np.isfinite(d.t_depart).all()
    assert len(np.unique(d.vin)) == d.n_vehicles, "duplicate VIN issued"


def test_flow_is_continuous(day):
    """A unit leaving station i is the same unit arriving at station i+1, at the
    same instant. Any gap here is a vehicle teleporting."""
    _, d = day
    np.testing.assert_allclose(d.t_arrive[:, 1:], d.t_depart[:, :-1], rtol=0, atol=1e-9)


def test_event_ordering_within_a_visit(day):
    _, d = day
    assert (d.t_start >= d.t_arrive - 1e-9).all(), "work started before the unit arrived"
    assert (d.t_finish > d.t_start).all(), "zero or negative service time"
    assert (d.t_depart >= d.t_finish - 1e-9).all(), "unit released before work finished"
    assert (d.blocked_s >= -1e-9).all()
    assert (d.starved_s >= -1e-9).all()


def test_a_station_holds_one_vehicle_at_a_time(day):
    """Vehicle j+1 cannot start at station i until vehicle j has departed it."""
    _, d = day
    assert (d.t_start[1:, :] >= d.t_depart[:-1, :] - 1e-9).all()


def test_buffer_capacity_is_never_exceeded(day):
    """At the moment unit j departs station i, the number of units downstream of
    i but not yet started at i+1 must not exceed that buffer's capacity."""
    cfg, d = day
    n_veh = d.n_vehicles
    k = np.arange(n_veh)
    for i in range(cfg.n_stations - 1):
        m = np.searchsorted(d.t_start[:, i + 1], d.t_depart[:, i], side="right")
        level = np.maximum(0, k - m + 1)
        cap = int(cfg.buffer_capacity[i])
        assert level.max() <= cap, (
            f"buffer after station {i + 1} reached {level.max()} units "
            f"against a capacity of {cap}")


def test_time_moves_forward_through_the_line(day):
    """Departure times at a given station are non-decreasing in build order --
    the line does not overtake itself."""
    _, d = day
    assert (np.diff(d.t_depart, axis=0) >= -1e-9).all()


def test_build_sequence_preserves_the_configured_model_mix():
    """Clustering changes the ORDER of variants, not the day's mix. If it moved
    the mix, every downstream work-content number would drift with it."""
    cfg = load_line("config/line_alpha.yaml")
    rng = np.random.default_rng(seed_for("build_sequence"))
    seq = build_sequence(cfg, rng, 40000)
    target = np.array([cfg.variant_mix[v] for v in ("V1", "V2", "V3")])
    realised = np.array([(seq == i).mean() for i in range(3)])
    np.testing.assert_allclose(realised, target, atol=0.02)


def test_build_sequence_actually_clusters():
    """...but it must still cluster, otherwise the high-content runs that create
    the pressure excursions never happen."""
    cfg = load_line("config/line_alpha.yaml")
    rng = np.random.default_rng(seed_for("build_sequence"))
    seq = build_sequence(cfg, rng, 40000)
    repeat_rate = float((np.diff(seq) == 0).mean())
    independent = float(sum(p * p for p in cfg.variant_mix.values()))
    assert repeat_rate > independent + 0.15, (
        f"variant sequence repeat rate {repeat_rate:.3f} is barely above the "
        f"independent-draw rate {independent:.3f}; clustering is not happening")
