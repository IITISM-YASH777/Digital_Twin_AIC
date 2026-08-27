"""P2 gate -- the forward simulation earns its keep.

Two claims are on trial:

  1. The twin's arrival forecast beats naive persistence by at least 30% MAE at
     a 15-minute horizon. If it does not, the forward simulator is decoration
     and every pressure forecast built on it is noise.

  2. A full 42-station, 90-minute forecast completes in under 150 ms, which is
     what makes it re-runnable every 30 simulated seconds and what makes the
     what-if scenarios interactive.

The persistence baseline is deliberately the stronger of the two obvious ones:
the line continues at its recently OBSERVED rate, not at nominal takt. Beating
nominal takt would be easy and would prove nothing.

Skipped when artifacts/ has not been generated; `make data` first.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from twin.config import load_line                                # noqa: E402
from twin.ingest.opcua_adapter import BuildSequence, ReplaySource  # noqa: E402
from twin.kernel import forward_sim as FS                        # noqa: E402
from twin.kernel.state import LineState                          # noqa: E402

TELEMETRY = ROOT / "artifacts" / "telemetry_visits.parquet"
REPLAY_DAY = 17
MIN_IMPROVEMENT = 0.30
MAX_FORECAST_MS = 150.0

pytestmark = pytest.mark.skipif(
    not TELEMETRY.exists(),
    reason="artifacts/telemetry_visits.parquet missing -- run `make data`")


@pytest.fixture(scope="module")
def setup():
    cfg = load_line("config/line_alpha.yaml")
    src = ReplaySource(TELEMETRY, cfg).restrict_to_days([REPLAY_DAY])
    full = src.window(src.t_min, src.t_max)
    seq = BuildSequence.from_telemetry(full, cfg.takt_s)

    actual = {}
    for vin, sid, te in zip(full["vin"].to_numpy(), full["station_id"].to_numpy(),
                            full["t_entry"].to_numpy()):
        if np.isfinite(te):
            actual[(int(vin), int(sid))] = float(te)
    return cfg, src, seq, actual


def _forecast_at(cfg, src, seq, t_now, horizon=90.0):
    st = LineState(cfg)
    st.ingest(src.window(src.t_min, t_now))
    snap = st.snapshot(t_now)
    return st, snap, FS.run(cfg, snap, seq.horizon(t_now, horizon),
                            st.in_flight(), horizon)


def _errors(cfg, src, seq, actual, horizon_min):
    twin, naive = [], []
    for k in range(1, 13):
        t_now = src.t_min + k * 1200.0
        st, snap, fc = _forecast_at(cfg, src, seq, t_now)

        recent = src.window(t_now - 1800.0, t_now)
        obs_cycle = float(np.nanmean(recent["cycle_time_s"].to_numpy()))

        for j in range(fc.vin.size):
            i0 = int(fc.start_station[j])
            vin = int(fc.vin[j])
            ready = fc.arrival_time[j, i0]
            for i in np.flatnonzero(fc.valid[j]):
                pred = fc.arrival_time[j, i]
                if not np.isfinite(pred) or (pred - t_now) > horizon_min * 60.0:
                    continue
                a = actual.get((vin, int(i) + 1))
                if a is None:
                    continue
                twin.append(abs(pred - a))
                naive.append(abs((ready + (i - i0) * obs_cycle) - a))
    return np.asarray(twin), np.asarray(naive)


def test_forecast_beats_persistence_at_15_minutes(setup):
    cfg, src, seq, actual = setup
    twin, naive = _errors(cfg, src, seq, actual, 15.0)
    assert twin.size > 500, "not enough comparable predictions to judge"
    improvement = 1.0 - twin.mean() / naive.mean()
    assert improvement >= MIN_IMPROVEMENT, (
        f"twin MAE {twin.mean():.1f}s vs persistence {naive.mean():.1f}s = "
        f"{improvement:.1%} improvement, gate is {MIN_IMPROVEMENT:.0%}")


def test_forecast_error_grows_with_horizon(setup):
    """Honesty check. If the 90-minute forecast were as accurate as the
    15-minute one, the model would be laundering the answer from somewhere."""
    cfg, src, seq, actual = setup
    near, _ = _errors(cfg, src, seq, actual, 15.0)
    far, _ = _errors(cfg, src, seq, actual, 90.0)
    assert far.mean() > near.mean(), (
        "forecast error does not degrade with horizon, which is not credible")


def test_forecast_runs_inside_the_latency_budget(setup):
    cfg, src, seq, _ = setup
    t_now = src.t_min + 4 * 3600.0
    st = LineState(cfg)
    st.ingest(src.window(src.t_min, t_now))
    snap = st.snapshot(t_now)
    horizon = seq.horizon(t_now, 90.0)
    in_flight = st.in_flight()

    FS.run(cfg, snap, horizon, in_flight, 90.0)          # warm
    times = []
    for _ in range(5):
        a = time.perf_counter()
        FS.run(cfg, snap, horizon, in_flight, 90.0)
        times.append((time.perf_counter() - a) * 1000.0)
    median = float(np.median(times))
    assert median < MAX_FORECAST_MS, (
        f"forward sim took {median:.0f} ms, budget is {MAX_FORECAST_MS:.0f} ms")


def test_confidence_widens_with_horizon(setup):
    """Forecast confidence must decay with distance, or the UI would present a
    90-minute guess with the same authority as a 5-minute one."""
    cfg, src, seq, _ = setup
    _, _, fc = _forecast_at(cfg, src, seq, src.t_min + 4 * 3600.0)
    mins = fc.horizon_minutes()[fc.valid]
    conf = fc.confidence[fc.valid]
    near = conf[mins < 15]
    far = conf[mins > 60]
    assert near.size and far.size
    assert near.mean() > far.mean() + 0.05, (
        f"confidence barely moves with horizon: {near.mean():.3f} near vs "
        f"{far.mean():.3f} far")


def test_forecast_covers_vehicles_not_yet_built(setup):
    """The whole point: pressure is computed for units that have not arrived."""
    cfg, src, seq, _ = setup
    t_now = src.t_min + 4 * 3600.0
    st, snap, fc = _forecast_at(cfg, src, seq, t_now)
    ahead = fc.arrival_time[fc.valid] > t_now
    assert ahead.mean() > 0.9, "most predictions should be about the future"
    assert (fc.start_station == 0).any(), "no not-yet-released vehicles in horizon"


def test_delay_propagates_downstream(setup):
    """Inject a slowdown at one station; downstream arrivals must move later.

    This is the 'delay propagates in both directions' requirement, tested on the
    direction that is easy to get wrong when blocking is modelled sloppily.
    """
    cfg, src, seq, _ = setup
    t_now = src.t_min + 4 * 3600.0
    st = LineState(cfg)
    st.ingest(src.window(src.t_min, t_now))
    snap = st.snapshot(t_now)
    horizon, in_flight = seq.horizon(t_now, 90.0), st.in_flight()

    base = FS.run(cfg, snap, horizon, in_flight, 90.0)

    slowed = st.snapshot(t_now)
    slowed.efficiency[19] *= 1.6                      # station 20 runs 60% slow
    after = FS.run(cfg, slowed, horizon, in_flight, 90.0)

    m = base.valid[:, 30] & after.valid[:, 30]        # station 31, downstream
    assert m.any()
    assert after.arrival_time[m, 30].mean() > base.arrival_time[m, 30].mean() + 1.0, \
        "a slowdown at station 20 did not delay arrivals at station 31"
