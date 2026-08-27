"""P6 gate -- the demo boots and stays inside its frame budget.

Running the real Engine rather than mocking it, because the thing worth
protecting is that the live view is driven by the SAME pipeline the offline
metrics measured. A demo scored through a second, simpler path would be showing
a judge something the results never covered.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

ART = ROOT / "artifacts"
needs_model = pytest.mark.skipif(
    not (ART / "model.pkl").exists() or not (ART / "results.json").exists(),
    reason="artifacts missing -- run `make reproduce`")

#: The replay advertises 60x. The loop sleeps the REMAINDER of each 0.5 s tick,
#: so the claim holds as long as a tick's work fits inside that budget.
TICK_BUDGET_MS = 500.0


@pytest.fixture(scope="module")
def engine():
    from twin.api.server import Engine
    return Engine()


@needs_model
def test_engine_boots_and_produces_a_complete_floor_view(engine):
    d = engine.latest
    assert len(d["stations"]) == engine.cfg.n_stations
    assert len(d["heatmap"]["grid"]) == engine.cfg.n_stations
    assert set(d["kpi"]) >= {"stations_over_pressure_1", "mean_pressure",
                             "grade_a_alerts", "stale_stations"}
    # Every KPI carries its provenance, so the UI marker is never empty.
    for name, k in d["kpi"].items():
        assert k["provenance"], f"KPI {name} has no provenance string"


@needs_model
def test_tick_fits_the_replay_budget(engine):
    for _ in range(3):
        engine.advance(30.0)
    times = []
    for _ in range(6):
        t = time.perf_counter()
        engine.advance(30.0)
        times.append((time.perf_counter() - t) * 1000.0)
    median = float(np.median(times))
    assert median < TICK_BUDGET_MS, (
        f"tick took {median:.0f} ms against a {TICK_BUDGET_MS:.0f} ms budget; "
        "the replay cannot hold 60x")


@needs_model
def test_alerts_are_ordered_by_expected_cost(engine):
    alerts = engine.latest["alerts"]
    if len(alerts) < 2:
        pytest.skip("no alert queue in this frame")
    costs = [a["expected_cost"] for a in alerts]
    assert costs == sorted(costs, reverse=True), \
        "the alert queue is not ordered by expected cost"
    for a in alerts:
        assert a["grade"] in ("A", "B", "C")
        assert a["narrative"], "an alert reached the queue with no narration"


@needs_model
def test_responses_carry_no_nan(engine):
    """NaN is not JSON. It is also a legitimate value all over this system --
    an unmeasured pressure, a dark station's parameter channel -- so it reaches
    the response layer routinely and must be converted, not fillna'd away."""
    from twin.api.server import clean

    def walk(o, path="$"):
        if isinstance(o, float):
            assert np.isfinite(o), f"non-finite float survived at {path}"
        elif isinstance(o, dict):
            for k, v in o.items():
                walk(v, f"{path}.{k}")
        elif isinstance(o, (list, tuple)):
            for i, v in enumerate(o):
                walk(v, f"{path}[{i}]")

    walk(clean(engine.latest))
    walk(clean(engine._manager))
    walk(clean(engine._leadership))


@needs_model
def test_clean_converts_non_finite_to_null():
    from twin.api.server import clean
    out = clean({"a": float("nan"), "b": [1.0, float("inf")],
                 "c": np.float32("nan"), "d": np.int64(3)})
    assert out["a"] is None
    assert out["b"] == [1.0, None]
    assert out["c"] is None
    assert out["d"] == 3


@needs_model
def test_cohort_endpoint_returns_members(engine):
    for _ in range(40):
        engine.advance(30.0)
    d = engine.any_defect_for_demo()
    assert d, "no defect available to trace on the replay day"
    c = engine.cohort(d["station_id"], d["vin"])
    assert c["summary"]["n_members"] > 1
    assert c["narrative"]
    assert d["vin"] in [m["vin"] for m in c["members"]] or \
        c["summary"]["n_members"] > len(c["members"])   # list is truncated


@needs_model
def test_scenarios_rerun_the_forward_simulation(engine):
    out = engine.scenarios(buffer_station=37, slow_target=20)
    assert len(out) == 3
    slow = [s for s in out if s.key == "slow_station"][0]
    # A 50% slowdown must move something, in both directions.
    assert slow.affected_cells > 0
    delta = slow.per_station_delta
    finite = delta[np.isfinite(delta)]
    assert (finite > 1e-6).any(), "no station got worse under an injected slowdown"
    assert (finite < -1e-6).any(), \
        "no station got better -- delay is not propagating downstream as starving"
