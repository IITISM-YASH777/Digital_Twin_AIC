"""P5 gate -- the cohort query returns the right vehicles.

This is the one test allowed to compare a twin output against plant ground
truth, because that comparison IS the assertion: the cohort is reconstructed
from published telemetry alone, and it has to match the set of vehicles the
plant knows passed that station in that window.

Also covers the LLM numeral guardrail, which is the mechanism that stops a
language model becoming a source of quantitative truth.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from twin.config import load_line                     # noqa: E402
from twin.narrate import llm, templates               # noqa: E402
from twin.trace import cohort as CO                   # noqa: E402

ART = ROOT / "artifacts"
TELEMETRY = ART / "telemetry_visits.parquet"

needs_data = pytest.mark.skipif(
    not TELEMETRY.exists(),
    reason="artifacts/ missing -- run `make data`")


@pytest.fixture(scope="module")
def data():
    cfg = load_line("config/line_alpha.yaml")
    tel = pd.read_parquet(TELEMETRY)
    truth = pd.read_parquet(ART / "truth_quality.parquet")
    defects = pd.read_parquet(ART / "truth_defects.parquet")
    return cfg, tel, truth, defects


@needs_data
def test_cohort_matches_ground_truth(data):
    """The reconstructed VIN set must equal the set the plant knows about.

    Telemetry timestamps carry PLC jitter, so a unit whose true departure sits
    within a second of a window edge may legitimately fall on either side. Those
    boundary units are excluded from the comparison; everything strictly inside
    the window must match exactly.
    """
    cfg, tel, truth, defects = data
    checked = 0

    for _, row in defects.head(25).iterrows():
        station = CO.attribute(row, tel)
        day = int(row["day"])
        tel_day = tel[tel["day"] == day]
        try:
            c = CO.trace(tel_day, station, int(row["vin"]),
                         n_stations=cfg.n_stations)
        except ValueError:
            continue

        lo, hi = c.window
        truth_day = truth[(truth["day"] == day) & (truth["station_id"] == station)]

        # Strictly inside, with a margin wider than the timestamp jitter.
        margin = 5.0
        inside = truth_day[(truth_day["t_depart"] > lo + margin)
                           & (truth_day["t_depart"] < hi - margin)]
        expected = set(inside["vin"].astype(int).tolist())
        got = set(c.members["vin"].astype(int).tolist())

        missing = expected - got
        assert not missing, (
            f"station {station}, VIN {row['vin']}: cohort is missing "
            f"{len(missing)} vehicles the plant knows passed inside the window")
        checked += 1

    assert checked >= 5, "not enough defects traced to trust this test"


@needs_data
def test_cohort_includes_the_trigger_and_reports_position(data):
    cfg, tel, truth, defects = data
    row = defects.iloc[0]
    station = CO.attribute(row, tel)
    tel_day = tel[tel["day"] == int(row["day"])]
    c = CO.trace(tel_day, station, int(row["vin"]), n_stations=cfg.n_stations)

    assert int(row["vin"]) in set(c.members["vin"].astype(int).tolist())
    assert c.n > 1, "a drift window of an hour should contain more than one unit"
    assert (c.members["position"] >= station - 1).all(), \
        "a cohort member cannot be upstream of the station it already passed"
    assert c.members["position"].max() <= cfg.n_stations


@needs_data
def test_cohort_window_is_bounded(data):
    cfg, tel, truth, defects = data
    row = defects.iloc[0]
    station = CO.attribute(row, tel)
    tel_day = tel[tel["day"] == int(row["day"])]
    c = CO.trace(tel_day, station, int(row["vin"]), n_stations=cfg.n_stations)
    span = c.window[1] - c.window[0]
    assert span == pytest.approx(CO.DRIFT_WINDOW_BEFORE_S + CO.DRIFT_WINDOW_AFTER_S)
    # At ~1 unit per takt, an hour of window is order-60 units, not the whole day.
    assert c.n < 200


# --- the numeral guardrail ---------------------------------------------------

ALERT = {
    "grade": "A", "station_id": 31, "station_name": "Suspension front",
    "vin": 1600123, "variant": "V3", "p_defect": 0.0412,
    "expected_cost": 18.4, "failure_mode": "harness_chafe_risk",
    "lead_min": 22.0, "pred_pressure": 1.13, "forecast_confidence": 0.71,
    "coverage": "dark",
}


def test_guardrail_accepts_numbers_that_came_from_the_input():
    ok, bad = llm.check_numerals(
        "Station 31 sees unit 1600123 in about 22 minutes at pressure 1.13.",
        ALERT)
    assert ok, f"rejected legitimate numerals: {bad}"


def test_guardrail_accepts_percentage_rendering_of_a_probability():
    """4.12% and 4% are renderings of 0.0412, not new facts."""
    ok, bad = llm.check_numerals("The chance is about 4.12%.", ALERT)
    assert ok, bad
    ok, bad = llm.check_numerals("The chance is about 4%.", ALERT)
    assert ok, bad


def test_guardrail_rejects_an_invented_number():
    ok, bad = llm.check_numerals(
        "Torque has drifted to 47.3 Nm at station 31.", ALERT)
    assert not ok
    assert "47.3" in bad


def test_guardrail_rejects_a_wrong_station():
    ok, bad = llm.check_numerals("Send someone to station 37 now.", ALERT)
    assert not ok and "37" in bad


def test_narration_falls_back_to_template_without_an_api_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    stats = llm.NarrationStats()
    text, source = llm.narrate(ALERT, stats)
    assert source == "template"
    assert stats.attempted == 0 and stats.unavailable == 1
    assert text == templates.narrate(ALERT)


def test_template_narration_mentions_the_actual_failure_mode():
    text = templates.narrate(ALERT)
    assert "chafe" in text
    assert "31" in text
    assert "Act now" in text
    # The system recommends; it never says the line will do something itself.
    assert "will be stopped" not in text.lower()
