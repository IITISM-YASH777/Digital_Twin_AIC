"""Latent-defect cohort tracing.

The problem, stated in the brief: *a defect introduced early in the line may not
surface until a much later inspection point, by which time many downstream units
may carry the same undetected issue.*

This is the direct answer. Given a defect found at end of line on VIN X and
attributed to station S, reconstruct every vehicle that passed station S inside
the drift window, score each one, and say where it is right now. The ones still
inside the line are the actionable half: they can still be pulled.

The reconstruction uses telemetry only -- the twin never gets to look up which
units the plant knows are bad. tests/test_cohort.py checks the recovered VIN set
against the plant's ground truth, which is the only place that comparison is
allowed to happen.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

#: How far either side of the suspect unit's pass to consider the station's
#: conditions unchanged. Thirty minutes each way is one tool-change interval's
#: worth of drift at this line's takt, and is a stated assumption.
DRIFT_WINDOW_BEFORE_S = 1800.0
DRIFT_WINDOW_AFTER_S = 1800.0


@dataclass
class Cohort:
    station_id: int
    trigger_vin: int
    trigger_pass_time: float
    window: tuple
    members: pd.DataFrame        # vin, pass_time, risk, position, in_line

    @property
    def n(self) -> int:
        return len(self.members)

    @property
    def n_in_line(self) -> int:
        return int(self.members["in_line"].sum())

    @property
    def at_risk(self) -> pd.DataFrame:
        return self.members.sort_values("risk", ascending=False)

    def summary(self) -> dict:
        return dict(
            station_id=self.station_id,
            trigger_vin=int(self.trigger_vin),
            window_minutes=round((self.window[1] - self.window[0]) / 60.0, 1),
            n_members=self.n,
            n_still_in_line=self.n_in_line,
            mean_risk=float(self.members["risk"].mean()) if self.n else float("nan"),
            max_risk=float(self.members["risk"].max()) if self.n else float("nan"),
        )


def trace(telemetry: pd.DataFrame, station_id: int, trigger_vin: int,
          risk_lookup=None, t_now: float | None = None,
          before_s=DRIFT_WINDOW_BEFORE_S, after_s=DRIFT_WINDOW_AFTER_S,
          n_stations: int | None = None) -> Cohort:
    """Reconstruct the exposed cohort for one attributed defect.

    `telemetry` is the published visit stream. `risk_lookup` maps
    (vin, station_id) -> P(defect) and is optional: without it the cohort is
    still recoverable, just unranked.
    """
    at_station = telemetry[telemetry["station_id"] == station_id].copy()

    # A dropped sample or a comms outage can lose t_exit while the record still
    # arrives with its publish timestamp. Falling back to `ts` matters here more
    # than anywhere else in the system: a unit missing from a containment list
    # is a unit that ships. Losing a tag must not lose the vehicle.
    t_pass_col = at_station["t_exit"].to_numpy(dtype=np.float64)
    at_station["_pass"] = np.where(np.isfinite(t_pass_col), t_pass_col,
                                   at_station["ts"].to_numpy(dtype=np.float64))

    trig = at_station[at_station["vin"] == trigger_vin]
    if trig.empty:
        raise ValueError(f"VIN {trigger_vin} has no record at station {station_id}")
    t_pass = float(trig["_pass"].iloc[0])

    lo, hi = t_pass - before_s, t_pass + after_s
    window = at_station[(at_station["_pass"] >= lo) & (at_station["_pass"] <= hi)]

    if t_now is None:
        t_now = float(telemetry["ts"].max())

    # Where is each of these units now? Last station it was seen departing.
    seen = telemetry[telemetry["ts"] <= t_now]
    last = (seen.sort_values("ts", kind="mergesort")
                .groupby("vin", sort=False)["station_id"].last())

    n_stations = n_stations or int(telemetry["station_id"].max())
    vins = window["vin"].to_numpy().astype(np.int64)
    position = np.array([int(last.get(v, 0)) for v in vins])

    risk = np.full(vins.size, np.nan)
    if risk_lookup is not None:
        risk = np.array([risk_lookup.get((int(v), int(station_id)), np.nan)
                         for v in vins])

    members = pd.DataFrame({
        "vin": vins,
        "pass_time": window["_pass"].to_numpy(),
        "variant": window["variant"].to_numpy(),
        "risk": risk,
        "position": position,
        # A unit that has not yet been seen at the final station is still on the
        # line and can still be pulled. That is the whole point of the panel.
        "in_line": position < n_stations,
    }).sort_values("pass_time").reset_index(drop=True)

    return Cohort(station_id=station_id, trigger_vin=int(trigger_vin),
                  trigger_pass_time=t_pass, window=(lo, hi), members=members)


def attribute(defect_row, telemetry: pd.DataFrame) -> int:
    """Which station committed a defect found downstream.

    In this prototype the plant publishes the committing station with the
    inspection record, so attribution is a lookup rather than an inference
    problem. A real deployment would attribute by intersecting the failure mode
    with the stations that apply that characteristic -- which is exactly what
    config/pfmea.csv encodes. Stated in docs/LIMITATIONS.md.
    """
    return int(defect_row["commit_station"]) + 1


def build_risk_lookup(meta: pd.DataFrame, proba) -> dict:
    """(vin, station_id) -> calibrated P(defect), for ranking cohort members."""
    return {(int(v), int(s)): float(p) for v, s, p in
            zip(meta["vin"].to_numpy(), meta["station_id"].to_numpy(),
                np.asarray(proba, dtype=np.float64))}
