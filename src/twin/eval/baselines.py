"""The three things this has to beat.

B0  base rate. A constant. If the model cannot beat this it has learned nothing.

B1  statistical process control -- Western Electric rules on station cycle time,
    alert on violation. This is the honest incumbent: it is what a plant with a
    competent quality engineer and no digital twin already does, it needs no new
    instrumentation, and it is genuinely informative. Beating it is the claim
    that forward-simulated pressure carries information a lagging control chart
    cannot, because by the time cycle time moves the vehicle is already built.

B2  reactive. No prediction at all; defects surface at end of line. This is the
    status quo and the ROI comparator for metric M5. It is not a ranking method
    and its PR-AUC is undefined -- it is scored on cohort exposure instead.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

#: Western Electric zone tests, in the standard formulation.
WE_RULES = (
    "1 point beyond 3 sigma",
    "2 of 3 consecutive beyond 2 sigma, same side",
    "4 of 5 consecutive beyond 1 sigma, same side",
    "8 consecutive on one side of centre",
)

#: Units used to establish the control limits before any rule can fire.
BASELINE_N = 60


def _we_violations(x: np.ndarray) -> np.ndarray:
    """Count of Western Electric rules violated at each point of a series.

    Control limits are established from the first BASELINE_N units of the
    series, as a quality engineer would establish them from a capability study,
    and then held fixed. Recomputing them on a rolling window would let a slow
    drift redefine "normal" and quietly disarm the chart -- which is exactly the
    failure mode SPC is criticised for and would be unfair to the baseline.
    """
    n = x.size
    out = np.zeros(n, dtype=np.float64)
    if n <= BASELINE_N:
        return out

    base = x[:BASELINE_N]
    base = base[np.isfinite(base)]
    if base.size < 10:
        return out
    mu = float(base.mean())
    sd = float(base.std(ddof=1))
    if not np.isfinite(sd) or sd <= 1e-9:
        return out

    z = (x - mu) / sd
    z = np.where(np.isfinite(z), z, 0.0)
    side = np.sign(z)

    beyond3 = np.abs(z) > 3.0
    beyond2 = np.abs(z) > 2.0
    beyond1 = np.abs(z) > 1.0

    out += beyond3.astype(np.float64)

    for k in range(2, n):
        w2 = beyond2[k - 2:k + 1] & (side[k - 2:k + 1] == side[k])
        if w2.sum() >= 2 and beyond2[k]:
            out[k] += 1.0
    for k in range(4, n):
        w1 = beyond1[k - 4:k + 1] & (side[k - 4:k + 1] == side[k])
        if w1.sum() >= 4 and beyond1[k]:
            out[k] += 1.0
    for k in range(7, n):
        s = side[k - 7:k + 1]
        if np.all(s == s[0]) and s[0] != 0:
            out[k] += 1.0

    out[:BASELINE_N] = 0.0
    return out


def spc_scores(cfg, source, days) -> pd.DataFrame:
    """B1 scores: per (day, station, timestamp), how many WE rules are violated.

    Returned as a long frame to be as-of joined onto the prediction rows.
    """
    rows = []
    for day in days:
        src = source.restrict_to_days([day])
        if len(src) == 0:
            continue
        frame = src.window(src.t_min, src.t_max)
        for station, grp in frame.groupby("station_id", sort=True):
            grp = grp.sort_values("ts", kind="mergesort")
            x = grp["cycle_time_s"].to_numpy(dtype=np.float64)
            v = _we_violations(x)
            rows.append(pd.DataFrame({
                "day": day, "station_id": int(station),
                "ts": grp["ts"].to_numpy(), "spc_violations": v}))
    if not rows:
        return pd.DataFrame(columns=["day", "station_id", "ts", "spc_violations"])
    return pd.concat(rows, ignore_index=True)


def spc_predict(meta: pd.DataFrame, scores: pd.DataFrame) -> np.ndarray:
    """As-of join: the violation count standing at each prediction instant.

    Strictly backward-looking -- the chart may only use units already built.
    """
    if scores.empty:
        return np.zeros(len(meta), dtype=np.float64)

    left = meta[["day", "station_id", "t_now"]].copy()
    left["_row"] = np.arange(len(left))
    left = left.sort_values("t_now", kind="mergesort")
    right = scores.sort_values("ts", kind="mergesort")

    merged = pd.merge_asof(
        left, right, left_on="t_now", right_on="ts",
        by=["day", "station_id"], direction="backward")
    merged = merged.sort_values("_row")
    out = merged["spc_violations"].to_numpy(dtype=np.float64)
    return np.nan_to_num(out, nan=0.0)


def reactive_exposure(truth_quality: pd.DataFrame, defects: pd.DataFrame,
                      cfg) -> dict:
    """B2 -- the status quo. Every defect runs its full latent window.

    No alert is ever raised, so exposure is the entire cohort built through the
    committing station between commit and end-of-line detection.
    """
    total, n = 0.0, 0
    end = float(truth_quality["t_depart"].max())
    for row in defects.itertuples(index=False):
        station = int(row.commit_station) + 1
        tc = float(row.commit_time)
        td = float(row.detect_time) if np.isfinite(row.detect_time) else end
        same = truth_quality[(truth_quality["station_id"] == station)
                             & (truth_quality["day"] == row.day)]
        total += float(((same["t_depart"] > tc) & (same["t_depart"] <= td)).sum())
        n += 1
    return dict(n_defects=n, exposed=total,
                mean_cohort=total / n if n else float("nan"))
