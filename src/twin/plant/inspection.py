"""GROUND TRUTH -- stochastic detection at three inspection points.

Nothing on a real line is inspected with probability 1, and that imperfection is
the reason the latent-defect problem exists at all:

    in-station self-check   p = 0.15   full-tier stations only
    mid-line inspection     p = 0.45   for defects committed upstream of it
    end-of-line             p = 0.92   for whatever is left

The gap between `commit_time` and `detect_time` is the LATENT WINDOW. Every
vehicle that passed the committing station inside that window is a member of the
EXPOSED COHORT -- built under the same conditions, carrying the same risk, and
already downstream by the time anyone knows. That cohort is what
twin/trace/cohort.py reconstructs and it is the direct answer to "a defect
introduced early may not surface until much later".

A defect that survives end-of-line escapes to the field, which is where the
PFMEA cost_field column applies.
"""
from __future__ import annotations

import numpy as np

P_IN_STATION = 0.15
P_MID_LINE = 0.45
P_END_OF_LINE = 0.92

#: Detection point codes, ordered by how much a miss costs.
IN_STATION, MID_LINE, END_OF_LINE, ESCAPED = 0, 1, 2, 3
POINT_NAMES = {IN_STATION: "in_station", MID_LINE: "mid_line",
               END_OF_LINE: "end_of_line", ESCAPED: "escaped"}


def inspect(cfg, day, quality, rng: np.random.Generator) -> dict:
    """Resolve every committed defect to a detection point.

    Returns a dict of 1-D arrays, one entry per committed defect, ready to be
    written as a parquet table.
    """
    veh_idx, st_idx = np.nonzero(quality.defect)
    n = veh_idx.size
    if n == 0:
        return {k: np.array([], dtype=t) for k, t in (
            ("vin", np.int64), ("day", np.int64), ("commit_station", np.int64),
            ("commit_time", np.float64), ("detect_point", np.int64),
            ("detect_station", np.int64), ("detect_time", np.float64),
            ("latent_window_s", np.float64), ("characteristic", np.int64),
            ("cause", np.int64), ("margin_norm", np.float64))}

    mid_after = cfg.mid_line_inspection_after           # 1-based station id
    last = cfg.n_stations - 1

    commit_time = day.t_depart[veh_idx, st_idx]
    full_tier = cfg.has_param[st_idx]                   # full coverage == self-check

    detect_point = np.full(n, ESCAPED, dtype=np.int64)
    detect_station = np.full(n, -1, dtype=np.int64)
    detect_time = np.full(n, np.nan, dtype=np.float64)

    # --- 1. in-station self-check --------------------------------------
    caught = full_tier & (rng.random(n) < P_IN_STATION)
    detect_point[caught] = IN_STATION
    detect_station[caught] = st_idx[caught]
    detect_time[caught] = commit_time[caught]

    # --- 2. mid-line inspection ----------------------------------------
    # Only sees defects committed at or before the inspection station.
    upstream = (st_idx + 1) <= mid_after
    eligible = (~caught) & upstream
    hit = eligible & (rng.random(n) < P_MID_LINE)
    detect_point[hit] = MID_LINE
    detect_station[hit] = mid_after - 1
    detect_time[hit] = day.t_depart[veh_idx[hit], mid_after - 1]

    # --- 3. end of line -------------------------------------------------
    remaining = detect_point == ESCAPED
    hit = remaining & (rng.random(n) < P_END_OF_LINE)
    detect_point[hit] = END_OF_LINE
    detect_station[hit] = last
    detect_time[hit] = day.t_depart[veh_idx[hit], last]

    latent = detect_time - commit_time

    return dict(
        vin=day.vin[veh_idx],
        day=np.full(n, day.day, dtype=np.int64),
        commit_station=st_idx.astype(np.int64),
        commit_time=commit_time,
        detect_point=detect_point,
        detect_station=detect_station,
        detect_time=detect_time,
        latent_window_s=latent,
        characteristic=quality.worst_char[veh_idx, st_idx],
        cause=quality.cause[veh_idx, st_idx],
        margin_norm=quality.margin_norm[veh_idx, st_idx],
    )


def summarise(table: dict) -> dict:
    """Detection mix and latency, printed at dataset generation time."""
    pt = table["detect_point"]
    n = pt.size
    if n == 0:
        return {}
    out = {POINT_NAMES[k]: float((pt == k).mean()) for k in
           (IN_STATION, MID_LINE, END_OF_LINE, ESCAPED)}
    lat = table["latent_window_s"]
    seen = np.isfinite(lat)
    out["latent_median_min"] = float(np.median(lat[seen]) / 60.0) if seen.any() else 0.0
    out["latent_p90_min"] = float(np.percentile(lat[seen], 90) / 60.0) if seen.any() else 0.0
    out["n_defects"] = int(n)
    return out
