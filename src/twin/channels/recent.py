"""Per-station rolling aggregates over a recent telemetry window.

Computed once per forecast and indexed into by every channel, so the cost of
summarising an hour of telemetry is paid once rather than once per scored row.

The feature build calls this ~2,000 times across 20 production days. Profiling
showed a pandas groupby implementation of this function was half the total
pipeline cost, so it is written as `np.bincount` reductions over the station
index instead. Two idioms carry most of the work:

  * NaN-aware mean/std: bincount the finite values and the finite COUNT
    separately, then divide. No masking pass, no groupby object.
  * last valid reading: fancy-index assignment keeps the LAST write when indices
    repeat, and the window arrives in timestamp order, so a single scattered
    assignment of the finite entries yields the latest value per station.

Everything here is strictly backward-looking from `t_now`. A station's recent
parameter drift is a property of the units it has ALREADY built; it is a
legitimate input to a prediction about the unit arriving in twenty minutes.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..ingest import schema

WINDOW_S = 3600.0          # one hour of history
DRIFT_SPLIT_S = 900.0      # "recent" half of the drift comparison: last 15 min

MEAN_COLUMNS = ("cycle_time_s", "blocked_s", "starved_s", "param_peak_z",
                "param_mean_z", "param_spread_z", "param_time_to_peak_frac")
LAST_COLUMNS = ("buffer_in", "buffer_out", "cycles_since_tool_change",
                "maint_due_flag", "estop_count_shift")


@dataclass
class RecentStats:
    """All arrays are (n_stations,) and indexed 0-based."""
    t_now: float
    n_records: np.ndarray
    cycle_mean: np.ndarray
    cycle_sd: np.ndarray
    blocked_mean: np.ndarray
    starved_mean: np.ndarray
    buffer_in: np.ndarray
    buffer_out: np.ndarray
    param_peak: np.ndarray
    param_mean: np.ndarray
    param_spread: np.ndarray
    param_ttp: np.ndarray
    param_drift: np.ndarray
    fault_count_1h: np.ndarray
    cycles_since_tool_change: np.ndarray
    maint_due_flag: np.ndarray
    estop_count_shift: np.ndarray
    vision: np.ndarray                    # (n_stations, VISION_DIM)


def _sums(idx, values, n):
    """(sum, count) of the finite entries of `values`, per station."""
    ok = np.isfinite(values)
    s = np.bincount(idx[ok], weights=values[ok], minlength=n)
    c = np.bincount(idx[ok], minlength=n).astype(np.float64)
    return s[:n], c[:n]


def _mean(idx, values, n):
    s, c = _sums(idx, values, n)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(c > 0, s / np.where(c > 0, c, 1.0), np.nan)


def _mean_std(idx, values, n):
    ok = np.isfinite(values)
    v = values[ok]
    i = idx[ok]
    s1 = np.bincount(i, weights=v, minlength=n)[:n]
    s2 = np.bincount(i, weights=v * v, minlength=n)[:n]
    c = np.bincount(i, minlength=n)[:n].astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(c > 0, s1 / np.where(c > 0, c, 1.0), np.nan)
        var = np.where(c > 1, s2 / np.where(c > 0, c, 1.0) - mean ** 2, np.nan)
        var = np.maximum(var, 0.0) * np.where(c > 1, c / np.maximum(c - 1, 1), np.nan)
    return mean, np.sqrt(var)


def _last_valid(idx, values, n):
    """Latest finite reading per station.

    Relies on the window arriving in timestamp order: with repeated indices,
    numpy fancy-index assignment keeps the last write.
    """
    out = np.full(n, np.nan, dtype=np.float64)
    ok = np.isfinite(values)
    out[idx[ok]] = values[ok]
    return out


def compute(cfg, window, t_now: float) -> RecentStats:
    """Summarise a telemetry window into per-station aggregates.

    `window` is a DataFrame of visit records with ts < t_now, in ts order.
    """
    n = cfg.n_stations
    blank = np.full(n, np.nan)
    if len(window) == 0:
        return RecentStats(
            t_now=t_now, n_records=np.zeros(n), cycle_mean=blank.copy(),
            cycle_sd=blank.copy(), blocked_mean=blank.copy(),
            starved_mean=blank.copy(), buffer_in=blank.copy(),
            buffer_out=blank.copy(), param_peak=blank.copy(),
            param_mean=blank.copy(), param_spread=blank.copy(),
            param_ttp=blank.copy(), param_drift=blank.copy(),
            fault_count_1h=np.zeros(n), cycles_since_tool_change=blank.copy(),
            maint_due_flag=blank.copy(), estop_count_shift=blank.copy(),
            vision=np.full((n, schema.VISION_DIM), np.nan))

    idx = window["station_id"].to_numpy().astype(np.int64) - 1
    col = lambda c: window[c].to_numpy().astype(np.float64)

    cycle_mean, cycle_sd = _mean_std(idx, col("cycle_time_s"), n)
    fault = col("fault_code")
    n_records = np.bincount(idx, minlength=n)[:n].astype(np.float64)
    faulted = np.isfinite(fault) & (fault > 0)
    fault_count = np.bincount(idx[faulted], minlength=n)[:n].astype(np.float64)

    # --- parameter drift ---------------------------------------------------
    # Has this station's process shifted against its own recent history? A
    # drifting torque curve is an equipment-degradation signature that no amount
    # of cycle-time watching would reveal.
    mean_z = col("param_mean_z")
    is_recent = window["ts"].to_numpy() >= (t_now - DRIFT_SPLIT_S)
    drift_r = _mean(idx[is_recent], mean_z[is_recent], n)
    drift_b = _mean(idx[~is_recent], mean_z[~is_recent], n)
    _, drift_sd = _mean_std(idx, mean_z, n)
    with np.errstate(invalid="ignore", divide="ignore"):
        drift = (drift_r - drift_b) / np.where(
            np.isfinite(drift_sd) & (drift_sd > 1e-6), drift_sd, np.nan)

    vision = np.column_stack([
        _mean(idx, col(f"vision_{d}"), n) for d in range(schema.VISION_DIM)])

    return RecentStats(
        t_now=t_now,
        n_records=n_records,
        cycle_mean=cycle_mean,
        cycle_sd=cycle_sd,
        blocked_mean=_mean(idx, col("blocked_s"), n),
        starved_mean=_mean(idx, col("starved_s"), n),
        buffer_in=_last_valid(idx, col("buffer_in"), n),
        buffer_out=_last_valid(idx, col("buffer_out"), n),
        param_peak=_mean(idx, col("param_peak_z"), n),
        param_mean=_mean(idx, mean_z, n),
        param_spread=_mean(idx, col("param_spread_z"), n),
        param_ttp=_mean(idx, col("param_time_to_peak_frac"), n),
        param_drift=drift,
        fault_count_1h=fault_count,
        cycles_since_tool_change=_last_valid(
            idx, col("cycles_since_tool_change"), n),
        maint_due_flag=_last_valid(idx, col("maint_due_flag"), n),
        estop_count_shift=_last_valid(idx, col("estop_count_shift"), n),
        vision=vision,
    )
