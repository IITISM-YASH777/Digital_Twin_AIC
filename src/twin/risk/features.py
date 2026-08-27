"""Assemble the feature frame.

The prediction unit is (vehicle, station): given everything the twin knows at
time T, what will the worst margin-to-specification be when THIS vehicle reaches
THAT station, roughly twenty minutes from now?

Two properties of this frame are worth defending, because they are what separate
a forecast from a post-hoc explanation:

  1. Every feature is strictly backward-looking from the forecast instant T,
     except the forward-simulated ones, which refer to the future and are
     computed by rolling the estimated line state forward. Nothing describes the
     visit being predicted.

  2. Rows are emitted at a controlled LEAD TIME. The twin re-forecasts every ten
     simulated minutes over a ninety-minute horizon, so each (vehicle, station)
     pair appears in about nine successive forecasts. Exactly one of those is
     kept -- the one closest to a twenty-minute lead -- so the training
     distribution has a consistent notion of "how far ahead" rather than
     silently mixing five-minute and eighty-minute predictions.

The realised lead-time distribution is reported as metric M4.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..channels import recent as recent_mod
from ..channels.base import StationContext, assemble
from ..ingest.opcua_adapter import BuildSequence
from ..kernel import forward_sim as FS
from ..kernel.state import LineState

FORECAST_CADENCE_S = 600.0        # re-forecast every 10 simulated minutes
LEAD_BAND_MIN = (10.0, 32.0)      # rows are only emitted inside this window
TARGET_LEAD_MIN = 20.0            # ...and the kept row is the closest to this
HORIZON_MIN = 90.0
UPSTREAM_N = 5


def default_channels(cfg, vision=True):
    from ..channels.machine_ch import MachineChannel
    from ..channels.param_ch import ParamChannel
    from ..channels.time_ch import TimeChannel
    from ..channels.vision_ch import NullVisionChannel, VisionChannel
    return [
        TimeChannel(),
        ParamChannel(cfg),
        MachineChannel(cfg),
        VisionChannel(cfg) if vision else NullVisionChannel(cfg),
    ]


def _consecutive_high_content(variant_by_vin: dict, vins: np.ndarray,
                              order: np.ndarray) -> dict:
    """Length of the run of non-base variants ending at each vehicle.

    Clustered high-content variants are what push a station past pressure 1.0
    for several units in a row, so the run length matters more than the single
    vehicle's variant.
    """
    out, run = {}, 0
    for vin in order:
        v = variant_by_vin.get(int(vin), 0)
        run = run + 1 if v > 0 else 0
        out[int(vin)] = run
    return out


def _upstream_max(fc: FS.Forecast, n: int = UPSTREAM_N) -> np.ndarray:
    """Max predicted pressure over the n stations immediately upstream.

    A blocking cascade shows up here before it shows up at the station itself.
    """
    p = np.where(fc.valid, fc.pressure, np.nan)
    out = np.full_like(p, np.nan)
    n_st = p.shape[1]
    for i in range(n_st):
        lo = max(0, i - n)
        if i == 0:
            continue
        with np.errstate(all="ignore"):
            block = p[:, lo:i]
            allnan = np.isnan(block).all(axis=1)
            m = np.nanmax(np.where(np.isnan(block), -np.inf, block), axis=1)
            out[:, i] = np.where(allnan, np.nan, m)
    return out


def build_at(cfg, day_src, seq, state, t, channels, runs, t0, day,
             horizon_min=HORIZON_MIN, lead_band=LEAD_BAND_MIN):
    """Feature rows for ONE forecast instant.

    Factored out so the live API server and the batch feature build run exactly
    the same code. A demo that scored rows through a second, subtly different
    path would be showing the judge something the metrics never measured.

    Returns (X, meta, names, owner, forecast, snapshot) -- the forecast is
    handed back because the floor view needs its pressure grid anyway.
    """
    lo_lead, hi_lead = lead_band
    snap = state.snapshot(t)
    fc = FS.run(cfg, snap, seq.horizon(t, horizon_min), state.in_flight(),
                horizon_min)
    if fc.vin.size == 0:
        return None, None, None, None, fc, snap

    lead = fc.horizon_minutes()
    sel = fc.valid & (lead >= lo_lead) & (lead <= hi_lead)
    if not sel.any():
        return None, None, None, None, fc, snap

    rows, cols = np.nonzero(sel)
    stats = recent_mod.compute(cfg, day_src.window(t - recent_mod.WINDOW_S, t), t)
    ups = _upstream_max(fc)

    vin = fc.vin[rows]
    arrival = fc.arrival_time[rows, cols]
    shift_len = cfg.shift_seconds
    into_shift = np.mod(arrival - t0, shift_len) / 60.0

    ctx = StationContext(
        cfg=cfg, t_now=t,
        station_idx=cols, variant=fc.variant[rows], vin=vin,
        horizon_min=lead[rows, cols],
        pred_pressure=fc.pressure[rows, cols],
        pred_available_s=fc.available_time[rows, cols],
        pred_confidence=fc.confidence[rows, cols],
        pred_arrival_sd=fc.arrival_sd[rows, cols],
        consecutive_high_content=np.array(
            [runs.get(int(v), 0) for v in vin], dtype=np.float64),
        minutes_into_shift=into_shift,
        snap=snap, recent=stats,
        upstream_pressure_max5=ups[rows, cols],
    )
    X, names, owner = assemble(channels, ctx)
    meta = pd.DataFrame({
        "day": day, "vin": vin, "station_id": cols + 1,
        "variant": fc.variant[rows], "t_now": t,
        "shift": np.minimum(((arrival - t0) // shift_len).astype(np.int64),
                            cfg.shifts_per_day - 1),
        "pred_arrival": arrival,
        "lead_min": lead[rows, cols],
        "pred_pressure": fc.pressure[rows, cols],
        "forecast_confidence": fc.confidence[rows, cols],
    })
    return X, meta, names, owner, fc, snap


def consecutive_high_content(seq):
    """Public wrapper: run length of non-base variants, keyed by VIN."""
    variant_by_vin = {int(v): int(x) for v, x in zip(seq.vin, seq.variant)}
    return _consecutive_high_content(variant_by_vin, seq.vin, seq.vin)


def build(cfg, source, days, channels=None, cadence_s=FORECAST_CADENCE_S,
         horizon_min=HORIZON_MIN, progress=False):
    """Return (X, meta, names, owner).

    `meta` is a DataFrame keyed by (day, vin, station_id) carrying the forecast
    context, so the target can be joined on afterwards by whoever is allowed to
    read it.
    """
    channels = channels or default_channels(cfg)
    lo_lead, hi_lead = LEAD_BAND_MIN
    blocks, metas = [], []
    names = owner = None

    for day in days:
        day_src = source.restrict_to_days([day])
        if len(day_src) == 0:
            continue
        full = day_src.window(day_src.t_min, day_src.t_max)
        seq = BuildSequence.from_telemetry(full, cfg.takt_s)
        variant_by_vin = {int(v): int(x) for v, x in zip(seq.vin, seq.variant)}
        runs = _consecutive_high_content(variant_by_vin, seq.vin, seq.vin)

        t0, t_end = day_src.t_min, day_src.t_max
        shift_len = cfg.shift_seconds
        state = LineState(cfg)
        t_prev = t0
        t = t0 + cadence_s

        while t < t_end:
            state.ingest(day_src.window(t_prev, t))
            X, m, nm, ow, _, _ = build_at(cfg, day_src, seq, state, t, channels,
                                          runs, t0, day, horizon_min,
                                          (lo_lead, hi_lead))
            if X is not None:
                blocks.append(X)
                metas.append(m)
                names, owner = nm, ow
            t_prev, t = t, t + cadence_s

        if progress:
            print(f"    day {day:2d}: {sum(len(m) for m in metas):>8,} rows so far")

    if not blocks:
        raise RuntimeError("no feature rows produced -- check the day list")

    X = np.vstack(blocks)
    meta = pd.concat(metas, ignore_index=True)

    # --- keep one row per (vehicle, station) --------------------------------
    meta["lead_err"] = (meta["lead_min"] - TARGET_LEAD_MIN).abs()
    keep = np.sort((meta.sort_values("lead_err", kind="mergesort")
                        .drop_duplicates(["day", "vin", "station_id"], keep="first")
                        .index.to_numpy()).copy())
    return X[keep], meta.loc[keep].drop(columns="lead_err").reset_index(drop=True), \
        names, owner


def attach_target(meta: pd.DataFrame, labels: pd.DataFrame) -> np.ndarray:
    """Join the measured margin onto the feature rows.

    `labels` is the plant's quality-measurement historian -- what an in-station
    gauge or an inspection bay recorded, including its own gauge error. It is
    NOT the plant's hidden state, and it is the same feed a real deployment
    would train on.
    """
    key = ["day", "vin", "station_id"]
    merged = meta[key].merge(labels[key + ["measured_margin_norm"]],
                             on=key, how="left")
    return merged["measured_margin_norm"].to_numpy(dtype=np.float64)


# --- training-set construction -----------------------------------------------

#: Share of the lower tail kept in full when subsampling for training.
TAIL_FRACTION = 0.10


def tail_preserving_sample(X, y, n_target, rng, tail_fraction=TAIL_FRACTION):
    """Subsample rows while keeping the whole lower tail of the margin.

    Defects sit at margin < 0, which is roughly one row in 1,700. A uniform
    subsample down to 150k rows therefore keeps only about ninety of them, and
    the extreme tail that determines P(margin < 0) is fitted on almost nothing.

    So: keep EVERY row in the lowest `tail_fraction` of the margin distribution,
    subsample the rest, and hand the survivors a sample weight equal to the
    reciprocal of their inclusion probability. The weighted empirical
    distribution is then unbiased -- which matters, because quantile loss is
    estimating positions in exactly that distribution and would otherwise be
    pulled downward by the enriched tail.

    Returns (X, y, sample_weight).
    """
    y = np.asarray(y, dtype=np.float64)
    finite = np.isfinite(y)
    idx_all = np.flatnonzero(finite)
    if idx_all.size <= n_target:
        return X[idx_all], y[idx_all], np.ones(idx_all.size)

    cut = np.quantile(y[idx_all], tail_fraction)
    is_tail = y[idx_all] <= cut
    tail_idx = idx_all[is_tail]
    bulk_idx = idx_all[~is_tail]

    n_bulk = max(int(n_target - tail_idx.size), 1000)
    n_bulk = min(n_bulk, bulk_idx.size)
    keep_bulk = rng.choice(bulk_idx, size=n_bulk, replace=False)

    keep = np.concatenate([tail_idx, keep_bulk])
    order = np.argsort(keep)
    keep = keep[order]

    w = np.empty(keep.size, dtype=np.float64)
    in_tail = np.isin(keep, tail_idx, assume_unique=True)
    w[in_tail] = 1.0
    w[~in_tail] = bulk_idx.size / float(n_bulk)
    return X[keep], y[keep], w
