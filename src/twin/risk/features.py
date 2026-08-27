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
            snap = state.snapshot(t)
            fc = FS.run(cfg, snap, seq.horizon(t, horizon_min),
                        state.in_flight(), horizon_min)
            if fc.vin.size:
                lead = fc.horizon_minutes()
                sel = fc.valid & (lead >= lo_lead) & (lead <= hi_lead)
                if sel.any():
                    rows, cols = np.nonzero(sel)
                    stats = recent_mod.compute(
                        cfg, day_src.window(t - recent_mod.WINDOW_S, t), t)
                    ups = _upstream_max(fc)

                    vin = fc.vin[rows]
                    arrival = fc.arrival_time[rows, cols]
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
                    blocks.append(X)
                    metas.append(pd.DataFrame({
                        "day": day, "vin": vin, "station_id": cols + 1,
                        "variant": fc.variant[rows], "t_now": t,
                        "pred_arrival": arrival,
                        "lead_min": lead[rows, cols],
                        "pred_pressure": fc.pressure[rows, cols],
                        "forecast_confidence": fc.confidence[rows, cols],
                    }))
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
