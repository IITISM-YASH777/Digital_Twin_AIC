"""Time channel -- available at every station, including dark ones.

Everything here derives from entry/exit timestamps and the published build
sequence. No process instrumentation, no PLC tags, no camera. That matters
commercially: it is what a plant gets on day one, before any retrofit spend,
and ablation A2 measures exactly how far it gets you on its own.

The pressure features are the reason this channel carries real signal rather
than just describing the past. `pressure_forecast_at_arrival` comes from the
forward simulation and refers to a moment that has not happened yet.
"""
from __future__ import annotations

import numpy as np

from .base import Channel, StationContext


class TimeChannel(Channel):
    name = "time"
    feature_names = [
        # --- where the unit is in the plan --------------------------------
        "work_content_s",
        "consecutive_high_content",
        "minutes_into_shift",
        "horizon_min",
        # --- what the station has been doing lately -----------------------
        "cycle_time_dev",
        "cycle_time_sd",
        "blocked_s",
        "starved_s",
        "buffer_in",
        "buffer_out",
        "efficiency",
        "staleness_s",
        # --- pressure -----------------------------------------------------
        "pressure_now",
        "pressure_ewma_10",
        "pressure_forecast_at_arrival",
        "pressure_max_upstream_5",
        "predicted_available_s",
        "forecast_confidence",
    ]

    def is_available(self, station_id: int) -> bool:
        return True

    def features(self, ctx: StationContext) -> np.ndarray:
        cfg = ctx.cfg
        idx = ctx.station_idx
        planned = cfg.work_content[idx, ctx.variant]

        # Deviation of the station's recent mean cycle time from what the
        # process plan says a V1 should take there.
        cycle_mean = ctx.recent.cycle_mean[idx]
        cycle_dev = cycle_mean - cfg.work_content[idx, 0]

        out = np.column_stack([
            planned,
            ctx.consecutive_high_content,
            ctx.minutes_into_shift,
            ctx.horizon_min,

            cycle_dev,
            ctx.recent.cycle_sd[idx],
            ctx.recent.blocked_mean[idx],
            ctx.recent.starved_mean[idx],
            ctx.recent.buffer_in[idx],
            ctx.recent.buffer_out[idx],
            ctx.snap.efficiency[idx],
            np.minimum(ctx.snap.staleness_s[idx], 3600.0),

            ctx.snap.pressure_now[idx],
            ctx.snap.pressure_ewma[idx],
            ctx.pred_pressure,
            ctx.upstream_pressure_max5,
            ctx.pred_available_s,
            ctx.pred_confidence,
        ]).astype(np.float64)
        return out
