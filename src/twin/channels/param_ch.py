"""Parameter channel -- in-process measurement. Full-tier stations only.

A station that records its own process trace can tell you the torque curve is
peaking late, or that the weld current has drifted against its own baseline over
the last hour. That is a different kind of evidence from cycle time: it is about
HOW the work was done, not how long it took.

Roughly 55% of stations at line alpha have it and 29% at line beta, which is why
ablation A3 and the sensor-maturity rollout tiers matter to the business case.
"""
from __future__ import annotations

import numpy as np

from .base import Channel, StationContext


class ParamChannel(Channel):
    name = "param"
    feature_names = [
        "peak",
        "mean_level",
        "spread",
        "time_to_peak",
        "area_under_curve",
        "z_vs_recent_baseline",
    ]

    def __init__(self, cfg):
        self._avail = {s.id: bool(cfg.has_param[s.id - 1]) for s in cfg.stations}

    def is_available(self, station_id: int) -> bool:
        return self._avail.get(station_id, False)

    def features(self, ctx: StationContext) -> np.ndarray:
        idx = ctx.station_idx
        r = ctx.recent
        # AUC of a normalised process trace is level x duration; with the trace
        # itself reduced at the edge, the station's mean level over its recent
        # cycle time is the faithful reconstruction.
        auc = r.param_mean[idx] * r.cycle_mean[idx]
        out = np.column_stack([
            r.param_peak[idx],
            r.param_mean[idx],
            r.param_spread[idx],
            r.param_ttp[idx],
            auc,
            r.param_drift[idx],
        ]).astype(np.float64)
        return self._mask_unavailable(ctx, out)
