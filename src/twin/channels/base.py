"""Channel abstraction.

A channel is a group of features that a station can only produce if it has the
instrumentation for it. The contract is deliberately blunt:

    is_available(station_id) -> bool
    features(ctx)            -> np.ndarray, NaN where unavailable

NaN is the honest answer for a dark station, and it is passed straight through
to the model. HistGradientBoostingRegressor handles NaN natively by learning a
default split direction per feature, so a station with no parameter channel is
not imputed to the fleet mean and then scored as if it had been measured. That
is the entire mechanism behind "graceful degradation" -- there is no separate
fallback model, no imputation step, and no code path that special-cases a dark
station. See docs/ARCHITECTURE.md.

`StationContext` is a BATCH view: one row per (vehicle, station) pair being
scored, with the per-station aggregates computed once and indexed into. Channels
therefore return (n_rows, n_features) and never loop over rows.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


@dataclass
class StationContext:
    """Everything a channel is allowed to look at, for a batch of rows.

    Note what is absent: any ground-truth quantity, and any observation made
    AFTER the vehicle reaches the station being scored. A feature that peeked at
    the visit it is predicting would score beautifully and mean nothing.
    """
    cfg: object
    t_now: float

    # --- per row -------------------------------------------------------
    station_idx: np.ndarray          # 0-based
    variant: np.ndarray
    vin: np.ndarray
    horizon_min: np.ndarray          # minutes until predicted arrival
    pred_pressure: np.ndarray
    pred_available_s: np.ndarray
    pred_confidence: np.ndarray
    pred_arrival_sd: np.ndarray
    consecutive_high_content: np.ndarray
    minutes_into_shift: np.ndarray

    # --- per station, indexed by station_idx ---------------------------
    snap: object                     # kernel.state.StateSnapshot
    recent: object                   # channels.recent.RecentStats
    upstream_pressure_max5: np.ndarray   # (n_rows,) from the forecast

    @property
    def n_rows(self) -> int:
        return int(self.station_idx.size)

    def per_station(self, arr) -> np.ndarray:
        """Broadcast a (n_stations,) array onto the row axis."""
        return np.asarray(arr, dtype=np.float64)[self.station_idx]


class Channel(ABC):
    name: str = "base"
    feature_names: list = []

    @abstractmethod
    def is_available(self, station_id: int) -> bool:
        """Can this station physically produce this channel?"""

    @abstractmethod
    def features(self, ctx: StationContext) -> np.ndarray:
        """(n_rows, len(feature_names)); NaN where unavailable."""

    # --- helpers ----------------------------------------------------------
    def availability_mask(self, cfg, station_idx: np.ndarray) -> np.ndarray:
        avail = np.array([self.is_available(s.id) for s in cfg.stations])
        return avail[station_idx]

    def _blank(self, ctx: StationContext) -> np.ndarray:
        return np.full((ctx.n_rows, len(self.feature_names)), np.nan,
                       dtype=np.float64)

    def _mask_unavailable(self, ctx: StationContext, out: np.ndarray) -> np.ndarray:
        ok = self.availability_mask(ctx.cfg, ctx.station_idx)
        out[~ok, :] = np.nan
        return out

    def __repr__(self) -> str:
        return f"{type(self).__name__}({len(self.feature_names)} features)"


def assemble(channels, ctx: StationContext):
    """Concatenate every channel's block into one feature matrix.

    Returns (X, names, channel_of) so that dropout and the ablations can address
    whole channel blocks by name rather than by remembering column offsets.
    """
    blocks, names, owner = [], [], []
    for ch in channels:
        block = ch.features(ctx)
        if block.shape != (ctx.n_rows, len(ch.feature_names)):
            raise ValueError(
                f"channel {ch.name} returned {block.shape}, expected "
                f"{(ctx.n_rows, len(ch.feature_names))}")
        blocks.append(block)
        names.extend(f"{ch.name}.{f}" for f in ch.feature_names)
        owner.extend([ch.name] * len(ch.feature_names))
    return np.hstack(blocks), names, owner
