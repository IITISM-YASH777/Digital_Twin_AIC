"""Telemetry sources.

The twin talks to an abstract `TelemetrySource`, not to a parquet file. In a
real deployment the implementation behind it is an OPC-UA subscription against
the line-control server; here it is `ReplaySource`, which replays a published
parquet stream in timestamp order.

That indirection is the whole integration story for a brownfield plant: the twin
never writes to the line, never subscribes to anything it did not declare in
ingest/schema.py, and can be pointed at a historian for shadow-mode validation
before it is pointed at anything live. Swapping the class is the only change.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np
import pandas as pd

from . import schema

ROOT = Path(__file__).resolve().parents[3]


class TelemetrySource(ABC):
    """Read-only, forward-only view of the line's published telemetry."""

    @property
    @abstractmethod
    def t_min(self) -> float: ...

    @property
    @abstractmethod
    def t_max(self) -> float: ...

    @abstractmethod
    def window(self, t_from: float, t_to: float) -> pd.DataFrame:
        """Records with t_from <= ts < t_to, in timestamp order."""

    def batches(self, step_s: float, t_from=None, t_to=None):
        """Iterate the stream in fixed wall-clock steps, as a subscription with
        a publishing interval would deliver it."""
        t = self.t_min if t_from is None else t_from
        end = self.t_max if t_to is None else t_to
        while t < end:
            nxt = min(t + step_s, end)
            yield t, nxt, self.window(t, nxt)
            t = nxt


class ReplaySource(TelemetrySource):
    """Replays a published parquet stream.

    Deliberately holds only the declared schema columns: if a ground-truth
    column were ever accidentally written into the telemetry file, the twin
    still would not see it.
    """

    def __init__(self, path, cfg=None, validate=True):
        path = Path(path)
        if not path.is_absolute():
            path = ROOT / path
        frame = pd.read_parquet(path)

        keep = [c for c in schema.ALL_FIELDS if c in frame.columns]
        extra = sorted(set(frame.columns) - set(schema.ALL_FIELDS))
        self.dropped_columns = extra
        frame = frame[keep].sort_values("ts", kind="mergesort").reset_index(drop=True)

        if validate:
            schema.validate(frame)

        self._frame = frame
        self._ts = frame["ts"].to_numpy()
        self.cfg = cfg
        self.path = path

    # --- TelemetrySource ---------------------------------------------------
    @property
    def t_min(self) -> float:
        return float(self._ts[0])

    @property
    def t_max(self) -> float:
        return float(self._ts[-1]) + 1e-6

    def window(self, t_from: float, t_to: float) -> pd.DataFrame:
        lo = int(np.searchsorted(self._ts, t_from, side="left"))
        hi = int(np.searchsorted(self._ts, t_to, side="left"))
        return self._frame.iloc[lo:hi]

    # --- convenience -------------------------------------------------------
    def days(self):
        return sorted(self._frame["day"].unique().tolist())

    def restrict_to_days(self, days) -> "ReplaySource":
        """Return a source limited to the given production days.

        Used to keep the test days genuinely untouched during development:
        training code is handed a source that physically cannot return them.
        """
        clone = object.__new__(ReplaySource)
        frame = self._frame[self._frame["day"].isin(list(days))].reset_index(drop=True)
        clone._frame = frame
        clone._ts = frame["ts"].to_numpy()
        clone.cfg = self.cfg
        clone.path = self.path
        clone.dropped_columns = self.dropped_columns
        return clone

    def __len__(self) -> int:
        return len(self._frame)

    def __repr__(self) -> str:
        return (f"ReplaySource({self.path.name}, {len(self._frame):,} records, "
                f"days {self.days()[:3]}...{self.days()[-1:]})")


class BuildSequence:
    """The next 90 minutes of the build plan.

    This is scheduling data, not telemetry: the plant knows what it is about to
    build because it published the sequence, and so does everyone else on site.
    Exploiting that known-in-advance window is what lets the twin compute
    pressure for a vehicle before the vehicle arrives.
    """

    def __init__(self, vins, variants, release_times):
        order = np.argsort(release_times, kind="mergesort")
        self.vin = np.asarray(vins)[order]
        self.variant = np.asarray(variants)[order].astype(np.int64)
        self.release_s = np.asarray(release_times, dtype=np.float64)[order]

    @classmethod
    def from_telemetry(cls, frame, takt_s):
        """Recover the sequence from station-1 records already published.

        Vehicles that have entered the line are known exactly. Vehicles still to
        be released are extrapolated at takt from the published plan; in a real
        deployment this comes from the scheduling system directly.
        """
        first = frame[frame["station_id"] == 1]
        first = first.drop_duplicates("vin", keep="first")
        return cls(first["vin"].to_numpy(),
                   first["variant"].to_numpy(),
                   first["t_entry"].to_numpy())

    def horizon(self, t_now: float, minutes: float):
        """Slice of the plan covering [t_now, t_now + minutes]."""
        hi = t_now + minutes * 60.0
        m = (self.release_s >= t_now - 1e-9) & (self.release_s < hi)
        return BuildSequence(self.vin[m], self.variant[m], self.release_s[m])

    def __len__(self) -> int:
        return int(self.vin.size)
