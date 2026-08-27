"""Line configuration loader.

This module is deliberately shared by BOTH simulators, and that is safe, because
everything in it is engineering data: the layout, the takt, where the buffers
are and how big they are, which station has which sensors, the drawing tolerance
on each quality characteristic. A process engineer would hand you all of this on
day one of an engagement.

None of the plant's causal structure lives here. See docs/ARCHITECTURE.md.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
VARIANTS = ("V1", "V2", "V3")
VARIANT_INDEX = {v: i for i, v in enumerate(VARIANTS)}

#: Conveyor slots between two stations where no buffer is declared.
DEFAULT_INTERSTATION_SLOTS = 4

# Which channel blocks each sensor coverage tier can physically produce.
TIER_CHANNELS = {
    "full":    {"time": True, "param": True,  "machine": True},
    "partial": {"time": True, "param": False, "machine": True},
    "dark":    {"time": True, "param": False, "machine": False},
}


@dataclass(frozen=True)
class Station:
    id: int
    zone: str
    name: str
    coverage: str
    automation: str
    camera_retrofit: bool
    nominal_cycle_s: float
    variant_mult: dict

    @property
    def label(self) -> str:
        return f"S{self.id:02d} {self.name}"


@dataclass(frozen=True)
class Buffer:
    id: str
    after_station: int
    capacity: int


@dataclass(frozen=True)
class Characteristic:
    id: str
    station: int
    kind: str
    name: str
    part_family: str
    nominal: float
    tol_half_width: float
    unit: str


@dataclass
class LineConfig:
    """Immutable-in-practice view of one line, with numpy arrays precomputed for
    the discrete-event hot path. Station ids are 1-based; array indices are
    0-based, so `idx = station_id - 1` throughout."""

    id: str
    takt_s: float
    shifts_per_day: int
    shift_hours: int
    break_minutes: list
    variant_mix: dict
    variant_cluster_strength: float
    sequence_known_ahead_min: int
    mid_line_inspection_after: int
    zones: dict
    stations: list
    buffers: list
    characteristics: list
    part_families: list
    source_path: Path

    # derived
    n_stations: int = field(init=False)
    nominal_cycle_s: np.ndarray = field(init=False)
    work_content: np.ndarray = field(init=False)     # (n_stations, 3) seconds
    buffer_capacity: np.ndarray = field(init=False)  # (n_stations,) after station i
    has_param: np.ndarray = field(init=False)
    has_machine: np.ndarray = field(init=False)
    has_vision: np.ndarray = field(init=False)
    coverage: np.ndarray = field(init=False)
    automation: np.ndarray = field(init=False)
    chars_by_station: list = field(init=False)

    def __post_init__(self):
        n = len(self.stations)
        self.n_stations = n
        self.nominal_cycle_s = np.array([s.nominal_cycle_s for s in self.stations],
                                        dtype=np.float64)
        mult = np.array([[s.variant_mult[v] for v in VARIANTS] for s in self.stations],
                        dtype=np.float64)
        # required_work_content(station, variant) -- the numerator of pressure.
        self.work_content = self.nominal_cycle_s[:, None] * mult

        # A serial line with no declared buffer still has physical spacing --
        # carriers on the conveyor between stations. Two units is the standard
        # allowance and is what keeps a 42-station asynchronous line from
        # locking up on ordinary service-time variation.
        cap = np.full(n, DEFAULT_INTERSTATION_SLOTS, dtype=np.int64)
        for b in self.buffers:
            cap[b.after_station - 1] = b.capacity
        self.buffer_capacity = cap

        self.coverage = np.array([s.coverage for s in self.stations], dtype=object)
        self.automation = np.array([s.automation for s in self.stations], dtype=object)
        self.has_param = np.array([TIER_CHANNELS[s.coverage]["param"]
                                   for s in self.stations])
        self.has_machine = np.array([TIER_CHANNELS[s.coverage]["machine"]
                                     for s in self.stations])
        # A camera retrofit is the only way a sensor-poor station gets a second
        # channel. Fully instrumented stations do not need one.
        self.has_vision = np.array([s.camera_retrofit for s in self.stations])

        self.chars_by_station = [[] for _ in range(n)]
        for c in self.characteristics:
            self.chars_by_station[c.station - 1].append(c)

    # --- convenience ------------------------------------------------------
    @property
    def shift_seconds(self) -> int:
        return self.shift_hours * 3600

    @property
    def day_seconds(self) -> int:
        return self.shifts_per_day * self.shift_seconds

    @property
    def vehicles_per_shift(self) -> int:
        return int(self.shift_seconds // self.takt_s)

    def station(self, station_id: int) -> Station:
        return self.stations[station_id - 1]

    def zone_of(self, station_id: int) -> str:
        return self.stations[station_id - 1].zone

    def summary(self) -> str:
        cov = {}
        for s in self.stations:
            cov[s.coverage] = cov.get(s.coverage, 0) + 1
        parts = " ".join(f"{k}={v}" for k, v in sorted(cov.items()))
        return (f"line {self.id}: {self.n_stations} stations, takt {self.takt_s:.0f}s, "
                f"{len(self.characteristics)} characteristics, coverage[{parts}], "
                f"{int(self.has_vision.sum())} camera retrofits")


def load_line(path: str | Path) -> LineConfig:
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    ln = doc["line"]
    return LineConfig(
        id=ln["id"],
        takt_s=float(ln["takt_s"]),
        shifts_per_day=int(ln["shifts_per_day"]),
        shift_hours=int(ln["shift_hours"]),
        break_minutes=list(ln["break_minutes_into_shift"]),
        variant_mix=dict(ln["variant_mix"]),
        variant_cluster_strength=float(ln["variant_cluster_strength"]),
        sequence_known_ahead_min=int(ln["sequence_known_ahead_min"]),
        mid_line_inspection_after=int(ln["mid_line_inspection_after"]),
        zones={k: list(v) for k, v in ln["zones"].items()},
        stations=[Station(**s) for s in doc["stations"]],
        buffers=[Buffer(**b) for b in doc["buffers"]],
        characteristics=[Characteristic(**c) for c in doc["characteristics"]],
        part_families=list(doc["part_families"]),
        source_path=path,
    )


@lru_cache(maxsize=8)
def load_seeds(path: str | Path = "config/seeds.yaml") -> dict:
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    return yaml.safe_load(p.read_text(encoding="utf-8"))


def seed_for(stream: str) -> int:
    """Every stochastic component draws its seed through here. An un-seeded
    random call anywhere in the codebase is a bug (tests/test_determinism.py)."""
    seeds = load_seeds()
    if stream not in seeds["streams"]:
        raise KeyError(f"undeclared seed stream {stream!r}; add it to config/seeds.yaml")
    return int(seeds["master"] + seeds["streams"][stream])


def load_pfmea(path: str | Path = "config/pfmea.csv"):
    import pandas as pd
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    return pd.read_csv(p)
