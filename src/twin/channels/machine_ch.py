"""Machine channel -- PLC discretes. Full and partial tiers.

Cheap to expose on any station whose controller is networked at all, which is
why partial-tier stations have it even without process instrumentation. It
carries the equipment-degradation story: how long since the tool was changed,
whether maintenance is already flagged, how often the station has faulted.
"""
from __future__ import annotations

import numpy as np

from .base import Channel, StationContext


class MachineChannel(Channel):
    name = "machine"
    feature_names = [
        "fault_count_1h",
        "cycles_since_tool_change",
        "maint_due_flag",
        "estop_count_shift",
        "station_up",
    ]

    def __init__(self, cfg):
        self._avail = {s.id: bool(cfg.has_machine[s.id - 1]) for s in cfg.stations}

    def is_available(self, station_id: int) -> bool:
        return self._avail.get(station_id, False)

    def features(self, ctx: StationContext) -> np.ndarray:
        idx = ctx.station_idx
        r = ctx.recent
        out = np.column_stack([
            r.fault_count_1h[idx],
            r.cycles_since_tool_change[idx],
            r.maint_due_flag[idx],
            r.estop_count_shift[idx],
            ctx.snap.up[idx].astype(np.float64),
        ]).astype(np.float64)
        return self._mask_unavailable(ctx, out)
