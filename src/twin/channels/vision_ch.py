"""Vision channel -- camera retrofit stations only.

READ THE DOCSTRING ON `features` BEFORE QUOTING ANY NUMBER THAT DEPENDS ON THIS
CHANNEL. It is a stub with a real interface, and the limitation is listed as
item 1 in docs/LIMITATIONS.md and stated out loud in the demo.

The channel exists in the build because the retrofit proposal is a real part of
the business case: a camera is the cheapest way to give a dark manual station a
second channel, and ablation A3 measures what that spend actually buys. What
would be dishonest is claiming to have trained the encoder.
"""
from __future__ import annotations

import numpy as np

from ..ingest import schema
from .base import Channel, StationContext


class VisionChannel(Channel):
    name = "vision"
    feature_names = [f"emb_{i}" for i in range(schema.VISION_DIM)]

    def __init__(self, cfg):
        self._avail = {s.id: bool(cfg.has_vision[s.id - 1]) for s in cfg.stations}

    def is_available(self, station_id: int) -> bool:
        return self._avail.get(station_id, False)

    def features(self, ctx: StationContext) -> np.ndarray:
        """
        PROTOTYPE STUB.

        In production this returns an 8-dim embedding from a small CNN
        (MobileNetV3-Small backbone) trained on BlenderProc-rendered synthetic
        station imagery with domain randomisation.

        Here the embedding is synthesised upstream, in the plant's emitter, from
        the plant's observable action trace -- hand-in-zone dwell, reach count,
        part-presence confidence, tool-pickup latency -- plus calibrated noise
        matched to the error profile such a model would have (see
        docs/ASSUMPTIONS.md section 4). Those four traces are things a camera
        genuinely can observe; what is synthesised is the ENCODER, not new
        information about the line.

        This channel itself does no synthesis: it reads the published embedding
        like any other tag, which is exactly what it would do in production. The
        swap is one class, in the emitter, on the plant side.

        We do NOT claim to run vision inference in this prototype.
        """
        out = ctx.recent.vision[ctx.station_idx, :].astype(np.float64)
        return self._mask_unavailable(ctx, out.copy())


class NullVisionChannel(VisionChannel):
    """Ablation A3: keep the interface, return all-NaN.

    Isolates what the camera retrofit contributes without changing the feature
    matrix shape, so the ablation compares like with like.
    """
    name = "vision"

    def is_available(self, station_id: int) -> bool:
        return False

    def features(self, ctx: StationContext) -> np.ndarray:
        return self._blank(ctx)
