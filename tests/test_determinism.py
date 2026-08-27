"""Determinism -- two runs of the same seed produce identical bytes.

`make reproduce` is only meaningful if it actually reproduces. Every stochastic
component draws through twin.config.seed_for, and an un-seeded random call
anywhere is a bug this test is meant to catch.

The full 20-day generation takes ~22 s, which is too slow to run twice inside a
unit test, so this runs two days end to end -- plant, quality, inspection and
emission -- which exercises every seeded stream in the pipeline.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from twin.config import load_line, seed_for                      # noqa: E402
from twin.plant.emit import emit_visits                          # noqa: E402
from twin.plant.hidden import HiddenState, derive_characteristic_truth  # noqa: E402
from twin.plant.inspection import inspect                        # noqa: E402
from twin.plant.quality import generate_quality                  # noqa: E402
from twin.plant.world import simulate_day                        # noqa: E402


def _digest(obj) -> str:
    h = hashlib.sha256()
    for key in sorted(obj):
        arr = np.asarray(obj[key])
        h.update(key.encode())
        h.update(str(arr.dtype).encode())
        h.update(np.ascontiguousarray(np.nan_to_num(arr.astype(np.float64),
                                                    nan=-12345.0)).tobytes())
    return h.hexdigest()


def _run_two_days() -> tuple:
    cfg = load_line("config/line_alpha.yaml")
    rq = np.random.default_rng(seed_for("quality"))
    char_truth = derive_characteristic_truth(cfg, rq)
    ri = np.random.default_rng(seed_for("inspection"))
    re_ = np.random.default_rng(seed_for("emission"))

    visits, defects, margins = [], [], []
    for day in (1, 2):
        rng = np.random.default_rng(seed_for("hidden_state") + day)
        hidden = HiddenState(cfg, rng, day)
        d = simulate_day(cfg, hidden, rng, day, t0=(day - 1) * 86400.0,
                         vin_start=(day - 1) * 100000)
        q = generate_quality(cfg, char_truth, d, rq)
        visits.append(_digest(emit_visits(cfg, d, q, re_)))
        defects.append(_digest(inspect(cfg, d, q, ri)))
        margins.append(_digest({"m": q.margin_norm, "p": d.pressure}))
    return tuple(visits + defects + margins)


def test_two_runs_are_bit_identical():
    assert _run_two_days() == _run_two_days(), (
        "the pipeline is not deterministic under a fixed seed -- look for a "
        "random / np.random call that does not draw through config.seed_for")


def test_seed_streams_must_be_declared():
    """An undeclared stream is a silent global-RNG dependency waiting to happen."""
    import pytest
    with pytest.raises(KeyError):
        seed_for("a_stream_nobody_declared")


def test_declared_streams_are_distinct():
    from twin.config import load_seeds
    streams = load_seeds()["streams"]
    assert len(set(streams.values())) == len(streams), (
        "two seed streams share a value; they would move together and the "
        "components would stop being independently reproducible")
