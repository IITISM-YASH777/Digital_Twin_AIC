"""GROUND TRUTH boundary -- what the plant actually publishes.

Everything the twin will ever know passes through this file. Ground truth goes
in; a masked, noisy, partial OPC-UA-shaped stream comes out.

Two streams are published, from one masking pipeline:

  visits  one record per (vehicle, station), published at departure. This is the
          event stream a real OPC-UA subscription with a deadband produces, and
          it is what the twin's state estimator and feature builder consume.

  ticks   a true 1 Hz per-station sample stream. Emitting 1 Hz for all 20 days
          would be ~48M rows and would blow the 10-minute end-to-end budget for
          no analytical gain, so it is published only for the replay day(s).
          It exists to prove the ingest path handles fixed-rate sampling and to
          drive the live UI. Stated in docs/ASSUMPTIONS.md and LIMITATIONS.md.

Channel masking is driven entirely by the per-station `coverage` field in
config, so a different plant is a different YAML file and nothing else.

Injected faults, all of which the twin must survive:
  * Gaussian sensor noise on every continuous value
  * 0.5% dropped samples
  * stuck-at values (a sensor repeating its last reading)
  * one 20-minute comms outage per simulated day at a random station
"""
from __future__ import annotations

import numpy as np

# --- sensor error model -------------------------------------------------------
TIMESTAMP_NOISE_S = 0.35        # PLC timestamp jitter
PARAM_NOISE = 0.045             # gauge noise on normalised process values
DROP_RATE = 0.005               # dropped samples
STUCK_RATE = 0.004              # sensor repeats its previous reading
OUTAGE_MINUTES = 20             # one comms blackout per simulated day
VISION_DIM = 8


def _buffer_levels(day):
    """Units sitting in the buffer downstream of each station, at departure.

    Derived purely from entry/exit timestamps, which is why buffer occupancy is
    part of the always-available time channel even at a dark station: you do not
    need a PLC tag to count units, you need two timestamps per station.
    """
    n_veh, n_st = day.t_depart.shape
    k = np.arange(n_veh)
    out = np.zeros((n_veh, n_st), dtype=np.float64)
    for i in range(n_st - 1):
        # t_start[:, i+1] is non-decreasing, so units still in the buffer at
        # time t are exactly those with index <= j and start downstream > t.
        m = np.searchsorted(day.t_start[:, i + 1], day.t_depart[:, i], side="right")
        out[:, i] = np.maximum(0, k - m + 1)
    return out


def _cycles_since(events: np.ndarray) -> np.ndarray:
    """Units built at each station since its last tool change.

    A PLC exposes this as a counter that resets on the tool-change handshake, so
    it must actually reset -- a monotonic cumulative count would hand the model a
    disguised clock instead of a wear proxy.
    """
    n_veh = events.shape[0]
    idx = np.arange(n_veh)[:, None]
    last = np.maximum.accumulate(np.where(events, idx, -1), axis=0)
    return (idx - last).astype(np.float64)


def _count_within_shift(events: np.ndarray, shift: np.ndarray) -> np.ndarray:
    """Running event count that restarts at each shift change, as a shift
    counter on the line-control HMI does."""
    cum = np.cumsum(events.astype(np.float64), axis=0)
    out = cum.copy()
    for sh in np.unique(shift):
        rows = np.flatnonzero(shift == sh)
        if rows.size:
            out[rows] = cum[rows] - cum[rows[0]]
    return out


def _vision_embedding(day, quality, rng):
    """PROTOTYPE STUB -- see docs/LIMITATIONS.md item 1.

    In production this is an 8-dim embedding from a small CNN (MobileNetV3-Small
    backbone) trained on BlenderProc-rendered synthetic station imagery with
    domain randomisation.

    Here it is synthesised directly from the plant's observable action trace --
    hand-in-zone dwell, reach count, part-presence confidence, tool-pickup
    latency -- plus calibrated noise matched to the error profile such a model
    would have. Those four traces are things a camera genuinely can see; the
    synthesis is of the *encoder*, not of new information.

    We do NOT claim to run vision inference in this prototype.
    """
    n_veh, n_st = day.t_arrive.shape
    emb = np.full((n_veh, n_st, VISION_DIM), np.nan, dtype=np.float32)

    # The four observable traces, standardised per station.
    dwell = day.cycle_time_s
    reach = day.service_s / np.maximum(day.work_content_s, 1e-6)
    presence = 1.0 / (1.0 + np.abs(np.nan_to_num(quality.param_mean_z)))
    pickup = day.starved_s

    def _z(a):
        mu = a.mean(axis=0, keepdims=True)
        sd = a.std(axis=0, keepdims=True) + 1e-6
        return (a - mu) / sd

    traces = np.stack([_z(dwell), _z(reach), _z(presence), _z(pickup)], axis=-1)

    # A learned encoder mixes the traces; the mixing matrix is fixed per run so
    # the embedding is a stable function of the scene, as a real encoder is.
    mix = rng.normal(0.0, 1.0, size=(4, VISION_DIM))
    latent = traces @ mix

    # Error profile of a small CNN on domain-randomised synthetic data: mostly
    # good, with a heavy tail where the render gap bites.
    noise = rng.normal(0.0, 0.55, size=latent.shape)
    heavy = rng.random(latent.shape) < 0.06
    noise[heavy] *= 4.0
    emb[:] = (latent + noise).astype(np.float32)
    return emb


def emit_visits(cfg, day, quality, rng: np.random.Generator) -> dict:
    """Mask, corrupt and publish the per-visit event stream."""
    n_veh, n_st = day.t_arrive.shape
    st_ids = np.tile(np.arange(1, n_st + 1), (n_veh, 1))
    vins = np.repeat(day.vin[:, None], n_st, axis=1)
    variant = np.repeat(day.variant[:, None], n_st, axis=1)

    jitter = rng.normal(0.0, TIMESTAMP_NOISE_S, size=(n_veh, n_st, 2))
    t_entry = day.t_start + jitter[:, :, 0]
    t_exit = day.t_depart + jitter[:, :, 1]

    buf_out = _buffer_levels(day)
    buf_in = np.concatenate([np.zeros((n_veh, 1)), buf_out[:, :-1]], axis=1)

    # --- time channel: always available -------------------------------------
    rec = {
        "ts": t_exit.ravel(),
        "station_id": st_ids.ravel(),
        "vin": vins.ravel(),
        "variant": variant.ravel(),
        "day": np.full(n_veh * n_st, day.day, dtype=np.int64),
        "shift": np.repeat(day.shift[:, None], n_st, axis=1).ravel(),
        "t_entry": t_entry.ravel(),
        "t_exit": t_exit.ravel(),
        "cycle_time_s": (t_exit - t_entry).ravel(),
        "blocked_s": np.maximum(day.blocked_s + jitter[:, :, 1] * 0.4, 0.0).ravel(),
        "starved_s": np.maximum(day.starved_s + jitter[:, :, 0] * 0.4, 0.0).ravel(),
        "buffer_in": buf_in.ravel(),
        "buffer_out": buf_out.ravel(),
    }

    def _mask(values, available_mask, noise_sd=0.0):
        """NaN out a (n_veh, n_st) array wherever the station lacks the channel."""
        v = np.asarray(values, dtype=np.float64).copy()
        if noise_sd:
            v = v + rng.normal(0.0, noise_sd, size=v.shape)
        v[:, ~available_mask] = np.nan
        return v.ravel()

    # --- machine channel: full + partial tiers -------------------------------
    rec["fault_code"] = _mask(day.fault_code, cfg.has_machine)
    rec["cycles_since_tool_change"] = _mask(
        _cycles_since(day.tool_change), cfg.has_machine)
    rec["maint_due_flag"] = _mask(
        (day.wear_fraction > 0.85).astype(np.float64), cfg.has_machine)
    rec["estop_count_shift"] = _mask(
        _count_within_shift(day.stop_s > 0, day.shift), cfg.has_machine)

    # --- param channel: full tier only ---------------------------------------
    rec["param_peak_z"] = _mask(quality.param_peak_z, cfg.has_param, PARAM_NOISE)
    rec["param_mean_z"] = _mask(quality.param_mean_z, cfg.has_param, PARAM_NOISE)
    rec["param_spread_z"] = _mask(quality.param_spread_z, cfg.has_param, PARAM_NOISE)
    # A process curve that peaks late is a different failure signature from one
    # that peaks high; both are visible to a station that records the trace.
    ttp = 0.5 + 0.28 * np.tanh(np.nan_to_num(quality.param_mean_z))
    rec["param_time_to_peak_frac"] = _mask(ttp, cfg.has_param, PARAM_NOISE)

    # --- vision channel: camera retrofits only -------------------------------
    emb = _vision_embedding(day, quality, rng)
    for d in range(VISION_DIM):
        rec[f"vision_{d}"] = _mask(emb[:, :, d], cfg.has_vision)

    _inject_faults(cfg, rec, day, rng, n_veh, n_st)
    return rec


def _inject_faults(cfg, rec, day, rng, n_veh, n_st):
    """Dropped samples, stuck-at sensors and one comms outage per day."""
    n = n_veh * n_st
    corruptible = [k for k in rec if k not in
                   ("ts", "station_id", "vin", "variant", "day", "shift")]

    # --- dropped samples: individual tags go missing -------------------------
    for k in corruptible:
        v = rec[k]
        drop = rng.random(n) < DROP_RATE
        v = v.astype(np.float64)
        v[drop] = np.nan
        rec[k] = v

    # --- stuck-at: a sensor repeats its previous reading ---------------------
    for k in ("cycle_time_s", "param_peak_z", "param_mean_z", "fault_code"):
        flat = rec[k].astype(np.float64)
        stuck = rng.random(n_veh * n_st).reshape(n_veh, n_st)[1:] < STUCK_RATE
        idx = np.flatnonzero(stuck.ravel())
        if idx.size:
            row = idx // n_st + 1
            col = idx % n_st
            flat[row * n_st + col] = flat[(row - 1) * n_st + col]
        rec[k] = flat

    # --- one 20-minute comms outage at a random station ----------------------
    victim = int(rng.integers(0, n_st))
    ts = rec["ts"]
    lo = float(day.t_start[:, victim].min())
    hi = float(day.t_depart[:, victim].max()) - OUTAGE_MINUTES * 60.0
    if hi > lo:
        start = float(rng.uniform(lo, hi))
        end = start + OUTAGE_MINUTES * 60.0
        dark = (rec["station_id"] == victim + 1) & (ts >= start) & (ts < end)
        for k in corruptible:
            rec[k][dark] = np.nan
        rec["comms_outage"] = dark.astype(np.int8)
    else:
        rec["comms_outage"] = np.zeros(n, dtype=np.int8)
    return rec


def emit_ticks(cfg, day, quality, rng: np.random.Generator, hz: float = 1.0) -> dict:
    """True fixed-rate sampling for one day, for the live replay and to prove
    the ingest path handles 1 Hz. Roughly 2.4M rows for a 42-station day."""
    t_lo = float(day.t_start.min())
    t_hi = float(day.t_depart.max())
    grid = np.arange(t_lo, t_hi, 1.0 / hz)
    n_t, n_st = grid.size, day.t_arrive.shape[1]

    ts = np.repeat(grid[:, None], n_st, axis=1)
    st = np.tile(np.arange(1, n_st + 1), (n_t, 1))

    occupied = np.zeros((n_t, n_st), dtype=np.int8)
    state = np.zeros((n_t, n_st), dtype=np.int8)     # 0 idle 1 running 2 blocked
    vin_at = np.full((n_t, n_st), -1, dtype=np.int64)

    for i in range(n_st):
        start_i = np.searchsorted(day.t_start[:, i], grid, side="right") - 1
        valid = start_i >= 0
        idx = np.clip(start_i, 0, None)
        running = valid & (grid < day.t_finish[idx, i])
        blocked = valid & (grid >= day.t_finish[idx, i]) & (grid < day.t_depart[idx, i])
        occupied[:, i] = (running | blocked).astype(np.int8)
        state[running, i] = 1
        state[blocked, i] = 2
        vin_at[running | blocked, i] = day.vin[idx[running | blocked]]

    rec = {
        "ts": ts.ravel(),
        "station_id": st.ravel(),
        "day": np.full(n_t * n_st, day.day, dtype=np.int64),
        "occupied": occupied.ravel(),
        "state": state.ravel(),
        "vin": vin_at.ravel(),
    }
    drop = rng.random(rec["ts"].size) < DROP_RATE
    rec["state"] = np.where(drop, -1, rec["state"]).astype(np.int8)
    return rec
