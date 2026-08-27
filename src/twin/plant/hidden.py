"""GROUND TRUTH -- hidden state and the causal structure behind every defect.

Nothing in this file is ever emitted as telemetry and nothing outside
src/twin/plant may import it (tests/test_isolation.py). The twin has to infer
the *consequences* of these variables from cycle times, process parameters and
machine state; it never gets to read them.

Five hidden causes, each mapped to one of the four defect classes the prototype
claims to distinguish:

    operator_fatigue + operator_skill  ->  operator variation
    tool_wear                          ->  equipment degradation
    lot_deviation                      ->  material / supplier
    ambient_temp + humidity            ->  environmental

Time pressure sits across all of them: it is the one cause that is *calculable
in advance*, which is the entire thesis of the prototype.

Per-characteristic sensitivities are derived here from the seed rather than
written into config/, so there is no file on disk the twin could read even by
accident.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# --- sensitivity profiles by characteristic kind ------------------------------
# Columns: pressure, wear, lot, env, skill.
# Read these as "how much of this characteristic's variation each cause owns".
# Paint is environment-dominated; harness routing and clip engagement are
# operator/pressure-dominated; welds and fluid fill are equipment-dominated.
# No column dominates the table -- that is what keeps the realised cause
# decomposition non-degenerate (asserted at dataset generation time).
CAUSES = ("pressure", "wear", "lot", "env", "skill")

SENSITIVITY = {
    "weld_nugget":       (0.30, 0.34, 0.20, 0.04, 0.12),
    "bolt_torque":       (0.36, 0.22, 0.14, 0.03, 0.25),
    "gap_flush":         (0.34, 0.15, 0.24, 0.07, 0.28),
    "sealant_bead":      (0.30, 0.18, 0.20, 0.22, 0.20),
    "paint_film":        (0.16, 0.16, 0.18, 0.46, 0.08),
    "orange_peel":       (0.14, 0.12, 0.14, 0.52, 0.08),
    "harness_clearance": (0.40, 0.08, 0.16, 0.03, 0.33),
    "clip_engagement":   (0.36, 0.11, 0.26, 0.04, 0.28),
    "glass_bond":        (0.28, 0.19, 0.23, 0.16, 0.22),
    "fluid_fill":        (0.22, 0.30, 0.09, 0.04, 0.13),
    "alignment_toe":     (0.31, 0.29, 0.13, 0.04, 0.19),
}

#: Process noise on each characteristic, as a fraction of tolerance half width.
NOISE_SD = {
    "weld_nugget": 0.185, "bolt_torque": 0.200, "gap_flush": 0.205,
    "sealant_bead": 0.195, "paint_film": 0.180, "orange_peel": 0.190,
    "harness_clearance": 0.200, "clip_engagement": 0.210, "glass_bond": 0.185,
    "fluid_fill": 0.165, "alignment_toe": 0.190,
}

#: Global scale on the summed bias. Tuned so the realised per-vehicle defect
#: rate lands inside the [1.5%, 3.5%] band required by the brief. Changing it
#: is the single knob for defect prevalence; scripts/generate_dataset.py
#: asserts the realised rate rather than trusting this constant.
BIAS_SCALE = 0.658

# --- driver functions ---------------------------------------------------------
# Each maps a hidden variable onto a dimensionless 0..~1.5 "how bad is it" value.


def f_pressure(p):
    """THE knee. Near-zero below 0.90, curving up through 1.0, steep above it.

    This shape is the reason a forward-simulated pressure forecast carries
    information that a lagging cycle-time control chart cannot: by the time the
    cycle time moves, the vehicle is already built.
    """
    p = np.asarray(p, dtype=np.float64)
    u = np.maximum(p - 0.90, 0.0)
    quad = (u / 0.12) ** 2 * 0.35
    steep = np.maximum(p - 1.00, 0.0) / 0.10 * 0.55
    return np.minimum(quad + steep, 1.5)


def f_wear(wear_fraction):
    """Accelerating degradation as a tool approaches its change interval."""
    w = np.clip(np.asarray(wear_fraction, dtype=np.float64), 0.0, 1.6)
    return w ** 1.5


def f_lot(lot_dev):
    """Material deviation in sd units, folded to magnitude."""
    return np.minimum(np.abs(np.asarray(lot_dev, dtype=np.float64)), 2.4) / 2.0


def f_env(temp_c, humidity_pct):
    """Distance from the process window centre, in normalised units."""
    t = (np.asarray(temp_c, dtype=np.float64) - 22.0) / 6.0
    h = (np.asarray(humidity_pct, dtype=np.float64) - 50.0) / 18.0
    return np.minimum(np.sqrt(t * t + h * h), 1.5)


def f_skill(skill, fatigue):
    """Only below-average skill hurts; fatigue hurts everyone."""
    s = np.maximum(1.0 - np.asarray(skill, dtype=np.float64), 0.0) / 0.15
    return np.minimum(s * 0.5 + np.asarray(fatigue, dtype=np.float64) * 0.85, 1.5)


@dataclass
class CharacteristicTruth:
    """Per-characteristic causal parameters. Derived from the seed, never
    written to config, never emitted."""
    index: int
    char_id: str
    station_index: int
    kind: str
    family_index: int
    sens: np.ndarray        # (5,) pressure, wear, lot, env, skill
    noise_sd: float
    direction: float        # +1/-1: which way the bias pushes the process value


def derive_characteristic_truth(cfg, rng) -> list:
    """Assign each characteristic its sensitivity vector and noise scale."""
    fam_index = {f: i for i, f in enumerate(cfg.part_families)}
    out = []
    for i, c in enumerate(cfg.characteristics):
        base = np.array(SENSITIVITY[c.kind], dtype=np.float64)
        jitter = rng.uniform(0.80, 1.20, size=base.size)
        out.append(CharacteristicTruth(
            index=i,
            char_id=c.id,
            station_index=c.station - 1,
            kind=c.kind,
            family_index=fam_index[c.part_family],
            sens=base * jitter,
            noise_sd=float(NOISE_SD[c.kind] * rng.uniform(0.90, 1.10)),
            direction=float(rng.choice((-1.0, 1.0))),
        ))
    return out


class HiddenState:
    """Evolving hidden state of the physical line.

    One instance per simulated day. Fatigue and tool wear advance per station
    visit; lot deviation is piecewise constant in vehicles; ambient drifts with
    a daily cycle plus an Ornstein-Uhlenbeck wander.
    """

    def __init__(self, cfg, rng: np.random.Generator, day: int):
        n = cfg.n_stations
        self.cfg = cfg
        self.rng = rng
        self.day = day
        self.n = n

        # --- operator skill: static per shift assignment -------------------
        # Manual stations vary far more than robot cells.
        # Operator-to-operator spread on a paced line is modest: line balancing
        # catches anyone far off standard long before a shift starts. A wider
        # draw here would turn one unlucky station into a permanent capacity
        # bottleneck for the whole day, which is a balancing failure rather
        # than the operator-variation defect class we mean to model.
        manual = np.array([a == "M" for a in cfg.automation])
        spread = np.where(manual, 0.062, np.where(cfg.automation == "HM", 0.046, 0.020))
        self.skill = np.clip(rng.normal(1.0, spread), 0.84, 1.16)

        # --- fatigue -------------------------------------------------------
        self.fatigue = np.zeros(n, dtype=np.float64)
        # Fatigue accrues only where a human is doing the work.
        self.fatigue_gain = np.where(manual, 1.0, np.where(cfg.automation == "HM", 0.55, 0.08))

        # --- tool wear -----------------------------------------------------
        self.tool_change_interval = rng.integers(380, 1250, size=n).astype(np.float64)
        # Start the day part-worn, as a real shift does.
        self.cycles_since_tool_change = (self.tool_change_interval
                                         * rng.uniform(0.0, 0.75, size=n))

        # --- material lots -------------------------------------------------
        n_fam = len(cfg.part_families)
        self.lot_size = rng.integers(240, 620, size=n_fam).astype(np.float64)
        self.lot_countdown = self.lot_size * rng.uniform(0.1, 1.0, size=n_fam)
        self.lot_deviation = self._draw_lots(n_fam)

        # --- ambient -------------------------------------------------------
        self.temp_phase = float(rng.uniform(0, 2 * np.pi))
        self.temp_base = float(rng.normal(22.0, 1.15))
        self.hum_base = float(rng.normal(50.0, 4.0))
        self.temp_ou = 0.0
        self.hum_ou = 0.0

        # --- station reliability ------------------------------------------
        # Automated stations fail less often but for longer when they do.
        # Tuned to ~0.4% station downtime, i.e. per-station availability
        # ~99.6%. Across 42 serial stations that is still a materially
        # disrupted line, which is the point of the buffers.
        self.mtbf_s = np.where(manual, 1.15e5, np.where(cfg.automation == "HM", 9.0e4, 7.0e4))
        self.stop_scale_s = np.where(manual, 42.0, np.where(cfg.automation == "HM", 70.0, 115.0))

    # --- lots -------------------------------------------------------------
    def _draw_lots(self, n_fam):
        """Most lots are fine; roughly one in twelve is a genuinely bad batch."""
        base = self.rng.normal(0.0, 0.55, size=n_fam)
        bad = self.rng.random(n_fam) < 0.085
        base[bad] += self.rng.normal(0.0, 1.9, size=int(bad.sum())) + 1.3 * np.sign(
            base[bad] + 1e-9)
        return base

    def advance_vehicle(self):
        """Called once per vehicle entering the line: age the material lots."""
        self.lot_countdown -= 1.0
        rolled = self.lot_countdown <= 0
        if np.any(rolled):
            idx = np.flatnonzero(rolled)
            fresh = self._draw_lots(idx.size)
            self.lot_deviation[idx] = fresh
            self.lot_size[idx] = self.rng.integers(240, 620, size=idx.size)
            self.lot_countdown[idx] = self.lot_size[idx]
        return rolled

    # --- fatigue and wear --------------------------------------------------
    def advance_station(self, station_index, dt_s, recent_pressure):
        """Age fatigue and tool wear for one station visit.

        Fatigue rises with time on shift and rises *faster* when the operator
        has recently been working above pressure 1.0 -- which is the feedback
        loop that makes a pressure spike leave a trail in later units.
        """
        base_rate = 1.0 / (4.2 * 3600.0)          # ~1.0 over a fatigue-only shift
        surge = max(0.0, float(recent_pressure) - 1.0) * 3.4 * base_rate
        gain = self.fatigue_gain[station_index]
        self.fatigue[station_index] = min(
            1.0, self.fatigue[station_index] + gain * (base_rate + surge) * dt_s)

        self.cycles_since_tool_change[station_index] += 1.0
        if (self.cycles_since_tool_change[station_index]
                >= self.tool_change_interval[station_index]):
            self.cycles_since_tool_change[station_index] = 0.0
            self.tool_change_interval[station_index] = float(
                self.rng.integers(380, 1250))
            return True                            # tool change happened
        return False

    def take_break(self, fraction=0.72):
        """Scheduled break: fatigue drops, it does not reset to zero."""
        self.fatigue *= (1.0 - fraction)

    def wear_fraction(self):
        return self.cycles_since_tool_change / self.tool_change_interval

    # --- ambient -----------------------------------------------------------
    def ambient(self, t_s):
        """Slow OU wander on top of a daily cycle. Called on a coarse grid."""
        day_frac = (t_s % 86400.0) / 86400.0
        temp = (self.temp_base
                + 3.1 * np.sin(2 * np.pi * day_frac + self.temp_phase)
                + self.temp_ou)
        hum = (self.hum_base
               - 7.0 * np.sin(2 * np.pi * day_frac + self.temp_phase)
               + self.hum_ou)
        return float(temp), float(hum)

    def step_ambient(self, dt_s):
        # A conditioned paint shop holds its window fairly well; the residual
        # wander is what occasionally pushes a batch out of process. A wider
        # draw here made environment the single dominant defect cause, which
        # would have made the four-class attribution story hollow.
        theta, sigma = 1.0 / 5400.0, 0.75
        self.temp_ou += (-theta * self.temp_ou * dt_s
                         + sigma * np.sqrt(dt_s / 3600.0) * self.rng.normal())
        self.hum_ou += (-theta * self.hum_ou * dt_s
                        + 2.0 * np.sqrt(dt_s / 3600.0) * self.rng.normal())
        self.temp_ou = float(np.clip(self.temp_ou, -5.0, 5.0))
        self.hum_ou = float(np.clip(self.hum_ou, -13.0, 13.0))
