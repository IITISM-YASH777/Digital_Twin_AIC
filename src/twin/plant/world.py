"""GROUND TRUTH -- discrete-event simulation of the physical line.

Asynchronous serial line with finite buffers and blocking-after-service, which
is the standard abstraction for a mixed-model assembly line and the one the
buffer capacities in config/*.yaml are expressed against.

The recursion, for vehicle j at station i with buffer capacity B after i:

    t_arrive[i][j] = t_depart[i-1][j]
    t_start [i][j] = max(t_arrive[i][j], t_depart[i][j-1])        # station free
    t_finish[i][j] = t_start[i][j] + service[i][j]
    t_depart[i][j] = max(t_finish[i][j], t_start[i+1][j-B])       # blocking

The last term is the finite-buffer condition: vehicle j cannot enter the buffer
between i and i+1 until vehicle j-B has left it, i.e. has started service
downstream. Every dependency is either an earlier station in this sweep or an
earlier vehicle, so a single vehicle-major pass is exact -- no iteration to
convergence, no approximation.

The loop is vehicle-major and not vectorised, deliberately: service time depends
on operator fatigue, fatigue depends on recent time pressure, and pressure
depends on the timings the loop is producing. That feedback is the mechanism the
prototype exists to demonstrate, so it is simulated honestly rather than
linearised away. Everything downstream of the loop (quality, emission) IS
vectorised; see the profile printed by scripts/generate_dataset.py.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..kernel import pressure as P

# Service time responds to hidden state by these amounts. Stated in ASSUMPTIONS.
FATIGUE_TIME_PENALTY = 0.07      # a fully fatigued operator is 7% slower
WEAR_TIME_PENALTY = 0.04         # a fully worn tool costs 4% more cycle time
#: Skill moves cycle time far less than it moves quality: a 12% skill deficit
#: costs ~5% cycle time but a much larger share of the margin-to-spec budget.
#: Dividing service time by skill directly would turn one below-average draw
#: into a permanent capacity bottleneck, which is a balancing failure rather
#: than the operator-variation defect class being modelled.
SKILL_TIME_SENSITIVITY = 0.45
SERVICE_NOISE_SD = {"M": 0.105, "HM": 0.065, "H": 0.028}


@dataclass
class DayResult:
    """Everything one simulated production day produced.

    Arrays shaped (n_vehicles, n_stations) unless noted. This object is GROUND
    TRUTH: emit.py decides which slivers of it become telemetry.
    """
    day: int
    t_arrive: np.ndarray
    t_start: np.ndarray
    t_finish: np.ndarray
    t_depart: np.ndarray
    service_s: np.ndarray
    blocked_s: np.ndarray
    starved_s: np.ndarray
    cycle_time_s: np.ndarray
    stop_s: np.ndarray
    available_time_s: np.ndarray
    pressure: np.ndarray
    lateness_s: np.ndarray
    work_content_s: np.ndarray
    tool_change: np.ndarray
    # hidden context, per visit
    fatigue: np.ndarray
    wear_fraction: np.ndarray
    skill: np.ndarray
    temp_c: np.ndarray
    humidity: np.ndarray
    fault_code: np.ndarray
    # per vehicle
    vin: np.ndarray                 # (n_vehicles,) int
    variant: np.ndarray             # (n_vehicles,) int index into VARIANTS
    shift: np.ndarray               # (n_vehicles,)
    lot_deviation: np.ndarray       # (n_vehicles, n_families)

    @property
    def n_vehicles(self) -> int:
        return self.t_arrive.shape[0]

    @property
    def n_stations(self) -> int:
        return self.t_arrive.shape[1]


def build_sequence(cfg, rng, n_vehicles):
    """Variant sequence with realistic clustering.

    A first-order Markov chain whose self-transition is boosted by
    `variant_cluster_strength`. Constructed so the stationary distribution is
    exactly the configured variant mix -- clustering changes the *ordering*
    (and therefore the pressure profile), not the day's model mix.
    """
    mix = np.array([cfg.variant_mix[v] for v in ("V1", "V2", "V3")], dtype=np.float64)
    mix = mix / mix.sum()
    s = float(cfg.variant_cluster_strength)
    seq = np.empty(n_vehicles, dtype=np.int64)
    cur = int(rng.choice(3, p=mix))
    for j in range(n_vehicles):
        seq[j] = cur
        probs = (1.0 - s) * mix
        probs[cur] += s
        cur = int(rng.choice(3, p=probs / probs.sum()))
    return seq


def _stop_schedule(cfg, hidden, rng, n_vehicles):
    """Unplanned station stops, attached to the visit they interrupt.

    Number of stops per station over the day is Poisson with the station's MTBF;
    duration is lognormal with an automation-dependent scale. Attaching a stop
    to a visit (rather than to a wall-clock instant) keeps the recursion exact
    while still propagating the delay downstream as blocking and upstream as
    starving, which is what the twin has to learn to anticipate.
    """
    n = cfg.n_stations
    stop = np.zeros((n_vehicles, n), dtype=np.float64)
    code = np.zeros((n_vehicles, n), dtype=np.int64)
    horizon_s = n_vehicles * cfg.takt_s
    for i in range(n):
        lam = horizon_s / float(hidden.mtbf_s[i])
        k = int(rng.poisson(lam))
        if k == 0:
            continue
        where = rng.choice(n_vehicles, size=k, replace=False)
        dur = rng.lognormal(mean=np.log(hidden.stop_scale_s[i]), sigma=0.85, size=k)
        stop[where, i] = np.minimum(dur, 1800.0)
        code[where, i] = rng.integers(1000, 1099, size=k)
    return stop, code


def simulate_day(cfg, hidden, rng, day: int, t0: float, vin_start: int) -> DayResult:
    """Run one production day (two shifts) and return the full ground truth."""
    n = cfg.n_stations
    n_veh = cfg.vehicles_per_shift * cfg.shifts_per_day
    takt = cfg.takt_s

    variant = build_sequence(cfg, rng, n_veh)
    stop_s, fault_code = _stop_schedule(cfg, hidden, rng, n_veh)

    work_content = cfg.work_content                 # (n, 3)
    cap = cfg.buffer_capacity                       # (n,)
    noise_sd = np.array([SERVICE_NOISE_SD[a] for a in cfg.automation])

    # Pre-drawn multiplicative service noise: the loop must stay tight.
    svc_noise = np.exp(rng.normal(0.0, 1.0, size=(n_veh, n)) * noise_sd[None, :]
                       - 0.5 * noise_sd[None, :] ** 2)

    z = lambda: np.zeros((n_veh, n), dtype=np.float64)
    t_arrive, t_start, t_finish, t_depart = z(), z(), z(), z()
    service_s, blocked_s, starved_s = z(), z(), z()
    avail_a, press_a, late_a, work_a = z(), z(), z(), z()
    fat_a, wear_a, temp_a, hum_a = z(), z(), z(), z()
    tool_change = np.zeros((n_veh, n), dtype=bool)
    lot_dev = np.zeros((n_veh, len(cfg.part_families)), dtype=np.float64)

    # Causal EWMAs of per-unit blocked/starved seconds -- the inputs to
    # available_time. Seeded at zero: the line starts empty and on schedule.
    blocked_ewma = np.zeros(n, dtype=np.float64)
    starved_ewma = np.zeros(n, dtype=np.float64)
    recent_pressure = np.ones(n, dtype=np.float64)
    t_free = np.full(n, t0, dtype=np.float64)       # when station i is next free

    skill = hidden.skill
    alpha = P.EWMA_ALPHA
    floor = P.FLOOR_FRACTION * takt
    ceil_ = P.MAX_WINDOW_FRACTION * takt
    rec_amort = P.RECOVERY_AMORTISE_UNITS
    rec_cap = P.RECOVERY_CAP_FRACTION * takt

    shift_len = cfg.shift_seconds
    breaks = [b * 60.0 for b in cfg.break_minutes]
    next_break = list(breaks)
    shift_of = np.zeros(n_veh, dtype=np.int64)

    temp_c, humidity = hidden.ambient(t0)

    for j in range(n_veh):
        hidden.advance_vehicle()
        lot_dev[j] = hidden.lot_deviation

        release = t0 + j * takt                      # scheduled start of build
        sh = int(min(j // cfg.vehicles_per_shift, cfg.shifts_per_day - 1))
        shift_of[j] = sh

        # Ambient advances on the vehicle grid (~takt resolution).
        hidden.step_ambient(takt)
        temp_c, humidity = hidden.ambient(release)

        # Scheduled breaks relieve fatigue across the line.
        into_shift = release - t0 - sh * shift_len
        if next_break and into_shift >= next_break[0]:
            hidden.take_break()
            next_break.pop(0)
        if sh == 1 and len(next_break) == 0 and into_shift < 60.0:
            next_break = list(breaks)                # second shift, fresh crew

        var = int(variant[j])
        prev_depart = release                        # vehicle enters station 1
        fatigue = hidden.fatigue
        wear = hidden.wear_fraction()

        for i in range(n):
            arrive = prev_depart
            free = t_free[i]

            # --- pressure, from causal quantities only ---------------------
            # Delay accumulated upstream of here, inside the line.
            # See kernel.pressure.transit_lateness.
            lateness = (arrive - release) - i * takt
            comp = lateness / rec_amort
            if comp < 0.0:
                comp = 0.0
            elif comp > rec_cap:
                comp = rec_cap
            avail = takt - blocked_ewma[i] + starved_ewma[i] - comp
            if avail < floor:
                avail = floor
            elif avail > ceil_:
                avail = ceil_
            work = work_content[i, var]
            press = work / avail

            # --- service time ---------------------------------------------
            svc = (work * (1.0 + SKILL_TIME_SENSITIVITY * (1.0 - skill[i]))
                   * (1.0 + FATIGUE_TIME_PENALTY * fatigue[i])
                   * (1.0 + WEAR_TIME_PENALTY * wear[i])
                   * svc_noise[j, i]) + stop_s[j, i]

            # --- the recursion --------------------------------------------
            start = arrive if arrive > free else free
            starved = arrive - free
            if starved < 0.0:
                starved = 0.0
            finish = start + svc

            if i < n - 1 and j >= cap[i]:
                gate = t_start[j - int(cap[i]), i + 1]
                depart = finish if finish > gate else gate
            else:
                depart = finish
            blocked = depart - finish

            # --- record ----------------------------------------------------
            t_arrive[j, i] = arrive
            t_start[j, i] = start
            t_finish[j, i] = finish
            t_depart[j, i] = depart
            service_s[j, i] = svc
            blocked_s[j, i] = blocked
            starved_s[j, i] = starved
            avail_a[j, i] = avail
            press_a[j, i] = press
            late_a[j, i] = lateness
            work_a[j, i] = work
            fat_a[j, i] = fatigue[i]
            wear_a[j, i] = wear[i]
            temp_a[j, i] = temp_c
            hum_a[j, i] = humidity

            # --- advance state --------------------------------------------
            blocked_ewma[i] = (1.0 - alpha) * blocked_ewma[i] + alpha * blocked
            starved_ewma[i] = (1.0 - alpha) * starved_ewma[i] + alpha * starved
            recent_pressure[i] = (1.0 - alpha) * recent_pressure[i] + alpha * press
            tool_change[j, i] = hidden.advance_station(i, svc, recent_pressure[i])
            t_free[i] = depart
            prev_depart = depart

    cycle_time_s = t_depart - t_start

    return DayResult(
        day=day,
        t_arrive=t_arrive, t_start=t_start, t_finish=t_finish, t_depart=t_depart,
        service_s=service_s, blocked_s=blocked_s, starved_s=starved_s,
        cycle_time_s=cycle_time_s, stop_s=stop_s,
        available_time_s=avail_a, pressure=press_a, lateness_s=late_a,
        work_content_s=work_a, tool_change=tool_change,
        fatigue=fat_a, wear_fraction=wear_a,
        skill=np.tile(skill, (n_veh, 1)),
        temp_c=temp_a, humidity=hum_a, fault_code=fault_code,
        vin=np.arange(vin_start, vin_start + n_veh, dtype=np.int64),
        variant=variant, shift=shift_of, lot_deviation=lot_dev,
    )
