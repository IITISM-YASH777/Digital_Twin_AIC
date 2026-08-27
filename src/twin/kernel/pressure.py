"""Time pressure -- the coupling variable this whole prototype is built around.

    pressure(station s, vehicle v) = required_work_content(s, variant(v))
                                     / available_time(s, v)

`required_work_content` is engineering data: the process plan says how many
seconds of work a V3 needs at station 31. It is known before the vehicle exists.

`available_time` is the interesting half. It is NOT "how long the operator
actually took" -- that would make pressure identically 1 and useless. It is how
much time the line is going to *give* the operator for that unit:

    available_time = takt
                   - blocking      seconds/unit lost because the downstream
                                   buffer was saturated and the station could
                                   not release finished work
                   - recovery      schedule catch-up demand after an upstream
                                   stop; the line runs hot to make up lateness
                   + starving      seconds/unit gained because the station sat
                                   idle waiting for work, so the effective takt
                                   at that station is longer than nominal

pressure > 1.0 means the operator must rush or the line must stop.

This module is imported by BOTH simulators, on purpose. The plant computes
pressure from quantities it knows exactly; the twin computes the same expression
from quantities it has estimated from telemetry, and from a forward simulation
for vehicles that have not arrived yet. One definition, two sets of inputs --
that is what makes the forecast comparable to the realised value at all.

Nothing here imports from twin.plant, and nothing here is stochastic.
"""
from __future__ import annotations

import numpy as np

# --- tunables, all stated in docs/ASSUMPTIONS.md -----------------------------

#: Lateness is not paid back on the next unit; the line claws it back over
#: roughly an hour of production. Amortising over 10 units, as a first draft of
#: this module did, implies a 25% speed-up to recover a routine stop -- which no
#: line does, and which pinned the compression term at its cap all day.
RECOVERY_AMORTISE_UNITS = 60.0

#: A line will not compress a cycle beyond this fraction of takt -- past that
#: point supervisors stop the line instead of asking for the impossible.
RECOVERY_CAP_FRACTION = 0.15

#: Hard floor on available_time so a pathological blocking spike cannot divide
#: by ~0 and produce a pressure of 400.
FLOOR_FRACTION = 0.25

#: Ceiling on available_time, as a fraction of takt. A starved station does not
#: bank unlimited idle into usable time for the next unit: the work zone is
#: physically bounded by the station's length on the conveyor, so an operator
#: gets at most a little over one takt of reach no matter how long the line has
#: been running below rate. Without this ceiling, chronic under-loading drives
#: available_time up without limit and pressure collapses towards zero on
#: exactly the stations where slack is most common.
MAX_WINDOW_FRACTION = 1.05

#: EWMA weight used when reducing per-unit blocked/starved seconds to the
#: smoothed per-unit rates that enter the formula. alpha=0.2 -> ~9 unit memory.
EWMA_ALPHA = 0.2


def recovery_compression(lateness_s, takt_s):
    """Seconds/unit the line takes back from the operator to recover schedule."""
    lateness_s = np.asarray(lateness_s, dtype=np.float64)
    comp = np.maximum(lateness_s, 0.0) / RECOVERY_AMORTISE_UNITS
    return np.minimum(comp, RECOVERY_CAP_FRACTION * takt_s)


def available_time(takt_s, blocked_per_unit_s, starved_per_unit_s, lateness_s):
    """Seconds the line gives the operator for one unit at one station.

    All three adjustment terms are observable from PLC discretes at any coverage
    tier, which is why a dark station still gets a usable pressure estimate.
    """
    blocked = np.asarray(blocked_per_unit_s, dtype=np.float64)
    starved = np.asarray(starved_per_unit_s, dtype=np.float64)
    avail = (takt_s
             - blocked
             + starved
             - recovery_compression(lateness_s, takt_s))
    return np.clip(avail, FLOOR_FRACTION * takt_s, MAX_WINDOW_FRACTION * takt_s)


def pressure(work_content_s, available_time_s):
    """The ratio itself. > 1.0 means rush or stop."""
    work = np.asarray(work_content_s, dtype=np.float64)
    avail = np.asarray(available_time_s, dtype=np.float64)
    return work / avail


def pressure_from_observations(takt_s, work_content_s, blocked_per_unit_s,
                               starved_per_unit_s, lateness_s):
    """One-shot convenience: observations in, pressure out."""
    return pressure(work_content_s,
                    available_time(takt_s, blocked_per_unit_s,
                                   starved_per_unit_s, lateness_s))


def ewma_update(prev, value, alpha=EWMA_ALPHA):
    """Scalar/array EWMA step. Used identically by plant and twin so the two
    pressure series are not separated by a smoothing artefact."""
    prev = np.asarray(prev, dtype=np.float64)
    value = np.asarray(value, dtype=np.float64)
    return (1.0 - alpha) * prev + alpha * value


def ewma_series(values, alpha=EWMA_ALPHA, init=None):
    """Vectorised-enough EWMA over a 1-D series, returning the running value
    BEFORE each observation is folded in (i.e. causal: element k uses only
    observations 0..k-1). That lag matters -- a feature that peeks at the
    current unit's own blocked time would leak."""
    values = np.asarray(values, dtype=np.float64)
    out = np.empty_like(values)
    run = float(values[0] if init is None else init)
    for k in range(values.size):
        out[k] = run
        run = (1.0 - alpha) * run + alpha * float(values[k])
    return out


def transit_lateness(t_arrive_here, t_enter_line, station_index, takt_s):
    """Delay this unit accumulated INSIDE the line, upstream of this station.

    On a takt-paced line a unit should need one takt per station, so travelling
    from station 1 to station i should take i * takt. Anything beyond that was
    caused by something upstream -- a stop, a blocked buffer, a slow cycle --
    and is exactly the deficit the line tries to claw back by running hot.

    Measuring lateness against an absolute daily schedule instead (the first
    draft of this module) conflates a transient upstream stop with the line's
    steady-state drift over a shift, and the compression term then saturates
    within the first hour and stays there.
    """
    travelled = np.asarray(t_arrive_here) - np.asarray(t_enter_line)
    return travelled - np.asarray(station_index) * takt_s
