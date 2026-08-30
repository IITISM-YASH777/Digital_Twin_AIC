# Prototype demonstration video — 4:00 script

Submission format: mp4 or mov, under 20 MB. At 1280x720 / 30fps / ~1.5 Mbps a
four-minute screen recording lands around 12-15 MB. Record at 1080p and export
at 720p if you overshoot.

**Every number spoken below is in `docs/RESULTS.md`.** If you re-run
`make reproduce` before recording, re-check them — PR-AUC moves between runs
(LIMITATIONS 12b). Nothing here is rounded in our favour.

**Length:** 596 spoken words — 3:58 at a conversational 150 words per minute.
Do not rush; the slack is deliberate.

---

## Before you record

1. `python make.py reproduce` — 20-30 min. Do this well ahead.
2. `python make.py demo` — serves on <http://127.0.0.1:8000>.
3. Let the replay run **60 seconds** before hitting record, so the risk cache
   has filled and the cohort panel has values in it.
4. Open four tabs in this order: `/`, `/floor`, `/manager`, `/leadership`.
5. Browser at 100% zoom, full screen, bookmarks bar hidden.

---

## 0:00–0:18 — The problem and the claim

**On screen:** `/` overview page, top.

> "A high-content variant reaches a station that's already tight. The operator
> rushes, or the line stops — either way that unit is built closer to the edge
> of tolerance, and nobody knows until end of line.
>
> Our claim: time pressure couples bottlenecks to defects. And because the
> build sequence is published ninety minutes ahead, it is calculable before the
> vehicle arrives."

---

## 0:18–0:52 — Forward pressure: the prediction, not the report

**On screen:** `/floor`. Let the line map animate ~4 seconds. Scroll to the
**Forward pressure heatmap**; point at a bright cell right of the current-time
axis.

> "The floor supervisor's view. Forty-two stations, sixty-second takt, colour is
> current pressure.
>
> Below is the part that matters — station by next ninety minutes. These bright
> cells haven't happened yet. The twin runs its own discrete-event simulation
> forward in under a hundred and fifty milliseconds, and tells us which station
> goes over pressure one-point-oh, and which vehicle causes it.
>
> Fifteen-minute arrival forecasts beat naive persistence by forty-nine percent;
> at ninety minutes, forty-six. We report that anyway."

---

## 0:52–1:20 — Alerts ranked by money, not probability

**On screen:** scroll to **Ranked alert queue**. Read one Grade A row aloud.

> "Risk becomes a ranked queue — ordered by PFMEA severity-weighted expected
> cost, not probability. The same probability on an orange-peel paint defect and
> on an under-torqued suspension joint is the same number and a completely
> different problem.
>
> Expected-cost ranking captures fifty-two percent more cost at the same
> ten-alert budget. Only the ordering changed.
>
> Grade A act now, B evaluate, C monitor. The system recommends; the human
> decides."

---

## 1:20–1:44 — The cohort trace

**On screen:** click **Trace cohort** on that alert. Let the VIN list populate.

> "A defect surfaces at end of line, attributed to station fourteen. What else
> passed through while that condition held?
>
> One click. Every VIN in the drift window, with its risk score and where it is
> on the line right now. A defect exposes an average of thirty-five vehicles
> before anyone knows. Those are the units you can still pull — rework instead
> of recall."

---

## 1:44–2:14 — Manager view, and the what-if

**On screen:** `/manager`. Show the station-by-hour heatmap and the loss
contributors, then run a re-sequence from the **Sequencing what-if** control.

> "Same model, different question. The plant manager gets pressure by station
> and hour, and recurring losses attributed by cause — wear, material,
> environment, operator.
>
> And this is what makes it a twin, not a dashboard. Re-sequence the next twenty
> vehicles to de-cluster the high-content variants, and it re-runs the whole
> forward simulation and returns a pressure delta. Same for adding buffer, or
> injecting a slowdown. You can ask what *would* happen, not just what did."

---

## 2:14–2:40 — Leadership: the money and the rollout

**On screen:** `/leadership`. Hover one KPI for the provenance tooltip, then
show the **Portability** panel.

> "Leadership gets the investment case. Every number traces to a computed value —
> hover it for the metric and the assumption behind it.
>
> Rollout is tiered by sensor maturity, because a brownfield plant doesn't start
> instrumented. And portability: line beta is thirty-four stations,
> seventy-two-second takt, forty percent dark. Loading that config is the entire
> change. No code moves."

---

## 2:40–3:15 — Why you can believe the numbers

**On screen:** `tests/test_isolation.py`, scroll it. Then `docs/RESULTS.md`,
ablation table at the top.

> "So why believe any of it?
>
> Two simulators. A ground-truth plant with hidden state — fatigue, tool wear,
> lot deviation. And the twin, which sees only a masked, noisy, partial stream.
> This test walks the syntax tree of every module we ship and fails the build if
> any of them reaches for the plant. Forty-three assertions. Without it, every
> metric would be self-graded.
>
> The headline: ablation A1 strips every pressure-derived feature and refits.
> PR-AUC drops sixty-two percent. The thesis survived an experiment built to
> refute it."

---

## 3:15–3:42 — Degradation, and what we are not claiming

**On screen:** ablation table still visible, then the limitations block on
`/leadership`.

> "Two honest notes.
>
> Ablation A2 is a fully dark plant — nothing but entry and exit timestamps. It
> still reaches about seven times base rate. That's day one, measured, before
> any instrumentation spend.
>
> And what we're not claiming: the vision channel is a documented stub, not a
> trained network. No live OPC-UA. Cohort containment is our weakest result at
> one percent — we publish the whole sweep, not the flattering point."

---

## 3:42–4:00 — Close

**On screen:** the two-simulator diagram on `/`.

> "Forty-two stations, twenty production days, eighty-eight tests. Every number
> in the report generated by code, none typed by hand. One command reproduces
> the whole pipeline from a clean clone.
>
> DigitalTwin.ai — it sees the pressure coming, and tells you which vehicle is
> about to pay for it."

---

## Coverage check against the brief

The brief asks for "your solution in action, highlighting its key features and
functionality". Every row of the README's Key Features table appears:

| Feature | Shown at |
|---|---|
| Forward simulation, sub-150 ms | 0:18–0:52 |
| Pressure as the coupling variable | 0:00–0:18, 0:18–0:52 |
| Risk on margin-to-spec | alert queue, 0:52 |
| Graceful degradation at dark stations | 3:15–3:42 (A2) |
| Expected-cost ranking, Grade A/B/C | 0:52–1:20 |
| Latent-defect cohort trace | 1:20–1:44 |
| What-if re-simulation | 1:44–2:14 |
| Three personas, one model | 0:18, 1:44, 2:14 |
| Mechanically enforced integrity | 2:40–3:15 |
| Portability to a second plant | 2:14–2:40 |
| Stated limitations | 3:15–3:42 |

**The one feature cut:** the LLM numeral guardrail. It is a real differentiator
but does not read on screen in ten seconds. It is in the README and
`docs/ARCHITECTURE.md` — raise it in live Q&A if a judge asks how you stop the
model inventing figures.

---

## If it goes wrong

| Symptom | Fix |
|---|---|
| Cohort panel empty | Replay hasn't scored those units. Run 60 s before recording. |
| Heatmap all one colour | Start of a shift; scrub forward or restart the replay. |
| Alert queue empty | Same cause — the risk cache needs a minute of replay. |
| Server won't start | Port 8000 in use; kill the other process, re-run `demo`. |
| Numbers differ from this script | You re-ran `reproduce`. Read the new values off `docs/RESULTS.md`, not these. |
