# Demo script — 3 minutes

Shot list with timestamps. Numbers in brackets are read from
`docs/RESULTS.md`; regenerate that file before recording so the voiceover and
the screen agree.

**Before you start:** `python make.py reproduce` (20-30 min) then
`python make.py demo`. If you only need the demo running, `reproduce-fast` is
enough -- but do not quote its numbers.
Let the replay run for a minute before recording so the risk cache has filled
and the cohort panel has scores in it. No network required.

---

## 0:00–0:25 — The problem

**On screen:** `/` overview page. Scroll slowly through the two-simulator panel.

> "A mixed-model assembly line builds three variants down forty-two stations.
> When a high-content variant hits a station that was already tight, the operator
> either rushes or the line stops. Either way the unit that gets built is closer
> to the edge of tolerance — and nobody finds out until end of line, by which
> time forty more units have gone through the same station under the same
> conditions.
>
> Our Round 1 claim was that the thing linking bottlenecks to defects is *time
> pressure per station per vehicle*. And because the build sequence is published
> ninety minutes ahead, that pressure is calculable before the vehicle arrives."

---

## 0:25–1:05 — The forward pressure heatmap

**On screen:** `/floor`. Let the line map animate for a few seconds, then scroll
to the forward heatmap. Point at a bright cell well to the right of the axis.

> "This is the line right now — bar height is realised time pressure per station.
> Dashed outlines are dark stations: no process instrumentation at all, timing
> only.
>
> This is the part that matters. Rows are stations, columns are the next ninety
> minutes. These bright cells are *predictions*. The vehicles that cause them
> have not reached those stations yet. That comes out of the twin running its own
> forward discrete-event simulation on the known build sequence — a different,
> simpler model than the plant, with real forecast error we measure and report.
>
> Fifteen-minute arrival forecasts beat a naive persistence baseline by
> [49%] on mean absolute error. At ninety minutes it degrades to [46%], and
> we report that too."

---

## 1:05–1:45 — An alert, and the cohort trace

**On screen:** the ranked alert queue. Read one Grade A alert aloud, then click
**Trace cohort**.

> "Alerts are ranked by PFMEA severity-weighted expected cost, not by
> probability — an 0.8% chance of an orange-peel defect and an 0.8% chance of an
> under-torqued suspension joint are the same number and completely different
> problems. Ranking on expected cost instead captures [52%] more cost at the same
> alert budget. That's ablation A4.
>
> The narration is deterministic templates by default. There's an optional LLM
> path, and it's wrapped in a guardrail: every numeral in the generated prose has
> to appear in the input JSON, or we throw the output away and show the template.
> The LLM never becomes a source of quantitative truth.
>
> Now — this is the moment. A unit failed at end of line, attributed to station
> [X]. One click reconstructs every vehicle that passed that station inside the
> drift window. [N] units, built under the same conditions, ranked by risk, with
> where each one is right now. The ones still on the line can be pulled.
>
> That's reconstructed from telemetry alone. There's a test that checks the
> recovered VIN set against the plant's ground truth."

---

## 1:45–2:15 — The ablation

**On screen:** `/` overview, ablation table at the bottom. Or `docs/RESULTS.md`.

> "Here's the experiment that could have failed.
>
> A1 removes every pressure-derived feature and refits everything else. If time
> pressure isn't actually load-bearing, this number doesn't move.
>
> PR-AUC drops [62%]. The Round 1 thesis survived its own test. The interval
> on that number is wide -- say so if you are asked.
>
> And the honest incumbent — Western Electric SPC rules on station cycle time,
> which is what a competent quality engineer already runs — reaches [1.3x] base
> rate against our [14.3x]. A lagging control chart genuinely does miss this,
> because by the time cycle time moves, the vehicle is already built.
>
> Every number in that table is written by `make evaluate`. None of it is typed."

---

## 2:15–2:50 — Scaling, and what we're not claiming

**On screen:** `/leadership`. Hover one KPI to show the provenance tooltip, then
scroll to the rollout tiers and the caveats box.

> "Every figure here has a provenance marker — hover it and it tells you what
> computed it.
>
> Rollout is tiered by sensor maturity, because a brownfield plant doesn't start
> instrumented. Day one on a fully dark plant, with nothing but entry and exit
> timestamps, is ablation A2 — measured, not projected. Each retrofit tier adds
> a measured increment.
>
> And a second plant is a different YAML file. Thirty-four stations, seventy-two
> second takt, forty percent dark. No code changes.
>
> What we are not claiming. We do not run vision inference — that channel is a
> stub with a real interface and it's item one in our limitations. We don't
> connect to a real OPC-UA server. And cohort containment is our weakest result:
> one percent at ten alerts a shift. The alert budget is the binding constraint,
> not the model, and we publish the whole sweep rather than the flattering
> number."

---

## 2:50–3:00 — Close

**On screen:** the two-simulator diagram on `/`, or `tests/test_isolation.py`.

> "One last thing. There are two simulators in this repository — the plant, which
> has all the hidden state, and the twin, which has none of it. A test walks the
> syntax tree of every module that ships as product and fails if any of them can
> reach the ground truth.
>
> That test is why the rest of these numbers mean anything."

---

## If you have 60 seconds instead of 180

Cut to three shots:

1. **Forward heatmap** (0:25–1:05) — the prediction ahead of the vehicle.
2. **Cohort trace** (1:05–1:45) — one click, the exposed population.
3. **Ablation A1** (1:45–2:15) — the experiment that could have failed.

Everything else is supporting material.

## Things that will go wrong, and what to do

| Symptom | Cause | Fix |
|---|---|---|
| Demo refuses to start | artefacts missing | `python make.py reproduce` |
| Cohort panel shows no risk values | replay hasn't scored those units yet | let it run a minute before recording |
| "0 still on the line" | the traced defect is old; its cohort has shipped | let the replay advance and trace again |
| Alert queue is empty | replay is between forecast windows | wait one tick |
| Blank page | wrong port | the server prints its URL on start |
