"""FastAPI server: three persona views over one replayed production day.

The replay engine advances simulated time at 60x wall clock and drives exactly
the same pipeline the offline evaluation used -- state estimation, forward
simulation, feature assembly, the calibrated quantile model, PFMEA ranking. No
shortcuts and no second scoring path, because a demo that scored rows any other
way would be showing something the metrics never measured.

Static assets are vendored under web/. Nothing here reaches the network at
runtime, so it works on venue wifi that has fallen over.
"""
from __future__ import annotations

import asyncio
import json
import math
import time
import pickle
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from ..config import load_line, load_pfmea
from ..ingest.opcua_adapter import BuildSequence, ReplaySource
from ..kernel.state import LineState
from ..narrate import templates
from ..rank import expected_cost as EC
from ..risk import features as F
from ..scenario import whatif
from ..trace import cohort as CO
from . import views

ROOT = Path(__file__).resolve().parents[3]
ART = ROOT / "artifacts"
WEB = ROOT / "web"

REPLAY_DAY = 17
SPEED = 60.0                  # simulated seconds per wall-clock second
TICK_WALL_S = 0.5             # broadcast cadence
TICK_SIM_S = SPEED * TICK_WALL_S


class Engine:
    """Replays one production day through the full prediction pipeline."""

    def __init__(self, line="config/line_alpha.yaml", day=REPLAY_DAY):
        self.cfg = load_line(line)
        self.day = day

        with (ART / "model.pkl").open("rb") as fh:
            bundle = pickle.load(fh)
        self.model = bundle["model"]
        self.calibrator = bundle["calibrator"]
        self.names, self.owner = bundle["names"], bundle["owner"]
        self.channels = F.default_channels(self.cfg)

        self.cost_model = EC.build(self.cfg, load_pfmea())
        self.results = json.loads((ART / "results.json").read_text(encoding="utf-8"))
        self.cost_model.grade_a_threshold = self.results["grade_thresholds"]["A"]
        self.cost_model.grade_b_threshold = self.results["grade_thresholds"]["B"]

        src = ReplaySource(ART / "telemetry_visits.parquet", self.cfg)
        self.src = src.restrict_to_days([day])
        self.telemetry = self.src.window(self.src.t_min, self.src.t_max)
        self.seq = BuildSequence.from_telemetry(self.telemetry, self.cfg.takt_s)
        self.runs = F.consecutive_high_content(self.seq)

        self.t0 = self.src.t_min
        self.t_end = self.src.t_max
        self.state = LineState(self.cfg)
        self.t = self.t0
        self.t_prev = self.t0
        self.playing = True
        self.tick_ms = 0.0
        self.latest = {"status": "warming up"}
        self.latest_ranked = None
        self.latest_snapshot = None
        self.latest_forecast = None
        # (vin, station) -> calibrated P(defect), accumulated across ticks. A
        # cohort member passed its station up to thirty minutes ago and is long
        # out of the current scoring window, so without this the cohort panel
        # shows a list of vehicles with no risk attached to any of them.
        self.risk_cache = {}

        # Prime with the first hour so the first frame is not an empty line.
        self.advance(3600.0)

        # Product-readable feeds only: the twin's own predicted pressure history
        # and the plant's QA record. The manager view must be something the
        # product could actually have produced, not a retrospective assembled
        # from the simulator's hidden state.
        pressure_frame = pd.read_parquet(ART / "features_meta.parquet")
        records = pd.read_parquet(ART / "quality_records.parquet")
        test_days = self.results["splits"]["test"]
        self._manager = views.manager_view(
            self.cfg, pressure_frame[pressure_frame["day"].isin(test_days)],
            records[records["day"].isin(test_days)], self.results,
            scenarios=self.scenarios())
        self._leadership = views.leadership_view(
            self.cfg, self.results, self.cost_model)

    # ------------------------------------------------------------------ tick
    def advance(self, dt_sim: float):
        import time as _time
        _t0 = _time.perf_counter()
        if self.t >= self.t_end:
            self.t = self.t0
            self.t_prev = self.t0
            self.state = LineState(self.cfg)      # loop the day
        self.t = min(self.t + dt_sim, self.t_end)
        self.state.ingest(self.src.window(self.t_prev, self.t))
        self.t_prev = self.t
        self._score()
        self.tick_ms = (_time.perf_counter() - _t0) * 1000.0
        if isinstance(self.latest, dict):
            self.latest["tick_ms"] = round(self.tick_ms, 1)
        return self.latest

    def _score(self):
        X, meta, _, _, fc, snap = F.build_at(
            self.cfg, self.src, self.seq, self.state, self.t, self.channels,
            self.runs, self.t0, self.day)
        self.latest_snapshot = snap
        self.latest_forecast = fc

        if X is None or len(meta) == 0:
            self.latest = views.floor_view(
                self.cfg, snap, fc, _empty_ranked(), self.cost_model, self.t)
            self.latest_ranked = None
            return

        p = self.calibrator(self.model.predict_defect_proba(X))
        for v, st, pv in zip(meta["vin"].to_numpy(), meta["station_id"].to_numpy(), p):
            self.risk_cache[(int(v), int(st))] = float(pv)
        ranked = EC.rank_alerts(meta, p, self.cost_model)
        self.latest_ranked = ranked
        self.latest = views.floor_view(self.cfg, snap, fc, ranked,
                                       self.cost_model, self.t)
        self.latest["progress"] = float(
            (self.t - self.t0) / max(self.t_end - self.t0, 1.0))
        self.latest["day"] = self.day
        self.latest["speed"] = SPEED

    # -------------------------------------------------------------- features
    def scenarios(self, buffer_station=None, slow_target=None):
        snap = self.latest_snapshot or self.state.snapshot(self.t)
        return whatif.run_all(self.cfg, snap, self.seq.horizon(self.t, 90.0),
                              self.state.in_flight(),
                              buffer_station=buffer_station,
                              slow_target=slow_target)

    def cohort(self, station_id: int, vin: int):
        c = CO.trace(self.telemetry, station_id, vin, risk_lookup=self.risk_cache,
                     t_now=self.t, n_stations=self.cfg.n_stations)
        return views.cohort_view(c, self.cfg)

    def any_defect_for_demo(self):
        """A real end-of-line failure from the replay day, for the one-click
        cohort trace. Read from the plant's QA record -- the same feed a real
        deployment would subscribe to for inspection results. The TRACE itself
        uses telemetry only."""
        defects = pd.read_parquet(ART / "quality_records.parquet")
        d = defects[defects["day"] == self.day]
        # Only a failure that has ALREADY surfaced can be traced, and only units
        # the replay has already scored carry a risk value -- so take the most
        # recent detection at or before the current replay clock.
        surfaced = d[(d["detect_point"] == 2) & (d["detect_time"] <= self.t)]
        if surfaced.empty:
            surfaced = d[d["detect_time"] <= self.t]
        if surfaced.empty:
            surfaced = d
        if surfaced.empty:
            return None
        row = surfaced.sort_values("detect_time").iloc[-1]
        return {"vin": int(row["vin"]),
                "station_id": int(row["commit_station"]) + 1,
                "detect_point": int(row["detect_point"])}


def clean(obj):
    """NaN and infinity are not JSON. Convert them to null, everywhere.

    NaN is a legitimate value throughout this system -- an unmeasured pressure,
    a scenario that touched no cells, a dark station's parameter channel -- so it
    reaches the response layer routinely. Starlette's encoder rejects it, and
    the UI already renders null as "--". One sanitiser on the way out is the
    right place to reconcile that, rather than scattering fillna() through the
    view code and losing the distinction between "zero" and "not measured".
    """
    if isinstance(obj, float):
        return None if not math.isfinite(obj) else obj
    if isinstance(obj, dict):
        return {k: clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    if isinstance(obj, np.floating):
        v = float(obj)
        return None if not math.isfinite(v) else v
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return clean(obj.tolist())
    return obj


def _empty_ranked():
    return pd.DataFrame(columns=[
        "grade", "station_id", "vin", "variant", "p_defect", "expected_cost",
        "failure_mode", "lead_min", "pred_pressure", "forecast_confidence"])


ENGINE: Engine | None = None
CLIENTS: set = set()


async def _loop():
    """Rate-controlled: sleep the REMAINDER of the tick, not a fixed amount.

    Sleeping a flat 0.5 s and then doing 0.3 s of work yields a 0.8 s cycle and
    a 37x replay, not the 60x on the box. Measuring the work and sleeping the
    difference holds the advertised speed as long as a tick fits in its budget.
    """
    while True:
        started = time.perf_counter()
        if ENGINE is None or not ENGINE.playing:
            await asyncio.sleep(TICK_WALL_S)
            continue
        try:
            payload = await asyncio.to_thread(ENGINE.advance, TICK_SIM_S)
        except Exception as exc:                        # keep the demo alive
            payload = {"error": f"{type(exc).__name__}: {exc}"}
        dead = []
        for ws in list(CLIENTS):
            try:
                await ws.send_json(clean(payload))
            except Exception:
                dead.append(ws)
        for ws in dead:
            CLIENTS.discard(ws)
        await asyncio.sleep(max(0.0, TICK_WALL_S - (time.perf_counter() - started)))


@asynccontextmanager
async def lifespan(app: FastAPI):
    global ENGINE
    ENGINE = Engine()
    task = asyncio.create_task(_loop())
    yield
    task.cancel()


app = FastAPI(title="DigitalTwin.ai", lifespan=lifespan)
if WEB.exists():
    app.mount("/static", StaticFiles(directory=str(WEB)), name="static")


def _page(name):
    return FileResponse(str(WEB / name))


@app.get("/")
def index():
    return _page("index.html")


@app.get("/floor")
def floor():
    return _page("floor.html")


@app.get("/manager")
def manager():
    return _page("manager.html")


@app.get("/leadership")
def leadership():
    return _page("leadership.html")


@app.get("/api/state")
def api_state():
    return JSONResponse(clean(ENGINE.latest if ENGINE else {"status": "starting"}))


@app.get("/api/manager")
def api_manager():
    return JSONResponse(clean(ENGINE._manager))


@app.get("/api/leadership")
def api_leadership():
    return JSONResponse(clean(ENGINE._leadership))


@app.get("/api/results")
def api_results():
    return JSONResponse(clean(ENGINE.results))


@app.get("/api/demo_defect")
def api_demo_defect():
    return JSONResponse(clean(ENGINE.any_defect_for_demo() or {}))


@app.get("/api/cohort/{station_id}/{vin}")
def api_cohort(station_id: int, vin: int):
    try:
        return JSONResponse(clean(ENGINE.cohort(station_id, vin)))
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=404)


@app.get("/api/scenarios")
def api_scenarios(buffer_station: int | None = None, slow_target: int | None = None):
    out = ENGINE.scenarios(buffer_station, slow_target)
    return JSONResponse(clean([s.as_dict() | {"narrative": templates.narrate_scenario(s)}
                               for s in out]))


@app.post("/api/play")
def api_play(playing: bool = True):
    ENGINE.playing = playing
    return {"playing": ENGINE.playing}


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    await ws.accept()
    CLIENTS.add(ws)
    try:
        if ENGINE is not None:
            await ws.send_json(clean(ENGINE.latest))
        while True:
            await ws.receive_text()
    except WebSocketDisconnect:
        pass
    finally:
        CLIENTS.discard(ws)
