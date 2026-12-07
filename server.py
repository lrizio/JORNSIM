"""JORNSIM step 6 - web UI server.

Serves the browser front end in static/ and runs the simulation engine for
it:
    GET  /api/config       version, transmitter, radar defaults
    GET  /api/coastlines   Natural Earth coastlines for the globe
    GET  /api/ionosphere   foF2 grid for a date / time
    WS   /ws/scan          azimuth scan, sent beam by beam when computed
    GET  /api/link         frequency sweep link budget along one azimuth

The ray tracing runs on a pool of worker processes, one per processor core
(jorn_parallel.py).

    python server.py        then open http://127.0.0.1:8040
"""

import asyncio
import json
import sys
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

import jorn_parallel
from jorn_jobs import (DEFAULT_TARGET, LINK_STEP_KM, RADAR, TARGETS, clean,
                       join_bands, trace_beams)
from jorn_link import link_budget
from jorn_raytrace import MODES, TX_LAT, TX_LON, Ionosphere

VERSION = "0.8.2"
PORT = 8040
STATIC = Path(__file__).parent / "static"
COASTLINES = Path(__file__).parent / "data" / "coastlines.json"


@asynccontextmanager
async def lifespan(app):
    jorn_parallel.warm_up()             # start the workers in the background
    yield
    jorn_parallel.shutdown()


app = FastAPI(title="JORNSIM", lifespan=lifespan)


MAX_HOPS = 3
LINK_RANGE_KM = {1: 4000.0, 2: 7000.0, 3: 7000.0}     # chart width by hops


def hop_count(value):
    try:
        return min(max(int(value), 1), MAX_HOPS)
    except (TypeError, ValueError):
        return 1


@lru_cache(maxsize=8)
def ionosphere(date, ut, f107, hops=1):
    """More than one hop needs the wider grid (Ionosphere.grid_for)."""
    y, m, d = (int(v) for v in date.split("-"))
    return Ionosphere.from_iri(TX_LAT, TX_LON, y, m, d, ut, f107,
                               *Ionosphere.grid_for(hops))


@lru_cache(maxsize=1)
def coastline_data():
    """Natural Earth 1:110m coastlines as [[lon, lat], ...] lines."""
    return json.loads(COASTLINES.read_text())


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/config")
def config():
    return {"version": VERSION, "tx": {"lat": TX_LAT, "lon": TX_LON},
            "radar": RADAR, "targets": TARGETS,
            "build": "exe" if getattr(sys, "frozen", False) else "Python",
            "workers": jorn_parallel.DEFAULT_WORKERS}


@app.get("/api/coastlines")
def coastlines():
    return coastline_data()


@app.get("/api/ionosphere")
def ionosphere_grid(date: str, ut: float, f107: float = 150.0,
                    hops: int = 1):
    iono = ionosphere(date, ut, f107, min(hop_count(hops), 2))
    return {"lats": clean(iono.lats), "lons": clean(iono.lon0 + iono.dlons),
            "fof2": clean(iono.fof2)}


@lru_cache(maxsize=64)
def link_result(date, ut, az, f107, fmax, mode, target, hops):
    iono = ionosphere(date, ut, f107, min(hops, 2))
    args = SimpleNamespace(lat=TX_LAT, lon=TX_LON, az=az, date=date, ut=ut,
                           mode=mode, hops=hops,
                           max_range=LINK_RANGE_KM[hops], **RADAR,
                           **TARGETS[target])
    freqs = np.arange(5.0, fmax + 0.25, 0.5)
    res = link_budget(iono, args, freqs, np.arange(1.0, 60.5, 1.0),
                      step_km=LINK_STEP_KM,
                      max_group_km=args.max_range + 500.0 * hops)
    return {"freqs": clean(freqs), "edges": clean(res["edges"]),
            "snr": clean(res["snr_img"], 1), "muf": clean(res["muf"]),
            "best": clean(res["best_f"])}


@app.get("/api/link")
def link(date: str, ut: float, az: float, f107: float = 150.0,
         fmax: float = 30.0, mode: str = "O", target: str = DEFAULT_TARGET,
         hops: int = 1):
    """Repeat requests for the same settings are answered from memory."""
    return link_result(date, ut, az, f107, fmax,
                       mode if mode in MODES else "O",
                       target if target in TARGETS else DEFAULT_TARGET,
                       hop_count(hops))


@app.websocket("/ws/scan")
async def scan(ws: WebSocket):
    """Client sends one parameter message and gets the beams back.

    Each worker traces one band of elevations across every beam (see
    jorn_parallel for why); the bands are joined into whole beams and sent
    once all of them are in.
    """
    await ws.accept()
    loop = asyncio.get_running_loop()
    jobs = []
    try:
        p = await ws.receive_json()
        hops = hop_count(p.get("hops"))
        iono = await loop.run_in_executor(
            None, ionosphere, p["date"], float(p["ut"]), float(p["f107"]),
            min(hops, 2))
        half = float(p["sector"]) / 2.0
        step = float(p["beam_step"])
        beams = float(p["boresight"]) + np.arange(-half, half + step / 2, step)
        elevs = np.arange(1.0, float(p["elev_max"]) + 0.5, 1.0)
        mode = p.get("mode") if p.get("mode") in MODES else "O"
        target = (p.get("target") if p.get("target") in TARGETS
                  else DEFAULT_TARGET)
        jobs = [jorn_parallel.pool().submit(
                    trace_beams, iono.key, float(p["freq"]), beams, band,
                    int(p["date"].split("-")[1]), float(p["ut"]), mode, target,
                    hops)
                for band in np.array_split(elevs,
                                           jorn_parallel.DEFAULT_WORKERS)]
        bands = await asyncio.gather(*(asyncio.wrap_future(j) for j in jobs))
        for beam in join_bands(bands):
            beam["count"] = int(beams.size)
            await ws.send_json(beam)
        await ws.send_json({"done": True})
    except (WebSocketDisconnect, RuntimeError, asyncio.CancelledError):
        pass                        # the browser started a new scan or left
    finally:
        for job in jobs:            # drop whatever has not started yet
            job.cancel()


app.mount("/static", StaticFiles(directory=STATIC), name="static")

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=PORT)
