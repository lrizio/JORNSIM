"""Work the web server hands to the worker pool (see jorn_parallel.py).

Kept apart from server.py so that worker processes do not load the web
framework.
"""

from types import SimpleNamespace

import numpy as np

from jorn_link import elevation_pattern_db, hop_budgets
from jorn_noise import noise_figure
from jorn_parallel import worker_ionosphere
from jorn_raytrace import TX_LAT, TX_LON, trace_rays

STEP_KM = 4.0               # ray step for the scan (0.15 km range error)
MAX_GROUP_KM = 5000.0       # give up on rays still airborne after this
LINK_STEP_KM = 6.0          # link sweep: its chart has 50 km range bins
PATH_EVERY = 4              # send every n-th ray step to the browser

# nominal radar, the same defaults as jorn_link.py
RADAR = {"pt_kw": 560.0, "gt": 21.0, "gr": 30.0,
         "noise": "quiet", "ground": "average", "bandwidth": 10.0,
         "aperture": 3.0, "sigma0": -23.0, "second_order": -30.0,
         "doppler_floor": -90.0, "bounce": "sea", "focusing": True}
# target presets: radar cross-section [m^2], radial speed [m/s] and the
# coherent integration time [s] a radar would use for that kind of target.
# Chosen to be far apart: a big fast echo, a small fast one, and a slow one
# that has to be picked out of the sea clutter.
TARGETS = {"airliner": {"rcs": 100.0, "speed": 220.0, "cit": 2.0},
           "jet": {"rcs": 2.0, "speed": 300.0, "cit": 2.0},
           "ship": {"rcs": 1000.0, "speed": 8.0, "cit": 30.0}}
DEFAULT_TARGET = "airliner"


def clean(a, digits=2):
    """Array -> nested lists, rounded, with NaN as None (JSON has no NaN)."""
    a = np.round(np.asarray(a, float), digits)
    return np.where(np.isfinite(a), a, None).tolist()


LANDING = ("landed", "lat", "lon", "range", "apogee", "snr")


def trace_beams(key, freq, azs, elevs, month, ut, mode, target, hops):
    """Part of the scan - these beams at these elevations - JSON-ready.

    key is the ionosphere's recipe; runs inside a worker process. The
    server gives each worker a band of elevations across every beam and
    joins the bands back into whole beams (join_bands).

    Each beam carries its first landings under the LANDING names, and the
    landings of any further hops, in the same form, in "more".
    """
    iono = worker_ionosphere(key)
    t = trace_rays(iono, freq, TX_LAT, TX_LON, azs[:, None], elevs[None, :],
                   step_km=STEP_KM, max_group_km=MAX_GROUP_KM * hops,
                   keep_paths=True, mode=mode, hops=hops)
    fa = noise_figure(freq, RADAR["noise"], TX_LAT, TX_LON, month,
                      ut)["total"]
    radar = SimpleNamespace(**RADAR, **TARGETS[target])
    budgets = hop_budgets(
        t, freq, elevs[None, :], fa,
        elevation_pattern_db(elevs[None, :], freq, RADAR["ground"]), radar)

    def landing(b, budget):
        view = budget["view"]
        return {"landed": view["landed"][b].tolist(),
                "lat": clean(view["lat"][b], 3),
                "lon": clean(view["lon"][b], 3),
                "range": clean(view["ground_range"][b], 0),
                "apogee": clean(view["apogee"][b], 0),
                "snr": clean(budget["sinr"][b], 1)}

    h = t["path_h"]
    moving = np.diff(h, axis=0) != 0.0
    out = []
    for b, az in enumerate(azs):
        paths = []
        for i in range(elevs.size):
            n = int(moving[:, b, i].nonzero()[0].max()) + 2     # steps flown
            sel = np.unique(np.append(np.arange(0, n, PATH_EVERY), n - 1))
            paths.append(clean(np.stack([t["path_lat"][sel, b, i],
                                         t["path_lon"][sel, b, i],
                                         np.maximum(h[sel, b, i], 0.0)], 1)))
        out.append({"az": float(az % 360.0), "elev": clean(elevs, 1),
                    "paths": paths, **landing(b, budgets[0]),
                    "more": [landing(b, budget) for budget in budgets[1:]]})
    return out


def join_bands(bands):
    """Whole beams from trace_beams() results for consecutive elevation bands."""
    def joined(parts, name):
        return [v for part in parts for v in part[name]]

    beams = []
    for parts in zip(*bands):
        beam = {"az": parts[0]["az"]}
        for name in ("elev", "paths") + LANDING:
            beam[name] = joined(parts, name)
        beam["more"] = [{name: joined([p["more"][k] for p in parts], name)
                         for name in LANDING}
                        for k in range(len(parts[0]["more"]))]
        beams.append(beam)
    return beams
