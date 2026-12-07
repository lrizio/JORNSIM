"""Run JORNSIM ray tracing on several processor cores.

Rays do not interact, so a batch can be split between worker processes and
the pieces put back together; the result is the same as trace_rays().

How much this helps is limited: a batch costs a fixed amount per step however
few rays it holds, and it runs for as many steps as its longest-lived ray.
Rays are therefore shared out by elevation, so that the long-lived low rays
end up together and the other workers finish early.

The workers are started once and kept. An Ionosphere is too big to send
with every job, so each worker rebuilds it from its recipe (iono.key) and
remembers the latest two.

Windows starts workers by re-importing the main script, so any script that
uses this module must keep its start-up code under
`if __name__ == "__main__":`.
"""

import os
import threading
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np

from jorn_raytrace import Ionosphere, trace_rays

DEFAULT_WORKERS = os.cpu_count() or 1
MIN_RAYS = 200              # below this a single core is quicker

_pool = None
_pool_size = 0


def _exit_with_parent(parent_pid):
    """Worker start-up: quit when the main program goes away, however it
    ended, so that no worker is ever left running on its own."""
    def watch():
        if os.name == "nt":
            import ctypes
            synchronize = 0x00100000
            handle = ctypes.windll.kernel32.OpenProcess(synchronize, False,
                                                        parent_pid)
            ctypes.windll.kernel32.WaitForSingleObject(handle, 0xFFFFFFFF)
        else:
            while os.getppid() == parent_pid:
                time.sleep(1.0)
        os._exit(0)

    threading.Thread(target=watch, daemon=True).start()


def pool(workers=None):
    """The shared worker pool, started on first use."""
    global _pool, _pool_size
    workers = workers or DEFAULT_WORKERS
    if _pool is None or _pool_size != workers:
        if _pool is not None:
            _pool.shutdown(wait=False, cancel_futures=True)
        _pool = ProcessPoolExecutor(max_workers=workers,
                                    initializer=_exit_with_parent,
                                    initargs=(os.getpid(),))
        _pool_size = workers
    return _pool


def shutdown():
    global _pool
    if _pool is not None:
        _pool.shutdown(wait=False, cancel_futures=True)
        _pool = None


def _ready():
    return os.getpid()


def warm_up(workers=None):
    """Start every worker now, so the first real job does not wait."""
    workers = workers or DEFAULT_WORKERS
    return [pool(workers).submit(_ready) for _ in range(workers)]


@lru_cache(maxsize=2)
def worker_ionosphere(key):
    """The ionosphere for a recipe; each worker keeps the latest two."""
    return Ionosphere.from_iri(*key)


def _trace_chunk(key, f_mhz, lat, lon, az, elev, options):
    return trace_rays(worker_ionosphere(key), f_mhz, lat, lon, az, elev,
                      **options)


def trace_rays_parallel(iono, f_mhz, lat, lon, az, elev, workers=None,
                        **options):
    """trace_rays() spread over the worker pool.

    Falls back to a single core when ray paths are wanted, when the
    ionosphere has no recipe (a stratified copy), for small batches, or
    with workers=1.
    """
    workers = workers or DEFAULT_WORKERS
    az, elev, f_mhz = np.broadcast_arrays(np.asarray(az, float),
                                          np.asarray(elev, float),
                                          np.asarray(f_mhz, float))
    if (workers == 1 or iono.key is None or az.size < MIN_RAYS
            or options.get("keep_paths")):
        return trace_rays(iono, f_mhz, lat, lon, az, elev, **options)

    shape, flat = az.shape, (az.ravel(), elev.ravel(), f_mhz.ravel())
    # low rays travel furthest: keep them together (see the module notes)
    picks = np.array_split(np.argsort(flat[1], kind="stable"), workers)
    jobs = [pool(workers).submit(_trace_chunk, iono.key, flat[2][s], lat, lon,
                                 flat[0][s], flat[1][s], options)
            for s in picks]
    out = {}
    for s, job in zip(picks, jobs):
        for name, values in job.result().items():       # ray = last axis
            out.setdefault(name, np.empty(values.shape[:-1] + (az.size,),
                                          values.dtype))[..., s] = values
    return {name: values.reshape(values.shape[:-1] + shape)
            for name, values in out.items()}
