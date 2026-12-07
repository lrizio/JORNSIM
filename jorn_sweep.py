"""JORNSIM step 4 - frequency sweep: oblique ionogram and MUF by range.

Sweeps frequency along one azimuth, tracing an elevation fan at every
frequency through the 3-D IRI ionosphere, then builds
  * a synthetic oblique ionogram: group path against frequency for the rays
    that land at one chosen ground range, and
  * a range / frequency coverage map with the one-hop MUF at every range and
    the conventional working frequency FOT = 0.85 x MUF.

Losses and noise are not modelled yet, so FOT is the 0.85 rule of thumb, not
an optimised frequency.

    python jorn_sweep.py --az 330 --range 1500 --mode both
"""

import argparse

import numpy as np

from jorn_parallel import DEFAULT_WORKERS, trace_rays_parallel
from jorn_raytrace import (MODES, TX_LAT, TX_LON, Ionosphere, destination,
                           hop)

E_F_SPLIT_KM = 150.0        # apogee below this = E-layer mode
SAME_MODE_KM = 30.0         # neighbouring rays closer in apogee = same mode
MAX_GAP_KM = 300.0          # neighbouring rays landing further apart are not joined
BIN_KM = 50.0


def pairs(t):
    """Neighbouring-elevation ray pairs that land and share a mode.

    Between such a pair the landing range varies smoothly, so the ground
    between their landing points is illuminated at that frequency.
    """
    a, b = t["ground_range"][:, :-1], t["ground_range"][:, 1:]
    ok = (np.isfinite(a) & np.isfinite(b)
          & (np.abs(np.diff(t["apogee"], axis=1)) < SAME_MODE_KM))
    ok[ok] = np.abs(a[ok] - b[ok]) < MAX_GAP_KM
    return a, b, ok


def oblique_ionogram(freqs, elevs, t, range_km):
    """Rays landing at range_km: arrays of frequency, group path, elevation,
    apogee - one entry per propagation mode found."""
    a, b, ok = pairs(t)
    ok &= ((a - range_km) * (b - range_km) <= 0.0) & (a != b)
    fi, ei = np.nonzero(ok)
    s = (range_km - a[fi, ei]) / (b[fi, ei] - a[fi, ei])

    def interp(x):
        return x[fi, ei] + s * (x[fi, ei + 1] - x[fi, ei])

    return (freqs[fi], interp(t["group_path"]),
            elevs[ei] + s * (elevs[ei + 1] - elevs[ei]), interp(t["apogee"]))


def coverage(freqs, elevs, t, max_range_km):
    """Lowest take-off elevation and its apogee, [n_freq, n_range_bin]."""
    edges = np.arange(0.0, max_range_km + BIN_KM, BIN_KM)
    elev_img = np.full((freqs.size, edges.size - 1), np.nan)
    apo_img = np.full_like(elev_img, np.nan)
    a, b, ok = pairs(t)
    for fi, ei in zip(*np.nonzero(ok)):
        lo, hi = sorted((a[fi, ei], b[fi, ei]))
        i0, i1 = int(lo // BIN_KM), min(int(hi // BIN_KM), edges.size - 2)
        for i in range(i0, i1 + 1):
            if not elevs[ei] >= elev_img[fi, i]:        # also true for NaN
                elev_img[fi, i] = elevs[ei]
                apo_img[fi, i] = t["apogee"][fi, ei]
    return edges, elev_img, apo_img


def muf_by_range(freqs, elev_img, apo_img):
    """Highest frequency reaching each range bin, and that ray's apogee."""
    lit = np.isfinite(elev_img)
    top = lit.shape[0] - 1 - np.argmax(lit[::-1], axis=0)
    any_lit = lit.any(axis=0)
    cols = np.arange(lit.shape[1])
    return (np.where(any_lit, freqs[top], np.nan),
            np.where(any_lit, apo_img[top, cols], np.nan))


def mode_name(apogee):
    return "E" if apogee < E_F_SPLIT_KM else "F"


def plot(freqs, edges, elev_img, muf, iono_pts, x_pts, more_pts, args,
         title):
    import matplotlib.pyplot as plt

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(14, 6))
    f, grp, el, apo = iono_pts
    e_mode = apo < E_F_SPLIT_KM
    tag = " (O)" if x_pts else ""
    ax.plot(f[e_mode], grp[e_mode], "o", ms=4, color="tab:blue",
            label="E layer" + tag)
    ax.plot(f[~e_mode], grp[~e_mode], "o", ms=4, color="tab:red",
            label="F layer" + tag)
    if x_pts:
        ax.plot(x_pts[0], x_pts[1], "x", ms=4, color="tab:green",
                label="X mode")
    for k, pts in enumerate(more_pts, start=2):
        ax.plot(pts[0], pts[1], "D", ms=3, color="tab:purple",
                alpha=1.0 / (k - 1), label=f"{k} hops")
    ax.set(xlabel="Frequency (MHz)", ylabel="Group path (km)",
           xlim=(freqs[0], freqs[-1]),
           title=f"Oblique ionogram, {args.range:g} km ground range")
    ax.grid(alpha=0.3)
    if f.size:
        ax.legend()

    centres = 0.5 * (edges[:-1] + edges[1:])
    pc = bx.pcolormesh(edges, np.append(freqs, 2 * freqs[-1] - freqs[-2])
                       - 0.5 * (freqs[1] - freqs[0]), elev_img,
                       cmap="viridis_r", shading="flat")
    fig.colorbar(pc, ax=bx, label="Lowest take-off elevation (deg)")
    bx.plot(centres, muf, "r-", lw=2, label="MUF")
    bx.plot(centres, 0.85 * muf, "w--", lw=1.5, label="FOT (0.85 MUF)")
    bx.axvline(args.range, color="0.4", ls=":", lw=1)
    bx.set(xlabel="Ground range (km)", ylabel="Frequency (MHz)",
           xlim=(0, edges[-1]), ylim=(freqs[0], freqs[-1]),
           title="Coverage by frequency")
    bx.set_facecolor("0.85")
    bx.legend(loc="lower right")
    fig.suptitle(title)
    fig.tight_layout()
    if args.save:
        fig.savefig(args.save, dpi=130)
    else:
        plt.show()


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--lat", type=float, default=TX_LAT)
    ap.add_argument("--lon", type=float, default=TX_LON)
    ap.add_argument("--az", type=float, default=330.0, help="deg E of N")
    ap.add_argument("--range", type=float, default=1500.0,
                    help="ground range of the oblique ionogram, km")
    ap.add_argument("--fmin", type=float, default=5.0, help="MHz")
    ap.add_argument("--fmax", type=float, default=30.0, help="MHz")
    ap.add_argument("--fstep", type=float, default=0.5, help="MHz")
    ap.add_argument("--elev-max", type=float, default=60.0, help="deg")
    ap.add_argument("--elev-step", type=float, default=0.5, help="deg")
    ap.add_argument("--max-range", type=float,
                    help="km (default 4000, or 7000 with more than one hop)")
    ap.add_argument("--date", default="2026-10-04", help="YYYY-MM-DD")
    ap.add_argument("--ut", type=float, default=3.0, help="hours UT")
    ap.add_argument("--f107", type=float, default=150.0, help="solar flux")
    ap.add_argument("--mode", choices=MODES + ("both",), default="O",
                    help="magneto-ionic mode: O, X, none (no field), or "
                         "both = O with the X trace added to the ionogram")
    ap.add_argument("--hops", type=int, default=1,
                    help="landings to follow each ray through; rays bounce "
                         "off the ground between them")
    ap.add_argument("--workers", type=int, default=DEFAULT_WORKERS,
                    help="processor cores to use (1 = no worker processes)")
    ap.add_argument("--save", help="write the plot to this file")
    args = ap.parse_args()

    y, m, d = (int(v) for v in args.date.split("-"))
    if args.max_range is None:
        args.max_range = 4000.0 if args.hops == 1 else 7000.0
    iono = Ionosphere.from_iri(args.lat, args.lon, y, m, d, args.ut,
                               args.f107, *Ionosphere.grid_for(args.hops))
    freqs = np.arange(args.fmin, args.fmax + args.fstep / 2, args.fstep)
    elevs = np.arange(args.elev_step, args.elev_max + args.elev_step / 2,
                      args.elev_step)
    print(f"az {args.az:g}°  {args.date} {args.ut:g} UT  F10.7={args.f107:g}"
          f"  {freqs.size} frequencies x {elevs.size} elevations")
    main_mode = "O" if args.mode == "both" else args.mode
    # rays that have not landed by max_range + 500 km of path are not needed
    max_group = args.max_range + 500.0 * args.hops
    t = trace_rays_parallel(iono, freqs[:, None], args.lat, args.lon, args.az,
                            elevs[None, :], workers=args.workers,
                            mode=main_mode, max_group_km=max_group,
                            hops=args.hops)

    pts = oblique_ionogram(freqs, elevs, t, args.range)
    more_pts = [oblique_ionogram(freqs, elevs, hop(t, k), args.range)
                for k in range(1, args.hops)]
    x_pts = None
    if args.mode == "both":
        tx = trace_rays_parallel(iono, freqs[:, None], args.lat, args.lon,
                                 args.az, elevs[None, :],
                                 workers=args.workers, mode="X",
                                 max_group_km=max_group)
        x_pts = oblique_ionogram(freqs, elevs, tx, args.range)
    # coverage and MUF: each hop on its own, then the best of them
    per_hop = []
    for k in range(args.hops):
        edges, img, apo = coverage(freqs, elevs, hop(t, k), args.max_range)
        per_hop.append((img, *muf_by_range(freqs, img, apo)))
    elev_img = np.fmin.reduce([h[0] for h in per_hop])
    mufs = np.array([h[1] for h in per_hop])
    muf = np.fmax.reduce(mufs)
    muf_hop = np.where(np.isfinite(mufs), mufs, -np.inf).argmax(axis=0)
    muf_apo = np.array([h[2] for h in per_hop])[muf_hop, np.arange(muf.size)]

    print(f"\nOblique ionogram at {args.range:g} km, mode {main_mode}:")
    for name, sel in (("E", pts[3] < E_F_SPLIT_KM),
                      ("F", pts[3] >= E_F_SPLIT_KM)):
        if sel.any():
            print(f"  {name} layer: {pts[0][sel].min():g}-"
                  f"{pts[0][sel].max():g} MHz, group path "
                  f"{pts[1][sel].min():.0f}-{pts[1][sel].max():.0f} km")
    if not pts[0].size:
        print("  no one-hop path at any swept frequency")
    for k, extra in enumerate(more_pts, start=2):
        if extra[0].size:
            print(f"  {k} hops: {extra[0].min():g}-{extra[0].max():g} MHz, "
                  f"group path {extra[1].min():.0f}-{extra[1].max():.0f} km")
    if x_pts and x_pts[0].size and pts[0].size:
        print(f"  X mode: {x_pts[0].min():g}-{x_pts[0].max():g} MHz; its MUF "
              f"is {x_pts[0].max() - pts[0].max():+g} MHz from the O mode's")

    print(f"\n range km   MUF MHz  path   FOT MHz   (MUF resolved to "
          f"{args.fstep:g} MHz; path = hops and layer)")
    for rng in np.arange(500.0, args.max_range + 1, 500.0):
        i = min(int(rng // BIN_KM), muf.size - 1)
        if np.isfinite(muf[i]):
            print(f"  {rng:6.0f}   {muf[i]:7.1f}   {muf_hop[i] + 1}"
                  f"{mode_name(muf_apo[i])}   {0.85 * muf[i]:7.1f}"
                  + ("   at the top of the sweep, true MUF is higher"
                     if muf[i] >= freqs[-1] else ""))
        else:
            print(f"  {rng:6.0f}   no coverage")

    # check against IRI's own MUF(3000) = foF2 x M(3000)F2 at the midpoint
    muf = mufs[0]                               # one hop, as IRI defines it
    mid = destination(args.lat, args.lon, args.az, 1500.0)
    iri_muf = iono.nearest(iono.fof2, *mid) * iono.nearest(iono.m3000, *mid)
    i3000 = min(int(3000.0 // BIN_KM), muf.size - 1)
    print(f"\nMUF(3000): ray-traced "
          + (f"{muf[i3000]:.1f}" if np.isfinite(muf[i3000]) else "none")
          + (" (sweep limit)" if muf[i3000] >= freqs[-1] else "")
          + f" MHz, IRI foF2 x M(3000)F2 at the path midpoint "
          f"{iri_muf:.1f} MHz")

    plot(freqs, edges, elev_img, np.fmax.reduce(mufs), pts, x_pts, more_pts,
         args,
         f"Frequency sweep  az {args.az:g}°  {args.ut:g} UT  "
         f"mode {args.mode}")


if __name__ == "__main__":
    main()
