"""JORNSIM step 3 - azimuth scan: footprint and skip zone of a sector.

Steps a beam across the radar's azimuth sector; each beam is a fan of rays
in elevation traced through the 3-D IRI ionosphere. The landing points make
up the illuminated footprint, and the gap between the transmitter and the
nearest landing point is the skip zone.

    python jorn_scan.py --freq 15                 animated scan
    python jorn_scan.py --freq 15 --save scan.png whole-sector picture
    python jorn_scan.py --freq 15 --save scan.gif animation
"""

import argparse

import numpy as np

from jorn_parallel import DEFAULT_WORKERS, trace_rays_parallel
from jorn_raytrace import MODES, TX_LAT, TX_LON, Ionosphere, hop

E_F_SPLIT_KM = 150.0        # apogee below this = E-layer mode
MAX_GROUP_KM = 6000.0       # beyond this a ray has left the ionosphere grid


def scan(iono, freq, lat, lon, boresight, sector, beam_step, elevs,
         mode="none", workers=None, hops=1):
    """Ray table for the sector: every returned array is [n_beam, n_elev],
    with the hop_ arrays as [hops, n_beam, n_elev]."""
    half = sector / 2.0
    beams = boresight + np.arange(-half, half + beam_step / 2, beam_step)
    table = trace_rays_parallel(iono, freq, lat, lon, beams[:, None],
                                elevs[None, :], workers=workers, mode=mode,
                                hops=hops, max_group_km=MAX_GROUP_KM * hops)
    return beams, table


def summarise(beams, elevs, t):
    rng = t["ground_range"]
    print(f"{t['landed'].sum()} of {rng.size} rays return to the ground, "
          f"{(~t['landed']).sum()} penetrate")
    if not t["landed"].any():
        return
    skip = np.nanmin(rng, axis=1)
    far = np.nanmax(rng, axis=1)
    print(f"skip distance {np.nanmin(skip):.0f}-{np.nanmax(skip):.0f} km "
          f"across the sector, far edge {np.nanmin(far):.0f}-"
          f"{np.nanmax(far):.0f} km")
    e_mode = t["landed"] & (t["apogee"] < E_F_SPLIT_KM)
    print(f"E-layer returns {e_mode.sum()}, F-layer returns "
          f"{(t['landed'] & ~e_mode).sum()}, largest off-azimuth "
          f"{np.nanmax(np.abs(t['az_dev'])):.2f}°")
    print(" beam az   skip km   far km   max usable elev")
    for b in range(0, beams.size, max(1, beams.size // 9)):
        ok = t["landed"][b]
        top = f"{elevs[ok].max():.0f}°" if ok.any() else "-"
        print(f"  {beams[b] % 360:6.1f}  {skip[b]:8.0f} {far[b]:8.0f}   {top}")


def plot(iono, beams, elevs, t, foot, args, title):
    """t is the ray table; foot holds the landing points of every hop."""
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature

    geo = ccrs.PlateCarree()
    proj = ccrs.Orthographic(args.lon, args.lat + 12)
    fig = plt.figure(figsize=(14, 6.5))

    # range curves for the boresight beam
    mid = beams.size // 2
    ax = fig.add_subplot(1, 2, 1)
    ax.plot(elevs, t["ground_range"][mid], "o-", ms=3, label="ground range")
    ax.plot(elevs, t["group_path"][mid], "s-", ms=3, label="group path")
    for k in range(1, len(t["hop_range"])):
        ax.plot(elevs, t["hop_range"][k][mid], ".:", ms=3,
                label=f"ground range, landing {k + 1}")
    ax.set(xlabel="Elevation (deg)", ylabel="km", xlim=(0, elevs.max()),
           title=f"Boresight beam {beams[mid] % 360:g}°")
    ax.grid(alpha=0.3)
    ax.legend()

    am = fig.add_subplot(1, 2, 2, projection=proj)
    t = foot                                    # the map shows every hop
    ok = t["landed"]
    pad = 6.0
    am.set_extent([min(np.nanmin(t["lon"]), args.lon) - pad,
                   max(np.nanmax(t["lon"]), args.lon) + pad,
                   min(np.nanmin(t["lat"]), args.lat) - pad,
                   max(np.nanmax(t["lat"]), args.lat) + pad], crs=geo)
    am.add_feature(cfeature.LAND, facecolor="0.92")
    am.add_feature(cfeature.COASTLINE, lw=0.6)
    am.gridlines(alpha=0.3)
    am.contour(iono.lon0 + iono.dlons, iono.lats, iono.fof2, levels=8,
               colors="0.6", linewidths=0.6, transform=geo)
    xy = proj.transform_points(geo, t["lon"], t["lat"])[..., :2]
    sc = am.scatter(xy[..., 0][ok], xy[..., 1][ok], c=t["apogee"][ok], s=9,
                    cmap="plasma", vmin=90, vmax=320)
    fig.colorbar(sc, ax=am, shrink=0.8, label="Reflection height (km)")
    am.plot(args.lon, args.lat, "k^", ms=9, transform=geo)
    am.set_title(title)
    fig.tight_layout()

    if args.save and not args.save.lower().endswith(".gif"):
        fig.savefig(args.save, dpi=130)
        return

    # animation: the footprint builds up beam by beam, current beam in red
    beam_line, = am.plot([], [], color="red", lw=1.5)
    beam_pts = am.scatter([], [], s=14, color="red", zorder=5)
    tx = proj.transform_point(args.lon, args.lat, geo)

    def frame(b):
        seen = ok & (np.arange(beams.size)[:, None] <= b)
        sc.set_offsets(xy[seen])
        sc.set_array(t["apogee"][seen])
        now = xy[b][ok[b]]
        beam_pts.set_offsets(now if now.size else np.empty((0, 2)))
        if now.size:
            far = now[np.argmax(t["ground_range"][b][ok[b]])]
            beam_line.set_data([tx[0], far[0]], [tx[1], far[1]])
        else:
            beam_line.set_data([], [])
        am.set_title(f"{title}   beam {beams[b] % 360:.0f}°")
        return sc, beam_pts, beam_line

    anim = FuncAnimation(fig, frame, frames=beams.size, interval=150)
    if args.save:
        anim.save(args.save, writer="pillow", fps=7)
    else:
        plt.show()


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--lat", type=float, default=TX_LAT)
    ap.add_argument("--lon", type=float, default=TX_LON)
    ap.add_argument("--boresight", type=float, default=330.0,
                    help="sector centre, deg E of N")
    ap.add_argument("--sector", type=float, default=90.0, help="width, deg")
    ap.add_argument("--beam-step", type=float, default=2.0, help="deg")
    ap.add_argument("--elev-max", type=float, default=60.0, help="deg")
    ap.add_argument("--elev-step", type=float, default=1.0, help="deg")
    ap.add_argument("--freq", type=float, default=15.0, help="MHz")
    ap.add_argument("--date", default="2026-10-04", help="YYYY-MM-DD")
    ap.add_argument("--ut", type=float, default=3.0, help="hours UT")
    ap.add_argument("--f107", type=float, default=150.0, help="solar flux")
    ap.add_argument("--mode", choices=MODES, default="O",
                    help="magneto-ionic mode: O ordinary, X extraordinary, "
                         "none = no magnetic field")
    ap.add_argument("--hops", type=int, default=1,
                    help="landings to follow each ray through; rays bounce "
                         "off the ground between them")
    ap.add_argument("--workers", type=int, default=DEFAULT_WORKERS,
                    help="processor cores to use (1 = no worker processes)")
    ap.add_argument("--save", help="write a picture, or a .gif animation")
    args = ap.parse_args()

    y, m, d = (int(v) for v in args.date.split("-"))
    iono = Ionosphere.from_iri(args.lat, args.lon, y, m, d, args.ut,
                               args.f107, *Ionosphere.grid_for(args.hops))
    elevs = np.arange(args.elev_step, args.elev_max + args.elev_step / 2,
                      args.elev_step)
    beams, table = scan(iono, args.freq, args.lat, args.lon, args.boresight,
                        args.sector, args.beam_step, elevs, args.mode,
                        args.workers, args.hops)
    # every hop's landing points side by side, as if they were more elevations
    views = [hop(table, k) for k in range(args.hops)]
    foot = {name: np.concatenate([v[name] for v in views], axis=1)
            for name in views[0]}
    print(f"{args.freq:g} MHz  mode {args.mode}  {args.date} {args.ut:g} UT  F10.7={args.f107:g}"
          f"  sector {args.sector:g}° about {args.boresight:g}°, "
          f"{beams.size} beams x {elevs.size} elevations")
    for k, view in enumerate(views):
        if args.hops > 1:
            print(f"--- landing {k + 1}")
        summarise(beams, elevs, view)
    if table["landed"].any():
        plot(iono, beams, elevs, table, foot, args,
             f"{args.freq:g} MHz  {args.ut:g} UT  "
             + ("one-hop footprint" if args.hops == 1
                else f"footprint, {args.hops} hops"))


if __name__ == "__main__":
    main()
