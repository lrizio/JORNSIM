"""JORNSIM step 5 - radar link budget: absorption, noise, clutter, best frequency.

Sweeps frequency along one azimuth and, for every ray that returns to the
ground, works out the signal-to-noise ratio of a target at the landing point:

    Pr = Pt Gt Gr F^4 Q^2 lambda^2 sigma / ((4 pi)^3 R^4 La^2),  R = group path
    N  = k T0 Fa / CIT                 (noise bandwidth = 1 / coherent time)

La is the one-way ionospheric absorption integrated along the ray; Fa is the
external noise figure from ITU-R P.372 (atmospheric, man-made and galactic,
see jorn_noise.py), taken at the transmitter site. The best
frequency at each range is then the one with the highest SNR.

F is the antenna elevation pattern (see elevation_pattern_db): Gt and Gr are
peak gains, and both antennas are taken to be vertically polarised elements
at ground level, whose gain falls away toward the horizon over real ground.
The echo is assumed to arrive at the elevation it was launched at.

Sea clutter (see sea_clutter): the sea surface in the radar's resolution
cell returns a strong echo concentrated in two Bragg lines at Doppler
+/- 0.102 sqrt(f MHz) Hz, a weaker second-order continuum around them, and a
low floor at all Dopplers. A target competes with whatever clutter sits at
its own Doppler, so the figure of merit is signal / (noise + clutter); the
best frequency maximises that. The whole footprint is treated as open sea.

Q is ray focusing (see focusing_db): the ionosphere and the curve of the
Earth squeeze neighbouring rays together or spread them apart, so the power
arriving at the ground differs from simple 1 / R^2 spreading. It is strongest
at the edge of the skip zone and at low elevation angles.

With --hops above 1, rays that bounce off the ground and come down again
further out are included. Each bounce costs the ground's reflection loss
(ground_reflection_loss_db) on the way out and again on the way back, on top
of the extra absorption, and every range uses whichever path is strongest.

Not modelled: the vertical structure of the real arrays and their ground
screens, ray focusing, land clutter, sea state and wind direction. The
radar and clutter parameters are nominal defaults, not JORN's.

    python jorn_link.py --az 330 --range 1500
"""

import argparse

import numpy as np

from jorn_noise import MAN_MADE, noise_figure
from jorn_parallel import DEFAULT_WORKERS, trace_rays_parallel
from jorn_raytrace import MODES, RE_KM, TX_LAT, TX_LON, Ionosphere, hop
from jorn_sweep import (BIN_KM, E_F_SPLIT_KM, SAME_MODE_KM, coverage, mode_name,
                        muf_by_range, pairs)

K_T0_DBW_HZ = -204.0
SOURCE_LETTER = {"atmospheric": "A", "man_made": "M", "galactic": "G"}
FOCUS_LIMITS_DB = (-20.0, 6.0)      # ray theory is unbounded at a caustic

# ground in front of the antennas: relative permittivity, conductivity [S/m]
# (ITU-R P.527 style values). "flat" turns the elevation pattern off.
GROUND = {"sea": (80.0, 5.0), "wet": (30.0, 0.02), "average": (15.0, 0.005),
          "dry": (4.0, 0.001), "flat": None}


def elevation_pattern_db(elev_deg, f_mhz, ground):
    """One-way antenna elevation pattern [dB relative to its peak, <= 0].

    A short vertical element at ground level over flat, finitely conducting
    ground:  F^2 = cos^2(psi) |1 + Rv(psi)|^2 / 4,  with Rv the Fresnel
    reflection coefficient for vertical polarisation at elevation psi. Rv
    tends to -1 at grazing incidence, which is what removes the gain at low
    elevation angles.
    """
    elev_deg, f_mhz = np.asarray(elev_deg, float), np.asarray(f_mhz, float)
    if GROUND[ground] is None:
        return np.zeros(np.broadcast(elev_deg, f_mhz).shape)
    eps_r, sigma = GROUND[ground]

    def gain(psi_deg, f):
        psi = np.radians(psi_deg)
        eps = eps_r - 1j * 17975.0 * sigma / f      # complex permittivity
        root = np.sqrt(eps - np.cos(psi) ** 2)
        rv = (eps * np.sin(psi) - root) / (eps * np.sin(psi) + root)
        return np.cos(psi) ** 2 * np.abs(1.0 + rv) ** 2 / 4.0

    peak = gain(np.arange(0.25, 90.0, 0.25), f_mhz[..., None]).max(axis=-1)
    return 10.0 * np.log10(np.maximum(gain(elev_deg, f_mhz) / peak, 1e-4))


def ground_reflection_loss_db(elev_deg, f_mhz, ground):
    """Loss [dB, >= 0] at one ground bounce between hops.

    The wave comes down from the ionosphere with mixed polarisation, so the
    reflected power is the mean of the Fresnel coefficients for vertical
    and horizontal polarisation.
    """
    elev_deg, f_mhz = np.asarray(elev_deg, float), np.asarray(f_mhz, float)
    if GROUND[ground] is None:
        return np.zeros(np.broadcast(elev_deg, f_mhz).shape)
    eps_r, sigma = GROUND[ground]
    psi = np.radians(elev_deg)
    eps = eps_r - 1j * 17975.0 * sigma / f_mhz
    with np.errstate(invalid="ignore"):         # NaN where no ray landed
        root = np.sqrt(eps - np.cos(psi) ** 2)
        rv = (eps * np.sin(psi) - root) / (eps * np.sin(psi) + root)
        rh = (np.sin(psi) - root) / (np.sin(psi) + root)
        return -10.0 * np.log10((np.abs(rv) ** 2 + np.abs(rh) ** 2) / 2.0)


def snr_db(f_mhz, group_km, absorption_db, fa_db, args, pattern_db=0.0):
    """Two-way radar SNR [dB] for a target at the end of each ray.

    pattern_db is the one-way antenna elevation pattern; it is applied on
    transmit and again on receive.
    """
    lam = 299.792458 / f_mhz
    signal = (10.0 * np.log10(args.pt_kw * 1e3) + args.gt + args.gr
              + 20.0 * np.log10(lam) + 10.0 * np.log10(args.rcs)
              - 30.0 * np.log10(4.0 * np.pi)
              - 40.0 * np.log10(group_km * 1e3) - 2.0 * absorption_db
              + 2.0 * pattern_db)
    noise = K_T0_DBW_HZ + fa_db - 10.0 * np.log10(args.cit)
    return signal - noise


def sea_clutter(f_mhz, t, elev_deg, snr, args):
    """Sea clutter against a target, per ray.

    Returns (cnr, rel, sinr), all dB:
      cnr   first-order Bragg line to noise, from the radar equation with
            the target replaced by sigma0 x the resolution cell area
            (cross-range = ground range x lambda / aperture, down-range =
            c / (2 B) projected onto the ground)
      rel   clutter at the target's Doppler relative to that Bragg line:
            0 dB on a line, args.second_order in the continuum out to
            2.5 x the Bragg frequency, args.doppler_floor beyond
      sinr  target signal / (noise + clutter at the target's Doppler)
    """
    f_mhz = np.asarray(f_mhz, float)
    lam = 299.792458 / f_mhz
    cell = (t["ground_range"] * 1e3 * lam / (args.aperture * 1e3)
            * 149896.0 / args.bandwidth / np.cos(np.radians(elev_deg)))
    cnr = snr - 10.0 * np.log10(args.rcs) + args.sigma0 + 10.0 * np.log10(cell)

    doppler = 2.0 * abs(args.speed) / lam               # Hz
    bragg = 0.102 * np.sqrt(f_mhz)
    rel = np.where(np.abs(doppler - bragg) <= 1.0 / args.cit, 0.0,
                   np.where(doppler <= 2.5 * bragg, args.second_order,
                            args.doppler_floor))
    rel = rel + np.zeros_like(cnr)
    sinr = snr - 10.0 * np.log10(1.0 + 10.0 ** ((cnr + rel) / 10.0))
    return cnr, rel, sinr


def best_by_range(freqs, t, snr, n_bins):
    """Per [freq, range bin]: the strongest path's SNR and its ray index.

    A pair of neighbouring same-mode rays lights the ground between their
    landing points; the weaker of the two SNRs is taken for that stretch.
    """
    snr_img = np.full((freqs.size, n_bins), np.nan)
    ray_img = np.full((freqs.size, n_bins), -1)
    a, b, ok = pairs(t)
    for fi, ei in zip(*np.nonzero(ok)):
        lo, hi = sorted((a[fi, ei], b[fi, ei]))
        val = min(snr[fi, ei], snr[fi, ei + 1])
        for i in range(int(lo // BIN_KM), min(int(hi // BIN_KM), n_bins - 1) + 1):
            if not val <= snr_img[fi, i]:               # also true for NaN
                snr_img[fi, i] = val
                ray_img[fi, i] = ei
    return snr_img, ray_img


def focusing_db(view, elevs):
    """One-way focusing gain [dB] of each ray, relative to 1 / R^2 spreading
    over its group path R.

    A bundle of rays leaving in solid angle cos(b) db da lands on a patch of
    ground RE sin(D / RE) da wide and |dD/db| db long (b elevation, a azimuth,
    D ground range), seen at the arrival angle psi, so

        Q = R^2 cos(b) / (RE sin(D / RE) |dD/db| sin(psi))

    dD/db is taken between neighbouring elevations of the same propagation
    mode; a ray with no such neighbour gets 0 dB. Q is 1 for a flat Earth
    with a flat mirror ionosphere. The elevation axis must be the last one.
    """
    rng, apo = view["ground_range"], view["apogee"]
    step = np.radians(np.diff(np.broadcast_to(elevs, rng.shape), axis=-1))
    with np.errstate(invalid="ignore", divide="ignore"):
        slope = np.diff(rng, axis=-1) / step
        slope[~(np.abs(np.diff(apo, axis=-1)) < SAME_MODE_KM)] = np.nan
        # mean of the slopes to the neighbours on either side, where they exist
        pad = np.full(rng.shape[:-1] + (1,), np.nan)
        both = np.stack([np.concatenate([pad, slope], -1),
                         np.concatenate([slope, pad], -1)])
        have = np.isfinite(both).sum(axis=0)
        dd_db = np.abs(np.nansum(both, axis=0) / np.maximum(have, 1))
        q = (view["group_path"] ** 2 * np.cos(np.radians(elevs))
             / (RE_KM * np.sin(rng / RE_KM) * dd_db
                * np.sin(np.radians(view["arrival_elev"]))))
        q_db = np.clip(10.0 * np.log10(q), *FOCUS_LIMITS_DB)
    return np.where((have > 0) & np.isfinite(q_db), q_db, 0.0)


def hop_budgets(t, f_mhz, elevs, fa_db, pattern_db, args):
    """Per hop: its landing values, one-way loss (absorption plus ground
    bounces so far), focusing, SNR, clutter and signal / (noise + clutter).
    The elevation axis must be the last one."""
    out, bounce = [], 0.0
    for k in range(t["hop_landed"].shape[0]):
        view = hop(t, k)
        if k:
            bounce = bounce + ground_reflection_loss_db(
                hop(t, k - 1)["arrival_elev"], f_mhz, args.bounce)
        loss = view["absorption_db"] + bounce
        focus = (focusing_db(view, elevs) if args.focusing
                 else np.zeros(view["ground_range"].shape))
        # focusing acts on the way out and, by reciprocity, on the way back
        snr = snr_db(f_mhz, view["group_path"], loss, fa_db, args,
                     pattern_db) + 2.0 * focus
        cnr, rel, sinr = sea_clutter(f_mhz, view, elevs, snr, args)
        out.append({"view": view, "loss": loss, "focus": focus, "snr": snr,
                    "cnr": cnr, "rel": rel, "sinr": sinr})
    return out


def link_budget(iono, args, freqs, elevs, **trace_options):
    """Sweep one azimuth and return everything the table and plots need.

    trace_options (step_km, max_group_km, workers) are passed on to
    trace_rays_parallel. In the result, snr_img is signal / (noise + clutter)
    of the strongest path to each [frequency, range bin]; hop_img and
    ray_img say which hop and elevation that is, and "chosen" holds that
    path's other values with the same shape.
    """
    t = trace_rays_parallel(iono, freqs[:, None], args.lat, args.lon, args.az,
                            elevs[None, :], mode=args.mode, hops=args.hops,
                            **trace_options)
    pattern = elevation_pattern_db(elevs[None, :], freqs[:, None],
                                   args.ground)
    noise = noise_figure(freqs, args.noise, args.lat, args.lon,
                         int(args.date.split("-")[1]), args.ut)
    fa = noise["total"]
    hops = hop_budgets(t, freqs[:, None], elevs[None, :], fa[:, None],
                       pattern, args)
    imgs, rays, mufs = [], [], []
    for h in hops:
        edges, elev_img, apo_img = coverage(freqs, elevs, h["view"],
                                            args.max_range)
        mufs.append(muf_by_range(freqs, elev_img, apo_img)[0])
        img, ray = best_by_range(freqs, h["view"], h["sinr"], edges.size - 1)
        imgs.append(img)
        rays.append(ray)
    imgs, rays = np.array(imgs), np.array(rays)
    hop_img = np.where(np.isfinite(imgs), imgs, -np.inf).argmax(axis=0)
    snr_img = np.take_along_axis(imgs, hop_img[None], 0)[0]
    ray_img = np.take_along_axis(rays, hop_img[None], 0)[0]
    muf = np.fmax.reduce(mufs)

    # the chosen path's values, laid out like snr_img
    chosen = {}
    for name, source in (("snr", lambda h: h["snr"]),
                         ("cnr", lambda h: h["cnr"]),
                         ("rel", lambda h: h["rel"]),
                         ("loss", lambda h: h["loss"]),
                         ("group", lambda h: h["view"]["group_path"]),
                         ("apogee", lambda h: h["view"]["apogee"]),
                         ("focus", lambda h: h["focus"]),
                         ("pattern", lambda h: pattern)):
        img = np.full(snr_img.shape, np.nan)
        for k, h in enumerate(hops):
            fi, bi = np.nonzero((hop_img == k) & (ray_img >= 0))
            img[fi, bi] = source(h)[fi, ray_img[fi, bi]]
        chosen[name] = img

    lit = np.isfinite(snr_img).any(axis=0)
    top = np.where(lit, np.nanargmax(np.where(lit, snr_img, 0.0), axis=0), 0)
    best_f = np.where(lit, freqs[top], np.nan)
    return {"t": t, "fa": fa, "noise": noise, "edges": edges, "muf": muf,
            "snr_img": snr_img, "ray_img": ray_img, "hop_img": hop_img,
            "chosen": chosen, "lit": lit, "top": top, "best_f": best_f}


def plot(freqs, edges, snr_img, muf, best_f, chosen, fa, args, title):
    import matplotlib.pyplot as plt

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(14, 6))
    centres = 0.5 * (edges[:-1] + edges[1:])
    df = freqs[1] - freqs[0]
    pc = ax.pcolormesh(edges, np.append(freqs, freqs[-1] + df) - 0.5 * df,
                       snr_img, cmap="turbo", shading="flat")
    fig.colorbar(pc, ax=ax, label="Signal / (noise + clutter) (dB)")
    ax.plot(centres, muf, "k-", lw=1.5, label="MUF")
    ax.plot(centres, best_f, "w-", lw=2.5)
    ax.plot(centres, best_f, "m-", lw=1.5, label="Best frequency")
    ax.axvline(args.range, color="0.3", ls=":", lw=1)
    ax.set(xlabel="Ground range (km)", ylabel="Frequency (MHz)",
           xlim=(0, edges[-1]), ylim=(freqs[0], freqs[-1]),
           title=f"{args.rcs:g} m² target at {args.speed:g} m/s")
    ax.set_facecolor("0.85")
    ax.legend(loc="lower right")

    col = min(int(args.range // BIN_KM), snr_img.shape[1] - 1)
    bx.plot(freqs, snr_img[:, col], "o-", ms=3, color="tab:red",
            label="Signal / (noise + clutter)")
    bx.plot(freqs, chosen["cnr"][:, col], "^-", ms=3, color="tab:green",
            label="Bragg line / noise")
    bx.plot(freqs, 2.0 * chosen["loss"][:, col], "s-", ms=3, color="tab:blue",
            label="Two-way absorption" + (" and bounces" if args.hops > 1
                                          else ""))
    bx.plot(freqs, fa, "--", color="0.35", label="Noise figure Fa")
    bx.axhline(0.0, color="0.5", lw=0.8)
    bx.set(xlabel="Frequency (MHz)", ylabel="dB", xlim=(freqs[0], freqs[-1]),
           title=f"At {args.range:g} km ground range")
    bx.grid(alpha=0.3)
    bx.legend()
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
                    help="ground range for the detail panel, km")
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
    ap.add_argument("--pt-kw", type=float, default=560.0,
                    help="transmit power, kW")
    ap.add_argument("--gt", type=float, default=21.0, help="tx gain, dBi")
    ap.add_argument("--gr", type=float, default=30.0, help="rx gain, dBi")
    ap.add_argument("--rcs", type=float, default=100.0, help="target, m^2")
    ap.add_argument("--cit", type=float, default=2.0,
                    help="coherent integration time, s")
    ap.add_argument("--speed", type=float, default=200.0,
                    help="target radial speed, m/s (sets its Doppler)")
    ap.add_argument("--bandwidth", type=float, default=10.0,
                    help="waveform bandwidth, kHz (sets range resolution)")
    ap.add_argument("--aperture", type=float, default=3.0,
                    help="receive array length, km (sets azimuth beamwidth)")
    ap.add_argument("--sigma0", type=float, default=-23.0,
                    help="sea clutter per Bragg line, dB m^2/m^2")
    ap.add_argument("--second-order", type=float, default=-30.0,
                    help="second-order continuum, dB below the Bragg line")
    ap.add_argument("--doppler-floor", type=float, default=-90.0,
                    help="clutter floor far from the lines, dB below them")
    ap.add_argument("--hops", type=int, default=1,
                    help="landings to follow each ray through; rays bounce "
                         "off the ground between them")
    ap.add_argument("--no-focusing", dest="focusing", action="store_false",
                    help="leave out ray focusing (plain 1/R^2 spreading)")
    ap.add_argument("--bounce", choices=list(GROUND), default="sea",
                    help="surface the rays bounce off between hops; "
                         "flat = a perfect mirror")
    ap.add_argument("--ground", choices=list(GROUND), default="average",
                    help="ground in front of the antennas, which sets their "
                         "low-angle gain; flat = no elevation pattern")
    ap.add_argument("--noise", choices=sorted(MAN_MADE), default="quiet",
                    help="man-made noise environment at the receiver")
    ap.add_argument("--mode", choices=MODES, default="O",
                    help="magneto-ionic mode: O ordinary, X extraordinary, "
                         "none = no magnetic field")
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
    print(f"radar: {args.pt_kw:g} kW, Gt {args.gt:g} dBi, Gr {args.gr:g} dBi,"
          f" target {args.rcs:g} m², CIT {args.cit:g} s, {args.noise} noise,"
          f" mode {args.mode}, {args.ground} ground")
    print(f"target {args.speed:g} m/s; clutter: sigma0 {args.sigma0:g} dB, "
          f"bandwidth {args.bandwidth:g} kHz, aperture {args.aperture:g} km, "
          f"second order {args.second_order:g} dB, "
          f"floor {args.doppler_floor:g} dB")
    # rays that have not landed by max_range + 500 km of path are not needed
    res = link_budget(iono, args, freqs, elevs, workers=args.workers,
                      max_group_km=args.max_range + 500.0 * args.hops)
    fa, edges, muf, chosen = res["fa"], res["edges"], res["muf"], res["chosen"]
    snr_img, ray_img = res["snr_img"], res["ray_img"]
    lit, top, best_f = res["lit"], res["top"], res["best_f"]
    strongest = np.array([SOURCE_LETTER[max(SOURCE_LETTER,
                                            key=lambda s: res["noise"][s][i])]
                          for i in range(freqs.size)])

    print("\n range   best f  S/(N+C)   SNR    CNR  limit  elev  path  "
          "path loss  antenna    focus  group path  noise Fa      MUF")
    print("    km     MHz      dB      dB     dB          deg        "
          "2-way dB  2-way dB  2-way dB     km        dB         MHz")
    for rng in np.arange(500.0, args.max_range + 1, 500.0):
        i = min(int(rng // BIN_KM), lit.size - 1)
        if not lit[i]:
            print(f"  {rng:5.0f}   no coverage")
            continue
        fi, ei = top[i], ray_img[top[i], i]
        at = {name: img[fi, i] for name, img in chosen.items()}
        clutter_limited = at["cnr"] + at["rel"] > 0
        print(f"  {rng:5.0f}  {freqs[fi]:6.1f}  {snr_img[fi, i]:6.1f}  "
              f"{at['snr']:6.1f} {at['cnr']:6.1f}  "
              f"{'clutter' if clutter_limited else 'noise  '} "
              f"{elevs[ei]:5.1f}   {res['hop_img'][fi, i] + 1}"
              f"{mode_name(at['apogee'])}  {2 * at['loss']:9.1f}  "
              f"{2 * at['pattern']:8.1f}  {2 * at['focus']:+7.1f} "
              f"{at['group']:9.0f}   "
              f"{fa[fi]:7.1f} {strongest[fi]}   {muf[i]:6.1f}")
    print("path = hops and layer; path loss = absorption plus ground "
          "bounces")
    print("SNR = target to noise; CNR = first-order Bragg line to noise; "
          "limit = what the target competes with at its Doppler")
    print("noise Fa letter = strongest source: A atmospheric, M man-made, "
          "G galactic")

    plot(freqs, edges, snr_img, muf, best_f, chosen, fa, args,
         f"Link budget  az {args.az:g}°  {args.ut:g} UT  "
         f"{args.noise} noise  mode {args.mode}")


if __name__ == "__main__":
    main()
