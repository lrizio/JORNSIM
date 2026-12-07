"""JORNSIM step 2 - HF skywave ray trace through a 3-D IRI ionosphere.

Builds an IRI electron density grid (PyIRI) over the area around the
transmitter for one date/time, traces a ray at a given frequency / azimuth /
elevation through it, and plots where it comes back to the ground.

Physics so far:
  * ray paths, no field:  n^2 = 1 - X,  X = (fp/f)^2
  * ray paths with the Earth's magnetic field (IGRF): the collisionless
    Appleton-Hartree index, ordinary (O) or extraordinary (X) mode
  * absorption integrated along each ray from a collision-frequency profile
  * 3-D ionosphere Ne(lat, lon, h): tilts and the day/night terminator bend
    rays out of the great-circle plane
  * spherical Earth
The ray equations are integrated in 3-D Cartesian (ECEF). trace_ray() is
the adaptive reference tracer for one ray; trace_rays() is the fast batched
fixed-step tracer used for fans and scans (see jorn_scan.py).

    python jorn_raytrace.py --freq 10 --elev 10 --az 330 --mode X
"""

import argparse

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import maximum_filter

import PyIRI
import PyIRI.igrf_library as igrf
import PyIRI.main_library as iri

RE_KM = 6371.0
K_PLASMA = 80.6164e-12      # fp^2 [MHz^2] = K_PLASMA * Ne [m^-3]
H_TOP_KM = 700.0            # top of the model; a ray above this has escaped
C_ABS = 5.306e-6            # e^2 / (2 eps0 m c)  [m^2/s], absorption constant
T_ELECTRON_K = 1500.0       # for electron-ion collisions in the F region
GYRO_MHZ_PER_NT = 2.79925e-5    # electron gyrofrequency, e B / (2 pi m)
FIELD_REF_KM = 300.0        # height the field grid is computed at
FREE_STEP_KM = 50.0         # step below the ionosphere, where rays are straight
ESCAPE_MARGIN_KM = 30.0     # a ray climbing this far above the F2 peak is lost
MODES = ("none", "O", "X")

# JORN Radar 1 transmitter, Longreach QLD (approximate)
TX_LAT, TX_LON = -23.658, 144.145


# --------------------------------------------------------------------------
# ionosphere
# --------------------------------------------------------------------------
class Ionosphere:
    """Ne on a regular (lat, dlon, h) grid, dlon measured from lon0.

    Interpolation is cubic Hermite in height (reproducing a PCHIP fit of each
    column, so dNe/dh is continuous) and bilinear between columns.
    """

    def __init__(self, lats, lon0, dlons, alt_km, ne_m3, fof2=None,
                 m3000=None, field=None):
        self.lats, self.lon0, self.dlons, self.alt = lats, lon0, dlons, alt_km
        self.ne = ne_m3                             # [n_lat, n_lon, n_alt]
        self.fof2 = fof2                            # [n_lat, n_lon] MHz
        self.m3000 = m3000                          # [n_lat, n_lon] M(3000)F2
        self.field = field                          # MagneticField or None
        self.key = None             # from_iri() arguments, to rebuild it
        # height of the density peak: highest value within 4 degrees of each
        # node, so a ray above it has only thinner plasma ahead
        h_peak = alt_km[ne_m3.argmax(axis=2)]
        self.h_peak = maximum_filter(h_peak, size=5, mode="nearest")
        self.h_peak_min = h_peak.min()
        self.dne = PchipInterpolator(alt_km, ne_m3, axis=2).derivative()(alt_km)
        self._dlat = lats[1] - lats[0]
        self._dlon = dlons[1] - dlons[0]
        self._dh = alt_km[1] - alt_km[0]

    @staticmethod
    def grid_for(hops):
        """(half_width, step) in degrees: one hop stays within 50 degrees of
        the transmitter; more hops need a wider, slightly coarser grid."""
        return (50.0, 2.0) if hops <= 1 else (75.0, 3.0)

    @classmethod
    def from_iri(cls, lat0, lon0, year, month, day, ut_hours, f107,
                 half_width=50.0, step=2.0):
        """IRI grid covering +/- half_width degrees around (lat0, lon0)."""
        n = int(round(half_width / step))
        offs = np.arange(-n, n + 1) * step
        lats = lat0 + offs
        lats = lats[np.abs(lats) <= 88.0]
        alt = np.arange(60.0, H_TOP_KM + 1.0, 1.0)
        glat, gdlon = np.meshgrid(lats, offs, indexing="ij")
        glon = (lon0 + gdlon + 180.0) % 360.0 - 180.0
        f2, f1, e, es, sun, mag, edp = iri.IRI_density_1day(
            year, month, day, np.array([ut_hours]), glon.ravel(),
            glat.ravel(), alt, f107, PyIRI.coeff_dir)
        ne = edp[0].T.reshape(lats.size, offs.size, alt.size)
        field = MagneticField.from_igrf(lats, lon0, offs,
                                        year + (month - 0.5) / 12.0)
        iono = cls(lats, lon0, offs, alt, ne,
                   f2["fo"][0].reshape(glat.shape),
                   f2["M3000"][0].reshape(glat.shape), field)
        iono.key = (lat0, lon0, year, month, day, ut_hours, f107, half_width,
                    step)
        return iono

    def peak_height(self, r):
        """Local density-peak height [km] under ECEF points r [N, 3]."""
        rn = np.linalg.norm(r, axis=1)
        lat = np.degrees(np.arcsin(r[:, 2] / rn))
        lon = np.degrees(np.arctan2(r[:, 1], r[:, 0]))
        i = np.rint((lat - self.lats[0]) / self._dlat).astype(int)
        j = np.rint((self._dlon_of(lon) - self.dlons[0]) / self._dlon).astype(int)
        return self.h_peak[np.clip(i, 0, self.lats.size - 1),
                           np.clip(j, 0, self.dlons.size - 1)]

    def nearest(self, grid, lat, lon):
        """Value of a [n_lat, n_lon] grid at the node nearest (lat, lon)."""
        return grid[np.abs(self.lats - lat).argmin(),
                    np.abs(self.dlons - self._dlon_of(lon)).argmin()]

    def stratified(self, lat, lon):
        """Copy of this ionosphere with the (lat, lon) column everywhere."""
        i = np.abs(self.lats - lat).argmin()
        j = np.abs(self.dlons - self._dlon_of(lon)).argmin()
        ne = np.broadcast_to(self.ne[i, j], self.ne.shape).copy()
        return Ionosphere(self.lats, self.lon0, self.dlons, self.alt, ne,
                          field=self.field)

    def _dlon_of(self, lon):
        return (lon - self.lon0 + 180.0) % 360.0 - 180.0

    def ne_grad(self, r):
        """Ne [m^-3] and its ECEF gradient [m^-3 / km] at ECEF points r [km].

        r is [N, 3]; returns Ne [N] and gradient [N, 3]. Outside the grid
        horizontally the edge columns are used.
        """
        ne_out, grad_out = np.zeros(len(r)), np.zeros((len(r), 3))
        rn = np.linalg.norm(r, axis=1)
        h = rn - RE_KM
        idx = np.nonzero((h >= self.alt[0]) & (h < self.alt[-1]))[0]
        if not idx.size:
            return ne_out, grad_out
        r, rn, h = r[idx], rn[idx], h[idx]
        up = r / rn[:, None]
        lat = np.arcsin(up[:, 2])
        lon = np.arctan2(r[:, 1], r[:, 0])

        u = (np.degrees(lat) - self.lats[0]) / self._dlat
        v = (self._dlon_of(np.degrees(lon)) - self.dlons[0]) / self._dlon
        i = np.clip(u.astype(int), 0, self.lats.size - 2)
        j = np.clip(v.astype(int), 0, self.dlons.size - 2)
        a = np.clip(u - i, 0.0, 1.0)
        b = np.clip(v - j, 0.0, 1.0)
        w = (h - self.alt[0]) / self._dh
        k = w.astype(int)
        t = (w - k)[:, None, None]

        # cubic Hermite in height for the four surrounding columns [N, 2, 2]
        o = np.arange(2)
        ii = i[:, None, None] + o[None, :, None]
        jj = j[:, None, None] + o[None, None, :]
        kk = k[:, None, None]
        n0, n1 = self.ne[ii, jj, kk], self.ne[ii, jj, kk + 1]
        d0, d1 = self.dne[ii, jj, kk], self.dne[ii, jj, kk + 1]
        t2, t3 = t * t, t * t * t
        col = ((2 * t3 - 3 * t2 + 1) * n0 + (t3 - 2 * t2 + t) * self._dh * d0
               + (3 * t2 - 2 * t3) * n1 + (t3 - t2) * self._dh * d1)
        dcol = (6 * (t2 - t) * (n0 - n1) / self._dh
                + (3 * t2 - 4 * t + 1) * d0 + (3 * t2 - 2 * t) * d1)

        # bilinear between columns
        wa, wb = np.stack([1 - a, a], 1), np.stack([1 - b, b], 1)
        ne = np.einsum("ni,nij,nj->n", wa, col, wb)
        dne_dh = np.einsum("ni,nij,nj->n", wa, dcol, wb)
        dne_dlat = (np.einsum("nj,nj->n", col[:, 1] - col[:, 0], wb)
                    / np.radians(self._dlat))
        dne_dlon = (np.einsum("ni,ni->n", wa, col[:, :, 1] - col[:, :, 0])
                    / np.radians(self._dlon))

        east = np.stack([-np.sin(lon), np.cos(lon), np.zeros_like(lon)], 1)
        north = np.cross(up, east)
        ne_out[idx] = ne
        grad_out[idx] = (dne_dh[:, None] * up
                         + (dne_dlat / rn)[:, None] * north
                         + (dne_dlon / (rn * np.cos(lat)))[:, None] * east)
        return ne_out, grad_out


class MagneticField:
    """Geomagnetic field as an electron gyrofrequency vector [MHz, ECEF].

    IGRF is evaluated once on the ionosphere's lat/lon grid at
    FIELD_REF_KM; between nodes it is bilinear, and with height it is
    scaled as r^-3 (a dipole's fall-off).
    """

    def __init__(self, lats, lon0, dlons, fh_ecef):
        self.lats, self.lon0, self.dlons = lats, lon0, dlons
        self.fh = fh_ecef                           # [n_lat, n_lon, 3]
        self._dlat = lats[1] - lats[0]
        self._dlon = dlons[1] - dlons[0]

    @classmethod
    def from_igrf(cls, lats, lon0, dlons, decimal_year):
        glat, gdlon = np.meshgrid(lats, dlons, indexing="ij")
        glon = (lon0 + gdlon + 180.0) % 360.0 - 180.0
        _, bn, be, bd, *_ = igrf.inclination(
            PyIRI.coeff_dir, decimal_year, glon.ravel(), glat.ravel(),
            alt=FIELD_REF_KM, only_inc=False)
        la, lo = np.radians(glat.ravel()), np.radians(glon.ravel())
        east = np.stack([-np.sin(lo), np.cos(lo), np.zeros_like(lo)], 1)
        up = np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo),
                       np.sin(la)], 1)
        north = np.cross(up, east)
        b = (np.ravel(bn)[:, None] * north + np.ravel(be)[:, None] * east
             - np.ravel(bd)[:, None] * up)          # IGRF Z is downward
        return cls(lats, lon0, dlons,
                   (GYRO_MHZ_PER_NT * b).reshape(glat.shape + (3,)))

    def fh_jac(self, r):
        """Gyrofrequency vector [N, 3] and its Jacobian J[n, i, j] =
        d fh_j / d r_i  [MHz / km] at ECEF points r [N, 3]."""
        rn = np.linalg.norm(r, axis=1)
        up = r / rn[:, None]
        lat = np.arcsin(up[:, 2])
        lon = np.arctan2(r[:, 1], r[:, 0])
        u = (np.degrees(lat) - self.lats[0]) / self._dlat
        dlon = (np.degrees(lon) - self.lon0 + 180.0) % 360.0 - 180.0
        v = (dlon - self.dlons[0]) / self._dlon
        i = np.clip(u.astype(int), 0, self.lats.size - 2)
        j = np.clip(v.astype(int), 0, self.dlons.size - 2)
        a = np.clip(u - i, 0.0, 1.0)[:, None]
        b = np.clip(v - j, 0.0, 1.0)[:, None]
        c00, c01 = self.fh[i, j], self.fh[i, j + 1]
        c10, c11 = self.fh[i + 1, j], self.fh[i + 1, j + 1]

        scale = ((RE_KM + FIELD_REF_KM) / rn)[:, None] ** 3
        fh = scale * ((1 - a) * ((1 - b) * c00 + b * c01)
                      + a * ((1 - b) * c10 + b * c11))
        d_lat = scale * ((1 - b) * (c10 - c00) + b * (c11 - c01)) \
            / np.radians(self._dlat)
        d_lon = scale * ((1 - a) * (c01 - c00) + a * (c11 - c10)) \
            / np.radians(self._dlon)
        east = np.stack([-np.sin(lon), np.cos(lon), np.zeros_like(lon)], 1)
        north = np.cross(up, east)
        jac = ((north / rn[:, None])[:, :, None] * d_lat[:, None, :]
               + (east / (rn * np.cos(lat))[:, None])[:, :, None]
               * d_lon[:, None, :]
               - 3.0 * (up / rn[:, None])[:, :, None] * fh[:, None, :])
        return fh, jac


def magnetoionic(x, y2, w, mode):
    """Collisionless Appleton-Hartree n^2 and its partial derivatives.

    x = X, y2 = Y^2, w = YL^2 (so YT^2 = y2 - w); mode "O" or "X".
    Returns n2, dn2/dX, dn2/dy2, dn2/dw. Written so the ordinary mode is
    regular at its reflection level X = 1.
    """
    u = 1.0 - x
    s = np.maximum(y2 - w, 0.0)
    t = np.sqrt(0.25 * s * s + w * u * u + 1e-30)
    q = 0.5 * s + t
    dq_ds, dq_dw, dq_du = 0.5 + 0.25 * s / t, 0.5 * u * u / t, w * u / t
    if mode == "O":
        d = 1.0 + w * u / q
        dd_ds = -w * u / q ** 2 * dq_ds
        dd_dw = u / q - w * u / q ** 2 * dq_dw
        dd_du = w / q - w * u / q ** 2 * dq_du
    else:
        d = 1.0 - q / u
        dd_ds, dd_dw = -dq_ds / u, -dq_dw / u
        dd_du = -dq_du / u + q / u ** 2
    g = x / d ** 2
    return 1.0 - x / d, -1.0 / d - g * dd_du, g * dd_ds, g * (dd_dw - dd_ds)


def collision_freq(h_km, ne_m3):
    """Effective electron collision frequency [1/s].

    Electron-neutral: the exponential profile of Wait & Spies,
    1.816e11 exp(-0.15 h), which carries the D and E region absorption.
    Electron-ion: Schunk & Nagy, at a fixed electron temperature; it only
    matters near an F-region reflection.
    """
    ne_cm3 = np.maximum(ne_m3 * 1e-6, 1e-6)
    nu_ei = ((34.0 + 4.18 * np.log(T_ELECTRON_K ** 3 / ne_cm3)) * ne_cm3
             * T_ELECTRON_K ** -1.5)
    return 1.816e11 * np.exp(-0.15 * h_km) + nu_ei


# --------------------------------------------------------------------------
# geometry (spherical Earth, ECEF in km)
# --------------------------------------------------------------------------
def geo_to_ecef(lat, lon, h=0.0):
    la, lo = np.radians(lat), np.radians(lon)
    return (RE_KM + h) * np.array([np.cos(la) * np.cos(lo),
                                   np.cos(la) * np.sin(lo), np.sin(la)])


def ecef_to_geo(xyz):
    xyz = np.asarray(xyz)
    r = np.linalg.norm(xyz, axis=0)
    return (np.degrees(np.arcsin(xyz[2] / r)),
            np.degrees(np.arctan2(xyz[1], xyz[0])), r - RE_KM)


def launch_vector(lat, lon, az, elev):
    """Unit vector(s) for azimuth (deg E of N) / elevation at a ground point.

    az and elev may be arrays; the result has a trailing axis of 3.
    """
    la, lo = np.radians(lat), np.radians(lon)
    a = np.radians(np.asarray(az, float))
    el = np.radians(np.asarray(elev, float))
    east = np.array([-np.sin(lo), np.cos(lo), 0.0])
    north = np.array([-np.sin(la) * np.cos(lo), -np.sin(la) * np.sin(lo),
                      np.cos(la)])
    up = np.array([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo),
                   np.sin(la)])
    return ((np.cos(el) * np.sin(a))[..., None] * east
            + (np.cos(el) * np.cos(a))[..., None] * north
            + np.sin(el)[..., None] * up)


def destination(lat, lon, az, dist_km):
    """Point dist_km along the great circle leaving (lat, lon) at az."""
    la, lo, a, d = np.radians(lat), np.radians(lon), np.radians(az), dist_km / RE_KM
    la2 = np.arcsin(np.sin(la) * np.cos(d) + np.cos(la) * np.sin(d) * np.cos(a))
    lo2 = lo + np.arctan2(np.sin(a) * np.sin(d) * np.cos(la),
                          np.cos(d) - np.sin(la) * np.sin(la2))
    return np.degrees(la2), (np.degrees(lo2) + 180.0) % 360.0 - 180.0


def bearing(lat1, lon1, lat2, lon2):
    """Initial great-circle bearing from point 1 to point 2, deg E of N."""
    la1, lo1, la2, lo2 = (np.radians(v) for v in (lat1, lon1, lat2, lon2))
    y = np.sin(lo2 - lo1) * np.cos(la2)
    x = (np.cos(la1) * np.sin(la2)
         - np.sin(la1) * np.cos(la2) * np.cos(lo2 - lo1))
    return np.degrees(np.arctan2(y, x)) % 360.0


# --------------------------------------------------------------------------
# ray tracing
# --------------------------------------------------------------------------
def trace_ray(iono, f_mhz, lat, lon, az, elev, max_group_km=8000.0):
    """Trace one ray. Returns a dict with the path and the landing point.

    Hamiltonian form with independent variable tau:
        dr/dtau = p            (p = n * unit ray direction)
        dp/dtau = 1/2 grad(n^2)
    For n^2 = 1 - X the group path is P' = tau and the phase path is
    P = integral n^2 dtau, so tau runs in km of group path. Unlike the
    Snell / Bouguer form this stays regular at the reflection point.
    """
    k = K_PLASMA / f_mhz ** 2                   # n^2 = 1 - k * Ne

    def rhs(tau, y):
        ne, grad = iono.ne_grad(y[None, :3])
        return np.concatenate([y[3:6], -0.5 * k * grad[0], [1.0 - k * ne[0]]])

    def hit_ground(tau, y):
        return np.linalg.norm(y[:3]) - RE_KM
    hit_ground.terminal, hit_ground.direction = True, -1

    def escaped(tau, y):
        return np.linalg.norm(y[:3]) - RE_KM - H_TOP_KM
    escaped.terminal, escaped.direction = True, 1

    y0 = np.concatenate([geo_to_ecef(lat, lon),
                         launch_vector(lat, lon, az, elev), [0.0]])
    sol = solve_ivp(rhs, (0.0, max_group_km), y0, events=(hit_ground, escaped),
                    max_step=2.0, rtol=1e-8, atol=1e-9)

    plat, plon, ph = ecef_to_geo(sol.y[:3])
    cosang = np.clip(sol.y[:3].T @ y0[:3] / (RE_KM + ph) / RE_KM, -1.0, 1.0)
    out = {"lat": plat, "lon": plon, "h": ph,
           "ground_range": RE_KM * np.arccos(cosang),
           "landed": sol.t_events[0].size > 0,
           "group_path": sol.t[-1], "phase_path": sol.y[6, -1],
           "apogee": ph.max()}
    # how far the landing point sits off the launch azimuth (+ = clockwise)
    out["az_dev"] = ((bearing(lat, lon, plat[-1], plon[-1]) - az + 180.0)
                     % 360.0 - 180.0) if out["landed"] else np.nan
    return out


def trace_rays(iono, f_mhz, lat, lon, az, elev, step_km=2.0,
               max_group_km=8000.0, keep_paths=False, mode="none", hops=1):
    """Trace many rays at once from one point (fixed-step RK4).

    f_mhz, az and elev broadcast against each other; every returned array
    has that broadcast shape. Rays that do not come back to the ground have
    landed=False and NaN landing values. With keep_paths, "path_h",
    "path_range", "path_lat" and "path_lon" hold every step as
    [n_steps, ...].

    "absorption_db" is the one-way loss along the ray,
        8.686 * C * integral  Ne nu / (omega^2 + nu^2)  dtau
    (the 1/n of the absorption coefficient cancels against ds = n dtau, so
    deviative absorption near the reflection point is included).

    With hops > 1 a ray that comes down is reflected off the ground like a
    mirror and carries on, up to that many landings (max_group_km is the
    limit on the whole path). The values above describe the first landing;
    "hop_landed", "hop_lat", "hop_lon", "hop_range", "hop_group",
    "hop_phase", "hop_absorption", "hop_apogee", "hop_elev" and "hop_az_dev"
    hold every landing as [hops, ...], with path, phase and absorption
    counted from the transmitter, the apogee of that hop alone, and the
    elevation angle the ray arrived at. hop(result, k) picks one out.

    mode "O" or "X" traces that magneto-ionic mode through iono.field with
    the Hamiltonian H = (p.p - n^2(r, p)) / 2:
        dr/dtau = dH/dp,   dp/dtau = -dH/dr,
        group path rate = p.p + (omega/2) dn^2/domega,  phase rate = p.p
    and absorption uses omega +/- omega_L (quasi-longitudinal form; O takes
    the plus sign and is absorbed less than X).
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    az, elev, f_mhz = np.broadcast_arrays(np.asarray(az, float),
                                          np.asarray(elev, float),
                                          np.asarray(f_mhz, float))
    shape, n = az.shape, az.size
    k = K_PLASMA / f_mhz.ravel() ** 2
    omega = 2e6 * np.pi * f_mhz.ravel()
    absorb = np.zeros(n)
    r0 = geo_to_ecef(lat, lon)
    R = np.tile(r0, (n, 1))
    P = launch_vector(lat, lon, az.ravel(), elev.ravel())
    phase, group, apogee = np.zeros(n), np.zeros(n), np.zeros(n)
    active = np.ones(n, bool)
    path = [R.copy()]
    hop_no = np.zeros(n, int)                   # landings so far
    hop_landed = np.zeros((hops, n), bool)
    hop_r = np.full((hops, n, 3), np.nan)
    rec = {name: np.full((hops, n), np.nan)
           for name in ("group", "phase", "absorb", "apogee", "elev")}

    f_flat = f_mhz.ravel()
    sign = 1.0 if mode == "O" else -1.0

    def deriv_plain(r, p, kk, w, yv, jac):
        ne, grad = iono.ne_grad(r)
        nu = collision_freq(np.linalg.norm(r, axis=1) - RE_KM, ne)
        loss = 8.686e3 * C_ABS * ne * nu / (w * w + nu * nu)    # dB per km
        return (p, -0.5 * kk[:, None] * grad, 1.0 - kk * ne, loss,
                np.ones(len(r)))

    def deriv_field(r, p, kk, w, yv_all, jac_all):
        ne, grad = iono.ne_grad(r)
        p2 = np.einsum("ni,ni->n", p, p)
        dr, dp = p.copy(), np.zeros_like(p)
        group_rate, loss = p2.copy(), np.zeros(len(r))
        m = np.nonzero(ne > 0.0)[0]
        if m.size:
            pm, x, yv, jac = p[m], kk[m] * ne[m], yv_all[m], jac_all[m]
            py = np.einsum("ni,ni->n", pm, yv)
            y2 = np.einsum("ni,ni->n", yv, yv)
            wl = py * py / p2[m]
            n2, n2_x, n2_y2, n2_w = magnetoionic(x, y2, wl, mode)
            dw_dp = 2.0 * (py / p2[m])[:, None] * (yv - (py / p2[m])[:, None] * pm)
            dw_dr = 2.0 * (py / p2[m])[:, None] * np.einsum("nij,nj->ni", jac, pm)
            dy2_dr = 2.0 * np.einsum("nij,nj->ni", jac, yv)
            dr[m] = pm - 0.5 * n2_w[:, None] * dw_dp
            dp[m] = 0.5 * (n2_x[:, None] * kk[m, None] * grad[m]
                           + n2_y2[:, None] * dy2_dr + n2_w[:, None] * dw_dr)
            group_rate[m] = p2[m] - (x * n2_x + y2 * n2_y2 + wl * n2_w)
            nu = collision_freq(np.linalg.norm(r[m], axis=1) - RE_KM, ne[m])
            w_eff = w[m] * (1.0 + sign * np.sqrt(wl))
            loss[m] = 8.686e3 * C_ABS * ne[m] * nu / (w_eff ** 2 + nu * nu)
        return dr, dp, p2, loss, group_rate

    deriv = deriv_plain if mode == "none" else deriv_field
    r_shell, dt = RE_KM + iono.alt[0], step_km

    while active.any():
        rn = np.linalg.norm(R, axis=1)
        below = active & (rn < r_shell)

        # below the ionosphere the ray is a straight line: take long exact
        # steps, stopping at the bottom of the ionosphere or at the ground
        idx = np.nonzero(below)[0]
        if idx.size:
            r, p = R[idx], P[idx]
            b = np.einsum("ni,ni->n", r, p)
            c = rn[idx] ** 2
            to_shell = -b + np.sqrt(b * b + r_shell ** 2 - c) + 1e-6
            disc = b * b - (c - RE_KM ** 2)
            hits = (b < 0.0) & (disc >= 0.0)
            to_ground = np.where(hits, -b - np.sqrt(np.maximum(disc, 0.0)),
                                 np.inf)
            d = np.minimum(FREE_STEP_KM, np.minimum(to_shell, to_ground))
            R[idx] = r + d[:, None] * p
            phase[idx] += d
            group[idx] += d
            down = idx[hits & (d >= to_ground)]         # rays landing now
            if down.size:
                h_no = hop_no[down]
                up = R[down] / RE_KM
                sin_el = -np.einsum("ni,ni->n", P[down], up)
                hop_landed[h_no, down] = True
                hop_r[h_no, down] = R[down]
                rec["group"][h_no, down] = group[down]
                rec["phase"][h_no, down] = phase[down]
                rec["absorb"][h_no, down] = absorb[down]
                rec["apogee"][h_no, down] = apogee[down]
                rec["elev"][h_no, down] = np.degrees(
                    np.arcsin(np.clip(sin_el, -1.0, 1.0)))
                again = h_no + 1 < hops
                on = down[again]                # mirror reflection, next hop
                P[on] = P[on] + 2.0 * sin_el[again, None] * up[again]
                hop_no[on] += 1
                apogee[on] = 0.0
                active[down[~again]] = False

        # inside the ionosphere: one RK4 step
        idx = np.nonzero(active & ~below)[0]
        if idx.size:
            r, p, kk, w = R[idx], P[idx], k[idx], omega[idx]
            yv = jac = None
            if mode != "none":          # the field barely changes in a step
                fh, jac = iono.field.fh_jac(r)
                yv, jac = fh / f_flat[idx, None], jac / f_flat[idx, None, None]
            r1, p1, q1, a1, g1 = deriv(r, p, kk, w, yv, jac)
            r2, p2, q2, a2, g2 = deriv(r + 0.5 * dt * r1, p + 0.5 * dt * p1,
                                       kk, w, yv, jac)
            r3, p3, q3, a3, g3 = deriv(r + 0.5 * dt * r2, p + 0.5 * dt * p2,
                                       kk, w, yv, jac)
            r4, p4, q4, a4, g4 = deriv(r + dt * r3, p + dt * p3, kk, w,
                                       yv, jac)
            r_new = r + dt / 6 * (r1 + 2 * r2 + 2 * r3 + r4)
            p_new = p + dt / 6 * (p1 + 2 * p2 + 2 * p3 + p4)
            h_new = np.linalg.norm(r_new, axis=1) - RE_KM
            R[idx], P[idx] = r_new, p_new
            phase[idx] += dt / 6 * (q1 + 2 * q2 + 2 * q3 + q4)
            absorb[idx] += dt / 6 * (a1 + 2 * a2 + 2 * a3 + a4)
            group[idx] += dt / 6 * (g1 + 2 * g2 + 2 * g3 + g4)
            apogee[idx] = np.maximum(apogee[idx], h_new)
            # a ray still climbing well above the density peak is lost
            cand = np.nonzero((h_new > iono.h_peak_min + ESCAPE_MARGIN_KM)
                              & (np.einsum("ni,ni->n", r_new, p_new) > 0.0))[0]
            if cand.size:
                gone = (h_new[cand] > iono.peak_height(r_new[cand])
                        + ESCAPE_MARGIN_KM)
                active[idx[cand[gone]]] = False

        active &= group < max_group_km
        if keep_paths:
            path.append(R.copy())

    def ground_range(xyz):
        rn = np.linalg.norm(xyz, axis=-1)
        return RE_KM * np.arccos(np.clip(xyz @ r0 / rn / RE_KM, -1.0, 1.0))

    hop_lat, hop_lon, _ = ecef_to_geo(np.moveaxis(hop_r, -1, 0))
    hop_az_dev = ((bearing(lat, lon, hop_lat, hop_lon) - az.ravel() + 180.0)
                  % 360.0 - 180.0)
    landed = hop_landed[0]
    out = {"landed": landed,
           "apogee": np.where(landed, rec["apogee"][0], apogee),
           "absorption_db": np.where(landed, rec["absorb"][0], absorb),
           "lat": hop_lat[0], "lon": hop_lon[0],
           "ground_range": ground_range(hop_r[0]),
           "group_path": rec["group"][0], "phase_path": rec["phase"][0],
           "az_dev": hop_az_dev[0]}
    out = {key: val.reshape(shape) for key, val in out.items()}
    for key, val in (("hop_landed", hop_landed), ("hop_lat", hop_lat),
                     ("hop_lon", hop_lon), ("hop_range", ground_range(hop_r)),
                     ("hop_group", rec["group"]), ("hop_phase", rec["phase"]),
                     ("hop_absorption", rec["absorb"]),
                     ("hop_apogee", rec["apogee"]), ("hop_elev", rec["elev"]),
                     ("hop_az_dev", hop_az_dev)):
        out[key] = val.reshape((hops,) + shape)
    if keep_paths:
        path = np.array(path)
        out["path_h"] = (np.linalg.norm(path, axis=-1)
                         - RE_KM).reshape((-1,) + shape)
        out["path_range"] = ground_range(path).reshape((-1,) + shape)
        path_lat, path_lon, _ = ecef_to_geo(np.moveaxis(path, -1, 0))
        out["path_lat"] = path_lat.reshape((-1,) + shape)
        out["path_lon"] = path_lon.reshape((-1,) + shape)
    return out


def hop(result, k):
    """Landing number k (0 = first) of a trace_rays() result, under the same
    names as the one-hop values."""
    names = {"landed": "hop_landed", "lat": "hop_lat", "lon": "hop_lon",
             "ground_range": "hop_range", "group_path": "hop_group",
             "phase_path": "hop_phase", "absorption_db": "hop_absorption",
             "apogee": "hop_apogee", "az_dev": "hop_az_dev",
             "arrival_elev": "hop_elev"}
    return {name: result[source][k] for name, source in names.items()}


# --------------------------------------------------------------------------
# plotting
# --------------------------------------------------------------------------
def plot(ray, fan, iono, args, title):
    import matplotlib.pyplot as plt
    try:
        import cartopy.crs as ccrs
        import cartopy.feature as cfeature
    except ImportError:
        ccrs = None

    fig = plt.figure(figsize=(13, 5.5))
    ax = fig.add_subplot(1, 2, 1)
    ax.plot(fan["path_range"], fan["path_h"], color="0.75", lw=0.8)
    ax.plot(ray["path_range"], ray["path_h"], color="tab:red", lw=2,
            label=f"{args.elev:g}° elevation")
    ax.set(xlabel="Ground range (km)", ylabel="Height (km)", ylim=(0, 450),
           title=title)
    ax.grid(alpha=0.3)
    ax.legend()

    if ccrs:
        geo = ccrs.PlateCarree()
        am = fig.add_subplot(1, 2, 2, projection=ccrs.Orthographic(
            args.lon, args.lat + 15))
        am.set_global()
        am.add_feature(cfeature.COASTLINE, lw=0.6)
        am.gridlines(alpha=0.3)
    else:                                   # no cartopy: bare lat/lon axes
        geo = None
        am = fig.add_subplot(1, 2, 2)
        am.set(xlabel="Longitude", ylabel="Latitude")
        am.grid(alpha=0.3)
    kw = {"transform": geo} if geo else {}
    if iono.fof2 is not None:
        pc = am.pcolormesh(iono.lon0 + iono.dlons, iono.lats, iono.fof2,
                           cmap="viridis", shading="auto", **kw)
        fig.colorbar(pc, ax=am, shrink=0.8, label="foF2 (MHz)")
    am.plot(ray["path_lon"], ray["path_lat"], color="tab:red", lw=2, **kw)
    am.plot(args.lon, args.lat, "k^", ms=8, label="Transmitter", **kw)
    for k in range(len(ray["hop_landed"])):
        if ray["hop_landed"][k]:
            am.plot(ray["hop_lon"][k], ray["hop_lat"][k], "r*", ms=12,
                    label=f"Landing {k + 1}: {ray['hop_range'][k]:.0f} km",
                    **kw)
    am.legend(loc="lower left")
    fig.tight_layout()
    if args.save:
        fig.savefig(args.save, dpi=130)
    else:
        plt.show()


def describe(ray):
    if not ray["landed"]:
        if not np.isfinite(ray["apogee"]):
            return "no further landing"
        return (f"escaped (penetrated the ionosphere), "
                f"reached {ray['apogee']:.0f} km")
    return (f"ground return at {ray['lat']:.3f}, {ray['lon']:.3f}  "
            f"range {ray['ground_range']:.0f} km  "
            f"apogee {ray['apogee']:.0f} km  "
            f"group path {ray['group_path']:.0f} km  "
            f"absorption {ray['absorption_db']:.1f} dB  "
            f"off-azimuth {ray['az_dev']:+.2f}°")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--lat", type=float, default=TX_LAT)
    ap.add_argument("--lon", type=float, default=TX_LON)
    ap.add_argument("--az", type=float, default=330.0, help="deg E of N")
    ap.add_argument("--elev", type=float, default=10.0, help="deg")
    ap.add_argument("--freq", type=float, default=10.0, help="MHz")
    ap.add_argument("--date", default="2026-10-04", help="YYYY-MM-DD")
    ap.add_argument("--ut", type=float, default=3.0, help="hours UT")
    ap.add_argument("--f107", type=float, default=150.0, help="solar flux")
    ap.add_argument("--mode", choices=MODES, default="O",
                    help="magneto-ionic mode: O ordinary, X extraordinary, "
                         "none = no magnetic field")
    ap.add_argument("--hops", type=int, default=1,
                    help="landings to follow each ray through; rays bounce "
                         "off the ground between them")
    ap.add_argument("--stratified", action="store_true",
                    help="use the transmitter's profile everywhere (step 1)")
    ap.add_argument("--save", help="write the plot to this file")
    args = ap.parse_args()

    y, m, d = (int(v) for v in args.date.split("-"))
    iono3d = Ionosphere.from_iri(args.lat, args.lon, y, m, d, args.ut,
                                 args.f107, *Ionosphere.grid_for(args.hops))
    flat = iono3d.stratified(args.lat, args.lon)
    i = np.abs(iono3d.lats - args.lat).argmin()
    j = np.abs(iono3d.dlons).argmin()
    fof2 = iono3d.fof2[i, j]
    hmf2 = iono3d.alt[iono3d.ne[i, j].argmax()]
    print(f"IRI {args.date} {args.ut:g} UT  F10.7={args.f107:g}  at the "
          f"transmitter: foF2 {fof2:.2f} MHz  hmF2 {hmf2:.0f} km   "
          f"(grid foF2 {iono3d.fof2.min():.1f}-{iono3d.fof2.max():.1f} MHz)")

    shot = (args.freq, args.lat, args.lon, args.az, args.elev)
    many = dict(mode=args.mode, hops=args.hops,
                max_group_km=8000.0 * args.hops)
    ray3d = trace_rays(iono3d, *shot, keep_paths=True, **many)
    ray1d = trace_rays(flat, *shot, keep_paths=True, **many)
    print(f"mode {args.mode}")
    for k in range(args.hops):
        tag = f" hop {k + 1}" if args.hops > 1 else ""
        print(f"3-D ionosphere{tag}:", describe(hop(ray3d, k)))
        print(f"stratified    {tag}:", describe(hop(ray1d, k)))
    for other in MODES:
        if other != args.mode:
            print(f"mode {other:4} (3-D):", describe(
                trace_rays(iono3d, *shot, mode=other)))

    iono, ray = (flat, ray1d) if args.stratified else (iono3d, ray3d)
    iono.fof2 = iono3d.fof2
    fan = trace_rays(iono, args.freq, args.lat, args.lon, args.az,
                     np.arange(2.0, 61.0, 2.0), keep_paths=True, **many)
    plot(ray, fan, iono, args,
         f"{args.freq:g} MHz  az {args.az:g}°  {args.ut:g} UT  "
         f"mode {args.mode}  "
         + ("stratified" if args.stratified else "3-D ionosphere"))


if __name__ == "__main__":
    main()
