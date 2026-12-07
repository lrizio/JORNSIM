"""External radio noise from ITU-R P.372: atmospheric, man-made, galactic.

The atmospheric (lightning) part is a Python port of AtmosphericNoise() and
GetFamParameters() in the ITU-R Study Group 3 reference code
(github.com/ITU-R-Study-Group-3/ITU-R-HF, P372/Src/P372/Noise.c). It reads
the same coefficient files, data/p372/COEFFmmW.txt, one per month:
  fakp, fakabp  Fourier maps of Fam at 1 MHz for six 4-hour local time blocks
  fam           frequency dependence of Fam
  dud           decile deviations (not used here)

Everything is the median noise figure Fa in dB above k T0 B.
"""

import re
from functools import lru_cache
from pathlib import Path

import numpy as np

DATA = Path(__file__).parent / "data" / "p372"

# man-made noise, Fa = c - d log10(f MHz)
MAN_MADE = {"city": (76.8, 27.7), "residential": (72.5, 27.7),
            "rural": (67.2, 27.7), "quiet": (53.6, 28.6)}


@lru_cache(maxsize=12)
def coefficients(month):
    """The noise arrays of one month's coefficient file."""
    text = (DATA / f"COEFF{month:02d}W.txt").read_text()
    out = {}
    for name, shape in (("fakp", (6, 16, 29)), ("fakabp", (6, 2)),
                        ("dud", (5, 12, 5)), ("fam", (12, 14))):
        block = re.search(rf"^{name}\([\d,]+\)\n(.*?)(?=^[a-z]|\Z)", text,
                          re.M | re.S).group(1)
        out[name] = np.array(block.split(), float).reshape(shape)
    return out


def _fam_block(c, tmblk, f_mhz, lat, lon):
    """Median atmospheric Fa for one 4-hour time block (GetFamParameters)."""
    lat_r, lon_r = np.radians(lat), np.radians(lon % 360.0)

    # Fam at 1 MHz: Fourier series in longitude, then in latitude
    q = lon_r / 2.0
    k = np.arange(1, 16)
    zz = np.sin(k * q) @ c["fakp"][tmblk, :15, :] + c["fakp"][tmblk, 15, :]
    q = lat_r + np.pi / 2.0
    fam_1mhz = (np.sin(np.arange(1, 30) * q) @ zz
                + c["fakabp"][tmblk, 0] + c["fakabp"][tmblk, 1] * q)

    # frequency dependence (Lucas & Harper, NBS Tech Note 318)
    fam = c["fam"][tmblk + 6 if lat < 0 else tmblk]

    def poly(u, coef):
        val = u * coef[0] + coef[1]
        for a in coef[2:7]:
            val = u * val + a
        return val

    pz0, px0 = poly(-0.75, fam[:7]), poly(-0.75, fam[7:])
    cz = fam_1mhz * (2.0 - pz0) - px0
    u = (8.0 * 2.0 ** np.log10(f_mhz) - 11.0) / 4.0
    return cz * poly(u, fam[:7]) + poly(u, fam[7:])


def atmospheric(f_mhz, lat, lon, month, ut_hours):
    """Median atmospheric noise figure Fa [dB] at a receiver.

    Interpolates in power between the 4-hour block containing the local
    mean time and the next one.
    """
    f_mhz = np.asarray(f_mhz, float)
    c = coefficients(month)
    local = (ut_hours + lon / 15.0) % 24.0
    now = int(local // 4) % 6
    slope = (local % 4.0) / 4.0
    a = 10.0 ** (_fam_block(c, now, f_mhz, lat, lon) / 10.0)
    b = 10.0 ** (_fam_block(c, (now + 1) % 6, f_mhz, lat, lon) / 10.0)
    return 10.0 * np.log10(a + (b - a) * slope)


def man_made(f_mhz, category):
    c, d = MAN_MADE[category]
    return c - d * np.log10(f_mhz)


def galactic(f_mhz):
    return 52.0 - 23.0 * np.log10(f_mhz)


def noise_figure(f_mhz, category, lat, lon, month, ut_hours):
    """Total median Fa [dB] and its parts, as a dict of arrays.

    The three sources are added as powers.
    """
    f_mhz = np.asarray(f_mhz, float)
    parts = {"atmospheric": atmospheric(f_mhz, lat, lon, month, ut_hours),
             "man_made": man_made(f_mhz, category),
             "galactic": galactic(f_mhz)}
    parts["total"] = 10.0 * np.log10(sum(10.0 ** (v / 10.0)
                                         for v in parts.values()))
    return parts


if __name__ == "__main__":
    import argparse
    from jorn_raytrace import TX_LAT, TX_LON

    ap = argparse.ArgumentParser(description="P.372 noise at one place")
    ap.add_argument("--lat", type=float, default=TX_LAT)
    ap.add_argument("--lon", type=float, default=TX_LON)
    ap.add_argument("--month", type=int, default=10)
    ap.add_argument("--noise", choices=sorted(MAN_MADE), default="quiet")
    args = ap.parse_args()
    freqs = np.array([5.0, 7.5, 10.0, 15.0, 20.0, 30.0])
    print(f"Median Fa (dB above kT0B) at {args.lat:.2f}, {args.lon:.2f}, "
          f"month {args.month}, {args.noise} man-made noise")
    print("  UT   " + "".join(f"{f:>18g} MHz" for f in freqs))
    print("       " + "   atm  man  gal  tot" * freqs.size)
    for ut in range(0, 24, 3):
        n = noise_figure(freqs, args.noise, args.lat, args.lon, args.month, ut)
        print(f"  {ut:02d}   " + "".join(
            f"  {a:5.1f}{m:5.1f}{g:5.1f}{t:5.1f}" for a, m, g, t in zip(
                n["atmospheric"], n["man_made"], n["galactic"], n["total"])))
