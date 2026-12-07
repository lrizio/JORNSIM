# JORNSIM

A physics-based HF over-the-horizon radar simulator. It shows how a skywave radar of the kind used in Australia's Jindalee Operational Radar Network (JORN) sees the world: HF rays leave the transmitter, are bent back down by the ionosphere, and light up an area far beyond the horizon.

![JORNSIM screen](docs/guide/ui_link.png)

> **What this is and is not.** This is an unofficial hobby project, not affiliated with or endorsed by the Australian Department of Defence or any JORN contractor. It uses public models and data only. The physics is real, but the radar is not JORN's: the transmitter position is approximate, and the boresight, power, antenna gains and integration time are nominal placeholders. The ionosphere is the IRI monthly-average model, not today's measured ionosphere.

## Features

- 3-D ray tracing through an IRI ionosphere (PyIRI), with the Earth's magnetic field (O and X modes)
- Azimuth scan showing the footprint and skip zone, with one or two hops
- Link budget with absorption, ITU-R P.372 noise, sea clutter and best frequency by range
- Browser front end with a 3-D globe, plus command-line plotting tools

## Download

Windows users can get `JORNSIM.exe` (no Python needed) and the user guide from the [latest release](https://github.com/lrizio/JORNSIM/releases/latest).

## Run from source

```
pip install -r requirements.txt
python server.py
```

Then open http://127.0.0.1:8040. The 3-D drawing library (Three.js) is loaded from a public CDN, so the browser needs an internet connection.

## Command-line tools

```
python jorn_raytrace.py --freq 10 --elev 10 --az 330 --mode X
python jorn_scan.py --freq 15
python jorn_sweep.py --az 330 --range 1500 --mode both
python jorn_link.py --az 330 --range 1500
```

## Data

- Noise coefficients: ITU-R Study Group 3 reference software (see [data/p372/README.txt](data/p372/README.txt))
- Coastlines: Natural Earth 1:110m

## Licence

MIT, for the project's own code. Third-party data keeps its own terms.
