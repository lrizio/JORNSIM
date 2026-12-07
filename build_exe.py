#!/usr/bin/env python3
"""Builds build/JORNSIM.exe: the launcher, server and simulation in one file.

The .exe needs no Python installation. It bundles the browser front end
(static/), the ITU noise data and coastlines (data/), the icon and PyIRI's
coefficient files. PyInstaller's working files go to the temp folder.

Usage (from this project's root):
    python build_exe.py

Requires: pip install pyinstaller (build-time only).
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.join(tempfile.gettempdir(), "jornsim_pyinstaller")


def main():
    data = [("static", "static"), ("data", "data"), ("icon.ico", ".")]
    cmd = [sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean",
           "--onefile", "--windowed", "--name", "JORNSIM",
           "--icon", os.path.join(ROOT, "icon.ico"),
           "--distpath", os.path.join(ROOT, "build"),
           "--workpath", WORK, "--specpath", WORK,
           "--paths", ROOT,
           "--collect-all", "PyIRI",
           "--copy-metadata", "fortranformat",  # it reads its own version
           "--collect-submodules", "uvicorn",
           "--collect-submodules", "websockets",
           # the app draws no maps (matplotlib stays: PyIRI imports it)
           "--exclude-module", "cartopy",
           "--exclude-module", "PySide6", "--exclude-module", "PyQt5",
           "--exclude-module", "IPython", "--exclude-module", "pytest"]
    for src, dest in data:
        cmd += ["--add-data", os.path.join(ROOT, src) + os.pathsep + dest]
    cmd.append(os.path.join(ROOT, "jornsim_app.pyw"))
    subprocess.run(cmd, cwd=ROOT, check=True)
    exe = os.path.join(ROOT, "build", "JORNSIM.exe")
    print(f"wrote {exe}  ({os.path.getsize(exe) / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
