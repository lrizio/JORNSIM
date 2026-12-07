#!/usr/bin/env python3
"""Refreshes the pictures in docs/guide/ used by build_user_guide.py.

  * the command-line figures, by running each script with --save
  * the web UI, by driving a headless Chrome/Edge over the DevTools protocol
    (the server is started for the duration if it is not already running)

Usage (from the project root):
    python scripts/guide_screens.py
"""
from __future__ import annotations

import base64
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request

from websockets.sync.client import connect

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "docs", "guide")
PORT, DEBUG_PORT = 8040, 9333
BROWSERS = [r"C:\Program Files\Google\Chrome\Application\chrome.exe",
            r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"]

CLI = [("cli_ray.png", ["jorn_raytrace.py", "--freq", "14", "--elev", "20", "--ut", "8"]),
       ("cli_scan.png", ["jorn_scan.py", "--freq", "15"]),
       ("cli_sweep.png", ["jorn_sweep.py", "--fmax", "45", "--mode", "both"]),
       ("cli_link.png", ["jorn_link.py"]),
       ("cli_link_ship.png", ["jorn_link.py", "--rcs", "1000", "--speed", "8", "--cit", "30"]),
       ("cli_link_hops.png", ["jorn_link.py", "--hops", "2"])]


def listening(port):
    with socket.socket() as s:
        s.settimeout(0.3)
        return s.connect_ex(("127.0.0.1", port)) == 0


def wait_for(port, seconds=40):
    for _ in range(seconds * 4):
        if listening(port):
            return
        time.sleep(0.25)
    raise SystemExit(f"nothing listening on port {port}")


class Page:
    """Minimal DevTools client for one tab."""

    def __init__(self):
        tabs = json.load(urllib.request.urlopen(f"http://127.0.0.1:{DEBUG_PORT}/json"))
        tab = next(t for t in tabs if t["type"] == "page")
        self.ws = connect(tab["webSocketDebuggerUrl"], max_size=None)
        self.n = 0

    def call(self, method, **params):
        self.n += 1
        self.ws.send(json.dumps({"id": self.n, "method": method, "params": params}))
        while True:
            msg = json.loads(self.ws.recv())
            if msg.get("id") == self.n:
                return msg.get("result", {})

    def js(self, expr):
        return self.call("Runtime.evaluate", expression=expr, returnByValue=True)["result"].get("value")

    def wait_js(self, expr, seconds=400):
        for _ in range(seconds * 2):
            if self.js(expr):
                return
            time.sleep(0.5)
        raise SystemExit(f"timed out waiting for: {expr}")

    def shot(self, name):
        data = self.call("Page.captureScreenshot", format="png")["data"]
        with open(os.path.join(OUT, name), "wb") as fh:
            fh.write(base64.b64decode(data))
        print("wrote", name)


def ui_shots():
    server = None
    if not listening(PORT):
        server = subprocess.Popen([sys.executable, "server.py"], cwd=ROOT)
        wait_for(PORT)
    exe = next(b for b in BROWSERS if os.path.exists(b))
    browser = subprocess.Popen([exe, "--headless=new", f"--remote-debugging-port={DEBUG_PORT}",
                                "--window-size=1500,920", "--use-angle=d3d11", "--ignore-gpu-blocklist", "--enable-gpu",
                                f"--user-data-dir={tempfile.mkdtemp()}", "about:blank"])
    try:
        wait_for(DEBUG_PORT)
        time.sleep(1.0)
        page = Page()
        page.call("Page.navigate", url=f"http://127.0.0.1:{PORT}")
        done = "document.getElementById('status').innerText.startsWith('Scan complete')"
        page.wait_js(done)
        time.sleep(1.0)
        page.shot("ui_main.png")

        page.js("document.getElementById('runlink').click()")
        page.wait_js("document.getElementById('linknote').innerText.includes('MUF')")
        page.shot("ui_link.png")

        page.js("const u=document.getElementById('ut'); u.value=8; u.dispatchEvent(new Event('input'));"
                "const c=document.getElementById('colour'); c.value='snr'; c.dispatchEvent(new Event('change'));")
        time.sleep(2.0)
        page.wait_js(done)
        time.sleep(1.0)
        page.shot("ui_dusk_snr.png")

        def choose(settings):
            page.js("".join(
                f"{{const e=document.getElementById('{k}'); e.value='{v}';"
                f" e.dispatchEvent(new Event('{'input' if k == 'ut' else 'change'}'));}}"
                for k, v in settings.items()))
            time.sleep(2.0)
            page.wait_js(done)
            time.sleep(1.0)

        choose({"ut": 3, "target": "ship"})
        page.js("document.getElementById('runlink').click()")
        page.wait_js("document.getElementById('linknote').innerText.includes('ship')")
        page.shot("ui_ship.png")

        choose({"target": "airliner", "hops": 2, "colour": "apogee"})
        page.js("document.getElementById('runlink').click()")
        page.wait_js("document.getElementById('linknote').innerText.includes('2 hops')")
        page.shot("ui_hops.png")
    finally:
        browser.terminate()
        if server:
            server.terminate()


def main():
    os.makedirs(OUT, exist_ok=True)
    for name, cmd in CLI:
        subprocess.run([sys.executable, *cmd, "--save", os.path.join(OUT, name)], cwd=ROOT, check=True,
                       stdout=subprocess.DEVNULL)
        print("wrote", name)
    ui_shots()


if __name__ == "__main__":
    main()
