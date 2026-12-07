"""JORNSIM launcher: starts the server, opens the UI in the browser and shows
a small control window. Closing the window stops the server.

If JORNSIM is already running, this just opens the browser again.
"""

import os
import socket
import sys
import tempfile
import threading
import traceback
import tkinter as tk
import webbrowser
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.chdir(HERE)
sys.path.insert(0, str(HERE))
if sys.stdout is None:                      # pythonw has no console
    sys.stdout = sys.stderr = open(os.devnull, "w")

PORT = 8040                                 # must match server.PORT
URL = f"http://127.0.0.1:{PORT}"
ERROR_LOG = Path(tempfile.gettempdir()) / "jornsim_error.txt"
BG, FG, DIM, ACCENT = "#070b12", "#d6e2f0", "#8296ad", "#ffb347"


def listening():
    with socket.socket() as s:
        s.settimeout(0.3)
        return s.connect_ex(("127.0.0.1", PORT)) == 0


def main():
    if listening():
        webbrowser.open(URL)
        return

    root = tk.Tk()
    root.title("JORNSIM")
    root.configure(bg=BG)
    root.resizable(False, False)
    root.iconbitmap(HERE / "icon.ico")
    title = tk.Label(root, text="JORNSIM", bg=BG, fg=FG,
                     font=("Segoe UI", 16, "bold"))
    title.pack(padx=28, pady=(16, 0))
    status = tk.Label(root, text="Starting the simulator…", bg=BG, fg=DIM,
                      font=("Segoe UI", 10))
    status.pack(padx=28, pady=(2, 12))
    buttons = tk.Frame(root, bg=BG)
    buttons.pack(padx=28, pady=(0, 18))
    style = {"bg": "#17304d", "fg": FG, "activebackground": "#1e3e63",
             "activeforeground": FG, "relief": "flat", "width": 16,
             "font": ("Segoe UI", 10), "cursor": "hand2"}
    open_btn = tk.Button(buttons, text="Open in browser", state="disabled",
                         command=lambda: webbrowser.open(URL), **style)
    open_btn.pack(side="left", padx=(0, 8))
    tk.Button(buttons, text="Quit", command=root.destroy,
              **style).pack(side="left")
    root.update()

    failed = []

    def serve():
        try:
            import uvicorn
            import server
            assert server.PORT == PORT
            root.after(0, lambda: title.config(
                text=f"JORNSIM  v{server.VERSION}"))
            uvicorn.Server(uvicorn.Config(server.app, host="127.0.0.1",
                                          port=PORT, log_config=None)).run()
        except Exception as exc:            # shown in the window
            ERROR_LOG.write_text(traceback.format_exc())
            failed.append(f"{type(exc).__name__}: {exc}\n"
                          f"Details in {ERROR_LOG}")

    threading.Thread(target=serve, daemon=True).start()

    def wait_for_server():
        if failed:
            status.config(text="Could not start:\n" + failed[0], fg="#ff7a66",
                          wraplength=320)
        elif listening():
            status.config(text=f"Running at {URL}\nClose this window to stop.",
                          fg=ACCENT)
            open_btn.config(state="normal")
            webbrowser.open(URL)
        else:
            root.after(300, wait_for_server)

    root.after(300, wait_for_server)
    root.mainloop()


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()    # worker start-up in the built .exe
    main()
