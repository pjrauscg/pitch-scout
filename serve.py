"""Open the interactive scouting tool (app/index.html) in your browser.

Browsers block a page opened straight from disk from loading model_bundle.json, so this starts a
small local web server on your computer and opens the page. Stop it with Ctrl+C.

    python serve.py            # http://localhost:8000
    python serve.py --port 8050
"""
import argparse, functools, http.server, socketserver, threading, webbrowser
from pathlib import Path

APP = Path(__file__).resolve().parent / "app"

ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, default=8000)
ap.add_argument("--no-browser", action="store_true")
a = ap.parse_args()

class Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass

Handler = functools.partial(Quiet, directory=str(APP))
socketserver.TCPServer.allow_reuse_address = True
with socketserver.TCPServer(("127.0.0.1", a.port), Handler) as httpd:
    url = f"http://localhost:{a.port}/index.html"
    print(f"Scouting tool running at {url}  (Ctrl+C to stop)")
    print("Pitchers you add in the page are saved in this browser.")
    if not a.no_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
