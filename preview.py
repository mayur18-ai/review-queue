"""Serve just the offline dashboard files over loopback."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from shutil import copyfileobj
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parent
PUBLIC = {"/index.html", "/comparison.html", "/example.html", "/results/validation.json",
          "/tour.html", "/inter.woff2"}


class Dashboard(BaseHTTPRequestHandler):
    def do_HEAD(self):
        self.respond(False)

    def do_GET(self):
        self.respond(True)

    def respond(self, body):
        route = urlsplit(self.path).path
        if route == "/":
            route = "/index.html"
        if route not in PUBLIC:
            self.send_error(404)
            return
        asset = ROOT / route[1:] if route != "/tour.html" else ROOT / "dist/tour.html"
        if not asset.is_file():
            self.send_error(404)
            return
        self.send_response(200)
        mime = {".json": "application/json; charset=utf-8", ".woff2": "font/woff2"}
        self.send_header("Content-Type", mime.get(asset.suffix, "text/html; charset=utf-8"))
        self.send_header("Content-Length", str(asset.stat().st_size))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        if body:
            with asset.open("rb") as stream:
                copyfileobj(stream, self.wfile)


if __name__ == "__main__":
    with ThreadingHTTPServer(("127.0.0.1", 8766), Dashboard) as server:
        print("Review Queue is at http://127.0.0.1:8766/", flush=True)
        server.serve_forever()
