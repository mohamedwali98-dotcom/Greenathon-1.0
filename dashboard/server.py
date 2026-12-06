"""Static files + live inference API for the jury dashboard. Run: python dashboard/server.py"""
import base64
import json
import os
import sys
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "sim"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import cv2
import numpy as np

from dashboard import infer as inf

WEB = Path(__file__).resolve().parent / "web"
MAX_BODY = 15 * 1024 * 1024
MIME = {".html": "text/html; charset=utf-8", ".js": "text/javascript", ".css": "text/css",
        ".json": "application/json", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png",
        ".svg": "image/svg+xml", ".woff2": "font/woff2", ".ico": "image/x-icon"}


class _Server(ThreadingHTTPServer):
    allow_reuse_address = False  # on Windows SO_REUSEADDR lets a second instance bind the same port


def make_server(port: int, infer: inf.Infer) -> ThreadingHTTPServer:
    names = inf.test_images()
    nameset = set(names)

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body, ctype="application/json"):
            if not isinstance(body, bytes):
                body = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = self.path.split("?")[0]
            if path == "/api/health":
                return self._send(200, {"ready": infer.ready.is_set() and not infer.error,
                                      "models": infer.models, **({"error": infer.error} if infer.error else {})})
            if path == "/api/images":
                return self._send(200, [{"name": n, "url": "/img/" + n} for n in names])
            if path.startswith("/img/"):
                from urllib.parse import unquote
                n = unquote(path[5:])
                if n not in nameset:
                    return self._send(404, {"error": "not found"})
                return self._send(200, (inf.TEST_DIR / n).read_bytes(), "image/jpeg")
            rel = "index.html" if path == "/" else path.lstrip("/")
            f = (WEB / rel).resolve()
            if WEB.resolve() not in f.parents or not f.is_file():
                return self._send(404, {"error": "not found"})
            self._send(200, f.read_bytes(), MIME.get(f.suffix.lower(), "application/octet-stream"))

        def do_POST(self):
            if self.path.split("?")[0] != "/api/infer":
                return self._send(404, {"error": "not found"})
            try:
                n = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                n = -1
            if n < 0:
                return self._send(400, {"error": "bad content-length"})
            if n > MAX_BODY:
                return self._send(413, {"error": "body too large"})
            try:
                req = json.loads(self.rfile.read(n) or b"{}")
            except ValueError:
                return self._send(400, {"error": "bad json"})
            if not isinstance(req, dict):
                return self._send(400, {"error": "body must be an object"})
            model = req.get("model")
            if not isinstance(model, str) or model not in infer.paths:
                return self._send(400, {"error": "unknown model"})
            name = req.get("image")
            if name is not None:
                if not isinstance(name, str) or name not in nameset:
                    return self._send(400, {"error": "unknown image"})
                img = cv2.imread(str(inf.TEST_DIR / name))
            else:
                try:
                    raw = base64.b64decode(str(req["upload"]).split(",", 1)[-1], validate=True)
                    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
                except Exception:
                    img = None
            if img is None:
                return self._send(400, {"error": "undecodable image"})
            if infer.ready.is_set() and infer.error:
                return self._send(503, {"error": infer.error})
            try:
                res = infer.run(img, model)
            except Exception as e:
                traceback.print_exc()
                if infer.error:
                    return self._send(503, {"error": infer.error})
                return self._send(500, {"error": f"{type(e).__name__}: {e}"})
            if name is not None:
                res["gt"] = inf.gt_for(name)
            self._send(200, res)

    srv = _Server(("127.0.0.1", port), H)
    threading.Thread(target=infer.load, daemon=True).start()
    return srv


if __name__ == "__main__":
    port = int(os.environ.get("DASH_PORT", 8642))
    try:
        srv = make_server(port, inf.Infer())
    except OSError:
        print(f"port {port} is in use; set DASH_PORT to another port", file=sys.stderr)
        sys.exit(1)
    print(f"http://127.0.0.1:{port}", flush=True)
    srv.serve_forever()
