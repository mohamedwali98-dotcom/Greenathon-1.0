"""
Local dev server for La Marsa Plage 3D (Google Maps Platform Photorealistic 3D Maps).
- Serves static HTML/JS/CSS and .glb 3D models with proper MIME types and CORS headers.
- Reads optional GOOGLE_MAPS_API_KEY from .env (never hardcoded in frontend files).

Run:
  python serve.py
Then open http://localhost:8080
"""

import http.server
import json
import mimetypes
import os
import socketserver

ROOT = os.path.dirname(os.path.abspath(__file__))
PORT = int(os.environ.get("PORT", "8080"))

mimetypes.add_type("model/gltf-binary", ".glb")
mimetypes.add_type("model/gltf+json", ".gltf")


def load_env_key():
    key = os.environ.get("GOOGLE_MAPS_API_KEY", "").strip()
    if key:
        return key
    env_path = os.path.join(ROOT, ".env")
    if os.path.isfile(env_path):
        with open(env_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                if k.strip() == "GOOGLE_MAPS_API_KEY":
                    return v.strip().strip('"').strip("'")
    return ""


class CORSRequestHandler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=ROOT, **kwargs)

    def end_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def do_GET(self):
        if self.path == "/api/config":
            payload = json.dumps({"apiKey": load_env_key()}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        super().do_GET()


if __name__ == "__main__":
    with socketserver.TCPServer(("127.0.0.1", PORT), CORSRequestHandler) as httpd:
        print(f"Serving La Marsa Plage 3D at http://127.0.0.1:{PORT}")
        print("Press Ctrl+C to stop.")
        httpd.serve_forever()
