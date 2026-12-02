"""Small real HTTP application; faults are in Kubernetes manifests, not canned agent replies."""

import json
from http.server import BaseHTTPRequestHandler, HTTPServer


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        status = 200 if self.path in {"/ready", "/healthz", "/"} else 404
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps({"path": self.path, "status": status}).encode())


print("Application version: demo-v1; port: 8080; readiness endpoint: /ready", flush=True)
HTTPServer(("0.0.0.0", 8080), Handler).serve_forever()
