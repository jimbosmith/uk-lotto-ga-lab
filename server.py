"""Local HTTP server for the UK Lotto GA Lab with live draw refresh on /api/draws."""

import json
import sys
from datetime import datetime, timezone
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from fetch_draws import DEFAULT_CSV, fetch_latest_draws

ROOT = Path(__file__).parent


class LottoHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(ROOT), **kwargs)

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path == "/api/draws":
            self._handle_api_draws()
            return
        super().do_GET()

    def _handle_api_draws(self):
        try:
            draws = fetch_latest_draws(limit=184, save_path=DEFAULT_CSV)
            payload = {
                "source": "live",
                "fetched_at": datetime.now(timezone.utc).isoformat(),
                "count": len(draws),
                "draws": draws,
            }
            body = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except Exception as exc:
            body = json.dumps({"error": str(exc)}).encode("utf-8")
            self.send_response(502)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()


def main():
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8877
    server = ThreadingHTTPServer(("127.0.0.1", port), LottoHandler)
    print(f"Serving UK Lotto GA Lab on http://127.0.0.1:{port} (live /api/draws enabled)", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
