"""localbench web server and dashboard."""
from __future__ import annotations

import json
import re
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from localbench import __version__
from localbench.report import summarize
from localbench.storage import Store

STATIC_DIR = Path(__file__).parent / "static"

_RUN_DETAIL_RE = re.compile(r"^/api/runs/(\d+)$")


def make_handler(db_path: str) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            pass

        def _send_json(self, status: int, obj: dict | list) -> None:
            body = json.dumps(obj).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_html(self, status: int, text: str) -> None:
            body = text.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            parsed = urlsplit(self.path)
            path = parsed.path
            qs = parse_qs(parsed.query)

            with Store(db_path) as store:
                if path == "/":
                    html_path = STATIC_DIR / "index.html"
                    self._send_html(200, html_path.read_text(encoding="utf-8"))
                elif path == "/api/health":
                    self._send_json(200, {"status": "ok", "version": __version__})
                elif path == "/api/runs":
                    limit_str = qs.get("limit", ["20"])[0]
                    try:
                        limit = int(limit_str)
                        if limit < 1 or limit > 1000:
                            raise ValueError
                    except ValueError:
                        self._send_json(400, {"error": "invalid limit"})
                        return
                    runs = store.list_runs(limit=limit)
                    self._send_json(200, [asdict(r) for r in runs])
                else:
                    m = _RUN_DETAIL_RE.match(path)
                    if m:
                        run_id = int(m.group(1))
                        run = store.get_run(run_id)
                        if run is None:
                            self._send_json(404, {"error": "run not found"})
                            return
                        results = store.get_results(run_id)
                        summary = summarize(results)
                        results_out = []
                        for r in results:
                            rd = asdict(r)
                            del rd["code"]
                            del rd["output"]
                            results_out.append(rd)
                        self._send_json(200, {
                            "run": asdict(run),
                            "summary": [asdict(s) for s in summary],
                            "results": results_out,
                        })
                    else:
                        self._send_json(404, {"error": "not found"})

    return Handler


def create_server(db_path: str, host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), make_handler(db_path))


def serve(db_path: str, host: str = "127.0.0.1", port: int = 8765) -> None:
    server = create_server(db_path, host, port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.shutdown()
        server.server_close()
