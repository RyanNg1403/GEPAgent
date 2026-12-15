"""Live local dashboard for GEPAgent runs, read from the cloud sandbox (or a local runs folder).

    uv run python scripts/dashboard.py --sandbox shell/gepagent-multi --benchmark tutorbench \\
        --runs agentic,agentic-round-robin,original
    uv run python scripts/dashboard.py --local --benchmark hover

Every few seconds it pipes a small collector script into ``sbx --cloud exec <sandbox> python3 -``,
which reads each run's ``state.json``, ``spend.jsonl``, ``mutations.jsonl`` and mutation traces and
prints one JSON summary. The page polls ``/api/status`` and redraws.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

REMOTE_ROOT = "/home/agent/work/GEPAgent"
REMOTE_LOGS = "/home/agent/work"

HERE = pathlib.Path(__file__).resolve().parent
COLLECTOR = (HERE / "dashboard_collector.py").read_text()
HTML_PAGE = (HERE / "dashboard.html").read_text()


class Poller:
    def __init__(self, command: list[str], args: list[str], interval: float) -> None:
        self.command = command
        self.args = args
        self.interval = interval
        self._lock = threading.Lock()
        self._latest: dict[str, Any] | None = None
        self._error: str | None = None

    def poll_once(self) -> dict[str, Any]:
        try:
            proc = subprocess.run(
                [*self.command, *self.args],
                input=COLLECTOR,
                capture_output=True,
                text=True,
                timeout=40,
                check=False,
            )
            if proc.returncode != 0:
                raise RuntimeError((proc.stderr or proc.stdout or f"exit {proc.returncode}")[-500:])
            data: dict[str, Any] = json.loads(proc.stdout)
        except Exception as exc:
            with self._lock:
                self._error = str(exc).strip()
                return {"error": self._error, "last_good": self._latest}
        with self._lock:
            self._latest, self._error = data, None
            return data

    def cached(self) -> dict[str, Any]:
        with self._lock:
            if self._latest is not None and self._error is None:
                return self._latest
            if self._error is not None:
                return {"error": self._error, "last_good": self._latest}
        return self.poll_once()

    def start(self) -> None:
        def loop() -> None:
            while True:
                time.sleep(self.interval)
                self.poll_once()

        threading.Thread(target=loop, daemon=True).start()


def make_handler(poller: Poller) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send(self, body: bytes, content_type: str) -> None:
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", content_type)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path == "/" or self.path.startswith("/?"):
                self._send(HTML_PAGE.encode(), "text/html; charset=utf-8")
            elif self.path.startswith("/api/status"):
                data = poller.poll_once() if "force=1" in self.path else poller.cached()
                self._send(json.dumps(data).encode(), "application/json; charset=utf-8")
            else:
                self.send_error(HTTPStatus.NOT_FOUND)

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description="Live dashboard for GEPAgent runs.")
    parser.add_argument("--sandbox", default="shell/gepagent-multi", help="sbx cloud sandbox name")
    parser.add_argument("--benchmark", default="hover", choices=["hover", "tutorbench", "ifbench"])
    parser.add_argument(
        "--local", action="store_true", help="read runs/<benchmark> in this checkout"
    )
    parser.add_argument("--runs", default="agentic,original", help="comma-separated run names")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--interval", type=float, default=15.0, help="poll interval in seconds")
    args = parser.parse_args()

    if args.local:
        root = pathlib.Path(__file__).resolve().parents[1]
        command = ["python3", "-"]
        collector_args = [
            str(root / "runs" / args.benchmark),
            "",
            args.runs,
            args.benchmark,
            str(root / "results" / args.benchmark),
        ]
        source = collector_args[0]
    else:
        command = ["sbx", "--cloud", "--no-input", "exec", args.sandbox, "--", "python3", "-"]
        collector_args = [
            f"{REMOTE_ROOT}/runs/{args.benchmark}",
            REMOTE_LOGS,
            args.runs,
            args.benchmark,
            f"{REMOTE_ROOT}/results/{args.benchmark}",
        ]
        source = f"sandbox {args.sandbox} ({args.benchmark})"

    poller = Poller(command, collector_args, args.interval)
    poller.poll_once()
    poller.start()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(poller))
    print(f"{args.benchmark} dashboard at http://127.0.0.1:{args.port} ({source})", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
