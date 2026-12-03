"""HTTP + SSE backend for the DonkeyCar realtime training dashboard."""

from __future__ import annotations

import argparse
import glob
import json
import os
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional
from urllib.parse import parse_qs, urlparse


def json_default(obj):
    return str(obj)


def load_json_line(line: str) -> Optional[Dict[str, Any]]:
    line = line.strip()
    if not line:
        return None
    try:
        return json.loads(line)
    except json.JSONDecodeError:
        return None


def latest_events_path(results_root: str = "results") -> Optional[str]:
    pattern = os.path.join(results_root, "**", "monitor_events.jsonl")
    candidates = glob.glob(pattern, recursive=True)
    if not candidates:
        return None
    candidates.sort(key=lambda path: os.path.getmtime(path), reverse=True)
    return candidates[0]


class EventStore:
    def __init__(self, events_path: str):
        self.events_path = os.path.abspath(events_path)
        self.latest_path = os.path.splitext(self.events_path)[0] + ".latest.json"

    def latest_event(self) -> Dict[str, Any]:
        if os.path.exists(self.latest_path):
            try:
                with open(self.latest_path, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                pass
        events = self.read_events(limit=1)
        return events[-1] if events else self.empty_event()

    def latest_state(self) -> Dict[str, Any]:
        return self.latest_event().get("state", {})

    def read_events(self, limit: Optional[int] = None) -> List[Dict[str, Any]]:
        if not os.path.exists(self.events_path):
            return []
        events = []
        with open(self.events_path, "r", encoding="utf-8") as f:
            for line in f:
                event = load_json_line(line)
                if event is not None:
                    events.append(event)
        if limit is not None and limit > 0:
            return events[-int(limit):]
        return events

    def follow(self, replay: int = 1, poll_interval: float = 0.5) -> Iterable[Dict[str, Any]]:
        for event in self.read_events(limit=replay):
            yield event

        offset = os.path.getsize(self.events_path) if os.path.exists(self.events_path) else 0
        while True:
            if not os.path.exists(self.events_path):
                time.sleep(poll_interval)
                continue
            size = os.path.getsize(self.events_path)
            if size < offset:
                offset = 0
            if size > offset:
                with open(self.events_path, "r", encoding="utf-8") as f:
                    f.seek(offset)
                    for line in f:
                        event = load_json_line(line)
                        if event is not None:
                            yield event
                    offset = f.tell()
            time.sleep(poll_interval)

    def empty_event(self) -> Dict[str, Any]:
        return {
            "sequence": 0,
            "event": "empty",
            "time": time.time(),
            "state": {
                "status": "waiting",
                "message": f"waiting for monitor log: {self.events_path}",
                "loss_history": [],
            },
            "payload": {},
        }


class DashboardHandler(BaseHTTPRequestHandler):
    server_version = "DonkeyCarMonitor/1.0"

    def do_GET(self):
        parsed = urlparse(self.path)
        qs = parse_qs(parsed.query)
        path = parsed.path.rstrip("/") or "/"
        if path in {"/", "/dashboard.html"}:
            self.send_dashboard()
        elif path == "/api":
            self.send_json(self.schema())
        elif path == "/api/health":
            self.send_json({
                "ok": True,
                "events_path": self.server.store.events_path,
                "latest_path": self.server.store.latest_path,
                "has_events": os.path.exists(self.server.store.events_path),
            })
        elif path == "/api/state":
            self.send_json(self.server.store.latest_state())
        elif path == "/api/metrics":
            state = self.server.store.latest_state()
            self.send_json(state.get("loss_history", []))
        elif path == "/api/weights":
            state = self.server.store.latest_state()
            self.send_json(state.get("weight_histogram") or {})
        elif path == "/api/gradients":
            state = self.server.store.latest_state()
            self.send_json(state.get("gradient_heatmap") or {})
        elif path == "/api/frame":
            state = self.server.store.latest_state()
            self.send_json(state.get("current_input") or {})
        elif path == "/api/events":
            replay = int(qs.get("replay", ["1"])[0])
            self.send_sse(replay=max(0, replay))
        else:
            self.send_error(HTTPStatus.NOT_FOUND, "endpoint not found")

    def send_dashboard(self):
        dashboard_path = Path(__file__).with_name("dashboard.html")
        if not dashboard_path.exists():
            self.send_json(self.schema())
            return
        payload = dashboard_path.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(payload)

    def schema(self):
        return {
            "service": "DonkeyCar realtime monitor backend",
            "endpoints": {
                "GET /api/health": "backend health and event-log paths",
                "GET /api/state": "latest complete dashboard state",
                "GET /api/metrics": "loss history points",
                "GET /api/weights": "latest selected-layer weight histogram",
                "GET /api/gradients": "latest selected-layer gradient heatmap",
                "GET /api/frame": "latest input frame with prediction/target",
                "GET /api/events?replay=20": "Server-Sent Events stream",
            },
        }

    def send_json(self, data: Any, status: HTTPStatus = HTTPStatus.OK):
        payload = json.dumps(data, ensure_ascii=False, default=json_default).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(payload)

    def send_sse(self, replay: int):
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.end_headers()
        try:
            for event in self.server.store.follow(replay=replay):
                payload = json.dumps(event, ensure_ascii=False, default=json_default)
                body = (
                    f"id: {event.get('sequence', 0)}\n"
                    f"event: {event.get('event', 'message')}\n"
                    f"data: {payload}\n\n"
                ).encode("utf-8")
                self.wfile.write(body)
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            return

    def log_message(self, fmt, *args):
        if getattr(self.server, "quiet", False):
            return
        super().log_message(fmt, *args)


class DashboardServer(ThreadingHTTPServer):
    def __init__(self, server_address, handler_cls, store: EventStore, quiet: bool = False):
        super().__init__(server_address, handler_cls)
        self.store = store
        self.quiet = quiet


def build_arg_parser():
    parser = argparse.ArgumentParser(description="Serve DonkeyCar realtime monitor APIs.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8008)
    parser.add_argument(
        "--events",
        default=None,
        help="Path to monitor_events.jsonl. Defaults to latest results/**/monitor_events.jsonl.",
    )
    parser.add_argument("--results-root", default="results")
    parser.add_argument("--quiet", action="store_true")
    return parser


def serve(args=None):
    args = build_arg_parser().parse_args(args)
    events = args.events or latest_events_path(args.results_root)
    if events is None:
        events = os.path.join(args.results_root, "monitoring", "monitor_events.jsonl")
    store = EventStore(events)
    server = DashboardServer((args.host, args.port), DashboardHandler, store, quiet=args.quiet)
    print(f"DonkeyCar monitor backend listening on http://{args.host}:{args.port}")
    print(f"Event log: {store.events_path}")
    server.serve_forever()


if __name__ == "__main__":
    serve()
