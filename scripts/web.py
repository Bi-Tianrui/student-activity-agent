#!/usr/bin/env python3
"""Local web chat for the activity agent. Usage: web.py [port]. Opens only on this computer."""

from __future__ import annotations

import json
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.agent.core import Agent  # noqa: E402
from src.agent.llm import ChatClient, LLMError  # noqa: E402
from src.agent.profile import parse_profile, summary  # noqa: E402
from src.agent.store import MEMORY_DIR, Memory, ToolLog  # noqa: E402

PAGE = ROOT / "web" / "index.html"
USER = "web"
MAX_BODY = 8000
MAX_PROFILE_BODY = 4000


class Session:
    def __init__(self, llm: ChatClient) -> None:
        self.llm = llm
        self.lock = threading.Lock()
        self.reset(clear_memory=False)

    def reset(self, clear_memory: bool) -> None:
        path = MEMORY_DIR / f"{USER}.json"
        if clear_memory and path.exists():
            path.unlink()
        self.agent = Agent(self.llm, Memory(USER), ToolLog("web"))

    def set_profile(self, raw: dict) -> dict:
        p = parse_profile(raw)
        with self.lock:
            self.agent.tools.profile = p
            self.agent.tools.state = self.agent.tools.state_inputs = None
            self.agent.tools.weather = self.agent.tools.weather_key = None
            self.agent.tools.weather_tried = False
            self.agent.tools.plan = None
            self.agent.tools.knowledge = []
            self.agent.log.write("profile", "", output=summary(p), success=True)
        return {"summary": summary(p), "time_in_bed_hours": p["time_in_bed_hours"]}

    def chat(self, text: str) -> dict:
        with self.lock:
            if not self.agent.tools.profile:
                raise ValueError("请先填完开头的问卷")
            seen = len(self.agent.log.records)
            started = time.perf_counter()
            reply = self.agent.ask(text)
            latency = round((time.perf_counter() - started) * 1000)
            records = self.agent.log.records[seen:]
            tools = []
            for r in records:
                if r["event"] != "tool":
                    continue
                out = json.loads(r["output"]) if r["success"] else None
                tools.append(
                    {
                        "tool": r["tool"],
                        "args": r["args"],
                        "success": r["success"],
                        "latency_ms": r["latency_ms"],
                        "error": None if r["success"] else r["output"],
                        "data": out,
                    }
                )
            status = next((r["status"] for r in reversed(records) if r["event"] == "reply"), "ok")
            box = self.agent.tools
            return {
                "reply": reply,
                "status": status,
                "latency_ms": latency,
                "tools": tools,
                "events": [r["event"] for r in records if r["event"] not in ("tool", "reply")],
                "state": box.state,
                "weather": box.weather,
                "plan": box.plan,
                "knowledge": box.knowledge,
            }


def make_handler(session: Session):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, body: bytes, kind: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code: int, data: dict) -> None:
            self._send(code, json.dumps(data, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

        def do_GET(self) -> None:  # noqa: N802
            if self.path in ("/", "/index.html"):
                self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            elif self.path == "/api/info":
                self._json(200, {"model": session.llm.model})
            else:
                self._json(404, {"error": "没有这个页面"})

        def do_POST(self) -> None:  # noqa: N802
            # Only pages served by this program may call the API.
            host = self.headers.get("Host", "")
            origin = self.headers.get("Origin")
            if origin and origin != f"http://{host}":
                return self._json(403, {"error": "拒绝来自其他网页的请求"})
            if self.path == "/api/reset":
                with session.lock:
                    session.reset(clear_memory=True)
                return self._json(200, {"ok": True})
            if self.path == "/api/profile":
                try:
                    size = int(self.headers.get("Content-Length", "0"))
                    if not 0 < size <= MAX_PROFILE_BODY:
                        raise ValueError("问卷内容过大")
                    return self._json(200, session.set_profile(json.loads(self.rfile.read(size))))
                except (ValueError, TypeError) as exc:
                    return self._json(400, {"error": str(exc) or "问卷格式不对"})
            if self.path != "/api/chat":
                return self._json(404, {"error": "没有这个接口"})
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= MAX_BODY:
                    raise ValueError
                text = json.loads(self.rfile.read(size))["text"]
                if not isinstance(text, str):
                    raise ValueError
            except (ValueError, KeyError, TypeError):
                return self._json(400, {"error": "请求格式不对"})
            try:
                self._json(200, session.chat(text))
            except ValueError as exc:
                self._json(409, {"error": str(exc)})
            except Exception as exc:  # noqa: BLE001 - the page should show an error, not hang
                self._json(500, {"error": f"程序出错（{type(exc).__name__}）"})

        def log_message(self, fmt: str, *args) -> None:
            pass

    return Handler


def main() -> None:
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
    try:
        session = Session(ChatClient())
    except LLMError as exc:
        raise SystemExit(str(exc)) from None
    server = ThreadingHTTPServer(("127.0.0.1", port), make_handler(session))
    url = f"http://127.0.0.1:{port}/"
    print(f"已启动：{url}  （按 Ctrl+C 停止）")
    threading.Timer(0.8, webbrowser.open, args=(url,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n已停止")


if __name__ == "__main__":
    main()
