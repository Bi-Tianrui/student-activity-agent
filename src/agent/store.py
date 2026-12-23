"""Local memory (one JSON file per user) and the JSONL tool log."""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

from src.agent.safety import redact
from src.config import ROOT

MEMORY_DIR = ROOT / "memory"
LOG_DIR = ROOT / "logs"
KEEP_PLANS = 20


class Memory:
    """Stores past plans and feedback only. Health details are not written to disk."""

    def __init__(self, user_id: str, directory: Path = MEMORY_DIR) -> None:
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,32}", user_id):
            raise ValueError("用户名只能包含字母、数字、下划线和短横线，最长 32 位")
        self.path = directory / f"{user_id}.json"
        self.plans: list[dict[str, Any]] = []
        if self.path.exists():
            try:
                self.plans = json.loads(self.path.read_text(encoding="utf-8"))["plans"]
            except (ValueError, KeyError, TypeError):
                self.path.replace(self.path.with_suffix(".broken"))

    def last(self) -> dict[str, Any] | None:
        return self.plans[-1] if self.plans else None

    def last_with_feedback(self) -> dict[str, Any] | None:
        return next((p for p in reversed(self.plans) if p.get("feedback")), None)

    def add_plan(self, plan: dict[str, Any]) -> None:
        keep = {k: plan[k] for k in ("level", "level_name", "minutes", "place", "options")}
        keep["wanted"] = plan.get("wanted")
        self.plans.append({"time": datetime.now().isoformat(timespec="seconds"), **keep, "feedback": None})
        self.plans = self.plans[-KEEP_PLANS:]
        self._save()

    def add_feedback(self, args: dict[str, Any]) -> dict[str, Any]:
        last = self.last()
        if last is None:
            raise ValueError("还没有给过建议，没有可以反馈的对象")
        last["feedback"] = {
            "completed": args["completed"],
            "intensity": args["intensity"],
            "note": redact(args.get("note", "")),
        }
        self._save()
        return last

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"plans": self.plans}, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.path)


class ToolLog:
    def __init__(self, session_id: str, directory: Path = LOG_DIR) -> None:
        self.session_id = session_id
        self.path = directory / f"{datetime.now():%Y%m%d}.jsonl"
        self.records: list[dict[str, Any]] = []

    def write(self, event: str, user_input: str, **fields: Any) -> None:
        record = {
            "time": datetime.now().isoformat(timespec="seconds"),
            "session": self.session_id,
            "event": event,
            "user_input": redact(user_input),
            **fields,
        }
        line = redact(json.dumps(record, ensure_ascii=False))
        self.records.append(record)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
