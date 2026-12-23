"""Local knowledge base: short cited notes, retrieved only when the question matches."""

from __future__ import annotations

import json
import re
from typing import Any

from src.config import ROOT

PATH = ROOT / "data" / "knowledge.json"
TOPICS = {
    "weekly": ["weekly_activity"],
    "sleep": ["evening_sleep", "insomnia_exercise"],
    "illness": ["illness_neck"],
    "stop": ["stop_symptoms"],
    "cold": ["cold_weather"],
    "swim": ["swim_after_meal"],
}
PUBLIC = ("id", "kind", "title", "applies_to", "text", "caution", "source", "urls")
FOLLOW_UP = re.compile(r"那|现在|还能|可以吗|呢|然后|所以|改成")
SWIM = re.compile(r"游泳|游个泳|泳池")
AFTER_MEAL = re.compile(r"饭后|吃完|刚吃|吃饱|吃了饭")
INSOMNIA_DX = re.compile(r"失眠障碍|失眠症|确诊失眠|诊断失眠|诊断为失眠")


def _load() -> list[dict[str, Any]]:
    data = json.loads(PATH.read_text(encoding="utf-8"))
    return list(data["entries"])


ENTRIES = _load()
BY_ID = {entry["id"]: entry for entry in ENTRIES}


def public(entry: dict[str, Any]) -> dict[str, Any]:
    return {key: entry[key] for key in PUBLIC}


def _score(entry: dict[str, Any], text: str) -> int:
    if entry["id"] == "swim_after_meal":
        return 2 if SWIM.search(text) and AFTER_MEAL.search(text) else 0
    if entry["id"] == "insomnia_exercise":
        return 2 if INSOMNIA_DX.search(text) else 0
    return sum(1 for word in entry["keywords"] if word in text)


def search(text: str, limit: int = 3) -> list[dict[str, Any]]:
    """Return the entries whose keywords appear in the text, strongest match first."""
    hits: list[tuple[int, dict[str, Any]]] = []
    for entry in ENTRIES:
        score = _score(entry, text)
        if score:
            hits.append((score, entry))
    hits.sort(key=lambda item: (-item[0], item[1]["id"]))
    return [public(entry) for _, entry in hits[:limit]]


def by_topic(topic: str) -> list[dict[str, Any]]:
    return [public(BY_ID[item]) for item in TOPICS[topic]]


def lookup(query: str = "", topic: str | None = None) -> list[dict[str, Any]]:
    if topic:
        return by_topic(topic)
    return search(query)


def merge(current: list[dict[str, Any]], extra: list[dict[str, Any]], limit: int = 4) -> list[dict[str, Any]]:
    seen = {item["id"] for item in current}
    out = list(current)
    for item in extra:
        if item["id"] not in seen:
            out.append(item)
            seen.add(item["id"])
        if len(out) >= limit:
            break
    return out


def for_turn(text: str, recent_user_text: str) -> list[dict[str, Any]]:
    """Use this turn's words. Only look back when the user is clearly continuing the last topic."""
    hits = search(text)
    if hits or not FOLLOW_UP.search(text):
        return hits
    return search(recent_user_text[-500:])


def prompt_block(entries: list[dict[str, Any]]) -> str:
    if not entries:
        return ""
    lines = [
        "本轮可参考的知识库条目。生活类建议是一般情况，不一定适用于眼前这个人。"
        "今晚安排以用户感受、可用时间和活动规则为准。不要另编指南数字。"
    ]
    if any(entry.get("kind") == "safety" for entry in entries):
        lines.append("安全类条目在用户已经说出对应症状时要遵守。")
    for entry in entries:
        kind = "安全" if entry.get("kind") == "safety" else "参考"
        lines.append(
            f"- [{kind}] {entry['title']}。适用：{entry['applies_to']}。{entry['text']}"
            f"注意：{entry['caution']}来源：{entry['source']}。"
        )
    return "\n".join(lines)


def source_text(entries: list[dict[str, Any]]) -> str:
    return "\n".join(
        f"{entry['title']} {entry['text']} {entry['caution']} {entry['source']}" for entry in entries
    )
