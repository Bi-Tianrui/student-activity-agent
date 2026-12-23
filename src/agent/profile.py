"""The entry questionnaire: validate the answers and turn clock times into model inputs."""

from __future__ import annotations

import re
from typing import Any

REQUIRED = ("bedtime", "waketime", "sleep_hours", "sleep_quality", "sleep_disturbance",
            "sleep_latency_minutes", "sitting_hours", "city")  # fmt: skip
OPTIONAL = ("walk_days", "walk_minutes_per_day", "moderate_days", "moderate_minutes_per_day",
            "vigorous_days", "vigorous_minutes_per_day", "height_cm", "weight_kg", "sleep_medication")  # fmt: skip
RANGES = {
    "sleep_hours": (0, 16), "sleep_quality": (0, 3), "sleep_disturbance": (0, 3),
    "sleep_latency_minutes": (0, 300), "sitting_hours": (0.5, 16), "sleep_medication": (0, 3),
    "walk_days": (0, 7), "walk_minutes_per_day": (0, 960), "moderate_days": (0, 7),
    "moderate_minutes_per_day": (0, 960), "vigorous_days": (0, 7), "vigorous_minutes_per_day": (0, 960),
    "height_cm": (120, 210), "weight_kg": (30, 180),
}  # fmt: skip
LATENCY_BAND = {10: "15分钟内", 25: "15到30分钟", 45: "半小时到1小时", 90: "超过1小时"}
SIT_BAND = {3: "不到4小时", 5: "4到6小时", 7: "6到8小时", 9: "8到10小时", 12: "10小时以上"}
LABELS = {
    "sleep_hours": "睡眠时长", "sleep_quality": "睡眠质量", "sleep_disturbance": "睡眠不安稳",
    "sleep_latency_minutes": "入睡用时", "sitting_hours": "每天久坐", "sleep_medication": "助眠药",
    "walk_days": "步行天数", "walk_minutes_per_day": "每天步行分钟", "moderate_days": "中等运动天数",
    "moderate_minutes_per_day": "每天中等运动分钟", "vigorous_days": "剧烈运动天数",
    "vigorous_minutes_per_day": "每天剧烈运动分钟", "height_cm": "身高", "weight_kg": "体重",
}  # fmt: skip
QUALITY = ["很好", "较好", "较差", "很差"]
DISTURB = ["没有", "偶尔", "经常", "几乎每晚"]
INT_KEYS = {
    "sleep_quality", "sleep_disturbance", "sleep_medication",
    "walk_days", "moderate_days", "vigorous_days",
}  # fmt: skip
PAIRS = (
    ("walk_days", "walk_minutes_per_day", "步行"),
    ("moderate_days", "moderate_minutes_per_day", "中等运动"),
    ("vigorous_days", "vigorous_minutes_per_day", "剧烈运动"),
)


def _minutes(value: Any, name: str) -> int:
    if not isinstance(value, str) or not re.fullmatch(r"([01]\d|2[0-3]):[0-5]\d(?::[0-5]\d)?", value):
        raise ValueError(f"{name}请按 23:30 这样的格式填写")
    h, m = value.split(":")[:2]
    return int(h) * 60 + int(m)


def parse_profile(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise ValueError("问卷格式不对")
    missing = [k for k in REQUIRED if raw.get(k) in (None, "")]
    if missing:
        raise ValueError("还有必答题没有填")
    p: dict[str, Any] = {}
    for key in REQUIRED + OPTIONAL:
        value = raw.get(key)
        if value in (None, ""):
            continue
        if key in ("bedtime", "waketime"):
            _minutes(value, "上床时间" if key == "bedtime" else "起床时间")
            p[key] = value[:5]
        elif key == "city":
            if not isinstance(value, str) or not 2 <= len(value.strip()) <= 20:
                raise ValueError("城市名长度不合适")
            p[key] = value.strip()
        else:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{LABELS[key]}必须是数字")
            if key in INT_KEYS and value != int(value):
                raise ValueError(f"{LABELS[key]}必须是整数")
            low, high = RANGES[key]
            if not low <= value <= high:
                raise ValueError(f"{LABELS[key]}应在 {low} 到 {high} 之间")
            p[key] = int(value) if key in INT_KEYS else value
    for days_key, minutes_key, name in PAIRS:
        days, minutes = p.get(days_key), p.get(minutes_key)
        if days is None and minutes is None:
            continue
        if days is None:
            raise ValueError(f"填了{name}分钟，请同时选择一周有几天")
        if days == 0:
            p.pop(minutes_key, None)
        elif minutes is None:
            raise ValueError(f"选了{name}天数，请再选每天大约多少分钟")
    if ("height_cm" in p) != ("weight_kg" in p):
        raise ValueError("身高和体重请一起填，或都留空")
    bed = (_minutes(p["waketime"], "") - _minutes(p["bedtime"], "")) % 1440
    if not 180 <= bed <= 960:
        raise ValueError("从上床到起床应在 3 到 16 小时之间，请检查时间")
    if p["sleep_hours"] > bed / 60 + 0.5:
        raise ValueError("实际睡着的时间比躺在床上的时间还长，请检查")
    p["time_in_bed_hours"] = round(bed / 60, 2)
    return p


def model_args(p: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in p.items() if k not in ("bedtime", "waketime", "city")}


def _band(table: dict[int, str], value: float, fallback: str) -> str:
    key = int(value) if float(value) == int(value) else value
    return table.get(key, fallback)


def summary(p: dict[str, Any]) -> str:
    latency = _band(LATENCY_BAND, p["sleep_latency_minutes"], f"约 {p['sleep_latency_minutes']:g} 分钟")
    sitting = _band(SIT_BAND, p["sitting_hours"], f"约 {p['sitting_hours']:g} 小时")
    text = (
        f"{p['bedtime']} 上床，{p['waketime']} 起床，实际睡约 {p['sleep_hours']:g} 小时；"
        f"睡眠质量{QUALITY[int(p['sleep_quality'])]}；夜里不安稳：{DISTURB[int(p['sleep_disturbance'])]}；"
        f"入睡{latency}；每天坐{sitting}；在{p['city']}。"
    )
    extra = []
    for days_key, minutes_key, name in PAIRS:
        if days_key in p:
            extra.append(f"{name} {p[days_key]} 天" + (f"，每天约 {p[minutes_key]:g} 分钟" if p[days_key] else ""))
    if "height_cm" in p:
        extra.append(f"身高 {p['height_cm']:g} cm，体重 {p['weight_kg']:g} kg")
    if "sleep_medication" in p:
        extra.append("助眠药：" + ["没有", "每周不到一次", "每周一两次", "每周三次以上"][p["sleep_medication"]])
    if extra:
        text += "选填：" + "；".join(extra) + "。"
    missing = [n for d, _, n in PAIRS if d not in p]
    if "height_cm" not in p:
        missing.append("身高体重")
    if "sleep_medication" not in p:
        missing.append("助眠药")
    if missing:
        text += "未填写：" + "、".join(missing) + "，模型按常见值估计。"
    return text
