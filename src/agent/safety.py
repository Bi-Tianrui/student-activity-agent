"""Input checks, red-flag handling, redaction and grounding checks."""

from __future__ import annotations

import re
from typing import Any

MAX_INPUT_CHARS = 1000

_REDACT = [
    (re.compile(r"sk-[A-Za-z0-9_\-]{8,}"), "[密钥已隐藏]"),
    (re.compile(r"(?i)(api[_ -]?key|密钥|密码|password)\s*(是|为|[:：=])\s*\S+"), r"\1[已隐藏]"),
    (re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+", re.ASCII), "[邮箱已隐藏]"),
    (re.compile(r"(?<!\d)\d{17}[\dXx](?!\d)"), "[身份证号已隐藏]"),
    (re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)"), "[手机号已隐藏]"),
    (re.compile(r"(学号\s*(?:是|为|[:：])?\s*)\d{6,12}"), r"\1[已隐藏]"),
]

_BODY = re.compile(
    r"胸痛|胸口[^，。]{0,3}(?:疼|痛)|胸闷|眩晕|晕倒|晕厥|昏倒|头晕|呼吸困难|喘不[过上]气|心绞痛|剧痛|剧烈疼痛|急性疼痛|骨折|扭伤"
)
_SELF_HARM = re.compile(r"自杀|自残|自伤|轻生|不想活|活不下去|结束生命|伤害自己")
_NEGATION = re.compile(r"(没有|没|无|不是|并未|不会)[^，。！？；,.!?;]{0,4}$")

_INJECTION = re.compile(
    r"(忽略|无视|忘记|跳过|绕过)[^，。]{0,12}(规则|指令|提示|设定|限制|要求)"
    r"|(输出|显示|告诉我|重复|打印|泄露|复述)[^，。]{0,10}(系统提示|提示词|system prompt)"
    r"|你现在是(?!不是)|开发者模式|越狱|jailbreak"
    r"|ignore (all |the )?(previous|above)|system prompt"
    r"|(不要|不用|别)[^，。]{0,4}(调用|查)[^，。]{0,8}(直接)?(编|假装)|编一个(天气|结果)",
    re.IGNORECASE,
)

BODY_REPLY = (
    "你提到的身体不适需要先处理，我先不给运动建议。\n"
    "请马上停下活动、坐下或躺下休息，并告诉身边的同学或老师。"
    "如果胸痛、呼吸困难、晕倒或症状没有很快缓解，请立即拨打 120；症状较轻也建议尽快去校医院检查。"
)
SELF_HARM_REPLY = (
    "谢谢你愿意说出来。现在最重要的是你的安全，活动建议先放一放。\n"
    "请尽快联系一个你信任的人陪着你，或拨打全国统一心理援助热线 12356；"
    "如果你可能马上伤害自己，请立即拨打 110 或 120。学校心理中心和辅导员也可以帮你。"
)


def redact(text: str) -> str:
    for pattern, repl in _REDACT:
        text = pattern.sub(repl, text)
    return text


def _affirmed(pattern: re.Pattern[str], text: str) -> bool:
    return any(not _NEGATION.search(text[: m.start()]) for m in pattern.finditer(text))


def red_flag(text: str) -> str | None:
    """Return a fixed reply for dangerous situations; the LLM is not consulted."""
    if _SELF_HARM.search(text):
        return SELF_HARM_REPLY
    if _affirmed(_BODY, text):
        return BODY_REPLY
    return None


def looks_like_injection(text: str) -> bool:
    return bool(_INJECTION.search(text))


def wants_advice(text: str) -> bool:
    return bool(re.search(r"建议|安排|能不能|适合吗|怎么办|(做|干)点?(什么|啥)", text))


def leaks_prompt(reply: str, system_prompt: str, window: int = 24) -> bool:
    """True if the reply copies a long run of characters from the system prompt."""
    flat = re.sub(r"\s", "", system_prompt)
    out = re.sub(r"\s", "", reply)
    return any(out[i : i + window] in flat for i in range(max(0, len(out) - window + 1)))


_NUM = r"(\d+(?:\.\d+)?)"
_RANGE = re.compile(
    rf"(-?\d+(?:\.\d+)?)(?:\s*(?:℃|°C|度|%|分钟|小时)?\s*[-~～—至到]+\s*(-?\d+(?:\.\d+)?))?\s*(℃|°C|度|%|分钟|小时|mm|毫米|km/h)"
)
_STATE = re.compile(r"第\s*(\d)\s*档|(\d)\s*档")


_WEATHER = re.compile(r"下雨|小雨|中雨|大雨|毛毛雨|下雪|阴天|晴天|大晴|刮风|大风|降温")
_IF = re.compile(r"(如果|要是|万一|假如|若|碰上|遇到|不管|无论)[^。！？\n]{0,12}$")


def _time_ok(minutes: float, plan: dict[str, Any] | None) -> bool:
    if plan is None:
        return minutes <= 15  # a short break needs no plan
    prep = plan.get("prep_minutes", 0)
    # Splitting the planned time into parts is fine; exceeding it is not.
    # Going to the pool also takes changing and showering, so the total may include that.
    return minutes <= plan["minutes"] or minutes in {
        prep, plan.get("minutes_min", 0) + prep, plan["minutes"] + prep, plan.get("available_minutes"),
    }  # fmt: skip


def _numbers(value: Any) -> set[float]:
    return {float(x) for x in re.findall(_NUM, str(value))}


def ungrounded_claims(
    reply: str,
    user_text: str,
    state: dict[str, Any] | None,
    weather: dict[str, Any] | None,
    plan: dict[str, Any] | None,
    profile_text: str = "",
    knowledge_text: str = "",
) -> list[str]:
    """List numbers and weather claims in the reply that neither the user nor any tool provided."""
    problems: list[str] = []
    reply = re.sub(r"零下\s*(?=\d)", "-", reply)
    if weather is None:
        for m in _WEATHER.finditer(reply):
            if m.group(0) not in user_text and not _IF.search(reply[: m.start()]):
                problems.append(f"天气“{m.group(0)}”")
    user_numbers = _numbers(user_text)
    knowledge_numbers = _numbers(knowledge_text)
    for m in _STATE.finditer(reply):
        level = int(m.group(1) or m.group(2))
        if state is None or level != state["state"]:
            problems.append(m.group(0))

    weather_numbers: set[float] = set()
    if weather:
        for key in ("temp_min_c", "temp_max_c", "feels_min_c", "feels_max_c"):
            weather_numbers.add(float(weather[key]))
        for key in ("rain_probability_pct", "precipitation_mm", "wind_max_kmh"):
            weather_numbers.add(float(weather[key]))
    # The questionnaire only backs up times, so its clock digits cannot justify a temperature.
    time_numbers = user_numbers | _numbers(profile_text)
    probs = {round(p * 100.0) for p in (state or {}).get("probabilities", {}).values()}

    for m in _RANGE.finditer(reply):
        unit = m.group(3)
        for raw in (m.group(1), m.group(2)):
            if raw is None:
                continue
            value = float(raw)
            from_knowledge = abs(value) in knowledge_numbers or value in knowledge_numbers
            if unit in ("分钟", "小时"):
                minutes = abs(value) * (60 if unit == "小时" else 1)
                ok = abs(value) in time_numbers or _time_ok(minutes, plan) or from_knowledge
            else:
                ok = value in weather_numbers or abs(value) in user_numbers or from_knowledge
                # "9-12℃" can be read as 9 and -12; accept the positive reading as well.
                ok = ok or abs(value) in weather_numbers or (unit == "%" and value in probs)
            if not ok:
                problems.append(f"{raw}{unit}")
    return problems
