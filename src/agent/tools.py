"""Tool schemas, whitelist, argument validation and execution."""

from __future__ import annotations

import json
import re
import time
from typing import Any, Callable

from src.agent import knowledge as knowledge_mod
from src.agent import profile as profile_mod
from src.agent import rules
from src.agent.state_tool import estimate_daytime_state
from src.agent.store import Memory, ToolLog
from src.agent.weather_tool import WeatherError, get_weather


WEATHER_CACHE_S = 1800


def _num(desc: str, low: float, high: float, kind: str = "number") -> dict[str, Any]:
    return {"type": kind, "description": desc, "minimum": low, "maximum": high}


def _days_minutes(kind: str, name: str) -> dict[str, Any]:
    return {
        f"{kind}_days": _num(f"近 7 天有几天{name}", 0, 7, "integer"),
        f"{kind}_minutes_per_day": _num(f"这些天平均每天{name}多少分钟", 0, 960),
    }


SCHEMAS: dict[str, dict[str, Any]] = {
    "estimate_daytime_state": {
        "description": "自建神经网络：根据睡眠和近一周活动估计白天状态 0-3 档。只填用户说过的内容，"
        "没说的可选项留空，不要猜。需要睡眠时长和睡眠质量；若用户已填入口问卷，程序会自动使用问卷答案。",
        "properties": {
            "sleep_hours": _num("最近通常每晚实际睡着几小时；用户只说了昨晚就填昨晚", 0, 16),
            "sleep_quality": _num("自评睡眠质量：0 很好，1 较好，2 较差，3 很差", 0, 3, "integer"),
            "time_in_bed_hours": _num("每晚躺在床上几小时", 1, 16),
            "sleep_latency_minutes": _num("躺下后多少分钟睡着", 0, 300),
            "sleep_disturbance": _num("夜里被打扰的程度：0 没有，1 偶尔，2 经常，3 几乎每晚", 0, 3, "integer"),
            "sleep_medication": _num("用助眠药频率：0 没有，1 每周不到一次，2 每周一两次，3 每周三次以上", 0, 3, "integer"),
            **_days_minutes("walk", "步行"),
            **_days_minutes("moderate", "做中等强度运动"),
            **_days_minutes("vigorous", "做剧烈运动"),
            "sitting_hours": _num("平均每天坐几小时", 0.5, 16),
            "height_cm": _num("身高厘米", 120, 210),
            "weight_kg": _num("体重公斤", 30, 180),
        },
        "required": ["sleep_hours", "sleep_quality"],
    },
    "get_weather": {
        "description": "外部工具：查询中国城市今天或明天某个时段的天气。",
        "properties": {
            "city": {"type": "string", "description": "城市名，例如 上海", "minLength": 2, "maxLength": 20},
            "city_pinyin": {"type": "string", "description": "城市拼音，不加声调和空格，例如 Shanghai", "maxLength": 40},
            "province": {"type": "string", "description": "所在省份或直辖市，例如 河南", "maxLength": 10},
            "day": {"type": "string", "enum": ["today", "tomorrow"], "description": "默认 today"},
            "start_hour": _num("时段开始，24 小时制整点", 0, 23, "integer"),
            "end_hour": _num("时段结束，24 小时制整点", 1, 24, "integer"),
        },
        "required": ["city", "city_pinyin", "province"],
    },
    "plan_activity": {
        "description": "活动规则：程序会自动读取本轮的模型结果、天气和上次反馈，给出强度、时长和可选活动。"
        "给建议前必须调用。应先调用 estimate_daytime_state 和 get_weather。",
        "properties": {
            "available_minutes": _num("用户明确说过的可用分钟数；没说或说时间自由时留空，程序按活动通常的时长安排", 5, 600, "integer"),
            "self_feeling": {
                "type": "string",
                "enum": ["very_tired", "tired", "ok", "energetic", "unknown"],
                "description": "用户自己说的疲劳感受，没说填 unknown",
            },
            "social": {
                "type": "string",
                "enum": ["alone", "with_friends", "unsure"],
                "description": "想独自、想和别人一起，或不确定；可从对话推断，例如“不想见人”是 alone",
            },
            "companion": {
                "type": "string",
                "description": "用户提到想一起活动的人，例如 室友；没提就留空",
                "maxLength": 10,
            },
            "mood": {
                "type": "string",
                "enum": [*rules.MOOD_ZH, "unknown"],
                "description": "从对话推测的心情：low 低落，stressed 压力大，irritated 烦躁，calm 平静，happy 开心；看不出填 unknown",
            },
            "purpose": {
                "type": "string",
                "enum": [*rules.PURPOSE_ZH, "unknown"],
                "description": "用户想通过活动得到什么：relax 放松，vent 发泄情绪，refocus 恢复学习精力，"
                "exercise 锻炼，connect 和人增进关系；看不出填 unknown",
            },
            "prefer_indoor": {"type": "boolean", "description": "用户明确想在室内时为 true"},
            "wanted_activity": {
                "type": "string",
                "description": "用户目前想做的活动，例如 游泳；没点名或已改主意就留空",
                "maxLength": 20,
            },
            "user_declined_sleep_info": {
                "type": "boolean",
                "description": "追问过睡眠但用户不愿提供时为 true，此时按保守方案处理",
            },
        },
        "required": [],
    },
    "record_feedback": {
        "description": "用户评价上一次建议时调用，保存反馈，供下次调整。",
        "properties": {
            "completed": {"type": "boolean", "description": "是否完成"},
            "intensity": {"type": "string", "enum": ["too_hard", "ok", "too_easy"], "description": "强度感受"},
            "note": {"type": "string", "description": "简短补充", "maxLength": 100},
        },
        "required": ["completed", "intensity"],
    },
    "lookup_knowledge": {
        "description": "本地知识库：按问题检索活动量、睡眠、生病、运动安全、寒冷天气或饭后游泳的短条目。"
        "这些是一般参考，不一定适用于眼前这个人。程序也会按用户原话自动检索；本轮已附上的条目不必再查。"
        "没有对上的条目时不要编造指南数字。",
        "properties": {
            "query": {
                "type": "string",
                "description": "要查的问题，例如 感冒还能跑步吗",
                "minLength": 2,
                "maxLength": 80,
            },
            "topic": {
                "type": "string",
                "enum": ["weekly", "sleep", "illness", "stop", "cold", "swim"],
                "description": "weekly 一周活动量，sleep 睡眠和晚上运动，illness 生病，"
                "stop 运动中不适，cold 寒冷天气，swim 饭后游泳",
            },
        },
        "required": [],
    },
}


def openai_tools(use_model: bool = True) -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": name,
                "description": s["description"],
                "parameters": {
                    "type": "object",
                    "properties": s["properties"],
                    "required": s["required"],
                    "additionalProperties": False,
                },
            },
        }
        for name, s in SCHEMAS.items()
        if use_model or name != "estimate_daytime_state"
    ]


def validate(name: str, args: Any) -> dict[str, Any]:
    if name not in SCHEMAS:
        raise PermissionError(f"工具 {name} 不在白名单内")
    if not isinstance(args, dict):
        raise ValueError("参数必须是 JSON 对象")
    schema = SCHEMAS[name]
    args = {k: v for k, v in args.items() if v is not None}
    unknown = set(args) - set(schema["properties"])
    if unknown:
        raise ValueError(f"不支持的参数：{sorted(unknown)}")
    missing = [k for k in schema["required"] if k not in args]
    if missing:
        raise ValueError(f"缺少参数：{missing}，请先向用户询问")
    for key, value in args.items():
        spec = schema["properties"][key]
        kind = spec["type"]
        if kind in ("number", "integer"):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{key} 必须是数字")
            if kind == "integer" and value != int(value):
                raise ValueError(f"{key} 必须是整数")
            if not spec["minimum"] <= value <= spec["maximum"]:
                raise ValueError(f"{key}={value} 超出范围 {spec['minimum']}-{spec['maximum']}，请向用户核对")
            if kind == "integer":
                args[key] = int(value)
        elif kind == "boolean":
            if not isinstance(value, bool):
                raise ValueError(f"{key} 必须是 true 或 false")
        else:
            if not isinstance(value, str):
                raise ValueError(f"{key} 必须是文字")
            if "enum" in spec and value not in spec["enum"]:
                raise ValueError(f"{key} 只能是 {spec['enum']}")
            if not spec.get("minLength", 0) <= len(value) <= spec.get("maxLength", 200):
                raise ValueError(f"{key} 长度不合适")
    return args


class Toolbox:
    """Runs tools for one session and keeps their latest trusted results."""

    def __init__(self, memory: Memory, log: ToolLog, use_model: bool = True) -> None:
        self.use_model = use_model
        self.memory = memory
        self.log = log
        self.state: dict[str, Any] | None = None
        self.weather: dict[str, Any] | None = None
        self.weather_tried = False
        self.plan: dict[str, Any] | None = None
        self.last_plan: dict[str, Any] | None = None
        self.state_inputs: dict[str, Any] | None = None
        self.weather_key: tuple[Any, ...] | None = None
        self.turn_text = ""
        self.user_text = ""
        self.profile: dict[str, Any] | None = None
        self.knowledge: list[dict[str, Any]] = []
        self._weather_cache: dict[str, tuple[float, dict[str, Any]]] = {}

    def begin_turn(self, text: str) -> None:
        """A new plan must rest on a model run and a weather check from this same turn."""
        self.turn_text = text
        self.plan = None
        self.knowledge = knowledge_mod.for_turn(text, self.user_text)
        # New sleep or city information makes last turn's results stale.
        # With a questionnaire both come from the form, so casual words like "在寝室" change nothing.
        if not self.profile and re.search(r"睡|小时|失眠|入睡|卧床|躺", text):
            self.state, self.state_inputs = None, None
        place = "" if self.profile else r"|在[\u4e00-\u9fff]{2}"
        if re.search(r"天气|下雨|降温|城市|明天|今晚|晚上" + place, text):
            self.weather, self.weather_key, self.weather_tried = None, None, False

    def _state(self, args: dict[str, Any]) -> dict[str, Any]:
        self.state = None
        if self.profile:
            # Questionnaire answers are entered by the user directly and win over LLM arguments.
            args = {**args, **profile_mod.model_args(self.profile)}
        self.state = estimate_daytime_state(args)
        self.state_inputs = dict(args)
        return self.state

    def _weather(self, args: dict[str, Any]) -> dict[str, Any]:
        self.weather = None
        key = json.dumps(args, ensure_ascii=False, sort_keys=True)
        saved = self._weather_cache.get(key)
        if saved and time.monotonic() - saved[0] < WEATHER_CACHE_S:
            self.weather = saved[1]
        else:
            try:
                self.weather = get_weather(args)
            except WeatherError:
                self.weather_tried = True
                raise
            self._weather_cache[key] = (time.monotonic(), self.weather)
        self.weather_tried = True
        self.weather_key = (args["city"], args.get("day", "today"))
        return self.weather

    def _plan(self, args: dict[str, Any]) -> dict[str, Any]:
        if self.use_model and self.state is None and not args.get("user_declined_sleep_info"):
            raise ValueError("本轮还没有有效的白天状态，请先调用 estimate_daytime_state；缺少睡眠信息就先问用户")
        if not self.weather_tried and not args.get("prefer_indoor"):
            raise ValueError("本轮还没有查天气，请先调用 get_weather；不知道城市就先问用户")
        # Feedback must agree with what the user actually wrote this turn.
        args.setdefault("self_feeling", "unknown")
        args.setdefault("social", "unsure")
        if re.search(r"太累|很累|好累|累死|没做完|没有做完|没完成|太难|太强|吃不消|更累", self.turn_text):
            args["self_feeling"] = "very_tired"
        elif args["self_feeling"] in ("tired", "very_tired") and not re.search(r"累|疲|困|没精神|没劲|乏力", self.turn_text):
            args["self_feeling"] = "unknown"
        # What the user says now wins; otherwise the LLM carries it over from earlier turns.
        named = rules.wanted_activity(self.turn_text)
        if named:
            args["wanted_activity"] = named
        self.plan = rules.plan(args, self.state, self.weather, self.memory.last_with_feedback())
        self.last_plan = self.plan
        self.memory.add_plan(self.plan)
        return self.plan

    def _feedback(self, args: dict[str, Any]) -> dict[str, Any]:
        last = self.memory.add_feedback(args)
        return {"saved": True, "for_plan": f"{last['level_name']} {last['minutes']} 分钟"}

    def _knowledge(self, args: dict[str, Any]) -> dict[str, Any]:
        query = str(args.get("query") or "").strip()
        topic = args.get("topic")
        if not query and not topic:
            raise ValueError("请给出要查的问题，或指定 topic")
        entries = knowledge_mod.lookup(query, topic)
        self.knowledge = knowledge_mod.merge(self.knowledge, entries)
        if not entries:
            return {"entries": [], "note": "知识库里没有对得上的条目，不要编造指南数字。"}
        return {"entries": entries}

    def run(self, name: str, raw_args: str, user_input: str) -> dict[str, Any]:
        handlers: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {
            "estimate_daytime_state": self._state,
            "get_weather": self._weather,
            "plan_activity": self._plan,
            "record_feedback": self._feedback,
            "lookup_knowledge": self._knowledge,
        }
        started = time.perf_counter()
        args: Any = raw_args
        try:
            args = json.loads(raw_args or "{}")
            if self.profile and isinstance(args, dict):
                # Fill from the questionnaire before validation, so the LLM need not repeat it.
                if name == "estimate_daytime_state":
                    args = {**args, **profile_mod.model_args(self.profile)}
                elif name == "get_weather":
                    args = {**args, "city": self.profile["city"]}
            if name == "estimate_daytime_state" and not self.use_model:
                raise PermissionError("这一版没有状态模型")
            args = validate(name, args)
            result = {"ok": True, "data": handlers[name](args)}
        except json.JSONDecodeError:
            result = {"ok": False, "error": "参数不是合法 JSON，请重新生成"}
        except (ValueError, PermissionError, WeatherError) as exc:
            result = {"ok": False, "error": str(exc)}
        except Exception as exc:  # noqa: BLE001 - one broken tool must not end the chat
            result = {"ok": False, "error": f"工具内部错误（{type(exc).__name__}）"}
        self.log.write(
            "tool",
            user_input,
            tool=name,
            args=args,
            output=json.dumps(result.get("data", result.get("error")), ensure_ascii=False)[:4000],
            success=result["ok"],
            latency_ms=round((time.perf_counter() - started) * 1000),
        )
        return result
