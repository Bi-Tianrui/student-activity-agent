"""Activity rules: combine model state, weather, the user's own words and past feedback.

State decides how hard, the activity decides how long, and mood, purpose and company
decide which options come first.
"""

from __future__ import annotations

import re
from typing import Any, NamedTuple

LEVELS = {0: "休息或拉伸", 1: "轻度活动", 2: "轻到中等活动", 3: "中等活动"}


class Wanted(NamedTuple):
    pattern: str
    need: int  # level at which the activity can be done at its usual effort
    indoor: bool
    low: int  # usual length in minutes, without preparation
    high: int
    prep: int  # changing, warm-up, shower
    light: str  # how to do it gently
    rain_plan: str  # where to do it when the weather is bad


# Common session lengths for casual exercise, set by us; they are not learned from data.
WANTED = {
    "游泳": Wanted(r"游泳|游个泳|游一下|游会儿|游一会儿", 2, True, 40, 60, 30, "慢慢游，游一两趟就在池边歇一会儿", ""),
    "跑步": Wanted(r"跑步|慢跑|夜跑|跑一跑|跑跑步|跑会儿", 3, False, 20, 40, 10, "跑走交替，保持能说话的速度", "换成跑步机"),
    "篮球": Wanted(r"篮球", 3, False, 40, 90, 10, "投投篮、打半场，累了就换人", "找室内球馆"),
    "羽毛球": Wanted(r"羽毛球", 2, False, 40, 90, 10, "对拉为主，少跑动", "找室内球馆"),
    "乒乓球": Wanted(r"乒乓", 2, True, 30, 60, 5, "对推为主，打几局歇一歇", ""),
    "骑车": Wanted(r"骑车|骑行|自行车|单车", 2, False, 30, 60, 5, "平路慢骑", "换成室内单车"),
    "健身": Wanted(r"健身|撸铁|力量训练", 3, True, 40, 60, 15, "减轻重量、拉长组间休息", ""),
    "瑜伽": Wanted(r"瑜伽", 1, True, 20, 45, 5, "只做舒缓的体式", ""),
    "快走": Wanted(r"快走", 2, False, 20, 40, 0, "放慢到舒服的步速", "去商场或体育馆里走"),
    "散步": Wanted(r"散步|散散步|散个步|走走|走一走|遛弯|溜达", 1, False, 20, 60, 0, "走走停停，随时坐下歇", "去商场、书店或体育馆里走走"),
    "拉伸": Wanted(r"拉伸", 0, True, 10, 15, 0, "动作放慢", ""),
}  # fmt: skip
_LOOSE = {
    "游泳": "游", "跑步": "跑", "骑车": "骑", "散步": "走|逛", "快走": "走",
    "篮球": "打球|球馆|球场|半场|投篮", "羽毛球": "打球|球馆|球场", "乒乓球": "打球|球桌|球台", "健身": "器械|练",
}  # fmt: skip
_VERB = {"篮球": "打", "羽毛球": "打", "乒乓球": "打", "瑜伽": "做", "拉伸": "做", "健身": "去"}
_REFUSED = re.compile(r"(不想|不去|不要|不用|别|没法|不能|懒得|不太想)[^，。！？,.!?]{0,3}$")


class Option(NamedTuple):
    name: str
    level: int
    outdoor: bool
    low: int
    high: int
    tags: frozenset[str]


def _o(name: str, level: int, outdoor: bool, low: int, high: int, tags: str) -> Option:
    return Option(name, level, outdoor, low, high, frozenset(tags.split()))


CATALOG = (
    _o("听着歌闭眼歇一会儿", 0, False, 10, 20, "alone relax"),
    _o("宿舍拉伸", 0, False, 10, 15, "alone relax refocus"),
    _o("洗个热水澡再早点休息", 0, False, 15, 30, "alone relax"),
    _o("和朋友坐下来喝杯热饮聊聊天", 0, False, 30, 60, "together talk relax"),
    _o("找长椅坐一会儿", 0, True, 10, 20, "alone relax refocus"),
    _o("和朋友在校园里坐坐聊聊", 0, True, 20, 40, "together talk"),
    _o("舒缓瑜伽", 1, False, 20, 40, "alone relax"),
    _o("逛逛书店或展览", 1, False, 30, 60, "alone together relax"),
    _o("一起去食堂或小店吃点东西再走走", 1, False, 40, 60, "together talk"),
    _o("在教学楼或体育馆里慢走", 1, False, 10, 30, "alone refocus"),
    _o("校园散步", 1, True, 20, 60, "alone together relax talk refocus"),
    _o("慢骑自行车", 1, True, 20, 50, "alone together relax"),
    _o("跟练低强度操", 2, False, 20, 40, "alone exercise vent"),
    _o("打乒乓球", 2, False, 30, 60, "together exercise talk"),
    _o("操场快走", 2, True, 20, 40, "alone exercise vent refocus"),
    _o("轻松打羽毛球", 2, True, 40, 60, "together exercise talk"),
    _o("健身房有氧", 3, False, 30, 50, "alone exercise vent"),
    _o("室内羽毛球", 3, False, 40, 80, "together exercise vent"),
    _o("慢跑", 3, True, 20, 40, "alone exercise vent"),
    _o("打篮球", 3, True, 40, 80, "together exercise vent"),
)
PURPOSE_ZH = {
    "relax": "放松", "vent": "发泄情绪", "refocus": "恢复学习精力", "exercise": "锻炼", "connect": "和人增进关系",
}  # fmt: skip
MOOD_ZH = {"low": "低落", "stressed": "压力大", "irritated": "烦躁", "calm": "平静", "happy": "开心"}
_PURPOSE_TAG = {"relax": "relax", "vent": "vent", "refocus": "refocus", "exercise": "exercise", "connect": "talk"}
_MOOD_TAG = {"low": "relax", "stressed": "relax", "irritated": "vent"}


def wanted_activity(text: str) -> str | None:
    """The activity the user names first, skipping ones they say they do not want."""
    found: list[tuple[int, str]] = []
    for name, a in WANTED.items():
        for m in re.finditer(a.pattern, text):
            if not _REFUSED.search(text[: m.start()]):
                found.append((m.start(), name))
                break
    return min(found)[1] if found else None


def mentions_wanted(reply: str, wanted: str) -> bool:
    if wanted in reply:
        return True
    a = WANTED.get(wanted)
    # People say "打半场" for basketball and "慢慢走" for a walk, so loose words count too.
    return bool(a and re.search(a.pattern, reply)) or re.search(_LOOSE.get(wanted, r"(?!)"), reply) is not None


def outdoor_check(weather: dict[str, Any] | None) -> tuple[bool, str]:
    if weather is None:
        return False, "没有拿到天气，先按室内安排"
    if "雷" in weather["condition"]:
        return False, "有雷暴，不适合户外"
    if weather["rain_probability_pct"] >= 50 or weather["precipitation_mm"] >= 1:
        return False, f"降水概率最高 {weather['rain_probability_pct']}%，改为室内"
    if weather["wind_max_kmh"] >= 39:
        return False, f"风速最高 {weather['wind_max_kmh']} km/h，改为室内"
    if weather["feels_max_c"] >= 35:
        return False, f"体感最高 {weather['feels_max_c']}℃，太热，改为室内"
    if weather["feels_min_c"] <= -5:
        return False, f"体感最低 {weather['feels_min_c']}℃，太冷，改为室内"
    return True, "天气适合户外"


def _choose(level: int, outdoor: bool, args: dict[str, Any]) -> list[Option]:
    """Up to three options near today's level, best match to purpose, mood and company first."""
    social = args.get("social", "unsure")
    purpose = _PURPOSE_TAG.get(args.get("purpose", ""))
    mood = _MOOD_TAG.get(args.get("mood", ""))

    def score(o: Option) -> int:
        s = 3 * (purpose in o.tags) + 2 * (mood in o.tags) + (o.level == level)
        if social == "with_friends":
            s += 4 * ("together" in o.tags)
        elif social == "alone":
            s += 4 * ("alone" in o.tags)
        return s + (o.outdoor and outdoor)

    # Indoor options stay available in good weather; outdoor ones need good weather.
    pool = [o for o in CATALOG if level - 1 <= o.level <= level and (outdoor or not o.outdoor)]
    return sorted(pool, key=score, reverse=True)[:3]


def plan(
    args: dict[str, Any],
    state: dict[str, Any] | None,
    weather: dict[str, Any] | None,
    last: dict[str, Any] | None,
) -> dict[str, Any]:
    """`state`, `weather` and `last` come from the program, never from LLM arguments."""
    reasons: list[str] = []
    if state is None:
        level = 1
        reasons.append("没有睡眠信息，没有运行模型，按保守的轻度活动安排")
    else:
        level = 3 - state["state"]
        reasons.append(f"模型估计白天状态为第 {state['state']} 档（{state['label']}）")

    # The model misses many people who are truly exhausted, so the user's words win.
    cap = {"very_tired": 0, "tired": 1}.get(args.get("self_feeling", "unknown"))
    if cap is not None and cap < level:
        level = cap
        reasons.append("用户自己说累，以用户感受为准，调低强度")

    feedback = (last or {}).get("feedback")
    too_hard = bool(feedback) and (feedback["intensity"] == "too_hard" or not feedback["completed"])
    if too_hard:
        level = min(level, max(last["level"] - 1, 0))
        reasons.append("上次反馈太累或没完成，这次降低强度并缩短时间")

    available = args.get("available_minutes")
    name = args.get("wanted_activity")
    activity = WANTED.get(name) if name else None
    ok_outside, why = outdoor_check(weather)
    if args.get("prefer_indoor"):
        outdoor = False
        reasons.append("用户想在室内")
    elif activity and activity.indoor:
        outdoor = False
        reasons.append(f"{name}按室内场馆安排")
    else:
        outdoor = ok_outside
        reasons.append(why)

    options = _choose(level, outdoor, args)
    prep = activity.prep if activity else 0
    verb = _VERB.get(name, "") if name else ""
    if activity and available is not None and available - prep < min(10, activity.low):
        # Not enough time for one real session: say so and use the options instead.
        note = f"用户想{verb}{name}，但算上准备要多花约 {prep} 分钟，{available} 分钟来不及，建议改天再去，今天先做备选活动"
        activity, prep = None, 0
    elif activity:
        effort = "可以按平常的强度来" if level >= activity.need else f"今天放轻强度：{activity.light}"
        note = f"用户想{verb}{name}，{effort}"
        if not activity.indoor and not outdoor and activity.rain_plan:
            note += f"；{activity.rain_plan}"
        if level == 0:
            note += "；他今天很疲惫，也可以换成备选里的休息"
    else:
        note = f"用户想{verb}{name}，按{LEVELS[level]}的强度来" if name else ""

    if activity:
        low, high = activity.low, activity.high
        if level == 0:
            low, high = max(5, low // 2), low
    elif name and available is None:
        low, high = 20, 60
    else:
        low, high = min(o.low for o in options), max(o.high for o in options)

    if too_hard:
        high = min(high, max(5, int(last["minutes"] * 0.7)))
    elif feedback and feedback["intensity"] == "too_easy":
        high += 10
        reasons.append("上次反馈偏轻松，这次可以略微加长")
    if available is not None and available - prep < high:
        high = available - prep
        reasons.append("按用户的可用时间缩短")
    low = min(low, high)

    social = {
        "alone": "一个人就能完成，不需要约人",
        "with_friends": f"和{args.get('companion') or '朋友'}一起",
        "unsure": "一个人或约人都可以",
    }[args.get("social", "unsure")]
    for key, table, label in (("mood", MOOD_ZH, "心情"), ("purpose", PURPOSE_ZH, "目的")):
        if args.get(key) in table:
            reasons.append(f"从对话推测{label}：{table[args[key]]}，据此排列活动")
    if note:
        reasons.append(note)

    result = {
        "level": level,
        "level_name": LEVELS[level],
        "minutes_min": low,
        "minutes": high,
        "prep_minutes": prep,
        "place": "户外" if outdoor else "室内",
        "options": [o.name for o in options],
        "option_minutes": {o.name: f"{min(o.low, high)}-{min(o.high, high)}" for o in options},
        "social": social,
        "reasons": reasons,
        "stop_rule": "过程中如有胸闷、头晕或疼痛，立即停下休息",
        "time_unknown": available is None,
        "available_minutes": available,
    }
    if name:
        result["wanted"] = name
        result["wanted_note"] = note
    return result
