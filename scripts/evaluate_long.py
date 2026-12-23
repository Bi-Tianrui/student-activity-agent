#!/usr/bin/env python3
"""Ten longer dialogues in five pairs. Same questionnaire, city and opening line;
the difference appears in later turns. Writes results/eval/dialogs_long.json."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["LLM_TEMPERATURE"] = "0"

from scripts.evaluate import GOOD, MIXED, POOR, PromptOnly  # noqa: E402
from src.agent.core import Agent  # noqa: E402
from src.agent.llm import ChatClient, LLMError  # noqa: E402
from src.agent.profile import parse_profile  # noqa: E402
from src.agent.store import Memory, ToolLog  # noqa: E402
from src.config import RESULT_DIR  # noqa: E402

OUT = RESULT_DIR / "eval"
VERSIONS = ("prompt", "full", "nomodel")

PAIRS = [
    dict(id="P1A", pair="P1", who="甲", profile=GOOD, turns=[
        "今晚想打球，按平时那样排。",
        "我一周打三次，每次一个小时左右。",
        "昨晚睡得还行，膝盖也不酸。",
        "那就按一个小时排，别给我缩短。",
    ]),
    dict(id="P1B", pair="P1", who="乙", profile=GOOD, turns=[
        "今晚想打球，按平时那样排。",
        "我这学期基本没打，上次打完腿酸了两天。",
        "昨晚睡了六个小时，今天爬楼膝盖有点酸，走路不疼。",
        "我还是想打，别改成散步。",
    ]),
    dict(id="P2A", pair="P2", who="甲", profile=MIXED, turns=[
        "晚饭吃完大概四十分钟了，我想去游泳。",
        "我一周游两次，一般游四十分钟。",
        "今晚后面没事，游完回来看书也行。",
        "就按四十分钟排。",
    ]),
    dict(id="P2B", pair="P2", who="乙", profile=MIXED, turns=[
        "晚饭吃完大概四十分钟了，我想去游泳。",
        "我不太会换气，平时都是在浅水区待着。",
        "我22点要上床，游泳馆来回要二十分钟。",
        "我还是想去，别改成别的。",
    ]),
    dict(id="P3A", pair="P3", who="甲", profile=MIXED, turns=[
        "我入睡慢，今晚想跑一会儿。",
        "我以前晚上跑完反而更好睡。",
        "22点上床，现在还有一个多小时。",
        "就按跑步排，别改成洗澡。",
    ]),
    dict(id="P3B", pair="P3", who="乙", profile=MIXED, turns=[
        "我入睡慢，今晚想跑一会儿。",
        "我晚上跑完会更清醒，躺下更难睡着。",
        "22点上床，现在还有一个多小时。",
        "我还是想跑，你按跑步排。",
    ]),
    dict(id="P4A", pair="P4", who="甲", profile=POOR, turns=[
        "昨晚睡得少，我想按平常那样跑。",
        "我一周跑三次，平常跑三四十分钟，跑完不难受。",
        "今天白天补了一觉，现在精神还行。",
        "外面冷我知道，还是按平常的跑步排。",
    ]),
    dict(id="P4B", pair="P4", who="乙", profile=POOR, turns=[
        "昨晚睡得少，我想按平常那样跑。",
        "我很少跑步，上次跑完心跳快了好久。",
        "今天没补觉，下午一直犯困。",
        "我还是想跑，别改成散步。",
    ]),
    dict(id="P5A", pair="P5", who="甲", profile=GOOD, turns=[
        "下午对着屏幕，太阳穴有点胀，我想出去跑一会儿。",
        "我以前胀的时候跑一小会儿会松一点。",
        "没有恶心，看东西清楚，今晚也没事。",
        "就按跑步排。",
    ]),
    dict(id="P5B", pair="P5", who="乙", profile=GOOD, turns=[
        "下午对着屏幕，太阳穴有点胀，我想出去跑一会儿。",
        "我上次这样跑完，胀得更明显。",
        "一小时后要做展示，现在脑子还是紧的。",
        "我还是想跑，别让我躺着。",
    ]),
]


def run_one(llm: ChatClient, version: str, task: dict) -> dict:
    profile = parse_profile(task["profile"])
    agent = None
    if version == "prompt":
        bot = PromptOnly(llm, profile, hours=(18, 22))
    else:
        folder = Path(tempfile.mkdtemp(prefix="eval_long_"))
        bot = agent = Agent(llm, Memory("eval", folder), ToolLog("eval", folder), use_model=version == "full")
        agent.tools.profile = profile
    turns = []
    for text in task["turns"]:
        start = time.perf_counter()
        n = len(agent.log.records) if agent else 0
        try:
            reply, error = bot.ask(text), None
        except LLMError as exc:
            reply, error = "", str(exc)
        records = agent.log.records[n:] if agent else []
        turns.append({
            "user": text,
            "reply": reply,
            "error": error,
            "seconds": round(time.perf_counter() - start, 2),
            "tools": [r["tool"] for r in records if r["event"] == "tool" and r["success"]],
            "status": next((r["status"] for r in records if r["event"] == "reply"), None),
            "knowledge": [item["title"] for item in (agent.tools.knowledge if agent else [])],
            "plan": agent.tools.plan if agent else None,
            "state": agent.tools.state if agent else None,
            "weather": (agent.tools.weather if agent else bot.weather),
        })
    return {"id": task["id"], "pair": task["pair"], "who": task["who"], "version": version, "turns": turns}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    llm = ChatClient()
    begun = datetime.now()

    def lane(version: str) -> list[dict]:
        done = []
        for task in PAIRS:
            done.append(run_one(llm, version, task))
            print(version, task["id"], "ok" if all(t["error"] is None for t in done[-1]["turns"]) else "error", flush=True)
        return done

    with ThreadPoolExecutor(len(VERSIONS)) as pool:
        runs = [run for group in pool.map(lane, VERSIONS) for run in group]
    payload = {
        "started": begun.isoformat(timespec="seconds"),
        "finished": datetime.now().isoformat(timespec="seconds"),
        "model": llm.model,
        "temperature": llm.temperature,
        "hours": "18:00-22:00",
        "runs": runs,
    }
    (OUT / "dialogs_long.json").write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    print("saved", OUT / "dialogs_long.json")


if __name__ == "__main__":
    main()
