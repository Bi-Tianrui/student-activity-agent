#!/usr/bin/env python3
"""Chat with the activity agent in the terminal. Usage: chat.py [user_name]"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.agent.core import Agent  # noqa: E402
from src.agent.llm import ChatClient, LLMError  # noqa: E402
from src.agent.store import Memory  # noqa: E402


def main() -> None:
    try:
        agent = Agent(ChatClient(), Memory(sys.argv[1] if len(sys.argv) > 1 else "demo"))
    except (LLMError, ValueError) as exc:
        raise SystemExit(str(exc)) from None
    print("大学生活动建议助手。说说你今天的情况吧，输入 q 退出。")
    while True:
        try:
            text = input("\n你：").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if text.lower() in {"q", "quit", "exit"}:
            break
        seen = len(agent.log.records)
        reply = agent.ask(text)
        for r in agent.log.records[seen:]:
            if r["event"] == "tool":
                print(f"  [工具] {r['tool']} {'成功' if r['success'] else '失败'} {r['latency_ms']} ms")
        if agent.tools.knowledge:
            print("  [知识库]", "、".join(item["title"] for item in agent.tools.knowledge))
        print(f"\n助手：{reply}")


if __name__ == "__main__":
    main()
