"""Minimal client for any OpenAI-compatible chat API. The key stays in .env or the environment."""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from typing import Any

from src.config import ROOT

TIMEOUT_S = 60
MAX_ATTEMPTS = 3


class LLMError(RuntimeError):
    pass


def load_env() -> None:
    path = ROOT / ".env"
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


class ChatClient:
    def __init__(self) -> None:
        load_env()
        self.base_url = os.environ.get("LLM_BASE_URL", "").rstrip("/")
        self.model = os.environ.get("LLM_MODEL", "")
        self._key = os.environ.get("LLM_API_KEY", "")
        try:
            self.temperature = float(os.environ.get("LLM_TEMPERATURE") or 0.7)
        except ValueError:
            raise LLMError(".env 里的 LLM_TEMPERATURE 必须是数字") from None
        self.thinking = os.environ.get("LLM_THINKING", "")
        if not (self.base_url and self.model and self._key):
            raise LLMError("还没有配置大模型：请把 .env.example 复制为 .env 并填写密钥")

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None) -> dict[str, Any]:
        """Return the assistant message. Retries timeouts, 429 and 5xx."""
        body: dict[str, Any] = {"model": self.model, "messages": messages, "temperature": self.temperature}
        if tools:
            body["tools"] = tools
        if self.thinking:
            # DeepSeek thinks by default and then rejects tool chats that do not send
            # reasoning_content back; it also ignores temperature. We turn it off.
            body["thinking"] = {"type": self.thinking}
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self._key}"},
        )
        last = ""
        for attempt in range(1, MAX_ATTEMPTS + 1):
            try:
                with urllib.request.urlopen(request, timeout=TIMEOUT_S) as resp:
                    return json.load(resp)["choices"][0]["message"]
            except urllib.error.HTTPError as exc:
                last = f"HTTP {exc.code}"
                if exc.code in (401, 403):
                    raise LLMError("大模型拒绝访问，请检查 .env 里的密钥") from None
                if exc.code == 402:
                    raise LLMError("大模型账户余额不足，请先充值") from None
                if exc.code != 429 and exc.code < 500:
                    raise LLMError(f"大模型请求被拒绝（{last}），请检查地址和模型名") from None
            except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
                last = type(exc).__name__
            if attempt < MAX_ATTEMPTS:
                time.sleep(2 ** (attempt - 1))
        raise LLMError(f"大模型暂时连不上（{last}）")
