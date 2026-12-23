"""External tool: city weather from Open-Meteo (free, no key, non-commercial use)."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

GEO_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
TIMEOUT_S = 10
MAX_ATTEMPTS = 3


class WeatherError(RuntimeError):
    """Network or service failure after all retries."""


WMO = {
    0: "晴", 1: "大致晴朗", 2: "多云", 3: "阴", 45: "雾", 48: "雾凇",
    51: "小毛毛雨", 53: "毛毛雨", 55: "较密毛毛雨", 56: "冻毛毛雨", 57: "冻毛毛雨",
    61: "小雨", 63: "中雨", 65: "大雨", 66: "冻雨", 67: "冻雨",
    71: "小雪", 73: "中雪", 75: "大雪", 77: "米雪",
    80: "小阵雨", 81: "阵雨", 82: "强阵雨", 85: "小阵雪", 86: "阵雪",
    95: "雷暴", 96: "雷暴伴冰雹", 99: "强雷暴伴冰雹",
}  # fmt: skip


def _get_json(url: str, params: dict[str, Any]) -> tuple[dict[str, Any], int]:
    """Return (payload, attempts). Retries network errors, 429 and 5xx."""
    full = f"{url}?{urllib.parse.urlencode(params)}"
    last = ""
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            with urllib.request.urlopen(full, timeout=TIMEOUT_S) as resp:
                return json.load(resp), attempt
        except urllib.error.HTTPError as exc:
            last = f"HTTP {exc.code}"
            if exc.code != 429 and exc.code < 500:
                break
        except (OSError, ValueError) as exc:
            last = type(exc).__name__
        if attempt < MAX_ATTEMPTS:
            time.sleep(0.5 * 2 ** (attempt - 1))
    raise WeatherError(f"天气服务暂时不可用（{last}）")


def _search(name: str, province: str) -> list[dict[str, Any]]:
    payload, _ = _get_json(GEO_URL, {"name": name, "count": 10, "language": "zh"})
    found = [x for x in payload.get("results") or [] if x.get("country_code") in {"CN", "HK", "MO", "TW"}]
    if province:
        found = [x for x in found if x.get("admin1", "").startswith(province[:2])]
    return sorted(found, key=lambda x: -(x.get("population") or 0))


def find_city(city: str, pinyin: str = "", province: str = "") -> dict[str, Any]:
    """Prefer a populous match. The gazetteer is patchy: some cities exist only as "X市",
    some only in pinyin, and a bare name may hit a village in another province."""
    names = [city] if city.endswith(("市", "县", "区")) else [city + "市", city]
    fallback = None
    for name in names + ([pinyin] if pinyin else []):
        for hit in _search(name, province)[:1]:
            if hit.get("population"):
                return hit
            fallback = fallback or hit
    if fallback is None:
        raise ValueError(f"没有找到城市“{city}”，请核对省份和拼音，或让用户说一个附近的地级市")
    return fallback


def get_weather(args: dict[str, Any]) -> dict[str, Any]:
    start, end = args.get("start_hour", 8), args.get("end_hour", 22)
    if end <= start:
        raise ValueError("end_hour 必须大于 start_hour")
    place = find_city(args["city"], args.get("city_pinyin", ""), args.get("province", ""))
    day = 1 if args.get("day") == "tomorrow" else 0
    payload, attempts = _get_json(
        FORECAST_URL,
        {
            "latitude": place["latitude"],
            "longitude": place["longitude"],
            "hourly": "temperature_2m,apparent_temperature,precipitation_probability,"
            "precipitation,weather_code,wind_speed_10m",
            "timezone": "Asia/Shanghai",
            "forecast_days": 2,
        },
    )
    h = payload["hourly"]
    idx = range(day * 24 + start, day * 24 + end)

    def pick(key: str) -> list[float]:
        values = [h[key][i] for i in idx if h[key][i] is not None]
        if not values:
            raise WeatherError("天气服务返回的数据不完整")
        return values

    temps, feels = pick("temperature_2m"), pick("apparent_temperature")
    return {
        "place": f"{place.get('admin1', '')} {place['name']}".strip(),
        "place_uncertain": not place.get("population"),
        "date": h["time"][day * 24][:10],
        "hours": f"{start}:00-{end}:00",
        "condition": WMO.get(int(max(pick("weather_code"))), "未知"),
        "temp_min_c": round(min(temps)),
        "temp_max_c": round(max(temps)),
        "feels_min_c": round(min(feels)),
        "feels_max_c": round(max(feels)),
        "rain_probability_pct": round(max(pick("precipitation_probability"))),
        "precipitation_mm": round(sum(pick("precipitation")), 1),
        "wind_max_kmh": round(max(pick("wind_speed_10m"))),
        "attempts": attempts,
    }
