"""Turn everyday answers into the 11 questionnaire inputs and run the self-built model.

The LLM only passes what the user said (hours, minutes, days). Scoring is done here so
that it matches the training data and cannot be invented by the LLM.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from src.config import FEATURE_COLUMNS, FEATURE_LABELS_ZH
from src.predict import DaytimeStateTool
from src.prepare_data import efficiency_component

MET = {"walk": 3.3, "moderate": 4.0, "vigorous": 8.0}
IPAQ_MAX_MINUTES_PER_DAY = 180

# Training-set medians, used only when the user did not give an optional item.
# Every value filled in this way is reported in "assumed".
DEFAULTS = {
    "Sleep_PSQI_SleepLatency": 1,
    "Sleep_PSQI_SleepEfficiency": 0,
    "Sleep_PSQI_SleepDisturbance": 1,
    "Sleep_PSQI_SleepMedication": 0,
    "PA_IPAQ_Walk": 693,
    "PA_IPAQ_Moderate": 0,
    "PA_IPAQ_Vigorous": 0,
    "PA_SittingTime_h": 6,
    "PhyH_BMI": 20.8,
}

_model: DaytimeStateTool | None = None


def _get_model() -> DaytimeStateTool:
    global _model
    if _model is None:
        _model = DaytimeStateTool()
    return _model


def duration_component(hours: float) -> int:
    """Boundaries follow the dataset: 7 h scores 1, 6 h scores 2, 5 h scores 3."""
    if hours > 7:
        return 0
    if hours > 6:
        return 1
    if hours > 5:
        return 2
    return 3


def latency_component(minutes: float) -> int:
    if minutes <= 15:
        return 0
    if minutes <= 30:
        return 1
    if minutes <= 60:
        return 2
    return 3


def build_features(args: dict[str, Any]) -> tuple[dict[str, float], list[str]]:
    sleep_h = args["sleep_hours"]
    values: dict[str, float] = {
        "Sleep_PSQI_SleepQuality": args["sleep_quality"],
        "Sleep_PSQI_SleepDuration": duration_component(sleep_h),
    }

    bed_h = args.get("time_in_bed_hours")
    if bed_h is not None:
        if sleep_h - bed_h > 2:
            raise ValueError("睡眠时长比在床时间长 2 小时以上，请向用户核对")
        pct = pd.Series([sleep_h / bed_h * 100])
        values["Sleep_PSQI_SleepEfficiency"] = int(efficiency_component(pct)[0])
    if args.get("sleep_latency_minutes") is not None:
        values["Sleep_PSQI_SleepLatency"] = latency_component(args["sleep_latency_minutes"])
    if args.get("sleep_disturbance") is not None:
        values["Sleep_PSQI_SleepDisturbance"] = args["sleep_disturbance"]
    if args.get("sleep_medication") is not None:
        values["Sleep_PSQI_SleepMedication"] = args["sleep_medication"]

    for kind, column in (
        ("walk", "PA_IPAQ_Walk"),
        ("moderate", "PA_IPAQ_Moderate"),
        ("vigorous", "PA_IPAQ_Vigorous"),
    ):
        days = args.get(f"{kind}_days")
        minutes = args.get(f"{kind}_minutes_per_day")
        if days == 0:
            values[column] = 0
        elif days is not None and minutes is not None:
            values[column] = MET[kind] * min(minutes, IPAQ_MAX_MINUTES_PER_DAY) * days
    if args.get("sitting_hours") is not None:
        values["PA_SittingTime_h"] = args["sitting_hours"]
    if args.get("height_cm") is not None and args.get("weight_kg") is not None:
        values["PhyH_BMI"] = args["weight_kg"] / (args["height_cm"] / 100) ** 2

    assumed = [col for col in FEATURE_COLUMNS if col not in values]
    for col in assumed:
        values[col] = DEFAULTS[col]
    return values, [FEATURE_LABELS_ZH[col] for col in assumed]


def estimate_daytime_state(args: dict[str, Any]) -> dict[str, Any]:
    features, assumed = build_features(args)
    result = _get_model().predict(features)
    probs = result["probabilities"]
    return {
        "state": result["daytime_dysfunction"],
        "label": result["label"],
        "probabilities": {k: round(v, 2) for k, v in probs.items()},
        "uncertain": max(probs.values()) < 0.45,
        "assumed": assumed,
        "note": "模型按近一个月睡眠和近一周活动估计，常有一档误差；用户自己说很累时以用户感受为准。",
    }
