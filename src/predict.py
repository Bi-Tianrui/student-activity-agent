"""Load the trained daytime model and run one prediction."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import torch

from src.config import (
    ACTIVITY_CEILING,
    CLASS_NAMES,
    FEATURE_BOUNDS,
    FEATURE_COLUMNS,
    FEATURE_LABELS_ZH,
    MODEL_DIR,
)
from src.model import DaytimeMLP


class DaytimeStateTool:
    def __init__(self) -> None:
        checkpoint = torch.load(MODEL_DIR / "daytime_mlp.pt", map_location="cpu", weights_only=False)
        scaler = json.loads((MODEL_DIR / "scaler.json").read_text(encoding="utf-8"))
        self.feature_columns = list(checkpoint["feature_columns"])
        self.mean = np.array(scaler["mean"], dtype=np.float32)
        self.scale = np.array(scaler["scale"], dtype=np.float32)
        self.model = DaytimeMLP(
            n_features=int(checkpoint["n_features"]),
            n_classes=int(checkpoint["n_classes"]),
        )
        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.eval()

    def validate(self, payload: dict[str, Any]) -> dict[str, float]:
        missing = [col for col in FEATURE_COLUMNS if col not in payload]
        if missing:
            raise ValueError(f"缺少字段: {missing}")
        values = {}
        for col in FEATURE_COLUMNS:
            try:
                value = float(payload[col])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{FEATURE_LABELS_ZH[col]} 不是有效数字") from exc
            low, high = FEATURE_BOUNDS[col]
            if value < low or value > high:
                raise ValueError(f"{FEATURE_LABELS_ZH[col]} 超出范围 [{low}, {high}]")
            values[col] = value
        return values

    def predict(self, payload: dict[str, Any]) -> dict[str, Any]:
        values = self.validate(payload)
        x = np.array([[values[col] for col in self.feature_columns]], dtype=np.float32)
        x = (x - self.mean) / np.where(self.scale == 0, 1.0, self.scale)
        with torch.no_grad():
            logits = self.model(torch.from_numpy(x.astype(np.float32)))
            probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
        klass = int(probs.argmax())
        return {
            "daytime_dysfunction": klass,
            "label": CLASS_NAMES[klass],
            "activity_ceiling": ACTIVITY_CEILING[klass],
            "probabilities": {str(i): float(probs[i]) for i in range(4)},
            "inputs": values,
        }


def predict_daytime_state(payload: dict[str, Any]) -> dict[str, Any]:
    return DaytimeStateTool().predict(payload)
