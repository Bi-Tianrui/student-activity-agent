#!/usr/bin/env python3
"""Run one daytime-state prediction from a JSON file or the first test row."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import FEATURE_COLUMNS, PROCESSED_DIR  # noqa: E402
from src.predict import DaytimeStateTool  # noqa: E402


def main() -> None:
    if len(sys.argv) > 1:
        payload = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    else:
        row = pd.read_csv(PROCESSED_DIR / "test.csv").iloc[0]
        payload = {col: float(row[col]) for col in FEATURE_COLUMNS}
        print("using first test row")
    result = DaytimeStateTool().predict(payload)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
