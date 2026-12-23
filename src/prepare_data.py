#!/usr/bin/env python3
"""Clean the questionnaire table and write train/val/test splits."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import (  # noqa: E402
    BMI_BOUNDS,
    CLOCK_SHIFT_H,
    DEPRESSION_MINIMAL_MAX,
    FEATURE_BOUNDS,
    FEATURE_COLUMNS,
    HEALTH_GOOD,
    HEALTH_UNHEALTHY,
    HEIGHT_BOUNDS_CM,
    LABEL_CHECK_COLUMNS,
    LABEL_COLUMN,
    NONE_DAYTIME,
    PHQ4_NOT_TIRED,
    PHQ4_OFTEN_TIRED_MIN,
    PHQ4_RARELY_TIRED_MAX,
    PROCESSED_DIR,
    PSQI_GOOD_MAX,
    PSQI_VERY_POOR_MIN,
    RAW_XLSX,
    SEED,
    SEVERE_DAYTIME,
    SITTING_BOUNDS_H,
    SLEEP_EXCESS_MAX_H,
    SLEEP_TIME_COLUMNS,
    TEST_SIZE,
    TIME_IN_BED_MAX_H,
    VAL_SIZE,
    WEIGHT_BOUNDS_KG,
)


def load_raw() -> pd.DataFrame:
    if not RAW_XLSX.exists():
        raise FileNotFoundError(f"missing raw data: {RAW_XLSX}")
    return pd.read_excel(RAW_XLSX)


def efficiency_component(efficiency_pct: pd.Series) -> np.ndarray:
    """Standard PSQI scoring: >=85% is 0, 75-84% is 1, 65-74% is 2, below 65% is 3."""
    pct = efficiency_pct.round(6)
    return np.select([pct >= 85, pct >= 75, pct >= 65], [0, 1, 2], default=3)


def repair_sleep(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Undo the 12-hour clock error, then rescore sleep efficiency and the PSQI total."""
    out = df.copy()
    bed_raw = df["Sleep_TimeInBed"]
    sleep_hours = df["Sleep_SleepEfficiency"] * bed_raw / 100
    shifted = bed_raw > TIME_IN_BED_MAX_H
    bed = bed_raw.where(~shifted, bed_raw - CLOCK_SHIFT_H)
    efficiency = sleep_hours / bed * 100
    old = df["Sleep_PSQI_SleepEfficiency"]
    new = pd.Series(efficiency_component(efficiency), index=df.index)

    out["Sleep_TimeInBed"] = bed
    out["Sleep_SleepEfficiency"] = efficiency
    out["Sleep_PSQI_SleepEfficiency"] = new
    out["Sleep_PSQI_GlobalScore"] = df["Sleep_PSQI_GlobalScore"] - old + new

    log = pd.DataFrame(
        {
            "excel_row": df.index + 2,
            "sleep_hours": sleep_hours.round(2),
            "time_in_bed_raw": bed_raw.round(2),
            "time_in_bed_fixed": bed.round(2),
            "efficiency_component_raw": old,
            "efficiency_component_fixed": new,
            "psqi_total_raw": df["Sleep_PSQI_GlobalScore"],
            "psqi_total_fixed": out["Sleep_PSQI_GlobalScore"],
        }
    )
    return out, log.loc[shifted].reset_index(drop=True)


def _flag_outliers(df: pd.DataFrame) -> pd.DataFrame:
    flags = pd.DataFrame(index=df.index)
    flags["height_implausible"] = (df["PhyH_Height_cm"] < HEIGHT_BOUNDS_CM[0]) | (
        df["PhyH_Height_cm"] > HEIGHT_BOUNDS_CM[1]
    )
    flags["weight_implausible"] = (df["PhyH_Weight_kg"] < WEIGHT_BOUNDS_KG[0]) | (
        df["PhyH_Weight_kg"] > WEIGHT_BOUNDS_KG[1]
    )
    flags["bmi_outlier"] = (df["PhyH_BMI"] < BMI_BOUNDS[0]) | (df["PhyH_BMI"] > BMI_BOUNDS[1])
    flags["sitting_outlier"] = (df["PA_SittingTime_h"] < SITTING_BOUNDS_H[0]) | (
        df["PA_SittingTime_h"] > SITTING_BOUNDS_H[1]
    )
    sleep_hours = df["Sleep_SleepEfficiency"] * df["Sleep_TimeInBed"] / 100
    flags["sleep_longer_than_bed"] = sleep_hours - df["Sleep_TimeInBed"] > SLEEP_EXCESS_MAX_H + 1e-6
    flags["any_outlier"] = flags.any(axis=1)
    return flags


def _flag_label_conflicts(df: pd.DataFrame) -> pd.DataFrame:
    flags = pd.DataFrame(index=df.index)
    flags["severe_but_well"] = (
        (df[LABEL_COLUMN] == SEVERE_DAYTIME)
        & (df["Psy_PHQ4"] == PHQ4_NOT_TIRED)
        & (df["Psy_Depression"] <= DEPRESSION_MINIMAL_MAX)
        & (df["PhyH_HealthStatus"] == HEALTH_GOOD)
    )
    flags["severe_but_sleep_good"] = (
        (df[LABEL_COLUMN] == SEVERE_DAYTIME)
        & (df["Sleep_PSQI_GlobalScore"] <= PSQI_GOOD_MAX)
        & (df["Psy_PHQ4"] <= PHQ4_RARELY_TIRED_MAX)
        & (df["Psy_Depression"] <= DEPRESSION_MINIMAL_MAX)
    )
    flags["none_but_impaired"] = (df[LABEL_COLUMN] == NONE_DAYTIME) & (
        (df["Sleep_PSQI_GlobalScore"] >= PSQI_VERY_POOR_MIN)
        | (df["Psy_PHQ4"] >= PHQ4_OFTEN_TIRED_MIN)
        | (df["PhyH_HealthStatus"] == HEALTH_UNHEALTHY)
    )
    flags["any_label_conflict"] = flags.any(axis=1)
    return flags


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    report = {
        "raw_rows": int(len(df)),
        "raw_cols": int(df.shape[1]),
        "sleep_fields_used_only_for_repair": [
            "Sleep_TimeInBed",
            "Sleep_SleepEfficiency",
        ],
        "unused_sensitive_or_leaky_fields": [
            "Sleep_PSQI_GlobalScore",
            "Sleep_PSQI_DaytimeDysfunction",
            "Psy_Anxiety",
            "Psy_Depression",
            "Psy_PHQ9",
        ],
        "kept_as_valid_extremes": [
            "PSQI component scores of 0 or 3",
            "IPAQ values at the official truncation caps",
        ],
        "outlier_rules": {
            "height_cm": list(HEIGHT_BOUNDS_CM),
            "weight_kg": list(WEIGHT_BOUNDS_KG),
            "bmi": list(BMI_BOUNDS),
            "sitting_hours": list(SITTING_BOUNDS_H),
            "sleep_minus_time_in_bed_max_hours": SLEEP_EXCESS_MAX_H,
        },
        "sleep_repair_rule": "time in bed > 12 h: subtract 12 h, then rescore efficiency component and PSQI total",
        "label_conflict_rules": {
            "severe_but_well": "daytime=3, PHQ tired item=1, depression<=4, health=good",
            "severe_but_sleep_good": "daytime=3, repaired PSQI total<=5, PHQ tired item<=2, depression<=4",
            "none_but_impaired": "daytime=0 and (repaired PSQI total>=10 or PHQ tired item>=3 or health=unhealthy)",
        },
    }

    needed = FEATURE_COLUMNS + [LABEL_COLUMN, "PhyH_Height_cm", "PhyH_Weight_kg"]
    needed += LABEL_CHECK_COLUMNS + SLEEP_TIME_COLUMNS
    missing_features = [c for c in needed if c not in df.columns]
    if missing_features:
        raise ValueError(f"missing columns: {missing_features}")

    work = df[needed].copy()
    before = len(work)
    work = work.dropna()
    report["dropped_missing_model_rows"] = int(before - len(work))

    work, sleep_log = repair_sleep(work)
    report["sleep_repaired_rows"] = int(len(sleep_log))
    report["efficiency_component_changed_rows"] = int(
        (sleep_log["efficiency_component_raw"] != sleep_log["efficiency_component_fixed"]).sum()
    )

    flags = _flag_outliers(work)
    report["outlier_counts"] = {col: int(flags[col].sum()) for col in flags.columns}
    dropped = work.loc[flags["any_outlier"]].copy()
    for col in flags.columns:
        dropped[col] = flags.loc[flags["any_outlier"], col].astype(int)
    work = work.loc[~flags["any_outlier"]].copy()

    label_flags = _flag_label_conflicts(work)
    report["label_conflict_counts"] = {col: int(label_flags[col].sum()) for col in label_flags.columns}
    dropped_labels = work.loc[label_flags["any_label_conflict"]].copy()
    for col in label_flags.columns:
        dropped_labels[col] = label_flags.loc[label_flags["any_label_conflict"], col].astype(int)
    work = work.loc[~label_flags["any_label_conflict"]].copy()

    out_of_range = pd.Series(False, index=work.index)
    for col, (low, high) in FEATURE_BOUNDS.items():
        out_of_range |= (work[col] < low) | (work[col] > high)
    out_of_range |= ~work[LABEL_COLUMN].isin([0, 1, 2, 3])
    report["dropped_out_of_range_rows"] = int(out_of_range.sum())
    work = work.loc[~out_of_range, FEATURE_COLUMNS + [LABEL_COLUMN]].reset_index(drop=True)

    for col in FEATURE_COLUMNS:
        work[col] = work[col].astype(float)
    work[LABEL_COLUMN] = work[LABEL_COLUMN].astype(int)

    report["dropped_outlier_rows"] = int(len(dropped))
    report["dropped_label_conflict_rows"] = int(len(dropped_labels))
    report["clean_rows"] = int(len(work))
    report["label_counts"] = {
        str(k): int(v) for k, v in work[LABEL_COLUMN].value_counts().sort_index().items()
    }
    report["feature_summary"] = {
        col: {
            "min": float(work[col].min()),
            "max": float(work[col].max()),
            "mean": float(work[col].mean()),
        }
        for col in FEATURE_COLUMNS
    }
    return (
        work,
        report,
        dropped.reset_index(drop=True),
        dropped_labels.reset_index(drop=True),
        sleep_log,
    )


def split(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    train_val, test = train_test_split(
        df,
        test_size=TEST_SIZE,
        random_state=SEED,
        stratify=df[LABEL_COLUMN],
    )
    relative_val = VAL_SIZE / (1.0 - TEST_SIZE)
    train, val = train_test_split(
        train_val,
        test_size=relative_val,
        random_state=SEED,
        stratify=train_val[LABEL_COLUMN],
    )
    return {
        "train": train.reset_index(drop=True),
        "val": val.reset_index(drop=True),
        "test": test.reset_index(drop=True),
    }


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    raw = load_raw()
    clean_df, report, dropped, dropped_labels, sleep_log = clean(raw)
    parts = split(clean_df)

    clean_df.to_csv(PROCESSED_DIR / "clean.csv", index=False)
    dropped.to_csv(PROCESSED_DIR / "dropped_outliers.csv", index=False)
    dropped_labels.to_csv(PROCESSED_DIR / "dropped_label_conflicts.csv", index=False)
    sleep_log.to_csv(PROCESSED_DIR / "repaired_sleep.csv", index=False)
    for name, part in parts.items():
        part.to_csv(PROCESSED_DIR / f"{name}.csv", index=False)
        report[f"{name}_rows"] = int(len(part))
        report[f"{name}_label_counts"] = {
            str(k): int(v) for k, v in part[LABEL_COLUMN].value_counts().sort_index().items()
        }

    report_path = PROCESSED_DIR / "clean_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"wrote cleaned tables to {PROCESSED_DIR}")


if __name__ == "__main__":
    main()
