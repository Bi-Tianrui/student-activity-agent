"""Shared paths, feature names, and training constants."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_XLSX = ROOT / "data" / "raw" / "中国大学生生活方式及其身心健康样例数据集.xlsx"
PROCESSED_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"
RESULT_DIR = ROOT / "results"

SEED = 42
TEST_SIZE = 0.15
VAL_SIZE = 0.15

FEATURE_COLUMNS = [
    "Sleep_PSQI_SleepQuality",
    "Sleep_PSQI_SleepLatency",
    "Sleep_PSQI_SleepDuration",
    "Sleep_PSQI_SleepEfficiency",
    "Sleep_PSQI_SleepDisturbance",
    "Sleep_PSQI_SleepMedication",
    "PA_IPAQ_Walk",
    "PA_IPAQ_Moderate",
    "PA_IPAQ_Vigorous",
    "PA_SittingTime_h",
    "PhyH_BMI",
]

LABEL_COLUMN = "Sleep_PSQI_DaytimeDysfunction"

FEATURE_LABELS_ZH = {
    "Sleep_PSQI_SleepQuality": "主观睡眠质量",
    "Sleep_PSQI_SleepLatency": "入睡时间",
    "Sleep_PSQI_SleepDuration": "睡眠时长",
    "Sleep_PSQI_SleepEfficiency": "睡眠效率",
    "Sleep_PSQI_SleepDisturbance": "睡眠障碍",
    "Sleep_PSQI_SleepMedication": "助眠药物",
    "PA_IPAQ_Walk": "近一周步行MET分钟",
    "PA_IPAQ_Moderate": "近一周中等活动MET分钟",
    "PA_IPAQ_Vigorous": "近一周剧烈活动MET分钟",
    "PA_SittingTime_h": "每日久坐小时",
    "PhyH_BMI": "BMI",
}

CLASS_NAMES = {
    0: "白天基本不受影响",
    1: "白天轻度受影响",
    2: "白天中度受影响",
    3: "白天明显受影响",
}

ACTIVITY_CEILING = {
    0: "中等活动",
    1: "轻度到中等活动",
    2: "轻度活动",
    3: "休息或很轻的活动",
}

# Inclusive bounds used by the inference tool.
FEATURE_BOUNDS = {
    "Sleep_PSQI_SleepQuality": (0, 3),
    "Sleep_PSQI_SleepLatency": (0, 3),
    "Sleep_PSQI_SleepDuration": (0, 3),
    "Sleep_PSQI_SleepEfficiency": (0, 3),
    "Sleep_PSQI_SleepDisturbance": (0, 3),
    "Sleep_PSQI_SleepMedication": (0, 3),
    "PA_IPAQ_Walk": (0, 4158),
    "PA_IPAQ_Moderate": (0, 5040),
    "PA_IPAQ_Vigorous": (0, 10080),
    "PA_SittingTime_h": (0.5, 16),
    "PhyH_BMI": (15, 40),
}

# Plausibility rules for questionnaire outliers.
HEIGHT_BOUNDS_CM = (140, 200)
WEIGHT_BOUNDS_KG = (40, 150)
BMI_BOUNDS = (15, 40)
SITTING_BOUNDS_H = (0.5, 16)

# Sleep-time repair. No raw time in bed falls between 12 and 17 hours; values above 12
# come from evening bedtimes entered on a 12-hour clock (11:30 meaning 23:30).
SLEEP_TIME_COLUMNS = ["Sleep_TimeInBed", "Sleep_SleepEfficiency"]
TIME_IN_BED_MAX_H = 12
CLOCK_SHIFT_H = 12
# Reported sleep longer than time in bed by more than this cannot be repaired.
SLEEP_EXCESS_MAX_H = 2

# Cross-check fields used only to flag contradictory daytime-state labels.
# PHQ items in this file are coded 1-4, where 1 means not at all.
LABEL_CHECK_COLUMNS = [
    "Sleep_PSQI_GlobalScore",
    "PhyH_HealthStatus",
    "Psy_PHQ4",
    "Psy_Depression",
]
SEVERE_DAYTIME = 3
NONE_DAYTIME = 0
PSQI_GOOD_MAX = 5
PSQI_VERY_POOR_MIN = 10
PHQ4_NOT_TIRED = 1
PHQ4_RARELY_TIRED_MAX = 2
PHQ4_OFTEN_TIRED_MIN = 3
DEPRESSION_MINIMAL_MAX = 4
HEALTH_GOOD = 1
HEALTH_UNHEALTHY = 3

DATA_DOI = "https://doi.org/10.57760/sciencedb.psych.00696"
DATA_FILE_ID = "7f8410637b6f499bffc6db51b0c13b94"
DATA_DOWNLOAD_URL = f"https://china.scidb.cn/download?fileId={DATA_FILE_ID}"
