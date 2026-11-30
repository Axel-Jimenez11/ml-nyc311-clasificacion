from pathlib import Path

SEED = 42
ROOT = Path(__file__).resolve().parent.parent

API = "https://data.cityofnewyork.us/resource/erm2-nwe9.json"
COLUMNS = ["unique_key", "created_date", "closed_date", "complaint_type",
           "borough", "open_data_channel_type", "location_type"]
START_DATE = "2025-01-01"
END_DATE = "2025-02-01"
QUERY = {
    "$select": ",".join(COLUMNS),
    "$where": f"created_date >= '{START_DATE}T00:00:00' AND "
              f"created_date < '{END_DATE}T00:00:00' AND unique_key like '%0'",
    "$order": "created_date ASC, unique_key ASC",
}
CACHE = ROOT / "data" / "nyc311_enero2025.json"

DATE_COL = "created_date"
CLOSE_COL = "closed_date"
CAT_FEATURES = ["complaint_type", "borough", "open_data_channel_type", "location_type", "weekday"]
NUM_FEATURES = ["hour"]
TARGET = "P_24h"

TEST_DAYS = 7
VALID_DAYS = 5
N_SPLITS = 3
GAP_HOURS = 24

MAIN_METRIC = "roc_auc"
METRICS = ["accuracy", "precision", "recall", "f1", "roc_auc"]

REPORTS_DIR = ROOT / "reports"
MODELS_DIR = ROOT / "models"