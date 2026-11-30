import numpy as np
import pandas as pd

from src.config import DATE_COL, CLOSE_COL, TARGET


def make_target(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df[DATE_COL] = pd.to_datetime(df[DATE_COL])
    df[CLOSE_COL] = pd.to_datetime(df[CLOSE_COL])
    df["Diff"] = df[CLOSE_COL] - df[DATE_COL]
    df = df[df["Diff"].dt.total_seconds() > 150].copy()
    df[TARGET] = np.where(df["Diff"].dt.days > 0, 0, 1)
    df["hour"] = df[DATE_COL].dt.hour
    df["weekday"] = df[DATE_COL].dt.day_name()
    return df.sort_values([DATE_COL, "unique_key"]).reset_index(drop=True)