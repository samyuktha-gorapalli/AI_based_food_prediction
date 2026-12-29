"""Loading, cleaning and feature engineering for the campus food wastage data."""

import pandas as pd

SHEET_NAMES = ["oct 25", "nov 25", "dec 25", "jan 26", "feb 26", "march 26"]

TARGET = "WASTAGE %"
# Only features that are known BEFORE the day happens (no data leakage).
FEATURES = ["MEALS PLANNED PER DAY", "month", "day_of_week", "is_weekend"]


def load_data(filepath, sheet_names=SHEET_NAMES):
    """Load every monthly sheet, drop spacer columns and summary rows, and stack them."""
    all_dfs = []
    for sheet in sheet_names:
        temp_df = pd.read_excel(filepath, sheet_name=sheet)
        temp_df = temp_df.drop(columns=[c for c in temp_df.columns if "Unnamed" in str(c)])
        temp_df = temp_df.dropna(subset=["Date"])
        all_dfs.append(temp_df)
    df = pd.concat(all_dfs, ignore_index=True)
    df["Date"] = pd.to_datetime(df["Date"])
    return df.sort_values("Date").reset_index(drop=True)


def add_calendar_features(df):
    """Features derivable from a date alone, so they work for future days too."""
    df = df.copy()
    df["month"] = df["Date"].dt.month
    df["day_of_week"] = df["Date"].dt.dayofweek
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    return df


def engineer_features(df):
    """Calendar features plus attendance_ratio (analysis only - uses actual meals)."""
    df = add_calendar_features(df)
    df["attendance_ratio"] = df["ACTUAL MEALS PER DAY"] / df["MEALS PLANNED PER DAY"]
    return df