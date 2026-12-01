"""Rossmann Store Sales Dataset Loader.

Loads and merges the real-world Rossmann Store Sales dataset (`1,017,209` store-day
records across `1,115` retail stores in Germany):
- `data/rossmann_train.csv` (1,017,209 rows × 9 columns)
- `data/rossmann_store.csv` (1,115 rows × 10 columns)

Merged schema (`1,017,209` rows × `18` columns):
- Store, DayOfWeek, Date, Sales (target), Customers, Open, Promo,
  StateHoliday, SchoolHoliday
- StoreType, Assortment, CompetitionDistance, CompetitionOpenSinceMonth,
  CompetitionOpenSinceYear, Promo2, Promo2SinceWeek, Promo2SinceYear,
  PromoInterval
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_TRAIN_PATH = DATA_DIR / "rossmann_train.csv"
RAW_STORE_PATH = DATA_DIR / "rossmann_store.csv"

REQUIRED_TRAIN_COLUMNS = {
    "Store",
    "DayOfWeek",
    "Date",
    "Sales",
    "Customers",
    "Open",
    "Promo",
    "StateHoliday",
    "SchoolHoliday",
}

REQUIRED_STORE_COLUMNS = {
    "Store",
    "StoreType",
    "Assortment",
    "CompetitionDistance",
    "CompetitionOpenSinceMonth",
    "CompetitionOpenSinceYear",
    "Promo2",
    "Promo2SinceWeek",
    "Promo2SinceYear",
    "PromoInterval",
}

STORE_TYPE_DISPLAY = {
    "a": "Type A (Standard)",
    "b": "Type B (Flagship)",
    "c": "Type C (Compact)",
    "d": "Type D (Neighborhood)",
}

ASSORTMENT_DISPLAY = {
    "a": "Basic",
    "b": "Extra",
    "c": "Extended",
}

HOLIDAY_DISPLAY = {
    "None": "No Holiday",
    "Public": "Public Holiday",
    "Easter": "Easter Holiday",
    "Christmas": "Christmas",
}

DOW_DISPLAY = {
    1: "Monday",
    2: "Tuesday",
    3: "Wednesday",
    4: "Thursday",
    5: "Friday",
    6: "Saturday",
    7: "Sunday",
}


def load_retail_dataset(
    train_path: Optional[Path] = None,
    store_path: Optional[Path] = None,
) -> Tuple[pd.DataFrame, str]:
    """Load and merge Rossmann `train.csv` and `store.csv` datasets.

    Parameters
    ----------
    train_path : Path or None
        Optional custom path to `rossmann_train.csv`.
    store_path : Path or None
        Optional custom path to `rossmann_store.csv`.

    Returns
    -------
    tuple[pd.DataFrame, str]
        Merged DataFrame (`1,017,209` rows × `18` columns) and source description.
    """
    t_path = Path(train_path) if train_path is not None else RAW_TRAIN_PATH
    s_path = Path(store_path) if store_path is not None else RAW_STORE_PATH

    if not t_path.exists() or not s_path.exists():
        raise FileNotFoundError(
            f"Rossmann dataset files not found. Expected `{t_path}` and `{s_path}`."
        )

    train_df = pd.read_csv(t_path, low_memory=False)
    store_df = pd.read_csv(s_path, low_memory=False)

    missing_train = REQUIRED_TRAIN_COLUMNS - set(train_df.columns)
    if missing_train:
        raise ValueError(f"Train CSV missing required columns: {sorted(missing_train)}")

    missing_store = REQUIRED_STORE_COLUMNS - set(store_df.columns)
    if missing_store:
        raise ValueError(f"Store CSV missing required columns: {sorted(missing_store)}")

    merged_df = train_df.merge(store_df, on="Store", how="left")
    msg = (
        f"Loaded Rossmann Store Sales dataset ({len(merged_df):,} store-day rows across "
        f"{store_df['Store'].nunique():,} stores)"
    )
    return merged_df, msg


if __name__ == "__main__":
    df, message = load_retail_dataset()
    print(message)
    print("Shape:", df.shape)
    print("Missing values:\n", df.isna().sum())
    print("Closed-store rows (Open == 0):", int((df["Open"] == 0).sum()))
    print("Zero-sales open anomalies:", int(((df["Open"] == 1) & (df["Sales"] == 0)).sum()))
