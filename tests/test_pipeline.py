"""Automated verification tests for the Rossmann Retail Sales Regression KDD pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.data_loader import REQUIRED_STORE_COLUMNS, REQUIRED_TRAIN_COLUMNS, load_retail_dataset
from src.preprocessing import (
    PREPROCESSED_DATA_PATH,
    PREPROCESSING_SUMMARY_PATH,
    RossmannCleanerAndFeatureEngineer,
    TARGET_COL,
    filter_active_store_days,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
PLOTS_DIR = OUTPUTS_DIR / "plots"


def test_raw_dataset_schema_and_defects():
    raw_df, _ = load_retail_dataset()
    assert len(raw_df) == 1_017_209
    assert REQUIRED_TRAIN_COLUMNS.issubset(set(raw_df.columns))
    assert REQUIRED_STORE_COLUMNS.issubset(set(raw_df.columns))
    assert raw_df["CompetitionDistance"].isna().sum() > 0
    assert raw_df["Promo2SinceYear"].isna().sum() > 0
    assert (raw_df["Open"] == 0).sum() > 0


def test_kdd_cleaner_eliminates_missing_and_engineers_features():
    raw_df, _ = load_retail_dataset()
    active_sample = filter_active_store_days(raw_df).head(5000)
    X = active_sample.drop(columns=[TARGET_COL])
    y = active_sample[TARGET_COL]

    cleaner = RossmannCleanerAndFeatureEngineer()
    cleaned_X = cleaner.fit_transform(X, y)

    assert cleaned_X["CompetitionDistance"].isna().sum() == 0
    assert cleaned_X["CompetitionOpenMonths"].isna().sum() == 0
    assert cleaned_X["Promo2OpenMonths"].isna().sum() == 0
    assert set(cleaned_X["StateHoliday"].unique()).issubset({"None", "Public", "Easter", "Christmas"})
    for col in [
        "Year",
        "Month",
        "Day",
        "WeekOfYear",
        "IsWeekend",
        "CompetitionDistance_Log",
        "IsPromo2Month",
        "Store_Mean_Sales",
        "Store_DOW_Mean",
        "Store_Promo_Mean",
        "Competition_Tier",
    ]:
        assert col in cleaned_X.columns
        assert cleaned_X[col].isna().sum() == 0


def test_saved_artifacts_and_live_inference():
    assert PREPROCESSED_DATA_PATH.exists()
    assert PREPROCESSING_SUMMARY_PATH.exists()
    summary = json.loads(PREPROCESSING_SUMMARY_PATH.read_text(encoding="utf-8"))
    assert summary["total_missing_after"] == 0
    assert summary["closed_store_rows_removed"] > 0

    assert (OUTPUTS_DIR / "model_comparison.csv").exists()
    assert (OUTPUTS_DIR / "ablation_comparison.csv").exists()
    assert (OUTPUTS_DIR / "best_model.pkl").exists()

    model_comp = pd.read_csv(OUTPUTS_DIR / "model_comparison.csv")
    assert len(model_comp) == 4
    assert {"Test_R2", "Test_RMSE", "Test_MAE", "Test_MAPE_Pct"}.issubset(model_comp.columns)
    assert set(model_comp["Model"]) == {
        "Random Forest Regressor",
        "Decision Tree Regressor",
        "KNN Regressor",
        "Multiple Linear Regression",
    }
    assert float(model_comp["Test_R2"].max()) >= 0.90

    expected_plots = [
        "01_correlation_heatmap.png",
        "02_sales_by_outlet_and_mrp_tier.png",
        "03_model_comparison.png",
        "04_ablation_before_after.png",
        "05_actual_vs_predicted_and_residuals.png",
        "06_feature_importance_ranking.png",
    ]
    for plot_name in expected_plots:
        plot_path = PLOTS_DIR / plot_name
        assert plot_path.exists() and plot_path.stat().st_size > 10_000

    best_model = joblib.load(OUTPUTS_DIR / "best_model.pkl")
    sample_row = pd.DataFrame(
        [
            {
                "Store": 1,
                "DayOfWeek": 3,
                "Date": "2015-07-15",
                "Open": 1,
                "Promo": 1,
                "StateHoliday": "0",
                "SchoolHoliday": 0,
                "StoreType": "c",
                "Assortment": "a",
                "CompetitionDistance": 1270.0,
                "CompetitionOpenSinceMonth": 9.0,
                "CompetitionOpenSinceYear": 2008.0,
                "Promo2": 0,
                "Promo2SinceWeek": np.nan,
                "Promo2SinceYear": np.nan,
                "PromoInterval": np.nan,
            }
        ]
    )
    pred = float(best_model.predict(sample_row)[0])
    assert pred > 0.0
