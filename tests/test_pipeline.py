"""Automated verification tests for the Retail Sales Regression KDD pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd

from src.data_loader import REQUIRED_COLUMNS, load_retail_dataset
from src.preprocessing import (
    PREPROCESSED_DATA_PATH,
    PREPROCESSING_SUMMARY_PATH,
    BigMartCleanerAndFeatureEngineer,
    TARGET_COL,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
PLOTS_DIR = OUTPUTS_DIR / "plots"


def test_raw_dataset_schema_and_defects():
    raw_df, _ = load_retail_dataset()
    assert len(raw_df) == 8500
    assert REQUIRED_COLUMNS.issubset(set(raw_df.columns))
    assert raw_df["Item_Weight"].isna().sum() > 0
    assert raw_df["Outlet_Size"].isna().sum() > 0
    assert (raw_df["Item_Visibility"] == 0).sum() > 0


def test_kdd_cleaner_eliminates_missing_zeros_and_dirty_labels():
    raw_df, _ = load_retail_dataset()
    X = raw_df.drop(columns=[TARGET_COL])
    cleaner = BigMartCleanerAndFeatureEngineer()
    cleaned_X = cleaner.fit_transform(X)

    assert cleaned_X["Item_Weight"].isna().sum() == 0
    assert cleaned_X["Outlet_Size"].isna().sum() == 0
    assert (cleaned_X["Item_Visibility"] == 0).sum() == 0
    assert set(cleaned_X["Item_Fat_Content"].unique()).issubset(
        {"Low Fat", "Regular", "Non-Edible"}
    )
    assert set(cleaned_X["Item_Category"].unique()).issubset({"FD", "DR", "NC"})
    assert "Outlet_Age" in cleaned_X.columns
    assert "MRP_Tier" in cleaned_X.columns


def test_saved_artifacts_and_live_inference():
    assert PREPROCESSED_DATA_PATH.exists()
    assert PREPROCESSING_SUMMARY_PATH.exists()
    summary = json.loads(PREPROCESSING_SUMMARY_PATH.read_text(encoding="utf-8"))
    assert summary["total_missing_after"] == 0
    assert summary["zero_visibility_anomalies_after"] == 0

    assert (OUTPUTS_DIR / "model_comparison.csv").exists()
    assert (OUTPUTS_DIR / "ablation_comparison.csv").exists()
    assert (OUTPUTS_DIR / "best_model.pkl").exists()

    model_comp = pd.read_csv(OUTPUTS_DIR / "model_comparison.csv")
    assert len(model_comp) == 4
    assert {"Test_R2", "Test_RMSE", "Test_MAE", "Test_MAPE_Pct"}.issubset(model_comp.columns)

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
                "Item_Identifier": "FDX01",
                "Item_Weight": 12.5,
                "Item_Fat_Content": "Low Fat",
                "Item_Visibility": 0.06,
                "Item_Type": "Dairy",
                "Item_MRP": 160.0,
                "Outlet_Identifier": "OUT_LIVE",
                "Outlet_Establishment_Year": 1999,
                "Outlet_Size": "Medium",
                "Outlet_Location_Type": "Tier 1",
                "Outlet_Type": "Supermarket Type1",
                "Outlet_Age": 14,
                "Item_Category": "FD",
            }
        ]
    )
    pred = float(best_model.predict(sample_row)[0])
    assert pred > 0.0
