"""KDD & Data Mining Preprocessing Pipeline for BigMart Retail Sales.

Implements modular, documented preprocessing stages aligned with KDD & Data Mining
concepts and encapsulated inside leak-free scikit-learn transformers:
1. Data Cleaning:
   - Impute missing `Item_Weight` using `Item_Identifier` group mean
     (falling back to `Item_Type` mean, then global mean).
   - Impute missing `Outlet_Size` using `Outlet_Type` mode.
   - Standardize inconsistent `Item_Fat_Content` labels ("LF", "low fat" -> "Low Fat";
     "reg" -> "Regular"; non-consumable "NC" -> "Non-Edible").
   - Fix zero-value anomalies in `Item_Visibility` by imputing zeros with item-group
     mean visibility (`Item_Identifier` -> `Item_Type` -> global).
2. Feature Engineering & Transformation:
   - Derive `Outlet_Age` from `Outlet_Establishment_Year` (reference year 2013).
   - Extract `Item_Category` prefix (`FD`, `DR`, `NC`) from `Item_Identifier`.
   - Apply `OneHotEncoder` to categorical attributes and `StandardScaler` to numeric features.
3. Data Discretization (Exploratory):
   - Create `MRP_Tier` (`Low`, `Medium`, `High`, `Very High`) for exploratory grouping.
4. Feature Selection (Data Reduction):
   - Rank features using `f_regression` and `mutual_info_regression`, and apply
     `SelectKBest(f_regression)` inside the modeling pipeline.
5. Reporting:
   - Save `data/preprocessing_summary.json` and `data/preprocessed_sales.csv`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import SelectKBest, f_regression, mutual_info_regression
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
PREPROCESSED_DATA_PATH = DATA_DIR / "preprocessed_sales.csv"
PREPROCESSING_SUMMARY_PATH = DATA_DIR / "preprocessing_summary.json"

TARGET_COL = "Item_Outlet_Sales"
REFERENCE_YEAR = 2013

NUMERIC_FEATURES = ["Item_Weight", "Item_Visibility", "Item_MRP", "Outlet_Age"]
CATEGORICAL_FEATURES = [
    "Item_Fat_Content",
    "Item_Type",
    "Item_Category",
    "Outlet_Size",
    "Outlet_Location_Type",
    "Outlet_Type",
]

MRP_BINS = [0.0, 70.0, 136.0, 203.0, 350.0]
MRP_LABELS = ["Low", "Medium", "High", "Very High"]

FAT_CONTENT_MAP = {
    "LF": "Low Fat",
    "low fat": "Low Fat",
    "Low Fat": "Low Fat",
    "reg": "Regular",
    "Regular": "Regular",
    "Non-Edible": "Non-Edible",
}


class BigMartCleanerAndFeatureEngineer(BaseEstimator, TransformerMixin):
    """Leak-free KDD Data Cleaning & Feature Engineering Transformer.

    Learns group-level imputation statistics (`Item_Weight` by `Item_Identifier`/
    `Item_Type`, `Outlet_Size` by `Outlet_Type` mode, and `Item_Visibility` mean
    for zero-value anomalies) strictly during `fit()` on training data.
    """

    def __init__(self, reference_year: int = REFERENCE_YEAR):
        self.reference_year = reference_year

    @staticmethod
    def _standardize_fat_content(df: pd.DataFrame) -> pd.Series:
        series = df["Item_Fat_Content"].astype(str).str.strip()
        standardized = series.replace(FAT_CONTENT_MAP)
        # Fallback normalization for unexpected casing
        lower_map = {"lf": "Low Fat", "low fat": "Low Fat", "reg": "Regular", "regular": "Regular"}
        standardized = standardized.apply(lambda v: lower_map.get(v.lower(), v))
        if "Item_Category" in df.columns:
            standardized = np.where(df["Item_Category"] == "NC", "Non-Edible", standardized)
        return pd.Series(standardized, index=df.index)

    @staticmethod
    def _extract_item_category(df: pd.DataFrame) -> pd.Series:
        if "Item_Category" in df.columns and df["Item_Category"].notna().all():
            return df["Item_Category"].astype(str).str.strip().str.upper()
        if "Item_Identifier" in df.columns:
            prefixes = df["Item_Identifier"].astype(str).str.strip().str[:2].str.upper()
            return prefixes.where(prefixes.isin(["FD", "DR", "NC"]), "FD")
        return pd.Series("FD", index=df.index)

    def fit(self, X: pd.DataFrame, y=None):  # noqa: D102
        df = X.copy()
        df["Item_Category"] = self._extract_item_category(df)

        # 1. Item_Weight group means: Item_Identifier -> Item_Type -> Global
        weights = pd.to_numeric(df["Item_Weight"], errors="coerce")
        self.global_weight_mean_ = float(weights.mean())
        self.weight_by_type_: Dict[str, float] = (
            df.assign(_w=weights).groupby("Item_Type")["_w"].mean().dropna().to_dict()
        )
        if "Item_Identifier" in df.columns:
            self.weight_by_item_: Dict[str, float] = (
                df.assign(_w=weights).groupby("Item_Identifier")["_w"].mean().dropna().to_dict()
            )
        else:
            self.weight_by_item_ = {}

        # 2. Outlet_Size mode by Outlet_Type -> Global mode
        valid_sizes = df["Outlet_Size"].dropna()
        self.global_outlet_size_mode_ = (
            str(valid_sizes.mode().iloc[0]) if not valid_sizes.empty else "Medium"
        )
        self.size_by_outlet_type_: Dict[str, str] = {}
        for otype, grp in df.groupby("Outlet_Type"):
            modes = grp["Outlet_Size"].dropna().mode()
            self.size_by_outlet_type_[str(otype)] = (
                str(modes.iloc[0]) if not modes.empty else self.global_outlet_size_mode_
            )

        # 3. Item_Visibility non-zero group means: Item_Identifier -> Item_Type -> Global
        vis = pd.to_numeric(df["Item_Visibility"], errors="coerce").replace(0.0, np.nan)
        self.global_vis_mean_ = float(vis.mean()) if not vis.dropna().empty else 0.065
        self.vis_by_type_: Dict[str, float] = (
            df.assign(_v=vis).groupby("Item_Type")["_v"].mean().dropna().to_dict()
        )
        if "Item_Identifier" in df.columns:
            self.vis_by_item_: Dict[str, float] = (
                df.assign(_v=vis).groupby("Item_Identifier")["_v"].mean().dropna().to_dict()
            )
        else:
            self.vis_by_item_ = {}

        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:  # noqa: D102
        df = X.copy()

        # Feature Engineering: broad Item_Category (FD, DR, NC)
        df["Item_Category"] = self._extract_item_category(df)

        # Standardize inconsistent Item_Fat_Content labels
        df["Item_Fat_Content"] = self._standardize_fat_content(df)

        # Feature Engineering: Outlet_Age from Outlet_Establishment_Year (or keep if supplied)
        if "Outlet_Age" not in df.columns or df["Outlet_Age"].isna().any():
            years = pd.to_numeric(df["Outlet_Establishment_Year"], errors="coerce").fillna(1999)
            df["Outlet_Age"] = float(self.reference_year) - years
        else:
            df["Outlet_Age"] = pd.to_numeric(df["Outlet_Age"], errors="coerce")

        # Impute missing Item_Weight by Item_Identifier -> Item_Type -> Global mean
        weights = pd.to_numeric(df["Item_Weight"], errors="coerce")
        missing_w = weights.isna()
        if missing_w.any():
            item_lookup = (
                df.loc[missing_w, "Item_Identifier"].map(self.weight_by_item_)
                if "Item_Identifier" in df.columns
                else pd.Series(np.nan, index=df.index[missing_w])
            )
            type_lookup = df.loc[missing_w, "Item_Type"].map(self.weight_by_type_)
            weights.loc[missing_w] = (
                item_lookup.fillna(type_lookup).fillna(self.global_weight_mean_)
            )
        df["Item_Weight"] = weights

        # Impute missing Outlet_Size by Outlet_Type mode -> Global mode
        missing_size = df["Outlet_Size"].isna()
        if missing_size.any():
            df.loc[missing_size, "Outlet_Size"] = (
                df.loc[missing_size, "Outlet_Type"]
                .map(self.size_by_outlet_type_)
                .fillna(self.global_outlet_size_mode_)
            )

        # Fix zero-value anomalies in Item_Visibility
        vis = pd.to_numeric(df["Item_Visibility"], errors="coerce").replace(0.0, np.nan)
        missing_vis = vis.isna()
        if missing_vis.any():
            vis_item_lookup = (
                df.loc[missing_vis, "Item_Identifier"].map(self.vis_by_item_)
                if "Item_Identifier" in df.columns
                else pd.Series(np.nan, index=df.index[missing_vis])
            )
            vis_type_lookup = df.loc[missing_vis, "Item_Type"].map(self.vis_by_type_)
            vis.loc[missing_vis] = (
                vis_item_lookup.fillna(vis_type_lookup).fillna(self.global_vis_mean_)
            )
        df["Item_Visibility"] = vis

        # Exploratory Discretization: MRP_Tier
        df["MRP_Tier"] = pd.cut(
            pd.to_numeric(df["Item_MRP"], errors="coerce"),
            bins=MRP_BINS,
            labels=MRP_LABELS,
            include_lowest=True,
        ).astype(str)

        return df


def build_kdd_preprocessor(k_best: Optional[int] = 16) -> Pipeline:
    """Build the full KDD preprocessing, encoding, scaling, and feature-selection pipeline.

    Parameters
    ----------
    k_best : int or None, default=16
        Number of top predictors to retain via `SelectKBest(f_regression)`.
        Pass `None` or `'all'` to retain all transformed features.
    """
    encoder_scaler = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    steps = [
        ("clean_and_engineer", BigMartCleanerAndFeatureEngineer()),
        ("encode_and_scale", encoder_scaler),
    ]
    if k_best is not None:
        steps.append(("feature_selection", SelectKBest(score_func=f_regression, k=k_best)))

    return Pipeline(steps=steps)


def build_minimal_raw_preprocessor() -> ColumnTransformer:
    """Build a naive minimal baseline preprocessor for before-vs-after ablation.

    Represents minimal baseline cleaning without KDD domain knowledge:
    - Uses raw columns only (no `Outlet_Age`, no `Item_Category` extraction)
    - Leaves zero-value `Item_Visibility` anomalies uncorrected
    - Leaves inconsistent `Item_Fat_Content` labels ("LF", "low fat", "reg") unstandardized
    - Uses naive global mean/mode imputation instead of group-aware imputation
    - No `StandardScaler` and no `SelectKBest` feature selection
    """
    raw_numeric = [
        "Item_Weight",
        "Item_Visibility",
        "Item_MRP",
        "Outlet_Establishment_Year",
    ]
    raw_categorical = [
        "Item_Fat_Content",
        "Item_Type",
        "Outlet_Identifier",
        "Outlet_Size",
        "Outlet_Location_Type",
        "Outlet_Type",
    ]

    return ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="mean"), raw_numeric),
            (
                "cat",
                Pipeline(
                    steps=[
                        ("impute", SimpleImputer(strategy="most_frequent")),
                        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                raw_categorical,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def compute_feature_rankings(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    k_best: int = 16,
    random_state: int = 42,
) -> pd.DataFrame:
    """Rank all encoded features using both F-regression and Mutual Information."""
    prep_all = build_kdd_preprocessor(k_best=None)
    X_trans = prep_all.fit_transform(X_train, y_train)
    feature_names = list(prep_all.named_steps["encode_and_scale"].get_feature_names_out())

    f_scores, p_values = f_regression(X_trans, y_train)
    mi_scores = mutual_info_regression(X_trans, y_train, random_state=random_state)

    selector = SelectKBest(score_func=f_regression, k=min(k_best, len(feature_names)))
    selector.fit(X_trans, y_train)
    selected_mask = selector.get_support()

    rankings = pd.DataFrame(
        {
            "Feature": feature_names,
            "F_Score": np.round(f_scores, 3),
            "P_Value": np.round(p_values, 6),
            "Mutual_Info": np.round(mi_scores, 4),
            "Selected_TopK": selected_mask,
        }
    ).sort_values(by="F_Score", ascending=False).reset_index(drop=True)

    return rankings


def run_preprocessing_and_save_summary(
    raw_df: pd.DataFrame,
    k_best: int = 16,
    preprocessed_path: Path = PREPROCESSED_DATA_PATH,
    summary_path: Path = PREPROCESSING_SUMMARY_PATH,
) -> Tuple[pd.DataFrame, Dict]:
    """Run KDD preprocessing on the full dataset for inspection and save summary JSON."""
    feature_cols = [c for c in raw_df.columns if c != TARGET_COL]
    X = raw_df[feature_cols]
    y = raw_df[TARGET_COL]

    # Audit before cleaning
    raw_shape = list(raw_df.shape)
    missing_before = {col: int(cnt) for col, cnt in raw_df.isna().sum().items() if cnt > 0}
    total_missing_before = int(raw_df.isna().sum().sum())
    zero_visibility_before = int((raw_df["Item_Visibility"] == 0).sum())
    fat_labels_before = {
        str(k): int(v) for k, v in raw_df["Item_Fat_Content"].value_counts(dropna=False).items()
    }

    # Apply cleaner + feature engineer
    cleaner = BigMartCleanerAndFeatureEngineer()
    cleaned_X = cleaner.fit_transform(X)
    cleaned_df = cleaned_X.copy()
    cleaned_df[TARGET_COL] = y.values

    # Audit after cleaning
    missing_after = {col: int(cnt) for col, cnt in cleaned_df.isna().sum().items() if cnt > 0}
    total_missing_after = int(cleaned_df.isna().sum().sum())
    zero_visibility_after = int((cleaned_df["Item_Visibility"] == 0).sum())
    fat_labels_after = {
        str(k): int(v) for k, v in cleaned_df["Item_Fat_Content"].value_counts().items()
    }
    mrp_tier_dist = {
        str(k): int(v) for k, v in cleaned_df["MRP_Tier"].value_counts().items()
    }

    # Feature selection rankings
    rankings = compute_feature_rankings(X, y, k_best=k_best)
    selected_features = rankings.loc[rankings["Selected_TopK"], "Feature"].tolist()

    preprocessed_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned_df.to_csv(preprocessed_path, index=False)

    summary = {
        "before_shape": raw_shape,
        "after_cleaned_shape": list(cleaned_df.shape),
        "encoded_feature_count": int(len(rankings)),
        "selected_feature_count": int(len(selected_features)),
        "missing_values_before": missing_before,
        "total_missing_before": total_missing_before,
        "missing_values_after": missing_after,
        "total_missing_after": total_missing_after,
        "zero_visibility_anomalies_before": zero_visibility_before,
        "zero_visibility_anomalies_after": zero_visibility_after,
        "fat_content_labels_before": fat_labels_before,
        "fat_content_labels_after": fat_labels_after,
        "engineered_features": ["Outlet_Age", "Item_Category", "MRP_Tier"],
        "mrp_tier_distribution": mrp_tier_dist,
        "selected_features_top_k": selected_features,
        "top_10_feature_scores": rankings.head(10).to_dict(orient="records"),
    }

    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return cleaned_df, summary


if __name__ == "__main__":
    from src.data_loader import load_retail_dataset

    raw, msg = load_retail_dataset()
    print(msg)
    cleaned, summary = run_preprocessing_and_save_summary(raw)
    print("Saved preprocessed dataset:", cleaned.shape)
    print("Summary:\n", json.dumps(summary, indent=2))

