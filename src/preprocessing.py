"""KDD & Data Mining Preprocessing Pipeline for Rossmann Store Sales.

Implements modular, leak-free preprocessing stages inside scikit-learn transformers:
1. Data Cleaning:
   - Filter closed-store & zero-sales anomalies (`Open == 1` and `Sales > 0`) for
     active store-day regression (`1,017,209` -> `844,338` active records).
   - Drop `Customers` from model predictors to prevent target leakage.
   - Standardize mixed-type `StateHoliday` labels (`0`, `"0"`, `"a"`, `"b"`, `"c"`)
     into `None`, `Public`, `Easter`, `Christmas`.
   - Impute missing `CompetitionDistance` using training median and missing
     competition/Promo2 metadata (`CompetitionOpenSince*`, `Promo2Since*`) with `0`
     plus explicit missingness flags (`Has_Competition_Info`).
2. Feature Engineering & Transformation:
   - Extract calendar predictors (`Year`, `Month`, `Day`, `WeekOfYear`, `DayOfYear`,
     `IsWeekend`, `IsMonthStart`, `IsMonthEnd`) from `Date`.
   - Derive retail duration & promo signals (`CompetitionOpenMonths`, `Promo2OpenMonths`,
     `IsPromo2Month`, `CompetitionDistance_Log`, `Promo_x_Weekend`, `Promo_x_Store_Mean`).
   - Compute leak-free store-level historical sales baselines (`Store_Mean_Sales`,
     `Store_DOW_Mean`, `Store_Promo_Mean`, `Store_DOW_Promo_Mean`) strictly during
     `fit(X_train, y_train)` with fallback to `(StoreType, Assortment)` mean -> global mean.
   - Apply `StandardScaler` to numeric features and `OneHotEncoder` to categoricals.
3. Exploratory Discretization:
   - Bin `CompetitionDistance` into `Competition_Tier` (`Very Close`, `Nearby`,
     `Moderate`, `Distant`) for exploratory grouping.
4. Feature Selection (Data Reduction):
   - Rank features using `f_regression` and `mutual_info_regression`, and apply
     `SelectKBest(f_regression)` inside the modeling pipeline.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional, Tuple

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

TARGET_COL = "Sales"

NUMERIC_FEATURES = [
    "Store",
    "DayOfWeek",
    "Promo",
    "SchoolHoliday",
    "CompetitionDistance",
    "CompetitionDistance_Log",
    "CompetitionOpenMonths",
    "Has_Competition_Info",
    "Promo2",
    "Promo2OpenMonths",
    "IsPromo2Month",
    "Year",
    "Month",
    "Day",
    "WeekOfYear",
    "DayOfYear",
    "IsWeekend",
    "IsMonthStart",
    "IsMonthEnd",
    "Promo_x_Weekend",
    "Promo_x_Store_Mean",
    "Store_Mean_Sales",
    "Store_DOW_Mean",
    "Store_Promo_Mean",
    "Store_DOW_Promo_Mean",
]

CATEGORICAL_FEATURES = [
    "StoreType",
    "Assortment",
    "StateHoliday",
]

COMP_BINS = [0.0, 500.0, 2000.0, 6000.0, 100000.0]
COMP_LABELS = ["Very Close (<500m)", "Nearby (0.5-2km)", "Moderate (2-6km)", "Distant (>6km)"]

HOLIDAY_MAP = {
    "0": "None",
    "0.0": "None",
    "none": "None",
    "a": "Public",
    "public": "Public",
    "b": "Easter",
    "easter": "Easter",
    "c": "Christmas",
    "christmas": "Christmas",
}

MONTH_ABBR = {
    1: "Jan",
    2: "Feb",
    3: "Mar",
    4: "Apr",
    5: "May",
    6: "Jun",
    7: "Jul",
    8: "Aug",
    9: "Sept",
    10: "Oct",
    11: "Nov",
    12: "Dec",
}


def filter_active_store_days(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Keep active store-days (`Open == 1` and `Sales > 0`) and drop `Customers` leakage."""
    active = raw_df[(raw_df["Open"] == 1) & (raw_df[TARGET_COL] > 0)].copy()
    if "Customers" in active.columns:
        active = active.drop(columns=["Customers"])
    return active.reset_index(drop=True)


class RossmannCleanerAndFeatureEngineer(BaseEstimator, TransformerMixin):
    """Leak-free KDD Data Cleaning & Feature Engineering Transformer for Rossmann."""

    def __init__(self) -> None:
        pass

    @staticmethod
    def _standardize_state_holiday(series: pd.Series) -> pd.Series:
        return series.astype(str).str.strip().str.lower().map(lambda v: HOLIDAY_MAP.get(v, "None"))

    @staticmethod
    def _extract_calendar_fields(df: pd.DataFrame) -> pd.DataFrame:
        if "Date" in df.columns and df["Date"].notna().all():
            dt = pd.to_datetime(df["Date"])
            df["Year"] = dt.dt.year.astype(int)
            df["Month"] = dt.dt.month.astype(int)
            df["Day"] = dt.dt.day.astype(int)
            df["WeekOfYear"] = dt.dt.isocalendar().week.astype(int)
            df["DayOfYear"] = dt.dt.day_of_year.astype(int)
        else:
            df["Year"] = pd.to_numeric(df.get("Year", 2015), errors="coerce").fillna(2015).astype(int)
            df["Month"] = pd.to_numeric(df.get("Month", 6), errors="coerce").fillna(6).astype(int)
            df["Day"] = pd.to_numeric(df.get("Day", 15), errors="coerce").fillna(15).astype(int)
            df["WeekOfYear"] = pd.to_numeric(df.get("WeekOfYear", 24), errors="coerce").fillna(24).astype(int)
            df["DayOfYear"] = pd.to_numeric(df.get("DayOfYear", 166), errors="coerce").fillna(166).astype(int)
        df["IsWeekend"] = (pd.to_numeric(df["DayOfWeek"], errors="coerce").fillna(1) >= 6).astype(int)
        df["IsMonthStart"] = (df["Day"] <= 3).astype(int)
        df["IsMonthEnd"] = (df["Day"] >= 28).astype(int)
        return df

    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None):  # noqa: D102
        df = X.copy()
        comp_dist = pd.to_numeric(df["CompetitionDistance"], errors="coerce")
        self.comp_dist_median_ = float(comp_dist.median()) if not comp_dist.dropna().empty else 2330.0

        if y is not None:
            y_series = pd.Series(np.asarray(y, dtype=float), index=df.index)
            self.global_sales_mean_ = float(y_series.mean())
            self.store_mean_sales_: Dict[int, float] = (
                y_series.groupby(df["Store"]).mean().to_dict()
            )
            self.storetype_assort_mean_: Dict[Tuple[str, str], float] = (
                y_series.groupby([df["StoreType"].astype(str), df["Assortment"].astype(str)])
                .mean()
                .to_dict()
            )
            self.store_dow_mean_: Dict[Tuple[int, int], float] = (
                y_series.groupby([df["Store"], df["DayOfWeek"]]).mean().to_dict()
            )
            self.store_promo_mean_: Dict[Tuple[int, int], float] = (
                y_series.groupby([df["Store"], df["Promo"]]).mean().to_dict()
            )
            self.store_dow_promo_mean_: Dict[Tuple[int, int, int], float] = (
                y_series.groupby([df["Store"], df["DayOfWeek"], df["Promo"]]).mean().to_dict()
            )
        else:
            self.global_sales_mean_ = 6955.0
            self.store_mean_sales_ = {}
            self.storetype_assort_mean_ = {}
            self.store_dow_mean_ = {}
            self.store_promo_mean_ = {}
            self.store_dow_promo_mean_ = {}

        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:  # noqa: D102
        df = X.copy()

        # 1. Calendar features
        df = self._extract_calendar_fields(df)

        # 2. Standardize StateHoliday & categoricals
        df["StateHoliday"] = self._standardize_state_holiday(df["StateHoliday"])
        df["StoreType"] = df["StoreType"].astype(str).str.strip().str.lower()
        df["Assortment"] = df["Assortment"].astype(str).str.strip().str.lower()

        # 3. Clean Competition & Promo2 missing values
        comp_dist = pd.to_numeric(df["CompetitionDistance"], errors="coerce")
        df["CompetitionDistance"] = comp_dist.fillna(self.comp_dist_median_)
        df["CompetitionDistance_Log"] = np.log1p(df["CompetitionDistance"])

        comp_m = pd.to_numeric(df["CompetitionOpenSinceMonth"], errors="coerce")
        comp_y = pd.to_numeric(df["CompetitionOpenSinceYear"], errors="coerce")
        df["Has_Competition_Info"] = comp_y.notna().astype(int)
        df["CompetitionOpenSinceMonth"] = comp_m.fillna(0.0)
        df["CompetitionOpenSinceYear"] = comp_y.fillna(0.0)
        df["CompetitionOpenMonths"] = np.where(
            df["CompetitionOpenSinceYear"] > 0,
            np.clip(
                12.0 * (df["Year"] - df["CompetitionOpenSinceYear"])
                + (df["Month"] - df["CompetitionOpenSinceMonth"]),
                0.0,
                None,
            ),
            0.0,
        )

        p2_w = pd.to_numeric(df["Promo2SinceWeek"], errors="coerce").fillna(0.0)
        p2_y = pd.to_numeric(df["Promo2SinceYear"], errors="coerce").fillna(0.0)
        df["Promo2SinceWeek"] = p2_w
        df["Promo2SinceYear"] = p2_y
        df["Promo2OpenMonths"] = np.where(
            (df["Promo2"] == 1) & (p2_y > 0),
            np.clip(12.0 * (df["Year"] - p2_y) + (df["WeekOfYear"] - p2_w) / 4.345, 0.0, None),
            0.0,
        )

        if "PromoInterval" in df.columns:
            m_str = df["Month"].map(MONTH_ABBR).fillna("")
            pi_str = df["PromoInterval"].astype("string").fillna("")
            df["IsPromo2Month"] = [
                int(m in pi) if (p2 == 1 and m and pi) else 0
                for m, pi, p2 in zip(m_str, pi_str, df["Promo2"])
            ]
        else:
            df["IsPromo2Month"] = (
                pd.to_numeric(df.get("IsPromo2Month", 0), errors="coerce").fillna(0).astype(int)
            )

        # 4. Retail interaction & historical baseline features (leak-free)
        promo_num = pd.to_numeric(df["Promo"], errors="coerce").fillna(0).astype(int)
        df["Promo_x_Weekend"] = promo_num * df["IsWeekend"]

        store_ids = pd.to_numeric(df["Store"], errors="coerce").fillna(0).astype(int)
        dow_ids = pd.to_numeric(df["DayOfWeek"], errors="coerce").fillna(1).astype(int)

        type_assort_idx = pd.MultiIndex.from_arrays([df["StoreType"], df["Assortment"]])
        type_assort_fallback = pd.Series(
            type_assort_idx.map(self.storetype_assort_mean_), index=df.index
        ).fillna(self.global_sales_mean_)

        store_mean = store_ids.map(self.store_mean_sales_).fillna(type_assort_fallback)
        df["Store_Mean_Sales"] = store_mean
        df["Promo_x_Store_Mean"] = promo_num * store_mean

        dow_idx = pd.MultiIndex.from_arrays([store_ids, dow_ids])
        df["Store_DOW_Mean"] = pd.Series(
            dow_idx.map(self.store_dow_mean_), index=df.index
        ).fillna(store_mean)

        promo_idx = pd.MultiIndex.from_arrays([store_ids, promo_num])
        df["Store_Promo_Mean"] = pd.Series(
            promo_idx.map(self.store_promo_mean_), index=df.index
        ).fillna(store_mean)

        sdp_idx = pd.MultiIndex.from_arrays([store_ids, dow_ids, promo_num])
        df["Store_DOW_Promo_Mean"] = pd.Series(
            sdp_idx.map(self.store_dow_promo_mean_), index=df.index
        ).fillna(df["Store_DOW_Mean"])

        # 5. Exploratory Discretization: Competition_Tier
        df["Competition_Tier"] = pd.cut(
            df["CompetitionDistance"],
            bins=COMP_BINS,
            labels=COMP_LABELS,
            include_lowest=True,
        ).astype(str)

        return df


def build_kdd_preprocessor(k_best: Optional[int] = None) -> Pipeline:
    """Build the full KDD preprocessing, encoding, scaling, and optional feature-selection pipeline."""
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
        ("clean_and_engineer", RossmannCleanerAndFeatureEngineer()),
        ("encode_and_scale", encoder_scaler),
    ]
    if k_best is not None:
        steps.append(("feature_selection", SelectKBest(score_func=f_regression, k=k_best)))

    return Pipeline(steps=steps)


def build_minimal_raw_preprocessor() -> ColumnTransformer:
    """Build a naive minimal baseline preprocessor for before-vs-after ablation."""
    raw_numeric = ["Store", "DayOfWeek", "Promo", "SchoolHoliday", "CompetitionDistance", "Promo2"]
    raw_categorical = ["StoreType", "Assortment", "StateHoliday"]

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
    k_best: int = 24,
    random_state: int = 42,
    mi_sample_size: int = 35_000,
) -> pd.DataFrame:
    """Rank all encoded features using F-regression and Mutual Information."""
    prep_all = build_kdd_preprocessor(k_best=None)
    X_trans = prep_all.fit_transform(X_train, y_train)
    feature_names = list(prep_all.named_steps["encode_and_scale"].get_feature_names_out())

    f_scores, p_values = f_regression(X_trans, y_train)

    if len(X_trans) > mi_sample_size:
        rng = np.random.default_rng(random_state)
        idx = rng.choice(len(X_trans), size=mi_sample_size, replace=False)
        mi_scores = mutual_info_regression(
            X_trans[idx], y_train.iloc[idx], random_state=random_state
        )
    else:
        mi_scores = mutual_info_regression(X_trans, y_train, random_state=random_state)

    selector = SelectKBest(score_func=f_regression, k=min(k_best, len(feature_names)))
    selector.fit(X_trans, y_train)
    selected_mask = selector.get_support()

    rankings = (
        pd.DataFrame(
            {
                "Feature": feature_names,
                "F_Score": np.round(f_scores, 3),
                "P_Value": np.round(p_values, 6),
                "Mutual_Info": np.round(mi_scores, 4),
                "Selected_TopK": selected_mask,
            }
        )
        .sort_values(by="F_Score", ascending=False)
        .reset_index(drop=True)
    )
    return rankings


def run_preprocessing_and_save_summary(
    raw_df: pd.DataFrame,
    k_best: int = 24,
    preprocessed_path: Path = PREPROCESSED_DATA_PATH,
    summary_path: Path = PREPROCESSING_SUMMARY_PATH,
    dashboard_sample_rows: int = 100_000,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, Dict]:
    """Audit raw Rossmann data, apply KDD preprocessing, and save summary + dashboard sample."""
    raw_shape = list(raw_df.shape)
    missing_before = {col: int(cnt) for col, cnt in raw_df.isna().sum().items() if cnt > 0}
    total_missing_before = int(raw_df.isna().sum().sum())
    closed_rows_before = int((raw_df["Open"] == 0).sum())
    zero_sales_open_before = int(((raw_df["Open"] == 1) & (raw_df[TARGET_COL] == 0)).sum())
    holiday_labels_before = {
        str(k): int(v) for k, v in raw_df["StateHoliday"].value_counts(dropna=False).items()
    }

    active_df = filter_active_store_days(raw_df)
    feature_cols = [c for c in active_df.columns if c != TARGET_COL]
    X = active_df[feature_cols]
    y = active_df[TARGET_COL]

    cleaner = RossmannCleanerAndFeatureEngineer()
    cleaned_X = cleaner.fit_transform(X, y)
    cleaned_df = cleaned_X.copy()
    cleaned_df[TARGET_COL] = y.values

    if "PromoInterval" in cleaned_df.columns:
        cleaned_df = cleaned_df.drop(columns=["PromoInterval"])

    missing_after = {col: int(cnt) for col, cnt in cleaned_df.isna().sum().items() if cnt > 0}
    total_missing_after = int(cleaned_df.isna().sum().sum())
    holiday_labels_after = {
        str(k): int(v) for k, v in cleaned_df["StateHoliday"].value_counts().items()
    }
    comp_tier_dist = {
        str(k): int(v) for k, v in cleaned_df["Competition_Tier"].value_counts().items()
    }

    rankings = compute_feature_rankings(X, y, k_best=k_best, random_state=random_state)
    selected_features = rankings.loc[rankings["Selected_TopK"], "Feature"].tolist()

    if len(cleaned_df) > dashboard_sample_rows:
        sample_df = cleaned_df.sample(n=dashboard_sample_rows, random_state=random_state)
    else:
        sample_df = cleaned_df
    preprocessed_path.parent.mkdir(parents=True, exist_ok=True)
    sample_df.to_csv(preprocessed_path, index=False)

    summary = {
        "before_shape": raw_shape,
        "after_cleaned_shape": list(cleaned_df.shape),
        "dashboard_sample_rows": int(len(sample_df)),
        "encoded_feature_count": int(len(rankings)),
        "selected_feature_count": int(len(selected_features)),
        "missing_values_before": missing_before,
        "total_missing_before": total_missing_before,
        "missing_values_after": missing_after,
        "total_missing_after": total_missing_after,
        "closed_store_rows_removed": closed_rows_before,
        "zero_sales_open_anomalies_removed": zero_sales_open_before,
        "state_holiday_labels_before": holiday_labels_before,
        "state_holiday_labels_after": holiday_labels_after,
        "engineered_features": [
            "Year",
            "Month",
            "Day",
            "WeekOfYear",
            "DayOfYear",
            "IsWeekend",
            "IsMonthStart",
            "IsMonthEnd",
            "CompetitionDistance_Log",
            "CompetitionOpenMonths",
            "Has_Competition_Info",
            "Promo2OpenMonths",
            "IsPromo2Month",
            "Promo_x_Weekend",
            "Promo_x_Store_Mean",
            "Store_Mean_Sales",
            "Store_DOW_Mean",
            "Store_Promo_Mean",
            "Store_DOW_Promo_Mean",
            "Competition_Tier",
        ],
        "competition_tier_distribution": comp_tier_dist,
        "selected_features_top_k": selected_features,
        "top_10_feature_scores": rankings.head(10).to_dict(orient="records"),
    }

    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return cleaned_df, summary
