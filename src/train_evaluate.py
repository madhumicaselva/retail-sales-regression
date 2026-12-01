"""Model Training, 5-Fold Cross-Validation, and KDD Ablation Study for Rossmann.

Trains and evaluates the 4 core regression models on 844,338 active Rossmann store-day rows:
1. Random Forest Regressor
2. Decision Tree Regressor
3. KNN Regressor
4. Multiple Linear Regression

Evaluates every model on both an 80/20 held-out test split (168,868 rows) and
5-Fold CV using R², RMSE, MAE, and MAPE (%). Also runs a Before-vs-After
preprocessing ablation study and saves the best pipeline to `outputs/best_model.pkl`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor

from src.data_loader import load_retail_dataset
from src.preprocessing import (
    TARGET_COL,
    build_kdd_preprocessor,
    build_minimal_raw_preprocessor,
    compute_feature_rankings,
    filter_active_store_days,
    run_preprocessing_and_save_summary,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUTS_DIR = PROJECT_ROOT / "outputs"


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute R², RMSE, MAE, and MAPE (%) for regression predictions."""
    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_arr = np.asarray(y_pred, dtype=float)
    r2 = float(r2_score(y_true_arr, y_pred_arr))
    rmse = float(np.sqrt(mean_squared_error(y_true_arr, y_pred_arr)))
    mae = float(mean_absolute_error(y_true_arr, y_pred_arr))
    mape = float(mean_absolute_percentage_error(y_true_arr, y_pred_arr) * 100.0)
    return {
        "R2": round(r2, 4),
        "RMSE": round(rmse, 2),
        "MAE": round(mae, 2),
        "MAPE_Pct": round(mape, 2),
    }


def evaluate_cv_5fold(
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv: KFold,
    n_jobs: int = 1,
) -> Dict[str, float]:
    """Run 5-Fold Cross-Validation and return mean R², RMSE, MAE, and MAPE (%)."""
    scoring = {
        "r2": "r2",
        "neg_rmse": "neg_root_mean_squared_error",
        "neg_mae": "neg_mean_absolute_error",
        "neg_mape": "neg_mean_absolute_percentage_error",
    }
    cv_res = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring=scoring,
        n_jobs=n_jobs,
        error_score="raise",
    )
    return {
        "CV_R2": round(float(np.mean(cv_res["test_r2"])), 4),
        "CV_RMSE": round(float(-np.mean(cv_res["test_neg_rmse"])), 2),
        "CV_MAE": round(float(-np.mean(cv_res["test_neg_mae"])), 2),
        "CV_MAPE_Pct": round(float(-np.mean(cv_res["test_neg_mape"]) * 100.0), 2),
    }


def extract_selected_feature_names(fitted_pipeline: Pipeline) -> List[str]:
    """Extract surviving feature names after ColumnTransformer + optional SelectKBest."""
    prep = fitted_pipeline.named_steps["preprocessor"]
    ct = prep.named_steps["encode_and_scale"]
    all_names = list(ct.get_feature_names_out())
    if "feature_selection" in prep.named_steps:
        selector = prep.named_steps["feature_selection"]
        mask = selector.get_support()
        return [name for name, keep in zip(all_names, mask) if keep]
    return all_names


def run_training_and_evaluation(
    k_best: int = 24,
    random_state: int = 42,
    outputs_dir: Path = OUTPUTS_DIR,
) -> Dict[str, Any]:
    """Execute the complete Rossmann training, 5-fold CV, and ablation study pipeline."""
    outputs_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load merged Rossmann dataset & save preprocessing summary
    raw_df, data_source_msg = load_retail_dataset()
    _, prep_summary = run_preprocessing_and_save_summary(
        raw_df, k_best=k_best, random_state=random_state
    )

    active_df = filter_active_store_days(raw_df)
    feature_cols = [c for c in active_df.columns if c != TARGET_COL]
    X = active_df[feature_cols]
    y = active_df[TARGET_COL]

    # 2. 80/20 Train-Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=random_state
    )
    cv = KFold(n_splits=5, shuffle=True, random_state=random_state)

    # Save training-set feature rankings (F-regression & Mutual Information)
    rankings_df = compute_feature_rankings(
        X_train, y_train, k_best=k_best, random_state=random_state
    )
    rankings_df.to_csv(outputs_dir / "feature_rankings.csv", index=False)

    # 3. Define the 4 Core Regression Models inside leak-free KDD Pipelines
    rf_pipe = Pipeline(
        steps=[
            ("preprocessor", build_kdd_preprocessor(k_best=None)),
            (
                "model",
                RandomForestRegressor(
                    n_estimators=60,
                    max_depth=20,
                    min_samples_leaf=8,
                    max_samples=0.40,
                    max_features=0.70,
                    random_state=random_state,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    dt_pipe = Pipeline(
        steps=[
            ("preprocessor", build_kdd_preprocessor(k_best=None)),
            (
                "model",
                DecisionTreeRegressor(
                    max_depth=16,
                    min_samples_leaf=15,
                    random_state=random_state,
                ),
            ),
        ]
    )

    knn_pipe = Pipeline(
        steps=[
            ("preprocessor", build_kdd_preprocessor(k_best=12)),
            (
                "model",
                KNeighborsRegressor(
                    n_neighbors=15,
                    weights="distance",
                    algorithm="kd_tree",
                    leaf_size=40,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    lr_pipe = Pipeline(
        steps=[
            ("preprocessor", build_kdd_preprocessor(k_best=None)),
            ("model", LinearRegression()),
        ]
    )

    models: Dict[str, Tuple[Pipeline, str, int]] = {
        "Random Forest Regressor": (
            rf_pipe,
            "n_estimators=60, max_depth=20, min_samples_leaf=8, max_features=0.7",
            1,
        ),
        "Decision Tree Regressor": (
            dt_pipe,
            "max_depth=16, min_samples_leaf=15",
            -1,
        ),
        "KNN Regressor": (
            knn_pipe,
            "k=15, weights=distance, algorithm=kd_tree, top_k=12",
            1,
        ),
        "Multiple Linear Regression": (
            lr_pipe,
            "Default OLS",
            -1,
        ),
    }

    # 4. Fit & Evaluate all 4 models on 80/20 Split and 5-Fold CV
    model_rows = []
    fitted_pipelines: Dict[str, Pipeline] = {}
    test_predictions: Dict[str, np.ndarray] = {}

    for name, (pipe, param_desc, cv_jobs) in models.items():
        pipe.fit(X_train, y_train)
        fitted_pipelines[name] = pipe

        y_pred = pipe.predict(X_test)
        test_predictions[name] = y_pred
        test_metrics = compute_regression_metrics(y_test, y_pred)
        cv_metrics = evaluate_cv_5fold(pipe, X_train, y_train, cv=cv, n_jobs=cv_jobs)

        model_rows.append(
            {
                "Model": name,
                "Tuned_Hyperparameters": param_desc,
                "Test_R2": test_metrics["R2"],
                "Test_RMSE": test_metrics["RMSE"],
                "Test_MAE": test_metrics["MAE"],
                "Test_MAPE_Pct": test_metrics["MAPE_Pct"],
                "CV_5Fold_R2": cv_metrics["CV_R2"],
                "CV_5Fold_RMSE": cv_metrics["CV_RMSE"],
                "CV_5Fold_MAE": cv_metrics["CV_MAE"],
                "CV_5Fold_MAPE_Pct": cv_metrics["CV_MAPE_Pct"],
            }
        )

    model_comp_df = (
        pd.DataFrame(model_rows)
        .sort_values(by="Test_RMSE", ascending=True)
        .reset_index(drop=True)
    )
    model_comp_df.to_csv(outputs_dir / "model_comparison.csv", index=False)

    # 5. Extract Multiple Linear Regression Top Positive/Negative Coefficients
    lr_fitted = fitted_pipelines["Multiple Linear Regression"]
    lr_features = extract_selected_feature_names(lr_fitted)
    lr_coefs = lr_fitted.named_steps["model"].coef_
    coef_df = (
        pd.DataFrame(
            {
                "Feature": lr_features,
                "Coefficient": np.round(lr_coefs, 2),
                "Abs_Coefficient": np.round(np.abs(lr_coefs), 2),
                "Direction": np.where(lr_coefs >= 0, "Positive (+)", "Negative (-)"),
            }
        )
        .sort_values(by="Abs_Coefficient", ascending=False)
        .reset_index(drop=True)
    )
    coef_df.to_csv(outputs_dir / "linear_coefficients.csv", index=False)

    # 6. Extract Random Forest Feature Importances
    rf_fitted = fitted_pipelines["Random Forest Regressor"]
    rf_features = extract_selected_feature_names(rf_fitted)
    rf_imp = rf_fitted.named_steps["model"].feature_importances_
    imp_df = (
        pd.DataFrame(
            {
                "Feature": rf_features,
                "Importance": np.round(rf_imp, 4),
                "Importance_Pct": np.round(rf_imp * 100.0, 2),
            }
        )
        .sort_values(by="Importance", ascending=False)
        .reset_index(drop=True)
    )
    imp_df.to_csv(outputs_dir / "feature_importance.csv", index=False)

    # 7. Before vs. After Preprocessing Ablation Comparison
    ablation_before_configs = [
        (
            "Multiple Linear Regression",
            Pipeline(
                steps=[
                    ("preprocessor", build_minimal_raw_preprocessor()),
                    ("model", LinearRegression()),
                ]
            ),
            -1,
        ),
        (
            "Decision Tree Regressor",
            Pipeline(
                steps=[
                    ("preprocessor", build_minimal_raw_preprocessor()),
                    ("model", DecisionTreeRegressor(max_depth=16, min_samples_leaf=15, random_state=random_state)),
                ]
            ),
            -1,
        ),
        (
            "Random Forest Regressor",
            Pipeline(
                steps=[
                    ("preprocessor", build_minimal_raw_preprocessor()),
                    (
                        "model",
                        RandomForestRegressor(
                            n_estimators=60,
                            max_depth=20,
                            min_samples_leaf=8,
                            max_samples=0.40,
                            max_features=0.70,
                            random_state=random_state,
                            n_jobs=-1,
                        ),
                    ),
                ]
            ),
            1,
        ),
    ]

    comp_lookup = model_comp_df.set_index("Model").to_dict(orient="index")
    ablation_rows = []
    for model_name, before_pipe, cv_jobs in ablation_before_configs:
        before_pipe.fit(X_train, y_train)
        pred_before = before_pipe.predict(X_test)
        m_before = compute_regression_metrics(y_test, pred_before)
        cv_before = evaluate_cv_5fold(before_pipe, X_train, y_train, cv=cv, n_jobs=cv_jobs)
        ablation_rows.append(
            {
                "Model": model_name,
                "Stage": "Before (Minimally Cleaned Raw)",
                "Test_R2": m_before["R2"],
                "Test_RMSE": m_before["RMSE"],
                "Test_MAE": m_before["MAE"],
                "Test_MAPE_Pct": m_before["MAPE_Pct"],
                "CV_5Fold_R2": cv_before["CV_R2"],
                "CV_5Fold_RMSE": cv_before["CV_RMSE"],
            }
        )
        m_after = comp_lookup[model_name]
        ablation_rows.append(
            {
                "Model": model_name,
                "Stage": "After (Full KDD Pipeline)",
                "Test_R2": m_after["Test_R2"],
                "Test_RMSE": m_after["Test_RMSE"],
                "Test_MAE": m_after["Test_MAE"],
                "Test_MAPE_Pct": m_after["Test_MAPE_Pct"],
                "CV_5Fold_R2": m_after["CV_5Fold_R2"],
                "CV_5Fold_RMSE": m_after["CV_5Fold_RMSE"],
            }
        )

    ablation_df = pd.DataFrame(ablation_rows)
    ablation_df.to_csv(outputs_dir / "ablation_comparison.csv", index=False)

    # 8. Select & Save Best Performing Pipeline to outputs/best_model.pkl
    best_model_name = str(model_comp_df.iloc[0]["Model"])
    best_pipeline = fitted_pipelines[best_model_name]
    joblib.dump(best_pipeline, outputs_dir / "best_model.pkl", compress=3)

    # Save a 5,000-row representative sample of test predictions for fast interactive diagnostics
    best_pred = test_predictions[best_model_name]
    preds_df = X_test.copy().reset_index(drop=True)
    preds_df["Actual_Sales"] = y_test.reset_index(drop=True)
    preds_df["Predicted_Sales"] = np.round(best_pred, 4)
    preds_df["Residual_Error"] = np.round(
        preds_df["Actual_Sales"] - preds_df["Predicted_Sales"], 4
    )
    if len(preds_df) > 5000:
        preds_sample_df = preds_df.sample(n=5000, random_state=random_state).reset_index(drop=True)
    else:
        preds_sample_df = preds_df
    preds_sample_df.to_csv(outputs_dir / "best_model_predictions.csv", index=False)

    # Save metadata JSON for Streamlit UI
    metadata = {
        "data_source": data_source_msg,
        "best_model_name": best_model_name,
        "best_model_metrics": model_comp_df.iloc[0].to_dict(),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "selected_features": extract_selected_feature_names(best_pipeline),
        "preprocessing_summary": prep_summary,
    }
    (outputs_dir / "model_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    return {
        "model_comparison": model_comp_df,
        "ablation_comparison": ablation_df,
        "linear_coefficients": coef_df,
        "feature_importance": imp_df,
        "predictions": preds_sample_df,
        "best_model_name": best_model_name,
        "metadata": metadata,
    }


if __name__ == "__main__":
    results = run_training_and_evaluation()
    print("=== Best Model:", results["best_model_name"], "===")
    print("\nModel Comparison:\n", results["model_comparison"].to_string(index=False))
    print("\nBefore vs After Preprocessing Ablation:\n", results["ablation_comparison"].to_string(index=False))
    print("\nTop Linear Coefficients:\n", results["linear_coefficients"].head(8).to_string(index=False))
