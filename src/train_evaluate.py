"""Model Training, 5-Fold Cross-Validation, and KDD Ablation Study.

Trains and evaluates 4 regression models on the BigMart retail dataset:
1. Multiple Linear Regression (with top positive/negative coefficients)
2. Decision Tree Regressor (tuned max_depth to prevent overfitting)
3. K-Nearest Neighbors (KNN) Regressor (tuned k on scaled features)
4. Random Forest Regressor (ensemble benchmark + feature importance)

Evaluates every model on both an 80/20 held-out test split and 5-Fold CV
using R², RMSE, MAE, and MAPE (%). Also runs a Before-vs-After Preprocessing
ablation study comparing minimally cleaned data against the full KDD pipeline,
and saves the best-performing pipeline to `outputs/best_model.pkl`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import GridSearchCV, KFold, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor

from src.data_loader import load_retail_dataset
from src.preprocessing import (
    TARGET_COL,
    build_kdd_preprocessor,
    build_minimal_raw_preprocessor,
    compute_feature_rankings,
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
        n_jobs=-1,
        error_score="raise",
    )
    return {
        "CV_R2": round(float(np.mean(cv_res["test_r2"])), 4),
        "CV_RMSE": round(float(-np.mean(cv_res["test_neg_rmse"])), 2),
        "CV_MAE": round(float(-np.mean(cv_res["test_neg_mae"])), 2),
        "CV_MAPE_Pct": round(float(-np.mean(cv_res["test_neg_mape"]) * 100.0), 2),
    }


def extract_selected_feature_names(fitted_pipeline: Pipeline) -> List[str]:
    """Extract surviving feature names after ColumnTransformer + SelectKBest."""
    prep = fitted_pipeline.named_steps["preprocessor"]
    ct = prep.named_steps["encode_and_scale"]
    all_names = list(ct.get_feature_names_out())
    if "feature_selection" in prep.named_steps:
        selector = prep.named_steps["feature_selection"]
        mask = selector.get_support()
        return [name for name, keep in zip(all_names, mask) if keep]
    return all_names


def run_training_and_evaluation(
    k_best: int = 16,
    random_state: int = 42,
    outputs_dir: Path = OUTPUTS_DIR,
) -> Dict[str, Any]:
    """Execute the complete training, 5-fold CV, and ablation study pipeline."""
    outputs_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load dataset & save preprocessing summary
    raw_df, data_source_msg = load_retail_dataset()
    _, prep_summary = run_preprocessing_and_save_summary(raw_df, k_best=k_best)

    feature_cols = [c for c in raw_df.columns if c != TARGET_COL]
    X = raw_df[feature_cols]
    y = raw_df[TARGET_COL]

    # 2. 80/20 Train-Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=random_state
    )
    cv = KFold(n_splits=5, shuffle=True, random_state=random_state)

    # Save training-set feature rankings (F-regression & Mutual Information)
    rankings_df = compute_feature_rankings(X_train, y_train, k_best=k_best, random_state=random_state)
    rankings_df.to_csv(outputs_dir / "feature_rankings.csv", index=False)

    # 3. Define & Tune 4 Regression Models inside full KDD Pipelines
    # (a) Multiple Linear Regression
    lr_pipe = Pipeline(
        steps=[
            ("preprocessor", build_kdd_preprocessor(k_best=k_best)),
            ("model", LinearRegression()),
        ]
    )

    # (b) Decision Tree Regressor (tuned max_depth to prevent overfitting)
    dt_base = Pipeline(
        steps=[
            ("preprocessor", build_kdd_preprocessor(k_best=k_best)),
            ("model", DecisionTreeRegressor(random_state=random_state)),
        ]
    )
    dt_search = GridSearchCV(
        dt_base,
        param_grid={
            "model__max_depth": [3, 4, 5, 6, 7, 8, 10],
            "model__min_samples_leaf": [10, 20, 35],
        },
        cv=cv,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1,
    )
    dt_search.fit(X_train, y_train)
    dt_pipe = dt_search.best_estimator_

    # (c) K-Nearest Neighbors (KNN) Regressor (tuned k)
    knn_base = Pipeline(
        steps=[
            ("preprocessor", build_kdd_preprocessor(k_best=k_best)),
            ("model", KNeighborsRegressor()),
        ]
    )
    knn_search = GridSearchCV(
        knn_base,
        param_grid={
            "model__n_neighbors": [5, 9, 13, 17, 21, 27],
            "model__weights": ["uniform", "distance"],
        },
        cv=cv,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1,
    )
    knn_search.fit(X_train, y_train)
    knn_pipe = knn_search.best_estimator_

    # (d) Random Forest Regressor (ensemble benchmark)
    rf_base = Pipeline(
        steps=[
            ("preprocessor", build_kdd_preprocessor(k_best=k_best)),
            (
                "model",
                RandomForestRegressor(n_estimators=150, random_state=random_state, n_jobs=-1),
            ),
        ]
    )
    rf_search = GridSearchCV(
        rf_base,
        param_grid={
            "model__max_depth": [6, 8, 10, 12],
            "model__min_samples_leaf": [8, 15],
        },
        cv=cv,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1,
    )
    rf_search.fit(X_train, y_train)
    rf_pipe = rf_search.best_estimator_

    models: Dict[str, Tuple[Pipeline, str]] = {
        "Multiple Linear Regression": (lr_pipe, "Default OLS"),
        "Decision Tree Regressor": (
            dt_pipe,
            f"max_depth={dt_search.best_params_['model__max_depth']}, "
            f"min_samples_leaf={dt_search.best_params_['model__min_samples_leaf']}",
        ),
        "KNN Regressor": (
            knn_pipe,
            f"k={knn_search.best_params_['model__n_neighbors']}, "
            f"weights={knn_search.best_params_['model__weights']}",
        ),
        "Random Forest Regressor": (
            rf_pipe,
            f"n_estimators=150, max_depth={rf_search.best_params_['model__max_depth']}, "
            f"min_samples_leaf={rf_search.best_params_['model__min_samples_leaf']}",
        ),
    }

    # 4. Fit & Evaluate all 4 models on 80/20 Split and 5-Fold CV
    model_rows = []
    fitted_pipelines: Dict[str, Pipeline] = {}
    test_predictions: Dict[str, np.ndarray] = {}

    for name, (pipe, param_desc) in models.items():
        pipe.fit(X_train, y_train)
        fitted_pipelines[name] = pipe

        y_pred = pipe.predict(X_test)
        test_predictions[name] = y_pred
        test_metrics = compute_regression_metrics(y_test, y_pred)
        cv_metrics = evaluate_cv_5fold(pipe, X_train, y_train, cv=cv)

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

    model_comp_df = pd.DataFrame(model_rows).sort_values(
        by="Test_RMSE", ascending=True
    ).reset_index(drop=True)
    model_comp_df.to_csv(outputs_dir / "model_comparison.csv", index=False)

    # 5. Extract Multiple Linear Regression Top Positive/Negative Coefficients
    lr_fitted = fitted_pipelines["Multiple Linear Regression"]
    lr_features = extract_selected_feature_names(lr_fitted)
    lr_coefs = lr_fitted.named_steps["model"].coef_
    coef_df = pd.DataFrame(
        {
            "Feature": lr_features,
            "Coefficient": np.round(lr_coefs, 2),
            "Abs_Coefficient": np.round(np.abs(lr_coefs), 2),
            "Direction": np.where(lr_coefs >= 0, "Positive (+)", "Negative (-)"),
        }
    ).sort_values(by="Abs_Coefficient", ascending=False).reset_index(drop=True)
    coef_df.to_csv(outputs_dir / "linear_coefficients.csv", index=False)

    # 6. Extract Random Forest Feature Importances
    rf_fitted = fitted_pipelines["Random Forest Regressor"]
    rf_features = extract_selected_feature_names(rf_fitted)
    rf_imp = rf_fitted.named_steps["model"].feature_importances_
    rf_imp_df = pd.DataFrame(
        {
            "Feature": rf_features,
            "Importance": np.round(rf_imp, 4),
            "Importance_Pct": np.round(rf_imp * 100.0, 2),
        }
    ).sort_values(by="Importance", ascending=False).reset_index(drop=True)
    rf_imp_df.to_csv(outputs_dir / "feature_importance.csv", index=False)

    # 7. Before vs. After Preprocessing Ablation Comparison
    # Compare Linear Regression & Decision Tree on minimally cleaned raw data
    # vs. the full KDD preprocessed + feature-selected pipeline.
    ablation_configs = [
        (
            "Multiple Linear Regression",
            "Before (Minimally Cleaned Raw)",
            Pipeline(
                steps=[
                    ("preprocessor", build_minimal_raw_preprocessor()),
                    ("model", LinearRegression()),
                ]
            ),
        ),
        (
            "Multiple Linear Regression",
            "After (Full KDD + SelectKBest)",
            fitted_pipelines["Multiple Linear Regression"],
        ),
        (
            "Decision Tree Regressor",
            "Before (Minimally Cleaned Raw)",
            Pipeline(
                steps=[
                    ("preprocessor", build_minimal_raw_preprocessor()),
                    ("model", DecisionTreeRegressor(max_depth=12, random_state=random_state)),
                ]
            ),
        ),
        (
            "Decision Tree Regressor",
            "After (Full KDD + SelectKBest)",
            fitted_pipelines["Decision Tree Regressor"],
        ),
        (
            "KNN Regressor",
            "Before (Minimally Cleaned Raw)",
            Pipeline(
                steps=[
                    ("preprocessor", build_minimal_raw_preprocessor()),
                    ("model", KNeighborsRegressor(n_neighbors=5)),
                ]
            ),
        ),
        (
            "KNN Regressor",
            "After (Full KDD + SelectKBest)",
            fitted_pipelines["KNN Regressor"],
        ),
    ]

    ablation_rows = []
    for model_name, stage_label, pipe in ablation_configs:
        if "Before" in stage_label:
            pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        m = compute_regression_metrics(y_test, pred)
        cv_m = evaluate_cv_5fold(pipe, X_train, y_train, cv=cv)
        ablation_rows.append(
            {
                "Model": model_name,
                "Stage": stage_label,
                "Test_R2": m["R2"],
                "Test_RMSE": m["RMSE"],
                "Test_MAE": m["MAE"],
                "Test_MAPE_Pct": m["MAPE_Pct"],
                "CV_5Fold_R2": cv_m["CV_R2"],
                "CV_5Fold_RMSE": cv_m["CV_RMSE"],
            }
        )

    ablation_df = pd.DataFrame(ablation_rows)
    ablation_df.to_csv(outputs_dir / "ablation_comparison.csv", index=False)

    # 8. Select & Save Best Performing Pipeline to outputs/best_model.pkl
    best_model_name = str(model_comp_df.iloc[0]["Model"])
    best_pipeline = fitted_pipelines[best_model_name]
    joblib.dump(best_pipeline, outputs_dir / "best_model.pkl")

    # Save best model predictions & residuals for plotting and dashboard inspection
    best_pred = test_predictions[best_model_name]
    preds_df = X_test.copy().reset_index(drop=True)
    preds_df["Actual_Sales"] = y_test.reset_index(drop=True)
    preds_df["Predicted_Sales"] = np.round(best_pred, 4)
    preds_df["Residual_Error"] = np.round(preds_df["Actual_Sales"] - preds_df["Predicted_Sales"], 4)
    preds_df.to_csv(outputs_dir / "best_model_predictions.csv", index=False)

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
        "feature_importance": rf_imp_df,
        "predictions": preds_df,
        "best_model_name": best_model_name,
        "metadata": metadata,
    }


if __name__ == "__main__":
    results = run_training_and_evaluation()
    print("=== Best Model:", results["best_model_name"], "===")
    print("\nModel Comparison:\n", results["model_comparison"].to_string(index=False))
    print("\nBefore vs After Preprocessing Ablation:\n", results["ablation_comparison"].to_string(index=False))
    print("\nTop Linear Coefficients:\n", results["linear_coefficients"].head(8).to_string(index=False))
