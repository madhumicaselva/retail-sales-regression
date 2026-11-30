"""Publication-Quality Visualizations (300 DPI) for Retail Sales Prediction.

Generates and saves clean, labeled charts in `outputs/plots/`:
1. `01_correlation_heatmap.png` - Correlation heatmap of numerical retail features
2. `02_sales_by_outlet_and_mrp_tier.png` - Sales distribution across Outlet_Type & MRP_Tier
3. `03_model_comparison.png` - RMSE & R² comparison across all 4 regression models
4. `04_ablation_before_after.png` - Before vs. After preprocessing error reduction chart
5. `05_actual_vs_predicted_and_residuals.png` - Actual vs Predicted & Residual distribution
6. `06_feature_importance_ranking.png` - Feature importance & Linear coefficient ranking
"""

from __future__ import annotations

from pathlib import Path
from typing import List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.preprocessing import MRP_LABELS, PREPROCESSED_DATA_PATH, TARGET_COL

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
PLOTS_DIR = OUTPUTS_DIR / "plots"

# Consistent, crisp publication styling
sns.set_theme(style="whitegrid", context="notebook", font_scale=1.05)
PALETTE = ["#1f4e78", "#2e75b6", "#ed7d31", "#548235"]


def _save_fig(fig: plt.Figure, out_path: Path, dpi: int = 300) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path


def plot_correlation_heatmap(
    preprocessed_df: pd.DataFrame,
    out_dir: Path = PLOTS_DIR,
) -> Path:
    """Plot correlation heatmap of numerical retail features."""
    num_cols = [
        "Item_Weight",
        "Item_Visibility",
        "Item_MRP",
        "Outlet_Age",
        TARGET_COL,
    ]
    corr = preprocessed_df[num_cols].corr()
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)

    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    sns.heatmap(
        corr,
        mask=mask,
        annot=True,
        fmt=".3f",
        cmap="RdBu_r",
        center=0.0,
        vmin=-1.0,
        vmax=1.0,
        linewidths=0.8,
        cbar_kws={"shrink": 0.85, "label": "Pearson Correlation (r)"},
        ax=ax,
    )
    ax.set_title(
        "Correlation Matrix of Numerical Retail Features",
        fontsize=14,
        fontweight="bold",
        pad=14,
    )
    plt.xticks(rotation=25, ha="right")
    plt.yticks(rotation=0)
    return _save_fig(fig, out_dir / "01_correlation_heatmap.png")


def plot_sales_by_outlet_and_mrp_tier(
    preprocessed_df: pd.DataFrame,
    out_dir: Path = PLOTS_DIR,
) -> Path:
    """Plot Item_Outlet_Sales distribution across Outlet_Type and MRP_Tier."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    outlet_order = (
        preprocessed_df.groupby("Outlet_Type")[TARGET_COL]
        .median()
        .sort_values()
        .index.tolist()
    )
    sns.boxplot(
        data=preprocessed_df,
        x="Outlet_Type",
        y=TARGET_COL,
        order=outlet_order,
        hue="Outlet_Type",
        palette="Blues",
        legend=False,
        ax=axes[0],
        showfliers=False,
    )
    axes[0].set_title("Sales Distribution by Outlet Type", fontsize=13, fontweight="bold")
    axes[0].set_xlabel("Outlet Type")
    axes[0].set_ylabel("Item Outlet Sales (USD)")
    axes[0].tick_params(axis="x", rotation=18)

    sns.boxplot(
        data=preprocessed_df,
        x="MRP_Tier",
        y=TARGET_COL,
        order=MRP_LABELS,
        hue="MRP_Tier",
        palette="Oranges",
        legend=False,
        ax=axes[1],
        showfliers=False,
    )
    axes[1].set_title("Sales Distribution by Discretized MRP Tier", fontsize=13, fontweight="bold")
    axes[1].set_xlabel("MRP Price Tier (Exploratory Discretization)")
    axes[1].set_ylabel("Item Outlet Sales (USD)")

    fig.suptitle(
        "Retail Sales Patterns Across Outlet Formats & Price Tiers",
        fontsize=15,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    return _save_fig(fig, out_dir / "02_sales_by_outlet_and_mrp_tier.png")


def plot_model_comparison(
    model_comp_df: pd.DataFrame,
    out_dir: Path = PLOTS_DIR,
) -> Path:
    """Plot RMSE and R² comparison bar charts across all 4 regression models."""
    df_sorted = model_comp_df.sort_values(by="Test_RMSE", ascending=True).reset_index(drop=True)
    short_names = [m.replace(" Regressor", "").replace("Multiple ", "") for m in df_sorted["Model"]]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.8))

    # Left: Test RMSE vs 5-Fold CV RMSE
    x = np.arange(len(short_names))
    width = 0.36
    b1 = axes[0].bar(
        x - width / 2,
        df_sorted["Test_RMSE"],
        width,
        label="80/20 Test RMSE",
        color="#1f4e78",
    )
    b2 = axes[0].bar(
        x + width / 2,
        df_sorted["CV_5Fold_RMSE"],
        width,
        label="5-Fold CV RMSE",
        color="#6baed6",
    )
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(short_names, rotation=15, ha="right")
    axes[0].set_ylabel("RMSE (Lower is Better)")
    axes[0].set_ylim(0, max(df_sorted["Test_RMSE"].max(), df_sorted["CV_5Fold_RMSE"].max()) * 1.28)
    axes[0].set_title("Model Error Comparison (RMSE)", fontsize=13, fontweight="bold")
    axes[0].legend(loc="upper left", ncol=2, frameon=True)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        axes[0].annotate(
            f"{h:.0f}",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    # Right: Test R² vs 5-Fold CV R²
    b3 = axes[1].bar(
        x - width / 2,
        df_sorted["Test_R2"],
        width,
        label="80/20 Test R²",
        color="#2e8b57",
    )
    b4 = axes[1].bar(
        x + width / 2,
        df_sorted["CV_5Fold_R2"],
        width,
        label="5-Fold CV R²",
        color="#99d8c9",
    )
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(short_names, rotation=15, ha="right")
    axes[1].set_ylabel("R² Score (Higher is Better)")
    axes[1].set_ylim(0, max(df_sorted["Test_R2"].max(), df_sorted["CV_5Fold_R2"].max()) * 1.25)
    axes[1].set_title("Explained Variance Comparison (R²)", fontsize=13, fontweight="bold")
    axes[1].legend(loc="upper right", ncol=2, frameon=True)
    for bar in list(b3) + list(b4):
        h = bar.get_height()
        axes[1].annotate(
            f"{h:.3f}",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    fig.suptitle(
        "Regression Benchmark: 80/20 Split vs. 5-Fold Cross-Validation",
        fontsize=15,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    return _save_fig(fig, out_dir / "03_model_comparison.png")


def plot_ablation_before_after(
    ablation_df: pd.DataFrame,
    out_dir: Path = PLOTS_DIR,
) -> Path:
    """Plot Before vs. After KDD preprocessing RMSE & R² improvement."""
    models = ablation_df["Model"].unique().tolist()
    short_models = [m.replace(" Regressor", "").replace("Multiple ", "") for m in models]

    before_df = ablation_df[ablation_df["Stage"].str.startswith("Before")].set_index("Model").loc[models]
    after_df = ablation_df[ablation_df["Stage"].str.startswith("After")].set_index("Model").loc[models]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.6))
    x = np.arange(len(models))
    width = 0.35

    # RMSE reduction
    r1 = axes[0].bar(
        x - width / 2,
        before_df["Test_RMSE"],
        width,
        label="Before (Minimally Cleaned Raw)",
        color="#d95f02",
    )
    r2 = axes[0].bar(
        x + width / 2,
        after_df["Test_RMSE"],
        width,
        label="After (Full KDD + SelectKBest)",
        color="#1b9e77",
    )
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(short_models, rotation=12, ha="right")
    axes[0].set_ylabel("Test RMSE (Lower is Better)")
    axes[0].set_title("Preprocessing Impact on Prediction Error (RMSE)", fontsize=13, fontweight="bold")
    axes[0].legend(loc="upper center", frameon=True)

    for i in range(len(models)):
        b_val = before_df["Test_RMSE"].iloc[i]
        a_val = after_df["Test_RMSE"].iloc[i]
        pct = (b_val - a_val) / b_val * 100.0
        axes[0].annotate(f"{b_val:.0f}", (r1[i].get_x() + width / 2, b_val), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=9)
        axes[0].annotate(f"{a_val:.0f}\n({pct:+.1f}%)", (r2[i].get_x() + width / 2, a_val), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8.5, fontweight="bold", color="#115e46")
    axes[0].set_ylim(0, before_df["Test_RMSE"].max() * 1.32)

    # R² gain
    s1 = axes[1].bar(
        x - width / 2,
        before_df["Test_R2"],
        width,
        label="Before (Minimally Cleaned Raw)",
        color="#d95f02",
    )
    s2 = axes[1].bar(
        x + width / 2,
        after_df["Test_R2"],
        width,
        label="After (Full KDD + SelectKBest)",
        color="#1b9e77",
    )
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(short_models, rotation=12, ha="right")
    axes[1].set_ylabel("Test R² Score (Higher is Better)")
    axes[1].set_title("Preprocessing Impact on Variance Explained (R²)", fontsize=13, fontweight="bold")
    axes[1].legend(loc="upper center", frameon=True)
    axes[1].set_ylim(0, max(before_df["Test_R2"].max(), after_df["Test_R2"].max()) * 1.28)

    for bar in list(s1) + list(s2):
        h = bar.get_height()
        axes[1].annotate(f"{h:.3f}", (bar.get_x() + bar.get_width() / 2, h), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=9)

    fig.suptitle(
        "Ablation Study: Before vs. After KDD Preprocessing Pipeline",
        fontsize=15,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    return _save_fig(fig, out_dir / "04_ablation_before_after.png")


def plot_actual_vs_predicted_and_residuals(
    preds_df: pd.DataFrame,
    best_model_name: str,
    out_dir: Path = PLOTS_DIR,
) -> Path:
    """Plot Actual vs Predicted scatter and Residual Error distribution for best model."""
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.8))

    actual = preds_df["Actual_Sales"].to_numpy()
    pred = preds_df["Predicted_Sales"].to_numpy()
    residuals = preds_df["Residual_Error"].to_numpy()

    # Left: Actual vs Predicted
    axes[0].scatter(actual, pred, alpha=0.35, s=22, color="#1f4e78", edgecolors="none")
    max_val = float(max(actual.max(), pred.max())) * 1.03
    axes[0].plot([0, max_val], [0, max_val], "r--", lw=2, label="Ideal Fit (y = x)")
    axes[0].set_xlim(0, max_val)
    axes[0].set_ylim(0, max_val)
    axes[0].set_xlabel("Actual Item Outlet Sales (USD)")
    axes[0].set_ylabel("Predicted Item Outlet Sales (USD)")
    axes[0].set_title(f"Actual vs. Predicted ({best_model_name})", fontsize=13, fontweight="bold")
    axes[0].legend()

    # Right: Residual Error Distribution
    sns.histplot(residuals, bins=40, kde=True, color="#2e75b6", ax=axes[1])
    axes[1].axvline(0.0, color="#c00000", linestyle="--", lw=2, label="Zero Error")
    mean_res = float(np.mean(residuals))
    std_res = float(np.std(residuals))
    axes[1].axvline(mean_res, color="#1b9e77", linestyle=":", lw=1.8, label=f"Mean = {mean_res:.1f}")
    axes[1].set_xlabel("Residual Error (Actual - Predicted USD)")
    axes[1].set_ylabel("Frequency")
    axes[1].set_title(f"Residual Distribution (SD = {std_res:.1f} USD)", fontsize=13, fontweight="bold")
    axes[1].legend()

    fig.suptitle(
        f"Diagnostic Evaluation of Best Model: {best_model_name}",
        fontsize=15,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    return _save_fig(fig, out_dir / "05_actual_vs_predicted_and_residuals.png")


def plot_feature_importance_ranking(
    rf_imp_df: pd.DataFrame,
    linear_coef_df: pd.DataFrame,
    out_dir: Path = PLOTS_DIR,
) -> Path:
    """Plot Random Forest feature importance alongside top Linear Regression coefficients."""
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.2))

    top_rf = rf_imp_df.head(12).iloc[::-1]
    axes[0].barh(top_rf["Feature"], top_rf["Importance_Pct"], color="#1f4e78")
    axes[0].set_xlabel("Relative Importance (%)")
    axes[0].set_title("Random Forest Top Feature Importances", fontsize=13, fontweight="bold")
    for idx, val in enumerate(top_rf["Importance_Pct"]):
        axes[0].text(val + 0.4, idx, f"{val:.1f}%", va="center", fontsize=9)
    axes[0].set_xlim(0, top_rf["Importance_Pct"].max() * 1.18)

    top_lr = linear_coef_df.head(12).iloc[::-1]
    colors = ["#1b9e77" if c >= 0 else "#d95f02" for c in top_lr["Coefficient"]]
    axes[1].barh(top_lr["Feature"], top_lr["Coefficient"], color=colors)
    axes[1].axvline(0.0, color="black", linewidth=0.9)
    axes[1].set_xlabel("Standardized / Encoded Linear Coefficient (USD)")
    axes[1].set_title("Multiple Linear Regression Top Coefficients", fontsize=13, fontweight="bold")

    fig.suptitle(
        "Interpretable Feature Drivers of Retail Outlet Sales",
        fontsize=15,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    return _save_fig(fig, out_dir / "06_feature_importance_ranking.png")


def generate_all_plots(
    preprocessed_path: Path = PREPROCESSED_DATA_PATH,
    outputs_dir: Path = OUTPUTS_DIR,
    plots_dir: Path = PLOTS_DIR,
) -> List[Path]:
    """Generate and save all 6 publication-quality 300 DPI plots."""
    preprocessed_df = pd.read_csv(preprocessed_path)
    model_comp_df = pd.read_csv(outputs_dir / "model_comparison.csv")
    ablation_df = pd.read_csv(outputs_dir / "ablation_comparison.csv")
    preds_df = pd.read_csv(outputs_dir / "best_model_predictions.csv")
    rf_imp_df = pd.read_csv(outputs_dir / "feature_importance.csv")
    linear_coef_df = pd.read_csv(outputs_dir / "linear_coefficients.csv")

    best_model_name = str(model_comp_df.sort_values("Test_RMSE").iloc[0]["Model"])

    saved = [
        plot_correlation_heatmap(preprocessed_df, plots_dir),
        plot_sales_by_outlet_and_mrp_tier(preprocessed_df, plots_dir),
        plot_model_comparison(model_comp_df, plots_dir),
        plot_ablation_before_after(ablation_df, plots_dir),
        plot_actual_vs_predicted_and_residuals(preds_df, best_model_name, plots_dir),
        plot_feature_importance_ranking(rf_imp_df, linear_coef_df, plots_dir),
    ]
    return saved


if __name__ == "__main__":
    paths = generate_all_plots()
    for p in paths:
        print("Saved plot:", p)
