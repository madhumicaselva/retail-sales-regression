"""Interactive Streamlit Dashboard for Rossmann Retail Sales Forecasting.

Clean, client-friendly dashboard with interactive Altair visualizations presenting:
1. Overview & Data Health
2. Sales Drivers & Insights
3. Model Benchmarks (Accuracy, Ablation Impact, Diagnostics & Key Drivers)
4. Live Sales Estimator
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from src.data_loader import (
    ASSORTMENT_DISPLAY,
    DOW_DISPLAY,
    HOLIDAY_DISPLAY,
    STORE_TYPE_DISPLAY,
    load_retail_dataset,
)
from src.preprocessing import (
    COMP_LABELS,
    PREPROCESSED_DATA_PATH,
    PREPROCESSING_SUMMARY_PATH,
    TARGET_COL,
)

PROJECT_ROOT = Path(__file__).resolve().parent
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

OUTLET_COLORS = ["#1E40AF", "#0EA5E9", "#F59E0B", "#10B981"]
EURO_AXIS = alt.Axis(labelExpr="'€' + format(datum.value, ',.0f')")

st.set_page_config(
    page_title="Retail Sales Forecasting",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed",
)


@st.cache_data
def load_dashboard_data():
    """Load Rossmann datasets, evaluation metrics, predictions, and preprocessing summaries."""
    raw_df, _ = load_retail_dataset()
    cleaned_df = pd.read_csv(PREPROCESSED_DATA_PATH)
    prep_summary = json.loads(PREPROCESSING_SUMMARY_PATH.read_text(encoding="utf-8"))
    model_comp_df = pd.read_csv(OUTPUTS_DIR / "model_comparison.csv")
    ablation_df = pd.read_csv(OUTPUTS_DIR / "ablation_comparison.csv")
    preds_df = pd.read_csv(OUTPUTS_DIR / "best_model_predictions.csv")
    imp_df = pd.read_csv(OUTPUTS_DIR / "feature_importance.csv")
    coef_df = pd.read_csv(OUTPUTS_DIR / "linear_coefficients.csv")
    metadata = json.loads((OUTPUTS_DIR / "model_metadata.json").read_text(encoding="utf-8"))
    return {
        "raw_df": raw_df,
        "cleaned_df": cleaned_df,
        "prep_summary": prep_summary,
        "model_comp_df": model_comp_df,
        "ablation_df": ablation_df,
        "preds_df": preds_df,
        "imp_df": imp_df,
        "coef_df": coef_df,
        "metadata": metadata,
    }


@st.cache_resource
def load_best_model():
    """Load serialized best-performing regression pipeline."""
    return joblib.load(OUTPUTS_DIR / "best_model.pkl")


def _inject_custom_css() -> None:
    """Apply full-width layout, calm spacing, clean card borders, and clear typography."""
    st.markdown(
        """
        <style>
        .block-container {
            max-width: 100%;
            padding-top: 1.75rem;
            padding-bottom: 3rem;
            padding-left: 2.5rem;
            padding-right: 2.5rem;
        }

        [data-testid="stVerticalBlock"] > [data-testid="stVerticalBlockBorderWrapper"] {
            border-radius: 12px;
            border-color: #E2E8F0;
            background-color: #FFFFFF;
            padding: 0.45rem 0.65rem;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
        }

        [data-baseweb="tab-list"] {
            gap: 0.5rem;
            background-color: #EFF4FA;
            padding: 0.35rem;
            border-radius: 10px;
            border: 1px solid #E2E8F0;
            margin-bottom: 1.5rem;
        }
        button[data-baseweb="tab"] {
            border-radius: 8px;
            padding: 0.5rem 1.05rem;
            font-weight: 600;
            color: #475569;
        }
        button[data-baseweb="tab"][aria-selected="true"] {
            background-color: #FFFFFF;
            color: #1E40AF;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.06);
        }
        [data-baseweb="tab-highlight"] {
            display: none;
        }

        [data-testid="stMetricLabel"] {
            font-size: 0.84rem;
            font-weight: 600;
            color: #475569;
        }
        [data-testid="stMetricValue"] {
            font-size: 1.65rem;
            font-weight: 700;
            color: #0F172A;
        }

        .page-title {
            font-size: 1.95rem;
            font-weight: 800;
            color: #0F172A;
            margin: 0 0 0.3rem 0;
            line-height: 1.2;
        }
        .page-subtitle {
            font-size: 0.98rem;
            color: #475569;
            margin: 0 0 1.35rem 0;
            line-height: 1.5;
        }

        .section-head {
            margin-top: 0.25rem;
            margin-bottom: 0.85rem;
        }
        .section-title {
            font-size: 1.18rem;
            font-weight: 700;
            color: #0F172A;
            margin: 0 0 0.2rem 0;
        }
        .section-desc {
            font-size: 0.92rem;
            color: #475569;
            margin: 0;
            line-height: 1.45;
        }

        .forecast-box {
            background-color: #F8FAFC;
            border: 1px solid #CBD5E1;
            border-left: 4px solid #1E40AF;
            border-radius: 10px;
            padding: 1.2rem 1.35rem;
            margin-bottom: 1rem;
        }
        .forecast-label {
            font-size: 0.8rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #1E40AF;
            margin-bottom: 0.25rem;
        }
        .forecast-value {
            font-size: 2.2rem;
            font-weight: 800;
            color: #0F172A;
            line-height: 1.15;
            margin-bottom: 0.35rem;
        }
        .forecast-delta {
            font-size: 0.9rem;
            color: #334155;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _spacer(rem: float = 1.25) -> None:
    """Insert clean vertical spacing between sections."""
    st.markdown(f"<div style='height: {rem}rem;'></div>", unsafe_allow_html=True)


def _section_header(title: str, description: str) -> None:
    """Render a clean section title and one-line subtitle."""
    st.markdown(
        f"""
        <div class="section-head">
            <div class="section-title">{title}</div>
            <div class="section-desc">{description}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _style_altair(chart: alt.TopLevelMixin) -> alt.TopLevelMixin:
    """Apply clean, consistent Vega-Lite styling across all interactive charts."""
    return (
        chart.configure_view(strokeWidth=0)
        .configure_axis(
            labelColor="#334155",
            titleColor="#334155",
            gridColor="#E2E8F0",
            gridDash=[3, 3],
            domainColor="#CBD5E1",
            tickColor="#CBD5E1",
            labelFontSize=11,
            titleFontSize=12,
        )
        .configure_legend(
            labelColor="#334155",
            titleColor="#0F172A",
            labelFontSize=11,
            titleFontSize=12,
        )
    )


def _short_model_name(name: str) -> str:
    return (
        name.replace(" Regressor", "")
        .replace(" Regression", "")
        .replace("Multiple ", "")
    )


def _render_sidebar(raw_df: pd.DataFrame, best_name: str, best_metrics: dict) -> None:
    """Keep optional reference glossary tucked neatly in the collapsed sidebar."""
    with st.sidebar:
        st.markdown("### Quick Glossary")
        st.caption(
            f"Dataset: **{len(raw_df):,} records** (1,115 stores)  \n"
            f"Best Model: **{best_name}** (R² = {best_metrics['Test_R2'] * 100:.1f}%)"
        )
        st.divider()
        st.markdown(
            "- **Promo / Promo2**: Store-level daily promotion and continuous multi-month promo program.\n"
            "- **R² Score**: Share of daily sales variation explained by the model.\n"
            "- **MAE / RMSE**: Typical euro gap between forecast and actual daily store sales.\n"
            "- **Ablation**: Before-vs-after check proving KDD cleaning & feature engineering improved accuracy."
        )


def _render_tab_overview(
    raw_df: pd.DataFrame, cleaned_df: pd.DataFrame, prep_summary: dict
) -> None:
    """Tab 1: Clean data health summary, audit tables, and sample data."""
    _section_header(
        "Data Cleaning Summary",
        "Raw Rossmann store-day records contained closed-store days, missing store competition/promo "
        "metadata, and mixed holiday labels—all resolved before model training.",
    )

    closed_removed = (
        prep_summary["closed_store_rows_removed"]
        + prep_summary["zero_sales_open_anomalies_removed"]
    )
    c1, c2, c3, c4 = st.columns(4, gap="medium")
    with c1:
        with st.container(border=True):
            st.metric(
                "Missing Values Fixed",
                f"{prep_summary['total_missing_before']:,} → {prep_summary['total_missing_after']}",
            )
    with c2:
        with st.container(border=True):
            st.metric(
                "Closed / Zero-Sale Filtered",
                f"{closed_removed:,}",
            )
    with c3:
        with st.container(border=True):
            st.metric(
                "Holiday Labels Unified",
                f"{len(prep_summary['state_holiday_labels_before'])} → {len(prep_summary['state_holiday_labels_after'])} classes",
            )
    with c4:
        with st.container(border=True):
            st.metric(
                "Encoded Features Engineered",
                f"{prep_summary['encoded_feature_count']}",
            )

    _spacer(1.25)

    col_left, col_right = st.columns([1.2, 1.0], gap="large")
    with col_left:
        with st.container(border=True):
            st.markdown("#### Missing & Invalid Values")
            mb = prep_summary["missing_values_before"]
            audit_tbl = pd.DataFrame(
                {
                    "Column / Anomaly": [
                        "CompetitionDistance",
                        "CompetitionOpenSince (Month/Year)",
                        "Promo2Since (Week/Year/Interval)",
                        "Closed / Zero-Sales Rows",
                    ],
                    "Before": [
                        mb.get("CompetitionDistance", 0),
                        mb.get("CompetitionOpenSinceYear", 0),
                        mb.get("Promo2SinceYear", 0),
                        closed_removed,
                    ],
                    "After": [0, 0, 0, 0],
                    "How It Was Fixed": [
                        "Training-set median imputation",
                        "Zero-filled + Has_Competition_Info flag",
                        "Zero-filled + IsPromo2Month indicator",
                        "Filtered to active store-days (Open=1, Sales>0)",
                    ],
                }
            )
            st.dataframe(audit_tbl, width="stretch", hide_index=True)

    with col_right:
        with st.container(border=True):
            st.markdown("#### Standardized Holiday Labels")
            hol_after = prep_summary["state_holiday_labels_after"]
            label_map_df = pd.DataFrame(
                [
                    {
                        "Raw Labels": '0, "0"',
                        "Clean Label": "None",
                        "Active Records": hol_after.get("None", 0),
                    },
                    {
                        "Raw Labels": '"a"',
                        "Clean Label": "Public",
                        "Active Records": hol_after.get("Public", 0),
                    },
                    {
                        "Raw Labels": '"b"',
                        "Clean Label": "Easter",
                        "Active Records": hol_after.get("Easter", 0),
                    },
                    {
                        "Raw Labels": '"c"',
                        "Clean Label": "Christmas",
                        "Active Records": hol_after.get("Christmas", 0),
                    },
                ]
            )
            st.dataframe(label_map_df, width="stretch", hide_index=True)

    _spacer(1.25)
    with st.container(border=True):
        st.markdown("#### Dataset Preview")
        view_mode = st.segmented_control(
            "Dataset Version",
            ["Cleaned Data (After)", "Raw Data (Before)"],
            default="Cleaned Data (After)",
            label_visibility="collapsed",
        )
        if view_mode == "Raw Data (Before)":
            st.dataframe(raw_df.head(8), width="stretch", hide_index=True)
        else:
            st.dataframe(cleaned_df.head(8), width="stretch", hide_index=True)


def _render_tab_insights(cleaned_df: pd.DataFrame) -> None:
    """Tab 2: Interactive filters and Altair exploratory sales visualizations."""
    _section_header(
        "Explore Sales Drivers",
        "Filter by store format, competition distance tier, or promo status—then hover, click "
        "legend items, or scroll-zoom on any chart to explore how promotions and store type drive sales.",
    )

    with st.container(border=True):
        f1, f2, f3 = st.columns(3, gap="medium")
        store_opts = ["All Store Types"] + sorted(cleaned_df["StoreType"].unique().tolist())
        tier_opts = ["All Distance Tiers"] + list(COMP_LABELS)
        promo_opts = ["All Days", "Promo Active", "No Promo"]

        selected_store = f1.selectbox(
            "Store Type",
            store_opts,
            index=0,
            format_func=lambda x: STORE_TYPE_DISPLAY.get(x, x),
        )
        selected_tier = f2.selectbox("Competition Distance Tier", tier_opts, index=0)
        selected_promo = f3.selectbox("Promo Status", promo_opts, index=0)

    filtered_df = cleaned_df.copy()
    if selected_store != "All Store Types":
        filtered_df = filtered_df[filtered_df["StoreType"] == selected_store]
    if selected_tier != "All Distance Tiers":
        filtered_df = filtered_df[filtered_df["Competition_Tier"] == selected_tier]
    if selected_promo == "Promo Active":
        filtered_df = filtered_df[filtered_df["Promo"] == 1]
    elif selected_promo == "No Promo":
        filtered_df = filtered_df[filtered_df["Promo"] == 0]

    _spacer(0.85)
    if filtered_df.empty:
        st.warning("No records match this filter selection. Try widening one of the dropdowns.")
        return

    k1, k2, k3 = st.columns(3, gap="medium")
    with k1:
        with st.container(border=True):
            st.metric("Matching Sample Records", f"{len(filtered_df):,}")
    with k2:
        with st.container(border=True):
            st.metric("Average Daily Sales", f"€{filtered_df[TARGET_COL].mean():,.2f}")
    with k3:
        with st.container(border=True):
            st.metric("Median Daily Sales", f"€{filtered_df[TARGET_COL].median():,.2f}")

    _spacer(1.0)
    chart_c1, chart_c2 = st.columns(2, gap="large")

    with chart_c1:
        with st.container(border=True):
            st.markdown("#### Competition Distance vs. Daily Sales")
            st.caption("Click a store type in the legend to highlight; drag or scroll to pan and zoom.")
            sample_pts = filtered_df.sample(min(1500, len(filtered_df)), random_state=42).copy()
            sample_pts["Store_Type_Label"] = sample_pts["StoreType"].map(
                lambda x: STORE_TYPE_DISPLAY.get(x, x)
            )
            store_sel = alt.selection_point(fields=["Store_Type_Label"], bind="legend")
            scatter = (
                alt.Chart(sample_pts)
                .mark_circle(size=40)
                .encode(
                    x=alt.X(
                        "CompetitionDistance:Q",
                        title="Nearest Competitor Distance (m)",
                        axis=alt.Axis(format=",.0f"),
                    ),
                    y=alt.Y(
                        f"{TARGET_COL}:Q",
                        title="Daily Store Sales (€)",
                        axis=EURO_AXIS,
                    ),
                    color=alt.Color(
                        "Store_Type_Label:N",
                        title="Store Type",
                        scale=alt.Scale(range=OUTLET_COLORS),
                    ),
                    opacity=alt.condition(store_sel, alt.value(0.65), alt.value(0.08)),
                    tooltip=[
                        alt.Tooltip("Store:Q", title="Store ID"),
                        alt.Tooltip("Store_Type_Label:N", title="Store Type"),
                        alt.Tooltip("Assortment:N", title="Assortment"),
                        alt.Tooltip("CompetitionDistance:Q", title="Competition Dist (m)", format=",.0f"),
                        alt.Tooltip("Promo:Q", title="Promo Active"),
                        alt.Tooltip(f"{TARGET_COL}:Q", title="Daily Sales (€)", format=",.2f"),
                    ],
                )
                .add_params(store_sel)
                .properties(height=340)
                .interactive()
            )
            st.altair_chart(_style_altair(scatter), width="stretch")

    with chart_c2:
        with st.container(border=True):
            st.markdown("#### Average Daily Sales by Day of Week")
            st.caption("Hover any bar for average, median, and record volume.")
            dow_stats = (
                filtered_df.groupby("DayOfWeek", as_index=False)[TARGET_COL]
                .agg(Mean_Sales="mean", Median_Sales="median", Records="count")
                .sort_values("DayOfWeek")
            )
            dow_stats["Day_Name"] = dow_stats["DayOfWeek"].map(lambda d: DOW_DISPLAY.get(int(d), str(d)))
            dow_order = [DOW_DISPLAY[i] for i in sorted(DOW_DISPLAY.keys())]

            bar_chart = (
                alt.Chart(dow_stats)
                .mark_bar(cornerRadiusEnd=4, color="#1E40AF")
                .encode(
                    x=alt.X("Mean_Sales:Q", title="Average Daily Sales (€)", axis=EURO_AXIS),
                    y=alt.Y("Day_Name:N", sort=dow_order, title=None),
                    tooltip=[
                        alt.Tooltip("Day_Name:N", title="Day of Week"),
                        alt.Tooltip("Mean_Sales:Q", title="Average Sales (€)", format=",.2f"),
                        alt.Tooltip("Median_Sales:Q", title="Median Sales (€)", format=",.2f"),
                        alt.Tooltip("Records:Q", title="Records", format=","),
                    ],
                )
                .properties(height=340)
            )
            st.altair_chart(_style_altair(bar_chart), width="stretch")

    _spacer(1.0)
    dist_c1, dist_c2 = st.columns(2, gap="large")

    with dist_c1:
        with st.container(border=True):
            st.markdown("#### Sales Distribution by Store Type & Distance Tier")
            dist_dim = st.segmented_control(
                "Distribution Grouping",
                ["By Store Type", "By Competition Tier"],
                default="By Store Type",
                label_visibility="collapsed",
            )
            if dist_dim == "By Competition Tier":
                group_col = "Competition_Tier"
                order = list(COMP_LABELS)
                x_title = "Competition Distance Tier"
                box_color = "#EA580C"
            else:
                group_col = "StoreType"
                order = (
                    filtered_df.groupby("StoreType")[TARGET_COL]
                    .median()
                    .sort_values()
                    .index.tolist()
                )
                x_title = "Store Type (a, b, c, d)"
                box_color = "#1E40AF"

            dist_stats = (
                filtered_df.groupby(group_col, as_index=False)[TARGET_COL]
                .agg(
                    Q1=lambda s: float(np.percentile(s, 25)),
                    Median="median",
                    Q3=lambda s: float(np.percentile(s, 75)),
                    P05=lambda s: float(np.percentile(s, 5)),
                    P95=lambda s: float(np.percentile(s, 95)),
                    Mean="mean",
                    Records="count",
                )
            )
            base = alt.Chart(dist_stats).encode(
                x=alt.X(f"{group_col}:N", sort=order, title=x_title, axis=alt.Axis(labelAngle=-15)),
                tooltip=[
                    alt.Tooltip(f"{group_col}:N", title=x_title),
                    alt.Tooltip("Median:Q", title="Median Sales (€)", format=",.0f"),
                    alt.Tooltip("Mean:Q", title="Mean Sales (€)", format=",.0f"),
                    alt.Tooltip("Q1:Q", title="25th Percentile (€)", format=",.0f"),
                    alt.Tooltip("Q3:Q", title="75th Percentile (€)", format=",.0f"),
                    alt.Tooltip("P05:Q", title="5th Percentile (€)", format=",.0f"),
                    alt.Tooltip("P95:Q", title="95th Percentile (€)", format=",.0f"),
                    alt.Tooltip("Records:Q", title="Records", format=","),
                ],
            )
            whisker = base.mark_rule(color="#64748B", strokeWidth=2).encode(
                y=alt.Y("P05:Q", title="Daily Store Sales (€)", axis=EURO_AXIS),
                y2="P95:Q",
            )
            iqr_box = base.mark_bar(size=36, cornerRadius=4, color=box_color, opacity=0.82).encode(
                y="Q1:Q",
                y2="Q3:Q",
            )
            median_tick = base.mark_tick(color="#FFFFFF", thickness=2.5, size=36).encode(
                y="Median:Q"
            )
            st.altair_chart(_style_altair((whisker + iqr_box + median_tick).properties(height=300)), width="stretch")

    with dist_c2:
        with st.container(border=True):
            st.markdown("#### Feature Correlation Matrix")
            st.caption("Pearson correlation across numerical features and daily store sales.")
            corr_cols = [
                "DayOfWeek",
                "Promo",
                "CompetitionDistance",
                "Store_Mean_Sales",
                "Store_Promo_Mean",
                TARGET_COL,
            ]
            corr_mat = filtered_df[corr_cols].corr().round(3)
            corr_long = (
                corr_mat.reset_index()
                .melt(id_vars="index", var_name="Feature_Y", value_name="Correlation")
                .rename(columns={"index": "Feature_X"})
            )
            corr_long["Corr_Label"] = corr_long["Correlation"].map(lambda v: f"{v:.2f}")
            heat = alt.Chart(corr_long).encode(
                x=alt.X("Feature_X:N", sort=corr_cols, title=None, axis=alt.Axis(labelAngle=-22)),
                y=alt.Y("Feature_Y:N", sort=corr_cols, title=None),
                tooltip=[
                    alt.Tooltip("Feature_X:N", title="Feature 1"),
                    alt.Tooltip("Feature_Y:N", title="Feature 2"),
                    alt.Tooltip("Correlation:Q", title="Pearson r", format=".3f"),
                ],
            )
            rects = heat.mark_rect(stroke="#FFFFFF", strokeWidth=1.5).encode(
                color=alt.Color(
                    "Correlation:Q",
                    scale=alt.Scale(scheme="redblue", domain=[-1, 1], reverse=True),
                    legend=alt.Legend(title="Pearson r"),
                )
            )
            labels = heat.mark_text(fontSize=10.5, fontWeight="bold").encode(
                text="Corr_Label:N",
                color=alt.condition(
                    "abs(datum.Correlation) > 0.55",
                    alt.value("#FFFFFF"),
                    alt.value("#0F172A"),
                ),
            )
            st.altair_chart(_style_altair((rects + labels).properties(height=338)), width="stretch")


def _render_tab_benchmarks(
    model_comp_df: pd.DataFrame,
    ablation_df: pd.DataFrame,
    preds_df: pd.DataFrame,
    imp_df: pd.DataFrame,
    coef_df: pd.DataFrame,
    best_name: str,
    best_metrics: dict,
) -> None:
    """Tab 3: Interactive model accuracy, cleaning impact, and diagnostics/drivers."""
    _section_header(
        "Model Performance & Verification",
        f"**{best_name}** achieved the best accuracy, explaining **{best_metrics['Test_R2'] * 100:.1f}%** "
        f"of daily sales variation with an average error of **€{best_metrics['Test_MAE']:,.0f}** "
        f"(RMSE **€{best_metrics['Test_RMSE']:,.0f}**, MAPE **{best_metrics['Test_MAPE_Pct']:.1f}%**).",
    )

    sub_view = st.segmented_control(
        "Benchmark View",
        ["Model Accuracy", "Cleaning Impact (Before vs. After)", "Key Sales Drivers"],
        default="Model Accuracy",
        label_visibility="collapsed",
    )
    if sub_view is None:
        sub_view = "Model Accuracy"

    _spacer(1.0)

    if sub_view == "Model Accuracy":
        display_comp = model_comp_df.rename(
            columns={
                "Test_R2": "Accuracy (R²)",
                "CV_5Fold_R2": "5-Fold CV R²",
                "Test_MAE": "Avg Error (MAE)",
                "Test_RMSE": "RMSE (€)",
                "Test_MAPE_Pct": "MAPE (%)",
            }
        )[["Model", "Accuracy (R²)", "5-Fold CV R²", "Avg Error (MAE)", "RMSE (€)", "MAPE (%)"]]

        with st.container(border=True):
            st.markdown("#### Model Comparison (Unseen Test Data & 5-Fold CV)")
            st.dataframe(
                display_comp.style.highlight_min(
                    subset=["Avg Error (MAE)", "RMSE (€)", "MAPE (%)"],
                    color="#DCFCE7",
                ).highlight_max(
                    subset=["Accuracy (R²)", "5-Fold CV R²"],
                    color="#DCFCE7",
                ),
                width="stretch",
                hide_index=True,
                column_config={
                    "Accuracy (R²)": st.column_config.NumberColumn(format="%.4f"),
                    "5-Fold CV R²": st.column_config.NumberColumn(format="%.4f"),
                    "Avg Error (MAE)": st.column_config.NumberColumn(format="€%.0f"),
                    "RMSE (€)": st.column_config.NumberColumn(format="€%.0f"),
                    "MAPE (%)": st.column_config.NumberColumn(format="%.2f%%"),
                },
            )

        _spacer(1.0)
        comp_long = model_comp_df.copy()
        comp_long["Short_Model"] = comp_long["Model"].map(_short_model_name)
        model_order = comp_long.sort_values("Test_RMSE", ascending=True)["Short_Model"].tolist()

        rmse_melted = comp_long.melt(
            id_vars=["Model", "Short_Model", "Tuned_Hyperparameters", "Test_MAE", "Test_MAPE_Pct"],
            value_vars=["Test_RMSE", "CV_5Fold_RMSE"],
            var_name="Evaluation",
            value_name="RMSE",
        )
        rmse_melted["Evaluation"] = rmse_melted["Evaluation"].replace(
            {"Test_RMSE": "80/20 Test Split", "CV_5Fold_RMSE": "5-Fold CV"}
        )

        r2_melted = comp_long.melt(
            id_vars=["Model", "Short_Model", "Tuned_Hyperparameters", "Test_MAE", "Test_MAPE_Pct"],
            value_vars=["Test_R2", "CV_5Fold_R2"],
            var_name="Evaluation",
            value_name="R2",
        )
        r2_melted["Evaluation"] = r2_melted["Evaluation"].replace(
            {"Test_R2": "80/20 Test Split", "CV_5Fold_R2": "5-Fold CV"}
        )
        r2_min = max(0.0, float(np.floor(r2_melted["R2"].min() * 10.0) / 10.0) - 0.05)

        m_col1, m_col2 = st.columns(2, gap="large")
        with m_col1:
            with st.container(border=True):
                st.markdown("#### Prediction Error Comparison (RMSE)")
                rmse_chart = (
                    alt.Chart(rmse_melted)
                    .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
                    .encode(
                        x=alt.X("Short_Model:N", sort=model_order, title=None, axis=alt.Axis(labelAngle=-15)),
                        xOffset="Evaluation:N",
                        y=alt.Y("RMSE:Q", title="RMSE (€ — Lower is Better)", axis=EURO_AXIS),
                        color=alt.Color(
                            "Evaluation:N",
                            scale=alt.Scale(range=["#1E40AF", "#60A5FA"]),
                            legend=alt.Legend(orient="top", title=None),
                        ),
                        tooltip=[
                            alt.Tooltip("Model:N", title="Model"),
                            alt.Tooltip("Evaluation:N", title="Split"),
                            alt.Tooltip("RMSE:Q", title="RMSE (€)", format=",.2f"),
                            alt.Tooltip("Test_MAE:Q", title="Test MAE (€)", format=",.2f"),
                            alt.Tooltip("Tuned_Hyperparameters:N", title="Hyperparameters"),
                        ],
                    )
                    .properties(height=320)
                )
                st.altair_chart(_style_altair(rmse_chart), width="stretch")

        with m_col2:
            with st.container(border=True):
                st.markdown("#### Variance Explained Comparison (R²)")
                r2_chart = (
                    alt.Chart(r2_melted)
                    .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
                    .encode(
                        x=alt.X("Short_Model:N", sort=model_order, title=None, axis=alt.Axis(labelAngle=-15)),
                        xOffset="Evaluation:N",
                        y=alt.Y("R2:Q", title="R² Score (Higher is Better)", scale=alt.Scale(domain=[r2_min, 1.0])),
                        color=alt.Color(
                            "Evaluation:N",
                            scale=alt.Scale(range=["#059669", "#6EE7B7"]),
                            legend=alt.Legend(orient="top", title=None),
                        ),
                        tooltip=[
                            alt.Tooltip("Model:N", title="Model"),
                            alt.Tooltip("Evaluation:N", title="Split"),
                            alt.Tooltip("R2:Q", title="R² Score", format=".4f"),
                            alt.Tooltip("Test_MAPE_Pct:Q", title="Test MAPE (%)", format=".2f"),
                            alt.Tooltip("Tuned_Hyperparameters:N", title="Hyperparameters"),
                        ],
                    )
                    .properties(height=320)
                )
                st.altair_chart(_style_altair(r2_chart), width="stretch")

    elif sub_view == "Cleaning Impact (Before vs. After)":
        display_ablation = ablation_df.rename(
            columns={
                "Stage": "Stage",
                "Test_R2": "Accuracy (R²)",
                "Test_RMSE": "RMSE (€)",
                "Test_MAE": "Avg Error (MAE)",
            }
        )[["Model", "Stage", "Accuracy (R²)", "RMSE (€)", "Avg Error (MAE)"]]

        reduction_notes = []
        for m_name in ablation_df["Model"].unique():
            sub = ablation_df[ablation_df["Model"] == m_name]
            before_row = sub[sub["Stage"].str.startswith("Before")]
            after_row = sub[sub["Stage"].str.startswith("After")]
            if not before_row.empty and not after_row.empty:
                b_rmse = float(before_row["Test_RMSE"].iloc[0])
                a_rmse = float(after_row["Test_RMSE"].iloc[0])
                pct = (b_rmse - a_rmse) / b_rmse * 100.0
                reduction_notes.append(f"{_short_model_name(m_name)} RMSE dropped by **{pct:.1f}%**")

        with st.container(border=True):
            st.markdown("#### Error Reduction from KDD Cleaning & Feature Engineering")
            st.caption(
                "Each model was evaluated on raw inputs vs. our full KDD pipeline: "
                + ", ".join(reduction_notes)
                + "."
            )
            st.dataframe(
                display_ablation,
                width="stretch",
                hide_index=True,
                column_config={
                    "Accuracy (R²)": st.column_config.NumberColumn(format="%.4f"),
                    "RMSE (€)": st.column_config.NumberColumn(format="€%.0f"),
                    "Avg Error (MAE)": st.column_config.NumberColumn(format="€%.0f"),
                },
            )

        _spacer(1.0)
        ab_plot_df = ablation_df.copy()
        ab_plot_df["Short_Model"] = ab_plot_df["Model"].map(_short_model_name)
        ab_order = [_short_model_name(m) for m in ablation_df["Model"].unique()]

        ab_c1, ab_c2 = st.columns(2, gap="large")
        with ab_c1:
            with st.container(border=True):
                st.markdown("#### RMSE Before vs. After KDD Pipeline")
                ab_rmse = (
                    alt.Chart(ab_plot_df)
                    .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
                    .encode(
                        x=alt.X("Short_Model:N", sort=ab_order, title=None, axis=alt.Axis(labelAngle=-12)),
                        xOffset="Stage:N",
                        y=alt.Y("Test_RMSE:Q", title="Test RMSE (€ — Lower is Better)", axis=EURO_AXIS),
                        color=alt.Color(
                            "Stage:N",
                            scale=alt.Scale(range=["#EA580C", "#059669"]),
                            legend=alt.Legend(orient="top", title=None),
                        ),
                        tooltip=[
                            alt.Tooltip("Model:N", title="Model"),
                            alt.Tooltip("Stage:N", title="Pipeline Stage"),
                            alt.Tooltip("Test_RMSE:Q", title="Test RMSE (€)", format=",.2f"),
                            alt.Tooltip("Test_MAE:Q", title="Test MAE (€)", format=",.2f"),
                            alt.Tooltip("Test_R2:Q", title="Test R²", format=".4f"),
                        ],
                    )
                    .properties(height=320)
                )
                st.altair_chart(_style_altair(ab_rmse), width="stretch")

        with ab_c2:
            with st.container(border=True):
                st.markdown("#### R² Score Before vs. After KDD Pipeline")
                ab_r2 = (
                    alt.Chart(ab_plot_df)
                    .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
                    .encode(
                        x=alt.X("Short_Model:N", sort=ab_order, title=None, axis=alt.Axis(labelAngle=-12)),
                        xOffset="Stage:N",
                        y=alt.Y("Test_R2:Q", title="Test R² (Higher is Better)", scale=alt.Scale(domain=[0.0, 1.0])),
                        color=alt.Color(
                            "Stage:N",
                            scale=alt.Scale(range=["#EA580C", "#059669"]),
                            legend=alt.Legend(orient="top", title=None),
                        ),
                        tooltip=[
                            alt.Tooltip("Model:N", title="Model"),
                            alt.Tooltip("Stage:N", title="Pipeline Stage"),
                            alt.Tooltip("Test_R2:Q", title="Test R²", format=".4f"),
                            alt.Tooltip("CV_5Fold_R2:Q", title="5-Fold CV R²", format=".4f"),
                            alt.Tooltip("Test_RMSE:Q", title="Test RMSE (€)", format=",.2f"),
                        ],
                    )
                    .properties(height=320)
                )
                st.altair_chart(_style_altair(ab_r2), width="stretch")

    else:
        d1, d2 = st.columns(2, gap="large")
        with d1:
            with st.container(border=True):
                st.markdown(f"#### Actual vs. Predicted Sales ({best_name})")
                st.caption("Click a store type in the legend to isolate; dashed line marks ideal y = x predictions.")
                plot_preds = preds_df.sample(min(2000, len(preds_df)), random_state=42).copy()
                plot_preds["Store_Type_Label"] = plot_preds["StoreType"].map(
                    lambda x: STORE_TYPE_DISPLAY.get(x, x)
                )
                max_val = float(max(plot_preds["Actual_Sales"].max(), plot_preds["Predicted_Sales"].max())) * 1.03
                store_sel = alt.selection_point(fields=["Store_Type_Label"], bind="legend")
                diag_df = pd.DataFrame({"x": [0.0, max_val], "y": [0.0, max_val]})

                pts = (
                    alt.Chart(plot_preds)
                    .mark_circle(size=34)
                    .encode(
                        x=alt.X("Actual_Sales:Q", title="Actual Sales (€)", scale=alt.Scale(domain=[0, max_val]), axis=EURO_AXIS),
                        y=alt.Y("Predicted_Sales:Q", title="Predicted Sales (€)", scale=alt.Scale(domain=[0, max_val]), axis=EURO_AXIS),
                        color=alt.Color("Store_Type_Label:N", title="Store Type", scale=alt.Scale(range=OUTLET_COLORS)),
                        opacity=alt.condition(store_sel, alt.value(0.55), alt.value(0.06)),
                        tooltip=[
                            alt.Tooltip("Store:Q", title="Store ID"),
                            alt.Tooltip("Store_Type_Label:N", title="Store Type"),
                            alt.Tooltip("Date:N", title="Date"),
                            alt.Tooltip("Promo:Q", title="Promo"),
                            alt.Tooltip("Actual_Sales:Q", title="Actual (€)", format=",.2f"),
                            alt.Tooltip("Predicted_Sales:Q", title="Predicted (€)", format=",.2f"),
                            alt.Tooltip("Residual_Error:Q", title="Residual (€)", format="+,.2f"),
                        ],
                    )
                    .add_params(store_sel)
                    .interactive()
                )
                ideal_line = (
                    alt.Chart(diag_df)
                    .mark_line(color="#DC2626", strokeDash=[6, 4], strokeWidth=2)
                    .encode(x="x:Q", y="y:Q")
                )
                st.altair_chart(_style_altair((pts + ideal_line).properties(height=340)), width="stretch")

        with d2:
            with st.container(border=True):
                std_res = float(preds_df["Residual_Error"].std())
                st.markdown(f"#### Residual Error Distribution (SD = €{std_res:,.0f})")
                st.caption("Centered around zero across unseen Rossmann test store-days.")
                hist = (
                    alt.Chart(preds_df)
                    .mark_bar(color="#2563EB", opacity=0.82, cornerRadiusTopLeft=2, cornerRadiusTopRight=2)
                    .encode(
                        x=alt.X("Residual_Error:Q", bin=alt.Bin(maxbins=40), title="Residual Error (Actual − Predicted €)", axis=EURO_AXIS),
                        y=alt.Y("count():Q", title="Test Records"),
                        tooltip=[
                            alt.Tooltip("Residual_Error:Q", bin=alt.Bin(maxbins=40), title="Error Bin (€)", format=",.0f"),
                            alt.Tooltip("count():Q", title="Count", format=","),
                        ],
                    )
                )
                zero_rule = alt.Chart(pd.DataFrame({"x": [0.0]})).mark_rule(
                    color="#DC2626", strokeDash=[5, 4], strokeWidth=2
                ).encode(x="x:Q")
                st.altair_chart(_style_altair((hist + zero_rule).properties(height=340)), width="stretch")

        _spacer(1.0)
        f1, f2 = st.columns(2, gap="large")
        with f1:
            with st.container(border=True):
                st.markdown("#### Random Forest Feature Importances (Top 12)")
                top_imp = imp_df.head(12).copy()
                imp_chart = (
                    alt.Chart(top_imp)
                    .mark_bar(cornerRadiusEnd=4, color="#1E40AF")
                    .encode(
                        x=alt.X("Importance_Pct:Q", title="Relative Importance (%)"),
                        y=alt.Y("Feature:N", sort="-x", title=None),
                        tooltip=[
                            alt.Tooltip("Feature:N", title="Feature"),
                            alt.Tooltip("Importance_Pct:Q", title="Importance (%)", format=".2f"),
                        ],
                    )
                    .properties(height=340)
                )
                st.altair_chart(_style_altair(imp_chart), width="stretch")

        with f2:
            with st.container(border=True):
                st.markdown("#### Multiple Linear Regression Drivers (Top 12)")
                top_lr = coef_df.head(12).copy()
                lr_chart = (
                    alt.Chart(top_lr)
                    .mark_bar(cornerRadius=3)
                    .encode(
                        x=alt.X("Coefficient:Q", title="Standardized Coefficient (€ Impact)", axis=EURO_AXIS),
                        y=alt.Y("Feature:N", sort=top_lr["Feature"].tolist(), title=None),
                        color=alt.Color(
                            "Direction:N",
                            scale=alt.Scale(domain=["Positive (+)", "Negative (-)"], range=["#059669", "#EA580C"]),
                            legend=alt.Legend(orient="top", title=None),
                        ),
                        tooltip=[
                            alt.Tooltip("Feature:N", title="Feature"),
                            alt.Tooltip("Coefficient:Q", title="Coefficient (€)", format="+,.2f"),
                            alt.Tooltip("Direction:N", title="Effect"),
                        ],
                    )
                    .properties(height=340)
                )
                zero_coef_rule = alt.Chart(pd.DataFrame({"x": [0.0]})).mark_rule(color="#0F172A", strokeWidth=1).encode(x="x:Q")
                st.altair_chart(_style_altair(lr_chart + zero_coef_rule), width="stretch")


def _render_tab_predictor(cleaned_df: pd.DataFrame, model, best_name: str) -> None:
    """Tab 4: Clean, uncluttered live sales estimator with interactive benchmark chart."""
    _section_header(
        "Live Sales Estimator",
        f"Enter a store profile, promo status, and date to forecast daily store sales ({best_name}).",
    )

    left_col, right_col = st.columns([1.1, 1.0], gap="large")

    with left_col:
        with st.container(border=True):
            with st.form("live_prediction_form"):
                st.markdown("#### Store & Calendar Inputs")

                c1, c2 = st.columns(2, gap="medium")
                with c1:
                    store_id = st.number_input(
                        "Store ID (1–1,115, or 0 for New Store)",
                        min_value=0,
                        max_value=1115,
                        value=1,
                        step=1,
                    )
                    store_type = st.selectbox(
                        "Store Type",
                        list(STORE_TYPE_DISPLAY.keys()),
                        index=2,
                        format_func=lambda k: STORE_TYPE_DISPLAY[k],
                    )
                    assortment = st.selectbox(
                        "Assortment Level",
                        list(ASSORTMENT_DISPLAY.keys()),
                        index=0,
                        format_func=lambda k: ASSORTMENT_DISPLAY[k],
                    )

                with c2:
                    forecast_date = st.date_input(
                        "Forecast Date",
                        value=dt.date(2015, 7, 15),
                        min_value=dt.date(2013, 1, 1),
                        max_value=dt.date(2016, 12, 31),
                    )
                    promo_active = st.selectbox(
                        "Daily Promotion Active?",
                        [1, 0],
                        index=0,
                        format_func=lambda v: "Yes (Promo Active)" if v == 1 else "No (Regular Day)",
                    )
                    comp_dist = st.slider(
                        "Nearest Competitor Distance (m)",
                        min_value=20,
                        max_value=30000,
                        value=1270,
                        step=50,
                    )

                with st.expander("Optional Store & Holiday Details"):
                    a1, a2 = st.columns(2, gap="medium")
                    with a1:
                        state_holiday = st.selectbox(
                            "State Holiday",
                            list(HOLIDAY_DISPLAY.keys()),
                            index=0,
                            format_func=lambda k: HOLIDAY_DISPLAY[k],
                        )
                        school_holiday = st.selectbox(
                            "School Holiday",
                            [0, 1],
                            index=0,
                            format_func=lambda v: "Yes" if v == 1 else "No",
                        )
                    with a2:
                        promo2 = st.selectbox(
                            "Promo2 Continuous Program",
                            [0, 1],
                            index=0,
                            format_func=lambda v: "Enrolled" if v == 1 else "Not Enrolled",
                        )

                _spacer(0.35)
                st.form_submit_button(
                    "Calculate Sales Forecast",
                    type="primary",
                    width="stretch",
                )

    day_of_week = forecast_date.isoweekday()
    input_row = pd.DataFrame(
        [
            {
                "Store": int(store_id),
                "DayOfWeek": int(day_of_week),
                "Date": forecast_date.isoformat(),
                "Open": 1,
                "Promo": int(promo_active),
                "StateHoliday": "0" if state_holiday == "None" else {"Public": "a", "Easter": "b", "Christmas": "c"}[state_holiday],
                "SchoolHoliday": int(school_holiday),
                "StoreType": store_type,
                "Assortment": assortment,
                "CompetitionDistance": float(comp_dist),
                "CompetitionOpenSinceMonth": 9.0,
                "CompetitionOpenSinceYear": 2008.0,
                "Promo2": int(promo2),
                "Promo2SinceWeek": 13.0 if promo2 == 1 else np.nan,
                "Promo2SinceYear": 2012.0 if promo2 == 1 else np.nan,
                "PromoInterval": "Jan,Apr,Jul,Oct" if promo2 == 1 else np.nan,
            }
        ]
    )

    predicted_sales = max(float(model.predict(input_row)[0]), 0.0)
    catalog_avg = float(cleaned_df[TARGET_COL].mean())
    type_subset = cleaned_df.loc[cleaned_df["StoreType"] == store_type, TARGET_COL]
    store_type_avg = float(type_subset.mean()) if not type_subset.empty else catalog_avg
    diff_pct = (predicted_sales - store_type_avg) / store_type_avg * 100.0
    day_label = DOW_DISPLAY.get(day_of_week, str(day_of_week))

    with right_col:
        with st.container(border=True):
            st.markdown(
                f"""
                <div class="forecast-box">
                    <div class="forecast-label">Estimated Daily Store Sales</div>
                    <div class="forecast-value">€{predicted_sales:,.2f}</div>
                    <div class="forecast-delta">
                        <strong>{diff_pct:+.1f}%</strong> vs. {STORE_TYPE_DISPLAY[store_type]} average (€{store_type_avg:,.2f}) &bull; {day_label}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.markdown("#### Forecast vs. Store Benchmarks")
            type_short = f"Type {store_type.upper()} Avg"
            bench_order = ["Your Forecast", type_short, "All Stores Avg"]
            bench_df = pd.DataFrame(
                [
                    {"Benchmark": "Your Forecast", "Sales": predicted_sales},
                    {"Benchmark": type_short, "Sales": store_type_avg},
                    {"Benchmark": "All Stores Avg", "Sales": catalog_avg},
                ]
            )
            bench_df["Label"] = bench_df["Sales"].map(lambda v: f"€{v:,.0f}")
            max_val = max(float(bench_df["Sales"].max()) * 1.22, 1000.0)

            base = alt.Chart(bench_df).encode(
                y=alt.Y("Benchmark:N", sort=bench_order, title=None),
                tooltip=[
                    alt.Tooltip("Benchmark:N", title="Metric"),
                    alt.Tooltip("Sales:Q", title="Daily Sales (€)", format=",.2f"),
                ],
            )
            bars = base.mark_bar(size=28, cornerRadiusEnd=4).encode(
                x=alt.X("Sales:Q", title="Daily Store Sales (€)", scale=alt.Scale(domain=[0, max_val]), axis=EURO_AXIS),
                color=alt.Color(
                    "Benchmark:N",
                    scale=alt.Scale(domain=bench_order, range=["#1E40AF", "#60A5FA", "#94A3B8"]),
                    legend=None,
                ),
            )
            text = base.mark_text(align="left", dx=6, fontSize=12, fontWeight="bold", color="#0F172A").encode(
                x="Sales:Q",
                text="Label:N",
            )
            st.altair_chart(_style_altair((bars + text).properties(height=190)), width="stretch")


def main() -> None:
    """Entrypoint for the Rossmann Retail Sales Forecasting dashboard."""
    _inject_custom_css()

    if not (OUTPUTS_DIR / "best_model.pkl").exists():
        st.error(
            "Model artifacts not found in `outputs/`. Run `python -m src.train_evaluate` "
            "and `python -m src.visualizations` first."
        )
        st.stop()

    data = load_dashboard_data()
    model = load_best_model()

    raw_df = data["raw_df"]
    cleaned_df = data["cleaned_df"]
    prep_summary = data["prep_summary"]
    model_comp_df = data["model_comp_df"]
    ablation_df = data["ablation_df"]
    preds_df = data["preds_df"]
    imp_df = data["imp_df"]
    coef_df = data["coef_df"]
    metadata = data["metadata"]

    best_name = metadata["best_model_name"]
    best_metrics = metadata["best_model_metrics"]

    _render_sidebar(raw_df, best_name, best_metrics)

    st.markdown('<h1 class="page-title">Retail Store Sales Forecasting</h1>', unsafe_allow_html=True)
    st.markdown(
        '<p class="page-subtitle">'
        f"Predict daily store-level sales across {len(raw_df):,} real Rossmann retail records — from raw data "
        "cleanup and interactive sales drivers to model benchmarks and live forecasting."
        "</p>",
        unsafe_allow_html=True,
    )

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "Overview & Data Health",
            "Sales Drivers & Insights",
            "Model Benchmarks",
            "Live Sales Estimator",
        ]
    )

    with tab1:
        _render_tab_overview(raw_df, cleaned_df, prep_summary)

    with tab2:
        _render_tab_insights(cleaned_df)

    with tab3:
        _render_tab_benchmarks(
            model_comp_df, ablation_df, preds_df, imp_df, coef_df, best_name, best_metrics
        )

    with tab4:
        _render_tab_predictor(cleaned_df, model, best_name)


if __name__ == "__main__":
    main()
