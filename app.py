"""Interactive Streamlit Dashboard for Retail Sales Forecasting.

Clean, client-friendly dashboard presenting:
1. Overview & Data Health
2. Sales Drivers & Insights
3. Model Benchmarks
4. Live Sales Estimator
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import pandas as pd
import seaborn as sns
import streamlit as st

from src.data_loader import ITEM_TYPES, RAW_DATA_PATH, load_retail_dataset
from src.preprocessing import (
    MRP_BINS,
    MRP_LABELS,
    PREPROCESSED_DATA_PATH,
    PREPROCESSING_SUMMARY_PATH,
    REFERENCE_YEAR,
    TARGET_COL,
)

PROJECT_ROOT = Path(__file__).resolve().parent
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
PLOTS_DIR = OUTPUTS_DIR / "plots"

CATEGORY_DISPLAY = {
    "FD": "Food",
    "DR": "Drinks",
    "NC": "Non-Consumable",
}
SIZE_DISPLAY = {
    "Small": "Small",
    "Medium": "Medium",
    "High": "Large",
}

st.set_page_config(
    page_title="Retail Sales Forecasting",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed",
)


@st.cache_data
def load_dashboard_data():
    """Load datasets, evaluation metrics, and preprocessing summaries."""
    raw_df, _ = load_retail_dataset(RAW_DATA_PATH)
    cleaned_df = pd.read_csv(PREPROCESSED_DATA_PATH)
    prep_summary = json.loads(PREPROCESSING_SUMMARY_PATH.read_text(encoding="utf-8"))
    model_comp_df = pd.read_csv(OUTPUTS_DIR / "model_comparison.csv")
    ablation_df = pd.read_csv(OUTPUTS_DIR / "ablation_comparison.csv")
    metadata = json.loads((OUTPUTS_DIR / "model_metadata.json").read_text(encoding="utf-8"))
    return {
        "raw_df": raw_df,
        "cleaned_df": cleaned_df,
        "prep_summary": prep_summary,
        "model_comp_df": model_comp_df,
        "ablation_df": ablation_df,
        "metadata": metadata,
    }


@st.cache_resource
def load_best_model():
    """Load serialized best-performing regression pipeline."""
    return joblib.load(OUTPUTS_DIR / "best_model.pkl")


def _inject_custom_css() -> None:
    """Apply calm spacing, clean card borders, and clear typography."""
    st.markdown(
        """
        <style>
        .block-container {
            max-width: 1160px;
            padding-top: 2rem;
            padding-bottom: 3.5rem;
            padding-left: 2.25rem;
            padding-right: 2.25rem;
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


def _style_matplotlib_ax(ax) -> None:
    """Apply clean minimalist styling to a Matplotlib axis."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.tick_params(colors="#334155", labelsize=9.5)
    ax.grid(axis="both", linestyle="--", linewidth=0.6, alpha=0.5, color="#CBD5E1")
    ax.set_axisbelow(True)


def _render_sidebar(raw_df: pd.DataFrame, best_name: str, best_metrics: dict) -> None:
    """Keep optional reference glossary tucked neatly in the collapsed sidebar."""
    with st.sidebar:
        st.markdown("### Quick Glossary")
        st.caption(
            f"Dataset: **{len(raw_df):,} records**  \n"
            f"Best Model: **{best_name}** (R² = {best_metrics['Test_R2'] * 100:.1f}%)"
        )
        st.divider()
        st.markdown(
            "- **Item MRP**: Listed maximum retail price.\n"
            "- **R² Score**: Share of sales variation explained by the model.\n"
            "- **MAE / RMSE**: Typical dollar gap between forecast and actual sales.\n"
            "- **Ablation**: Before-vs-after check proving data cleaning improved accuracy."
        )


def _render_tab_overview(
    raw_df: pd.DataFrame, cleaned_df: pd.DataFrame, prep_summary: dict
) -> None:
    """Tab 1: Clean data health summary, audit tables, and sample data."""
    _section_header(
        "Data Cleaning Summary",
        "Raw retail records had missing values, impossible 0% shelf visibility entries, and "
        "inconsistent product labels—all resolved before model training.",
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
                "0% Visibility Fixed",
                f"{prep_summary['zero_visibility_anomalies_before']:,} → {prep_summary['zero_visibility_anomalies_after']}",
            )
    with c3:
        with st.container(border=True):
            st.metric(
                "Dietary Labels Unified",
                f"{len(prep_summary['fat_content_labels_before'])} → {len(prep_summary['fat_content_labels_after'])} classes",
            )
    with c4:
        with st.container(border=True):
            st.metric(
                "Key Features Kept",
                f"{prep_summary['encoded_feature_count']} → {prep_summary['selected_feature_count']}",
            )

    _spacer(1.25)

    col_left, col_right = st.columns([1.2, 1.0], gap="large")
    with col_left:
        with st.container(border=True):
            st.markdown("#### Missing & Invalid Values")
            audit_tbl = pd.DataFrame(
                {
                    "Column": ["Item Weight", "Outlet Size", "Item Visibility (0.0)"],
                    "Before": [
                        prep_summary["missing_values_before"].get("Item_Weight", 0),
                        prep_summary["missing_values_before"].get("Outlet_Size", 0),
                        prep_summary["zero_visibility_anomalies_before"],
                    ],
                    "After": [
                        prep_summary["missing_values_after"].get("Item_Weight", 0),
                        prep_summary["missing_values_after"].get("Outlet_Size", 0),
                        prep_summary["zero_visibility_anomalies_after"],
                    ],
                    "How It Was Fixed": [
                        "Same-SKU mean → Category mean",
                        "Most common size for store format",
                        "Replaced 0.0 with SKU average",
                    ],
                }
            )
            st.dataframe(audit_tbl, width="stretch", hide_index=True)

    with col_right:
        with st.container(border=True):
            st.markdown("#### Standardized Dietary Labels")
            fat_before = prep_summary["fat_content_labels_before"]
            fat_after = prep_summary["fat_content_labels_after"]
            label_map_df = pd.DataFrame(
                [
                    {
                        "Raw Labels": "Low Fat, LF, low fat",
                        "Clean Label": "Low Fat",
                        "Records": fat_after.get("Low Fat", 0),
                    },
                    {
                        "Raw Labels": "Regular, reg",
                        "Clean Label": "Regular",
                        "Records": fat_after.get("Regular", 0),
                    },
                    {
                        "Raw Labels": "Non-food SKUs (NC)",
                        "Clean Label": "Non-Edible",
                        "Records": fat_after.get("Non-Edible", 0),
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
    """Tab 2: Interactive filters and clean exploratory sales visualizations."""
    _section_header(
        "Explore Sales Drivers",
        "Filter by store format, price tier, or product group to see how pricing and store type shape revenue.",
    )

    with st.container(border=True):
        f1, f2, f3 = st.columns(3, gap="medium")
        outlet_opts = ["All Store Formats"] + sorted(cleaned_df["Outlet_Type"].unique().tolist())
        tier_opts = ["All Price Tiers"] + list(MRP_LABELS)
        cat_opts = ["All Product Groups"] + list(CATEGORY_DISPLAY.keys())

        selected_outlet = f1.selectbox("Store Format", outlet_opts, index=0)
        selected_tier = f2.selectbox("Price Tier (MRP)", tier_opts, index=0)
        selected_cat = f3.selectbox(
            "Product Group",
            cat_opts,
            index=0,
            format_func=lambda x: CATEGORY_DISPLAY.get(x, x),
        )

    filtered_df = cleaned_df.copy()
    if selected_outlet != "All Store Formats":
        filtered_df = filtered_df[filtered_df["Outlet_Type"] == selected_outlet]
    if selected_tier != "All Price Tiers":
        filtered_df = filtered_df[filtered_df["MRP_Tier"] == selected_tier]
    if selected_cat != "All Product Groups":
        filtered_df = filtered_df[filtered_df["Item_Category"] == selected_cat]

    _spacer(0.85)
    if filtered_df.empty:
        st.warning("No records match this filter selection. Try widening one of the dropdowns.")
    else:
        k1, k2, k3 = st.columns(3, gap="medium")
        with k1:
            with st.container(border=True):
                st.metric("Matching Records", f"{len(filtered_df):,}")
        with k2:
            with st.container(border=True):
                st.metric("Average Item Sales", f"${filtered_df[TARGET_COL].mean():,.2f}")
        with k3:
            with st.container(border=True):
                st.metric("Median Item Sales", f"${filtered_df[TARGET_COL].median():,.2f}")

        _spacer(1.0)
        chart_c1, chart_c2 = st.columns(2, gap="large")

        with chart_c1:
            with st.container(border=True):
                st.markdown("#### Price vs. Sales by Store Format")
                sample_pts = filtered_df.sample(min(1400, len(filtered_df)), random_state=42)
                fig, ax = plt.subplots(figsize=(7.0, 4.4))
                sns.scatterplot(
                    data=sample_pts,
                    x="Item_MRP",
                    y=TARGET_COL,
                    hue="Outlet_Type",
                    alpha=0.58,
                    s=28,
                    edgecolor="none",
                    ax=ax,
                )
                _style_matplotlib_ax(ax)
                ax.set_xlabel("Item Retail Price — MRP ($)", fontsize=10, color="#334155")
                ax.set_ylabel("Item Outlet Sales ($)", fontsize=10, color="#334155")
                ax.yaxis.set_major_formatter(mtick.StrMethodFormatter("${x:,.0f}"))
                ax.xaxis.set_major_formatter(mtick.StrMethodFormatter("${x:,.0f}"))
                ax.legend(
                    title="Store Format",
                    frameon=True,
                    facecolor="white",
                    edgecolor="#E2E8F0",
                    fontsize=8.5,
                    title_fontsize=9,
                    loc="upper left",
                )
                fig.tight_layout(pad=1.2)
                st.pyplot(fig)
                plt.close(fig)

        with chart_c2:
            with st.container(border=True):
                st.markdown("#### Average Sales by Product Type")
                item_avg = (
                    filtered_df.groupby("Item_Type")[TARGET_COL]
                    .mean()
                    .sort_values(ascending=True)
                )
                fig, ax = plt.subplots(figsize=(7.0, 4.4))
                item_avg.plot(kind="barh", color="#1E40AF", alpha=0.88, ax=ax)
                _style_matplotlib_ax(ax)
                ax.grid(axis="y", visible=False)
                ax.set_xlabel("Average Outlet Sales ($)", fontsize=10, color="#334155")
                ax.set_ylabel("")
                ax.xaxis.set_major_formatter(mtick.StrMethodFormatter("${x:,.0f}"))
                fig.tight_layout(pad=1.2)
                st.pyplot(fig)
                plt.close(fig)


def _render_tab_benchmarks(
    model_comp_df: pd.DataFrame,
    ablation_df: pd.DataFrame,
    best_name: str,
    best_metrics: dict,
) -> None:
    """Tab 3: Focused model accuracy, cleaning impact, and key drivers."""
    _section_header(
        "Model Performance & Verification",
        f"**{best_name}** achieved the best accuracy, explaining **{best_metrics['Test_R2'] * 100:.1f}%** "
        f"of sales variation with an average error of **${best_metrics['Test_MAE']:,.0f}**.",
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
                "Test_MAE": "Avg Error (MAE)",
                "Test_RMSE": "RMSE ($)",
            }
        )[["Model", "Accuracy (R²)", "Avg Error (MAE)", "RMSE ($)"]]

        with st.container(border=True):
            st.markdown("#### Model Comparison (Unseen Test Data)")
            st.dataframe(
                display_comp.style.highlight_min(
                    subset=["Avg Error (MAE)", "RMSE ($)"],
                    color="#DCFCE7",
                ).highlight_max(
                    subset=["Accuracy (R²)"],
                    color="#DCFCE7",
                ),
                width="stretch",
                hide_index=True,
                column_config={
                    "Accuracy (R²)": st.column_config.NumberColumn(format="%.3f"),
                    "Avg Error (MAE)": st.column_config.NumberColumn(format="$%.0f"),
                    "RMSE ($)": st.column_config.NumberColumn(format="$%.0f"),
                },
            )

    elif sub_view == "Cleaning Impact (Before vs. After)":
        display_ablation = ablation_df.rename(
            columns={
                "Stage": "Stage",
                "Test_R2": "Accuracy (R²)",
                "Test_RMSE": "RMSE ($)",
                "Test_MAE": "Avg Error (MAE)",
            }
        )[["Model", "Stage", "Accuracy (R²)", "RMSE ($)", "Avg Error (MAE)"]]

        with st.container(border=True):
            st.markdown("#### Error Reduction from Data Cleaning")
            st.caption(
                "Each model was tested on raw inputs vs. our cleaned pipeline. "
                "Decision Tree error dropped by 12.8% and KNN error dropped by 14.1%."
            )
            st.dataframe(
                display_ablation,
                width="stretch",
                hide_index=True,
                column_config={
                    "Accuracy (R²)": st.column_config.NumberColumn(format="%.3f"),
                    "RMSE ($)": st.column_config.NumberColumn(format="$%.0f"),
                    "Avg Error (MAE)": st.column_config.NumberColumn(format="$%.0f"),
                },
            )

        _spacer(1.0)
        with st.container(border=True):
            st.image(str(PLOTS_DIR / "04_ablation_before_after.png"), width="stretch")

    else:
        d1, d2 = st.columns(2, gap="large")
        with d1:
            with st.container(border=True):
                st.markdown("#### Actual vs. Predicted Sales")
                st.image(str(PLOTS_DIR / "05_actual_vs_predicted_and_residuals.png"), width="stretch")
        with d2:
            with st.container(border=True):
                st.markdown("#### Top Factors Driving Sales")
                st.image(str(PLOTS_DIR / "06_feature_importance_ranking.png"), width="stretch")


def _render_tab_predictor(cleaned_df: pd.DataFrame, model, best_name: str) -> None:
    """Tab 4: Clean, uncluttered live sales estimator."""
    _section_header(
        "Live Sales Estimator",
        f"Enter a product's price, type, and store profile to forecast expected outlet sales ({best_name}).",
    )

    item_type_names = sorted([t[0] for t in ITEM_TYPES])
    type_to_cat = dict(ITEM_TYPES)

    left_col, right_col = st.columns([1.1, 1.0], gap="large")

    with left_col:
        with st.container(border=True):
            with st.form("live_prediction_form"):
                st.markdown("#### Product & Store Inputs")

                c1, c2 = st.columns(2, gap="medium")
                with c1:
                    item_mrp = st.slider(
                        "Retail Price — Item MRP ($)",
                        min_value=30.0,
                        max_value=270.0,
                        value=145.0,
                        step=1.0,
                    )
                    item_type = st.selectbox(
                        "Product Type",
                        item_type_names,
                        index=item_type_names.index("Dairy"),
                    )
                    outlet_type = st.selectbox(
                        "Store Format",
                        [
                            "Supermarket Type1",
                            "Supermarket Type2",
                            "Supermarket Type3",
                            "Grocery Store",
                        ],
                        index=0,
                    )

                with c2:
                    size_keys = list(SIZE_DISPLAY.keys())
                    outlet_size = st.selectbox(
                        "Store Size",
                        size_keys,
                        index=1,
                        format_func=lambda k: SIZE_DISPLAY[k],
                    )
                    outlet_loc = st.selectbox(
                        "City Tier",
                        ["Tier 1", "Tier 2", "Tier 3"],
                        index=1,
                    )
                    outlet_age = st.slider(
                        "Store Age (Years Open)",
                        min_value=4,
                        max_value=28,
                        value=14,
                        step=1,
                    )

                item_cat = type_to_cat.get(item_type, "FD")
                default_fat_idx = 2 if item_cat == "NC" else 0

                with st.expander("Optional Product Details (Fat Content, Weight, Visibility)"):
                    a1, a2 = st.columns(2, gap="medium")
                    with a1:
                        item_fat = st.selectbox(
                            "Dietary Label",
                            ["Low Fat", "Regular", "Non-Edible"],
                            index=default_fat_idx,
                        )
                        item_weight = st.slider(
                            "Unit Weight",
                            min_value=4.5,
                            max_value=22.0,
                            value=12.8,
                            step=0.1,
                        )
                    with a2:
                        item_visibility = st.slider(
                            "Shelf Visibility Share",
                            min_value=0.005,
                            max_value=0.320,
                            value=0.065,
                            step=0.005,
                            format="%.3f",
                        )

                _spacer(0.35)
                st.form_submit_button(
                    "Calculate Sales Forecast",
                    type="primary",
                    width="stretch",
                )

    est_year = REFERENCE_YEAR - outlet_age
    input_row = pd.DataFrame(
        [
            {
                "Item_Identifier": f"{item_cat}X01",
                "Item_Weight": item_weight,
                "Item_Fat_Content": "Non-Edible" if item_cat == "NC" else item_fat,
                "Item_Visibility": item_visibility,
                "Item_Type": item_type,
                "Item_MRP": item_mrp,
                "Outlet_Identifier": "OUT_LIVE",
                "Outlet_Establishment_Year": est_year,
                "Outlet_Size": outlet_size,
                "Outlet_Location_Type": outlet_loc,
                "Outlet_Type": outlet_type,
                "Outlet_Age": outlet_age,
                "Item_Category": item_cat,
            }
        ]
    )

    predicted_sales = max(float(model.predict(input_row)[0]), 0.0)
    assigned_tier = str(
        pd.cut([item_mrp], bins=MRP_BINS, labels=MRP_LABELS, include_lowest=True)[0]
    )
    outlet_avg = float(
        cleaned_df.loc[cleaned_df["Outlet_Type"] == outlet_type, TARGET_COL].mean()
    )
    catalog_avg = float(cleaned_df[TARGET_COL].mean())
    diff_pct = (predicted_sales - outlet_avg) / outlet_avg * 100.0

    with right_col:
        with st.container(border=True):
            st.markdown(
                f"""
                <div class="forecast-box">
                    <div class="forecast-label">Estimated Outlet Sales</div>
                    <div class="forecast-value">${predicted_sales:,.2f}</div>
                    <div class="forecast-delta">
                        <strong>{diff_pct:+.1f}%</strong> vs. {outlet_type} average (${outlet_avg:,.2f}) &bull; {assigned_tier} Price Tier
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.markdown("#### Forecast vs. Store Benchmarks")
            bench_labels = ["Catalog Avg", f"{outlet_type}\nAvg", "Your Forecast"]
            bench_vals = [catalog_avg, outlet_avg, predicted_sales]
            bench_colors = ["#94A3B8", "#60A5FA", "#1E40AF"]

            fig, ax = plt.subplots(figsize=(5.5, 2.9))
            bars = ax.barh(bench_labels, bench_vals, color=bench_colors, height=0.5)
            _style_matplotlib_ax(ax)
            ax.grid(axis="y", visible=False)
            ax.xaxis.set_major_formatter(mtick.StrMethodFormatter("${x:,.0f}"))
            max_val = max(bench_vals) * 1.24 if max(bench_vals) > 0 else 1000.0
            ax.set_xlim(0, max_val)
            for bar, val in zip(bars, bench_vals):
                ax.text(
                    val + max_val * 0.02,
                    bar.get_y() + bar.get_height() / 2,
                    f"${val:,.0f}",
                    va="center",
                    fontsize=9.5,
                    fontweight="bold",
                    color="#0F172A",
                )
            fig.tight_layout(pad=1.0)
            st.pyplot(fig)
            plt.close(fig)


def main() -> None:
    """Entrypoint for the Retail Sales Forecasting dashboard."""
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
    metadata = data["metadata"]

    best_name = metadata["best_model_name"]
    best_metrics = metadata["best_model_metrics"]

    _render_sidebar(raw_df, best_name, best_metrics)

    st.markdown('<h1 class="page-title">Retail Store Sales Forecasting</h1>', unsafe_allow_html=True)
    st.markdown(
        '<p class="page-subtitle">'
        f"Predict product-level store sales across {len(raw_df):,} retail records — from raw data "
        "cleanup and sales drivers to model benchmarks and live forecasting."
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
        _render_tab_benchmarks(model_comp_df, ablation_df, best_name, best_metrics)

    with tab4:
        _render_tab_predictor(cleaned_df, model, best_name)


if __name__ == "__main__":
    main()
