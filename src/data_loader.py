"""Dataset Loader and Realistic BigMart-Schema Retail Generator.

Supports loading `data/train.csv` matching the BigMart Sales Prediction schema:
- Item_Identifier
- Item_Weight
- Item_Fat_Content
- Item_Visibility
- Item_Type
- Item_MRP
- Outlet_Identifier
- Outlet_Establishment_Year
- Outlet_Size
- Outlet_Location_Type
- Outlet_Type
- Item_Outlet_Sales (target)

If `data/train.csv` is missing, deterministically generates a realistic
8,500-row dataset complete with authentic Data Mining anomalies:
- Missing `Item_Weight` (~17%) and `Outlet_Size` (~28%)
- Inconsistent `Item_Fat_Content` labels ("LF", "low fat", "Low Fat", "reg", "Regular")
- Zero-value anomalies in `Item_Visibility` (~6%)
- Right-skewed `Item_Visibility` and `Item_Outlet_Sales`
- Realistic correlations between Item_MRP, Outlet_Type, Outlet_Size, and Sales.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_PATH = DATA_DIR / "train.csv"

REQUIRED_COLUMNS = {
    "Item_Identifier",
    "Item_Weight",
    "Item_Fat_Content",
    "Item_Visibility",
    "Item_Type",
    "Item_MRP",
    "Outlet_Identifier",
    "Outlet_Establishment_Year",
    "Outlet_Size",
    "Outlet_Location_Type",
    "Outlet_Type",
    "Item_Outlet_Sales",
}

OUTLET_CATALOG = [
    ("OUT010", 1998, np.nan, "Tier 3", "Grocery Store"),
    ("OUT013", 1987, "High", "Tier 3", "Supermarket Type1"),
    ("OUT017", 2007, np.nan, "Tier 2", "Supermarket Type1"),
    ("OUT018", 2009, "Medium", "Tier 3", "Supermarket Type2"),
    ("OUT019", 1985, "Small", "Tier 1", "Grocery Store"),
    ("OUT027", 1985, "Medium", "Tier 3", "Supermarket Type3"),
    ("OUT035", 2004, "Small", "Tier 2", "Supermarket Type1"),
    ("OUT045", 2002, np.nan, "Tier 2", "Supermarket Type1"),
    ("OUT046", 1997, "Small", "Tier 1", "Supermarket Type1"),
    ("OUT049", 1999, "Medium", "Tier 1", "Supermarket Type1"),
]

ITEM_TYPES = [
    ("Dairy", "FD"),
    ("Soft Drinks", "DR"),
    ("Meat", "FD"),
    ("Fruits and Vegetables", "FD"),
    ("Household", "NC"),
    ("Baking Goods", "FD"),
    ("Snack Foods", "FD"),
    ("Frozen Foods", "FD"),
    ("Breakfast", "FD"),
    ("Health and Hygiene", "NC"),
    ("Hard Drinks", "DR"),
    ("Canned", "FD"),
    ("Breads", "FD"),
    ("Starchy Foods", "FD"),
    ("Others", "NC"),
    ("Seafood", "FD"),
]


def generate_bigmart_dataset(
    n_rows: int = 8500,
    seed: int = 42,
    save_path: Optional[Path] = RAW_DATA_PATH,
) -> pd.DataFrame:
    """Generate a realistic 8,500-row BigMart-schema retail sales dataset.

    Parameters
    ----------
    n_rows : int, default=8500
        Number of store-item records to generate.
    seed : int, default=42
        Random seed for deterministic reproducibility.
    save_path : Path or None
        If provided, writes the dataset to CSV.

    Returns
    -------
    pd.DataFrame
        Raw retail dataset with realistic missing values, label inconsistencies,
        skewed distributions, and zero-visibility anomalies.
    """
    rng = np.random.default_rng(seed)

    # Create a master catalog of ~1,550 unique SKUs so Item_Weight & Item_Visibility
    # can be reliably imputed by Item_Identifier group mean!
    n_items = 1550
    type_probs = np.array(
        [0.08, 0.05, 0.05, 0.14, 0.11, 0.07, 0.14, 0.10, 0.02, 0.06, 0.03, 0.07, 0.03, 0.02, 0.02, 0.01]
    )
    type_probs = type_probs / type_probs.sum()
    chosen_type_idx = rng.choice(len(ITEM_TYPES), size=n_items, p=type_probs)

    item_records = []
    for idx in range(n_items):
        item_type, prefix = ITEM_TYPES[chosen_type_idx[idx]]
        code_letter = chr(65 + (idx % 26))
        item_id = f"{prefix}{code_letter}{10 + (idx % 90):02d}"
        # Ensure uniqueness of Item_Identifier
        item_id = f"{prefix}{chr(65 + (idx // 26) % 26)}{chr(65 + (idx % 26))}{idx % 100:02d}"
        weight = np.round(rng.uniform(4.55, 21.35), 2)
        base_fat = "Low Fat" if prefix == "NC" or rng.random() < 0.65 else "Regular"
        base_mrp = np.round(rng.uniform(31.5, 266.8), 4)
        base_vis = float(np.clip(rng.gamma(shape=2.1, scale=0.031), 0.004, 0.28))
        item_records.append((item_id, weight, base_fat, item_type, base_mrp, base_vis))

    item_catalog = pd.DataFrame(
        item_records,
        columns=[
            "Item_Identifier",
            "Item_Weight",
            "Item_Fat_Content",
            "Item_Type",
            "Item_MRP",
            "Base_Visibility",
        ],
    )

    # Sample n_rows item-outlet pairs
    sampled_items = item_catalog.iloc[rng.integers(0, n_items, size=n_rows)].reset_index(drop=True)
    outlet_weights = np.array([0.065, 0.11, 0.11, 0.11, 0.065, 0.11, 0.11, 0.11, 0.11, 0.10])
    outlet_weights = outlet_weights / outlet_weights.sum()
    chosen_outlets = rng.choice(len(OUTLET_CATALOG), size=n_rows, p=outlet_weights)

    outlet_df = pd.DataFrame(
        [OUTLET_CATALOG[i] for i in chosen_outlets],
        columns=[
            "Outlet_Identifier",
            "Outlet_Establishment_Year",
            "Outlet_Size",
            "Outlet_Location_Type",
            "Outlet_Type",
        ],
    )

    df = pd.concat([sampled_items, outlet_df], axis=1)

    # Slight outlet-level variation in Item_MRP and Item_Visibility
    df["Item_MRP"] = np.round(
        np.clip(df["Item_MRP"] + rng.normal(0.0, 2.2, size=n_rows), 31.0, 268.0),
        4,
    )
    visibility = df["Base_Visibility"] * rng.uniform(0.75, 1.32, size=n_rows)
    # Grocery stores have slightly higher average shelf visibility per SKU
    visibility = np.where(df["Outlet_Type"] == "Grocery Store", visibility * 1.45, visibility)
    df["Item_Visibility"] = np.round(np.clip(visibility, 0.0035, 0.328), 6)
    df = df.drop(columns=["Base_Visibility"])

    # --- Structural Data-Generating Process for Item_Outlet_Sales ---
    # Driven primarily by Item_MRP, Outlet_Type, Outlet_Size, Outlet_Age, and mild Visibility effect
    outlet_type_mult = df["Outlet_Type"].map(
        {
            "Grocery Store": 0.24,
            "Supermarket Type1": 1.00,
            "Supermarket Type2": 0.90,
            "Supermarket Type3": 1.56,
        }
    ).to_numpy()

    # True underlying size (even where Outlet_Size will be missing in raw data)
    true_size = np.where(
        df["Outlet_Identifier"] == "OUT010",
        "Small",
        np.where(
            df["Outlet_Identifier"].isin(["OUT017", "OUT045"]),
            "Small",
            df["Outlet_Size"].fillna("Medium"),
        ),
    )
    size_mult = pd.Series(true_size).map({"Small": 0.92, "Medium": 1.04, "High": 1.09}).to_numpy()
    tier_mult = df["Outlet_Location_Type"].map(
        {"Tier 1": 0.97, "Tier 2": 1.05, "Tier 3": 1.00}
    ).to_numpy()

    outlet_age = 2013 - df["Outlet_Establishment_Year"].to_numpy()
    age_effect = 1.0 + 0.004 * (outlet_age - 15.0)

    mrp = df["Item_MRP"].to_numpy()
    vis = df["Item_Visibility"].to_numpy()

    # Multiplicative + heteroscedastic retail sales physics (classic BigMart fan shape!)
    expected_sales = (
        (16.2 * mrp + 125.0)
        * outlet_type_mult
        * size_mult
        * tier_mult
        * age_effect
        * (1.0 - 0.35 * np.clip(vis - 0.06, 0.0, 0.25))
    )
    # Add mild category effect
    cat_prefix = df["Item_Identifier"].str[:2]
    cat_mult = cat_prefix.map({"FD": 1.03, "DR": 0.96, "NC": 0.98}).to_numpy()
    expected_sales = expected_sales * cat_mult

    # Realistic multiplicative/heteroscedastic noise
    noise_std = 0.22 * expected_sales + 110.0
    sales = np.clip(expected_sales + rng.normal(0.0, noise_std), 33.29, 13_086.96)
    df["Item_Outlet_Sales"] = np.round(sales, 4)

    # --- Inject Realistic BigMart Data Quality Issues ---
    # 1. Missing Item_Weight (~17%, similar to BigMart missing OUT019 & OUT027 weights)
    missing_weight_mask = (
        df["Outlet_Identifier"].isin(["OUT019", "OUT027"])
        | (rng.random(size=n_rows) < 0.025)
    )
    df.loc[missing_weight_mask, "Item_Weight"] = np.nan

    # (Outlet_Size is already NaN for OUT010, OUT017, OUT045 -> ~28% missing!)

    # 2. Inconsistent Item_Fat_Content labels
    lf_mask = df["Item_Fat_Content"] == "Low Fat"
    reg_mask = df["Item_Fat_Content"] == "Regular"
    lf_indices = df.index[lf_mask].to_numpy()
    reg_indices = df.index[reg_mask].to_numpy()

    lf_choices = rng.choice(
        ["Low Fat", "LF", "low fat"],
        size=len(lf_indices),
        p=[0.78, 0.14, 0.08],
    )
    reg_choices = rng.choice(
        ["Regular", "reg"],
        size=len(reg_indices),
        p=[0.84, 0.16],
    )
    df.loc[lf_indices, "Item_Fat_Content"] = lf_choices
    df.loc[reg_indices, "Item_Fat_Content"] = reg_choices

    # 3. Zero-value anomalies in Item_Visibility (~6.2%)
    zero_vis_mask = rng.random(size=n_rows) < 0.062
    df.loc[zero_vis_mask, "Item_Visibility"] = 0.0

    # Reorder columns to canonical BigMart order
    ordered_cols = [
        "Item_Identifier",
        "Item_Weight",
        "Item_Fat_Content",
        "Item_Visibility",
        "Item_Type",
        "Item_MRP",
        "Outlet_Identifier",
        "Outlet_Establishment_Year",
        "Outlet_Size",
        "Outlet_Location_Type",
        "Outlet_Type",
        "Item_Outlet_Sales",
    ]
    df = df[ordered_cols].sample(frac=1.0, random_state=seed).reset_index(drop=True)

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(save_path, index=False)

    return df


def load_retail_dataset(
    csv_path: Optional[Path] = None,
    force_regenerate: bool = False,
    n_rows: int = 8500,
    seed: int = 42,
) -> Tuple[pd.DataFrame, str]:
    """Load `data/train.csv` if present, or generate realistic BigMart fallback data.

    Parameters
    ----------
    csv_path : Path or None
        Optional custom path to a CSV dataset matching the BigMart schema.
    force_regenerate : bool, default=False
        If True, regenerates the synthetic fallback CSV even if `data/train.csv` exists.
    n_rows : int, default=8500
        Row count for fallback synthetic generation.
    seed : int, default=42
        Random seed for reproducibility.

    Returns
    -------
    tuple[pd.DataFrame, str]
        Loaded DataFrame and a concise source description.
    """
    target_path = Path(csv_path) if csv_path is not None else RAW_DATA_PATH

    if target_path.exists() and not force_regenerate:
        df = pd.read_csv(target_path)
        missing_cols = REQUIRED_COLUMNS - set(df.columns)
        if not missing_cols:
            return df, f"Loaded dataset from {target_path} ({len(df):,} rows)"
        raise ValueError(
            f"Dataset at {target_path} is missing required columns: {sorted(missing_cols)}"
        )

    df = generate_bigmart_dataset(n_rows=n_rows, seed=seed, save_path=target_path)
    return df, f"Generated realistic 8,500-row BigMart dataset at {target_path}"


if __name__ == "__main__":
    raw_df, message = load_retail_dataset(force_regenerate=True)
    print(message)
    print("Shape:", raw_df.shape)
    print("Missing values:\n", raw_df.isna().sum())
    print("Zero Item_Visibility count:", int((raw_df["Item_Visibility"] == 0).sum()))
    print("Item_Fat_Content value counts:\n", raw_df["Item_Fat_Content"].value_counts())

