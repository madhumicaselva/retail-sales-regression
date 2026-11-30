# Retail Sales Prediction Using Regression

An end-to-end **Knowledge Discovery in Databases (KDD)** Data Mining project built in Python for predicting SKU-level retail outlet sales (`Item_Outlet_Sales`). It emphasizes reproducible preprocessing, quantifiable before-and-after ablation impact, interpretable regression benchmarks, 300 DPI visualizations, and an interactive Streamlit demo.

---

## 1. Project Structure

```text
retail-sales-regression/
├── data/
│   ├── train.csv                    # Raw BigMart-schema dataset (8,500 rows)
│   ├── preprocessed_sales.csv       # Cleaned, engineered & discretized dataset
│   └── preprocessing_summary.json   # Before/after audit & SelectKBest rankings
├── notebooks/
│   └── 01_eda_and_kdd_walkthrough.ipynb
├── src/
│   ├── data_loader.py               # Dataset loader + deterministic 8,500-row fallback generator
│   ├── preprocessing.py             # Leak-free KDD preprocessing & feature selection pipeline
│   ├── train_evaluate.py            # 4 regression models, 5-Fold CV & ablation study
│   └── visualizations.py            # 6 publication-quality 300 DPI plots
├── tests/
│   └── test_pipeline.py             # Automated pipeline & inference verification tests
├── outputs/
│   ├── plots/                       # Saved 300 DPI PNG visualizations
│   ├── model_comparison.csv         # 80/20 & 5-Fold CV metrics across all 4 models
│   ├── ablation_comparison.csv      # Before vs. After preprocessing metrics
│   ├── linear_coefficients.csv      # Top positive & negative OLS coefficients
│   ├── feature_importance.csv       # Random Forest feature importances
│   ├── feature_rankings.csv         # F-regression & Mutual Information rankings
│   ├── best_model_predictions.csv   # Test actuals, predictions & residuals
│   ├── model_metadata.json          # Serialized summary metadata
│   └── best_model.pkl               # Best fitted pipeline (joblib)
├── app.py                           # 4-tab interactive Streamlit dashboard
├── requirements.txt
└── README.md
```

---

## 2. Quickstart: Setup & Execution

### 1) Create a virtual environment & install dependencies
```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2) Run the complete KDD training, CV, ablation & visualization pipeline
```bash
python -m src.train_evaluate
python -m src.visualizations
```
> **Note:** If `data/train.csv` is not already present, `src/data_loader.py` automatically generates a realistic 8,500-row BigMart-schema dataset with missing values, inconsistent fat-content labels, and zero-visibility anomalies so the pipeline works out of the box.

### 3) Run automated tests
```bash
pytest -v
```

### 4) Launch the interactive Streamlit demo
```bash
streamlit run app.py
```

---

## 3. KDD Methodology & Pipeline Impact

### Stage 1: Data Selection & Audit
- **Schema:** BigMart Sales Prediction (`12` columns, `8,500` records).
- **Identified Raw Data Quality Defects:**
  - `4,068` missing values (`Item_Weight`: `1,660`; `Outlet_Size`: `2,408`).
  - `514` zero-value anomalies in `Item_Visibility` (physically impossible on retail shelves).
  - `5` inconsistent label variants in `Item_Fat_Content` (`Low Fat`, `LF`, `low fat`, `Regular`, `reg`).

### Stage 2: Data Cleaning (`src/preprocessing.py`)
All imputation statistics are fitted strictly on the **training split** inside `BigMartCleanerAndFeatureEngineer` to eliminate data leakage:
1. **`Item_Weight`**: Imputed via hierarchical group mean (`Item_Identifier` -> `Item_Type` -> global mean), reducing missing counts from `1,660` to `0`.
2. **`Outlet_Size`**: Imputed via conditional mode grouped by `Outlet_Type`, reducing missing counts from `2,408` to `0`.
3. **`Item_Visibility`**: Replaced `0.0` entries (`514` rows) with item-group mean visibility.
4. **`Item_Fat_Content`**: Normalized into `Low Fat`, `Regular`, and `Non-Edible` (for `NC` items).

### Stage 3: Feature Engineering, Discretization & Transformation
- **`Outlet_Age`**: Derived as `2013 - Outlet_Establishment_Year`.
- **`Item_Category`**: Extracted broad SKU prefix (`FD` = Food, `DR` = Drinks, `NC` = Non-Consumable) from `Item_Identifier`.
- **`MRP_Tier`** *(Exploratory Discretization)*: Binned `Item_MRP` into `Low`, `Medium`, `High`, and `Very High` price tiers.
- **Encoding & Scaling**: `OneHotEncoder(handle_unknown="ignore")` for categorical attributes and `StandardScaler` for numerical predictors (`Item_Weight`, `Item_Visibility`, `Item_MRP`, `Outlet_Age`).

### Stage 4: Feature Selection (Data Reduction)
- Evaluated all `36` encoded features using `SelectKBest(f_regression)` and `mutual_info_regression`.
- Reduced dimensionality from **`36` -> `16` top predictors**, retaining `Item_MRP`, `Outlet_Type` indicators, `Outlet_Size` indicators, `Outlet_Location_Type`, `Outlet_Age`, `Item_Visibility`, and key `Item_Category`/`Item_Type` features.

---
