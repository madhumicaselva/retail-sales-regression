# Retail Sales Prediction Using Regression (Rossmann Store Sales)

An end-to-end **Knowledge Discovery in Databases (KDD)** Data Mining project built in Python for predicting daily store-level retail sales (`Sales`) across **1,017,209 real Rossmann store-day records** (`1,115` stores). It emphasizes reproducible leak-free preprocessing, quantifiable before-and-after ablation impact, interpretable regression & gradient-boosted benchmarks, 300 DPI visualizations, and an interactive Altair + Streamlit dashboard.

---

## 1. Project Structure

```text
retail-sales-regression/
├── data/
│   ├── rossmann_train.csv           # Raw Rossmann daily sales (1,017,209 rows)
│   ├── rossmann_store.csv           # Store metadata (1,115 stores)
│   ├── preprocessed_sales.csv       # Cleaned, engineered sample for dashboard EDA
│   └── preprocessing_summary.json   # Before/after audit & SelectKBest rankings
├── notebooks/
│   └── 01_eda_and_kdd_walkthrough.ipynb
├── src/
│   ├── data_loader.py               # Rossmann train + store merger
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
│   ├── best_model_predictions.csv   # Test actuals, predictions & residuals sample
│   ├── model_metadata.json          # Serialized summary metadata
│   └── best_model.pkl               # Best fitted pipeline (joblib)
├── app.py                           # 4-tab interactive Altair + Streamlit dashboard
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
> **Note:** Ensure `data/rossmann_train.csv` and `data/rossmann_store.csv` are present in `data/`. `src/data_loader.py` merges both files into `1,017,209` store-day records across `1,115` stores.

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
- **Schema:** Rossmann Store Sales (`18` merged columns, `1,017,209` records across `1,115` stores).
- **Identified Raw Data Quality Defects:**
  - `2,173,431` missing store metadata values (`CompetitionDistance`: `2,642`; `CompetitionOpenSince*`: `323,348` each; `Promo2Since*` / `PromoInterval`: `508,031` each).
  - `172,817` closed-store days (`Open == 0`) plus `54` anomalous `Open == 1, Sales == 0` rows.
  - Mixed-type `StateHoliday` values (`0`, `"0"`, `"a"`, `"b"`, `"c"`).

### Stage 2: Data Cleaning (`src/preprocessing.py`)
All imputation and historical baseline statistics are fitted strictly on the **training split** inside `RossmannCleanerAndFeatureEngineer` to eliminate data leakage:
1. **Active Store Filtering & Target Leakage Removal**: Filtered to active store-days (`Open == 1 & Sales > 0` → `844,338` rows) and dropped `Customers`.
2. **`CompetitionDistance` & Metadata**: Imputed missing `CompetitionDistance` using training median (`0` missing after) and encoded `Has_Competition_Info`, `CompetitionOpenMonths`, and `Promo2OpenMonths`.
3. **`StateHoliday`**: Standardized into `None`, `Public`, `Easter`, and `Christmas`.

### Stage 3: Feature Engineering, Discretization & Transformation
- **Calendar Features**: Extracted `Year`, `Month`, `Day`, `WeekOfYear`, `DayOfYear`, `IsWeekend`, `IsMonthStart`, and `IsMonthEnd` from `Date`.
- **Retail Interactions & Historical Baselines**: Derived `CompetitionDistance_Log`, `IsPromo2Month`, `Promo_x_Weekend`, `Promo_x_Store_Mean`, `Store_Mean_Sales`, `Store_DOW_Mean`, `Store_Promo_Mean`, and `Store_DOW_Promo_Mean`.
- **`Competition_Tier`** *(Exploratory Discretization)*: Binned `CompetitionDistance` into `Very Close (<500m)`, `Nearby (0.5-2km)`, `Moderate (2-6km)`, and `Distant (>6km)`.
- **Encoding & Scaling**: `OneHotEncoder(handle_unknown="ignore")` for categorical attributes and `StandardScaler` for numerical predictors.

### Stage 4: Feature Selection & Modeling (`src/train_evaluate.py`)
- Ranked all `36` encoded features using `SelectKBest(f_regression)` and `mutual_info_regression`.
- Trained and cross-validated **Random Forest Regressor**, **Decision Tree Regressor**, **Multiple Linear Regression**, and **KNN Regressor** (with `SelectKBest(k=12)` for KD-tree speed).

---
