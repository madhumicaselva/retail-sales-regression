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

## 4. Model Evaluation & Ablation Results

Evaluated using an **80/20 Train-Test Split** (`6,800` train / `1,700` test) and **5-Fold Cross-Validation**:

| Model | Tuned Hyperparameters | Test R² | Test RMSE | Test MAE | Test MAPE (%) | 5-Fold CV R² | 5-Fold CV RMSE |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest Regressor** | `n_estimators=150, max_depth=6, min_samples_leaf=15` | **0.7930** | **739.45** | **520.20** | **35.04%** | **0.7914** | **740.17** |
| **KNN Regressor** | `k=27, weights=uniform` | 0.7900 | 744.80 | 531.17 | 38.82% | 0.7816 | 757.32 |
| **Decision Tree Regressor** | `max_depth=7, min_samples_leaf=35` | 0.7845 | 754.55 | 529.29 | 35.28% | 0.7868 | 748.28 |
| **Multiple Linear Regression** | Default OLS | 0.7423 | 825.07 | 613.33 | 62.03% | 0.7368 | 831.73 |

### Before vs. After Preprocessing Ablation (`outputs/ablation_comparison.csv`)

| Model | Pipeline Stage | Test R² | Test RMSE | Test MAE | 5-Fold CV R² | 5-Fold CV RMSE |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Linear Regression** | Before (Minimally Cleaned Raw) | 0.7410 | 827.09 | 614.68 | 0.7364 | 832.40 |
| **Linear Regression** | After (Full KDD + SelectKBest) | **0.7423** | **825.07** | **613.33** | **0.7368** | **831.73** |
| **Decision Tree** | Before (Minimally Cleaned Raw) | 0.7165 | 865.31 | 610.85 | 0.6819 | 914.40 |
| **Decision Tree** | After (Full KDD + SelectKBest) | **0.7845** | **754.55** | **529.29** | **0.7868** | **748.28** |
| **KNN Regressor** | Before (Minimally Cleaned Raw) | 0.7154 | 866.99 | 620.20 | 0.7073 | 876.04 |
| **KNN Regressor** | After (Full KDD + SelectKBest) | **0.7900** | **744.80** | **531.17** | **0.7816** | **757.32** |

**Key Takeaways:**
- **Decision Tree RMSE dropped by 12.8%** (`865.31` -> `754.55`) and 5-Fold CV RMSE dropped by **18.2%** (`914.40` -> `748.28`) once conditional imputation, depth tuning, and `SelectKBest` eliminated overfitting on raw noisy IDs and unstandardized labels.
- **KNN RMSE dropped by 14.1%** (`866.99` -> `744.80`) because `StandardScaler` prevented large-magnitude features (`Outlet_Establishment_Year`, `Item_MRP`) from drowning out `Item_Visibility` in Euclidean distance calculations.
- **Linear Regression** retained its accuracy while shrinking dimensionality from `36` to `16` features, and revealed clear business drivers (e.g., `Outlet_Type_Supermarket Type3`: `+$1,927.13`, `Outlet_Type_Grocery Store`: `-$1,558.88`, `Item_MRP`: `+$1,049.08` per SD).

---

## 5. Structured Academic Report Outline

Use this structure when compiling your course submission report:
1. **Abstract & Problem Statement**: Retail inventory and demand forecasting as a supervised regression task.
2. **Dataset Description & Data Audit**: BigMart schema, feature types, missingness patterns, zero-visibility errors, and label noise.
3. **KDD Preprocessing Architecture**: Leak-free `sklearn` transformers, hierarchical imputation, `Outlet_Age` & `Item_Category` engineering, `MRP_Tier` discretization, `StandardScaler`, and `SelectKBest` data reduction.
4. **Exploratory Data Analysis**: Reference `01_correlation_heatmap.png` and `02_sales_by_outlet_and_mrp_tier.png`.
5. **Regression Modeling & Hyperparameter Tuning**: Parametric baseline (OLS), non-parametric distance model (KNN), interpretable rule-based tree (Decision Tree), and ensemble benchmark (Random Forest) with 5-Fold CV.
6. **Ablation Study & Interpretability**: Reference `03_model_comparison.png`, `04_ablation_before_after.png`, `05_actual_vs_predicted_and_residuals.png`, and `06_feature_importance_ranking.png`.
7. **Conclusion & Future Work**: Summary of findings, heteroscedasticity discussion, and potential extensions (e.g., Gradient Boosting / log-target transformation).

---

## 6. Viva Q&A Preparation Notes

- **Q1: Why did you impute `Item_Weight` by `Item_Identifier` mean and `Outlet_Size` by `Outlet_Type` mode instead of global mean/mode?**
  - *Answer:* The same SKU has a fixed physical weight across outlets, and outlet size correlates strongly with outlet format (e.g., Grocery Stores are predominantly `Small`). Group-aware imputation preserves domain structure and avoids biasing `Small` grocery stores toward `Medium` supermarket sizes.
- **Q2: Why do we fit imputers, `StandardScaler`, and `SelectKBest` inside a scikit-learn `Pipeline` instead of on the full dataset before splitting?**
  - *Answer:* Fitting on the full dataset leaks test-set statistics (means, modes, variances, and target-correlated F-scores) into training, causing optimistic bias. Wrapping them in `Pipeline` guarantees strict fit-on-train, transform-on-test separation in both the 80/20 split and 5-Fold CV.
- **Q3: Why did Random Forest and KNN outperform Multiple Linear Regression (`R² = 0.793` vs. `0.742`)?**
  - *Answer:* Retail sales exhibit multiplicative interactions (e.g., high-MRP items sell substantially more in `Supermarket Type3` than in a `Grocery Store`) and heteroscedastic variance. Standard OLS assumes purely additive, linear effects unless interaction terms are explicitly engineered, whereas tree ensembles and KNN capture local non-linear interactions naturally.
- **Q4: Why is `StandardScaler` critical for KNN and Linear coefficients, yet optional for Decision Trees?**
  - *Answer:* KNN computes Euclidean distances across features; without scaling, `Outlet_Establishment_Year` (~2000) or `Item_MRP` (~140) dominates `Item_Visibility` (~0.06). Scaling also puts Linear Regression coefficients on comparable standard-deviation units. Decision Trees split on single-feature thresholds, which are invariant to monotonic scaling.
- **Q5: Why is `MAPE` higher (`~35%`) even when `R²` is `~0.79`?**
  - *Answer:* `MAPE` divides absolute error by actual sales (`|y - ŷ| / y`). Low-priced items in small Grocery Stores have small actual sales (e.g., `$50–$150`), so even modest dollar errors (`$100`) produce large percentage errors, inflating mean percentage error compared to `RMSE` and `MAE`.
