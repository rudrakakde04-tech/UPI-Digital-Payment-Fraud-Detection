# Digital Payment Fraud Detection (PaySim)

An end-to-end imbalanced classification and risk-thresholding project analyzing financial transaction patterns (`TRANSFER`, `CASH_OUT`, `PAYMENT`, `CASH_IN`, `DEBIT`) and detecting fraudulent transactions using `scikit-learn` in Google Colab.

## Problem Statement
Fraudulent transactions represent a tiny fraction of digital payment volume, making raw accuracy misleading. This project focuses on:
1. Identifying how fraud rates and transaction amounts behave across payment types and balance shifts.
2. Comparing `Logistic Regression`, `Random Forest`, and `HistGradientBoostingClassifier` using **ROC-AUC**, **PR-AUC**, and **F1-score** on a stratified train/test split.
3. Evaluating probability thresholds (`0.30`, `0.50`, `0.75`, `0.90`) and inspecting **False Negatives** (missed fraud) vs. **False Positives** (false customer alerts).

## Dataset
- **Source:** [Synthetic Financial Datasets For Fraud Detection (PaySim)](https://www.kaggle.com/datasets/ealaxi/paysim1) (`PS_20174392719_1491204439457_log.csv`).
- **Scope & Sampling:** Full PaySim logs contain over 6.3 million simulated mobile money transactions; when exceeding 400,000 rows, the notebook retains all fraud cases alongside a 200,000-row non-fraud sample ordered by `step` for fast experimentation in Google Colab.
- **Target:** Binary `isFraud` (`0` = legitimate, `1` = fraudulent).

## Feature Engineering & Pipeline
1. **Domain Signals Engineered:**
   - `orig_diff` (`oldbalanceOrg - newbalanceOrig`) and `dest_diff` (`newbalanceDest - oldbalanceDest`)
   - `orig_balance_mismatch` (`|orig_diff - amount|`)
   - `emptied_orig` (indicator when an account with a positive balance drops to `0`)
   - `amount_to_orig_ratio` (`amount / oldbalanceOrg` when `oldbalanceOrg > 0`, else `0`)
   - `is_merchant_dest` (whether `nameDest` starts with `"M"`)
   - `hour_of_day` (`step % 24`)
2. **Leak-Free Preprocessing:** `ColumnTransformer` with median imputation + `StandardScaler` for numeric features and `OneHotEncoder(handle_unknown="ignore")` for categorical features, excluding raw IDs (`nameOrig`, `nameDest`) and `isFlaggedFraud`.

## Model Performance (Test Set, Threshold = 0.50)

| Model | ROC-AUC | PR-AUC | F1-Score | Notes |
| :--- | :---: | :---: | :---: | :--- |
| Logistic Regression | [Your ROC-AUC] | [Your PR-AUC] | [Your F1] | Balanced class weights, linear baseline |
| Random Forest | [Your ROC-AUC] | [Your PR-AUC] | [Your F1] | Balanced subsample weights (`max_depth=12`) |
| HistGradientBoosting | [Your ROC-AUC] | [Your PR-AUC] | [Your F1] | Gradient-boosted trees with balanced weights |

## Key Visualizations

### Fraud Rate by Transaction Type
![Fraud Rate by Transaction Type](images/Fraud%20Rate%20%28%25%29%20by%20Transaction%20Type.png)

### Transaction Amount Distribution (Log Scale)
![Transaction Amount Distribution](images/Transaction%20Amount%20Distribution.png)

### Precision-Recall Curve
![Precision-Recall Curve](images/Precision-Recall%20Curve%20-%20histgradientboosting.png)

## Threshold Trade-Off & Error Analysis
- **Precision vs. Recall:** Lowering the probability threshold increases **recall** (catching more fraud) while increasing **flagged transactions** and **false positives** (customer friction); raising the threshold tightens **precision** at the risk of missing edge-case frauds.
- **Error Inspection:** Comparing False Negatives against False Positives highlights how balance changes (`orig_diff`, `emptied_orig`) and transaction amounts behave on boundary cases.
- **Limitations:** PaySim is a synthetic mobile-money simulation rather than live production UPI telemetry (such as device fingerprint, UPI VPA velocity, or real-time geolocation), and subsampling non-fraud rows alters base class priors relative to the full log.

## Tech Stack
- **Language:** Python 3
- **Libraries:** `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`
- **Environment:** Google Colab

## How to Run
1. Upload `PS_20174392719_1491204439457_log.csv` to Google Colab (`/content/` or Google Drive) and update `file_path` in Cell 1 if needed.
2. Open the notebook in Google Colab and run Cells 1–6 sequentially (`Shift + Enter`).
3. Saved charts appear automatically under `images/` for inclusion in your repository.
