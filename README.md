# NASA Climate Discourse & Engagement Analysis

## Overview
This project analyzes `522` public comments from NASA's Climate Change Facebook page ([climate_nasa.csv](climate_nasa.csv), `2020-09-15` to `2023-12-25`) to answer one central question:

> **What pre-posting text, sentiment, and thematic characteristics drive high public engagement (`likesCount >= 4`, top quartile) on NASA's climate change discussions, and how reliably can high-engagement comments be identified strictly before replies arrive?**

> **Scope Clarification:** [climate_nasa.csv](climate_nasa.csv) contains social media comment records (`date`, `likesCount`, `profileName`, `commentsCount`, `text`) and does **not** include physical climate or CO₂ measurements.

---

## Project Structure
- [1.ipynb](1.ipynb) — End-to-end analysis, statistical testing, LDA topic discovery, and leak-free chronological modeling
- [climate_nasa.csv](climate_nasa.csv) — Raw dataset (`522` rows, `68` active calendar days, `483` anonymized profiles)
- [models/engagement_model.joblib](models/engagement_model.joblib) — Saved pre-posting `RandomForestClassifier` + `ColumnTransformer` pipeline
- [requirements.txt](requirements.txt) — Python dependencies
- [Climate_Change_Modeling_Report.pdf](Climate_Change_Modeling_Report.pdf) — Summary report
- [Climate_Change_Project_Report(Detailed).pdf](Climate_Change_Project_Report%28Detailed%29.pdf) — Detailed technical report with notebook plots
- [Climate Change Modeling.pdf](Climate%20Change%20Modeling.pdf) — Original project brief

---

## Installation & Execution

```sh
pip install -r requirements.txt
python -m jupyter nbconvert --to notebook --execute --inplace 1.ipynb
```

---

## Key Methodology & Verified Findings

### 1. Strict Pre-Posting Separation (No Post-Hoc Leakage)
- `commentsCount` (`278` missing values, non-null min `1.0`) represents replies that arrive **after** a comment is posted. It is imputed to `0` for exploratory correlation (`r = 0.42` with `likesCount`) and **strictly excluded** from predictive features.
- `text` (`18` missing values) is filled with `""` and flagged with `has_text` without forward-filling unrelated users' text.

### 2. Thematic Discovery & Statistical Findings
- Evaluating LDA across `k ∈ {2..6}` on substantive comments (`>= 3` words, `n = 451`) yields three distinct themes at `k = 3` (perplexity `574.54` vs. `601.93–655.55` for `k = 4..6`):
  - **Public Debate & NASA Outreach (`216` comments):** `6.40` mean likes, `36.1%` high-engagement (`>= 4` likes)
  - **CO₂, Atmosphere & Sea Level (`65` comments):** `5.02` mean likes, `18.5%` high-engagement
  - **Global Warming & Temperature (`170` comments):** `4.30` mean likes, `24.7%` high-engagement, highest reply activity (`5.47` mean replies)
  - **Short / Non-Lexical (`< 3` words, `71` comments):** `0.34` mean likes (`1.4%` high-engagement)
- **Statistical Significance:** Substantive comments (`>= 3` words) receive **16×** more mean likes (`5.41` vs. `0.34`, Mann-Whitney `U = 23907.5, p = 1.42e-12`), and engagement differs significantly across the 3 lexical themes (Kruskal-Wallis `H = 10.542, p = 0.0051`).

### 3. Pre-Posting Engagement Prediction (Chronological Validation)
- **Regression Diagnostic:** Strictly pre-posting raw `likesCount` regression yields `R² = -0.038` (`MAE = 4.229`, `RMSE = 8.375`), showing exact like counts cannot be regressed before downstream post reach/replies occur.
- **High-Engagement Classification (`likesCount >= 4`, top quartile):** Evaluated with `StandardScaler` and `TfidfVectorizer(max_features=300)` fit strictly inside training folds:

| Model | 4-Fold `TimeSeriesSplit` CV ROC-AUC | CV PR-AUC | Holdout (80/20) ROC-AUC | Holdout PR-AUC | Holdout F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Dummy (Most Frequent) | `0.500 ± 0.000` | `0.250` | `0.500` | `0.295` | `0.000` |
| Logistic Regression | `0.592 ± 0.010` | `0.316` | `0.561` | `0.311` | `0.317` |
| Gradient Boosting | `0.678 ± 0.066` | `0.423` | `0.756` | `0.539` | `0.222` |
| **Random Forest** | **`0.711 ± 0.050`** | **`0.436`** | **`0.779`** | **`0.622`** | **`0.475`** |
