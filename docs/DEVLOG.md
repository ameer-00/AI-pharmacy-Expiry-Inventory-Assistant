# 📋 DEVLOG — PharmaGuard AI

> Personal development log. Updated at the end of every phase.


---

## Project Foundation

### Project Metadata
- **Project Name:** PharmaGuard AI
- **Developer:** Ameer (GitHub: ameer-00)
- **Initialization Date:** 2026-05-26
- **Current Status:** ✅ Phase 1 Complete — Binary Classification
- **Project Version:** v0.2.0-alpha
- **Target Environment:** Docker & Python Virtual Environment (.venv)

### Dataset
- **File:** `data0 - 544.csv`
- **Rows:** 543 | **Columns:** 10 | **Missing values:** 0
- **Target:** `expired_before_sold` → 358 safe (0), 185 expired (1)

---

## ⚙️ Tech Stack

| Tool / Library | Why I used it |
|----------------|---------------|
| `pandas` | Data loading, manipulation, feature engineering |
| `scikit-learn` | Train/test split, scaling, Logistic Regression, metrics |
| `LabelEncoder` | Encode `category` column (46 unique categories → integer) |
| `StandardScaler` | Normalize numeric features before logistic regression |
| `matplotlib` | Plotting EDA charts and model evaluation visuals |
| `seaborn` | Statistical visualizations |
| `pytest` | Unit testing for all pipeline functions |
| `jupyter` | Interactive analysis and visual reporting |

---

## Phase Log

---

### Phase 0: Project Setup & Documentation Foundation ✅
> **Branch:** main

- Selected and finalized the official project name: **PharmaGuard AI**.
- Drafted a comprehensive `README.md` file detailing the project overview, core problem statements, intelligent feature sets, and the long-term roadmap.
- Established a standardized documentation structure by creating the `docs/` directory.
- Initialized `DEVLOG.md` within the `docs/` folder to serve as the development ledger.
- Established branch naming conventions and commit message standards in `CONTRIBUTING.md`.

---

### Phase 1: Binary Classification — Logistic Regression ✅
> **Branch:** phase/binary-classification

#### Goal
Predict whether a specific drug batch will expire before it sells out — a binary yes/no classification problem.

---

#### EDA Findings

Before training anything, I ran a full exploratory analysis on the dataset. Key findings:

**1. Class Imbalance (manageable):**
- Class 0 (safe): 358 records — 66%
- Class 1 (expired): 185 records — 34%
- Imbalance ratio is ~2:1. Not severe. Solved with `class_weight='balanced'` in Logistic Regression, no need for SMOTE.

**2. Strongest signal — `surplus_days`:**
- Engineered feature: `surplus_days = day_until_expiry - days_to_sell_all`
- Expired group average: **−54.7 days** (stock can't sell before expiry)
- Safe group average: **+413.1 days** (plenty of time to sell)
- This one feature separates the two classes almost perfectly.

**3. Category-level risk — some categories have 100% expiry rate:**
- Anticoagulant, Antifungal, Topical Antiviral, Thyroid Hormone, Topical Antifungal, Topical Antibiotic, Neurology → every record in these categories is labeled expired.
- Antibiotic: 95.3% expiry rate (81/85 records).
- Cardiovascular: 0% expiry rate (all 89 records are safe).

**4. Low `avg_daily_sales` = high expiry risk:**
- Drugs selling <1 unit/day account for the vast majority of expired cases.
- Drugs selling >4 units/day almost never expire before selling.

**5. Dropped columns:**
- `medicine_name` — 85+ unique values, no generalization for the model.
- `expiry_date` / `entry_date` — already captured numerically in `day_until_expiry`.

---

#### Preprocessing Pipeline

```
Raw CSV
  → drop [medicine_name, expiry_date, entry_date]
  → engineer surplus_days = day_until_expiry - days_to_sell_all
  → LabelEncoder on category → category_encoded
  → train_test_split (80/20, stratified, random_state=42)
  → StandardScaler (fit on train only → transform both)
```

---

#### Model: Logistic Regression

```python
LogisticRegression(
    class_weight='balanced',   # handles 66/34 imbalance
    max_iter=1000,
    random_state=42,
)
```

---

#### Results

| Metric | Not Expired (0) | Expired (1) |
|--------|:-:|:-:|
| Precision | 1.00 | 1.00 |
| Recall | 1.00 | 1.00 |
| F1-score | 1.00 | 1.00 |

- **Accuracy:** 100%
- **ROC-AUC:** 1.0000
- **Confusion Matrix:** 0 false positives, 0 false negatives (109 test samples)

#### Why 100%?

The dataset is synthetically generated with a clear mathematical rule: a drug expires before selling if `days_to_sell_all > day_until_expiry`. Since `surplus_days` directly captures this rule, the model can perfectly separate the two classes. In a real-world dataset with noise, seasonality, and irregular demand, performance will be lower — which is why Phase 2 will introduce more complex models.

---

#### Feature Coefficients (sorted by magnitude)

| Feature | Coefficient | Interpretation |
|---------|:-----------:|----------------|
| `surplus_days` | −2.130 | ↑ surplus → safer (most important) |
| `days_to_sell_all` | +2.000 | ↑ days to sell → more risk |
| `day_until_expiry` | −2.000 | ↑ days left → safer |
| `avg_daily_sales` | −0.644 | ↑ sales rate → safer |
| `category_encoded` | −0.456 | category matters |
| `requires_prescription` | +0.442 | prescription drugs slightly riskier |
| `stock_quantity` | +0.074 | minimal effect |

---

#### Files Produced

| File | Description |
|------|-------------|
| `src/phase1.py` | Full pipeline: load → engineer → split → scale → train → evaluate |
| `tests/test_phase1.py` | 31 unit tests covering all pipeline functions |
| `notebooks/phase1_analysis.ipynb` | Visual EDA + model evaluation (charts + confusion matrix + ROC) |

---

## 🚀 Next Step (Phase 2)
> **Branch:** phase/advanced-classification

Introduce ensemble models (Random Forest, XGBoost) to:
- Capture non-linear relationships between features
- Compare performance against the Logistic Regression baseline
- Analyze feature importance via tree-based methods
- Begin building toward a reusable model artifact (`.pkl`)