"""
PharmaGuard AI — Phase 1: Binary Classification
Model: Logistic Regression
Target: expired_before_sold (0 = safe, 1 = will expire before sold)
Branch: phase/binary-classification
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
)


# ─────────────────────────────────────────────
# 1. LOAD DATA
# ─────────────────────────────────────────────

def load_data(path: str) -> pd.DataFrame:
    """Load the raw CSV dataset."""
    df = pd.read_csv(path)
    print(f"[load]  {df.shape[0]} rows × {df.shape[1]} columns loaded.")
    return df


# ─────────────────────────────────────────────
# 2. FEATURE ENGINEERING
# ─────────────────────────────────────────────

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create new features and clean the dataframe.

    New feature:
        surplus_days = day_until_expiry - days_to_sell_all
        → Negative value means the stock will NOT sell before expiry (high risk).
        → Positive value means stock clears before the expiry date (safe).

    Dropped columns:
        medicine_name  — too many unique values, no generalisation.
        expiry_date    — already encoded numerically as day_until_expiry.
        entry_date     — same reason.
    """
    df = df.copy()

    # Core derived feature
    df["surplus_days"] = df["day_until_expiry"] - df["days_to_sell_all"]

    # Encode drug category as an integer label
    le = LabelEncoder()
    df["category_encoded"] = le.fit_transform(df["category"])

    # Drop high-cardinality / redundant columns
    df = df.drop(columns=["medicine_name", "expiry_date", "entry_date", "category"])

    print(f"[feat]  Features after engineering: {list(df.columns)}")
    return df


# ─────────────────────────────────────────────
# 3. SPLIT DATA
# ─────────────────────────────────────────────

def split_data(
    df: pd.DataFrame,
    target_col: str = "expired_before_sold",
    test_size: float = 0.2,
    random_state: int = 42,
):
    """
    Stratified 80 / 20 train-test split.
    Stratify ensures the expired ratio is preserved in both sets.
    """
    X = df.drop(columns=[target_col])
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    print(f"[split] Train: {len(X_train)} rows | Test: {len(X_test)} rows")
    print(f"[split] Expired in train: {y_train.sum()} / {len(y_train)}")
    print(f"[split] Expired in test : {y_test.sum()} / {len(y_test)}")
    return X_train, X_test, y_train, y_test


# ─────────────────────────────────────────────
# 4. SCALE FEATURES
# ─────────────────────────────────────────────

def scale_features(X_train, X_test):
    """
    StandardScaler: fit only on training data, then transform both sets.
    Prevents data leakage from the test set.
    """
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled  = scaler.transform(X_test)
    print("[scale] StandardScaler applied (fit on train only).")
    return X_train_scaled, X_test_scaled, scaler


# ─────────────────────────────────────────────
# 5. TRAIN MODEL
# ─────────────────────────────────────────────

def train_model(X_train_scaled, y_train):
    """
    Logistic Regression with class_weight='balanced'.
    Handles the 66/34 class imbalance without oversampling.
    """
    model = LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        random_state=42,
    )
    model.fit(X_train_scaled, y_train)
    print("[train] Logistic Regression trained.")
    return model


# ─────────────────────────────────────────────
# 6. EVALUATE MODEL
# ─────────────────────────────────────────────

def evaluate_model(model, X_test_scaled, y_test, feature_names):
    """Print classification report, confusion matrix, ROC-AUC, and feature coefficients."""

    y_pred = model.predict(X_test_scaled)
    y_prob = model.predict_proba(X_test_scaled)[:, 1]

    print("\n" + "=" * 50)
    print("CLASSIFICATION REPORT")
    print("=" * 50)
    print(classification_report(
        y_test, y_pred,
        target_names=["Not Expired (0)", "Expired (1)"],
    ))

    print("CONFUSION MATRIX")
    print("=" * 50)
    cm = confusion_matrix(y_test, y_pred)
    cm_df = pd.DataFrame(
        cm,
        index=["Actual: Not Expired", "Actual: Expired"],
        columns=["Pred: Not Expired", "Pred: Expired"],
    )
    print(cm_df)

    auc = roc_auc_score(y_test, y_prob)
    print(f"\nROC-AUC Score : {auc:.4f}")

    print("\nFEATURE COEFFICIENTS (sorted by importance)")
    print("=" * 50)
    coef_df = pd.DataFrame({
        "feature":     feature_names,
        "coefficient": model.coef_[0],
    })
    coef_df["abs"] = coef_df["coefficient"].abs()
    coef_df = coef_df.sort_values("abs", ascending=False).drop(columns="abs")
    print(coef_df.to_string(index=False))
    print("=" * 50)

    return y_pred, y_prob


# ─────────────────────────────────────────────
# 7. MAIN PIPELINE
# ─────────────────────────────────────────────

def main():
    # Adjust path if running from the project root
    DATA_PATH = "data/data0 - 544.csv"

    df                           = load_data(DATA_PATH)
    df                           = engineer_features(df)
    X_train, X_test, y_train, y_test = split_data(df)
    X_train_sc, X_test_sc, _scaler  = scale_features(X_train, X_test)
    model                        = train_model(X_train_sc, y_train)
    evaluate_model(model, X_test_sc, y_test, feature_names=X_train.columns.tolist())


if __name__ == "__main__":
    main()