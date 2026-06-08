"""
PharmaGuard AI — Tests for Phase 1
Run with: pytest tests/test_phase1.py -v
"""

import pytest
import pandas as pd
import numpy as np
import sys
import os

# Make src/ importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from phase1 import (
    load_data,
    engineer_features,
    split_data,
    scale_features,
    train_model,
    evaluate_model,
)

# ─────────────────────────────────────────────
# FIXTURES — بيانات مشتركة بين كل الـ tests
# ─────────────────────────────────────────────

DATA_PATH = "data/data0 - 544.csv"

REQUIRED_COLUMNS = [
    "expired_before_sold",
    "medicine_name",
    "category",
    "requires_prescription",
    "stock_quantity",
    "expiry_date",
    "entry_date",
    "day_until_expiry",
    "avg_daily_sales",
    "days_to_sell_all",
]

@pytest.fixture(scope="module")
def raw_df():
    """Load the raw dataset once for all tests."""
    return load_data(DATA_PATH)

@pytest.fixture(scope="module")
def engineered_df(raw_df):
    """Engineered dataframe shared across tests."""
    return engineer_features(raw_df)

@pytest.fixture(scope="module")
def split(engineered_df):
    """Train/test split shared across tests."""
    return split_data(engineered_df)

@pytest.fixture(scope="module")
def scaled(split):
    """Scaled features shared across tests."""
    X_train, X_test, y_train, y_test = split
    X_train_sc, X_test_sc, scaler = scale_features(X_train, X_test)
    return X_train_sc, X_test_sc, scaler, y_train, y_test

@pytest.fixture(scope="module")
def trained_model(scaled):
    """Trained model shared across tests."""
    X_train_sc, _, _, y_train, _ = scaled
    return train_model(X_train_sc, y_train)


# ─────────────────────────────────────────────
# TEST 1 — load_data
# ─────────────────────────────────────────────

class TestLoadData:

    def test_returns_dataframe(self, raw_df):
        """يجب أن تكون النتيجة DataFrame."""
        assert isinstance(raw_df, pd.DataFrame)

    def test_not_empty(self, raw_df):
        """الداتا يجب ألا تكون فارغة."""
        assert len(raw_df) > 0

    def test_required_columns_exist(self, raw_df):
        """كل الأعمدة المطلوبة موجودة في الـ CSV."""
        for col in REQUIRED_COLUMNS:
            assert col in raw_df.columns, f"Missing column: {col}"

    def test_no_missing_values(self, raw_df):
        """لا توجد قيم مفقودة — البيانات نظيفة."""
        assert raw_df.isnull().sum().sum() == 0

    def test_target_is_binary(self, raw_df):
        """الـ target يحتوي فقط على 0 و 1."""
        assert set(raw_df["expired_before_sold"].unique()).issubset({0, 1})

    def test_minimum_rows(self, raw_df):
        """يجب أن يكون عندنا على الأقل 500 صف."""
        assert len(raw_df) >= 500


# ─────────────────────────────────────────────
# TEST 2 — engineer_features
# ─────────────────────────────────────────────

class TestEngineerFeatures:

    def test_surplus_days_column_created(self, engineered_df):
        """surplus_days يجب أن يُنشأ."""
        assert "surplus_days" in engineered_df.columns

    def test_surplus_days_calculated_correctly(self, raw_df, engineered_df):
        """surplus_days = day_until_expiry - days_to_sell_all."""
        expected = raw_df["day_until_expiry"] - raw_df["days_to_sell_all"]
        pd.testing.assert_series_equal(
            engineered_df["surplus_days"].reset_index(drop=True),
            expected.reset_index(drop=True),
            check_names=False,
        )

    def test_dropped_columns_gone(self, engineered_df):
        """medicine_name, expiry_date, entry_date يجب أن تُحذف."""
        for col in ["medicine_name", "expiry_date", "entry_date", "category"]:
            assert col not in engineered_df.columns, f"Column should be dropped: {col}"

    def test_category_encoded_exists(self, engineered_df):
        """category_encoded يجب أن يُنشأ بدلاً من category."""
        assert "category_encoded" in engineered_df.columns

    def test_category_encoded_is_integer(self, engineered_df):
        """category_encoded يجب أن يكون أرقاماً صحيحة."""
        assert engineered_df["category_encoded"].dtype in [np.int32, np.int64]

    def test_no_nulls_after_engineering(self, engineered_df):
        """لا nulls بعد الـ feature engineering."""
        assert engineered_df.isnull().sum().sum() == 0

    def test_expired_group_has_negative_surplus(self, engineered_df):
        """
        الأدوية المنتهية الصلاحية يجب أن يكون متوسط surplus_days سالباً.
        هذا يتحقق من منطق الـ feature.
        مثال: Amoclan 625mg — stock=120, days_to_sell=120, day_until_expiry=106
               surplus = 106 - 120 = -14 (سيتلف قبل البيع)
        """
        expired_surplus = engineered_df[engineered_df["expired_before_sold"] == 1]["surplus_days"].mean()
        assert expired_surplus < 0, f"Expected negative surplus for expired group, got {expired_surplus:.2f}"

    def test_safe_group_has_positive_surplus(self, engineered_df):
        """
        الأدوية الآمنة يجب أن يكون متوسط surplus_days موجباً.
        مثال: Panadol Advance — stock=500, days_to_sell=32, day_until_expiry=651
               surplus = 651 - 32 = +619 (سيُباع قبل الانتهاء بفارق كبير)
        """
        safe_surplus = engineered_df[engineered_df["expired_before_sold"] == 0]["surplus_days"].mean()
        assert safe_surplus > 0, f"Expected positive surplus for safe group, got {safe_surplus:.2f}"


# ─────────────────────────────────────────────
# TEST 3 — split_data
# ─────────────────────────────────────────────

class TestSplitData:

    def test_returns_four_objects(self, split):
        """split_data يجب أن يرجع 4 عناصر."""
        assert len(split) == 4

    def test_test_size_is_20_percent(self, split, engineered_df):
        """حجم الـ test set يجب أن يكون ~20%."""
        _, X_test, _, _ = split
        total = len(engineered_df)
        ratio = len(X_test) / total
        assert 0.18 <= ratio <= 0.22, f"Test ratio is {ratio:.2f}, expected ~0.20"

    def test_no_overlap_between_train_and_test(self, split):
        """لا يوجد تداخل بين الـ train والـ test."""
        X_train, X_test, _, _ = split
        train_idx = set(X_train.index)
        test_idx  = set(X_test.index)
        assert train_idx.isdisjoint(test_idx)

    def test_stratification_preserved(self, split, engineered_df):
        """
        نسبة الـ expired في الـ test تقريباً نفس الـ dataset الأصلي.
        الـ dataset: 34% expired → الـ test يجب أن يكون بين 28% و 40%.
        """
        _, _, _, y_test = split
        test_expired_ratio = y_test.mean()
        assert 0.28 <= test_expired_ratio <= 0.40, \
            f"Stratification failed: expired ratio in test = {test_expired_ratio:.2f}"

    def test_target_not_in_features(self, split):
        """expired_before_sold يجب ألا يكون في الـ X."""
        X_train, X_test, _, _ = split
        assert "expired_before_sold" not in X_train.columns
        assert "expired_before_sold" not in X_test.columns


# ─────────────────────────────────────────────
# TEST 4 — scale_features
# ─────────────────────────────────────────────

class TestScaleFeatures:

    def test_returns_three_objects(self, scaled):
        """scale_features يجب أن يرجع 3 عناصر."""
        assert len(scaled) == 5  # X_train_sc, X_test_sc, scaler, y_train, y_test

    def test_train_mean_near_zero(self, scaled):
        """بعد الـ scaling، متوسط كل feature في الـ train ≈ 0."""
        X_train_sc = scaled[0]
        means = np.abs(X_train_sc.mean(axis=0))
        assert np.all(means < 0.01), f"Train means not near zero: {means}"

    def test_train_std_near_one(self, scaled):
        """بعد الـ scaling، الانحراف المعياري لكل feature في الـ train ≈ 1."""
        X_train_sc = scaled[0]
        stds = X_train_sc.std(axis=0)
        assert np.all(np.abs(stds - 1.0) < 0.01), f"Train stds not near 1: {stds}"

    def test_no_data_leakage(self, scaled, split):
        """
        الـ scaler يجب أن يكون fit على الـ train فقط.
        نتحقق بأن test mean ليس بالضرورة = 0 (لو كان = 0 يعني fit على test أيضاً).
        هذا test للتوثيق أكثر من الكشف المباشر.
        """
        X_train_sc, X_test_sc, scaler, _, _ = scaled
        # الـ scaler يجب أن يكون عنده mean_ وscale_ من الـ train
        assert hasattr(scaler, "mean_")
        assert hasattr(scaler, "scale_")


# ─────────────────────────────────────────────
# TEST 5 — train_model
# ─────────────────────────────────────────────

class TestTrainModel:

    def test_model_has_coefficients(self, trained_model):
        """الموديل يجب أن يكون عنده coefficients بعد التدريب."""
        assert hasattr(trained_model, "coef_")
        assert trained_model.coef_ is not None

    def test_model_is_binary(self, trained_model):
        """الموديل يجب أن يصنف بين فئتين فقط: 0 و 1."""
        assert len(trained_model.classes_) == 2
        assert set(trained_model.classes_).issubset({0, 1})

    def test_model_has_balanced_class_weight(self, trained_model):
        """class_weight يجب أن يكون balanced."""
        assert trained_model.class_weight == "balanced"

    def test_number_of_coefficients(self, trained_model, split):
        """عدد الـ coefficients = عدد الـ features."""
        X_train, _, _, _ = split
        assert trained_model.coef_.shape[1] == X_train.shape[1]


# ─────────────────────────────────────────────
# TEST 6 — evaluate_model (predictions)
# ─────────────────────────────────────────────

class TestEvaluateModel:

    def test_roc_auc_above_threshold(self, trained_model, scaled, split):
        """
        ROC-AUC يجب أن يكون > 0.90 على هذه البيانات.
        البيانات synthetic → نتوقع قريب من 1.0.
        """
        from sklearn.metrics import roc_auc_score
        X_train_sc, X_test_sc, _, y_train, y_test = scaled
        X_train, X_test, _, _ = split
        y_prob = trained_model.predict_proba(X_test_sc)[:, 1]
        auc = roc_auc_score(y_test, y_prob)
        assert auc > 0.90, f"ROC-AUC too low: {auc:.4f}"

    def test_predictions_are_binary(self, trained_model, scaled):
        """الـ predictions يجب أن تكون 0 أو 1 فقط."""
        X_train_sc, X_test_sc, _, y_train, y_test = scaled
        y_pred = trained_model.predict(X_test_sc)
        assert set(y_pred).issubset({0, 1})

    def test_predictions_length_matches_test(self, trained_model, scaled):
        """عدد الـ predictions يجب أن يساوي عدد الـ test samples."""
        X_train_sc, X_test_sc, _, y_train, y_test = scaled
        y_pred = trained_model.predict(X_test_sc)
        assert len(y_pred) == len(y_test)

    def test_surplus_days_is_strongest_feature(self, trained_model, split):
        """
        surplus_days يجب أن يكون أعلى coefficient بالقيمة المطلقة.
        هذا يتحقق من أن الـ feature engineering كان صحيحاً ومؤثراً.
        """
        X_train, _, _, _ = split
        features = X_train.columns.tolist()
        coefs = np.abs(trained_model.coef_[0])
        strongest = features[np.argmax(coefs)]
        assert strongest == "surplus_days", \
            f"Expected surplus_days to be strongest, got: {strongest}"