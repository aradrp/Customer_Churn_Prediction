"""Unit tests for src/fairness.py, checked against hand-computed numbers and known biases."""
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from src.data import clean_data, get_feature_columns, make_synthetic_telco_data
from src.fairness import (
    GROUPS, audit_groups, contact_top_share, fit_without_sensitive_columns, group_differences, group_metrics,
)
from src.features import build_full_pipeline


# --- مشتریان شبیه‌سازی‌شده با احتمال‌های درست و بدون تبعیض ---
@pytest.fixture(scope="module")
def customers():
    rng = np.random.default_rng(0)
    n = 4000
    proba = rng.uniform(0, 1, n)
    return pd.DataFrame({
        "gender": rng.choice(["Female", "Male"], n), "SeniorCitizen": rng.choice([0, 1], n),
        "Churn": (rng.random(n) < proba).astype(int), "proba": proba,
    })


# --- مقایسه معیارها با محاسبه دستی ---
def test_group_metrics_match_hand_calculation():
    result = group_metrics([1, 1, 0, 0, 0], [0.9, 0.2, 0.8, 0.1, 0.5], [True, False, True, False, False])
    assert result == pytest.approx({
        "selection_rate": 0.4, "recall": 0.5, "false_positive_rate": 1 / 3, "precision": 0.5,
        "roc_auc": 4 / 6, "calibration_gap": 0.1,
    })


def test_group_without_churners_gives_nan_not_an_error():
    result = group_metrics([0, 0], [0.1, 0.9], [False, True])
    assert np.isnan(result["recall"]) and np.isnan(result["roc_auc"])


def test_contact_top_share_picks_the_riskiest():
    assert contact_top_share([0.1, 0.9, 0.5, 0.7, 0.2], share=0.4).tolist() == [False, True, False, True, False]


# --- مدل منصفانه نباید متهم شود ---
def test_audit_does_not_flag_a_fair_model(customers):
    proba = customers["proba"].to_numpy()
    table = group_differences(customers, proba, proba >= 0.5, n_bootstrap=200)
    assert (table["difference"].abs() < 0.06).all()
    assert table["clear_difference"].sum() <= 2  # 12 comparisons at 95%: one or two can appear by chance


# --- تبعیض عمدی باید دیده شود ---
def test_audit_detects_an_injected_bias(customers):
    """Negative control: women get a higher score than their real risk."""
    women = (customers["gender"] == "Female").to_numpy()
    proba = np.clip(customers["proba"] + 0.2 * women, 0, 1)
    table = group_differences(customers, proba, proba >= 0.5, n_bootstrap=200).set_index(["attribute", "metric"])
    for metric in ("selection_rate", "false_positive_rate", "calibration_gap"):
        row = table.loc[("gender", metric)]
        assert row["clear_difference"] and row["difference"] > 0.1
    assert not table.loc[("SeniorCitizen", "calibration_gap"), "clear_difference"]


def test_groups_cover_every_customer_once(customers):
    proba = customers["proba"].to_numpy()
    table = audit_groups(customers, proba, proba >= 0.5)
    assert table.groupby("attribute")["customers"].sum().eq(len(customers)).all()


# --- مدل بدون ویژگی حساس نباید به آن واکنش نشان دهد ---
def test_model_without_sensitive_columns_ignores_them():
    df = clean_data(make_synthetic_telco_data(n_rows=600, random_state=3))
    full = build_full_pipeline(LogisticRegression(max_iter=1000), *get_feature_columns(df)).fit(df, df["Churn"])
    blind = fit_without_sensitive_columns(full, df)
    flipped = df.assign(
        gender=df["gender"].map({"Male": "Female", "Female": "Male"}), SeniorCitizen=1 - df["SeniorCitizen"],
    )
    assert blind.predict_proba(df) == pytest.approx(blind.predict_proba(flipped))
    assert not np.allclose(full.predict_proba(df), full.predict_proba(flipped))
    names = blind.named_steps["preprocessor"].get_feature_names_out()
    assert not any(column in name for name in names for column in GROUPS)
