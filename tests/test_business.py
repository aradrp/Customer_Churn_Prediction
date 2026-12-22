"""Unit tests for src/business.py, checked against hand-computed numbers."""
import numpy as np
import pytest

from src.business import (
    best_campaign_threshold, campaign_cost, capacity_analysis, compare_policies, success_rate_analysis,
)
from src.evaluate import find_optimal_threshold

Y = np.array([1, 1, 0, 0])
CONTACTED = np.array([1, 0, 1, 0])


# --- داده کالیبره برای بررسی آستانه نظری ---
@pytest.fixture(scope="module")
def calibrated():
    rng = np.random.default_rng(0)
    proba = rng.uniform(0, 1, 40_000)
    return (rng.random(40_000) < proba).astype(int), proba


# --- بررسی فرمول هزینه با محاسبه دستی ---
@pytest.mark.parametrize("success_rate,expected", [
    (1.0, 2 * 30 + 500),        # the missed churner leaves
    (0.0, 2 * 30 + 2 * 500),    # nobody is persuaded: both churners leave
    (0.3, 2 * 30 + 1.7 * 500),
])
def test_campaign_cost_formula(success_rate, expected):
    assert campaign_cost(Y, CONTACTED, success_rate, churn_cost=500, contact_cost=30) == pytest.approx(expected)


# --- نزدیکی آستانه انتخابی به مقدار نظری ---
@pytest.mark.parametrize("success_rate", [0.2, 0.3, 0.5])
def test_campaign_threshold_matches_theory(calibrated, success_rate):
    """Contacting pays off when p * success_rate * 500 > 30."""
    assert best_campaign_threshold(*calibrated, success_rate) == pytest.approx(30 / (500 * success_rate), abs=0.04)


def test_threshold_search_can_go_below_the_old_limit(calibrated):
    """With a $2000 false negative the best threshold is about 0.015."""
    best, _ = find_optimal_threshold(*calibrated, fn_cost=2000, fp_cost=30)
    assert best < 0.05


# --- مقایسه سه سیاست تماس ---
def test_compare_policies_costs_and_savings():
    table = compare_policies(Y, np.array([0.9, 0.8, 0.7, 0.1]), threshold=0.5, n_bootstrap=50).set_index("policy")
    assert table["expected_cost"].to_dict() == {"contact_nobody": 1000, "contact_everyone": 60, "use_model": 30}
    assert table.loc["contact_everyone", "model_saves"] == 30
    assert table.loc["use_model", ["model_saves", "saving_ci_lower", "saving_ci_upper"]].eq(0).all()


# --- پوشش ریزش با ظرفیت محدود ---
def test_capacity_analysis_counts_the_riskiest_customers_first():
    y, proba = np.array([0, 1, 0, 1, 0, 0, 0, 0, 0, 0]), np.arange(10, 0, -1) / 10
    row = capacity_analysis(y, proba, capacities=(0.2,)).iloc[0]
    assert (row["customers_contacted"], row["churners_reached"], row["recall"]) == (2, 1, 0.5)
    assert row["lift_vs_random"] == pytest.approx(2.5)


# --- انتخاب آستانه فقط از روی اعتبارسنجی ---
def test_success_rate_thresholds_do_not_depend_on_test_labels(calibrated):
    y, proba = calibrated
    first = success_rate_analysis(y, proba, y[:500], proba[:500])
    second = success_rate_analysis(y, proba, 1 - y[:500], proba[:500])
    assert first["threshold"].equals(second["threshold"])
    assert not first["cost_use_model"].equals(second["cost_use_model"])
