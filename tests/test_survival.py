"""Unit tests for src/survival.py: hand-computed numbers and simulated customers."""
import numpy as np
import pandas as pd
import pytest

from src.data import make_synthetic_telco_data
from src.survival import (
    STRATA_COLUMN, churn_within, fit_cox, hazard_ratios, kaplan_meier_table, monthly_churn_rate, predict_survival,
    run_survival_analysis, survival_frame,
)


# --- مشتریان شبیه‌سازی‌شده با اثر معلوم فیبر نوری و قرارداد ---
@pytest.fixture(scope="module")
def simulated():
    """Fiber doubles the churn speed; the contract sets the base speed; follow-up ends at month 72."""
    df = make_synthetic_telco_data(n_rows=6000, random_state=1)
    rng = np.random.default_rng(1)
    speed = df["Contract"].map({"Month-to-month": 0.03, "One year": 0.01, "Two year": 0.004})
    speed = speed * np.where(df["InternetService"] == "Fiber optic", 2.0, 1.0)
    leaves_at = np.ceil(rng.exponential(1 / speed.to_numpy()))
    observed_until = rng.integers(1, 73, len(df))
    df["tenure"] = np.minimum(leaves_at, observed_until).astype(int)
    df["Churn"] = (leaves_at <= observed_until).astype(int)
    return df


@pytest.fixture(scope="module")
def model(simulated):
    return fit_cox(simulated)


# --- مقایسه کاپلان-مایر با محاسبه دستی ---
def test_kaplan_meier_matches_hand_calculation():
    """Month 1: 1 of 4 leaves (0.75). Month 3: 1 of the 2 remaining leaves (0.375)."""
    df = pd.DataFrame({"tenure": [1, 2, 3, 4], "Churn": [1, 0, 1, 0], "Contract": "One year"})
    table = kaplan_meier_table(df, months=(1, 2, 3)).query("group == 'All'")
    assert table["still_here"].tolist() == pytest.approx([0.75, 0.75, 0.375])


def test_monthly_churn_rate_counts_only_time_inside_the_period():
    df = pd.DataFrame({"tenure": [4, 10, 12], "Churn": [1, 1, 0], "Contract": "One year"})
    table = monthly_churn_rate(df, periods=((0, 6), (6, 12)))
    assert table["churners"].tolist() == [1, 1]
    assert table["customer_months"].tolist() == [4 + 6 + 6, 4 + 6]


# --- ستون‌های وابسته به زمان نباید ورودی مدل باشند ---
def test_inputs_do_not_depend_on_time_or_outcome(simulated):
    changed = simulated.assign(tenure=0, TotalCharges=0.0, MonthlyCharges=0.0, Churn=0)
    pd.testing.assert_frame_equal(survival_frame(simulated), survival_frame(changed))


# --- بازیابی اثر معلوم در داده شبیه‌سازی‌شده ---
def test_cox_recovers_a_known_effect(model, simulated):
    table = hazard_ratios(model, simulated).set_index("feature")
    fiber = table.loc["Fiber optic internet"]
    assert fiber["ci_lower"] < 2.0 < fiber["ci_upper"] and fiber["ci_lower"] > 1.5
    assert table.loc["Male", "ci_lower"] < 1.0 < table.loc["Male", "ci_upper"]


# --- برابری محاسبه احتمال ماندن با خروجی خود کتابخانه ---
@pytest.mark.parametrize("contract", ["Month-to-month", "One year", "Two year"])
def test_predicted_survival_matches_lifelines(model, simulated, contract):
    customers = simulated[simulated[STRATA_COLUMN] == contract].head(20)
    expected = model.predict_survival_function(survival_frame(customers), times=[24]).to_numpy().ravel()
    assert predict_survival(model, customers, 24) == pytest.approx(expected, abs=1e-6)


def test_survival_starts_at_one_never_rises_and_stops_with_the_data(model, simulated):
    customers = simulated.head(50)
    curve = np.array([predict_survival(model, customers, month) for month in (0, 12, 24, 48)])
    assert curve[0] == pytest.approx(np.ones(50))
    assert (np.diff(curve, axis=0) <= 0).all()
    assert np.isnan(predict_survival(model, customers, 100)).all()


# --- احتمال شرطی ریزش مشتری فعلی ---
def test_churn_within_is_conditional_on_being_here_now(model, simulated):
    customers = simulated.head(200).assign(tenure=12)
    expected = 1 - predict_survival(model, customers, 24) / predict_survival(model, customers, 12)
    assert churn_within(model, customers, 12) == pytest.approx(expected)
    monthly, two_year = ((customers[STRATA_COLUMN] == c).to_numpy() for c in ("Month-to-month", "Two year"))
    chance = churn_within(model, customers, 12)
    assert chance[monthly].mean() > chance[two_year].mean()


# --- اجرای کامل و جدا بودن آموزش از آزمون ---
def test_full_run_writes_reports_and_never_fits_on_test(simulated, tmp_path):
    folder = tmp_path / "data" / "processed"
    folder.mkdir(parents=True)
    train, test = simulated.iloc[:4000], simulated.iloc[4000:]
    train.to_csv(folder / "train.csv", index=False)
    test.to_csv(folder / "test.csv", index=False)
    first = run_survival_analysis(tmp_path)
    test.assign(Churn=1 - test["Churn"]).to_csv(folder / "test.csv", index=False)
    second = run_survival_analysis(tmp_path)
    for name in ("survival_kaplan_meier", "survival_hazard_ratios", "survival_monthly_churn_rate"):
        pd.testing.assert_frame_equal(first[name], second[name])
    assert (tmp_path / "reports" / "figures" / "survival_curves.png").exists()
    assert 0.5 < first["survival_summary"].loc[0, "test_c_index"] < 1
