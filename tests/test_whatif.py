"""Tests for the what-if scenarios."""
import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from src.data import TARGET_COLUMN, clean_data, make_synthetic_telco_data
from src.features import SERVICE_COLUMNS_YES_NO, build_full_pipeline
from src.predict import REQUIRED_INPUT_COLUMNS
from src.whatif import SCENARIOS, apply_scenarios, average_effects, compare_scenarios, is_available, service_prices


@pytest.fixture(scope="module")
def train():
    return clean_data(make_synthetic_telco_data(n_rows=800, random_state=2))


@pytest.fixture(scope="module")
def prices(train):
    return service_prices(train)


@pytest.fixture(scope="module")
def pipeline(train):
    numerical = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
    categorical = [c for c in REQUIRED_INPUT_COLUMNS if c not in numerical]
    model = build_full_pipeline(LogisticRegression(max_iter=500), numerical, categorical)
    return model.fit(train[REQUIRED_INPUT_COLUMNS], train[TARGET_COLUMN])


@pytest.fixture
def customer(train):
    return _set(
        train.iloc[0].copy(), Contract="Month-to-month", InternetService="DSL", TechSupport="No", OnlineSecurity="No",
        OnlineBackup="No", PaymentMethod="Electronic check", MonthlyCharges=50.0)


def _set(row, **values):
    for column, value in values.items():
        row[column] = value
    return row


# --- بازیابی قیمت‌های معلوم از روی قبض ---
def test_known_prices_are_recovered(train):
    known = dict(zip(SERVICE_COLUMNS_YES_NO, (5, 6, 7, 8, 9, 10)))
    bill = 20 + 25 * (train["InternetService"] == "DSL") + 50 * (train["InternetService"] == "Fiber optic")
    for column, price in known.items():
        bill = bill + price * (train[column] == "Yes")
    found = service_prices(train.assign(MonthlyCharges=bill))
    assert found.to_dict() == pytest.approx(known)


# --- تغییر قبض و دست نخوردن مشتری اصلی ---
def test_adding_a_service_raises_the_bill_and_keeps_the_original(customer, prices):
    before = customer.copy()
    changed = apply_scenarios(customer, ["tech_support", "online_security"], prices)
    assert changed["TechSupport"] == changed["OnlineSecurity"] == "Yes"
    assert changed["MonthlyCharges"] == pytest.approx(50 + prices["TechSupport"] + prices["OnlineSecurity"], abs=0.02)
    assert customer.equals(before)
    assert apply_scenarios(customer, ["one_year_contract"], prices)["MonthlyCharges"] == 50


# --- پیشنهادهای بی‌معنا نباید نمایش داده شوند ---
def test_impossible_offers_are_hidden(customer):
    assert all(is_available(customer, name) for name in SCENARIOS)
    two_year = _set(customer.copy(), Contract="Two year", PaymentMethod="Bank transfer (automatic)")
    assert not any(is_available(two_year, n) for n in ("one_year_contract", "two_year_contract", "automatic_payment"))
    no_internet = _set(customer.copy(), InternetService="No", TechSupport="No internet service")
    assert not any(is_available(no_internet, n) for n in ("tech_support", "online_security", "online_backup"))


def test_longer_contract_wins_when_both_are_chosen(customer, prices):
    for order in (["one_year_contract", "two_year_contract"], ["two_year_contract", "one_year_contract"]):
        assert apply_scenarios(customer, order, prices)["Contract"] == "Two year"


# --- برابری با امتیازدهی مستقیم مدل ---
def test_scenario_table_matches_scoring_the_changed_customer(pipeline, customer, prices):
    table = compare_scenarios(pipeline, customer, prices).set_index("scenario")
    score = lambda c: pipeline.predict_proba(c[REQUIRED_INPUT_COLUMNS].to_frame().T.infer_objects())[0, 1]
    changed = apply_scenarios(customer, ["tech_support"], prices)
    assert table.loc["tech_support", "probability"] == pytest.approx(score(changed))
    assert table.loc["tech_support", "change"] == pytest.approx(score(changed) - score(customer))
    assert table["change"].is_monotonic_increasing


def test_average_effects_only_count_eligible_customers(pipeline, train, prices):
    sample = train.head(120)
    table = average_effects(pipeline, sample, prices).set_index("scenario")
    assert table.loc["one_year_contract", "eligible_customers"] == (sample["Contract"] == "Month-to-month").sum()
    assert np.allclose(table["average_change"], table["probability_after"] - table["probability_before"])
