"""
whatif.py
=========
What would the model say if one thing about this customer were different?

Each scenario changes one attribute and scores the customer again. When a
service is added, the monthly bill rises by that service's usual price, which
is learned from the training set.

This is the MODEL's answer, not proof of cause and effect: customers who chose
a one-year contract may differ from the others in ways the data does not show.
Only a controlled experiment can tell whether an offer really keeps customers.

Usage
-----
    python -m src.whatif
"""
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
from sklearn.linear_model import LinearRegression

from src.features import SERVICE_COLUMNS_YES_NO
from src.predict import REQUIRED_INPUT_COLUMNS, load_model

logger = logging.getLogger(__name__)

AUTOMATIC_PAYMENT = "Credit card (automatic)"
# --- تغییرهایی که شرکت می‌تواند به مشتری پیشنهاد دهد ---
SCENARIOS = {
    "one_year_contract": {"Contract": "One year"},
    "two_year_contract": {"Contract": "Two year"},
    "tech_support": {"TechSupport": "Yes"},
    "online_security": {"OnlineSecurity": "Yes"},
    "online_backup": {"OnlineBackup": "Yes"},
    "automatic_payment": {"PaymentMethod": AUTOMATIC_PAYMENT},
}
CONTRACT_ORDER = ("Month-to-month", "One year", "Two year")


# --- قیمت معمول هر سرویس جانبی از روی قبض‌ها ---
def service_prices(train: pd.DataFrame) -> pd.Series:
    """Dollars per month each add-on adds to the bill, holding the other services fixed."""
    X = pd.DataFrame({
        "dsl": train["InternetService"] == "DSL", "fiber": train["InternetService"] == "Fiber optic",
        "phone": train["PhoneService"] == "Yes", "lines": train["MultipleLines"] == "Yes",
        **{column: train[column] == "Yes" for column in SERVICE_COLUMNS_YES_NO},
    }).astype(float)
    model = LinearRegression().fit(X, train["MonthlyCharges"])
    return pd.Series(model.coef_, index=X.columns)[list(SERVICE_COLUMNS_YES_NO)]


# --- آیا این پیشنهاد برای این مشتری معنا دارد؟ ---
def is_available(customer: pd.Series, name: str) -> bool:
    """False if the customer already has it, or cannot have it without internet."""
    (column, value), = SCENARIOS[name].items()
    if column == "Contract":
        return CONTRACT_ORDER.index(value) > CONTRACT_ORDER.index(customer["Contract"])
    if column == "PaymentMethod":
        return "automatic" not in customer["PaymentMethod"]
    return customer["InternetService"] != "No" and customer[column] != "Yes"


# --- اعمال تغییرها و به‌روزرسانی قبض ---
def apply_scenarios(customer: pd.Series, names, prices: pd.Series) -> pd.Series:
    """A changed copy; the original customer stays as it was."""
    changed = customer.copy()
    for name in names:
        if not is_available(changed, name):
            continue
        (column, value), = SCENARIOS[name].items()
        changed[column] = value
        if column in prices.index:
            changed["MonthlyCharges"] = round(changed["MonthlyCharges"] + prices[column], 2)
    return changed


def _score(pipeline, customers: list[pd.Series]) -> pd.Series:
    frame = pd.DataFrame([c[REQUIRED_INPUT_COLUMNS] for c in customers]).infer_objects()
    return pd.Series(pipeline.predict_proba(frame)[:, 1])


# --- مقایسه همه پیشنهادها برای یک مشتری ---
def compare_scenarios(pipeline, customer: pd.Series, prices: pd.Series) -> pd.DataFrame:
    """One row per available single change, largest drop in churn probability first."""
    names = [name for name in SCENARIOS if is_available(customer, name)]
    versions = [customer] + [apply_scenarios(customer, [name], prices) for name in names]
    scores = _score(pipeline, versions)
    return pd.DataFrame({
        "scenario": names,
        "probability": scores.iloc[1:].to_numpy(),
        "change": scores.iloc[1:].to_numpy() - scores.iloc[0],
        "bill_change": [v["MonthlyCharges"] - customer["MonthlyCharges"] for v in versions[1:]],
    }).sort_values("change", ignore_index=True)


# --- میانگین اثر هر پیشنهاد روی همه مشتریان واجد شرایط ---
def average_effects(pipeline, customers: pd.DataFrame, prices: pd.Series) -> pd.DataFrame:
    rows = []
    for name in SCENARIOS:
        eligible = [row for _, row in customers.iterrows() if is_available(row, name)]
        if not eligible:
            continue
        before = _score(pipeline, eligible)
        after = _score(pipeline, [apply_scenarios(row, [name], prices) for row in eligible])
        rows.append({
            "scenario": name, "eligible_customers": len(eligible), "probability_before": before.mean(),
            "probability_after": after.mean(), "average_change": (after - before).mean(),
            "share_with_lower_risk": (after < before).mean(),
        })
    return pd.DataFrame(rows).sort_values("average_change", ignore_index=True)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    data = {name: pd.read_csv(f"data/processed/{name}.csv") for name in ("train", "test")}
    price_list = service_prices(data["train"])
    logger.info("Usual price per month:\n%s", price_list.round(2).to_string())
    effects = average_effects(load_model().pipeline, data["test"], price_list)
    effects.to_csv(Path("reports") / "whatif_average_effects.csv", index=False)
    logger.info("\n%s", effects.round(3).to_string(index=False))
