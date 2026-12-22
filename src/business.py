"""
business.py
===========
What is the model worth in money? Three questions about a retention campaign:

    1. Does using the model cost less than contacting nobody or everybody?
    2. What if only some of the contacted churners accept the offer and stay?
    3. If the team can contact only N% of customers, how many churners does
       it reach?

Thresholds always come from the validation set. The test set only reports
what those frozen decisions would have cost.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.evaluate import DEFAULT_FN_COST, DEFAULT_FP_COST, THRESHOLD_GRID, expected_business_cost

SUCCESS_RATES = (0.1, 0.2, 0.3, 0.5, 0.7, 1.0)
CAPACITIES = (0.1, 0.2, 0.3, 0.5)


# --- هزینه کمپین با در نظر گرفتن نرخ موفقیت پیشنهاد ---
def campaign_cost(
    y_true: np.ndarray,
    contacted: np.ndarray,
    success_rate: float = 1.0,
    churn_cost: float = DEFAULT_FN_COST,
    contact_cost: float = DEFAULT_FP_COST,
) -> float:
    """
    Expected cost of a campaign, where every contact costs money and only
    `success_rate` of the contacted churners are actually kept.

    Stricter than `expected_business_cost`, which charges nothing for
    contacting a churner and assumes that every contacted churner stays.
    """
    churned, contacted = np.asarray(y_true) == 1, np.asarray(contacted, dtype=bool)
    lost_customers = (churned & ~contacted).sum() + (1 - success_rate) * (churned & contacted).sum()
    return float(contacted.sum() * contact_cost + lost_customers * churn_cost)


# --- انتخاب آستانه کمپین روی داده‌های اعتبارسنجی ---
def best_campaign_threshold(
    y_val: np.ndarray,
    proba_val: np.ndarray,
    success_rate: float = 1.0,
    churn_cost: float = DEFAULT_FN_COST,
    contact_cost: float = DEFAULT_FP_COST,
) -> float:
    """Threshold with the lowest campaign cost on validation."""
    costs = [
        campaign_cost(y_val, proba_val >= t, success_rate, churn_cost, contact_cost) for t in THRESHOLD_GRID
    ]
    return float(THRESHOLD_GRID[int(np.argmin(costs))])


# --- مقایسه مدل با تماس با هیچ‌کس و تماس با همه ---
def compare_policies(
    y_true: np.ndarray,
    proba: np.ndarray,
    threshold: float,
    n_bootstrap: int = 1000,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Cost of three policies under the project's $500 / $30 assumption, with a
    95% bootstrap interval for what the model saves against each of the others.
    """
    y_true = np.asarray(y_true)
    policies = {
        "contact_nobody": np.zeros(len(y_true), dtype=int),
        "contact_everyone": np.ones(len(y_true), dtype=int),
        "use_model": (np.asarray(proba) >= threshold).astype(int),
    }
    # هزینه هر مشتری برای بازنمونه‌گیری سریع
    per_customer = {
        name: np.where(y_true == 1, (1 - flag) * DEFAULT_FN_COST, flag * DEFAULT_FP_COST)
        for name, flag in policies.items()
    }
    samples = np.random.default_rng(random_state).integers(0, len(y_true), (n_bootstrap, len(y_true)))

    rows = []
    for name, flag in policies.items():
        saving = per_customer[name] - per_customer["use_model"]
        lower, upper = np.percentile(saving[samples].sum(axis=1), [2.5, 97.5])
        rows.append({
            "policy": name,
            "customers_contacted": int(flag.sum()),
            "churners_missed": int(((y_true == 1) & (flag == 0)).sum()),
            "expected_cost": expected_business_cost(y_true, flag),
            "model_saves": float(saving.sum()), "saving_ci_lower": lower, "saving_ci_upper": upper,
        })
    return pd.DataFrame(rows)


# --- اثر نرخ موفقیت پیشنهاد بر آستانه و هزینه ---
def success_rate_analysis(
    y_val: np.ndarray, proba_val: np.ndarray, y_test: np.ndarray, proba_test: np.ndarray, rates=SUCCESS_RATES,
) -> pd.DataFrame:
    """Threshold from validation, resulting campaign cost on test."""
    everyone, nobody = np.ones(len(y_test), dtype=bool), np.zeros(len(y_test), dtype=bool)
    rows = []
    for rate in rates:
        threshold = best_campaign_threshold(y_val, proba_val, rate)
        contacted = np.asarray(proba_test) >= threshold
        rows.append({
            "success_rate": rate,
            "threshold": threshold,
            "share_contacted": contacted.mean(),
            "cost_use_model": campaign_cost(y_test, contacted, rate),
            "cost_contact_everyone": campaign_cost(y_test, everyone, rate),
            "cost_contact_nobody": campaign_cost(y_test, nobody, rate),
        })
    return pd.DataFrame(rows)


# --- پوشش ریزش با ظرفیت تماس محدود ---
def capacity_analysis(y_true: np.ndarray, proba: np.ndarray, capacities=CAPACITIES) -> pd.DataFrame:
    """Contact only the N% highest-risk customers: how many churners are reached?"""
    y_sorted = np.asarray(y_true)[np.argsort(-np.asarray(proba), kind="stable")]
    rows = []
    for share in capacities:
        n = int(round(share * len(y_sorted)))
        reached = int(y_sorted[:n].sum())
        rows.append({
            "share_contacted": share, "customers_contacted": n, "churners_reached": reached,
            "recall": reached / y_sorted.sum(), "precision": reached / n,
            "lift_vs_random": (reached / n) / y_sorted.mean(),
        })
    return pd.DataFrame(rows)
