"""
survival.py
===========
The classifier says WHO is likely to leave. Survival analysis adds WHEN.

`tenure` is the number of months observed and `Churn` says whether the
customer left at the end of them. Customers who are still here are "censored":
we know they stayed at least that long, not how long they will stay.

    1. Kaplan-Meier curves: share of customers still here after t months
    2. Monthly churn rate in each period of the customer's life
    3. Cox model: how much each attribute speeds up or slows down churn
    4. Chance that a current customer leaves within the next N months

Everything is fitted on the training set. The test set only checks the result.

Columns built from the observed time (`tenure`, `TotalCharges`) are the outcome
here, so they must not be used as inputs. `MonthlyCharges` is left out because
the services a customer has already determine it almost completely.

Usage
-----
    python -m src.survival
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.statistics import multivariate_logrank_test, proportional_hazard_test
from lifelines.utils import concordance_index

from src.data import RANDOM_SEED, TARGET_COLUMN
from src.features import SERVICE_COLUMNS_YES_NO

logger = logging.getLogger(__name__)

TIME_COLUMN = "tenure"
STRATA_COLUMN = "Contract"
CONTRACTS = ("Month-to-month", "One year", "Two year")
MONTHS = (12, 24, 48)
PERIODS = ((0, 6), (6, 12), (12, 24), (24, 48), (48, 72))
COLORS = ("#eb6834", "#2a78d6", "#1baf7a")
INK, GRID = "#52514e", "#e1e0d9"


# --- ساخت ورودی مدل Cox بدون ستون‌های وابسته به زمان ---
def survival_frame(df: pd.DataFrame) -> pd.DataFrame:
    """0/1 inputs for the Cox model, plus the contract type used as stratum."""
    X = pd.DataFrame({
        "Fiber optic internet": df["InternetService"] == "Fiber optic",
        "No internet": df["InternetService"] == "No",
        "Electronic check": df["PaymentMethod"] == "Electronic check",
        "Mailed check": df["PaymentMethod"] == "Mailed check",
        "Paperless billing": df["PaperlessBilling"] == "Yes",
        "Senior citizen": df["SeniorCitizen"] == 1,
        "Male": df["gender"] == "Male",
        "Partner": df["Partner"] == "Yes",
        "Dependents": df["Dependents"] == "Yes",
        "MultipleLines": df["MultipleLines"] == "Yes",
        **{column: df[column] == "Yes" for column in SERVICE_COLUMNS_YES_NO},
    }).astype(float)
    X[STRATA_COLUMN] = df[STRATA_COLUMN]
    return X


# --- منحنی کاپلان-مایر برای هر گروه ---
def kaplan_meier_table(df: pd.DataFrame, group_column: str = STRATA_COLUMN, months=MONTHS) -> pd.DataFrame:
    """Share of customers still here after each of `months`, with 95% intervals."""
    rows = []
    for group, sub in [("All", df), *df.groupby(group_column)]:
        curve = KaplanMeierFitter().fit(sub[TIME_COLUMN], sub[TARGET_COLUMN])
        for month in months:
            interval = curve.confidence_interval_.loc[:month].iloc[-1]
            rows.append({
                "group": group, "customers": len(sub), "month": month,
                "still_here": float(curve.predict(month)), "ci_lower": interval.iloc[0], "ci_upper": interval.iloc[1],
            })
    return pd.DataFrame(rows)


# --- نرخ ریزش ماهانه در هر دوره از عمر مشتری ---
def monthly_churn_rate(df: pd.DataFrame, group_column: str = STRATA_COLUMN, periods=PERIODS) -> pd.DataFrame:
    """
    Churners in a period divided by the months all customers spent in it.
    Shows in which part of the customer's life the risk is highest.
    """
    rows = []
    for group, sub in df.groupby(group_column):
        for start, end in periods:
            months = (sub[TIME_COLUMN].clip(upper=end) - start).clip(lower=0).sum()
            left = int((sub[TARGET_COLUMN].eq(1) & (sub[TIME_COLUMN] > start) & (sub[TIME_COLUMN] <= end)).sum())
            rows.append({
                "group": group, "period": f"{start + 1}-{end}", "churners": left,
                "customer_months": int(months), "monthly_churn_rate": left / months if months else np.nan,
            })
    return pd.DataFrame(rows)


# --- آموزش مدل Cox با خط پایه جدا برای هر نوع قرارداد ---
def fit_cox(df: pd.DataFrame) -> CoxPHFitter:
    """
    Cox model with a separate baseline curve per contract type.

    The effect of the contract changes strongly over time, which breaks the
    model's proportional-hazards assumption, so the contract is a stratum
    instead of an ordinary input.
    """
    data = survival_frame(df).assign(**{TIME_COLUMN: df[TIME_COLUMN], TARGET_COLUMN: df[TARGET_COLUMN]})
    return CoxPHFitter().fit(data, TIME_COLUMN, TARGET_COLUMN, strata=[STRATA_COLUMN])


# --- نسبت خطر هر ویژگی و آزمون فرض مدل ---
def hazard_ratios(model: CoxPHFitter, df: pd.DataFrame) -> pd.DataFrame:
    """
    Hazard ratio > 1: customers with this attribute leave faster. A small
    `assumption_p` means the effect is not constant over time, so the ratio is
    an average over the customer's life.
    """
    data = survival_frame(df).assign(**{TIME_COLUMN: df[TIME_COLUMN], TARGET_COLUMN: df[TARGET_COLUMN]})
    assumption = proportional_hazard_test(model, data, time_transform="rank").summary["p"]
    table = model.summary[["exp(coef)", "exp(coef) lower 95%", "exp(coef) upper 95%", "p"]]
    table.columns = ["hazard_ratio", "ci_lower", "ci_upper", "p"]
    return (table.assign(assumption_p=assumption).rename_axis("feature")
            .sort_values("hazard_ratio", ascending=False).reset_index())


# --- احتمال ماندن هر مشتری تا یک ماه مشخص ---
def predict_survival(model: CoxPHFitter, df: pd.DataFrame, months) -> np.ndarray:
    """
    P(still here after `months`) for each customer. `months` is one number or
    one per customer; NaN after the last month the data covers.
    """
    months = np.broadcast_to(np.asarray(months, dtype=float), len(df))
    baseline = model.baseline_cumulative_hazard_.sort_index().ffill().fillna(0.0)
    X = survival_frame(df)
    relative_risk = model.predict_partial_hazard(X).to_numpy()
    position = np.searchsorted(baseline.index.to_numpy(), months, side="right") - 1
    column = baseline.columns.get_indexer(X[STRATA_COLUMN])
    hazard = np.where(position >= 0, baseline.to_numpy()[np.maximum(position, 0), column], 0.0)
    survival = np.exp(-hazard * relative_risk)
    return np.where(months <= baseline.index.max(), survival, np.nan)


# --- احتمال ریزش مشتری فعلی در چند ماه آینده ---
def churn_within(model: CoxPHFitter, customers: pd.DataFrame, months: int) -> np.ndarray:
    """
    P(leaves within the next `months`, given that the customer is here now)
    = 1 - S(tenure + months) / S(tenure).
    """
    now = customers[TIME_COLUMN].to_numpy(dtype=float)
    return 1 - predict_survival(model, customers, now + months) / predict_survival(model, customers, now)


# --- مقایسه پیش‌بینی مدل با ماندگاری واقعی ---
def calibration_table(model: CoxPHFitter, df: pd.DataFrame, months=(12, 24), n_groups: int = 4) -> pd.DataFrame:
    """Customers sorted into risk groups: predicted against observed (Kaplan-Meier) survival."""
    rows = []
    for month in months:
        predicted = predict_survival(model, df, month)
        groups = pd.qcut(pd.Series(predicted).rank(method="first"), n_groups, labels=False).to_numpy()
        for group in range(n_groups):
            sub = df[groups == group]
            curve = KaplanMeierFitter().fit(sub[TIME_COLUMN], sub[TARGET_COLUMN])
            interval = curve.confidence_interval_.loc[:month].iloc[-1]
            rows.append({
                "month": month, "risk_group": n_groups - group, "customers": len(sub),
                "predicted": predicted[groups == group].mean(), "observed": float(curve.predict(month)),
                "ci_lower": interval.iloc[0], "ci_upper": interval.iloc[1],
            })
    return pd.DataFrame(rows).sort_values(["month", "risk_group"]).reset_index(drop=True)


# --- شاخص هم‌خوانی با بازه اطمینان ---
def concordance_with_ci(model: CoxPHFitter, df: pd.DataFrame, n_bootstrap: int = 300) -> tuple[float, float, float]:
    """
    C-index: for two customers, how often does the model know who leaves first?
    0.5 is guessing, 1.0 is perfect. The score is survival at month 24.
    """
    score = predict_survival(model, df, 24)
    time, event = df[TIME_COLUMN].to_numpy(), df[TARGET_COLUMN].to_numpy()
    samples = np.random.default_rng(RANDOM_SEED).integers(0, len(df), (n_bootstrap, len(df)))
    lower, upper = np.percentile([concordance_index(time[i], score[i], event[i]) for i in samples], [2.5, 97.5])
    return float(concordance_index(time, score, event)), float(lower), float(upper)


# --- رسم نمودارها ---
def _clean_axes(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.tick_params(colors=INK, length=0)
    ax.set_axisbelow(True)


def plot_survival_curves(df: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.6), constrained_layout=True)
    for contract, color in zip(CONTRACTS, COLORS):
        sub = df[df[STRATA_COLUMN] == contract]
        curve = KaplanMeierFitter().fit(sub[TIME_COLUMN], sub[TARGET_COLUMN])
        share, band = curve.survival_function_.iloc[:, 0], curve.confidence_interval_
        ax.step(share.index, share, where="post", color=color, lw=2, label=contract)
        ax.fill_between(band.index, band.iloc[:, 0], band.iloc[:, 1], step="post", color=color, alpha=0.15, lw=0)
    ax.set(xlim=(0, 72), ylim=(0, 1.02), xticks=range(0, 73, 12))
    ax.set_xlabel("months since the customer joined", color=INK)
    ax.set_ylabel("share of customers still here", color=INK)
    ax.yaxis.set_major_formatter(lambda value, _: f"{value:.0%}")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.legend(frameon=False, loc="lower left")
    _clean_axes(ax)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_hazard_ratios(table: pd.DataFrame, path: Path) -> None:
    table = table.iloc[::-1].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8, 5.4), constrained_layout=True)
    for i, row in table.iterrows():
        clear = row["ci_lower"] > 1 or row["ci_upper"] < 1
        color = "#a3a29c" if not clear else COLORS[0] if row["hazard_ratio"] > 1 else COLORS[1]
        ax.plot([row["ci_lower"], row["ci_upper"]], [i, i], color=color, lw=2)
        ax.plot(row["hazard_ratio"], i, "o", ms=8, color=color)
    ax.axvline(1, color=INK, lw=1, ls="--")
    ax.set_xscale("log")
    ax.set_xticks([0.3, 0.5, 0.7, 1, 1.5, 2], ["0.3", "0.5", "0.7", "1", "1.5", "2"])
    ax.minorticks_off()
    ax.set_yticks(range(len(table)), table["feature"])
    ax.set_xlabel("hazard ratio, 95% interval  (left: stays longer, right: leaves faster, gray: no clear effect)",
                  color=INK, fontsize=9)
    ax.grid(axis="x", color=GRID, lw=0.8)
    _clean_axes(ax)
    fig.savefig(path, dpi=140)
    plt.close(fig)


# --- اجرای کامل تحلیل بقا ---
def run_survival_analysis(output_dir: str | Path = ".") -> dict[str, pd.DataFrame]:
    output_dir = Path(output_dir)
    reports_dir, figures_dir = output_dir / "reports", output_dir / "reports" / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    train, test = (pd.read_csv(output_dir / "data" / "processed" / f"{name}.csv") for name in ("train", "test"))

    model = fit_cox(train)
    c_index, lower, upper = concordance_with_ci(model, test)
    logrank = multivariate_logrank_test(train[TIME_COLUMN], train[STRATA_COLUMN], train[TARGET_COLUMN])

    # احتمال ریزش مشتریان فعال داده آزمون در ماه‌های آینده
    active = test[test[TARGET_COLUMN] == 0]
    outlook = pd.DataFrame({
        STRATA_COLUMN: active[STRATA_COLUMN],
        **{f"next_{months}_months": churn_within(model, active, months) for months in (3, 6, 12)},
    }).dropna().groupby(STRATA_COLUMN).agg(["mean"]).droplevel(1, axis=1)
    outlook.insert(0, "customers", active[active[TIME_COLUMN] <= 60][STRATA_COLUMN].value_counts())

    results = {
        "survival_kaplan_meier": kaplan_meier_table(train),
        "survival_monthly_churn_rate": monthly_churn_rate(train),
        "survival_hazard_ratios": hazard_ratios(model, train),
        "survival_calibration": calibration_table(model, test),
        "survival_outlook": outlook.reset_index(),
        "survival_summary": pd.DataFrame([{
            "test_c_index": c_index, "c_index_ci_lower": lower, "c_index_ci_upper": upper,
            "logrank_statistic": logrank.test_statistic, "logrank_p": logrank.p_value,
        }]),
    }
    for name, table in results.items():
        table.to_csv(reports_dir / f"{name}.csv", index=False)
        logger.info("%s\n%s", name, table.round(4).to_string(index=False))
    plot_survival_curves(train, figures_dir / "survival_curves.png")
    plot_hazard_ratios(results["survival_hazard_ratios"], figures_dir / "survival_hazard_ratios.png")
    return results


# --- اجرا از خط فرمان ---
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description="Survival analysis: when do customers leave?")
    parser.add_argument("--output-dir", type=str, default=".")
    run_survival_analysis(parser.parse_args().output_dir)
