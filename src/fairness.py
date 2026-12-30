"""
fairness.py
===========
Does the final model treat women and men, and senior and younger customers,
equally well?

The saved model and its frozen threshold are audited on the test set. Two ways
of choosing whom to contact are checked:

    - cost threshold : everybody above the project's threshold
    - top 30%        : a team that can only contact 30% of the customers

For each group: how many are contacted, how many churners are found (recall),
how many loyal customers are contacted without need (false-positive rate), how
well the model ranks (ROC-AUC), and whether its probabilities are too high or
too low. Differences come with 95% bootstrap intervals, because the groups are
small.

Usage
-----
    python -m src.train      # creates the model and the splits (needed once)
    python -m src.fairness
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
from sklearn.base import clone
from sklearn.metrics import roc_auc_score

from src.data import RANDOM_SEED, TARGET_COLUMN, get_feature_columns
from src.evaluate import find_optimal_threshold, paired_bootstrap_difference
from src.features import build_full_pipeline
from src.predict import REQUIRED_INPUT_COLUMNS, load_model

logger = logging.getLogger(__name__)

# --- ویژگی‌های حساس و نام گروه‌ها: گروه اول با گروه دوم مقایسه می‌شود ---
GROUPS = {
    "gender": {"Female": "Women", "Male": "Men"},
    "SeniorCitizen": {1: "Seniors", 0: "Non-seniors"},
}
CAPACITY = 0.30
METRICS = ("selection_rate", "recall", "false_positive_rate", "precision", "roc_auc", "calibration_gap")
ORANGE, BLUE, INK, GRID = "#eb6834", "#2a78d6", "#52514e", "#e1e0d9"


# --- معیارهای یک گروه ---
def group_metrics(y_true: np.ndarray, proba: np.ndarray, contacted: np.ndarray) -> dict[str, float]:
    """`calibration_gap` is mean predicted probability minus real churn rate."""
    y_true, proba, contacted = np.asarray(y_true), np.asarray(proba), np.asarray(contacted, dtype=bool)
    churned = y_true == 1

    def share(mask, of):
        return float(mask[of].mean()) if of.any() else np.nan

    return {
        "selection_rate": float(contacted.mean()),
        "recall": share(contacted, churned),
        "false_positive_rate": share(contacted, ~churned),
        "precision": share(churned, contacted),
        "roc_auc": float(roc_auc_score(y_true, proba)) if 0 < churned.sum() < len(y_true) else np.nan,
        "calibration_gap": float(proba.mean() - y_true.mean()),
    }


# --- انتخاب مشتریان با ظرفیت محدود ---
def contact_top_share(proba: np.ndarray, share: float = CAPACITY) -> np.ndarray:
    """True for the `share` of customers with the highest risk."""
    proba = np.asarray(proba)
    contacted = np.zeros(len(proba), dtype=bool)
    contacted[np.argsort(-proba, kind="stable")[: int(round(share * len(proba)))]] = True
    return contacted


# --- معیارها به تفکیک گروه ---
def audit_groups(df: pd.DataFrame, proba: np.ndarray, contacted: np.ndarray) -> pd.DataFrame:
    y = df[TARGET_COLUMN].to_numpy()
    rows = []
    for attribute, names in GROUPS.items():
        for value, name in names.items():
            mask = (df[attribute] == value).to_numpy()
            rows.append({
                "attribute": attribute, "group": name, "customers": int(mask.sum()), "churn_rate": y[mask].mean(),
                **group_metrics(y[mask], proba[mask], contacted[mask]),
            })
    return pd.DataFrame(rows)


# --- اختلاف دو گروه با بازه اطمینان بوت‌استرپ ---
def group_differences(
    df: pd.DataFrame, proba: np.ndarray, contacted: np.ndarray, n_bootstrap: int = 1000,
) -> pd.DataFrame:
    """
    First group minus second group for every metric. If the interval contains 0,
    this data does not show a difference between the groups.
    """
    y = df[TARGET_COLUMN].to_numpy()
    rng = np.random.default_rng(RANDOM_SEED)
    rows = []
    for attribute, names in GROUPS.items():
        members = [np.flatnonzero(df[attribute] == value) for value in names]

        def difference(first, second):
            a, b = (group_metrics(y[i], proba[i], contacted[i]) for i in (first, second))
            return [a[metric] - b[metric] for metric in METRICS]

        samples = [difference(*(rng.choice(i, len(i)) for i in members)) for _ in range(n_bootstrap)]
        lower, upper = np.nanpercentile(samples, [2.5, 97.5], axis=0)
        for metric, point, low, high in zip(METRICS, difference(*members), lower, upper):
            rows.append({
                "attribute": attribute, "comparison": " - ".join(names.values()), "metric": metric,
                "difference": point, "ci_lower": low, "ci_upper": high, "clear_difference": bool(low > 0 or high < 0),
            })
    return pd.DataFrame(rows)


# --- آموزش دوباره مدل بدون ویژگی‌های حساس ---
def fit_without_sensitive_columns(pipeline, train: pd.DataFrame):
    """Same classifier and preprocessing, but the model never sees gender or age."""
    numerical, categorical = get_feature_columns(train)
    keep = [[c for c in columns if c not in GROUPS] for columns in (numerical, categorical)]
    return build_full_pipeline(clone(pipeline.named_steps["classifier"]), *keep).fit(
        train[keep[0] + keep[1]], train[TARGET_COLUMN]
    )


# --- نمودار مقایسه گروه‌ها ---
def plot_groups(tables: dict[str, pd.DataFrame], path: Path) -> None:
    metrics = {"selection_rate": "contacted", "recall": "churners found", "false_positive_rate": "contacted without need"}
    titles = {"cost_threshold": "cost threshold", "top_30_percent": "top 30% only"}
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.2), constrained_layout=True, sharey=True)
    for row, (rule, table) in zip(axes, tables.items()):
        for ax, (attribute, names) in zip(row, GROUPS.items()):
            for offset, color, name in zip((-0.2, 0.2), (ORANGE, BLUE), names.values()):
                values = table[(table["attribute"] == attribute) & (table["group"] == name)].iloc[0]
                bars = ax.bar(np.arange(3) + offset, [values[m] for m in metrics], width=0.37, color=color, label=name)
                ax.bar_label(bars, fmt=lambda value: f"{value:.0%}", fontsize=8, color=INK, padding=2)
            ax.set_xticks(range(3), metrics.values(), fontsize=9)
            ax.set_ylim(0, 1.12)
            ax.set_yticks([0, 0.5, 1], ["0%", "50%", "100%"])
            ax.set_title(f"{' vs '.join(names.values())}: {titles[rule]}", fontsize=10, color=INK, pad=20)
            ax.legend(frameon=False, fontsize=8, ncols=2, loc="lower right", bbox_to_anchor=(1, 0.98), borderaxespad=0)
            ax.grid(axis="y", color=GRID, lw=0.8)
            ax.spines[["top", "right"]].set_visible(False)
            ax.spines[["left", "bottom"]].set_color(GRID)
            ax.tick_params(colors=INK, length=0)
            ax.set_axisbelow(True)
    fig.savefig(path, dpi=140)
    plt.close(fig)


# --- اجرای کامل بررسی عدالت ---
def run_fairness_audit(output_dir: str | Path = ".") -> dict[str, pd.DataFrame]:
    output_dir = Path(output_dir)
    reports_dir, figures_dir = output_dir / "reports", output_dir / "reports" / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    train, val, test = (
        pd.read_csv(output_dir / "data" / "processed" / f"{name}.csv") for name in ("train", "val", "test")
    )
    artifact = load_model(output_dir / "models/churn_pipeline.joblib", output_dir / "models/model_metadata.joblib")
    proba = artifact.pipeline.predict_proba(test[REQUIRED_INPUT_COLUMNS])[:, 1]

    # مدل بدون جنسیت و سن؛ آستانه مثل مدل اصلی از داده اعتبارسنجی می‌آید
    blind = fit_without_sensitive_columns(artifact.pipeline, train)
    blind_threshold, _ = find_optimal_threshold(
        val[TARGET_COLUMN].to_numpy(), blind.predict_proba(val[REQUIRED_INPUT_COLUMNS])[:, 1])
    blind_proba = blind.predict_proba(test[REQUIRED_INPUT_COLUMNS])[:, 1]

    groups, differences = [], []
    for model, scores, threshold in (
        ("final_model", proba, artifact.threshold), ("without_gender_and_age", blind_proba, blind_threshold),
    ):
        for rule, contacted in (
            ("cost_threshold", scores >= threshold), ("top_30_percent", contact_top_share(scores)),
        ):
            labels = {"model": model, "rule": rule}
            groups.append(audit_groups(test, scores, contacted).assign(**labels))
            differences.append(group_differences(test, scores, contacted).assign(**labels))

    y_test = test[TARGET_COLUMN].to_numpy()
    change, lower, upper = paired_bootstrap_difference(y_test, blind_proba, proba)
    first = ["model", "rule"]
    results = {name: pd.concat(parts).set_index(first).reset_index()
               for name, parts in (("fairness_groups", groups), ("fairness_differences", differences))}
    results["fairness_without_sensitive_columns"] = pd.DataFrame([{
        "threshold": blind_threshold, "roc_auc": roc_auc_score(y_test, blind_proba),
        "roc_auc_change": change, "ci_lower": lower, "ci_upper": upper,
    }])
    for name, table in results.items():
        table.to_csv(reports_dir / f"{name}.csv", index=False)
        logger.info("%s\n%s", name, table.round(4).to_string(index=False))

    final = results["fairness_groups"].query("model == 'final_model'")
    plot_groups({rule: final[final["rule"] == rule] for rule in ("cost_threshold", "top_30_percent")},
                figures_dir / "fairness_groups.png")
    return results


# --- اجرا از خط فرمان ---
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description="Fairness audit of the final model")
    parser.add_argument("--output-dir", type=str, default=".")
    run_fairness_audit(parser.parse_args().output_dir)
