"""
segments.py
===========
The model says WHO is likely to leave. Segments say WHAT to offer them.

K-Means groups customers by two numbers every company knows: how long the
customer has stayed (`tenure`) and how much they pay (`MonthlyCharges`).
`Churn` is never used to build the groups, only to describe them afterwards.

    1. Compare 2 to 7 groups on the training set: silhouette and stability
    2. Fit the chosen number of groups on the training set
    3. Describe each group and check the same pattern on the test set

The offers are suggestions that follow from each group's profile. Nobody has
tested them on real customers yet.

Usage
-----
    python -m src.segments
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from src.data import RANDOM_SEED, TARGET_COLUMN

logger = logging.getLogger(__name__)

SEGMENT_COLUMNS = ["tenure", "MonthlyCharges"]
SEGMENT_NAMES = ("new_high_bill", "new_low_bill", "loyal_high_bill", "loyal_low_bill")
N_SEGMENTS = len(SEGMENT_NAMES)
OFFERS = {
    "new_high_bill": "One-year contract with a discount, plus free tech support in the first months",
    "new_low_bill": "Cheap contact: welcome message and help with automatic payment",
    "loyal_high_bill": "Loyalty reward and a bill review to find a better-fitting plan",
    "loyal_low_bill": "No retention offer needed; keep the service simple",
}
COLORS = {"new_high_bill": "#eb6834", "new_low_bill": "#eda100",
          "loyal_high_bill": "#2a78d6", "loyal_low_bill": "#1baf7a"}
INK, GRID = "#52514e", "#e1e0d9"


# --- استانداردسازی دو ستون و ساخت خوشه‌ها ---
def build_kmeans(n_segments: int = N_SEGMENTS, random_state: int = RANDOM_SEED) -> Pipeline:
    """Scaling matters: otherwise dollars would count more than months."""
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), KMeans(n_segments, n_init=10, random_state=random_state))


# --- نام‌گذاری خوشه‌ها از روی مرکز آن‌ها ---
def name_centers(centers: pd.DataFrame) -> list[str]:
    """
    K-Means numbers its groups in an arbitrary order. The two centres with the
    highest bill are "high_bill"; inside each pair the longer tenure is "loyal".
    """
    by_bill = centers["MonthlyCharges"].sort_values(ascending=False).index
    names = {}
    for pair, bill in ((by_bill[:2], "high_bill"), (by_bill[2:], "low_bill")):
        newer, older = centers.loc[pair, "tenure"].sort_values().index
        names[newer], names[older] = f"new_{bill}", f"loyal_{bill}"
    return [names[i] for i in range(len(centers))]


class CustomerSegments:
    """Four named customer groups learned from the training set."""

    def fit(self, train: pd.DataFrame) -> "CustomerSegments":
        self.pipeline_ = build_kmeans().fit(train[SEGMENT_COLUMNS])
        scaler, kmeans = self.pipeline_[1], self.pipeline_[2]
        self.centers_ = pd.DataFrame(scaler.inverse_transform(kmeans.cluster_centers_), columns=SEGMENT_COLUMNS)
        self.names_ = name_centers(self.centers_)
        return self

    def predict(self, customers: pd.DataFrame) -> np.ndarray:
        return np.array(self.names_)[self.pipeline_.predict(customers[SEGMENT_COLUMNS])]


# --- انتخاب تعداد خوشه با کیفیت تفکیک و پایداری ---
def compare_segment_counts(
    train: pd.DataFrame, counts=range(2, 8), n_repeats: int = 20, random_state: int = RANDOM_SEED,
) -> pd.DataFrame:
    """
    silhouette: how well separated the groups are (1 is best).
    stability:  refit on resampled customers and compare the groups with the
                original ones (adjusted Rand index; 1 means identical).
    """
    X, rng = train[SEGMENT_COLUMNS], np.random.default_rng(random_state)
    rows = []
    for k in counts:
        model = build_kmeans(k).fit(X)
        labels, scaled = model.predict(X), model[:-1].transform(X)
        agreement = [
            adjusted_rand_score(labels, build_kmeans(k, seed).fit(X.iloc[rng.integers(0, len(X), len(X))]).predict(X))
            for seed in range(n_repeats)
        ]
        rows.append({
            "segments": k, "inertia": model[-1].inertia_, "silhouette": silhouette_score(scaled, labels),
            "stability_mean": np.mean(agreement), "stability_min": np.min(agreement),
        })
    return pd.DataFrame(rows)


# --- مشخصات هر گروه؛ ریزش فقط برای توصیف به کار می‌رود ---
def describe_segments(customers: pd.DataFrame, segments: np.ndarray) -> pd.DataFrame:
    frame = customers.assign(
        segment=segments,
        month_to_month=customers["Contract"] == "Month-to-month",
        fiber=customers["InternetService"] == "Fiber optic",
        # درآمد ماهانه‌ای که با رفتن ریزشی‌ها از دست رفته
        lost_revenue=customers["MonthlyCharges"] * customers[TARGET_COLUMN],
    )
    table = frame.groupby("segment").agg(
        customers=("segment", "size"), median_tenure=("tenure", "median"),
        median_monthly_charge=("MonthlyCharges", "median"), month_to_month_share=("month_to_month", "mean"),
        fiber_share=("fiber", "mean"), churn_rate=(TARGET_COLUMN, "mean"), lost_monthly_revenue=("lost_revenue", "sum"),
    ).reindex(SEGMENT_NAMES)
    table.insert(1, "customer_share", table["customers"] / table["customers"].sum())
    table["share_of_churners"] = table["customers"] * table["churn_rate"] / customers[TARGET_COLUMN].sum()
    table["share_of_lost_revenue"] = table["lost_monthly_revenue"] / table["lost_monthly_revenue"].sum()
    return table.reset_index()


# --- نمودار گروه‌ها ---
def plot_segments(train: pd.DataFrame, model: CustomerSegments, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    segments = model.predict(train)
    fig, ax = plt.subplots(figsize=(8, 5))
    for name in SEGMENT_NAMES:
        rows = train[segments == name]
        ax.scatter(rows["tenure"], rows["MonthlyCharges"], s=9, alpha=0.45, color=COLORS[name], linewidths=0)
    for name, center in zip(model.names_, model.centers_.itertuples(index=False)):
        churn = train.loc[segments == name, TARGET_COLUMN].mean()
        ax.text(center.tenure, center.MonthlyCharges, f"{name.replace('_', ' ')}\n{churn:.0%} churn",
                ha="center", va="center", color=INK, fontsize=10, fontweight="bold",
                bbox={"boxstyle": "round,pad=0.4", "facecolor": "white", "edgecolor": COLORS[name], "linewidth": 1.8})
    ax.set(xlabel="months since the customer joined", ylabel="monthly charge ($)")
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# --- اجرای کامل تحلیل ---
def run(output_dir: str | Path = ".") -> None:
    root = Path(output_dir)
    train, test = (pd.read_csv(root / "data" / "processed" / f"{name}.csv") for name in ("train", "test"))
    reports, figures = root / "reports", root / "reports" / "figures"
    figures.mkdir(parents=True, exist_ok=True)

    counts = compare_segment_counts(train)
    counts.to_csv(reports / "segment_count_comparison.csv", index=False)
    logger.info("\n%s", counts.round(3).to_string(index=False))

    model = CustomerSegments().fit(train)
    profiles = pd.concat([
        describe_segments(frame, model.predict(frame)).assign(split=name)
        for name, frame in (("train", train), ("test", test))
    ])
    profiles.to_csv(reports / "segment_profiles.csv", index=False)
    logger.info("\n%s", profiles.round(3).to_string(index=False))
    plot_segments(train, model, figures / "customer_segments.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Group customers with K-Means")
    parser.add_argument("--output-dir", default=".", help="Project folder with data/ and reports/")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    run(parser.parse_args().output_dir)
