"""
train_deep.py
=============
Trains the neural networks in src/deep_models.py and compares them with the
classical models on exactly the same frozen splits as src/train.py.

    1. Train the five architectures, score them on the validation set
    2. 5-fold cross-validation on the training set (same folds as train.py)
    3. Tune the two best architectures with RandomizedSearchCV
    4. Compare loss functions for imbalanced classes (BCE, weighted, focal)
    5. Repeat the best network with several random seeds
    6. Soft-voting ensemble: logistic regression + gradient boosting + network
    7. Choose each model's threshold on validation, then evaluate on test
    8. Permutation importance, figures, saved deep pipeline

The best network is chosen by cross-validation on the training set. Test
results are reported, never used to choose anything.

Usage
-----
    python -m src.train        # creates data/processed (needed once)
    python -m src.train_deep
"""
from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.ensemble import VotingClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score

from src.data import RANDOM_SEED, TARGET_COLUMN, get_feature_columns
from src.deep_models import LOSSES, get_deep_models
from src.evaluate import (
    DEFAULT_FN_COST, DEFAULT_FP_COST, evaluate_at_threshold, find_optimal_threshold,
    paired_bootstrap_difference, permutation_importance_report,
)
from src.features import build_full_pipeline
from src.train import PARAM_GRIDS, compare_models, get_candidate_models, tune_finalist

logger = logging.getLogger(__name__)

# --- تنظیمات آزمایش‌های یادگیری عمیق ---
N_JOBS = 8  # each worker process loads PyTorch, so all cores would need a lot of memory
CLASSICAL_FINALISTS = ("logistic_regression", "gradient_boosting")
SEEDS = (0, 1, 2, 3, 4)
DEEP_PARAM_GRID = {
    "hidden_size": [16, 32, 64, 128],
    "dropout": [0.1, 0.3, 0.5],
    "learning_rate": [3e-4, 1e-3, 3e-3],
    "weight_decay": [0.0, 1e-4, 1e-3, 1e-2],
    "batch_size": [32, 64, 128],
}

BLUE, ORANGE, INK, GRID = "#257de0", "#f47230", "#444444", "#e4e4e4"


# --- خواندن همان تقسیم داده‌های ذخیره‌شده ---
def load_splits(processed_dir: Path) -> dict:
    """Load the frozen train/val/test files written by src/train.py."""
    missing = [name for name in ("train", "val", "test") if not (processed_dir / f"{name}.csv").exists()]
    if missing:
        raise FileNotFoundError(f"Missing splits {missing} in {processed_dir}. Run `python -m src.train` first.")

    frames = {name: pd.read_csv(processed_dir / f"{name}.csv") for name in ("train", "val", "test")}
    numerical, categorical = get_feature_columns(frames["train"])
    splits = {"numerical": numerical, "categorical": categorical}
    for name, frame in frames.items():
        splits[f"X_{name}"] = frame[numerical + categorical]
        splits[f"y_{name}"] = frame[TARGET_COLUMN].to_numpy()
    return splits


# --- اعتبارسنجی متقاطع با بخش‌بندی یکسان برای همه مدل‌ها ---
def cross_validate_models(models: dict, splits: dict, n_jobs: int = N_JOBS) -> pd.DataFrame:
    """ROC-AUC of every model on the same five folds of the training set."""
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    rows = []
    for name, estimator in models.items():
        pipeline = build_full_pipeline(clone(estimator), splits["numerical"], splits["categorical"])
        scores = cross_val_score(
            pipeline, splits["X_train"], splits["y_train"], cv=folds, scoring="roc_auc",
            n_jobs=n_jobs, error_score="raise",
        )
        rows.append({"model": name, "cv_roc_auc_mean": scores.mean(), "cv_roc_auc_std": scores.std()})
        logger.info("%-28s | CV ROC-AUC=%.4f +/- %.4f", name, scores.mean(), scores.std())
    return pd.DataFrame(rows).sort_values("cv_roc_auc_mean", ascending=False).reset_index(drop=True)


# --- آموزش یک نسخه از شبکه با تنظیمات متفاوت ---
def _validation_metrics(estimator, splits: dict, **changed_params):
    """Fit a copy of the network with changed settings, score it on validation."""
    pipeline = build_full_pipeline(
        clone(estimator).set_params(**changed_params), splits["numerical"], splits["categorical"]
    ).fit(splits["X_train"], splits["y_train"])
    return evaluate_at_threshold(splits["y_val"], pipeline.predict_proba(splits["X_val"])[:, 1])


# --- مقایسه توابع خطا برای داده نامتوازن ---
def compare_losses(estimator, splits: dict, n_jobs: int = N_JOBS) -> pd.DataFrame:
    """Same network, three losses, validation set at threshold 0.5."""
    results = Parallel(n_jobs=n_jobs)(delayed(_validation_metrics)(estimator, splits, loss=loss) for loss in LOSSES)
    return pd.DataFrame([{
        "loss": loss, "val_roc_auc": m.roc_auc, "val_pr_auc": m.pr_auc,
        "val_precision_at_0.5": m.precision, "val_recall_at_0.5": m.recall, "val_brier": m.brier,
    } for loss, m in zip(LOSSES, results)])


# --- بررسی اثر بذر تصادفی بر نتیجه شبکه ---
def seed_stability(estimator, splits: dict, seeds=SEEDS, n_jobs: int = N_JOBS) -> pd.DataFrame:
    """A network starts from random weights; how much does luck matter?"""
    results = Parallel(n_jobs=n_jobs)(
        delayed(_validation_metrics)(estimator, splits, random_state=seed) for seed in seeds
    )
    return pd.DataFrame([
        {"seed": seed, "val_roc_auc": m.roc_auc, "val_pr_auc": m.pr_auc} for seed, m in zip(seeds, results)
    ])


# --- انتخاب آستانه روی اعتبارسنجی و ارزیابی روی آزمون ---
def evaluate_on_test(pipelines: dict, splits: dict, reference: str = "logistic_regression") -> pd.DataFrame:
    """Freeze each model's cost-optimal threshold on validation, then score
    the test set once. ROC-AUC differences are measured against `reference`."""
    y_test = splits["y_test"]
    reference_proba = pipelines[reference].predict_proba(splits["X_test"])[:, 1]

    rows = []
    for name, pipeline in pipelines.items():
        threshold, _ = find_optimal_threshold(splits["y_val"], pipeline.predict_proba(splits["X_val"])[:, 1])
        proba = pipeline.predict_proba(splits["X_test"])[:, 1]
        m = evaluate_at_threshold(y_test, proba, threshold=threshold)
        difference, lower, upper = paired_bootstrap_difference(y_test, proba, reference_proba)
        rows.append({
            "model": name, "threshold": threshold, "roc_auc": m.roc_auc, "pr_auc": m.pr_auc, "brier": m.brier,
            "precision": m.precision, "recall": m.recall, "fp": m.fp, "fn": m.fn,
            "expected_cost": m.fn * DEFAULT_FN_COST + m.fp * DEFAULT_FP_COST,
            "roc_auc_diff_vs_reference": difference, "diff_ci_lower": lower, "diff_ci_upper": upper,
        })
    return pd.DataFrame(rows)


# --- رسم نمودارها ---
def _clean_axes(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.tick_params(colors=INK, length=0)
    ax.set_axisbelow(True)


def plot_learning_curves(fitted: dict, path: Path) -> None:
    """Training loss against the loss on the rows held out for early stopping."""
    fig, axes = plt.subplots(1, len(fitted), figsize=(3 * len(fitted), 3.2), constrained_layout=True)
    for ax, (name, pipeline) in zip(axes, fitted.items()):
        classifier = pipeline.named_steps["classifier"]
        history = pd.DataFrame(classifier.history_)
        ax.plot(history["epoch"], history["train_loss"], color=BLUE, lw=2, label="training rows")
        ax.plot(history["epoch"], history["early_stop_loss"], color=ORANGE, lw=2, label="early-stopping rows")
        ax.axvline(classifier.best_epoch_, color=INK, lw=1, ls=":", label="best epoch (kept)")
        ax.set_title(name, fontsize=11, color=INK)
        ax.set_xlabel("epoch", color=INK)
        ax.grid(axis="y", color=GRID, lw=0.8)
        _clean_axes(ax)
    axes[0].set_ylabel("loss", color=INK)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=3, frameon=False)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_cv_comparison(cv_table: pd.DataFrame, path: Path) -> None:
    """Mean CV ROC-AUC with one standard deviation, deep against classical."""
    table = cv_table.sort_values("cv_roc_auc_mean").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(table) + 1.4), constrained_layout=True)
    for family, color, marker in (("classical", BLUE, "o"), ("deep learning", ORANGE, "s"), ("ensemble", INK, "D")):
        rows = table[table["family"] == family]
        ax.errorbar(rows["cv_roc_auc_mean"], rows.index, xerr=rows["cv_roc_auc_std"],
                    fmt=marker, ms=8, lw=2, color=color, label=family)
    for i, row in table.iterrows():
        ax.annotate(f"{row['cv_roc_auc_mean']:.4f}", (row["cv_roc_auc_mean"], i), xytext=(0, 7),
                    textcoords="offset points", ha="center", fontsize=8, color=INK)
    ax.set_yticks(table.index, table["model"])
    ax.set_ylim(-0.6, len(table) - 0.3)
    ax.set_xlabel("5-fold CV ROC-AUC on the training set (mean ± 1 std)", color=INK)
    ax.grid(axis="x", color=GRID, lw=0.8)
    _clean_axes(ax)
    fig.legend(loc="outside upper center", ncol=3, frameon=False)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_importance(importance: pd.DataFrame, path: Path, top_n: int = 10) -> None:
    """Do the network and logistic regression rely on the same columns?"""
    table = importance.head(top_n).iloc[::-1].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    ax.barh(table.index + 0.2, table["deep_importance"], height=0.36, color=ORANGE, label="best neural network")
    ax.barh(table.index - 0.2, table["logistic_importance"], height=0.36, color=BLUE, label="logistic regression")
    ax.set_yticks(table.index, table["feature"])
    ax.set_xlabel("drop in validation ROC-AUC when the column is shuffled", color=INK)
    ax.grid(axis="x", color=GRID, lw=0.8)
    _clean_axes(ax)
    ax.legend(loc="lower right", frameon=False)
    fig.savefig(path, dpi=140)
    plt.close(fig)


# --- اجرای کامل آزمایش‌های یادگیری عمیق ---
def run_deep_training(output_dir: str = ".") -> None:
    output_dir = Path(output_dir)
    models_dir, reports_dir = output_dir / "models", output_dir / "reports"
    figures_dir = reports_dir / "figures"
    for directory in (models_dir, figures_dir):
        directory.mkdir(parents=True, exist_ok=True)

    splits = load_splits(output_dir / "data" / "processed")
    X_train, y_train, X_val, y_val = (splits[k] for k in ("X_train", "y_train", "X_val", "y_val"))
    columns = (splits["numerical"], splits["categorical"])

    # --- ۱. آموزش پنج معماری و ارزیابی روی اعتبارسنجی ---
    deep_models = get_deep_models()
    comparison, fitted = compare_models(deep_models, X_train, y_train, X_val, y_val, *columns)
    comparison["best_epoch"] = [fitted[m].named_steps["classifier"].best_epoch_ for m in comparison["model"]]
    comparison.to_csv(reports_dir / "deep_model_comparison.csv", index=False)
    plot_learning_curves(fitted, figures_dir / "deep_learning_curves.png")

    # --- ۲. اعتبارسنجی متقاطع پنج معماری ---
    deep_cv = cross_validate_models(deep_models, splits)

    # --- ۳. تنظیم دو معماری برتر و مدل‌های کلاسیک ---
    tuned = {}
    for name in CLASSICAL_FINALISTS:
        tuned[name] = tune_finalist(
            name, get_candidate_models()[name], PARAM_GRIDS[name], X_train, y_train, *columns, n_jobs=N_JOBS
        )
    deep_finalists = list(deep_cv["model"][:2])
    for name in deep_finalists:
        tuned[name] = tune_finalist(
            name, deep_models[name], DEEP_PARAM_GRID, X_train, y_train, *columns, n_jobs=N_JOBS
        )
    best_deep = max(deep_finalists, key=lambda name: tuned[name].best_score_)
    best_network = tuned[best_deep].best_estimator_.named_steps["classifier"]
    logger.info("Best network: %s", best_deep)

    # --- ۴ و ۵. توابع خطا و پایداری نسبت به بذر تصادفی ---
    compare_losses(best_network, splits).to_csv(reports_dir / "deep_loss_comparison.csv", index=False)
    stability = seed_stability(best_network, splits)
    stability.to_csv(reports_dir / "deep_seed_stability.csv", index=False)
    logger.info("Validation ROC-AUC over %d seeds: %.4f +/- %.4f",
                len(stability), stability["val_roc_auc"].mean(), stability["val_roc_auc"].std())

    # --- ۶. ترکیب مدل‌ها با میانگین احتمال (Soft Voting) ---
    members = [*CLASSICAL_FINALISTS, best_deep]
    ensemble = VotingClassifier(
        [(name, clone(tuned[name].best_estimator_.named_steps["classifier"])) for name in members], voting="soft"
    )
    ensemble_cv = cross_validate_models({"ensemble": ensemble}, splits)
    ensemble_pipeline = build_full_pipeline(ensemble, *columns).fit(X_train, y_train)

    # جدول مشترک اعتبارسنجی متقاطع
    tuned_rows = pd.DataFrame([{
        "model": f"{name} (tuned)",
        "cv_roc_auc_mean": search.best_score_,
        "cv_roc_auc_std": search.cv_results_["std_test_score"][search.best_index_],
        "family": "classical" if name in CLASSICAL_FINALISTS else "deep learning",
        "best_params": json.dumps({k.removeprefix("classifier__"): v for k, v in search.best_params_.items()}),
    } for name, search in tuned.items()])
    cv_table = pd.concat(
        [tuned_rows, deep_cv.assign(family="deep learning"), ensemble_cv.assign(family="ensemble")], ignore_index=True
    ).sort_values("cv_roc_auc_mean", ascending=False)
    cv_table.to_csv(reports_dir / "deep_cv_comparison.csv", index=False)
    plot_cv_comparison(cv_table, figures_dir / "deep_vs_classical_cv.png")

    # --- ۷. ارزیابی نهایی روی مجموعه آزمون ---
    final_pipelines = {name: tuned[name].best_estimator_ for name in members}
    final_pipelines["ensemble"] = ensemble_pipeline
    test_table = evaluate_on_test(final_pipelines, splits)
    test_table.to_csv(reports_dir / "deep_test_comparison.csv", index=False)
    logger.info("\n%s", test_table.to_string(index=False))

    # --- ۸. مقایسه اهمیت ویژگی‌ها در شبکه و رگرسیون لجستیک ---
    deep_pipeline = final_pipelines[best_deep]
    importance = permutation_importance_report(deep_pipeline, X_val, y_val)
    logistic = permutation_importance_report(final_pipelines["logistic_regression"], X_val, y_val)
    importance = importance.rename(
        columns={"importance_mean": "deep_importance", "importance_std": "deep_std"}
    ).merge(
        logistic.rename(columns={"importance_mean": "logistic_importance", "importance_std": "logistic_std"}),
        on="feature",
    )
    importance.to_csv(reports_dir / "deep_permutation_importance.csv", index=False)
    plot_importance(importance, figures_dir / "deep_permutation_importance.png")

    # --- ۹. ذخیره بهترین شبکه به همان قالب مدل اصلی ---
    row = test_table.set_index("model").loc[best_deep]
    now = datetime.now(timezone.utc)
    joblib.dump(deep_pipeline, models_dir / "deep_churn_pipeline.joblib")
    joblib.dump({
        "model_version": f"{best_deep}-v1-{now.strftime('%Y%m%d%H%M%S')}",
        "trained_at": now.isoformat(),
        "threshold": float(row["threshold"]),
        "metrics_at_threshold": {k: float(v) for k, v in row.items()},
        "model_family": best_deep,
        "random_seed": RANDOM_SEED,
    }, models_dir / "deep_model_metadata.joblib")
    logger.info("Deep learning reports saved to %s", reports_dir)


# --- اجرا از خط فرمان ---
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train and compare the neural networks")
    parser.add_argument("--output-dir", type=str, default=".")
    run_deep_training(parser.parse_args().output_dir)
