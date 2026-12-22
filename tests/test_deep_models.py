"""
Tests for the neural networks (src/deep_models.py, src/train_deep.py).

The leakage checks reuse the deliberately shifted data and the independent
pandas statistics from tests/test_leakage.py.
"""
import joblib
import numpy as np
import pytest
import torch
import torch.nn.functional as F
from sklearn.base import clone
from sklearn.metrics import roc_auc_score

from src.deep_models import ARCHITECTURES, TorchChurnClassifier, focal_loss, get_deep_models
from src.evaluate import paired_bootstrap_difference
from src.features import build_full_pipeline
from src.train import compare_models
from src.train_deep import load_splits
from tests.test_leakage import _learned_only_from_train, shifted_splits  # noqa: F401 (pytest fixture)


# --- شبکه کوچک و سریع برای آزمون‌ها ---
def _quick(architecture="mlp", **params):
    settings = {"hidden_size": 16, "max_epochs": 5, "patience": 5, **params}
    return TorchChurnClassifier(architecture=architecture, **settings)


# --- داده ساده‌ای که رابطه آن غیرخطی است ---
@pytest.fixture(scope="module")
def nonlinear_data():
    """Label depends on the product of two columns; a linear model scores ~0.5."""
    X = np.random.default_rng(0).normal(size=(1500, 6))
    return X, (X[:, 0] * X[:, 1] > 0).astype(int)


# --- بررسی خروجی معتبر برای هر پنج معماری ---
@pytest.mark.parametrize("architecture", sorted(ARCHITECTURES))
def test_every_architecture_works_inside_the_pipeline(shifted_splits, architecture):  # noqa: F811
    s = shifted_splits
    pipeline = build_full_pipeline(_quick(architecture), s["num_cols"], s["cat_cols"])
    pipeline.fit(s["X_train"], s["y_train"])
    proba = pipeline.predict_proba(s["X_test"])
    assert proba.shape == (len(s["X_test"]), 2)
    assert ((proba >= 0) & (proba <= 1)).all()
    np.testing.assert_allclose(proba.sum(axis=1), 1)


# --- بررسی توانایی یادگیری رابطه غیرخطی ---
@pytest.mark.parametrize("architecture", sorted(ARCHITECTURES))
def test_networks_learn_a_nonlinear_pattern(nonlinear_data, architecture):
    X, y = nonlinear_data
    model = TorchChurnClassifier(architecture=architecture, learning_rate=3e-3, dropout=0.1).fit(X[:1000], y[:1000])
    assert roc_auc_score(y[1000:], model.predict_proba(X[1000:])[:, 1]) > 0.85


# --- تکرارپذیری نتیجه با بذر یکسان ---
def test_same_seed_gives_same_result_and_other_seed_does_not(nonlinear_data):
    X, y = nonlinear_data
    first = _quick(random_state=1).fit(X, y).predict_proba(X)
    np.testing.assert_array_equal(first, _quick(random_state=1).fit(X, y).predict_proba(X))
    assert not np.array_equal(first, _quick(random_state=2).fit(X, y).predict_proba(X))


# --- دست نخوردن تنظیمات سراسری PyTorch ---
def test_fit_does_not_change_global_torch_state(nonlinear_data):
    X, y = nonlinear_data
    state, threads = torch.get_rng_state(), torch.get_num_threads()
    _quick().fit(X, y)
    assert torch.equal(state, torch.get_rng_state())
    assert torch.get_num_threads() == threads


# --- نگه داشتن بهترین وزن‌ها و توقف زودهنگام ---
def test_early_stopping_stops_and_keeps_the_best_epoch(nonlinear_data):
    X, y = nonlinear_data
    noise_labels = np.random.default_rng(1).integers(0, 2, len(y))
    model = _quick(max_epochs=100, patience=3).fit(X, noise_labels)
    scores = [h["early_stop_roc_auc"] for h in model.history_]
    assert len(scores) == model.best_epoch_ + 3 < 100
    assert scores[model.best_epoch_ - 1] == max(scores)


# --- بررسی نشت داده در مسیر واقعی آموزش ---
def test_deep_pipeline_learns_preprocessing_from_train_only(shifted_splits):  # noqa: F811
    s = shifted_splits
    _, fitted = compare_models(
        {"mlp": _quick()}, s["X_train"], s["y_train"], s["X_val"], s["y_val"], s["num_cols"], s["cat_cols"]
    )
    assert _learned_only_from_train(fitted["mlp"], s["X_train"], s["X_val"])


# --- مستقل بودن پیش‌بینی هر مشتری از بقیه دسته ---
@pytest.mark.parametrize("architecture", ["mlp", "resnet"])
def test_batchnorm_does_not_use_the_scored_batch(shifted_splits, architecture):  # noqa: F811
    """BatchNorm left in training mode would normalise with the rows being scored."""
    s = shifted_splits
    pipeline = build_full_pipeline(_quick(architecture), s["num_cols"], s["cat_cols"])
    pipeline.fit(s["X_train"], s["y_train"])
    batch = s["X_test"].iloc[:20]
    alone = [pipeline.predict_proba(batch.iloc[[i]])[0, 1] for i in range(len(batch))]
    np.testing.assert_allclose(pipeline.predict_proba(batch)[:, 1], alone, atol=1e-5)


# --- بررسی توابع خطا ---
def test_focal_loss_with_zero_gamma_is_cross_entropy():
    logits, targets = torch.tensor([-2.0, 0.5, 3.0]), torch.tensor([0.0, 1.0, 0.0])
    assert torch.isclose(focal_loss(logits, targets, gamma=0), F.binary_cross_entropy_with_logits(logits, targets))
    assert focal_loss(logits, targets, gamma=2) < focal_loss(logits, targets, gamma=0)


def test_weighted_loss_raises_predicted_churn(shifted_splits):  # noqa: F811
    s = shifted_splits
    mean_proba = {}
    for loss in ("bce", "weighted_bce"):
        pipeline = build_full_pipeline(_quick(loss=loss), s["num_cols"], s["cat_cols"])
        mean_proba[loss] = pipeline.fit(s["X_train"], s["y_train"]).predict_proba(s["X_test"])[:, 1].mean()
    assert mean_proba["weighted_bce"] > mean_proba["bce"]


# --- پیام خطای روشن برای ورودی نادرست ---
@pytest.mark.parametrize("params", [{"architecture": "transformer"}, {"loss": "hinge"}])
def test_unknown_options_are_rejected(nonlinear_data, params):
    with pytest.raises(ValueError, match="Unknown"):
        TorchChurnClassifier(**params).fit(*nonlinear_data)


def test_load_splits_explains_what_to_run_first(tmp_path):
    with pytest.raises(FileNotFoundError, match="src.train"):
        load_splits(tmp_path)


# --- سازگاری با scikit-learn و ذخیره‌سازی ---
def test_clone_and_save_load_keep_the_model(nonlinear_data, tmp_path):
    X, y = nonlinear_data
    model = _quick("autoencoder", dropout=0.2)
    assert clone(model).get_params() == model.get_params()
    model.fit(X, y)
    joblib.dump(model, tmp_path / "model.joblib")
    np.testing.assert_array_equal(joblib.load(tmp_path / "model.joblib").predict_proba(X), model.predict_proba(X))
    assert set(get_deep_models()) == set(ARCHITECTURES)


# --- بررسی فاصله اطمینان اختلاف دو مدل ---
def test_paired_bootstrap_separates_equal_and_better_models():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 400)
    good, random_guess = y + rng.normal(0, 0.5, 400), rng.random(400)
    assert paired_bootstrap_difference(y, good, good, n_bootstrap=100) == (0.0, 0.0, 0.0)
    difference, lower, upper = paired_bootstrap_difference(y, good, random_guess, n_bootstrap=100)
    assert 0 < lower < difference < upper
