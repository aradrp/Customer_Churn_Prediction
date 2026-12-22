"""
deep_models.py
==============
Five small, readable neural networks for churn prediction (PyTorch), wrapped
in one scikit-learn compatible classifier.

Because `TorchChurnClassifier` follows the scikit-learn API (fit /
predict_proba / get_params), it is used as the last step of the same
leakage-safe Pipeline as the classical models. Cross-validation, tuning,
threshold selection and permutation importance therefore work unchanged.

Architectures
-------------
mlp          : plain feed-forward network with two hidden layers
wide_deep    : linear model + MLP, their outputs are added
resnet       : MLP with skip connections (residual blocks)
cnn1d        : 1D convolutions sliding over the feature vector
autoencoder  : learns a compressed code of the customer that must both
               rebuild the input and predict churn
"""
from __future__ import annotations

import copy
from contextlib import contextmanager

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.utils.validation import check_is_fitted
from torch import nn


# --- شبکه پرسپترون چندلایه (MLP) ---
class MLP(nn.Module):
    """input -> hidden -> hidden/2 -> one churn score (logit)."""

    def __init__(self, n_features: int, hidden_size: int, dropout: float):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(n_features, hidden_size),
            nn.BatchNorm1d(hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, 1),
        )

    def forward(self, x):
        return self.layers(x).squeeze(1)


# --- شبکه Wide & Deep: جمع مدل خطی و شبکه عمیق ---
class WideDeep(nn.Module):
    """The wide part is logistic regression; the deep part is an MLP that
    only has to learn what the linear part misses."""

    def __init__(self, n_features: int, hidden_size: int, dropout: float):
        super().__init__()
        self.wide = nn.Linear(n_features, 1)
        self.deep = MLP(n_features, hidden_size, dropout)

    def forward(self, x):
        return self.wide(x).squeeze(1) + self.deep(x)


# --- بلوک باقیمانده با اتصال میان‌بر ---
class ResidualBlock(nn.Module):
    """output = input + correction, so gradients can flow through the sum."""

    def __init__(self, size: int, dropout: float):
        super().__init__()
        self.correction = nn.Sequential(
            nn.BatchNorm1d(size),
            nn.Linear(size, size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(size, size),
        )

    def forward(self, x):
        return x + self.correction(x)


# --- شبکه باقیمانده (ResNet) برای داده جدولی ---
class ResNet(nn.Module):
    def __init__(self, n_features: int, hidden_size: int, dropout: float):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(n_features, hidden_size),
            ResidualBlock(hidden_size, dropout),
            ResidualBlock(hidden_size, dropout),
            nn.ReLU(),
            nn.Linear(hidden_size, 1),
        )

    def forward(self, x):
        return self.layers(x).squeeze(1)


# --- شبکه پیچشی یک‌بعدی (1D-CNN) ---
class CNN1D(nn.Module):
    """Treats the feature vector as a short signal. The columns have no
    natural order, so this is a comparison point, not an ideal fit."""

    def __init__(self, n_features: int, hidden_size: int, dropout: float):
        super().__init__()
        self.convolutions = nn.Sequential(
            nn.Conv1d(1, 8, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(8, 16, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(16 * n_features, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 1),
        )

    def forward(self, x):
        return self.head(self.convolutions(x.unsqueeze(1))).squeeze(1)


# --- خودرمزگذار همراه با طبقه‌بند ---
class AutoencoderClassifier(nn.Module):
    """The encoder compresses the customer into a short code. The decoder
    rebuilds the input from it, the classifier predicts churn from it."""

    def __init__(self, n_features: int, hidden_size: int, dropout: float):
        super().__init__()
        code_size = max(hidden_size // 4, 2)
        self.encoder = nn.Sequential(
            nn.Linear(n_features, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, code_size),
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(code_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, n_features),
        )
        self.classifier = nn.Linear(code_size, 1)

    def forward(self, x):
        return self.classifier(self.encoder(x)).squeeze(1)

    def reconstruction_loss(self, x):
        return F.mse_loss(self.decoder(self.encoder(x)), x)


ARCHITECTURES = {
    "mlp": MLP,
    "wide_deep": WideDeep,
    "resnet": ResNet,
    "cnn1d": CNN1D,
    "autoencoder": AutoencoderClassifier,
}
LOSSES = ("bce", "weighted_bce", "focal")


# --- تابع خطای کانونی (Focal Loss) ---
def focal_loss(logits: torch.Tensor, targets: torch.Tensor, gamma: float = 2.0) -> torch.Tensor:
    """Cross-entropy that shrinks the weight of customers the network already
    classifies confidently. With gamma = 0 it is plain cross-entropy."""
    cross_entropy = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    probability_of_true_class = torch.exp(-cross_entropy)
    return ((1 - probability_of_true_class) ** gamma * cross_entropy).mean()


# --- تکرارپذیری: بذر ثابت بدون تغییر وضعیت سراسری ---
@contextmanager
def _reproducible(seed: int):
    """Seed PyTorch and use one CPU thread, then restore both settings.
    One thread is also faster than many for networks this small."""
    threads = torch.get_num_threads()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        torch.set_num_threads(1)
        try:
            yield
        finally:
            torch.set_num_threads(threads)


# --- طبقه‌بند سازگار با scikit-learn ---
class TorchChurnClassifier(ClassifierMixin, BaseEstimator):
    """
    Trains one of the networks above with Adam, mini-batches and early stopping.

    Early stopping needs data the network is not trained on. That data is
    split off from the rows given to `fit`, so the project's validation and
    test sets are never used to decide when to stop.

    Parameters
    ----------
    architecture : one of ARCHITECTURES
    loss : {"bce", "weighted_bce", "focal"}
        weighted_bce multiplies the loss of churners by (#stay / #churn).
    reconstruction_weight : weight of the rebuild error (autoencoder only)
    patience : stop after this many epochs without a better ROC-AUC
    """

    def __init__(
        self,
        architecture: str = "mlp",
        hidden_size: int = 64,
        dropout: float = 0.3,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-4,
        batch_size: int = 64,
        max_epochs: int = 100,
        patience: int = 12,
        loss: str = "bce",
        reconstruction_weight: float = 0.5,
        early_stopping_fraction: float = 0.15,
        random_state: int = 42,
    ):
        self.architecture = architecture
        self.hidden_size = hidden_size
        self.dropout = dropout
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.loss = loss
        self.reconstruction_weight = reconstruction_weight
        self.early_stopping_fraction = early_stopping_fraction
        self.random_state = random_state

    # --- تبدیل ورودی به تنسور ---
    @staticmethod
    def _to_tensor(X) -> torch.Tensor:
        if hasattr(X, "toarray"):  # OneHotEncoder may return a sparse matrix
            X = X.toarray()
        return torch.as_tensor(np.array(X, dtype=np.float32))

    # --- محاسبه خطای یک دسته ---
    def _batch_loss(self, X, y, churn_weight):
        logits = self.network_(X)
        if self.loss == "focal":
            loss = focal_loss(logits, y)
        else:
            loss = F.binary_cross_entropy_with_logits(
                logits, y, pos_weight=churn_weight if self.loss == "weighted_bce" else None
            )
        if self.architecture == "autoencoder":
            loss = loss + self.reconstruction_weight * self.network_.reconstruction_loss(X)
        return loss

    # --- آموزش شبکه با توقف زودهنگام ---
    def fit(self, X, y):
        if self.architecture not in ARCHITECTURES:
            raise ValueError(f"Unknown architecture '{self.architecture}', choose from {sorted(ARCHITECTURES)}")
        if self.loss not in LOSSES:
            raise ValueError(f"Unknown loss '{self.loss}', choose from {LOSSES}")

        y = np.asarray(y)
        self.classes_ = np.unique(y)
        if not np.array_equal(self.classes_, [0, 1]):
            raise ValueError(f"Expected binary labels 0/1, got classes {self.classes_}")

        X = self._to_tensor(X)
        self.n_features_in_ = X.shape[1]
        fit_rows, stop_rows = train_test_split(
            np.arange(len(y)), test_size=self.early_stopping_fraction, stratify=y, random_state=self.random_state
        )
        X_fit, y_fit = X[fit_rows], torch.as_tensor(y[fit_rows], dtype=torch.float32)
        X_stop, y_stop = X[stop_rows], y[stop_rows]
        churn_weight = (y_fit == 0).sum() / (y_fit == 1).sum()

        with _reproducible(self.random_state):
            self.network_ = ARCHITECTURES[self.architecture](self.n_features_in_, self.hidden_size, self.dropout)
            optimizer = torch.optim.Adam(
                self.network_.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay
            )
            self.history_ = []
            best_auc, best_weights = -np.inf, None

            for epoch in range(1, self.max_epochs + 1):
                # یک دور آموزش روی دسته‌های تصادفی
                self.network_.train()
                epoch_loss = 0.0
                for rows in torch.randperm(len(X_fit)).split(self.batch_size):
                    if len(rows) < 2:  # BatchNorm needs at least two rows
                        continue
                    optimizer.zero_grad()
                    loss = self._batch_loss(X_fit[rows], y_fit[rows], churn_weight)
                    loss.backward()
                    optimizer.step()
                    epoch_loss += loss.item() * len(rows)

                # سنجش روی داده‌های کنارگذاشته‌شده برای توقف زودهنگام
                self.network_.eval()
                with torch.no_grad():
                    stop_loss = self._batch_loss(X_stop, torch.as_tensor(y_stop, dtype=torch.float32), churn_weight)
                    stop_auc = roc_auc_score(y_stop, self.network_(X_stop).numpy())
                self.history_.append({
                    "epoch": epoch,
                    "train_loss": epoch_loss / len(X_fit),
                    "early_stop_loss": stop_loss.item(),
                    "early_stop_roc_auc": stop_auc,
                })

                if stop_auc > best_auc:
                    best_auc, self.best_epoch_ = stop_auc, epoch
                    best_weights = copy.deepcopy(self.network_.state_dict())
                elif epoch - self.best_epoch_ >= self.patience:
                    break

            # بازگرداندن بهترین وزن‌ها
            self.network_.load_state_dict(best_weights)
            self.network_.eval()
        return self

    # --- محاسبه احتمال ماندن و ریزش ---
    def predict_proba(self, X) -> np.ndarray:
        check_is_fitted(self, "network_")
        with torch.no_grad():
            churn = torch.sigmoid(self.network_(self._to_tensor(X)).double()).numpy()
        return np.column_stack([1 - churn, churn])

    def predict(self, X) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


# --- ساخت یک نمونه از هر معماری ---
def get_deep_models(random_state: int = 42) -> dict:
    """One classifier per architecture, all with the same default settings."""
    return {
        name: TorchChurnClassifier(architecture=name, random_state=random_state)
        for name in ARCHITECTURES
    }
