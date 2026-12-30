"""
Entry point of the online dashboard, which runs inside the visitor's browser.

The browser has a different scikit-learn version, so the saved model file is
not loaded there. The same model is fitted again on the same training data and
must reproduce the saved model's probabilities before the dashboard opens.
"""
import json
import runpy
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from src.data import TARGET_COLUMN
from src.features import build_full_pipeline
from src.predict import DEFAULT_MODEL_PATH, REQUIRED_INPUT_COLUMNS

TOLERANCE = 1e-3


# --- ساخت دوباره مدل و مقایسه با مدل اصلی ---
def rebuild_model(spec: dict, train: pd.DataFrame, test: pd.DataFrame):
    pipeline = build_full_pipeline(
        LogisticRegression(**spec["classifier"]), spec["numerical_columns"], spec["categorical_columns"])
    pipeline.fit(train[spec["numerical_columns"] + spec["categorical_columns"]], train[TARGET_COLUMN])
    probability = pipeline.predict_proba(test[REQUIRED_INPUT_COLUMNS])[:, 1]
    difference = np.abs(probability - np.array(spec["test_probabilities"])).max()
    if difference > TOLERANCE:
        raise RuntimeError(f"The rebuilt model differs from the saved one by up to {difference:.4f}.")
    return pipeline


if __name__ == "__main__":
    if not DEFAULT_MODEL_PATH.exists():
        frames = [pd.read_csv(f"data/processed/{name}.csv") for name in ("train", "test")]
        model = rebuild_model(json.loads(Path("model_spec.json").read_text()), *frames)
        DEFAULT_MODEL_PATH.parent.mkdir(exist_ok=True)
        joblib.dump(model, DEFAULT_MODEL_PATH)
    runpy.run_path("dashboard.py", run_name="__main__")
