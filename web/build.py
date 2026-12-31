"""
Build the online dashboard as a static site (no server needed).

    python web/build.py          # writes site/
    python -m http.server -d site 8600

GitHub Actions runs this after the tests pass and publishes site/ on GitHub Pages.
"""
import json
import shutil
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd

from src.predict import REQUIRED_INPUT_COLUMNS, load_model

# --- فقط فایل‌هایی که داشبورد لازم دارد ---
FILES = [
    "dashboard.py", "src/__init__.py",
    *(f"src/{name}.py" for name in ("business", "data", "evaluate", "explain", "features", "predict", "segments", "whatif")),
    *(f"data/processed/{name}.csv" for name in ("train", "val", "test")),
    "reports/deep_cv_comparison.csv", "reports/deep_test_comparison.csv",
]


# --- مشخصات مدل برای ساخت دوباره در مرورگر ---
def model_spec() -> dict:
    pipeline = load_model(ROOT / "models/churn_pipeline.joblib", ROOT / "models/model_metadata.joblib").pipeline
    (_, _, numerical), (_, _, categorical) = pipeline.named_steps["preprocessor"].transformers
    test = pd.read_csv(ROOT / "data/processed/test.csv")
    classifier = pipeline.named_steps["classifier"]
    return {
        "classifier": {name: getattr(classifier, name) for name in ("C", "max_iter", "random_state")},
        # ستون‌های ساخته‌شده را خود Pipeline اضافه می‌کند
        "numerical_columns": [c for c in numerical if c in REQUIRED_INPUT_COLUMNS],
        "categorical_columns": [c for c in categorical if c in REQUIRED_INPUT_COLUMNS],
        "test_probabilities": pipeline.predict_proba(test[REQUIRED_INPUT_COLUMNS])[:, 1].round(6).tolist(),
    }


def build(site: Path) -> None:
    site.mkdir(parents=True, exist_ok=True)
    shutil.copy(ROOT / "web/index.html", site / "index.html")
    # نرم‌افزارهای مدیریت دانلود فایل zip. را از مرورگر می‌گیرند و داشبورد باز نمی‌شود؛ پس پسوند دیگری دارد
    with zipfile.ZipFile(site / "app.data", "w", zipfile.ZIP_DEFLATED) as archive:
        archive.write(ROOT / "web/start.py", "start.py")
        for name in FILES:
            archive.write(ROOT / name, name)
        archive.writestr("model_spec.json", json.dumps(model_spec()))


if __name__ == "__main__":
    build(ROOT / "site")
    print("Site written to", ROOT / "site")
