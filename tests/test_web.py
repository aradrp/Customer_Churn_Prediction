"""Tests for the online (in-browser) version of the dashboard."""
import json
import runpy
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def site(tmp_path_factory):
    folder = tmp_path_factory.mktemp("site")
    runpy.run_path(str(ROOT / "web/build.py"))["build"](folder)
    with zipfile.ZipFile(folder / "app.data") as archive:
        archive.extractall(folder / "app")
    return folder


# --- مدل بازسازی‌شده باید همان احتمال‌های مدل اصلی را بدهد ---
def test_rebuilt_model_gives_the_same_probabilities(site):
    rebuild = runpy.run_path(str(ROOT / "web/start.py"), run_name="start")["rebuild_model"]
    spec = json.loads((site / "app/model_spec.json").read_text())
    train, test = (pd.read_csv(site / f"app/data/processed/{name}.csv") for name in ("train", "test"))
    rebuild(spec, train, test)

    wrong = {**spec, "test_probabilities": list(1 - np.array(spec["test_probabilities"]))}
    with pytest.raises(RuntimeError, match="differs"):
        rebuild(wrong, train, test)


# --- داشبورد باید فقط با فایل‌های بسته اجرا شود ---
def test_packaged_dashboard_runs_on_its_own(site, monkeypatch):
    testing = pytest.importorskip("streamlit.testing.v1")
    import streamlit as st
    st.cache_resource.clear()
    st.cache_data.clear()
    monkeypatch.chdir(site / "app")
    app = testing.AppTest.from_file(str(site / "app/start.py"), default_timeout=60).run()
    assert not app.exception and not app.error
    assert (site / "app/models/churn_pipeline.joblib").exists()
    assert any(metric.label == "احتمال ریزش" for metric in app.metric)


# --- هر ماژولی که داشبورد لازم دارد باید در بسته باشد ---
def test_package_contains_every_imported_module(site):
    # صفحه باید همین بسته را بخواهد و پسوند آن zip نباشد تا نرم‌افزار دانلود آن را نگیرد
    assert 'url: "./app.data"' in (site / "index.html").read_text(encoding="utf-8")
    assert not list(site.glob("*.zip"))
    packaged = {path.stem for path in (site / "app/src").glob("*.py")}
    for path in [site / "app/start.py", site / "app/dashboard.py", *(site / "app/src").glob("*.py")]:
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.startswith("from src."):
                assert line.split()[1].removeprefix("src.") in packaged, (path.name, line)
