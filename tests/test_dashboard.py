"""Runs the real dashboard script with a small model trained on synthetic data."""
from pathlib import Path

import joblib
import pytest
from sklearn.linear_model import LogisticRegression

from src.data import TARGET_COLUMN, clean_data, make_synthetic_telco_data, split_data
from src.features import build_full_pipeline
from src.predict import REQUIRED_INPUT_COLUMNS, InputValidationError

testing = pytest.importorskip("streamlit.testing.v1")
DASHBOARD = str(Path(__file__).resolve().parents[1] / "dashboard.py")


# --- ساخت مدل و داده کوچک در پوشه موقت ---
@pytest.fixture(scope="module")
def project_dir(tmp_path_factory):
    root = tmp_path_factory.mktemp("project")
    (root / "models").mkdir()
    (root / "data" / "processed").mkdir(parents=True)
    splits = split_data(clean_data(make_synthetic_telco_data(n_rows=900, random_state=3)), random_state=3)
    for name, frame in zip(("train", "val", "test"), splits):
        frame.to_csv(root / "data" / "processed" / f"{name}.csv", index=False)

    train = splits[0]
    numerical = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
    categorical = [c for c in REQUIRED_INPUT_COLUMNS if c not in numerical]
    pipeline = build_full_pipeline(LogisticRegression(max_iter=500), numerical, categorical)
    joblib.dump(pipeline.fit(train[REQUIRED_INPUT_COLUMNS], train[TARGET_COLUMN]),
                root / "models" / "churn_pipeline.joblib")
    return root


@pytest.fixture
def app(project_dir, monkeypatch):
    monkeypatch.chdir(project_dir)
    app = testing.AppTest.from_file(DASHBOARD, default_timeout=60).run()
    assert not app.exception
    return app


def _metric(app, label):
    return next(m.value for m in app.metric if m.label == label)


def _widget(widgets, label):
    return next(w for w in widgets if w.label == label)


# --- اجرای بدون خطا و نمایش نتایج ---
def test_dashboard_shows_prediction_and_costs(app):
    assert _metric(app, "احتمال ریزش").endswith("%")
    assert _metric(app, "استفاده از مدل").startswith("$")


# --- کمتر شدن ریسک با قرارداد دوساله ---
def test_longer_contract_lowers_the_probability(app):
    before = int(_metric(app, "احتمال ریزش").rstrip("%"))
    _widget(app.selectbox, "نوع قرارداد").set_value("Two year").run()
    assert not app.exception
    assert int(_metric(app, "احتمال ریزش").rstrip("%")) < before


# --- بالا رفتن آستانه با پیشنهاد کم‌اثر ---
def test_weaker_offer_raises_the_threshold(app):
    before = float(_metric(app, "آستانه تصمیم"))
    _widget(app.slider, "نرخ موفقیت پیشنهاد (٪)").set_value(20).run()
    assert not app.exception
    assert float(_metric(app, "آستانه تصمیم")) > before


# --- سناریو: احتمال جدید و قبض باید با تغییر انتخاب‌شده عوض شوند ---
def test_what_if_scenario_changes_probability_and_bill(app):
    pills = _widget(app.pills, "تغییرهایی که به مشتری پیشنهاد می‌دهید")
    pills.set_value([]).run()
    assert _metric(app, "احتمال پس از تغییر") == _metric(app, "احتمال ریزش")
    bill = _metric(app, "قبض ماهانه")

    pills = _widget(app.pills, "تغییرهایی که به مشتری پیشنهاد می‌دهید")
    pills.set_value(["two_year_contract"]).run()
    assert not app.exception
    assert int(_metric(app, "احتمال پس از تغییر").rstrip("%")) < int(_metric(app, "احتمال ریزش").rstrip("%"))
    assert _metric(app, "قبض ماهانه") == bill


# --- نمایش نرخ ریزش چهار گروه مشتری ---
def test_every_segment_is_shown(app):
    assert sum(m.label.startswith("ریزش: ") for m in app.metric) == 4


# --- مشتری بدون اینترنت و تلفن ---
def test_customer_without_internet_or_phone(app):
    _widget(app.selectbox, "نوع اینترنت").set_value("No")
    _widget(app.selectbox, "سرویس تلفن").set_value("No").run()
    assert not app.exception


# --- امتیازدهی فایل خام با مقادیر خالی و رد فایل ناقص ---
def test_uploaded_csv_is_scored_or_rejected(app, tmp_path):
    source = Path(DASHBOARD).read_text(encoding="utf-8").replace("\nmain()\n", "\n")
    dashboard = {"__name__": "dashboard"}
    exec(compile(source, DASHBOARD, "exec"), dashboard)

    raw = make_synthetic_telco_data(n_rows=80, random_state=5)
    assert (raw["TotalCharges"] == " ").any()
    raw.to_csv(tmp_path / "good.csv", index=False)
    raw.drop(columns="Contract").to_csv(tmp_path / "bad.csv", index=False)

    scored = dashboard["score_upload"](tmp_path / "good.csv")
    assert scored["probability"].between(0, 1).all()
    assert scored["segment"].isin(dashboard["SEGMENT_LABELS"]).all()
    with pytest.raises(InputValidationError, match="Contract"):
        dashboard["score_upload"](tmp_path / "bad.csv")


# --- پیام روشن در نبود مدل ---
def test_missing_model_shows_instructions(tmp_path, monkeypatch):
    import streamlit as st
    st.cache_resource.clear()
    monkeypatch.chdir(tmp_path)
    app = testing.AppTest.from_file(DASHBOARD, default_timeout=60).run()
    assert not app.exception
    assert "src.train" in app.error[0].value
