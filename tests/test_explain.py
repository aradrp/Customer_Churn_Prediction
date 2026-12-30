"""Unit tests for src/explain.py."""
import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from src.data import TARGET_COLUMN, clean_data, get_feature_columns, make_synthetic_telco_data
from src.explain import explain_customer, source_column
from src.features import build_full_pipeline


@pytest.fixture(scope="module")
def fitted():
    df = clean_data(make_synthetic_telco_data(n_rows=600, random_state=4))
    numerical, categorical = get_feature_columns(df)
    X = df[numerical + categorical]
    return build_full_pipeline(LogisticRegression(max_iter=500), numerical, categorical).fit(X, df[TARGET_COLUMN]), X


# --- جمع سهم‌ها باید با امتیاز مدل برابر باشد ---
def test_contributions_add_up_to_the_model_score(fitted):
    pipeline, X = fitted
    customer, background = X.iloc[[5]], X.iloc[100:200]
    expected = pipeline.decision_function(customer)[0] - pipeline.decision_function(background).mean()
    assert explain_customer(pipeline, customer, background).sum() == pytest.approx(expected, abs=1e-6)


# --- فرمول مستقیم باید با کتابخانه SHAP یکی باشد ---
def test_direct_formula_equals_the_shap_library(fitted):
    shap = pytest.importorskip("shap")
    pipeline, X = fitted
    encode = lambda rows: np.asarray(pipeline[:-1].transform(rows))
    masker = shap.maskers.Independent(encode(X.iloc[100:200]), max_samples=100)
    values = shap.Explainer(pipeline.named_steps["classifier"], masker)(encode(X.iloc[[5]])).values[0]
    names = pipeline.named_steps["preprocessor"].get_feature_names_out()
    ours = explain_customer(pipeline, X.iloc[[5]], X.iloc[100:200])
    for column in ours.index:
        library = sum(v for v, name in zip(values, names) if source_column(name, list(X.columns)) == column)
        assert ours[column] == pytest.approx(library, abs=1e-6)


# --- بررسی جهت اثر نوع قرارداد ---
def test_month_to_month_contract_raises_risk(fitted):
    pipeline, X = fitted
    customer = X.iloc[[5]].assign(Contract="Month-to-month")
    loyal = customer.assign(Contract="Two year")
    assert explain_customer(pipeline, customer, X)["Contract"] > 0 > explain_customer(pipeline, loyal, X)["Contract"]


# --- هر ویژگی کدگذاری‌شده باید ستون اصلی داشته باشد ---
def test_every_encoded_feature_maps_to_a_source(fitted):
    pipeline, X = fitted
    names = pipeline.named_steps["preprocessor"].get_feature_names_out()
    sources = {source_column(name, list(X.columns)) for name in names}
    assert sources == set(X.columns) | {"number of add-on services"}
    assert np.unique(names).size == len(names)
