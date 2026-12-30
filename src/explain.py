"""
explain.py
==========
Why did the model give THIS customer this score?

SHAP values are computed for the fitted classifier and then added up per
original column, so the answer reads "Contract", not
"Contract_Month-to-month" + "Contract_One year" + "Contract_Two year".
"""
from __future__ import annotations

import pandas as pd

# --- نگاشت ویژگی‌های ساخته‌شده به ستون اصلی ---
ENGINEERED_SOURCE = {
    "tenure_bucket": "tenure",
    "is_new_customer": "tenure",
    "has_internet": "InternetService",
    "avg_charge_per_tenure_month": "TotalCharges",
    "num_subscribed_services": "number of add-on services",
}


# --- یافتن ستون اصلی هر ویژگی کدگذاری‌شده ---
def source_column(encoded_name: str, original_columns) -> str:
    """'cat__Contract_Two year' -> 'Contract', 'num__is_new_customer' -> 'tenure'."""
    name = encoded_name.split("__", 1)[1]
    if name in original_columns:
        return name
    for engineered, source in ENGINEERED_SOURCE.items():
        if name == engineered or name.startswith(f"{engineered}_"):
            return source
    return next(column for column in original_columns if name.startswith(f"{column}_"))


# --- محاسبه سهم هر ستون در امتیاز یک مشتری ---
def explain_customer(pipeline, customer: pd.DataFrame, background: pd.DataFrame) -> pd.Series:
    """
    Contribution of each original column to one customer's score, compared
    with the average of the `background` customers (use training rows).

    Positive values raise the churn risk. For logistic regression the unit is
    log-odds, and the values add up to the customer's log-odds minus the
    average log-odds of the background. Sorted by absolute size.
    """
    transform, classifier = pipeline[:-1].transform, pipeline.named_steps["classifier"]
    encoded_names = pipeline.named_steps["preprocessor"].get_feature_names_out()

    def dense(rows):
        encoded = transform(rows)
        return encoded.toarray() if hasattr(encoded, "toarray") else encoded

    if hasattr(classifier, "coef_"):
        # برای مدل خطی، مقدار SHAP دقیقاً برابر ضریب ضرب در فاصله از میانگین است
        values = classifier.coef_[0] * (dense(customer)[0] - dense(background).mean(axis=0))
    else:
        import shap
        masker = shap.maskers.Independent(dense(background), max_samples=len(background))
        values = shap.Explainer(classifier, masker)(dense(customer)).values[0]
    sources = [source_column(name, list(customer.columns)) for name in encoded_names]
    return pd.Series(values).groupby(sources).sum().sort_values(key=abs, ascending=False)
