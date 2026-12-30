"""Tests for the K-Means customer segments."""
import numpy as np
import pandas as pd
import pytest

from src.data import TARGET_COLUMN, clean_data, make_synthetic_telco_data
from src.segments import (
    OFFERS, SEGMENT_COLUMNS, SEGMENT_NAMES, CustomerSegments, compare_segment_counts, describe_segments, name_centers,
)


# --- چهار گروه معلوم که باید پیدا شوند ---
@pytest.fixture(scope="module")
def four_groups():
    rng = np.random.default_rng(0)
    centers = {"new_high_bill": (10, 90), "new_low_bill": (8, 22), "loyal_high_bill": (62, 95), "loyal_low_bill": (55, 25)}
    return pd.concat([
        pd.DataFrame({"tenure": rng.normal(t, 3, 150), "MonthlyCharges": rng.normal(m, 4, 150), "truth": name})
        for name, (t, m) in centers.items()
    ], ignore_index=True)


@pytest.fixture(scope="module")
def customers():
    return clean_data(make_synthetic_telco_data(n_rows=600, random_state=1))


def test_known_groups_are_recovered_with_the_right_names(four_groups):
    found = CustomerSegments().fit(four_groups).predict(four_groups)
    assert (found == four_groups["truth"]).all()


def test_names_do_not_depend_on_the_order_of_the_centers():
    centers = pd.DataFrame({"tenure": [60, 5, 50, 9], "MonthlyCharges": [95, 20, 25, 80]})
    expected = ["loyal_high_bill", "new_low_bill", "loyal_low_bill", "new_high_bill"]
    assert name_centers(centers) == expected
    assert name_centers(centers.iloc[::-1].reset_index(drop=True)) == expected[::-1]


# --- برچسب ریزش نباید در ساخت گروه‌ها اثر داشته باشد ---
def test_churn_is_not_used_to_build_the_groups(customers):
    flipped = customers.assign(**{TARGET_COLUMN: 1 - customers[TARGET_COLUMN]})
    first, second = (CustomerSegments().fit(frame).predict(customers) for frame in (customers, flipped))
    assert (first == second).all()


def test_one_customer_gets_the_same_group_alone_or_in_a_batch(customers):
    model = CustomerSegments().fit(customers)
    batch = model.predict(customers.head(20))
    assert [model.predict(customers.iloc[[i]])[0] for i in range(20)] == list(batch)


def test_missing_values_are_accepted(customers):
    model = CustomerSegments().fit(customers)
    row = customers.head(1).assign(MonthlyCharges=np.nan)
    assert model.predict(row)[0] in SEGMENT_NAMES


# --- درستی جدول مشخصات با محاسبه دستی ---
def test_profile_matches_a_hand_calculation():
    frame = pd.DataFrame({
        "tenure": [1, 3, 60], "MonthlyCharges": [80.0, 100.0, 20.0], TARGET_COLUMN: [1, 0, 1],
        "Contract": ["Month-to-month", "One year", "Two year"], "InternetService": ["Fiber optic", "DSL", "No"],
    })
    table = describe_segments(frame, np.array(["new_high_bill", "new_high_bill", "loyal_low_bill"])).set_index("segment")
    row = table.loc["new_high_bill"]
    assert (row["customers"], row["median_tenure"], row["churn_rate"]) == (2, 2, 0.5)
    assert row["share_of_churners"] == 0.5
    assert row["share_of_lost_revenue"] == pytest.approx(80 / 100)


def test_four_clear_groups_win_the_comparison(four_groups):
    table = compare_segment_counts(four_groups[SEGMENT_COLUMNS], counts=(2, 3, 4, 5), n_repeats=3).set_index("segments")
    assert table["silhouette"].idxmax() == 4
    assert table.loc[4, "stability_min"] == pytest.approx(1)


def test_every_segment_has_an_offer():
    assert set(OFFERS) == set(SEGMENT_NAMES)
