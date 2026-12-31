"""
dashboard.py
============
Persian Streamlit dashboard for the churn model.

Run locally:
    streamlit run dashboard.py

Tabs: one customer with explanation and what-if scenarios, ranked customer
list, customer segments with an offer for each, campaign cost, model comparison. The cost settings in the sidebar choose the threshold on
the validation set; the test set only shows the resulting cost.
"""
from __future__ import annotations

from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from src.business import best_campaign_threshold, campaign_cost
from src.data import ID_COLUMN, TARGET_COLUMN
from src.evaluate import DEFAULT_FN_COST, DEFAULT_FP_COST, THRESHOLD_GRID, risk_group
from src.explain import explain_customer
from src.predict import REQUIRED_INPUT_COLUMNS, InputValidationError, load_model, validate_input_records
from src.segments import COLORS as SEGMENT_COLORS
from src.segments import SEGMENT_NAMES, CustomerSegments, describe_segments
from src.whatif import apply_scenarios, compare_scenarios, service_prices

BLUE, ORANGE, INK = "#257de0", "#f47230", "#444444"
SERVICES = {
    "OnlineSecurity": "امنیت آنلاین", "OnlineBackup": "پشتیبان‌گیری آنلاین", "DeviceProtection": "محافظت دستگاه",
    "TechSupport": "پشتیبانی فنی", "StreamingTV": "تلویزیون اینترنتی", "StreamingMovies": "فیلم اینترنتی",
}
LABELS = {
    "gender": "جنسیت", "SeniorCitizen": "سالمند", "Partner": "همسر", "Dependents": "افراد تحت تکفل",
    "tenure": "سابقه اشتراک (ماه)", "PhoneService": "سرویس تلفن", "MultipleLines": "چند خط تلفن",
    "InternetService": "نوع اینترنت", "Contract": "نوع قرارداد", "PaperlessBilling": "قبض الکترونیکی",
    "PaymentMethod": "روش پرداخت", "MonthlyCharges": "هزینه ماهانه ($)", "TotalCharges": "مجموع هزینه‌ها ($)",
    "number of add-on services": "تعداد سرویس‌های جانبی", **SERVICES,
}
VALUES = {
    "Yes": "بله", "No": "خیر", "Male": "مرد", "Female": "زن", "Fiber optic": "فیبر نوری", "DSL": "DSL",
    "Month-to-month": "ماهانه", "One year": "یک‌ساله", "Two year": "دوساله",
    "Electronic check": "چک الکترونیکی", "Mailed check": "چک پستی",
    "Bank transfer (automatic)": "انتقال بانکی خودکار", "Credit card (automatic)": "کارت اعتباری خودکار",
}
RISK_LABELS = {"High": "زیاد", "Medium": "متوسط", "Low": "کم"}
SEGMENT_LABELS = {
    "new_high_bill": "جدید با قبض بالا", "new_low_bill": "جدید با قبض پایین",
    "loyal_high_bill": "قدیمی با قبض بالا", "loyal_low_bill": "قدیمی با قبض پایین",
}
OFFER_LABELS = {
    "new_high_bill": "قرارداد یک‌ساله با تخفیف و پشتیبانی فنی رایگان در ماه‌های اول",
    "new_low_bill": "تماس کم‌هزینه: پیام خوش‌آمد و کمک برای فعال کردن پرداخت خودکار",
    "loyal_high_bill": "پاداش وفاداری و بررسی قبض برای پیدا کردن طرح مناسب‌تر",
    "loyal_low_bill": "نیازی به پیشنهاد ویژه نیست؛ سرویس ساده بماند",
}
SCENARIO_LABELS = {
    "one_year_contract": "قرارداد یک‌ساله", "two_year_contract": "قرارداد دوساله",
    "tech_support": "افزودن پشتیبانی فنی", "online_security": "افزودن امنیت آنلاین",
    "online_backup": "افزودن پشتیبان‌گیری", "automatic_payment": "پرداخت خودکار",
}


# --- بارگذاری مدل و داده‌ها فقط یک بار ---
@st.cache_resource
def get_model():
    return load_model()


@st.cache_data
def get_split(name: str) -> pd.DataFrame:
    """One frozen split with the model's churn probability added."""
    frame = pd.read_csv(f"data/processed/{name}.csv")
    return frame.assign(probability=get_model().pipeline.predict_proba(frame[REQUIRED_INPUT_COLUMNS])[:, 1])


@st.cache_resource
def get_segments() -> CustomerSegments:
    return CustomerSegments().fit(get_split("train"))


@st.cache_data
def get_service_prices() -> pd.Series:
    return service_prices(get_split("train"))


# --- راست‌چین کردن صفحه ---
def apply_rtl() -> None:
    """Right-to-left text; sliders, tables and charts keep their own direction."""
    st.markdown("""<style>
    .stApp, .stApp p, .stApp label, .stApp h1, .stApp h2, .stApp h3 {font-family: Vazirmatn, "Segoe UI", Tahoma, sans-serif;}
    [data-testid="stMain"], [data-testid="stSidebarUserContent"] {direction: rtl; text-align: right;}
    [data-testid="stHeading"], [data-testid="stHeading"] *, [data-testid="stCaptionContainer"],
    [data-testid="stCaptionContainer"] * {direction: rtl; text-align: right;}
    [data-testid="stHeading"] {width: 100%;}
    [data-testid="stMain"] [data-testid="stMarkdown"] p {text-align: right;}
    [data-testid="stSlider"] [data-baseweb="slider"], [data-testid="stDataFrame"],
    [data-testid="stVegaLiteChart"], [data-testid="stNumberInputContainer"] {direction: ltr;}
    </style>""", unsafe_allow_html=True)


# --- ترتیب درست کلمات فارسی در کنار متن انگلیسی داخل نمودار ---
def rtl(text: str) -> str:
    """Charts are drawn left-to-right; these marks keep mixed Persian/English in order."""
    return f"\u202b{text}\u202c"


# --- تنظیم هزینه‌ها و محاسبه آستانه ---
def sidebar_settings() -> dict:
    st.sidebar.header("فرض‌های کمپین")
    churn_cost = st.sidebar.number_input("هزینه از دست دادن مشتری ($)", 50, 10_000, int(DEFAULT_FN_COST), 50)
    contact_cost = st.sidebar.number_input("هزینه هر تماس ($)", 1, 1_000, int(DEFAULT_FP_COST), 5)
    success = st.sidebar.slider(
        "نرخ موفقیت پیشنهاد (٪)", 5, 100, 100, 5,
        help="چند درصد از مشتریانی که قصد رفتن دارند، بعد از تماس می‌مانند؟",
    ) / 100
    val = get_split("val")
    threshold = best_campaign_threshold(
        val[TARGET_COLUMN].to_numpy(), val["probability"].to_numpy(), success, churn_cost, contact_cost
    )
    st.sidebar.metric("آستانه تصمیم", f"{threshold:.2f}")
    st.sidebar.caption("کم‌هزینه‌ترین آستانه روی داده‌های اعتبارسنجی. با مشتریان بالاتر از آن تماس گرفته می‌شود.")
    return {"churn_cost": churn_cost, "contact_cost": contact_cost, "success_rate": success, "threshold": threshold}


# --- فرم مشخصات مشتری ---
def customer_form(sample: pd.Series, key: str) -> dict:
    """Inputs pre-filled from a sample customer. `key` resets them per sample."""
    def choice(container, column, options):
        return container.selectbox(
            LABELS[column], options, index=options.index(sample[column]) if sample[column] in options else 0,
            format_func=lambda v: VALUES.get(v, v), key=f"{key}-{column}",
        )

    record, yes_no = {}, ["Yes", "No"]
    first, second, third = st.columns(3)
    record["Contract"] = choice(first, "Contract", ["Month-to-month", "One year", "Two year"])
    record["tenure"] = first.number_input(LABELS["tenure"], 0, 100, int(sample["tenure"]), key=f"{key}-tenure")
    record["MonthlyCharges"] = first.number_input(
        LABELS["MonthlyCharges"], 0.0, 500.0, float(sample["MonthlyCharges"]), 5.0, key=f"{key}-monthly")
    total = sample["TotalCharges"]
    record["TotalCharges"] = first.number_input(
        LABELS["TotalCharges"], 0.0, 50_000.0, 0.0 if pd.isna(total) else float(total), 50.0, key=f"{key}-total")

    record["InternetService"] = choice(second, "InternetService", ["Fiber optic", "DSL", "No"])
    record["PaymentMethod"] = choice(second, "PaymentMethod", [
        "Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"])
    record["PaperlessBilling"] = choice(second, "PaperlessBilling", yes_no)
    record["PhoneService"] = choice(second, "PhoneService", yes_no)

    record["gender"] = choice(third, "gender", ["Female", "Male"])
    record["SeniorCitizen"] = int(third.selectbox(
        LABELS["SeniorCitizen"], ["No", "Yes"], index=int(sample["SeniorCitizen"]),
        format_func=VALUES.get, key=f"{key}-senior") == "Yes")
    record["Partner"] = choice(third, "Partner", yes_no)
    record["Dependents"] = choice(third, "Dependents", yes_no)

    # سرویس‌های وابسته به اینترنت و تلفن
    has_internet, has_phone = record["InternetService"] != "No", record["PhoneService"] == "Yes"
    active = st.pills(
        "سرویس‌های جانبی فعال", list(SERVICES), format_func=SERVICES.get, selection_mode="multi",
        default=[s for s in SERVICES if sample[s] == "Yes"], disabled=not has_internet, key=f"{key}-services")
    for service in SERVICES:
        record[service] = ("Yes" if service in active else "No") if has_internet else "No internet service"
    several = st.checkbox(
        LABELS["MultipleLines"], sample["MultipleLines"] == "Yes", disabled=not has_phone, key=f"{key}-lines")
    record["MultipleLines"] = ("Yes" if several else "No") if has_phone else "No phone service"
    return record


# --- نمودار دلیل پیش‌بینی ---
def reasons_chart(contributions: pd.Series, top_n: int = 8) -> alt.Chart:
    data = pd.DataFrame({
        "ویژگی": [rtl(LABELS.get(name, name)) for name in contributions.index[:top_n]],
        "اثر": contributions.to_numpy()[:top_n],
    })
    data["جهت"] = np.where(data["اثر"] > 0, "ریسک را بیشتر کرده", "ریسک را کمتر کرده")
    return alt.Chart(data).mark_bar(height=16, cornerRadiusEnd=4).encode(
        x=alt.X("اثر:Q", title=rtl("اثر بر امتیاز ریزش (log-odds) نسبت به مشتری متوسط")),
        y=alt.Y("ویژگی:N", sort=list(data["ویژگی"]), title=None, axis=alt.Axis(labelLimit=220, minExtent=135)),
        color=alt.Color("جهت:N", title=None, legend=alt.Legend(orient="top", columnPadding=45), scale=alt.Scale(
            domain=["ریسک را بیشتر کرده", "ریسک را کمتر کرده"], range=[ORANGE, BLUE])),
        tooltip=["ویژگی", alt.Tooltip("اثر:Q", format="+.2f"), "جهت"],
    ).properties(height=320)


# --- چه می‌شد اگر ...؟ ---
def what_if_section(customer: pd.Series, probability: float, threshold: float, key: str) -> None:
    st.divider()
    st.subheader("چه می‌شد اگر ...؟")
    pipeline, prices = get_model().pipeline, get_service_prices()
    scenarios = compare_scenarios(pipeline, customer, prices)
    if scenarios.empty:
        st.info("این مشتری همه گزینه‌های قابل پیشنهاد را دارد.")
        return

    names = list(scenarios["scenario"])
    chosen = st.pills(
        "تغییرهایی که به مشتری پیشنهاد می‌دهید", names, format_func=SCENARIO_LABELS.get, selection_mode="multi",
        default=names[:1], key=f"{key}-whatif-{'-'.join(sorted(names))}")
    changed = apply_scenarios(customer, chosen, prices)
    after = float(pipeline.predict_proba(changed[REQUIRED_INPUT_COLUMNS].to_frame().T.infer_objects())[0, 1])
    bill = changed["MonthlyCharges"] - customer["MonthlyCharges"]

    result, single = st.columns([1, 2], gap="large")
    points = 100 * (after - probability)
    result.metric("احتمال پس از تغییر", f"{after:.0%}")
    if abs(points) >= 0.5:
        result.markdown(f":green[**{-points:.0f} واحد درصد کمتر**]" if points < 0
                        else f":red[**{points:.0f} واحد درصد بیشتر**]")
    result.metric("قبض ماهانه", f"${changed['MonthlyCharges']:.2f}")
    if bill:
        result.markdown(f":gray[{bill:.2f} دلار بیشتر از قبل]")
    if after < threshold <= probability:
        result.success("با این تغییرها، مشتری زیر آستانه تماس می‌رود.")

    data = pd.DataFrame({
        "تغییر": [rtl(SCENARIO_LABELS[n]) for n in names], "اثر": 100 * scenarios["change"],
        "احتمال": scenarios["probability"], "قبض": scenarios["bill_change"],
    })
    single.altair_chart(alt.Chart(data).mark_bar(height=18, cornerRadiusEnd=4, color=BLUE).encode(
        x=alt.X("اثر:Q", title=rtl("تغییر احتمال ریزش با همین یک مورد (واحد درصد)")),
        y=alt.Y("تغییر:N", sort=list(data["تغییر"]), title=None, axis=alt.Axis(labelLimit=220, minExtent=135)),
        tooltip=["تغییر", alt.Tooltip("احتمال:Q", format=".0%", title="احتمال جدید"),
                 alt.Tooltip("اثر:Q", format="+.1f"), alt.Tooltip("قبض:Q", format="+.2f", title="تغییر قبض ($)")],
    ).properties(height=60 + 38 * len(data)))
    st.caption("این تخمین مدل است، نه اثبات علت. مشتریانی که خودشان قرارداد بلندمدت گرفته‌اند شاید از اول وفادارتر "
               "بوده‌اند؛ اثر واقعی پیشنهاد فقط با آزمایش روی گروهی از مشتریان معلوم می‌شود.")


# --- زبانه ۱: یک مشتری ---
def customer_tab(settings: dict) -> None:
    test = get_split("test")
    ranked = test.sort_values("probability", ascending=False).reset_index(drop=True)
    samples = {
        "مشتری پرریسک": ranked.iloc[len(ranked) // 20],
        "مشتری با ریسک متوسط": ranked.iloc[len(ranked) // 3],
        "مشتری وفادار": ranked.iloc[-len(ranked) // 10],
    }
    chosen = st.selectbox("شروع از یک مشتری نمونه (داده آزمون)", list(samples))
    record = customer_form(samples[chosen], key=chosen)

    customer = validate_input_records([record])
    pipeline = get_model().pipeline
    probability = float(pipeline.predict_proba(customer)[0, 1])
    contact = probability >= settings["threshold"]

    st.divider()
    result, reasons = st.columns([1, 2], gap="large")
    result.metric("احتمال ریزش", f"{probability:.0%}")
    result.metric("سطح ریسک", RISK_LABELS[risk_group(probability)])
    if contact:
        result.warning(f"تماس بگیرید: احتمال ریزش از آستانه {settings['threshold']:.2f} بیشتر است.")
    else:
        result.success(f"تماس لازم نیست: احتمال ریزش از آستانه {settings['threshold']:.2f} کمتر است.")

    segment = get_segments().predict(customer)[0]
    result.info(f"گروه مشتری: **{SEGMENT_LABELS[segment]}**\n\n{OFFER_LABELS[segment]}")

    reasons.subheader("چرا این احتمال؟")
    background = get_split("train")[REQUIRED_INPUT_COLUMNS].sample(300, random_state=42, replace=True)
    reasons.altair_chart(reasons_chart(explain_customer(pipeline, customer, background)))
    reasons.caption("این‌ها رابطه‌های آماری مدل هستند، نه علت قطعی ریزش.")
    what_if_section(customer.iloc[0], probability, settings["threshold"], key=chosen)


# --- خواندن فایل مشتریان کاربر ---
def score_upload(file) -> pd.DataFrame:
    frame = pd.read_csv(file)
    customers = validate_input_records(frame.to_dict("records"))
    frame["probability"] = get_model().pipeline.predict_proba(customers)[:, 1]
    frame["segment"] = get_segments().predict(customers)
    return frame


# --- زبانه ۲: فهرست مشتریان ---
def list_tab(settings: dict) -> None:
    file = st.file_uploader("فایل CSV مشتریان (اختیاری؛ بدون فایل، داده آزمون نمایش داده می‌شود)", type="csv")
    try:
        customers = score_upload(file) if file else get_split("test").assign(
            segment=get_segments().predict(get_split("test")))
    except (InputValidationError, ValueError) as error:
        st.error(f"این فایل خوانده نشد. ستون‌ها باید مثل فایل data/raw/telco_churn.csv باشند. جزئیات: {error}")
        return

    customers = customers.sort_values("probability", ascending=False).reset_index(drop=True)
    share = st.slider("ظرفیت تماس (٪ از مشتریان)", 5, 100, 30, 5)
    n = max(1, round(len(customers) * share / 100))
    selected = customers.head(n)
    selected = selected.assign(segment=selected["segment"].map(SEGMENT_LABELS),
                               offer=selected["segment"].map(OFFER_LABELS))

    columns = st.columns(3)
    columns[0].metric("تعداد تماس", f"{n:,}")
    columns[1].metric("کمترین احتمال ریزش در فهرست", f"{selected['probability'].min():.0%}")
    if file is None:
        reached, total = int(selected[TARGET_COLUMN].sum()), int(customers[TARGET_COLUMN].sum())
        columns[2].metric("ریزشی‌های پوشش‌داده‌شده", f"{reached / total:.0%}", help=f"{reached} نفر از {total} نفر")

    shown = [c for c in (ID_COLUMN, "probability", "segment", "offer", "Contract", "tenure",
                              "MonthlyCharges", "InternetService")
             if c in selected.columns]
    st.dataframe(selected[shown], hide_index=True, column_config={
        ID_COLUMN: "شناسه", "segment": "گروه", "offer": "پیشنهاد", "Contract": "قرارداد", "tenure": "سابقه (ماه)",
        "MonthlyCharges": st.column_config.NumberColumn("هزینه ماهانه", format="$%.2f"), "InternetService": "اینترنت",
        "probability": st.column_config.ProgressColumn("احتمال ریزش", min_value=0, max_value=1, format="percent"),
    })
    st.download_button("دانلود فهرست تماس", selected[shown].to_csv(index=False).encode("utf-8-sig"),
                       "contact_list.csv", "text/csv")


# --- زبانه ۳: گروه‌های مشتری ---
def segments_tab() -> None:
    test = get_split("test")
    segments = get_segments().predict(test)
    profile = describe_segments(test, segments).set_index("segment")

    st.subheader("چهار گروه مشتری بر اساس سابقه و قبض")
    for column, name in zip(st.columns(4), SEGMENT_NAMES):
        row = profile.loc[name]
        rate = "—" if pd.isna(row["churn_rate"]) else f"{row['churn_rate']:.0%}"
        column.metric(f"ریزش: {SEGMENT_LABELS[name]}", rate)
        column.caption(OFFER_LABELS[name])

    data = pd.DataFrame({"سابقه": test["tenure"], "قبض": test["MonthlyCharges"],
                         "گروه": pd.Series(segments, index=test.index).map(SEGMENT_LABELS)})
    st.altair_chart(alt.Chart(data).mark_circle(size=35, opacity=0.6).encode(
        x=alt.X("سابقه:Q", title=rtl("سابقه اشتراک (ماه)")), y=alt.Y("قبض:Q", title=rtl("هزینه ماهانه ($)")),
        color=alt.Color("گروه:N", title=None, legend=alt.Legend(orient="top", columnPadding=45), scale=alt.Scale(
            domain=[SEGMENT_LABELS[n] for n in SEGMENT_NAMES], range=[SEGMENT_COLORS[n] for n in SEGMENT_NAMES])),
        tooltip=["گروه", "سابقه", alt.Tooltip("قبض:Q", format="$.2f")],
    ).properties(height=360))

    table = profile.reset_index()
    table["segment"] = table["segment"].map(SEGMENT_LABELS)
    percent = {c: st.column_config.NumberColumn(label, format="%.0f%%") for c, label in (
        ("churn_rate", "نرخ ریزش"), ("share_of_churners", "سهم از ریزشی‌ها"),
        ("share_of_lost_revenue", "سهم از درآمد ازدست‌رفته"))}
    table[list(percent)] *= 100
    st.dataframe(table[["segment", "customers", "median_tenure", "median_monthly_charge", *percent]],
                 hide_index=True, column_config={
                     "segment": "گروه", "customers": "تعداد", "median_tenure": "میانه سابقه (ماه)",
                     "median_monthly_charge": st.column_config.NumberColumn("میانه قبض", format="$%.0f"), **percent})
    st.caption("گروه‌ها با K-Means و فقط از داده آموزش ساخته شده‌اند؛ عددها مربوط به داده آزمون‌اند. ریزش در ساخت گروه‌ها "
               "به کار نرفته است. پیشنهادها از روی ویژگی هر گروه نوشته شده‌اند و هنوز روی مشتری واقعی آزمایش نشده‌اند.")


# --- زبانه ۴: هزینه و آستانه ---
def cost_tab(settings: dict) -> None:
    costs = {k: settings[k] for k in ("success_rate", "churn_cost", "contact_cost")}
    val, test = get_split("val"), get_split("test")

    y_test, contacted = test[TARGET_COLUMN].to_numpy(), test["probability"].to_numpy() >= settings["threshold"]
    policies = {
        "استفاده از مدل": contacted,
        "تماس با همه": np.ones(len(test), dtype=bool),
        "تماس با هیچ‌کس": np.zeros(len(test), dtype=bool),
    }
    table = pd.DataFrame([
        {"سیاست": name, "تعداد تماس": int(flag.sum()), "هزینه": campaign_cost(y_test, flag, **costs)}
        for name, flag in policies.items()
    ])
    model_cost, best_alternative = table["هزینه"].iloc[0], table["هزینه"].iloc[1:].min()

    st.subheader(f"هزینه هر سیاست برای {len(test):,} مشتری داده آزمون")
    for column, row in zip(st.columns(3), table.itertuples(index=False)):
        column.metric(row[0], f"${row[2]:,.0f}", help=f"{row[1]:,} تماس")
    saving = best_alternative - model_cost
    if saving > 0:
        st.success(f"مدل نسبت به بهترین سیاست ساده {saving:,.0f} دلار ({saving / best_alternative:.0%}) صرفه‌جویی می‌کند.")
    else:
        st.warning("با این فرض‌ها، مدل از بهترین سیاست ساده ارزان‌تر نیست.")
    st.caption("هزینه شامل همه تماس‌ها و مشتریانی است که با وجود تماس می‌روند.")

    st.subheader("هزینه در آستانه‌های مختلف (داده اعتبارسنجی)")
    curve = pd.DataFrame({"آستانه": THRESHOLD_GRID, "هزینه": [
        campaign_cost(val[TARGET_COLUMN].to_numpy(), val["probability"].to_numpy() >= t, **costs)
        for t in THRESHOLD_GRID
    ]})
    line = alt.Chart(curve).mark_line(color=BLUE, strokeWidth=2).encode(
        x=alt.X("آستانه:Q", title="آستانه تصمیم"),
        y=alt.Y("هزینه:Q", title=rtl("هزینه ($)"), axis=alt.Axis(format="~s")),
    )
    hover = alt.Chart(curve).mark_point(size=250, opacity=0).encode(
        x="آستانه:Q", y="هزینه:Q",
        tooltip=[alt.Tooltip("آستانه:Q", format=".2f"), alt.Tooltip("هزینه:Q", format="$,.0f")])
    rule = alt.Chart(pd.DataFrame({"آستانه": [settings["threshold"]]})).mark_rule(
        color=INK, strokeDash=[4, 4]).encode(x="آستانه:Q")
    st.altair_chart((line + rule + hover).properties(height=320))
    st.caption("خط‌چین، آستانه انتخاب‌شده است. با تغییر فرض‌ها در نوار کناری جابه‌جا می‌شود.")


# --- زبانه ۵: مقایسه مدل‌ها ---
def models_tab() -> None:
    path = Path("reports/deep_cv_comparison.csv")
    if not path.exists():
        st.info("برای دیدن مقایسه، اول `python -m src.train_deep` را اجرا کنید.")
        return
    table = pd.read_csv(path)
    families = {"classical": "کلاسیک", "deep learning": "یادگیری عمیق", "ensemble": "ترکیبی"}
    data = pd.DataFrame({
        "مدل": table["model"], "نوع": table["family"].map(families), "ROC-AUC": table["cv_roc_auc_mean"],
        "low": table["cv_roc_auc_mean"] - table["cv_roc_auc_std"],
        "high": table["cv_roc_auc_mean"] + table["cv_roc_auc_std"],
    })
    y = alt.Y("مدل:N", sort=list(data["مدل"]), title=None, axis=alt.Axis(labelLimit=240))
    color = alt.Color("نوع:N", title=None, legend=alt.Legend(orient="top", columnPadding=45),
                      scale=alt.Scale(domain=list(families.values()), range=[BLUE, ORANGE, INK]))
    bars = alt.Chart(data).mark_rule(strokeWidth=2).encode(
        x=alt.X("low:Q", title=rtl("ROC-AUC در اعتبارسنجی متقاطع پنج‌بخشی (میانگین ± انحراف معیار)"),
                scale=alt.Scale(zero=False)), x2="high:Q", y=y, color=color)
    points = alt.Chart(data).mark_point(size=90, filled=True, opacity=1).encode(
        x="ROC-AUC:Q", y=y, color=color, tooltip=["مدل", "نوع", alt.Tooltip("ROC-AUC:Q", format=".4f")])
    st.altair_chart((bars + points).properties(height=380))
    st.markdown("بازه خطای مدل‌های برتر روی هم افتاده است، یعنی این داده برتری هیچ‌کدام را نشان نمی‌دهد. "
                "رگرسیون لجستیک مدل اصلی ماند، چون با همان کیفیت ساده‌تر و قابل توضیح است.")

    test_path = Path("reports/deep_test_comparison.csv")
    if test_path.exists():
        st.subheader("نتیجه روی داده آزمون")
        st.dataframe(
            pd.read_csv(test_path)[["model", "roc_auc", "pr_auc", "recall", "precision", "expected_cost"]],
            hide_index=True, column_config={
                "model": "مدل", "expected_cost": st.column_config.NumberColumn("هزینه خطاها", format="$%d"),
                **{c: st.column_config.NumberColumn(label, format="%.4f") for c, label in (
                    ("roc_auc", "ROC-AUC"), ("pr_auc", "PR-AUC"), ("recall", "Recall"), ("precision", "Precision"))},
            })
        st.caption("هزینه خطاها: ۵۰۰ دلار برای هر ریزش ازدست‌رفته و ۳۰ دلار برای هر تماس بی‌مورد، با آستانه مخصوص هر مدل. "
                   "این عدد با زبانه «هزینه و آستانه» فرق دارد، چون آنجا هزینه تماس با ریزشی‌ها هم حساب می‌شود.")


# --- صفحه اصلی ---
def main() -> None:
    st.set_page_config(page_title="پیش‌بینی ریزش مشتری", page_icon="📉", layout="wide")
    apply_rtl()
    st.title("پیش‌بینی ریزش مشتری")
    try:
        get_model()
        settings = sidebar_settings()
    except FileNotFoundError:
        st.error("مدل یا داده‌های پردازش‌شده پیدا نشد. اول `python -m src.train` را اجرا کنید.")
        return

    one, many, groups, cost, models = st.tabs(
        ["یک مشتری", "فهرست تماس", "گروه‌های مشتری", "هزینه و آستانه", "مقایسه مدل‌ها"])
    with one:
        customer_tab(settings)
    with many:
        list_tab(settings)
    with groups:
        segments_tab()
    with cost:
        cost_tab(settings)
    with models:
        models_tab()


main()
