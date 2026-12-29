"""Streamlit dashboard: predict wastage % and recommend a cooking quantity."""

import json
import sys
from datetime import date, timedelta
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.append(str(ROOT / "src"))
from data_loader import FEATURES, TARGET, add_calendar_features, load_data  # noqa: E402

st.set_page_config(page_title="Campus Food Waste AI", page_icon="🍽️", layout="wide")


@st.cache_data
def get_data():
    return add_calendar_features(load_data(ROOT / "data" / "food_wastage_data.xlsx"))


@st.cache_resource
def get_model():
    return joblib.load(ROOT / "models" / "wastage_model.joblib")


df = get_data()
st.title("🍽️ Campus Food Waste AI")
st.caption("Predicts daily wastage % from planned meals and the calendar.")

c1, c2, c3 = st.columns(3)
c1.metric("Days of data", len(df))
c2.metric("Average wastage", f"{df[TARGET].mean():.1f}%")
c3.metric("Worst day", f"{df[TARGET].max():.1f}%")

tab_hist, tab_pred, tab_perf = st.tabs(["Historical patterns", "Predict", "Model performance"])

with tab_hist:
    st.subheader("Wastage % over time")
    st.line_chart(df.set_index("Date")[TARGET])
    st.subheader("Average wastage % by day of week")
    days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    by_day = df.groupby("day_of_week")[TARGET].mean()
    by_day.index = days
    st.bar_chart(by_day)

with tab_pred:
    st.subheader("Predict wastage for a day")
    model = get_model()
    left, right = st.columns(2)
    day = left.date_input("Date", value=date.today() + timedelta(days=1))
    planned = right.number_input("Meals planned (B + L + D)", 500, 15000, 7000, 100)
    if st.button("Predict", type="primary"):
        row = add_calendar_features(pd.DataFrame({"Date": [pd.Timestamp(day)]}))
        row["MEALS PLANNED PER DAY"] = planned
        pred = float(model.predict(row[FEATURES])[0])
        wasted = planned * pred / 100
        a, b = st.columns(2)
        a.metric("Predicted wastage", f"{pred:.1f}%")
        b.metric("Approx. meals wasted", f"{wasted:,.0f}")
        st.info(f"Historical average is {df[TARGET].mean():.1f}%. "
                "Treat this as a guide: the model is weak on unusual days.")

with tab_perf:
    m = json.loads((ROOT / "models" / "metrics.json").read_text())
    st.subheader("Test set: Feb-Mar 2026 (unseen)")
    perf = pd.DataFrame({
        "MAE (%)": [m["baseline"]["mae"], m["model"]["mae"]],
        "R²": [m["baseline"]["r2"], m["model"]["r2"]],
    }, index=["Baseline (always predict average)", "XGBoost"]).round(3)
    st.table(perf)
    st.markdown("**Limitations:** only 6 months of data, a January return-from-break spike, "
                "and no food menu, popularity or quality data.")