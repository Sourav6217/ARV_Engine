import io
import math
from datetime import date
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px

from arv_engine import (
    REQUIRED_COMP_COLUMNS, normalize_comps, haversine_miles,
    score_comps, estimate_arv, calculate_underwriting,
    generate_sample_comps, train_optional_model, predict_ml
)

st.set_page_config(page_title="Baltimore ARV Engine", page_icon="🏠", layout="wide")

st.title("🏠 Baltimore ARV & Fix-and-Flip Underwriting")
st.caption("Decision-support prototype | Comparable-sales-first | Maryland pilot")

with st.sidebar:
    st.header("Project controls")
    st.info(
        "This prototype does not fetch live MLS, SDAT or Zillow records. "
        "Upload lawfully obtained sales data or use the clearly labelled demo dataset."
    )
    data_mode = st.radio("Comparable data source", ["Use demo data", "Upload CSV"], index=0)
    uploaded = None
    if data_mode == "Upload CSV":
        uploaded = st.file_uploader("Upload sold comparable properties (CSV)", type=["csv"])
    st.divider()
    st.subheader("Valuation settings")
    radius = st.slider("Maximum comp distance (miles)", 0.1, 2.0, 0.5, 0.05)
    months = st.slider("Maximum sale age (months)", 3, 24, 12)
    max_comps = st.slider("Maximum comparables to use", 3, 10, 5)
    st.caption("Filters and weights are initial assumptions. Calibrate them against actual Baltimore deals.")

# -------------------- Subject property --------------------
st.header("1. Subject property")
c1, c2, c3, c4 = st.columns(4)
with c1:
    address = st.text_input("Property address", "Example: 123 Example St, Baltimore, MD")
    neighborhood = st.text_input("Neighborhood / submarket", "Baltimore")
    property_type = st.selectbox("Property type", ["Row house", "Townhouse", "Single-family", "Condo", "Multi-family"])
with c2:
    sqft = st.number_input("Above-grade living area (sqft)", min_value=300, max_value=15000, value=1500, step=50)
    beds = st.number_input("Bedrooms", min_value=0, max_value=20, value=3)
    baths = st.number_input("Bathrooms", min_value=0.0, max_value=20.0, value=2.0, step=0.5)
with c3:
    year_built = st.number_input("Year built", min_value=1700, max_value=date.today().year, value=1920)
    lot_sqft = st.number_input("Lot area (sqft)", min_value=0, max_value=100000, value=1500, step=100)
    basement = st.selectbox("Basement", ["None", "Unfinished", "Partially finished", "Finished"])
with c4:
    latitude = st.number_input("Latitude (optional)", value=39.2904, format="%.6f")
    longitude = st.number_input("Longitude (optional)", value=-76.6122, format="%.6f")
    renovation_grade = st.selectbox("Planned renovation", ["Light", "Moderate", "Full", "Premium"], index=2)

st.caption("For meaningful distance filtering, enter the subject property's coordinates and ensure comparable coordinates are in the uploaded CSV.")

# -------------------- Renovation assumptions --------------------
st.header("2. Renovation and deal assumptions")
r1, r2, r3, r4 = st.columns(4)
with r1:
    purchase_price = st.number_input("Expected purchase price ($)", min_value=0, value=130000, step=5000)
    rehab_cost = st.number_input("Estimated renovation budget ($)", min_value=0, value=65000, step=2500)
with r2:
    closing_holding = st.number_input("Closing + holding costs ($)", min_value=0, value=15000, step=1000)
    selling_cost_pct = st.number_input("Selling costs (% of resale)", min_value=0.0, max_value=20.0, value=6.0, step=0.5)
with r3:
    contingency_pct = st.number_input("Rehab contingency (%)", min_value=0.0, max_value=50.0, value=10.0, step=1.0)
    target_profit = st.number_input("Target profit ($)", min_value=0, value=30000, step=2500)
with r4:
    financing_cost = st.number_input("Financing costs ($)", min_value=0, value=0, step=1000)
    other_costs = st.number_input("Other costs ($)", min_value=0, value=0, step=1000)

# -------------------- Load data --------------------
if data_mode == "Upload CSV":
    if uploaded is not None:
        try:
            raw_comps = pd.read_csv(uploaded)
        except Exception as e:
            st.error(f"Could not read CSV: {e}")
            st.stop()
    else:
        st.warning("Upload a CSV to continue, or switch to demo data.")
        st.stop()
else:
    raw_comps = generate_sample_comps(latitude, longitude)

try:
    comps = normalize_comps(raw_comps)
except Exception as e:
    st.error(str(e))
    st.stop()

# -------------------- Comp matching --------------------
st.header("3. Comparable sales")
st.markdown(
    "The engine filters sales by recency, distance (when coordinates exist), property type and size. "
    "It then calculates a relevance score and uses adjusted sale prices in a weighted estimate."
)

subject = {
    "latitude": latitude, "longitude": longitude, "sqft": sqft, "beds": beds,
    "baths": baths, "property_type": property_type, "neighborhood": neighborhood,
    "renovation_grade": renovation_grade
}
scored = score_comps(
    comps, subject, radius_miles=radius, max_sale_age_months=months,
    max_comps=max_comps
)

if scored.empty:
    st.error("No comparable sales passed the current filters. Increase the radius / sale-age window or review your data.")
    st.stop()

st.subheader("Comparable properties selected")
show_cols = [c for c in [
    "address", "sale_date", "sale_price", "sqft", "beds", "baths",
    "distance_miles", "renovation_grade", "similarity_score",
    "adjusted_sale_price", "weighted_contribution"
] if c in scored.columns]
st.dataframe(scored[show_cols].style.format({
    "sale_price": "${:,.0f}", "adjusted_sale_price": "${:,.0f}",
    "distance_miles": "{:.2f}", "similarity_score": "{:.1%}",
    "weighted_contribution": "${:,.0f}"
}), use_container_width=True, hide_index=True)

arv_result = estimate_arv(scored)
if arv_result is None:
    st.error("Could not calculate an ARV from the selected comparables.")
    st.stop()

base_arv = arv_result["base_arv"]
low_arv = arv_result["low_arv"]
high_arv = arv_result["high_arv"]

# -------------------- Outputs --------------------
st.header("4. ARV estimate")
k1, k2, k3, k4 = st.columns(4)
k1.metric("Base ARV", f"${base_arv:,.0f}")
k2.metric("Conservative indication", f"${low_arv:,.0f}")
k3.metric("Upper indication", f"${high_arv:,.0f}")
k4.metric("Selected comps", f"{len(scored)}")

st.caption(
    "The low/base/high figures are empirical comp-price indications (weighted estimate and weighted dispersion), "
    "not guaranteed sale outcomes or formal appraisal opinions."
)

chart_df = scored[["address", "sale_price", "adjusted_sale_price"]].copy()
chart_df = chart_df.melt(id_vars="address", var_name="price_type", value_name="price")
fig = px.bar(chart_df, x="address", y="price", color="price_type", barmode="group",
             title="Comparable sale prices vs. adjusted prices")
st.plotly_chart(fig, use_container_width=True)

# -------------------- Investment underwriting --------------------
st.header("5. Fix-and-flip underwriting")
underwriting = calculate_underwriting(
    arv=base_arv, purchase_price=purchase_price, rehab_cost=rehab_cost,
    closing_holding=closing_holding, selling_cost_pct=selling_cost_pct,
    contingency_pct=contingency_pct, target_profit=target_profit,
    financing_cost=financing_cost, other_costs=other_costs
)
u1, u2, u3, u4 = st.columns(4)
u1.metric("Estimated project profit", f"${underwriting['estimated_profit']:,.0f}")
u2.metric("All-in cost before sale", f"${underwriting['total_cost_before_sale']:,.0f}")
u3.metric("Selling cost estimate", f"${underwriting['selling_cost']:,.0f}")
u4.metric("Maximum offer for target profit", f"${underwriting['max_purchase_price']:,.0f}")

if underwriting["estimated_profit"] < target_profit:
    st.warning("At the entered purchase price and cost assumptions, the deal does not meet the target profit.")
else:
    st.success("At the entered assumptions, the deal meets or exceeds the target profit.")

under_df = pd.DataFrame({
    "Item": ["Base ARV", "Purchase price", "Rehab budget incl. contingency",
             "Closing + holding", "Financing", "Other costs", "Selling costs",
             "Estimated profit", "Target profit", "Maximum purchase price"],
    "Amount ($)": [
        base_arv, purchase_price, underwriting["rehab_with_contingency"],
        closing_holding, financing_cost, other_costs, underwriting["selling_cost"],
        underwriting["estimated_profit"], target_profit, underwriting["max_purchase_price"]
    ]
})
st.dataframe(under_df.style.format({"Amount ($)": "${:,.0f}"}), use_container_width=True, hide_index=True)

# -------------------- Optional ML benchmark --------------------
st.header("6. Optional machine-learning benchmark")
st.info(
    "This is intentionally optional. It requires a historical transaction dataset with reliable sold prices "
    "and property characteristics. For ARV, train on verified renovated sales or explicitly model renovation condition."
)
with st.expander("Train a baseline model from a historical sales CSV"):
    ml_file = st.file_uploader("Historical sales CSV (separate from comp upload)", type=["csv"], key="ml_upload")
    if ml_file is not None:
        try:
            hist = pd.read_csv(ml_file)
            model, metrics, feature_cols = train_optional_model(hist)
            st.write("Validation metrics (chronological holdout where dates are available):")
            st.json(metrics)
            st.caption("This benchmark predicts transaction prices from the uploaded data. It is not automatically a renovation-aware ARV model.")
        except Exception as e:
            st.error(f"Model training failed: {e}")

# -------------------- Export --------------------
st.header("7. Export analysis")
report = {
    "address": address, "neighborhood": neighborhood, "property_type": property_type,
    "subject_sqft": sqft, "beds": beds, "baths": baths,
    "renovation_grade": renovation_grade, "base_arv": base_arv,
    "low_arv": low_arv, "high_arv": high_arv,
    "estimated_profit": underwriting["estimated_profit"],
    "max_purchase_price": underwriting["max_purchase_price"]
}
report_df = pd.DataFrame([report])
csv_buffer = io.StringIO()
scored.to_csv(csv_buffer, index=False)
st.download_button("Download selected comparables (CSV)", csv_buffer.getvalue(),
                   file_name="selected_comparables.csv", mime="text/csv")
st.download_button("Download ARV summary (CSV)", report_df.to_csv(index=False),
                   file_name="arv_summary.csv", mime="text/csv")

st.divider()
st.caption(
    "Important: This tool is an internal screening aid, not an appraisal, broker price opinion, guarantee, "
    "or substitute for licensed professional review. Verify sale records, condition, permits, title, zoning, "
    "flood exposure and all costs before making an acquisition decision."
)
