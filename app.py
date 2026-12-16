"""Baltimore ARV Engine: comps-based ARV estimation + fix-and-flip underwriting (Streamlit)."""
from __future__ import annotations

import hashlib
import io
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

import arv_engine as eng
import charts
import reports
import ui

APP_DIR = Path(__file__).parent
DATA_DIR = APP_DIR / "data"
MONEY = "dollar" if ui.NEW_API else "$%d"      # currency column format with thousands separators

st.set_page_config(page_title="Baltimore ARV Engine", page_icon="🏠", layout="wide", initial_sidebar_state="expanded")
ui.inject_css()

# ======================================================================================
# Defaults (every widget is keyed so presets, reset and examples can drive them)
# ======================================================================================
SETTING_DEFAULTS = dict(
    radius=0.75, max_age=12, max_comps=5, size_tol=30, same_type=True, same_nb=False,
    trend=0.30, size_adj=75, bed_adj=5000.0, bath_adj=8000.0, parking_adj=8000.0, lot_adj=2.0,
    gm_unren=0.62, gm_light=0.78, gm_mod=0.89, gm_full=1.00, gm_prem=1.10,
    bv_none=0.0, bv_unf=5000.0, bv_part=10000.0, bv_fin=15000.0,
    net_cap=15, gross_cap=25, excl_over=True, min_disp=5.0, nb_factor=0.65,
    w_location=30, w_size=20, w_type=10, w_condition=15, w_beds=8, w_baths=4, w_recency=8, w_adjust=5)
DEAL_DEFAULTS = dict(
    purchase_price=130000.0, rehab_cost=65000.0, contingency=10.0, hold_months=6.0, rehab_months=3.0, holding_pm=950.0,
    closing_pct=2.0, selling_pct=7.5, loan_pct_p=85.0, loan_pct_r=100.0, rate=10.5, points=2.0, lender_fees=0.0,
    interest_basis="Full commitment (conservative)", other_costs=0.0, target_profit=30000.0, target_margin=10.0, rule_pct=70.0)
SUBJECT_DEFAULTS = dict(
    rehab_scope="Moderate (kitchen & bath refresh)",
    sub_address="", nb_choice="Patterson Park", nb_other="", sub_type="Row house / townhouse", sub_sqft=1344, sub_beds=3,
    sub_baths=2.0, sub_year=1920, sub_lot=1100, sub_grade="Full", sub_basement="unfinished", sub_parking=0,
    use_geo=True, sub_lat=39.2905, sub_lon=-76.5890, coord_paste="", arv_mode="Base estimate", manual_arv=0.0, haircut=0.0,
    example_choice="(none)", data_src="Demo market (synthetic)")
for _k, _v in {**SETTING_DEFAULTS, **DEAL_DEFAULTS, **SUBJECT_DEFAULTS}.items():
    st.session_state.setdefault(_k, _v)
st.session_state.setdefault("manual_comps", [])
st.session_state.setdefault("scenarios", [])

TYPE_MAP = {"Row house / townhouse": "row house", "Single-family detached": "detached", "Condo": "condo", "Multi-family (2-4)": "multi"}
BASEMENTS = ["none", "unfinished", "partial", "finished"]
SRC_DEMO, SRC_MINI, SRC_UPLOAD = "Demo market (synthetic)", "Mini sample CSV (7 synthetic rows)", "Upload my comps"
ARV_MODES = ["Base estimate", "Conservative (low)", "Manual override"]
BASIS_OPTS = ["Full commitment (conservative)", "Rehab loan drawn over time"]
REHAB_SCOPES = {"Cosmetic (paint, floors, fixtures)": 25.0, "Moderate (kitchen & bath refresh)": 45.0,
                "Heavy (systems + kitchen + baths)": 70.0, "Full gut": 95.0}

# Example listings from the Bright MLS report of 7 Dec 2026 (coordinates are approximate neighborhood centres)
EXAMPLES = {
    "111 East Ave: Patterson Park, 3bd/2ba, heavy rehab": dict(
        addr="111 East Ave, Baltimore, MD 21224", nb="Patterson Park", sqft=1344, beds=3, baths=2.0, year=1900, lot=1022,
        lat=39.2905, lon=-76.5890, price=100000.0, rehab=85000.0, grade="Full"),
    "307 S Baylis St: Highlandtown, 2bd/1.5ba, light rehab": dict(
        addr="307 S Baylis St, Baltimore, MD 21224", nb="Highlandtown", sqft=1080, beds=2, baths=1.5, year=1920, lot=900,
        lat=39.2886, lon=-76.5648, price=130000.0, rehab=45000.0, grade="Full"),
    "131 N Streeper St: N. Patterson Park, 3bd/1ba, paint & carpet": dict(
        addr="131 N Streeper St, Baltimore, MD 21224", nb="Patterson Park", sqft=1008, beds=3, baths=1.0, year=1920, lot=1307,
        lat=39.2950, lon=-76.5880, price=144900.0, rehab=25000.0, grade="Full"),
    "3828 Bank St: Highlandtown, 3bd/1ba, below-average condition": dict(
        addr="3828 Bank St, Baltimore, MD 21224", nb="Highlandtown", sqft=1108, beds=3, baths=1.0, year=1920, lot=998,
        lat=39.2890, lon=-76.5640, price=129000.0, rehab=60000.0, grade="Full"),
}


# ---------------------------------------------------------------- callbacks
def reset_settings():
    for k, v in SETTING_DEFAULTS.items():
        st.session_state[k] = v


def apply_rehab_scope():
    psf = REHAB_SCOPES.get(st.session_state.get("rehab_scope"))
    if psf:
        st.session_state["rehab_cost"] = float(round(psf * st.session_state.get("sub_sqft", 1000) / 500) * 500)


def reset_deal():
    for k, v in DEAL_DEFAULTS.items():
        st.session_state[k] = v


def apply_relaxed():
    st.session_state.update(radius=1.5, max_age=24, size_tol=50, same_nb=False)


def estimate_trend_cb():
    t = eng.estimate_trend_pct_month(st.session_state.get("_comps_for_trend"))
    if t is None:
        st.session_state["_trend_msg"] = "Need at least 20 comps to estimate the market trend."
    else:
        st.session_state["trend"] = float(np.clip(round(t, 2), -2.0, 2.0))
        st.session_state["_trend_msg"] = f"Estimated market trend from the data: {t:+.2f}% per month."


def on_nb_change():
    c = st.session_state.get("_centers", {}).get(st.session_state.get("nb_choice"))
    if c:
        st.session_state["sub_lat"], st.session_state["sub_lon"] = float(c[0]), float(c[1])


def parse_coords_cb():
    txt = st.session_state.get("coord_paste", "")
    try:
        a, b = [float(x) for x in txt.replace(";", ",").split(",")[:2]]
        if -90 <= a <= 90 and -180 <= b <= 180:
            st.session_state["sub_lat"], st.session_state["sub_lon"], st.session_state["use_geo"] = a, b, True
    except ValueError:
        pass


def load_example_cb():
    ex = EXAMPLES.get(st.session_state.get("example_choice"))
    if not ex:
        return
    opts = st.session_state.get("_nb_options", [])
    st.session_state.update(
        sub_address=ex["addr"], sub_sqft=int(ex["sqft"]), sub_beds=int(ex["beds"]), sub_baths=float(ex["baths"]),
        sub_year=int(ex["year"]), sub_lot=int(ex["lot"]), sub_lat=ex["lat"], sub_lon=ex["lon"], use_geo=True,
        purchase_price=float(ex["price"]), rehab_cost=float(ex["rehab"]), sub_grade=ex["grade"], sub_type="Row house / townhouse")
    if ex["nb"] in opts:
        st.session_state["nb_choice"] = ex["nb"]
    else:
        st.session_state["nb_choice"], st.session_state["nb_other"] = "Other…", ex["nb"]


# ======================================================================================
# Data loading
# ======================================================================================
@st.cache_data(show_spinner=False)
def load_demo():
    return eng.normalize_comps(eng.generate_demo_market(), return_report=True)


@st.cache_data(show_spinner=False)
def load_mini():
    return eng.normalize_comps(pd.read_csv(DATA_DIR / "sample_comps.csv"), return_report=True)


@st.cache_data(show_spinner=False)
def parse_upload(name: str, content: bytes):
    raw = pd.read_excel(io.BytesIO(content)) if name.lower().endswith((".xlsx", ".xls")) else pd.read_csv(io.BytesIO(content))
    return eng.normalize_comps(raw, return_report=True)


@st.cache_data(show_spinner=False)
def run_ml(comps: pd.DataFrame):
    return eng.train_ml(comps)


@st.cache_data(show_spinner=False)
def read_file(path: str) -> bytes:
    return Path(path).read_bytes()


def csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


# ======================================================================================
# Sidebar
# ======================================================================================
with st.sidebar:
    st.markdown("### 🏠 ARV Engine")
    st.caption("Comps-based After-Repair-Value estimates with a built-in fix-and-flip underwriter.")
    st.radio("Comparable sales data", [SRC_DEMO, SRC_MINI, SRC_UPLOAD], key="data_src")
    load_warning = None
    base_comps, base_report = None, None
    if st.session_state.data_src == SRC_UPLOAD:
        up = st.file_uploader("Sold comps (CSV or Excel)", type=["csv", "xlsx", "xls"], key="comps_upload")
        st.caption("Required: address, sale_date, sale_price, sqft, beds, baths, property_type. "
                   "Optional: latitude, longitude, neighborhood, renovation_grade, lot_sqft, basement, parking.")
        st.download_button("⬇ Comps template", read_file(str(DATA_DIR / "comps_template.csv")), "comps_template.csv", "text/csv")
        if up is not None:
            try:
                base_comps, base_report = parse_upload(up.name, up.getvalue())
            except Exception as exc:  # noqa: BLE001
                load_warning = f"Could not read the file: {exc}"
        else:
            load_warning = "Upload a file to use your own data. Showing the demo market meanwhile."
    elif st.session_state.data_src == SRC_MINI:
        base_comps, base_report = load_mini()
    if base_comps is None:
        base_comps, base_report = load_demo()
    if load_warning:
        st.warning(load_warning)

    comps = base_comps
    if st.session_state["manual_comps"]:
        man = eng.normalize_comps(pd.DataFrame(st.session_state["manual_comps"]))
        comps = pd.concat([base_comps, man], ignore_index=True)
        st.info(f"{len(man)} manual comp(s) added.")
    st.session_state["_comps_for_trend"] = comps
    synthetic = comps["source"].astype(str).str.contains("ynthetic", case=False).mean() > 0.5
    if synthetic:
        st.warning("Synthetic demo data: illustrates how the tool works. **Not real Baltimore sales.**", icon="🧪")

    st.divider()
    with st.expander("Comp filters", expanded=True):
        st.slider("Search radius (miles)", 0.1, 3.0, step=0.05, key="radius")
        st.slider("Max sale age (months)", 3, 36, key="max_age")
        st.slider("Max comps used", 3, 10, key="max_comps")
        st.slider("Size tolerance (± % of subject sqft)", 10, 60, key="size_tol")
        st.checkbox("Same property type only", key="same_type")
        st.checkbox("Same neighborhood only", key="same_nb")
        st.checkbox("Exclude over-adjusted comps by default", key="excl_over",
                    help="Comps whose net or gross adjustments exceed the caps below are left out unless you tick them manually.")
    with st.expander("Adjustment assumptions"):
        st.number_input("Market trend (% per month)", -2.0, 2.0, step=0.05, format="%.2f", key="trend")
        st.button("Estimate trend from data", on_click=estimate_trend_cb, key="btn_trend")
        if st.session_state.get("_trend_msg"):
            st.caption(st.session_state["_trend_msg"])
        st.slider("Marginal $/sqft as % of median comp $/sqft", 20, 100, key="size_adj")
        st.number_input("$ per bedroom", 0.0, 50000.0, step=500.0, key="bed_adj")
        st.number_input("$ per bathroom", 0.0, 50000.0, step=500.0, key="bath_adj")
        st.number_input("$ per parking space", 0.0, 50000.0, step=500.0, key="parking_adj")
        st.number_input("$ per lot sqft", 0.0, 50.0, step=0.5, key="lot_adj")
        st.caption("Renovation grade value multipliers (Full = 1.00)")
        g1c, g2c = st.columns(2)
        g1c.number_input("Unrenovated", 0.3, 1.0, step=0.01, key="gm_unren")
        g2c.number_input("Light", 0.4, 1.1, step=0.01, key="gm_light")
        g1c.number_input("Moderate", 0.5, 1.1, step=0.01, key="gm_mod")
        g2c.number_input("Full", 0.8, 1.2, step=0.01, key="gm_full")
        g1c.number_input("Premium", 0.9, 1.5, step=0.01, key="gm_prem")
        st.caption("Basement value ($)")
        b1, b2 = st.columns(2)
        b1.number_input("None", 0.0, 50000.0, step=500.0, key="bv_none")
        b2.number_input("Unfinished", 0.0, 50000.0, step=500.0, key="bv_unf")
        b1.number_input("Partial", 0.0, 50000.0, step=500.0, key="bv_part")
        b2.number_input("Finished", 0.0, 50000.0, step=500.0, key="bv_fin")
        st.slider("Net adjustment cap (%)", 5, 40, key="net_cap")
        st.slider("Gross adjustment cap (%)", 10, 60, key="gross_cap")
        st.slider("Minimum ± range around ARV (%)", 0.0, 10.0, step=0.5, key="min_disp")
    with st.expander("Similarity weights"):
        st.caption("Relative importance when ranking comps. Values are normalised automatically.")
        for key, label in (("w_location", "Location"), ("w_size", "Size"), ("w_type", "Property type"), ("w_condition", "Condition"),
                           ("w_beds", "Bedrooms"), ("w_baths", "Bathrooms"), ("w_recency", "Recency"), ("w_adjust", "Low adjustments")):
            st.slider(label, 0, 50, key=key)
        st.slider("Different-neighborhood location penalty", 0.5, 1.0, step=0.05, key="nb_factor",
                  help="Multiplier applied to the location score when the neighborhood label differs from the subject's.")
    st.button("↺ Reset model settings", on_click=reset_settings, key="btn_reset")
    st.caption("Built for Summit Dev Holdings. Estimates are decision support, not appraisals.")

settings = eng.ValuationSettings(
    radius_miles=float(st.session_state.radius), max_age_months=float(st.session_state.max_age), max_comps=int(st.session_state.max_comps),
    size_tolerance_pct=float(st.session_state.size_tol), same_type_only=bool(st.session_state.same_type),
    same_neighborhood_only=bool(st.session_state.same_nb), trend_pct_month=float(st.session_state.trend),
    size_adj_pct=float(st.session_state.size_adj), bed_adj=float(st.session_state.bed_adj), bath_adj=float(st.session_state.bath_adj),
    parking_adj=float(st.session_state.parking_adj), lot_adj_per_sqft=float(st.session_state.lot_adj),
    grade_multipliers={"Unrenovated": float(st.session_state.gm_unren), "Light": float(st.session_state.gm_light),
                       "Moderate": float(st.session_state.gm_mod), "Full": float(st.session_state.gm_full),
                       "Premium": float(st.session_state.gm_prem)},
    basement_values={"none": float(st.session_state.bv_none), "unfinished": float(st.session_state.bv_unf),
                     "partial": float(st.session_state.bv_part), "finished": float(st.session_state.bv_fin)},
    net_adj_cap_pct=float(st.session_state.net_cap), gross_adj_cap_pct=float(st.session_state.gross_cap),
    exclude_over_adjusted=bool(st.session_state.excl_over), min_dispersion_pct=float(st.session_state.min_disp),
    neighborhood_mismatch_factor=float(st.session_state.nb_factor),
    weights={"location": st.session_state.w_location, "size": st.session_state.w_size, "type": st.session_state.w_type,
             "condition": st.session_state.w_condition, "beds": st.session_state.w_beds, "baths": st.session_state.w_baths,
             "recency": st.session_state.w_recency, "adjustments": st.session_state.w_adjust})

# ======================================================================================
# Header + subject property
# ======================================================================================
ui.hero("Baltimore ARV Engine", "Estimate After-Repair Value from adjusted comparable sales, then stress-test the deal.")

centers = (comps[comps["neighborhood"].astype(str) != ""].dropna(subset=["latitude", "longitude"])
           .groupby("neighborhood")[["latitude", "longitude"]].mean().round(5))
st.session_state["_centers"] = {n: (r.latitude, r.longitude) for n, r in centers.iterrows()}
nb_options = ["(not set)"] + sorted(centers.index.tolist()) + ["Other…"]
st.session_state["_nb_options"] = nb_options
if st.session_state.nb_choice not in nb_options:
    st.session_state["nb_other"] = st.session_state.nb_choice          # keep the name if the data set changes
    st.session_state["nb_choice"] = "Other…"
elif st.session_state.nb_choice == "Other…" and st.session_state.nb_other in nb_options[1:-1]:
    st.session_state["nb_choice"] = st.session_state.nb_other        # restore when it exists again

with st.expander("📍 Subject property", expanded=True):
    top1, top2 = st.columns([2, 2])
    top1.selectbox("Quick start: load an example listing (Bright MLS, 7 Dec 2026)", ["(none)"] + list(EXAMPLES), key="example_choice",
                   on_change=load_example_cb, help="Loads size, price and a rehab estimate. Coordinates are approximate neighborhood centres.")
    top2.text_input("Address / label", key="sub_address", placeholder="e.g. 111 East Ave, Baltimore, MD 21224")
    c1, c2, c3, c4 = st.columns([1.3, 1.3, 1, 1])
    c1.selectbox("Neighborhood", nb_options, key="nb_choice", on_change=on_nb_change)
    if st.session_state.nb_choice == "Other…":
        c1.text_input("Neighborhood name", key="nb_other")
    c2.selectbox("Property type", list(TYPE_MAP), key="sub_type")
    c3.number_input("Living area (sqft)", 300, 6000, step=10, key="sub_sqft")
    c4.number_input("Year built", 1800, 2026, step=1, key="sub_year")
    d1, d2, d3, d4, d5 = st.columns(5)
    d1.number_input("Bedrooms", 0, 10, step=1, key="sub_beds")
    d2.number_input("Bathrooms", 0.0, 8.0, step=0.5, key="sub_baths")
    d3.selectbox("Planned renovation grade", eng.GRADES, key="sub_grade",
                 help="The condition you plan to deliver. ARV compares comps against this grade.")
    d4.selectbox("Basement (after reno)", BASEMENTS, key="sub_basement")
    d5.number_input("Parking spaces", 0, 6, step=1, key="sub_parking")
    e1, e2, e3, e4 = st.columns([1, 1, 1, 1.4])
    e1.number_input("Lot size (sqft)", 0, 50000, step=50, key="sub_lot")
    e2.checkbox("Use coordinates", key="use_geo", help="Distance-based comp search. Turn off to match on neighborhood only.")
    e3.number_input("Latitude", 38.0, 40.5, step=0.0005, format="%.5f", key="sub_lat", disabled=not st.session_state.use_geo)
    e4.number_input("Longitude", -78.0, -75.0, step=0.0005, format="%.5f", key="sub_lon", disabled=not st.session_state.use_geo)
    st.text_input("Paste coordinates from a map (lat, lon)", key="coord_paste", on_change=parse_coords_cb,
                  placeholder="39.2905, -76.5890", help="Right-click a spot in Google Maps and copy the coordinates.")

nb_name = st.session_state.nb_other if st.session_state.nb_choice == "Other…" else ("" if st.session_state.nb_choice == "(not set)" else st.session_state.nb_choice)
subject = eng.make_subject(
    address=st.session_state.sub_address, neighborhood=nb_name, property_type=TYPE_MAP[st.session_state.sub_type],
    sqft=float(st.session_state.sub_sqft), beds=float(st.session_state.sub_beds), baths=float(st.session_state.sub_baths),
    year_built=float(st.session_state.sub_year), lot_sqft=float(st.session_state.sub_lot), basement=st.session_state.sub_basement,
    parking=float(st.session_state.sub_parking), renovation_grade=st.session_state.sub_grade,
    latitude=float(st.session_state.sub_lat) if st.session_state.use_geo else np.nan,
    longitude=float(st.session_state.sub_lon) if st.session_state.use_geo else np.nan)

candidates = eng.find_candidates(comps, subject, settings)

tab_arv, tab_deal, tab_sens, tab_batch, tab_ml, tab_data, tab_help = st.tabs(
    ["🏠 ARV estimate", "💰 Deal underwriting", "📈 Sensitivity", "🗂 Batch ARV", "🎯 Accuracy & ML", "📊 Data", "ℹ️ How it works"])

selected = eng.select_comps(candidates)
est, conf, arv_used = None, None, None
mode_note = ""

# ======================================================================================
# TAB 1: ARV estimate
# ======================================================================================
with tab_arv:
    kpi_box = st.container()
    if candidates.empty:
        st.warning("No comparable sales pass the current filters.")
        relaxed = replace(settings, radius_miles=1.5, max_age_months=24, size_tolerance_pct=50, same_neighborhood_only=False)
        n_rel = len(eng.find_candidates(comps, subject, relaxed))
        if n_rel:
            st.info(f"With a 1.5-mile radius, 24-month window and ±50% size, **{n_rel}** candidate(s) would be found.")
            st.button("Apply relaxed filters", on_click=apply_relaxed, key="btn_relax")
        else:
            st.info("Try loading more comps (Data source in the sidebar) or add manual comps below.")
    else:
        sig = hashlib.md5(repr((subject, settings.to_dict(), len(comps), st.session_state.data_src)).encode()).hexdigest()[:10]
        st.markdown("#### Comparable sales")
        st.caption(f"{len(candidates)} candidate comps passed the filters. The top {settings.max_comps} are ticked; "
                   "tick or untick **Use** to change the selection. Everything below updates instantly.")
        view = pd.DataFrame({
            "Use": candidates["default_include"].to_numpy(bool), "Rank": candidates["rank"],
            "Address": candidates["address"], "Neighborhood": candidates["neighborhood"],
            "Sold": pd.to_datetime(candidates["sale_date"]).dt.date, "Sale price": candidates["sale_price"],
            "Sqft": candidates["sqft"].astype(int), "Bd/Ba": candidates["beds"].astype(int).astype(str) + "/" + candidates["baths"].astype(str),
            "Condition": candidates["renovation_grade"], "Miles": candidates["distance_miles"].round(2),
            "Age (mo)": candidates["sale_age_months"].round(1), "Score": (candidates["similarity_score"] * 100).round(0),
            "Net adj %": (candidates["net_adj_pct"] * 100).round(1), "Adjusted price": candidates["adjusted_price"].round(0),
            "Flag": np.where(candidates["over_adjusted"], "over-adjusted", "")})
        edited = ui.editor(
            view, key=f"comp_editor_{sig}", hide_index=True, disabled=[c for c in view.columns if c != "Use"],
            column_config={
                "Use": st.column_config.CheckboxColumn("Use", help="Include this comp in the ARV"),
                "Sale price": st.column_config.NumberColumn(format=MONEY),
                "Adjusted price": st.column_config.NumberColumn(format=MONEY),
                "Net adj %": st.column_config.NumberColumn(format="%.1f%%"),
                "Score": st.column_config.ProgressColumn("Score", min_value=0, max_value=100, format="%d"),
                "Miles": st.column_config.NumberColumn(format="%.2f")})
        include = edited["Use"].to_numpy(bool)
        selected = eng.select_comps(candidates, include)
        est = eng.estimate_arv(selected, settings)

        if est is None:
            st.warning("Tick at least one comp to compute an ARV.")
        else:
            conf = eng.confidence_score(selected, est, subject, settings)
            st.markdown("#### ARV used for underwriting")
            m1, m2, m3 = st.columns([2.2, 1, 1])
            m1.radio("Which value should the deal model use?", ARV_MODES, horizontal=True, key="arv_mode")
            if st.session_state.arv_mode == "Manual override":
                m2.number_input("Manual ARV ($)", 0.0, 5_000_000.0, step=1000.0, key="manual_arv")
            elif st.session_state.arv_mode == "Base estimate":
                m2.number_input("Safety haircut (%)", 0.0, 20.0, step=0.5, key="haircut",
                                help="Knock this % off the base ARV before underwriting.")
            arv_used = eng.choose_arv(est, st.session_state.arv_mode, st.session_state.manual_arv, st.session_state.haircut)
            if arv_used is None or arv_used <= 0:
                arv_used = est["base_arv"]
                m3.warning("Enter a manual ARV > 0; using base estimate.")
            mode_note = {"Base estimate": f"base estimate{' less ' + str(st.session_state.haircut) + '% haircut' if st.session_state.haircut else ''}",
                         "Conservative (low)": "low end of the range", "Manual override": "manual override"}[st.session_state.arv_mode]

            with kpi_box:
                k1, k2, k3, k4, k5 = st.columns(5)
                with k1:
                    ui.kpi("Base ARV", ui.money(est["base_arv"]), f"{ui.money(est['base_arv'] / subject['sqft'])}/sqft", "blue")
                with k2:
                    ui.kpi("Indicative range", f"${est['low_arv'] / 1000:,.0f}K–${est['high_arv'] / 1000:,.0f}K",
                           f"±{ui.money(est['range_half_width'])}")
                with k3:
                    ui.kpi("Confidence", f"{conf['score']:.0f}/100", conf["label"], conf["tone"])
                with k4:
                    ui.kpi("Comps used", f"{est['n']}", f"of {len(candidates)} candidates")
                with k5:
                    ui.kpi("ARV for underwriting", ui.money(arv_used), mode_note, "green")
            st.write("")
            ui.show_chart(charts.arv_range(est, selected), key="arv_range")

            left, right = st.columns([1.15, 1])
            with left:
                st.markdown("#### Confidence breakdown")
                ui.confidence_panel(conf)
            with right:
                st.markdown("#### Why this ARV?")
                top = selected.sort_values("weight", ascending=False).iloc[0]
                st.markdown(
                    f"- **{est['n']}** comp(s), weighted by similarity, give a base ARV of **{ui.money(est['base_arv'])}** "
                    f"(weighted median {ui.money(est['median_arv'])}).\n"
                    f"- Heaviest comp: **{top['address'].replace(' (SYNTHETIC)', '')}** ({top['weight']:.0%} weight), sold "
                    f"{ui.money(top['sale_price'])}, adjusted to **{ui.money(top['adjusted_price'])}**.\n"
                    f"- Adjusted comps range from {ui.money(est['min_adjusted'])} to {ui.money(est['max_adjusted'])}; "
                    f"dispersion is {est['cv']:.1%}.\n"
                    f"- The comps are valued as if renovated to **{subject['renovation_grade']}** condition.")
                st.caption("The range is ±max(weighted standard deviation, minimum %) and is indicative, not a statistical guarantee.")

            r1, r2 = st.columns(2)
            with r1:
                ui.show_chart(charts.price_compare(selected, est["base_arv"], est["low_arv"], est["high_arv"]), key="price_compare")
            with r2:
                ui.show_chart(charts.adjustment_stack(selected), key="adj_stack")
            r3, r4 = st.columns(2)
            with r3:
                geo_fig = charts.comp_map(candidates, list(candidates.index[include]), subject)
                if geo_fig is not None:
                    st.markdown("**Map** (blue = used, grey = candidate, red = subject)")
                    ui.show_chart(geo_fig, key="comp_map")
                else:
                    st.info("Add coordinates to the comps and subject to see the map.")
            with r4:
                ui.show_chart(charts.ppsf_scatter(selected, subject["sqft"], est["base_arv"]), key="ppsf_scatter")

            with st.expander("Adjustment grid (all dollar adjustments per comp)"):
                grid = selected[["address", "sale_price", "adj_time", "adj_size", "adj_beds", "adj_baths", "adj_basement",
                                 "adj_parking", "adj_lot", "adj_condition", "net_adj", "adjusted_price", "weight"]].copy()
                grid.columns = ["Comp", "Sale price", "Market time", "Size", "Beds", "Baths", "Basement", "Parking", "Lot",
                                "Condition", "Net adjustment", "Adjusted price", "Weight"]
                money_cols = [c for c in grid.columns if c not in ("Comp", "Weight")]
                grid[money_cols] = grid[money_cols].round(0)
                grid["Weight"] = grid["Weight"] * 100
                cfg = {c: st.column_config.NumberColumn(format=MONEY) for c in money_cols}
                cfg["Weight"] = st.column_config.NumberColumn(format="%.0f%%")
                ui.show_df(grid, hide_index=True, column_config=cfg)
            with st.expander("Add a comp manually"):
                with st.form("manual_comp_form", clear_on_submit=True):
                    f1, f2, f3 = st.columns(3)
                    m_addr = f1.text_input("Address")
                    m_date = f2.date_input("Sale date", value=datetime.today().date())
                    m_price = f3.number_input("Sale price ($)", 0.0, 5_000_000.0, step=1000.0)
                    g1, g2, g3, g4 = st.columns(4)
                    m_sqft = g1.number_input("Sqft", 0, 6000, value=1200, step=10)
                    m_beds = g2.number_input("Beds", 0, 10, value=3)
                    m_baths = g3.number_input("Baths", 0.0, 8.0, value=1.5, step=0.5)
                    m_grade = g4.selectbox("Condition", eng.GRADES, index=3)
                    h1, h2, h3 = st.columns(3)
                    m_nb = h1.text_input("Neighborhood")
                    m_lat = h2.number_input("Latitude", 0.0, 90.0, value=float(st.session_state.sub_lat), format="%.5f")
                    m_lon = h3.number_input("Longitude", -180.0, 0.0, value=float(st.session_state.sub_lon), format="%.5f")
                    if st.form_submit_button("Add comp"):
                        if m_price > 0 and m_sqft > 0:
                            st.session_state["manual_comps"].append(dict(
                                address=m_addr or "Manual comp", sale_date=str(m_date), sale_price=m_price, sqft=m_sqft, beds=m_beds,
                                baths=m_baths, property_type=TYPE_MAP[st.session_state.sub_type], latitude=m_lat, longitude=m_lon,
                                neighborhood=m_nb, renovation_grade=m_grade, source="Manual entry"))
                            st.rerun()
                        else:
                            st.error("Enter a sale price and size.")
                if st.session_state["manual_comps"]:
                    if st.button("Remove all manual comps", key="btn_clear_manual"):
                        st.session_state["manual_comps"] = []
                        st.rerun()

# ======================================================================================
# TAB 2: Deal underwriting
# ======================================================================================
deal_inputs = eng.DealInputs(
    purchase_price=float(st.session_state.purchase_price), rehab_cost=float(st.session_state.rehab_cost),
    contingency_pct=float(st.session_state.contingency), hold_months=float(st.session_state.hold_months),
    rehab_months=float(st.session_state.rehab_months), holding_per_month=float(st.session_state.holding_pm),
    buyer_closing_pct=float(st.session_state.closing_pct), selling_cost_pct=float(st.session_state.selling_pct),
    loan_pct_purchase=float(st.session_state.loan_pct_p), loan_pct_rehab=float(st.session_state.loan_pct_r),
    interest_rate_pct=float(st.session_state.rate), points_pct=float(st.session_state.points),
    lender_fees=float(st.session_state.lender_fees),
    interest_basis="full" if st.session_state.interest_basis == BASIS_OPTS[0] else "drawn",
    other_costs=float(st.session_state.other_costs), target_profit=float(st.session_state.target_profit),
    target_margin_pct=float(st.session_state.target_margin), rule_factor_pct=float(st.session_state.rule_pct))
deal = eng.calculate_deal(arv_used, deal_inputs) if arv_used else None

with tab_deal:
    inp, out = st.columns([1, 1.7], gap="large")
    with inp:
        st.markdown("#### Inputs")
        with st.expander("Purchase & rehab", expanded=True):
            st.number_input("Purchase price ($)", 0.0, 5_000_000.0, step=1000.0, key="purchase_price")
            st.number_input("Rehab budget before contingency ($)", 0.0, 1_000_000.0, step=1000.0, key="rehab_cost")
            st.number_input("Contingency (%)", 0.0, 40.0, step=1.0, key="contingency")
            st.number_input("Other costs ($)", 0.0, 500_000.0, step=500.0, key="other_costs")
            st.selectbox("Quick rehab estimate by scope", list(REHAB_SCOPES), key="rehab_scope", on_change=apply_rehab_scope,
                         help="Sets the rehab budget to scope $/sqft × the subject's size. Replace with a contractor bid when you have one.")
        with st.expander("Timeline & carrying costs", expanded=True):
            st.number_input("Total hold (months)", 1.0, 36.0, step=0.5, key="hold_months")
            st.number_input("Rehab duration (months)", 0.5, 24.0, step=0.5, key="rehab_months")
            st.number_input("Holding costs ($/month)", 0.0, 10000.0, step=50.0, key="holding_pm")
            st.number_input("Buyer closing costs (%)", 0.0, 10.0, step=0.25, key="closing_pct")
            st.number_input("Selling costs (% of ARV)", 0.0, 15.0, step=0.25, key="selling_pct")
        with st.expander("Financing (hard money)"):
            st.number_input("Loan: % of purchase price", 0.0, 100.0, step=1.0, key="loan_pct_p")
            st.number_input("Loan: % of rehab budget", 0.0, 100.0, step=1.0, key="loan_pct_r")
            st.number_input("Interest rate (% per year)", 0.0, 25.0, step=0.25, key="rate")
            st.number_input("Origination points (%)", 0.0, 6.0, step=0.25, key="points")
            st.number_input("Lender fees ($)", 0.0, 50_000.0, step=100.0, key="lender_fees")
            st.radio("Interest basis", BASIS_OPTS, key="interest_basis",
                     help="Full commitment charges interest on the whole loan for the entire hold. "
                          "Drawn assumes the rehab loan is released evenly during the renovation.")
            st.caption("Set both loan percentages to 0 to model an all-cash deal.")
        with st.expander("Targets"):
            st.number_input("Target profit ($)", 0.0, 500_000.0, step=1000.0, key="target_profit")
            st.number_input("Target margin (% of ARV)", 0.0, 40.0, step=0.5, key="target_margin")
            st.number_input("70% Rule factor (%)", 50.0, 90.0, step=1.0, key="rule_pct")
        st.button("↺ Reset deal inputs", on_click=reset_deal, key="btn_reset_deal")
    with out:
        if deal is None:
            st.info("Select at least one comp on the **ARV estimate** tab to underwrite the deal.")
        else:
            ui.verdict_banner(deal["verdict"], deal["tone"], deal["reasons"], deal["recommended_max_offer"])
            st.caption(f"Underwritten at ARV {ui.money(arv_used)} ({mode_note}).")
            a1, a2, a3, a4 = st.columns(4)
            with a1:
                ui.kpi("Net profit", ui.money(deal["profit"]), f"target {ui.money(deal_inputs.target_profit)}",
                       "green" if deal["meets_profit"] else "red")
            with a2:
                ui.kpi("Margin on ARV", ui.pct(deal["margin"]), f"target {deal_inputs.target_margin_pct:.0f}%",
                       "green" if deal["meets_margin"] else "red")
            with a3:
                ui.kpi("Cash-on-cash", ui.pct(deal["roi"]), f"{ui.pct(deal['annualized_roi'], 0)} annualized")
            with a4:
                ui.kpi("Cash needed", ui.money(deal["equity"]), f"{deal['equity_multiple']:.2f}x multiple")
            st.write("")
            b1, b2, b3, b4 = st.columns(4)
            with b1:
                ui.kpi("All-in cost", ui.money(deal["total_cost"]), f"loan {ui.money(deal['loan_total'])}")
            with b2:
                ui.kpi("Breakeven ARV", ui.money(deal["breakeven_arv"]), f"{ui.pct(deal['cushion'])} cushion",
                       "green" if deal["cushion"] > 0.1 else "amber" if deal["cushion"] > 0 else "red")
            with b3:
                ui.kpi("70% Rule max offer", ui.money(deal["max_offer_70"]), "PASS" if deal["passes_70"] else
                       f"over by {ui.money(-deal['headroom_70'])}", "green" if deal["passes_70"] else "red")
            with b4:
                ui.kpi("Recommended max offer", ui.money(deal["recommended_max_offer"]),
                       f"{ui.money(deal['recommended_max_offer'] - deal_inputs.purchase_price)} vs price", "blue")
            st.write("")
            ui.show_chart(charts.waterfall(deal), key="waterfall")
            mo = pd.DataFrame({
                "Method": ["70% Rule", f"Target profit {ui.money(deal_inputs.target_profit)}",
                           f"Target margin {deal_inputs.target_margin_pct:.0f}%", "Recommended (lowest)"],
                "Max purchase price": [deal["max_offer_70"], deal["max_price_target_profit"], deal["max_price_target_margin"],
                                       deal["recommended_max_offer"]]})
            mo["Gap to current price"] = mo["Max purchase price"] - deal_inputs.purchase_price
            mo[["Max purchase price", "Gap to current price"]] = mo[["Max purchase price", "Gap to current price"]].round(0)
            st.markdown("#### Maximum offer by method")
            ui.show_df(mo, hide_index=True, column_config={
                "Max purchase price": st.column_config.NumberColumn(format=MONEY),
                "Gap to current price": st.column_config.NumberColumn(format=MONEY)})
            prices = list(np.linspace(max(deal_inputs.purchase_price * 0.5, 1000), deal_inputs.purchase_price * 1.6, 40))
            profits = [eng.calculate_deal(arv_used, replace(deal_inputs, purchase_price=p))["profit"] for p in prices]
            ui.show_chart(charts.profit_curve(prices, profits, deal_inputs.purchase_price, {
                "70% Rule": deal["max_offer_70"], "Recommended": deal["recommended_max_offer"]}), key="profit_curve")
            with st.expander("Detailed numbers"):
                rows = [("ARV", deal["arv"]), ("Purchase price", deal_inputs.purchase_price), ("Buyer closing", deal["closing"]),
                        ("Rehab + contingency", deal["rehab_total"]), ("Holding costs", deal["holding"]), ("Interest", deal["interest"]),
                        ("Points", deal["points"]), ("Lender fees", deal["lender_fees"]), ("Other costs", deal["other_costs"]),
                        ("Total project cost", deal["total_cost"]), ("Loan: purchase", deal["loan_purchase"]),
                        ("Loan: rehab", deal["loan_rehab"]), ("Cash needed", deal["equity"]), ("Selling costs", deal["selling_cost"]),
                        ("Net sale proceeds", deal["net_sale"]), ("Net profit", deal["profit"])]
                ui.show_df(pd.DataFrame(rows, columns=["Line", "Amount"]).assign(Amount=lambda d: d["Amount"].round(0)), hide_index=True,
                           column_config={"Amount": st.column_config.NumberColumn(format=MONEY)})

            st.markdown("#### Save & export")
            s1, s2, s3 = st.columns([1, 1, 1])
            if s1.button("💾 Save scenario", key="btn_save"):
                st.session_state["scenarios"].append({
                    "Saved": datetime.now().strftime("%Y-%m-%d %H:%M"), "Property": subject["address"] or "(no label)",
                    "Sqft": subject["sqft"], "Base ARV $": round(est["base_arv"]) if est else None, "ARV used $": round(arv_used),
                    "Confidence": conf["score"] if conf else None, "Comps": est["n"] if est else 0,
                    "Price $": deal_inputs.purchase_price, "Rehab $": deal_inputs.rehab_cost, "Profit $": round(deal["profit"]),
                    "Margin %": round(deal["margin"] * 100, 1), "Cash needed $": round(deal["equity"]),
                    "Recommended max offer $": round(deal["recommended_max_offer"]), "Verdict": deal["verdict"]})
                st.toast("Scenario saved", icon="✅")
            grids = {"Profit ARV vs rehab": eng.profit_grid(arv_used, deal_inputs, [-0.1, -0.05, 0, 0.05, 0.1], [0, 0.1, 0.2, 0.3]),
                     "Profit price vs hold": eng.price_hold_grid(arv_used, deal_inputs, [-10000, -5000, 0, 5000, 10000], [4, 5, 6, 7, 8])}
            xl = reports.build_excel_report(subject, est, conf, selected, candidates, deal_inputs.__dict__, deal, settings.to_dict(), grids)
            s2.download_button("⬇ Excel report", xl, f"arv_report_{datetime.now():%Y%m%d_%H%M}.xlsx",
                               "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", key="dl_report")
            s3.download_button("⬇ Selected comps (CSV)", csv_bytes(selected), "selected_comps.csv", "text/csv", key="dl_comps")
    if st.session_state["scenarios"]:
        st.markdown("#### Saved scenarios")
        sc = pd.DataFrame(st.session_state["scenarios"])
        ui.show_df(sc, hide_index=True)
        k1, k2, _ = st.columns([1, 1, 3])
        k1.download_button("⬇ Scenarios (Excel)", reports.scenarios_to_excel(st.session_state["scenarios"]), "scenarios.xlsx",
                           "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", key="dl_scen")
        if k2.button("Clear scenarios", key="btn_clear_scen"):
            st.session_state["scenarios"] = []
            st.rerun()

# ======================================================================================
# TAB 3: Sensitivity
# ======================================================================================
with tab_sens:
    if deal is None:
        st.info("Select comps on the **ARV estimate** tab first.")
    else:
        st.caption(f"All grids use the current deal inputs and an ARV of {ui.money(arv_used)}. "
                   "Green = at or above your target profit, red = below it.")
        c1, c2, c3 = st.columns(3)
        arv_span = c1.select_slider("ARV range (±)", [5, 10, 15, 20], value=10, key="sens_arv") / 100
        over_max = c2.select_slider("Max rehab overrun", [10, 20, 30, 40, 50], value=30, key="sens_over") / 100
        swing = c3.select_slider("Tornado swing (±)", [5, 10, 15, 20], value=10, key="sens_swing") / 100
        arv_steps = list(np.round(np.linspace(-arv_span, arv_span, 5), 4))
        over_steps = list(np.round(np.linspace(0, over_max, 4), 4))
        g1 = eng.profit_grid(arv_used, deal_inputs, arv_steps, over_steps)
        left, right = st.columns(2)
        with left:
            ui.show_chart(charts.heatmap(g1, "Net profit: ARV change vs rehab overrun", deal_inputs.target_profit), key="hm1")
        hold_opts = sorted({max(1.0, deal_inputs.hold_months + d) for d in (-2, -1, 0, 1, 2, 3)})
        step = max(2500.0, round(deal_inputs.purchase_price * 0.05 / 2500) * 2500)
        price_steps = [-2 * step, -step, 0, step, 2 * step]
        g2 = eng.price_hold_grid(arv_used, deal_inputs, price_steps, hold_opts)
        with right:
            ui.show_chart(charts.heatmap(g2, "Net profit: price change vs hold time", deal_inputs.target_profit), key="hm2")
        ui.show_chart(charts.tornado_chart(eng.tornado(arv_used, deal_inputs, swing), swing), key="tornado")
        worst = float(g1.to_numpy().min())
        st.markdown(f"**Reading the grids:** the profit ranges from **{ui.money(worst)}** (worst corner) to "
                    f"**{ui.money(float(g1.to_numpy().max()))}** (best corner). Breakeven ARV is **{ui.money(deal['breakeven_arv'])}**.")

# ======================================================================================
# TAB 4: Batch ARV
# ======================================================================================
with tab_batch:
    st.markdown("#### Batch ARV for a whole sheet of properties")
    st.caption("Upload your deal-sourcing sheet (one row per property) and get Est ARV Low / Base / High, a confidence score, "
               "a 70% Rule max offer and a verdict for each row. Uses the model settings in the sidebar.")
    bc1, bc2 = st.columns([1, 1])
    with bc1:
        st.download_button("⬇ Subject sheet template", read_file(str(DATA_DIR / "subjects_template.csv")), "subjects_template.csv", "text/csv", key="dl_subj_t")
        bup = st.file_uploader("Subject properties (CSV or Excel)", type=["csv", "xlsx", "xls"], key="batch_upload")
        st.caption("Required: address, sqft. Helpful: beds, baths, neighborhood, latitude, longitude, purchase_price (or list_price), rehab_cost.")
    with bc2:
        rehab_psf = st.number_input("Default rehab $/sqft (when rehab_cost is blank)", 0.0, 300.0, value=45.0, step=1.0, key="batch_psf")
        batch_haircut = st.number_input("ARV safety haircut (%)", 0.0, 20.0, value=0.0, step=0.5, key="batch_haircut")
        if st.button("Use demo subjects", key="btn_demo_subjects"):
            st.session_state["batch_df"] = eng.generate_demo_subjects()
    if bup is not None:
        try:
            raw = pd.read_excel(bup) if bup.name.lower().endswith((".xlsx", ".xls")) else pd.read_csv(bup)
            st.session_state["batch_df"] = raw
        except Exception as exc:  # noqa: BLE001
            st.error(f"Could not read the file: {exc}")
    bdf = st.session_state.get("batch_df")
    if bdf is not None:
        st.markdown(f"**{len(bdf)} propert{'y' if len(bdf) == 1 else 'ies'} loaded.**")
        if st.button("▶ Run batch", type="primary", key="btn_run_batch"):
            try:
                subjects = eng.normalize_subjects(bdf)
                with st.spinner("Estimating ARV for each property…"):
                    st.session_state["batch_result"] = eng.run_batch(comps, subjects, settings, deal_inputs, rehab_psf, batch_haircut)
            except Exception as exc:  # noqa: BLE001
                st.error(f"Batch failed: {exc}")
        res = st.session_state.get("batch_result")
        if res is not None and not res.empty:
            show = res.copy()
            money_cols = [c for c in show.columns if any(k in c for k in ("arv", "price", "profit", "offer", "rehab", "headroom"))
                          and c not in ("comps_found", "comps_used", "arv_per_sqft")]
            for _c in money_cols:
                show[_c] = show[_c].round(0)
            if "verdict" in show.columns:
                show["verdict"] = show["verdict"].map({"GO": "🟢 GO", "NEGOTIATE": "🟡 NEGOTIATE", "PASS": "🔴 PASS"}).fillna("")
            cfg = {c: st.column_config.NumberColumn(format=MONEY) for c in money_cols}
            cfg.update({"confidence": st.column_config.ProgressColumn("confidence", min_value=0, max_value=100, format="%d"),
                        "margin": st.column_config.NumberColumn(format="%.3f"),
                        "arv_per_sqft": st.column_config.NumberColumn("ARV $/sqft", format="%.0f")})
            ui.show_df(show, hide_index=True, column_config=cfg)
            ok = res["est_arv_base"].notna()
            st.caption(f"{int(ok.sum())} of {len(res)} properties received an ARV. Rows without one had no comps within the filters.")
            d1, d2 = st.columns([1, 1])
            d1.download_button("⬇ Results (CSV)", csv_bytes(res), "batch_arv_results.csv", "text/csv", key="dl_batch_csv")
            d2.download_button("⬇ Results (Excel)", reports.batch_to_excel(res), "batch_arv_results.xlsx",
                               "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", key="dl_batch_xlsx")

# ======================================================================================
# TAB 5: Accuracy backtest + ML benchmark
# ======================================================================================
with tab_ml:
    st.markdown("#### Accuracy backtest of the comps method")
    st.caption("Each sampled sale is valued as if it were the subject, using **only sales that closed before it**, then compared with what it "
               "actually sold for. Use this to calibrate the sidebar assumptions. With your own completed Summit Dev deals this becomes the proof the founder asked for.")
    bsig = hashlib.md5(repr((settings.to_dict(), len(comps), st.session_state.data_src)).encode()).hexdigest()[:10]
    bt1, bt2 = st.columns([1, 3])
    n_test = bt1.slider("Sales to test", 20, 150, 60, step=10, key="bt_n")
    if bt1.button("▶ Run backtest", key="btn_bt"):
        with st.spinner("Backtesting…"):
            st.session_state["bt_result"] = {"sig": bsig, "res": eng.backtest(comps, settings, n=int(n_test))}
    bt = st.session_state.get("bt_result")
    if bt:
        bres = bt["res"]
        if bt["sig"] != bsig:
            st.info("Settings or data changed since this backtest. Run it again to refresh.")
        if bres.get("message"):
            st.warning(bres["message"])
        elif bres["metrics"].get("scored", 0) == 0:
            st.warning("No test sale received an estimate under the current filters.")
        else:
            bm = bres["metrics"]
            q1, q2, q3, q4, q5, q6 = st.columns(6)
            with q1:
                ui.kpi("Median error", f"{bm['median_APE']:.1%}", f"{bm['scored']} of {bm['tested']} scored",
                       "green" if bm["median_APE"] <= 0.05 else "amber" if bm["median_APE"] <= 0.08 else "red")
            with q2:
                ui.kpi("Mean error (MAPE)", f"{bm['MAPE']:.1%}")
            with q3:
                ui.kpi("Within 5%", f"{bm['within_5']:.0%}")
            with q4:
                ui.kpi("Within 10%", f"{bm['within_10']:.0%}")
            with q5:
                ui.kpi("Bias", f"{bm['bias']:+.1%}", "over-estimates" if bm["bias"] > 0.01 else "under-estimates" if bm["bias"] < -0.01 else "balanced",
                       "green" if abs(bm["bias"]) <= 0.02 else "amber")
            with q6:
                ui.kpi("Range hit-rate", f"{bm['range_hit']:.0%}", "actual inside low-high")
            st.write("")
            b1, b2 = st.columns(2)
            with b1:
                ui.show_chart(charts.backtest_scatter(bres["table"]), key="bt_scatter")
            with b2:
                ui.show_chart(charts.error_hist(bres["table"]), key="bt_hist")
            if bm["bias"] > 0.02:
                st.warning("The model over-estimates on average: consider a safety haircut on the ARV, a lower market trend or higher condition discounts.")
            elif bm["bias"] < -0.02:
                st.warning("The model under-estimates on average: consider a lower safety haircut or a higher market trend.")
            with st.expander("Largest misses"):
                worst_df = bres["table"].assign(abs_err=lambda d: d["error_pct"].abs()).sort_values("abs_err", ascending=False).head(10)
                ui.show_df(worst_df[["address", "sale_date", "actual", "estimate", "error_pct", "comps_used", "confidence"]].round({"actual": 0, "estimate": 0, "error_pct": 3, "confidence": 0}), hide_index=True,
                           column_config={"actual": st.column_config.NumberColumn(format=MONEY), "estimate": st.column_config.NumberColumn(format=MONEY),
                                          "error_pct": st.column_config.NumberColumn("error", format="%.3f")})
    st.divider()
    st.markdown("#### Machine-learning benchmark")
    st.caption("Two models trained on all sales in the current data set, tested on the most recent 20% they have not seen. "
               "Use it as a second opinion on the comps-based ARV, not a replacement.")
    if len(comps) < 30:
        st.info(f"Needs at least 30 clean sales (current data set has {len(comps)}). Switch the data source or upload more comps.")
    else:
        if st.button("▶ Train / refresh benchmark models", key="btn_ml"):
            st.session_state["ml_on"] = True
        if st.session_state.get("ml_on"):
            try:
                with st.spinner("Training models…"):
                    bundle = run_ml(comps)
            except Exception as exc:  # noqa: BLE001
                st.error(str(exc))
                bundle = None
            if bundle is not None:
                st.markdown("**Hold-out accuracy** (lower MAPE is better)")
                ui.show_df(bundle["table"], hide_index=True, column_config={
                    "MAE ($)": st.column_config.NumberColumn(format=MONEY), "MAPE (%)": st.column_config.NumberColumn(format="%.1f"),
                    "Within 5% (%)": st.column_config.NumberColumn(format="%.0f"), "Within 10% (%)": st.column_config.NumberColumn(format="%.0f")})
                pred = eng.predict_ml(bundle, subject)
                if not pred["neighborhood_known"]:
                    st.info("The subject's neighborhood is not in the training data (or not set), so the models use an average neighborhood level.")
                p1, p2, p3 = st.columns(3)
                with p1:
                    ui.kpi(f"ML estimate ({pred['best_name']})", ui.money(pred["best"]["estimate"]),
                           f"{ui.money(pred['best']['low'])} to {ui.money(pred['best']['high'])}", "blue")
                if est:
                    diff = pred["best"]["estimate"] / est["base_arv"] - 1
                    with p2:
                        ui.kpi("Comps-based ARV", ui.money(est["base_arv"]), "from the selected comps")
                    with p3:
                        ui.kpi("Difference", f"{diff:+.1%}", "agreement" if abs(diff) <= 0.05 else "review: models disagree",
                               "green" if abs(diff) <= 0.05 else "amber" if abs(diff) <= 0.10 else "red")
                x1, x2 = st.columns(2)
                with x1:
                    ui.show_chart(charts.actual_vs_pred(bundle["holdout"][bundle["best"]]), key="ml_hold")
                with x2:
                    ui.show_chart(charts.importance_bar(bundle["importance"], "What drives the boosting model"), key="ml_imp")
                st.markdown("**Hedonic regression effects** (price impact vs reference)")
                eff = bundle["effects"].rename("Effect").reset_index().rename(columns={"index": "Factor"})
                eff["Effect"] = eff["Effect"] * 100
                ui.show_df(eff, hide_index=True, column_config={"Effect": st.column_config.NumberColumn(format="%+.1f%%")})
                st.caption("With synthetic data the effects simply recover how the demo was generated. With real sales they show "
                           "which condition grades and neighborhoods carry a premium or discount.")

# ======================================================================================
# TAB 6: Data
# ======================================================================================
with tab_data:
    st.markdown("#### Data set in use")
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        ui.kpi("Sales", f"{len(comps):,}", st.session_state.data_src)
    with k2:
        ui.kpi("Date range", f"{comps['sale_date'].min():%b %y} – {comps['sale_date'].max():%b %y}")
    with k3:
        ui.kpi("Median $/sqft", ui.money(comps["ppsf"].median()))
    with k4:
        ui.kpi("With coordinates", f"{comps['latitude'].notna().mean():.0%}", f"{(comps['renovation_grade'] != 'Unknown').mean():.0%} have a grade")
    st.write("")
    if base_report:
        dropped = base_report.get("dropped", {})
        if dropped:
            st.warning("Rows removed during cleaning: " + "; ".join(f"{v} × {k}" for k, v in dropped.items()))
        for w in base_report.get("warnings", []):
            st.info(w)
    if comps["ppsf_outlier"].any():
        with st.expander(f"Sales with unusual $/sqft ({int(comps['ppsf_outlier'].sum())})"):
            ui.show_df(comps[comps["ppsf_outlier"]][["address", "sale_date", "sale_price", "sqft", "ppsf", "renovation_grade"]], hide_index=True)
    t1, t2 = st.columns(2)
    with t1:
        ui.show_chart(charts.market_box(comps), key="mkt_box")
    with t2:
        ui.show_chart(charts.market_by_neighborhood(comps), key="mkt_nb")
    ui.show_chart(charts.market_trend(comps), key="mkt_trend")
    allmap = charts.comp_map(comps.reset_index(drop=True), [], subject)
    if allmap is not None:
        st.markdown("**All sales**")
        ui.show_chart(allmap, key="all_map")
    with st.expander("Browse the data"):
        ui.show_df(comps, hide_index=True)
    st.download_button("⬇ Cleaned comps (CSV)", csv_bytes(comps), "comps_clean.csv", "text/csv", key="dl_clean")

# ======================================================================================
# TAB 7: Help
# ======================================================================================
with tab_help:
    st.markdown("""
### How the ARV is calculated
1. **Filter** sold comps by distance, sale age, property type and size.
2. **Adjust** each comp to look like your subject *after renovation*: market time trend, size, bedrooms, bathrooms, basement, parking, lot and renovation condition (value multipliers by grade). Each adjustment is an editable assumption in the sidebar.
3. **Score** every comp (location, size, type, condition, bedrooms, bathrooms, recency, and how small its adjustments are) and rank them.
4. **Select** the top comps (you can override with the *Use* checkboxes). Comps whose adjustments exceed the net/gross caps are flagged and excluded by default.
5. **Weight** the adjusted prices by similarity to get the **base ARV**, plus a ± range from their disagreement.
6. **Confidence (0-100)** combines the number of comps, how closely they agree, proximity, recency, adjustment size and condition match.

### Deal underwriting
Total cost = purchase + closing + rehab (with contingency) + holding + interest + points + fees. Profit = ARV − selling costs − total cost.
The **recommended max offer** is the lowest of the 70% Rule, the target-profit price and the target-margin price. All three are solved exactly from the cost model.

### Accuracy tab
The **backtest** values sampled past sales using only earlier sales and compares with the actual price. Use it to calibrate the sidebar assumptions; with completed Summit Dev deals it shows how far to trust an estimate. The **ML benchmark** is a second opinion (hedonic regression and gradient boosting).

### Tips
- **Condition matters most.** Use renovated comps. The planned renovation grade of the subject drives the condition adjustment.
- Calibrate the adjustment assumptions on *completed Summit Dev deals* (estimated ARV vs actual sale price) before trusting the output.
- Watch the **confidence score** and warnings: fewer than 3 comps or a wide spread means the number is rough.
- Block-level differences in Baltimore can be large; use the neighborhood penalty and the manual *Use* checkboxes.

### Limitations
This is decision support, not an appraisal. It depends on the quality and recency of the comps you provide. The synthetic demo data is only for trying the tool.
""")
