"""
ARV engine for the Baltimore ARV app.

Pure-Python / pandas logic (no Streamlit imports) so it can be unit-tested and reused
in batch jobs.  Main building blocks:

    normalize_comps        clean + validate an uploaded sold-comps table
    find_candidates        filter, score and *adjust* comps for a subject property
    estimate_arv           weighted ARV + indicative range from the selected comps
    confidence_score       0-100 reliability score with a transparent breakdown
    calculate_deal         full fix-and-flip underwriting (financing, 70% rule, max offers)
    *_grid / tornado       sensitivity analysis helpers
    run_batch              ARV + screening for a whole sheet of subject properties
    backtest               out-of-sample accuracy test of the comps method (no look-ahead)
    train_ml / predict_ml  optional machine-learning benchmark
    generate_demo_market   clearly synthetic demo data (NOT real Baltimore sales)

Every adjustment and weight is a parameter in ``ValuationSettings`` so the model can be
calibrated against completed Summit Dev deals.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, asdict
from datetime import date
from typing import Iterable

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------------------
REQUIRED_COMP_COLUMNS = ["address", "sale_date", "sale_price", "sqft", "beds", "baths", "property_type"]
OPTIONAL_COLUMNS = [
    "latitude", "longitude", "neighborhood", "renovation_grade",
    "lot_sqft", "year_built", "basement", "parking", "source",
]
GRADES = ["Unrenovated", "Light", "Moderate", "Full", "Premium"]
_GRADE_ALIASES = {
    "unrenovated": 0, "as-is": 0, "as is": 0, "distressed": 0, "poor": 0, "fixer": 0, "shell": 0,
    "light": 1, "cosmetic": 1, "fair": 1,
    "moderate": 2, "average": 2, "updated": 2, "partial": 2,
    "full": 3, "fully renovated": 3, "renovated": 3, "good": 3, "gut": 3,
    "premium": 4, "luxury": 4, "high-end": 4, "high end": 4, "excellent": 4,
}
COLUMN_ALIASES = {
    "price": "sale_price", "sold_price": "sale_price", "close_price": "sale_price", "closed_price": "sale_price",
    "sold_date": "sale_date", "close_date": "sale_date", "closed_date": "sale_date", "date_sold": "sale_date",
    "living_area": "sqft", "sq_ft": "sqft", "square_feet": "sqft", "squarefeet": "sqft", "gla": "sqft",
    "above_grade_sqft": "sqft", "above_grade_fin_sqft": "sqft", "sqft_above": "sqft",
    "bedrooms": "beds", "bed": "beds", "br": "beds",
    "bathrooms": "baths", "bath": "baths", "ba": "baths", "baths_total": "baths",
    "lat": "latitude", "lng": "longitude", "lon": "longitude", "long": "longitude",
    "type": "property_type", "structure_type": "property_type", "style": "property_type",
    "condition": "renovation_grade", "reno_grade": "renovation_grade", "renovation": "renovation_grade",
    "area": "neighborhood", "subdivision": "neighborhood", "subdiv": "neighborhood",
    "lot_size": "lot_sqft", "lot_area": "lot_sqft", "year": "year_built", "yr_built": "year_built",
    "street_address": "address", "property_address": "address",
}
MILES_RADIUS = 3958.7613


# --------------------------------------------------------------------------------------
# Settings
# --------------------------------------------------------------------------------------
@dataclass
class ValuationSettings:
    # hard filters
    radius_miles: float = 0.75
    max_age_months: float = 12.0
    max_comps: int = 5
    size_tolerance_pct: float = 30.0       # +/- % of subject sqft
    same_type_only: bool = True
    same_neighborhood_only: bool = False
    # adjustment assumptions
    trend_pct_month: float = 0.30          # market appreciation per month (%)
    size_adj_pct: float = 75.0             # marginal $/sqft as % of the median comp $/sqft
    bed_adj: float = 5000.0                # $ per bedroom
    bath_adj: float = 8000.0               # $ per bathroom
    parking_adj: float = 8000.0            # $ per parking space
    lot_adj_per_sqft: float = 2.0          # $ per lot sqft
    grade_multipliers: dict = field(default_factory=lambda: {   # relative value of each renovation grade (Full = 1.00)
        "Unrenovated": 0.62, "Light": 0.78, "Moderate": 0.89, "Full": 1.00, "Premium": 1.10})
    basement_values: dict = field(default_factory=lambda: {
        "none": 0.0, "unfinished": 5000.0, "partial": 10000.0, "finished": 15000.0})
    net_adj_cap_pct: float = 15.0
    gross_adj_cap_pct: float = 25.0
    exclude_over_adjusted: bool = True
    neighborhood_mismatch_factor: float = 0.65   # location score multiplier when neighborhood labels differ
    # estimate
    min_dispersion_pct: float = 5.0        # floor for the +/- indicative range
    # similarity weights (normalised internally)
    weights: dict = field(default_factory=lambda: {
        "location": 0.30, "size": 0.20, "type": 0.10, "condition": 0.15,
        "beds": 0.08, "baths": 0.04, "recency": 0.08, "adjustments": 0.05})

    def to_dict(self) -> dict:
        return asdict(self)


# --------------------------------------------------------------------------------------
# Data cleaning
# --------------------------------------------------------------------------------------
def _clean_col(c) -> str:
    return str(c).strip().lower().replace(" ", "_").replace("-", "_").replace("/", "_")


def _to_num(series: pd.Series) -> pd.Series:
    cleaned = series.astype(str).str.replace(r"[$,\s]", "", regex=True).replace({"": np.nan, "nan": np.nan, "None": np.nan})
    return pd.to_numeric(cleaned, errors="coerce")


def grade_index(value) -> float:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return np.nan
    return float(_GRADE_ALIASES.get(str(value).strip().lower(), np.nan))


def basement_category(value) -> str | float:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return np.nan
    v = str(value).strip().lower()
    if v in ("", "nan", "none_given"):
        return np.nan
    if "part" in v:
        return "partial"
    if "unfin" in v:
        return "unfinished"
    if "fin" in v:
        return "finished"
    if v in ("none", "no", "slab", "crawl", "crawlspace", "crawl space", "n"):
        return "none"
    return np.nan


def type_group(value) -> str:
    v = str(value).strip().lower()
    if any(k in v for k in ("condo", "co-op", "coop")):
        return "condo"
    if any(k in v for k in ("multi", "duplex", "triplex", "fourplex", "2-4", "income")):
        return "multi"
    if any(k in v for k in ("row", "town", "attached")):
        return "attached"
    if any(k in v for k in ("single", "detached", "sfr", "house")):
        return "detached"
    return "other"


def normalize_comps(df: pd.DataFrame, return_report: bool = False):
    """Clean a sold-comps table.  Raises ValueError if required columns are missing."""
    raw = df.copy()
    raw.columns = [_clean_col(c) for c in raw.columns]
    rename = {a: c for a, c in COLUMN_ALIASES.items() if a in raw.columns and c not in raw.columns}
    raw = raw.rename(columns=rename)
    missing = [c for c in REQUIRED_COMP_COLUMNS if c not in raw.columns]
    if missing:
        raise ValueError(
            "Missing required columns: " + ", ".join(missing) +
            ". Required: " + ", ".join(REQUIRED_COMP_COLUMNS))
    out = raw.copy()
    for c in OPTIONAL_COLUMNS:
        if c not in out.columns:
            out[c] = np.nan
    report = {"rows_in": int(len(out)), "dropped": {}, "warnings": []}

    out["sale_date"] = pd.to_datetime(out["sale_date"], errors="coerce")
    for c in ["sale_price", "sqft", "beds", "baths", "latitude", "longitude", "lot_sqft", "year_built", "parking"]:
        out[c] = _to_num(out[c])
    out["address"] = out["address"].fillna("Unknown address").astype(str).str.strip()
    out["property_type"] = out["property_type"].astype(str).str.strip().str.lower()
    out["neighborhood"] = out["neighborhood"].astype(str).str.strip().replace({"nan": "", "None": ""}).fillna("")
    grade_clean = out["renovation_grade"].map(lambda g: GRADES[int(grade_index(g))] if not np.isnan(grade_index(g)) else "Unknown")
    out["renovation_grade"] = grade_clean
    out["basement"] = out["basement"].map(basement_category)
    out["source"] = out["source"].astype(str).replace({"nan": "", "None": ""})

    def drop(mask, reason):
        nonlocal out
        n = int(mask.sum())
        if n:
            report["dropped"][reason] = n
            out = out[~mask]

    drop(out["sale_date"].isna(), "missing/invalid sale date")
    drop(out["sale_price"].isna() | (out["sale_price"] <= 0), "missing/invalid sale price")
    drop(out["sqft"].isna() | (out["sqft"] <= 0), "missing/invalid sqft")
    bad_geo = (out["latitude"].notna() & ~out["latitude"].between(-90, 90)) | \
              (out["longitude"].notna() & ~out["longitude"].between(-180, 180))
    out.loc[bad_geo, ["latitude", "longitude"]] = np.nan
    dup = out.duplicated(subset=["address", "sale_date", "sale_price"], keep="first")
    drop(dup, "duplicate sale")

    out["ppsf"] = out["sale_price"] / out["sqft"]
    if len(out) >= 8:
        med = out["ppsf"].median()
        mad = (out["ppsf"] - med).abs().median() or 1.0
        out["ppsf_outlier"] = ((out["ppsf"] - med).abs() / (1.4826 * mad)) > 3.5
        n_out = int(out["ppsf_outlier"].sum())
        if n_out:
            report["warnings"].append(f"{n_out} sale(s) have an unusual price per sq ft (possible data error or non-arm's-length sale).")
    else:
        out["ppsf_outlier"] = False
    if out["latitude"].notna().mean() < 0.5 and len(out):
        report["warnings"].append("Fewer than half of comps have coordinates; distance filtering will rely on neighborhood labels.")
    if (out["renovation_grade"] == "Unknown").mean() > 0.5 and len(out):
        report["warnings"].append("More than half of comps have no renovation grade; condition adjustments are limited.")
    out = out.reset_index(drop=True)
    report["rows_out"] = int(len(out))
    return (out, report) if return_report else out


def haversine_miles(lat1, lon1, lat2, lon2) -> float:
    if any(v is None or pd.isna(v) for v in (lat1, lon1, lat2, lon2)):
        return float("nan")
    return float(haversine_vec(float(lat1), float(lon1), np.array([float(lat2)]), np.array([float(lon2)]))[0])


def haversine_vec(lat1: float, lon1: float, lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    p1 = math.radians(lat1)
    p2 = np.radians(lat2)
    dlat = np.radians(lat2 - lat1)
    dlon = np.radians(lon2 - lon1)
    a = np.sin(dlat / 2) ** 2 + math.cos(p1) * np.cos(p2) * np.sin(dlon / 2) ** 2
    return 2 * MILES_RADIUS * np.arcsin(np.sqrt(a))


# --------------------------------------------------------------------------------------
# Subject helper
# --------------------------------------------------------------------------------------
def make_subject(**kw) -> dict:
    base = dict(address="", neighborhood="", property_type="Row house", sqft=1500, beds=3, baths=2.0,
                year_built=1920, lot_sqft=1500, basement="Unfinished", parking=0,
                latitude=np.nan, longitude=np.nan, renovation_grade="Full")
    base.update({k: v for k, v in kw.items() if v is not None})
    return base


def _num(v, default=np.nan) -> float:
    try:
        f = float(v)
        return default if np.isnan(f) else f
    except (TypeError, ValueError):
        return default


# --------------------------------------------------------------------------------------
# Candidate search + adjustments
# --------------------------------------------------------------------------------------
CANDIDATE_COLUMNS = [
    "address", "neighborhood", "sale_date", "sale_price", "sqft", "beds", "baths", "property_type",
    "renovation_grade", "latitude", "longitude", "source", "sale_age_months", "distance_miles",
    "adj_time", "adj_size", "adj_beds", "adj_baths", "adj_basement", "adj_parking", "adj_lot", "adj_condition",
    "net_adj", "gross_adj", "net_adj_pct", "gross_adj_pct", "adjusted_price", "adjusted_ppsf",
    "sim_location", "sim_size", "sim_type", "sim_condition", "sim_beds", "sim_baths", "sim_recency", "sim_adjustments",
    "similarity_score", "over_adjusted", "rank", "default_include",
]


def _empty_candidates() -> pd.DataFrame:
    return pd.DataFrame(columns=CANDIDATE_COLUMNS)


def find_candidates(comps: pd.DataFrame, subject: dict, s: ValuationSettings | None = None,
                    as_of: pd.Timestamp | None = None) -> pd.DataFrame:
    """All comps that pass the hard filters, with adjustments, similarity score and rank."""
    s = s or ValuationSettings()
    as_of = pd.Timestamp(as_of if as_of is not None else date.today()).normalize()
    if comps is None or comps.empty:
        return _empty_candidates()
    df = comps.copy()
    df["sale_age_months"] = (as_of - df["sale_date"]).dt.days / 30.4375
    df = df[(df["sale_age_months"] >= 0) & (df["sale_age_months"] <= s.max_age_months)]
    if df.empty:
        return _empty_candidates()

    # --- location -------------------------------------------------------------------
    slat, slon = _num(subject.get("latitude")), _num(subject.get("longitude"))
    subj_geo = not (np.isnan(slat) or np.isnan(slon))
    nb_subj = str(subject.get("neighborhood", "") or "").strip().lower()
    nb_comp = df["neighborhood"].fillna("").astype(str).str.strip().str.lower()
    nb_match = (nb_comp == nb_subj) & (nb_subj != "")
    if subj_geo:
        lat = pd.to_numeric(df["latitude"], errors="coerce").to_numpy(dtype=float)
        lon = pd.to_numeric(df["longitude"], errors="coerce").to_numpy(dtype=float)
        dist = np.full(len(df), np.nan)
        ok = ~(np.isnan(lat) | np.isnan(lon))
        dist[ok] = haversine_vec(slat, slon, lat[ok], lon[ok])
        df["distance_miles"] = dist
        keep = (df["distance_miles"] <= s.radius_miles) | (df["distance_miles"].isna() & nb_match)
    else:
        df["distance_miles"] = np.nan
        keep = pd.Series(True, index=df.index)
    if s.same_neighborhood_only and nb_subj:
        keep &= nb_match
    df = df[keep]
    nb_match = nb_match.loc[df.index]
    if df.empty:
        return _empty_candidates()

    # --- type + size ----------------------------------------------------------------
    subj_group = type_group(subject.get("property_type", ""))
    comp_group = df["property_type"].map(type_group)
    if s.same_type_only:
        mask = comp_group == subj_group
        df, nb_match, comp_group = df[mask], nb_match[mask], comp_group[mask]
        if df.empty:
            return _empty_candidates()
    sqft_s = float(subject["sqft"])
    tol = s.size_tolerance_pct / 100
    mask = (df["sqft"] >= sqft_s * (1 - tol)) & (df["sqft"] <= sqft_s * (1 + tol))
    df, nb_match, comp_group = df[mask], nb_match[mask], comp_group[mask]
    if df.empty:
        return _empty_candidates()
    df = df.copy()

    # --- adjustments ($; positive raises the comp towards the subject after renovation)
    price = df["sale_price"]
    ppsf_med = float((price / df["sqft"]).median())
    marginal = s.size_adj_pct / 100 * ppsf_med
    df["adj_time"] = price * ((1 + s.trend_pct_month / 100) ** df["sale_age_months"] - 1)
    df["adj_size"] = (sqft_s - df["sqft"]) * marginal
    beds_s, baths_s = _num(subject.get("beds"), 0), _num(subject.get("baths"), 0)
    df["adj_beds"] = (beds_s - df["beds"].fillna(beds_s)) * s.bed_adj
    df["adj_baths"] = (baths_s - df["baths"].fillna(baths_s)) * s.bath_adj
    b_subj = basement_category(subject.get("basement"))
    if isinstance(b_subj, str):
        subj_b = s.basement_values.get(b_subj, 0.0)
        comp_b = df["basement"].map(lambda v: s.basement_values.get(v, np.nan) if isinstance(v, str) else np.nan).fillna(subj_b)
        df["adj_basement"] = subj_b - comp_b
    else:
        df["adj_basement"] = 0.0
    park_s = _num(subject.get("parking"), 0)
    df["adj_parking"] = (park_s - pd.to_numeric(df["parking"], errors="coerce").fillna(park_s)) * s.parking_adj
    lot_s = _num(subject.get("lot_sqft"), 0)
    if lot_s > 0:
        lot_adj = (lot_s - pd.to_numeric(df["lot_sqft"], errors="coerce").fillna(lot_s)) * s.lot_adj_per_sqft
        df["adj_lot"] = lot_adj.clip(-0.05 * price, 0.05 * price)
    else:
        df["adj_lot"] = 0.0
    g_subj = grade_index(subject.get("renovation_grade", "Full"))
    g_comp = df["renovation_grade"].map(grade_index)
    gm = s.grade_multipliers
    subj_mult = gm.get(str(subject.get("renovation_grade", "Full")), np.nan)
    if np.isnan(subj_mult):
        df["adj_condition"] = 0.0
    else:
        comp_mult = df["renovation_grade"].map(gm)
        df["adj_condition"] = price * ((subj_mult / comp_mult).fillna(1.0) - 1.0)
    adj_cols = ["adj_time", "adj_size", "adj_beds", "adj_baths", "adj_basement", "adj_parking", "adj_lot", "adj_condition"]
    df["net_adj"] = df[adj_cols].sum(axis=1)
    df["gross_adj"] = df[adj_cols].abs().sum(axis=1)
    df["net_adj_pct"] = df["net_adj"] / price
    df["gross_adj_pct"] = df["gross_adj"] / price
    df["adjusted_price"] = price + df["net_adj"]
    df["adjusted_ppsf"] = df["adjusted_price"] / sqft_s

    # --- similarity (0-1 components) -------------------------------------------------
    dmask = df["distance_miles"].notna()
    loc = pd.Series(0.5, index=df.index)
    loc[nb_match] = 0.9
    loc[~nb_match & (nb_subj != "")] = 0.45
    loc[dmask] = np.exp(-df.loc[dmask, "distance_miles"] / max(s.radius_miles, 0.1))
    if nb_subj:
        known_nb = nb_comp.loc[df.index] != ""
        loc[dmask & known_nb & ~nb_match] *= s.neighborhood_mismatch_factor
    df["sim_location"] = loc
    df["sim_size"] = (1 - (df["sqft"] - sqft_s).abs() / sqft_s).clip(0, 1)
    df["sim_type"] = np.where(comp_group == subj_group, 1.0, 0.5)
    gap = (g_subj - g_comp).abs()
    df["sim_condition"] = (1 - gap / 4).fillna(0.6) if not np.isnan(g_subj) else 0.6
    df["sim_beds"] = (1 - (df["beds"].fillna(beds_s) - beds_s).abs() / max(1.0, beds_s + 1)).clip(0, 1)
    df["sim_baths"] = (1 - (df["baths"].fillna(baths_s) - baths_s).abs() / max(1.0, baths_s + 1)).clip(0, 1)
    df["sim_recency"] = np.exp(-df["sale_age_months"] / max(s.max_age_months * 0.75, 1))
    df["sim_adjustments"] = (1 - df["gross_adj_pct"] / max(2 * s.gross_adj_cap_pct / 100, 0.01)).clip(0, 1)
    w = s.weights
    wsum = sum(max(v, 0) for v in w.values()) or 1.0
    comp_map = {"location": "sim_location", "size": "sim_size", "type": "sim_type", "condition": "sim_condition",
                "beds": "sim_beds", "baths": "sim_baths", "recency": "sim_recency", "adjustments": "sim_adjustments"}
    df["similarity_score"] = sum(max(w.get(k, 0), 0) * df[c] for k, c in comp_map.items()) / wsum
    df["over_adjusted"] = (df["net_adj_pct"].abs() * 100 > s.net_adj_cap_pct) | (df["gross_adj_pct"] * 100 > s.gross_adj_cap_pct)

    df = df.sort_values("similarity_score", ascending=False).reset_index(drop=True)
    eligible = ~df["over_adjusted"] if s.exclude_over_adjusted else pd.Series(True, index=df.index)
    df["rank"] = np.arange(1, len(df) + 1)
    df["default_include"] = False
    chosen = list(eligible[eligible].index[: s.max_comps])
    if len(chosen) < min(3, len(df)):          # never leave the user with fewer than 3 comps if they exist
        for idx in df.index:
            if idx not in chosen:
                chosen.append(idx)
            if len(chosen) >= min(3, len(df)):
                break
    df.loc[chosen, "default_include"] = True
    return df[[c for c in CANDIDATE_COLUMNS if c in df.columns]]


def select_comps(candidates: pd.DataFrame, include: Iterable[bool] | None = None) -> pd.DataFrame:
    """Return selected comps with normalised weights (by similarity score)."""
    if candidates is None or candidates.empty:
        return _empty_candidates().assign(weight=pd.Series(dtype=float), weighted_contribution=pd.Series(dtype=float))
    mask = candidates["default_include"].to_numpy(bool) if include is None else np.asarray(list(include), dtype=bool)
    sel = candidates[mask].copy()
    if sel.empty:
        return sel.assign(weight=pd.Series(dtype=float), weighted_contribution=pd.Series(dtype=float))
    sc = sel["similarity_score"].clip(lower=0.001)
    sel["weight"] = sc / sc.sum()
    sel["weighted_contribution"] = sel["adjusted_price"] * sel["weight"]
    return sel.reset_index(drop=True)


def _weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    idx = np.argsort(values)
    v, w = values[idx], weights[idx]
    cum = (np.cumsum(w) - 0.5 * w) / w.sum()
    return float(np.interp(q, cum, v))


def estimate_arv(selected: pd.DataFrame, s: ValuationSettings | None = None) -> dict | None:
    s = s or ValuationSettings()
    if selected is None or selected.empty:
        return None
    w = selected["weight"].to_numpy(float)
    p = selected["adjusted_price"].to_numpy(float)
    base = float(np.sum(w * p) / np.sum(w))
    sd = math.sqrt(max(float(np.sum(w * (p - base) ** 2) / np.sum(w)), 0))
    half = max(sd, base * s.min_dispersion_pct / 100)
    return {
        "base_arv": base,
        "low_arv": max(0.0, base - half),
        "high_arv": base + half,
        "weighted_sd": sd,
        "range_half_width": half,
        "cv": sd / base if base else 0.0,
        "median_arv": _weighted_quantile(p, w, 0.5),
        "min_adjusted": float(p.min()),
        "max_adjusted": float(p.max()),
        "n": int(len(selected)),
    }


def confidence_score(selected: pd.DataFrame, est: dict | None, subject: dict, s: ValuationSettings | None = None) -> dict:
    """0-100 reliability score with component breakdown and plain-English warnings."""
    s = s or ValuationSettings()
    if selected is None or selected.empty or est is None:
        return {"score": 0, "label": "None", "tone": "red", "components": [], "warnings": ["No comparable sales selected."]}
    n = len(selected)
    dist = selected["distance_miles"].dropna()
    comps_def = []

    def clip01(x):
        return float(min(1.0, max(0.0, x)))

    comps_def.append(("Number of comps", clip01(n / 5), 25, f"{n} comp(s) used (5+ is ideal)"))
    comps_def.append(("Agreement between comps", clip01(1 - (est["cv"] - 0.02) / 0.08), 25, f"Dispersion {est['cv']:.1%} (under 2% is excellent)"))
    if len(dist):
        prox = clip01(1 - dist.mean() / max(s.radius_miles, 0.1))
        comps_def.append(("Proximity", prox, 15, f"Average distance {dist.mean():.2f} mi"))
    else:
        prox = 0.5
        comps_def.append(("Proximity", prox, 15, "No coordinates; matched on neighborhood label"))
    age = selected["sale_age_months"].mean()
    comps_def.append(("Recency", clip01(1 - (age - 3) / max(s.max_age_months - 3, 1)), 10, f"Average sale age {age:.1f} months"))
    gross = selected["gross_adj_pct"].mean()
    comps_def.append(("Adjustment burden", clip01(1 - (gross - 0.08) / 0.17), 15, f"Average gross adjustment {gross:.1%} (lower is better)"))
    g_subj = grade_index(subject.get("renovation_grade"))
    g_comp = selected["renovation_grade"].map(grade_index)
    cond_ok = ((g_comp - g_subj).abs() <= 1).mean() if not np.isnan(g_subj) else 0.5
    comps_def.append(("Condition match", clip01(cond_ok), 10, f"{cond_ok:.0%} of comps within one renovation grade"))
    total_w = sum(c[2] for c in comps_def)
    score = 100 * sum(c[1] * c[2] for c in comps_def) / total_w
    label, tone = ("High", "green") if score >= 75 else ("Medium", "amber") if score >= 50 else ("Low", "red")

    warnings = []
    if n < 3:
        warnings.append("Fewer than 3 comps selected: treat this ARV as a rough indication only.")
    if est["cv"] > 0.08:
        warnings.append("Adjusted comp prices disagree by more than 8%: review outliers or widen/narrow the filters.")
    if selected["over_adjusted"].any():
        warnings.append(f"{int(selected['over_adjusted'].sum())} selected comp(s) exceed the net/gross adjustment caps.")
    if (selected["renovation_grade"] == "Unknown").any():
        warnings.append("Some comps have no renovation grade; their condition adjustment was set to zero.")
    sq = float(subject["sqft"])
    if sq < selected["sqft"].min() * 0.95 or sq > selected["sqft"].max() * 1.05:
        warnings.append("Subject size is outside the size range of the selected comps (extrapolation).")
    if age > s.max_age_months * 0.8:
        warnings.append("Selected comps are mostly old relative to your recency window.")
    return {"score": round(score, 1), "label": label, "tone": tone,
            "components": [{"name": a, "score": b, "weight": c, "detail": d} for a, b, c, d in comps_def],
            "warnings": warnings}


def choose_arv(est: dict | None, mode: str, manual: float | None = None, haircut_pct: float = 0.0) -> float | None:
    if mode == "Manual override" and manual:
        return float(manual)
    if est is None:
        return None
    if mode == "Conservative (low)":
        return est["low_arv"]
    base = est["base_arv"]
    return base * (1 - haircut_pct / 100)


def estimate_trend_pct_month(comps: pd.DataFrame, as_of: pd.Timestamp | None = None) -> float | None:
    """Monthly market trend (%) from a hedonic regression on log price.

    Controls for size, renovation grade and neighborhood so the trend is not distorted by the mix of homes
    that happened to sell in each month.  Needs >= 20 sales.
    """
    if comps is None or len(comps) < 20:
        return None
    as_of = pd.Timestamp(as_of if as_of is not None else date.today())
    df = comps.dropna(subset=["sale_price", "sqft", "sale_date"])
    age = ((as_of - df["sale_date"]).dt.days / 30.4375).to_numpy(float)
    cols = [np.ones(len(df)), np.log(df["sqft"].to_numpy(float)), age]
    for col in ("renovation_grade", "neighborhood"):
        levels = sorted(df[col].fillna("").astype(str).unique())
        if len(levels) > 1:
            base = "Full" if "Full" in levels else levels[0]
            cols += [(df[col].fillna("").astype(str) == lv).to_numpy(float) for lv in levels if lv != base]
    X = np.column_stack(cols)
    try:
        coef, *_ = np.linalg.lstsq(X, np.log(df["sale_price"].to_numpy(float)), rcond=None)
    except np.linalg.LinAlgError:
        return None
    return float((np.exp(-coef[2]) - 1) * 100)   # older sales are cheaper when the market rises


def backtest(comps: pd.DataFrame, s: ValuationSettings | None = None, n: int = 60, seed: int = 1, min_prior: int = 30) -> dict:
    """Out-of-sample test of the comps method.

    Each sampled sale is treated as the subject (at its own renovation grade) and valued using ONLY sales that
    closed before it, so there is no look-ahead.  Returns metrics and a per-sale table.
    """
    s = s or ValuationSettings()
    rng = np.random.default_rng(seed)
    comps = comps.reset_index(drop=True)
    prior_counts = comps["sale_date"].rank(method="min") - 1          # sales that closed strictly earlier
    pool = np.flatnonzero(prior_counts.to_numpy() >= min_prior)
    if len(pool) < 5:
        return {"table": pd.DataFrame(), "metrics": {"scored": 0, "tested": 0},
                "message": f"Need at least {min_prior + 5} sales spread over time for a fair backtest."}
    idx = rng.choice(pool, size=min(n, len(pool)), replace=False)
    rows = []
    for i in idx:
        r = comps.iloc[i]
        prior = comps[comps["sale_date"] < r["sale_date"]]
        grade = r["renovation_grade"] if r["renovation_grade"] in GRADES else "Full"
        subj = make_subject(
            address=r["address"], neighborhood=r["neighborhood"], property_type=r["property_type"], sqft=float(r["sqft"]),
            beds=_num(r["beds"], 3), baths=_num(r["baths"], 2), year_built=_num(r["year_built"], 1920),
            lot_sqft=_num(r["lot_sqft"], 0), basement=r["basement"] if isinstance(r["basement"], str) else "Unfinished",
            parking=_num(r["parking"], 0), latitude=_num(r["latitude"]), longitude=_num(r["longitude"]), renovation_grade=grade)
        cands = find_candidates(prior, subj, s, as_of=r["sale_date"])
        sel = select_comps(cands)
        est = estimate_arv(sel, s)
        if est is None:
            rows.append({"address": r["address"], "sale_date": r["sale_date"], "actual": float(r["sale_price"]), "estimate": np.nan})
            continue
        conf = confidence_score(sel, est, subj, s)
        rows.append({"address": r["address"], "sale_date": r["sale_date"], "actual": float(r["sale_price"]),
                     "estimate": est["base_arv"], "low": est["low_arv"], "high": est["high_arv"],
                     "comps_used": est["n"], "confidence": conf["score"]})
    df = pd.DataFrame(rows)
    ok = df.dropna(subset=["estimate"]).copy()
    if ok.empty:
        return {"table": df, "metrics": {"scored": 0, "tested": int(len(df))}}
    ok["error_pct"] = (ok["estimate"] - ok["actual"]) / ok["actual"]
    ape = ok["error_pct"].abs()
    m = {"tested": int(len(df)), "scored": int(len(ok)), "coverage": len(ok) / len(df),
         "MAPE": float(ape.mean()), "median_APE": float(ape.median()), "bias": float(ok["error_pct"].mean()),
         "within_5": float((ape <= 0.05).mean()), "within_10": float((ape <= 0.10).mean()),
         "range_hit": float(((ok["actual"] >= ok["low"]) & (ok["actual"] <= ok["high"])).mean())}
    hi = ok[ok["confidence"] >= 75]
    m["MAPE_high_conf"] = float(hi["error_pct"].abs().mean()) if len(hi) >= 5 else np.nan
    return {"table": ok.reset_index(drop=True), "metrics": m, "unscored": df[df["estimate"].isna()]}


# --------------------------------------------------------------------------------------
# Fix-and-flip underwriting
# --------------------------------------------------------------------------------------
@dataclass
class DealInputs:
    purchase_price: float = 130000.0
    rehab_cost: float = 65000.0
    contingency_pct: float = 10.0
    hold_months: float = 6.0
    rehab_months: float = 3.0
    holding_per_month: float = 950.0
    buyer_closing_pct: float = 2.0
    selling_cost_pct: float = 7.5
    loan_pct_purchase: float = 85.0
    loan_pct_rehab: float = 100.0
    interest_rate_pct: float = 10.5
    points_pct: float = 2.0
    lender_fees: float = 0.0
    interest_basis: str = "full"        # "full" = interest on the whole commitment; "drawn" = rehab loan drawn over time
    other_costs: float = 0.0
    target_profit: float = 30000.0
    target_margin_pct: float = 10.0
    rule_factor_pct: float = 70.0


def _rehab_interest_factor(d: DealInputs) -> float:
    """Annualised-months multiplier applied to the rehab loan: interest = loan * rate/12 * factor."""
    H, R = max(d.hold_months, 0.0), max(d.rehab_months, 0.5)
    if d.interest_basis == "full":
        return H
    if H <= R:
        return H * (H + 1) / (2 * R) if H >= 1 else H * H / (2 * R)
    return (R * (R + 1) / 2 + (H - R) * R) / R


def calculate_deal(arv: float, d: DealInputs) -> dict:
    rehab_total = d.rehab_cost * (1 + d.contingency_pct / 100)
    lp, lr = d.loan_pct_purchase / 100, d.loan_pct_rehab / 100
    r, pts, H = d.interest_rate_pct / 100, d.points_pct / 100, d.hold_months
    loan_purchase = lp * d.purchase_price
    loan_rehab = lr * rehab_total
    loan_total = loan_purchase + loan_rehab
    interest = loan_purchase * r / 12 * H + loan_rehab * r / 12 * _rehab_interest_factor(d)
    points = loan_total * pts
    holding = d.holding_per_month * H
    closing = d.purchase_price * d.buyer_closing_pct / 100
    total_cost = d.purchase_price + closing + rehab_total + holding + interest + points + d.lender_fees + d.other_costs
    selling = arv * d.selling_cost_pct / 100
    net_sale = arv - selling
    profit = net_sale - total_cost
    equity = total_cost - loan_total
    margin = profit / arv if arv else 0.0
    roi = profit / equity if equity > 0 else 0.0
    ann_roi = roi * 12 / H if H > 0 else 0.0
    breakeven = total_cost / (1 - d.selling_cost_pct / 100) if d.selling_cost_pct < 100 else float("inf")
    cushion = 1 - breakeven / arv if arv else 0.0
    max_offer_70 = arv * d.rule_factor_pct / 100 - rehab_total
    # closed-form max purchase price for a target (cost is linear in purchase price)
    f_i = r / 12 * H
    k_p = lp * (f_i + pts)
    f_r = r / 12 * _rehab_interest_factor(d)
    k_r = lr * (f_r + pts)
    fixed = rehab_total * (1 + k_r) + holding + d.lender_fees + d.other_costs
    denom = 1 + d.buyer_closing_pct / 100 + k_p

    def max_price(target_profit):
        return (arv * (1 - d.selling_cost_pct / 100) - target_profit - fixed) / denom

    max_target_profit = max_price(d.target_profit)
    max_target_margin = max_price(arv * d.target_margin_pct / 100)
    recommended = min(max_offer_70, max_target_profit, max_target_margin)
    passes_70 = d.purchase_price <= max_offer_70
    meets_profit = profit >= d.target_profit
    meets_margin = margin * 100 >= d.target_margin_pct
    reasons = []
    if not meets_profit:
        reasons.append(f"Profit ${profit:,.0f} is below the ${d.target_profit:,.0f} target.")
    if not meets_margin:
        reasons.append(f"Margin {margin:.1%} is below the {d.target_margin_pct:.0f}% target.")
    if not passes_70:
        reasons.append(f"Price is ${d.purchase_price - max_offer_70:,.0f} above the {d.rule_factor_pct:.0f}% Rule maximum.")
    if profit < 0:
        verdict, tone = "PASS", "red"
    elif meets_profit and meets_margin and passes_70:
        verdict, tone = "GO", "green"
    else:
        verdict, tone = "NEGOTIATE", "amber"
    return {
        "arv": arv, "purchase_price": d.purchase_price, "rehab_total": rehab_total, "loan_purchase": loan_purchase,
        "loan_rehab": loan_rehab, "loan_total": loan_total, "interest": interest, "points": points, "holding": holding,
        "closing": closing, "lender_fees": d.lender_fees, "other_costs": d.other_costs, "total_cost": total_cost,
        "equity": equity, "selling_cost": selling, "net_sale": net_sale, "profit": profit, "margin": margin, "roi": roi,
        "annualized_roi": ann_roi, "equity_multiple": (equity + profit) / equity if equity > 0 else 0.0,
        "breakeven_arv": breakeven, "cushion": cushion, "max_offer_70": max_offer_70,
        "headroom_70": max_offer_70 - d.purchase_price, "passes_70": passes_70,
        "max_price_target_profit": max_target_profit, "max_price_target_margin": max_target_margin,
        "recommended_max_offer": recommended, "verdict": verdict, "tone": tone, "reasons": reasons,
        "meets_profit": meets_profit, "meets_margin": meets_margin,
    }


def waterfall_items(res: dict) -> list[tuple[str, float, str]]:
    """(label, value, kind) tuples for a profit waterfall chart."""
    return [
        ("ARV", res["arv"], "total"),
        ("Selling costs", -res["selling_cost"], "relative"),
        ("Purchase", -res["purchase_price"], "relative"),
        ("Closing", -res["closing"], "relative"),
        ("Rehab + contingency", -res["rehab_total"], "relative"),
        ("Interest + points + fees", -(res["interest"] + res["points"] + res["lender_fees"]), "relative"),
        ("Holding + other", -(res["holding"] + res["other_costs"]), "relative"),
        ("Net profit", res["profit"], "total"),
    ]


def profit_grid(arv: float, d: DealInputs, arv_changes: Iterable[float], rehab_overruns: Iterable[float]) -> pd.DataFrame:
    rows = {}
    for oc in rehab_overruns:
        dd = DealInputs(**{**d.__dict__, "rehab_cost": d.rehab_cost * (1 + oc)})
        rows[f"{oc:+.0%}"] = [calculate_deal(arv * (1 + ac), dd)["profit"] for ac in arv_changes]
    g = pd.DataFrame(rows, index=[f"{a:+.0%}" for a in arv_changes])
    g.index.name = "ARV change"
    g.columns.name = "Rehab overrun"
    return g


def price_hold_grid(arv: float, d: DealInputs, price_changes: Iterable[float], hold_months: Iterable[float]) -> pd.DataFrame:
    rows = {}
    for h in hold_months:
        dd_h = {**d.__dict__, "hold_months": h}
        rows[f"{h:g} mo"] = [calculate_deal(arv, DealInputs(**{**dd_h, "purchase_price": d.purchase_price + pc}))["profit"]
                             for pc in price_changes]
    g = pd.DataFrame(rows, index=[f"{pc:+,.0f}" for pc in price_changes])
    g.index.name = "Price change ($)"
    g.columns.name = "Hold"
    return g


def tornado(arv: float, d: DealInputs, swing: float = 0.10) -> pd.DataFrame:
    base = calculate_deal(arv, d)["profit"]
    items = []

    def run(label, a=arv, **chg):
        lo = calculate_deal(a(-swing) if callable(a) else a, DealInputs(**{**d.__dict__, **{k: v(-swing) for k, v in chg.items()}}))["profit"]
        hi = calculate_deal(a(swing) if callable(a) else a, DealInputs(**{**d.__dict__, **{k: v(swing) for k, v in chg.items()}}))["profit"]
        items.append((label, lo - base, hi - base))

    run("ARV", a=lambda s: arv * (1 + s))
    run("Purchase price", purchase_price=lambda s: d.purchase_price * (1 + s))
    run("Rehab cost", rehab_cost=lambda s: d.rehab_cost * (1 + s))
    run("Hold months", hold_months=lambda s: d.hold_months * (1 + s))
    run("Interest rate", interest_rate_pct=lambda s: d.interest_rate_pct * (1 + s))
    run("Selling costs %", selling_cost_pct=lambda s: d.selling_cost_pct * (1 + s))
    df = pd.DataFrame(items, columns=["Driver", "Down", "Up"])
    df["Swing"] = (df["Up"] - df["Down"]).abs()
    return df.sort_values("Swing", ascending=True).reset_index(drop=True)


# --------------------------------------------------------------------------------------
# Batch mode
# --------------------------------------------------------------------------------------
SUBJECT_ALIASES = {"list_price": "purchase_price", "asking_price": "purchase_price", "price": "purchase_price",
                   "rehab": "rehab_cost", "rehab_budget": "rehab_cost", "grade": "renovation_grade"}


def normalize_subjects(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.columns = [_clean_col(c) for c in out.columns]
    out = out.rename(columns={**COLUMN_ALIASES, **{a: c for a, c in SUBJECT_ALIASES.items() if a in out.columns}})
    # COLUMN_ALIASES maps 'price' to sale_price; for subjects the same field means the purchase price
    if "sale_price" in out.columns and "purchase_price" not in out.columns:
        out = out.rename(columns={"sale_price": "purchase_price"})
    for c in ["address", "sqft"]:
        if c not in out.columns:
            raise ValueError(f"Subject sheet is missing required column: {c}")
    for c in ["sqft", "beds", "baths", "latitude", "longitude", "lot_sqft", "year_built", "parking", "purchase_price", "rehab_cost"]:
        if c in out.columns:
            out[c] = _to_num(out[c])
    return out.dropna(subset=["sqft"]).reset_index(drop=True)


def run_batch(comps: pd.DataFrame, subjects: pd.DataFrame, s: ValuationSettings, deal: DealInputs,
              rehab_psf_default: float = 45.0, haircut_pct: float = 0.0) -> pd.DataFrame:
    rows = []
    for _, r in subjects.iterrows():
        subj = make_subject(
            address=str(r.get("address", "")), neighborhood=str(r.get("neighborhood", "") or ""),
            property_type=str(r.get("property_type", "Row house") or "Row house"),
            sqft=float(r["sqft"]), beds=_num(r.get("beds"), 3), baths=_num(r.get("baths"), 2),
            year_built=_num(r.get("year_built"), 1920), lot_sqft=_num(r.get("lot_sqft"), 0),
            basement=r.get("basement") if isinstance(r.get("basement"), str) else "Unfinished",
            parking=_num(r.get("parking"), 0), latitude=_num(r.get("latitude")), longitude=_num(r.get("longitude")),
            renovation_grade=str(r.get("renovation_grade") or "Full") if isinstance(r.get("renovation_grade"), str) else "Full")
        cands = find_candidates(comps, subj, s)
        sel = select_comps(cands)
        est = estimate_arv(sel, s)
        row = {"address": r.get("address", ""), "sqft": subj["sqft"], "comps_found": len(cands), "comps_used": len(sel)}
        if est is None:
            row.update({"est_arv_low": np.nan, "est_arv_base": np.nan, "est_arv_high": np.nan, "confidence": 0.0,
                        "confidence_label": "None", "note": "No comps passed the filters"})
            rows.append(row)
            continue
        conf = confidence_score(sel, est, subj, s)
        arv = est["base_arv"] * (1 - haircut_pct / 100)
        row.update({"est_arv_low": est["low_arv"], "est_arv_base": est["base_arv"], "est_arv_high": est["high_arv"],
                    "arv_per_sqft": est["base_arv"] / subj["sqft"], "confidence": conf["score"],
                    "confidence_label": conf["label"],
                    "avg_distance_mi": float(sel["distance_miles"].mean()) if sel["distance_miles"].notna().any() else np.nan,
                    "note": "; ".join(conf["warnings"][:2])})
        price = _num(r.get("purchase_price"))
        rehab = _num(r.get("rehab_cost"))
        rehab_used = rehab if not np.isnan(rehab) else rehab_psf_default * subj["sqft"]
        row["rehab_used"] = rehab_used
        dd = DealInputs(**{**deal.__dict__, "rehab_cost": rehab_used})
        row["max_offer_70"] = arv * dd.rule_factor_pct / 100 - rehab_used * (1 + dd.contingency_pct / 100)
        if not np.isnan(price):
            dd = DealInputs(**{**dd.__dict__, "purchase_price": price})
            res = calculate_deal(arv, dd)
            row.update({"price": price, "profit": res["profit"], "margin": res["margin"], "headroom_70": res["headroom_70"],
                        "recommended_max_offer": res["recommended_max_offer"], "verdict": res["verdict"]})
        else:
            res = calculate_deal(arv, dd)
            row.update({"recommended_max_offer": res["recommended_max_offer"]})
        rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# ML benchmark (two models, chronological hold-out)
# --------------------------------------------------------------------------------------
GBM_NUMERIC = ["sqft", "beds", "baths", "lot_sqft", "year_built", "grade_idx", "latitude", "longitude", "sale_age_months"]


def _ml_base(df: pd.DataFrame, as_of: pd.Timestamp) -> pd.DataFrame:
    X = pd.DataFrame(index=df.index)
    X["sqft"] = pd.to_numeric(df["sqft"], errors="coerce")
    for c in ("beds", "baths", "lot_sqft", "year_built", "latitude", "longitude"):
        X[c] = pd.to_numeric(df[c], errors="coerce") if c in df.columns else np.nan
    X["grade_idx"] = df["renovation_grade"].map(grade_index) if "renovation_grade" in df.columns else np.nan
    X["grade"] = df["renovation_grade"].fillna("Unknown") if "renovation_grade" in df.columns else "Unknown"
    X["neighborhood"] = df["neighborhood"].fillna("").astype(str).str.strip() if "neighborhood" in df.columns else ""
    X["sale_age_months"] = (as_of - df["sale_date"]).dt.days / 30.4375 if "sale_date" in df.columns else 0.0
    return X


class _Hedonic:
    """Interpretable log-price regression: log(price) ~ log(sqft) + beds + baths + trend + grade + neighborhood."""

    def fit(self, X: pd.DataFrame, y_log: np.ndarray):
        from sklearn.linear_model import Ridge
        counts = X["neighborhood"].value_counts()
        self.nb_levels = [n for n, c in counts.items() if n and c >= 3]
        self.grades = [g for g in GRADES + ["Unknown"] if g != "Full"]
        M = self._matrix(X, fit=True)
        self.model = Ridge(alpha=1.0).fit(M, y_log)
        self.columns = list(M.columns)
        return self

    def _matrix(self, X: pd.DataFrame, fit: bool = False) -> pd.DataFrame:
        if fit:
            self.med = {"beds": float(X["beds"].median()) if X["beds"].notna().any() else 3.0,
                        "baths": float(X["baths"].median()) if X["baths"].notna().any() else 2.0}
        M = pd.DataFrame(index=X.index)
        M["log_sqft"] = np.log(X["sqft"].clip(lower=1))
        M["beds"] = X["beds"].fillna(self.med["beds"])
        M["baths"] = X["baths"].fillna(self.med["baths"])
        M["sale_age_months"] = X["sale_age_months"]
        if fit:
            self.mean = M.mean()
            self.std = M.std().replace(0, 1.0)
        M = (M - self.mean) / self.std
        for g in self.grades:
            M[f"grade_{g}"] = (X["grade"] == g).astype(float)
        for n in self.nb_levels:
            M[f"nb_{n}"] = (X["neighborhood"] == n).astype(float)
        return M

    def predict_log(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict(self._matrix(X)[self.columns])


class _GBM:
    def fit(self, X: pd.DataFrame, y_log: np.ndarray):
        from sklearn.ensemble import GradientBoostingRegressor
        self.feats = [c for c in GBM_NUMERIC if X[c].notna().sum() >= 0.6 * len(X)]
        self.med = X[self.feats].median(numeric_only=True)
        self.nb_levels = {n: i for i, n in enumerate(sorted(set(X["neighborhood"]) - {""}))}
        self.model = GradientBoostingRegressor(n_estimators=250, max_depth=3, learning_rate=0.05,
                                               subsample=0.85, random_state=42).fit(self._matrix(X), y_log)
        return self

    def _matrix(self, X: pd.DataFrame) -> pd.DataFrame:
        M = X[self.feats].fillna(self.med).fillna(0)
        M["neighborhood_code"] = X["neighborhood"].map(self.nb_levels).fillna(-1)
        return M

    def predict_log(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict(self._matrix(X))

    @property
    def importance(self) -> pd.Series:
        cols = self.feats + ["neighborhood_code"]
        return pd.Series(self.model.feature_importances_, index=cols).sort_values(ascending=False)


def train_ml(comps: pd.DataFrame, as_of: pd.Timestamp | None = None, min_rows: int = 30) -> dict:
    """Train two benchmark models on log(sale price) with a chronological 80/20 hold-out."""
    as_of = pd.Timestamp(as_of if as_of is not None else date.today())
    df = comps.dropna(subset=["sale_price", "sqft", "sale_date"]).sort_values("sale_date").reset_index(drop=True)
    if len(df) < min_rows:
        raise ValueError(f"At least {min_rows} clean sales are required for the ML benchmark (found {len(df)}).")
    X = _ml_base(df, as_of)
    y = np.log(df["sale_price"].to_numpy(float))
    split = int(len(df) * 0.8)
    if len(df) - split < 5:
        raise ValueError("Not enough rows left for a hold-out test.")
    models, rows, holds = {}, [], {}
    for name, cls in (("Hedonic regression", _Hedonic), ("Gradient boosting", _GBM)):
        test_model = cls().fit(X.iloc[:split], y[:split])
        pred = np.exp(test_model.predict_log(X.iloc[split:]))
        actual = df["sale_price"].iloc[split:].to_numpy(float)
        err = (actual - pred) / pred
        rows.append({"Model": name, "MAE ($)": float(np.mean(np.abs(actual - pred))), "MAPE (%)": float(np.mean(np.abs(err)) * 100),
                     "Within 5% (%)": float(np.mean(np.abs(err) <= 0.05) * 100),
                     "Within 10% (%)": float(np.mean(np.abs(err) <= 0.10) * 100), "Test rows": int(len(actual))})
        holds[name] = pd.DataFrame({"address": df["address"].iloc[split:].to_numpy(), "actual": actual, "predicted": pred})
        models[name] = {"model": cls().fit(X, y), "resid_q": (float(np.quantile(err, 0.1)), float(np.quantile(err, 0.9)))}
    table = pd.DataFrame(rows).sort_values("MAPE (%)").reset_index(drop=True)
    best = table.loc[0, "Model"]
    hed = models["Hedonic regression"]["model"]
    coef = pd.Series(hed.model.coef_, index=hed.columns)
    effects = {}
    for g in hed.grades:
        effects[f"Grade: {g} vs Full"] = float(np.exp(coef[f"grade_{g}"]) - 1)
    nb_c = coef[[c for c in coef.index if c.startswith("nb_")]]
    for c, v in nb_c.items():
        effects[f"Neighborhood: {c[3:]} vs avg"] = float(np.exp(v - nb_c.mean()) - 1)
    return {"models": models, "table": table, "best": best, "holdout": holds, "as_of": as_of,
            "importance": models["Gradient boosting"]["model"].importance,
            "effects": pd.Series(effects, name="Effect on price")}


def predict_ml(bundle: dict, subject: dict) -> dict:
    sub = pd.DataFrame([{
        "sqft": _num(subject.get("sqft")), "beds": _num(subject.get("beds")), "baths": _num(subject.get("baths")),
        "lot_sqft": _num(subject.get("lot_sqft")), "year_built": _num(subject.get("year_built")),
        "latitude": _num(subject.get("latitude")), "longitude": _num(subject.get("longitude")),
        "renovation_grade": subject.get("renovation_grade", "Full"), "neighborhood": subject.get("neighborhood", ""),
        "sale_date": bundle["as_of"]}])
    X = _ml_base(sub, bundle["as_of"])
    out = {}
    for name, m in bundle["models"].items():
        est = float(np.exp(m["model"].predict_log(X)[0]))
        lo_q, hi_q = m["resid_q"]
        out[name] = {"estimate": est, "low": est * (1 + min(lo_q, -0.02)), "high": est * (1 + max(hi_q, 0.02))}
    out["best"] = out[bundle["best"]]
    out["best_name"] = bundle["best"]
    known = bundle["models"]["Hedonic regression"]["model"].nb_levels
    out["neighborhood_known"] = str(subject.get("neighborhood", "") or "") in known
    return out


# --------------------------------------------------------------------------------------
# Demo data (SYNTHETIC)
# --------------------------------------------------------------------------------------
DEMO_NEIGHBORHOODS = {
    # name: (lat, lon, base $/sqft for a fully renovated home)  -- illustrative only
    "Patterson Park": (39.2905, -76.5890, 205),
    "Highlandtown": (39.2886, -76.5648, 190),
    "Canton": (39.2808, -76.5780, 222),
    "Fells Point": (39.2830, -76.5930, 234),
    "Federal Hill": (39.2760, -76.6140, 230),
    "Hampden": (39.3350, -76.6350, 193),
    "Pigtown": (39.2800, -76.6350, 131),
    "Waverly": (39.3270, -76.6050, 115),
    "Belair-Edison": (39.3180, -76.5600, 111),
    "Brooklyn": (39.2330, -76.6050, 90),
}
_GRADE_MULT = {"Unrenovated": 0.60, "Light": 0.76, "Moderate": 0.88, "Full": 1.00, "Premium": 1.10}


def generate_demo_market(n: int = 160, seed: int = 7, as_of: pd.Timestamp | None = None) -> pd.DataFrame:
    """Synthetic sales for demonstration only.  NOT real Baltimore transactions."""
    rng = np.random.default_rng(seed)
    as_of = pd.Timestamp(as_of if as_of is not None else date.today()).normalize()
    names = list(DEMO_NEIGHBORHOODS)
    rows = []
    for i in range(n):
        nb = names[rng.integers(len(names))]
        lat0, lon0, ppsf = DEMO_NEIGHBORHOODS[nb]
        sqft = int(np.clip(rng.normal(1250, 280), 700, 2200) // 10 * 10)
        beds = int(np.clip(round(sqft / 450 + rng.normal(0, .5)), 2, 5))
        baths = float(np.clip(round((1 + sqft / 1100 + rng.normal(0, .4)) * 2) / 2, 1, 3.5))
        grade = rng.choice(GRADES, p=[0.18, 0.17, 0.2, 0.33, 0.12])
        age = float(rng.uniform(0.2, 17.5))
        trend = (1 + 0.003) ** (-age)
        size_curve = (sqft / 1250) ** -0.12          # larger homes sell at a lower $/sqft
        price = ppsf * sqft * size_curve * _GRADE_MULT[grade] * trend * rng.normal(1, 0.045)
        price += (beds - 3) * 4000 + (baths - 1.5) * 6000
        rows.append({
            "address": f"{100 + int(rng.integers(0, 3900))} Demo {nb.split()[0]} St (SYNTHETIC)",
            "sale_date": (as_of - pd.Timedelta(days=int(age * 30.4375))).date(),
            "sale_price": int(round(price / 500) * 500), "sqft": sqft, "beds": beds, "baths": baths,
            "property_type": "row house", "latitude": round(lat0 + rng.normal(0, 0.0045), 6),
            "longitude": round(lon0 + rng.normal(0, 0.0055), 6), "neighborhood": nb, "renovation_grade": grade,
            "lot_sqft": int(np.clip(rng.normal(1300, 300), 700, 3000) // 10 * 10),
            "year_built": int(rng.choice([1900, 1910, 1920, 1930, 1940, 1950])),
            "basement": rng.choice(["none", "unfinished", "partial", "finished"], p=[.1, .6, .15, .15]),
            "parking": int(rng.choice([0, 1], p=[.8, .2])),
            "source": "Synthetic demonstration data"})
    return pd.DataFrame(rows).sort_values("sale_date", ascending=False).reset_index(drop=True)


def generate_demo_subjects(as_of: pd.Timestamp | None = None) -> pd.DataFrame:
    """A small synthetic subject sheet to try batch mode."""
    return pd.DataFrame([
        {"address": "Demo 1 - Patterson Park rowhome", "neighborhood": "Patterson Park", "sqft": 1344, "beds": 3, "baths": 2,
         "property_type": "row house", "latitude": 39.2905, "longitude": -76.5890, "purchase_price": 100000, "rehab_cost": 70000},
        {"address": "Demo 2 - Highlandtown rowhome", "neighborhood": "Highlandtown", "sqft": 1108, "beds": 3, "baths": 1,
         "property_type": "row house", "latitude": 39.2886, "longitude": -76.5648, "purchase_price": 129000, "rehab_cost": 55000},
        {"address": "Demo 3 - Canton rowhome", "neighborhood": "Canton", "sqft": 1080, "beds": 2, "baths": 1.5,
         "property_type": "row house", "latitude": 39.2808, "longitude": -76.5780, "purchase_price": 130000, "rehab_cost": 60000},
        {"address": "Demo 4 - Hampden rowhome", "neighborhood": "Hampden", "sqft": 1450, "beds": 3, "baths": 2,
         "property_type": "row house", "latitude": 39.3350, "longitude": -76.6350, "purchase_price": 155000, "rehab_cost": 75000},
        {"address": "Demo 5 - Pigtown rowhome (no price yet)", "neighborhood": "Pigtown", "sqft": 1200, "beds": 3, "baths": 1,
         "property_type": "row house", "latitude": 39.2800, "longitude": -76.6350},
    ])
