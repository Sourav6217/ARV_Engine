from __future__ import annotations
import math
import numpy as np
import pandas as pd
from datetime import datetime, date
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, median_absolute_error
from sklearn.model_selection import train_test_split

REQUIRED_COMP_COLUMNS = [
    "address", "sale_date", "sale_price", "sqft", "beds", "baths", "property_type"
]

OPTIONAL_COLUMNS = [
    "latitude", "longitude", "neighborhood", "renovation_grade",
    "lot_sqft", "year_built", "basement", "parking", "source"
]

def normalize_comps(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    missing = [c for c in REQUIRED_COMP_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            "Missing required CSV columns: " + ", ".join(missing) +
            ". Required: " + ", ".join(REQUIRED_COMP_COLUMNS)
        )
    for c in OPTIONAL_COLUMNS:
        if c not in df.columns:
            df[c] = np.nan
    df["sale_date"] = pd.to_datetime(df["sale_date"], errors="coerce")
    for c in ["sale_price", "sqft", "beds", "baths", "latitude", "longitude",
              "lot_sqft", "year_built"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["property_type"] = df["property_type"].astype(str).str.strip().str.lower()
    df["renovation_grade"] = df["renovation_grade"].fillna("Unknown").astype(str).str.title()
    df["address"] = df["address"].fillna("Unknown address").astype(str)
    df = df.dropna(subset=["sale_date", "sale_price", "sqft"])
    df = df[(df.sale_price > 0) & (df.sqft > 0)]
    return df.reset_index(drop=True)

def haversine_miles(lat1, lon1, lat2, lon2):
    if any(pd.isna(v) for v in [lat1, lon1, lat2, lon2]):
        return np.nan
    r = 3958.7613
    p1, p2 = math.radians(float(lat1)), math.radians(float(lat2))
    dlat = math.radians(float(lat2) - float(lat1))
    dlon = math.radians(float(lon2) - float(lon1))
    a = math.sin(dlat/2)**2 + math.cos(p1)*math.cos(p2)*math.sin(dlon/2)**2
    return 2*r*math.asin(math.sqrt(a))

def _grade_similarity(comp_grade, subject_grade):
    grades = {"unknown": 0, "unrenovated": 0, "poor": 0, "light": 1,
              "moderate": 2, "full": 3, "fully renovated": 3, "premium": 4}
    a = grades.get(str(comp_grade).strip().lower(), 0)
    b = grades.get(str(subject_grade).strip().lower(), 0)
    return max(0.0, 1.0 - abs(a-b)/4.0)

def score_comps(comps, subject, radius_miles=0.5, max_sale_age_months=12, max_comps=5):
    df = comps.copy()
    today = pd.Timestamp(date.today())
    df["sale_age_months"] = (today - df["sale_date"]).dt.days / 30.4375
    df = df[(df["sale_age_months"] >= 0) & (df["sale_age_months"] <= max_sale_age_months)]
    if df.empty:
        return df

    # Distance: if both subject and comp coordinates exist, use actual great-circle distance.
    df["distance_miles"] = df.apply(
        lambda r: haversine_miles(subject.get("latitude"), subject.get("longitude"),
                                  r.get("latitude"), r.get("longitude")), axis=1
    )
    has_geo = df["distance_miles"].notna().any()
    if has_geo:
        # Rows without coordinates cannot be confidently distance-screened.
        df = df[df["distance_miles"].notna() & (df["distance_miles"] <= radius_miles)]
    if df.empty:
        return df

    target_type = str(subject.get("property_type", "")).lower()
    df = df[df["property_type"].str.contains(target_type.split()[0], na=False)]
    if df.empty:
        return df

    target_sqft = float(subject["sqft"])
    df = df[(df["sqft"] >= target_sqft*0.70) & (df["sqft"] <= target_sqft*1.30)]
    if df.empty:
        return df

    # Transparent similarity components. These are heuristic starting weights, not learned coefficients.
    df["size_similarity"] = 1 - (df["sqft"] - target_sqft).abs() / target_sqft
    df["bed_similarity"] = 1 - (df["beds"].fillna(subject["beds"]) - subject["beds"]).abs() / max(1, subject["beds"]+1)
    df["bath_similarity"] = 1 - (df["baths"].fillna(subject["baths"]) - subject["baths"]).abs() / max(1, subject["baths"]+1)
    df["grade_similarity"] = df["renovation_grade"].apply(lambda x: _grade_similarity(x, subject["renovation_grade"]))
    if has_geo:
        df["location_similarity"] = np.exp(-df["distance_miles"] / max(radius_miles, 0.05))
    else:
        df["location_similarity"] = 0.5
    df["recency_similarity"] = np.exp(-df["sale_age_months"] / max(max_sale_age_months, 1))
    df["type_similarity"] = 1.0

    df["similarity_score"] = (
        0.30*df["location_similarity"] +
        0.20*df["size_similarity"].clip(0, 1) +
        0.15*df["type_similarity"] +
        0.15*df["grade_similarity"] +
        0.10*df["bed_similarity"].clip(0, 1) +
        0.05*df["bath_similarity"].clip(0, 1) +
        0.05*df["recency_similarity"]
    )

    # PPSF adjustment to target size. This is a simple screening adjustment, not an appraisal-grade adjustment.
    df["raw_ppsf"] = df["sale_price"] / df["sqft"]
    df["adjusted_sale_price"] = df["raw_ppsf"] * target_sqft

    # Normalize scores into weights.
    df = df.sort_values("similarity_score", ascending=False).head(max_comps).copy()
    if df.empty:
        return df
    scores = df["similarity_score"].clip(lower=0.001)
    df["weight"] = scores / scores.sum()
    df["weighted_contribution"] = df["adjusted_sale_price"] * df["weight"]
    return df.sort_values("similarity_score", ascending=False).reset_index(drop=True)

def estimate_arv(scored):
    if scored is None or scored.empty:
        return None
    w = scored["weight"].to_numpy(dtype=float)
    p = scored["adjusted_sale_price"].to_numpy(dtype=float)
    base = float(np.sum(w*p) / np.sum(w))
    # Weighted dispersion around estimate; not a calibrated prediction interval.
    variance = float(np.sum(w*(p-base)**2) / np.sum(w))
    sd = math.sqrt(max(variance, 0))
    return {
        "base_arv": base,
        "low_arv": max(0, base - 1.0*sd),
        "high_arv": base + 1.0*sd,
        "weighted_sd": sd
    }

def calculate_underwriting(arv, purchase_price, rehab_cost, closing_holding,
                            selling_cost_pct, contingency_pct, target_profit,
                            financing_cost=0, other_costs=0):
    rehab_with_contingency = rehab_cost * (1 + contingency_pct/100)
    selling_cost = arv * selling_cost_pct/100
    total_cost_before_sale = (
        purchase_price + rehab_with_contingency + closing_holding +
        financing_cost + other_costs
    )
    estimated_profit = arv - selling_cost - total_cost_before_sale
    # Solve target profit = ARV - selling costs - all costs, for purchase price.
    max_purchase_price = (
        arv - selling_cost - rehab_with_contingency - closing_holding -
        financing_cost - other_costs - target_profit
    )
    return {
        "rehab_with_contingency": rehab_with_contingency,
        "selling_cost": selling_cost,
        "total_cost_before_sale": total_cost_before_sale,
        "estimated_profit": estimated_profit,
        "max_purchase_price": max_purchase_price
    }

def generate_sample_comps(lat, lon):
    """Clearly synthetic data for app demonstration; never use as actual Baltimore sales."""
    today = pd.Timestamp(date.today())
    rows = []
    examples = [
        ("Demo Comp A", 270000, 1450, 3, 2, 0.08, 0.02, "Full"),
        ("Demo Comp B", 285000, 1550, 3, 2, 0.15, -0.01, "Full"),
        ("Demo Comp C", 295000, 1600, 4, 2.5, -0.10, 0.06, "Premium"),
        ("Demo Comp D", 265000, 1480, 3, 1.5, 0.22, 0.03, "Moderate"),
        ("Demo Comp E", 278000, 1520, 3, 2, -0.18, -0.04, "Full"),
        ("Demo Comp F", 260000, 1400, 3, 2, 0.30, -0.08, "Moderate"),
        ("Demo Comp G", 288000, 1580, 4, 2, -0.25, 0.10, "Premium"),
    ]
    for i, (addr, price, area, b, ba, dx, dy, grade) in enumerate(examples):
        rows.append({
            "address": addr + " (SYNTHETIC)",
            "sale_date": (today - pd.Timedelta(days=30*(i+1))).date(),
            "sale_price": price, "sqft": area, "beds": b, "baths": ba,
            "property_type": "row house",
            "latitude": float(lat) + dx/69,
            "longitude": float(lon) + dy/53,
            "neighborhood": "Demo Baltimore",
            "renovation_grade": grade,
            "source": "Synthetic demonstration data"
        })
    return pd.DataFrame(rows)

def train_optional_model(hist):
    """Optional baseline model. Requires sale_price and basic property columns."""
    df = hist.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    needed = ["sale_price", "sqft", "beds", "baths"]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError("Historical file missing columns: " + ", ".join(missing))
    features = ["sqft", "beds", "baths"]
    for col in ["year_built", "lot_sqft"]:
        if col in df.columns:
            features.append(col)
    df = df.dropna(subset=needed).copy()
    for col in features + ["sale_price"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=features + ["sale_price"])
    if len(df) < 30:
        raise ValueError("At least 30 clean transactions are required for this basic benchmark; more is strongly preferred.")
    if "sale_date" in df.columns:
        df["sale_date"] = pd.to_datetime(df["sale_date"], errors="coerce")
        df = df.sort_values("sale_date")
        split = int(len(df)*0.8)
        train, test = df.iloc[:split], df.iloc[split:]
    else:
        train, test = train_test_split(df, test_size=0.2, random_state=42)
    if len(test) < 2:
        raise ValueError("Not enough test rows after splitting.")
    model = RandomForestRegressor(n_estimators=300, min_samples_leaf=3, random_state=42)
    model.fit(train[features], train["sale_price"])
    pred = model.predict(test[features])
    metrics = {
        "test_rows": int(len(test)),
        "MAE_dollars": round(float(mean_absolute_error(test["sale_price"], pred)), 2),
        "Median_AE_dollars": round(float(median_absolute_error(test["sale_price"], pred)), 2),
        "MAPE_percent": round(float(np.mean(np.abs((test["sale_price"]-pred)/test["sale_price"]))*100), 2)
    }
    return model, metrics, features

def predict_ml(model, feature_cols, subject_row):
    x = pd.DataFrame([{c: subject_row.get(c, 0) for c in feature_cols}])
    return float(model.predict(x)[0])
