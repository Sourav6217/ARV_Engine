"""Unit tests for the ARV engine.  Run with:  pytest -q"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import arv_engine as eng  # noqa: E402


@pytest.fixture(scope="module")
def comps():
    return eng.normalize_comps(eng.generate_demo_market(n=160, seed=7))


@pytest.fixture()
def subject():
    return eng.make_subject(neighborhood="Patterson Park", sqft=1344, beds=3, baths=2, latitude=39.2905, longitude=-76.5890,
                            renovation_grade="Full")


def test_normalize_aliases_and_money_strings():
    raw = pd.DataFrame({"Street Address": ["1 A St"], "Closed Date": ["2026-10-01"], "Close Price": ["$250,000"],
                        "Living Area": ["1,200"], "Bedrooms": [3], "Bathrooms": [1.5], "Type": ["Row/Townhouse"]})
    out = eng.normalize_comps(raw)
    assert out.loc[0, "sale_price"] == 250000 and out.loc[0, "sqft"] == 1200


def test_normalize_missing_required_raises():
    with pytest.raises(ValueError):
        eng.normalize_comps(pd.DataFrame({"address": ["x"]}))


def test_normalize_drops_bad_rows_and_duplicates():
    raw = pd.DataFrame({"address": ["a", "a", "b", "c"], "sale_date": ["2026-10-01", "2026-10-01", "bad", "2026-10-02"],
                        "sale_price": [100, 100, 100, -5], "sqft": [900, 900, 900, 900], "beds": 3, "baths": 1,
                        "property_type": "row house"})
    out, rep = eng.normalize_comps(raw, return_report=True)
    assert len(out) == 1 and rep["rows_in"] == 4


def test_candidates_respect_radius(comps, subject):
    s = eng.ValuationSettings(radius_miles=0.3)
    c = eng.find_candidates(comps, subject, s)
    assert (c["distance_miles"].dropna() <= 0.3 + 1e-9).all()


def test_size_adjustment_direction(comps, subject):
    c = eng.find_candidates(comps, subject, eng.ValuationSettings(max_comps=10))
    bigger = c[c["sqft"] > subject["sqft"]]
    smaller = c[c["sqft"] < subject["sqft"]]
    assert (bigger["adj_size"] < 0).all() and (smaller["adj_size"] > 0).all()


def test_condition_adjustment_uplifts_distressed_comps(comps, subject):
    c = eng.find_candidates(comps, subject, eng.ValuationSettings(max_comps=10, max_age_months=18, radius_miles=3))
    assert (c.loc[c["renovation_grade"] == "Unrenovated", "adj_condition"] > 0).all()
    assert (c.loc[c["renovation_grade"] == "Premium", "adj_condition"] < 0).all()


def test_estimate_weights_and_range(comps, subject):
    s = eng.ValuationSettings()
    sel = eng.select_comps(eng.find_candidates(comps, subject, s))
    est = eng.estimate_arv(sel, s)
    assert abs(sel["weight"].sum() - 1) < 1e-9
    assert est["low_arv"] < est["base_arv"] < est["high_arv"]
    assert est["range_half_width"] >= est["base_arv"] * s.min_dispersion_pct / 100 - 1e-6


def test_no_comps_returns_none(comps):
    far = eng.make_subject(sqft=1300, latitude=10.0, longitude=10.0)
    c = eng.find_candidates(comps, far, eng.ValuationSettings())
    assert c.empty and eng.estimate_arv(eng.select_comps(c)) is None


def test_confidence_bounds(comps, subject):
    s = eng.ValuationSettings()
    sel = eng.select_comps(eng.find_candidates(comps, subject, s))
    conf = eng.confidence_score(sel, eng.estimate_arv(sel, s), subject, s)
    assert 0 <= conf["score"] <= 100 and conf["label"] in ("High", "Medium", "Low")


def test_deal_profit_identity():
    d = eng.DealInputs(purchase_price=100000, rehab_cost=60000)
    r = eng.calculate_deal(300000, d)
    assert r["profit"] == pytest.approx(r["net_sale"] - r["total_cost"])
    assert r["equity"] == pytest.approx(r["total_cost"] - r["loan_total"])


@pytest.mark.parametrize("basis", ["full", "drawn"])
def test_max_price_closed_form_hits_targets(basis):
    d = eng.DealInputs(purchase_price=100000, rehab_cost=60000, interest_basis=basis, target_profit=35000, target_margin_pct=12)
    r = eng.calculate_deal(310000, d)
    p = eng.calculate_deal(310000, eng.DealInputs(**{**d.__dict__, "purchase_price": r["max_price_target_profit"]}))
    assert p["profit"] == pytest.approx(35000, abs=1)
    m = eng.calculate_deal(310000, eng.DealInputs(**{**d.__dict__, "purchase_price": r["max_price_target_margin"]}))
    assert m["margin"] == pytest.approx(0.12, abs=1e-6)


def test_all_cash_has_no_interest():
    d = eng.DealInputs(loan_pct_purchase=0, loan_pct_rehab=0, points_pct=0)
    r = eng.calculate_deal(300000, d)
    assert r["interest"] == 0 and r["points"] == 0 and r["equity"] == pytest.approx(r["total_cost"])


def test_verdict_logic():
    assert eng.calculate_deal(200000, eng.DealInputs(purchase_price=190000))["verdict"] == "PASS"
    assert eng.calculate_deal(450000, eng.DealInputs(purchase_price=90000, rehab_cost=50000))["verdict"] == "GO"


def test_grid_center_matches_base():
    d = eng.DealInputs()
    g = eng.profit_grid(300000, d, [-0.1, 0, 0.1], [0, 0.2])
    assert g.loc["+0%", "+0%"] == pytest.approx(eng.calculate_deal(300000, d)["profit"])


def test_batch_runs(comps):
    s = eng.ValuationSettings()
    out = eng.run_batch(comps, eng.normalize_subjects(eng.generate_demo_subjects()), s, eng.DealInputs())
    assert len(out) == 5 and out["est_arv_base"].notna().sum() >= 3


def test_trend_estimate_is_sensible(comps):
    t = eng.estimate_trend_pct_month(comps)
    assert t is not None and -0.5 < t < 1.5


def test_backtest_no_lookahead(comps):
    bt = eng.backtest(comps, eng.ValuationSettings(), n=20)
    assert bt["metrics"]["scored"] > 5 and bt["metrics"]["MAPE"] < 0.25


def test_ml_trains_and_predicts(comps, subject):
    b = eng.train_ml(comps)
    p = eng.predict_ml(b, subject)
    assert p["best"]["estimate"] > 100000 and p["neighborhood_known"]
