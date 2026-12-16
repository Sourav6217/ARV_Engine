"""Plotly figure builders for the ARV app (no Streamlit imports)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from arv_engine import waterfall_items

NAVY, BLUE, TEAL, GREEN, AMBER, RED, GREY = "#1F3864", "#2457A7", "#0E9F8E", "#2E9E5B", "#F2A900", "#D64545", "#8A94A6"
FONT = dict(family="Inter, Segoe UI, Arial, sans-serif", size=12, color="#172033")


def _base(fig: go.Figure, height: int = 380, title: str | None = None) -> go.Figure:
    fig.update_layout(
        height=height, title=dict(text=title, x=0.01, y=0.97, yanchor="top", font=dict(size=15, color=NAVY)) if title else None,
        font=FONT, margin=dict(l=10, r=10, t=95 if title else 30, b=10),
        paper_bgcolor="white", plot_bgcolor="white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0.0),
    )
    fig.update_xaxes(gridcolor="#EEF1F6", zeroline=False)
    fig.update_yaxes(gridcolor="#EEF1F6", zeroline=False)
    return fig


def money_axis(fig: go.Figure, axis: str = "y") -> go.Figure:
    getattr(fig, f"update_{axis}axes")(tickformat="$,.0f")
    return fig


def comp_map(candidates: pd.DataFrame, selected_idx: list[int], subject: dict) -> go.Figure | None:
    geo = candidates.dropna(subset=["latitude", "longitude"]).copy()
    slat, slon = subject.get("latitude"), subject.get("longitude")
    if geo.empty and (slat is None or pd.isna(slat)):
        return None
    geo["Status"] = np.where(geo.index.isin(selected_idx), "Selected comp", "Candidate (not used)")
    geo["label"] = geo["address"].str.replace(" (SYNTHETIC)", "", regex=False)
    geo["hover_price"] = geo["sale_price"].map("${:,.0f}".format)
    fig = go.Figure()
    for status, color, size in (("Candidate (not used)", GREY, 9), ("Selected comp", BLUE, 14)):
        sub = geo[geo["Status"] == status]
        if sub.empty:
            continue
        fig.add_trace(go.Scattermap(
            lat=sub["latitude"], lon=sub["longitude"], mode="markers", name=status,
            marker=dict(size=size, color=color, opacity=0.9),
            text=sub["label"] + "<br>Sold " + sub["hover_price"] + "<br>" + sub["sqft"].astype(int).astype(str) + " sqft",
            hoverinfo="text"))
    if slat is not None and not pd.isna(slat) and not pd.isna(subject.get("longitude")):
        fig.add_trace(go.Scattermap(lat=[slat], lon=[subject["longitude"]], mode="markers", name="Subject",
                                    marker=dict(size=19, color=RED), text=["Subject property"], hoverinfo="text"))
        center = dict(lat=float(slat), lon=float(subject["longitude"]))
    else:
        center = dict(lat=float(geo["latitude"].mean()), lon=float(geo["longitude"].mean()))
    fig.update_layout(map=dict(style="open-street-map", center=center, zoom=13.3),
                      height=420, margin=dict(l=0, r=0, t=0, b=0),
                      legend=dict(orientation="h", yanchor="top", y=0.99, xanchor="left", x=0.01, bgcolor="rgba(255,255,255,.85)"))
    return fig


def price_compare(selected: pd.DataFrame, base_arv: float, low: float, high: float) -> go.Figure:
    df = selected.copy()
    df["label"] = df["address"].str.replace(" (SYNTHETIC)", "", regex=False).str.slice(0, 26)
    fig = go.Figure()
    fig.add_trace(go.Bar(x=df["label"], y=df["sale_price"], name="Sold price", marker_color="#B8C4DA"))
    fig.add_trace(go.Bar(x=df["label"], y=df["adjusted_price"], name="Adjusted to subject", marker_color=BLUE))
    fig.add_hrect(y0=low, y1=high, fillcolor=TEAL, opacity=0.10, line_width=0)
    fig.add_hline(y=base_arv, line_dash="dash", line_color=TEAL, annotation_text=f"Base ARV ${base_arv:,.0f}",
                  annotation_position="top left")
    fig.update_layout(barmode="group")
    _base(fig, 380, "Sold vs. adjusted comparable prices")
    return money_axis(fig)


def adjustment_stack(selected: pd.DataFrame) -> go.Figure:
    names = {"adj_time": "Market time", "adj_size": "Size", "adj_beds": "Bedrooms", "adj_baths": "Bathrooms",
             "adj_basement": "Basement", "adj_parking": "Parking", "adj_lot": "Lot", "adj_condition": "Condition"}
    palette = [NAVY, BLUE, TEAL, GREEN, AMBER, "#9B6BCC", GREY, RED]
    df = selected.copy()
    df["label"] = df["address"].str.replace(" (SYNTHETIC)", "", regex=False).str.slice(0, 26)
    fig = go.Figure()
    for (col, nm), color in zip(names.items(), palette):
        fig.add_trace(go.Bar(x=df["label"], y=df[col], name=nm, marker_color=color))
    fig.update_layout(barmode="relative")
    _base(fig, 380, "How each comp was adjusted ($)")
    return money_axis(fig)


def arv_range(est: dict, selected: pd.DataFrame, asking: float | None = None) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[est["low_arv"], est["high_arv"]], y=[0, 0], mode="lines",
                             line=dict(color=TEAL, width=14), name="Indicative range", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=selected["adjusted_price"], y=np.zeros(len(selected)), mode="markers",
                             marker=dict(size=13, color=BLUE, line=dict(color="white", width=1)),
                             name="Adjusted comps",
                             text=selected["address"].str.replace(" (SYNTHETIC)", "", regex=False),
                             hovertemplate="%{text}<br>$%{x:,.0f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=[est["base_arv"]], y=[0], mode="markers+text", text=["Base ARV"], textposition="top center",
                             marker=dict(size=20, color=NAVY, symbol="diamond"), name="Base ARV",
                             hovertemplate="$%{x:,.0f}<extra>Base ARV</extra>"))
    if asking:
        fig.add_vline(x=asking, line_dash="dot", line_color=RED, annotation_text="Reference price")
    fig.update_yaxes(visible=False, range=[-1, 1])
    _base(fig, 190)
    return money_axis(fig, "x")


def ppsf_scatter(selected: pd.DataFrame, subject_sqft: float, base_arv: float) -> go.Figure:
    fig = px.scatter(selected, x="sqft", y="adjusted_price", size="weight", color="renovation_grade",
                     hover_name="address", size_max=34,
                     labels={"sqft": "Living area (sqft)", "adjusted_price": "Adjusted price"})
    fig.add_trace(go.Scatter(x=[subject_sqft], y=[base_arv], mode="markers", name="Subject (base ARV)",
                             marker=dict(size=18, color=RED, symbol="star")))
    _base(fig, 380, "Adjusted price vs. size (bubble = weight)")
    return money_axis(fig)


def waterfall(res: dict) -> go.Figure:
    items = waterfall_items(res)
    measures = ["absolute"] + ["relative"] * (len(items) - 2) + ["total"]
    fig = go.Figure(go.Waterfall(
        x=[i[0] for i in items], y=[i[1] for i in items], measure=measures,
        increasing=dict(marker=dict(color=GREEN)), decreasing=dict(marker=dict(color="#E58E8E")),
        totals=dict(marker=dict(color=NAVY)), connector=dict(line=dict(color="#C8D0DE")),
        text=[f"-${abs(v):,.0f}" if v < 0 else f"${v:,.0f}" for _, v, _ in items], textposition="outside"))
    _base(fig, 400, "From ARV to net profit")
    return money_axis(fig)


def heatmap(grid: pd.DataFrame, title: str, target: float = 0.0) -> go.Figure:
    z = grid.to_numpy(float)
    text = [[(f"-${abs(v):,.0f}" if v < 0 else f"${v:,.0f}") for v in row] for row in z]
    span = max(abs(z.max() - target), abs(z.min() - target), 1)
    fig = go.Figure(go.Heatmap(
        z=z, x=[str(x) for x in grid.columns], y=[str(y) for y in grid.index], text=text, texttemplate="%{text}",
        hovertemplate="%{text}<extra></extra>", xgap=2, ygap=2,
        colorscale=[[0, "#E58E8E"], [0.5, "#FFFFFF"], [1, "#7BC69B"]], zmid=target, zmin=target - span, zmax=target + span,
        showscale=False))
    fig.update_xaxes(title=grid.columns.name, side="top", type="category")
    fig.update_yaxes(title=grid.index.name, autorange="reversed", type="category")
    _base(fig, 360, title)
    fig.update_layout(margin=dict(l=10, r=10, t=115, b=10))
    return fig


def tornado_chart(df: pd.DataFrame, swing: float) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Bar(y=df["Driver"], x=df["Down"], orientation="h", name=f"-{swing:.0%}", marker_color="#E58E8E"))
    fig.add_trace(go.Bar(y=df["Driver"], x=df["Up"], orientation="h", name=f"+{swing:.0%}", marker_color=BLUE))
    fig.update_layout(barmode="overlay")
    _base(fig, 340, f"Profit change for a ±{swing:.0%} move in each driver")
    return money_axis(fig, "x")


def importance_bar(imp: pd.Series, title: str = "Feature importance") -> go.Figure:
    imp = imp.sort_values()
    fig = go.Figure(go.Bar(x=imp.values, y=imp.index, orientation="h", marker_color=BLUE))
    return _base(fig, 340, title)


def actual_vs_pred(hold: pd.DataFrame) -> go.Figure:
    lo, hi = float(min(hold["actual"].min(), hold["predicted"].min())), float(max(hold["actual"].max(), hold["predicted"].max()))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", line=dict(color=GREY, dash="dash"), name="Perfect"))
    fig.add_trace(go.Scatter(x=hold["actual"], y=hold["predicted"], mode="markers", marker=dict(size=9, color=BLUE),
                             text=hold["address"], name="Hold-out sales"))
    fig.update_xaxes(title="Actual sale price")
    fig.update_yaxes(title="Predicted")
    _base(fig, 360, "Hold-out test: predicted vs actual")
    fig = money_axis(fig, "x")
    return money_axis(fig, "y")


def market_box(comps: pd.DataFrame) -> go.Figure:
    df = comps.copy()
    order = [g for g in ["Unrenovated", "Light", "Moderate", "Full", "Premium", "Unknown"] if g in set(df["renovation_grade"])]
    fig = px.box(df, x="renovation_grade", y="ppsf", color="renovation_grade", points="all", category_orders={"renovation_grade": order},
                 labels={"ppsf": "$ per sq ft", "renovation_grade": ""},
                 color_discrete_sequence=["#E58E8E", "#F2C94C", "#9BC1F0", BLUE, TEAL, GREY])
    fig.update_layout(showlegend=False)
    return _base(fig, 380, "Price per sq ft by renovation grade")


def market_by_neighborhood(comps: pd.DataFrame) -> go.Figure:
    df = comps[comps["renovation_grade"].isin(["Full", "Premium"]) & (comps["neighborhood"].astype(str) != "")]
    if df.empty:
        df = comps[comps["neighborhood"].astype(str) != ""]
    if df.empty:
        return _base(go.Figure(), 380, "Median $/sq ft by neighborhood (no neighborhood labels in data)")
    g = df.groupby("neighborhood").agg(med=("ppsf", "median"), n=("ppsf", "size")).sort_values("med")
    fig = go.Figure(go.Bar(x=g["med"], y=g.index, orientation="h", marker_color=BLUE,
                           text=[f"${v:,.0f}  (n={n})" for v, n in zip(g["med"], g["n"])], textposition="outside"))
    fig.update_xaxes(tickformat="$,.0f", range=[0, float(g["med"].max()) * 1.3])
    return _base(fig, 380, "Median $/sq ft by neighborhood (renovated sales)")


def market_trend(comps: pd.DataFrame) -> go.Figure:
    df = comps.copy()
    df["month"] = df["sale_date"].dt.to_period("M").dt.to_timestamp()
    g = df.groupby("month").agg(median_ppsf=("ppsf", "median"), sales=("sale_price", "size")).reset_index()
    fig = go.Figure()
    fig.add_trace(go.Bar(x=g["month"], y=g["sales"], name="Sales per month", marker_color="#D5DDEC", yaxis="y2"))
    fig.add_trace(go.Scatter(x=g["month"], y=g["median_ppsf"], name="Median $/sqft", mode="lines+markers", line=dict(color=BLUE, width=3)))
    fig.update_layout(yaxis2=dict(overlaying="y", side="right", showgrid=False, title="Sales", rangemode="tozero", tickformat="d"),
                      yaxis=dict(title="Median $/sqft", tickformat="$,.0f"))
    return _base(fig, 380, "Market activity and median $/sq ft")


def profit_curve(prices: list[float], profits: list[float], current: float, markers: dict[str, float]) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=prices, y=profits, mode="lines", line=dict(color=BLUE, width=3), name="Net profit"))
    fig.add_hline(y=0, line_color=GREY, line_dash="dot")
    fig.add_vline(x=current, line_color=RED, line_dash="dash", annotation_text="Current price", annotation_position="top left")
    merged: dict[float, list[str]] = {}
    for label, x in markers.items():
        merged.setdefault(round(x, -2), []).append(label)
    colors = [GREEN, TEAL, AMBER, "#9B6BCC"]
    for i, (x, labels) in enumerate(merged.items()):
        fig.add_vline(x=x, line_color=colors[i % len(colors)], line_dash="dot", annotation_text=" = ".join(labels),
                      annotation_position="top right" if i % 2 == 0 else "bottom right")
    fig.update_xaxes(title="Purchase price")
    fig.update_yaxes(title="Net profit")
    _base(fig, 380, "Net profit by purchase price")
    fig = money_axis(fig, "x")
    return money_axis(fig, "y")


def backtest_scatter(tab: pd.DataFrame) -> go.Figure:
    lo, hi = float(min(tab["actual"].min(), tab["estimate"].min())), float(max(tab["actual"].max(), tab["estimate"].max()))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", line=dict(color=GREY, dash="dash"), name="Perfect"))
    fig.add_trace(go.Scatter(x=tab["actual"], y=tab["estimate"], mode="markers",
                             marker=dict(size=9, color=tab["confidence"], colorscale=[[0, "#E58E8E"], [0.5, "#F2C94C"], [1, "#2E9E5B"]],
                                         cmin=30, cmax=100, colorbar=dict(title="Confidence"), line=dict(color="white", width=1)),
                             text=tab["address"], hovertemplate="%{text}<br>Actual $%{x:,.0f}<br>Estimate $%{y:,.0f}<extra></extra>",
                             name="Backtested sales"))
    fig.update_xaxes(title="Actual sale price")
    fig.update_yaxes(title="Estimated ARV")
    _base(fig, 380, "Backtest: estimate vs actual (colour = confidence)")
    fig = money_axis(fig, "x")
    return money_axis(fig, "y")


def error_hist(tab: pd.DataFrame) -> go.Figure:
    fig = go.Figure(go.Histogram(x=tab["error_pct"] * 100, nbinsx=24, marker_color=BLUE))
    fig.add_vline(x=0, line_color=GREY, line_dash="dash")
    fig.update_xaxes(title="Estimate error (%)  (positive = over-estimate)")
    fig.update_yaxes(title="Sales")
    return _base(fig, 380, "Distribution of errors")
