"""Streamlit presentation helpers (styling + small components)."""
from __future__ import annotations

import html

import pandas as pd
import streamlit as st

TONES = {
    "neutral": ("#F3F6FB", "#1F3864", "#D5DDEC"),
    "green": ("#EAF7EF", "#1E7A44", "#BFE3CC"),
    "amber": ("#FFF6E0", "#9A6A00", "#F5DFA3"),
    "red": ("#FDECEC", "#B03030", "#F3C2C2"),
    "blue": ("#EAF1FF", "#2457A7", "#C6D8F7"),
}


def _ver(v: str) -> tuple[int, ...]:
    out = []
    for p in v.split(".")[:3]:
        digits = "".join(ch for ch in p if ch.isdigit())
        out.append(int(digits) if digits else 0)
    return tuple(out)


NEW_API = _ver(st.__version__) >= (1, 49, 0)


def stretch() -> dict:
    """Keyword for full-width elements that works on old and new Streamlit versions."""
    return {"width": "stretch"} if NEW_API else {"use_container_width": True}


def show_df(df: pd.DataFrame, **kw):
    return st.dataframe(df, **stretch(), **kw)


def show_chart(fig, key: str | None = None):
    return st.plotly_chart(fig, key=key, **stretch())


def editor(df: pd.DataFrame, **kw):
    return st.data_editor(df, **stretch(), **kw)


def money(x, decimals: int = 0) -> str:
    if x is None or (isinstance(x, float) and pd.isna(x)):
        return "n/a"
    sign = "-" if x < 0 else ""
    return f"{sign}${abs(x):,.{decimals}f}"


def pct(x, decimals: int = 1) -> str:
    return "n/a" if x is None or (isinstance(x, float) and pd.isna(x)) else f"{x * 100:.{decimals}f}%"


CSS = """
<style>
:root { --navy:#1F3864; --blue:#2457A7; --teal:#0E9F8E; --ink:#172033; --muted:#5B6B86; }
.block-container { padding-top: 1.4rem; padding-bottom: 3rem; max-width: 1300px; }
.arv-hero { background: linear-gradient(120deg, #1F3864 0%, #2457A7 60%, #0E9F8E 120%); color: white;
            padding: 22px 28px; border-radius: 16px; margin-bottom: 18px; }
.arv-hero h1 { margin: 0; font-size: 1.75rem; font-weight: 700; color: white; letter-spacing: -0.01em; }
.arv-hero p { margin: 4px 0 0 0; color: #DCE7F8; font-size: 0.95rem; }
.kpi { border-radius: 14px; padding: 14px 16px; border: 1px solid; min-height: 112px; box-sizing: border-box; }
.kpi .lab { font-size: 0.74rem; text-transform: uppercase; letter-spacing: .06em; opacity: .75; font-weight: 600; }
.kpi .val { font-size: 1.5rem; white-space: nowrap; font-weight: 700; line-height: 1.25; letter-spacing: -0.01em; }
.kpi .sub { font-size: 0.8rem; opacity: .8; margin-top: 2px; }
.badge { display:inline-block; padding: 3px 11px; border-radius: 999px; font-size: .8rem; font-weight: 700; border:1px solid; }
.verdict { border-radius: 16px; padding: 16px 22px; border: 1px solid; margin-bottom: 14px; }
.verdict .v { font-size: 1.9rem; font-weight: 800; letter-spacing: .02em; }
.verdict .r { font-size: .92rem; margin-top: 2px; }
.note { font-size: .82rem; color: var(--muted); }
.conf-row { display:flex; align-items:center; gap:10px; margin: 6px 0; font-size:.88rem; }
.conf-row .name { width: 170px; font-weight: 600; color: var(--ink); }
.conf-row .bar { flex:1; height: 9px; background:#E6EBF4; border-radius: 6px; overflow:hidden; }
.conf-row .fill { height:100%; border-radius: 6px; }
.conf-row .det { width: 46%; color: var(--muted); font-size:.8rem; }
div[data-testid="stTabs"] button { font-weight: 600; }
</style>
"""


def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


def hero(title: str, subtitle: str):
    st.markdown(f'<div class="arv-hero"><h1>{html.escape(title)}</h1><p>{html.escape(subtitle)}</p></div>', unsafe_allow_html=True)


def kpi(label: str, value: str, sub: str = "", tone: str = "neutral"):
    bg, fg, border = TONES.get(tone, TONES["neutral"])
    st.markdown(
        f'<div class="kpi" style="background:{bg};color:{fg};border-color:{border}">'
        f'<div class="lab">{html.escape(label)}</div><div class="val">{html.escape(value)}</div>'
        f'<div class="sub">{html.escape(sub) if sub else "&nbsp;"}</div></div>', unsafe_allow_html=True)


def badge(text: str, tone: str = "neutral") -> str:
    bg, fg, border = TONES.get(tone, TONES["neutral"])
    return f'<span class="badge" style="background:{bg};color:{fg};border-color:{border}">{html.escape(text)}</span>'


def verdict_banner(verdict: str, tone: str, reasons: list[str], recommended: float | None = None):
    bg, fg, border = TONES[tone]
    text = {"GO": "Meets every target at this price.", "NEGOTIATE": "Workable only at a lower price or with different assumptions.",
            "PASS": "Loses money at these assumptions."}[verdict]
    extra = "".join(f"<div class='r'>• {html.escape(r)}</div>" for r in reasons)
    rec = f"<div class='r'><b>Recommended max offer: {money(recommended)}</b></div>" if recommended is not None else ""
    st.markdown(f'<div class="verdict" style="background:{bg};color:{fg};border-color:{border}">'
                f'<div class="v">{verdict}</div><div class="r">{text}</div>{extra}{rec}</div>', unsafe_allow_html=True)


def confidence_panel(conf: dict):
    for c in conf["components"]:
        sc = c["score"]
        color = "#2E9E5B" if sc >= 0.75 else "#F2A900" if sc >= 0.45 else "#D64545"
        st.markdown(
            f'<div class="conf-row"><div class="name">{html.escape(c["name"])}</div>'
            f'<div class="bar"><div class="fill" style="width:{sc * 100:.0f}%;background:{color}"></div></div>'
            f'<div class="det">{html.escape(c["detail"])}</div></div>', unsafe_allow_html=True)
    for w in conf["warnings"]:
        st.warning(w, icon="⚠️")
