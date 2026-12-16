"""Excel exports (no Streamlit imports)."""
from __future__ import annotations

import io
from datetime import date

import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

HDR_FILL = PatternFill("solid", fgColor="1F3864")
HDR_FONT = Font(bold=True, color="FFFFFF", name="Arial", size=10)
BODY_FONT = Font(name="Arial", size=10)


def _style_sheet(ws, money_cols: set[str] = frozenset(), pct_cols: set[str] = frozenset(), width: int = 16):
    headers = [c.value for c in ws[1]]
    for cell in ws[1]:
        cell.fill, cell.font = HDR_FILL, HDR_FONT
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    for row in ws.iter_rows(min_row=2):
        for cell, h in zip(row, headers):
            cell.font = BODY_FONT
            if h in money_cols:
                cell.number_format = '$#,##0;($#,##0);-'
            elif h in pct_cols:
                cell.number_format = '0.0%'
    for i, h in enumerate(headers, 1):
        ws.column_dimensions[get_column_letter(i)].width = max(width, min(34, len(str(h)) + 4))
    ws.freeze_panes = "A2"


def build_excel_report(subject: dict, est: dict | None, conf: dict | None, selected: pd.DataFrame,
                       candidates: pd.DataFrame, deal_inputs: dict, deal: dict | None,
                       settings: dict, grids: dict[str, pd.DataFrame] | None = None) -> bytes:
    buf = io.BytesIO()
    money = {"sale_price", "adjusted_price", "net_adj", "gross_adj", "adj_time", "adj_size", "adj_beds", "adj_baths",
             "adj_basement", "adj_parking", "adj_lot", "adj_condition", "weighted_contribution"}
    pcts = {"net_adj_pct", "gross_adj_pct", "weight", "similarity_score"}
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        rows = [("Report date", str(date.today()))]
        rows += [(f"Subject: {k}", v) for k, v in subject.items()]
        if est:
            rows += [("Base ARV", est["base_arv"]), ("Low ARV", est["low_arv"]), ("High ARV", est["high_arv"]),
                     ("Weighted median ARV", est["median_arv"]), ("Comps used", est["n"]), ("Dispersion (CV)", est["cv"])]
        if conf:
            rows += [("Confidence score", conf["score"]), ("Confidence label", conf["label"])]
            rows += [(f"Warning {i + 1}", w) for i, w in enumerate(conf["warnings"])]
        pd.DataFrame(rows, columns=["Item", "Value"]).to_excel(xw, sheet_name="Summary", index=False)
        _style_sheet(xw.sheets["Summary"], width=30)
        if selected is not None and not selected.empty:
            selected.to_excel(xw, sheet_name="Selected comps", index=False)
            _style_sheet(xw.sheets["Selected comps"], money, pcts)
        if candidates is not None and not candidates.empty:
            candidates.to_excel(xw, sheet_name="All candidates", index=False)
            _style_sheet(xw.sheets["All candidates"], money, pcts)
        if deal:
            items = [(k.replace("_", " ").title(), v) for k, v in deal.items() if k not in ("reasons", "tone")]
            items += [(f"Reason {i + 1}", r) for i, r in enumerate(deal.get("reasons", []))]
            pd.DataFrame(items, columns=["Metric", "Value"]).to_excel(xw, sheet_name="Underwriting", index=False)
            _style_sheet(xw.sheets["Underwriting"], width=30)
        pd.DataFrame(list(deal_inputs.items()), columns=["Input", "Value"]).to_excel(xw, sheet_name="Deal inputs", index=False)
        _style_sheet(xw.sheets["Deal inputs"], width=28)
        flat = {k: (str(v) if isinstance(v, dict) else v) for k, v in settings.items()}
        pd.DataFrame(list(flat.items()), columns=["Setting", "Value"]).to_excel(xw, sheet_name="Model settings", index=False)
        _style_sheet(xw.sheets["Model settings"], width=30)
        for name, g in (grids or {}).items():
            g.to_excel(xw, sheet_name=name[:31])
            ws = xw.sheets[name[:31]]
            for row in ws.iter_rows(min_row=2, min_col=2):
                for cell in row:
                    cell.number_format = '$#,##0;($#,##0);-'
            ws.column_dimensions["A"].width = 18
    return buf.getvalue()


def scenarios_to_excel(scenarios: list[dict]) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        df = pd.DataFrame(scenarios)
        df.to_excel(xw, sheet_name="Scenarios", index=False)
        _style_sheet(xw.sheets["Scenarios"], {c for c in df.columns if "$" in c}, width=18)
    return buf.getvalue()


def batch_to_excel(df: pd.DataFrame) -> bytes:
    buf = io.BytesIO()
    money = {c for c in df.columns if any(k in c for k in ("arv", "price", "profit", "offer", "rehab"))
             and "per_sqft" not in c and "comps" not in c}
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        df.to_excel(xw, sheet_name="Batch ARV", index=False)
        _style_sheet(xw.sheets["Batch ARV"], money, {"margin"}, width=15)
    return buf.getvalue()
