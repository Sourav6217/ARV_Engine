# Baltimore ARV Engine (Summit Dev Holdings)

A Streamlit app that estimates **After-Repair Value (ARV)** from adjusted comparable sales, then underwrites the
fix-and-flip deal (financing, 70% Rule, max offer) and stress-tests it. It also batch-processes a whole deal sheet,
backtests its own accuracy and offers an optional ML second opinion.

> The bundled data is **synthetic demo data**, not real Baltimore sales. Load your own sold comps (CSV/Excel) for real work.

## Run it

```bash
cd baltimore_arv_app
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Run the tests: `pytest -q`

## Tabs

| Tab | What it does |
|---|---|
| **ARV estimate** | Filters + adjusts comps, ranks them, lets you tick/untick comps, shows base ARV, range, confidence score with breakdown, map, charts and the full adjustment grid. Add manual comps. Choose which ARV (base / conservative / manual, with haircut) feeds the deal model. |
| **Deal underwriting** | Hard-money financing, holding costs, 70% Rule, GO / NEGOTIATE / PASS verdict, profit waterfall, max offer by method (70% rule, target profit, target margin), profit-vs-price curve, save scenarios, Excel report. |
| **Sensitivity** | Heatmaps (ARV vs rehab overrun, price vs hold time) and a tornado chart. |
| **Batch ARV** | Upload your sourcing sheet; get Est ARV Low/Base/High, confidence, 70% Rule max offer and verdict per row. Download CSV/Excel. |
| **Accuracy & ML** | Backtest (values past sales using only earlier sales) to calibrate the model, plus hedonic-regression and gradient-boosting benchmarks. |
| **Data** | Data quality report, price-per-sqft charts by grade and neighborhood, market trend, map, cleaned data download. |

## Methodology (short)

1. **Filter** comps: distance, sale age, property type, size band.
2. **Adjust** each comp to the subject *after renovation*: market trend (time), size (marginal $/sqft), bedrooms, bathrooms, basement, parking,
   lot, and renovation condition (value multiplier per grade). Every rate is editable in the sidebar.
3. **Score** similarity (location, size, type, condition, beds, baths, recency, adjustment size); rank; flag comps that exceed the net/gross adjustment caps.
4. **Weight** adjusted prices by similarity -> base ARV; range = ±max(weighted std. dev., minimum %).
5. **Confidence (0-100)**: number of comps, agreement, proximity, recency, adjustment burden, condition match.
6. **Deal**: total cost = purchase + closing + rehab + contingency + holding + interest + points + fees; max offers are solved in closed form.

## Data format

Comps (required): `address, sale_date, sale_price, sqft, beds, baths, property_type`
Optional: `latitude, longitude, neighborhood, renovation_grade (Unrenovated/Light/Moderate/Full/Premium), lot_sqft, year_built, basement, parking, source`.
Common column names (price, close_date, living_area, bedrooms, lat, lng, ...) are recognised automatically.
Templates are in `data/` and downloadable from the app.

Subject sheet (batch): `address, sqft` required; `beds, baths, neighborhood, latitude, longitude, purchase_price (or list_price), rehab_cost` helpful.

## Calibrate before trusting

The default adjustment values are illustrative. Load your real sold comps, run the **backtest**, and tune the sidebar assumptions
(trend, condition multipliers, size adjustment) until bias is near zero. Then compare estimates with the actual sale prices of
completed Summit Dev deals. Treat the output as decision support, not an appraisal.

## Files

```
app.py            Streamlit UI
arv_engine.py     valuation, underwriting, sensitivity, batch, backtest, ML (no Streamlit imports)
charts.py         Plotly figures
ui.py             styling and small components
reports.py        Excel exports
data/             sample + template CSVs, synthetic demo comps
tests/            pytest unit tests for the engine
```
