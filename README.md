# Baltimore ARV Engine — Streamlit MVP

An internal decision-support prototype for estimating After Repair Value (ARV) from comparable sold properties and screening fix-and-flip economics.

## What this MVP does

- Captures a subject property's characteristics and planned renovation grade.
- Accepts an uploaded sold-comps CSV or uses a clearly synthetic demonstration dataset.
- Filters comps by sale recency, property type, size and (when coordinates exist) distance.
- Calculates transparent heuristic similarity scores.
- Produces a weighted comparable-sales ARV indication and an illustrative low/high spread.
- Calculates project profit and maximum purchase price for a target profit.
- Provides an optional Random Forest benchmark for a separate historical sales file.
- Exports selected comps and a summary CSV.

## Important limitations

1. Demo records are synthetic and are NOT actual Baltimore transactions.
2. This app does not scrape Zillow, Redfin, SDAT, Bright MLS or other websites.
3. You must obtain and use transaction/property data under the applicable terms and licenses.
4. Similarity weights and price adjustments are starter heuristics, not appraisal adjustments.
5. The low/high values are weighted dispersion indications, not statistically calibrated prediction intervals.
6. The optional ML benchmark predicts sale prices from available features. It is not automatically a renovation-aware ARV model.
7. This is not a formal appraisal, broker price opinion, or investment guarantee.

## Run locally

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

## Deploy to Streamlit Community Cloud

1. Create a GitHub repository.
2. Upload `app.py`, `arv_engine.py`, `requirements.txt`, `README.md`, and the `data/` folder.
3. Open https://share.streamlit.io/
4. Connect the GitHub repository and select `app.py` as the main file.
5. Deploy.

Do not commit private property records, MLS data, API keys or investor information to a public repository. Use a private repository and approved secrets/storage for confidential data.

## Comparable CSV format

Required columns:

| Column | Meaning |
|---|---|
| address | Property address or internal identifier |
| sale_date | Sale date (e.g. 2026-03-15) |
| sale_price | Verified sold price in USD |
| sqft | Living area in square feet |
| beds | Bedroom count |
| baths | Bathroom count |
| property_type | e.g. row house, townhouse, single-family |

Optional columns:

- `latitude`, `longitude`: decimal coordinates
- `neighborhood`: submarket label
- `renovation_grade`: Unrenovated, Light, Moderate, Full, Premium
- `lot_sqft`, `year_built`, `basement`, `parking`, `source`

Example:

```csv
address,sale_date,sale_price,sqft,beds,baths,property_type,latitude,longitude,neighborhood,renovation_grade
"100 Example St",2026-05-10,270000,1450,3,2,row house,39.29,-76.61,Baltimore,Full
```

## Historical ML CSV

For the optional baseline, required columns are `sale_price`, `sqft`, `beds`, and `baths`. Optional columns include `sale_date`, `year_built`, and `lot_sqft`.

For ARV modelling, the training sample should represent the completed condition being predicted. Maintain renovation labels and avoid mixing distressed/as-is sales with renovated sales without explicitly modelling condition.

## Recommended next development steps

1. Replace synthetic data with authorized Baltimore transaction records.
2. Add parcel ID matching and source/provenance tracking.
3. Verify renovation condition using listing evidence, permits and human review.
4. Add neighborhood-specific and time-based validation.
5. Calibrate comparable filters and adjustment factors against completed deals.
6. Add uncertainty calibration and a low-confidence / insufficient-comps warning.
7. Add audit logs, role-based access and secure storage before business use.
