# Customer Churn: Prediction + Profit Impact
End-to-end DuckDB, scikit-learn, XGBoost, profit simulation, and Streamlit project.
## Setup
1. Save the IBM Telco Customer Churn file as `data/raw/telco_churn.csv`.
2. `python -m venv .venv`
3. Windows: `.venv\Scripts\activate`; macOS/Linux: `source .venv/bin/activate`
4. `pip install -r requirements.txt`
5. `python -m src.data`
6. `python -m src.train`
7. `streamlit run app/streamlit_app.py`
8. `pytest`
Profit figures use assumptions, not measured causal impact. Default interpretation uses 30% save rate, $20 contact cost, and 12 months retained value.

## Testing with synthetic sample data
`data/sample/telco_churn_sample.csv` contains 1,000 **synthetic** customers in the IBM Telco schema
(same 21 columns, ~26% churn, blank `TotalCharges` for tenure-0 customers). It exists only to test
the pipeline; never report metrics or profit figures from it.

```powershell
# Windows PowerShell
$env:CHURN_DATA="data/sample/telco_churn_sample.csv"
python -m src.train
streamlit run app/streamlit_app.py
Remove-Item Env:CHURN_DATA   # switch back to data/raw/telco_churn.csv
```
macOS/Linux: `CHURN_DATA=data/sample/telco_churn_sample.csv python -m src.train`

Regenerate or resize: `python scripts/generate_sample_data.py --rows 5000 --seed 7`

Run all tests (no real dataset needed): `pytest -q`
- `tests/test_features.py` – cleaning and engineered features on a 40-row fixture
- `tests/test_sample_data.py` – generator schema, reproducibility, realistic ranges
- `tests/test_pipeline.py` – end-to-end train, save, reload, score, profit curve
- `tests/test_profit.py` – profit math
