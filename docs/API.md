# API Reference

Base path: `/`

## Endpoints

### `GET /`
Service metadata.

**Response:**
```json
{
  "service": "churn-profit-impact",
  "version": "0.1.0",
  "docs": "/docs"
}
```

### `GET /health`
Health check.

**Response:**
```json
{"status": "ok"}
```

### `POST /predict`
Score a single customer's churn probability.

**Request body:**
```json
{
  "gender": "Male",
  "SeniorCitizen": 0,
  "Partner": "No",
  "Dependents": "No",
  "tenure": 12,
  "PhoneService": "Yes",
  "MultipleLines": "No",
  "InternetService": "DSL",
  "OnlineSecurity": "No",
  "OnlineBackup": "No",
  "DeviceProtection": "No",
  "TechSupport": "No",
  "StreamingTV": "No",
  "StreamingMovies": "No",
  "Contract": "Month-to-month",
  "PaperlessBilling": "Yes",
  "PaymentMethod": "Electronic check",
  "MonthlyCharges": 70.0,
  "TotalCharges": 840.0
}
```

**Response:**
```json
{
  "churn_probability": 0.73,
  "risk_band": "high",
  "recommendation": "Prioritize for immediate retention outreach."
}
```

### `POST /predict-batch`
Score multiple customers.

**Request body:** array of customer objects (same schema as `/predict`).

**Response:** array of `{ "churn_probability": float }`.

---

## Run locally

```bash
# Train the model first
python -m src.train --data data/sample/telco_churn_sample.csv

# Start the API
uvicorn src.api:app --reload

# Open interactive docs
open http://localhost:8000/docs
```

### Docker

```bash
docker-compose up api
# API at http://localhost:8000
# Docs at http://localhost:8000/docs
```
