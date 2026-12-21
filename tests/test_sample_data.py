from generate_sample_data import generate

EXPECTED = [
    "customerID",
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
    "Churn",
]


def test_schema_matches_ibm_telco():
    assert list(generate(50).columns) == EXPECTED


def test_reproducible_with_seed():
    assert generate(100, seed=3).equals(generate(100, seed=3))


def test_realistic_ranges():
    df = generate(2000)
    assert df.tenure.between(0, 72).all()
    assert df.MonthlyCharges.between(18.25, 118.75).all()
    assert 0.15 < (df.Churn == "Yes").mean() < 0.45
    mtm = df[df.Contract == "Month-to-month"].Churn.eq("Yes").mean()
    two = df[df.Contract == "Two year"].Churn.eq("Yes").mean()
    assert mtm > two  # signal the model should learn
