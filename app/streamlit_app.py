import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from pathlib import Path
import streamlit as st, pandas as pd, joblib
from src.features import prepare
st.title('Customer Churn Risk Scorer')
if not Path('models/churn_model.joblib').exists(): st.error('Run: python -m src.train'); st.stop()
m=joblib.load('models/churn_model.joblib')
tenure=st.slider('Tenure',0,72,12); monthly=st.number_input('Monthly charges',18.,120.,70.)
contract=st.selectbox('Contract',['Month-to-month','One year','Two year'])
if st.button('Predict'):
 row={'gender':'Male','SeniorCitizen':0,'Partner':'No','Dependents':'No','tenure':tenure,'PhoneService':'Yes','MultipleLines':'No','InternetService':'DSL','OnlineSecurity':'No','OnlineBackup':'No','DeviceProtection':'No','TechSupport':'No','StreamingTV':'No','StreamingMovies':'No','Contract':contract,'PaperlessBilling':'Yes','PaymentMethod':'Electronic check','MonthlyCharges':monthly,'TotalCharges':monthly*tenure}
 p=float(m.predict_proba(prepare(pd.DataFrame([row])))[0,1]); st.metric('Churn probability',f'{p:.1%}')
