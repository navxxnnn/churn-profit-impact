import numpy as np
import pandas as pd
ADDONS=['OnlineSecurity','OnlineBackup','DeviceProtection','TechSupport','StreamingTV','StreamingMovies']
def prepare(df):
    df=df.copy(); df['TotalCharges']=pd.to_numeric(df['TotalCharges'],errors='coerce').fillna(0)
    if 'Churn' in df: df['Churn']=(df['Churn']=='Yes').astype(int)
    if 'customerID' in df: df=df.drop(columns='customerID')
    t=df.tenure.replace(0,np.nan)
    df['charges_per_month_of_tenure']=(df.TotalCharges/t).fillna(df.MonthlyCharges)
    df['num_addon_services']=df[[c for c in ADDONS if c in df]].eq('Yes').sum(axis=1)
    df['is_month_to_month']=df.Contract.eq('Month-to-month').astype(int)
    df['has_autopay']=df.PaymentMethod.isin(['Bank transfer (automatic)','Credit card (automatic)']).astype(int)
    return df
