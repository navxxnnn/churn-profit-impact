import numpy as np
import pandas as pd

def campaign_profit(p, value, k=.10, save_rate=.30, cost=20.):
    p, value = np.asarray(p), np.asarray(value)
    if len(p) != len(value) or len(p) == 0: raise ValueError('equal non-empty arrays required')
    n=max(1,int(len(p)*k)); idx=np.argsort(-p)[:n]
    gross=float((p[idx]*save_rate*value[idx]).sum()); spend=float(cost*n)
    return {'targeted':n,'gross_saved':gross,'campaign_cost':spend,'net_profit':gross-spend}

def sweep(p,value,ks=np.arange(.02,.51,.02),**kw):
    return pd.DataFrame([{'k':float(k),**campaign_profit(p,value,float(k),**kw)} for k in ks])
