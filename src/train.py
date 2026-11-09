from pathlib import Path
import json, joblib, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score
from xgboost import XGBClassifier
from src.data import load_data
from src.profit import sweep
SEED=42
def pipe(X,m):
    num=X.select_dtypes('number').columns; cat=X.select_dtypes('object').columns
    return Pipeline([('prep',ColumnTransformer([('num',StandardScaler(),num),('cat',OneHotEncoder(handle_unknown='ignore'),cat)])),('m',m)])
def main(path=None, out_dir='.'):
    out=Path(out_dir)
    d=load_data(path); X=d.drop(columns='Churn'); y=d.Churn
    Xt,Xtest,yt,ytest=train_test_split(X,y,test_size=.2,stratify=y,random_state=SEED)
    Xtr,Xv,ytr,yv=train_test_split(Xt,yt,test_size=.25,stratify=yt,random_state=SEED)
    candidates={'logistic':LogisticRegression(max_iter=1500,class_weight='balanced',random_state=SEED),'xgboost':XGBClassifier(n_estimators=300,max_depth=4,learning_rate=.05,subsample=.8,colsample_bytree=.8,eval_metric='logloss',random_state=SEED)}
    rows=[]; fitted={}
    for name,m in candidates.items():
        q=pipe(Xtr,m).fit(Xtr,ytr); p=q.predict_proba(Xv)[:,1]; fitted[name]=q
        rows.append({'model':name,'val_roc_auc':roc_auc_score(yv,p),'val_pr_auc':average_precision_score(yv,p)})
    res=pd.DataFrame(rows).sort_values('val_pr_auc',ascending=False); winner=res.iloc[0].model
    model=fitted[winner].fit(pd.concat([Xtr,Xv]),pd.concat([ytr,yv])); p=model.predict_proba(Xtest)[:,1]
    (out/'models').mkdir(parents=True,exist_ok=True); (out/'reports/figures').mkdir(parents=True,exist_ok=True)
    joblib.dump(model,out/'models/churn_model.joblib'); res.to_csv(out/'reports/figures/model_comparison.csv',index=False)
    sweep(p,Xtest.MonthlyCharges.to_numpy()*12).to_csv(out/'reports/figures/profit_curve.csv',index=False)
    meta={'winner':winner,'test_roc_auc':roc_auc_score(ytest,p),'test_pr_auc':average_precision_score(ytest,p)}
    (out/'models/model_metadata.json').write_text(json.dumps(meta,indent=2)); print(res.to_string(index=False)); print(json.dumps(meta,indent=2))
    return meta
if __name__=='__main__': main()
