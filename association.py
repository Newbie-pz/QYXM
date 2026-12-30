import os
os.environ.setdefault("LOKY_MAX_CPU_COUNT","1")
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score

ROOT = Path(__file__).resolve().parent
FEATURES = """gender age BMI smoking drinking HTN DM dialysis_type dialysis_month
immuno_type steroid_impact_day blood_drug_Z Cr eGFR BUN Hb Glu 移植至手术时间月
cataract_type pre_IOP 眼底""".split()
df = pd.read_excel(ROOT / "data/clinical.xlsx", sheet_name="blood_drug_Z",
                   dtype={"patient_id": str})
df.columns = [str(c).strip().split("（")[0] for c in df.columns]
if not df.columns.is_unique:
    raise ValueError("Duplicate column names")
d = df[FEATURES + ["改善ΔBCVA"]].apply(pd.to_numeric, errors="raise")
if not np.isfinite(d.values).all():
    raise ValueError("Missing/nonfinite values. Review before analysis")
if "patient_id" in df:
    ids = df.patient_id.str.strip()
    if ids.fillna("").eq("").any():
        raise ValueError("Missing patient_id")
    groups = ids.to_numpy()
    note = "Grouped by patient_id"
else:
    groups = np.arange(len(df))
    note = "WARNING: no patient_id, assuming independent rows"
print(note, len(df), "rows", len(set(groups)), "groups")
y = d.pop("改善ΔBCVA").to_numpy()
from interpret.glassbox import ExplainableBoostingRegressor, ExplainableBoostingClassifier
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, brier_score_loss
from sklearn.feature_selection import mutual_info_regression
from scipy.stats import false_discovery_control
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits

limit = threadpool_limits(1)
cat = set("gender smoking drinking HTN DM dialysis_type immuno_type cataract_type 眼底".split())
if len(set(groups)) != len(y):
    raise ValueError("Repeated patients: supply one prespecified eye per patient for independent permutations")
if d.nunique().min()<2:
    raise ValueError("Constant feature")
types = ["nominal" if c in cat else "continuous" for c in FEATURES]
def distance(x, nominal=False):
    a = cdist(x[:,None],x[:,None], "hamming" if nominal else "euclidean")
    a = a-a.mean(0)-a.mean(1)[:,None]+a.mean()
    return a/np.linalg.norm(a)

rng = np.random.default_rng(42)
A = np.stack([distance(d[c].to_numpy(),c in cat).ravel() for c in FEATURES])
B = distance(y)
def dc(b):
    return np.sqrt(np.maximum(A@b.ravel(),0))
observed = dc(B)
counts = np.zeros(len(d.columns))
for i in range(4999):
    perm = rng.permutation(len(y))
    counts += dc(B[np.ix_(perm,perm)]) >= observed-1e-12
p = (counts+1)/5000
single = pd.DataFrame(dict(dCor=observed,p_perm=p,q_BH=false_discovery_control(p)),index=FEATURES)
for k in [3,5,7]:
    single[f"MI_k{k}"] = np.mean([mutual_info_regression(d,y,discrete_features=[c in cat for c in FEATURES],
                                        n_neighbors=k,random_state=i) for i in range(5)],axis=0)
desc=[]
for c in FEATURES:
    bins=d[c] if c in cat or d[c].nunique()<=6 else pd.qcut(d[c],4,duplicates="drop")
    for key,v in pd.Series(y).groupby(bins,observed=True):
        desc.append((c,str(key),len(v),v.mean(),v.median()))
print(single.sort_values("q_BH").round(4).head(8),flush=True)
out=ROOT/"results"
out.mkdir(exist_ok=True)
single.to_csv(out/"single.csv",encoding="utf-8-sig")
import statsmodels.api as sm
def ols(data):
    cols = [c for c in data if c in cat]
    a = sm.add_constant(pd.get_dummies(data,columns=cols,drop_first=True,dtype=float))
    if np.linalg.matrix_rank(a)<a.shape[1]:
        raise ValueError("Collinear linear design; check dummy levels")
    fit=sm.OLS(y,a).fit(cov_type="HC3",use_t=True)
    ci=fit.conf_int()
    return pd.DataFrame(dict(beta=fit.params,lo=ci[0],hi=ci[1],p=fit.pvalues)).iloc[1:]
joint=ols(d)
joint["q_terms"]=false_discovery_control(joint.p)
unadj=pd.concat([ols(d[[c]]) for c in FEATURES])
print(joint.round(4))
def ebm(binary,seed):
    cls=ExplainableBoostingClassifier if binary else ExplainableBoostingRegressor
    return cls(feature_types=types,interactions=0,max_bins=8,min_samples_leaf=8,
               outer_bags=3,max_rounds=100,random_state=seed,n_jobs=1)
scores=[]
contributions=[]
for seed in range(42,47):
    for binary in [False, True]:
        target=(y>.5).astype(int) if binary else y
        models = ({"Logistic":make_pipeline(StandardScaler(),LogisticRegression()),
                   "RF_class":RandomForestClassifier(n_estimators=150,min_samples_leaf=5,random_state=seed),
                   "EBM_class":ebm(True,seed)} if binary else
                  {"Ridge":make_pipeline(StandardScaler(),Ridge(alpha=10)),
                   "RF":RandomForestRegressor(n_estimators=150,min_samples_leaf=5,random_state=seed),
                   "GB":GradientBoostingRegressor(n_estimators=60,max_depth=2,min_samples_leaf=5,random_state=seed),
                   "EBM":ebm(False,seed)})
        preds={m:np.zeros(len(y)) for m in [*models,"prior" if binary else "median"]}
        design=pd.get_dummies(d,columns=[c for c in FEATURES if c in cat],dtype=float)
        for tr,te in GroupKFold(5,shuffle=True,random_state=seed).split(d,y,groups):
            preds["prior" if binary else "median"][te]=target[tr].mean() if binary else np.median(y[tr])
            for name,model in models.items():
                x=d if name.startswith("EBM") else design
                model.fit(x.iloc[tr],target[tr])
                preds[name][te]=model.predict_proba(x.iloc[te])[:,1] if binary else model.predict(x.iloc[te])
                if name.startswith("EBM"):
                    val=model.eval_terms(x.iloc[te])
                    contributions.append([name,seed,*np.abs(val).sum(0)/len(y)])
        for name,v in preds.items():
            scores.append(dict(model=name,seed=seed,**(dict(AUC=roc_auc_score(target,v),Brier=brier_score_loss(target,v))
                if binary else dict(MAE=mean_absolute_error(y,v),R2=r2_score(y,v)))))
    print("Completed",seed,flush=True)
cv=pd.DataFrame(scores)
summary=cv.drop(columns="seed").groupby("model").mean()
terms=pd.DataFrame(contributions,columns=["model","seed",*FEATURES]).groupby(["model","seed"]).sum()
rank=terms.groupby(level=0).mean().T
rank["EBM_run_sd"]=terms.loc["EBM"].std()
rank=rank.sort_values("EBM",ascending=False)
print(summary,rank,sep="\n")
shape=[]
m=ebm(False,42).fit(d,y)
effects=m.eval_terms(d)
for i,c in enumerate(FEATURES):
    for key,v in pd.Series(effects[:,i]).groupby(d[c]):
        shape.append([c,key,len(v),v.mean()])
with pd.ExcelWriter(out/"association.xlsx",engine="openpyxl") as w:
    for sheet,tab in {"OLS_joint":joint,"OLS_one":unadj,"Single":single.sort_values("q_BH"),"EBM_importance":rank,
      "EBM_curve":pd.DataFrame(shape,columns=["variable","value","n","contribution"]),
      "Groups":pd.DataFrame(desc,columns=["variable","group","n","mean","median"]),
      "CV":summary,"CV_runs":cv,"EBM_runs":terms,
      "Notes":pd.DataFrame({"Notes":[note,"EBM: logMAR; EBM_class: log odds. Curve: in-sample.",
      "dCor permutation BH across 21 tests only. MI exploratory. No causal claims.",
      "Verify fundus timing and original drug concentrations."]})}.items():
        tab.to_excel(w,sheet_name=sheet)
print(out/"association.xlsx")
