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
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.svm import SVR
from sklearn.linear_model import ElasticNet
from sklearn.kernel_ridge import KernelRidge

# Same fold, same raw-variable permutations across estimators.
def estimators(seed):
    trees = dict(n_estimators=150, min_samples_leaf=5, random_state=seed)
    def scaled(m):
        return make_pipeline(StandardScaler(),m)
    return {
        "EBM": ExplainableBoostingRegressor(feature_types=types, interactions=0,
            max_bins=8,min_samples_leaf=8,outer_bags=3,max_rounds=100,n_jobs=1,random_state=seed),
        "RF": RandomForestRegressor(**trees),
        "ExtraTrees": ExtraTreesRegressor(**trees),
        "GB": GradientBoostingRegressor(n_estimators=60,max_depth=2,min_samples_leaf=5,random_state=seed),
        "Ridge": scaled(Ridge(alpha=10)),
        "ElasticNet": scaled(ElasticNet(alpha=.05,l1_ratio=.5,max_iter=10000)),
        "SVR": scaled(SVR(C=.3,epsilon=.1,kernel="rbf")),
        "KernelRidge": scaled(KernelRidge(kernel="rbf",alpha=1,gamma=.02))
    }

def encode(frame):
    return pd.get_dummies(frame,columns=[c for c in FEATURES if c in cat],dtype=float)

scores,importance=[],[]
for seed in range(42,47):
    rng=np.random.default_rng(seed)
    models=estimators(seed)
    preds={k:np.zeros(len(y)) for k in [*models,"Median"]}
    gains={k:np.zeros(len(FEATURES)) for k in models}
    for tr,te in GroupKFold(5,shuffle=True,random_state=seed).split(d,y,groups):
        preds["Median"][te]=np.median(y[tr])
        a=d.iloc[te].to_numpy()
        batch=np.tile(a,(len(FEATURES),10,1,1))
        for j in range(len(FEATURES)):
            for r in range(10):
                batch[j,r,:,j]=rng.permutation(a[:,j])
        test=pd.DataFrame(np.vstack([a,batch.reshape(-1,len(FEATURES))]),columns=FEATURES).astype(d.dtypes)
        train=encode(d.iloc[tr])
        dummy=encode(test).reindex(columns=train.columns,fill_value=0)
        for name,m in models.items():
            m.fit(d.iloc[tr] if name=="EBM" else train,y[tr])
            vals=m.predict(test if name=="EBM" else dummy)
            p=vals[:len(te)]
            preds[name][te]=p
            q=vals[len(te):].reshape(len(FEATURES),10,len(te))
            gains[name]+=(np.abs(q-y[te]).mean(1)-np.abs(p-y[te])).sum(1)/len(y)
    for name,p in preds.items():
        scores.append([seed,name,mean_absolute_error(y,p),r2_score(y,p)])
    for name,v in gains.items():
        importance.append([seed,name,*v])
    print("Completed",seed,flush=True)

runs=pd.DataFrame(importance,columns=["seed","model",*FEATURES]).set_index(["seed","model"])
table=runs.groupby(level="model").mean().T
rank=table.rank(ascending=False)
consensus=pd.DataFrame({"mean_rank":rank.mean(axis=1),"positive_models":(table>0).sum(axis=1),
                        "top5_models":(rank<=5).sum(axis=1),"mean_delta_MAE":table.mean(axis=1)}).sort_values("mean_rank")
cv=pd.DataFrame(scores,columns=["seed","model","MAE","R2"])
summary=cv.groupby("model")[["MAE","R2"]].mean().sort_values("MAE")
print(summary.round(5),consensus.round(5),sep="\n")
out=ROOT/"results/multi_compare.xlsx"
out.parent.mkdir(exist_ok=True)
with pd.ExcelWriter(out,engine="openpyxl") as writer:
    for key,tab in {"Consensus":consensus,"Delta_MAE":table,"Rank":rank,"CV":summary,
                    "Importance_runs":runs,"CV_runs":cv,
                    "Notes":pd.DataFrame({"Read":[note,"5 x 5 grouped CV; 10 test shuffles per variable.",
                    "Rank 1 = largest MAE increase. Negative values do not mean negative correlation.",
                    "Descriptive only. Models and folds are not independent. See association.py for dCor/MI."]})}.items():
        tab.to_excel(writer,sheet_name=key)
print(out)
