"""Run in PyCharm. Input data/clinical.xlsx, output results/ml_all.xlsx."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, GradientBoostingRegressor
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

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
# Keep dummy columns belonging to one variable together during permutation.
blocks = [pd.get_dummies(d[[c]], columns=[c], dtype=float).to_numpy()
          if c in ("dialysis_type", "cataract_type") else d[[c]].to_numpy()
          for c in FEATURES]
X = np.column_stack(blocks)
cuts = np.cumsum([0]+[a.shape[1] for a in blocks])
scores, effects = [], []
for seed in range(42,47):
    rng = np.random.default_rng(seed)
    models = {
        "Mean": DummyRegressor(strategy="mean"),
        "Median": DummyRegressor(strategy="median"),
        "RF": RandomForestRegressor(n_estimators=150, min_samples_leaf=5, random_state=seed),
        "ExtraTrees": ExtraTreesRegressor(n_estimators=150, min_samples_leaf=5, random_state=seed),
        "GB": GradientBoostingRegressor(n_estimators=60, max_depth=2, learning_rate=.05,
                                        min_samples_leaf=5, random_state=seed)}
    oof = {k: np.zeros(len(y)) for k in models}
    for train, test in GroupKFold(5, shuffle=True, random_state=seed).split(X,y,groups):
        a = X[test]
        shuffled = np.tile(a, (len(FEATURES), 10, 1, 1))
        for j in range(len(FEATURES)):
            sl = slice(cuts[j],cuts[j+1])
            for r in range(10):
                shuffled[j,r,:,sl] = a[rng.permutation(len(a)),sl]
        for name, model in models.items():
            model.fit(X[train],y[train])
            p = model.predict(a)
            oof[name][test] = p
            if name in ("Mean","Median"):
                continue
            q = model.predict(shuffled.reshape(-1,X.shape[1])).reshape(len(FEATURES),10,-1)
            gain = (np.abs(q-y[test]).mean(axis=1)-np.abs(p-y[test])).sum(axis=1)/len(y)
            effects.extend((seed,name,c,v) for c,v in zip(FEATURES,gain))
    for name,p in oof.items():
        scores.append([seed,name,mean_absolute_error(y,p),mean_squared_error(y,p)**.5,
                       r2_score(y,p)])
runs = pd.DataFrame(scores,columns=["seed","model","MAE","RMSE","R2"])
summary = runs.groupby("model").mean().drop(columns="seed").sort_values("MAE")
raw = pd.DataFrame(effects,columns=["seed","model","feature","delta_MAE"])
imp = raw.groupby(["feature","model","seed"]).delta_MAE.sum().unstack("model")
rank = imp.groupby(level=0).mean()
rank["mean_delta_MAE"] = rank.mean(axis=1)
rank["positive_runs_of_15"] = imp.gt(0).sum(axis=1).groupby(level=0).sum()
rank = rank.sort_values("mean_delta_MAE",ascending=False)
print(summary.round(5))
print(rank.round(5).to_string())
out = ROOT / "results/ml_all.xlsx"
out.parent.mkdir(exist_ok=True)
with pd.ExcelWriter(out,engine="openpyxl") as w:
    summary.to_excel(w,sheet_name="CV_mean")
    rank.to_excel(w,sheet_name="Importance")
    runs.to_excel(w,sheet_name="CV_runs",index=False)
    imp.to_excel(w,sheet_name="Importance_runs")
    pd.DataFrame({"note":[note, "Positive delta MAE means shuffling increased test error.",
                              "No sign of association or causal interpretation.",
                              "Precomputed blood_drug_Z requires raw data verification."]}).to_excel(w,sheet_name="Notes",index=False)
print(out)
