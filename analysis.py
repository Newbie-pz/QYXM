"""Local exploratory BCVA analysis. No network or patient-level exports."""
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.model_selection import GroupKFold, GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, ElasticNet
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parent
BASE = ["pre_BCVA"]
CORE = BASE + ["age", "gender", "DM", "眼底"]
FULL = CORE + ["eGFR", "Hb", "移植至手术时间月"]
TARGET = "改善ΔBCVA"


def load():
    df = pd.read_excel(ROOT / "data" / "clinical.xlsx",
                       sheet_name="blood_drug_Z", dtype={"patient_id": str})
    df.columns = df.columns.str.strip()
    if not df.columns.is_unique:
        raise ValueError("Duplicate columns")
    cols = FULL + [TARGET, "post_BCVA"]
    z = df[cols].apply(pd.to_numeric, errors="raise").replace([np.inf, -np.inf], np.nan)
    missing = z.isna().sum()
    z = z.dropna()
    if not np.allclose(z.pre_BCVA - z.post_BCVA, z[TARGET], atol=1e-5):
        raise ValueError("Check delta BCVA sign, units and precision")
    for c in ["gender", "DM", "眼底"]:
        if set(z[c]) != {0, 1}:
            raise ValueError(f"Check binary field {c}")
    if "patient_id" in df:
        groups = df.loc[z.index, "patient_id"].str.strip()
        if groups.fillna("").eq("").any():
            raise ValueError("Missing patient_id")
        note = "Grouped by patient_id"
    else:
        groups = pd.Series(z.index, index=z.index)
        note = "WARNING: patient_id absent. Assuming independent rows. Provisional only."
    if groups.nunique() < 10:
        raise ValueError("Too few independent groups for this workflow")
    print(note, "Rows:", len(df), "Complete:", len(z), "Groups:", groups.nunique())
    return z[FULL], z[TARGET], groups.to_numpy(), missing, note


def inference(x, y, g):
    a = sm.add_constant(x, has_constant="add")
    if np.linalg.matrix_rank(a) < a.shape[1]:
        raise ValueError("Rank deficient OLS design")
    model = sm.OLS(y, a)
    if len(set(g)) < len(g):
        fit = model.fit(cov_type="cluster", cov_kwds={"groups": g}, use_t=True)
    else:
        fit = model.fit(cov_type="HC3", use_t=True)
    ci = fit.conf_int()
    return pd.DataFrame(dict(beta=fit.params, SE=fit.bse, lower95=ci[0],
                             upper95=ci[1], p=fit.pvalues, covariance=fit.cov_type))


def candidates(inner):
    def tune(model, grid):
        return GridSearchCV(make_pipeline(StandardScaler(), model), grid,
                            cv=inner, scoring="neg_mean_absolute_error", error_score="raise")
    return {
        "OLS": LinearRegression(),
        "Ridge": tune(Ridge(), {"ridge__alpha": [.01, .1, 1, 10, 100]}),
        "ElasticNet": tune(ElasticNet(max_iter=20000),
                           {"elasticnet__alpha": [.001, .01, .1],
                            "elasticnet__l1_ratio": [.2, .8]}),
        "RandomForest": RandomForestRegressor(n_estimators=200, min_samples_leaf=4,
                                              random_state=42),
        "GradientBoosting": GradientBoostingRegressor(n_estimators=80, max_depth=2,
                                                       learning_rate=.05, random_state=42)
    }


def evaluate(x, y, g):
    rows = []
    for seed in range(42, 47):
        pred = {}
        outer = GroupKFold(5, shuffle=True, random_state=seed)
        for tr, te in outer.split(x, y, g):
            inner = list(GroupKFold(3).split(x.iloc[tr], y.iloc[tr], g[tr]))
            models = candidates(inner)
            for name, cols in [("pre_only", BASE), ("clinical", CORE), ("full", FULL)]:
                for alg, model in models.items():
                    if name != "full" and alg != "OLS":
                        continue
                    key = name + "_" + alg
                    pred.setdefault(key, np.zeros(len(y)))
                    model.fit(x[cols].iloc[tr], y.iloc[tr])
                    pred[key][te] = model.predict(x[cols].iloc[te])
        for key, p in pred.items():
            rows.append([seed, key, mean_absolute_error(y, p),
                         mean_squared_error(y, p)**.5, r2_score(y, p)])
    return pd.DataFrame(rows, columns=["seed", "model", "MAE", "RMSE", "R2"])


if __name__ == "__main__":
    X, Y, G, missing, note = load()
    coefs = inference(X, Y, G)
    print(coefs.round(5))
    scores = evaluate(X, Y, G)
    summary = scores.groupby("model")[["MAE", "RMSE", "R2"]].mean().sort_values("MAE")
    print(summary.round(5))
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    with pd.ExcelWriter(out / "analysis.xlsx", engine="openpyxl") as writer:
        coefs.to_excel(writer, sheet_name="OLS")
        summary.to_excel(writer, sheet_name="CV_mean")
        scores.to_excel(writer, sheet_name="CV_runs", index=False)
        missing.rename("missing").to_excel(writer, sheet_name="missing")
        pd.DataFrame({"assumption": [note], "complete_rows": [len(Y)],
                      "groups": [len(set(G))]}).to_excel(writer, sheet_name="audit", index=False)
    print(out / "analysis.xlsx")
