import os
os.environ.setdefault("OMP_NUM_THREADS","1")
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
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, RBF, RationalQuadratic
from sklearn.linear_model import Lasso, BayesianRidge, ElasticNet
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.svm import SVR
from sklearn.kernel_ridge import KernelRidge
from scipy.stats import rankdata
from scipy.special import expit
from scipy.linalg import orth
import sys, subprocess, traceback
from datetime import datetime

quick = "--quick" in sys.argv
out = ROOT/"results"/datetime.now().strftime("extended_%Y%m%d_%H%M%S")
out.mkdir(parents=True)
status = []
def attempt(task, fn):
    print(task, flush=True)
    try:
        result = fn()
        status.append((task, "OK"))
        return result
    except Exception as e:
        status.append((task, type(e).__name__ + ": " + str(e)[:160]))
        print("FAILED", task, type(e).__name__, flush=True)
        with (out/"errors.log").open("a",encoding="utf8") as f:
            traceback.print_exc(file=f)
    finally:
        pd.DataFrame(status,columns=["task","status"]).to_csv(out/"status.csv",index=False,encoding="utf-8-sig")

def kernel(x, nominal=False, scale=1):
    dist=np.abs(x[:,None]-x)
    k=(dist==0).astype(float) if nominal else np.exp(-.5*(dist/(scale*np.median(dist[dist>0])))**2)
    k=k-k.mean(0)-k.mean(1)[:,None]+k.mean()
    return k/np.linalg.norm(k)

def rdc(x, y, nominal, rng):
    def proj(a):
        z=np.column_stack((a,np.ones(len(a))))
        h=np.sin(z@rng.normal(size=(z.shape[1],5)))
        return orth(h-h.mean(0))
    u=pd.get_dummies(x,dtype=float).values if nominal else rankdata(x)/len(x)
    return np.median([np.linalg.svd(proj(u).T@proj(rankdata(y)/len(y)),compute_uv=False)[0] for i in range(20)])

def xi(x,y,rng):
    r=rankdata(y,method="max")
    l=rankdata(-y,method="max")
    return np.mean([1-len(y)*np.abs(np.diff(r[np.lexsort((rng.random(len(x)),x))])).sum()/
                    (2*np.sum(l*(len(y)-l))) for i in range(50)])

def marginal():
    rng=np.random.default_rng(123)
    a=np.stack([kernel(d[c].values,c in cat).ravel() for c in FEATURES])
    b=kernel(y)
    obs=a@b.ravel()
    cnt=np.zeros(len(obs))
    n=99 if quick else 4999
    for _ in range(n):
        idx=rng.permutation(len(y))
        cnt+=a@b[np.ix_(idx,idx)].ravel()>=obs-1e-12
    p=(cnt+1)/(n+1)
    frame=pd.DataFrame({"nHSIC":obs,"p":p,"q_BH":false_discovery_control(p)},index=FEATURES)
    for s in [.5,2]:
        frame[f"scale_{s}"]=[(kernel(d[c].values,c in cat,s)*kernel(y,scale=s)).sum() for c in FEATURES]
    frame["Xi"]=[xi(d[c].values,y,rng) if c not in cat else np.nan for c in FEATURES]
    frame["RDC5"]=[rdc(d[c].values,y,c in cat,rng) for c in FEATURES]
    boot=[]
    for _ in range(50 if quick else 1000):
        idx=rng.integers(len(y),size=len(y))
        by=kernel(y[idx])
        boot.append([(kernel(d[c].values[idx],c in cat)*by).sum()
                     if np.ptp(d[c].values[idx]) else np.nan for c in FEATURES])
    bs=pd.DataFrame(boot,columns=FEATURES)
    frame["boot_low"]=bs.quantile(.025)
    frame["boot_high"]=bs.quantile(.975)
    frame["boot_top5"]=(bs.rank(axis=1,ascending=False)<=5).mean()
    return frame.sort_values("nHSIC",ascending=False)

pairs=[("Glu","DM"),("blood_drug_Z","immuno_type"),("DM","眼底"),("眼底","DM"),
       ("age","眼底"),("cataract_type","眼底")]
def conditional():
    rows=[]
    for c,z in pairs:
        for k in (3,5):
            total=0
            for _,idx in d.groupby(z).groups.items():
                if len(idx)<=k+1: break
                total+=len(idx)*mutual_info_regression(d.loc[idx,[c]],y[idx],
                         discrete_features=c in cat,n_neighbors=k,random_state=42)[0]
            else:
                rows.append((c,z,k,total/len(y)))
    return pd.DataFrame(rows,columns=["X","given","k","CMI_nats"])

def curves():
    rows=[]
    for c in FEATURES:
        x=d[[c]]
        grid=np.unique(x)
        test=pd.DataFrame({c:grid})
        e=ExplainableBoostingRegressor(interactions=0,feature_types=[types[FEATURES.index(c)]],
                 max_bins=8,outer_bags=3,max_rounds=100,min_samples_leaf=8,n_jobs=1,random_state=42).fit(x,y)
        for v,p in zip(grid,e.predict(test)):
            rows.append((c,v,"EBM",p,None))
        if c in cat: continue
        sc=StandardScaler().fit(x)
        for name,k in [("RBF",RBF()),("Matern15",Matern(nu=1.5)),("Matern25",Matern(nu=2.5)),("RQ",RationalQuadratic())]:
            gp=GaussianProcessRegressor(kernel=k,alpha=1,optimizer=None,normalize_y=True).fit(sc.transform(x),y)
            mu,std=gp.predict(sc.transform(test),return_std=True)
            rows.extend((c,v,name,p,s) for v,p,s in zip(grid,mu,std))
    return pd.DataFrame(rows,columns=["feature","value","model","fit","latent_sd"])

def estimator(name,seed):
    if name in ("EBM","GA2M"):
        return ExplainableBoostingRegressor(feature_types=types,interactions=0 if name=="EBM" else
                [(1,20),(6,20),(6,16)],max_bins=8,max_interaction_bins=6,outer_bags=3,
                max_rounds=100,min_samples_leaf=8,n_jobs=1,random_state=seed)
    if name=="CatBoost":
        from catboost import CatBoostRegressor
        return CatBoostRegressor(depth=3,iterations=80,verbose=False,allow_writing_files=False,thread_count=2,random_seed=seed)
    if name=="LightGBM":
        from lightgbm import LGBMRegressor
        return LGBMRegressor(num_leaves=5,n_estimators=60,min_child_samples=10,n_jobs=1,verbosity=-1,random_state=seed)
    if name=="XGBoost":
        from xgboost import XGBRegressor
        return XGBRegressor(n_estimators=80,max_depth=2,learning_rate=.05,n_jobs=1,random_state=seed)
    if name=="GAM":
        from pygam import LinearGAM
        return LinearGAM(n_splines=5,lam=50)
    if name=="BART":
        from bartpy.sklearnmodel import SklearnModel
        return SklearnModel(n_trees=30,n_chains=1,n_jobs=1)
    if name=="TabPFN":
        os.environ["TABPFN_DISABLE_TELEMETRY"]="1"
        from tabpfn import TabPFNRegressor
        return TabPFNRegressor(model_path=os.environ["QYXM_WEIGHTS"],n_estimators=2,random_state=seed)
    if name in ("NAM","MLP","TinyFT","AdditiveKAN","KAN","TabTransformer"):
        from deep_models import Neural
        return Neural(name,seed)
    if name=="TabNet":
        from pytorch_tabnet.tab_model import TabNetRegressor
        return TabNetRegressor(seed=seed,verbose=0,n_steps=2)
    kw=dict(random_state=seed,n_estimators=120,min_samples_leaf=5)
    return {"Ridge":Ridge(alpha=10),"Lasso":Lasso(alpha=.05),
        "ElasticNet":ElasticNet(alpha=.05),"BayesianRidge":BayesianRidge(),
        "RF":RandomForestRegressor(**kw),"ExtraTrees":ExtraTreesRegressor(**kw),
        "GB":GradientBoostingRegressor(**kw,max_depth=2,learning_rate=.04),
        "SVR":SVR(C=.3),"KRR":KernelRidge(kernel="rbf",alpha=1,gamma=.02),
        "GPR":GaussianProcessRegressor(kernel=Matern(length_scale=5,nu=1.5),alpha=1,normalize_y=True,optimizer=None)}[name]

def design(x):
    return pd.get_dummies(x,columns=[c for c in x if c in cat],dtype=float)

def fit_predict(name,seed,train,test,t):
    m=estimator(name,seed)
    if name in ("EBM","GA2M"):
        return m.fit(train,t).predict(test)
    if name=="TabTransformer":
        nums=[c for c in train if c not in cat]
        sc=StandardScaler().fit(train[nums])
        a,b=sc.transform(train[nums]),sc.transform(test[nums])
        sizes=[]
        for c in [c for c in train if c in cat]:
            mapping={k:i+1 for i,k in enumerate(train[c].unique())}
            sizes.append(len(mapping)+1)
            a=np.column_stack((a,train[c].map(mapping)))
            b=np.column_stack((b,test[c].map(mapping).fillna(0)))
        m.spec=(len(nums),sizes)
        return m.fit(a,t).predict(b)
    a=design(train)
    b=design(test).reindex(columns=a.columns,fill_value=0)
    sc=StandardScaler()
    a=pd.DataFrame(sc.fit_transform(a))
    b=pd.DataFrame(sc.transform(b))
    if name=="TabNet":
        m.fit(a.values.astype("float32"),t[:,None].astype("float32"),batch_size=32,virtual_batch_size=16,max_epochs=40)
        return m.predict(b.values.astype("float32")).ravel()
    if name in ("MLP","NAM","TinyFT","AdditiveKAN","KAN","BART","GAM","TabPFN"):
        a,b=a.values,b.values
    return m.fit(a,t).predict(b)

def evaluate(name):
    rows=[]
    for seed in range(42,43 if quick else 47):
        rng=np.random.default_rng(seed)
        pred=np.zeros_like(y,dtype=float)
        null=pred.copy()
        shuffled=rng.permutation(y)
        gains=np.zeros(len(FEATURES))
        for tr,te in GroupKFold(5,shuffle=True,random_state=seed).split(d,y,groups):
            a=d.iloc[te]
            copies=[a]
            for c in FEATURES:
                for _ in range(1 if quick else 5):
                    copies.append(a.assign(**{c:rng.permutation(a[c])}))
            vals=fit_predict(name,seed,d.iloc[tr],pd.concat(copies,ignore_index=True),y[tr])
            pred[te]=vals[:len(te)]
            q=vals[len(te):].reshape(len(FEATURES),-1,len(te))
            gains+=(np.abs(q-y[te]).mean(1)-np.abs(pred[te]-y[te])).sum(1)/len(y)
            null[te]=fit_predict(name,seed,d.iloc[tr],a,shuffled[tr])
        rows.append([name,seed,mean_absolute_error(y,pred),r2_score(y,pred),
                     r2_score(shuffled,null),*gains])
    return rows

def cat_explain():
    from catboost import Pool
    columns=design(d)
    pool=Pool(columns,y)
    model=estimator("CatBoost",42).fit(pool)
    shap=model.get_feature_importance(pool,type="ShapValues")[:,:-1]
    interactions=model.get_feature_importance(pool,type="ShapInteractionValues")[:,:-1,:-1]
    idx=[np.array([i for i,k in enumerate(columns) if k==c or k.startswith(c+"_")]) for c in FEATURES]
    values=[np.abs(shap[:,ix].sum(1)).mean() for ix in idx]
    matrix=[[np.abs(interactions[:,ix][:,:,jx].sum((1,2))).mean() for jx in idx] for ix in idx]
    frame=pd.DataFrame(matrix,index=FEATURES,columns=FEATURES)
    np.fill_diagonal(frame.values,np.nan)
    frame.insert(0,"mean_abs_SHAP",values)
    return frame

def additive_plots():
    model=estimator("GA2M",42).fit(d,y)
    rows=[]
    for c in FEATURES:
        def at(a,v):
            return model.predict(a.assign(**{c:v}))
        grid=np.unique(d[c]) if c in cat else np.unique(np.quantile(d[c],np.linspace(0,1,9)))
        for v in grid:
            rows.append((c,"PDP",v,len(y),at(d,v).mean()))
        if c in cat: continue
        bins=np.searchsorted(grid[1:-1],d[c],side="left")
        result=[]
        cum=0
        for j,(low,high) in enumerate(zip(grid,grid[1:])):
            part=d.loc[bins==j]
            if part.empty: continue
            cum+=(at(part,high)-at(part,low)).mean()
            result.append((high,len(part),cum))
        center=np.average([v for h,n,v in result],weights=[n for h,n,v in result])
        rows.extend((c,"ALE",h,n,v-center) for h,n,v in result)
    return pd.DataFrame(rows,columns=["feature","method","grid","n","value"])

def interaction():
    model=estimator("GA2M",42).fit(d,y)
    effects=model.eval_terms(d)
    rows=[]
    for j,term in enumerate(model.term_features_):
        if len(term)==2:
            i,k=term
            frame=pd.DataFrame(dict(x=d.iloc[:,i],z=d.iloc[:,k],value=effects[:,j]))
            rows.extend((FEATURES[i],FEATURES[k],u,v,len(a),a.value.mean())
                        for (u,v),a in frame.groupby(["x","z"]))
    return pd.DataFrame(rows,columns=["X","Z","x","z","n","interaction"])

def lofo():
    rows=[]
    for seed in range(42,43 if quick else 47):
        def error(x):
            p=np.zeros(len(y))
            for tr,te in GroupKFold(5,shuffle=True,random_state=seed).split(d,y,groups):
                p[te]=fit_predict("GB",seed,x.iloc[tr],x.iloc[te],y[tr])
            return mean_absolute_error(y,p)
        base=error(d)
        rows.append([error(d.drop(columns=c))-base for c in FEATURES])
    return pd.DataFrame(rows,columns=FEATURES).T

def mic():
    from minepy import MINE
    rows=[]
    for c in FEATURES:
        if c in cat: continue
        mine=MINE(est="mic_e")
        mine.compute_score(d[c].values.astype(float),y)
        rows.append((c,mine.mic()))
    return pd.DataFrame(rows,columns=["variable","MIC_e"])

def kci():
    from causallearn.utils.KCI.KCI import KCI_CInd
    rows=[]
    np.random.seed(42)
    for c,z in pairs:
        p,stat=KCI_CInd().compute_pvalue(d[[c]].values.astype(float),y[:,None],d[[z]].values.astype(float))
        rows.append((c,z,stat,p))
    return pd.DataFrame(rows,columns=["variable","given","KCI","raw_p"])

def main():
    tables={}
    if "--extended-only" not in sys.argv:
        attempt("Original analyses",lambda:subprocess.run([sys.executable,str(ROOT/"association.py")],check=True))
    for key,fn in [("HSIC_Xi_RDC",marginal),("CMI",conditional),("Single_curves",curves),
                   ("GA2M_PDP_ALE",additive_plots),("GA2M_pairs",interaction),("Cat_SHAP",cat_explain),
                   ("GB_LOFO",lofo),("KCI",kci),("MIC",mic)]:
        frame=attempt(key,fn)
        if frame is not None:
            tables[key]=frame
            frame.to_csv(out/(key+".csv"),encoding="utf-8-sig")
    names="EBM GA2M Ridge Lasso ElasticNet BayesianRidge RF ExtraTrees GB SVR KRR GPR CatBoost XGBoost LightGBM GAM MLP NAM AdditiveKAN KAN TinyFT TabTransformer TabNet BART TabPFN".split()
    rows=[]
    for name in names:
        if name=="TabPFN" and not Path(os.getenv("QYXM_WEIGHTS","")).is_file():
            status.append((name,"SKIP: set QYXM_WEIGHTS to a trusted local checkpoint"))
            continue
        result=attempt(name,lambda:evaluate(name))
        if result:
            rows.extend(result)
            runs=pd.DataFrame(rows,columns=["model","seed","MAE","R2","null_R2",*FEATURES])
            runs.to_csv(out/"checkpoint.csv",index=False)
    if rows:
        means=runs.drop(columns="seed").groupby("model").mean()
        tables["Reliability"]=means.iloc[:,:3]
        imp=means[FEATURES].T
        tables["Delta_MAE"]=imp
        tables["Rank"]=imp.rank(ascending=False)
        tables["Runs"]=runs
    tables["Status"]=pd.DataFrame(status,columns=["task","status"])
    tables["Status"].to_csv(out/"status.csv",index=False)
    with pd.ExcelWriter(out/"extended.xlsx",engine="openpyxl") as w:
        for key,frame in tables.items():
            frame.to_excel(w,sheet_name=key)
    print(tables["Status"].to_string(index=False),out,sep="\n")

if __name__=="__main__":
    main()
