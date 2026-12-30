"""Run beside data/clinical.xlsx. Requires numpy pandas scipy scikit-learn openpyxl."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.linalg import solve
from sklearn.model_selection import RepeatedKFold
from openpyxl.styles import Font, PatternFill, Alignment
from threadpoolctl import threadpool_limits

from openpyxl.formatting.rule import ColorScaleRule

LABELS = ["21–39", "40–49", "50–59", "60–69"]


def analyze(d, repeats=20):
    """Within-stratum kernel alignment. Fixed within-group maps, cross-fit the nuisance regressions."""
    features='gender BMI smoking drinking HTN DM dialysis_type dialysis_month immuno_type steroid_impact_day blood_drug_Z Cr eGFR BUN Hb Glu 移植至手术时间月 cataract_type pre_IOP 眼底'.split()
    names='性别 BMI 吸烟 饮酒 高血压 糖尿病 透析方式 透析时长 药物类型 激素冲击天数 血药浓度Z 血肌酐 eGFR 尿素氮 血红蛋白 血糖 移植至手术时间 白内障类型 术前眼压 眼底'.split()
    cats='gender smoking drinking HTN DM dialysis_type immuno_type cataract_type 眼底'.split()
    y=d['改善ΔBCVA'].to_numpy(float)
    if len(d)<5 or np.unique(y).size<2:
        raise ValueError("每组至少需要5条记录，且ΔBCVA必须有变化")
    if not np.isfinite(d[features].to_numpy(float)).all() or not np.isfinite(y).all():
        raise ValueError("存在缺失或非有限值，请先核对数据")
    # Within-group kernel maps use fixed, outcome-independent scales for X.
    # For each outcome or feature kernel, factors F satisfy FF' = K.
    def feature_map(x,cat=False):
        if cat:
            return np.eye(len(np.unique(x)))[np.unique(x,return_inverse=True)[1]]
        h=np.subtract(*np.percentile(x,[75,25]))
        k=np.exp(-0.5*((x[:,None]-x[None,:])/(h or x.std() or 1))**2)
        v,u=np.linalg.eigh(k)
        return u[:,v>1e-10]*np.sqrt(v[v>1e-10])
    def cka(x,y):
        a=x-x.mean(0)
        b=y-y.mean(0)
        denom=np.linalg.norm(a.T@a)*np.linalg.norm(b.T@b)
        return np.clip(np.linalg.norm(a.T@b)**2/denom,0,1) if denom>1e-14 else np.nan
    target=feature_map(y)
    maps=[feature_map(d[c].to_numpy(float),c in cats) for c in features]
    kernels=[a@a.T for a in maps]
    full=sum(kernels)
    scores=[]
    for a,k in zip(maps,kernels):
        if np.unique(a,axis=0).shape[0]==1:
            scores.append([np.nan,np.nan])
            continue
        z=full-k
        pair=np.column_stack([a,target])
        resid=np.empty_like(pair)
        vals=[]
        for j,(tr,te) in enumerate(RepeatedKFold(n_splits=5,n_repeats=repeats,random_state=42).split(d)):
            K=z[:,tr].copy()
            K-=K[tr].mean(0)
            K-=K.mean(1,keepdims=True)
            center=pair[tr].mean(0)
            w=solve(K[tr]+5*np.eye(len(tr)),pair[tr]-center,assume_a='pos')
            resid[te]=pair[te]-center-K[te]@w
            if j%5==4:
                vals.append(cka(resid[:,:a.shape[1]],resid[:,a.shape[1]:]))
        scores.append([cka(a,target),np.mean(vals)])
    df=pd.DataFrame(scores,columns=['单因素 CKA','多因素残差 CKA'])
    df.insert(0,'因素',names)
    return df.set_index('因素')


def read_data(src):
    d=pd.read_excel(src)
    d.columns=[str(x).split('（')[0].strip().replace('age label','age_label') for x in d]
    if d.columns.duplicated().any():
        raise ValueError('列名重复')
    if 'patient_id' in d:
        if d.patient_id.isna().any() or d.patient_id.duplicated().any():
            raise ValueError('患者编号缺失或重复，需按患者划分后再做分析')
    else:
        print('缺少 patient_id，暂按每行独立处理。')
    label=pd.cut(d.age,[21,40,50,60,70],right=False,labels=False)+1
    if not label.eq(d.age_label).all():
        raise ValueError('请核对年龄范围与 age_label 标签 1–4')
    return d


def run(src,out,repeats=20):
    d=read_data(src)
    groups={}
    for i,title in enumerate(LABELS,1):
        part=d.loc[d.age_label==i]
        key=f'{title}岁 (n={len(part)})'
        print(key,flush=True)
        groups[key]=analyze(part,repeats)
    out.parent.mkdir(exist_ok=True,parents=True)
    with pd.ExcelWriter(out,engine='openpyxl') as writer:
        for sheet,col,note in [
            ('单因素','单因素 CKA','直接比较各因素与 ΔBCVA 的核相似性结构。'),
            ('多因素','多因素残差 CKA',f'用其余19项分别拟合该因素与 ΔBCVA 的核特征，计算折外残差 CKA（5折 × {repeats}次取均值）。')
        ]:
            tab=pd.DataFrame({key:t[col] for key,t in groups.items()})
            tab.to_excel(writer,sheet_name=sheet,startrow=3,na_rep='无法估计')
            ws=writer.sheets[sheet]
            ws.freeze_panes='B5'
            for j,line in enumerate([note,'分数 0–1，越大表示组内关联越强，不表示方向、显著性或因果。组内无变化时无法估计。',
                                    '颜色按列显示，仅在同一年龄组内比较。小样本分数可能偏高。年龄只用于分组。'],1):
                ws.merge_cells(start_row=j,end_row=j,start_column=1,end_column=5)
                ws.cell(j,1,line)
            for c in 'ABCDE':
                ws.column_dimensions[c].width=24
                if c!='A':
                    ws.conditional_formatting.add(f'{c}5:{c}{4+len(tab)}',ColorScaleRule(
                        start_type='min',start_color='FFFFFF',end_type='max',end_color='72D4BD'))
            for row in ws.rows:
                ws.row_dimensions[row[0].row].height=23
                for cell in row:
                    head=cell.row==4
                    cell.font=Font(name='Microsoft YaHei',size=10,bold=head,color='FFFFFF' if head else '173651')
                    cell.alignment=Alignment(vertical='center')
                    if head:
                        cell.fill=PatternFill('solid',fgColor='164562')
                    if cell.row>4 and cell.column>1:
                        cell.number_format='0.0000'
    print(out)


if __name__=='__main__':
    root=Path(__file__).resolve().parent
    with threadpool_limits(limits=1):
        run(root/'data/clinical.xlsx',root/'results/age_groups.xlsx')
