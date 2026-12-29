"""重複實驗先在受試者內平均。推論預設採非參數，完整配對才檢定。"""
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats

from experiment_comparison import METRICS
from analysis_data import source_check

MIN_N=6


def holm(rows):
    ordered=sorted([r for r in rows if np.isfinite(r.get("p",np.nan))],key=lambda r:r["p"])
    prev=0.
    for i,r in enumerate(ordered):
        prev=min(1.,max(prev,r["p"]*(len(ordered)-i)))
        r["p_holm"]=prev


def evaluate(g,axis="method",parametric=False):
    source_check(g.source)
    for key in ("mode","exercise_type","intensity","control","condition"):
        if axis!=key and key in g and g[key].nunique()>1:
            raise ValueError("請先依運動及負荷分層")
    desc,tests,cor=[],[],[]
    for metric in METRICS:
        for group,x in g.groupby(axis):
            v=x.groupby("participant_id")[metric].mean().dropna()
            n=len(v)
            if not n:
                continue
            ci=stats.t.ppf(.975,n-1)*v.std()/np.sqrt(n) if n>=MIN_N else np.nan
            desc.append(dict(metric=metric,group=group,samples=x[metric].count(),participants=n,
                mean=v.mean(),median=v.median(),sd=v.std(),iqr=v.quantile(.75)-v.quantile(.25),
                ci_low=v.mean()-ci,ci_high=v.mean()+ci))
        if axis=="participant_id" or g[axis].nunique()<2 or metric==axis:
            continue
        mat=g.pivot_table(index="participant_id",columns=axis,values=metric,aggfunc="mean")
        n,k=mat.shape
        if n<MIN_N or n!=g.participant_id.nunique() or k!=g[axis].nunique() or mat.isna().any().any():
            tests.append(dict(metric=metric,test="Insufficient complete pairs",participants=n))
            continue
        z=mat.to_numpy()
        if k>=3 and np.any(np.ptp(z,axis=1)>0):
            if parametric:
                # 單因子重複量數，僅在使用者確認常態及球形假設時啟用。
                ss=n*np.sum((z.mean(0)-z.mean())**2)
                err=np.sum((z-z.mean(1)[:,None]-z.mean(0)+z.mean())**2)
                if err>1e-10:
                    f=ss*(n-1)/err
                    tests.append(dict(metric=metric,test="RM ANOVA",statistic=f,participants=n,
                        p=stats.f.sf(f,k-1,(n-1)*(k-1)),effect=ss/(ss+err),effect_type="partial eta squared"))
            else:
                stat,p=stats.friedmanchisquare(*z.T)
                tests.append(dict(metric=metric,test="Friedman",statistic=stat,p=p,participants=n,
                                  effect=stat/(n*(k-1)),effect_type="Kendall W"))
        for a,b in combinations(mat.columns,2):
            d=(mat[a]-mat[b]).to_numpy()
            if np.std(d)<1e-10 or np.count_nonzero(d)<MIN_N:
                tests.append(dict(metric=metric,test="Insufficient variation",pair=f"{a} vs {b}",participants=n))
                continue
            if parametric:
                stat,p=stats.ttest_rel(mat[a],mat[b])
                effect=d.mean()/d.std(ddof=1)
            else:
                d=d[d!=0]
                stat,p=stats.wilcoxon(d)
                ranks=stats.rankdata(abs(d))
                effect=np.sum(ranks*np.sign(d))/ranks.sum()
            tests.append(dict(metric=metric,test="Paired t" if parametric else "Wilcoxon",
                              pair=f"{a} vs {b}",participants=len(d),statistic=stat,p=p,effect=effect,
                              effect_type="Cohen dz" if parametric else "rank biserial"))
    for metric in METRICS:
        if metric=="retention_pct":
            continue
        # 只用同時有兩個指標的實驗，避免以不同組的平均值配對。
        v=g.dropna(subset=[metric,"retention_pct"]).groupby("participant_id")[[metric,"retention_pct"]].mean()
        for name,fn in [("Pearson",stats.pearsonr),("Spearman",stats.spearmanr)]:
            r=dict(metric=metric,target="retention_pct",test=name,participants=len(v))
            if len(v)>=MIN_N and v.std().min()>1e-10:
                r["effect"],r["p"]=fn(*v.to_numpy().T)
            else:
                r["warning"]="Insufficient participants or variation"
            cor.append(r)
    holm(tests)
    holm(cor)
    return desc,tests,cor
