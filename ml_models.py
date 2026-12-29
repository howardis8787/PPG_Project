"""外部研究資料專用。固定受試者分組，所有預測均取自未見過該人的模型。"""
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.optimize import least_squares
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, brier_score_loss

QUALITY = ['amp','corr','power','cv','delta','valley','fft']
INPUT = ['rest','hr10','hr20','hr30']
ENDS = [60,90,120,150]
METHODS = ['Persistence','Exponential','Ridge','Forest']


def splits(frame):
    n=frame.subject.nunique()
    if n<5:
        raise ValueError('至少需五位有效受試者')
    return GroupKFold(5).split(frame,groups=frame.subject)


def agreement(df):
    rows=[]
    for channel in ('valley','fft'):
        errors=(df[channel]-df.ecg).dropna()
        bias=errors.mean()
        spread=1.96*errors.std()
        rows.append(dict(method=channel,windows=len(df),reference=df.ecg.count(),
                         paired=len(errors),mae=errors.abs().mean(),rmse=np.sqrt((errors**2).mean()),
                         pearson=df[channel].corr(df.ecg),bias=bias,low=bias-spread,high=bias+spread))
    return pd.DataFrame(rows)


def quality(df):
    # ECG 僅產生標籤。只評估能算出候選 BPM 的視窗。
    q=df.dropna(subset=QUALITY+['ecg']).copy().reset_index(drop=True)
    q['good']=((q.valley-q.ecg).abs()<=5).astype(int)
    q['probability']=np.nan
    for fold,(train,test) in enumerate(splits(q)):
        q.loc[test,'fold']=fold
        y=q.good.iloc[train]
        if y.nunique()<2:
            continue
        model=make_pipeline(StandardScaler(),LogisticRegression(solver="liblinear",max_iter=500,random_state=42))
        model.fit(q[QUALITY].iloc[train],y)
        # 二元 logistic 機率逐欄計算，避免此平台 BLAS 矩陣乘法的浮點警告。
        scaled=model[0].transform(q[QUALITY].iloc[test])
        logit=(scaled*model[1].coef_[0]).sum(axis=1)+model[1].intercept_[0]
        prob=expit(logit)
        if not np.isfinite(prob).all():
            raise ValueError("無效機率")
        q.loc[test,'probability']=prob
    paired=q.dropna(subset=['probability'])
    metrics=dict(n=len(paired),excluded=len(df)-len(paired),positive=q.good.mean(),
                 auc=None,brier=None,
                 bad_windows=int((paired.good==0).sum()),
                 bad_detected_at_05=int(((paired.good==0)&(paired.probability<.5)).sum()))
    if paired.good.nunique()==2:
        metrics.update(auc=roc_auc_score(paired.good,paired.probability),
                       brier=brier_score_loss(paired.good,paired.probability))
    return q,metrics


def examples(df):
    # 靜息紀錄作為既知的個人基準。推論只看前 30 秒 PPG，不看 ECG 或強度。
    rest=df[df.condition==1].groupby('subject').valley.agg(['median','count'])
    rows=[]
    for (sid,cond),g in df[df.condition.isin([2,3])].groupby(['subject','condition']):
        if sid not in rest.index or rest.loc[sid,'count']<6:
            continue
        g=g.set_index('end')
        r=dict(subject=sid,condition=cond,rest=rest.loc[sid,'median'])
        for t in (10,20,30):
            r[f'hr{t}']=g.valley.get(t,np.nan)
        for t in ENDS:
            r[f'y{t}']=g.ecg.get(t,np.nan)
        rows.append(r)
    if not rows:
        raise ValueError("缺少成對靜息及運動後紀錄")
    return pd.DataFrame(rows).dropna(subset=INPUT).reset_index(drop=True)


def exponential(row):
    # 固定靜息漸近值，估算紀錄起始振幅，不推算運動終點。
    rest,*hr=row
    t=np.array([5,15,25])
    fit=least_squares(lambda x:rest+x[0]*np.exp(-t/x[1])-hr,
                      [max(0,hr[0]-rest),45],bounds=([0,5],[200,300]))
    return rest+fit.x[0]*np.exp(-(np.array(ENDS)-5)/fit.x[1])


def forecast(df):
    samples=examples(df)
    exp=np.array([exponential(r) for r in samples[INPUT].values])
    output=[]
    for fold,(train,test) in enumerate(splits(samples)):
        for i,t in enumerate(ENDS):
            tr=samples.iloc[train].dropna(subset=[f'y{t}'])
            if tr.subject.nunique()<4:
                continue
            test_rows=samples.iloc[test]
            pred=test_rows[['subject','condition',*INPUT]].copy()
            pred['fold']=fold
            pred['end']=t
            pred['actual']=test_rows[f'y{t}']
            pred['Persistence']=test_rows.hr30
            pred['Exponential']=exp[test,i]
            for name,model in [('Ridge',make_pipeline(StandardScaler(),Ridge(alpha=5))),
                               ('Forest',RandomForestRegressor(n_estimators=100,min_samples_leaf=5,
                                                               random_state=42))]:
                model.fit(tr[INPUT],tr[f'y{t}'])
                pred[name]=model.predict(test_rows[INPUT])
            if not np.isfinite(pred[METHODS]).all().all():
                raise ValueError("無效心率預測")
            output.append(pred)
    if not output:
        raise ValueError("有效訓練紀錄不足")
    return pd.concat(output,ignore_index=True)


def scores(pred):
    rows=[]
    for end,g in pred.dropna(subset=['actual']).groupby('end'):
        for name in METHODS:
            e=g[name]-g.actual
            rows.append(dict(end=end,method=name,n=len(e),subjects=g.subject.nunique(),
                             mae=e.abs().mean(),subject_mae=e.abs().groupby(g.subject).mean().mean(),rmse=np.sqrt((e**2).mean()),bias=e.mean()))
    return pd.DataFrame(rows)
