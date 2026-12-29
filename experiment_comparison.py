"""以來源與運動負荷分層篩選。"""
from pathlib import Path

import numpy as np
import pandas as pd
from pushup8 import METHOD8
from analysis_data import read,source_check,load,num

METRICS=["hrr60","tau","auc","retention_pct","rpe_before","recovery_elapsed_s"]


def records(path):
    path=Path(path)
    rows=[]
    if path.is_file() and path.name in ("raw_ppg.csv","heart_rate.csv","events.csv","summary.csv","metadata.json"):
        path=path.parent
    if path.is_file() and path.name=="experiment_summary.csv":
        for r in read(path):
            uid=r.get("experiment_id","")
            if not uid or Path(uid).name!=uid or uid in (".",".."):
                continue
            folder=path.parent/uid
            if not folder.is_dir():
                folder=next((p.parent for p in path.parent.glob("*/*/*/*/summary.csv") if p.parent.name==uid),None)
            if folder is not None and (folder/"summary.csv").exists():
                linked=read(folder/"summary.csv")
                if linked:
                    source_check([r.get("source"),linked[0].get("source")])
            rows.append(dict(r,folder=folder))
    elif path.is_file():
        rows=[dict(folder=path,experiment_id=path.stem)]
    else:
        for file in sorted(path.rglob("summary.csv")):
            for r in read(file):
                rows.append(dict(r,folder=file.parent))
        if not rows:
            if (path/"experiment_summary.csv").exists():
                return records(path/"experiment_summary.csv")
            rows=[dict(folder=path,experiment_id=path.name)]
    if not rows:
        raise ValueError("找不到可用實驗")
    if len(rows)>1:
        controls={r.get("control") for r in rows if r.get("control")}
        if len(controls)>1:
            raise ValueError("請分開載入 null 與 positive 對照組")
        if any(not r.get("source") for r in rows):
            raise ValueError("部分資料來源不明")
        source_check({r.get("source") for r in rows})
    return rows


def enrich(rows):
    # 正式 Phase 2 摘要沒有 tau 及 AUC，唯讀重新分析。
    for r in rows:
        if "auc" not in r and r.get("folder") and r.get("state")=="COMPLETED":
            item=load(r["folder"])
            source_check([item["info"]["source"],r.get("source")])
            r.update(item["info"])
    return rows


def select(rows,filters=None):
    source_check({r.get("source") for r in rows})
    frame=pd.DataFrame(rows).copy()
    for key in ("state","mode","exercise_type","participant_id","method","experiment_id"):
        if key not in frame:
            frame[key]=None
    for k in METRICS+["valid_ratio","auc_coverage","weight","speed","recovery_s","session","set_number","incline","duration","distance"]:
        frame[k]=pd.to_numeric(frame.get(k),errors="coerce")
    frame["intensity"]=frame.weight.where(frame["mode"]=="Fitness",frame.speed)
    frame["date"]=frame.get("created",pd.Series("",index=frame.index)).astype(str).str[:10]
    for k,v in (filters or {}).items():
        if k=="from":
            frame=frame[frame.date>=v]
        elif k=="to":
            frame=frame[(frame.date!="") & (frame.date<=v)]
        elif k=="quality":
            frame=frame[frame.valid_ratio>=float(v)]
        elif k in frame:
            if pd.api.types.is_numeric_dtype(frame[k]):
                frame=frame[frame[k]==float(v)]
            elif k=="method" and len(str(v))==2:
                frame=frame[frame[k].astype(str).str.split().str[0]==v]
            else:
                frame=frame[frame[k].astype(str)==str(v)]
        else:
            raise ValueError("Unknown filter "+k)
    return frame


def strata(frame,axis="method"):
    if axis not in ("method","participant_id","recovery_elapsed_s","set_number","intensity"):
        raise ValueError("Unknown group")
    x=frame[frame.state=="COMPLETED"].drop_duplicates("experiment_id").copy()
    if x.empty:
        return
    x["protocol"]=x.get("protocol","")
    x=x[(x["mode"]=="Fitness") | ((x["mode"]=="Running") & x.protocol.isin(["Fixed time","Fixed distance"]))]
    x["condition"]=np.where(x["mode"]=="Fitness","reps",
        x.incline.astype(str)+"/"+x.protocol.astype(str)+"/"+x.duration.where(x.protocol=="Fixed time",x.distance).astype(str))
    x=x.dropna(subset=["participant_id","mode","exercise_type","method","intensity","recovery_elapsed_s"])
    x=x[~x.condition.str.contains("nan")].copy()
    # 休息方式比較固定肌酸狀態，避免與舊版伏地挺身或不同補充狀態合併。
    codes=x.method.map(METHOD8)
    m=codes.notna()
    x.loc[m,"condition"]="pushup8-Cr"+codes[m].str[0]
    keys=["source","mode","exercise_type","condition","intensity","recovery_elapsed_s"]
    if axis!="method":
        keys.append("method")
    if axis in keys:
        keys.remove(axis)
    # 不同控制情境與硬體實驗不能合併為同一推論樣本。
    if "control" in x:
        x["control"]=x.control.fillna("unspecified")
        keys.append("control")
    for key,g in x.groupby(keys,sort=False):
        g=g.copy()
        # AUC 只比較等長、近完整且從同一起點開始的曲線。
        g.loc[g.auc_coverage.fillna(0)<.99,"auc"]=np.nan
        if "recovery_latency" in g:
            g.loc[pd.to_numeric(g.recovery_latency,errors="coerce").fillna(1)>.25,"auc"]=np.nan
        if g.recovery_elapsed_s.nunique()>1:
            g["auc"]=np.nan
        yield " / ".join(map(str,key)),g


def curves(g,axis="method"):
    paths=[]
    for _,r in g.iterrows():
        if r.get("folder"):
            # 讀取已存有效心率，避免每次切頁重做整批非線性擬合。
            file=Path(r.folder)/"heart_rate.csv"
            origin=num(r.get("exercise_end_timestamp"))
            if file.exists() and origin is not None:
                df=pd.read_csv(file,low_memory=False)
                if {"source","analysis_end","valid","bpm","signal_quality","motion","finger_detected","gap","estimated_sample_time"}.issubset(df.columns):
                    source_check([r.source,*df.source.dropna().unique()])
                    keep=df.valid.eq(True)&df.finger_detected.eq(True)&df.motion.eq(False)&df.gap.eq(False)
                    keep &= df.bpm.between(40,210)&(df.signal_quality>=.60)&(df.estimated_sample_time-df.analysis_end).between(0,.12)
                    if "state" in df:
                        keep &= df.state.eq("RECOVERY")
                    sub=df[keep & df.analysis_end.between(origin,origin+r.recovery_elapsed_s)].drop_duplicates("analysis_end")
                    if len(sub):
                        paths.append((r.participant_id,r[axis],sub.analysis_end.to_numpy()-origin,sub.bpm.to_numpy()))
                    continue
            p=load(r.folder)
            source_check([p["info"]["source"],r.source])
            if len(p["t"]):
                paths.append((r.participant_id,r[axis],p["t"],p["y"]))
    return paths
