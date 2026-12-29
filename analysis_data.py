"""唯讀 Phase 1/2 載入、DSP 回算及時間域特徵。"""
import csv
import json
from pathlib import Path

import numpy as np
from recovery_analysis import recovery, estimates, valid, C
from recovery_fitting import fit
from serial_reader import Sample, GAP
from signal_processing import Processor

ROOT=Path(__file__).resolve().parent
TARGETS=(50,63.2,75,90,95)


def num(x):
    try:
        v=float(x)
        return v if np.isfinite(v) else None
    except (TypeError,ValueError):
        return None


def reconstructed_path(path):
    # 舊版重建檔的 source 欄誤標 hardware，禁止混入正式回放及報表。
    path=Path(path).resolve()
    return "reconstructed" in path.parts or path.name.lower().endswith("_ppg.csv") and (
        "fitness3d" in path.parts or path.name.upper().startswith(("D1R", "D2R", "D3R")))


def read(path):
    if reconstructed_path(path):
        raise ValueError("重建資料請使用「整合分析」開啟，不能當成硬體量測")
    if not path.is_file():
        return []
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def write(path, rows):
    rows=list(rows)
    with path.open("x",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)


def source_check(values):
    sources={str(s).lower() for s in values if s}
    if len(sources)!=1 or not sources <= {"simulation","hardware"}:
        raise ValueError("資料來源不明或混合，請分開載入")
    return sources.pop()


def parse(raw,dsp=False):
    proc=Processor()
    out=[]
    for i,r in enumerate(raw):
        t=num(r.get("estimated_sample_time"))
        if t is None:
            continue
        x={k:num(r.get(k)) for k in ("red_raw","ir_raw","red_filtered","ir_filtered","bpm",
              "signal_quality","analysis_start","analysis_end","rx_hz","receive_timestamp")}
        for k in ("finger_detected","motion","gap","segment_start"):
            x[k]=str(r.get(k,"")).lower() in ("true","1")
        x.update(estimated_sample_time=t,state=r.get("state"),signal_quality=x["signal_quality"] or 0.)
        if dsp and x["red_raw"] is not None and x["ir_raw"] is not None:
            if x["state"]=="WARMUP" and out and out[-1]["state"]!="WARMUP":
                proc=Processor()
            x.update(proc.push(Sample(i,x["receive_timestamp"] or t,t,x["red_raw"],x["ir_raw"],x["gap"],x["rx_hz"])))
        elif str(r.get("valid","")).lower() in ("false","0") or r.get("invalid_reason"):
            x["bpm"]=None
        if x["analysis_end"] is None and x["bpm"]:
            x["analysis_end"]=t
        if x["analysis_start"] is None:
            x["analysis_start"]=t-C.window
        out.append(x)
    return sorted(out,key=lambda x:x["estimated_sample_time"])


def features(t,y,duration,rest,peak,models):
    t,y=np.asarray(t),np.asarray(y)
    f={}
    for a,b in zip((0,30,60,90,120),(30,60,90,120,180)):
        mask=(t>=a)&(t<=b)
        x=t[mask]
        enough=duration>=b and len(x)>2 and np.sum(np.diff(x)[np.diff(x)<=GAP])>=.6*(b-a)
        f[f"slope_{a}_{b}"]=np.polyfit(x,y[mask],1)[0] if enough else None
    dt=np.diff(t)
    use=(dt>0)&(dt<=GAP)
    seconds=dt[use].sum()
    f.update(auc=None,auc_seconds=seconds,auc_coverage=seconds/duration if duration else 0)
    if rest and seconds:
        above=np.maximum(y-rest,0)
        f["auc"]=np.sum(((above[1:]+above[:-1])*.5*dt)[use])
    for q in TARGETS:
        threshold=peak-(peak-rest)*q/100 if peak and rest and peak-rest>=C.min_delta else None
        reached=np.flatnonzero(y<=threshold) if threshold else []
        f[f"T{q}_observed"]=t[reached[0]] if len(reached) else None
        for m in models:
            val=None
            if threshold and m["tau"] and m["hr_inf"]<threshold<=m["initial"]:
                v=-m["tau"]*np.log((threshold-m["hr_inf"])/m["amplitude"])
                if v<=duration:
                    val=v
            f[f'T{q}_{m["model"]}_estimated']=val
    return f


def analyze(rows,info,bootstrap=0):
    start=num(info.get("exercise_end_timestamp"))
    stop=num(info.get("recovery_stop"))
    if start is None or stop is None or start>=stop:
        return {},[],np.array([]),np.array([])
    rest=num(info.get("hr_rest"))
    peak=num(info.get("hr_end")) if info.get("hr_end_source") in ("External Reference","Continuous PPG") else None
    rec=[r for r in rows if start<=r["estimated_sample_time"]<=stop and r.get("state") in (None,"","RECOVERY")]
    result=recovery(rec,start,stop,rest,peak)
    pts=estimates(rec,start,stop)
    t=np.array([r["analysis_end"]-start for r in pts])
    y=np.array([r["bpm"] for r in pts])
    # 擬合只納入因果視窗完全落在運動結束之後的估計，保留事件零點。
    keep=np.array([r["analysis_start"]>=start for r in pts],dtype=bool)
    models=[fit(t[keep],y[keep],rest,peak,m,bootstrap) for m in "ABC"]
    result.update(features(t,y,stop-start,rest,peak,models))
    result["tau"]=models[2]["tau"]
    return result,models,t,y


def load(path,dsp=False,bootstrap=0):
    path=Path(path)
    folder=path if path.is_dir() else path.parent
    missing=[]
    if not path.exists():
        raise ValueError("找不到指定檔案或資料夾")
    if path.is_file() and path.name not in ("raw_ppg.csv","heart_rate.csv","events.csv","summary.csv","metadata.json"):
        raw=read(path)
        info={"experiment_id":path.stem}
        hr=events=[]
        meta={}
        missing.append("Standalone recording / no exercise events")
    else:
        files=["raw_ppg.csv","heart_rate.csv","events.csv","summary.csv","metadata.json"]
        missing=[k for k in files if not (folder/k).exists()]
        raw,hr,events,summaries=[read(folder/k) for k in files[:-1]]
        try:
            meta=json.loads((folder/files[-1]).read_text(encoding="utf-8")) if files[-1] not in missing else {}
        except json.JSONDecodeError:
            missing.append("metadata.json invalid")
            meta={}
        info={**meta.get("settings",{}),**{k:meta.get(k) for k in ("created","experiment_id","state")},**(summaries or [{}])[0]}
    info["source"]=source_check([info.get("source"),meta.get("source")]+[r.get("source") for r in raw+hr])
    for r in events:
        key={"RECOVERY":"exercise_end_timestamp","PERFORMANCE_INPUT":"recovery_stop"}.get(r.get("state"))
        if key and not info.get(key):
            info[key]=r.get("timestamp")
    if info.get("state")=="ABORTED":
        missing.append("ABORTED / partial experiment")
    if not raw and not hr:
        missing.append("No data to refit")
    if dsp and not raw:
        missing.append("DSP requires raw PPG")
    signal=parse(raw,dsp)
    rows=signal if dsp and signal or not hr else parse(hr)
    if not signal:
        signal=rows
    if not rows:
        missing.append("No signals")
    if num(info.get("exercise_end_timestamp")) is None:
        missing.append("No exercise end")
    if not num(info.get("recovery_stop")) and rows and num(info.get("exercise_end_timestamp")) is not None:
        info["recovery_stop"]=rows[-1]["estimated_sample_time"]
        missing.append("Stop inferred from last sample")
    f,models,t,y=analyze(rows,info,bootstrap) if rows else ({},[],np.array([]),np.array([]))
    info["analysis_input"]="DSP replay" if dsp and raw else "recorded"
    if "hr_end" in info and info.get("hr_end_source") not in ("Continuous PPG","External Reference"):
        info["hr_end"]=None
    return dict(info={**info,**f},models=models,t=t,y=y,signal=signal,events=events,
                warnings=missing,path=path,metadata=meta)
