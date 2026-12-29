"""離線首頁資料索引與功能可用性。只讀取實體量測或實驗摘要。"""
from datetime import datetime
from functools import lru_cache
from pathlib import Path
import csv
import numpy as np
from analysis_data import ROOT, num, read, source_check
from recovery_analysis import valid, quality


def recording_stats(rows):
    if not rows:
        return {}
    start=rows[0]["estimated_sample_time"]
    end=rows[-1]["estimated_sample_time"]
    # 以樣本時間積分，心率統計按實際分析更新去重。
    q=quality(rows,start,end)
    values=list({r["analysis_end"]:r["bpm"] for r in rows if valid(r)}.values())
    return dict(duration=end-start,mean_sqi=q["mean_sqi"],valid_ratio=q["valid_ratio"],
                mean=np.mean(values) if values else None,median=np.median(values) if values else None,
                minimum=min(values,default=None),maximum=max(values,default=None),samples=len(rows))


def date_label(path,created=None):
    if created:
        return str(created)[:19].replace("T"," ")
    try:
        return datetime.strptime(path.stem[:24],"hardware_%Y%m%d_%H%M%S").strftime("%Y-%m-%d %H:%M:%S")
    except ValueError:
        return datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")


@lru_cache(maxsize=128)
def entry(path,stamp,size):
    if path.name=="summary.csv":
        r=read(path)[0]
        source_check([r.get("source"),"hardware"])
        return dict(path=path.parent,date=date_label(path,r.get("created")),
                    kind=f'{r.get("participant_id","")}  {r.get("mode","")}  {r.get("method","")[:2]}',
                    duration=num(r.get("recovery_elapsed_s")),ratio=num(r.get("valid_ratio")),
                    bpm=num(r.get("mean_hr")),state=r.get("state"))
    from analysis_data import parse
    raw=read(path)
    source_check(["hardware"]+[r.get("source") for r in raw])
    if not raw or any(r.get("source")!="hardware" for r in raw):
        raise ValueError("missing source")
    stats=recording_stats(parse(raw))
    return dict(path=path,date=date_label(path),kind="單次監測",duration=stats["duration"],
                ratio=stats["valid_ratio"],bpm=stats["mean"],state="MONITOR")


def history(root=ROOT/"data"):
    paths=list((root/"hardware").glob("*.csv"))
    for m in ("fitness","running"):
        paths.extend((root/m).rglob("summary.csv"))
    items=[]
    for p in paths:
        try:
            s=p.stat()
            items.append(entry(p,s.st_mtime_ns,s.st_size))
        except (OSError,ValueError,IndexError,KeyError,TypeError,csv.Error):
            items.append(dict(path=p,date="",kind="無法辨識來源或讀取檔案",duration=None,
                              ratio=None,bpm=None,state="ERROR"))
    return sorted(items,key=lambda r:r["date"],reverse=True)


def unavailable(bundle):
    item,g,_,stats,_,_=bundle
    unavailable={}
    if not item["signal"]:
        unavailable[1]="沒有逐筆訊號，請載入含 heart_rate.csv 或 raw_ppg.csv 的資料夾。"
    if not item["models"]:
        unavailable[2]="缺少運動結束時間或恢復區間，請載入完整實驗。"
    if g is None or len(g)<2:
        unavailable[3]="比較需要至少兩筆可比較的已完成實驗，請載入上層資料夾或實驗總表。"
    if not stats[0]:
        unavailable[4]="缺少可統計的實驗摘要，請載入完成的實驗或使用完整示範。"
    if not item["spectrum"]["windows"]:
        unavailable[5]="需要至少 8 秒的 50 Hz 濾波 IR。若有原始波形，請先到回放頁重跑 DSP。"
    return unavailable
