"""重建波形僅供離線展示，來源與人工表現分開保存。"""
import csv
import re
from collections import Counter
from pathlib import Path
from uuid import uuid4

import numpy as np

from analysis_data import num, parse, write
from frequency_analysis import analyze_frequency
from recovery_analysis import valid, quality
from recovery_fitting import fit
from serial_reader import GAP
from strategy import ROOT, DEFAULT, read_history, compare, choose

STORE=ROOT/'data/reconstructed'
NAME=re.compile(r'D\d+R\d+_(T\d+)_(P\d{3,8})_([ABC])_ppg\.csv')
LABEL='reconstructed'


def prepare_copy(path,store=STORE):
    """以明確來源另存副本，不覆寫原檔或現有副本。"""
    if not NAME.fullmatch(path.name):
        raise ValueError('重建檔名格式錯誤')
    store.mkdir(parents=True,exist_ok=True)
    dest=store/path.name
    with path.open(encoding='utf-8-sig',newline='') as f:
        rows=list(csv.DictReader(f))
    if not rows:
        raise ValueError('空白檔案')
    for r in rows:
        r['source']=LABEL
    write(dest,rows)
    return dest


def replay(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        raw=list(csv.DictReader(f))
    if len(raw)<2 or any(r.get('source')!=LABEL for r in raw):
        raise ValueError('缺少 reconstructed 標記或樣本不足')
    prev=None
    for r in raw:
        t=num(r.get('estimated_sample_time'))
        if t is None or (prev is not None and t<=prev):
            raise ValueError('時間軸異常')
        if any(num(r.get(k)) is None for k in ('ir_raw','red_raw')):
            raise ValueError('缺少 Red / IR')
        if prev is not None and t-prev>GAP:
            r['gap']='True'
        prev=t
    rows=parse(raw,dsp=True)
    times=np.array([r['estimated_sample_time'] for r in rows])
    duration=times[-1]-times[0]
    if duration>3600:
        raise ValueError('紀錄時間超出展示範圍')
    q=quality(rows,times[0],times[-1])
    t=times-times[0]
    bpm=np.array([r['bpm'] if valid(r) else np.nan for r in rows])
    # 每秒至少半秒有效資料才繪點，缺口不插值。
    x=np.arange(int(np.ceil(duration)))+.5
    y=np.full(len(x),np.nan)
    for i,(a,b) in enumerate(zip(np.searchsorted(t,x-.5),np.searchsorted(t,x+.5))):
        seg=bpm[a:b]
        if np.isfinite(seg).sum()>=25:
            y[i]=np.nanmedian(seg)
    ok=np.isfinite(y)
    enough=ok.sum()>=20 and ok.mean()>=.7
    model=fit(x,y,model='C') if enough else {}
    freq=analyze_frequency(rows)['windows']
    pairs=[w for w in freq if w['reason'] in ('AGREE','DISAGREE')]
    return dict(source=LABEL,duration=duration,valid_ratio=q['valid_ratio'],sqi=q['mean_sqi'],
                slope=float(np.polyfit(x[ok],y[ok],1)[0]) if enough else None,
                tau=model.get('tau'),rmse=model.get('rmse'),fft_pairs=len(pairs),
                fft_agree=sum(w['reason']=='AGREE' for w in pairs),
                x=x,y=y,fft_x=[w['end_s'] for w in freq],
                fft_y=[w['bpm_freq'] if w['reason'] in ('AGREE','DISAGREE') else np.nan for w in freq])


def load_bundle(book=DEFAULT,store=STORE):
    records,excluded=read_history(book)
    issues=[f'Excel 第 {n} 列 {why}' for n,why in excluded]
    counts=Counter(r.recording for r in records)
    signals={}
    for path in sorted(store.glob('*.csv')):
        m=NAME.fullmatch(path.name)
        uid=path.stem[:-4]
        if not m or counts[uid]!=1:
            issues.append(path.name+' 無唯一配對')
            continue
        trial=next(r for r in records if r.recording==uid)
        if m.groups()!=(trial.trial,trial.key[0],trial.code):
            issues.append(path.name+' 試次、受試者或條件不符')
            continue
        try:
            signals[trial.trial]=replay(path)
        except (OSError,ValueError,csv.Error) as exc:
            issues.append(f'{path.name}  {exc}')
    return records,signals,issues


def export(bundle,root=ROOT/'analysis/reconstructed'):
    records,signals,issues=bundle
    folder=root/uuid4().hex[:12]
    folder.mkdir(parents=True)
    history=[]
    demo=[]
    for r in records:
        # 推薦僅從人工資料計算，不根據有無波形挑選樣本。
        best,reason=choose(compare(records,r.key))
        history.append(dict(source='manual',trial=r.trial,participant=r.key[0],exercise=r.key[1],
            weight_kg=r.key[2],condition=r.code,seconds=r.seconds,first=r.first,second=r.second,
            retention_pct=r.retention,rpe=r.rpe,history_pick=best,reason=reason))
        if r.trial in signals:
            demo.append(dict(trial=r.trial,**{k:v for k,v in signals[r.trial].items()
                           if k not in ('x','y','fft_x','fft_y')}))
    if history:
        write(folder/'manual_performance.csv',history)
    if demo:
        write(folder/'RECONSTRUCTED_demo.csv',demo)
    (folder/'說明.txt').write_text('重建 PPG 僅展示，試次代碼只用於索引，無同步實測。推薦僅依人工紀錄。\n'
        'duration、tau 單位為秒，slope 為 BPM/s，RMSE 為 BPM。\n'+'\n'.join(issues),encoding='utf-8')
    return folder
