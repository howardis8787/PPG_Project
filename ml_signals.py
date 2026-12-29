"""Mendeley v1 公開資料。每個十秒窗獨立處理，避免濾波偷看未來。"""
from pathlib import Path
import hashlib
import re
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt, find_peaks, resample_poly

ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT/'data/public/pz2zzr8vhm-v1.zip'
SHA = '6a98ba2e702a6ab2eb98944f856abff644491442c4c5bb006df09a54fc1e4dfd'
ECG = butter(3,[7,32],fs=250,btype='bandpass',output='sos')
PPG = butter(2,[.5,5],fs=50,btype='bandpass',output='sos')


def reference(x):
    """以 QRS 能量偵測兩種極性，排除節律不穩或偵測不足的視窗。"""
    y = sosfiltfilt(ECG,x)
    energy = np.convolve(y*y,np.ones(15)/15,'same')
    peaks = find_peaks(energy,distance=70,height=.22*np.percentile(energy,98))[0]
    rr = np.diff(peaks)/250
    if len(rr)<5 or peaks[0]>450 or peaks[-1]<2050:
        return np.nan
    median = np.median(rr)
    good = rr[np.abs(rr-median)<.2*median]
    if len(good)<.85*len(rr) or np.std(good)>.10*median:
        return np.nan
    bpm = 60/np.mean(good)
    return bpm if 40<=bpm<=210 else np.nan


def window(data):
    if data.shape!=(2500,3) or not np.isfinite(data).all():
        raise ValueError("需要 2500 筆連續 ECG、Red、IR")
    ref = reference(data[:,0])
    pair = resample_poly(data[:,1:].astype(float),1,5,axis=0,padtype='line')
    return pulse_window(pair,ref)


def pulse_window(pair,ref=np.nan):
    """共用 50 Hz Red、IR 十秒窗。裝置端不需要 ECG。"""
    red,ir = sosfiltfilt(PPG,pair,axis=0).T
    amp = np.std(ir)
    out = dict(ecg=ref,valley=np.nan,fft=np.nan,amp=amp,corr=0.,power=0.,cv=np.nan,delta=np.nan)
    if amp<1e-6:
        return out
    if np.std(red)>1e-6:
        out['corr']=np.corrcoef(red,ir)[0,1]
    f=np.fft.rfftfreq(4096,1/50)*60
    spectrum=abs(np.fft.rfft(ir*np.hanning(len(ir)),4096))**2
    band=(f>=40)&(f<=210)
    fft=f[band][spectrum[band].argmax()]
    out.update(fft=fft,power=spectrum[abs(f-fft)<8].sum()/spectrum.sum())
    peaks=find_peaks(-ir,distance=14,prominence=amp*.8)[0]
    intervals=np.diff(peaks)/50
    if len(intervals)>=5 and peaks[0]<90 and peaks[-1]>410:
        valid=intervals[np.abs(intervals-np.median(intervals))<=.22*np.median(intervals)]
        if len(valid)<5:
            return out
        bpm=60/np.mean(valid)
        if 40<=bpm<=210:
            out.update(valley=bpm,cv=np.std(intervals)/np.mean(intervals),delta=abs(fft-bpm))
    return out


def segments(data,subject,condition):
    for end in range(10,min(180,len(data)//250)+1,10):
        part=data[(end-10)*250:end*250]
        if np.isfinite(part).all():
            yield dict(subject=subject,condition=condition,end=end,**window(part))


def extract(path=ARCHIVE,notify=print):
    digest=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(2**20),b''):
            digest.update(chunk)
    if digest.hexdigest()!=SHA:
        raise ValueError("非指定 Mendeley v1 原始 ZIP，請確認版本及完整性")
    rows=[]
    with ZipFile(path) as z:
        for name in sorted(z.namelist()):
            match=re.search(r'raw_data/(\d+)_([123])\.csv$',name.replace(chr(92),'/'),re.I)
            if not match:
                continue
            subject,condition=map(int,match.groups())
            if condition==1 and subject%5==1:
                notify(f"PPG / ECG   {subject} / 148")
            with z.open(name) as stream:
                frame=pd.read_csv(stream,usecols=[0,1,2],skip_blank_lines=False)
            rows.extend(segments(frame.apply(pd.to_numeric,errors='coerce').to_numpy(float),subject,condition))
    if not rows:
        raise ValueError("找不到 Raw_Data")
    return pd.DataFrame(rows)
