"""Phase 3.1：IR 短時傅立葉分析。僅作交叉檢查，不改寫時域 BPM 或 SQI。"""
from dataclasses import dataclass
from math import floor

import numpy as np
from scipy.fft import rfft, rfftfreq
from scipy.signal import detrend

from recovery_analysis import C, valid
from serial_reader import FS


@dataclass(frozen=True)
class SpectralConfig:
    seconds: int = C.window
    hop: float = 1.
    max_spacing: float = 3 / FS
    min_coverage: float = .95
    edge_precision_bpm: float = .01
    peak_fraction: float = .45
    band_fraction: float = .50
    min_snr_db: float = 0.
    max_entropy: float = .78
    tolerance_bpm: float = 6.
    tolerance_fraction: float = .06
    padding: int = 8


CFG = SpectralConfig()


def spectrum(x, cfg=CFG):
    """Hann 加窗。補零用於定位峰值，熵在未補零的頻點計算。"""
    n = len(x)
    z = detrend(x) * np.hanning(n)
    f = rfftfreq(n * cfg.padding, 1 / FS)
    power = abs(rfft(z, n * cfg.padding)) ** 2
    band = (f >= C.low) & (f <= C.high)
    search = np.flatnonzero((f >= C.min_bpm/60) & (f <= C.max_bpm/60))
    i = search[np.argmax(power[search])]
    # 在對數功率上做三點拋物線插值。排除落在搜尋區外的峰。
    left, middle, right = np.log(power[i-1:i+2]+1e-30)
    offset = .5*(left-right)/min(-1e-12, left-2*middle+right)
    hz = (i+np.clip(offset,-.5,.5))*f[1]
    total = max(power[band].sum(),1e-30)
    width = 1.5*FS/n
    primary = band & (abs(f-hz)<=width)
    harmonic = band & (abs(f-2*hz)<=width) & ~primary
    ratio = power[primary].sum()/total
    h2 = power[harmonic].sum()/total if 2*hz <= C.high else None
    # 此處以主峰及二次諧波外的頻帶功率估算雜訊。
    signal = ratio+(h2 or 0)
    snr = 10*np.log10(max(signal,1e-12)/max(1-signal,1e-12))
    native = power[::cfg.padding][band[::cfg.padding]]
    p = native/max(native.sum(),1e-30)
    entropy = -np.sum(p*np.log(p+1e-30))/np.log(len(p))
    # 只容許峰值插值的極小邊界誤差，不把搜尋帶外頻率當成邊界心率。
    bpm = 60*hz
    good = (total>=cfg.band_fraction*power.sum() and ratio>=cfg.peak_fraction and snr>=cfg.min_snr_db and entropy<=cfg.max_entropy
            and middle>=max(left,right) and C.min_bpm-cfg.edge_precision_bpm<=bpm<=C.max_bpm+cfg.edge_precision_bpm)
    features = dict(dominant_hz=hz, spectral_snr_db=snr, spectral_entropy=entropy,
                    peak_power_ratio=ratio, harmonic_power_ratio=h2,
                    bpm_freq=float(np.clip(bpm,C.min_bpm,C.max_bpm)) if good else None)
    return features,f[band],10*np.log10(np.maximum(power[band]/total,1e-12))


def analyze_frequency(rows,cfg=CFG):
    result = dict(windows=[],frequencies=[],db=[],warning="")
    if not any(r.get("ir_filtered") is not None for r in rows):
        result["warning"]="Filtered IR required. Use raw PPG with DSP replay."
        return result
    t = np.array([r["estimated_sample_time"] for r in rows])
    x = np.array([r.get("ir_filtered") for r in rows],float)
    n = cfg.seconds*FS
    # 以視窗末端對齊最新有效時域估計，拒絕跨缺口或不同量測區段。
    count = 1+floor((t[-1]-t[0]-(n-1)/FS+1e-8)/cfg.hop)
    if count<1:
        result["warning"]=f"Need at least {cfg.seconds} seconds of IR."
        return result
    # 不沿用檔案間的長時間空白，避免異常時間戳產生巨大空矩陣。
    if count>max(3600,len(rows)):
        result["warning"]="Timestamp span too large. Inspect sample times."
        return result
    for k in range(count):
        start = t[0]+k*cfg.hop
        end = start+(n-1)/FS
        i = max(0,np.searchsorted(t,start+1e-9,side="right")-1)
        j = min(len(t),np.searchsorted(t,end-1e-9)+1)
        r = rows[i:j]
        times = t[i:j]
        values = x[i:j]
        record = dict(start_s=k*cfg.hop,end_s=end-t[0],window_start=start,window_end=end,
                      bpm_time=None,bpm_freq=None,delta_bpm=None,sqi_time=None,
                      dominant_hz=None,spectral_snr_db=None,spectral_entropy=None,
                      peak_power_ratio=None,harmonic_power_ratio=None,enhanced_sqi=None,reason="")
        result["windows"].append(record)
        result["db"].append(None)
        if (not n*cfg.min_coverage<=len(r)<=n/cfg.min_coverage+2 or times[0]<start-cfg.max_spacing
                or times[-1]>end+cfg.max_spacing or np.any(np.diff(times)>cfg.max_spacing)
                or np.any(np.diff(times)<=0) or any(v["gap"] for v in r)):
            record["reason"]="DATA_GAP"
            continue
        last = r[-1] if times[-1]<=end+1e-9 else r[-2]
        if valid(last):
            record.update(bpm_time=last["bpm"],sqi_time=last["signal_quality"])
        if any(not v["finger_detected"] for v in r):
            record["reason"]="NO_FINGER"
            continue
        if any(v["motion"] for v in r):
            record["reason"]="MOTION"
            continue
        if any(v.get("segment_start") for v in r[1:]):
            record["reason"]="SEGMENT_CHANGE"
            continue
        if not np.isfinite(values).all() or values.std()<C.min_std:
            record["reason"]="WEAK_IR"
            continue
        # 只對連續段的短暫取樣抖動做等間距重採樣。
        uniform = np.interp(start+np.arange(n)/FS,times,values)
        metrics,freq,db = spectrum(uniform,cfg)
        result["frequencies"]=freq
        result["db"][-1]=db
        record.update(metrics)
        a,b=record["bpm_time"],record["bpm_freq"]
        if b is None:
            record["reason"]="LOW_SPECTRAL_QUALITY"
        elif a is None:
            record["reason"]="NO_VALID_TIME_BPM"
        else:
            delta=abs(a-b)
            tol=max(cfg.tolerance_bpm,cfg.tolerance_fraction*a)
            # 僅減權。頻域不能把原本無效的時域資料升級為有效。
            agreement=np.exp(-.5*(delta/tol)**2)
            record.update(delta_bpm=delta,enhanced_sqi=record["sqi_time"]*agreement*metrics["peak_power_ratio"],
                          reason="AGREE" if delta<=tol else "DISAGREE")
    if not len(result["frequencies"]):
        result["warning"]="No usable IR window. Check motion, contact and gaps."
    return result


def demo_signal():
    """建立記憶體內的 50 Hz 合成 IR，含下降的脈率、動作及中斷。"""
    from signal_processing import Processor
    from serial_reader import Sample, synthetic
    proc=Processor()
    rows=[]
    phase=0.
    for i in range(90*FS):
        t=i/FS
        bpm=70+80*np.exp(-t/45)
        phase+=bpm/(60*FS)
        if 60<=t<62:
            continue
        red,ir=synthetic(phase,60)
        if 30<=t<31:
            ir+=5000*(-1)**i
        sample=Sample(i,t,t,red,ir,t==62,FS)
        rows.append(dict(**vars(sample),**proc.push(sample)))
    return rows
