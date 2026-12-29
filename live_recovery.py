"""即時心率目標估計。只使用當下可得的訊號，不改動實驗計時或運動決策。"""
from dataclasses import dataclass
import math

import numpy as np

from recovery_analysis import valid, estimates, C
from recovery_fitting import fit
from serial_reader import GAP, FS


@dataclass(frozen=True)
class LiveConfig:
    target: float = 90.
    min_delta: float = 10.
    recent_s: float = 3.
    recent_coverage: float = .8
    min_span: float = 24.
    refresh_s: float = 1.
    max_remaining: float = 180.
    max_projection: float = 3.
    max_rmse: float = 5.
    min_blocks: int = 4
    max_relative_width: float = .6
    sensitivity_bpm: float = 1.


CFG = LiveConfig()
COLUMNS = ("timestamp","elapsed_s","target_pct","target_bpm","hr_rest","hr_end","hr_end_source",
           "current_bpm","progress_pct","state","tau_s","rmse","remaining_s","lower_s","upper_s")
MESSAGES = {
    "MISSING_END":"缺少運動結束心率，可在 Performance 輸入同步讀值",
    "INVALID_BASE":"靜息或結束心率不足以計算進度",
    "SIGNAL_LOST":"訊號中斷，暫停預測",
    "LOW_QUALITY":"有效訊號不足，暫停預測",
    "COLLECTING":"正在累積有效恢復資料",
    "UNSTABLE":"目前趨勢不穩定，暫停預測",
    "OUT_OF_RANGE":"超出可估計範圍，請繼續觀察",
    "WAIT_OBSERVED":"模型時間已過，實測尚未達標",
    "REACHED":"已觀察到目標心率",
    "FORECAST":"虛線為預估趨勢，陰影為敏感度範圍",
}


def validate_target(value):
    try:
        v=float(value)
        if 1 <= v <= 99:
            return v
    except (ValueError,TypeError):
        pass
    raise ValueError("HR target must be 1 to 99 percent")


def model(rows, start, now, rest, peak, cfg=CFG):
    """以原運動終點為零秒。按時間分箱，避免更新密集的區段被過度加權。"""
    points=estimates(rows,start,now)
    bins={}
    for r in points:
        a,b=r["analysis_start"],r["analysis_end"]
        if a is None or not start<=a<=b<=now:
            continue
        # PPI 均值代表整段分析視窗，以中點近似其時間。完成前不可使用。
        t=(a+b)/2-start
        bins.setdefault(int(t),[]).append((t,r["bpm"]))
    if len(bins)<cfg.min_span:
        return "COLLECTING",None
    t,y=np.array([np.median(v,axis=0) for v in bins.values()]).T
    if np.ptp(t)<cfg.min_span or len(t)<C.coverage*(now-start):
        return "COLLECTING",None
    m=fit(t,y,rest,peak,"A")
    if not m["tau"] or m["rmse"]>cfg.max_rmse:
        return "UNSTABLE",None
    tau=float(m["tau"])
    if abs(np.median(m["residuals"][-3:]))>cfg.max_rmse:
        return "UNSTABLE",None
    # 逐次排除一個完整 8 秒區塊，檢查對局部擾動的敏感度。
    # 一維網格重算 soft_l1，並非假設逐點獨立的統計信賴區間。
    groups=(t//C.window).astype(int)
    blocks=[g for g in np.unique(groups) if np.sum(groups==g)>=C.window*.75]
    bounds=None
    if len(blocks)>=cfg.min_blocks:
        grid=tau*np.exp(np.linspace(-.6,.6,241))
        pred=rest+(peak-rest)*np.exp(-t[None,:]/grid[:,None])
        loss=np.sqrt(1+((pred-y)/2)**2)-1
        total=loss.sum(axis=1)
        vals=[grid[np.argmin(total-loss[:,groups==g].sum(axis=1))] for g in blocks]
        # 額外評估整段 BPM 若系統性偏移 ±1 時，預估會如何變化。
        for offset in (-cfg.sensitivity_bpm,cfg.sensitivity_bpm):
            shifted=np.sqrt(1+((pred-y-offset)/2)**2)-1
            vals.append(grid[np.argmin(shifted.sum(axis=1))])
        lo,hi=min(vals+[tau]),max(vals+[tau])
        if (hi-lo)/tau>cfg.max_relative_width:
            return "UNSTABLE",None
        bounds=(float(lo),float(hi))
    return "FORECAST",(tau,float(m["rmse"]),bounds)


class LiveRecovery:
    def __init__(self,target=CFG.target):
        self.target=validate_target(target)
        self.reset()

    def reset(self):
        self.cached=None
        self.key=None
        self.last_fit=-math.inf

    def update(self,rows,start,now,rest,endpoint,disconnected=False):
        peak=endpoint.get("hr_end")
        elapsed=now-start
        out=dict.fromkeys(COLUMNS)
        out.update(timestamp=now,elapsed_s=elapsed,target_pct=self.target,hr_rest=rest,
                   hr_end=peak,hr_end_source=endpoint.get("hr_end_source"))
        def pause(reason):
            self.reset()
            out["state"]=reason
            return out
        if peak is None or out["hr_end_source"] not in ("Continuous PPG","External Reference"):
            return pause("MISSING_END")
        if not (rest and 30<=rest<peak<=240 and peak-rest>=CFG.min_delta):
            return pause("INVALID_BASE")
        out["target_bpm"]=peak-(peak-rest)*self.target/100
        if disconnected or not rows or not 0<=now-rows[-1]["estimated_sample_time"]<=GAP:
            return pause("SIGNAL_LOST" if elapsed>GAP or disconnected else "COLLECTING")
        last=rows[-1]
        if not valid(last) or last["analysis_start"] is None or last["analysis_start"]<start:
            return pause("COLLECTING" if elapsed<C.window else "LOW_QUALITY")
        recent=rows[-round(FS*CFG.recent_s):]
        fresh=[r for r in recent if now-CFG.recent_s<=r["estimated_sample_time"]<=now]
        if (sum(map(valid,fresh))<FS*CFG.recent_s*CFG.recent_coverage or
                any(r["gap"] or r["motion"] or not r["finger_detected"] for r in fresh)):
            return pause("LOW_QUALITY")
        current=last["bpm"]
        progress=100*(peak-current)/(peak-rest)
        out.update(current_bpm=current,progress_pct=progress)
        reached=progress>=self.target
        key=(start,rest,peak,out["hr_end_source"])
        if self.key!=key or now-self.last_fit>=CFG.refresh_s:
            self.cached=model(rows,start,now,rest,peak)
            self.last_fit,self.key=now,key
        status,params=self.cached
        out["state"]=status
        if reached:
            out.update(state="REACHED",remaining_s=0.)
        if not params:
            return out
        tau,rmse,bounds=params
        out.update(tau_s=tau,rmse=rmse)
        if reached:
            return out
        factor=-math.log1p(-self.target/100)
        remaining=tau*factor-elapsed
        # 模型超前但實測仍未達標時不能顯示 0 秒。
        if remaining<=0:
            out["state"]="WAIT_OBSERVED"
            return out
        if remaining>min(CFG.max_remaining,elapsed*CFG.max_projection):
            out["state"]="OUT_OF_RANGE"
            return out
        out["remaining_s"]=remaining
        if bounds:
            out["lower_s"],out["upper_s"]=[max(0.,v*factor-elapsed) for v in bounds]
            out["tau_bounds"]=bounds
        return out
