"""雙通道因果濾波與實驗性品質判定。"""
from collections import deque
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import butter, find_peaks, sosfilt, sosfilt_zi

from serial_reader import FS, GAP


@dataclass(frozen=True)
class Config:
    low: float = 0.5
    high: float = 5
    order: int = 2
    alpha: float = .97
    finger_min: int = 30000
    saturation: int = 262000
    motion_step: int = 3000
    min_std: float = 12
    max_noise_ratio: float = .85
    prominence: float = 1.15
    min_bpm: int = 40
    max_bpm: int = 210
    window: int = 8
    tolerance: float = .22
    min_intervals: int = 3
    min_quality: float = .60
    rate_tolerance: float = .12
    # Phase 2 工程門檻，尚待實驗校正
    baseline_ratio: float = .70
    warmup_s: float = 2.
    warmup_range_bpm: float = 5.
    extension_s: float = 30.
    # BPM 每 5 筆更新，可容許額外一個樣本的排程抖動
    freshness_margin: int = 1
    coverage: float = .60
    half_window: float = 2.
    end_window: float = 2.
    min_span: float = .8
    min_delta: float = 1.
    update_samples: int = 5
    # 徒手接觸的備援路徑，僅使用最近的連續資料。
    contact_assist: bool = True
    assist_seconds: int = 4
    assist_min_corr: float = .45
    assist_min_periodicity: float = .65
    assist_ppi_tolerance: float = .13
    assist_smooth_s: float = .03
    assist_trend_s: float = .14


class Processor:
    def __init__(self, config=Config()):
        self.c = c = config
        self.sos = butter(c.order, [c.low, c.high], fs=FS, btype="bandpass", output="sos")
        self.zi = sosfilt_zi(self.sos)[:, :, None]
        self.history = deque(maxlen=c.window * FS)
        self.prev = None
        self.last_time = None
        self.contact = False
        self.clear()

    def clear(self):
        self.history.clear()
        self.analysis_start = self.analysis_end = None
        self.count = 0
        self.valleys = []
        self.bpm = self.ppi = None
        self.quality = 0.
        self.noisy = False
        self.method = ""

    def analyze(self):
        self.method = ""
        self.primary()
        if self.bpm is not None:
            self.method = "IR"
        elif self.c.contact_assist and not self.noisy and self.count >= self.c.assist_seconds*FS:
            self.assist()

    def assist(self):
        """短窗去趨勢後，以雙通道一致性、IR 自相關及波谷間距互相確認。"""
        c = self.c
        t, raw, filtered, red = np.asarray(self.history)[-c.assist_seconds*FS:].T
        if np.max(np.diff(t)) > 3/FS or np.min(np.diff(t)) <= 0:
            return
        if np.std(raw[-FS:]) < c.min_std:
            return
        # 高斯平滑差分抑制慢變施力與高頻雜訊，僅分析已收到的樣本。
        pair = np.stack((raw,red))
        clean = (gaussian_filter1d(pair,c.assist_smooth_s*FS,axis=1)
                 - gaussian_filter1d(pair,c.assist_trend_s*FS,axis=1))
        y, ref = clean
        amp = np.std(y)
        if (amp < c.min_std or np.std(ref)<c.min_std/4 or
                np.std(y[-FS:]) < max(c.min_std*.65,amp*.4) or
                np.max(abs(y)) > 4*amp or np.std(np.diff(raw[-FS:])) > 1.6*amp):
            return
        if np.corrcoef(y,ref)[0,1] < c.assist_min_corr:
            return
        # 自相關只用於驗證週期，心率仍來自相鄰波谷的時間差。
        ac = np.correlate(y,y,"full")[len(y)-1:]
        candidates = find_peaks(ac)[0]
        lags = candidates[(candidates>=FS*60/c.max_bpm-1)&(candidates<=FS*60/c.min_bpm+1)]
        if not len(lags):
            return
        lag = lags[np.argmax(ac[lags])]
        corr = np.corrcoef(y[:-lag],y[lag:])[0,1]
        if corr < c.assist_min_periodicity:
            return
        peaks = find_peaks(-y,distance=max(1,int(.68*lag)),prominence=amp)[0]
        intervals = np.diff(t[peaks])
        if len(intervals)<c.min_intervals or t[-1]-t[peaks[-1]]>1.35*lag/FS:
            return
        ok = (abs(intervals-lag/FS)<=c.assist_ppi_tolerance*lag/FS)
        if ok.sum()<c.min_intervals or not ok[-2:].all() or ok.mean()<.8:
            return
        keep = intervals[ok]
        period = keep.mean()
        score = corr*ok.mean()*(1-keep.std()/period)
        if not (score>=c.min_quality and c.min_bpm<=60/period<=c.max_bpm):
            return
        self.method = "IR+Red"
        self.analysis_start = float(t[0])
        self.quality = float(score)
        self.ppi = float(period)
        self.bpm = 60/self.ppi
        self.valleys = [(t[i],filtered[i]) for i in peaks]

    def primary(self):
        c = self.c
        self.bpm = self.ppi = None
        self.valleys = []
        self.quality = 0.
        t, raw, y, red = np.array(self.history).T
        self.analysis_start, self.analysis_end = map(float, (t[0], t[-1]))
        # 最近一秒檢查原始訊號，避免移開或平線後殘留濾波振鈴。
        amp = np.std(y)
        recent = raw[-FS:]
        self.noisy = np.std(np.diff(recent)) > c.max_noise_ratio * max(amp, c.min_std)
        if self.noisy or amp < c.min_std or np.std(recent) < c.min_std:
            return
        peaks, _ = find_peaks(-y, distance=int(FS*60/c.max_bpm),
                              prominence=max(c.min_std, c.prominence*amp))
        self.valleys = [(t[i], y[i]) for i in peaks]
        intervals = np.diff(t[peaks])
        plausible = (intervals >= 60/c.max_bpm) & (intervals <= 60/c.min_bpm)
        if plausible.sum() < c.min_intervals:
            return
        center = np.median(intervals[plausible])
        good = plausible & (abs(intervals-center) <= c.tolerance*center)
        accepted = intervals[good]
        if len(accepted) < c.min_intervals or not good[-1] or t[-1]-t[peaks[-1]] > 1.5*center:
            return
        # SQI 結合有效間隔比例、節律一致性及週期波形相關性。
        period = np.mean(accepted)
        lag = round(period*FS)
        a, b = y[:-lag], y[lag:]
        if min(len(a), len(b)) < FS or min(np.std(a), np.std(b)) < c.min_std:
            return
        corr = np.corrcoef(a, b)[0, 1]
        self.quality = float(good.mean() * max(0., corr) * (1-np.std(accepted)/period))
        if self.quality >= c.min_quality:
            self.ppi = float(period)
            self.bpm = 60/self.ppi

    def push(self, sample):
        c = self.c
        x = np.array([sample.red_raw, sample.ir_raw], dtype=float)
        finger = bool(x[1] >= c.finger_min and x.max() < c.saturation)
        t = sample.estimated_sample_time
        gap = sample.gap or (self.last_time is not None and t-self.last_time > GAP)
        jump = bool(self.prev is not None and np.max(abs(x-self.prev)) > c.motion_step)
        reset = self.prev is None or gap or jump or finger != self.contact
        if reset:
            self.clear()
            self.dc = x
            self.state = self.zi*x
        self.prev, self.contact, self.last_time = x, finger, t
        self.dc = c.alpha*self.dc + (1-c.alpha)*x
        ac = x-self.dc
        y, self.state = sosfilt(self.sos, x[None, :], axis=0, zi=self.state)
        rate_ok = sample.rx_hz is None or abs(sample.rx_hz/FS-1) <= c.rate_tolerance
        if finger and rate_ok:
            self.history.append((t, x[1], y[0, 1], x[0]))
            self.count += 1
            if self.count >= FS and self.count % c.update_samples == 0:
                self.analyze()
        else:
            self.clear()
        reasons = []
        if not finger:
            reasons.append("NO_FINGER")
        if gap:
            reasons.append("DATA_GAP")
        if not rate_ok:
            reasons.append("RX_RATE")
        if jump or self.noisy:
            reasons.append("MOTION")
        if finger and self.bpm is None:
            if self.count < FS:
                reasons.append("WARMUP")
            elif len(self.valleys) <= c.min_intervals:
                reasons.append("INSUFFICIENT_PEAKS")
            if self.count >= FS and self.quality < c.min_quality:
                reasons.append("LOW_SQI")
        if self.bpm is None and not reasons:
            reasons.append("OTHER")
        return dict(bpm_method=self.method, analysis_start=self.analysis_start, analysis_end=self.analysis_end,
                    valid=self.bpm is not None, invalid_reason="|".join(reasons),
                    red_ac=ac[0], ir_ac=ac[1], red_filtered=y[0, 0], ir_filtered=y[0, 1],
                    bpm=self.bpm, ppi_s=self.ppi, signal_quality=self.quality,
                    finger_detected=finger, motion=jump or self.noisy, segment_start=reset)
