"""依 monotonic 時間分析，缺口不補點，保留估計器的因果視窗。"""
from statistics import mean, median, pstdev

import numpy as np

from serial_reader import FS, GAP
from signal_processing import Config

C = Config()
FRESH = (C.update_samples+C.freshness_margin)/FS
REASONS = ("NO_FINGER","LOW_SQI","MOTION","INSUFFICIENT_PEAKS","DATA_GAP","DISCONNECTED","WARMUP","OTHER","RX_RATE")
TARGETS = (30, 60, 90, 120, 180)


def valid(r):
    return (r["bpm"] is not None and C.min_bpm <= r["bpm"] <= C.max_bpm
            and r["signal_quality"] >= C.min_quality and r["finger_detected"]
            and not r["motion"] and not r["gap"] and r["analysis_end"] is not None
            and 0 <= r["estimated_sample_time"] - r["analysis_end"] <= FRESH)


def reasons(r):
    flags = set(filter(None, r.get("invalid_reason","").split("|")))
    if not r["finger_detected"]:
        flags.add("NO_FINGER")
    if r["motion"]:
        flags.add("MOTION")
    if r["gap"]:
        flags.add("DATA_GAP")
    if not flags and r["signal_quality"] < C.min_quality:
        flags.add("LOW_SQI")
    return flags or {"OTHER"}


def quality(rows, start, end, diagnostics=None, outages=()):
    # 時間積分依實際樣本間距，與 GUI 刷新無關。斷流時不延用前一筆 BPM。
    total = max(0.,end-start)
    ok = motion = missing = longest = 0.
    last_good = prev = start
    gaps = 0
    def invalid(a,b,flags):
        if diagnostics is None or b <= a:
            return
        for key in flags:
            diagnostics[key] += b-a
        if "DATA_GAP" in flags and "DISCONNECTED" not in flags:
            for lo,hi in outages:
                diagnostics["DISCONNECTED"] += max(0.,min(b,hi)-max(a,lo))

    first = min(end, rows[0]["estimated_sample_time"]) if rows else end
    invalid(start,first,["DATA_GAP" if first-start>GAP else "OTHER"])
    for i, r in enumerate(rows):
        t = r["estimated_sample_time"]
        if t >= end:
            break
        following = min(end, rows[i+1]["estimated_sample_time"]) if i+1 < len(rows) else end
        if t-prev > GAP or r["gap"]:
            gaps += 1
        prev = t
        a = max(start,t)
        b = min(following,t+1/FS) if following-t > GAP else following
        invalid(b,following,["DATA_GAP"])
        dt = max(0.,b-a)
        if valid(r):
            # 相同分析結果可跨多個樣本，超過新鮮期限後不再給分。
            until = min(b,r["analysis_end"]+FRESH)
            if until > a:
                ok += until-a
                longest = max(longest,a-last_good)
                last_good = until
            invalid(max(a,until),b,["OTHER"])
        elif diagnostics is not None:
            invalid(a,b,reasons(r))
        motion += dt*r["motion"]
        missing += dt*(not r["finger_detected"])
    ratio = min(1., ok/total) if total > 0 else 0.
    return dict(valid_ratio=ratio, invalid_ratio=1-ratio, invalid_duration=max(0., total-ok),
                longest_invalid_duration=max(longest, end-last_good), motion_duration=motion,
                finger_missing_duration=missing, data_gap_count=gaps+int(end-prev > GAP),
                mean_sqi=mean(float(r["signal_quality"]) for r in rows) if rows else None)


def estimates(rows, a, b):
    # 同一個分析結果會重複輸出多筆，統計只取一次。
    return list({r["analysis_end"]: r for r in rows if valid(r)
                 and a <= r["analysis_end"] <= b}.values())


def baseline_segments(segments, required_s, outages=()):
    # 各次延長獨立積分，排除等待操作與重新暖機的時間。
    counts = dict.fromkeys(REASONS,0.)
    elapsed = good = 0.
    points = []
    for rows,start,end in segments:
        q = quality(rows,start,end,counts,outages)
        elapsed += end-start
        good += end-start-q["invalid_duration"]
        points.extend(estimates(rows,start,end))
    ratio = good/elapsed if elapsed else 0.
    values = [r["bpm"] for r in points]
    stats = dict(baseline_valid_ratio=ratio, baseline_mean_hr=mean(values) if values else None,
                 baseline_median_hr=median(values) if values else None,
                 baseline_std_hr=pstdev(values) if values else None,
                 baseline_mean_sqi=mean(float(r["signal_quality"]) for r in points) if points else None,
                 hr_rest=median(values) if values and ratio+1e-12 >= C.baseline_ratio else None)
    return stats, dict(valid_s=good, invalid_s=elapsed-good, required_s=required_s*C.baseline_ratio,
                       elapsed_s=elapsed, reasons=counts)


def baseline(rows,start,end):
    return baseline_segments([(rows,start,end)],end-start)[0]


def endpoint(rows, end, external=None):
    out = dict(hr_end=None, hr_end_source="Missing", hr_end_timestamp=None,
               hr_end_window_start=None, hr_end_window_end=None, hr_end_confidence="Unavailable")
    if external is not None:
        out.update(hr_end=external, hr_end_source="External Reference", hr_end_timestamp=end,
                   hr_end_confidence="Manual, synchronized by operator")
    else:
        tail = [r for r in rows if end-C.end_window <= r["estimated_sample_time"] <= end]
        pts = estimates(tail, end-C.end_window, end)
        if (pts and end-pts[-1]["analysis_end"] <= GAP and all(map(valid, tail))
                and quality(tail, end-C.end_window, end)["valid_ratio"] >= C.coverage
                and pts[0]["analysis_end"] <= end-C.end_window+GAP
                and all(b["analysis_end"]-a["analysis_end"] <= GAP for a,b in zip(pts, pts[1:]))):
            out.update(hr_end=median(r["bpm"] for r in pts), hr_end_source="Continuous PPG",
                       hr_end_timestamp=pts[-1]["analysis_end"], hr_end_window_start=pts[0]["analysis_start"],
                       hr_end_window_end=pts[-1]["analysis_end"],
                       hr_end_confidence=f'min SQI {min(r["signal_quality"] for r in pts):.3f}')
    return out


def recovery(rows, start, end, rest, peak):
    out = quality(rows, start, end)
    points = estimates(rows, start, end)
    values = [r["bpm"] for r in points]
    first = points[0]["analysis_end"] if points else None
    contact = next((r["estimated_sample_time"] for r in rows if r["finger_detected"]), None)
    out.update(recovery_elapsed_s=end-start, finger_contact_timestamp=contact, first_valid_hr_timestamp=first,
               recovery_latency=first-start if points else None, hr_first_valid=values[0] if points else None,
               mean_hr=mean(values) if values else None, minimum_hr=min(values, default=None),
               maximum_hr=max(values, default=None), recovery_slope=None)
    if len(points)>1 and points[-1]["analysis_end"]-first >= C.min_span and out["valid_ratio"] >= C.coverage:
        out["recovery_slope"] = float(np.polyfit([r["analysis_end"]-start for r in points], values, 1)[0])
    for n in TARGETS:
        a, b = max(start, start+n-C.half_window), min(end, start+n+C.half_window)
        pts = [r for r in points if a <= r["analysis_end"] <= b] if end-start >= n else []
        hr = None
        if pts:
            times = [r["analysis_end"] for r in pts]
            # 要求足夠涵蓋且靠近目標，拒絕跨斷流的中位數。
            if (times[-1]-times[0] >= C.min_span and min(abs(t-start-n) for t in times) <= GAP
                    and max(np.diff(times), default=0) <= GAP
                    and len(times)*C.update_samples/FS >= C.coverage*(b-a)):
                hr = median(r["bpm"] for r in pts)
        diff = peak-hr if hr is not None and peak is not None else None
        out[f"hr{n}"] = hr
        out[f"hrr{n}"] = diff
        out[f"normalized{n}"] = 100*diff/(peak-rest) if diff is not None and rest and peak-rest >= C.min_delta else None
        out[f"relative{n}"] = values[0]-hr if hr is not None else None
        for field, value in (("from", pts[0]["analysis_end"] if pts else None),
                             ("to", pts[-1]["analysis_end"] if pts else None),
                             ("analysis_start", pts[0]["analysis_start"] if pts else None)):
            out[f"hr{n}_{field}"] = value
    return out
