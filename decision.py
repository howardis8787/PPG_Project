"""Phase 5 研究原型。公開資料只訓練心率模型，歷史表現只供策略比較。"""
from functools import lru_cache
import math

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ml_models import examples, INPUT, ENDS
from ml_pipeline import latest
from ml_signals import pulse_window
from recovery_analysis import quality
from running8 import RUN_METHOD8, SPORT, read_running
from pushup8 import METHOD8, plan_for, read8, summary8, REST
from strategy import PLAN, best_available, choose, compare, read_history, Trial


@lru_cache(maxsize=1)
def fit_public():
    report = latest()
    if report is None:
        raise ValueError("缺少公開資料報告，請先執行 ml_pipeline.py")
    samples = examples(report[0][0])
    models = {}
    # 部署用全資料重擬合，不能拿這些預測回報交叉驗證分數。
    for t in ENDS:
        train = samples.dropna(subset=[f'y{t}'])
        if train.subject.nunique() < 4:
            raise ValueError("公開訓練資料不足")
        x = train[INPUT].to_numpy()
        model = make_pipeline(StandardScaler(), Ridge(alpha=5))
        model.fit(x, train[f'y{t}'])
        models[t] = model, x.min(axis=0), x.max(axis=0)
    return models


# 50 Hz 串列樣本時間容許短暫抖動。視窗覆蓋、有效比例與中斷另行檢查。
MAX_INTERVAL = .080


def prediction_inputs(exp):
    start = exp.times['exercise_end_timestamp']
    rest = exp.stats.get('hr_rest')
    if rest is None:
        raise ValueError("缺少有效基準心率")
    source = 'simulation' if exp.store.simulation else 'hardware'
    features = [rest]
    for sec in (0, 10, 20):
        lo = start + sec
        rows = [r for r in exp.rows if lo <= r['estimated_sample_time'] < lo+10]
        if any(r['source'] != source for r in rows):
            raise ValueError("來源不符，拒絕重建或混合訊號")
        q = quality(rows, lo, lo+10)
        times = np.array([r['estimated_sample_time'] for r in rows])
        if (not 490 <= len(rows) <= 510 or q['valid_ratio'] < .70 or q['data_gap_count']
                or np.diff(times).min() <= 0 or np.diff(times).max() > MAX_INTERVAL
                or times[0]-lo > .05 or lo+10-times[-1] > .05):
            raise ValueError(f"{sec}–{sec+10} 秒訊號中斷、頻率或品質不足")
        pair = np.array([(r['red_raw'], r['ir_raw']) for r in rows], dtype=float)
        bpm = pulse_window(pair)['valley']
        if not math.isfinite(bpm):
            raise ValueError(f"{sec}–{sec+10} 秒波谷不足")
        features.append(bpm)
    return np.asarray(features)


def predict(exp):
    return ridge_prediction(prediction_inputs(exp))


def ridge_prediction(x):
    result = {}
    for t, (model, low, high) in fit_public().items():
        if not np.isfinite(x).all() or (x < low).any() or (x > high).any():
            raise ValueError("輸入超出公開訓練資料範圍")
        result[t] = float(model.predict(x[None, :])[0])
    return result


def history(exp, weight):
    method = getattr(exp,'s',{}).get('method')
    if method in RUN_METHOD8:
        code = RUN_METHOD8[method]
        if exp.store.simulation:
            key = ('DEMO',SPORT,0)
            rows = [Trial(k,key,k,REST,250,n,None,'simulation')
                    for k,n in zip(plan_for(code),(205,215,225,210))]
        else:
            key = (exp.s['participant_id'],SPORT,0)
            rows,_ = read_running()
        return key,compare(rows,key,plan_for(code))
    code = METHOD8.get(method)
    if code:
        if exp.store.simulation:
            key = ('DEMO','伏地挺身',0)
            rows = [Trial(k,key,k,REST,20,n,None,'') for k,n in zip(plan_for(code),(16,18,17,15))]
        else:
            if float(weight)!=0 or exp.s['exercise_type']!='pushup':
                raise ValueError('限徒手伏地挺身，Weight 填 0')
            key = (exp.s['participant_id'],'伏地挺身',0)
            rows,_ = read8()
        return key, summary8(rows,key[0],code)
    if exp.store.simulation:
        # 獨立示範，不查詢任何真人工作簿。
        key = ('DEMO', '模擬動作', 0)
        rows = [Trial(code, key, code, PLAN[code][2], 20, reps, None, '')
                for code, reps in zip('ABC', (15, 18, 17))]
    else:
        name = exp.s['exercise_type'].lower()
        name = {'curl':'啞鈴彎舉', 'pushup':'伏地挺身'}.get(name, name)
        if exp.s['mode'] != 'Fitness' or name not in ('啞鈴彎舉','伏地挺身'):
            raise ValueError("限 Fitness，動作請填 curl 或 pushup")
        key = (exp.s['participant_id'], name, float(weight))
        rows, _ = read_history()
    return key, compare(rows, key)


def decide(summary, rest, end, forecast, target=80, recovery=70, plan=PLAN):
    """先比較歷史，再依各策略對應時點篩選。缺值時不退回單門檻。"""
    if not (0 < target <= 100 and 0 < recovery <= 100):
        raise ValueError("門檻須介於 1 至 100")
    # 八條件同為 120 秒，心率達標與歷史排名分開處理。
    ranked = plan != PLAN
    base, reason = best_available(summary, plan) if ranked else choose(summary, target, plan)
    fallback = base if ranked else None
    if rest is None or end is None or not (40 <= rest < end <= 210) or end-rest < 10:
        return base, fallback, {}, "缺少同步終點心率或與基準差距不足 10 BPM"
    if any(t not in forecast or forecast[t] is None or not 40 <= forecast[t] <= 210 for t in ENDS):
        return base, fallback, {}, "心率預測不足"
    ratios = {t:100*(end-forecast[t])/(end-rest) for t in ENDS}
    if ranked or base is None:
        return base, fallback, ratios, reason
    passed = [k for k,v in summary.items() if v['retention'] >= target
              and ratios[v['planned']] >= recovery]
    if not passed:
        return base, None, ratios, "沒有策略同時達標"
    pick = min(passed, key=lambda k:(summary[k]['planned'], -summary[k]['retention'], k))
    return base, pick, ratios, "雙門檻達標，先選較短時間，再比歷史保留率"


def first_target(ratios, threshold):
    """只找模型實際輸出的第一個達標窗末，不假設曲線單調或外推。"""
    if not 0 < threshold <= 100:
        raise ValueError('心率目標須大於 0 且不超過 100%')
    if any(t not in ratios or ratios[t] is None or not math.isfinite(ratios[t]) for t in ENDS):
        return None
    return next((t for t in ENDS if ratios[t] >= threshold), None)
