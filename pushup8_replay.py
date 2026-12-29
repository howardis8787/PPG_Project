"""八條件的本機補充回放。按鈕時間只用來切窗，不當作真正運動終點。"""
from pathlib import Path
from functools import lru_cache
from ml_models import exponential, examples, INPUT, RandomForestRegressor
from ml_pipeline import latest
from types import SimpleNamespace
import json

import pandas as pd
import matplotlib.pyplot as plt
from decision import prediction_inputs, ridge_prediction, quality, pulse_window, MAX_INTERVAL, ENDS, decide, first_target
from hybrid_gui import View, MINT, AMBER, GREY
from pushup8 import STATES, PLAN8, plan_for, read8, summary8
from strategy import best_available, compare
from running8 import SPORT, RUN_METHOD8, read_running
from pushup8 import METHOD8

ROOT = Path(__file__).resolve().parent
LINK = ROOT / 'outputs/pushup8_confirmed/replay.json'


def records(sport=None, pid=None):
    """掃描實體紀錄，保留早期手動確認的 N2 對照，不要求 summary。"""
    legacy = {r['folder']:r for r in json.loads(LINK.read_text())} if LINK.exists() else {}
    items = []
    for group, mapping in [('running', RUN_METHOD8), ('fitness', METHOD8)]:
        if sport and sport != group:
            continue
        base = ROOT/'data'/group
        for path in base.glob('*/session_*/*/metadata.json'):
            folder = path.parent
            try:
                meta = json.loads(path.read_text())
                settings = meta['settings']
                person = settings['participant_id']
                if meta['source'] != 'hardware' or (pid and pid != person):
                    continue
                rel = folder.relative_to(base).as_posix()
                code = mapping.get(settings['method'])
                if code:
                    spec = dict(folder=rel, pid=person, state=code[0],
                                method=code+' '+PLAN8[code][1], unknown=False)
                elif group=='fitness' and rel in legacy:
                    spec = dict(legacy[rel])
                else:
                    continue
                events = pd.read_csv(folder/'events.csv')
                if not events.event.eq('End Exercise / Start Recovery').any():
                    continue
                status = '已儲存' if events.state.iloc[-1]=='COMPLETED' else '未完成儲存'
                items.append(dict(spec,group=group,created=meta['created'],status=status))
            except (OSError, ValueError, KeyError, IndexError, AttributeError):
                continue
    return sorted(items,key=lambda r:r['created'],reverse=True)


MODELS = ('Exponential', 'Ridge', 'Random Forest', 'Persistence')


@lru_cache(maxsize=1)
def forests():
    # 與公開資料比較頁相同設定，僅用公開樣本擬合，不讀取本次後段心率。
    report = latest()
    if report is None:
        raise ValueError('缺少公開資料報告')
    samples = examples(report[0][0])
    result = {}
    for t in ENDS:
        tr = samples.dropna(subset=[f'y{t}'])
        if tr.subject.nunique()<4:
            raise ValueError('公開訓練資料不足')
        model = RandomForestRegressor(n_estimators=100,min_samples_leaf=5,random_state=42)
        result[t] = model.fit(tr[INPUT].to_numpy(),tr[f'y{t}'])
    return result


def replay_prediction(exp, model):
    x = prediction_inputs(exp)
    if model == 'Exponential':
        return dict(zip(ENDS, exponential(x)))
    if model == 'Persistence':
        return dict.fromkeys(ENDS, x[-1])
    if model == 'Random Forest':
        return {t:float(m.predict(x[None,:])[0]) for t,m in forests().items()}
    if model == 'Ridge':
        return ridge_prediction(x)
    raise ValueError('未知模型')


def load(spec, model='Ridge'):
    spec = dict(spec)
    folder = ROOT/'data'/spec['group']/spec['folder']
    meta = json.loads((folder/'metadata.json').read_text())
    pid = meta['settings']['participant_id']
    if (pid != spec['pid'] or meta['source'] != 'hardware'
            or meta['experiment_id'] != folder.name
            or meta['settings']['exercise_type'].replace(' ', '') != ('running' if spec['group']=='running' else 'pushup')):
        raise ValueError('來源或身分不符')
    events = pd.read_csv(folder/'events.csv')
    zero = events.loc[events.event == 'End Exercise / Start Recovery','timestamp'].item()
    live = pd.read_csv(folder/'live_recovery.csv')
    rest = live.hr_rest.dropna().unique().item()
    last = live.iloc[-1]
    spec['end'] = None
    if not spec['unknown'] and last.hr_end_source in ('Continuous PPG','External Reference') and pd.notna(last.hr_end):
        spec['end'] = float(last.hr_end)
    raw = pd.read_csv(folder/'raw_ppg.csv')
    if not raw.source.eq('hardware').all():
        raise ValueError('非純硬體紀錄')
    elapsed = raw.estimated_sample_time - zero
    exp = SimpleNamespace(times={'exercise_end_timestamp':zero}, stats={'hr_rest':rest},
                          rows=raw[elapsed < 30].to_dict('records'),
                          store=SimpleNamespace(simulation=False))
    # 僅提供前 30 秒給既有模型，不補登 HR_end。
    try:
        forecast = replay_prediction(exp, model)
    except ValueError as exc:
        forecast = {}
        spec['error'] = str(exc)
        for start in (0,10,20):
            if str(exc).startswith(f'{start}–{start+10} 秒'):
                w=raw[(elapsed>=start)&(elapsed<start+10)]
                if len(w)>1:
                    stats=quality(w.to_dict('records'),zero+start,zero+start+10)
                    gap=w.estimated_sample_time.diff().max()*1000
                    if stats['valid_ratio'] < .7:
                        spec['error']=f"{start}–{start+10} 秒有效比例 {stats['valid_ratio']:.1%}，低於 70%"
                    elif gap>MAX_INTERVAL*1000:
                        spec['error']=f'{start}–{start+10} 秒最大樣本間隔 {gap:.2f} ms，超過 {MAX_INTERVAL*1000:g} ms'

    observed = {}
    errors = []
    for t in ENDS:
        w = raw[(elapsed >= t-10) & (elapsed < t)]
        q = quality(w.to_dict('records'), zero+t-10, zero+t) if len(w) else None
        if len(w) == 0:
            value = '未記錄'
        elif q['valid_ratio'] < .7 or q['data_gap_count'] or not 490 <= len(w) <= 510:
            value = '品質不足'
        else:
            bpm = pulse_window(w[['red_raw','ir_raw']].values)['valley']
            if t in forecast and pd.notna(bpm):
                errors.append(abs(forecast[t]-bpm))
            value = '波谷不足' if pd.isna(bpm) else f'{bpm:.2f} BPM'
        observed[t] = value
    spec["errors"] = errors
    return spec, meta['created'][:10], rest, elapsed, raw, forecast, observed


class Replay(View):
    def __init__(self, sport=None, pid=None):
        super().__init__('ML / Strategy   ·   History')
        self.sport,self.pid = sport,pid
        self.refresh()

    def refresh(self):
        self.items = records(self.sport,self.pid)
        self.select(0)

    def select(self, index, model=None):
        self.clear()
        self.button(.85,.915,.10,'重新讀取',self.refresh)
        if not self.items:
            self.text(.06,.7,'查無進入恢復階段的八條件實體紀錄。',14,AMBER)
            self.fig.canvas.draw_idle()
            return
        self.index=index%len(self.items)
        item=self.items[self.index]
        self.button(.58,.915,.09,'較新',lambda:self.select(self.index-1))
        self.text(.715,.94,f'{self.index+1} / {len(self.items)}',11,GREY,'center')
        self.button(.76,.915,.08,'較舊',lambda:self.select(self.index+1))
        sport = '跑步' if item['group']=='running' else '伏地挺身'
        self.text(.055,.94,f"{item['pid']}   {sport}   {item['created'][:16].replace('T',' ')}   {item['status']}",15,MINT)
        try:
            self.model = model or 'Ridge'
            for j,name in enumerate(MODELS):
                self.button(.06+j*.136,.826,.13,name,lambda name=name:self.select(self.index,name),self.model==name,.051)
            self.render(*load(item,self.model))
        except Exception as exc:
            self.text(.05,.06,'無法完整載入回放   '+str(exc)[:90],12,AMBER)

        self.fig.canvas.draw_idle()

    def render(self, spec, date, rest, elapsed, raw, forecast, observed):
        pid = spec['pid']
        state = spec.get('state')
        running = spec['group']=='running'
        self.text(.06,.894,f"基線 {rest:.1f} BPM    /    按 Recovery 後前 30 秒輸入    /    本次休息方式：{spec.get('method') or '未確認'}",12,GREY)
        ax = self.fig.add_axes([.075,.51,.51,.292],facecolor='#132c42')
        ax.plot(elapsed,raw.bpm.where(raw.valid & (elapsed>=0)),color=MINT,label='Recorded PPG')
        ax.plot(list(forecast),list(forecast.values()),'--s',color='#ff87b1',label=self.model,zorder=5)
        ax.set(xlim=(0,155),xlabel='Seconds after Recovery button',ylabel='BPM')
        ax.tick_params(colors=GREY)
        ax.xaxis.label.set_color(GREY)
        ax.yaxis.label.set_color(GREY)
        ax.legend()
        errors = spec['errors']
        score = f'MAE  {sum(errors)/len(errors):.2f} BPM   ·   {len(errors)} 個 PPG 對照點' if errors else '無有效配對'
        self.text(.625,.852,score,12,AMBER)
        self.text(.625,.80,'窗末       模型預測         PPG 波谷法',13,MINT)
        for i,t in enumerate(ENDS):
            estimate = f"{forecast[t]:.2f} BPM" if t in forecast else "—"
            for x,v in zip([.625,.705,.83],[f'{t} 秒',estimate,observed[t]]):
                self.text(x,.735-i*.058,v,12)
        self.text(.625,.49,'右表使用各時點前 10 秒的原始波形',11,GREY)
        self.text(.06,.415,'歷史休息方式參考    /    同一人、同一補充狀態，依最高保留率排序    ·    本次未列入統計',13,MINT)
        try:
            rows,_ = read_running() if running else read8()
        except (OSError, ValueError, KeyError) as exc:
            rows=[]
            self.text(.38,.215,str(exc)[:47],10,AMBER)
        for j,s in enumerate([state] if state else STATES):
            y=.35-j*.105
            plan=plan_for(s)
            history=compare(rows,(pid,SPORT,0),plan) if running else summary8(rows,pid,s)
            pick,reason=best_available(history,plan)
            self.text(.06,y,'肌酸補充：'+STATES[s],12)
            for i,(k,(_,method,_)) in enumerate(plan.items()):
                value = f"{history[k]['retention']:.1f}%" if k in history else '—'
                self.text(.21+i*.135,y,method+' '+value,11,MINT if pick==k else GREY)
            self.text(.06,.29,reason,12,GREY)
        # 已停止的量測僅回顧當時可用的資料，不啟動新倒數。
        _,pick,ratios,why = decide(history,rest,spec['end'],forecast,plan=plan)
        eta = first_target(ratios,70) if ratios else None
        info = spec.get('error') or why
        if ratios:
            info = f"120 秒預測恢復 {ratios[120]:.1f}%    /    " + (f"最早達 70% 的預測點 {eta} 秒" if eta else "四點均未達 70%")
        elif spec['end'] is None:
            info = (spec.get('error','')+'   缺可信運動終點，無恢復倒數').strip()
        self.text(.06,.215,'推薦休息方式    '+(plan[pick][1] if pick else '尚無歷史資料'),14,AMBER)
        self.text(.06,.15,info,12,GREY)
        self.text(.06,.075,'離線重算，虛線連接四個預測點。對照為 PPG，非 ECG。切換模型不改變歷史排名。',11,GREY)


if __name__ == '__main__':
    view = Replay()
    plt.show()
