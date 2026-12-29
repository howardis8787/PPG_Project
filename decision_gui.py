"""唯讀策略比較視窗。由實驗時鐘更新，並不控制量測或變更實驗條件。"""
from math import ceil
import matplotlib.pyplot as plt

from decision import predict, history, decide, first_target
from recovery_analysis import valid
from ml_models import ENDS
from hybrid_gui import View, GREY, MINT, AMBER, fmt
from strategy import PLAN, best_available
from running8 import RUN_METHOD8, ALL_METHOD8
from pushup8 import plan_for, STATES
from serial_reader import GAP


def label(k,plan=PLAN):
    return f"{k}   {plan[k][1]}  {plan[k][2]} s" if k else "—"


class DecisionView(View):
    def __init__(self, app):
        super().__init__("Phase 5   /   Recovery strategy")
        self.app, self.exp = app, app.exp
        self.running = self.exp.s['method'] in RUN_METHOD8
        self.code = ALL_METHOD8.get(self.exp.s['method'])
        self.plan = plan_for(self.code) if self.code else PLAN
        self.no_history = False
        self.target, self.recovery = 80, 70
        self.forecast, self.error, self.last = {}, '', None
        self.fig.canvas.mpl_connect('close_event', self.closed)
        self.refresh()

    def closed(self, event):
        if getattr(self.app,'decision',None) is self:
            self.app.decision = None

    def toggle_history(self):
        self.no_history = not self.no_history
        self.last = None
        self.refresh()

    def adjust(self, name, step):
        setattr(self, name, max(5, min(100, getattr(self,name)+step)))
        self.refresh()

    def refresh(self, sample_clock=None):
        e = self.exp
        if self.app.exp is not e or e.state == 'ABORTED':
            plt.close(self.fig)
            return
        start = e.times['exercise_end_timestamp']
        # 使用同一輪採樣的時刻，避免加速模擬的繪圖成本被計成斷訊。
        now = self.app.clock() if sample_clock is None else sample_clock
        if e.stop is not None:
            now = e.stop
        elapsed = now-start
        active = e.state == 'RECOVERY'
        weight = self.app.fields.get('weight','')
        fresh = not e.disconnected and e.last_rx is not None and now-e.last_rx <= GAP
        ready = elapsed >= 30 and (not active or (e.rows and e.rows[-1]['estimated_sample_time'] >= start+29.97))
        signature = (bool(ready), active, fresh, weight, self.target, self.recovery, e.end['hr_end'])
        if signature != self.last:
            self.last = signature
            if ready and not self.forecast and not self.error:
                try:
                    self.forecast = predict(e)
                except (ValueError, KeyError, OSError, IndexError, TypeError) as exc:
                    self.error = str(exc)
            self.render(weight, ready, fresh or not active)
        seconds = self.plan[self.pick][2] if self.pick else None
        status = '量測已結束，僅回顧' if not active else f'已休息 {int(elapsed)} 秒'
        if active and seconds:
            status += (f'    距方案結束 {ceil(seconds-elapsed)} 秒' if elapsed < seconds
                       else '    已到計畫時間，未驗證實際表現')
        # 倒數只跟隨原實驗時鐘。暫停、重播、提早停止都不另起計時器。
        if not active:
            countdown = '回顧模式，已停止倒數'
        elif self.eta is None:
            countdown = '無可用倒數'
        elif elapsed < self.eta:
            countdown = f'距預測時點還有 {ceil(self.eta-elapsed)} 秒'
        else:
            countdown = '已到預測時點，請看實測值'
        actual = '目前實測  —'
        if active and fresh and e.rows and self.ratios:
            row = e.rows[-1]
            if valid(row) and 0 <= now-row['estimated_sample_time'] <= GAP and row['analysis_start'] is not None and row['analysis_start'] >= start:
                end = e.end['hr_end']
                pct = 100*(end-row['bpm'])/(end-e.stats['hr_rest'])
                flag = '達標' if pct >= self.recovery else '未達'
                actual = f"目前實測  {row['bpm']:.1f} BPM   {pct:.1f}%  {flag}"
        changed = False
        for artist,value in ((self.clock_label,status),(self.countdown,countdown),(self.actual,actual)):
            if artist.get_text()!=value:
                artist.set_text(value)
                changed=True
        if changed:
            self.fig.canvas.draw_idle()

    def render(self, weight, ready, fresh):
        self.clear()
        e = self.exp
        sim = e.store.simulation
        self.text(.05,.938,'05.1    /    心率目標與休息策略',20,MINT)
        self.text(.95,.938,('SIMULATION   合成訊號，無歷史紀錄' if self.no_history else 'SIMULATION   合成訊號與虛構表現') if sim else
                  ('探索性比較    /    人工實休 120–124 秒，預測點 120 秒' if self.code else 'HARDWARE   實體訊號與人工歷史'),13,AMBER,'right')
        if sim:
            self.button(.38,.914,.17,'恢復示範紀錄' if self.no_history else '模擬新使用者',self.toggle_history,True,.05)
        try:
            if not sim and not self.running and not str(weight).strip():
                raise ValueError("請在 Performance 填寫 Weight，徒手填 0")
            key, summary = history(e, weight)
            context = (f'{key[0]}    /    跑步 60 秒    /    距離保留率' if self.running else
                       f'{key[0]}    /    {key[1]}    /    {key[2]:g} kg')
        except Exception as exc:
            summary, context = {}, '歷史資料不足  '+str(exc)[:58]
        if sim and self.no_history:
            context,summary='DEMO    /    新使用者，無歷史紀錄',{}
        self.text(.05,.865,context,11,GREY)
        self.clock_label = self.text(.95,.865,'',12,MINT,'right')
        for x,name,title in [(.05,'target','表現保留率'),(.53,'recovery','心率恢復比例')]:
            self.text(x,.779,f'{title}   ≥   {getattr(self,name)}%',15)
            for i,step in enumerate((-5,5)):
                self.button(x+.235+.085*i,.753,.075,f'{step:+d} %',
                            lambda n=name,s=step:self.adjust(n,s))
        if self.code:
            self.text(.46,.865,'肌酸補充 '+STATES[self.code[0]],11,AMBER)
        rest, end = e.stats.get('hr_rest'), e.end['hr_end']
        f = self.forecast if fresh else {}
        base,self.pick,ratios,reason = decide(summary,rest,end,f,self.target,self.recovery,self.plan)
        if not fresh:
            reason = '接收中斷，心率預測暫停'
        elif not ready:
            reason = '需要運動結束後前 30 秒完整 PPG'
        elif self.error:
            reason = self.error
        self.ratios = ratios
        self.eta = first_target(ratios,self.recovery)
        if self.eta is not None:
            headline = f'最早預測達標點   第 {self.eta} 秒'
        elif ratios:
            headline = '四個預測時點均未達標'
        else:
            headline = '暫無心率達標預測'
        self.display_forecast = f
        self.ml_status = headline if ratios else reason
        self.text(.05,.688,headline,16,MINT if self.eta else AMBER)
        self.countdown=self.text(.375,.688,'',14,AMBER)
        self.actual=self.text(.95,.688,'',12,'white','right')
        detail = f'Ridge   基準 {fmt(rest)}   終點 {fmt(end)} BPM'
        if ratios:
            limit = end-(end-rest)*self.recovery/100
            detail += f'      目標心率 ≤ {limit:.1f} BPM'
            if self.eta and self.eta > e.s['recovery_s']:
                detail += f"      超出原定量測 {self.eta-e.s['recovery_s']} 秒，不自動延長"
            elif self.eta is None:
                detail += '      超過 150 秒無預測'
            elif any(ratios[t]<self.recovery for t in ENDS if t>self.eta):
                detail += '      後續預測有回落，未持續達標'
        self.text(.05,.632,detail,11,GREY)
        for i,t in enumerate(ENDS):
            x = .05+i*.235
            self.text(x,.572,f'{t} 秒     {fmt(f.get(t))} BPM',13,MINT if t==self.eta else 'white')
            self.text(x,.532,f'預測恢復   {fmt(ratios.get(t))} %',11,GREY)
        if not summary:
            self.text(.05,.45,'新使用者也能查看心率預測',15,MINT)
            self.text(.05,.38,'休息方式需要同一人的歷史表現。缺少紀錄時，不會代入其他人的表現。',12,GREY)
            self.text(.05,.32,'倒數依第 30 秒的預測計算。若實測值與預測不同，請以目前有效的實測值判讀心率。',11,GREY)
        top,note = best_available(summary,self.plan)
        for i,k in enumerate(self.plan if summary else ()):

            y = .465-i*.046
            v = summary.get(k)
            r = ratios.get(self.plan[k][2])
            self.text(.05,y,label(k,self.plan),12,MINT if k==top else 'white')
            self.text(.32,y,f"歷史保留率   {v['retention']:.1f}%    (n={v['n']})" if v else '缺少歷史',11)
            self.text(.62,y,'表現  '+('—' if not v else '達標' if v['retention']>=self.target else '未達'),11)
            self.text(.80,y,'心率  '+('—' if r is None else '預測達標' if r>=self.recovery else '預測未達'),11)
        if top:
            self.text(.05,.245,'推薦方式    '+self.plan[top][1],15,MINT)
            self.text(.35,.245,note,12,GREY)
            if not self.code and ready and fresh and not self.error and ratios:
                reason = '舊版雙門檻比較：'+label(self.pick,self.plan)
            elif self.code and ratios:
                reason = '表現與心率門檻僅供對照，推薦依同一肌酸狀態下的歷史保留率。'
        if ratios and not summary:
            reason = '沒有可比的個人紀錄，僅提供心率時間預測。'
        self.text(.05,.177,reason[:84],12,AMBER)
        self.text(.05,.102,'第 30 秒固定預測四個時點，各策略共用同一條曲線。最早達標點不代表精確跨越時間或最佳休息長度。',11,GREY)
        self.text(.05,.052,'共用心率模型，跨裝置與個別運動尚未驗證。倒數不表示下一組表現或運動安全。',11,GREY)
        self.fig.canvas.draw_idle()
