"""唯讀 Excel 的八條件檢視，缺少條件時仍可查看個別紀錄。"""
import matplotlib.pyplot as plt
from hybrid_gui import View, MINT, AMBER, GREY
from pushup8 import read8, plan_for, STATES
from strategy import best_available, compare
from running8 import read_running, SPORT
from pushup8_replay import Replay


class Pushups(View):
    def __init__(self):
        super().__init__('Exercise history   /   4 x 2')
        self.running = False
        self.strict = False
        self.person = 1
        self.refresh()

    def replay(self):
        if getattr(self, 'popup', None) and plt.fignum_exists(self.popup.fig.number):
            plt.close(self.popup.fig)
        self.popup = Replay('running' if self.running else 'fitness', f'P00{self.person}')
        self.popup.fig.show()

    def switch(self):
        self.strict = not self.strict
        self.refresh()

    def move(self, step):
        self.person = (self.person-1+step)%5+1
        self.refresh()

    def select(self, running):
        self.running = running
        self.refresh()

    def refresh(self):
        self.clear()
        pid = f'P00{self.person}'
        sport = SPORT if self.running else '伏地挺身'
        unit = 'm' if self.running else '下'
        self.text(.05,.931,'八條件實驗比較',19,MINT)
        for i,name in enumerate(['伏地挺身','跑步']):
            self.button(.31+i*.145,.899,.137,name,lambda i=i:self.select(bool(i)),self.running==bool(i),.064)
        self.button(.685,.901,.15,'全部實休' if self.strict else '只看 120 秒',self.switch,self.strict,.06)
        self.button(.845,.901,.105,'重新讀取',self.refresh,False,.06)
        self.button(.05,.795,.095,'上一位',lambda:self.move(-1))
        self.text(.196,.82,pid,15,MINT,'center')
        self.button(.247,.795,.095,'下一位',lambda:self.move(1))
        self.button(.67,.06,.28,'ML / Strategy  ·  歷史回放',self.replay,True,.063)
        try:
            rows,errors=(read_running if self.running else read8)(strict=self.strict)
        except Exception as exc:
            self.text(.05,.62,'無法讀取資料   '+str(exc)[:80],12,AMBER)
        else:
            metric='60 秒跑步距離' if self.running else '徒手伏地挺身次數'
            interval='120 秒' if self.strict else '120–124 秒'
            self.text(.395,.82,f'人工實測   /   {metric}   /   休息 {interval}   /   全表納入 {len(rows)} 筆',12,GREY)
            for j,(state,name) in enumerate(STATES.items()):
                x=.05+j*.478
                plan=plan_for(state)
                summary=compare(rows,(pid,sport,0),plan)
                pick,reason=best_available(summary,plan)
                self.text(x,.715,'肌酸補充   '+name,15,MINT)
                for dx,title in zip([0,.117,.22,.33],['休息方式',f'前 / 後 ({unit})','實休','保留率']):
                    self.text(x+dx,.65,title,11,GREY)
                for i,(code,(_,method,_)) in enumerate(plan.items()):
                    y=.584-i*.076
                    self.text(x,y,f'{code}   {method}',13)
                    if code not in summary:
                        self.text(x+.117,y,'無符合紀錄',11,GREY)
                        continue
                    v=summary[code]
                    r=v['rows'][0]
                    self.text(x+.117,y,f'{r.first:g} / {r.second:g}',12)
                    self.text(x+.22,y,f'{r.seconds:g} 秒',12)
                    self.text(x+.33,y,f"{v['retention']:.1f}%",14,MINT if code==pick else 'white')
                self.text(x,.258,'推薦   '+plan[pick][1] if pick else reason,12,AMBER)
                if pick:
                    self.text(x,.216,reason,10,GREY)
            self.text(.05,.153,'保留率 = 後組 ÷ 前組。依已有紀錄最高保留率推薦，同分先列代碼較小者。僅供歷史比較。',11,GREY)
            self.text(.05,.092,f'未納入 {len(errors)} 筆   '+'   '.join(f'第 {i} 列 {msg}' for i,msg in errors[:2]),10,GREY)
        self.fig.canvas.draw_idle()


if __name__=='__main__':
    view=Pushups()
    plt.show()
