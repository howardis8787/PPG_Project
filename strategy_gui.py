"""個人歷史休息策略比較。可獨立啟動，不開 Serial 或載入生理模型。"""
import argparse
from pathlib import Path
from zipfile import BadZipFile

import matplotlib.pyplot as plt
from matplotlib.widgets import Button

from portable import chinese_font
from strategy import DEFAULT, PLAN, read_history, compare, choose, export

FONT=chinese_font()
BG='#091522'
TEAL='#5ce3ce'
LIGHT='#b0c6da'
GOLD='#ffce80'


class Dashboard:
    def __init__(self,path=DEFAULT):
        self.path=path
        self.fig=plt.figure(figsize=(13,7.6),facecolor=BG)
        self.fig.canvas.manager.set_window_title('Fitness   /   歷史休息策略')
        self.buttons=[]
        self.target=80
        self.short=False
        self.key=None
        self.reload()

    def reload(self):
        self.message=''
        self.records,self.excluded=[],[]
        try:
            self.records,self.excluded=read_history(self.path)
        except (OSError,ValueError,BadZipFile,KeyError) as exc:
            self.message='請將三天正式實驗表放到 outputs/fitness3d，再按重新讀取' if isinstance(exc,FileNotFoundError) else str(exc)
        self.keys=sorted({r.key for r in self.records})
        if self.key not in self.keys:
            self.key=self.keys[0] if self.keys else None
        self.draw()

    def text(self,x,y,value,size=11,color='white',align='left'):
        self.fig.text(x,y,value,fontsize=size,fontproperties=FONT,color=color,ha=align,va='center',parse_math=False)

    def button(self,x,y,w,label,fn,active=False):
        b=Button(self.fig.add_axes([x,y,w,.053]),label,color='#10786e' if active else '#20374c',hovercolor='#315873')
        b.label.set_fontproperties(FONT)
        b.label.set_color('white')
        b.on_clicked(lambda _:fn())
        self.buttons.append(b)

    def select(self,key):
        self.key=key
        self.message=''
        self.draw()

    def set_mode(self,short,step=0):
        self.short=short
        self.target=min(100,max(5,self.target+step))
        self.select(self.key)

    def save(self):
        try:
            self.message='已匯出全員表現優先比較至 exports/'+export(self.records,self.excluded).name
        except OSError as exc:
            self.message=str(exc)
        self.draw()

    def draw(self):
        for b in self.buttons:
            b.disconnect_events()
        self.buttons.clear()
        self.fig.clear()
        self.text(.045,.94,'Fitness   /   個人休息策略',19,TEAL)
        self.text(.36,.938,f'人工紀錄    {len(self.records)} 筆可用   /   排除 {len(self.excluded)} 筆',11,LIGHT)
        self.button(.68,.915,.12,'重新讀取',self.reload)
        if not self.key:
            self.text(.05,.60,self.message[:82] or '沒有可比較的已完成紀錄',13,GOLD)
            self.text(.05,.49,self.path.name,11,LIGHT)
            for i,(row,why) in enumerate(self.excluded[:5]):
                self.text(.05,.41-i*.055,f'第 {row} 列   {why}')
            self.fig.canvas.draw_idle()
            return
        self.button(.81,.915,.15,'匯出全員比較',self.save)
        person,exercise,kg=self.key
        people=sorted({k[0] for k in self.keys})
        def switch():
            p=people[(people.index(person)+1)%len(people)]
            choices=[k for k in self.keys if k[0]==p]
            self.select(next((k for k in choices if k[1]==exercise),choices[0]))
        choices=[k for k in self.keys if k[0]==person]
        self.button(.045,.818,.115,person+'   切換',switch)
        self.button(.17,.818,.215,f'{exercise}   {kg:g} kg   切換',
                    lambda:self.select(choices[(choices.index(self.key)+1)%len(choices)]))
        self.button(.41,.818,.13,'表現優先',lambda:self.set_mode(False),not self.short)
        self.button(.548,.818,.15,'達標後省時',lambda:self.set_mode(True),self.short)
        self.button(.72,.818,.045,'−',lambda:self.set_mode(True,-5))
        self.text(.834,.845,f'目標 {self.target}%',12,TEAL if self.short else LIGHT,'center')
        self.button(.91,.818,.05,'+',lambda:self.set_mode(True,5))
        stats=compare(self.records,self.key)
        pick,why=choose(stats,self.target if self.short else None)
        if pick:
            v=stats[pick]
            self.text(.05,.721,f"{pick}    {v['method']}    {v['planned']} 秒",21,TEAL)
            self.text(.05,.657,why,11,LIGHT)
            self.text(.95,.726,f"{v['retention']:.2f}%",25,TEAL,'right')
            self.text(.95,.658,f"歷史保留率    /    {v['n']} 筆",11,LIGHT,'right')
        else:
            self.text(.05,.71,why,18,GOLD)
        for x,h in zip([.05,.27,.38,.50,.625,.76,.89],['策略','預定秒數','實際均秒','前組 / 後組','休息末 RPE','歷史保留率','紀錄數']):
            self.text(x,.563,h,10,LIGHT)
        for i,(code,(_,name,sec)) in enumerate(PLAN.items()):
            y=.482-i*.09
            color=TEAL if pick==code else 'white'
            self.text(.05,y,code+'    '+name,13,color)
            self.text(.27,y,str(sec),12,color)
            if code not in stats:
                self.text(.38,y,'缺少紀錄',12,GOLD)
                continue
            v=stats[code]
            r=v['rows'][0]
            reps=f'{r.first} / {r.second}' if v['n']==1 else '多筆'
            for x,val in zip([.38,.50,.625,.76,.89],[f"{v['seconds']:.1f}",reps,
                    '—' if v['rpe'] is None else f"{v['rpe']:.1f}",f"{v['retention']:.2f}%",str(v['n'])]):
                self.text(x,y,val,12,color)
        trials=[r for r in self.records if r.key==self.key]
        notes=[f'{r.trial} {r.note}' for r in trials if r.note]
        self.text(.05,.209,('試次    '+'、'.join(r.trial for r in trials)+'    '+ '   '.join(notes))[:80],10,LIGHT)
        warning='每條件僅一次，結果可能受當日狀態影響。' if min(v['n'] for v in stats.values())==1 else ''
        self.text(.05,.14,warning+'僅供歷史表現比較，無 PPG，不能判斷目前恢復程度或運動安全。',11,GOLD)
        self.text(.05,.065,(self.message or ('排除原因   '+'   '.join(f'第 {i} 列 {why}' for i,why in self.excluded) if self.excluded else
                  '以同人、同動作及相同負重比較。休息秒數採原實驗設定，目標只在省時模式使用。'))[:96],10,LIGHT)
        self.fig.canvas.draw_idle()


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--path',type=Path,default=DEFAULT)
    app=Dashboard(parser.parse_args().path)
    plt.show()
