"""Phase 4 公開資料實驗室。重算在背景執行，僅顯示受試者外預測。"""
from concurrent.futures import ThreadPoolExecutor
from queue import SimpleQueue
import os
import subprocess
import sys
import webbrowser

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Button

from portable import chinese_font
from ml_models import ENDS,METHODS
from ml_pipeline import latest,run
from ml_signals import ARCHIVE

BG='#091522'
PANEL='#112939'
MINT='#58dcc1'
COLORS=['#adbee2','#f1bc63','#66d6ed','#60e7aa']
ZH=chinese_font()


class Dashboard:
    def __init__(self):
        self.fig=plt.figure(figsize=(13,7.6),facecolor=BG)
        self.fig.canvas.manager.set_window_title('PPG   /   Phase 4   ·   External validation')
        self.pool=ThreadPoolExecutor(1)
        self.messages=SimpleQueue()
        self.task=None
        self.tab=self.index=0
        self.reveal=False
        self.result=latest()
        self.status=''
        self.draw()
        self.timer=self.fig.canvas.new_timer(interval=200)
        self.timer.add_callback(self.tick)
        self.timer.start()
        self.fig.canvas.mpl_connect('close_event',lambda _:self.pool.shutdown(wait=False))

    def label(self,x,y,s,size=11,color='white'):
        return self.fig.text(x,y,s,fontproperties=ZH,fontsize=size,color=color)

    def button(self,x,y,w,text,fn,active=False):
        b=Button(self.fig.add_axes([x,y,w,.052]),text,color='#15796f' if active else '#203a50',
                 hovercolor='#366085')
        b.label.set_fontproperties(ZH)
        b.label.set_color('white')
        b.on_clicked(lambda _:fn())
        self.buttons.append(b)

    def train(self):
        if self.task:
            return
        if not ARCHIVE.is_file():
            self.status='找不到 data/public/pz2zzr8vhm-v1.zip，請先放入指定檔案。'
        else:
            self.status='讀取中…'
            self.task=self.pool.submit(run,self.messages.put)
        self.draw()

    def tick(self):
        while not self.messages.empty():
            self.notice.set_text(self.messages.get())
            self.fig.canvas.draw_idle()
        if self.task and self.task.done():
            try:
                self.result=self.task.result()
                self.status='完成，已匯出 CSV 與 manifest.json'
                self.index=0
            except Exception as exc:
                self.status='失敗，保留上次報告  '+str(exc)[:88]
            self.task=None
            self.draw()

    def toggle_actual(self):
        self.reveal=not self.reveal
        self.draw()

    def change(self,i,delta=0):
        self.reveal=False
        self.tab=i
        self.index+=delta
        self.draw()

    def open_folder(self):
        folder=self.result[-1] if self.result else ARCHIVE.parent
        folder.mkdir(parents=True,exist_ok=True)
        if sys.platform=='win32':
            os.startfile(folder)
        else:
            subprocess.Popen(['open' if sys.platform=='darwin' else 'xdg-open',str(folder)])

    def draw(self):
        for b in getattr(self,'buttons',[]):
            b.disconnect_events()
        self.fig.clear()
        self.buttons=[]
        self.label(.045,.934,'PPG    /    PUBLIC DATA     •     Mendeley v1    /    受試者分組驗證',16,MINT)
        for i,name in enumerate(['ECG 對照','SQI 品質','模型比較','個人回放']):
            self.button(.045+i*.144,.831,.135,name,lambda i=i:self.change(i),self.tab==i)
        self.button(.635,.831,.15,'運算中…' if self.task else '重新訓練與匯出',self.train,True)
        self.button(.80,.831,.15,'開啟結果目錄' if self.result else '開啟資料目錄',self.open_folder)
        self.notice=self.label(.045,.035,self.status or '外部資料研究用途    /    零秒為紀錄起點    /    無法推論下一組表現或運動安全',10,'#ffcf82')
        if not self.result:
            self.label(.06,.61,'首次使用請將原始資料 ZIP 存為 data/public/pz2zzr8vhm-v1.zip',15)
            self.label(.06,.52,'若下載的是整包，請取出其中的 ZIP。按「重新訓練與匯出」開始。')
            self.button(.06,.35,.2,'前往研究資料集',lambda:webbrowser.open('https://data.mendeley.com/datasets/pz2zzr8vhm/1'))
        else:
            self.plots()
        self.fig.canvas.draw_idle()

    def plots(self):
        (df,agree,q,pred,metrics),stats,path=self.result
        self.label(.045,.764,f'{df.subject.nunique()} 人   /   {df.groupby(["subject","condition"]).ngroups} 段   /   {len(df):,} 個十秒窗     ·     {path.name}')
        def axis(rect,title,x,y):
            a=self.fig.add_axes(rect,facecolor=PANEL)
            a.tick_params(colors='white')
            a.set_title(title,color='white',pad=10)
            a.set_xlabel(x,color='white')
            a.set_ylabel(y,color='white')
            a.grid(alpha=.15)
            return a
        if self.tab==0:
            for i,r in agree.iterrows():
                x=df.ecg
                y=df[r.method]
                a=axis([.085+.47*i,.24,.38,.42],f'{r.method.upper()}   MAE {r.mae:.2f}  /  RMSE {r.rmse:.2f}',
                       'Mean BPM','PPG minus ECG (BPM)')
                a.scatter((x+y)/2,y-x,s=4,alpha=.25,color=MINT)
                for v in (r.low,r.bias,r.high):
                    a.axhline(v,color='#f1bc63',ls='--')
                self.label(.085+.47*i,.12,f'{int(r.paired)} 配對  /  r {r.pearson:.3f}  /  偏差 {r.bias:.2f} BPM')
        elif self.tab==1:
            a=axis([.1,.24,.51,.42],'Logistic regression   /   held-out subjects','P(error <= 5 BPM)','Windows')
            for flag,color in enumerate(['#ffa672',MINT]):
                a.hist(q.loc[q.good==flag,'probability'].dropna(),bins=np.linspace(0,1,21),
                       alpha=.8,label=['> 5 BPM','<= 5 BPM'][flag],color=color)
            if stats['n']:
                a.set_yscale('log')
            a.legend()
            for i,(key,v) in enumerate(stats.items()):
                self.label(.67,.62-i*.07,key+'   '+('N/A' if v is None else f'{v:.4f}' if isinstance(v,float) else str(v)),13)
            self.label(.08,.11,'目標為誤差 ≤ 5 BPM。請檢查 0.5 門檻下能抓到多少超標視窗，勿只看 AUC。')
        elif self.tab==2:
            a=axis([.09,.23,.84,.43],'First 30 s of PPG   /   grouped cross-validation','Window end (s)','MAE (BPM)')
            for i,name in enumerate(METHODS):
                g=metrics[metrics.method==name]
                a.bar(g.end+(i-1.5)*5,g.mae,width=4.5,label=name,color=COLORS[i])
            a.set_xticks(ENDS)
            a.margins(y=.24)
            a.legend(ncol=4,loc='upper right')
            counts=metrics.groupby('end').n.first()
            self.label(.08,.115,'配對紀錄    '+'     '.join(f'{t}s   n={n}' for t,n in counts.items())+'      /      個人等權 MAE 與 RMSE 見 metrics.csv')
        else:
            records=list(pred.groupby(['subject','condition']))
            self.index%=len(records)
            (sid,c),g=records[self.index]
            g=g.sort_values('end')
            a=axis([.09,.24,.84,.42],f'ID {sid:03d}    /    condition {c}    /    fold {int(g.fold.iloc[0])+1}','Window end (s)','BPM')
            a.plot([10,20,30],g.iloc[0][['hr10','hr20','hr30']].astype(float),'wo-',label='Input PPG')
            if self.reveal:
                a.plot(g.end,g.actual,'o-',color='#ff8686',lw=3,label='ECG')
            for name,color in zip(METHODS,COLORS):
                a.plot(g.end,g[name],'.--',label=name,color=color)
            a.legend(ncol=3,fontsize=8)
            self.button(.09,.091,.11,'上一筆',lambda:self.change(3,-1))
            self.button(.21,.091,.11,'下一筆',lambda:self.change(3,1))
            self.button(.33,.091,.17,'隱藏 ECG' if self.reveal else '揭曉 ECG 對照',self.toggle_actual,True)
            self.label(.52,.107,f'{self.index+1} / {len(records)}   每點對應前十秒，缺少 ECG 時留白。')


if __name__=='__main__':
    dashboard=Dashboard()
    plt.show()
