"""統一首頁。子視窗各自管理圖形事件與串列埠，關閉量測不影響首頁。"""
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from hybrid_gui import View, MINT, AMBER, GREY

ROOT=Path(__file__).resolve().parent
APPS=[
    ('硬體監測','ppg_monitor.py'),('正式運動實驗','experiment_gui.py'),('量測紀錄與分析','analysis_gui.py'),
    ('即時恢復示範','experiment_gui.py','--live-demo'),('完整分析 Demo','analysis_gui.py','--full-demo'),
    ('FFT 示範','analysis_gui.py','--fft-demo'),
    ('公開資料 ML','ml_gui.py'),('三條件個人策略','strategy_gui.py'),('整合分析  4.8','hybrid_gui.py'),
    ('三條件策略示範','experiment_gui.py','--live-demo','--phase5'),
    ('八條件比較  ·  伏地挺身 / 跑步','pushup8_gui.py'),
    ('八條件 ML 倒數示範','experiment_gui.py','--live-demo','--phase5','--push8','N1'),
    ('ML / Strategy  ·  歷史回放','pushup8_replay.py')]


class Home(View):
    def __init__(self):
        super().__init__('PPG Project   /   5.1')
        self.running={}
        self.draw_home(False)
        self.timer=self.fig.canvas.new_timer(interval=600)
        self.timer.add_callback(self.poll)
        self.timer.start()

    def draw_home(self, more):
        self.clear()
        self.text(.055,.915,'PPG    /    運動恢復研究系統',21,MINT)
        for i,title in enumerate(['常用功能','示範與舊版']):
            self.button(.62+.17*i,.88,.155,title,lambda i=i:self.draw_home(bool(i)),more==bool(i),.067)
        groups = [
            ('模擬量測','合成訊號，不寫入正式紀錄',[3,4,5]),
            ('舊版研究工具','三條件歷史與重建波形',[7,8,9])
        ] if more else [
            ('實驗資料','伏地挺身與跑步共用八條件比較，實測與示範分開查看',[10,6,11]),
            ('量測與分析','硬體監測與正式實驗共用序列埠，請擇一開啟',[0,1,2])
        ]
        for j,(title,desc,indices) in enumerate(groups):
            y=.74-.32*j
            self.text(.055,y,title,17)
            self.text(.28,y,desc,12,GREY)
            for k,i in enumerate(indices):
                self.button(.055+.30*k,y-.184,.285,APPS[i][0],lambda i=i:self.launch(i),i==10,.125)
        if not more:
            self.button(.615,.055,.325,APPS[12][0],lambda:self.launch(12),True,.08)
        self.status=self.text(.055,.10,'點選功能開啟獨立視窗。切換分頁不會中斷量測。',11,AMBER)
        self.fig.canvas.draw_idle()

    def tell(self,s):
        self.status.set_text(s[:90])
        self.fig.canvas.draw_idle()

    def poll(self):
        for i,proc in list(self.running.items()):
            code=proc.poll()
            if code is not None:
                del self.running[i]
                self.tell(APPS[i][0]+(' 已關閉' if code==0 else ' 啟動或執行失敗，請查看終端機訊息'))

    def launch(self,i):
        self.poll()
        if i in self.running:
            return self.tell('已開啟，請切換至該視窗。')
        if i<2 and any(j<2 for j in self.running):
            return self.tell('請先關閉上一個硬體視窗，避免占用同一序列埠。')
        title,file,*args=APPS[i]
        try:
            self.running[i]=subprocess.Popen([sys.executable,str(ROOT/file),*args],cwd=ROOT)
            self.tell('正在開啟   '+title)
        except OSError as exc:
            self.tell(str(exc))


if __name__=='__main__':
    home=Home()
    plt.show()
