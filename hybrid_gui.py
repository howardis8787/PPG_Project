"""人工運動表現與重建訊號展示，圖層互不參與計算。"""
import matplotlib.pyplot as plt
from matplotlib.widgets import Button
from portable import chinese_font
from hybrid import load_bundle,export
from strategy import PLAN,compare,choose

NAVY='#081625'
MINT='#63e0c3'
AMBER='#ffc578'
GREY='#b6cbe0'
COLORS=dict(A='#63e0c3',B='#76bafa',C='#ffc578')
FONT=chinese_font()


def fmt(v,n=1):
    return '—' if v is None else f'{v:.{n}f}'


class View:
    def __init__(self,title):
        self.fig=plt.figure(figsize=(13.6,8),facecolor=NAVY)
        self.fig.canvas.manager.set_window_title(title)
        self.buttons=[]

    def clear(self):
        for b in self.buttons:
            b.disconnect_events()
        self.buttons.clear()
        self.fig.clear()

    def text(self,x,y,s,size=11,color='white',ha='left'):
        return self.fig.text(x,y,s,ha=ha,va='center',color=color,fontproperties=FONT,
                             fontsize=size,parse_math=False)

    def button(self,x,y,w,label,call,on=False,h=.05):
        b=Button(self.fig.add_axes([x,y,w,h]),label,color='#126d68' if on else '#19344e',
                 hovercolor='#325d79')
        b.label.set_fontproperties(FONT)
        b.label.set_fontsize(11)
        b.label.set_color('white')
        b.on_clicked(lambda _:call())
        self.buttons.append(b)


class Dashboard(View):
    def __init__(self,bundle=None):
        super().__init__('PPG   /   4.8   整合分析')
        self.key=None
        self.fft=False
        self.reload(bundle)

    def reload(self,bundle=None):
        self.message=''
        try:
            self.bundle=bundle if bundle is not None else load_bundle()
        except Exception as exc:
            self.bundle=([],{},[])
            self.message='找不到人工紀錄，請確認 outputs/fitness3d 下的正式實驗表。' if isinstance(exc,FileNotFoundError) else str(exc)
        rows,signals,issues=self.bundle
        self.keys=sorted({r.key for r in rows})
        if self.key not in self.keys:
            self.key=next((r.key for r in rows if r.trial in signals),self.keys[0] if self.keys else None)
        self.draw()

    def move(self,step):
        self.key=self.keys[(self.keys.index(self.key)+step)%len(self.keys)]
        self.message=''
        self.draw()

    def toggle(self):
        self.fft=not self.fft
        self.draw()

    def save(self):
        try:
            folder=export(self.bundle)
            self.message='已分開匯出人工與重建資料    analysis/reconstructed/'+folder.name
        except OSError as exc:
            self.message=str(exc)
        self.draw()

    def draw(self):
        self.clear()
        rows,signals,issues=self.bundle
        self.text(.04,.949,'運動表現與波形展示',18,MINT)
        self.button(.855,.924,.11,'重新讀取',self.reload)
        if not self.key:
            self.text(.045,.6,self.message[:100] or '沒有可用的人工紀錄',13,AMBER)
            self.fig.canvas.draw_idle()
            return
        self.button(.30,.924,.065,'上一筆',lambda:self.move(-1))
        self.button(.375,.924,.065,'下一筆',lambda:self.move(1))
        pid,exercise,kg=self.key
        self.text(.457,.949,f'{pid}    {exercise}    {kg:g} kg    ({self.keys.index(self.key)+1}/{len(self.keys)})')
        self.button(.715,.924,.13,'匯出全員資料',self.save)
        stats=compare(rows,self.key)
        best,why=choose(stats)
        self.text(.04,.859,'01   人工實驗紀錄',14,MINT)
        self.text(.04,.795,'條件與預定時間',10,GREY)
        for x,s in zip([.235,.322,.40,.486],['實際秒數','前 / 後次數','末段 RPE','保留率']):
            self.text(x,.795,s,10,GREY)
        for i,(code,(_,name,sec)) in enumerate(PLAN.items()):
            y=.735-i*.062
            self.text(.04,y,f'{code}    {name}    {sec} s',11,COLORS[code])
            if code in stats:
                v=stats[code]
                r=v['rows'][0]
                for x,value in zip([.235,.322,.40,.486],[fmt(v['seconds']),f'{r.first} / {r.second}' if v['n']==1 else f"{v['n']} 筆",fmt(v['rpe']),fmt(v['retention'],2)+'%']):
                    self.text(x,y,value)
        self.text(.61,.86,'歷史表現優先    /    僅依人工紀錄',11,GREY)
        if best:
            v=stats[best]
            self.text(.61,.78,f"{best}    {v['method']}   {v['planned']} 秒",17,MINT)
            self.text(.61,.714,f"保留率 {v['retention']:.2f}%    /    {v['n']} 筆",13)
        self.text(.61,.64,why,10,GREY)
        self.text(.04,.528,'02   RECONSTRUCTED    /    重建 PPG',14,AMBER)
        self.text(.391,.528,'僅展示，非當次實測，不參與推薦',11,AMBER)
        self.button(.806,.504,.157,'顯示時域 BPM' if self.fft else '顯示 FFT 候選',self.toggle,self.fft)
        ax=self.fig.add_axes([.073,.156,.49,.30],facecolor='#10273a')
        ax.tick_params(colors=GREY)
        ax.grid(alpha=.16)
        ax.set_xlabel('Seconds from recording start',color=GREY)
        ax.set_ylabel('FFT BPM' if self.fft else 'BPM',color=GREY)
        linked=[r for r in rows if r.key==self.key and r.trial in signals]
        if not linked:
            self.text(.315,.30,'本項目沒有重建波形',13,GREY,'center')
        for j,r in enumerate(sorted(linked,key=lambda r:r.code)):
            data=signals[r.trial]
            x,y=('fft_x','fft_y') if self.fft else ('x','y')
            ax.plot(data[x],data[y],color=COLORS[r.code],lw=2,label=r.code+' '+r.trial)
            if j<3:
                self.text(.60,.415-j*.098,f"{r.code}   {r.trial}     SQI {fmt(data['sqi'],2)}     τ {fmt(data['tau'])} s     RMSE {fmt(data['rmse'],2)}",10,COLORS[r.code])
                self.text(.60,.376-j*.098,f"斜率 {fmt(data['slope'],3)} BPM/s    FFT 一致 {data['fft_agree']}/{data['fft_pairs']}",10,GREY)
        if linked:
            ax.legend(fontsize=9,ncol=3)
        self.text(.60,.131,f'全表 {len(rows)} 筆人工紀錄    /    {len(signals)} 份重建波形    /    {len(issues)} 項異常',10,GREY)
        self.text(.04,.046,(self.message or (issues[0] if issues else '時間從各檔起點計算。重建曲線無法驗證策略效果，歷史表現不能判定運動安全。'))[:100],10,AMBER)
        self.fig.canvas.draw_idle()


if __name__=='__main__':
    app=Dashboard()
    plt.show()
