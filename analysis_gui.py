"""離線分析入口。資料計算放在工作執行緒，主執行緒只處理畫面。"""
import argparse
import numpy as np
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from matplotlib import pyplot as plt
from matplotlib.widgets import Button, TextBox

from experiment_zip import export_experiment
from analysis_data import ROOT,load,source_check,read
from experiment_comparison import records,select,strata,enrich,curves
from statistical_analysis import evaluate
from frequency_analysis import analyze_frequency,demo_signal
from simulation_dataset import generate,full_demo,preview_signal
from analysis_library import history,unavailable
import analysis_report as charts

TABS=["Overview","Signal Replay","Recovery Fitting","Comparison","Statistics","Frequency","Export"]
AXES=["method","participant_id","recovery_elapsed_s","set_number","intensity"]
BG="#091522"
MINT="#54ddc6"


def prepare(path,index=0,filters=None,axis="method",dsp=False,bootstrap=0,parametric=False):
    if path=="fft-demo":
        rows=demo_signal()
        item=dict(info=dict(source="simulation",experiment_id="SIMULATION_FFT",analysis_input="DSP replay"),
                  models=[],signal=rows,events=[],t=np.array([]),y=np.array([]),warnings=[],
                  spectrum=analyze_frequency(rows))
        return (item,None,[],([],[],[]),axis,"Synthetic PPG"),1
    preview = path=="full-demo"
    rows=records(full_demo()[1] if preview else path)
    if len(rows)==1 and not rows[0].get("source") and rows[0].get("folder"):
        rows[0].update(load(rows[0]["folder"])["info"])
    group=None
    paths=[]
    title="Individual record"
    stats=([],[],[])
    if all(r.get("mode") and r.get("state") for r in rows):
        frame=select(rows,filters)
        rows=frame.to_dict("records")
        if not rows:
            raise ValueError("沒有符合條件的實驗")
    row=rows[index%len(rows)]
    if row.get("folder"):
        item=load(row["folder"],dsp,bootstrap)
        source_check([item["info"]["source"],row.get("source")])
    else:
        item=dict(info=row,models=[],signal=[],events=[],t=np.array([]),y=np.array([]),warnings=["Summary only"])
    if row.get("state")=="COMPLETED" and row.get("mode"):
        comparable=[r for r in rows if r.get("mode")==row["mode"] and r.get("exercise_type")==row.get("exercise_type")]
        for key,g in strata(select(enrich(comparable)),axis):
            if row["experiment_id"] in g.experiment_id.values:
                title,group=key,g
                stats=evaluate(g,axis,parametric)
                paths=curves(g,axis)
                break
    if preview:
        item["signal"]=preview_signal(row["experiment_id"])
        item["warnings"]=[]
        item["info"]["analysis_input"]="Demo PPG"
    item["spectrum"]=analyze_frequency(item["signal"])
    return (item,group,paths,stats,axis,title),len(rows)


def demo():
    existing=sorted((ROOT/"data/simulation").glob("SIMULATION_*/experiment_summary.csv"))
    return existing[0].parent if existing else generate()


class Dashboard:
    def __init__(self,path=None,parametric=False):
        self.parametric=parametric
        self.fig=plt.figure(figsize=(12,8),facecolor=BG)
        self.fig.canvas.manager.set_window_title("PPG  /  Offline analysis")
        self.pool=ThreadPoolExecutor(max_workers=1)
        self.future=None
        self.tab=self.index=self.page=self.axis=0
        self.speed=1
        self.position=0
        self.playing=False
        self.bundle=None
        self.total=0
        self.folder=ROOT/"data"
        self.path=path
        self.loaded_path=path
        self.filter=""
        self.message=""
        self.buttons=[]
        self.hints={}
        self.fig.canvas.mpl_connect("motion_notify_event",self.hover)
        self.browser=not path
        self.home=not path
        self.entries=[]
        self.library_job=None
        self.demo_app=None
        if self.home:
            self.library_job=self.pool.submit(history)
        self.timer=self.fig.canvas.new_timer(interval=150)
        self.timer.add_callback(self.tick)
        self.fig.canvas.mpl_connect("close_event",lambda event:self.close())
        self.fig.canvas.mpl_connect("resize_event",lambda event:self.resize())
        self.timer.start()
        if path:
            self.request()
        else:
            self.draw()

    def close(self):
        self.timer.stop()
        self.pool.shutdown(wait=False,cancel_futures=True)

    def hover(self,event):
        if not hasattr(self,"footer"):
            return
        text=self.hints.get(event.inaxes,self.default_hint)
        if text!=self.footer.get_text():
            self.footer.set_text(text)
            self.fig.canvas.draw_idle()

    def resize(self):
        scale=min(1.3,self.fig.get_figwidth()/12,self.fig.get_figheight()/8)
        for text in self.fig.findobj(plt.Text):
            if not hasattr(text,"original_size"):
                text.original_size=text.get_fontsize()
            text.set_fontsize(max(5,scale*text.original_size))

    def label(self,x,y,s,size=10,color="white"):
        self.fig.text(x,y,str(s),fontproperties=charts.ZH,fontsize=size,color=color)

    def button(self,x,y,w,s,fn,active=False,disabled=False):
        ax=self.fig.add_axes([x,y,w,.042])
        b=Button(ax,s,color="#16776f" if active else "#1d354c",hovercolor="#23556b")
        b.label.set_fontproperties(charts.ZH)
        b.label.set_color("white")
        b.label.set_fontsize(9)
        if disabled:
            b.label.set_color("#8092a3")
            b.color=b.hovercolor="#112233"
            ax.set_facecolor(b.color)
            b.set_active(False)
        else:
            b.on_clicked(lambda event:fn())
        self.buttons.append(b)

    def submit(self,job,kind):
        if self.future:
            return
        self.playing=False
        self.kind=kind
        self.message="準備完整示範資料中…" if self.path=="full-demo" and kind=="load" else "處理中，請稍候…"
        self.future=self.pool.submit(job)
        self.draw()

    def request(self,dsp=False,bootstrap=0):
        try:
            filters=dict(s.split("=",1) for s in self.filter.split(",") if s)
        except ValueError:
            self.message="篩選格式例如 mode=Fitness,quality=0.7"
            self.draw()
            return
        path,idx,axis=self.path,self.index,AXES[self.axis]
        def work():
            p=demo() if path=="demo" else path if path in ("fft-demo","full-demo") else Path(path)
            return p,prepare(p,idx,filters,axis,dsp,bootstrap,self.parametric)
        self.submit(work,"load")

    def tick(self):
        if self.library_job and self.library_job.done():
            self.entries=self.library_job.result()
            self.library_job=None
            if self.home and self.browser:
                self.draw()
        if self.future and self.future.done():
            future,self.future=self.future,None
            try:
                result=future.result()
                if self.kind=="load":
                    self.path,(self.bundle,self.total)=result
                    self.loaded_path=self.path
                    self.index%=self.total
                    self.position=self.preview_position()
                    self.browser=False
                    self.home=False
                    self.page=0
                    if self.path=="fft-demo" and self.tab==0:
                        self.tab=5
                    if self.tab in unavailable(self.bundle):
                        self.tab=0
                    warnings=self.bundle[0]["warnings"]
                    self.message="缺少資料  /  "+", ".join(warnings) if warnings else ""
                    if "Standalone recording / no exercise events" in warnings:
                        self.message="單次量測沒有運動起訖事件。若需分析恢復曲線，請載入 Experiment Mode 的實驗資料夾。"
                    elif self.path=="fft-demo":
                        self.message="FFT 模擬示範只提供一段波形。若要試用全部功能，請返回量測首頁並點選完整 Demo。"
                    if self.bundle[0]["info"].get("source")=="simulation" and self.path=="full-demo":
                        self.message="模擬示範  /  6 位虛擬受試者，144 組實驗。回放為合成波形，恢復分析使用生成模型。"
                    if self.bundle[0]["info"].get("analysis_input")=="DSP replay" and self.path!="fft-demo":
                        self.message="DSP 回算完成   "+self.message
                else:
                    self.message="匯出完成  "+str(result.relative_to(ROOT))
            except Exception as exc:
                self.message=str(exc)
                if self.kind=="load" and self.bundle is not None:
                    self.path=self.loaded_path
            self.draw()
        if self.playing:
            now=time.monotonic()
            self.position+=(now-self.last)*self.speed
            self.last=now
            rows=self.bundle[0]["signal"]
            limit=rows[-1]["estimated_sample_time"]-rows[0]["estimated_sample_time"]
            if self.position>=limit:
                self.position=limit
                self.playing=False
            self.draw()

    def preview_position(self):
        rows=self.bundle[0]["signal"]
        if not rows:
            return 0
        return min(10.,rows[-1]["estimated_sample_time"]-rows[0]["estimated_sample_time"])

    def library(self):
        if self.future:
            return
        self.browser=self.home=True
        self.playing=False
        self.page=0
        self.message=""
        self.library_job=self.pool.submit(history)
        self.draw()

    def choose(self,path):
        if self.future:
            return
        self.path=path
        self.index=self.axis=self.page=0
        self.tab=0
        self.filter=""
        self.request()

    def browse(self,p):
        self.home=False
        self.folder=p
        self.browser=True
        self.message=""
        self.playing=False
        self.page=0
        self.draw()

    def change(self,tab):
        if self.bundle and tab in unavailable(self.bundle):
            self.message=unavailable(self.bundle)[tab]
            self.draw()
            return
        self.tab=tab
        self.home=False
        if tab==1:
            self.position=self.preview_position()
        self.page=0
        self.playing=False
        self.browser=not self.bundle
        self.draw()

    def move(self,n):
        self.index=(self.index+n)%self.total
        self.request()

    def flip(self,n):
        self.page=max(0,self.page+n)
        self.draw()

    def set_speed(self,speed):
        self.speed=speed
        self.draw()

    def play(self,restart=False):
        if not self.bundle[0]["signal"]:
            self.message="沒有可回放的訊號"
        else:
            rows=self.bundle[0]["signal"]
            if restart or self.position>=rows[-1]["estimated_sample_time"]-rows[0]["estimated_sample_time"]:
                self.position=0
            self.playing=restart or not self.playing
            self.last=time.monotonic()
        self.draw()

    def toggle(self):
        self.axis=(self.axis+1)%len(AXES)
        self.request()

    def help_tabs(self):
        self.change(7)

    def open_live(self):
        from experiment_gui import demo_window
        if self.demo_app is None or not plt.fignum_exists(self.demo_app.fig.number):
            self.demo_app=demo_window()
        self.demo_app.fig.show()

    def open_ml(self):
        from ml_gui import Dashboard as MLView
        self.ml_view=MLView()
        self.ml_view.fig.show()

    def open_strategy(self):
        from strategy_gui import Dashboard as StrategyView
        self.strategy_view=StrategyView()
        self.strategy_view.fig.show()

    def open_hybrid(self):
        from hybrid_gui import Dashboard as Hybrid
        self.hybrid_view=Hybrid()
        self.hybrid_view.fig.show()

    def draw_library(self):
        self.button(.692,.84,.11,"整合分析",self.open_hybrid)
        self.button(.525,.84,.155,"個人休息策略",self.open_strategy,True)
        self.button(.525,.90,.155,"Phase 4  /  機器學習",self.open_ml)

        self.label(.055,.912,"PPG   /   量測紀錄",21)
        self.label(.055,.861,"離線分析    ·    點選紀錄即可查看心率摘要、波形與頻譜",11,"#a4bbcf")
        self.button(.692,.90,.11,"重新整理",self.library)
        self.button(.815,.90,.13,"瀏覽資料夾",lambda:self.browse(ROOT/"data"))
        if self.bundle:
            self.button(.815,.84,.13,"返回目前分析",lambda:self.change(0))
        self.label(.055,.77,"HARDWARE    實體量測",12,MINT)
        self.label(.30,.77,f"共 {len(self.entries)} 筆    •    最新在前",10,"#a4bbcf")
        if len(self.entries)>6:
            self.button(.70,.75,.11,"上一頁",lambda:self.flip(-1),disabled=self.page==0)
            self.button(.82,.75,.12,"下一頁",lambda:self.flip(1),disabled=(self.page+1)*6>=len(self.entries))
        for x,label in zip((.068,.32,.50,.62,.745,.87),("日期與時間","類型","時長","平均心率","有效時間比例","檢視")):
            self.label(x,.693,label,10,"#9cb4cc")
        if not self.entries:
            self.label(.07,.56,"正在讀取歷史紀錄…" if self.library_job else "尚無硬體紀錄，可先試用下方示範。",12)
        for i,row in enumerate(self.entries[self.page*6:self.page*6+6]):
            y=.62-i*.062
            self.button(.055,y,.89,"",lambda row=row:self.choose(row["path"]),disabled=row["state"]=="ERROR")
            ax=self.buttons[-1].ax
            bpm,duration,ratio=row["bpm"],row["duration"],row["ratio"]
            cells=[row["date"] or row["path"].name[:23],row["kind"][:18],
                   f"{duration:.1f} s" if duration is not None else "—",
                   f"{bpm:.1f} BPM" if bpm is not None else "—",
                   f"{ratio:.1%}" if ratio is not None else "—",
                   "中止" if row["state"]=="ABORTED" else "開啟  >" if row["state"]!="ERROR" else "無法讀取"]
            for j,(x,s) in enumerate(zip((.015,.298,.50,.635,.776,.916),cells)):
                ax.text(x,.5,s,transform=ax.transAxes,va="center",fontproperties=charts.ZH,
                        fontsize=10,color=MINT if j==5 else "#eff6ff")
        self.label(.055,.225,"SIMULATION    模擬示範",12,"#ffca76")
        self.label(.055,.18,"合成資料與實體量測分開，切換示範不會修改原始檔。",10,"#a4bbcf")
        self.button(.055,.092,.215,"即時恢復示範  /  Live HR",self.open_live,True)
        self.button(.28,.092,.215,"完整 Demo   /   七個分頁",lambda:self.choose("full-demo"))
        self.button(.505,.092,.215,"FFT 示範   /   頻譜與干擾",lambda:self.choose("fft-demo"))
        self.button(.73,.092,.215,"研究資料集   /   多組比較",lambda:self.choose("demo"))

    def draw(self):
        for w in self.buttons:
            w.disconnect_events()
        self.buttons=[]
        self.hints={}
        fig=self.fig
        fig.clear()
        fig.set_facecolor(BG)
        if self.tab==7 and self.bundle and not self.browser:
            self.label(.06,.90,"功能與資料需求",18,MINT)
            disabled=unavailable(self.bundle)
            for i,name in enumerate(TABS):
                self.label(.06,.79-i*.088,name,11)
                self.label(.27,.79-i*.088,disabled.get(i,"可使用"),10,"#ffca76" if i in disabled else MINT)
            self.button(.06,.09,.2,"返回摘要",lambda:self.change(0))
            self.button(.29,.09,.2,"載入完整模擬示範",lambda:self.choose("full-demo"),True)
        elif self.browser and self.home:
            self.draw_library()
        elif self.browser:
            self.label(.06,.91,"選擇實驗資料夾、總表或單筆監測 CSV",16,MINT)
            self.label(.06,.845,str(self.folder)[-106:])
            self.button(.06,.77,.13,"上層資料夾",lambda:self.browse(self.folder.parent))
            self.button(.20,.77,.18,"載入目前資料夾",lambda:self.choose(self.folder),True)
            self.button(.39,.77,.15,"量測首頁",self.library)
            if (self.folder/"metadata.json").is_file():
                folder = self.folder
                self.button(.27,.057,.24,"匯出本次實驗 ZIP",
                            lambda:self.submit(lambda:export_experiment(folder),"zip"),True)
            self.button(.06,.057,.19,"完整 Demo",lambda:self.choose("full-demo"))
            self.button(.56,.77,.09,"上一頁",lambda:self.flip(-1))
            self.button(.66,.77,.09,"下一頁",lambda:self.flip(1))
            if self.bundle:
                self.button(.77,.77,.1,"返回",lambda:self.change(0))
            try:
                files=sorted(p for p in self.folder.iterdir() if not p.name.startswith(".") and
                    (p.is_dir() or p.suffix==".csv" and p.name!="summary.csv"))
                for i,p in enumerate(files[self.page*10:self.page*10+10]):
                    self.button(.06,.7-i*.062,.86,("+  " if p.is_dir() else "")+p.name[:90],
                                lambda p=p:self.browse(p) if p.is_dir() else self.choose(p))
            except OSError as exc:
                self.message=str(exc)
        elif self.bundle:
            item,group,paths,stats,axis,title=self.bundle
            r=item["info"]
            disabled=unavailable(self.bundle)
            self.button(.02,.948,.095,"量測首頁",self.library)
            for i,s in enumerate(TABS):
                self.button(.12+i*.125,.948,.121,s,lambda i=i:self.change(i),self.tab==i,i in disabled)
                if i in disabled:
                    self.hints[self.buttons[-1].ax]=disabled[i]
            self.label(.03,.912,f'{r["source"].upper()}   /   {self.index+1} of {self.total}    {str(r.get("experiment_id"))[:48]}',11,MINT if r["source"]=="hardware" else "#ffca76")
            if self.total>1:
                self.button(.73,.899,.1,"上一筆",lambda:self.move(-1))
                self.button(.84,.899,.1,"下一筆",lambda:self.move(1))
            else:
                self.button(.76,.899,.20,"可用功能與限制",self.help_tabs)
            if self.tab==0:
                charts.overview(fig,item)
                if disabled:
                    self.button(.73,.044,.21,"為何部分功能無法使用？",self.help_tabs)
                if item["signal"] and not item["models"]:
                    self.button(.07,.044,.16,"回放訊號",lambda:self.change(1),True)
                    self.button(.25,.044,.18,"前往頻域分析",lambda:self.change(5),disabled=5 in disabled)
            elif self.tab==1:
                charts.replay(fig,item,self.position)
                self.button(.06,.048,.11,"Pause" if self.playing else "Play",self.play)
                self.button(.18,.048,.12,"Restart",lambda:self.play(True))
                for i,n in enumerate((1,2,5,10)):
                    self.button(.32+i*.075,.048,.07,str(n)+"x",lambda n=n:self.set_speed(n),self.speed==n)
                has_raw=any(x.get("ir_raw") is not None for x in item["signal"])
                self.button(.66,.048,.21,"重新執行 DSP" if has_raw else "沒有原始 PPG",lambda:self.request(True),disabled=not has_raw)
                self.label(.88,.057,f"{self.position:.1f} s")
            elif self.tab==2:
                charts.fitting(fig,item)
                self.button(.69,.046,.24,"95% block CI (200)",lambda:self.request(bootstrap=200))
                if not item["models"]:
                    self.label(.1,.84,"缺少可用運動結束時間或恢復區間")
                else:
                    ci=item["models"][2]
                    self.label(.09,.073,"C tau 95% CI   "+charts.fmt(ci.get("tau_lo"))+" – "+charts.fmt(ci.get("tau_hi")))
            elif self.tab in (3,4):
                self.label(.05,.854,title[:95],9)
                if self.tab==3:
                    charts.comparison(fig,group,paths,self.page%2,axis)
                else:
                    self.page=min(self.page,(len(charts.stat_lines(stats))-1)//17)
                    charts.statistics(fig,stats,self.page)
                self.button(.02,.044,.16,axis,self.toggle)
                box=TextBox(fig.add_axes([.19,.044,.42,.042]),"",initial=self.filter,color="#26415a",hovercolor="#1f354c")
                box.text_disp.set_color("white")
                box.on_text_change(lambda v:setattr(self,"filter",v))
                self.buttons.append(box)
                self.button(.62,.044,.11,"套用篩選",lambda:self.move(-self.index))
                self.button(.74,.044,.10,"上一頁",lambda:self.flip(-1))
                self.button(.85,.044,.10,"下一頁",lambda:self.flip(1))
            elif self.tab==5:
                spec=item["spectrum"]
                charts.frequency(fig,item,self.page)
                if spec["windows"]:
                    self.button(.05,.042,.12,"上一視窗",lambda:self.flip(-1))
                    self.button(.18,.042,.12,"下一視窗",lambda:self.flip(1))
                    self.page=min(self.page,len(spec["windows"])-1)
                else:
                    self.label(.08,.55,"需要 50 Hz IR 波形，只有心率摘要時無法進行 FFT。",11)
                self.label(.80,.058,"視窗時間依紀錄起點",9)
            else:
                self.label(.08,.72,"Export  /  建立獨立分析報告",18,MINT)
                desc="目前實驗的參數、殘差和特徵，並附上目前分層的統計與相關性。"
                if not item["models"]:
                    desc="匯出單次量測摘要及可用的頻域分析。無法計算的實驗欄位會留空。"
                self.label(.08,.62,desc)
                self.label(.08,.55,"CSV    •    PNG    •    SVG    •    PDF     /     保留所有原始檔案")
                self.label(.08,.46,title[:100])
                self.button(.08,.31,.32,"匯出分析結果",lambda:self.submit(lambda:charts.export(self.bundle),"export"),True)
        else:
            self.label(.08,.66,"離線分析  /  Offline analysis",18,MINT)
            self.button(.08,.5,.25,"選擇實驗資料",lambda:self.browse(ROOT/"data"))
        for ax in fig.axes:
            if not any(b.ax==ax for b in self.buttons):
                ax.set_facecolor("#102338")
                ax.tick_params(colors="#b5cfdf")
                ax.title.set_color("white")
                ax.xaxis.label.set_color("white")
                ax.yaxis.label.set_color("white")
                for artist in ax.texts:
                    if artist.get_color()=="black":
                        artist.set_color("white")
        for text in fig.texts:
            if text.get_color()=="black":
                text.set_color("#d4e6f5")
        tip="點選整列開啟紀錄，或使用下方示範。" if self.browser and self.home else "離線分析  /  將滑鼠移至灰色分頁可查看所需資料。"
        if self.tab in (3,4) and not self.browser:
            tip="篩選範例 mode=Fitness,quality=0.7"
        self.default_hint=self.message[:105] or tip
        self.label(.025,.01,self.default_hint,9,"#ffc372")
        self.footer=fig.texts[-1]
        self.resize()
        fig.canvas.draw_idle()


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--demo",action="store_true")
    parser.add_argument("--full-demo",action="store_true")
    parser.add_argument("--fft-demo",action="store_true")
    parser.add_argument("--path",type=Path)
    parser.add_argument("--export",action="store_true")
    parser.add_argument("--parametric",action="store_true",help="Only after checking normality and sphericity")
    parser.add_argument("--group",choices=AXES,default="method")
    parser.add_argument("--filter",default="",help="Example: mode=Fitness,quality=0.7")
    parser.add_argument("--bootstrap",type=int,default=0)
    args=parser.parse_args()
    if args.fft_demo or args.full_demo:
        args.path="full-demo" if args.full_demo else "fft-demo"
        args.demo=False
    if args.export:
        if not args.demo and not args.path:
            parser.error("--export requires --path or --demo")
        filters=dict(s.split("=",1) for s in args.filter.split(",") if s)
        print(charts.export(prepare(demo() if args.demo else args.path,filters=filters,axis=args.group,
                                    bootstrap=args.bootstrap,parametric=args.parametric)[0]))
    else:
        app=Dashboard(parametric=args.parametric)
        if args.demo or args.path:
            app.path="demo" if args.demo else args.path
            app.filter=args.filter
            app.axis=AXES.index(args.group)
            app.browser=False
            app.request(bootstrap=args.bootstrap)
        plt.show()
