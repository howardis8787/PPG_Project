"""雙頁實驗表單與完整恢復曲線。硬體讀取獨立於 GUI 計時器。"""
import math
from copy import copy
from live_recovery import CFG, LiveRecovery, MESSAGES, validate_target
from pathlib import Path
from matplotlib.font_manager import FontProperties
import queue
import threading
import time
from dataclasses import replace

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.widgets import Button, TextBox

from pushup8 import METHOD8, REST
from running8 import RUN_METHOD8, ALL_METHOD8, RUN_SECONDS
from experiment import Experiment, ACTIONS, METHODS, FIT, RUN, RPE, number
from experiment_storage import ROOT
from recovery_analysis import TARGETS, valid, C, reasons
from serial_reader import Decoder, FS, GAP, Sample, stream, synthetic
from signal_processing import Processor


def add_options(parser):
    parser.add_argument("--push8", choices=list(METHOD8.values()),help="Pushup condition for demo")
    parser.add_argument("--phase5", action="store_true", help="Open strategy comparison with live demo")
    parser.add_argument("--experiment", action="store_true")
    parser.add_argument("--live-demo", action="store_true",help="Automatic recovery simulation without saving")
    parser.add_argument("--target",type=validate_target,default=CFG.target,help="HR recovery target (1-99 percent)")
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--initial", type=float, default=160.)
    parser.add_argument("--tau", type=float, default=45.)
    parser.add_argument("--delay", type=float, default=0.)
    parser.add_argument("--artifact", choices=["none","finger","motion","low","usb","all"], default="none")


class Simulator:
    def __init__(self, args):
        self.args = args
        self.phase = 0.
        self.gap = False
        self.i = 0
        self.rng = np.random.default_rng(44)

    def advance(self, exp, until):
        # 固定虛擬步長積分瞬時頻率，避免調速時脈波相位跳變。
        if not exp.store.simulation and exp.store.root == ROOT:
            raise ValueError("Simulation cannot write to hardware experiments")
        a = self.args
        while self.i/FS < until:
            i = self.i
            t = i/FS
            self.i += 1
            exp.tick(t)
            if exp.state in ("IDLE","BASELINE_REVIEW","PERFORMANCE_INPUT","COMPLETED","ABORTED"):
                self.i = math.ceil(until*FS)
                return
            hr = a.simulate
            absent = noisy = low = usb = False
            if exp.state=="EXERCISE":
                hr += (a.initial-hr)*min(1.,max(0,t-exp.times["exercise_start"])/10)
                absent = a.delay>0
            elif exp.state=="RECOVERY":
                dt = t-exp.times["exercise_end_timestamp"]
                hr += (a.initial-hr)*math.exp(-dt/a.tau)
                absent = dt<a.delay or (10<=dt<13 and a.artifact in ("all","finger"))
                noisy = 16<=dt<19 and a.artifact in ("all","motion")
                low = 21<=dt<24 and a.artifact in ("all","low")
                usb = 32<=dt<37 and a.artifact in ("all","usb")
            self.phase += hr/(60*FS)
            if usb:
                if not self.gap:
                    exp.disconnect(t)
                self.gap = exp.disconnected = True
                continue
            if self.gap:
                exp.event(t,"Reconnected")
            red, ir = synthetic(self.phase,60)
            if absent:
                red,ir = 6000,7000
            elif noisy:
                ir += int(self.rng.normal()*4000)
            elif low:
                ir = 106000+int(self.rng.normal()*2)
            exp.add(Sample(i,t,t,red,ir,self.gap,FS))
            self.gap = exp.disconnected = False


class Receiver:
    def __init__(self, port, offset=0):
        self.offset=offset
        self.busy=False
        self.q = queue.SimpleQueue()
        self.stop = threading.Event()
        self.port = port
        self.thread = threading.Thread(target=self.run,daemon=True)
        self.thread.start()

    def run(self):
        decoder = Decoder()
        decoder.index=self.offset
        while not self.stop.is_set():
            try:
                for s in stream(self.stop,self.port,None,decoder):
                    self.q.put(s)
            except OSError as exc:
                self.busy = "exclusive" in str(exc).lower() or "busy" in str(exc).lower()
                self.q.put(time.monotonic())
                decoder.partial = b""
                decoder.break_next = True
                self.stop.wait(1)

    def drain(self, exp):
        while not self.q.empty():
            s = self.q.get()
            if isinstance(s,float):
                exp.disconnect(s)
            else:
                if exp.disconnected:
                    exp.event(s.receive_timestamp,"Reconnected")
                    exp.proc = Processor()
                    s = replace(s,gap=True)
                exp.disconnected = False
                exp.add(s)


def fmt(v):
    return "N/A" if v is None else f"{v:.1f}"


BG, PANEL, MINT, GOLD = "#091422","#14273b","#57e2c6","#ffc572"
LABELS = dict(target="HR target (%)",participant_id="Participant ID",exercise_type="Exercise type",set_number="Set number",
              baseline_s="Baseline (s)",recovery_s="Recovery (s)",weight="Weight (kg)",next_weight="Next kg",
              exercise_duration="Exercise (s)",distance="Distance (m)",next_distance="Next m",
              duration="Duration (s)",next_duration="Next s",speed="Speed (km/h)",incline="Incline (%)",
              next_incline="Next incline %",external_hr="Sync end BPM",rpe_next="RPE after next")
DEFAULTS = dict(participant_id="",exercise_type="",session="1",set_number="1",baseline_s="60",recovery_s="120")


from portable import chinese_font
ZH = chinese_font()
PAUSED = ("BASELINE_REVIEW","PERFORMANCE_INPUT","COMPLETED","ABORTED")
HINTS = {"RX_RATE":"接收頻率偏離設定，請檢查取樣率", "NO_FINGER":"請將手指放回感測器", "MOTION":"請保持手指與施力穩定",
         "LOW_SQI":"手掌靠桌，指腹輕貼，保持施力不變", "WARMUP":"正在初始化訊號",
         "INSUFFICIENT_PEAKS":"等待足夠的脈搏波谷", "DATA_GAP":"接收中斷，請檢查連線",
         "DISCONNECTED":"裝置已斷線，等待重新連接", "OTHER":"尚無新的有效心率"}


class App:
    def __init__(self,args):
        if getattr(args,"live_demo",False):
            args=copy(args)
            args.no_save=True
            if args.simulate is None:
                args.simulate=70.
        self.decision = None
        self.original_args = copy(args)
        self.args = args
        self.demo_mode=False
        self.paused_at=None
        self.observed_at=None
        self.estimator=LiveRecovery(getattr(args,"target",CFG.target))
        self.result=None
        self.logged=None
        self.sim = args.simulate is not None
        self.speed = 10 if args.fast else 1
        self.exp = self.device = None
        self.fields = dict(DEFAULTS,target=str(self.estimator.target))
        self.fields.update(mode="Fitness",method=METHODS["Fitness"][0],protocol="Fixed distance")
        self.page = "Setup"
        self.message = ""
        plt.style.use("dark_background")
        self.fig = plt.figure(figsize=(12,7.5),facecolor=BG)
        self.fig.canvas.mpl_connect("close_event",lambda e:self.close())
        self.timer = self.fig.canvas.new_timer(interval=160)
        self.timer.add_callback(self.update)
        self.build()
        self.timer.start()
        if getattr(args,"live_demo",False):
            self.start_demo()

    def start_demo(self):
        """先以合成資料走過暖機、基準和運動，再進入即時恢復。"""
        if self.exp and (not self.demo_mode or self.exp.state not in ("PERFORMANCE_INPUT","COMPLETED","ABORTED")):
            return
        try:
            target=validate_target(self.fields["target"])
        except ValueError as exc:
            self.message=str(exc)
            self.build()
            return
        if self.exp and self.exp.state=="PERFORMANCE_INPUT":
            self.exp.act("Abort Experiment",self.clock())
        self.halt()
        self.args=copy(self.original_args)
        self.sim=self.demo_mode=True
        self.paused_at=self.observed_at=None
        if self.args.simulate is None:
            self.args.simulate=70.
        self.args.no_save=True
        self.speed=10 if self.args.fast else 5
        self.fields=dict(DEFAULTS,target=str(target),participant_id="P000",exercise_type="HR demo",
                         baseline_s="20",recovery_s="150",mode="Fitness",method=METHODS["Fitness"][0],protocol="Fixed distance")
        code=getattr(self.args,"push8",None)
        if code:
            self.fields.update(method=next(m for m,k in METHOD8.items() if k==code),
                               exercise_type="pushup",recovery_s=str(REST),weight="0",next_weight="0")
        self.estimator=LiveRecovery(target)
        self.result=self.logged=None
        self.exp=e=Experiment(self.fields,True,None,vars(self.args))
        self.device=Simulator(self.args)
        e.act("Start Baseline",0)
        self.device.advance(e,30)
        if e.state!="READY":
            self.message="Simulation baseline failed. Check simulated resting BPM."
            self.origin=time.monotonic()-30/self.speed
            self.build()
            return
        e.act("Start Exercise",30)
        self.device.advance(e,50)
        e.act("End Exercise / Start Recovery",50)
        self.origin=time.monotonic()-50/self.speed
        self.page="Live"
        self.message=""
        self.build()
        if getattr(self.args,"phase5",False):
            self.open_decision()

    def open_decision(self):
        if self.decision is not None:
            plt.close(self.decision.fig)
        from decision_gui import DecisionView
        self.decision = DecisionView(self)
        self.decision.fig.show()

    def apply_target(self):
        try:
            target=validate_target(self.fields["target"])
            if self.estimator.target!=target:
                self.observed_at=None
            self.estimator.target=target
            self.logged=None
            self.message=""
            if self.exp:
                self.exp.event(self.clock(),f"HR target {target:g}%")
                self.exp.store.meta["target_pct"]=target
                self.exp.store.metadata(self.exp.state)
        except ValueError as exc:
            self.message=str(exc)
        self.update()

    def zh(self,x,y,s,size=10,color="white"):
        artist=self.text(x,y,s,size,color)
        artist.set_fontproperties(ZH)
        artist.set_fontsize(size)
        return artist

    def live_panel(self):
        self.base_label=None
        self.zh(.023,.812,"心率恢復進度   /   HR RECOVERY",10,MINT)
        self.progress=self.text(.022,.745,"—",23)
        self.bar=self.fig.add_axes([.025,.687,.265,.019])
        self.bar.set_axis_off()
        self.zh(.023,.636,"指數模型預估距離心率目標",11)
        self.eta=self.text(.022,.572,"—",25,GOLD)
        self.spread=self.zh(.023,.515,"",9)
        self.tau=self.text(.023,.466,"",10,MINT)
        self.elapsed=self.text(.023,.422,"",9)
        self.field("target",9,True)
        self.button(.023,.275,.274,"Apply HR target (%)",self.apply_target)
        self.zh(.023,.251,"心率目標不代表體力恢復或運動安全",9,GOLD)
        self.forecast_hint=self.zh(.023,.212,"",9)

    def update_forecast(self,e,t,render_only):
        if e.state!="RECOVERY":
            return
        self.result=r=self.estimator.update(e.rows,e.times["exercise_end_timestamp"],t,
                                           e.stats.get("hr_rest"),e.end,e.disconnected or not self.device)
        token=(int(r["elapsed_s"]),r["state"],r["target_pct"],r["hr_end"],r["hr_end_source"])
        if not render_only and token!=self.logged:
            e.store.forecast(r)
            self.logged=token
        if r["state"]=="REACHED" and self.observed_at is None:
            self.observed_at=r["elapsed_s"]
        if self.page!="Live":
            return
        pct=r["progress_pct"]
        self.progress.set_text(("N/A" if pct is None else f"{pct:.1f}%")+f'  /  {r["target_pct"]:g}%')
        self.bar.clear()
        self.bar.set_axis_off()
        self.bar.set_xlim(0,100)
        self.bar.axvspan(0,100,color="#29415b")
        self.bar.axvspan(0,np.clip(pct or 0,0,100),color=MINT)
        self.bar.axvline(r["target_pct"],lw=3,color=GOLD)
        self.eta.set_text("N/A" if r["remaining_s"] is None else f'{r["remaining_s"]:.1f} s')
        rng="資料不足" if r["lower_s"] is None else f'{r["lower_s"]:.1f} – {r["upper_s"]:.1f} s'
        self.spread.set_text("敏感度範圍   "+("—" if r["state"]=="REACHED" else rng))
        self.tau.set_text(f'Tau  {fmt(r["tau_s"])} s     RMSE  {fmt(r["rmse"])}')
        self.elapsed.set_text(f'Elapsed  {r["elapsed_s"]:.1f} s    Target  {fmt(r["target_bpm"])} BPM')
        self.forecast_hint.set_text(MESSAGES[r["state"]].replace("，可在 Performance","\n可在 Performance"))


    def pause_demo(self):
        if not self.demo_mode or self.exp.state!="RECOVERY":
            return
        if self.paused_at is None:
            self.paused_at=self.clock()
            self.advance(self.paused_at)
            if self.exp.state!="RECOVERY":
                self.halt()
                self.page="Review"
        else:
            self.origin=time.monotonic()-self.paused_at/self.speed
            self.paused_at=None
        self.build()

    def clock(self):
        if self.paused_at is not None:
            return self.paused_at
        return (time.monotonic()-self.origin)*self.speed if self.sim else time.monotonic()

    def text(self,x,y,s,size=10,color="white"):
        return self.fig.text(x,y,s,fontsize=size,color=color,va="center")

    def button(self,x,y,w,label,callback,enabled=True,h=.044):
        b = Button(self.fig.add_axes([x,y,w,h]),label,color="#155e68" if enabled else "#152030",
                   hovercolor="#197d82" if enabled else "#152030")
        b.label.set_color("white")
        b.label.set_fontsize(9)
        b.set_active(enabled)
        if enabled:
            b.on_clicked(lambda event:callback())
        else:
            b.label.set_color("#778698")
        self.widgets.append(b)
        return b

    def field(self,k,i,editable):
        y = .76-i*.046
        self.text(.023,y+.016,LABELS.get(k,k.replace("_"," ").title()),9)
        if not editable:
            self.text(.15,y+.016,str(self.fields.get(k,""))[:21],9,MINT)
            return
        box = TextBox(self.fig.add_axes([.15,y,.147,.035]),"",initial=str(self.fields.get(k,"")),
                      color=PANEL,hovercolor="#24516a")
        box.text_disp.set_color("white")
        box.text_disp.set_fontsize(9)
        box.text_disp.set_clip_on(True)
        box.text_disp.set_clip_path(box.ax.patch)
        box.on_text_change(lambda v:self.fields.update({k:v.strip()}))
        self.widgets.append(box)

    def cycle(self,key,choices):
        self.fields[key] = choices[(choices.index(self.fields[key])+1)%len(choices)]
        if key=="mode":
            self.fields["method"]=METHODS[self.fields["mode"]][0]
        self.apply_protocol()
        self.build()

    def apply_protocol(self):
        # 只固定規格，距離與坡度由操作者按實際情況填入。
        if self.fields["method"] in RUN_METHOD8:
            self.fields.update(exercise_type="running",recovery_s=str(REST),protocol="Fixed time",
                               duration=str(RUN_SECONDS),next_duration=str(RUN_SECONDS))
        elif self.fields["method"] in METHOD8:
            self.fields.update(exercise_type="pushup",recovery_s=str(REST),weight="0",next_weight="0")

    def select_eight(self, running=False):
        # 直接切換八條件，保留原有 Fitness 與 Running 入口。
        methods=list(RUN_METHOD8 if running else METHOD8)
        cur=self.fields["method"]
        idx=methods.index(cur)+1 if cur in methods else 0
        self.fields.update(mode="Running" if running else "Fitness",method=methods[idx%len(methods)])
        self.apply_protocol()
        self.build()

    def change(self,page):
        self.page=page
        self.build()

    def build(self):
        for widget in getattr(self,"widgets",[]):
            widget.disconnect_events()
        self.fig.clear()
        self.widgets=[]
        e = self.exp
        state = e.state if e else "IDLE"
        ready = not e
        mode = self.fields["mode"]
        title = f"SIMULATION   {self.speed}x" if self.sim else "MAX30102   /   HARDWARE"
        self.text(.022,.959,title+("   ·   NO SAVE" if self.args.no_save else ""),12,GOLD if self.sim else MINT)
        self.text(.329,.959,f'{self.fields["participant_id"][:10]}   /   {mode}   /   {self.fields["method"]}    Set {str(self.fields["set_number"])[:4]}',10)
        self.text(.82,.959,state,10,MINT)
        self.button(.02,.88,.074,"Setup",lambda:self.change("Setup"))
        self.button(.099,.88,.08,"Live HR",lambda:self.change("Live"),state=="RECOVERY")
        self.button(.184,.88,.114,"Performance",lambda:self.change("Performance"))
        if self.demo_mode and state=="RECOVERY" and self.page=="Live":
            self.button(.022,.148,.275,"Pause demo" if self.paused_at is None else "Resume demo",self.pause_demo,h=.031)
        if self.page=="Setup":
            self.button(.02,.818,.102,mode,lambda:self.cycle("mode",list(METHODS)),ready)
            self.button(.126,.818,.171,self.fields["method"],lambda:self.cycle("method",METHODS[mode]),ready)
            for i,k in enumerate(DEFAULTS):
                self.field(k,i,ready and not (self.fields["method"] in ALL_METHOD8 and k in ("exercise_type","recovery_s")))
            for i,n in enumerate([60,90,120,180]):
                self.button(.02+i*.07,.485,.064,str(n)+" s",lambda n=n:self.preset(n),ready and self.fields["method"] not in ALL_METHOD8)
            if ready:
                self.field("target",7,True)
            else:
                self.text(.021,.448,f"HR target  {self.estimator.target:g}%",9)
            self.text(.021,.41,"Baseline   /   valid BPM only",10,MINT)
            self.base_label=self.text(.021,.343,"",9)
            if ready:
                self.button(.022,.295,.273,"Live recovery demo",self.start_demo)
                self.button(.022,.248,.273,"Pushup 8  /  Next condition",self.select_eight,h=.039)
                self.button(.022,.201,.273,"Running 8  /  Next condition",lambda:self.select_eight(True),h=.039)
                if self.fields["method"] in ALL_METHOD8:
                    from pushup8 import PLAN8, STATES
                    code=ALL_METHOD8[self.fields["method"]]
                    self.zh(.022,.18,f"{code}   {PLAN8[code][1]}    肌酸補充 {STATES[code[0]]}    120 秒",10,MINT)
            self.zh(.021,.151,"心率目標不代表體力恢復或運動安全",9,GOLD)
        elif self.page=="Review" and state=="PERFORMANCE_INPUT":
            self.base_label=None
            self.zh(.022,.80,"模擬量測結束",15,MINT)
            self.text(.022,.725,f'HR target   {self.estimator.target:g} %',13)
            elapsed=e.stop-e.times["exercise_end_timestamp"]
            self.zh(.022,.655,f"已記錄 {elapsed:.1f} 秒恢復資料",11)
            result="未觀察到達標" if self.observed_at is None else f"首次顯示達標於 {self.observed_at:.1f} 秒"
            self.zh(.022,.59,result,11,GOLD)
            self.zh(.022,.50,"這是模擬心率進度，不能用來判定\n運動安全或下一組表現。",10)
            self.zh(.022,.355,"按 Replay live demo 重播",10,MINT)
        elif self.page=="Live" and state=="RECOVERY":
            self.live_panel()
        else:
            self.base_label=None
            editable = state not in ("COMPLETED","ABORTED")
            if mode=="Running":
                self.button(.02,.818,.275,self.fields["protocol"],
                            lambda:self.cycle("protocol",["Fixed distance","Fixed time"]),editable and self.fields["method"] not in RUN_METHOD8)
            else:
                self.text(.022,.84,"Same exercise and load  /  RPE 0–10",9,MINT)
            for i,k in enumerate((FIT if mode=="Fitness" else RUN)+RPE+["external_hr","notes"]):
                self.field(k,i,editable and not (self.fields["method"] in RUN_METHOD8 and k in ("duration","next_duration")))
            self.text(.022,.208,"Sync end BPM = external reference only",9,GOLD)
            if state=="RECOVERY":
                self.button(.022,.154,.27,"Apply synced end BPM",self.apply_reference)
        self.live=self.text(.329,.894,"",11,MINT)
        self.reason=self.text(.329,.853,"",9,GOLD)
        self.reason.set_fontproperties(ZH)
        self.reason.set_fontsize(10)
        self.metrics=self.text(.329,.809,"",10)
        self.hrr=self.text(.329,.776,"",9)
        self.ml_line=self.zh(.329,.735,"",11,MINT)
        self.curve=self.fig.add_axes([.39,.438,.58,.263])
        self.wave=self.fig.add_axes([.39,.244,.58,.115])
        self.info=self.text(.33,.181,"",9,GOLD)
        choices = e.actions() if e else ["Start Baseline"]
        names = list(dict.fromkeys(a for group in ACTIONS.values() for a in group))
        names.remove("New Experiment")
        names.remove("Extend Baseline")
        if state=="BASELINE_REVIEW":
            names[names.index("Start Exercise")]="Extend Baseline"
        names += ["Save Experiment","Abort Experiment","New Experiment"]
        for i,label in enumerate(names):
            self.button(.02+(i%4)*.242,.095-(i//4)*.061,.233,label,
                        lambda label=label:self.click(label),label in choices)
        if self.demo_mode and state in ("PERFORMANCE_INPUT","COMPLETED","ABORTED"):
            self.button(.022,.149,.272,"Replay live demo",self.start_demo)
        if state in ("RECOVERY","PERFORMANCE_INPUT","COMPLETED") and (mode=="Fitness" or self.fields["method"] in RUN_METHOD8):
            self.button(.818,.913,.15,"ML / Strategy",self.open_decision,h=.033)
        self.update(render_only=True)

    def apply_reference(self):
        try:
            self.exp.reference(self.clock(),self.fields.get("external_hr"))
            self.message="End HR source updated"
        except ValueError as exc:
            self.message=str(exc)
        self.update()

    def preset(self,n):
        self.fields["recovery_s"]=str(n)
        self.build()

    def advance(self,t):
        if self.device is None:
            return
        if self.sim:
            self.device.advance(self.exp,t)
        else:
            self.device.drain(self.exp)
        self.exp.tick(t)

    def halt(self):
        if isinstance(self.device,Receiver):
            self.device.stop.set()
            self.device.thread.join(timeout=.4)
        self.device=None

    def click(self,label):
        try:
            self.message=""
            if label=="New Experiment":
                self.exp=None
                if self.demo_mode:
                    self.demo_mode=False
                    self.paused_at=self.observed_at=None
                    self.args=copy(self.original_args)
                    self.sim=self.args.simulate is not None
                    self.speed=10 if self.args.fast else 1
                    self.fields=dict(DEFAULTS,mode="Fitness",method=METHODS["Fitness"][0],protocol="Fixed distance",set_number="0",target=str(self.estimator.target))
                self.result=self.logged=None
                self.fields={k:self.fields[k] for k in list(DEFAULTS)+["mode","method","protocol","target"]}
                self.fields["set_number"]=str(int(self.fields["set_number"])+1)
                self.apply_protocol()
                self.change("Setup")
                return
            if not self.exp:
                self.apply_protocol()
                self.estimator=LiveRecovery(self.fields["target"])
                self.exp=Experiment(self.fields,self.sim,None if self.args.no_save else ROOT,vars(self.args))
                self.exp.store.meta["target_pct"]=self.estimator.target
                self.origin=time.monotonic()
            if not self.device and label in ("Start Baseline","Extend Baseline"):
                self.device=Simulator(self.args) if self.sim else Receiver(self.args.port,self.exp.next_index)
                if self.sim:
                    self.device.i=math.ceil(self.clock()*FS)
            t=self.clock()
            self.advance(t)
            e=self.exp
            if label=="Save Experiment":
                from experiment import performance
                if performance(e.s["mode"],self.fields) != e.result:
                    raise ValueError("Fields changed. Record Next Performance again.")
            e.act(label,t,self.fields)
            if e.state=="RECOVERY":
                self.page="Live"
            if e.state in PAUSED:
                self.halt()
            if e.state=="PERFORMANCE_INPUT":
                self.page="Review" if self.demo_mode else "Performance"
            if e.state in ("ABORTED","COMPLETED"):
                self.message=str(e.store.path.relative_to(ROOT) if e.store.path else "No files written")
        except (ValueError,OSError) as exc:
            self.message=str(exc)
        self.build()

    def close(self):
        self.timer.stop()
        if self.decision is not None:
            plt.close(self.decision.fig)
            self.decision=None
        if self.exp and "Abort Experiment" in self.exp.actions():
            t=self.clock()
            if self.device:
                self.advance(t)
            self.exp.act("Abort Experiment",t)
        self.halt()

    def update(self,render_only=False):
        e=self.exp
        self.info.set_text(self.message[-100:])
        if self.decision is not None:
            if self.decision.exp is not e or e.state=="ABORTED":
                plt.close(self.decision.fig)
                self.decision=None
        if not e:
            if render_only:
                self.fig.canvas.draw_idle()
            return
        t=self.clock()
        old=e.state
        if self.device and not render_only:
            try:
                self.advance(t)
            except OSError as exc:
                self.halt()
                self.message=f"Capture stopped: {exc}"
                self.info.set_text(self.message)
                return
        if self.decision is not None:
            self.decision.refresh(t)
        if old!=e.state:
            if e.state in PAUSED:
                self.halt()
            if e.state=="PERFORMANCE_INPUT":
                self.page="Review" if self.demo_mode else "Performance"
            self.build()
            return
        last=e.recent[-1] if e.recent else None
        if not self.sim and last:
            # drain 期間可能收到更新的主機時間戳，不能誤判為來自未來的樣本。
            t=max(t,last["receive_timestamp"])
        fresh=last and self.device and not e.disconnected and t-last["receive_timestamp"]<=GAP
        r=last if fresh else {}
        self.live.set_text(f'BPM {fmt(r.get("bpm"))}     SQI {r.get("signal_quality",0):.2f}     Finger {r.get("finger_detected","—")}     Motion {r.get("motion","—")}     RX {fmt(r.get("rx_hz"))} Hz')
        why = ""
        if e.state in PAUSED or not self.device:
            hint = e.warning or "量測已停止"
        elif e.disconnected:
            why = "DISCONNECTED"
        elif not fresh:
            why = "DATA_GAP" if e.gap_reported else "WARMUP"
        elif not valid(r):
            why = "|".join(k for k in HINTS if k in reasons(r))
        elif e.state=="WARMUP":
            hint = f"正在確認心率穩定，需連續 {C.warmup_s:g} 秒，尚未開始計時"
        elif e.state=="READY":
            hint = "基準量測通過，可按 Start Exercise 記錄運動開始"
        else:
            hint = "訊號有效"
        if why:
            hint = HINTS.get(why.split("|")[0],"請檢查訊號")
            if e.disconnected and getattr(self.device,"busy",False):
                hint = "序列埠可能被占用，請關閉其他讀取程式，系統會自動重試"
        if fresh and r.get("bpm_method")=="IR+Red":
            hint += "  IR+Red"
        timer = f"實驗倒數 {max(0,e.deadline-t):.1f} 秒" if e.deadline is not None else ""
        if self.paused_at is not None and e.state=="RECOVERY":
            timer="模擬已暫停   "+timer
        self.reason.set_text(f"{timer}   {hint}   {why}")
        b,self.diag = e.baseline_view(t) if e.state in ("WARMUP","BASELINE","BASELINE_REVIEW","READY") else (e.stats,None)
        if self.base_label:
            self.base_label.set_text(f'Mean {fmt(b.get("baseline_mean_hr"))}     Median {fmt(b.get("baseline_median_hr"))}\nSD {fmt(b.get("baseline_std_hr"))}     SQI {b.get("baseline_mean_sqi") or 0:.2f}\nValid {b.get("baseline_valid_ratio",0):.1%}')
        m=e.metrics(t)
        rest=e.stats.get("hr_rest")
        peak=e.end["hr_end"]
        ratio=m["valid_ratio"] if "exercise_end_timestamp" in e.times else b.get("baseline_valid_ratio",0)
        self.metrics.set_text(f'Rest {fmt(rest)}    End {fmt(peak)}  ({e.end["hr_end_source"]})    Valid {ratio:.1%}    Latency {fmt(m["recovery_latency"])} s')
        self.hrr.set_text("    ".join(f'HRR{n} {fmt(m[f"hrr{n}"])}' for n in TARGETS))
        if self.diag and not self.message:
            d = self.diag
            self.info.set_text(f'Valid {d["valid_s"]:.1f} s      Invalid {d["invalid_s"]:.1f} s      Required {d["required_s"]:.1f} s')
        elif not self.message:
            if e.result:
                self.info.set_text(f'Retention (%)   {fmt(e.result["retention_pct"])}   {e.result["retention_reason"] or ""}')
            elif peak is None:
                self.info.set_text("Relative (not HRR)   "+"   ".join(f'{n}s {fmt(m[f"relative{n}"])}' for n in TARGETS))
        try:
            self.update_forecast(e,t,render_only)
        except OSError as exc:
            self.halt()
            self.message=f"Capture stopped: {exc}"
            self.info.set_text(self.message)
            return
        self.update_ml_line(e,t)
        self.plot(e,t,m,rest,peak)
        self.fig.canvas.draw_idle()

    def update_ml_line(self,e,t):
        """主畫面也顯示預測，避免第二視窗被遮住時只看到實驗倒數。"""
        line = ""
        if e.state in ("RECOVERY","PERFORMANCE_INPUT","COMPLETED") and (e.s["mode"]=="Fitness" or e.s["method"] in RUN_METHOD8):
            d=self.decision
            if d is None:
                line="按右上角 ML / Strategy 查看心率預測與倒數"
            elif d.display_forecast:
                values="    ".join(f"{n}s  {v:.1f}" for n,v in sorted(d.display_forecast.items()))
                line=f"ML 預測 (BPM)    {values}    目標 {d.recovery}%   "
                line+=f"第 {d.eta} 秒" if d.eta else ("四點未達" if d.ratios else "缺有效終點")
            elif e.state=="RECOVERY" and t-e.times["exercise_end_timestamp"]<30 and not e.disconnected:
                sec=max(0,int(t-e.times["exercise_end_timestamp"]))
                line=f"ML 預測    正在收集運動後訊號  {sec} / 30 秒"
            else:
                line="ML 預測    "+d.ml_status[:48]
        self.ml_line.set_text(line)

    def plot(self,e,t,m,rest,peak):
        ax,w=self.curve,self.wave
        for a in (ax,w):
            a.clear()
            a.set_facecolor(PANEL)
            a.grid(alpha=.12)
            a.tick_params(labelsize=8,colors="#bed3e7")
            a.xaxis.label.set_color("#bed3e7")
            a.yaxis.label.set_color("#bed3e7")
        ax.set_ylabel("Heart rate (BPM)",fontsize=9)
        ax.set_xlabel("Time after exercise (s)",fontsize=9)
        ax.set_xlim(0,e.s["recovery_s"])
        for n in TARGETS:
            ax.axvline(n,ls=":",color="#768da3")
            if m[f"hrr{n}"] is not None:
                ax.plot(n,m[f"hr{n}"],"o",color=GOLD,clip_on=False)
        for v,color in [(rest,"#75aaff"),(peak,GOLD)]:
            if v is not None:
                ax.axhline(v,color=color,ls="--")
        start=e.times.get("exercise_end_timestamp")
        if start is not None:
            x,y=[],[]
            cursor=0.
            for r in e.rows:
                if valid(r):
                    d=r["estimated_sample_time"]-start
                    if d-cursor>.03:
                        ax.axvspan(cursor,d,color="#de626c",alpha=.18)
                        x.append(np.nan)
                        y.append(np.nan)
                    x.append(d)
                    y.append(r["bpm"])
                    cursor=d+1/FS
            stop=(e.stop if e.stop is not None else t)-start
            if stop>cursor:
                ax.axvspan(cursor,stop,color="#de626c",alpha=.18)
            ax.plot(x,y,color=MINT)
            if e.state=="RECOVERY" and self.result:
                r=self.result
                if r["target_bpm"] is not None:
                    ax.axhline(r["target_bpm"],ls=":",color="#c4a1ff")
                if r["state"]=="FORECAST":
                    future=np.linspace(stop,stop+r["remaining_s"],100)
                    def trend(tau):
                        return rest+(peak-rest)*np.exp(-future/tau)
                    ax.set_xlim(0,max(e.s["recovery_s"],future[-1]+2))
                    ax.plot(future,trend(r["tau_s"]),"--",color=GOLD)
                    ax.plot(future[-1],r["target_bpm"],"D",color="#c4a1ff")
                    if "tau_bounds" in r:
                        lo,hi=r["tau_bounds"]
                        ax.fill_between(future,trend(lo),trend(hi),color=GOLD,alpha=.2)
        if self.decision is not None and self.decision.display_forecast:
            pred=self.decision.display_forecast
            ax.set_xlim(0,max(ax.get_xlim()[1],max(pred)+5))
            ax.plot(list(pred),list(pred.values()),"s",color="#ff86bc",ms=7,label="ML prediction")
            ax.legend(loc="upper right",fontsize=8)
        if self.diag:
            ax.clear()
            ax.set_axis_off()
            d = self.diag
            title = f'基準量測  {d["elapsed_s"]:.1f} / {e.required_s:g} 秒     有效門檻 {C.baseline_ratio:.0%}     各原因可能重疊'
            if e.state=="WARMUP":
                span = e.stable[-1][0]-e.stable[0][0] if e.stable else 0.
                title = f"暖機不列入基準量測。連續穩定 {span:.1f} / {C.warmup_s:g} 秒。下列為正式量測累計。"
            if e.state=="BASELINE_REVIEW":
                title = f'有效時間不足，按 Extend Baseline 延長 {C.extension_s:g} 秒，或按 Start Baseline 重測'
            ax.text(.01,.95,title,transform=ax.transAxes,fontproperties=ZH,color=GOLD,va="top")
            for i,(key,value) in enumerate(d["reasons"].items()):
                ax.text(.01+.51*(i//5),.72-.15*(i%5),f"{key:<20} {value:6.1f} s",
                        transform=ax.transAxes,fontsize=10,family="monospace",color=MINT if value else "#91a6bd")
        else:
            ax.set_axis_on()
        w.set_xlim(-10,0)
        w.set_ylabel("IR filtered",fontsize=9)
        if e.recent:
            anchor=t if self.device else e.recent[-1]["estimated_sample_time"]
            w.plot([r["estimated_sample_time"]-anchor for r in e.recent],
                   [np.nan if r["segment_start"] else r["ir_filtered"] for r in e.recent],color=MINT,lw=1)


def demo_window():
    """從離線首頁另開示範視窗，固定模擬且不寫入實驗檔。"""
    from types import SimpleNamespace
    args=SimpleNamespace(live_demo=True,simulate=70.,initial=160.,tau=45.,
                         delay=0.,artifact="none",fast=False,no_save=True)
    with plt.style.context("dark_background"):
        app=App(args)
        app.fig.canvas.manager.set_window_title("SIMULATION  /  Live HR recovery")
    return app


def launch(args):
    if args.fast and args.simulate is None and not args.live_demo:
        raise SystemExit("--fast requires --simulate")
    number(args.tau,"tau",.01,3600)
    number(args.delay,"delay",0,3600)
    number(args.initial,"initial",40,210)
    app=App(args)
    try:
        plt.show()
    finally:
        app.close()


if __name__=="__main__":
    from ppg_monitor import main
    import sys
    sys.argv.append("--experiment")
    main()
