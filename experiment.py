"""實驗狀態機。所有時間由同一單調時鐘傳入，與訊號可用性分離。"""
import math
import re
from collections import deque

from experiment_storage import Storage, ROOT
from recovery_analysis import baseline_segments, endpoint, recovery, valid, C, FRESH
from serial_reader import FS, GAP
from signal_processing import Processor

from pushup8 import METHOD8, REST
from running8 import RUN_METHOD8, RUN_SECONDS

METHODS = {
    "Fitness": ["F1 Passive Recovery", "F2 Agonist Static Stretching",
                "F3 Antagonist Static Stretching", "F4 Paced Breathing"] + list(METHOD8),
    "Running": ["R1 Passive Standing", "R2 Active Walking", "R3 Hands on Knees", "R4 Hands on Head"] + list(RUN_METHOD8)}
ACTIONS = {"IDLE": ["Start Baseline"], "WARMUP": [], "BASELINE": [],
           "BASELINE_REVIEW": ["Start Baseline", "Extend Baseline"], "READY": ["Start Exercise", "Start Baseline"],
           "EXERCISE": ["End Exercise / Start Recovery"], "RECOVERY": ["End Recovery"],
           "PERFORMANCE_INPUT": ["Record Next Performance"], "COMPLETED": ["New Experiment"],
           "ABORTED": ["New Experiment"]}
RPE = ["rpe_before", "rpe_after", "rpe_next"]
FIT = ["weight", "target_reps", "actual_reps", "exercise_duration", "next_weight", "next_reps"]
RUN = ["distance", "duration", "speed", "incline", "next_distance", "next_duration", "next_incline"]


def number(value, key, lo=0, hi=1e6, integer=False):
    try:
        v = float(value)
        if math.isfinite(v) and lo <= v <= hi and (not integer or v.is_integer()):
            return int(v) if integer else v
    except (ValueError, TypeError):
        pass
    raise ValueError(f"Check {key} ({lo:g} to {hi:g})")


def setup(d):
    s = {k:str(d.get(k, "")).strip() for k in ("participant_id", "mode", "method", "exercise_type")}
    if not re.fullmatch(r"P[0-9]{3,8}", s["participant_id"]):
        raise ValueError("Use anonymous ID P001 to P99999999")
    if s["method"] not in METHODS.get(s["mode"], []):
        raise ValueError("Select matching method")
    if not 1 <= len(s["exercise_type"]) <= 80:
        raise ValueError("Enter exercise type (1-80 characters)")
    for k in ("session", "set_number", "baseline_s", "recovery_s"):
        s[k] = number(d.get(k), k, 1, 3600 if k.endswith("_s") else 9999, True)
    if s['method'] in METHOD8:
        if s['exercise_type'].lower() not in ('pushup','伏地挺身') or s['recovery_s'] != REST:
            raise ValueError("Pushup protocol requires pushup and 120 s")
        s['exercise_type']='pushup'
    if s['method'] in RUN_METHOD8:
        if s['exercise_type'] != 'running' or s['recovery_s'] != REST:
            raise ValueError('Running 8 requires running and 120 s recovery')
    return s


def performance(mode, d):
    result = dict(protocol="Reps" if mode=="Fitness" else d.get("protocol"), notes=str(d.get("notes","")).strip())
    if len(result["notes"]) > 500:
        raise ValueError("Notes exceed 500 characters")
    for k in FIT+RUN+RPE+["external_hr"]:
        value = d.get(k)
        if (k in (RUN if mode=="Fitness" else FIT)) or value in (None,""):
            result[k] = None
            continue
        lo, hi = (0,10) if k in RPE else (-50,100) if "incline" in k else (1,300) if k=="external_hr" else (0,1e6)
        result[k] = number(value,k,lo,hi,"reps" in k)
    if mode=="Fitness":
        keys = ("actual_reps","next_reps","weight","next_weight")
    elif result["protocol"]=="Fixed distance":
        keys = ("duration","next_duration","distance","next_distance","incline","next_incline")
    elif result["protocol"]=="Fixed time":
        keys = ("distance","next_distance","duration","next_duration","incline","next_incline")
    else:
        raise ValueError("Select running protocol")
    a,b,x,y = [result[k] for k in keys[:4]]
    reason = None
    if any(result[k] is None for k in keys):
        reason = "Missing data"
    elif x!=y or result["incline"]!=result["next_incline"]:
        reason = "Conditions differ"
    elif not a or (mode=="Running" and (not x or not b)):
        reason = "Invalid denominator or condition"
    result.update(previous_performance=a, next_performance=b, retention_reason=reason,
                  retention_pct=None if reason else 100*(a/b if result["protocol"]=="Fixed distance" else b/a))
    return result


class Experiment:
    def __init__(self, settings, simulation=False, root=ROOT, options=None):
        self.s = setup(settings)
        self.store = Storage(self.s, simulation, root)
        self.store.meta["options"] = options or {}
        self.state = "IDLE"
        self.proc = Processor()
        self.recent = deque(maxlen=FS*10)
        self.base, self.exercise, self.rows = [], deque(maxlen=FS*10), []
        self.stats, self.end, self.result = {}, endpoint([],0), {}
        self.times = {}
        self.warning = ""
        self.deadline = self.stop = None
        self.disconnected = False
        self.gap_reported = False
        self.last_rx = None
        self.next_index = 0
        self.segments = []
        self.stable = deque()
        self.outages = []
        self.required_s = self.s["baseline_s"]
        self.store.meta["baseline_history"] = []

    def baseline_view(self,t):
        parts = list(self.segments)
        if self.state=="BASELINE":
            parts.append((self.base,self.segment_start,min(t,self.deadline)))
        return baseline_segments(parts,self.required_s,self.outages)

    def checkpoint(self,t,aborted=False):
        self.stats, diag = self.baseline_view(t)
        self.segments.append((self.base,self.segment_start,t))
        if aborted:
            self.stats["hr_rest"] = None
        self.store.meta["baseline_history"].append(dict(
            attempt_start=self.times["baseline_start"], segment_start=self.segment_start,
            segment_end=t, extension=len(self.segments)-1, aborted=aborted,
            **self.stats, **diag))

    def warmup(self,r):
        # 暖機必須是連續穩定的新分析值，不能靠重複輸出的 BPM 累計。
        if not valid(r):
            self.stable.clear()
            return
        t = r["analysis_end"]
        if self.stable and t == self.stable[-1][0]:
            return
        if self.stable and t-self.stable[-1][0] > FRESH:
            self.stable.clear()
        self.stable.append((t,r["bpm"]))
        while self.stable:
            rates = [v for _,v in self.stable]
            if max(rates)-min(rates) <= C.warmup_range_bpm:
                break
            self.stable.popleft()
        if t-self.stable[0][0] >= C.warmup_s-1e-9:
            self.segment_start = t
            if not self.segments:
                self.times["baseline_start"] = t
            self.deadline = t+(C.extension_s if self.segments else self.s["baseline_s"])
            self.transition(t,"BASELINE","Stable BPM; timing started")

    def actions(self):
        choices = list(ACTIONS[self.state])
        if self.state=="PERFORMANCE_INPUT" and self.result:
            choices.append("Save Experiment")
        if self.state not in ("COMPLETED","ABORTED"):
            choices.append("Abort Experiment")
        return choices

    def event(self, t, label):
        self.store.append("events", dict(timestamp=t, state=self.state, event=label))

    def disconnect(self, t):
        if self.state in ("IDLE","BASELINE_REVIEW","PERFORMANCE_INPUT","ABORTED","COMPLETED"):
            return
        if not self.disconnected:
            self.outages.append([t,float("inf")])
            self.stable.clear()
            self.event(t,"DISCONNECTED|DATA_GAP")
            self.store.interrupt(t,self.state,"DISCONNECTED|DATA_GAP")
        self.disconnected = self.gap_reported = True

    def transition(self, t, state, label):
        self.state = state
        self.event(t, label)
        self.store.metadata(state)

    def tick(self, t):
        # 晚到的 GUI tick 不能把正常結束後的時間算成缺口。
        check = min(t,self.deadline) if self.deadline is not None else t
        if (self.state in ("WARMUP","BASELINE","READY","EXERCISE","RECOVERY") and not self.gap_reported
                and self.last_rx is not None and check-self.last_rx > GAP):
            self.gap_reported = True
            self.stable.clear()
            self.event(check,"DATA_GAP")
            self.store.interrupt(check,self.state,"DATA_GAP")
        if self.deadline is None or t < self.deadline:
            return
        end = self.deadline
        if self.state=="BASELINE":
            self.checkpoint(end)
            self.deadline = None
            if self.stats["hr_rest"] is None:
                self.warning = "有效時間不足，請延長量測或重新開始。"
                self.transition(end,"BASELINE_REVIEW","Baseline insufficient")
            else:
                self.transition(end,"READY","Baseline accepted")
        elif self.state=="RECOVERY":
            self.finish_recovery(end,"Timer elapsed")

    def finish_recovery(self,t,label):
        self.stop = t
        self.deadline = None
        self.times["recovery_stop"] = t
        self.transition(t,"PERFORMANCE_INPUT",label)

    def add(self, sample):
        self.tick(sample.estimated_sample_time)
        if self.state in ("COMPLETED","ABORTED","PERFORMANCE_INPUT","IDLE","BASELINE_REVIEW"):
            return
        r = dict(source=self.store.meta["source"], state=self.state, **vars(sample), **self.proc.push(sample))
        if self.outages and math.isinf(self.outages[-1][1]):
            self.outages[-1][1] = sample.receive_timestamp
        if self.state=="WARMUP":
            self.warmup(r)
            r["state"] = self.state
        self.next_index = sample.sample_index+1
        self.last_rx = sample.receive_timestamp
        self.gap_reported = False
        self.store.sample(r)
        self.recent.append(r)
        if self.state=="BASELINE":
            self.base.append(r)
        elif self.state=="EXERCISE":
            self.exercise.append(r)
        elif self.state=="RECOVERY" and sample.estimated_sample_time >= self.times["exercise_end_timestamp"]:
            self.rows.append(r)

    def reference(self,t,value):
        if self.state!="RECOVERY":
            raise ValueError("Reference input unavailable")
        v = None if value in ("",None) else number(value,"external_hr",1,300)
        self.end = endpoint(self.exercise,self.times["exercise_end_timestamp"],v)
        self.event(t,f"External reference: {v}")

    def metrics(self,t):
        start = self.times.get("exercise_end_timestamp",t)
        return recovery(self.rows,start,self.stop if self.stop is not None else t,
                        self.stats.get("hr_rest"),self.end["hr_end"])

    def act(self, action,t,fields=None):
        self.tick(t)
        if action not in self.actions() or action=="New Experiment":
            raise ValueError("Action unavailable")
        self.warning = ""
        if action in ("Start Baseline","Extend Baseline"):
            if action=="Start Baseline":
                self.segments.clear()
                self.stats = {}
                self.times.pop("baseline_start",None)
                self.required_s = self.s["baseline_s"]
            else:
                self.required_s += C.extension_s
            self.last_rx = t
            self.base = []
            self.disconnected = self.gap_reported = False
            self.recent.clear()
            self.stable.clear()
            self.proc = Processor()
            self.deadline = None
            self.transition(t,"WARMUP",action)
        elif action=="Start Exercise":
            self.times["exercise_start"] = t
            self.transition(t,"EXERCISE",action)
        elif action.startswith("End Exercise"):
            self.times["exercise_end_timestamp"] = t
            self.end = endpoint(self.exercise,t)
            self.deadline = t+self.s["recovery_s"]
            self.transition(t,"RECOVERY",action)
        elif action=="End Recovery":
            self.finish_recovery(t,action)
        elif action=="Record Next Performance":
            result = performance(self.s["mode"], fields or {})
            if self.s["method"] in METHOD8 and (result["weight"] != 0 or result["next_weight"] != 0):
                raise ValueError("Bodyweight pushup requires both weights to be 0")
            if self.s["method"] in RUN_METHOD8 and (
                    result["protocol"] != "Fixed time" or
                    any(result[k] != RUN_SECONDS for k in ("duration","next_duration"))):
                raise ValueError("Running 8 requires two 60 s fixed-time runs")
            self.result = result
            self.end = endpoint(self.exercise,self.times["exercise_end_timestamp"],self.result["external_hr"])
            self.event(t,action)
            self.store.meta["performance"] = self.result
            self.store.metadata(self.state)
        else:
            final = "COMPLETED" if action=="Save Experiment" else "ABORTED"
            if self.state=="BASELINE":
                self.checkpoint(t,aborted=True)
            self.deadline = None
            if self.state=="RECOVERY":
                self.stop = t
                self.times["recovery_stop"] = t
            self.event(t,action)
            self.store.append("events", dict(timestamp=t,state=final,event=final))
            self.summary = dict(state=final, **self.times, **self.stats, **self.end,
                                **self.metrics(t), **self.result)
            self.store.finish(self.summary)
            self.state = final
