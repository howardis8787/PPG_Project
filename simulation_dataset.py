"""固定亂數種子的合成對照資料，只寫入 simulation 子目錄。"""
import argparse
import json
from uuid import uuid4
from functools import lru_cache
import tempfile

import numpy as np

from analysis_data import ROOT, analyze, write
from experiment import METHODS
from running8 import ALL_METHOD8
from serial_reader import FS, synthetic
from analysis_data import parse

SCENARIOS=("ideal","noisy","delay","gap","nonexp","flat")


# 完整示範只保留生成器當次的合成頻率，開啟單筆時才建立 50 Hz 波形。
# 不對使用者載入的歷史心率檔補造波形。
_DEMO_WAVES = {}


@lru_cache(maxsize=1)
def full_demo():
    (ROOT/".cache").mkdir(exist_ok=True)
    temp=tempfile.TemporaryDirectory(prefix="preview_",dir=ROOT/".cache")
    path=generate(6,42,ROOT/temp.name,scenario="noisy",duration=180,raw="preview")
    return temp,path


def preview_signal(uid):
    y=_DEMO_WAVES[uid]
    phase=0.
    samples=[]
    for i in range((len(y)-1)*5):
        phase+=y[i//5]/(60*FS)
        red,ir=synthetic(phase,60)
        samples.append(dict(source="simulation",state="RECOVERY",estimated_sample_time=i/FS,
                            receive_timestamp=i/FS,red_raw=red,ir_raw=ir,sample_index=i,rx_hz=FS))
    return parse(samples,True)


def generate(participants=10,seed=42,root=ROOT/"data",scenario="mixed",control="null",
             rest=70,initial=160,tau=45,intensity=30,duration=180,noise=1.5,drift=0.,
             motion=False,missing=0.,delay=0.,retention=85,rpe=6,raw=False):
    if not (participants>0 and 0<duration<=3600 and tau>0 and 40<=rest<initial<=210
            and 0<=missing<=1 and noise>=0 and delay>=0 and intensity>0 and 0<=rpe<=10):
        raise ValueError("Invalid simulation parameters")
    rng=np.random.default_rng(seed)
    base=root/"simulation"/("SIMULATION_"+uuid4().hex[:10])
    base.mkdir(parents=True)
    table=[]
    for p in range(participants):
        variation=rng.normal(0,1,3) if participants>1 else np.zeros(3)
        low=rest+variation[0]*3
        high=initial+variation[1]*4
        for mode,methods in METHODS.items():
            # 舊版合成對照保留原八種方法，不模擬肌酸效應。
            for j,method in enumerate(m for m in methods if m not in ALL_METHOD8):
                for rep in range(3):
                    kind=SCENARIOS[(p*3+rep)%6] if scenario=="mixed" else scenario
                    effect=j if control=="positive" else 0
                    true_tau=tau*np.exp(.12*variation[2]-.12*effect)
                    uid=f"SIMULATION_{seed}_{p:03}_{method[:2]}_{rep}"
                    folder=base/uid
                    folder.mkdir()
                    load=intensity if mode=="Fitness" else intensity/3
                    info=dict(experiment_id=uid,participant_id=f"P{p+1:03}",source="simulation",
                              mode=mode,method=method,session=rep+1,set_number=rep+1,
                              exercise_type="Row" if mode=="Fitness" else "Treadmill",
                              weight=load if mode=="Fitness" else None,speed=load if mode=="Running" else None,
                              incline=0 if mode=="Running" else None,protocol="Reps" if mode=="Fitness" else "Fixed time",
                              duration=60 if mode=="Running" else None,intensity=load,
                              recovery_s=duration,recovery_stop=duration,exercise_end_timestamp=0,
                              hr_rest=low,hr_end=high,hr_end_source="External Reference",
                              state="COMPLETED",scenario=kind,control=control,seed=seed,
                              true_tau=true_tau if kind not in ("flat","nonexp") else None,
                              rpe_before=float(np.clip(rpe+rng.normal(),0,10)),
                              retention_pct=retention+3*effect+variation[2]+rng.normal(0,3))
                    lag=max(delay,10 if kind=="delay" else 0)
                    if lag:
                        info.update(hr_end=None,hr_end_source="Missing")
                    t=np.arange(duration*10+1)/10
                    y=low+(high-low)*np.exp(-t/true_tau)
                    if kind=="flat":
                        y[:]=high
                    if kind=="nonexp":
                        y=low+(high-low)/(1+np.exp((t-duration*.45)/7))
                    y+=drift*np.sin(t/18)+rng.normal(0,0 if kind=="ideal" else noise,len(t))
                    bad=rng.random(len(t))<missing
                    series=[]
                    for i,sec in enumerate(t):
                        gap=bool(bad[i] or (kind=="gap" and 40<=sec<55))
                        move=bool(motion and 22<=sec<26)
                        good=sec>=lag and not gap and not move
                        series.append(dict(source="simulation",state="RECOVERY",estimated_sample_time=sec,
                            receive_timestamp=sec,analysis_start=sec,analysis_end=sec,bpm=y[i] if good else None,
                            signal_quality=.95 if good else 0.,finger_detected=sec>=lag,motion=move,
                            gap=gap and (i==0 or series[-1]["valid"]),valid=bool(good),
                            invalid_reason="" if good else "DATA_GAP" if gap else "MOTION" if move else "NO_FINGER"))
                    features,_,_,_=analyze(series,info)
                    info.update(features)
                    write(folder/"heart_rate.csv",series)
                    if raw=="preview":
                        _DEMO_WAVES[uid]=y.copy()
                    elif raw:
                        samples=[]
                        phase=0.
                        for i in range(duration*FS):
                            k=i//5
                            phase+=y[k]/(60*FS)
                            red,ir=synthetic(phase,60)
                            if not series[k]["valid"]:
                                red,ir=6000,7000
                            samples.append(dict(source="simulation",state="RECOVERY",estimated_sample_time=i/FS,
                                                receive_timestamp=i/FS,red_raw=red,ir_raw=ir,sample_index=i,rx_hz=FS))
                        processed=parse(samples,True)
                        write(folder/"raw_ppg.csv",[{**r,**s} for r,s in zip(samples,processed)])
                    write(folder/"events.csv",[dict(timestamp=0,state="RECOVERY",event="SIMULATION start"),
                                               dict(timestamp=duration,state="PERFORMANCE_INPUT",event="SIMULATION stop")])
                    write(folder/"summary.csv",[info])
                    (folder/"metadata.json").write_text(json.dumps(dict(source="simulation",label="SIMULATION",
                         seed=seed,control=control,scenario=kind,hr_hz=10,raw_hz=50 if raw else None)))
                    table.append(info)
    write(base/"experiment_summary.csv",table)
    return base


if __name__=="__main__":
    import inspect
    parser=argparse.ArgumentParser()
    for name,arg in inspect.signature(generate).parameters.items():
        if name=="root":
            continue
        v=arg.default
        if isinstance(v,bool):
            parser.add_argument("--"+name,action="store_true")
        else:
            choices={"scenario":("mixed",)+SCENARIOS,"control":("positive","null")}.get(name)
            parser.add_argument("--"+name,default=v,type=type(v) if name in ("participants","seed","duration","scenario","control") else float,choices=choices)
    print(generate(**vars(parser.parse_args())))
