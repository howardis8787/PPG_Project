"""共用儀表板與報告圖層。匯出只建立新的 UUID 目錄。"""
from uuid import uuid4
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.font_manager import FontProperties

from analysis_data import ROOT, write, num, valid, source_check
from recovery_fitting import curve
from analysis_library import recording_stats

COLOR=["#009c91","#ed864b","#6089e8","#ca71cb"]
from portable import chinese_font
ZH = chinese_font()


def fmt(v):
    if num(v) is not None:
        return f"{float(v):.2f}"
    return str(v) if v not in ("",None) and str(v)!="nan" else "N/A"


def axes(fig,rows,cols,top=.83):
    grid=fig.subplots(rows,cols,squeeze=False).flatten()
    fig.subplots_adjust(left=.08,right=.96,bottom=.12,top=top,hspace=.57,wspace=.32)
    for ax in grid:
        ax.tick_params(labelsize=8)
        ax.grid(alpha=.15)
    return grid


def series(ax,t,y,color,label=None):
    cuts=np.flatnonzero(np.diff(t)>.25)+1
    ax.plot(np.insert(t.astype(float),cuts,np.nan),np.insert(y.astype(float),cuts,np.nan),
            color=color,lw=1.2,label=label)


def gaps(ax,t,duration):
    prev=0.
    for pos in np.r_[t,duration]:
        if pos-prev>.25:
            ax.axvspan(prev,pos,color="#ee6262",alpha=.15)
        prev=pos


def recording_overview(fig,item):
    """單筆訊號不推算運動事件，直接呈現整段有效 BPM 與 SQI。"""
    rows=item["signal"]
    stats=recording_stats(rows)
    duration=stats["duration"]
    t=np.asarray([r["estimated_sample_time"] for r in rows])
    t-=t[0]
    keep=np.array([valid(r) for r in rows])
    bpm=np.array([r["bpm"] if ok else np.nan for r,ok in zip(rows,keep)])
    sqi=np.array([r["signal_quality"] for r in rows])
    for j,(name,value) in enumerate([
            ("紀錄時長",f"{duration:.1f} s"),("平均心率",fmt(stats["mean"])+" BPM"),
            ("有效時間比例",f'{stats["valid_ratio"]:.1%}'),("平均 SQI",fmt(stats["mean_sqi"]))]):
        fig.text(.08+j*.228,.825,name,fontproperties=ZH,fontsize=10,color="#7795a7")
        fig.text(.08+j*.228,.775,value,fontsize=16,weight="bold")
    a,b=axes(fig,2,1,.705)
    fig.subplots_adjust(bottom=.20,hspace=.43)
    series(a,t,bpm,COLOR[0])
    gaps(a,t[keep],duration)
    if not keep.any():
        a.text(.34,.48,"尚無有效心率，請檢查訊號回放",fontproperties=ZH,transform=a.transAxes)
    series(b,t,sqi,COLOR[2])
    b.set_ylim(-.03,1.05)
    for ax,label in [(a,"BPM"),(b,"SQI")]:
        ax.set_xlim(0,max(duration,1))
        ax.set_ylabel(label,fontsize=10)
    b.set_xlabel("Time (s)",fontsize=9)
    fig.text(.08,.107,f'中位數  {fmt(stats["median"])} BPM      範圍  {fmt(stats["minimum"])} – {fmt(stats["maximum"])} BPM      {len(rows):,} 筆樣本      淡紅色表示心率缺失區段',fontproperties=ZH,fontsize=10)


def overview(fig,item):
    r=item["info"]
    if item["signal"] and not item["models"]:
        return recording_overview(fig,item)
    ax,info=axes(fig,1,2)
    series(ax,item["t"],item["y"],COLOR[0])
    if len(item["t"]):
        gaps(ax,item["t"],num(r.get("recovery_elapsed_s")) or item["t"][-1])
    ax.set(title="Heart rate recovery",xlabel="Seconds after exercise",ylabel="BPM")
    info.axis("off")
    lines=[]
    for a,b in [("participant_id","session"),("mode","set_number"),("exercise_type","recovery_s"),
                ("weight","speed"),("incline","duration"),("hr_rest","hr_end"),("valid_ratio","mean_sqi"),
                ("motion_duration","recovery_latency"),("hrr30","hrr60"),("hrr90","hrr120"),
                ("hrr180","tau"),("auc","auc_coverage"),("retention_pct","rpe_before")]:
        lines.append(f"{a}  {fmt(r.get(a))[:16]}     {b}  {fmt(r.get(b))[:14]}")
    info.text(0,1,"\n".join(lines),fontproperties=ZH,fontsize=10,linespacing=1.55,va="top")
    fig.text(.08,.87,f'{r.get("created") or "Date N/A"}    {r.get("method","")}    HR_end: {r.get("hr_end_source","Missing")}    Tau: C',fontproperties=ZH,fontsize=10)


def fitting(fig,item):
    ax,res,hist,bars=axes(fig,2,2,.78)
    series(ax,item["t"],item["y"],"#8894a7","Observed")
    if item["models"]:
        gaps(ax,item["t"],num(item["info"].get("recovery_elapsed_s")) or 0)
    ax.set_title("Heart rate (BPM) vs seconds",fontsize=10)
    res.set_title("Residuals (BPM) vs seconds",fontsize=10)
    hist.set_title("Residual distribution",fontsize=10)
    bars.set_title("Parameters   /   tau (s), steady & initial (BPM)",fontsize=10)
    for i,m in enumerate(item["models"]):
        msg=m["warning"] or f"tau {m['tau']:.2f} s   RMSE {m['rmse']:.2f}   R² {m['r2']:.3f}   MAE {m['mae']:.2f}"
        fig.text(.08,.895-.036*i,f'{m["model"]}    {msg}',fontsize=9,color=COLOR[i])
        if not m["tau"]:
            continue
        x=m["time"]
        series(ax,x,curve(x,m),COLOR[i],m["model"])
        res.scatter(x,m["residuals"],s=2,c=COLOR[i],alpha=.5)
        hist.hist(m["residuals"],bins=20,color=COLOR[i],alpha=.38)
        bars.bar(np.arange(3)+.21*(i-1),[m["tau"],m["hr_inf"],m["initial"]],.2,color=COLOR[i])
    bars.set_xticks([0,1,2],["tau","HR inf","Initial"])
    ax.legend(fontsize=7,ncol=2)
    fig.text(.08,.035,"C initial = extrapolated estimate. Overlapping windows limit inference. No automatic model selection.",fontsize=9)


def comparison(fig,group,paths,second=False,axis="method"):
    gs=axes(fig,2,3,.82)
    if group is None or group.empty:
        fig.text(.12,.88,"No comparable completed trials")
        return
    labels=sorted(group[axis].unique())
    codes=[str(k).split()[0] for k in labels]
    if not second:
        a,b=gs[:2]
        bins=[]
        for subject,method,t,y in paths:
            series(a,t,y,COLOR[labels.index(method)%4] if method in labels else "#7895ad")
            bins.append(pd.DataFrame(dict(id=subject,group=method,t=t.astype(int),bpm=y)))
        if bins:
            means=pd.concat(bins).groupby(["id","group","t"]).bpm.mean().groupby(["group","t"]).mean()
            for i,(name,line) in enumerate(means.groupby(level=0)):
                v=line.droplevel(0)
                b.plot(v.reindex(range(int(v.index.max())+1)),label=str(name).split()[0],color=COLOR[i%4])
            b.legend(fontsize=7,ncol=2)
        a.set_title(f"Trials ({len(paths)}) / s",fontsize=10)
        b.set_title("Participant mean / s",fontsize=10)
        for ax,key in zip(gs[2:],["hrr60","tau","auc","retention_pct"]):
            means=group.groupby(["participant_id",axis] if axis!="participant_id" else [axis])[key].mean()
            vals=means.groupby(level=axis).mean().reindex(labels)
            ax.bar(codes,vals,color=COLOR[0])
            ax.set_title(key+"  /  mean",fontsize=10)
            if not vals.notna().any():
                ax.text(.1,.5,"N/A",transform=ax.transAxes)
    else:
        for ax,key in zip(gs[:3],["rpe_before","retention_pct","hrr60"]):
            mat=group.pivot_table(index="participant_id",columns=axis,values=key) if axis!="participant_id" else None
            if mat is None or mat.empty:
                ax.set_title("No paired data",fontsize=10)
                continue
            mat=mat.reindex(columns=labels)
            if key=="hrr60":
                ax.plot(codes,mat.T,marker="o",ms=3,alpha=.6)
            else:
                ax.boxplot([mat[k].dropna() for k in labels],tick_labels=codes,
                           boxprops=dict(color=COLOR[0]),whiskerprops=dict(color=COLOR[0]),
                           capprops=dict(color=COLOR[0]))
            ax.set_title(key,fontsize=10)
        for ax,key in zip(gs[3:],["hrr60","tau","auc"]):
            xy=group.dropna(subset=[key,"retention_pct"]).groupby("participant_id")[[key,"retention_pct"]].mean()
            ax.scatter(xy[key],xy.retention_pct,color=COLOR[1])
            ax.set_title(key+" vs retention (%)",fontsize=10)
    for ax in gs:
        ax.tick_params(axis="x",labelrotation=25)


def replay(fig,item,position):
    hr,raw,filt=axes(fig,3,1)
    rows=item["signal"]
    if not rows:
        fig.text(.1,.87,"Missing signals")
        return
    ts=np.array([r["estimated_sample_time"] for r in rows])
    t=ts-ts[0]
    use=t<=position
    valid_mask=np.array([valid(r) for r in rows])
    y=np.array([r["bpm"] if valid(r) else np.nan for r in rows])
    series(hr,t[use],y[use],COLOR[0])
    gaps(hr,t[use & valid_mask],min(position,t[-1]))
    hr.set_xlim(0,max(1,t[-1]))
    hr.axvline(position,color=COLOR[1])
    hr.set_title("BPM   /   recording time (s)",fontsize=10)
    for ax,key in [(raw,"raw"),(filt,"filtered")]:
        for ch,col in [("red","#e47975"),("ir",COLOR[0])]:
            v=np.array([r.get(ch+"_"+key) for r in rows],float)
            series(ax,t[use],v[use],col,ch)
        ax.set_xlim(max(0,position-10),max(10,position))
        ax.set_ylabel(key)
        ax.legend(fontsize=7,ncol=2)
    if not any(r.get("ir_raw") is not None for r in rows):
        raw.text(.25,.4,"No raw PPG available",transform=raw.transAxes)


def stat_lines(stats):
    desc,tests,cor=stats
    lines=["Metric / group                  trials   people     mean   median      SD     IQR       95% CI"]
    for r in desc:
        lines.append(f'{r["metric"]:20} {str(r["group"]).split()[0]:9} {r["samples"]:5} {r["participants"]:6}  '+
                     " ".join(f'{fmt(r[k]):>7}' for k in ("mean","median","sd","iqr","ci_low","ci_high")))
    lines.append("Test / metric / pair or target                      people      effect       p       Holm p")
    for r in tests+cor:
        pair=" ".join(v.split()[0] for v in str(r.get("pair",r.get("target","-"))).split(" vs "))
        lines.append(f'{r["test"][:22]:22} {r["metric"]:19} {pair[:12]:12} {r["participants"]:3}   '+
                     "  ".join(f'{r[k]:9.4g}' if k in r else "      N/A" for k in ("effect","p","p_holm")))
    if not tests:
        lines.append("No matched inference available.")
    return lines


def statistics(fig,stats,page):
    for i,line in enumerate(stat_lines(stats)[page*17:(page+1)*17]):
        fig.text(.07,.83-i*.043,line,fontsize=9,family="monospace")


def export(bundle,base=ROOT/"analysis"):
    item,group,paths,stats,axis,title=bundle
    r=item["info"]
    src=source_check([r["source"]]+([] if group is None else list(group.source)))
    folder=Path(base)/src/uuid4().hex
    figures=folder/"figures"
    figures.mkdir(parents=True)
    tag=dict(source=src.upper(),experiment_id=r.get("experiment_id"))
    if item["signal"] and not item["models"]:
        write(folder/"recording_summary.csv",[dict(**tag,**recording_stats(item["signal"]))])
    write(folder/"recovery_features.csv",[{k:v for k,v in r.items() if k!="folder"}])
    write(folder/"fitted_parameters.csv",[dict(**tag,**{k:v for k,v in m.items() if not isinstance(v,np.ndarray)}) for m in item["models"]] or [dict(**tag,warning="No exercise interval")])
    write(folder/"model_comparison.csv",[dict(**tag,**{k:m[k] for k in ("model","n","rmse","mae","r2","adjusted_r2","aic","aicc","bic","likelihood","warning")}) for m in item["models"]] or [tag])
    write(folder/"residuals.csv",[dict(**tag,model=m["model"],seconds=x,residual=v) for m in item["models"] for x,v in zip(m["time"],m["residuals"])] or [tag])
    for name,rows in [("statistical_summary",stats[0]+stats[1]),("correlation_matrix",stats[2])]:
        write(folder/(name+".csv"),[dict(source=src.upper(),stratum=title,**row) for row in rows] or [dict(source=src.upper(),warning="Insufficient data")])
    if group is not None:
        group.drop(columns="folder",errors="ignore").to_csv(folder/"cohort.csv",index=False)
    pages=[("Overview",overview,(item,))]
    if item["models"]:
        pages.append(("Fitting",fitting,(item,)))
    spec=item.get("spectrum",{})
    if spec.get("windows"):
        windows=spec["windows"]
        write(folder/"frequency_features.csv",[dict(**tag,**row) for row in windows])
        chosen=next((i for i,w in enumerate(windows) if w["delta_bpm"] is not None),
                    next((i for i,v in enumerate(spec["db"]) if v is not None),0))
        pages.append(("Frequency",frequency,(item,chosen)))
    if group is not None:
        pages.extend([("Comparison",comparison,(group,paths,False,axis)),("Distribution",comparison,(group,paths,True,axis))])
        pages.extend((f"Statistics {i+1}",statistics,(stats,i)) for i in range((len(stat_lines(stats))+16)//17))
    with PdfPages(folder/"analysis_report.pdf") as pdf:
        for name,fn,args in pages:
            fig=Figure(figsize=(11.7,8.3))
            fig.text(.07,.95,f'{src.upper()}    /    {name}    /    {str(r.get("experiment_id"))[:45]}',fontsize=15,weight="bold")
            fn(fig,*args)
            if not item["models"] and name=="Fitting":
                fig.text(.08,.85,"N/A - No usable recording or exercise interval")
            if name=="Overview":
                fig.text(.07,.04,"Missing: "+", ".join(item["warnings"])[:95] if item["warnings"] else "Time origin: reported exercise end. Missing HR is never zero.",fontsize=9)
            if name not in ("Overview","Fitting","Frequency"):
                fig.text(.07,.89,title[:100],fontsize=9,fontproperties=ZH)
            if not name.startswith("Statistics"):
                for ext in ("png","svg","pdf"):
                    fig.savefig(figures/(name+"."+ext),dpi=160)
            pdf.savefig(fig)
        fig=Figure(figsize=(11.7,8.3))
        fig.text(.07,.92,src.upper()+"    /    Interpretation & limits",fontsize=17,weight="bold")
        lines=["Simulation is software validation only. No exercise safety or readiness inference.",
               "Time zero is exercise end. Delayed initial HR is never substituted for HR_end.",
               "Fits exclude windows crossing exercise end. Window overlap and estimator lag remain.",
               "Robust loss has no IID Gaussian likelihood here. AIC, AICc and BIC are withheld.",
               "C initial HR is extrapolated. Participant means are used for paired comparisons.",
               "Holm correction is applied separately to tests and correlations within this stratum.",
               "Approximate t intervals assume participant means are independent and roughly normal.",
               "Missing time is excluded from AUC. Compare only matched duration and coverage.",
               "AUC in BPM s. Tau in seconds. Retention in percent. Time thresholds are first observed samples."]
        for m in item["models"]:
            lines.append(f'{m["model"]}   HR inf {fmt(m["hr_inf"])}   initial {fmt(m["initial"])}   amplitude {fmt(m["amplitude"])}   adjusted R2 {fmt(m["adjusted_r2"])}')
            lines.append(f'{m["model"]}   tau 95% bounds: {fmt(m.get("tau_lo"))}, {fmt(m.get("tau_hi"))}    {m["uncertainty"]}')
        for i,line in enumerate(lines):
            fig.text(.07,.84-i*.05,line,fontsize=10)
        pdf.savefig(fig)
    return folder


def frequency(fig,item,page=0):
    """顯示單窗功率與整段 STFT，遮罩區間沒有補值。"""
    from frequency_analysis import CFG
    spec=item["spectrum"]
    windows=spec["windows"]
    if not windows:
        fig.text(.08,.68,spec["warning"],fontsize=12)
        return
    idx=min(page,len(windows)-1)
    row=windows[idx]
    hz=spec["frequencies"]
    power,heat,bpm,sqi=axes(fig,2,2,.785)
    fig.subplots_adjust(bottom=.17)
    fig.text(.08,.855,f'IR   /   {idx+1} of {len(windows)}    {row["start_s"]:.1f}–{row["end_s"]:.1f} s    {row["reason"]}     Time {fmt(row["bpm_time"])}    FFT {fmt(row["bpm_freq"])} BPM',fontsize=10)
    fig.text(.08,.816,"    ".join(label+" "+fmt(row.get(key)) for label,key in [
        ("Hz","dominant_hz"),("SNR dB","spectral_snr_db"),("Entropy","spectral_entropy"),
        ("Peak","peak_power_ratio"),("H2","harmonic_power_ratio"),("SQI+","enhanced_sqi")]),fontsize=9)
    for ax,title in zip((power,heat,bpm,sqi),("FFT  /  relative power (dB) vs Hz",
            "STFT  /  Hz vs window end (s)","BPM  /  window end (s)","Signal quality  /  window end (s)")):
        ax.set_title(title,fontsize=10)
    ends=np.array([w["end_s"] for w in windows])
    extent=[ends[0]-CFG.hop/2,ends[-1]+CFG.hop/2]
    if len(hz):
        db=np.array([p if p is not None else np.full(len(hz),np.nan) for p in spec["db"]])
        if spec["db"][idx] is not None:
            power.plot(hz,db[idx],color=COLOR[0])
            power.axvline(row["dominant_hz"],color=COLOR[1],ls="--")
        else:
            power.text(.2,.5,row["reason"],transform=power.transAxes)
        heat.imshow(db.T,extent=extent+[hz[0],hz[-1]],origin="lower",aspect="auto",
                    interpolation="nearest",cmap="magma",vmin=-55,vmax=-10)
    else:
        power.text(.08,.5,"No usable IR windows",transform=power.transAxes)
    for ax,pairs in [(bpm,[("bpm_time","Valley"),("bpm_freq","FFT candidate")]),
                     (sqi,[("sqi_time","Original"),("enhanced_sqi","Enhanced")])]:
        for i,(key,name) in enumerate(pairs):
            ax.plot(ends,np.array([w[key] for w in windows],float),".-",ms=3,lw=1.2,
                    color=COLOR[i],label=name)
        ax.legend(fontsize=7,ncol=2)
    for ax in (heat,bpm,sqi):
        ax.set_xlim(*extent)
        ax.axvline(ends[idx],color=COLOR[2],ls=":")
    sqi.set_ylim(-.05,1.15)
    count=sum(w["reason"]=="AGREE" for w in windows)
    paired=sum(w["delta_bpm"] is not None for w in windows)
    fig.text(.32,.057,f'Agree {count}/{paired} paired   |   Excluded or unpaired {len(windows)-paired}   |   Diagnostic only',fontsize=8)
