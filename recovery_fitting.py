"""離線擬合。t=0 永遠為運動結束事件，禁止平移至首筆有效值。"""
import numpy as np
from scipy.optimize import least_squares


def curve(t, m):
    return m["hr_inf"]+m["amplitude"]*np.exp(-np.asarray(t)/m["tau"])


def fit(t, y, rest=None, peak=None, model="C", bootstrap=0, iid=False, seed=42):
    """iid 僅供確定獨立同變異 Gaussian 誤差的非重疊實驗。"""
    t,y = np.asarray(t,float), np.asarray(y,float)
    ok = np.isfinite(t)&(t>=0)&np.isfinite(y)&(y>=40)&(y<=210)
    t,idx = np.unique(t[ok],return_index=True)
    y = y[ok][idx]
    n=len(t)
    out=dict(model=model,n=n,tau=None,hr_inf=None,initial=None,amplitude=None,
             initial_source="extrapolated estimate" if model=="C" else "HR_end",
             r2=None,adjusted_r2=None,rmse=None,mae=None,aic=None,aicc=None,bic=None,
             uncertainty="N/A",likelihood="Gaussian IID" if iid else "N/A (overlap / robust)",
             warning="",time=t,residuals=np.array([]))
    def fail(reason):
        return dict(out,warning=reason)
    if model in "AB" and not (peak and 40<=peak<=240):
        return fail("Missing reliable HR_end")
    if model=="A" and not (rest and 30<=rest<peak-1):
        return fail("Missing or invalid HR_rest")
    if n<15 or np.ptp(t)<20 or len(np.unique(t//5))<5:
        return fail("Insufficient time coverage")
    delta = np.median(y[:n//5])-np.median(y[-(n//5):])
    if delta<4:
        return fail("No clear decline")
    if model=="A":
        bounds=([1.],[600.])
        x0=[45.]
        def decode(x): return peak-rest,rest,x[0]
    elif model=="B":
        bounds=([25.,1.],[peak-1,600.])
        x0=[min(peak-2,max(26,y[-1]-5)),45.]
        def decode(x): return peak-x[0],x[0],x[1]
    elif model=="C":
        bounds=([1.,25.,1.],[210.,200.,600.])
        x0=[min(200,delta+10),np.clip(y[-1]-5,26,195),45.]
        def decode(x): return tuple(x)
    else:
        raise ValueError("Unknown model")
    def predict(x):
        a,c,tau=decode(x)
        return c+a*np.exp(-t/tau)
    def solve(obs,x):
        return least_squares(lambda z:predict(z)-obs,x,bounds=bounds,
                             loss="linear" if iid else "soft_l1",f_scale=2,max_nfev=500)
    try:
        opt=solve(y,x0)
        a,c,tau=decode(opt.x)
        if (not opt.success or np.any(opt.active_mask) or np.linalg.cond(opt.jac)>1e5
                or a+c>240 or np.ptp(t)<tau*.45 or (model=="C" and t[0]>tau)):
            return fail("Unidentifiable or out of bounds")
    except (ValueError,RuntimeError,np.linalg.LinAlgError):
        return fail("Optimizer failed")
    resid=y-predict(opt.x)
    rss=np.sum(resid**2)
    r2=1-rss/np.sum((y-y.mean())**2)
    p=len(x0)
    if r2<.65 or max(abs(z.mean()) for z in np.array_split(resid,6))>max(4,delta*.15):
        return fail("Poor fit / non-exponential trend")
    out.update(tau=tau,amplitude=a,hr_inf=c,initial=c+a,r2=r2,
               adjusted_r2=1-(1-r2)*(n-1)/(n-p-1),rmse=np.sqrt(rss/n),
               mae=np.mean(abs(resid)),residuals=resid)
    if iid and rss>1e-12:
        k=p+1
        dev=n*(np.log(2*np.pi*rss/n)+1)
        out.update(aic=dev+2*k,aicc=dev+2*k+2*k*(k+1)/(n-k-1),bic=dev+k*np.log(n))
    # 連續規則序列才重抽 8 秒殘差區塊；不跨資料中斷重組。
    dt=np.median(np.diff(t))
    block=max(1,round(8/dt))
    if bootstrap>=200 and n>=15*block and np.max(np.diff(t))<=1.5*dt and rss>1e-8:
        rng=np.random.default_rng(seed)
        draws=[]
        for _ in range(bootstrap):
            starts=rng.integers(0,n-block+1,1+n//block)
            errors=np.concatenate([resid[i:i+block] for i in starts])[:n]
            trial=solve(predict(opt.x)+errors-resid.mean(),opt.x)
            if trial.success and not trial.active_mask.any():
                aa,cc,tt=decode(trial.x)
                draws.append([aa,cc,tt,aa+cc])
        if len(draws)>=.95*bootstrap:
            out["uncertainty"]="8 s residual block bootstrap, conditional 95%"
            for name,limits in zip(("amplitude","hr_inf","tau","initial"),np.percentile(draws,[2.5,97.5],axis=0).T):
                if limits[1]-limits[0]>1e-8:
                    out[name+"_lo"],out[name+"_hi"]=limits
    return out
