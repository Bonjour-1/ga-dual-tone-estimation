"""Two-tone frequency estimation, reproducible experiment. Python >=3.10, NumPy, Matplotlib."""
from pathlib import Path
import csv, json, time, sys, platform
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
BASE=Path(__file__).resolve().parent
RES=BASE/"results"; FIG=BASE/"figures"; RES.mkdir(exist_ok=True); FIG.mkdir(exist_ok=True)
FS,N,LO,HI,GAP=512.,128,30.,180.,12.
POP,GEN,ELITE,REPS=40,80,2,20
SNRS=[0,10,20]
t=np.arange(N)/FS
def repair(x):
    x=np.sort(np.clip(x,LO,HI),axis=1)
    bad=x[:,1]-x[:,0]<GAP
    mid=np.clip(x[bad].mean(1),LO+GAP/2,HI-GAP/2)
    x[bad]=np.stack([mid-GAP/2,mid+GAP/2],axis=1)
    return x
def signal(snr,seed):
    rng=np.random.default_rng(seed)
    f=repair(rng.uniform(LO,HI,(1,2)))[0]
    # Random phases and amplitudes independent of algorithm
    A=rng.uniform(.7,1.3,2); phase=rng.uniform(-np.pi,np.pi,2)
    clean=np.sum(A[:,None]*np.cos(2*np.pi*f[:,None]*t+phase[:,None]),axis=0)
    noise=rng.normal(size=N); noise*=np.sqrt(np.mean(clean**2)/10**(snr/10)/np.mean(noise**2))
    return f,A,phase,clean,clean+noise
def basis(x):
    a=2*np.pi*x[:,:,None]*t
    return np.stack((np.cos(a[:,0]),np.sin(a[:,0]),np.cos(a[:,1]),np.sin(a[:,1])),axis=-1)
def objective(x,y):
    X=basis(x)
    # 4x4 systems; separation constraint avoids degeneracy. Calculate actual residual.
    B=X.transpose(0,2,1)
    coef=np.linalg.solve(B@X,(B@y)[...,None])
    residual=(X@coef)[...,0]-y
    return np.mean(residual**2,axis=1)
def fit(f,y):
    X=basis(np.asarray(f)[None,:])[0]
    coef=np.linalg.lstsq(X,y,rcond=None)[0]
    return X@coef, np.hypot(coef[::2],coef[1::2]), np.arctan2(-coef[1::2],coef[::2])
def ga(y,seed,adaptive):
    rng=np.random.default_rng(seed)
    x=repair(rng.uniform(LO,HI,(POP,2)))
    best=np.inf; history=[]
    for g in range(GEN+1):
        err=objective(x,y)
        i=np.argmin(err)
        if err[i]<best: best=float(err[i]); winner=x[i].copy()
        history.append(best)
        if g==GEN: break
        elite=x[np.argsort(err)[:ELITE]].copy()
        num=POP-ELITE-4
        inds=rng.integers(0,POP,(2,num,3))
        sel=np.take_along_axis(inds,np.argmin(err[inds],axis=2)[...,None],axis=2)[...,0]
        p,q=x[sel[0]],x[sel[1]]
        alpha=rng.uniform(-.15,1.15,(num,2))
        offspring=np.where(rng.random((num,1))<.9,alpha*p+(1-alpha)*q,p)
        sigma=8*(.06/8)**(g/(GEN-1)) if adaptive else 1.5
        offspring+=rng.normal(0,sigma,(num,2))*(rng.random((num,2))<.35)
        x=repair(np.concatenate([elite,offspring,rng.uniform(LO,HI,(4,2))]))
    assert np.max(np.diff(history))<=1e-10
    return winner, np.asarray(history)
def random_search(y,seed):
    rng=np.random.default_rng(seed); history=[]; best=np.inf
    for _ in range(GEN+1):
        x=repair(rng.uniform(LO,HI,(POP,2))); err=objective(x,y); i=np.argmin(err)
        if err[i]<best: best=float(err[i]); winner=x[i].copy()
        history.append(best)
    return winner,np.asarray(history)
def fft_est(y,nfft):
    # local maxima only; choose strongest two respecting prior min. gap.
    f=np.fft.rfftfreq(nfft,1/FS); power=np.abs(np.fft.rfft(y*np.hanning(N),nfft))
    peaks=np.where((power[1:-1]>=power[:-2])&(power[1:-1]>=power[2:]))[0]+1
    peaks=peaks[(f[peaks]>=LO)&(f[peaks]<=HI)]
    peaks=peaks[np.argsort(power[peaks])[::-1]]
    for i in peaks:
        j=peaks[np.abs(f[peaks]-f[i])>=GAP]
        if len(j): return np.sort(f[[i,j[0]]])
    return repair(np.array([[LO,HI]]))[0]
def verify():
    freqs=np.array([[47.3,103.8],[80,95]])
    y=basis(freqs[:1])[0]@np.array([1.,.2,.8,-.3])
    assert objective(freqs,y)[0]<1e-20
    assert np.allclose(objective(freqs,y),[np.mean((fit(f,y)[0]-y)**2) for f in freqs])
    xx=repair(np.array([[190,-10],[95,96],[176,179],[30,30]]))
    assert np.all(xx>=LO) and np.all(xx<=HI) and np.all(xx[:,1]-xx[:,0]>=GAP-1e-10)
    f,h=ga(y,123,True); f2,h2=ga(y,123,True)
    assert np.array_equal(f,f2) and np.array_equal(h,h2)
def writecsv(path,rows):
    with open(path,"w",encoding="utf-8-sig",newline="") as fp:
        w=csv.DictWriter(fp,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
def run():
    verify(); rows=[]; traces=[]; allsignals=[]
    methods=["FFT128","FFT4096","Random","GA-fixed","GA-anneal"]
    for snr in SNRS:
      for i in range(REPS):
        sd=6000+snr*100+i
        f,A,p,clean,y=signal(snr,sd)
        allsignals.append([snr,i,sd,*f,*A,*p,*y,*clean])
        for name in methods:
          tick=time.perf_counter()
          if name.startswith("FFT"): est=fft_est(y,int(name[3:])); h=None
          elif name=="Random": est,h=random_search(y,sd+100000)
          else: est,h=ga(y,sd+100000,name=="GA-anneal")
          yh,aa,ph=fit(est,y); elapsed=time.perf_counter()-tick
          e=est-f; resid=np.mean((y-yh)**2); rmse=np.sqrt(np.mean((clean-yh)**2))
          rows.append(dict(snr=snr,case=i,seed=sd,method=name,true_f1=f[0],true_f2=f[1],est_f1=est[0],est_f2=est[1],freq_mae=np.mean(np.abs(e)),max_error=np.max(np.abs(e)),success=int(np.max(np.abs(e))<=1.),resid_mse=resid,clean_rmse=rmse,time_s=elapsed,evaluations=POP*(GEN+1) if h is not None else 0))
          if h is not None:
            traces.extend(dict(snr=snr,case=i,method=name,generation=g,evaluations=POP*(g+1),best_mse=v) for g,v in enumerate(h))
      print("SNR",snr,"complete",flush=True)
    writecsv(RES/"runs.csv",rows); writecsv(RES/"convergence.csv",traces)
    np.save(RES/"signals.npy",np.array(allsignals))
    summary=[]
    for snr in SNRS:
      for name in methods:
        subset=[r for r in rows if r["snr"]==snr and r["method"]==name]
        summary.append(dict(snr=snr,method=name,n=len(subset),mean_mae=np.mean([r["freq_mae"] for r in subset]),median_mae=np.median([r["freq_mae"] for r in subset]),sd_mae=np.std([r["freq_mae"] for r in subset],ddof=1),success=sum(r["success"] for r in subset),mean_clean_rmse=np.mean([r["clean_rmse"] for r in subset]),mean_resid_mse=np.mean([r["resid_mse"] for r in subset]),median_time_ms=1000*np.median([r["time_s"] for r in subset])))
    writecsv(RES/"summary.csv",summary)
    (RES/"environment.json").write_text(json.dumps(dict(python=sys.version,numpy=np.__version__,matplotlib=matplotlib.__version__,platform=platform.platform(),cpu=platform.processor(),fs=FS,n=N,lo=LO,hi=HI,gap=GAP,population=POP,generations=GEN,elite=ELITE,replicates=REPS,objective_evaluations=POP*(GEN+1),seed_rule="6000+100*SNR+case; optimizer seed +100000"),indent=2))
    print(json.dumps(summary,indent=2))
    plot(rows,traces,summary)
def plot(rows,traces,summary):
    plt.rcParams.update({"font.size":10,"axes.grid":True,"grid.alpha":.25,"figure.dpi":150})
    methods=["FFT128","FFT4096","Random","GA-fixed","GA-anneal"]
    colors=["#89949D","#3A789E","#DD9365","#BB6557","#28775F"]
    def save(fig,name): fig.tight_layout(); fig.savefig(FIG/(name+".png"),dpi=200,bbox_inches="tight"); plt.close(fig)
    f,A,p,clean,y=signal(10,7000)
    fig,ax=plt.subplots(2,1,figsize=(6.8,4.25))
    ax[0].plot(t,y,label="Observed",c="#657782",lw=1); ax[0].plot(t,clean,"--",c=colors[4],label="Clean",lw=1)
    ax[0].set(xlabel="Time (s)",ylabel="Amplitude"); ax[0].legend(loc="upper right",ncol=2)
    ff=np.fft.rfftfreq(4096,1/FS); amp=np.abs(np.fft.rfft(y*np.hanning(N),4096)); ax[1].plot(ff,amp,c=colors[1]); ax[1].set(xlim=(LO,HI),xlabel="Frequency (Hz)",ylabel="Windowed spectrum")
    for j in f: ax[1].axvline(j,c=colors[4],ls="--")
    save(fig,"signal")
    fig,ax=plt.subplots(figsize=(6.7,3.4))
    for name,col in zip(methods[2:],colors[2:]):
      m=np.array([[r["best_mse"] for r in traces if r["snr"]==10 and r["method"]==name and r["case"]==i] for i in range(REPS)])
      x=POP*(np.arange(GEN+1)+1)
      ax.plot(x,np.median(m,axis=0),label=name,c=col); ax.fill_between(x,np.quantile(m,.25,axis=0),np.quantile(m,.75,axis=0),alpha=.15,color=col)
    ax.set(xlabel="Objective evaluations",ylabel="Best residual MSE",yscale="log"); ax.legend(); save(fig,"convergence")
    fig,ax=plt.subplots(figsize=(6.7,3.4))
    x=np.arange(len(SNRS)); width=.15
    for k,(name,col) in enumerate(zip(methods,colors)):
      vals=[r["median_mae"] for r in summary if r["method"]==name]
      ax.bar(x+(k-2)*width,vals,width,color=col,label=name)
    ax.set(xticks=x,xticklabels=SNRS,xlabel="SNR (dB)",ylabel="Median frequency MAE (Hz)",yscale="log"); ax.legend(ncol=3,fontsize=8)
    save(fig,"mae")
    fig,ax=plt.subplots(figsize=(6.7,3.4))
    for name,col in zip(methods,colors):
      ax.plot(SNRS,[100*r["success"]/r["n"] for r in summary if r["method"]==name],"-o",label=name,c=col)
    ax.set(xlabel="SNR (dB)",ylabel="Success rate (%)",ylim=(-3,103),xticks=SNRS); ax.legend(ncol=2,fontsize=8); save(fig,"success")
    # Show pre-specified representative record, not best run.
    rr=[r for r in rows if r["snr"]==10 and r["case"]==0 and r["method"]=="GA-anneal"][0]
    yh,_,_=fit([rr["est_f1"],rr["est_f2"]],y)
    fig,ax=plt.subplots(figsize=(6.7,3.25)); ax.plot(t,clean,label="Clean reference",c=colors[4],lw=1.5); ax.plot(t,yh,"--",label="GA-anneal fit",c=colors[3],lw=1); ax.scatter(t,y,s=8,c="#81949D",alpha=.5,label="Observed")
    ax.set(xlabel="Time (s)",ylabel="Amplitude",xlim=(0,.085)); ax.legend(fontsize=8); save(fig,"fit")
if __name__=="__main__": run()
