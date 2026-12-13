import sys,time,json,numpy as np,polars as pl,joblib
from sklearn.metrics import roc_auc_score
from detector.train import *
t=time.time()
lab=pl.read_parquet(DATA/"train/labels.parquet").select("file_id","order_id","label"); fs=pl.read_parquet(DATA/"train/files.parquet").select("file_id","symbol")
x=all_features(DATA/"train",OUT/FEATS).join(lab,on=["file_id","order_id"],how="inner",maintain_order="left").join(fs,on="file_id",maintain_order="left")
g=lambda c:np.nan_to_num(x[c].to_numpy().astype(float)); pulled=g("_pulled") if x["_pulled"].dtype!=pl.Boolean else x["_pulled"].to_numpy().astype(float)
ap=g("dist0")-g("dist1"); n={}
n["approach"]=ap; n["flee"]=pulled*(ap>0)*ap/(g("dist1")+1); n["flee_fast"]=n["flee"]/(g("life_last_ms")/1e3+1)
n["imb_jump"]=g("imb_after")-g("imb0"); n["imb_drop"]=g("imb1")-g("imb1_after")
n["bait_switch"]=pulled*(g("opp_rest_last1s")+g("opp_aggr_last1s"))*(1+n["imb_jump"].clip(0))
print("bad values",{k:int((~np.isfinite(v)).sum()) for k,v in n.items()})
cols=[c for c in x.columns if c not in SKIP]; y=x["label"].to_numpy(); fid=x["file_id"].to_numpy(); sym=x["symbol"].to_numpy()
X=x.select(cols).to_numpy(); oof=x.select("file_id","order_id").join(pl.read_parquet(OUT/"oof.parquet").select("file_id","order_id","score"),on=["file_id","order_id"],how="left",maintain_order="left")["score"].to_numpy()
d=np.argsort(-np.where(y==0,oof,-1))[:20000]; r=np.random.default_rng(0).choice(np.flatnonzero(y==0),200000,False); p=np.flatnonzero(y==1)
print("feature: share>0 in spoofs / lookalikes (20k highest scored non spoofs) / ordinary | AUC vs ordinary | AUC vs lookalikes")
for k,v in n.items():
    a=lambda q:roc_auc_score(np.r_[np.ones(len(p)),np.zeros(len(q))],np.nan_to_num(np.r_[v[p],v[q]],posinf=1e9,neginf=-1e9))
    print(f"{k:12} {np.mean(v[p]>0):.3f} {np.mean(v[d]>0):.3f} {np.mean(v[r]>0):.3f} | {a(r):.3f} | {a(d):.3f}",flush=True)
Z=np.hstack([X,np.column_stack([np.where(np.isfinite(v),v,np.nan) for v in n.values()]).astype(np.float32)])
def cv(M,groups,k,seed=0):
    s=np.zeros(len(y))
    for tr,te in GroupKFold(k).split(M,y,groups): s[te]=fit(M[tr],y[tr],seed).predict_proba(M[te])[:,1]
    return s
b=day_ap(fid,y,oof)
def cmp(name,s,ref):
    q=day_ap(fid,y,s); dd=np.array([q[f]-ref[f] for f in ref]); m=dict(zip(fid,sym)); by={}
    for f in ref: by.setdefault(m[f],[]).append(q[f]-ref[f])
    print(name,f"mean {np.mean(list(q.values())):.4f} ref {np.mean(list(ref.values())):.4f} diff {dd.mean():+.4f} se(days) {dd.std(ddof=1)/len(dd)**.5:.4f} days better {(dd>0).sum()}/{len(dd)}",{k:round(float(np.mean(v)),3) for k,v in by.items()},f"{time.time()-t:.0f}s",flush=True); return q
cmp("UNSEEN new feats seed0 vs shipped-single seed0",cv(Z,sym,5),b)
kb=day_ap(fid,y,cv(X,fid,4)); cmp("KNOWN new vs old seed0",cv(Z,fid,4),kb)
b1=day_ap(fid,y,cv(X,sym,5,1)); print("UNSEEN old seed1 mean",round(np.mean(list(b1.values())),4),"(noise check)",flush=True)
cmp("UNSEEN new vs old seed1",cv(Z,sym,5,1),b1); print("finished")
