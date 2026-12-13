"""Two way blend used for the final predictions. Run after detector.train. Writes its parts to ../.tmp."""
import joblib, numpy as np, polars as pl, time, json
from sklearn.model_selection import GroupKFold
from detector.train import *
from detector.features import neighbour_scores
t=time.time()
labels=pl.read_parquet(DATA/"train/labels.parquet").select("file_id","order_id","label")
x=all_features(DATA/"train",OUT/FEATS).join(labels,on=["file_id","order_id"],how="inner",maintain_order="left")
cols=joblib.load(MODEL)["cols"]; y=x["label"].to_numpy(); fid=x["file_id"].to_numpy()
rng=np.random.default_rng(1); keep=np.flatnonzero((y==1)|(rng.random(len(y))<.12))
X=x.select(cols).to_numpy(); inner=np.zeros(len(y))
for a,b in GroupKFold(3).split(y,groups=fid):
    a=a[np.isin(a,keep,assume_unique=True)]; inner[b]=fit(X[a],y[a],hard=False).predict_proba(X[b])[:,1]
np.savez("../.tmp/inner.npz",inner=inner)
N=neighbour_scores(x,inner); k=keep
hard=np.argsort(-np.where(y==0,inner,-1))[:60000]; k=np.union1d(k,hard)
XX=np.hstack([X[k],N[k]]); second=[fit(XX,y[k],s,hard=False) for s in (1,2)]
base=joblib.load(MODEL)["models"]
joblib.dump({"cols":cols,"stack2":second,"base":base},"../.tmp/stack.joblib")
p=all_features(DATA/"public_test",OUT/"feat_pub"); P=p.select(cols).to_numpy()
b=np.mean([m.predict_proba(P)[:,1] for m in base],0)
c=np.mean([m.predict_proba(np.hstack([P,neighbour_scores(p,b)]))[:,1] for m in second],0)
rk=lambda s: pl.DataFrame({"f":p["file_id"],"s":s}).select(pl.col("s").rank().over("f")/pl.len().over("f")).to_series().to_numpy()
lo=lambda s: np.log(np.clip(s,1e-7,1-1e-7)/(1-np.clip(s,1e-7,1-1e-7)))
for n,s in {"C":c,"blend":1/(1+np.exp(-(lo(b)+lo(c))/2))}.items():
    p.select("file_id","order_id").with_columns(score=pl.Series(s)).write_parquet(OUT/f"pub_{n}.parquet")
print("ready",round(time.time()-t))
