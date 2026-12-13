"""Two way blend used for the final predictions. Run after detector.train: adds the neighbour models to model.joblib."""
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
OUT.mkdir(exist_ok=True); np.savez(OUT/"inner.npz",inner=inner)
N=neighbour_scores(x,inner); k=keep
hard=np.argsort(-np.where(y==0,inner,-1))[:60000]; k=np.union1d(k,hard)
XX=np.hstack([X[k],N[k]]); second=[fit(XX,y[k],s,hard=False) for s in (1,2)]
old=joblib.load(MODEL); base=old.get("models") or old["base"]
joblib.dump({"cols":cols,"stack2":second,"base":base},MODEL,compress=3)
print("blend saved",round(time.time()-t),"s")
