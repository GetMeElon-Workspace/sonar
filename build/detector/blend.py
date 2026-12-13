"""The blend used for the leaderboard. Run after detector.train: PYTHONPATH=. python detector/blend.py (needs ../.tmp)"""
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


# Second half: bigger trees with more signals, then the four way blend
import joblib, numpy as np, polars as pl, time
from sklearn.ensemble import HistGradientBoostingClassifier as H
from detector.train import *
from detector.features import neighbour_scores
t=time.time()
labels=pl.read_parquet(DATA/"train/labels.parquet").select("file_id","order_id","label")
x=all_features(DATA/"train",OUT/FEATS).join(labels,on=["file_id","order_id"],how="inner",maintain_order="left")
s=joblib.load("../.tmp/stack.joblib"); cols=s["cols"]; more=cols+["size_lots","size_same_count","msgs_in_life"]
y=x["label"].to_numpy(); inner=np.load("../.tmp/inner.npz")["inner"]
rng=np.random.default_rng(5); hard=np.argsort(-np.where(y==0,inner,-1))[:120000]
k=np.union1d(np.flatnonzero((y==1)|(rng.random(len(y))<.15)),hard)
N=neighbour_scores(x,inner)[k]; X=x[k].select(more).to_numpy(); y=y[k]; del x
mk=lambda r:H(max_iter=500,learning_rate=.04,max_leaf_nodes=48,min_samples_leaf=30,l2_regularization=3,max_features=.4,random_state=r)
big=[mk(1).fit(X,y),mk(2).fit(X,y)]; big2=[mk(3).fit(np.hstack([X,N]),y)]
pack={**s,"more":more,"big":big,"big2":big2}; joblib.dump(pack,"../.tmp/pack.joblib",compress=3); print("fit",round(time.time()-t),flush=True)
lo=lambda s:np.log(np.clip(s,1e-7,1-1e-7)/(1-np.clip(s,1e-7,1-1e-7)))
av=lambda ms,X:np.mean([m.predict_proba(X)[:,1] for m in ms],0)
for split,cache in (("public_test","feat_pub"),("private_test","feat_priv")):
    p=all_features(DATA/split,OUT/cache); P=p.select(cols).to_numpy(); M=p.select(more).to_numpy()
    b=av(s["base"],P); nb=neighbour_scores(p,b); c=av(s["stack2"],np.hstack([P,nb])); d=av(big,M); e=av(big2,np.hstack([M,nb]))
    for n,v in {"blend":(lo(b)+lo(c))/2,"big":(lo(d)+lo(e))/2,"all":(lo(b)+lo(c)+lo(d)+lo(e))/4}.items():
        p.select("file_id","order_id").with_columns(score=pl.Series(1/(1+np.exp(-v)))).write_parquet(OUT/f"{split[:4]}_{n}.parquet")
print("ready",round(time.time()-t))
