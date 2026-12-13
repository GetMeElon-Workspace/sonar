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
