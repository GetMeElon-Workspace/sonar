"""Build features, score rule A and model B on instruments the model never saw, then fit on every day.

python -m detector.train [--days N]
"""
import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import polars as pl
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupKFold

from .features import day_features, neighbour_scores, rule_score

ROOT = Path(__file__).resolve().parents[1]
DATA, OUT, MODEL = ROOT / "data", ROOT / "out", Path(__file__).parent / "model.joblib"
SKIP = ("file_id", "order_id", "label", "episode_id", "symbol", "_t0", "_t1", "_side", "_pulled",
        "size_lots", "size_same_count", "msgs_in_life")  # absolute sizes and counts do not carry to a new stock
FEATS = "feat_v2"


def all_features(folder: Path, cache: Path | None = None, days: int | None = None, jobs: int = 6) -> pl.DataFrame:
    files = pl.read_parquet(folder / "files.parquet")
    here = [(folder / "features" / f"{i}.parquet").exists() for i in files["file_id"]]
    if not all(here):
        print(f"using {sum(here)} of {len(here)} days", flush=True)
    files = files.filter(pl.Series(here))
    if days:
        files = files.gather_every(max(1, files.height // days)).head(days)

    def one(r):
        p = cache / f"{r['file_id']}.parquet" if cache else None
        if p and p.exists():
            return pl.read_parquet(p)
        x = day_features(folder, r["file_id"], r["tick_size"], r["lot_size"])
        if p:
            x.write_parquet(p)
        return x

    if cache:
        cache.mkdir(parents=True, exist_ok=True)
    parts = joblib.Parallel(n_jobs=jobs, prefer="threads")(joblib.delayed(one)(r) for r in files.iter_rows(named=True))
    return pl.concat(parts)


def fit(X, y, seed=0, hard=True):
    """All spoofs, a tenth of ordinary orders, then one round adding the worst false alarms."""
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    take = rng.random(len(neg)) < 0.1
    make = lambda: HistGradientBoostingClassifier(max_iter=250, learning_rate=0.06, max_leaf_nodes=31,
                                                  min_samples_leaf=40, l2_regularization=1.0, random_state=seed)
    idx = np.concatenate([pos, neg[take]])
    m = make().fit(X[idx], y[idx])
    if hard:
        rest = neg[~take]
        worst = rest[np.argsort(-m.predict_proba(X[rest])[:, 1])[: 10 * len(pos)]]
        idx = np.concatenate([idx, worst])
        m = make().fit(X[idx], y[idx])
    return m


def day_ap(files, y, s):
    """The organisers' metric: average precision per day. Returned per day, averaged by the caller."""
    d = pl.DataFrame({"f": files, "y": y, "s": s})
    return {k[0]: average_precision_score(g["y"], g["s"]) for k, g in d.group_by("f") if g["y"].sum()}


def report(name, files, symbols, y, s):
    ap = day_ap(files, y, s)
    sym = dict(zip(files, symbols))
    by = {}
    for f, v in ap.items():
        by.setdefault(sym[f], []).append(v)
    by = {k: round(float(np.mean(v)), 4) for k, v in by.items()}
    r = {"mean_ap": round(float(np.mean(list(ap.values()))), 4), "worst_day": round(min(ap.values()), 4),
         "worst_instrument": min(by.items(), key=lambda kv: kv[1]), "by_instrument": by, "days": len(ap)}
    print(name, r, flush=True)
    return r


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--days", type=int)
    p.add_argument("--campaign", action="store_true", help="also try step C, which lost to B on unseen instruments")
    a = p.parse_args()
    t0 = time.time()
    files = pl.read_parquet(DATA / "train" / "files.parquet").select("file_id", "symbol")
    labels = pl.read_parquet(DATA / "train" / "labels.parquet").select("file_id", "order_id", "label", "episode_id")
    x = all_features(DATA / "train", OUT / FEATS, a.days).join(labels, on=["file_id", "order_id"], how="inner", maintain_order="left").join(files, on="file_id", maintain_order="left")
    print("features", x.shape, "spoofs", x["label"].sum(), f"{time.time() - t0:.0f}s", flush=True)
    cols = [c for c in x.columns if c not in SKIP]
    X, y = x.select(cols).to_numpy(), x["label"].to_numpy()
    fid, sym = x["file_id"].to_numpy(), x["symbol"].to_numpy()
    res = {"n_orders": len(y), "n_spoofs": int(y.sum()), "n_days": len(set(fid)), "instruments": sorted(set(sym))}
    res["A_rule"] = report("A rule", fid, sym, y, rule_score(x))
    oof = np.zeros(len(y))
    for tr, te in GroupKFold(min(5, len(set(sym)))).split(X, y, sym):
        oof[te] = fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    res["B_model"] = report("B model, unseen instruments", fid, sym, y, oof)
    OUT.mkdir(exist_ok=True)
    (OUT / "metrics.json").write_text(json.dumps(res, indent=1))

    def stacked(tr, te):
        """Scores for te from B then C, both fitted on tr only."""
        inner = np.zeros(len(tr))
        for a_, b_ in GroupKFold(3).split(tr, groups=fid[tr]):
            inner[b_] = fit(X[tr[a_]], y[tr[a_]], hard=False).predict_proba(X[tr[b_]])[:, 1]
        base = fit(X[tr], y[tr], hard=False)
        second = fit(np.hstack([X[tr], neighbour_scores(x[tr], inner)]), y[tr], seed=1)
        if te is None:
            return base, second
        s1 = base.predict_proba(X[te])[:, 1]
        return second.predict_proba(np.hstack([X[te], neighbour_scores(x[te], s1)]))[:, 1]

    res["shipped"] = "B"
    if a.campaign:
        oof_c = np.zeros(len(y))
        for tr, te in GroupKFold(min(5, len(set(sym)))).split(X, y, sym):
            oof_c[te] = stacked(tr, te)
        res["C_campaign"] = report("C campaign, unseen instruments", fid, sym, y, oof_c)
        if res["C_campaign"]["mean_ap"] > res["B_model"]["mean_ap"]:
            res["shipped"], oof = "C", oof_c
    x.select("file_id", "order_id", "label", "episode_id").with_columns(pl.Series("score", oof)).write_parquet(OUT / "oof.parquet")
    (OUT / "metrics.json").write_text(json.dumps(res, indent=1))
    every = np.arange(len(y))
    pack = {"stack": stacked(every, None)} if res["shipped"] == "C" else {"models": [fit(X, y, s) for s in (0, 1, 2)]}
    joblib.dump({"cols": cols, **pack}, MODEL, compress=3)
    print("model saved", flush=True)
    known = np.zeros(len(y))
    for tr, te in GroupKFold(4).split(X, y, fid):
        known[te] = stacked(tr, te) if res["shipped"] == "C" else fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    res["shipped_known_stocks_new_days"] = report(f"{res['shipped']} on known stocks, unseen days", fid, sym, y, known)
    res["seconds"] = round(time.time() - t0)
    (OUT / "metrics.json").write_text(json.dumps(res, indent=1))
    print("done", res["seconds"], "s")


if __name__ == "__main__":
    main()
