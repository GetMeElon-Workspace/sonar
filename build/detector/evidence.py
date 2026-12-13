"""Is the confidence true? Fit what really happened on the score, over past cases the model never trained on.

python -m detector.evidence   writes out/evidence.json, which detector.cases puts in the page.
"""
import json

import numpy as np
import polars as pl
from sklearn.metrics import precision_recall_curve, roc_auc_score

from .cases import past_cases, pick_day, wilson
from .features import rule_score
from .train import DATA, FEATS, OUT, SKIP

NAMES = {
    "camp_levels": "Orders placed and pulled with it, at other prices", "camp_alike": "How alike in size those partner orders are",
    "pull_n_50ms": "Same side orders pulled within 0.05 s of it", "camp_n": "Orders placed and pulled together with it",
    "camp_size": "Size of its partner orders, against its own", "dist0": "Distance from the best price when placed",
    "place_n_100ms": "Same side orders placed within 0.1 s of it", "camp_tight": "Partner orders within 3 ticks of it",
    "size_vs_median": "Size against the day's median order", "dist1": "Distance from the best price at the end",
}


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def expit(z):
    return 1 / (1 + np.exp(-z))


def regression(past):
    """Plain logistic regression by Newton steps, so the covariance is the one the band uses."""
    s, y = past["score"].to_numpy(), past["truth"].to_numpy().astype(float)
    X, b = np.column_stack([np.ones(len(s)), logit(s)]), np.zeros(2)
    for _ in range(50):
        p = expit(X @ b)
        cov = np.linalg.inv(X.T @ (X * (p * (1 - p))[:, None]))
        step = cov @ (X.T @ (y - p))
        b = b + step
        if np.abs(step).max() < 1e-10:
            break
    else:
        raise RuntimeError("regression did not converge")
    se = np.sqrt(np.diag(cov))
    z = np.linspace(logit(max(s.min(), 1e-4)), logit(min(s.max(), 0.999)), 40)
    G = np.column_stack([np.ones(40), z])
    mid, half = G @ b, 1.96 * np.sqrt(np.einsum("ij,jk,ik->i", G, cov, G))
    line = [{"score": round(float(expit(a)), 5), "y": round(float(expit(m)), 5), "lo": round(float(expit(m - h)), 5), "hi": round(float(expit(m + h)), 5)} for a, m, h in zip(z, mid, half)]
    bins = []
    # 12 equal groups, then the top one split in four, because every case an analyst sees sits in it
    groups = np.array_split(np.argsort(s, kind="stable"), 12)
    for i in groups[:-1] + np.array_split(groups[-1], 4):
        k = int(y[i].sum())
        lo, hi = wilson(k, len(i))
        bins.append({"score": round(float(np.median(s[i])), 5), "from": round(float(s[i].min()), 5), "to": round(float(s[i].max()), 5), "k": k, "n": len(i), "lo": lo, "hi": hi})
    best = np.argsort(-s, kind="stable")[:100]
    top = {"n": 100, "k": int(y[best].sum()), "line": round(float(expit(np.array([1, np.median(logit(s[best]))]) @ b)), 4)}
    return {"top": top, "n": len(s), "spoofs": int(y.sum()), "days": past["file_id"].n_unique(), "intercept": round(float(b[0]), 4), "slope": round(float(b[1]), 4),
            "intercept_se": round(float(se[0]), 4), "slope_se": round(float(se[1]), 4), "line": line, "bins": bins}


def curve(y, s):
    p, r, _ = precision_recall_curve(y, s)
    p, r = p[:-1][::-1], r[:-1][::-1]  # recall rising, without the made up end point
    at = np.unique(np.searchsorted(r, np.linspace(r[0], r[-1], 80)).clip(0, len(r) - 1))
    return [{"recall": round(float(r[i]), 4), "precision": round(float(p[i]), 4)} for i in at]


def main():
    oof = pl.read_parquet(OUT / "oof.parquet")
    demo = pick_day(oof, pl.read_parquet(DATA / "train" / "files.parquet"))
    reg = regression(past_cases(oof, demo))
    print({k: v for k, v in reg.items() if k != "line"}, flush=True)

    rng, ys, ss, rs, keep = np.random.default_rng(0), [], [], [], []
    n_ord = int((oof["label"] == 0).sum())
    for (fid,), o in oof.group_by("file_id", maintain_order=True):
        f = pl.read_parquet(OUT / FEATS / f"{fid}.parquet")
        f = f.with_columns(rule=pl.Series(rule_score(f))).join(o.select("order_id", "label", "score"), on="order_id")
        ys.append(f["label"].to_numpy()); ss.append(f["score"].to_numpy()); rs.append(f["rule"].to_numpy())
        keep.append(f.filter(pl.Series((ys[-1] == 1) | (rng.random(f.height) < 1.05 * 100_000 / n_ord))))
    y, s, r = map(np.concatenate, (ys, ss, rs))
    pr = {"n": len(y), "spoofs": int(y.sum()), "days": len(ys), "model": curve(y, s), "rule": curve(y, r)}

    x = pl.concat(keep)
    x = pl.concat([x.filter(pl.col("label") == 1), x.filter(pl.col("label") == 0).sample(100_000, seed=0)])
    lab, best, thin = x["label"].to_numpy(), {}, []
    for c in x.columns:
        if c in SKIP or c in ("rule", "score"):
            continue
        v = x[c].to_numpy().astype(float)
        ok = np.isfinite(v)
        if min(ok[lab == 1].mean(), ok[lab == 0].mean()) < 0.8:
            thin.append(c)
            continue
        a = roc_auc_score(lab[ok], v[ok])
        base = c.removeprefix("r_")  # a signal and its rank within the day are one signal, keep the stronger
        if base not in best or max(a, 1 - a) > best[base]["auc"]:
            best[base] = {"feature": c, "auc": round(max(a, 1 - a), 4), "spoofs_are": "higher" if a >= 0.5 else "lower"}
    top = sorted(best.values(), key=lambda q: -q["auc"])[:10]
    for q in top:
        q["name"] = NAMES.get(q["feature"].removeprefix("r_"), "")
    missing = [q["feature"] for q in top if not q["name"]]
    out = {"regression": reg, "pr": pr, "signals": {"spoofs": int((lab == 1).sum()), "ordinary": int((lab == 0).sum()), "left_out_mostly_empty": thin, "top": top}}
    (OUT / "evidence.json").write_text(json.dumps(out, indent=1))
    print(top, "\nno plain name:", missing, "\nleft out:", thin, "\npr", pr["model"][::16], pr["rule"][::16])


if __name__ == "__main__":
    main()
