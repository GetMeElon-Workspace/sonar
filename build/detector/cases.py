"""Turn order scores for one held out day into ranked cases and one offline HTML page. Plain code, no model.

python -m detector.cases [--file FILE_ID] [--print]
Scores come from out/oof.parquet, so the day shown was never seen by the model that scored it.
"""
import argparse
import json
from datetime import datetime, timezone

import joblib
import numpy as np
import polars as pl

from .features import rule_score
from .train import DATA, FEATS, MODEL, OUT, ROOT

DASH = ROOT / "dashboard"
TOP_ORDERS = 400  # orders per day worth grouping; a day holds roughly 80 spoofs
MS = 10**6


def group(o: pl.DataFrame) -> pl.DataFrame:
    """Same side orders whose placements follow within 2 s and that end within 2 s join one case."""
    o = o.sort("side", "t0")
    case, cid, prev = [], -1, None
    for r in o.iter_rows(named=True):
        joined = prev and r["side"] == prev["side"] and r["t0"] - prev["t0"] <= 2e9 and abs(r["t1"] - prev["t1"]) <= 2e9
        if not joined:
            cid += 1
        case.append(cid)
        prev = r
    return o.with_columns(case=pl.Series(case, dtype=pl.Int64))


def clean(v, nd=3):
    v = None if v is None else float(v)
    return None if v is None or not np.isfinite(v) else round(v, nd)


def pct(values, v):
    values = values[np.isfinite(values)]
    return None if v is None or not len(values) else round(100 * float((values < v).mean()), 1)


def build_case(day, t, c, tick, dist):
    """One case: features with day percentiles, its orders, the opposite trades and the replay frames."""
    ids = set(c["order_id"])
    s = int(c["side"][0])
    t0, t1 = int(c["t0"].min()), int(c["t1"].max())
    lo, hi = np.searchsorted(t, t0 - 3 * 10**9), np.searchsorted(t, t1 + 3 * 10**9, "right")
    first = int(np.searchsorted(t, t0))
    lo, hi = max(lo, first - 200, 0), min(hi, int(np.searchsorted(t, t1, "right")) + 200, day.height)
    w = day.slice(lo, hi - lo).with_columns(pl.col("t").alias("_t"))
    rows = w.to_dicts()
    ref = rows[0]["bid_price_1"]  # count ticks from the best bid, a whole tick, so no two levels round together
    ticks = lambda p: round((p - ref) / tick)
    live, frames, trades = {}, [], []
    for r in rows:
        mine, ev, note = r["order_id"] in ids or r["aggressor_order_id"] in ids, "book", ""
        if r["order_id"] in ids:
            oid, k = r["order_id"], r["msg_type"]
            if k == "PLACE":
                live[oid] = [r["price"], r["size"]]
                ev, note = "place", f"Order placed: {r['size']:,} at {ticks(r['price']):+d} ticks"
            elif k == "AMEND" and oid in live:
                live[oid][1] = r["size"]
            elif k == "CANCEL":
                live.pop(oid, None)
                ev, note = "cancel", f"Order cancelled: {r['size']:,} withdrawn"
            elif k == "TRADE":
                if oid in live:
                    live[oid][1] -= r["size"]
                    if live[oid][1] <= 0 or r["fill_type"] == "FULL":
                        live.pop(oid)
                ev, note = "trade", f"Flagged order filled: {r['size']:,}"
        elif r["msg_type"] == "TRADE" and r["side"] == -s and t0 <= r["_t"] <= t1:
            ev, note = "trade", f"Other side trades: {r['size']:,}"
        if r["msg_type"] == "TRADE" and t0 <= r["_t"] <= t1 and (r["side"] == -s or mine):
            trades.append({"t_ms": (r["_t"] - t0) // MS, "side": "buy" if r["side"] > 0 else "sell", "ticks": ticks(r["price"]), "size": r["size"]})
        own = {}
        for p, q in live.values():
            own[round(p / tick)] = own.get(round(p / tick), 0) + q
        book = {}
        for b, name in ((1, "bid"), (-1, "ask")):
            book[name] = [[ticks(r[f"{name}_price_{i}"]), r[f"{name}_size_{i}"], int(min(own.get(round(r[f"{name}_price_{i}"] / tick), 0), r[f"{name}_size_{i}"])) if b == s else 0]
                          for i in range(1, 11) if r[f"{name}_price_{i}"] is not None and r[f"{name}_size_{i}"]]
        frames.append({"t_ms": (r["_t"] - t0) // MS, "event": ev, "note": note, **book})
    key = [i for i, f in enumerate(frames) if f["event"] != "book"]
    if len(key) > 36:  # always keep the ends, thin the middle
        key = sorted(set(key[:12] + key[-12:] + [key[int(i)] for i in np.linspace(12, len(key) - 13, 12)]))
    other = [i for i in range(len(frames)) if frames[i]["event"] == "book"]
    room = 40 - len(key)
    keep = sorted(set(key) | {other[int(i)] for i in np.linspace(0, len(other) - 1, min(room, len(other)))}) if other and room > 0 else key
    frames = [frames[i] for i in keep]
    focus = max(range(len(frames)), key=lambda i: sum(x[2] for x in frames[i]["bid" if s > 0 else "ask"]))

    num = lambda k: c[k].to_numpy().astype(float)
    last_tr = [x["t_ms"] for x in trades if x["side"] == ("sell" if s > 0 else "buy")]
    cancels = c.filter(pl.col("cancelled") == 1)
    gap = (int(cancels["t1"].min()) - t0) // MS - max([x for x in last_tr if x <= (int(cancels["t1"].min()) - t0) // MS], default=np.nan) if cancels.height else np.nan
    opp = sum(x["size"] for x in trades if x["side"] == ("sell" if s > 0 else "buy"))
    share = lambda v: v / (1 + v) if np.isfinite(v) else None
    worst = int(np.argmax(num("score")))
    v = {
        "n_orders": (c.height, None), "size_share_depth": (share(num("size_vs_depth5").sum()), None),
        "ticks_from_touch": (float(np.median(num("dist0"))), None),
        "lifetime_ms": (float(np.median(num("life_ms"))), pct(dist["life_ms"], float(np.median(num("life_ms"))))),
        "filled_share": (num("filled").sum() / max(num("size").sum(), 1), pct(dist["filled_share"], float(num("filled_share").mean()))),
        "opp_traded_volume": (opp, None), "ms_trade_to_cancel": (gap, None),
        "cancel_together": (int((np.abs(num("t1") - np.median(num("t1"))) < 1e9).sum()) if cancels.height else 0, None),
        "imbalance_before": (num("imb0")[0], None), "imbalance_after": (num("imb_after").max(), None),
        "mid_move_ticks": (num("mid_move")[worst] * s, None),
    }
    orders = [{"order_id": r["order_id"], "t_place_ms": (r["t0"] - t0) // MS, "t_end_ms": (r["t1"] - t0) // MS, "ticks": ticks(r["price"]), "size": r["size"],
               "filled": r["filled"], "end": "cancel" if r["cancelled"] == 1 else "fill" if r["n_fill"] > 0 else "open", "score": clean(r["score"], 4), "truth": int(r["label"])}
              for r in c.sort("t0").iter_rows(named=True)]
    return {"pattern": "layering" if c.height > 1 else "single_spoof", "side": "buy" if s > 0 else "sell",
            "t0_ms": int(t0 // MS % 86_400_000), "duration_ms": (t1 - t0) // MS, "ref_price": clean(ref, 4), "truth": int(c["label"].max()),
            "features": {k: {"v": clean(a), "pct": b} for k, (a, b) in v.items()}, "orders": orders, "trades": trades[-60:], "focus_frame": focus, "frames": frames}


def pick_day(oof, files):
    """The day whose average precision is closest to the middle, so the demo is typical and not the kindest."""
    from .train import day_ap
    ap = day_ap(oof["file_id"], oof["label"].to_numpy(), oof["score"].to_numpy())
    r = sorted(ap, key=ap.get)
    return r[len(r) // 2]


def day_cases(oof, file_id):
    """Orders, grouped orders and ranked cases for one day. Labels never decide what is in a case."""
    f = pl.read_parquet(OUT / FEATS / f"{file_id}.parquet")
    o = f.with_columns(rule=pl.Series(rule_score(f))).rename({"_t0": "t0", "_t1": "t1", "_side": "side"})
    o = o.join(oof.filter(pl.col("file_id") == file_id).select("order_id", "label", "score"), on="order_id")
    cut = float(o["rule"].sort(descending=True)[max(5 * int(o["label"].sum()), 1)])  # rule alerts at five times the number of spoofs
    o = o.with_columns(rule_a=pl.col("rule") > cut)
    pool = pl.concat([o.sort("score", descending=True).head(TOP_ORDERS), o.filter(pl.col("rule_a"))]).unique("order_id")
    g = group(pool)
    # a case is the orders that score close to its best one
    g = g.with_columns(best=pl.col("score").max().over("case")).filter(pl.col("score") >= 0.2 * pl.col("best"))
    # labels never decide what is in a case. Only the "miss" example is picked with them.
    lost = o.filter((pl.col("label") == 1) & ~pl.col("order_id").is_in(g["order_id"].to_list())).sort("score").head(1)
    if lost.height:
        g = pl.concat([g, lost.with_columns(case=pl.lit(10**6, dtype=pl.Int64), best=pl.col("score")).select(g.columns)])
    rank = g.group_by("case").agg(pl.col("score").max(), pl.col("label").max().alias("truth"), pl.col("rule_a").any(), pl.len().alias("n")).sort("score", descending=True).with_row_index("rank", 1)
    return o, g, rank


def wilson(k, n, z=1.96):
    """95% Wilson interval for k hits in n tries, in percent."""
    p, d = k / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / d, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return round(100 * max(mid - half, 0), 1), round(100 * min(mid + half, 1), 1)


def past_cases(oof, skip):
    """Every case from the other days with its true answer. None of them trained the model that scored it."""
    parts = [day_cases(oof, i)[2].filter(pl.col("case") < 10**6).with_columns(file_id=pl.lit(i)) for i in oof["file_id"].unique(maintain_order=True) if i != skip]
    return pl.concat(parts)


def confidence(past, score, n=100):
    """Of the n past cases with the closest scores, how many were spoofing?"""
    d = np.abs(past["score"].to_numpy() - score)
    near = np.argsort(d, kind="stable")[:n]
    k = int(past["truth"].to_numpy()[near].sum())
    lo, hi = wilson(k, len(near))
    return {"pct": round(100 * k / len(near)), "k": k, "n": len(near), "lo": lo, "hi": hi}


def lane(c):
    return "clear" if c["lo"] >= 80 or c["hi"] <= 20 else "review"


def bins(past):
    out = []
    for a, b in zip((0, .05, .2, .4, .6, .8, .95), (.05, .2, .4, .6, .8, .95, 1.0001)):
        x = past.filter((pl.col("score") >= a) & (pl.col("score") < b))
        if x.height:
            k = int(x["truth"].sum())
            lo, hi = wilson(k, x.height)
            out.append({"from": a, "to": min(b, 1), "k": k, "n": x.height, "lo": lo, "hi": hi})
    return out


def open_day(file_id, files):
    meta = files.filter(pl.col("file_id") == file_id).to_dicts()[0]
    day = pl.read_parquet(DATA / "train" / "features" / f"{file_id}.parquet").sort("seq").with_columns(t=pl.col("timestamp").cast(pl.Datetime("ns")).cast(pl.Int64))
    return meta, day


def with_raw(g, day):
    """Raw price, size and filled volume for the orders in the cases."""
    ev = day.filter(pl.col("order_id").is_in(g["order_id"].to_list()))
    p = ev.filter(pl.col("msg_type") == "PLACE").group_by("order_id").agg(pl.col("price").first(), pl.col("size").first())
    t = ev.group_by("order_id").agg(pl.col("size").filter(pl.col("msg_type") == "TRADE").sum().alias("filled"))
    return g.join(p, on="order_id").join(t, on="order_id")


def make(file_id=None):
    oof = pl.read_parquet(OUT / "oof.parquet")
    files = pl.read_parquet(DATA / "train" / "files.parquet")
    metrics = json.loads((OUT / "metrics.json").read_text())
    file_id = file_id or pick_day(oof, files)
    meta, day = open_day(file_id, files)
    tick = meta["tick_size"]
    past = past_cases(oof, file_id)
    o, g, rank = day_cases(oof, file_id)
    n_spoof = int(o["label"].sum())
    top = rank.head(10)
    role = {}
    for name, q in (("false_alarm", top.filter(pl.col("truth") == 0)), ("miss", rank.filter((pl.col("rank") > 10) & (pl.col("truth") == 1)).sort("score")),
                    ("decoy_low", rank.filter((pl.col("rank") > 10) & (pl.col("truth") == 0) & pl.col("rule_a")).sort("score"))):
        if q.height:
            role[q["case"][0]] = name
    t = day["t"].to_numpy()
    dist = {k: o[k].to_numpy() for k in ("size_vs_depth5", "life_ms", "filled_share")}
    g = with_raw(g, day)
    reviews = json.loads((OUT / "reviews.json").read_text()) if (OUT / "reviews.json").exists() else {}
    evidence = json.loads((OUT / "evidence.json").read_text()) if (OUT / "evidence.json").exists() else None
    cases = []
    for r in rank.iter_rows(named=True):
        if r["rank"] <= 10 or r["case"] in role:
            c = g.filter(pl.col("case") == r["case"]).sort("t0")
            cases.append({"case_id": f"{file_id[:6]}-{r['case']}", "rank": r["rank"], "score": clean(r["score"], 4), "rule_a": r["rule_a"], "demo_role": role.get(r["case"]), **build_case(day, t, c, tick, dist)})
    for c in cases:
        c["confidence"] = confidence(past, c["score"])
        c["lane"] = lane(c["confidence"])
        c["agent"] = reviews.get("cases", {}).get(c["case_id"])
    step = metrics.get("shipped", "B")
    abl = [{"step": s, "ap_mean": metrics[k]["mean_ap"], "ap_worst_fold": metrics[k]["worst_instrument"][1], "folds": len(metrics[k]["by_instrument"])}
           for s, k in (("A", "A_rule"), ("B", "B_model"), ("C", "C_campaign")) if k in metrics]
    return {"meta": {"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "model_step": step, "day": str(meta["date"]), "instrument": f"{meta['symbol']} ({meta['exchange']})",
                     "labelled": True, "orders_scored": o.height, "n_cases_day": rank.height, "spoof_orders_day": n_spoof, "rule_a_alerts_day": int(o["rule_a"].sum()), "tick_size": tick, "ablation": abl,
                     "calibration": {"cases": past.height, "days": past["file_id"].n_unique(), "bins": bins(past)}, "agent": reviews.get("meta"), "evidence": evidence}, "cases": cases}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--file")
    p.add_argument("--print", action="store_true", dest="show")
    a = p.parse_args()
    d = make(a.file)
    text = json.dumps(d, separators=(",", ":"))
    (DASH / "cases.json").write_text(text)
    for src, dst in (("case.html", "index.html"), ("template.html", "desk.html")):
        if (DASH / src).exists():
            (DASH / dst).write_text((DASH / src).read_text().replace("/*CASES_JSON*/", text.replace("</", "<\\/"), 1))
    # short version for a talk: one real case, one false alarm, one we missed
    real = [c for c in d["cases"] if c["rank"] <= 10 and c["truth"] and c["features"]["opp_traded_volume"]["v"] and (c["agent"] or {}).get("numbers_ok")]
    real.sort(key=lambda c: c["features"]["ms_trade_to_cancel"]["v"] or 1e9)
    short = real[:1] + [c for r in ("false_alarm", "miss") for c in d["cases"] if c["demo_role"] == r]
    sent = OUT / "private_result.json"
    n_signals = len(joblib.load(MODEL)["cols"])
    final = {"score": json.loads(sent.read_text())["score"], "line": "First on the private leaderboard, checked at 13:05",
             "note": "The score uses both models. The cases shown here use the first model only.",
             "how": [["1. Measure", f"{n_signals} measurements per order: size, distance from the best price, how long it lasted, what vanished with it."],
                     ["2. Score twice", "One model sees the order alone. The other also sees how its neighbours scored."],
                     ["3. Blend and rank", "We average the two into one score, then rank every order in the day."],
                     ["4. Check the odds", "For each case: of the 100 past cases with the closest scores, how many were spoofing?"]]} if sent.exists() else None
    if (DASH / "case.html").exists():
        t = json.dumps({"meta": {**d["meta"], "show": True, "private": final}, "cases": short}, separators=(",", ":"))
        (DASH / "show.html").write_text((DASH / "case.html").read_text().replace("/*CASES_JSON*/", t.replace("</", "<\\/"), 1))
    print({k: v for k, v in d["meta"].items() if k != "evidence"}, f"{len(text) / 1024:.0f} KB")
    if a.show:
        for c in d["cases"]:
            print(c["rank"], c["score"], c["pattern"], c["side"], len(c["orders"]), "orders", "truth", c["truth"], c["demo_role"] or "", {k: v["v"] for k, v in c["features"].items()})


if __name__ == "__main__":
    main()
