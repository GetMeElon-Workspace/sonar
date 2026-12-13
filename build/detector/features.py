"""One trading day in, one row of features per placed order out. Plain code, no model.

Files are complete days, so features may use what happened after placement.
Everything is relative (ticks, lots, shares of depth, ranks) so it carries to unseen instruments.
"""
from pathlib import Path

import numpy as np
import polars as pl
from scipy.stats import rankdata

LEVELS = range(1, 11)
IDS = ["order_id"]


def load_day(path: Path) -> pl.DataFrame:
    s = lambda side, n: pl.sum_horizontal([pl.col(f"{side}_size_{i}").fill_null(0) for i in range(1, n + 1)])
    return (
        pl.scan_parquet(path)
        .select(
            "seq", "msg_type", "side", "price", "size", "order_id", "aggressor_order_id",
            pl.col("timestamp").cast(pl.Datetime("ns")).cast(pl.Int64).alias("t"),
            pl.col("bid_price_1").alias("bid"), pl.col("ask_price_1").alias("ask"),
            s("bid", 1).alias("bd1"), s("ask", 1).alias("ad1"),
            s("bid", 5).alias("bd5"), s("ask", 5).alias("ad5"),
            s("bid", 10).alias("bd10"), s("ask", 10).alias("ad10"),
        )
        .sort("seq")
        .collect()
    )


def _cum(values):
    return np.concatenate([[0.0], np.cumsum(values, dtype=float)])


def _window_sum(times, cum, lo, hi):
    """Sum of events with lo <= time <= hi."""
    return cum[np.searchsorted(times, hi, "right")] - cum[np.searchsorted(times, lo, "left")]


def _since_last(times, at):
    i = np.searchsorted(times, at, "right") - 1
    out = np.full(len(at), np.nan)
    ok = i >= 0
    out[ok] = (at[ok] - times[i[ok]]) / 1e6
    return out


def build(day: pl.DataFrame, tick: float, lot: int) -> pl.DataFrame:
    n = day.height
    t = day["t"].to_numpy()
    num = lambda c: day[c].cast(pl.Float64).fill_null(np.nan).to_numpy()
    bid, ask = num("bid"), num("ask")
    mid = (bid + ask) / 2
    depth = {c: num(c) for c in ("bd1", "ad1", "bd5", "ad5", "bd10", "ad10")}

    d = day.select("seq", "msg_type", "side", "price", "size", "order_id", "t").with_row_index("i")
    placed = d.filter(pl.col("msg_type") == "PLACE")
    first = placed.group_by("order_id", maintain_order=True).agg(
        pl.col("i").first().alias("i0"), pl.col("t").first().alias("t0"),
        pl.col("side").first(), pl.col("price").first(), pl.col("size").first(),
        pl.col("size").max().alias("size_max"), pl.len().alias("n_place"),
        pl.col("price").n_unique().alias("n_prices"),
        pl.col("i").last().alias("ip_last"), pl.col("t").last().alias("tp_last"), pl.col("price").last().alias("price_last"),
    )
    life = d.group_by("order_id").agg(
        pl.col("i").last().alias("i1"), pl.col("t").last().alias("t1"),
        pl.col("msg_type").last().alias("last_type"),
        (pl.col("msg_type") == "AMEND").sum().alias("n_amend"),
        (pl.col("msg_type") == "TRADE").sum().alias("n_fill"),
        pl.col("size").filter(pl.col("msg_type") == "TRADE").sum().alias("filled"),
        pl.col("size").filter(pl.col("msg_type") == "CANCEL").last().fill_null(0).alias("cancel_size"),
    )
    aggr = (
        day.filter(pl.col("msg_type") == "TRADE").group_by("aggressor_order_id")
        .agg(pl.col("size").sum().alias("aggr_filled")).rename({"aggressor_order_id": "order_id"})
    )
    o = first.join(life, on="order_id", how="left", maintain_order="left").join(aggr, on="order_id", how="left", maintain_order="left")
    a = {c: o[c].to_numpy() for c in ("i0", "i1", "t0", "t1", "tp_last", "ip_last", "side")}
    i0, i1, ipl = a["i0"].astype(int), a["i1"].astype(int), a["ip_last"].astype(int)
    t0, t1, side = a["t0"], a["t1"], a["side"].astype(float)
    size = o["size"].cast(pl.Float64).to_numpy()
    price = o["price"].to_numpy()
    cancelled = (o["last_type"] == "CANCEL").to_numpy()
    filled = o["filled"].cast(pl.Float64).to_numpy()
    b0, b1 = np.maximum(i0 - 1, 0), np.maximum(i1 - 1, 0)  # book just before placing and before leaving
    isbid = side > 0

    def same(k, i):
        return np.where(isbid, depth["bd" + k][i], depth["ad" + k][i])

    def opp(k, i):
        return np.where(isbid, depth["ad" + k][i], depth["bd" + k][i])

    touch0 = np.where(isbid, bid[b0], ask[b0])
    touch1 = np.where(isbid, bid[b1], ask[b1])
    price_last = o["price_last"].to_numpy()
    life_ms = (t1 - t0) / 1e6
    f = {
        "size_lots": size / lot,
        "size_rank": o["size"].rank("average").to_numpy() / max(o.height, 1),
        "size_same_count": o.select(pl.len().over("size")).to_series().to_numpy(),
        "size_vs_depth1": size / (same("1", b0) + 1), "size_vs_depth5": size / (same("5", b0) + 1),
        "size_vs_depth10": size / (same("10", b0) + 1), "size_vs_opp5": size / (opp("5", b0) + 1),
        "dist0": side * (touch0 - price) / tick, "dist1": side * (touch1 - price_last) / tick,
        "spread0": (ask[b0] - bid[b0]) / tick,
        "life_ms": life_ms, "life_last_ms": (t1 - a["tp_last"]) / 1e6,
        "n_place": o["n_place"].to_numpy(), "n_prices": o["n_prices"].to_numpy(),
        "n_amend": o["n_amend"].to_numpy(), "n_fill": o["n_fill"].to_numpy(),
        "filled_share": filled / np.maximum(size, 1),
        "aggr_share": o["aggr_filled"].cast(pl.Float64).fill_null(0).to_numpy() / np.maximum(size, 1),
        "cancelled": cancelled.astype(float),
        "imb0": (same("5", b0) - opp("5", b0)) / (same("5", b0) + opp("5", b0) + 1),
        "imb_after": (same("5", i0) - opp("5", i0)) / (same("5", i0) + opp("5", i0) + 1),
        "imb1": (same("5", b1) - opp("5", b1)) / (same("5", b1) + opp("5", b1) + 1),
        "imb1_after": (same("5", i1) - opp("5", i1)) / (same("5", i1) + opp("5", i1) + 1),
        "mid_move": side * (mid[b1] - mid[b0]) / tick,
        "msgs_in_life": i1 - i0,
    }
    for h in (1, 10):  # mid move in the seconds after leaving
        j = np.minimum(np.searchsorted(t, t1 + int(h * 1e9), "right") - 1, n - 1)
        f[f"mid_after_{h}s"] = side * (mid[j] - mid[b1]) / tick

    # Trades. aggressor side is opposite to the resting side on the row.
    # A spoof bid helps a sell: either a resting ask is lifted, or a sell aggressor hits bids.
    tr = day.filter(pl.col("msg_type") == "TRADE").select("t", "side", "size")
    for name, want in (("opp_rest", -side), ("opp_aggr", side)):
        vol, n_tr, since, near, after = (np.full(o.height, np.nan) for _ in range(5))
        for s in (1, -1):
            x = tr.filter(pl.col("side") == s)
            tt, cum, cnt = x["t"].to_numpy(), _cum(x["size"].to_numpy()), _cum(np.ones(x.height))
            m = want == s
            vol[m] = _window_sum(tt, cum, t0[m], t1[m])
            n_tr[m] = _window_sum(tt, cnt, t0[m], t1[m])
            since[m] = _since_last(tt, t1[m])
            near[m] = _window_sum(tt, cum, np.maximum(t0[m], t1[m] - 10**9), t1[m])
            after[m] = _window_sum(tt, cum, t1[m] + 1, t1[m] + 10**9)
        f[name + "_vol"] = vol / np.maximum(size, 1)
        f[name + "_rate"] = n_tr / (life_ms / 1e3 + 1)
        f[name + "_n"] = n_tr
        f[name + "_since_ms"] = since
        f[name + "_since_frac"] = since / (life_ms + 1)
        f[name + "_last1s"] = near / np.maximum(size, 1)
        f[name + "_after1s"] = after / np.maximum(size, 1)

    pulled = cancelled & (filled == 0)
    f.update(_campaign(side, t0, t1, size, price, pulled, tick))
    f["place_rate"] = f["n_place"] / (life_ms / 1e3 + 1)
    f["size_same_share"] = f["size_same_count"] / max(o.height, 1)
    f["size_vs_median"] = size / np.median(size)
    # the same measures as ranks within the day, so a quiet stock and a busy one look alike
    for k in ("size_vs_depth1", "size_vs_depth5", "size_vs_opp5", "life_ms", "life_last_ms", "dist0", "dist1", "msgs_in_life", "opp_rest_vol", "opp_aggr_vol",
              "camp_size", "pull_n_50ms", "pull_n_1s", "pull_size_1s", "place_n_100ms", "place_n_1s", "size_same_count", "spread0"):
        f["r_" + k] = rankdata(np.nan_to_num(np.asarray(f[k], dtype=float))) / max(o.height, 1)
    out = pl.DataFrame({k: np.asarray(v, dtype=np.float32) for k, v in f.items()}).insert_column(0, o["order_id"])
    return out.with_columns(_t0=pl.Series(t0), _t1=pl.Series(t1), _side=pl.Series(side.astype(np.int8)), _pulled=pl.Series(pulled))


def _campaign(side, t0, t1, size, price, pulled, tick, k=8):
    """Same side orders that were placed together and withdrawn together, unfilled."""
    n = len(t0)
    out = {c: np.zeros(n) for c in ("camp_n", "camp_size", "camp_levels", "camp_tight", "place_n_100ms", "place_n_1s",
                                     "pull_n_50ms", "pull_n_1s", "pull_size_1s", "opp_pull_n_1s")}
    gap = np.full(n, np.nan)
    simil = np.zeros(n)
    for s in (1, -1):
        m = np.flatnonzero(side == s)
        tp = np.sort(t0[m])
        one = _cum(np.ones(len(m)))
        out["place_n_100ms"][m] = _window_sum(tp, one, t0[m] - 10**8, t0[m] + 10**8)
        out["place_n_1s"][m] = _window_sum(tp, one, t0[m] - 10**9, t0[m] + 10**9)
        q = np.flatnonzero((side == s) & pulled)
        q = q[np.argsort(t1[q], kind="stable")]
        tc, c1, cs = t1[q], _cum(np.ones(len(q))), _cum(size[q])
        out["pull_n_50ms"][m] = _window_sum(tc, c1, t1[m] - 5 * 10**7, t1[m] + 5 * 10**7)
        out["pull_n_1s"][m] = _window_sum(tc, c1, t1[m] - 10**9, t1[m] + 10**9)
        out["pull_size_1s"][m] = _window_sum(tc, cs, t1[m] - 10**9, t1[m] + 10**9) / np.maximum(size[m], 1)
        o = np.flatnonzero(side == -s)
        out["opp_pull_n_1s"][o] = _window_sum(tc, c1, t1[o] - 10**9, t1[o] + 10**9)
        for j in range(1, k + 1):  # neighbours in withdrawal order
            if len(q) <= j:
                break
            x, y = q[:-j], q[j:]
            dtp, dtc = np.abs(t0[x] - t0[y]), t1[y] - t1[x]
            together = (dtc < 10**9) & (dtp < 2 * 10**9)
            alike = np.minimum(size[x], size[y]) / np.maximum(np.maximum(size[x], size[y]), 1)
            for u, v in ((x, y), (y, x)):
                out["camp_n"][u] += together
                out["camp_size"][u] += together * size[v]
                out["camp_levels"][u] += together * (price[x] != price[y])
                out["camp_tight"][u] += together * (np.abs(price[x] - price[y]) <= 3 * tick)
                simil[u] = np.maximum(simil[u], together * alike)
                g = np.where(together, dtp / 1e6, np.nan)
                gap[u] = np.fmin(gap[u], g)
    out["camp_size"] = out["camp_size"] / np.maximum(size, 1)
    out["camp_gap_ms"], out["camp_alike"] = gap, simil
    return out


def rule_score(x: pl.DataFrame) -> np.ndarray:
    """Step A. Large, withdrawn unfilled, the other side traded while it rested, pulled soon after."""
    c = {k: np.nan_to_num(x[k].to_numpy().astype(float)) for k in
         ("size_rank", "cancelled", "filled_share", "camp_n", "opp_rest_vol", "opp_aggr_vol")}
    since = np.fmin(x["opp_rest_since_ms"].to_numpy(), x["opp_aggr_since_ms"].to_numpy())
    traded = (c["opp_rest_vol"] + c["opp_aggr_vol"]) > 0
    return c["cancelled"] * (c["filled_share"] == 0) * c["size_rank"] ** 4 * (1 + traded) * (1 + np.exp(-np.nan_to_num(since, nan=1e9) / 1000)) * (1 + np.log1p(c["camp_n"]))


def day_features(folder: Path, file_id: str, tick: float, lot: int) -> pl.DataFrame:
    x = build(load_day(Path(folder) / "features" / f"{file_id}.parquet"), tick, lot)
    return x.insert_column(0, pl.Series("file_id", [file_id] * x.height))


def neighbour_scores(x: pl.DataFrame, score: np.ndarray, k: int = 8) -> np.ndarray:
    """Step C. How suspicious are the orders that were placed and withdrawn with this one?"""
    n = x.height
    side, t0, t1, pulled = (x[c].to_numpy() for c in ("_side", "_t0", "_t1", "_pulled"))
    best, total, cnt, loose = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
    day = x["file_id"].rle_id().to_numpy()
    q = np.flatnonzero(pulled)
    q = q[np.lexsort((t1[q], side[q], day[q]))]
    for j in range(1, k + 1):
        a, b = q[:-j], q[j:]
        ok = (side[a] == side[b]) & (day[a] == day[b])
        near = ok & (t1[b] - t1[a] < 10**9) & (np.abs(t0[a] - t0[b]) < 2 * 10**9)
        wide = ok & (t1[b] - t1[a] < 60 * 10**9)
        for u, v in ((a, b), (b, a)):
            best[u] = np.maximum(best[u], near * score[v])
            total[u] += near * score[v]
            cnt[u] += near
            loose[u] = np.maximum(loose[u], wide * score[v])
    return np.column_stack([score, best, total, total / np.maximum(cnt, 1), loose]).astype(np.float32)
