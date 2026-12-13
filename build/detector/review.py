"""Second reader for the cases the score cannot settle. Claude sees only computed facts, never the answer.

python -m detector.review [--check 16]
The verdict never changes a score or a rank. It is tested on uncertain cases from other days, where the answer is known.
"""
import argparse
import json
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import polars as pl

from .cases import build_case, confidence, day_cases, lane, make, open_day, past_cases, with_raw
from .train import DATA, OUT

MODEL = "claude-opus-5-5"
PROMPT = """You are the second reader on a market surveillance desk. A statistical score could not settle this case, so weigh the facts.
Spoofing: orders on one side with no intention to trade, placed to help a trade on the other side, then withdrawn.
Ordinary explanations: a market maker refreshing quotes, one large genuine order being moved, a reaction to a price move.
Use only these facts, computed from the order book (percentiles are against all orders that day, 0 to 100; imbalance runs from -1 to 1; times are in ms):
%s
Reply with JSON only: {"verdict": "spoof" or "not_spoof" or "unsure", "reason": "one or two plain sentences, under 40 words, quoting numbers exactly as given"}"""


def facts(c):
    f = {k: v for k, v in c["features"].items() if v["v"] is not None}
    return {"side": c["side"], **{k: (v if v["pct"] is not None else v["v"]) for k, v in f.items()},
            "orders": [{k: x[k] for k in ("t_place_ms", "t_end_ms", "ticks", "size", "filled", "end")} for x in c["orders"][:10]]}


def ask(c):
    f = json.dumps(facts(c))
    try:
        r = subprocess.run(["claude", "-p", "--model", MODEL, "--effort", "low", "--tools", "", "--setting-sources", "", "--output-format", "json"],
                           input=PROMPT % f, capture_output=True, text=True, timeout=90, cwd=OUT)
        a = json.loads(re.search(r"\{.*\}", json.loads(r.stdout)["result"], re.S).group(0))
        given = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", f)]
        said = [float(x.replace(",", "")) for x in re.findall(r"(?<![\w.])-?\d[\d,]*(?:\.\d+)?", a["reason"])]
        near = lambda x: any(abs(abs(x) - abs(g)) < 0.51 * 10 ** -len(str(x).partition(".")[2].rstrip("0")) or abs(x - 100 * g) < 0.51 for g in given)
        return {"verdict": a["verdict"] if a["verdict"] in ("spoof", "not_spoof") else "unsure", "reason": a["reason"], "numbers_ok": all(near(x) for x in said), "model": "Claude Opus 5.5"}
    except Exception as e:  # a failed call is a missing opinion, never a verdict
        print("no answer:", type(e).__name__, str(e)[:120])
        return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--check", type=int, default=16)
    n = p.parse_args().check
    shown = [c for c in make()["cases"] if c["lane"] == "review"]
    oof = pl.read_parquet(OUT / "oof.parquet")
    files = pl.read_parquet(DATA / "train" / "files.parquet")
    demo = shown[0]["case_id"][:6] if shown else "none"
    past = past_cases(oof.filter(~pl.col("file_id").str.starts_with(demo)), None)
    mid = past.filter(pl.Series([lane(confidence(past, x)) == "review" for x in past["score"]]))
    mid = mid.sample(min(n, mid.height), seed=0)
    test = []
    for (fid,), rows in mid.group_by("file_id"):
        meta, day = open_day(fid, files)
        o, g, _ = day_cases(oof, fid)
        g = with_raw(g.filter(pl.col("case").is_in(rows["case"].to_list())), day)
        dist = {k: o[k].to_numpy() for k in ("size_vs_depth5", "life_ms", "filled_share")}
        test += [build_case(day, day["t"].to_numpy(), g.filter(pl.col("case") == k).sort("t0"), meta["tick_size"], dist) for k in rows["case"]]
    with ThreadPoolExecutor(8) as ex:
        got = list(ex.map(ask, shown + test))
    mine, check = got[: len(shown)], [(a, c["truth"]) for a, c in zip(got[len(shown):], test) if a]
    meta = {"model": "Claude Opus 5.5", "reviewed": len(check), "right": sum((a["verdict"] == "spoof") == bool(t) for a, t in check if a["verdict"] != "unsure"),
            "unsure": sum(a["verdict"] == "unsure" for a, _ in check), "spoofs_in_check": int(np.sum([t for _, t in check])), "numbers_ok": sum(a["numbers_ok"] for a, _ in check)}
    (OUT / "reviews.json").write_text(json.dumps({"meta": meta, "cases": {c["case_id"]: a for c, a in zip(shown, mine) if a}}, indent=1))
    print(len(shown), "shown cases reviewed;", meta)


if __name__ == "__main__":
    main()
