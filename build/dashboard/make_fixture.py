"""Write fixture.json (four made up cases) and fixture.html (template plus that JSON).

Every number here is invented so the page can be built before the detector runs.
Run: python3 build/dashboard/make_fixture.py
"""
import json
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
PLACEHOLDER = "/*CASES_JSON*/"


def make_case(seed, case_id, rank, score, side, orders, trades, book_times, truth, pct,
              rule_a, role=None, shifts=()):
    """orders: (place, end_ms or None, ticks, size, filled, end, score). trades: (t, side, ticks, size)."""
    rng = random.Random(seed)
    base = {s: [rng.randint(45, 120) + 6 * k for k in range(10)] for s in ("bid", "ask")}
    own = "bid" if side == "buy" else "ask"
    opposite = "sell" if side == "buy" else "buy"

    events = [(t, 0, "book", "Book update") for t in book_times]
    events += [(o[0], 1, "place", f"{side.capitalize()} order {i} placed: {o[3]} at {o[2]:+d} ticks")
               for i, o in enumerate(orders, 1)]
    events += [(t[0], 2, "trade", f"{t[1].capitalize()} trade: {t[3]} at {t[2]:+d} ticks") for t in trades]
    events += [(o[1], 3, "cancel", f"{side.capitalize()} order {i} cancelled: {o[3] - o[4]} removed")
               for i, o in enumerate(orders, 1) if o[5] == "cancel"]
    events.sort()

    frames = []
    for t, _, event, note in events:
        shift = sum(d for at, d in shifts if t >= at)
        levels = {}
        for s, sign in (("bid", -1), ("ask", 1)):
            levels[s] = []
            for k in range(10):
                tick = shift + sign * (k + 1)
                mine = 0
                if s == own:
                    mine = sum(o[3] - o[4] for o in orders
                               if o[2] == tick and o[0] <= t and (o[1] is None or o[1] > t))
                levels[s].append([tick, base[s][k] + rng.randint(-5, 5) + mine, mine])
        frames.append({"t_ms": t, "event": event, "note": note, **levels})

    def imbalance(f):
        b, a = (sum(x[1] for x in f[s]) for s in ("bid", "ask"))
        return round((b - a) / (b + a), 3)

    mine = [sum(x[2] for x in f[own]) for f in frames]
    focus = mine.index(max(mine))
    total = sum(o[3] for o in orders)
    ends = [o[1] for o in orders if o[1] is not None]
    cancels = [o[1] for o in orders if o[5] == "cancel"]
    last_place = max(o[0] for o in orders)
    opp = [t for t in trades if t[1] == opposite and 0 <= t[0] <= max(ends)]
    values = {
        "n_orders": len(orders),
        "size_share_depth": round(max(mine) / sum(x[1] for x in frames[focus][own]), 3),
        "ticks_from_touch": min(abs(o[2]) for o in orders) - 1,
        "lifetime_ms": round(sum(o[1] - o[0] for o in orders if o[1]) / len(ends)),
        "filled_share": round(sum(o[4] for o in orders) / total, 3),
        "opp_traded_volume": sum(t[3] for t in opp),
        "ms_trade_to_cancel": min(cancels) - max(t[0] for t in opp) if opp and cancels else None,
        "cancel_together": len(cancels),
        "imbalance_before": imbalance([f for f in frames if f["t_ms"] < 0][-1]),
        "imbalance_after": imbalance(next(f for f in frames if f["t_ms"] >= last_place)),
        "mid_move_ticks": sum(d for _, d in shifts),
    }
    return {
        "case_id": case_id, "score": score, "rule_a": rule_a, "rank": rank,
        "pattern": "layering" if len(orders) > 1 else "single_spoof", "side": side,
        "t0_ms": 34_200_000 + seed * 1_234_567, "duration_ms": max(ends),
        "ref_price": 100.0 + seed, "truth": truth, "demo_role": role,
        "features": {k: {"v": v, "pct": None if v is None else pct.get(k)} for k, v in values.items()},
        "orders": [{"order_id": f"{case_id}-{i}", "t_place_ms": o[0], "t_end_ms": o[1], "ticks": o[2],
                    "size": o[3], "filled": o[4], "end": o[5], "score": o[6], "truth": truth}
                   for i, o in enumerate(orders, 1)],
        "trades": [{"t_ms": t[0], "side": t[1], "ticks": t[2], "size": t[3]} for t in trades],
        "focus_frame": focus, "frames": frames,
    }


def build():
    cases = [
        make_case(1, "FX-001", 1, 0.97, "buy",
                  [(0, 1480, -3, 420, 0, "cancel", 0.97), (90, 1490, -4, 460, 0, "cancel", 0.96),
                   (170, 1500, -5, 500, 0, "cancel", 0.95), (260, 1510, -6, 540, 0, "cancel", 0.93)],
                  [(700, "sell", -1, 80), (960, "sell", -1, 120), (1210, "sell", 0, 95)],
                  [-600, -380, -150, 420, 560, 830, 1090, 1340, 1620, 1800, 2050], 1,
                  {"n_orders": 98, "size_share_depth": 99, "ticks_from_touch": 60, "lifetime_ms": 31,
                   "filled_share": 20, "opp_traded_volume": 96, "ms_trade_to_cancel": 4,
                   "cancel_together": 98, "imbalance_before": 48, "imbalance_after": 99, "mid_move_ticks": 92},
                  True, shifts=((560, 1), (1800, -1))),
        make_case(2, "FX-004", 4, 0.81, "sell",
                  [(0, 2300, 2, 260, 90, "cancel", 0.81), (210, 2380, 3, 240, 0, "cancel", 0.74)],
                  [(640, "sell", 1, 30), (900, "buy", 1, 70), (1500, "buy", 2, 90)],
                  [-500, -300, -120, 400, 760, 1100, 1300, 1800, 2100, 2500, 2700], 0,
                  {"n_orders": 84, "size_share_depth": 91, "ticks_from_touch": 35, "lifetime_ms": 72,
                   "filled_share": 78, "opp_traded_volume": 80, "ms_trade_to_cancel": 40,
                   "cancel_together": 85, "imbalance_before": 52, "imbalance_after": 8, "mid_move_ticks": 50},
                  True, "false_alarm"),
        make_case(3, "FX-057", 57, 0.12, "buy",
                  [(0, 5200, -2, 310, 0, "cancel", 0.12), (400, 5400, -3, 300, 0, "cancel", 0.10),
                   (800, 5900, -4, 280, 0, "cancel", 0.08)],
                  [], [-900, -500, -200, 200, 1200, 1700, 2300, 2900, 3500, 4100, 4700, 6200, 6600], 0,
                  {"n_orders": 93, "size_share_depth": 95, "ticks_from_touch": 35, "lifetime_ms": 88,
                   "filled_share": 20, "opp_traded_volume": 10, "cancel_together": 93,
                   "imbalance_before": 55, "imbalance_after": 94, "mid_move_ticks": 50},
                  True, "decoy_low"),
        make_case(4, "FX-083", 83, 0.06, "sell",
                  [(0, 640, 7, 130, 0, "cancel", 0.06)],
                  [(380, "buy", 1, 25)],
                  [-700, -450, -200, 90, 180, 270, 450, 540, 720, 810, 950, 1100, 1300], 1,
                  {"n_orders": 40, "size_share_depth": 62, "ticks_from_touch": 81, "lifetime_ms": 22,
                   "filled_share": 20, "opp_traded_volume": 55, "ms_trade_to_cancel": 61,
                   "cancel_together": 40, "imbalance_before": 50, "imbalance_after": 41, "mid_move_ticks": 50},
                  False, "miss"),
    ]
    return {
        "meta": {
            "fixture": True, "generated_at": "2026-12-13T11:30:00Z", "model_step": "C",
            "day": "Fixture day", "instrument": "FIXTURE", "labelled": True,
            "orders_scored": 12345, "n_cases_day": 90, "spoof_orders_day": 67, "rule_a_alerts_day": 890,
            "tick_size": 0.01,
            "ablation": [
                {"step": "A", "ap_mean": 0.11, "ap_worst_fold": 0.05, "folds": 4},
                {"step": "B", "ap_mean": 0.44, "ap_worst_fold": 0.22, "folds": 4},
                {"step": "C", "ap_mean": 0.55, "ap_worst_fold": None, "folds": 4},
            ],
        },
        "cases": cases,
    }


def past(k, n):
    """Share with a 95% Wilson range, as percentages."""
    z, q = 1.96, k / n
    mid, half = q + z * z / (2 * n), z * ((q * (1 - q) + z * z / (4 * n)) / n) ** 0.5
    lo, hi = ((mid + s * half) / (1 + z * z / n) * 100 for s in (-1, 1))
    return {"k": k, "n": n, "lo": round(max(lo, 0), 1), "hi": round(min(hi, 100), 1)}


def add_case_page_fields(data):
    """Invented values for the fields only case.html reads."""
    extra = [
        ((47, 50), "clear", None),
        ((31, 50), "review", {"verdict": "not_spoof", "numbers_ok": True, "model": "fixture reader",
                              "reason": "18% of the size was filled, so these orders carried real risk."}),
        ((3, 60), "review", {"verdict": "unsure", "numbers_ok": False, "model": "fixture reader",
                             "reason": "They rested 99 s with no trade on the other side."}),
        (None, None, None),
    ]
    for c, (kn, lane, agent) in zip(data["cases"], extra):
        c["confidence"] = {"pct": round(100 * kn[0] / kn[1], 1), **past(*kn)} if kn else None
        c["lane"], c["agent"] = lane, agent
    bins = [(0, 0.2, 3, 60), (0.2, 0.5, 14, 40), (0.5, 0.9, 31, 50), (0.9, 1, 47, 50)]
    data["meta"]["calibration"] = {"cases": 200, "days": 12,
                                   "bins": [{"from": a, "to": b, **past(k, n)} for a, b, k, n in bins]}
    data["meta"]["agent"] = {"model": "fixture reader", "reviewed": 20, "right": 14, "unsure": 3}


def main():
    data = build()
    add_case_page_fields(data)
    for c in data["cases"]:
        assert 15 <= len(c["frames"]) <= 30, (c["case_id"], len(c["frames"]))
    (HERE / "fixture.json").write_text(json.dumps(data, indent=1) + "\n")
    for source, target in (("template.html", "fixture.html"), ("case.html", "fixture_case.html")):
        template = (HERE / source).read_text()
        assert template.count(PLACEHOLDER) == 1, f"{source} must hold the placeholder exactly once"
        (HERE / target).write_text(template.replace(PLACEHOLDER, json.dumps(data).replace("</", "<\\/")))
    print("wrote fixture.json, fixture.html and fixture_case.html,", [len(c["frames"]) for c in data["cases"]], "frames")


if __name__ == "__main__":
    main()
