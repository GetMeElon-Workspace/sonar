"""Fake days in the published schema, to prove the pipeline runs end to end. Scores mean nothing."""
import sys
from pathlib import Path

import numpy as np
import polars as pl

root = Path(sys.argv[1]); (root / "train/features").mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(0); files, labels = [], []
for k in range(6):
    rows, t = [], 0
    for i in range(3000):
        oid, side, spoof = f"{k:02x}{i:014x}", int(rng.choice([1, -1])), i % 100 == 0
        t += int(rng.exponential(5e8)); px = 100 - side * 0.01 * int(rng.integers(1, 8)); sz = int(rng.integers(1, 10) * (2000 if spoof else 100))
        rows.append((t, "PLACE", side, px, sz, None, oid, None))
        end = t + int(rng.exponential(2e9)) + 1
        rows.append((end, "CANCEL", side, px, sz, None, oid, None) if spoof or rng.random() < .7 else (end, "TRADE", side, px, sz, "FULL", oid, f"a{i:015x}"))
        labels.append((f"d{k}", oid, int(spoof), None))
    rows.sort(key=lambda r: r[0])
    d = pl.DataFrame(rows, schema={"timestamp": pl.Int64, "msg_type": pl.String, "side": pl.Int8, "price": pl.Float64, "size": pl.Int64, "fill_type": pl.String, "order_id": pl.String, "aggressor_order_id": pl.String}, orient="row")
    d = d.with_row_index("seq").with_columns(pl.col("timestamp").cast(pl.Datetime("ns")))
    d = d.with_columns([pl.lit(100 + (-.01 if s == "bid" else .01) * l).alias(f"{s}_price_{l}") for s in ("bid", "ask") for l in range(1, 11)] + [pl.lit(1000).alias(f"{s}_{c}_{l}") for s in ("bid", "ask") for c in ("size", "count") for l in range(1, 11)])
    d.write_parquet(root / f"train/features/d{k}.parquet"); files.append((f"d{k}", f"S{k % 3}", 0.01, 100))
pl.DataFrame(files, schema=["file_id", "symbol", "tick_size", "lot_size"], orient="row").write_parquet(root / "train/files.parquet")
pl.DataFrame(labels, schema={"file_id": pl.String, "order_id": pl.String, "label": pl.Int8, "episode_id": pl.String}, orient="row").write_parquet(root / "train/labels.parquet")
