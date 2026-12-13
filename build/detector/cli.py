"""predict --input <folder> --output predictions.csv   (offline, CPU)"""
import argparse
from pathlib import Path

import joblib
import numpy as np
import polars as pl

from .features import neighbour_scores
from .train import MODEL, all_features


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--jobs", type=int, default=4)
    a = p.parse_args()
    x = all_features(a.input, jobs=a.jobs)
    m = joblib.load(MODEL)
    X = x.select(m["cols"]).to_numpy()
    if "stack" in m:
        base, second = m["stack"]
        score = second.predict_proba(np.hstack([X, neighbour_scores(x, base.predict_proba(X)[:, 1])]))[:, 1]
    else:
        score = np.mean([k.predict_proba(X)[:, 1] for k in m["models"]], axis=0)
    out = x.select("file_id", "order_id").with_columns(score=pl.Series(score))
    out.write_parquet(a.output) if a.output.suffix == ".parquet" else out.write_csv(a.output)
    print(f"{out.height} orders scored")


if __name__ == "__main__":
    main()
