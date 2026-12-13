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
    mean = lambda models, data: np.mean([k.predict_proba(data)[:, 1] for k in models], axis=0)
    if "big" in m:  # four views of the same order, averaged as log odds
        M = x.select(m["more"]).to_numpy()
        first = mean(m["base"], X)
        near = neighbour_scores(x, first)
        views = [first, mean(m["stack2"], np.hstack([X, near])), mean(m["big"], M), mean(m["big2"], np.hstack([M, near]))]
        views = [np.clip(v, 1e-7, 1 - 1e-7) for v in views]
        score = 1 / (1 + np.exp(-np.mean([np.log(v / (1 - v)) for v in views], axis=0)))
    else:
        score = mean(m["models"], X)
    out = x.select("file_id", "order_id").with_columns(score=pl.Series(score))
    out.write_parquet(a.output) if a.output.suffix == ".parquet" else out.write_csv(a.output)
    print(f"{out.height} orders scored")


if __name__ == "__main__":
    main()
