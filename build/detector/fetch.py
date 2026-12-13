"""Wait for PULSE_API_KEY in .env, then download day by day: a first batch of training days, the public test, the rest."""
import json
import re
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "build" / "data"
API = "https://f-hackathon-api-f-hackathon.apps.pulse.gcp.simudyne.com/hackathon/files"
FIRST = int(sys.argv[1]) if len(sys.argv) > 1 else 30


def key():
    while True:
        p = ROOT / ".env"
        m = p.exists() and re.search(r"^\s*(?:export\s+)?PULSE_API_KEY\s*=\s*[\"']?([^\s\"']+)", p.read_text(), re.M)
        if m:
            return m.group(1)
        time.sleep(2)


def get(url, k):
    for i in range(4):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers={"X-API-Key": k}), timeout=120).read()
        except urllib.error.HTTPError as e:
            if e.code in (401, 403):
                sys.exit(f"API refused the key: HTTP {e.code}")
            err = e
        except OSError as e:
            err = e
        time.sleep(1 + i)
    raise err


def save(split, path, k):
    out = (DATA / split / path).resolve()
    if not out.is_relative_to(DATA.resolve()):
        raise ValueError("path outside data folder")
    if out.exists():
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_suffix(out.suffix + ".part")
    part.write_bytes(get(f"{API}/{split}/{path}", k))
    part.rename(out)


def main():
    say = lambda *a: print(time.strftime("%T"), *a, flush=True)
    k = key()
    say("key found")
    pool = ThreadPoolExecutor(8)
    run = lambda split, paths: list(pool.map(lambda p: save(split, p, k), paths))
    lists = {s: [f["path"] for f in json.loads(get(f"{API}/{s}", k))["files"]] for s in ("train", "public_test")}
    meta = {s: [p for p in v if "features/" not in p] for s, v in lists.items()}
    run("train", meta["train"])
    say("labels in")
    f = pl.read_parquet(DATA / "train" / "files.parquet").with_columns(n=pl.int_range(pl.len()).over("symbol")).sort("n", "symbol")
    order = [f"features/{i}.parquet" for i in f["file_id"]]
    run("train", order[:FIRST])
    (DATA / "READY").write_text("")
    say(f"first {FIRST} training days in")
    run("public_test", meta["public_test"] + [p for p in lists["public_test"] if "features/" in p])
    (DATA / "READY_TEST").write_text("")
    say("public test in")
    run("train", order[FIRST:])
    say("all training days in")


main()
