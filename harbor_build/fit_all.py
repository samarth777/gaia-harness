"""Run the reference epoch fitter on every extracted source; writes cache/epoch_fits.json."""
import json, glob, sys, time
import numpy as np, pandas as pd
from multiprocessing import Pool
import reference as R


def one(args):
    sid, df = args
    try:
        tb = R.bin_transits({c: df[c].to_numpy() for c in df.columns})
        if tb.shape[1] < 30:
            return sid, None
        return sid, R.fit_epochs(*tb)
    except Exception as exc:
        return sid, {"error": repr(exc)}


if __name__ == "__main__":
    jobs = []
    for f in sorted(glob.glob("cache/epochs/*.parquet")):
        df = pd.read_parquet(f)
        for sid, g in df.groupby("source_id"):
            jobs.append((int(sid), g))
    if len(sys.argv) > 1:
        jobs = jobs[: int(sys.argv[1])]
    t0 = time.time()
    with Pool() as p:
        res = dict(p.map(one, jobs, chunksize=4))
    json.dump({str(k): v for k, v in res.items()}, open("cache/epoch_fits.json", "w"))
    print(len(res), "fits in", round(time.time() - t0), "s")
