"""Single-column leakage probe over orbital_solutions, gaia_source and per-star epoch-table aggregates.

For every column, fit a decision stump on the train split (10 train-quantile bins + a NULL bin
for numeric columns, one bin per value otherwise; each bin predicts its majority class) and score
it on the held-out eval split. No metadata column may reach 45% eval accuracy.

Label-defining evidence columns (a class *is defined* by a threshold on them) are reported but
exempt: hiding them would make the task unsolvable. Run with -s to see the table.
"""
import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest

from gaia_vetter.tasks import load_labels, load_tasks
from gaia_vetter.tools import DB_PATH

THRESHOLD = 0.45
# f(M)-defining orbit columns separate the BH-like and planet-like regimes by design (that is the physics);
# within each regime several classes overlap. Reported, not asserted.
EVIDENCE = {"orbital_solutions.semi_major_axis", "orbital_solutions.semi_major_axis_error"}
REPORT = Path(__file__).resolve().parents[1] / "build" / "v2" / "leakage_report.json"


def frame():
    labels = load_labels()
    t = pd.DataFrame([{"source_id": x["source_id"], "split": x["split"],
                       "y": labels[x["task_id"]]["ground_truth_verdict"]} for x in load_tasks()])
    db = duckdb.connect(str(DB_PATH), read_only=True)
    out = {}
    aggregates = {
        "epoch_astrometry_agg": "SELECT source_id, count(*) AS n_transits, avg(n_ccd) AS mean_ccd, "
                                "median(al_err_mas) AS med_al_err FROM epoch_astrometry GROUP BY source_id",
        "epoch_photometry_agg": "SELECT source_id, count(*) AS n_phot FROM epoch_photometry GROUP BY source_id",
        "nearby_sources_agg": "SELECT source_id, count(*) AS n_neighbours FROM nearby_sources GROUP BY source_id",
    }
    for table in ("orbital_solutions", "gaia_source", *aggregates):
        df = db.sql(aggregates.get(table, f"SELECT * FROM {table}")).df()
        for col in df.columns:
            if col == "source_id":
                continue  # anonymised hash
            out[f"{table}.{col}"] = t.merge(df[["source_id", col]].rename(columns={col: "x"}), how="left")
    return out


def stump_accuracy(d):
    tr, ev = d[d.split == "train"], d[d.split == "eval"]
    x = pd.to_numeric(d.x, errors="coerce") if d.x.dtype != object else None
    if x is not None and x.nunique() > 12:
        edges = np.unique(np.nanquantile(pd.to_numeric(tr.x, errors="coerce"), np.linspace(0, 1, 11)))
        def binned(s):
            v = pd.to_numeric(s, errors="coerce")
            return np.where(v.isna(), -1, np.searchsorted(edges[1:-1], v.fillna(0), side="right"))
    else:
        def binned(s):
            return s.astype(str).values
    btr, bev = binned(tr.x), binned(ev.x)
    rule = pd.Series(tr.y.values).groupby(btr).agg(lambda s: s.value_counts().idxmax())
    default = tr.y.value_counts().idxmax()
    pred = [rule.get(b, default) for b in bev]
    return float(np.mean(np.array(pred) == ev.y.values))


FRAMES = frame()


def test_report_all_columns():
    acc = {c: round(stump_accuracy(d), 3) for c, d in FRAMES.items()}
    REPORT.parent.mkdir(exist_ok=True)
    REPORT.write_text(json.dumps(dict(sorted(acc.items(), key=lambda kv: -kv[1])), indent=1))
    for c, a in sorted(acc.items(), key=lambda kv: -kv[1])[:12]:
        print(f"{a:.3f}  {c}{'  (evidence)' if c in EVIDENCE else ''}")


@pytest.mark.parametrize("column", sorted(c for c in FRAMES if c not in EVIDENCE))
def test_no_single_metadata_column_predicts_verdict(column):
    acc = stump_accuracy(FRAMES[column])
    assert acc <= THRESHOLD, f"{column} alone predicts the eval verdict with {acc:.1%} accuracy"


def test_every_case_has_one_orbit_row():
    db = duckdb.connect(str(DB_PATH), read_only=True)
    n_rows, n_src = db.execute("SELECT count(*), count(DISTINCT source_id) FROM orbital_solutions").fetchone()
    ids = {t["source_id"] for t in load_tasks()}
    have = {r[0] for r in db.execute("SELECT source_id FROM orbital_solutions WHERE semi_major_axis > 0 AND period > 0").fetchall()}
    assert n_rows == n_src and ids <= have


def test_spatial_split_has_no_overlap_and_respects_longitude():
    tasks = load_tasks()
    train = {t["source_id"] for t in tasks if t["split"] == "train"}
    ev = {t["source_id"] for t in tasks if t["split"] == "eval"}
    assert train.isdisjoint(ev)
    import pandas as pd
    cases = pd.read_parquet(Path(__file__).resolve().parents[1] / "build" / "v2" / "cases.parquet").set_index("source_id")
    labels = load_labels()
    for t in tasks:
        l = cases.loc[labels[t["task_id"]]["gaia_source_id"], "l"]
        assert (l < 180) == (t["split"] == "train")


def test_prompts_are_identical_up_to_source_id():
    tasks = load_tasks()
    templates = {t["prompt"].replace(str(t["source_id"]), "{sid}") for t in tasks}
    assert len(templates) == 1
