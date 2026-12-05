"""Convert one catalog snapshot from ingest.py into an editable, standalone case bundle."""

import argparse
import csv
import json
import math
import os
import shutil
import tempfile
from pathlib import Path

from astropy.table import Table

from ingest import digest


def prepare(snapshot, output, fit, group):
    info = json.loads((snapshot / "manifest.json").read_text())
    raw = snapshot / "fits.vot"
    if digest(raw) != info["files"]["fits.vot"]:
        raise ValueError("Catalog snapshot checksum mismatch")
    table = Table.read(raw, format="votable")
    release = "DR" + info["release"]
    field = "solution_type" if release == "DR4" else "nss_solution_type"
    mask = (table[field] == fit) & (table["source_id"] == int(info["source_id"]))
    if sum(mask) != 1:
        raise ValueError("Select exactly one solution. Found " + str(sum(mask)))
    row = table[mask][0]
    if release == "DR4":
        axis = float(row["semi_major_axis"])
    else:
        a, b, f, g = [float(row[k + "_thiele_innes"]) for k in "abfg"]
        axis = (math.hypot(a + g, b - f) + math.hypot(a - g, b + f)) / 2
    values = dict(
        period_days=float(row["period"]),
        period_error_days=float(row["period_error"]),
        eccentricity=float(row["eccentricity"]),
        parallax_mas=float(row["parallax"]),
        photocentre_semimajor_mas=axis,
    )
    values = {k: v for k, v in values.items() if math.isfinite(v)}
    if output.exists():
        raise ValueError("Choose a new output directory")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        dest = Path(tmp) / "case"
        for section in ("data", "benchmark", "observations"):
            (dest / section).mkdir(parents=True)
        key = "case-1"
        signal = dict(
            packet=key,
            release=release,
            source_id=info["source_id"],
            fit=fit,
            component="selected catalog orbit",
            group=group,
            snapshot_date=info["utc"][:10],
            holdings={},
        )
        raw_copy = dest / "observations/fits.vot"
        shutil.copyfile(raw, raw_copy)
        csv_path = dest / ("data/" + release + ".csv")
        with csv_path.open("w") as f:
            w = csv.writer(f)
            w.writerow(table.colnames)
            for r in table:
                w.writerow(["" if getattr(v, "mask", False) else v for v in r])
        data = {
            "benchmark/signals.json": {key: signal},
            "benchmark/rubrics.json": {},
            "data/cases.json": {key: values},
            "observations/manifest.json": {
                "observations/fits.vot": dict(sha256=digest(raw_copy), **info),
                "data/" + csv_path.name: dict(
                    sha256=digest(csv_path), source="observations/fits.vot"
                ),
            },
        }
        for filename, obj in data.items():
            (dest / filename).write_text(
                json.dumps(obj, indent=2, allow_nan=False) + "\n"
            )
        os.rename(dest, output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("snapshot", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--fit", required=True)
    p.add_argument(
        "--group",
        required=True,
        help="Curator's stable physical-system identifier across all releases",
    )
    args = p.parse_args()
    prepare(args.snapshot, args.output, args.fit, args.group)
