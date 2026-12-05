"""Oracle solver: recomputes the answer from /app/data using the reference module. It never reads tests/."""

import csv
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import reference as R  # noqa: E402

DATA = Path(os.environ.get("GAIA_DATA_DIR", "/app/data"))
ANSWER = Path(os.environ.get("GAIA_ANSWER", "/app/answer.json"))
task = json.loads((DATA / "task.json").read_text())
family = task["family"]


def load(name):
    return json.loads((DATA / name).read_text())


if family == "astrometric_mass_function":
    ans = R.astrometric_mass_function(load("nss_solution.json"))
elif family == "sb1_mass_function":
    ans = R.spectroscopic_mass_function(load("nss_solution.json"), load("primary_mass.json")["m1"])
elif family == "dark_companion_mass":
    ans = R.dark_companion(load("nss_solution.json"), load("primary_mass.json")["m1"])
elif family == "rv_followup_planning":
    ans = R.rv_followup(load("nss_solution.json"), load("primary_mass.json")["m1"])
elif family == "luminous_companion_test":
    ans = R.luminous_companion(load("nss_solution.json"))
elif family == "eclipse_ephemeris":
    ans = R.eclipse_ephemeris(load("nss_solution.json"), task["window_start"])
elif family in ("epoch_signal_detection", "epoch_orbit_recovery"):
    with open(DATA / "epochs.csv") as fh:
        rows = list(csv.DictReader(fh))
    cols = {k: [r[k] for r in rows] for k in rows[0]}
    for k in cols:
        if k != "used_by_agis_al":
            cols[k] = [float(v) if v != "" else float("nan") for v in cols[k]]
    fit = R.fit_epochs(*R.bin_transits(cols))
    if family == "epoch_signal_detection":
        ans = dict(orbit_detected=R.detect(fit), period_days=fit["period_days"], delta_bic=fit["delta_bic"])
    else:
        ans = dict(period_days=fit["period_days"], photocentre_semimajor_mas=fit["photocentre_semimajor_mas"],
                   eccentricity=fit["eccentricity"])
else:
    raise SystemExit(f"unknown family {family}")

ANSWER.write_text(json.dumps(ans, indent=1))
print(json.dumps(ans))
