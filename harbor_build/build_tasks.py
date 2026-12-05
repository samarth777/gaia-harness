"""Build 2,000 Harbor tasks (8 families x 250 distinct systems) from real Gaia DR4 data.

Inputs (made by fetch_catalog.py, fetch_epochs.py and fit_all.py):
  cache/nss_all.parquet, cache/masses_all.parquet, cache/epochs/*.parquet, cache/epoch_fit_table.parquet
Output: ../harbor_tasks/<family>-NNN/ plus ../harbor_tasks/index.json

Run: python build_tasks.py [--out DIR] [--per-family 250]
"""

import argparse
import hashlib
import json
import math
import random
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

import reference as R

HERE = Path(__file__).resolve().parent
FILES = HERE / "task_files"
SEED = 20261206
PER_FAMILY = 250
EPOCH_PERIOD_TOL = 0.03  # reference fit must reproduce the catalog period this well to keep a system
EPOCH_A0_TOL = 0.20

DOCKERFILE = """FROM python:3.12-slim
RUN pip install --no-cache-dir numpy==2.2.6 scipy==1.15.3 pandas==2.2.3 pyarrow==20.0.0 astropy==7.1.0
WORKDIR /app
COPY data/ /app/data/
"""

TEST_SH = """#!/bin/bash
mkdir -p /logs/verifier
python3 /tests/grade.py /app/answer.json /tests/expected.json /logs/verifier || echo 0 > /logs/verifier/reward.txt
"""

SOLVE_SH = """#!/bin/bash
set -e
python3 /solution/solve.py
"""

PREAMBLE = """You are an astronomer vetting a Gaia DR4 non-single-star result. The inputs are real Gaia DR4 data in `/app/data/`. The target is identified only by an opaque id.

The sandbox has Python 3.12 with numpy, scipy, pandas, pyarrow and astropy. You do not need internet access.

Write your result to **`/app/answer.json`** as a single JSON object with exactly the keys listed under *Answer*. Use plain JSON numbers, `true`/`false` and strings, and no units in values. Scoring gives partial credit per key.
"""

CONSTANTS = """Use these constants: G·M☉ = 1.32712440018e11 km³ s⁻², 1 au = 149597870.7 km, 1 day = 86400 s, 1 yr = 365.25 d, M_Jup = M☉/1047.5654. Classify a companion mass as `planet` below 13 M_Jup, `brown_dwarf` from 13 to below 80 M_Jup, and `star` at 80 M_Jup and above."""

NSS_NOTE = """`nss_solution.json` is the catalogue row from `gaiadr4.nss_two_body_orbit`, with identifiers and sky position removed. Angles are in degrees, `period` and times are in days, `semi_major_axis` is the angular semi-major axis of the photocentre orbit in mas, `parallax` is in mas, and `semi_amplitude_primary` is in km/s. Every `*_error` column is a 1σ uncertainty."""

MASS_NOTE = """`primary_mass.json` gives the primary mass `m1` (M☉) and its 16th/84th percentile bounds from `gaiadr4.nss_masses`. Use the `m1` value."""

INSTRUCTIONS = {
    "astrometric_mass_function": """# Photocentre orbit scale and astrometric mass function

{preamble}
## Inputs
- `/app/data/nss_solution.json`. {nss}

## Task
Convert the astrometric orbit to physical units and judge whether the distance is good enough to interpret it.

1. Compute the photocentre semi-major axis in au, `a0_au`. Use the inverse parallax as the distance.
2. Compute the astrometric (photocentre) mass function `astrometric_mass_function_msun = a0_au³ / P_yr²`, in M☉.
3. Propagate the 1σ uncertainties of `semi_major_axis`, `parallax` and `period` linearly to get the *fractional* uncertainty of that mass function, `astrometric_mass_function_rel_err`. Treat them as uncorrelated.
4. Report `parallax_over_error`. Set `distance_reliable` to true only if `parallax_over_error ≥ 10`, where the inverse-parallax distance bias is small.

{constants}

## Answer
```json
{{"a0_au": 0.0, "astrometric_mass_function_msun": 0.0, "astrometric_mass_function_rel_err": 0.0, "parallax_over_error": 0.0, "distance_reliable": true}}
```
""",
    "sb1_mass_function": """# Spectroscopic binary: mass function and minimum companion mass

{preamble}
## Inputs
- `/app/data/nss_solution.json`. A single-lined spectroscopic (SB1) orbit. {nss} The catalogue's own `mass_function` column has been removed.
- `/app/data/primary_mass.json`. {mass}

## Task
1. Compute the spectroscopic mass function `mass_function_msun = (1−e²)^{{3/2}} K³ P / (2πG)` in M☉.
2. Compute the projected semi-major axis of the primary's orbit, `a1_sini_au`.
3. Assume an edge-on orbit (sin i = 1) and the given `m1`. Solve for the *minimum* companion mass, `m2_min_msun`.
4. Classify that minimum mass as `m2_min_class` (`planet`, `brown_dwarf` or `star`).

{constants}

## Answer
```json
{{"mass_function_msun": 0.0, "a1_sini_au": 0.0, "m2_min_msun": 0.0, "m2_min_class": "star"}}
```
""",
    "dark_companion_mass": """# What could be orbiting this star? Dark-companion mass from an astrometric orbit

{preamble}
## Inputs
- `/app/data/nss_solution.json`. An astrometric (`Orbital`) solution. {nss}
- `/app/data/primary_mass.json`. {mass}

## Task
Assume the companion contributes no light, so the photocentre orbit equals the primary's orbit about the barycentre.

1. Compute `a0_au` from the angular semi-major axis and the parallax.
2. Solve Kepler's third law for the companion mass `m2_dark_msun`. Use `m2³ / (m1 + m2)² = a0_au³ / P_yr²`.
3. Report the same mass in Jupiter masses, `m2_dark_mjup`.
4. Classify it as `companion_class` (`planet`, `brown_dwarf` or `star`).

{constants}

## Answer
```json
{{"a0_au": 0.0, "m2_dark_msun": 0.0, "m2_dark_mjup": 0.0, "companion_class": "planet"}}
```
""",
    "rv_followup_planning": """# Planning radial-velocity follow-up of an astrometric orbit

{preamble}
## Inputs
- `/app/data/nss_solution.json`. An astrometric (`Orbital`) solution with no radial velocities. {nss}
- `/app/data/primary_mass.json`. {mass}

## Task
You need to confirm the orbit spectroscopically. Assume a dark companion, so the photocentre orbit is the primary's orbit.

1. Solve for the dark-companion mass `m2_dark_msun` with `m2³/(m1+m2)² = a0_au³/P_yr²`, where `a0_au = semi_major_axis / parallax`.
2. Predict the primary's radial-velocity semi-amplitude in m/s, `k1_predicted_ms = 2π a0 sin i / (P √(1−e²))`. Use the catalogue inclination.
3. Choose the **cheapest** spectrograph whose single-epoch precision σ satisfies K1 ≥ 5σ. If none does, answer `none`.

| instrument | precision σ (m/s) | relative cost |
|---|---|---|
| LAMOST-MRS | 1000 | 1 |
| APOGEE | 100 | 2 |
| CHIRON | 15 | 3 |
| HARPS | 2 | 5 |

{constants}

## Answer
```json
{{"m2_dark_msun": 0.0, "k1_predicted_ms": 0.0, "instrument": "HARPS"}}
```
""",
    "luminous_companion_test": """# Is the companion luminous? Comparing the photocentre and spectroscopic orbits

{preamble}
## Inputs
- `/app/data/nss_solution.json`. A combined astrometric and single-lined spectroscopic (`AstroSpectroSB1`) solution. {nss}

## Task
When a companion is dark, the photocentre orbit equals the primary's orbit. Light from a luminous companion pulls the photocentre towards the barycentre and shrinks its orbit. Test which case the data support.

1. Compute the photocentre semi-major axis `a0_au = semi_major_axis / parallax`.
2. Compute the primary's true semi-major axis from the RV orbit, `a1_au = K P √(1−e²) / (2π sin i)`.
3. Report `ratio = a0_au / a1_au` and its 1σ uncertainty `ratio_err`. Propagate the uncertainties of `semi_major_axis`, `parallax`, `semi_amplitude_primary`, `period`, `eccentricity` and `inclination` linearly. Treat them as uncorrelated, and use radians for the inclination term.
4. Set `verdict` to one of:
   - `luminous_companion`: the ratio is below 1 by more than 3σ.
   - `inconsistent`: the ratio is above 1 by more than 3σ, which no physical companion can produce.
   - `consistent_with_dark`: anything else.

{constants}

## Answer
```json
{{"a0_au": 0.0, "a1_au": 0.0, "ratio": 0.0, "ratio_err": 0.0, "verdict": "consistent_with_dark"}}
```
""",
    "eclipse_ephemeris": """# Eclipse ephemeris and orbital eccentricity from eclipse timing

{preamble}
## Inputs
- `/app/data/nss_solution.json`. An `EclipsingBinary` solution. {nss}
- `/app/data/task.json`. Its `window_start` is the start of an observing window, in days on the **same time axis** as `eclipse_time_primary`.

## Task
1. List the next three primary mid-eclipse times strictly after `window_start`, as `next_primary_eclipses`. Use the catalogue period and `eclipse_time_primary`, on the same time axis.
2. Compute the orbital phase of the secondary eclipse relative to the primary, `secondary_phase`, in [0, 1).
3. Estimate `ecosw_approx = (π/2)(secondary_phase − 0.5)`.
4. Set `eccentric` to true if the secondary eclipse is displaced from phase 0.5 by more than 0.01.
5. Report the primary eclipse duration in hours, `primary_duration_hours`.

## Answer
```json
{{"next_primary_eclipses": [0.0, 0.0, 0.0], "secondary_phase": 0.5, "ecosw_approx": 0.0, "eccentric": false, "primary_duration_hours": 0.0}}
```
""",
    "epoch_signal_detection": """# Does this star wobble? Detecting an orbit in Gaia epoch astrometry

{preamble}
## Inputs
`/app/data/epochs.csv` holds per-CCD Gaia DR4 epoch astrometry for one source, from the public Golden Sample `EpochAstrometryGoldenSample`. {epochs}

## Task
Decide whether the along-scan positions require an orbital (Keplerian) photocentre motion on top of the standard five-parameter single-star model. If they do, report the orbital period.

- `orbit_detected`: true if an orbit is statistically required.
- `period_days`: your best orbital period, searched between 20 and 2500 days. Report your best period even if you answer false.
- `delta_bic`: the BIC improvement of the orbit model over the single-star model. Count the orbit model's 7 extra parameters (P, e, a reference phase and 4 Thiele–Innes constants).

The reference label is the Gaia DR4 pipeline's outcome: an accepted `Orbital` solution, or no non-single-star solution of any kind. Each label was cross-checked by an independent refit of these epochs.

## Answer
```json
{{"orbit_detected": true, "period_days": 0.0, "delta_bic": 0.0}}
```
""",
    "epoch_orbit_recovery": """# Recovering a photocentre orbit from Gaia epoch astrometry

{preamble}
## Inputs
`/app/data/epochs.csv` holds per-CCD Gaia DR4 epoch astrometry for one source, from the public Golden Sample `EpochAstrometryGoldenSample`. Gaia DR4 publishes an `Orbital` solution for this source; it is not provided. {epochs}

## Task
Fit a single-companion Keplerian photocentre orbit together with the five astrometric parameters. Search periods between 20 and 2500 days. Report:

- `period_days`: orbital period.
- `photocentre_semimajor_mas`: angular semi-major axis of the photocentre orbit, in mas.
- `eccentricity`.

Scoring compares your values with the published DR4 solution.

## Answer
```json
{{"period_days": 0.0, "photocentre_semimajor_mas": 0.0, "eccentricity": 0.0}}
```
""",
}

EPOCH_NOTE = """Columns:

| column | meaning |
|---|---|
| `transit_id` | one focal-plane transit; its CCD rows share it |
| `ccd` | CCD index within the transit |
| `obs_time_tcb` | observation time in **nanoseconds** since J2010.0 (MJD 55197.0, TCB) |
| `obs_time_bary_corr` | barycentric light-time correction for the transit, in nanoseconds; add it to `obs_time_tcb` |
| `scan_pos_angle` | scan position angle θ in degrees |
| `parallax_factor_al` | along-scan parallax factor for the transit |
| `centroid_pos_al` | along-scan centroid position in mas, relative to the source's reference position |
| `centroid_pos_error_al` | 1σ uncertainty of `centroid_pos_al`, in mas |
| `used_by_agis_al` | whether the astrometric solution accepted this CCD measurement |

An empty cell is a missing value in DR4.

The along-scan position of a single star is `Δα* sinθ + Δδ cosθ + (μα* sinθ + μδ cosθ)(t − t_ref) + ϖ · parallax_factor_al`. The DR4 reference epoch t_ref is J2017.5 (MJD 57936.375). For a photocentre orbit, add `(B X + G Y) sinθ + (A X + F Y) cosθ`, where X = cos E − e, Y = √(1−e²) sin E, and A, B, F, G are the Thiele–Innes constants."""


def tid(family, sid):
    return "gdr4-" + hashlib.sha256(f"{SEED}:{family}:{sid}".encode()).hexdigest()[:12]


def clean(row, drop=()):
    out = {}
    for k, v in row.items():
        if k in ("source_id", "solution_id", "ra", "ra_error", "dec", "dec_error", "correlations", "bit_index") or k in drop:
            continue
        if isinstance(v, np.ndarray):
            v = [x.item() if hasattr(x, "item") else x for x in v]
            v = [None if isinstance(x, float) and not math.isfinite(x) else x for x in v]
            if all(x is None for x in v):
                continue
        elif isinstance(v, (float, np.floating)):
            if not math.isfinite(v):
                continue
            v = float(v)
        elif isinstance(v, (np.integer,)):
            v = int(v)
        elif isinstance(v, (np.bool_,)):
            v = bool(v)
        elif v is None:
            continue
        out[k] = v
    return out


def checks(*items):
    return [dict(key=k, kind=kind, value=v, tol=tol, weight=w) for k, kind, v, tol, w in items]


def jsonable(x):
    if isinstance(x, dict):
        return {k: jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    return x


class Builder:
    def __init__(self, out, per_family):
        self.out, self.n = out, per_family
        self.rng = random.Random(SEED)
        self.used = set()
        self.index = []
        self.nss = pd.read_parquet(HERE / "cache/nss_all.parquet")
        m = pd.read_parquet(HERE / "cache/masses_all.parquet")
        self.masses = m[np.isfinite(m.m1) & (m.m1 > 0)]

    def take(self, df, k, label=""):
        ids = [s for s in df.source_id.drop_duplicates().tolist() if s not in self.used]
        self.rng.shuffle(ids)
        if len(ids) < k:
            raise SystemExit(f"not enough systems for {label}: {len(ids)} < {k}")
        chosen = ids[:k]
        self.used.update(chosen)
        return df.drop_duplicates("source_id").set_index("source_id").loc[chosen].reset_index()

    def stratified(self, df, key, quotas, label):
        parts = []
        spare = 0
        for cls, q in quotas.items():
            pool = df[df[key] == cls]
            avail = len([s for s in pool.source_id.unique() if s not in self.used])
            got = min(q + spare, avail)
            spare = q + spare - got
            parts.append(self.take(pool, got, f"{label}/{cls}"))
        if spare:
            raise SystemExit(f"{label}: short by {spare}")
        return pd.concat(parts, ignore_index=True)

    def mass_for(self, sid, prefixes):
        m = self.masses[(self.masses.source_id == sid) & self.masses.combination_method.str.startswith(prefixes)]
        r = m.iloc[0]
        return dict(m1=float(r.m1), m1_lower=float(r.m1_lower), m1_upper=float(r.m1_upper), m1_ref=r.m1_ref)

    def write(self, family, k, sid, data, expected_checks, meta, extra_task=None):
        name = f"{family.replace('_', '-')}-{k:03d}"
        d = self.out / name
        for sub in ("environment/data", "tests", "solution"):
            (d / sub).mkdir(parents=True, exist_ok=True)
        task_json = dict(family=family, target_id=tid(family, sid), **(extra_task or {}))
        (d / "environment/data/task.json").write_text(json.dumps(task_json, indent=1))
        for fname, content in data.items():
            p = d / "environment/data" / fname
            if isinstance(content, pd.DataFrame):
                content.to_csv(p, index=False)
            else:
                p.write_text(json.dumps(jsonable(content), indent=1))
        (d / "environment/Dockerfile").write_text(DOCKERFILE)
        text = INSTRUCTIONS[family].format(preamble=PREAMBLE, nss=NSS_NOTE, mass=MASS_NOTE,
                                           constants=CONSTANTS, epochs=EPOCH_NOTE)
        (d / "instruction.md").write_text(text)
        (d / "tests/expected.json").write_text(json.dumps(jsonable(dict(checks=expected_checks)), indent=1))
        shutil.copy(FILES / "grade.py", d / "tests/grade.py")
        (d / "tests/test.sh").write_text(TEST_SH)
        shutil.copy(FILES / "solve.py", d / "solution/solve.py")
        shutil.copy(HERE / "reference.py", d / "solution/reference.py")
        (d / "solution/solve.sh").write_text(SOLVE_SH)
        for f in (d / "tests/test.sh", d / "solution/solve.sh"):
            f.chmod(0o755)
        diff = meta.pop("difficulty", "medium")
        toml = f'''schema_version = "1.4"
artifacts = ["/app/answer.json"]

[task]
name = "gaia-dr4/{name}"
description = "{meta['title']}"
keywords = ["astronomy", "gaia", "dr4", "{family}"]

[metadata]
family = "{family}"
difficulty = "{diff}"
target_id = "{task_json['target_id']}"
gaia_source_id = "{sid}"
solution_type = "{meta['solution_type']}"
data_release = "Gaia DR4"
provenance = "{meta['provenance']}"
label_source = "{meta['label_source']}"

[verifier]
timeout_sec = 300.0
environment_mode = "separate"

[agent]
timeout_sec = {meta.get('agent_timeout', 900.0)}

[environment]
build_timeout_sec = 900.0
cpus = 1
memory_mb = 2048
'''
        (d / "task.toml").write_text(toml)
        self.index.append(dict(task=name, family=family, gaia_source_id=str(sid), target_id=task_json["target_id"],
                               difficulty=diff, **{k: v for k, v in meta.items() if k not in ("title", "provenance")}))

    # ---------------- families ----------------
    def catalog_orbital(self):
        o = self.nss[(self.nss.solution_type == "Orbital") & (self.nss.parallax > 0)]
        o = o[np.isfinite(o[["semi_major_axis", "semi_major_axis_error", "parallax_error", "period", "period_error",
                             "eccentricity", "inclination"]]).all(axis=1)]
        return o

    def fam_astro_mf(self):
        o = self.catalog_orbital().copy()
        o["rel"] = np.where(o.parallax / o.parallax_error >= 10, "good", "poor")
        sel = self.stratified(o, "rel", {"poor": self.n * 2 // 5, "good": self.n - self.n * 2 // 5}, "astro_mf")
        for k, r in enumerate(sel.to_dict("records")):
            sol = clean(r, drop=("rel",))
            a = R.astrometric_mass_function(sol)
            self.write("astrometric_mass_function", k, r["source_id"], {"nss_solution.json": sol}, checks(
                ("a0_au", "rel", a["a0_au"], 0.01, 1),
                ("astrometric_mass_function_msun", "rel", a["astrometric_mass_function_msun"], 0.01, 1),
                ("astrometric_mass_function_rel_err", "rel", a["astrometric_mass_function_rel_err"], 0.05, 1),
                ("parallax_over_error", "rel", a["parallax_over_error"], 0.01, 0.5),
                ("distance_reliable", "bool", a["distance_reliable"], 0, 1),
            ), dict(title="Photocentre orbit scale and astrometric mass function", solution_type="Orbital",
                    difficulty="easy", provenance="NssTwoBodyOrbit", label_source="computed from catalogue values",
                    answer_class="distance_reliable" if a["distance_reliable"] else "distance_unreliable"))

    def fam_sb1(self):
        s = self.nss[self.nss.solution_type == "SB1"]
        s = s[np.isfinite(s[["semi_amplitude_primary", "period", "eccentricity"]]).all(axis=1)]
        ms = self.masses[self.masses.combination_method == "SB1_M1"].drop_duplicates("source_id")
        s = s.merge(ms[["source_id", "m1"]], on="source_id")
        rows = []
        for r in s.to_dict("records"):
            a = R.spectroscopic_mass_function(r, r["m1"])
            cat = r["mass_function"][0] if r["mass_function"] is not None else np.nan
            if np.isfinite(cat) and abs(a["mass_function_msun"] / cat - 1) < 0.01:  # agrees with ESA's value
                rows.append(dict(source_id=r["source_id"], cls=a["m2_min_class"]))
        cls = pd.DataFrame(rows)
        q_low = min(self.n // 3, (cls.cls != "star").sum())
        pool = cls.assign(cls=np.where(cls.cls == "star", "star", "substellar"))
        sel = self.stratified(pool, "cls", {"substellar": q_low, "star": self.n - q_low}, "sb1")
        for k, sid in enumerate(sel.source_id):
            r = s[s.source_id == sid].iloc[0].to_dict()
            m1 = self.mass_for(sid, ("SB1",))
            sol = clean(r, drop=("mass_function", "m1"))
            a = R.spectroscopic_mass_function(sol, m1["m1"])
            self.write("sb1_mass_function", k, sid, {"nss_solution.json": sol, "primary_mass.json": m1}, checks(
                ("mass_function_msun", "rel", a["mass_function_msun"], 0.01, 1),
                ("a1_sini_au", "rel", a["a1_sini_au"], 0.01, 1),
                ("m2_min_msun", "rel", a["m2_min_msun"], 0.02, 1.5),
                ("m2_min_class", "exact", a["m2_min_class"], 0, 1),
            ), dict(title="Spectroscopic binary mass function and minimum companion mass", solution_type="SB1",
                    difficulty="easy", provenance="NssTwoBodyOrbit + NssMasses",
                    label_source="computed; mass function cross-checked against ESA's published value (<1%)",
                    answer_class=a["m2_min_class"]))

    def _orbital_with_m1(self):
        o = self.catalog_orbital()
        o = o[o.parallax / o.parallax_error >= 5]
        ms = self.masses[self.masses.combination_method.str.startswith("ORBITAL")].drop_duplicates("source_id")
        return o.merge(ms[["source_id", "m1"]], on="source_id")

    def fam_dark(self):
        o = self._orbital_with_m1()
        o["cls"] = [R.dark_companion(r, r["m1"])["companion_class"] for r in o.to_dict("records")]
        third = self.n // 3
        sel = self.stratified(o, "cls", {"planet": third, "brown_dwarf": third, "star": self.n - 2 * third}, "dark")
        for k, sid in enumerate(sel.source_id):
            r = o[o.source_id == sid].iloc[0].to_dict()
            m1 = self.mass_for(sid, ("ORBITAL",))
            sol = clean(r, drop=("m1", "cls"))
            a = R.dark_companion(sol, m1["m1"])
            self.write("dark_companion_mass", k, sid, {"nss_solution.json": sol, "primary_mass.json": m1}, checks(
                ("a0_au", "rel", a["a0_au"], 0.01, 1),
                ("m2_dark_msun", "rel", a["m2_dark_msun"], 0.02, 1.5),
                ("m2_dark_mjup", "rel", a["m2_dark_mjup"], 0.02, 0.5),
                ("companion_class", "exact", a["companion_class"], 0, 1.5),
            ), dict(title="Dark-companion mass from a Gaia astrometric orbit", solution_type="Orbital",
                    difficulty="medium", provenance="NssTwoBodyOrbit + NssMasses", label_source="computed (dark-companion assumption)",
                    answer_class=a["companion_class"]))

    def fam_rv(self):
        o = self._orbital_with_m1()
        o["inst"] = [R.rv_followup(r, r["m1"])["instrument"] for r in o.to_dict("records")]
        names = ["HARPS", "CHIRON", "APOGEE", "LAMOST-MRS", "none"]
        free = o[~o.source_id.isin(self.used)].drop_duplicates("source_id")
        avail = {c: int((free.inst == c).sum()) for c in names}
        quota = {c: min(avail[c], self.n // 5) for c in names}
        rest = self.n - sum(quota.values())
        for c in sorted(names, key=lambda c: -avail[c]):
            add = min(rest, avail[c] - quota[c]); quota[c] += add; rest -= add
        print("rv quotas", quota)
        sel = self.stratified(o, "inst", quota, "rv")
        for k, sid in enumerate(sel.source_id):
            r = o[o.source_id == sid].iloc[0].to_dict()
            m1 = self.mass_for(sid, ("ORBITAL",))
            sol = clean(r, drop=("m1", "inst"))
            a = R.rv_followup(sol, m1["m1"])
            self.write("rv_followup_planning", k, sid, {"nss_solution.json": sol, "primary_mass.json": m1}, checks(
                ("m2_dark_msun", "rel", a["m2_dark_msun"], 0.02, 1),
                ("k1_predicted_ms", "rel", a["k1_predicted_ms"], 0.02, 1.5),
                ("instrument", "exact", a["instrument"], 0, 1.5),
            ), dict(title="Planning RV follow-up of a Gaia astrometric orbit", solution_type="Orbital",
                    difficulty="medium", provenance="NssTwoBodyOrbit + NssMasses", label_source="computed (dark-companion assumption)",
                    answer_class=a["instrument"]))

    def fam_luminous(self):
        a = self.nss[(self.nss.solution_type == "AstroSpectroSB1") & (self.nss.parallax > 0)]
        cols = ["semi_major_axis", "semi_major_axis_error", "parallax_error", "semi_amplitude_primary",
                "semi_amplitude_primary_error", "period", "period_error", "eccentricity", "eccentricity_error",
                "inclination", "inclination_error"]
        a = a[np.isfinite(a[cols]).all(axis=1) & (a.parallax / a.parallax_error >= 5)].copy()
        a["v"] = [R.luminous_companion(r)["verdict"] for r in a.to_dict("records")]
        q = {"luminous_companion": self.n * 2 // 5, "inconsistent": self.n // 5}
        q["consistent_with_dark"] = self.n - sum(q.values())
        sel = self.stratified(a, "v", q, "luminous")
        for k, sid in enumerate(sel.source_id):
            r = a[a.source_id == sid].iloc[0].to_dict()
            sol = clean(r, drop=("v",))
            x = R.luminous_companion(sol)
            self.write("luminous_companion_test", k, sid, {"nss_solution.json": sol}, checks(
                ("a0_au", "rel", x["a0_au"], 0.01, 0.5),
                ("a1_au", "rel", x["a1_au"], 0.01, 1),
                ("ratio", "rel", x["ratio"], 0.01, 1),
                ("ratio_err", "rel", x["ratio_err"], 0.05, 1),
                ("verdict", "exact", x["verdict"], 0, 1.5),
            ), dict(title="Is the companion luminous? Photocentre vs spectroscopic orbit", solution_type="AstroSpectroSB1",
                    difficulty="hard", provenance="NssTwoBodyOrbit", label_source="computed (3-sigma rule on a0/a1)",
                    answer_class=x["verdict"]))

    def fam_eclipse(self):
        e = self.nss[self.nss.solution_type == "EclipsingBinary"]
        e = e[np.isfinite(e[["period", "eclipse_time_primary", "eclipse_time_secondary", "eclipse_duration_primary"]]).all(axis=1)].copy()
        ph = ((e.eclipse_time_secondary - e.eclipse_time_primary) / e.period) % 1
        e["ecc"] = np.where(abs(ph - 0.5) > 0.012, "ecc", np.where(abs(ph - 0.5) < 0.008, "circ", "edge"))
        sel = self.stratified(e, "ecc", {"ecc": self.n // 2, "circ": self.n - self.n // 2}, "eclipse")
        for k, sid in enumerate(sel.source_id):
            r = e[e.source_id == sid].iloc[0].to_dict()
            sol = clean(r, drop=("ecc",))
            start = round(self.rng.uniform(3000, 3400), 3)
            x = R.eclipse_ephemeris(sol, start)
            tol = 0.002  # days (~3 min)
            self.write("eclipse_ephemeris", k, sid, {"nss_solution.json": sol}, checks(
                ("next_primary_eclipses", "list_abs", x["next_primary_eclipses"], tol, 1.5),
                ("secondary_phase", "abs", x["secondary_phase"], 0.002, 1),
                ("ecosw_approx", "abs", x["ecosw_approx"], 0.003, 1),
                ("eccentric", "bool", x["eccentric"], 0, 1),
                ("primary_duration_hours", "rel", x["primary_duration_hours"], 0.01, 0.5),
            ), dict(title="Eclipse ephemeris and e·cos(ω) from eclipse timing", solution_type="EclipsingBinary",
                    difficulty="easy", provenance="NssTwoBodyOrbit", label_source="computed from catalogue ephemeris",
                    answer_class="eccentric" if x["eccentric"] else "circular"), extra_task=dict(window_start=start))

    # ---------------- epoch families ----------------
    def _epochs(self):
        if not hasattr(self, "_ep"):
            self._ep = pd.concat([pd.read_parquet(f) for f in sorted((HERE / "cache/epochs").glob("*.parquet"))])
            fits = pd.read_parquet(HERE / "cache/epoch_fit_table.parquet")
            o = self.nss[self.nss.solution_type == "Orbital"].drop_duplicates("source_id")
            fits = fits.merge(o[["source_id", "eccentricity_error", "period_error", "semi_major_axis_error"]],
                              left_on="sid", right_on="source_id", how="left")
            fits["p_ok"] = abs(fits.period_days / fits.cat_p - 1) < EPOCH_PERIOD_TOL
            fits["a_ok"] = abs(fits.photocentre_semimajor_mas / fits.cat_a - 1) < EPOCH_A0_TOL
            fits["e_tol"] = np.maximum(0.1, 2 * fits.eccentricity_error.fillna(0))
            fits["e_ok"] = abs(fits.eccentricity - fits.cat_e) < fits.e_tol
            fits["det"] = fits.delta_bic > R.DETECTION_DBIC
            fits["source_id"] = fits.sid
            self._fits = fits
        return self._ep, self._fits

    def _epoch_table(self, sid):
        ep = self._ep[self._ep.source_id == sid]
        cols = ["transit_id", "ccd", "obs_time_tcb", "obs_time_bary_corr", "scan_pos_angle", "parallax_factor_al",
                "centroid_pos_al", "centroid_pos_error_al", "used_by_agis_al"]
        return ep[cols].sort_values(["transit_id", "ccd"]).reset_index(drop=True), float(ep.g_mag.iloc[0])

    def fam_recover(self):
        _, f = self._epochs()
        good = f[f.pos & f.p_ok & f.a_ok & f.e_ok & f.det]
        sel = self.take(good, self.n, "recover")
        for k, r in enumerate(sel.to_dict("records")):
            sid = r["source_id"]
            table, g = self._epoch_table(sid)
            self.write("epoch_orbit_recovery", k, sid, {"epochs.csv": table}, checks(
                ("period_days", "rel", r["cat_p"], 0.05, 2),
                ("photocentre_semimajor_mas", "rel", r["cat_a"], 0.25, 1.5),
                ("eccentricity", "abs", r["cat_e"], float(r["e_tol"]), 1),
            ), dict(title="Recover a photocentre orbit from Gaia epoch astrometry", solution_type="Orbital",
                    difficulty="hard", provenance="EpochAstrometryGoldenSample + NssTwoBodyOrbit",
                    label_source="published DR4 Orbital solution; reference refit agrees", agent_timeout=1800.0,
                    answer_class=f"P={r['cat_p']:.0f}d"), extra_task=dict(g_mag=round(g, 3)))

    def fam_detect(self):
        _, f = self._epochs()
        pos = f[f.pos & f.p_ok & f.det]
        neg = f[~f.pos & ~f.det]
        half = self.n // 2
        sel = pd.concat([self.take(pos, half, "detect+"), self.take(neg, self.n - half, "detect-")])
        sel = sel.sample(frac=1, random_state=SEED)
        for k, r in enumerate(sel.to_dict("records")):
            sid = r["source_id"]
            table, g = self._epoch_table(sid)
            if r["pos"]:
                ch = checks(("orbit_detected", "bool", True, 0, 2), ("period_days", "rel", r["cat_p"], 0.05, 1))
            else:
                ch = checks(("orbit_detected", "bool", False, 0, 3))
            self.write("epoch_signal_detection", k, sid, {"epochs.csv": table}, ch,
                       dict(title="Detect an orbit in Gaia epoch astrometry", solution_type="Orbital" if r["pos"] else "none",
                            difficulty="hard", provenance="EpochAstrometryGoldenSample + NssTwoBodyOrbit",
                            label_source="DR4 pipeline outcome; reference refit agrees", agent_timeout=1800.0,
                            answer_class="orbit" if r["pos"] else "no_orbit"), extra_task=dict(g_mag=round(g, 3)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=HERE.parent / "harbor_tasks")
    ap.add_argument("--per-family", type=int, default=PER_FAMILY)
    args = ap.parse_args()
    if args.out.exists():
        shutil.rmtree(args.out)
    args.out.mkdir(parents=True)
    b = Builder(args.out, args.per_family)
    # Epoch families first: they have the smallest pools.
    for fam in (b.fam_recover, b.fam_detect, b.fam_luminous, b.fam_dark, b.fam_rv, b.fam_sb1, b.fam_astro_mf, b.fam_eclipse):
        fam()
        print(fam.__name__, "done", len(b.index), flush=True)
    shutil.copy(HERE / "README.md", args.out / "README.md")
    (args.out / "index.json").write_text(json.dumps(b.index, indent=1))
    print(len(b.index), "tasks,", len(b.used), "distinct systems")


if __name__ == "__main__":
    main()
