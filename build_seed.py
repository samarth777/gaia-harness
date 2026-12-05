"""Rebuild anonymous model packets and the private, solution-specific answer key."""
import csv
import hashlib
import json
import math
from wobble import coefficients, render
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "data"
PAPER = "https://doi.org/10.3847/1538-3881/ada9e1"
BH = "https://gea.esac.esa.int/archive/documentation/GDR4/Gaia_archive/chap_datamodel/sec_dm_performance_verification/ssec_dm_bh_two_body_orbit.html"
BUG = "https://www.cosmos.esa.int/web/gaia/dr3-known-issues"
# One specifically identified solution per system. Preserve source IDs as strings.
targets = [
    ("DR4","1457486023639239296","Orbital","planet","Gaia-4 b",PAPER),
    ("DR4","5612039087715504640","Orbital","binary_impostor","ASOI-40, SB2",PAPER),
    ("DR4","3937630969071148032","Orbital","binary_impostor","ASOI-53, SB2",PAPER),
    ("DR4","4373465352415301632","Orbital","black_hole","Gaia BH1",BH),
    ("DR4","5870569352746779008","Orbital","black_hole","Gaia BH2",BH),
    ("DR4","4318465066420528000","AstroSpectroSB1","black_hole","Gaia BH3",BH),
    ("DR3","4698424845771339520","OrbitalTargetedSearch","spurious_artifact","WD 0141-675",BUG),
    ("DR3","5765846127180770432","OrbitalTargetedSearch","spurious_artifact","HIP 64690",BUG),
    ("DR3","522135261462534528","OrbitalTargetedSearch","spurious_artifact","54 Cas",BUG),
    ("DR3","1712614124767394816","OrbitalTargetedSearchValidated","spurious_artifact","HIP 66074",BUG),
]

def build():
    packets, labels = {}, {}
    with (ROOT / 'DR4_angles.csv').open() as stream:
        angles = {(r['source_id'],r['solution_type']):r for r in csv.DictReader(stream)}
    for release, source, fit, subtype, name, reference in targets:
        with (ROOT / f"{release}.csv").open() as f:
            row, = (r for r in csv.DictReader(f) if r["source_id"] == source
                    and r.get("solution_type", r.get("nss_solution_type")) == fit)
        if release == "DR3":
            a,b,f,g = [float(row[k+"_thiele_innes"]) for k in "abfg"]
            axis = (math.hypot(a+g,b-f) + math.hypot(a-g,b+f))/2
        else:
            axis = float(row["semi_major_axis"])
        key = hashlib.sha256(f"{release}/{source}/{fit}".encode()).hexdigest()[:12]
        packets[key] = {"period_days":float(row["period"]), "period_error_days":float(row["period_error"]),
                        "eccentricity":float(row["eccentricity"]), "parallax_mas":float(row["parallax"]),
                        "photocentre_semimajor_mas":axis}
        coeff = (a,b,f,g) if release == "DR3" else coefficients(axis,angles[source,fit])
        filename = f"plots/{key}.png"
        render(ROOT / filename, packets[key]["eccentricity"], coeff)
        packets[key]["images"] = {"wobble":filename}
        labels[key] = dict(release=release,source_id=source,solution_type=fit,name=name,
                           subtype=subtype,reference=reference,verdict="planet_or_black_hole"
                           if subtype in ("planet","black_hole") else subtype)
    for filename, obj in [("cases",packets),("labels",labels)]:
        (ROOT / (filename+".json")).write_text(json.dumps(obj,indent=2,sort_keys=True)+"\n")

if __name__ == "__main__":
    build()
