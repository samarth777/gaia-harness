"""Write tasks.jsonl (agent-visible) and labels.jsonl (verifier-only) from build/cases.parquet.

disqualifying_flags are recomputed from the frozen mirror (not from the scan), so every flag a
label relies on is something the agent can actually query.
"""
import json
from pathlib import Path

import duckdb
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
BUILD, SNAP = HERE / "build", HERE / "snapshot"
PROMPT = ("Vet Gaia DR4 orbital candidate source_id={sid} (reference epoch J2017.5). Inspect the attached 3-panel "
          "diagnostic image (diffuse-light residual cutout, astrometric orbit, and G/BP/RP epoch photometry). "
          "Use `run_sql` to query the local DR4 tables for astrometry, orbital elements, variability, and "
          "spurious-signal/quality flags. Use `run_python` to compute the astrometric mass function f(M) and "
          "companion mass lower limit where physically valid. Then call `submit_verdict` with one of: DORMANT_BH, "
          "EXOPLANET_CANDIDATE, STELLAR_BINARY_IMPOSTOR, or SPURIOUS_ARTIFACT.")
FLAG_SQL = {
    "spurious_signal.astro_scanangle_ampl3_over_error>=10": "s.astro_scanangle_ampl3_over_error >= 10",
    "spurious_signal.phot_g_scanangle_ampl2_over_error>=10": "s.phot_g_scanangle_ampl2_over_error >= 10",
    "nss_vim_fl.source_id present": "vim.source_id IS NOT NULL",
    "vari_classifier_result.classifier_best_class_name=ECL": "v.classifier_best_class_name = 'ECL'",
    "gaia_source.ipd_frac_multi_peak>5": "g.ipd_frac_multi_peak > 5",
}
SPURIOUS_FLAGS = list(FLAG_SQL)[:3]
IMPOSTOR_FLAGS = list(FLAG_SQL)[3:]


def main():
    cases = pd.read_parquet(BUILD / "cases.parquet")
    db = duckdb.connect(str(SNAP / "gaia_dr4_mirror.duckdb"), read_only=True)
    cols = ", ".join(f"coalesce({sql}, false) AS \"{name}\"" for name, sql in FLAG_SQL.items())
    flags = db.sql(f"""SELECT g.source_id,
            pow(o.semi_major_axis / o.parallax, 3) / pow(o.period / 365.25, 2) AS mf, {cols}
        FROM gaia_source g JOIN orbital_solutions o USING (source_id)
        LEFT JOIN spurious_signal s USING (source_id) LEFT JOIN vari_classifier_result v USING (source_id)
        LEFT JOIN nss_vim_fl vim USING (source_id)""").df().set_index("source_id")
    cases = cases[cases.source_id.isin(flags.index)].sort_values(["split", "verdict", "source_id"]).reset_index(drop=True)
    tasks, labels, dropped = [], [], []
    for i, c in cases.iterrows():
        f = flags.loc[c.source_id]
        on = [k for k in FLAG_SQL if bool(f[k])]
        v = c.verdict
        if v == "SPURIOUS_ARTIFACT":
            dis = [k for k in on if k in SPURIOUS_FLAGS]
        elif v == "STELLAR_BINARY_IMPOSTOR":
            dis = [k for k in on if k in IMPOSTOR_FLAGS]
        else:
            dis = []
        # Rule-labelled negatives must still show their defining flag in the frozen mirror.
        if v in ("SPURIOUS_ARTIFACT", "STELLAR_BINARY_IMPOSTOR") and not dis and not (c.rule or "").startswith("gaia_exoplanet"):
            dropped.append(int(c.source_id))
            continue
        tid = f"gaia_dr4_{len(tasks):04d}"
        sid = int(c.source_id)
        tasks.append({"task_id": tid, "source_id": sid, "split": c.split,
                      "image_path": f"gaia_vetter/panels/{sid}.png", "prompt": PROMPT.format(sid=sid)})
        labels.append({"task_id": tid, "source_id": sid, "ground_truth_verdict": v,
                       "expected_mass_function_msun": None if v == "SPURIOUS_ARTIFACT" else float(f.mf),
                       "require_mass_calculation": v in ("DORMANT_BH", "EXOPLANET_CANDIDATE"),
                       "disqualifying_flags": dis,
                       "label_source": c.rule or ("rule: " + " OR ".join(dis))})
    for name, rows in [("tasks.jsonl", tasks), ("labels.jsonl", labels)]:
        with open(HERE / name, "w") as fh:
            fh.writelines(json.dumps(r) + "\n" for r in rows)
    summary = pd.DataFrame(labels).merge(pd.DataFrame(tasks)[["task_id", "split"]]).groupby(
        ["split", "ground_truth_verdict"]).size()
    print(summary.to_string())
    print(f"{len(tasks)} tasks; dropped {len(dropped)} negatives whose flag did not reproduce in the mirror")


if __name__ == "__main__":
    main()
