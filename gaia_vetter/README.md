# gaia_vetter — blinded Gaia DR4 vetting environment

Three OpenAI-format tools (`run_sql`, `run_python`, `submit_verdict`) over a label-blinded, read-only
DuckDB mirror, a 3-panel diagnostic PNG per star, and a gated deterministic reward.

## Pipeline (all steps cached / resumable)

```
python -I gaia_vetter/data/01_scan_partitions.py        # CDN scan: astrometric NSS orbits + spurious + vari class
python -I gaia_vetter/data/02_select_freeze.py          # pick 4 classes, TAP id lookups, write snapshot/*.duckdb
python -I gaia_vetter/data/03_render_panels.py [--split eval]   # DataLink residual image + epoch photometry -> panels/
python -I gaia_vetter/data/04_build_tasks.py            # tasks.jsonl (agent) + labels.jsonl (verifier)
python -m pytest gaia_vetter/tests -q -s
python -m gaia_vetter.run_eval --policy rule|orbit_only|model --split eval --workers 4 --out runs/x.json
#   model: GAIA_MODEL_URL=https://openrouter.ai/api/v1/chat/completions
#          GAIA_MODEL_NAME=thinkingmachines/inkling-2-mini GAIA_MODEL_TOKEN_FILE=~/.config/gaia/openrouter_key
```

Anonymous ESA TAP aborts large joins, so discovery runs over the bulk CDN (column/row-group range reads)
and TAP is only used for `source_id IN (...)` lookups (300 ids per request, ~25 s each).

## Classes (current build: 999 of 1,788 sky partitions scanned)

| class | rule | train | eval |
|---|---|---|---|
| DORMANT_BH | `bh_two_body_orbit.confidence_level = 1` (7 orbits taken from the BH table) | 15 | 11 |
| EXOPLANET_CANDIDATE | `gaia_exoplanet_candidates`, no ESA comment, astrometric orbit, no negative flag | 800 | 110 |
| STELLAR_BINARY_IMPOSTOR | astrometric orbit AND (vari `ECL` OR `ipd_frac_multi_peak > 5`); + ESA SB2/SIB/DIB comments | 800 | 110 |
| SPURIOUS_ARTIFACT | astrometric orbit AND (`astro_scanangle_ampl3_over_error >= 10` OR `phot_g_scanangle_ampl2_over_error >= 10` OR in `nss_vim_fl`) | 600 | 85 |

Split: Galactic l < 180 train, l >= 180 eval, no shared source_id. Mirror: one orbit row per star; no
`solution_type`/provenance columns. `vari_classifier_result` is collapsed to one row per star (ECL wins).

## Reward (`reward.py`)
verdict 0.50 · physics 0.20 (f(M) within 5% for BH/EXO; cite the disqualifying flag and claim no
companion mass for negatives) · confounder 0.15 · efficiency 0.15 · **wrong verdict caps R at 0.25**.
Reference f(M) = (semi_major_axis / orbital_solutions.parallax)^3 / (period/365.25)^2 from the mirror.

## Results so far (eval split, 316 stars)

| policy | accuracy | mean R | notes |
|---|---|---|---|
| rule (flags + f(M)) | 0.991 | 0.993 | is the labelling rule: ceiling, not a competitor |
| orbit_only (f(M) only) | 0.687 | 0.569 | EXO F1 0.93, BH 0.96, SPUR 0.00 |

## Known problems (fix before RL)
1. **Distance leak** — leakage test fails on 10 columns. Exoplanet hosts median parallax 5.2 mas vs
   ~0.75 mas for negatives; parallax / distance_gspphot alone give ~60% eval accuracy (threshold 45%).
2. **Negatives do not mimic planets** — impostor f(M) 3e-3–0.14 vs exoplanet 3e-7–6e-5, so f(M) alone
   separates them. Only ~475 ECL and ~77 spurious orbits in the scanned sky have planet-like f(M).
   Fix: nearest-neighbour matching on (log P, log f(M), log parallax), accepting smaller classes.
3. VIM contributes ~nothing (2 of 3,775 VIM sources have an astrometric NSS orbit).
4. Labels for the two negative classes are thresholds on visible columns, so a checklist policy saturates.
5. Centre panel shows the model orbit only (no epoch-astrometry residuals yet).
