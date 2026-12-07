# gaia_vetter v2 — work-in-progress notes (2026-12-07)

Status: **v2 is mid-build. Not yet a valid benchmark.** Committed so the work isn't lost.

## Why v2
v1 (`tasks.jsonl` / `labels.jsonl`, `snapshot/gaia_dr4_mirror.duckdb`, 2,531 tasks) turned out to be SQL flag lookup:
a rule policy over precomputed flags (scan-angle amplitude, vari ECL class) scored 0.991 on eval, and
the leakage test failed on 10 columns (parallax alone ~0.60, i.e. a distance leak). Inkling-2-Mini pilot: 7/12 (R 0.67)
after tool fixes (`runs/` is gitignored).

v2 makes the agent do the astronomy from raw data:
- precomputed flags removed (no spurious_signal, no vari classes, no ipd/ruwe-derived flags in labels' visible form);
  agent sees raw `epoch_astrometry` (per-transit AL), `epoch_photometry` (G/BP/RP), `nearby_sources` (5" cones)
- source_ids hashed (salted blake2b; salt in gitignored `build/v2/id_salt.txt`), no ra/dec/l/b exposed
- `run_python` sandbox now allows astropy, pandas, json and the offline `gaia_workbench/gaia_local.py` client
  (AST guard + macOS sandbox-exec: no network, no reads under gaia_vetter/, no writes outside a tmpdir)
- 5 classes incl. ABSTAIN, from ESA's BH table: confidence 1 -> DORMANT_BH, 2 -> ABSTAIN, refuted -> by reason
  (eclipsing/luminous -> IMPOSTOR; scan angle / no signal / bad bootstrap / eccentricity -> SPURIOUS;
  inconsistent with RV / literature -> ABSTAIN)
- gated reward (`reward.py`): verdict .50 / physics .20 / evidence .15 / efficiency .15, wrong verdict capped at .25;
  SPURIOUS/IMPOSTOR physics credit requires actually reading the raw epoch tables
- scripted reference astronomer (`reference.py`) that runs through the same sandbox

## Pipeline
```
python -I gaia_vetter/data/v2_01_select.py        # -> build/v2/cases.parquet (566 stars)
python -I gaia_vetter/data/v2_02_fetch.py --workers 6   # TAP rows + DataLink epochs/images + neighbour cones
python -I gaia_vetter/data/v2_03_build_mirror.py  # -> gaia_workbench/mirror.duckdb, tasks_v2.jsonl, labels_v2.jsonl
python -I gaia_vetter/data/v2_04_panels.py        # -> panels_v2/<hid>.png (residual image, AL residuals, light curves)
pytest gaia_vetter/tests                           # sandbox / reward / leakage (rewritten for v2, not yet run on final build)
python -m gaia_vetter.run_eval --policy reference|orbit_only|model --split eval
```
Use at most ~6 DataLink workers: ESA DataLink resets connections under heavier load and had outages on 2026-12-06.

## Current state (read before using anything)
- **`tasks_v2.jsonl`, `labels_v2.jsonl`, `gaia_workbench/mirror.duckdb` are STALE**: interim build from the
  *previous* selection. `cases.parquet` was since reselected (305 of 566 stars changed) to fix a brightness leak.
- Last `v2_02_fetch.py` run: 947 DataLink jobs failed (ESA outage) and the neighbour cone step then crashed on a TAP
  error. Re-run it (resumable, cached) until clean, then rebuild mirror + panels.
- Selection (current `cases.parquet`): BH-like 26 BH / 44 ABSTAIN / 45 SPUR / 4 IMP; planet-like 180 EXO / 120 SPUR /
  147 IMP. Split by galactic l (train l<180, eval l>=180).

## Findings so far
- Epoch astrometry parsing + AL model validated: fitted a0 from raw epochs reproduces catalogue a0 within a few % on
  all 19 test stars.
- Leakage (interim build): `phot_g_mean_mag` 49.5% and median AL error 47% (> 45% limit). Cause: scan-angle artefacts
  are faint/red (G~14.9) vs planet hosts (G~12.4). Fixed in selection: hosts drawn from the artefact G range (10-90%),
  negatives NN-matched on (log P, log f(M), log parallax, G, BP-RP). Now G medians 14.2 / 14.5 / 13.9 (EXO/SPUR/IMP).
  Needs re-verification on the rebuilt mirror.
- **Remaining f(M) offset** in planet-like regime (median log f(M) EXO -4.7 vs ~-3.0): this is the substellar physics
  itself; pools have almost no planet-sized-f(M) artefacts. Documented, not fixed.
- **BH-like regime is hard / partly shortcut**: 41/45 SPURIOUS are ESA "bad bootstrap". On raw per-transit data,
  none of: orbit dBIC, scan-angle 2psi/3psi harmonics, leave-one-out, local bootstrap refit (P,e free), bootstrapped
  global periodogram separate them from confirmed BHs. But catalogue columns do: refuted median P 91 d vs 1,300 d,
  rel. a0 error 13% vs 2%, significance 7.5 vs 47. Proposal: drop `significance`, `gof` (and maybe `*_error`) from
  `orbital_solutions`, add a per-regime leakage report; consider exposing per-CCD astrometry.

## TODO
1. Finish fetch (re-run until 0 failures; cones), rebuild mirror + panels.
2. Run pytest (sandbox/reward/leakage) on the rebuilt mirror; decide on dropping significance/gof.
3. Tune `reference.DEFAULT` thresholds on train only; run reference + orbit_only baselines on eval.
4. Small Inkling-2-Mini pilot (a few tasks per class, with images). Key via `GAIA_MODEL_TOKEN` env var only.
5. Update README.md (still describes v1). Later: resume partition scan (1,194/1,788 done) to grow class pools.
