# Gaia DR4 Harbor tasks

The `harbor_tasks/` directory holds 2,000 [Harbor](https://harborframework.com) tasks (schema 1.4) for RL post-training on the work astronomers do to vet Gaia DR4 binary and companion solutions. There are 8 families of 250 tasks each, and **every task uses a different real Gaia DR4 system** (2,000 distinct `source_id`s). Each task gives the agent real DR4 data in `/app/data/`. The agent writes `/app/answer.json`, and a deterministic grader in a separate verifier container awards partial credit per answer key.

```sh
harbor run -p harbor_tasks -a oracle -n 8                        # reference solutions: all score 1.0
harbor run -p harbor_tasks -a claude-code -m <model> -i "*epoch-*"   # one family subset
```

## Families

| Family | DR4 input | The agent must | Ground truth | Label mix |
|---|---|---|---|---|
| `astrometric-mass-function` | `Orbital` row | convert a0 to au, compute the photocentre mass function and its propagated error, and judge whether the distance is reliable (ϖ/σ ≥ 10) | computed from the row | 150 reliable / 100 not |
| `sb1-mass-function` | `SB1` row + `nss_masses.m1` | compute f(M), a1 sin i and the minimum companion mass, and classify it | computed; f(M) agrees with ESA's published `mass_function` to <1% (the column is withheld) | 167 star / 73 BD / 10 planet |
| `dark-companion-mass` | `Orbital` row + m1 | invert Kepler's third law for a dark companion and classify it | computed | 83 planet / 83 BD / 84 star |
| `rv-followup-planning` | `Orbital` row + m1 | predict the RV semi-amplitude K1 and pick the cheapest spectrograph that reaches K1 ≥ 5σ | computed | 139 LAMOST / 50 APOGEE / 50 CHIRON / 11 HARPS |
| `luminous-companion-test` | `AstroSpectroSB1` row | compare the photocentre a0 with the RV-derived a1, propagate errors, and apply a 3σ verdict | computed | 100 luminous / 100 dark-consistent / 50 inconsistent |
| `eclipse-ephemeris` | `EclipsingBinary` row | predict the next 3 primary eclipses, the secondary-eclipse phase and e cos ω, and judge whether the orbit is eccentric | computed | 125 eccentric / 125 circular |
| `epoch-signal-detection` | per-CCD epoch astrometry (Golden Sample) | fit a single-star model and a Keplerian model, decide whether an orbit is required, and give its period | DR4 pipeline outcome (accepted `Orbital` solution, or no NSS solution of any kind) | 125 orbit / 125 none |
| `epoch-orbit-recovery` | per-CCD epoch astrometry | fit P, the photocentre a0 and e from raw transits | published DR4 `Orbital` solution (P ±5%, a0 ±25%, e ±max(0.1, 2σ)) | 250 orbits, P from 17 d to several years |

The catalogue families are easier: the formulas and conventions are in the instructions, and the challenge is selecting the right columns, handling units and propagating errors. The two epoch families are open-ended fitting problems with real Gaia transits.

## Data provenance

All inputs come from ESA's public DR4 CDN (`cdn.gea.esac.esa.int/Gaia/gdr4/`), downloaded 2026-12-06:

- **`Non-single_stars/NssTwoBodyOrbit` and `NssMasses`:** 120 shards spaced evenly through the file list, about 379k solutions in all.
- **`Golden_sample/EpochAstrometryGoldenSample`:** one file from each of four sky regions (`000`, `31222`, `5322` and `901111`). Only the needed columns were range-read, for 1,402 `Orbital` sources and 2,000 controls. Controls are sources with no two-body solution and no acceleration solution.

`cache/catalog/manifest.json` and `cache/epochs/manifest.json` list the URLs and SHA-256 digests.

Agents see an opaque `target_id`. The identifiers and sky position are removed from their inputs. The true `source_id` appears only in `task.toml` metadata and `index.json`, neither of which is copied into the agent container.

## How the labels were checked

- **Reference fitter:** `reference.py` runs a circular periodogram and then an eccentric least-squares refinement. Across all 1,402 Orbital sources it recovers the catalogue period within 3% for 85% of them, and for 98.7% of those it also recovers a0 within 20%. The fitted parallaxes match the catalogue (median ratio 0.9998), which confirms the time, scan-angle and parallax-factor conventions.
- **Epoch task filters:** epoch tasks keep only systems where this independent refit agrees with the DR4 label. Positives must have the period recovered and ΔBIC > 50. Negatives must have ΔBIC < 50.
- **Oracle and adversarial runs:** `validate_local.py` runs every oracle and grader outside Docker, plus empty and perturbed answers. The oracle scores 1.0 on all 2,000 tasks, empty answers score 0, and perturbed answers average ≤0.09 per family.
- **Harbor runs:** in Docker, the `oracle` agent scored 1.0 on 16 sampled tasks (2 per family) and the `nop` agent scored 0.0 on 8. `harbor lint` passes on all 2,000 tasks.

## Caveats

- **Answers can be looked up online.** For the catalogue families an agent could find the system in ESA's archive by searching on its exact parameter values. For the epoch families an agent that identified the source could read off the published period. Agent network access is left at Harbor's default because installed agents need to reach their model API. For RL, restrict it with `--allow-agent-host` or an allowlist that excludes `*.esa.int`, `gaia.aip.de` and similar hosts.
- **Epoch tasks are biased towards solvable orbits.** Only orbits that the reference fitter recovers were kept, so the hardest 15% of DR4 orbits are absent. Detection negatives are "no published NSS solution". Some may be binaries that Gaia did not solve, and the filter removed those with strong signals.
- **The physics is explicit and simplified.** The dark-companion, luminous-companion and RV-planning families assume a dark companion, uncorrelated errors and linear error propagation. The instructions state these assumptions, so a correct answer means "followed the stated method", not a confirmed astrophysical identity.
- **Rare classes are thin.** There are only 11 HARPS targets and 10 planet-mass SB1 minimums, because so few such systems exist in the sampled shards.

## Rebuilding

```sh
uv pip install numpy scipy pandas pyarrow requests harbor
python fetch_catalog.py 120   # ~170 MB
python fetch_epochs.py        # range-reads ~250 MB from 4 Golden Sample files
python fit_all.py             # ~15 min on 13 cores
python build_tasks.py         # writes ../harbor_tasks (seeded; deterministic)
python validate_local.py ../harbor_tasks
```

Each task uses `python:3.12-slim` with pinned numpy, scipy, pandas, pyarrow and astropy. The Dockerfile is identical across tasks up to the `COPY data/` layer, so Docker builds the dependency layer once.
