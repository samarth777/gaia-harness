# Gaia companion vetting harness

See the [GaiaVetter project notes](GAIA-VETTING-NOTES.md) for the evaluated 2,000-task collection, Podman replay, Inkling transcripts, and benchmark limitations.

Run a model through a retrospective investigation of one orbital signal. It can request evidence, compare independent measurements, fit a shared orbit, abstain, and cite the results behind its decision. The offline reference bundle has ten catalog cases. Three have paired integration episodes and expert-source-backed outcome labels. The reference policies are scripted demonstrations.

## Run the six reference episodes

Use the local Python 3.12 environment from this directory. For a fresh checkout, run `uv venv --python 3.12 .venv` and `uv pip install --python .venv/bin/python -r requirements.txt` first.

```sh
.venv/bin/python ingest.py verify
.venv/bin/python episodes.py run --output runs/my-first-run.json
.venv/bin/python episodes.py replay runs/my-first-run.json --verify-tools
.venv/bin/python -m unittest -v test_episodes
```

Use a new output filename for each experiment. The run log contains the input packet, each action, actual numerical tool results, citations, remaining budgets, final submission, score, version and input hashes. Replay can display a saved run or re-execute its tool actions offline. The latter requires matching versions, input files and source code. A digest detects accidental edits. The result is a curator-side file that includes grading data.

| Reference system | Initial evidence | Follow-up made available on request |
|---|---|---|
| Gaia-4 b | Catalog orbit, fitted plot, host mass and prerelease DR4 epoch astrometry | 23 independent velocities with formal errors from HPF, NEID and FIES. The agent can compare the two independent fits and fit their shared physical orbit. |
| Gaia-ASOI-40 | Catalog orbit and fitted plot | Published spectroscopic finding of two stellar line systems. This is a literature-evidence episode. |
| WD 0141-675 | Retracted DR3 orbital fit presented without its disposition | ESA pipeline audit identifying the processing defect for that fit. This tests interpretation of an audit. |

Both stages use a 2026-12-05 retrospective snapshot. The initial stage withholds follow-up by design. It does not recreate the actual calendar ordering of the DR4 release and earlier spectroscopy. New curated holdings carry an ISO available-by date checked against the signal snapshot. Initial astrometry must be curated to that cutoff too. The physical answer and the stage-appropriate decision are graded separately. The three development systems are excluded from trajectory training export.

## Run your model

The reference policy is the default. The catalog-only baseline uses `--policy catalog`. To use any model adapter, put its executable and arguments after `--`. It gets a fresh JSON state on stdin and emits one JSON action on stdout. State includes a tool menu, budget and history. Text models can use numeric results; vision adapters can attach the supplied PNGs.

```sh
.venv/bin/python episodes.py run --output runs/model.json -- .venv/bin/python chat_adapter.py
```

For the included chat-completions adapter, set `GAIA_MODEL_URL` to the full endpoint, `GAIA_MODEL_NAME` to its model identifier, and optionally `GAIA_MODEL_TOKEN`. Set `GAIA_MODEL_VISION=1` to send images. The model service receives only the agent packet. Offline local and hosted endpoints use the same protocol. For another API implement the same stdin/stdout contract. Example actions:

```json
{"tool":"request_observation","kind":"multi_epoch_spectroscopy"}
```

```json
{"verdict":"abstain","reason":"A luminous secondary could suppress the photocentre motion.","evidence":["e2"],"next_observation":"multi_epoch_spectroscopy"}
```

Actions consume call and compute budgets. A successful request also uses an observation credit. Repeat requests reuse earlier results and still consume calls. Default limits are 12 calls, 18 compute credits, one observation credit, and 60 seconds per model turn. Use `--calls`, `--compute`, `--observations` and `--timeout` to change them. Unavailable or invented citations fail validation. Adapters are trusted executables. For a blinded trial, isolate the model process from the curator files or run it behind an endpoint.

The adapter accepts a reply that is a bare JSON object, one wrapped in a Markdown code block, or one with text around it. It parses the first JSON object in the reply.

### Example: Claude Opus 5.5 through OpenRouter

Put `OPENROUTER_KEY=...` in a local `.env` file. The file is gitignored. Then run:

```sh
set -a && . ./.env && set +a
GAIA_MODEL_URL=https://openrouter.ai/api/v1/chat/completions \
GAIA_MODEL_NAME=anthropic/claude-opus-5.5 \
GAIA_MODEL_TOKEN="$OPENROUTER_KEY" GAIA_MODEL_TIMEOUT=170 \
.venv/bin/python episodes.py run --case 81821b28c3a3 --stage both --timeout 180 \
  --output runs/opus55-gaia4b.json -- .venv/bin/python chat_adapter.py
```

Results of one run on Gaia-4 b (`81821b28c3a3`), 2026-12-06:

| Stage | Model behaviour | Outcome |
|---|---|---|
| initial | Requested all three follow-up kinds (none available yet), then ran `physics`, `inspect_diagnostics` and `fit_astrometry` (P ≈ 579 d, ΔBIC ≈ 1702). It abstained because a luminous binary could not yet be ruled out, and named `radial_velocities` as the next observation. | **invalid**. The decision matched the expected `abstain`, but the citation list included e2, e5 and e7, which were "not available" request results. |
| followup | Ran `request_observation(radial_velocities)`, `fit_rv`, `compare_orbits` and `fit_joint`. It submitted `planet_or_black_hole`, subtype `planet` (≈10.8 M_Jup, P ≈ 576 d), and discussed the 517-day RV-only period. | **rubric pass** |

**Known issue.** Citing an unavailable observation result fails validation, and a single invalid action ends the episode. The task prompt the model sees does not state this rule. It only says to cite evidence IDs. A capable model can therefore make the correct decision and still score zero. Before using rubric scores as an RL reward, either state the rule in `TASK` or return validation errors to the model as a retry that consumes budget. Otherwise format failures will dominate the reward.

## Science tools and assumptions

- `inspect_case`, `physics`, and `visuals` expose allowlisted measurements, competing catalog fits, photocentre mass function and available images.
- `fit_astrometry` filters to AGIS-used CCD measurements for the selected source, bins by transit using inverse formal variance, and compares a five-parameter single-star model to a projected Keplerian. The time origin, barycentric corrections, scan angles and units follow the [orbitize prerelease worked example](https://orbitize.readthedocs.io/en/latest/tutorials/Gaia_DR4_Gaia4.html).
- `fit_rv` independently fits eccentric Keplerian motion and a separate offset per instrument. `compare_orbits` evaluates both possible astrometric nodes against the RVs, fitting only offsets to the predicted velocities. `fit_joint` links both datasets through the same physical orbit, assuming negligible light from the secondary. The mass estimate also assumes the supplied host mass.
- `inspect_diagnostics` returns standardized residual diagnostics, per-transit residuals with uncertainties, a PNG against time and scan angle, and the range of amplitude estimates after deleting individual transits while holding the orbital shape fixed.
- `inspect_spectra` returns either a published finding or a broadening kernel and candidate peaks for a supplied normalized spectral order. The raw-order path expects CSV columns wavelength_nm, flux, template_flux, sigma on a shared uniform log-wavelength grid. A two-line synthetic regression exercises this calculation. Distinguishing a physical binary from chance contamination requires additional evidence.
- `inspect_audit` returns the curated, signal-specific processing investigation.

The deterministic SciPy fitter searches periods from 50 to 2,000 days and eccentricities from 0.001 to 0.93 with multiple starting points. It profiles linear nuisance parameters and uses local Jacobian uncertainties. It assumes independent formal errors after transit binning and fixed RV jitter of zero. Published analyses can model correlated errors, jitter and host-mass uncertainty, and sample full posteriors. The reference fit recovers approximately 576 days and 10.8 Jupiter masses. The published joint analysis reports 571.3 days and 11.8 Jupiter masses. Integration thresholds are 2% in period and 2 Jupiter masses in mass. This is a regression check for this system. The mass point estimate alone cannot certify a new planet. [Discovery paper](https://doi.org/10.3847/1538-3881/ada9e1)

## Bring another signal into the harness

```sh
.venv/bin/python ingest.py archive catalog 1457486023639239296 runs/new-snapshot --release 4
.venv/bin/python prepare.py runs/new-snapshot runs/new-bundle --fit Orbital --group system-gaia4
.venv/bin/python episodes.py --dataset runs/new-bundle run --policy catalog --output runs/new-trace.json
```

The first command queries ESA via astroquery. The second selects exactly one fit and creates an unlabeled local bundle. Archive requests preserve the original ADQL or DataLink parameters, retrieval time and SHA-256 digests. DataLink retrieval uses `ingest.py archive datalink SOURCE_ID NEW_DIRECTORY --product EPOCH_ASTROMETRY`. The client retries interrupted transfers up to three times with fresh staging directories and records successful recovery in the snapshot manifest. An interrupted connection prevented live verification during implementation; the reference episode uses the separately sourced, checksummed prerelease file. A fresh archive product may need normalization to the demonstrated epoch VOTable layout before fitting. The original observations have units and source URLs in observations/manifest.json. `ingest.py restore` can refetch the two bundled measurement files and rejects changed upstream bytes.

To add follow-up evidence, edit the prepared bundle's benchmark/signals.json using the seed manifest as a worked example. Add an epoch_file and rv_file for measured fits, and a dated holding for each optional follow-up. The RV reader expects epoch (MJD TCB), rv and rv_err (km/s), and instrument. Add any local observation files and their SHA-256 to observations/manifest.json. Set a common physical-system group across every release, component and plot. Curators can add private scoring entries in benchmark/rubrics.json once evidence identifies a specific orbit. Unlabeled signals remain usable for inference. For multi-case bundles, assign unique packet IDs and concatenate release-specific catalog rows and per-case manifest entries.

## Evaluation and supervised export

Reports include validity, stage-specific rubric passes, coverage, per-class purity and completeness, and accuracy conditional on a verdict. Logs also record each episode's remaining budget. Evidence scoring checks whether the designated tool result was cited. Scientific quality of free-text reasons requires review. The default demonstration policy uses observation availability and catalog fit type to exercise the three curated paths. Its score measures integration only.

Assign development systems explicitly. Other groups receive a deterministic train/validation/test split, or a curator can assign one consistent split per group. After reviewing traces, place their approved hashes from `episodes.py replay` into a JSON list and run `episodes.py export RUN.json --reviewed APPROVED.json`. This emits JSONL state/action examples for valid training trajectories only. A reference-only run exports zero training rows. The original verdict-only seed export is available below.

## Original catalog-only harness

Classify the cause of one Gaia orbital solution. The seed contains six DR4 fits and four DR3 fits from ESA's public archive, downloaded on 2026-12-05. Each has numerical measurements, a reconstructed sky-plane wobble plot, and a reference-backed verdict. The plotted curve samples the fitted model. Epoch observations, measurement residuals and diffuse-light images are absent from the seed.

## Run locally

From this directory, using Python 3.9 or newer:

```sh
python3 triage.py packets
python3 triage.py evaluate python3 example_adapter.py
python3 triage.py sft > supervision.jsonl
```

The example requests a physics check then abstains. To evaluate a model, replace `python3 example_adapter.py` with your model adapter command. The harness starts the command once per turn, sends a single JSON packet on stdin and expects a single JSON action on stdout. A provider adapter forwards the task, numeric measurements and accumulated tool results to the chosen model. For a vision model, decode each visuals result's base64 PNG into that provider's image input. A text model can use the measurements alone. No provider SDK or model weights are required by the harness.

Models may request `{"tool":"physics"}` and `{"tool":"visuals"}` once each, in either order. A final answer looks like `{"verdict":"abstain","reason":"The fitted ellipse alone cannot establish whether the secondary emits light."}`. The physics tool converts angular photocentre displacement to AU and computes its Keplerian mass function. Each turn has a 60-second adapter timeout. The controller permits at most three turns and rejects repeated tools. The evaluator reports exact verdict reward (one or zero), schema status, tool use, coverage and accuracy. Reasons are required strings and are not scientifically graded. An invalid reply or an abstention earns zero against the known labels. Compare coverage as well as accuracy.

For inference use `python3 triage.py --cases my_cases.json run my-adapter`. For evaluation also pass `--labels my_labels.json` before `evaluate`. Copy the structure of data/cases.json and data/labels.json. Optional calibrated residual PNGs go in the case's images.residual and fitted or measured wobble PNGs in images.wobble, with paths relative to the cases file. Keep image content, file names and metadata free of dispositions. Include how residuals were derived in the curator's provenance. The bundled plots show the fit with north up, east right and the barycentre at the crosshairs. All packets use identical plot styling.

Supervision export supplies the initial input and a verdict target. A training pipeline can join the PNGs by case ID. The dataset supplies no expert reasoning traces. Model adapters are trusted local programs and share the user's OS permissions. Only observations and tool results pass through stdin. For blinded external evaluation, run the model separately with access only to these messages.

## Where the gold comes from

| Seed subset | Evidence and scope |
|---|---|
| Gaia-4 b, DR4 | Ground-based RVs confirm the massive planet detected astrometrically. |
| Gaia BH1, BH2, BH3, DR4 | ESA identifies these three as previously confirmed black holes. Features come from the main NSS table, with one fit per system. |
| Gaia-ASOI-40 and -53, DR4 | Double-lined spectra establish stellar binaries. The associated rows in the DR4 candidate table also explicitly say SB2. This supports the binary interpretation of the candidate, independent of the exact fitted period. |
| WD 0141-675, HIP 64690, 54 Cas and HIP 66074, DR3 | ESA traced these four DR3 NSS solutions to a processing bug. The verdict applies only to the listed fit. HIP 66074 also hosts an independently detected RV planet. |

The [follow-up paper](https://doi.org/10.3847/1538-3881/ada9e1) reports 21 stellar binaries among 28 follow-up targets. Five remained unresolved. Gaia-5 b was confirmed as a brown dwarf and is outside the three physical verdicts. For the black holes see the [ESA BH table](https://gea.esac.esa.int/archive/documentation/GDR4/Gaia_archive/chap_datamodel/sec_dm_performance_verification/ssec_dm_bh_two_body_orbit.html). For retracted orbits see [ESA DR3 known issues](https://www.cosmos.esa.int/web/gaia/dr3-known-issues).

The most direct expansion source is [ESA's DR4 candidate table](https://gea.esac.esa.int/archive/documentation/GDR4/Gaia_archive/chap_datamodel/sec_dm_performance_verification/ssec_dm_gaia_exoplanet_candidates.html). Review gaia_confirmed_id, comments, origin and solution_type privately. Confirm candidate, period and companion identity against follow-up evidence. A known host can have multiple signals. Cross-release matches require evidence. The [NASA Exoplanet Archive](https://exoplanetarchive.ipac.caltech.edu/docs/GaiaMission.html) provides confirmed planets and explains its Gaia integration. BH confidence level 1 includes new solid candidates as well as previously confirmed BHs. Level 3 covers several different failure mechanisms. Keep uncertain and mechanism-unspecified cases out of gold.

Ten examples exercise the protocol. They are insufficient for training or estimating discovery performance. All seed artifacts share a release and failure mechanism. For a scientific benchmark, add DR4 adjudicated artifacts and matched controls spanning the same processing paths, magnitudes, periods and input availability. Group all fits, releases, components and derived plots from a physical system into one split. Reserve independent follow-up for labels. A publication-held-out or later-follow-up evaluation helps expose shortcuts. Report performance by physical subtype, release and evidence availability.

## Reproduce the seed

The raw CSVs in data/ are small snapshots of gaiadr3.nss_two_body_orbit and gaiadr4.nss_two_body_orbit. DR4_angles.csv contains the DR4 orientation fields. Each query selects the columns in its CSV header and filters by the source IDs of its release in labels.json. For each label, build_seed.py selects one source and solution type. DR3 angular semimajor axes and projected orbits use the published Thiele–Innes constants. DR4 plots use the published Campbell angles in degrees. Rebuild with `python3 build_seed.py` if ImageMagick 7 is available. On non-macOS systems set PLOT_FONT to an installed TrueType font file. Running inference and evaluation uses the bundled PNGs.

This work uses data from the European Space Agency mission Gaia, processed by the Gaia Data Processing and Analysis Consortium (DPAC). Follow [ESA's release documentation and credit instructions](https://www.cosmos.esa.int/web/gaia/data-release-4) and cite the discovery, follow-up and validation papers when publishing derived work.
