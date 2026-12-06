# Gaia companion follow-up tasks for Harbor

This release contains 2,000 tasks on 2,000 distinct Gaia DR4 source IDs. Each task supplies a scientific question, a local measurement service, an oracle and a scalar reward. The model decides which measurements to request, computes the requested quantities and submits an evidence-backed decision. The catalog and transit data travel with the tasks. Running episodes requires no ESA account or archive requests.

## Run one case

Use Harbor 0.28.0 with Podman and podman-compose. On this Mac, start the dedicated Podman VM with `podman machine start gaia-harbor` if it is stopped. On a new Mac, install the two packages and run `podman machine init --now` once. From the extracted gaia-harbor-2000 directory, run the reference agent with:

```sh
harbor run -e podman -p tasks/gaia-4ee98d01c68296 -a oracle
```

For a model rollout, replace the oracle with your Harbor agent and model. The agent must support terminal execution and must have access to its model provider. The task container is configured for offline measurements. An agent that requires outbound model API access inside that same container needs a host-side adapter or a suitable provider proxy. Both split configs select Podman. Run them from this directory:

```sh
harbor run -c train.json -a YOUR_AGENT -m YOUR_MODEL
harbor run -c holdout.json -a YOUR_AGENT -m YOUR_MODEL
```

Supply the instruction and task environment to the actor. Keep the host-side tests, solution, manifest and oracle trajectory on the trainer side. Collect the actor's public tool calls, observations, final answer and Harbor reward for each rollout. Harbor executes and scores episodes. The policy optimizer is supplied by your RL training stack.

## Cases and splits

Each family has 225 training and 25 held-out sources. Six families use catalog or validation measurements. Two families use real transit-binned epoch astrometry.

| Family | Scientific work |
|---|---|
| Double-lined binaries | Derive a mass ratio and projected masses from spectroscopy. |
| Dark companion | Infer a conditional secondary mass given a faint secondary and the supplied host mass. |
| Orbit agreement | Compare spectroscopy and astrometry with their formal period errors. |
| Alternative fits | Quantify changes in period and photocentre axis between solutions. |
| RV scheduling | Select two hypothetical observing slots using a fitted eccentric orbit. |
| Scan angle | Compare harmonic and orbital signal-to-noise using the K1A0 validation table. |
| Period search | Select a circular period on earlier transits and test predictive fit on later ones. |
| Transit influence | Refit after omitting each transit and identify the largest parallax shift. |

## Reward and evidence

The actor starts with `gaia inspect_case`, invokes diagnostic commands and writes `/work/answer.json`. Each observation carries an episode-specific ID. Numerical correctness contributes up to 0.75, scaled by coverage of the required diagnostic evidence. The correct decision with full evidence contributes 0.25. Invented or missing evidence earns zero. Thresholds and idealized assumptions appear in each prompt. The verifier writes the scalar to `/logs/verifier/reward.txt`.

The label describes the reproducible result of the stated procedure. A mass estimate below a threshold, a suspicious period or a scan-angle signature still requires scientific interpretation. This release supplies no independently confirmed classification for every source. Some decisions are rare. Evaluate per family and per decision, alongside aggregate reward. The holdout separates Gaia source IDs and reuses the same task templates.

## Provenance and validation

Each line of manifest.jsonl gives the source ID, release, family, split and original ESA file URLs. Inputs come from ESA's non-single-star orbit tables, performance-verification tables and golden-sample epoch astrometry. Only a subset of tasks directly exercises the performance-verification measurements. The transit pipeline retains finite, accepted along-scan measurements with positive errors, bins them by transit with inverse-variance weighting and requires at least 40 transits per selected source. The exercises use formal uncertainties. Scheduling slots and decision rules are task specifications. See the [ESA Gaia DR4 page](https://www.cosmos.esa.int/web/gaia/data-release-4) and [Gaia bulk archive](https://cdn.gea.esac.esa.int/?prefix=Gaia/gdr4/).

The implementation directory contains the science engine, service, reference analysis, scorer, generator and input-collection scripts. Prebuilt tasks are ready to use. For a fresh build, run fetch_catalog.py and fetch_epochs.py before build.py in a separate copy of the directory, with requests, PyArrow, NumPy, SciPy and Astropy installed. The cache defaults to /tmp/gaia-rl-cache and can be set with GAIA_BUILD_CACHE. Future archive updates may affect a fresh selection.

Harbor 0.28.0 parsed all 2,000 task definitions. Native Unix-socket checks exercised every bundled case and its reward function, including forged evidence and wrong answers. An additional native subprocess check exercised the command-line path for one task per family. The orbit-agreement oracle replay also ran end to end on macOS with Podman 6.1.3 and podman-compose 1.6.0. The Harbor verifier awarded 1.0. Model-provider integration remains untested. validation.json gives exact counts. example/events.jsonl and example/answer.json contain one worked agent episode.
