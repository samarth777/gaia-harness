# GaiaVetter project notes

## Which benchmark to use

The prototype at the repository root investigates one orbital signal through staged observations, physics checks, a possible request for follow-up, an evidence-backed verdict and abstention. The original aim is a multimodal agent that can distinguish evidence for a planet or dark companion, a stellar binary impostor, an instrumental artifact, and cases that still need follow-up.

[gaia-harbor-2000](gaia-harbor-2000/README.md) contains the 2,000 source-specific diagnostic tasks evaluated in the Inkling experiments here. Each of eight families has 225 training sources and 25 held-out sources. The manifest records source IDs and archive URLs. Each task carries its offline measurements, prompt, oracle and verifier. The earlier [harbor_tasks](harbor_tasks/README.md) collection and its build pipeline have their own task names and scoring. Use the gaia-harbor-2000 paths to reproduce the results below.

## Results and artifacts

| Experiment | Result | Scope |
|---|---|---|
| [Podman oracle replay](gaia-podman-jobs/2026-12-06__12-26-49/result.json) | 1/1 | One containerized task. The [native validation](gaia-harbor-2000/validation.json) also exercised all 2,000 tasks. |
| [Five worked cases](gaia-inkling-eval/run-20261206-123721/results.json) | 4/5 full credit | Training-split examples, one model attempt each. |
| [Harder held-out cases](gaia-inkling-eval/hard-20261206-124259/results.json) | 11/16 full credit | Mass inference 4/4, RV scheduling 4/4, period search 3/4, transit influence 0/4. |
| [Staged prototype](runs/inkling-flagship-audit.json) | 0/6 valid final submissions | Three development systems presented twice with different available evidence. The adapter enabled vision and the model never requested the visuals tool. |

The selected hard cases used the numerical Gaia service and a scalar calculator. One transit case returned the correct scientific values and verdict under a different JSON field name. The verifier assigned zero. The prototype run exhibited distinct failures in choosing follow-up, recognizing unlocked observations and submitting admissible citations. Some reference prototype snapshots in runs/ were recorded with earlier repository revisions. The root adapter subsequently evolved on the harbor-tasks branch.

Open [the paper-style demo](gaia-harbor-demo.html) or [the 16 chat transcripts](gaia-inkling-chats.html) locally in a browser. The files are standalone. The demo illustrates worked procedures. The chat viewer shows actual Inkling calls, arguments, observations and submissions. The runner reads an OpenRouter key from the environment or a hidden interactive prompt.

## Implications for training

The [scope audit](gaia-inkling-eval/flagship-scope-audit.json) found that a per-family training-majority guess gets 169/200 held-out decision labels correct. It still needs numerical results and authentic citations to earn full task reward. The current split separates source IDs and shares 54 of 73 occupied level-3 holdout HEALPix cells with training. None of the 2,000 source IDs appears in the cached ESA black-hole candidate table. The tasks support training on individual checks and do not establish end-to-end vetting accuracy.

For a flagship evaluation, build source-level episodes with genuinely available images, time series and frozen quality tables. Blind source-identifying and disposition fields. Supply a common tool menu with SQL and Python, and reserve disjoint sky regions and physical systems. Score the scientific verdict or abstention, selection of decisive evidence, physical calculation, valid submission and efficient tool use separately. Calibrate format handling and baseline scientific performance before committing to multimodal SFT or verifiable RL. Halo training and post-training improvement remain untested.
