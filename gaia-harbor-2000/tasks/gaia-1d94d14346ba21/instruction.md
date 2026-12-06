# Gaia observing case gaia-1d94d14346ba21

Assess how sensitive the inferred photocentre orbit is to the Gaia solution choice. Report period_ratio (larger period divided by smaller) and fractional_axis_shift (absolute difference between axes divided by the standard Orbital axis). Choose sensitive if period_ratio exceeds 1.10 or fractional_axis_shift exceeds 0.20, otherwise stable_within_rule. Both fits use Gaia data.

Use the local Gaia harness. Start with `gaia inspect_case` to see the available actions, then run `gaia OPERATION` for the evidence you need. Each reply contains a result and an episode-specific evidence_id. Write /work/answer.json as an object with results (the requested named numeric fields), decision (one of the choices above), and evidence (a list of IDs from the operations supplying the measurements). Report at least five significant figures. Use integer indices where requested.

Partial credit is awarded for correct quantities supported by cited operations. Full credit requires the correct decision, numerical results and both diagnostic operations. The thresholds in this task define the exercise's screening decision.
