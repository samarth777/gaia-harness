# Gaia observing case gaia-00947bd1c7c10b

Compare the catalog astrometric and single-lined spectroscopic periods for this source. Report period_gap_days (absolute difference) and period_gap_sigma (difference divided by the quadrature sum of formal period errors). Choose period_consistent at or below 3 formal sigma, otherwise investigate_period. Treat this as a screening statistic; correlation between the estimates is unknown.

Use the local Gaia harness. Start with `gaia inspect_case` to see the available actions, then run `gaia OPERATION` for the evidence you need. Each reply contains a result and an episode-specific evidence_id. Write /work/answer.json as an object with results (the requested named numeric fields), decision (one of the choices above), and evidence (a list of IDs from the operations supplying the measurements). Report at least five significant figures. Use integer indices where requested.

Partial credit is awarded for correct quantities supported by cited operations. Full credit requires the correct decision, numerical results and both diagnostic operations. The thresholds in this task define the exercise's screening decision.
