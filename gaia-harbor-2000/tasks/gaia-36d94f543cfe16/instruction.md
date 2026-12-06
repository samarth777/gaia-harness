# Gaia observing case gaia-36d94f543cfe16

Fit five-parameter astrometry, then examine the leave-one-transit-out fits. Identify the transit producing the largest absolute shift in parallax, taking the earlier index in a tie. Report its 1-based transit index, signed_shift_mas (deleted-fit parallax minus full-fit parallax), and residual_sigma (signed full-fit observed minus modeled along-scan residual divided by formal error). Choose review_transit if the absolute parallax shift reaches 0.05 mas, otherwise stable_within_rule. A flagged transit calls for inspection.

Use the local Gaia harness. Start with `gaia inspect_case` to see the available actions, then run `gaia OPERATION` for the evidence you need. Each reply contains a result and an episode-specific evidence_id. Write /work/answer.json as an object with results (the requested named numeric fields), decision (one of the choices above), and evidence (a list of IDs from the operations supplying the measurements). Report at least five significant figures. Use integer indices where requested.

Partial credit is awarded for correct quantities supported by cited operations. Full credit requires the correct decision, numerical results and both diagnostic operations. The thresholds in this task define the exercise's screening decision.
