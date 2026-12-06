# Gaia observing case gaia-0014b510ddda65

Plan two RV visits among the offered observing slots. The slot times are a planning scenario relative to periastron. Maximize the absolute predicted velocity difference and report the two 1-based indices in increasing order as first_visit and second_visit, plus swing_kms. Use the actual eccentric orbit. In the dark-secondary approximation K = 2 pi (axis_mas/parallax_mas) (149597870.7/86400) sin(i) / (period_days sqrt(1-e^2)). The node ambiguity leaves the absolute swing invariant. Choose resolvable for a swing >=0.15 km/s, otherwise higher_precision_needed.

Use the local Gaia harness. Start with `gaia inspect_case` to see the available actions, then run `gaia OPERATION` for the evidence you need. Each reply contains a result and an episode-specific evidence_id. Write /work/answer.json as an object with results (the requested named numeric fields), decision (one of the choices above), and evidence (a list of IDs from the operations supplying the measurements). Report at least five significant figures. Use integer indices where requested.

Partial credit is awarded for correct quantities supported by cited operations. Full credit requires the correct decision, numerical results and both diagnostic operations. The thresholds in this task define the exercise's screening decision.
