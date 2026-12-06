# Gaia observing case gaia-005e37abb93a37

Assume negligible light from the secondary. Use the measured photocentre mass function f and host mass M1 to solve f=M2^3/(M1+M2)^2 for the positive M2. Report mass_function_msun and conditional_mass_mjup using 1047.35 Jupiter masses per solar mass. Choose low_mass_followup below 13 Jupiter masses, otherwise higher_mass_followup. This threshold selects a follow-up queue; companion identity remains conditional.

Use the local Gaia harness. Start with `gaia inspect_case` to see the available actions, then run `gaia OPERATION` for the evidence you need. Each reply contains a result and an episode-specific evidence_id. Write /work/answer.json as an object with results (the requested named numeric fields), decision (one of the choices above), and evidence (a list of IDs from the operations supplying the measurements). Report at least five significant figures. Use integer indices where requested.

Partial credit is awarded for correct quantities supported by cited operations. Full credit requires the correct decision, numerical results and both diagnostic operations. The thresholds in this task define the exercise's screening decision.
