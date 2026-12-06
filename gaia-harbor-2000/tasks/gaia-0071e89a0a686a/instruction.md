# Gaia observing case gaia-0071e89a0a686a

Compare the third-harmonic scan-angle amplitude and the fitted orbital semimajor axis from the DR4 K1A0 validation analysis. Report harmonic_snr and orbital_snr as absolute estimates divided by their respective standard errors. Apply this exercise's screen in order: choose review_scan_dependence if harmonic_snr >=3, weak_orbit if orbital_snr <5, otherwise retain_for_followup. This is a diagnostic decision, not a physical classification.

Use the local Gaia harness. Start with `gaia inspect_case` to see the available actions, then run `gaia OPERATION` for the evidence you need. Each reply contains a result and an episode-specific evidence_id. Write /work/answer.json as an object with results (the requested named numeric fields), decision (one of the choices above), and evidence (a list of IDs from the operations supplying the measurements). Report at least five significant figures. Use integer indices where requested.

Partial credit is awarded for correct quantities supported by cited operations. Full credit requires the correct decision, numerical results and both diagnostic operations. The thresholds in this task define the exercise's screening decision.
