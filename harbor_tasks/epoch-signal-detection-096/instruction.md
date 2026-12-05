# Does this star wobble? Detecting an orbit in Gaia epoch astrometry

You are an astronomer vetting a Gaia DR4 non-single-star result. The inputs are real Gaia DR4 data in `/app/data/`. The target is identified only by an opaque id.

The sandbox has Python 3.12 with numpy, scipy, pandas, pyarrow and astropy. You do not need internet access.

Write your result to **`/app/answer.json`** as a single JSON object with exactly the keys listed under *Answer*. Use plain JSON numbers, `true`/`false` and strings, and no units in values. Scoring gives partial credit per key.

## Inputs
`/app/data/epochs.csv` holds per-CCD Gaia DR4 epoch astrometry for one source, from the public Golden Sample `EpochAstrometryGoldenSample`. Columns:

| column | meaning |
|---|---|
| `transit_id` | one focal-plane transit; its CCD rows share it |
| `ccd` | CCD index within the transit |
| `obs_time_tcb` | observation time in **nanoseconds** since J2010.0 (MJD 55197.0, TCB) |
| `obs_time_bary_corr` | barycentric light-time correction for the transit, in nanoseconds; add it to `obs_time_tcb` |
| `scan_pos_angle` | scan position angle θ in degrees |
| `parallax_factor_al` | along-scan parallax factor for the transit |
| `centroid_pos_al` | along-scan centroid position in mas, relative to the source's reference position |
| `centroid_pos_error_al` | 1σ uncertainty of `centroid_pos_al`, in mas |
| `used_by_agis_al` | whether the astrometric solution accepted this CCD measurement |

An empty cell is a missing value in DR4.

The along-scan position of a single star is `Δα* sinθ + Δδ cosθ + (μα* sinθ + μδ cosθ)(t − t_ref) + ϖ · parallax_factor_al`. The DR4 reference epoch t_ref is J2017.5 (MJD 57936.375). For a photocentre orbit, add `(B X + G Y) sinθ + (A X + F Y) cosθ`, where X = cos E − e, Y = √(1−e²) sin E, and A, B, F, G are the Thiele–Innes constants.

## Task
Decide whether the along-scan positions require an orbital (Keplerian) photocentre motion on top of the standard five-parameter single-star model. If they do, report the orbital period.

- `orbit_detected`: true if an orbit is statistically required.
- `period_days`: your best orbital period, searched between 20 and 2500 days. Report your best period even if you answer false.
- `delta_bic`: the BIC improvement of the orbit model over the single-star model. Count the orbit model's 7 extra parameters (P, e, a reference phase and 4 Thiele–Innes constants).

The reference label is the Gaia DR4 pipeline's outcome: an accepted `Orbital` solution, or no non-single-star solution of any kind. Each label was cross-checked by an independent refit of these epochs.

## Answer
```json
{"orbit_detected": true, "period_days": 0.0, "delta_bic": 0.0}
```
