# Planning radial-velocity follow-up of an astrometric orbit

You are an astronomer vetting a Gaia DR4 non-single-star result. The inputs are real Gaia DR4 data in `/app/data/`. The target is identified only by an opaque id.

The sandbox has Python 3.12 with numpy, scipy, pandas, pyarrow and astropy. You do not need internet access.

Write your result to **`/app/answer.json`** as a single JSON object with exactly the keys listed under *Answer*. Use plain JSON numbers, `true`/`false` and strings, and no units in values. Scoring gives partial credit per key.

## Inputs
- `/app/data/nss_solution.json`. An astrometric (`Orbital`) solution with no radial velocities. `nss_solution.json` is the catalogue row from `gaiadr4.nss_two_body_orbit`, with identifiers and sky position removed. Angles are in degrees, `period` and times are in days, `semi_major_axis` is the angular semi-major axis of the photocentre orbit in mas, `parallax` is in mas, and `semi_amplitude_primary` is in km/s. Every `*_error` column is a 1σ uncertainty.
- `/app/data/primary_mass.json`. `primary_mass.json` gives the primary mass `m1` (M☉) and its 16th/84th percentile bounds from `gaiadr4.nss_masses`. Use the `m1` value.

## Task
You need to confirm the orbit spectroscopically. Assume a dark companion, so the photocentre orbit is the primary's orbit.

1. Solve for the dark-companion mass `m2_dark_msun` with `m2³/(m1+m2)² = a0_au³/P_yr²`, where `a0_au = semi_major_axis / parallax`.
2. Predict the primary's radial-velocity semi-amplitude in m/s, `k1_predicted_ms = 2π a0 sin i / (P √(1−e²))`. Use the catalogue inclination.
3. Choose the **cheapest** spectrograph whose single-epoch precision σ satisfies K1 ≥ 5σ. If none does, answer `none`.

| instrument | precision σ (m/s) | relative cost |
|---|---|---|
| LAMOST-MRS | 1000 | 1 |
| APOGEE | 100 | 2 |
| CHIRON | 15 | 3 |
| HARPS | 2 | 5 |

Use these constants: G·M☉ = 1.32712440018e11 km³ s⁻², 1 au = 149597870.7 km, 1 day = 86400 s, 1 yr = 365.25 d, M_Jup = M☉/1047.5654. Classify a companion mass as `planet` below 13 M_Jup, `brown_dwarf` from 13 to below 80 M_Jup, and `star` at 80 M_Jup and above.

## Answer
```json
{"m2_dark_msun": 0.0, "k1_predicted_ms": 0.0, "instrument": "HARPS"}
```
