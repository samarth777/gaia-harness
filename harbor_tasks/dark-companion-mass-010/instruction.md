# What could be orbiting this star? Dark-companion mass from an astrometric orbit

You are an astronomer vetting a Gaia DR4 non-single-star result. The inputs are real Gaia DR4 data in `/app/data/`. The target is identified only by an opaque id.

The sandbox has Python 3.12 with numpy, scipy, pandas, pyarrow and astropy. You do not need internet access.

Write your result to **`/app/answer.json`** as a single JSON object with exactly the keys listed under *Answer*. Use plain JSON numbers, `true`/`false` and strings, and no units in values. Scoring gives partial credit per key.

## Inputs
- `/app/data/nss_solution.json`. An astrometric (`Orbital`) solution. `nss_solution.json` is the catalogue row from `gaiadr4.nss_two_body_orbit`, with identifiers and sky position removed. Angles are in degrees, `period` and times are in days, `semi_major_axis` is the angular semi-major axis of the photocentre orbit in mas, `parallax` is in mas, and `semi_amplitude_primary` is in km/s. Every `*_error` column is a 1σ uncertainty.
- `/app/data/primary_mass.json`. `primary_mass.json` gives the primary mass `m1` (M☉) and its 16th/84th percentile bounds from `gaiadr4.nss_masses`. Use the `m1` value.

## Task
Assume the companion contributes no light, so the photocentre orbit equals the primary's orbit about the barycentre.

1. Compute `a0_au` from the angular semi-major axis and the parallax.
2. Solve Kepler's third law for the companion mass `m2_dark_msun`. Use `m2³ / (m1 + m2)² = a0_au³ / P_yr²`.
3. Report the same mass in Jupiter masses, `m2_dark_mjup`.
4. Classify it as `companion_class` (`planet`, `brown_dwarf` or `star`).

Use these constants: G·M☉ = 1.32712440018e11 km³ s⁻², 1 au = 149597870.7 km, 1 day = 86400 s, 1 yr = 365.25 d, M_Jup = M☉/1047.5654. Classify a companion mass as `planet` below 13 M_Jup, `brown_dwarf` from 13 to below 80 M_Jup, and `star` at 80 M_Jup and above.

## Answer
```json
{"a0_au": 0.0, "m2_dark_msun": 0.0, "m2_dark_mjup": 0.0, "companion_class": "planet"}
```
