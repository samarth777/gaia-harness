# Spectroscopic binary: mass function and minimum companion mass

You are an astronomer vetting a Gaia DR4 non-single-star result. The inputs are real Gaia DR4 data in `/app/data/`. The target is identified only by an opaque id.

The sandbox has Python 3.12 with numpy, scipy, pandas, pyarrow and astropy. You do not need internet access.

Write your result to **`/app/answer.json`** as a single JSON object with exactly the keys listed under *Answer*. Use plain JSON numbers, `true`/`false` and strings, and no units in values. Scoring gives partial credit per key.

## Inputs
- `/app/data/nss_solution.json`. A single-lined spectroscopic (SB1) orbit. `nss_solution.json` is the catalogue row from `gaiadr4.nss_two_body_orbit`, with identifiers and sky position removed. Angles are in degrees, `period` and times are in days, `semi_major_axis` is the angular semi-major axis of the photocentre orbit in mas, `parallax` is in mas, and `semi_amplitude_primary` is in km/s. Every `*_error` column is a 1σ uncertainty. The catalogue's own `mass_function` column has been removed.
- `/app/data/primary_mass.json`. `primary_mass.json` gives the primary mass `m1` (M☉) and its 16th/84th percentile bounds from `gaiadr4.nss_masses`. Use the `m1` value.

## Task
1. Compute the spectroscopic mass function `mass_function_msun = (1−e²)^{3/2} K³ P / (2πG)` in M☉.
2. Compute the projected semi-major axis of the primary's orbit, `a1_sini_au`.
3. Assume an edge-on orbit (sin i = 1) and the given `m1`. Solve for the *minimum* companion mass, `m2_min_msun`.
4. Classify that minimum mass as `m2_min_class` (`planet`, `brown_dwarf` or `star`).

Use these constants: G·M☉ = 1.32712440018e11 km³ s⁻², 1 au = 149597870.7 km, 1 day = 86400 s, 1 yr = 365.25 d, M_Jup = M☉/1047.5654. Classify a companion mass as `planet` below 13 M_Jup, `brown_dwarf` from 13 to below 80 M_Jup, and `star` at 80 M_Jup and above.

## Answer
```json
{"mass_function_msun": 0.0, "a1_sini_au": 0.0, "m2_min_msun": 0.0, "m2_min_class": "star"}
```
