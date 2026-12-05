# Photocentre orbit scale and astrometric mass function

You are an astronomer vetting a Gaia DR4 non-single-star result. The inputs are real Gaia DR4 data in `/app/data/`. The target is identified only by an opaque id.

The sandbox has Python 3.12 with numpy, scipy, pandas, pyarrow and astropy. You do not need internet access.

Write your result to **`/app/answer.json`** as a single JSON object with exactly the keys listed under *Answer*. Use plain JSON numbers, `true`/`false` and strings, and no units in values. Scoring gives partial credit per key.

## Inputs
- `/app/data/nss_solution.json`. `nss_solution.json` is the catalogue row from `gaiadr4.nss_two_body_orbit`, with identifiers and sky position removed. Angles are in degrees, `period` and times are in days, `semi_major_axis` is the angular semi-major axis of the photocentre orbit in mas, `parallax` is in mas, and `semi_amplitude_primary` is in km/s. Every `*_error` column is a 1σ uncertainty.

## Task
Convert the astrometric orbit to physical units and judge whether the distance is good enough to interpret it.

1. Compute the photocentre semi-major axis in au, `a0_au`. Use the inverse parallax as the distance.
2. Compute the astrometric (photocentre) mass function `astrometric_mass_function_msun = a0_au³ / P_yr²`, in M☉.
3. Propagate the 1σ uncertainties of `semi_major_axis`, `parallax` and `period` linearly to get the *fractional* uncertainty of that mass function, `astrometric_mass_function_rel_err`. Treat them as uncorrelated.
4. Report `parallax_over_error`. Set `distance_reliable` to true only if `parallax_over_error ≥ 10`, where the inverse-parallax distance bias is small.

Use these constants: G·M☉ = 1.32712440018e11 km³ s⁻², 1 au = 149597870.7 km, 1 day = 86400 s, 1 yr = 365.25 d, M_Jup = M☉/1047.5654. Classify a companion mass as `planet` below 13 M_Jup, `brown_dwarf` from 13 to below 80 M_Jup, and `star` at 80 M_Jup and above.

## Answer
```json
{"a0_au": 0.0, "astrometric_mass_function_msun": 0.0, "astrometric_mass_function_rel_err": 0.0, "parallax_over_error": 0.0, "distance_reliable": true}
```
