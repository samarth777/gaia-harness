# Is the companion luminous? Comparing the photocentre and spectroscopic orbits

You are an astronomer vetting a Gaia DR4 non-single-star result. The inputs are real Gaia DR4 data in `/app/data/`. The target is identified only by an opaque id.

The sandbox has Python 3.12 with numpy, scipy, pandas, pyarrow and astropy. You do not need internet access.

Write your result to **`/app/answer.json`** as a single JSON object with exactly the keys listed under *Answer*. Use plain JSON numbers, `true`/`false` and strings, and no units in values. Scoring gives partial credit per key.

## Inputs
- `/app/data/nss_solution.json`. A combined astrometric and single-lined spectroscopic (`AstroSpectroSB1`) solution. `nss_solution.json` is the catalogue row from `gaiadr4.nss_two_body_orbit`, with identifiers and sky position removed. Angles are in degrees, `period` and times are in days, `semi_major_axis` is the angular semi-major axis of the photocentre orbit in mas, `parallax` is in mas, and `semi_amplitude_primary` is in km/s. Every `*_error` column is a 1σ uncertainty.

## Task
When a companion is dark, the photocentre orbit equals the primary's orbit. Light from a luminous companion pulls the photocentre towards the barycentre and shrinks its orbit. Test which case the data support.

1. Compute the photocentre semi-major axis `a0_au = semi_major_axis / parallax`.
2. Compute the primary's true semi-major axis from the RV orbit, `a1_au = K P √(1−e²) / (2π sin i)`.
3. Report `ratio = a0_au / a1_au` and its 1σ uncertainty `ratio_err`. Propagate the uncertainties of `semi_major_axis`, `parallax`, `semi_amplitude_primary`, `period`, `eccentricity` and `inclination` linearly. Treat them as uncorrelated, and use radians for the inclination term.
4. Set `verdict` to one of:
   - `luminous_companion`: the ratio is below 1 by more than 3σ.
   - `inconsistent`: the ratio is above 1 by more than 3σ, which no physical companion can produce.
   - `consistent_with_dark`: anything else.

Use these constants: G·M☉ = 1.32712440018e11 km³ s⁻², 1 au = 149597870.7 km, 1 day = 86400 s, 1 yr = 365.25 d, M_Jup = M☉/1047.5654. Classify a companion mass as `planet` below 13 M_Jup, `brown_dwarf` from 13 to below 80 M_Jup, and `star` at 80 M_Jup and above.

## Answer
```json
{"a0_au": 0.0, "a1_au": 0.0, "ratio": 0.0, "ratio_err": 0.0, "verdict": "consistent_with_dark"}
```
