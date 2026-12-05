# Eclipse ephemeris and orbital eccentricity from eclipse timing

You are an astronomer vetting a Gaia DR4 non-single-star result. The inputs are real Gaia DR4 data in `/app/data/`. The target is identified only by an opaque id.

The sandbox has Python 3.12 with numpy, scipy, pandas, pyarrow and astropy. You do not need internet access.

Write your result to **`/app/answer.json`** as a single JSON object with exactly the keys listed under *Answer*. Use plain JSON numbers, `true`/`false` and strings, and no units in values. Scoring gives partial credit per key.

## Inputs
- `/app/data/nss_solution.json`. An `EclipsingBinary` solution. `nss_solution.json` is the catalogue row from `gaiadr4.nss_two_body_orbit`, with identifiers and sky position removed. Angles are in degrees, `period` and times are in days, `semi_major_axis` is the angular semi-major axis of the photocentre orbit in mas, `parallax` is in mas, and `semi_amplitude_primary` is in km/s. Every `*_error` column is a 1σ uncertainty.
- `/app/data/task.json`. Its `window_start` is the start of an observing window, in days on the **same time axis** as `eclipse_time_primary`.

## Task
1. List the next three primary mid-eclipse times strictly after `window_start`, as `next_primary_eclipses`. Use the catalogue period and `eclipse_time_primary`, on the same time axis.
2. Compute the orbital phase of the secondary eclipse relative to the primary, `secondary_phase`, in [0, 1).
3. Estimate `ecosw_approx = (π/2)(secondary_phase − 0.5)`.
4. Set `eccentric` to true if the secondary eclipse is displaced from phase 0.5 by more than 0.01.
5. Report the primary eclipse duration in hours, `primary_duration_hours`.

## Answer
```json
{"next_primary_eclipses": [0.0, 0.0, 0.0], "secondary_phase": 0.5, "ecosw_approx": 0.0, "eccentric": false, "primary_duration_hours": 0.0}
```
