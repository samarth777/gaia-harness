"""The three tools exposed to the agent, and the episode state that records them.

``run_sql``     read-only DuckDB over the label-blinded v2 mirror (gaia_workbench/mirror.duckdb)
``run_python``  Python with numpy/scipy/astropy/pandas + gaia_local in a sandboxed subprocess (pysandbox.py)
``submit_verdict``  ends the episode; scored by reward.py
"""
from dataclasses import dataclass, field
from pathlib import Path
import json
import subprocess
import sys
import threading

import duckdb

from . import pysandbox
import sqlglot
from sqlglot import exp

HERE = Path(__file__).resolve().parent
SNAPSHOT = HERE / "snapshot"  # v1 mirror (kept for reference)
DB_PATH = HERE.parent / "gaia_workbench" / "mirror.duckdb"
VERDICTS = ["DORMANT_BH", "EXOPLANET_CANDIDATE", "STELLAR_BINARY_IMPOSTOR", "SPURIOUS_ARTIFACT", "ABSTAIN"]
SQL_ROWS = 50
SQL_TIMEOUT = 2.0
PY_TIMEOUT = 20.0
MAX_STATEMENTS = 4
MAX_CALLS = 14  # hard stop; reward.py penalises anything above 8

TOOL_SCHEMAS = [
    {"type": "function", "function": {
        "name": "run_sql",
        "description": (
            "Run read-only SELECT statements (up to 4, separated by ';'; DuckDB SQL, not ADQL: use LIMIT, not TOP) against a frozen "
            "Gaia DR4 mirror. Tables: gaia_source, orbital_solutions, epoch_astrometry, epoch_photometry, "
            "nearby_sources, all keyed by source_id. At most 50 rows are returned; load full epoch series in "
            "run_python with gaia_local instead."),
        "parameters": {"type": "object", "properties": {"query": {"type": "string"}},
                       "required": ["query"]}}},
    {"type": "function", "function": {
        "name": "run_python",
        "description": (
            "Run Python 3 in a sandbox and return what it prints. numpy, scipy, astropy (e.g. "
            "astropy.timeseries.LombScargle), pandas and gaia_local (offline query client for the mirror: "
            "query, epoch_astrometry, epoch_photometry, nearby, source, orbit) are importable. No file, network "
            "or system access. 20 second limit; state does not persist between calls."),
        "parameters": {"type": "object", "properties": {"code": {"type": "string"}},
                       "required": ["code"]}}},
    {"type": "function", "function": {
        "name": "submit_verdict",
        "description": "Submit the final classification (ABSTAIN if the available data cannot decide). Ends the episode.",
        "parameters": {"type": "object", "properties": {
            "verdict": {"type": "string", "enum": VERDICTS},
            "mass_function_msun": {
                "type": ["number", "null"],
                "description": "Astrometric mass function (semi_major_axis/parallax)^3 / (period/365.25)^2 "
                               "in solar masses from orbital_solutions, or null when the orbit is not astrophysical."},
            "companion_mass_msun": {"type": ["number", "null"],
                                    "description": "Companion mass lower limit, or null if no dark companion is claimed."},
            "rationale": {"type": "string",
                          "description": "Evidence for the verdict: which tests you ran on which data, and what they showed."}},
            "required": ["verdict", "mass_function_msun", "rationale"]}}},
]

SCHEMA_DOC = """Frozen, blinded Gaia DR4 mirror (DuckDB SQL; source_id values are anonymised; no sky coordinates):
- gaia_source(source_id, parallax [mas], parallax_error, pmra, pmdec [mas/yr], phot_g_mean_mag, bp_rp, ruwe,
  astrometric_excess_noise [mas], teff [K], logg, mh, distance_gspphot [pc])
- orbital_solutions(source_id, period [d], period_error, eccentricity, eccentricity_error, semi_major_axis [mas,
  photocentre a0], semi_major_axis_error, inclination [deg], inclination_error, arg_periastron [deg],
  pos_ascending_node [deg], t_periastron [d], parallax [mas, orbital fit], parallax_error, gof, significance)
  -- the published DR4 orbital solution, exactly one row per source
- epoch_astrometry(source_id, transit, t_mjd_tcb, scan_angle_deg, al_mas, al_err_mas, parallax_factor_al, n_ccd)
  -- per-transit along-scan (AL) positions. Model: al = da*sin(psi) + dd*cos(psi) + tau*(mu_a*sin(psi) + mu_d*cos(psi))
     + parallax*parallax_factor_al + orbit_al(t), tau = (t_mjd_tcb - 57936.375)/365.25 yr, psi = scan angle.
     orbit_al = X*(B sin psi + A cos psi) + Y*(G sin psi + F cos psi) (Thiele-Innes A,B,F,G; X = cos E - e, Y = sqrt(1-e^2) sin E)
- epoch_photometry(source_id, band ['G','BP','RP'], t_day [BJD - 2455197.5], mag, flux_over_error)
- nearby_sources(source_id, sep_arcsec, delta_g [neighbour G - target G], bp_rp) -- Gaia sources within 5 arcsec

Astrometric mass function used for scoring: f(M) = (semi_major_axis / orbital_solutions.parallax)^3 / (period/365.25)^2 [M_sun].
Mass-function relation: f(M) = M2^3 / (M1 + M2)^2 for a dark companion (photocentre = primary)."""


def connect():
    # External access off + locked config: no read_parquet('labels.parquet'), no ATTACH, no SET.
    return duckdb.connect(str(DB_PATH), read_only=True,
                          config={"enable_external_access": False, "lock_configuration": True})


def tables_in(query):
    """Base tables a query reads (CTE names excluded); used by the hygiene check."""
    try:
        trees = [t for t in sqlglot.parse(query, read="duckdb") if t is not None]
    except sqlglot.errors.ParseError:
        return set()
    out = set()
    for tree in trees:
        ctes = {c.alias_or_name.lower() for c in tree.find_all(exp.CTE)}
        out |= {t.name.lower() for t in tree.find_all(exp.Table)} - ctes
    return out


def normalise(query):
    try:
        return sqlglot.parse_one(query, read="duckdb").sql(dialect="duckdb", normalize=True, pretty=False)
    except sqlglot.errors.ParseError:
        return " ".join(query.lower().split())


@dataclass
class Episode:
    case: dict
    calls: list = field(default_factory=list)  # {"tool", "args", "ok", "output"}
    submission: dict | None = None
    _db: object = None

    @property
    def done(self):
        return self.submission is not None or len(self.calls) >= MAX_CALLS

    def call(self, name, args):
        if self.done:
            return "Episode is over."
        if isinstance(args, str):
            try:
                args = json.loads(args or "{}")
            except json.JSONDecodeError as e:
                out, ok = f"Arguments are not valid JSON: {e}", False
                self.calls.append({"tool": name, "args": args, "ok": ok, "output": out})
                return out
        handler = {"run_sql": self._sql, "run_python": self._python,
                   "submit_verdict": self._submit}.get(name)
        if handler is None:
            ok, out = False, f"Unknown tool {name!r}. Use run_sql, run_python or submit_verdict."
        else:
            try:
                ok, out = handler(**args)
            except TypeError as e:
                ok, out = False, f"Bad arguments for {name}: {e}"
        self.calls.append({"tool": name, "args": args, "ok": ok, "output": out})
        if len(self.calls) >= MAX_CALLS and self.submission is None:
            out += f"\n[Tool budget of {MAX_CALLS} calls exhausted; episode ended without a verdict.]"
        return out

    def _sql(self, query):
        try:
            statements = [st for st in sqlglot.parse(query, read="duckdb") if st is not None]
        except sqlglot.errors.ParseError as e:
            return False, f"SQL parse error: {str(e)[:300]}"
        if not statements or len(statements) > MAX_STATEMENTS or not all(
                isinstance(st, (exp.Select, exp.Union, exp.Subquery)) for st in statements):
            return False, f"Only SELECT statements are allowed (at most {MAX_STATEMENTS}, separated by ';')."
        if self._db is None:
            self._db = connect()
        outs = []
        for st in statements:
            ok, text = self._one_select(st.sql(dialect="duckdb"))
            if not ok:
                return False, text if len(statements) == 1 else f"statement {len(outs) + 1}: {text}"
            outs.append(text)
        return True, outs[0] if len(outs) == 1 else "\n".join(f"-- result {i + 1}\n{t}" for i, t in enumerate(outs))

    def _one_select(self, query):
        timer = threading.Timer(SQL_TIMEOUT, self._db.interrupt)
        timer.start()
        try:
            rel = self._db.execute(query)
            cols = [d[0] for d in rel.description]
            rows = rel.fetchmany(SQL_ROWS + 1)
        except duckdb.Error as e:
            return False, f"{type(e).__name__}: {str(e).splitlines()[0][:300]}"
        finally:
            timer.cancel()
        more = len(rows) > SQL_ROWS
        body = [dict(zip(cols, (v if not isinstance(v, float) else float(f"{v:.8g}") for v in r)))
                for r in rows[:SQL_ROWS]]
        text = json.dumps(body, default=str)
        if not body:
            text = "[] (no rows)"
        if more:
            text += f"\n[truncated to {SQL_ROWS} rows]"
        return True, text

    def _python(self, code):
        return pysandbox.run(code, timeout=PY_TIMEOUT)

    def _submit(self, verdict, rationale="", mass_function_msun=None, companion_mass_msun=None):
        if verdict not in VERDICTS:
            return False, f"verdict must be one of {VERDICTS}"
        for v in (mass_function_msun, companion_mass_msun):
            if v is not None and not isinstance(v, (int, float)):
                return False, "Masses must be numbers or null"
        self.submission = {"verdict": verdict, "mass_function_msun": mass_function_msun,
                           "companion_mass_msun": companion_mass_msun, "rationale": rationale}
        return True, "Verdict recorded."
