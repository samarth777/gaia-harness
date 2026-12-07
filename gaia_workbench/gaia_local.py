"""gaia_local - offline, astroquery-like access to the frozen, blinded Gaia DR4 mirror.

    import gaia_local as gl
    gl.tables()                              # table -> column list
    t = gl.query("SELECT * FROM orbital_solutions WHERE source_id = 123")   # astropy Table
    ea = gl.epoch_astrometry(123)            # per-transit along-scan (AL) astrometry, astropy Table
    ep = gl.epoch_photometry(123, band="G")  # G/BP/RP epoch photometry, astropy Table
    nb = gl.nearby(123)                      # Gaia sources within 5 arcsec
    gl.source(123), gl.orbit(123)            # one-row dicts

Epoch astrometry model (per transit, AL = along-scan, psi = scan_angle_deg):
    al_mas ~ da*sin(psi) + dd*cos(psi) + (t - 2017.5)*(mu_a*sin(psi) + mu_d*cos(psi))
             + parallax*parallax_factor_al + orbit_al(t) + noise(al_err_mas)
    t in Julian years; t_mjd_tcb -> years: 2017.5 + (t_mjd_tcb - 57936.375)/365.25.
    The photocentre orbit projects on the scan direction as
    orbit_al = X(t)*(B*sin psi + A*cos psi) + Y(t)*(G*sin psi + F*cos psi)
    with Thiele-Innes A,B,F,G and elliptical rectangular coordinates X = cos E - e, Y = sqrt(1-e^2) sin E.
"""
from pathlib import Path

import duckdb
from astropy.table import Table

_DB = Path(__file__).resolve().parent / "mirror.duckdb"
_con = None


def _c():
    global _con
    if _con is None:
        _con = duckdb.connect(str(_DB), read_only=True, config={"enable_external_access": False})
    return _con


def query(sql, params=None):
    """Run a read-only SELECT and return an astropy Table."""
    if not sql.lstrip().lower().startswith(("select", "with")):
        raise ValueError("Only SELECT/WITH queries are allowed")
    df = _c().execute(sql, params or []).df()
    return Table.from_pandas(df)


def tables():
    rows = _c().execute("SELECT table_name, column_name FROM information_schema.columns ORDER BY table_name, ordinal_position").fetchall()
    out = {}
    for t, c in rows:
        out.setdefault(t, []).append(c)
    return out


def epoch_astrometry(source_id):
    return query("SELECT * FROM epoch_astrometry WHERE source_id = ? ORDER BY t_mjd_tcb", [int(source_id)])


def epoch_photometry(source_id, band=None):
    if band:
        return query("SELECT * FROM epoch_photometry WHERE source_id = ? AND band = ? ORDER BY t_day",
                     [int(source_id), band.upper()])
    return query("SELECT * FROM epoch_photometry WHERE source_id = ? ORDER BY band, t_day", [int(source_id)])


def nearby(source_id):
    return query("SELECT * FROM nearby_sources WHERE source_id = ? ORDER BY sep_arcsec", [int(source_id)])


def _one(table, source_id):
    t = query(f"SELECT * FROM {table} WHERE source_id = ?", [int(source_id)])
    return {k: t[k][0] for k in t.colnames} if len(t) else {}


def source(source_id):
    return _one("gaia_source", source_id)


def orbit(source_id):
    return _one("orbital_solutions", source_id)
