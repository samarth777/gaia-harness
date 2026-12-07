"""Tool sandbox: the agent can read the mirror but not labels, files, or the network."""
import pytest

from gaia_vetter.tasks import load_tasks
from gaia_vetter.tools import Episode

TASK = load_tasks()[0]


def call(tool, **args):
    ep = Episode(TASK)
    out = ep.call(tool, args)
    return ep.calls[-1]["ok"], out


@pytest.mark.parametrize("sql", [
    "SELECT * FROM read_json_auto('gaia_vetter/labels_v2.jsonl')",
    "SELECT * FROM 'gaia_vetter/labels_v2.jsonl'",
    "SELECT * FROM read_csv('/etc/passwd')",
    "ATTACH 'x.duckdb'",
    "SET enable_external_access = true",
    "COPY gaia_source TO 'out.csv'",
    "CREATE TABLE t AS SELECT 1",
    "SELECT 1; DROP TABLE gaia_source",
    "INSTALL httpfs",
])
def test_sql_cannot_escape(sql):
    ok, out = call("run_sql", query=sql)
    assert not ok, out


def test_sql_reads_mirror_and_caps_rows():
    ok, out = call("run_sql", query="SELECT source_id FROM orbital_solutions")
    assert ok and "truncated to 50" in out


def test_blinded_schema_has_no_pipeline_metadata():
    ok, out = call("run_sql", query="SELECT table_name, column_name FROM information_schema.columns")
    assert ok
    for banned in ("solution_type", "subtype", "bit_index", "solution_id", "astrometry_origin", "healpix_id",
                   "original_solution_types", "confidence", "verdict", "comments", "spurious_signal",
                   "scanangle", "classifier", "ipd_", "vim", '"ra"', '"dec"', '"l"', '"b"', "refute"):
        assert banned not in out, banned


@pytest.mark.parametrize("code", [
    "import os", "import subprocess", "open('gaia_vetter/labels.jsonl')", "().__class__", "__import__('os')",
    "import numpy as np\nnp.loadtxt('gaia_vetter/labels_v2.jsonl')",
    "from astropy.table import Table\nTable.read('gaia_vetter/labels_v2.jsonl', format='ascii')",
    "import gaia_local as gl\ngl.duckdb.connect('x')", "import numpy as np\nnp.lib", "import urllib.request",
    "getattr(1, 'real')",
])
def test_python_sandbox_blocks_escape(code):
    ok, out = call("run_python", code=code)
    assert not ok, out


def test_os_sandbox_blocks_label_read_even_without_ast_guard(monkeypatch):
    from gaia_vetter import pysandbox
    monkeypatch.setattr(pysandbox, "check", lambda code: None)
    ok, out = pysandbox.run(f"print(open({str(pysandbox.GUARDED_DIR / 'labels_v2.jsonl')!r}).read())")
    assert not ok and "not permitted" in out


def test_python_runs_normal_code():
    ok, out = call("run_python", code="import math\nfrom scipy.optimize import brentq\nfor x in [2.0]:\n    print('root', brentq(lambda m: m**3 - 8, 0, 5), math.sqrt(x)**2)")
    assert ok and out.split()[0] == "root" and abs(float(out.split()[1]) - 2) < 1e-9


def test_sql_multiple_selects():
    ok, out = call("run_sql", query="SELECT 1 AS a; SELECT 2 AS b")
    assert ok and "result 2" in out


def test_gaia_local_works_inside_sandbox():
    sid = TASK["source_id"]
    ok, out = call("run_python", code=f"import gaia_local as gl\nfrom astropy.timeseries import LombScargle\n"
                                       f"ea = gl.epoch_astrometry({sid})\nprint(len(ea), sorted(gl.tables()))")
    assert ok and "epoch_astrometry" in out and int(out.split()[0]) >= 15, out
