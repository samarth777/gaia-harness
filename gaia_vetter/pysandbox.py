"""run_python backend: ordinary Python (math/numpy/scipy) in an isolated, time-limited subprocess.

Two layers keep the agent away from labels.jsonl, the filesystem and the network:
1. AST guard (all platforms): imports only from ALLOWED_MODULES; no dunder names/attributes;
   no open/exec/eval/compile/getattr/...; no numpy/scipy file I/O attributes (load, loadtxt, fromfile, ...).
2. OS sandbox (macOS sandbox-exec): no network, no writes outside a temp dir, no reads under gaia_vetter/.
   On Linux, wrap the call with bubblewrap/nsjail in production; the AST guard still applies.
The code runs with python -I from an empty temp directory, with CPU/memory rlimits.
"""
import ast
import os
import platform
import resource
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ALLOWED_MODULES = {"math", "cmath", "statistics", "numpy", "scipy", "fractions", "decimal", "astropy", "pandas",
                   "gaia_local", "itertools", "functools", "collections", "warnings", "json"}
BANNED_NAMES = {"open", "exec", "eval", "compile", "__import__", "getattr", "setattr", "delattr", "globals",
                "locals", "vars", "input", "breakpoint", "help", "exit", "quit", "memoryview", "dir", "type"}
BANNED_ATTRS = {"read", "write", "load", "loads", "loadtxt", "genfromtxt", "fromfile", "fromregex", "memmap", "save", "savez",
                "savez_compressed", "savetxt", "tofile", "DataSource", "lib", "ctypeslib", "testing", "f2py",
                "distutils", "io", "loadmat", "connect", "sql", "execute", "utils", "config", "savemat", "system", "popen"}
GUARDED_DIR = Path(__file__).resolve().parent
WORKBENCH = GUARDED_DIR.parent / "gaia_workbench"
PREAMBLE = f"import sys\nsys.path.insert(0, {str(WORKBENCH)!r})\nimport warnings\nwarnings.filterwarnings('ignore')\n"
MAX_SOURCE, MAX_OUTPUT = 16000, 4000


def check(code):
    if len(code) > MAX_SOURCE:
        return "Program longer than 16000 characters"
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return f"SyntaxError: {e}"
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            bad = [a.name for a in n.names if a.name.split(".")[0] not in ALLOWED_MODULES]
        elif isinstance(n, ast.ImportFrom):
            bad = [n.module] if (n.module or "").split(".")[0] not in ALLOWED_MODULES else []
        else:
            bad = []
        if bad:
            return f"Import of {bad[0]} is not allowed; available: {', '.join(sorted(ALLOWED_MODULES))}"
        if isinstance(n, ast.Name) and (n.id in BANNED_NAMES or n.id.startswith("__")):
            return f"Name {n.id!r} is not allowed"
        if isinstance(n, ast.Attribute) and (n.attr.startswith("_") or n.attr in BANNED_ATTRS):
            return f"Attribute {n.attr!r} is not allowed (no file or system access)"
    return None


def _limits():
    resource.setrlimit(resource.RLIMIT_CPU, (20, 20))
    try:
        resource.setrlimit(resource.RLIMIT_AS, (2 << 30, 2 << 30))
    except (ValueError, OSError):  # not enforceable on macOS
        pass


def run(code, timeout=20.0):
    """Return (ok, output)."""
    err = check(code)
    if err:
        return False, err
    tmp = tempfile.mkdtemp(prefix="gaia_py_")
    cmd = [sys.executable, "-I", "-c", PREAMBLE + code]
    if platform.system() == "Darwin" and shutil.which("sandbox-exec"):
        profile = ("(version 1)(allow default)(deny network*)"
                   f'(deny file-read* (subpath "{GUARDED_DIR}"))'
                   f'(deny file-write* (require-not (subpath "{os.path.realpath(tmp)}")) (require-not (literal "/dev/null")))')
        cmd = ["sandbox-exec", "-p", profile, *cmd]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=tmp,
                           env={"PATH": "/usr/bin:/bin", "HOME": tmp, "XDG_CACHE_HOME": tmp, "XDG_CONFIG_HOME": tmp, "MPLCONFIGDIR": tmp,
                                "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"},
                           preexec_fn=_limits)
    except subprocess.TimeoutExpired:
        return False, f"Timed out after {timeout:.0f} s"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    out = (p.stdout or "") + (("\n" + p.stderr.strip().splitlines()[-1]) if p.returncode and p.stderr.strip() else "")
    if not out.strip():
        out = "(no output; call print(...) to show results)"
    return p.returncode == 0, out[:MAX_OUTPUT]
