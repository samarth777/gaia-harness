"""Isolated interpreter for the numerical Python subset advertised by run_python.

Run as a subprocess with ``python -I``. Only scalar arithmetic, a fixed set of
math functions, ``brentq(lambda x: ..., lo, hi)`` and ``print`` are allowed:
no attributes, imports, subscripts, loops or strings, so the code cannot reach
the filesystem, the network or the label file.
"""
import ast
import contextlib
import io
import math
import sys

import numpy as np
from scipy.optimize import brentq

FUNCTIONS = {
    "abs": abs, "min": min, "max": max, "round": round,
    "sqrt": math.sqrt, "exp": math.exp, "log": math.log, "log10": math.log10,
    "sin": math.sin, "cos": math.cos, "tan": math.tan, "asin": math.asin,
    "acos": math.acos, "atan": math.atan, "atan2": math.atan2,
    "radians": math.radians, "degrees": math.degrees, "cbrt": np.cbrt,
    "brentq": brentq, "median": np.median, "mean": np.mean, "print": print,
}
CONSTANTS = {"pi": math.pi, "e": math.e}
NODES = (ast.Module, ast.Assign, ast.Name, ast.Load, ast.Store, ast.BinOp,
         ast.UnaryOp, ast.Expr, ast.Constant, ast.Add, ast.Sub, ast.Mult,
         ast.Div, ast.FloorDiv, ast.Mod, ast.Pow, ast.USub, ast.UAdd, ast.Call,
         ast.Lambda, ast.arguments, ast.arg, ast.List, ast.Tuple)
MAX_SOURCE = 8192
MAX_OUTPUT = 4000


def check(tree):
    nodes = list(ast.walk(tree))
    if len(nodes) > 1024:
        raise ValueError("Program too large")
    for n in nodes:
        if type(n) not in NODES:
            raise ValueError(
                f"{type(n).__name__} is not allowed. Use scalar assignments, "
                "arithmetic, math functions, brentq(lambda x: ..., lo, hi) and print(...)."
            )
        if isinstance(n, ast.Constant) and type(n.value) not in (int, float):
            raise ValueError("Numeric constants only")
        if isinstance(n, ast.Constant) and isinstance(n.value, int) and abs(n.value) > 10**6:
            n.value = float(n.value)
        if isinstance(n, ast.Name) and (n.id.startswith("_") or (
                isinstance(n.ctx, ast.Store) and (n.id in FUNCTIONS or n.id in CONSTANTS))):
            raise ValueError(f"Reserved name: {n.id}")
        if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Pow):
            # Exponents must be small literals so `9**9**9` cannot exhaust memory.
            r = n.right
            if isinstance(r, ast.UnaryOp):
                r = r.operand
            if not (isinstance(r, ast.Constant) and abs(r.value) <= 16) and not isinstance(r, ast.Name):
                raise ValueError("Exponents must be numbers with magnitude <= 16 or variables")
        if isinstance(n, ast.Call) and (not isinstance(n.func, ast.Name) or n.func.id not in FUNCTIONS):
            raise ValueError("Unknown function; allowed: " + ", ".join(sorted(FUNCTIONS)))


def main():
    source = sys.stdin.read(MAX_SOURCE + 1)
    if len(source) > MAX_SOURCE:
        raise ValueError("Program longer than 8192 characters")
    tree = ast.parse(source)
    check(tree)
    buf = io.StringIO()
    env = {"__builtins__": {}, **FUNCTIONS, **CONSTANTS}
    with contextlib.redirect_stdout(buf):
        exec(compile(tree, "<run_python>", "exec"), env)
    out = buf.getvalue()
    if not out.strip():
        out = "(no output; call print(...) to show results)\n"
    sys.stdout.write(out[:MAX_OUTPUT])


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # reported to the agent as the tool result
        print(f"{type(exc).__name__}: {exc}")
        sys.exit(1)
