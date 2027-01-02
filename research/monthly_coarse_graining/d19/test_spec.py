"""Host-only checks. No JAX model compilation or teacher access."""

import ast
import unittest
from pathlib import Path


class Code(unittest.TestCase):
    def test_no_shadowed_exchange_call(self):
        tree = ast.parse(Path(__file__).with_name("exchange.py").read_text(encoding="utf8"))
        hydro = next(f for f in tree.body if getattr(f, "name", None) == "hydrology")
        functions = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
        calls = {n.func.id for n in ast.walk(hydro) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
        assignments = {n.id for n in ast.walk(hydro) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
        self.assertFalse(calls & functions & assignments, calls & functions & assignments)
