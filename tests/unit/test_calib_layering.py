"""agrijax.calib sits below the facade: none of its modules imports the facade layer
(``agrijax.dssat``, ``agrijax.facade_*``, the top-level ``agrijax`` package), at module level or lazily.
The facade calls into calib, so an import the other way closes a package cycle."""

from __future__ import annotations

import ast
from pathlib import Path

import agrijax.calib

#: modules of the facade layer that agrijax.calib must not import
FACADE = ("agrijax.dssat", "agrijax.facade_")


def _imports(path: Path) -> list[tuple[int, str]]:
    out = []
    for node in ast.walk(ast.parse(path.read_text(), str(path))):
        if isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            out.append((node.lineno, node.module))
            if node.module == "agrijax":
                out += [(node.lineno, f"agrijax.{a.name}") for a in node.names]
        elif isinstance(node, ast.Import):
            out += [(node.lineno, a.name) for a in node.names]
    return out


def test_calib_does_not_import_the_facade():
    bad = []
    for path in sorted(Path(agrijax.calib.__file__).parent.glob("*.py")):
        for line, mod in _imports(path):
            if mod == "agrijax" or mod.startswith(FACADE):
                bad.append(f"{path.name}:{line} imports {mod}")
    assert not bad, "\n".join(bad)
