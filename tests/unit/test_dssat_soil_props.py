"""The crop-neutral host of the soil file's ``BD`` and ``OC`` (:mod:`agrijax.sites.dssat_soil_props`): the
maize builder reads its functions, and the module imports no builder and names no crop."""

from __future__ import annotations

import ast
import inspect

import numpy as np

from agrijax.io.dssat import _f77
from agrijax.sites import dssat_free_run, dssat_soil_props


def _imported_modules(module: object) -> set[str]:
    tree = ast.parse(inspect.getsource(module))  # type: ignore[arg-type]
    out: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            out.add(node.module)
        elif isinstance(node, ast.Import):
            out.update(a.name for a in node.names)
    return out


def test_the_builder_reads_the_same_functions() -> None:
    assert dssat_free_run.soil_bd_oc is dssat_soil_props.soil_bd_oc
    assert dssat_soil_props.BD_DEFAULT == 1.2


def test_the_host_module_imports_no_builder_and_names_no_crop() -> None:
    assert not {m for m in _imported_modules(dssat_soil_props) if m.startswith("agrijax.sites")}
    code = "\n".join(
        line for line in inspect.getsource(dssat_soil_props).splitlines() if not line.lstrip().startswith("#")
    )
    body = ast.get_docstring(ast.parse(code)) or ""
    for crop in ("maize", "ceres"):
        assert crop not in code.replace(body, "").lower(), crop


def test_the_decimal_of_used_is_the_builders_one() -> None:
    x = np.array([1.2, 0.3, 1.35, 2.5e-3, -99.0, 0.1 + 0.2], dtype=np.float32)
    assert np.array_equal(_f77.decimal_of(x), dssat_free_run.decimal_of(x))
