"""Every coefficient of the CERES soil organic matter (:mod:`agrijax.processes.soil_om.coefficients`)
and of its host-side placement (:data:`agrijax.sites.soil_om_inputs.DSSAT_OM_PLACE`) equals a literal
of the DSSAT-CSM v4.8.6.0 source statement it quotes, on the line it cites, in the pristine source tree.

For each row the cited line of the tree (``AGRI_JAX_DSSAT_SRC``, default
``<data-dir>/n/dssat486_src``) must hold the quoted statement (case and whitespace aside, trailing
``!`` comments dropped), must not be a comment line, and the coefficient's default (its magnitude
for negative values) must be one of the numeric literals of that statement.

Skips (``allow_skip``) when the source tree is absent (it is not part of the repository).
"""

from __future__ import annotations

import os
import re
from pathlib import Path

import pytest

from agrijax.core.coefficients import coefficient_table
from agrijax.processes.soil_om.coefficients import SOILORG_COEFFICIENTS
from agrijax.sites.soil_om_inputs import DSSAT_OM_PLACE

pytestmark = pytest.mark.allow_skip(reason="needs the DSSAT-CSM v4.8.6.0 source tree (not in the repository)")

_NUM = re.compile(r"(?<![A-Za-z_0-9])(\d+\.\d*(?:[eE][+-]?\d+)?|\.\d+(?:[eE][+-]?\d+)?|\d+(?:[eE][+-]?\d+)?)")
ROWS = [*coefficient_table(SOILORG_COEFFICIENTS), *coefficient_table(DSSAT_OM_PLACE)]


@pytest.fixture(scope="module")
def source(data_dir: Path) -> Path:
    root = Path(os.environ.get("AGRI_JAX_DSSAT_SRC", str(data_dir / "n" / "dssat486_src"))).expanduser()
    if not (root / "Soil" / "CERES_OrganicMatter" / "SoilOrg.for").is_file():
        pytest.skip(f"no DSSAT-CSM v4.8.6.0 source under {root}")
    return root


def _norm(s: str) -> str:
    return re.sub(r"\s+", "", s).upper()


def _lines(root: Path, rel: str) -> list[str]:
    return (root / rel).read_text(encoding="latin-1").replace("\r\n", "\n").splitlines()


def test_every_coefficient_cites_a_statement() -> None:
    assert len(ROWS) >= 30
    for r in ROWS:
        assert r["fortran"], r["path"]
        assert "DSSAT-CSM v4.8.6.0" in r["source"], r["path"]


@pytest.mark.parametrize("row", ROWS, ids=[r["path"] for r in ROWS])
def test_default_equals_cited_fortran_literal(row, source: Path) -> None:
    assert row["ref_version"] == "dssat-4.8.6.0", row["path"]
    where = f"{row['file']}:{row['line']}"
    line = _lines(source, row["file"])[int(row["line"]) - 1]
    assert line[:1] not in "!cC*", f"{where} is a comment line: {line!r}"
    code = line.split("!")[0]
    assert _norm(row["fortran"]) in _norm(code), f"{where}: {line.strip()!r} lacks {row['fortran']!r}"
    lits = {float(m) for m in _NUM.findall(row["fortran"])}
    assert abs(float(row["value"])) in lits, (where, row["value"], sorted(lits))
